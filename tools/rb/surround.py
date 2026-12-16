"""Rasters from the TNM ImageServers, compressed server-side (WORKPLAN 2.3 and 2.9).

Heights come as LERC blobs (1 cm tolerance, ~0.4 bytes per sample instead of 4); imagery as JPEG (RGB q90 plus
NIR as a single band, which the water mask needs). Each ring is written in the raster format tools/webtiles.py
bakes from: cache/<slug>/<kind>_<ring>.raw (+ .json, + .done.json for resume).

    height ring: (n x n) float32 corner samples, sample p at X0 + p r (X0 = centre - half), n = 2 half / r + 1
    colour ring: (n x n x 4) uint8 RGBN pixels, pixel p centred at X0 + (p + 0.5) r, n = 2 half / r
"""
from __future__ import annotations

import io
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from . import net
from .spec import ROOT_DIR

ELEV_IS = "https://elevation.nationalmap.gov/arcgis/rest/services/3DEPElevation/ImageServer"
NAIP_IS = "https://imagery.nationalmap.gov/arcgis/rest/services/USGSNAIPImagery/ImageServer"


def cache_dir(slug: str) -> Path:
    d = ROOT_DIR / "cache" / slug
    d.mkdir(parents=True, exist_ok=True)
    return d


def export_height(epsg: int, bbox: tuple[float, float, float, float], w: int, h: int) -> np.ndarray:
    """3DEP elevation (NAVD 88 m) as float32 (h, w), NaN where there is no data."""
    import lerc
    p = {"bbox": ",".join(f"{v:.4f}" for v in bbox), "bboxSR": epsg, "imageSR": epsg, "size": f"{w},{h}",
         "format": "lerc", "compressionTolerance": 0.01, "pixelType": "F32", "noData": -9999,
         "interpolation": "RSP_BilinearInterpolation", "f": "image"}

    def f():
        rr = net.session().get(f"{ELEV_IS}/exportImage", params=p, timeout=600)
        rr.raise_for_status()
        if rr.content[:1] == b"{":
            raise IOError(rr.content[:200].decode("latin-1"))
        return rr.content
    blob = net.retry(f, 6, f"elev {w}x{h}")
    res = lerc.decode(blob)
    if res[0] != 0:
        raise IOError(f"lerc decode error {res[0]}")
    a = np.asarray(res[1], np.float32).reshape(h, w)
    if len(res) > 2 and res[2] is not None:
        m = np.asarray(res[2]).reshape(h, w)
        a = np.where(m > 0, a, np.nan)
    a[(a < -1000) | (a > 9000)] = np.nan
    return a


def export_rgbn(epsg: int, bbox: tuple[float, float, float, float], w: int, h: int, mosaic: dict | None = None,
                nir_scale: int = 1, q: int = 90) -> np.ndarray:
    """NAIP RGBN uint8 (h, w, 4): RGB as one JPEG, NIR as another (optionally at 1/nir_scale, upsampled)."""
    from PIL import Image
    base = {"bbox": ",".join(f"{v:.4f}" for v in bbox), "bboxSR": epsg, "imageSR": epsg, "format": "jpg",
            "compressionQuality": q, "interpolation": "RSP_BilinearInterpolation", "noData": 0, "f": "image"}
    if mosaic:
        base["mosaicRule"] = json.dumps(mosaic)

    def get(bands, ww, hh):
        p = dict(base, bandIds=bands, size=f"{ww},{hh}")

        def f():
            rr = net.session().get(f"{NAIP_IS}/exportImage", params=p, timeout=600)
            rr.raise_for_status()
            if not rr.content.startswith(b"\xff\xd8"):
                raise IOError(f"not a JPEG: {rr.content[:160]!r}")
            return rr.content
        return np.asarray(Image.open(io.BytesIO(net.retry(f, 6, f"naip {bands} {ww}x{hh}"))))
    rgb = get("0,1,2", w, h)
    nw, nh = max(1, w // nir_scale), max(1, h // nir_scale)
    nir = get("3", nw, nh)
    if nir.ndim == 3:
        nir = nir[..., 0]
    if (nw, nh) != (w, h):
        nir = np.asarray(Image.fromarray(nir).resize((w, h), Image.BILINEAR))
    out = np.empty((h, w, 4), np.uint8)
    out[..., :3] = rgb[..., :3]
    out[..., 3] = nir
    return out


def fetch_ring(slug: str, epsg: int, centre: tuple[float, float], kind: str, ring: str, half: float, r: float,
               workers: int = 6) -> dict:
    """Fill cache/<slug>/<kind>_<ring>.raw chunk by chunk (resumable)."""
    cx, cy = centre
    X0, Y1 = cx - half, cy + half
    if kind == "height":
        n = int(round(2 * half / r)) + 1
        chunk, shape, dtype, off = int(np.clip(164000 / r, 512, 4000)), (n, n), np.float32, -0.5
    else:
        n = int(round(2 * half / r))
        chunk, shape, dtype, off = int(np.clip(64000 / r, 256, 2000)), (n, n, 4), np.uint8, 0.0
    d = cache_dir(slug)
    path = d / f"{kind}_{ring}.raw"
    done_path = path.with_suffix(".done.json")
    meta_path = path.with_suffix(".json")
    if meta_path.exists():
        return json.loads(meta_path.read_text())
    done = set(json.loads(done_path.read_text())) if done_path.exists() else set()
    mm = np.memmap(path, dtype=dtype, mode="r+" if path.exists() else "w+", shape=shape)
    jobs = [(r0, c0) for r0 in range(0, n, chunk) for c0 in range(0, n, chunk) if f"{r0}_{c0}" not in done]
    print(f"{kind} {ring}: {n} px at {r} m, {len(jobs)} chunks to fetch", flush=True)
    t0 = time.time()

    def one(job):
        r0, c0 = job
        h, wd = min(chunk, n - r0), min(chunk, n - c0)
        bbox = (X0 + (c0 + off) * r, Y1 - (r0 + h + off) * r, X0 + (c0 + wd + off) * r, Y1 - (r0 + off) * r)
        if kind == "height":
            mm[r0:r0 + h, c0:c0 + wd] = export_height(epsg, bbox, wd, h)
        else:
            mm[r0:r0 + h, c0:c0 + wd] = export_rgbn(epsg, bbox, wd, h)
        return job

    with ThreadPoolExecutor(workers) as ex:
        for k, (r0, c0) in enumerate(ex.map(one, jobs)):
            done.add(f"{r0}_{c0}")
            if k % 4 == 3 or k == len(jobs) - 1:
                mm.flush()
                done_path.write_text(json.dumps(sorted(done)))
                print(f"  {kind} {ring}: {k + 1}/{len(jobs)}  {time.time() - t0:.0f}s", flush=True)
    mm.flush()
    meta = {"kind": kind, "ring": ring, "half": half, "spacing": r, "n": n}
    meta_path.write_text(json.dumps(meta))
    return meta
