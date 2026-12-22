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
import math
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from . import net
from .spec import ROOT_DIR
from .spec import fspaths as _fsp  # noqa: E402  (FS_CACHE / FS_REGIONS)

ELEV_IS = "https://elevation.nationalmap.gov/arcgis/rest/services/3DEPElevation/ImageServer"
NAIP_IS = "https://imagery.nationalmap.gov/arcgis/rest/services/USGSNAIPImagery/ImageServer"


def cache_dir(slug: str) -> Path:
    d = _fsp.CACHE / slug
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


def fill_gaps(slug: str, ring: str, coarse: str) -> dict:
    """Pixels of the PC-built ring that no NAIP quarter-quad covers (open water, mostly) take the coarser USGS ring,
    bilinear. Replaces 10 m USGS requests for those gaps (WORKPLAN 11.0: on pax_dev they took ~500 s, with 502s,
    and the service had imagery for 0.4 % of the 15.9 % asked for). Once per ring (recorded in its meta)."""
    d = cache_dir(slug)
    mp, cp = d / f"colour_{ring}.json", d / f"colour_{coarse}.json"
    meta = json.loads(mp.read_text())
    if meta.get("gap_fill") or not cp.exists():
        return meta
    cm = json.loads(cp.read_text())
    n, res, half = meta["n"], meta["spacing"], meta["half"]
    A = np.memmap(d / f"colour_{ring}.raw", dtype=np.uint8, mode="r+", shape=(n, n, 4))
    C = np.memmap(d / f"colour_{coarse}.raw", dtype=np.uint8, mode="r", shape=(cm["n"], cm["n"], 4))
    filled = 0
    for r0 in range(0, n, 1024):
        blk = np.asarray(A[r0:r0 + 1024])
        gap = blk[..., :3].max(-1) == 0
        if not gap.any():
            continue
        ys = half - (r0 + np.arange(blk.shape[0]) + 0.5) * res
        xs = -half + (np.arange(n) + 0.5) * res
        u = (xs + cm["half"]) / cm["spacing"] - 0.5
        v = (cm["half"] - ys) / cm["spacing"] - 0.5
        i0 = np.clip(np.floor(u).astype(int), 0, cm["n"] - 2)
        j0 = np.clip(np.floor(v).astype(int), 0, cm["n"] - 2)
        fu, fv = (u - i0)[None, :, None], (v - j0)[:, None, None]
        sub = np.asarray(C[j0.min():j0.max() + 2]).astype(np.float32)
        jj, ii = (j0 - j0.min())[:, None], i0[None, :]
        q = (sub[jj, ii] * (1 - fu) * (1 - fv) + sub[jj, ii + 1] * fu * (1 - fv)
             + sub[jj + 1, ii] * (1 - fu) * fv + sub[jj + 1, ii + 1] * fu * fv)
        # a bilinear sample next to no-data is darkened by it: keep only samples whose four corners all have data
        ok = ((sub[jj, ii, :3].max(-1) > 0) & (sub[jj, ii + 1, :3].max(-1) > 0)
              & (sub[jj + 1, ii, :3].max(-1) > 0) & (sub[jj + 1, ii + 1, :3].max(-1) > 0))
        g = gap & ok
        blk[g] = np.clip(np.round(q[g]), 0, 255).astype(np.uint8)
        A[r0:r0 + blk.shape[0]] = blk
        filled += int(g.sum())
    A.flush()
    meta["gap_fill"] = coarse
    meta["gap_fill_fraction"] = round(filled / n / n, 4)
    mp.write_text(json.dumps(meta))
    print(f"colour {ring}: {meta['gap_fill_fraction']:.2%} of pixels filled from {coarse}", flush=True)
    return meta


def fetch_ring_pc(r, ring: str, half: float, res: float, years: list[int], workers: int = 8,
                  usgs_fill: bool = False) -> dict:
    """The 10 m colour ring from Planetary Computer NAIP, one crop per quarter-quad, so the surroundings are the
    same flights (year, season, processing) as the region and the region edge doesn't show (WORKPLAN 2.11:
    boulder's USGS ring was 2019, the region 2023, edge dE 6.3). Each cell takes the first of `years` (the region's
    own flights, its primary year first) that has it, else the newest; pixels no quad covers come from the USGS service. Same raster format as fetch_ring."""
    import shapely
    from PIL import Image
    from . import imagery
    d = cache_dir(r.slug)
    path = d / f"colour_{ring}.raw"
    meta_path = path.with_suffix(".json")
    if meta_path.exists():
        have = json.loads(meta_path.read_text())
        if have.get("years", [have.get("primary_year")]) == years:
            return have                                    # (another year's flight around the region: fetch again)
    cx, cy = r.centre
    X0, Y1 = cx - half, cy + half
    n = int(round(2 * half / res))
    cat = imagery.catalog(r, margin=half - r.half)
    rank = lambda q: years.index(q["year"]) if q["year"] in years else len(years)
    by_cell: dict[str, dict] = {}
    for q in sorted(cat, key=lambda q: (rank(q), -q["year"], -int(q["date"]))):
        by_cell.setdefault(q["cell"], q)
    ring_box = shapely.box(X0, Y1 - n * res, X0 + n * res, Y1)
    quads = sorted((q for q in by_cell.values() if q["footprint"].buffer(-15).intersection(ring_box).area > 1),
                   key=lambda q: (rank(q), -q["year"]))
    print(f"colour {ring} (Planetary Computer): {n} px at {res} m, {len(quads)} quads, years "
          f"{sorted({q['year'] for q in quads}, reverse=True)}", flush=True)
    mm = np.memmap(path, dtype=np.uint8, mode="w+", shape=(n, n, 4))
    prio = np.full((n, n), 65535, np.uint16)
    t0 = time.time()

    def crop(job):
        k, q = job
        fp = q["footprint"].buffer(-15)
        bx0, by0, bx1, by1 = fp.intersection(ring_box).bounds
        c0, c1 = int(math.floor((bx0 - X0) / res)), int(math.ceil((bx1 - X0) / res))
        r0, r1 = int(math.floor((Y1 - by1) / res)), int(math.ceil((Y1 - by0) / res))
        c0, r0, c1, r1 = max(c0, 0), max(r0, 0), min(c1, n), min(r1, n)
        out = []
        for cc in range(c0, c1, 2000):                     # the API's size cap is 2048
            for rr in range(r0, r1, 2000):
                w, h = min(2000, c1 - cc), min(2000, r1 - rr)
                x0, y1 = X0 + cc * res, Y1 - rr * res
                bands = []
                for b in ("1,2,3", "4"):
                    url = f"{imagery.PC_DATA}/{x0:.3f},{y1 - h * res:.3f},{x0 + w * res:.3f},{y1:.3f}/{w}x{h}.jpg"
                    p = {"collection": "naip", "item": q["name"], "assets": "image", "asset_bidx": f"image|{b}",
                         "coord_crs": f"EPSG:{r.epsg}", "dst_crs": f"EPSG:{r.epsg}", "resampling": "average", "quality": 90}

                    def f():
                        resp = net.session().get(url, params=p, timeout=300)
                        resp.raise_for_status()
                        if not resp.content.startswith(b"\xff\xd8"):
                            raise IOError(f"not a JPEG: {resp.content[:160]!r}")
                        return resp.content
                    a = np.asarray(Image.open(io.BytesIO(net.retry(f, 6, f"ring {q['name'][-30:]} {b}"))))
                    bands.append(a[..., :3] if a.ndim == 3 and b != "4" else (a[..., 0] if a.ndim == 3 else a))
                xs = x0 + (np.arange(w) + 0.5) * res
                ys = y1 - (np.arange(h) + 0.5) * res
                inside = shapely.contains_xy(fp, xs[None, :].repeat(h, 0), ys[:, None].repeat(w, 1))
                out.append((rr, cc, np.dstack([bands[0], bands[1]]), inside))
        return k, out

    # no per-quad gains: neighbouring NAIP quads are cut from one statewide mosaic, so their overlaps hold the same
    # pixels (boulder: 763 overlaps, median log ratio 0.000); colour steps are flight-date seamlines inside it
    jobs = list(enumerate(quads))
    with ThreadPoolExecutor(workers) as ex:
        for m, (k, parts) in enumerate(ex.map(crop, jobs)):
            for rr, cc, px, inside in parts:
                h, w = inside.shape
                sel = inside & (prio[rr:rr + h, cc:cc + w] > k)
                tgt = mm[rr:rr + h, cc:cc + w]
                tgt[sel] = px[sel]
                prio[rr:rr + h, cc:cc + w][sel] = k
            if m % 16 == 15 or m == len(jobs) - 1:
                print(f"  colour {ring}: {m + 1}/{len(jobs)} quads  {time.time() - t0:.0f}s", flush=True)
    gap = prio == 65535
    filled_usgs = 0
    if usgs_fill and gap.any():                            # no NAIP quad here (coast, border): the USGS service
        ch = 2000
        for r0 in range(0, n, ch):
            for c0 in range(0, n, ch):
                g = gap[r0:r0 + ch, c0:c0 + ch]
                if not g.any():
                    continue
                h, w = g.shape
                bbox = (X0 + c0 * res, Y1 - (r0 + h) * res, X0 + (c0 + w) * res, Y1 - r0 * res)
                px = export_rgbn(r.epsg, bbox, w, h)
                tgt = mm[r0:r0 + h, c0:c0 + w]
                tgt[g] = px[g]
                filled_usgs += int(g.sum())
    mm.flush()
    meta = {"kind": "colour", "ring": ring, "half": half, "spacing": res, "n": n, "source": "planetary-computer naip",
            "primary_year": years[0], "years": years, "quads": len(quads), "usgs_fill_fraction": round(filled_usgs / n / n, 4),
            "gap_fraction": round(float(gap.mean()), 4)}
    meta_path.write_text(json.dumps(meta))
    print(f"colour {ring}: done in {time.time() - t0:.0f}s, USGS fill {meta['usgs_fill_fraction']:.1%}", flush=True)
    return meta

