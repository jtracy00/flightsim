"""Crop rows and tillage direction from the photo (WORKPLAN 6.3).

NAIP at 0.6 m resolves the planter and tillage passes in a field as parallel streaks 2-4 m apart, but not the
0.76 m crop rows themselves, and close to the camera even the streaks blur. This stage measures each field's row
direction where the photo shows it and the runtime draws the rows the photo can't.

    regions/<r>/fields.png  RGBA8 over the baked square, 10 m pixels (pax 2048 px), north up
      R  row direction, 0..180 deg from east (counter-clockwise) -> 0..255
      G  coherence of that direction (0 = none, 255 = perfect stripes)
      B  streak contrast (band-passed luminance std, 0..64 -> 0..255)
      A  field weight (open cultivated ground: 255)

Direction: the structure tensor of the level-12 photo luminance (0.625 m), band-passed 1-6 m (the passes, not the
texture of the soil or the field's edges), smoothed over 12 m; the rows run across the dominant gradient. Field:
open ground in the lidar (nDSM < 1.5 m over the block: no crowns, no roofs), not paved or water in the photo, and
in a patch of such blocks of at least 1.5 ha (lawns, verges and yards are smaller); blocks whose direction is
incoherent (< 0.25) are left without rows (pasture, hay, fallow).
"""
from __future__ import annotations

import json
import math

import numpy as np
from PIL import Image

from .spec import Region
from .spec import fspaths as _fsp  # noqa: E402

PX = 10.0          # output pixel (m): 16 photo pixels, 128 per lidar tile
L12 = 12


def _tile(r: Region, key: str, mos_cls):
    """(angle_deg, coherence, contrast, open_ok) arrays on the 10 m grid of one 1280 m lidar tile."""
    import rasterio
    from scipy import ndimage as ndi
    i, j = map(int, key.split("_"))
    root = 655360.0
    S9 = root / 512
    x0, y0 = -root / 2 + i * S9, -root / 2 + j * S9
    m = mos_cls(r.slug, "c", L12, x0 + 1, y0 + 1, x0 + S9 - 1, y0 + S9 - 1, mode="RGBA")
    # resample the mosaic onto this tile's 0.625 m grid (rows north to south)
    n = int(S9 / 0.625)
    yy = y0 + S9 - (np.arange(n) + 0.5) * 0.625
    xx = x0 + (np.arange(n) + 0.5) * 0.625
    rr, cc = m.rc(xx[None, :], yy[:, None])
    rr = np.clip(np.round(rr).astype(int), 0, m.a.shape[0] - 1)
    cc = np.clip(np.round(cc).astype(int), 0, m.a.shape[1] - 1)
    rgba = m.a[rr, cc].astype(np.float32)
    have = m.have[np.clip(rr // 256, 0, m.have.shape[0] - 1), np.clip(cc // 256, 0, m.have.shape[1] - 1)]
    lumi = rgba[..., 0] * 0.3 + rgba[..., 1] * 0.59 + rgba[..., 2] * 0.11
    water = rgba[..., 3] / 255.0
    bp = ndi.gaussian_filter(lumi, 1.6) - ndi.gaussian_filter(lumi, 6.0 / 0.625 / 2)     # ~1-6 m
    gx = ndi.sobel(bp, 1)
    gy = -ndi.sobel(bp, 0)                                    # y north
    s = 12.0 / 0.625 / 2
    jxx, jyy, jxy = (ndi.gaussian_filter(v, s) for v in (gx * gx, gy * gy, gx * gy))
    k = int(PX / 0.625)
    sub = (slice(k // 2, None, k), slice(k // 2, None, k))
    jxx, jyy, jxy = jxx[sub], jyy[sub], jxy[sub]
    th = 0.5 * np.degrees(np.arctan2(2 * jxy, jxx - jyy))    # dominant gradient direction
    row = (th + 90.0) % 180.0
    tr = jxx + jyy
    coh = np.sqrt((jxx - jyy) ** 2 + 4 * jxy ** 2) / np.maximum(tr, 1e-6)
    con = np.sqrt(ndi.uniform_filter(bp * bp, k)[sub])
    # open ground from the lidar nDSM (1 m), max over each block
    nb = n // k
    ok = np.zeros((nb, nb), bool)
    p = _fsp.CACHE / r.slug / "lidar" / f"{key}_ndsm.tif"
    if p.exists():
        with rasterio.open(p) as d:
            a = d.read(1)
            a[a == d.nodata] = 0
        q = int(PX)
        hmax = ndi.maximum_filter(a, size=3)[q // 2::q, q // 2::q][:nb, :nb]
        ok[:hmax.shape[0], :hmax.shape[1]] = hmax < 1.5
    wat = ndi.uniform_filter(water, k)[sub] < 0.3
    hv = have[sub]
    ok &= wat & hv
    return row[:nb, :nb], coh[:nb, :nb], con[:nb, :nb], ok, (x0, y0)


def st_fields(r: Region) -> dict:
    import region as reg
    from scipy import ndimage as ndi
    from .features import Mosaic
    half = r.half
    N = int(round(2 * half / PX))
    R = np.zeros((N, N), np.uint8)
    G = np.zeros((N, N), np.uint8)
    B = np.zeros((N, N), np.uint8)
    A = np.zeros((N, N), bool)
    keys = sorted(p.name[:-9] for p in (_fsp.CACHE / r.slug / "lidar").glob("*_ndsm.tif"))
    for key in keys:
        row, coh, con, ok, (x0, y0) = _tile(r, key, Mosaic)
        nb = row.shape[0]
        c0 = int(round((x0 + half) / PX))
        r0 = int(round((half - (y0 + 1280.0)) / PX))
        rs, cs = slice(max(0, r0), min(N, r0 + nb)), slice(max(0, c0), min(N, c0 + nb))
        if rs.start >= rs.stop or cs.start >= cs.stop:
            continue
        ss = (slice(rs.start - r0, rs.stop - r0), slice(cs.start - c0, cs.stop - c0))
        R[rs, cs] = np.round(row[ss] / 180.0 * 255).astype(np.uint8)
        G[rs, cs] = np.clip(coh[ss] * 255, 0, 255).astype(np.uint8)
        B[rs, cs] = np.clip(con[ss] / 64 * 255, 0, 255).astype(np.uint8)
        A[rs, cs] = ok[ss]
    # one direction per field, not per block: smooth the doubled-angle vectors (weighted by coherence) over
    # ~25 m inside open ground, so neighbouring blocks don't draw rows a few degrees apart
    th = R.astype(np.float32) / 255 * np.pi
    wgt = (G.astype(np.float32) / 255) * A
    cs = ndi.gaussian_filter(np.cos(2 * th) * wgt, 1.5)
    sn = ndi.gaussian_filter(np.sin(2 * th) * wgt, 1.5)
    ws = ndi.gaussian_filter(wgt, 1.5)
    R = np.round(((0.5 * np.arctan2(sn, cs)) % np.pi) / np.pi * 255).astype(np.uint8)
    G = np.where(A, np.clip(np.hypot(cs, sn) / np.maximum(ws, 1e-6) * G, 0, 255), 0).astype(np.uint8)
    # water the photo's NDWI misses (dark farm ponds): the NHD coverage and types from the water stage
    m0 = reg.load(r.slug)
    wi = m0.get("water_info")
    if wi:
        for f, kind in ((wi.get("nhd_file"), "nhd"), (wi["file"], "info")):
            if not f or not (reg.region_dir(r.slug) / f).exists():
                continue
            a = np.asarray(Image.open(reg.region_dir(r.slug) / f))
            a = a[..., 0] if a.ndim == 3 else a
            wet = (a > 76) if kind == "nhd" else ((a >= 1) & (a <= 6))
            yy = (np.arange(N) + 0.5) * PX
            idx = np.clip((yy / (2 * half) * a.shape[0]).astype(int), 0, a.shape[0] - 1)
            A &= ~ndi.binary_dilation(wet[np.ix_(idx, idx)], iterations=1)
    # patches of open ground >= 1.5 ha
    lab, n = ndi.label(ndi.binary_opening(A, iterations=1))
    area = ndi.sum(np.ones_like(lab), lab, index=np.arange(1, n + 1)) * PX * PX
    big = np.zeros(n + 1, bool)
    big[1:] = area >= 15000
    # farmland only: a city's lawns, parks and ball fields are open ground too (nyc: 250 ha of "fields" with
    # rows drawn across Brooklyn lawns). LANDFIRE EVT (public domain, cached by the forest_type stage) must
    # call >= 30 % of the patch Agricultural, within one 30 m cell
    agri = _agricultural(r.slug, N, half)
    if agri is not None:
        share = ndi.mean(agri, lab, index=np.arange(1, n + 1))
        big[1:] &= share >= 0.3
    F = big[lab]
    G[~F] = 0
    out = reg.region_dir(r.slug) / "fields.png"
    Image.fromarray(np.stack([R, G, B, (F * 255).astype(np.uint8)], -1), "RGBA").save(out, optimize=True)
    m = reg.load(r.slug)
    m["files_extra"] = sorted(set(m.get("files_extra", [])) | {"fields.png"})
    reg.save(r.slug, m)
    reg.set_fields(r.slug, fields={"file": "fields.png", "half_m": half, "px_m": PX})
    hg = hedgerows(r, F, half)
    cf = F & (G >= 64)
    return {"hedgerows": hg, "field_ha": round(float(F.sum()) * PX * PX / 1e4, 1), "rowed_ha": round(float(cf.sum()) * PX * PX / 1e4, 1),
            "patches": int(big.sum())}


def _agricultural(slug: str, N: int, half: float) -> np.ndarray | None:
    """LANDFIRE EVT_PHYS == Agricultural on the fields grid (dilated one EVT cell), or None without the EVT."""
    import csv
    import io
    from scipy import ndimage as ndi
    d = _fsp.CACHE / slug / "landfire"
    if not (d / "evt.tif").exists() or not (d / "LF2024_EVT.csv").exists():
        return None
    import rasterio
    rows = csv.DictReader(io.StringIO((d / "LF2024_EVT.csv").read_bytes().decode("latin-1")))
    ag = {int(q["VALUE"]) for q in rows if q["EVT_PHYS"] == "Agricultural"}
    with rasterio.open(d / "evt.tif") as ds:
        e = ds.read(1).astype(np.int64)
    a = ndi.binary_dilation(np.isin(e, list(ag)), iterations=1)
    idx = np.clip(((np.arange(N) + 0.5) / N * a.shape[0]).astype(int), 0, a.shape[0] - 1)
    return a[np.ix_(idx, idx)].astype(np.float32)


# ---- hedgerows (WORKPLAN 6.3) ------------------------------------------------------------------------------------
# Field edges carry hedgerows and brushy fence lines 0.5-4 m tall and a few metres wide. The understory pass (4.4)
# drops most of them (it wants 40 % fill of a 3 m cell and the photo's vegetation index, and opens away anything
# under 2.5 m wide), so they are added here from the lidar: thin low-growth runs (1.5-7 m wide, >= 30 m2) within
# 10 m of a field, one shrub every ~2.5 m along them where no tree or shrub stands yet. Appended to u/ (the
# understory's own originals kept in cache/<slug>/u_orig, so reruns don't pile up).
REC = np.dtype([("x", "<u2"), ("y", "<u2"), ("h", "u1"), ("r", "u1"), ("rn", "u1"), ("re", "u1"), ("rs", "u1"), ("rw", "u1")])


def hedgerows(r: Region, F: np.ndarray, half: float) -> dict:
    import hashlib
    import rasterio
    import region as reg
    from scipy import ndimage as ndi
    udir = reg.region_dir(r.slug) / "u"
    if not udir.exists():
        return {"skipped": "no understory"}
    odir = _fsp.CACHE / r.slug / "u_orig"
    odir.mkdir(parents=True, exist_ok=True)
    bf = odir / "edited.json"
    book = json.loads(bf.read_text()) if bf.exists() else {}
    added, seen_m2, counts = 0, 0, {}
    for p in sorted((_fsp.CACHE / r.slug / "lidar").glob("*_ndsm.tif")):
        key = p.name[:-9]
        i, j = map(int, key.split("_"))
        x0, y0 = -327680.0 + i * 1280, -327680.0 + j * 1280
        uf = udir / f"{key}.bin"
        # the understory as the trees stage wrote it
        cur = uf.read_bytes() if uf.exists() else np.uint32(0).tobytes()
        orig = odir / f"{key}.bin"
        if orig.exists() and book.get(key) == hashlib.sha1(cur).hexdigest():
            base = orig.read_bytes()
        else:
            base = cur
            orig.write_bytes(base)
            book.pop(key, None)
        yy = y0 + 1280 - (np.arange(1280) + 0.5)
        xx = x0 + np.arange(1280) + 0.5
        fr = np.clip(((half - yy) / PX).astype(int), 0, F.shape[0] - 1)
        fc = np.clip(((xx + half) / PX).astype(int), 0, F.shape[1] - 1)
        fld = F[np.ix_(fr, fc)]
        new = np.zeros(0, REC)
        if fld.any():
            with rasterio.open(p) as d:
                a = d.read(1)
                a[a == d.nodata] = 0
            low = (a >= 0.5) & (a <= 4.0)
            thin = low & ~ndi.binary_opening(low, np.ones((7, 7), bool))         # narrower than ~7 m
            thin = ndi.binary_opening(thin, np.ones((2, 2), bool))              # but not a 1 m fence or kerb
            hedge = thin & ndi.binary_dilation(fld, iterations=10) & ~fld
            lab, n = ndi.label(hedge, np.ones((3, 3)))
            if n:
                sz = ndi.sum(hedge, lab, range(1, n + 1))
                hedge = np.isin(lab, np.flatnonzero(sz >= 30) + 1)
            seen_m2 += int(hedge.sum())
            # occupied: existing trees and shrubs (within 2.5 m)
            occ = np.zeros((1280, 1280), bool)
            for src in (base, (reg.region_dir(r.slug) / "t" / f"{key}.bin")):
                b = src if isinstance(src, bytes) else (src.read_bytes() if src.exists() else None)
                if not b:
                    continue
                nn = int(np.frombuffer(b[:4], np.uint32)[0])
                t = np.frombuffer(b, REC, offset=4, count=nn)
                occ[np.clip(1279 - (t["y"] // 50).astype(int), 0, 1279), np.clip((t["x"] // 50).astype(int), 0, 1279)] = True
            occ = ndi.binary_dilation(occ, iterations=2)
            # one shrub per 2.5 m cell of free hedgerow
            k = 5
            h2 = hedge & ~occ
            c = h2[:1280 // k * k, :1280 // k * k].reshape(1280 // k, k, 1280 // k, k)
            frac = c.mean((1, 3))
            rows, cols = np.nonzero(frac >= 0.2)
            if len(rows):
                hc = np.where(c[rows, :, cols, :], a[:1280 // k * k, :1280 // k * k].reshape(1280 // k, k, 1280 // k, k)[rows, :, cols, :], np.nan)
                h90 = np.nanpercentile(hc.reshape(len(rows), -1), 90, axis=1)
                rng = np.random.default_rng(i * 7919 + j)
                jit = rng.uniform(-1.0, 1.0, (len(rows), 2))
                new = np.zeros(len(rows), REC)
                new["x"] = np.round(np.clip((cols + 0.5) * k + jit[:, 0], 0, 1279.99) * 50)
                new["y"] = np.round(np.clip(1280 - (rows + 0.5) * k + jit[:, 1], 0, 1279.99) * 50)
                new["h"] = np.clip(np.round(h90 / 0.25), 2, 16)
                rr = np.clip(np.round(rng.uniform(1.2, 2.0, len(rows)) / 0.1), 1, 255)
                for f in ("r", "rn", "re", "rs", "rw"):
                    new[f] = rr
        nb = int(np.frombuffer(base[:4], np.uint32)[0])
        old = np.frombuffer(base, REC, offset=4, count=nb)
        allr = np.concatenate([old, new]) if len(new) else old
        data = np.uint32(len(allr)).tobytes() + allr.tobytes()
        if len(new) or uf.exists():
            if not uf.exists() or uf.read_bytes() != data:
                uf.write_bytes(data)
            if data != base:
                book[key] = hashlib.sha1(data).hexdigest()
            counts[key] = len(allr)
        added += len(new)
    bf.write_text(json.dumps(book))
    m = reg.load(r.slug)
    lay = m["layers"].get("understory")
    if lay is not None:
        lay["tiles"] = {**lay.get("tiles", {}), **counts}
        lay["count"] = sum(lay["tiles"].values())
        reg.save(r.slug, m)
    return {"hedgerow_m2": seen_m2, "shrubs_added": added}
