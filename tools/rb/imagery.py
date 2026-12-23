"""NAIP at native resolution (WORKPLAN 2.2): catalogue, fetch, mosaic with colour balance, bake colour and mask tiles.

Fetch: Microsoft Planetary Computer's render API (TiTiler) crops one NAIP quarter-quad item at a time
straight onto our UTM grid and compresses it server-side. One request per (quad, chunk): a 625 m chunk on a
fixed UTM grid (2000 x 2000 px at 0.3125 m, the level-13 grid; the API's size cap is 2048), RGB as JPEG q90;
NIR as a 1000 x 1000 single-band JPEG at 0.625 m (masks don't need more). That is ~0.2 bytes per pixel instead
of ~4 for the source GeoTIFFs, and the service renders ~15 Mpx/s with 16 requests in flight (the USGS NAIP
ImageServer manages ~1-5). Chunks are cached per quad (cache/sources/naip/pc/EPSG/<quad>/...), so overlapping
regions share them.

Each quad is fetched alone (LockRaster), so the mosaic is ours: every pixel takes the quad whose footprint
centre is nearest (cutlines run down the middle of the overlaps), with per-quad, per-band gains solved from the
overlaps in linear light and a feather across each cutline.
"""
from __future__ import annotations

import io
import json
import math
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from . import net
from .spec import ROOT, ROOT_DIR, Region
from .spec import fspaths as _fsp  # noqa: E402  (FS_CACHE / FS_REGIONS)

STAC = "https://planetarycomputer.microsoft.com/api/stac/v1/search"
PC_DATA = "https://planetarycomputer.microsoft.com/api/data/v1/item/crop"
CHUNK_M = 625.0
RGB_RES = ROOT / 2 ** 13 / 256          # 0.3125 m
NIR_RES = 2 * RGB_RES                   # 0.625 m
JPEG_Q = 90
WORKERS = 16


def cache_root(epsg: int) -> Path:
    return net.SOURCES / "naip" / "pc" / f"EPSG{epsg}"


# ------------------------------------------------------------------ catalogue and choice
def catalog(r: Region, margin: float = 200.0) -> list[dict]:
    """NAIP quarter-quad items (Planetary Computer STAC) intersecting the baked square; footprints in the region CRS."""
    import shapely
    from pyproj import Transformer
    from shapely.geometry import shape
    from shapely.ops import transform
    box = r.box_polygon_lonlat(margin)
    body = {"collections": ["naip"], "intersects": shapely.geometry.mapping(box), "limit": 500}
    feats, url = [], STAC
    for _ in range(20):
        d = net.post_json(url, body, timeout=120)
        feats += d["features"]
        nxt = next((l for l in d.get("links", []) if l.get("rel") == "next"), None)
        if not nxt:
            break
        body, url = nxt.get("body", body), nxt.get("href", url)
    to_utm = Transformer.from_crs(4326, r.epsg, always_xy=True).transform
    out = []
    for f in feats:
        p = f["properties"]
        m = re.search(r"m_(\d{7})_(ne|nw|se|sw)", f["id"].lower())      # 2025: "az_m_3311229_SW_12_060_20250609"
        dm = re.search(r"_(\d{8})(?:_|$)", f["id"])
        out.append({"oid": f["id"], "name": f["id"], "year": int(p.get("naip:year") or p["datetime"][:4]),
                    "gsd": float(p.get("gsd", 1.0)), "state": p.get("naip:state", ""),
                    "date": dm.group(1) if dm else p["datetime"][:10].replace("-", ""),
                    "cell": m.group(0) if m else f["id"], "footprint": transform(to_utm, shape(f["geometry"])).buffer(0)})
    return out


def gsd_class(gsd: float) -> int:
    """0: 0.3 m, 1: 0.5-0.6 m, 2: 1 m. Within a class the label says little (NY's "0.5 m" of 2015 is no sharper
    than its 0.6 m of 2024), so the newer flight wins there."""
    return 0 if gsd <= 0.35 else 1 if gsd <= 0.65 else 2


def preview(r: Region, q: dict, n: int = 420) -> np.ndarray:
    """The whole quad at ~16 m, RGB."""
    b = q["footprint"].buffer(-60).bounds
    url = f"{PC_DATA}/{b[0]:.0f},{b[1]:.0f},{b[2]:.0f},{b[3]:.0f}/{n}x{n}.jpg"
    p = {"collection": "naip", "item": q["name"], "assets": "image", "asset_bidx": "image|1,2,3", "coord_crs": f"EPSG:{r.epsg}",
         "dst_crs": f"EPSG:{r.epsg}", "resampling": "average", "quality": 90}

    def f():
        rr = net.session().get(url, params=p, timeout=120)
        rr.raise_for_status()
        return np.asarray(Image.open(io.BytesIO(rr.content)).convert("RGB"))
    from PIL import Image
    return net.retry(f, 4, f"preview {q['name'][-30:]}")


def clouds_and_haze(a: np.ndarray) -> tuple[float, float]:
    """Share of a preview under cloud (bright, colourless, smooth over 80 m), and its black level (DN of the darkest
    2 % : haze lifts it)."""
    from scipy import ndimage as ndi
    f = a.astype(np.float32)
    L = f.mean(-1)
    ok = L > 0
    u = lambda z: ndi.uniform_filter(z, 5)
    sd = np.sqrt(np.maximum(u(L * L) - u(L) ** 2, 0))
    c = ndi.binary_opening((L > 200) & (f.max(-1) - f.min(-1) < 25) & (sd < 14) & ok, iterations=2)
    return float(c.sum() / max(ok.sum(), 1)), float(np.percentile(L[ok], 2)) if ok.any() else 255.0


HAZE_DN = 20.0                          # black level above the clearest flight's
CLOUD_MAX = 0.002


def screen(r: Region, cat: list[dict], newest: int = 4) -> None:
    """Where several flights of a cell share the finest class, look at the newest few and mark the cloudy and hazy
    ones ("bad"), so that choose() passes them over (Brooklyn 2024: clouds and haze; July 2022: clear)."""
    import shapely
    box = shapely.box(*r.box_utm())
    cells: dict[str, list] = {}
    for q in cat:
        if q["footprint"].intersects(box):
            cells.setdefault(q["cell"], []).append(q)
    for qs in cells.values():
        k = min(gsd_class(q["gsd"]) for q in qs)
        qs = sorted((q for q in qs if gsd_class(q["gsd"]) == k), key=lambda q: -int(q["date"]))[:newest]
        if len(qs) < 2:
            continue
        with ThreadPoolExecutor(4) as ex:
            v = list(ex.map(lambda q: clouds_and_haze(preview(r, q)), qs))
        clear = min(h for _, h in v)
        for q, (c, h) in zip(qs, v):
            q["cloud"], q["black"] = round(c, 4), round(h, 1)
            q["bad"] = c > CLOUD_MAX or h > clear + HAZE_DN


def choose(r: Region, cat: list[dict]) -> dict:
    """Primary year: of the finest class, the one that covers most, then the newest. Each quad cell takes the finest class there is of it (0.3 m wherever anyone flew it: user rule), of those the clear ones, then
    the primary year's flight, else the newest. nyc had 2015 imagery at 0.5-1 m until 2026-12-22, though half of it was
    flown at 0.3 m in 2023 and the rest at 0.6 m in 2024: the year was picked for the whole square, by the label."""
    import shapely
    box = shapely.box(*r.box_utm())
    years: dict[int, list] = {}
    for q in cat:
        years.setdefault(q["year"], []).append(q)
    info = []
    for y, qs in years.items():
        u = shapely.union_all([q["footprint"] for q in qs])
        info.append({"year": y, "gsd": min(q["gsd"] for q in qs), "cover": u.intersection(box).area / box.area, "quads": len(qs)})
    if not info:
        return {"years": [], "quads": [], "cover": 0.0, "gsd_m": None, "primary": None}
    # finest class, clear sky (screen()), then the year that covers most of it (one flight over the region where there
    # is one), then the newest
    k0 = min(gsd_class(i["gsd"]) for i in info)
    primary = max((i for i in info if gsd_class(i["gsd"]) == k0), key=lambda i: (round(i["cover"], 1), i["year"]))["year"]
    by_cell: dict[str, dict] = {}
    for q in sorted(cat, key=lambda q: (gsd_class(q["gsd"]), q.get("bad", False), q["year"] != primary, -int(q["date"]))):
        by_cell.setdefault(q["cell"], q)
    quads = [q for q in by_cell.values() if q["footprint"].intersects(box)]
    have = shapely.union_all([q["footprint"] for q in quads]).intersection(box).area / box.area if quads else 0.0
    area: dict[float, float] = {}
    for q in quads:
        area[q["gsd"]] = area.get(q["gsd"], 0) + q["footprint"].intersection(box).area
    gsd = max(area, key=area.get)
    return {"years": sorted(({**i, "cover": round(i["cover"], 4)} for i in info), key=lambda i: -i["year"]),
            "primary": primary, "quads": sorted(quads, key=lambda q: q["name"]), "cover": round(have, 4), "gsd_m": gsd,
            "finest_level": 13 if any(gsd_class(g) == 0 for g in area) else 12, "dates": sorted({q["date"] for q in quads})}


# ------------------------------------------------------------------ chunk grid
def chunks_for(r: Region, quads: list[dict], margin: float = 40.0) -> list[tuple[dict, int, int]]:
    """(quad, cx, cy) jobs: absolute 1250 m UTM chunks in the square (+ margin) that the quad's footprint covers."""
    import shapely
    x0, y0, x1, y1 = r.box_utm(margin)
    jobs = []
    for cy in range(math.floor(y0 / CHUNK_M), math.ceil(y1 / CHUNK_M)):
        for cx in range(math.floor(x0 / CHUNK_M), math.ceil(x1 / CHUNK_M)):
            cb = shapely.box(cx * CHUNK_M, cy * CHUNK_M, (cx + 1) * CHUNK_M, (cy + 1) * CHUNK_M)
            for q in quads:
                if q["footprint"].buffer(-5).intersects(cb):
                    jobs.append((q, cx, cy))
    return jobs


def chunk_paths(epsg: int, q: dict, cx: int, cy: int) -> tuple[Path, Path]:
    d = cache_root(epsg) / q["name"]
    return d / f"rgb_{cx}_{cy}.jpg", d / f"nir_{cx}_{cy}.jpg"


def _export(epsg: int, item: str, cx: int, cy: int, res: float, bands: str) -> bytes:
    n = int(round(CHUNK_M / res))
    x0, y0 = cx * CHUNK_M, cy * CHUNK_M
    url = f"{PC_DATA}/{x0:.3f},{y0:.3f},{x0 + CHUNK_M:.3f},{y0 + CHUNK_M:.3f}/{n}x{n}.jpg"
    p = {"collection": "naip", "item": item, "assets": "image", "asset_bidx": f"image|{bands}",
         "coord_crs": f"EPSG:{epsg}", "dst_crs": f"EPSG:{epsg}", "resampling": "bilinear", "quality": JPEG_Q}

    def f():
        rr = net.session().get(url, params=p, timeout=300)
        rr.raise_for_status()
        if not rr.content.startswith(b"\xff\xd8"):
            raise IOError(f"not a JPEG: {rr.content[:160]!r}")
        return rr.content
    return net.retry(f, 6, f"naip {item[-30:]} {cx},{cy} {bands}")


def fetch(r: Region, sel: dict, workers: int = WORKERS) -> dict:
    jobs = chunks_for(r, sel["quads"])
    todo = []
    for q, cx, cy in jobs:
        prgb, pnir = chunk_paths(r.epsg, q, cx, cy)
        if not prgb.exists():
            todo.append((q, cx, cy, "1,2,3", RGB_RES, prgb))
        if not pnir.exists():
            todo.append((q, cx, cy, "4", NIR_RES, pnir))
    print(f"imagery: {len(sel['quads'])} quads, {len(jobs)} quad-chunks, {len(todo)} requests to make ({workers} at a time)", flush=True)
    t0, nbytes = time.time(), [0]

    failed = []

    def one(job):
        q, cx, cy, bands, res, path = job
        try:
            data = _export(r.epsg, q["oid"], cx, cy, res, bands)
        except Exception as e:  # noqa: BLE001 - a chunk the server keeps refusing: logged, the mosaic fills it
            failed.append({"quad": q["name"], "chunk": [cx, cy], "bands": bands, "error": str(e)[:200]})
            return 0
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".part")
        tmp.write_bytes(data)
        tmp.replace(path)
        return len(data)

    with ThreadPoolExecutor(workers) as ex:
        for k, n in enumerate(ex.map(one, todo)):
            nbytes[0] += n
            if k % 20 == 19 or k == len(todo) - 1:
                el = time.time() - t0
                print(f"  {k + 1}/{len(todo)}  {nbytes[0] / 1e6:.0f} MB  {el / 60:.1f} min  "
                      f"(eta {el / (k + 1) * (len(todo) - k - 1) / 60:.0f} min)", flush=True)
    total = sum(p.stat().st_size for q, cx, cy in jobs for p in chunk_paths(r.epsg, q, cx, cy) if p.exists())
    return {"requests": len(todo), "seconds": round(time.time() - t0), "bytes_new": nbytes[0], "bytes_total": total,
            "quad_chunks": len(jobs), "failed": failed}


# ------------------------------------------------------------------ mosaic analysis (coarse)
COARSE = 2.5                      # metres, for gains and the haze field
SHRINK_M = 15.0                   # footprint edges are resampling/JPEG fringes: not used
FEATHER_M = 40.0                  # cutline feather width


def srgb_to_lin(v):
    v = np.asarray(v, np.float32) / 255.0
    return np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)


def lin_to_srgb(l):
    l = np.clip(l, 0.0, 1.0)
    v = np.where(l <= 0.0031308, l * 12.92, 1.055 * np.power(l, 1 / 2.4) - 0.055)
    return np.clip(np.round(v * 255.0), 0, 255).astype(np.uint8)


def read_chunk(epsg: int, q: dict, cx: int, cy: int, scale: int = 1) -> np.ndarray | None:
    """RGBN uint8 of one quad chunk at 0.3125 m x scale (scale 1, 2, 4, 8; JPEG draft decoding for speed)."""
    from PIL import Image
    prgb, pnir = chunk_paths(epsg, q, cx, cy)
    if not prgb.exists():
        return None
    n = int(round(CHUNK_M / RGB_RES)) // scale
    im = Image.open(prgb)
    if scale > 1:
        im.draft("RGB", (n, n))
    rgb = np.asarray(im.convert("RGB").resize((n, n), Image.BOX) if im.size != (n, n) else im.convert("RGB"))
    if not pnir.exists():                      # NIR refused by the server: green as a stand-in (no water/veg cue)
        out = np.empty((n, n, 4), np.uint8)
        out[..., :3] = rgb
        out[..., 3] = rgb[..., 1]
        return out
    nim = Image.open(pnir)
    if scale > 2:
        nim.draft("L", (n, n))
    nim = nim.convert("L")
    nir = np.asarray(nim.resize((n, n), Image.BILINEAR if nim.size[0] < n else Image.BOX) if nim.size != (n, n) else nim)
    out = np.empty((n, n, 4), np.uint8)
    out[..., :3] = rgb
    out[..., 3] = nir
    return out


def analyse(r: Region, sel: dict) -> dict:
    """Per-quad, per-band gains (linear light) that make overlapping quads agree, plus each quad's centroid."""
    import shapely
    from webtiles import water_mask
    quads = sel["quads"]
    scale = int(round(COARSE / RGB_RES))           # 8
    nc = int(round(CHUNK_M / COARSE))               # 500 px per chunk
    jobs = chunks_for(r, quads)
    # coarse rasters per quad on the absolute 2.5 m grid, as dict of chunk arrays
    coarse: dict[str, dict] = {q["name"]: {} for q in quads}
    for q, cx, cy in jobs:
        a = read_chunk(r.epsg, q, cx, cy, scale)
        if a is not None:
            coarse[q["name"]][(cx, cy)] = a
    inner = {q["name"]: q["footprint"].buffer(-SHRINK_M) for q in quads}
    pairs = []
    for ia, qa in enumerate(quads):
        for ib in range(ia + 1, len(quads)):
            qb = quads[ib]
            ov = inner[qa["name"]].intersection(inner[qb["name"]])
            if ov.is_empty or ov.area < 200 * 200:
                continue
            sa, sb, cnt = np.zeros(3), np.zeros(3), 0
            for (cx, cy), A in coarse[qa["name"]].items():
                B = coarse[qb["name"]].get((cx, cy))
                if B is None:
                    continue
                cb = shapely.box(cx * CHUNK_M, cy * CHUNK_M, (cx + 1) * CHUNK_M, (cy + 1) * CHUNK_M)
                part = ov.intersection(cb)
                if part.is_empty:
                    continue
                from rasterio.features import geometry_mask
                from rasterio.transform import from_origin
                tr = from_origin(cx * CHUNK_M, (cy + 1) * CHUNK_M, COARSE, COARSE)
                m = geometry_mask([part], (nc, nc), tr, invert=True)
                m &= (A[..., :3].max(-1) > 0) & (B[..., :3].max(-1) > 0)
                m &= (water_mask(A) < 0.3) & (water_mask(B) < 0.3)
                if m.sum() < 50:
                    continue
                sa += srgb_to_lin(A[..., :3][m]).sum(0)
                sb += srgb_to_lin(B[..., :3][m]).sum(0)
                cnt += int(m.sum())
            if cnt > 500:
                pairs.append((ia, ib, sa / cnt, sb / cnt, cnt))
    nq = len(quads)
    gains = np.ones((nq, 3))
    lam = 0.05
    for b in range(3):
        rows, rhs = [], []
        for ia, ib, ma, mb, cnt in pairs:
            w = math.sqrt(cnt / 1000)
            row = np.zeros(nq)
            row[ia], row[ib] = w, -w
            rows.append(row)
            rhs.append(w * (math.log(mb[b]) - math.log(ma[b])))
        for k in range(nq):
            row = np.zeros(nq)
            row[k] = lam
            rows.append(row)
            rhs.append(0.0)
        if rows:
            x, *_ = np.linalg.lstsq(np.array(rows), np.array(rhs), rcond=None)
            gains[:, b] = np.exp(x)
    before = [float(np.abs(np.log(mb / ma)).mean()) for _, _, ma, mb, _ in pairs]
    after = [float(np.abs(np.log(mb * gains[ib] / (ma * gains[ia]))).mean()) for ia, ib, ma, mb, _ in pairs]
    out = {"quads": [q["name"] for q in quads], "gains": gains.round(5).tolist(),
           "centroids": [list(q["footprint"].centroid.coords[0]) for q in quads],
           "pairs": len(pairs), "overlap_log_diff_before": round(float(np.mean(before)), 4) if before else 0,
           "overlap_log_diff_after": round(float(np.mean(after)), 4) if after else 0}
    out.update(match_surroundings(r, quads, coarse, gains))
    return out


def match_surroundings(r: Region, quads: list, coarse: dict, gains: np.ndarray) -> dict:
    """Per-band tone curves (256-entry LUTs, RGB and NIR) that map the fetched imagery onto the 10 m surroundings
    ring at the same places. Planetary Computer serves NAIP's raw values while the USGS ImageServer (surroundings,
    and every look and threshold tuned so far: water rule, dehaze, materials) serves a stretched rendering of the
    same flights; quantile matching on co-located 10 m cells recovers that rendering and leaves no tone step at
    the region edge. Monotone by construction."""
    d = _fsp.CACHE / r.slug
    meta = json.loads((d / "colour_s10.json").read_text())
    R = np.memmap(d / "colour_s10.raw", dtype=np.uint8, mode="r", shape=(meta["n"], meta["n"], 4))
    names = [q["name"] for q in quads]
    xs, ys = [], []
    for qi, q in enumerate(quads):
        for (cx, cy), A in coarse[q["name"]].items():
            x0, y1 = cx * CHUNK_M, (cy + 1) * CHUNK_M
            ox = int(round(((-x0) % 10) / COARSE))
            oy = int(round((y1 % 10) / COARSE))
            k = int(round(10 / COARSE))
            nbx, nby = (A.shape[1] - ox) // k, (A.shape[0] - oy) // k
            if nbx <= 0 or nby <= 0:
                continue
            B = A[oy:oy + nby * k, ox:ox + nbx * k].astype(np.float32)
            valid = (B[..., :3].max(-1) > 0).reshape(nby, k, nbx, k).all(axis=(1, 3))
            # apply the per-quad gains (linear light, RGB) before matching, as the bake will
            for b in range(3):
                B[..., b] = lin_to_srgb(srgb_to_lin(B[..., b]) * gains[qi, b]).astype(np.float32)
            M = B.reshape(nby, k, nbx, k, 4).mean(axis=(1, 3))
            X = x0 + ox * COARSE + (np.arange(nbx) + 0.5) * 10 - r.centre[0]
            Y = y1 - oy * COARSE - (np.arange(nby) + 0.5) * 10 - r.centre[1]
            col = np.floor((X + meta["half"]) / 10).astype(int)
            row = np.floor((meta["half"] - Y) / 10).astype(int)
            inside = (np.abs(X) < r.half - 50)[None, :] & (np.abs(Y) < r.half - 50)[:, None] & valid
            if not inside.any():
                continue
            rr, cc = np.nonzero(inside)
            S = np.asarray(R[row.min():row.max() + 1, col.min():col.max() + 1])
            sv = S[row[rr] - row.min(), col[cc] - col.min()]
            ok = sv[:, :3].max(-1) > 0
            xs.append(M[rr, cc][ok])
            ys.append(sv[ok].astype(np.float32))
    if not xs:
        return {"tone_lut": [list(range(256))] * 4, "tone_samples": 0}
    X = np.concatenate(xs)
    Y = np.concatenate(ys)
    if len(X) > 400000:
        sub = np.random.default_rng(0).choice(len(X), 400000, replace=False)
        X, Y = X[sub], Y[sub]
    qs = np.linspace(0.2, 99.8, 200)
    luts, summary = [], {}
    v = np.arange(256)
    for b in range(4):
        xq = np.percentile(X[:, b], qs)
        yq = np.percentile(Y[:, b], qs)
        xq = np.maximum.accumulate(xq + np.arange(len(xq)) * 1e-6)   # strictly increasing for interp
        lut = np.interp(v, xq, yq)
        # beyond the matched range: continue with the end slopes, clipped
        lo_s = (yq[5] - yq[0]) / max(xq[5] - xq[0], 1e-3)
        hi_s = (yq[-1] - yq[-6]) / max(xq[-1] - xq[-6], 1e-3)
        lut = np.where(v < xq[0], yq[0] + (v - xq[0]) * lo_s, lut)
        lut = np.where(v > xq[-1], yq[-1] + (v - xq[-1]) * hi_s, lut)
        lut = np.clip(np.round(np.maximum.accumulate(lut)), 0, 255).astype(int)
        luts.append(lut.tolist())
        before = float(np.abs(X[:, b] - Y[:, b]).mean())
        after = float(np.abs(lut[np.clip(np.round(X[:, b]).astype(int), 0, 255)] - Y[:, b]).mean())
        summary["RGBN"[b]] = {"mean_abs_dn_before": round(before, 1), "after": round(after, 1)}
    return {"tone_lut": luts, "tone_samples": int(len(X)), "tone_fit": summary}


# ------------------------------------------------------------------ block bake
_W: dict = {}


def _init_worker(state: dict):
    import sys
    sys.path.insert(0, str(ROOT_DIR / "tools"))
    import shapely
    _W.clear()
    _W.update(state)
    _W["inner"] = [shapely.Polygon(p).buffer(-SHRINK_M) for p in state["footprints"]]
    _W["chunks"] = {}
    luts = []
    v = np.arange(256)
    tone = np.array(state.get("tone_lut") or [list(range(256))] * 4, np.uint8)
    for g in state["gains"]:
        per_quad = [lin_to_srgb(srgb_to_lin(v) * g[b]) for b in range(3)] + [v.astype(np.uint8)]
        luts.append(np.stack([tone[b][per_quad[b]] for b in range(4)], 0))
    _W["luts"] = luts


def _chunk(qi: int, cx: int, cy: int):
    key = (qi, cx, cy)
    c = _W["chunks"]
    if key in c:
        v = c.pop(key)
        c[key] = v
        return v
    q = {"name": _W["names"][qi]}
    a = read_chunk(_W["epsg"], q, cx, cy, 1)
    c[key] = a
    while len(c) > 10:
        c.pop(next(iter(c)))
    return a


def _quad_block(qi: int, X0: float, Y1: float, n: int) -> np.ndarray | None:
    """RGBN of quad qi over an n x n block whose NW pixel corner is (X0, Y1) (absolute UTM, multiples of 0.3125)."""
    out = None
    nchunk = int(round(CHUNK_M / RGB_RES))
    px0 = int(round(X0 / RGB_RES))            # absolute pixel column of the block's west edge
    py1 = int(round(Y1 / RGB_RES))            # absolute pixel row counted from y=0 northward: north edge
    for cy in range(math.floor((Y1 - n * RGB_RES) / CHUNK_M), math.floor((Y1 - 1e-6) / CHUNK_M) + 1):
        for cx in range(math.floor(X0 / CHUNK_M), math.floor((X0 + n * RGB_RES - 1e-6) / CHUNK_M) + 1):
            a = _chunk(qi, cx, cy)
            if a is None:
                continue
            # chunk pixel columns cover absolute px [cx*nchunk, (cx+1)*nchunk); rows from its north edge down
            c0, c1 = max(px0, cx * nchunk), min(px0 + n, (cx + 1) * nchunk)
            ytop = (cy + 1) * nchunk                    # absolute row index of the chunk's north edge
            r0, r1 = max(0, ytop - py1), min(nchunk, ytop - (py1 - n))   # chunk rows inside the block
            if c0 >= c1 or r0 >= r1:
                continue
            if out is None:
                out = np.zeros((n, n, 4), np.uint8)
            br0 = py1 - ytop + r0
            out[br0:br0 + (r1 - r0), c0 - px0:c1 - px0] = a[r0:r1, c0 - cx * nchunk:c1 - cx * nchunk]
    return out


def _weights(X0: float, Y1: float, n: int, present: list[int]) -> dict[int, np.ndarray]:
    """Feathered nearest-centroid weights for the quads present in the block, zero outside each inner footprint."""
    from rasterio.features import geometry_mask
    from rasterio.transform import from_origin
    xs = X0 + (np.arange(n, dtype=np.float32) + 0.5) * RGB_RES
    ys = Y1 - (np.arange(n, dtype=np.float32) + 0.5) * RGB_RES
    tr = from_origin(X0, Y1, RGB_RES, RGB_RES)
    inside = {}
    for qi in present:
        inside[qi] = geometry_mask([_W["inner"][qi]], (n, n), tr, invert=True)
    w = {}
    cen = _W["centroids"]
    for qa in present:
        wa = inside[qa].astype(np.float32)
        for qb in present:
            if qb == qa:
                continue
            ca, cb = np.array(cen[qa], np.float32), np.array(cen[qb], np.float32)
            dvec = cb - ca
            L = float(np.hypot(*dvec))
            # signed distance from the bisector, positive on qa's side
            sd = ((ca[0] + cb[0]) / 2 - xs)[None, :] * (dvec[0] / L) + ((ca[1] + cb[1]) / 2 - ys)[:, None] * (dvec[1] / L)
            s = np.clip(0.5 + sd / FEATHER_M, 0, 1)
            # where qb has no data, qa takes the pixel fully
            s = np.where(inside[qb], s, 1.0)
            wa *= s
        w[qa] = wa
    return w


WEBP_METHOD = 2                   # encoder effort: 2.5x faster than 4 for 4-5% larger tiles (measured on pax)
MASK_L = 11                       # format v2: material weights stored at 1.25 m (L11) and L10 only; the runtime
                                  # upsamples them to the 0.3 m colour, guided by it (WORKPLAN 3.0)
BLOCK_L = 10                      # work unit: one level-10 tile (640 m, 2048 px at level 13); ~1 GB per worker


WATER_FLAT_M = 0.05       # hydro-flattened water: the bare-earth DEM is exactly level across the window
WATER_WIN_M = 25.0        # window; streets measured 0.4-1.1 m of relief over it (nyc), open water 0.00


def water_allowed(xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """1 where open water may be drawn: the 3DEP DEM is hydro-flattened, so water surfaces are exactly level.
    Shadowed street canyons look like water to NAIP (dark, low NIR) but slope; this vetoes them (WORKPLAN 5B.5).
    The level area is grown back by half the window so the shoreline band keeps its water. xs, ys: pixel
    centres (world metres, relative to the region centre) of the block grid."""
    from scipy import ndimage
    d = _W.get("dem")
    if not d:
        return np.ones((len(ys), len(xs)), np.float32)
    A = np.memmap(d["path"], dtype=np.float32, mode="r", shape=(d["n"], d["n"]))
    sp, half = d["spacing"], d["half"]
    c = np.floor((xs + half) / sp).astype(int)
    r = np.floor((half - ys) / sp).astype(int)
    inside = ((c >= 0) & (c < d["n"]))[None, :] & ((r >= 0) & (r < d["n"]))[:, None]
    k = int(round(WATER_WIN_M / sp)) | 1
    pad = k
    c0, c1 = max(0, c.min() - pad), min(d["n"], c.max() + pad + 1)
    r0, r1 = max(0, r.min() - pad), min(d["n"], r.max() + pad + 1)
    if c0 >= c1 or r0 >= r1:
        return np.ones((len(ys), len(xs)), np.float32)
    sub = np.asarray(A[r0:r1, c0:c1])
    flat = (ndimage.maximum_filter(sub, k) - ndimage.minimum_filter(sub, k)) < WATER_FLAT_M
    flat = ndimage.binary_dilation(flat, iterations=k // 2 + 1)
    out = flat[np.clip(r - r0, 0, sub.shape[0] - 1)][:, np.clip(c - c0, 0, sub.shape[1] - 1)]
    # only streets and buildings are vetoed: narrow creeks and marsh channels aren't hydro-flattened (3DEP
    # flattens rivers 30 m+ and ponds 2 acres+) and keep their water; a bridge deck over one shows the photo
    built = _built_mask(xs, ys)
    if built is None:
        return np.ones((len(ys), len(xs)), np.float32)
    keep = out | ~built
    keep[~inside] = True
    return keep.astype(np.float32)


def _built_mask(xs: np.ndarray, ys: np.ndarray):
    """TIGER roads at their width and building footprints (the region's r/ and b/ layers, if built yet), grown
    2 m, on the block grid."""
    import json as _json
    from PIL import Image as _Image, ImageDraw as _Draw
    import sys as _sys
    _sys.path.insert(0, str(ROOT_DIR / "tools"))
    import bldg as _bldg
    reg = Path(_W["out"])
    res = float(xs[1] - xs[0])
    x0, y1 = float(xs[0]) - res / 2, float(ys[0]) + res / 2
    n = len(xs)
    S9 = ROOT / 2 ** 9
    img = _Image.new("L", (n, len(ys)), 0)
    d = _Draw.Draw(img)
    px = lambda x, y: ((x - x0) / res, (y1 - y) / res)
    i0, i1 = int(np.floor((x0 + ROOT / 2) / S9)), int(np.floor((x0 + n * res + ROOT / 2) / S9))
    j0, j1 = int(np.floor((y1 - len(ys) * res + ROOT / 2) / S9)), int(np.floor((y1 + ROOT / 2) / S9))
    found = False
    for i in range(i0, i1 + 1):
        for j in range(j0, j1 + 1):
            f = reg / "r" / f"{i}_{j}.json"
            if f.exists():
                found = True
                for rr in _json.loads(f.read_text())["r"]:
                    xy = rr[2:]
                    pts = [px(xy[k], xy[k + 1]) for k in range(0, len(xy) - 1, 2)]
                    if len(pts) >= 2:
                        d.line(pts, fill=255, width=max(1, int(round((rr[1] + 4) / res))))
            f = reg / "b" / f"{i}_{j}.json"
            if f.exists():
                found = True
                for b in _json.loads(f.read_text())["b"]:
                    pts = [px(x, y) for x, y in _bldg.rec_ring(b)]
                    if len(pts) >= 3:
                        d.polygon(pts, fill=255)
    if not found:
        return None
    from scipy import ndimage
    m = ndimage.binary_dilation(np.asarray(img) > 0, iterations=max(1, int(round(2 / res))))
    # rear yards and light wells enclosed by buildings count as built too (WORKPLAN 5B.6): the bare-earth DEM is
    # interpolated level under a city block, so a shaded yard passed the flatness test and drew as water.
    # Closing by 15 m on a ~1.25 m grid; open water between piers is hydro-flattened and kept by the DEM test.
    f = max(1, int(round(1.25 / res)))
    small = m[::f, ::f]
    closed = ndimage.binary_closing(small, iterations=max(1, int(round(15 / (res * f)))))
    up = np.repeat(np.repeat(closed, f, 0), f, 1)[: m.shape[0], : m.shape[1]]
    return m | up


def _bake_block(job):
    """One level-10 block: mosaic, dehaze, water, masks; write c/m tiles for levels 13..10; return the index,
    the block's raw RGBN at 2.5 m (level 10, for levels 9..5) and at 1.25 m (for the building detector)."""
    import sys
    sys.path.insert(0, str(ROOT_DIR / "tools"))
    from PIL import Image
    from webtiles import by_strips, classify, classify_halo, dehaze, haze_at, save_colour, water_mask
    import shapely
    from rb import truecolour
    i9, j9 = job
    S9 = ROOT / 2 ** BLOCK_L
    M = 32                                                 # margin pixels at level 13 (10 m)
    n = int(round(S9 / RGB_RES)) + 2 * M
    cxw, cyw = _W["centre"]
    x0w = -ROOT / 2 + i9 * S9                              # block west edge, world metres (relative to centre)
    y1w = -ROOT / 2 + (j9 + 1) * S9
    X0 = cxw + x0w - M * RGB_RES
    Y1 = cyw + y1w + M * RGB_RES
    blk = shapely.box(X0, Y1 - n * RGB_RES, X0 + n * RGB_RES, Y1)
    present = [qi for qi, g in enumerate(_W["inner"]) if g.intersects(blk)]
    # 0.3 m tiles only where a 0.3 m flight reaches the block itself (elsewhere they would be a blown-up 0.6 m)
    own = blk.buffer(-M * RGB_RES)
    finest = 13 if any(gsd_class(_W["gsds"][qi]) == 0 and _W["inner"][qi].intersection(own).area > 1 for qi in present) else 12
    acc = np.zeros((n, n, 4), np.float32)
    wsum = np.zeros((n, n), np.float32)
    if present:
        W = _weights(X0, Y1, n, present)
        for qi in present:
            a = _quad_block(qi, X0, Y1, n)
            if a is None:
                continue
            lut = _W["luts"][qi]
            wq = W[qi] * (a[..., :3].max(-1) > 0)
            for b in range(4):
                acc[..., b] += lut[b][a[..., b]] * wq
            wsum += wq
    rgbn = np.zeros((n, n, 4), np.uint8)
    ok = wsum > 1e-3
    rgbn[ok] = np.clip(np.round(acc[ok] / wsum[ok][:, None]), 0, 255).astype(np.uint8)
    coverage = float(ok[M:-M, M:-M].mean())
    del acc, wsum
    # outer band of the square: blend into the 10 m surroundings colour (bilinear)
    xs = x0w - M * RGB_RES + (np.arange(n) + 0.5) * RGB_RES
    ys = y1w + M * RGB_RES - (np.arange(n) + 0.5) * RGB_RES
    half = _W["half"]
    own_px = None
    if min((half - np.abs(ys)).min(), (half - np.abs(xs)).min()) < _W["blend_m"] or not ok.all():
        s = _W["s10"]
        R = np.memmap(s["path"], dtype=np.uint8, mode="r", shape=(s["n"], s["n"], 4))
        u = (xs + s["half"]) / s["spacing"] - 0.5
        i0 = np.clip(np.floor(u).astype(int), 0, s["n"] - 2)
        fu = (u - i0)[None, :, None]

        def blend(px, okr, ysr):
            # bilinear 10 m surroundings colour under these rows, faded in over the square's outer band (pointwise
            # per row, so run in strips: WORKPLAN 11.0, full-block float temporaries were ~500 MB)
            v = (s["half"] - ysr) / s["spacing"] - 0.5
            j0 = np.clip(np.floor(v).astype(int), 0, s["n"] - 2)
            fv = (v - j0)[:, None, None]
            sub = np.asarray(R[j0.min():j0.max() + 2, i0.min():i0.max() + 2]).astype(np.float32)
            jj, ii = (j0 - j0.min())[:, None], (i0 - i0.min())[None, :]
            sur = (sub[jj, ii] * (1 - fu) * (1 - fv) + sub[jj, ii + 1] * fu * (1 - fv)
                   + sub[jj + 1, ii] * (1 - fu) * fv + sub[jj + 1, ii + 1] * fu * fv)
            de = np.minimum.outer(half - np.abs(ysr), half - np.abs(xs))
            t = np.clip(de / _W["blend_m"], 0, 1)
            wr = (t * t * (3 - 2 * t))[..., None] * okr[..., None]
            return np.clip(np.round(px * wr + sur * (1 - wr)), 0, 255).astype(np.uint8)
        own_px = rgbn
        rgbn = by_strips(blend, [rgbn, ok, ys], rows=256)
        # materials come from the region's own sharp pixels: halfway into the 10 m photo a forest has no texture left
        # and was classed as pavement, a dark frame around every region (13.6)
        own_px = np.where(ok[..., None], own_px, rgbn)
    out = Path(_W["out"])
    index = {"colour": {}, "mask": {}}
    allowed = water_allowed(xs, ys)
    a = rgbn
    m = M
    px11 = None
    mf = None                                              # material weights (float), classified at the finest level
    for L in range(13, BLOCK_L - 1, -1):
        r = ROOT / 2 ** L / 256
        ntile = 2 ** (L - BLOCK_L)
        if L == 11:                                       # raw RGBN at 1.25 m for the building detector (NDVI)
            px11 = np.ascontiguousarray(a[m:m + 256 * ntile, m:m + 256 * ntile])
        if L > finest:                       # coarser imagery: no tiles finer than its GSD
            f = a.astype(np.uint16)
            a = ((f[0::2, 0::2] + f[1::2, 0::2] + f[0::2, 1::2] + f[1::2, 1::2] + 2) // 4).astype(np.uint8)
            allowed = (allowed[0::2, 0::2] + allowed[1::2, 0::2] + allowed[0::2, 1::2] + allowed[1::2, 1::2]) / 4
            m //= 2
            if own_px is not None:
                f = own_px.astype(np.uint16)
                own_px = ((f[0::2, 0::2] + f[1::2, 0::2] + f[0::2, 1::2] + f[1::2, 1::2] + 2) // 4).astype(np.uint8)
            continue
        # the haze field varies over kilometres: evaluate it every 8 pixels and repeat
        st = 8
        xs_ = x0w - m * r + (np.arange(0, a.shape[1], st) + st / 2) * r
        ys_ = y1w + m * r - (np.arange(0, a.shape[0], st) + st / 2) * r
        D = haze_at(_W["haze"], xs_[None, :], ys_[:, None]).astype(np.float32)
        D = np.repeat(np.repeat(D, st, 0), st, 1)[:a.shape[0], :a.shape[1]]
        col = np.empty_like(a)
        if _W.get("true") is None:
            col[..., :3] = by_strips(dehaze, [a[..., :3], D])
        else:                                             # matched to satellite reflectance (truecolour.py)
            T = truecolour.at(_W["true"], xs_, ys_)
            col[..., :3] = by_strips(lambda px, d, k: truecolour.correct(px, d, np.repeat(T[k // st], st, 1)[:, :px.shape[1]]),
                                     [a[..., :3], D, np.arange(a.shape[0])], rows=192)
        col[..., 3] = by_strips(lambda x, al: (water_mask(x) * al * 255).astype(np.uint8), [a, allowed])
        del D
        if mf is None:
            mf = by_strips(lambda x: classify(x, r), [a if own_px is None else own_px], classify_halo(r), out_dtype=np.float32)
            own_px = None
        mask = np.clip(np.round(mf), 0, 255).astype(np.uint8) if L <= MASK_L else None
        if mask is not None:
            (out / "m" / str(L)).mkdir(parents=True, exist_ok=True)
        for tj in range(ntile):
            for ti in range(ntile):
                i, j = i9 * ntile + ti, j9 * ntile + (ntile - 1 - tj)
                r0, c0 = m + tj * 256 - 1, m + ti * 256 - 1
                save_colour(out / "c" / str(L) / f"{i}_{j}", col[r0:r0 + 258, c0:c0 + 258])
                index["colour"].setdefault(str(L), {})[f"{i}_{j}"] = 1
                if mask is not None:
                    Image.fromarray(np.ascontiguousarray(mask[r0:r0 + 258, c0:c0 + 258]), "RGBA").save(
                        out / "m" / str(L) / f"{i}_{j}.webp", "WEBP", quality=95, method=WEBP_METHOD, exact=True)
                    index["mask"].setdefault(str(L), {})[f"{i}_{j}"] = 1
        if L > BLOCK_L:
            f = a.astype(np.uint16)
            a = ((f[0::2, 0::2] + f[1::2, 0::2] + f[0::2, 1::2] + f[1::2, 1::2] + 2) // 4).astype(np.uint8)
            allowed = (allowed[0::2, 0::2] + allowed[1::2, 0::2] + allowed[0::2, 1::2] + allowed[1::2, 1::2]) / 4
            mf = (mf[0::2, 0::2] + mf[1::2, 0::2] + mf[0::2, 1::2] + mf[1::2, 1::2]) / 4
            m //= 2
    # level-10 pixels of the block (256 x 256, no margin), raw RGBN, for the coarser levels
    return (i9, j9), index, np.ascontiguousarray(a[m:m + 256, m:m + 256]), coverage, px11
