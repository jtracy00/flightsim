"""True colour (WORKPLAN 13.6): the aerial photos matched to calibrated satellite reflectance.

NAIP is flown state by state, year by year, each contractor with their own tone curve, haze and vignetting: Maryland came
out dull grey-green beside a bright tan and turquoise Virginia, flight strips showed over water, and the bay had black
holes where nobody flew. Landsat 8/9 Collection 2 Level 2 (USGS, public domain) is surface reflectance: the same colour
means the same thing on every date and everywhere. This module makes

    cache/<r>/ls_<ring>.npz       a cloud-free composite of the flight's season: linear reflectance (RGB) and water,
                                  40 m cells under the 10 m ring, 160 m under the 40 m ring
    cache/<r>/truecolour_<ring>.npz   the gain per band that takes the dehazed photo to K x reflectance, on 80 m
                                  (320 m) cells. A wide median of the ratio: it follows flight and state borders, which are
                                  sharp, and ignores fields, clouds' shadows and houses that changed between the two

webtiles.tiles and imagery._bake_block multiply it in after the haze correction. Open water takes the satellite's colour
outright (the photo keeps what stands out of it: boats, wakes, piers)."""
from __future__ import annotations

import io
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from . import net, surround

STAC = "https://planetarycomputer.microsoft.com/api/stac/v1/search"
CROP = "https://planetarycomputer.microsoft.com/api/data/v1/item/crop"
K = 1.8                      # tile value (linear) per unit of reflectance: keeps the overall brightness the looks were tuned to
SCENES = 6                   # per path/row, the clearest
CELL = {10: 40.0, 40: 160.0}  # composite cell for a ring's pixel size
G_MIN, G_MAX = 0.4, 2.5
FAR_W = 0.59                 # satellite's share on far land: 0.6 (see apply)


def scenes(r, half: float, months: set[int], year: int) -> list[dict]:
    from pyproj import Transformer
    tr = Transformer.from_crs(r.epsg, 4326, always_xy=True)
    cx, cy = r.centre
    c = [tr.transform(cx + a * half, cy + b * half) for a in (-1, 0, 1) for b in (-1, 0, 1)]
    bbox = [min(p[0] for p in c), min(p[1] for p in c), max(p[0] for p in c), max(p[1] for p in c)]
    out, body = [], {"collections": ["landsat-c2-l2"], "bbox": bbox, "datetime": f"{year - 3}-01-01/{year + 2}-12-31", "limit": 250,
                     "query": {"eo:cloud_cover": {"lt": 25}, "platform": {"in": ["landsat-8", "landsat-9"]}, "landsat:collection_category": {"eq": "T1"}}}
    for _ in range(12):
        def f():
            q = net.session().post(STAC, json=body, timeout=120)
            q.raise_for_status()
            return q.json()
        j = net.retry(f, 5, "landsat catalogue")
        out += j["features"]
        nx = [l for l in j.get("links", []) if l.get("rel") == "next"]
        if not nx:
            break
        body = nx[0]["body"]
    by: dict[str, list] = {}
    for q in out:
        p = q["properties"]
        if int(p["datetime"][5:7]) in months:
            by.setdefault(p["landsat:wrs_path"] + p["landsat:wrs_row"], []).append(q)
    return [q for qs in by.values() for q in sorted(qs, key=lambda q: q["properties"]["eo:cloud_cover"])[:SCENES]]


def composite(r, ring: str, half: float, res: float, months: set[int], year: int) -> dict:
    """Median of the clear views per cell (over water the darker quartile: less sun glint)."""
    import shapely
    from pyproj import Transformer
    from rasterio.io import MemoryFile
    from shapely.geometry import shape
    from shapely.ops import transform
    cell = CELL[int(res)]
    path = surround.cache_dir(r.slug) / f"ls_{ring}.npz"
    want = f"{sorted(months)} {year} {SCENES}b"
    if path.exists():
        z = np.load(path)
        if str(z["key"]) == want:
            return {"rgb": z["rgb"], "water": z["water"], "n": z["n"], "cell": cell, "half": half}
    n = int(round(2 * half / cell))
    cx, cy = r.centre
    sc = scenes(r, half, months, year)
    tr = Transformer.from_crs(4326, r.epsg, always_xy=True)
    t0 = time.time()
    B = 512                                                      # a crop per scene and 512-cell block
    jobs: dict[tuple, list] = {}
    for q in sc:
        g = transform(tr.transform, shape(q["geometry"])).buffer(-3000)
        for j in range(0, n, B):
            for i in range(0, n, B):
                b = shapely.box(cx - half + i * cell, cy + half - (j + B) * cell, cx - half + (i + B) * cell, cy + half - j * cell)
                if g.intersection(b).area > 0.02 * b.area:
                    jobs.setdefault((j, i), []).append(q)
    # neighbouring paths see the same block: the clearest few there are plenty
    for k, v in jobs.items():
        rank, seen = {}, {}
        for q in sorted(v, key=lambda q: q["properties"]["eo:cloud_cover"]):   # every path and row there gets its share
            pr = q["properties"]["landsat:wrs_path"] + q["properties"]["landsat:wrs_row"]
            rank[q["id"]] = seen[pr] = seen.get(pr, -1) + 1
        per = max(3, min(SCENES, 9 // len(seen)))
        jobs[k] = [q for q in v if rank[q["id"]] < per]
    print(f"landsat {ring}: {len(sc)} scenes, {sum(map(len, jobs.values()))} crops, {n} x {n} cells of {cell:.0f} m", flush=True)
    rgb, wat, cnt = np.zeros((n, n, 3), np.float32), np.zeros((n, n), np.float32), np.zeros((n, n), np.uint8)
    got = [0, 0]

    def crop(q, j, i):
        x0, y1 = cx - half + i * cell, cy + half - j * cell
        u = f"{CROP}/{x0:.1f},{y1 - B * cell:.1f},{x0 + B * cell:.1f},{y1:.1f}/{B}x{B}.tif"
        p = [("collection", "landsat-c2-l2"), ("item", q["id"]), *[("assets", a) for a in ("red", "green", "blue", "qa_pixel")],
             ("coord_crs", f"EPSG:{r.epsg}"), ("dst_crs", f"EPSG:{r.epsg}"), ("resampling", "nearest")]

        def f():
            a = net.session().get(u, params=p, timeout=300)
            a.raise_for_status()
            return a.content
        try:
            data = net.retry(f, 3, f"landsat {q['id'][-28:]}")
        except Exception as e:  # noqa: BLE001 - one view fewer
            print(f"  {q['id']}: {str(e)[:120]}")
            return None
        got[0] += len(data)
        with MemoryFile(data) as mf, mf.open() as src:
            return src.read([1, 2, 3, 4])

    def block(key):
        j, i = key
        views = [a for a in inner.map(lambda q: crop(q, j, i), jobs[key]) if a is not None]
        if not views:
            return
        A = np.stack(views)                                        # view, band, row, col
        qa = A[:, 3]
        bad = (qa & 0b111111) != 0                                 # fill, dilated cloud, cirrus, cloud, shadow, snow
        ref = A[:, :3].astype(np.float32) * 2.75e-5 - 0.2
        bad |= (ref.min(1) < -0.02) | (ref.max(1) > 0.9)
        ref[np.repeat(bad[:, None], 3, 1)] = np.nan
        w = np.where(bad, np.nan, ((qa >> 7) & 1).astype(np.float32))
        nv = (~bad).sum(0)
        wm = np.nansum(w, 0) / np.maximum(nv, 1)
        ref.sort(0)                                                # (NaN last; np.nanpercentile loops cell by cell)
        nth = lambda k: np.take_along_axis(ref, np.broadcast_to(k[None, None], (1, *ref.shape[1:])), 0)[0]
        med = (nth(np.maximum(nv - 1, 0) // 2) + nth(np.minimum(nv // 2, len(ref) - 1) * (nv > 0))) / 2
        low = nth(np.maximum(nv - 1, 0) // 4)
        v = np.where(wm > 0.5, low, med)
        s = (slice(j, j + B), slice(i, i + B))
        rgb[s] = np.moveaxis(np.nan_to_num(v), 0, -1)
        wat[s] = np.nan_to_num(wm)
        cnt[s] = (~bad).sum(0)
        got[1] += 1
        if got[1] % 8 == 0 or got[1] == len(jobs):
            print(f"  landsat {ring}: {got[1]}/{len(jobs)} blocks, {got[0] / 1e6:.0f} MB, {time.time() - t0:.0f} s", flush=True)
    with ThreadPoolExecutor(16) as inner, ThreadPoolExecutor(3) as outer:
        list(outer.map(block, jobs))
    rgb = np.clip(rgb, 0.002, 1.0) * (cnt > 0)[..., None]
    np.savez_compressed(path, rgb=(rgb * 20000).astype(np.uint16), water=(wat * 255).astype(np.uint8), n=cnt, key=want)
    return composite(r, ring, half, res, months, year)


def _fill(q: np.ndarray, ok: np.ndarray) -> np.ndarray:
    from scipy import ndimage as ndi
    if ok.all() or not ok.any():
        return q
    return q[tuple(ndi.distance_transform_edt(~ok, return_distances=False, return_indices=True))]


def _match(photo: np.ndarray, ref: np.ndarray, ok: np.ndarray, size: int) -> dict:
    """Photo -> satellite over size x size cells, from the cells in ok: g the ratio of the medians per band, m the photo's
    own median brightness (log, after g), b the exponent that takes the photo's spread of brightness to the satellite's
    (contractors' tone curves differ: Virginia 2023 came with 1.5x the contrast of Maryland 2023). Medians keep a
    straight flight border sharp."""
    from scipy import ndimage as ndi
    lum = np.array([0.2126, 0.7152, 0.0722], np.float32)
    lg = lambda z: np.log(np.maximum(z, 1e-3)).astype(np.float32)
    P, R = _fill(lg(photo), ok), _fill(lg(ref), ok)
    lp, lr = _fill(lg(photo @ lum), ok), _fill(lg(ref @ lum), ok)
    med = lambda z: ndi.median_filter(z, size=size, mode="nearest")
    pct = lambda z, q: ndi.percentile_filter(z, q, size=size, mode="nearest")
    with ThreadPoolExecutor(4) as ex:
        g = np.stack(list(ex.map(lambda k: med(R[..., k] - P[..., k]), range(3))), -1)
        g = np.clip(np.exp(g), G_MIN, G_MAX).astype(np.float32)
        lo_p, hi_p, lo_r, hi_r, m = ex.map(lambda f: f(), [lambda: pct(lp, 15), lambda: pct(lp, 85), lambda: pct(lr, 15), lambda: pct(lr, 85), lambda: med(lp)])
    b = np.clip((hi_r - lo_r + 0.15) / (hi_p - lo_p + 0.15), 0.6, 1.1)
    b = ndi.median_filter(b, size=5, mode="nearest").astype(np.float32)
    return {"g": g, "b": b, "m": (m + np.log(g @ lum)).astype(np.float32)}


def season(sel: dict) -> tuple[set[int], int]:
    """The months around the flights' own (leaf-on where possible: an October composite is part summer, part autumn), and their year."""
    ms = {int(str(d)[4:6]) for d in sel["dates"]}
    near = {(m + k - 1) % 12 + 1 for m in ms for k in (-1, 0, 1)}
    return (near & {5, 6, 7, 8, 9}) or near, int(sel["primary"])


def build(r, hz: dict, months: set[int], year: int, only: str | None = None) -> dict:
    """truecolour_<ring>.npz for the region's rings; returns numbers for the stage's stats."""
    import webtiles
    d = surround.cache_dir(r.slug)
    stats = {}
    for ring, half, res in r.world()["colour"]:
        if int(res) not in CELL or only and ring != only:
            continue
        ls = composite(r, ring, half, res, months, year)
        cell = ls["cell"]
        ref = ls["rgb"].astype(np.float32) / 20000 * K
        have = ls["n"] > 0
        meta = json.loads((d / f"colour_{ring}.json").read_text())
        m, k = meta["n"], int(round(cell / res))
        raw = np.memmap(d / f"colour_{ring}.raw", dtype=np.uint8, mode="r", shape=(m, m, 4))
        nc = m // k
        ph, wet = np.zeros((nc, nc, 3), np.float32), np.zeros((nc, nc), np.float32)
        vd = np.zeros((nc, nc), np.float32)
        xs = -half + (np.arange(nc) + 0.5) * cell
        for j in range(0, nc, 256):                                # the photo, dehazed as the bake does, in linear light
            a = np.asarray(raw[j * k:(j + 256) * k])
            h = a.shape[0] // k
            D = webtiles.haze_at(hz, xs[None, :], half - (np.arange(j, j + h) + 0.5)[:, None] * cell).astype(np.float32)
            D = np.repeat(np.repeat(D, k, 0), k, 1)
            lin = webtiles.srgb_to_lin(webtiles.dehaze(a[..., :3], D))
            bl = lambda z: z.reshape(h, k, nc, k, *z.shape[2:]).mean((1, 3))
            ph[j:j + h] = bl(lin)
            wet[j:j + h] = bl(webtiles.water_mask(a))
            vd[j:j + h] = bl((a[..., :3].max(-1) > 0).astype(np.float32))
        water = ls["water"] > 127
        from scipy import ndimage as ndi
        land = have & (vd > 0.99) & ~ndi.binary_dilation(water) & (wet < 0.3)
        # on 2 x 2 cells (Landsat and photo never line up to the pixel)
        h2 = lambda z: z.reshape(nc // 2, 2, nc // 2, 2, *z.shape[2:]).mean((1, 3))
        far = res > 10
        gm = _match(h2(ph), h2(ref), h2(land.astype(np.float32)) > 0.7, 5 if far else 13)
        g = gm["g"]
        lum = np.array([0.2126, 0.7152, 0.0722], np.float32)
        # the photo's own water level (log, after the gain): what is brighter than the water around it is an object
        pw = np.log(np.maximum((ph * np.repeat(np.repeat(g, 2, 0), 2, 1)) @ lum, 1e-4))
        seenw = water & (vd > 0.99)
        gm["l"] = ndi.median_filter(_fill(pw, seenw), size=5, mode="nearest").astype(np.float32)
        before = np.log(np.maximum(h2(ph)[..., 1], 1e-3) / np.maximum(h2(ref)[..., 1], 1e-3))[h2(land.astype(np.float32)) > 0.99]
        # open water: the satellite's colour, where it is water for good (a cell off the shore), gaps filled
        w = ndi.binary_erosion(water | ~have & (vd < 0.5) | (vd < 0.01), iterations=1, border_value=1)
        src = have & ndi.binary_erosion(water, iterations=2)
        if src.any():
            idx = ndi.distance_transform_edt(~src, return_distances=False, return_indices=True)
            wc = ref[tuple(idx)]
            wc = np.stack([ndi.gaussian_filter(ndi.median_filter(wc[..., b], 5), 2.0) for b in range(3)], -1)
            gone = np.clip(ndi.distance_transform_edt(~ndi.binary_closing(have, iterations=3)) / 12, 0, 1)[..., None]
            shore = ndi.distance_transform_edt(ndi.binary_opening(water, iterations=3)) * cell
            deep = ndi.binary_opening(src, iterations=3) & (shore > 6000)
            usual = np.median(ref[deep], 0) if deep.sum() > 500 else np.median(ref[src], 0)
            gone = np.maximum(gone, np.clip((shore - 8000) / 16000, 0, 1)[..., None])
            wc = wc * (1 - gone) + usual * gone                    # past the swath, and far out where thin cloud and glint win: the usual sea
        else:
            wc = np.full_like(ref, 0.03)
        w = ndi.gaussian_filter(w.astype(np.float32), 0.7)
        if far:                                                    # 160 m cells carry the far ring: mostly the satellite's own
            wc = np.where((have & ~water)[..., None], ref, wc)
            gm["l"] = np.where(water, gm["l"], np.repeat(np.repeat(gm["m"], 2, 0), 2, 1))
            w = np.maximum(w, FAR_W * have)
        np.savez(d / f"truecolour_{ring}.npz", **gm, wc=wc.astype(np.float16), w=w.astype(np.float16), half=half, cell=cell)
        stats[ring] = {"seen": round(float(have.mean()), 4), "gain_median": np.median(g.reshape(-1, 3), 0).round(3).tolist(),
                       "log_spread_before": round(float(np.percentile(before, 84) - np.percentile(before, 16)) / 2, 3) if len(before) else None}
        print(f"true colour {ring}: {stats[ring]}", flush=True)
    return stats


def load(slug: str, ring: str) -> dict | None:
    p = surround.cache_dir(slug) / f"truecolour_{ring}.npz"
    if not p.exists():
        return None
    z = np.load(p)
    f = lambda *k: np.concatenate([np.atleast_3d(z[q]) for q in k], -1).astype(np.float32)
    return {"land": f("g", "m", "b"), "sea": f("wc", "w", "l"), "half": float(z["half"]), "cell": float(z["cell"])}


def _at(f: np.ndarray, half: float, cell: float, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Bilinear, on the grid of columns x and rows y (1-D world coordinates)."""
    n = f.shape[0]
    u, v = np.clip((x + half) / cell - 0.5, 0, n - 1.001), np.clip((half - y) / cell - 0.5, 0, n - 1.001)
    i, j = u.astype(int), v.astype(int)
    fu, fv = (u - i).astype(np.float32), (v - j).astype(np.float32)
    e = (None,) * (f.ndim - 2)
    fu, fv = fu[(None, slice(None), *e)], fv[(slice(None), None, *e)]
    a, b = f[j], f[j + 1]
    return (a[:, i] * (1 - fu) + a[:, i + 1] * fu) * (1 - fv) + (b[:, i] * (1 - fu) + b[:, i + 1] * fu) * fv


def at(t: dict, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """(rows, cols, 10): gain RGB, land level, contrast; water RGB, water weight, water level at columns x, rows y."""
    return np.concatenate([_at(t["land"], t["half"], t["cell"] * 2, x, y), _at(t["sea"], t["half"], t["cell"], x, y)], -1).astype(np.float32)


def apply(lin: np.ndarray, T: np.ndarray, void: np.ndarray) -> np.ndarray:
    """Dehazed linear photo -> true colour. void: pixels no photo covers."""
    lum = np.array([0.2126, 0.7152, 0.0722], np.float32)
    o = lin * T[..., :3]
    ly = np.log(np.maximum(o @ lum, 1e-3))
    wc, w = T[..., 5:8], T[..., 8]
    q = np.exp(np.minimum(ly - T[..., 9], 3))
    o = o * np.exp((ly - T[..., 3]) * (T[..., 4] - 1))[..., None]
    keep = np.clip((q - 1.9) / 0.9, 0, 1) * ~void               # boats, wakes, piers, shoals stand out of the water
    s = wc * (1 + 0.35 * np.clip(q - 1, -0.5, 0.9) * ~void)[..., None]
    k = np.clip((w - 0.35) / 0.4, 0, 1) * (1 - keep)
    k = np.where(void, 1.0, k)[..., None]
    return o * (1 - k) + s * k


def correct(rgb: np.ndarray, D: np.ndarray, T: np.ndarray) -> np.ndarray:
    """sRGB uint8 photo, haze offsets and at() values on the same pixels -> true-colour sRGB uint8."""
    from webtiles import DARK_FLOOR, lin_to_srgb, srgb_to_lin
    L = DARK_FLOOR + (srgb_to_lin(rgb) - D) * (1 - DARK_FLOOR) / (1 - D)
    void = rgb.max(-1) <= 5
    if void.any() and (T[..., 8] > 0.9).any():                  # the smeared pixels along a missing quad's edge, over water
        from scipy import ndimage as ndi
        void |= ndi.binary_dilation(ndi.binary_opening(void, iterations=2), iterations=3) & (T[..., 8] > 0.9)
    return lin_to_srgb(apply(np.maximum(L, 0), T, void))
