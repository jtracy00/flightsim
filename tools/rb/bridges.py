"""Bridges from the lidar (WORKPLAN 6.5).

The 3DEP DEM is bare earth and hydro-flattened: where a road crosses a creek, a valley or another road on a bridge,
the deck is removed and the terrain under it is the valley floor (the lidar nDSM here doesn't carry decks either:
bridge returns are classified out). A road can't drive through such a dip: along its centreline the DEM falls far
faster than any road grade. The profile is filled with the smallest envelope that never falls faster than 6 %; where
the envelope stands more than 1 m over the DEM for >= 6 m and > 2.5 m somewhere, that stretch is a span, its deck
straight between the abutments. Culverts keep their embankment in the DEM and aren't found (correctly).

    regions/<r>/bridges.json  {"bridges": [{"cls", "width_m", "pts": [[x, y, z_deck], ...], "clear_m", "len_m"}]}
"""
from __future__ import annotations

import json
import math

import numpy as np

from .spec import Region
from .spec import fspaths as _fsp  # noqa: E402

STEP = 1.0
MIN_CLEAR = 2.5      # m between deck and bare earth somewhere on the span
MIN_LEN, MAX_LEN = 8.0, 600.0


class _Dem:
    def __init__(self, slug):
        m = json.loads((_fsp.CACHE / slug / "height_region.json").read_text())
        self.n, self.sp, self.half = m["n"], m["spacing"], m["half"]
        self.a = np.memmap(_fsp.CACHE / slug / "height_region.raw", dtype=np.float32, mode="r", shape=(self.n, self.n))

    def at(self, x, y):
        c = (x + self.half) / self.sp
        r = (self.half - y) / self.sp
        c0, r0 = int(np.floor(c)), int(np.floor(r))
        if not (0 <= c0 < self.n - 1 and 0 <= r0 < self.n - 1):
            return float("nan")
        fx, fy = c - c0, r - r0
        q = self.a[r0:r0 + 2, c0:c0 + 2]
        return float(q[0, 0] * (1 - fx) * (1 - fy) + q[0, 1] * fx * (1 - fy) + q[1, 0] * (1 - fx) * fy + q[1, 1] * fx * fy)


def _stations(pts: np.ndarray):
    seg = np.hypot(*np.diff(pts, axis=0).T)
    cum = np.concatenate([[0], np.cumsum(seg)])
    st = np.arange(0, cum[-1], STEP)
    return st, np.stack([np.interp(st, cum, pts[:, 0]), np.interp(st, cum, pts[:, 1])], 1)


GRADE = 0.06        # steepest road grade the envelope allows (AASHTO arterials ~6 %, locals up to ~12 % over short runs)


def _envelope(g: np.ndarray, G: float = GRADE) -> np.ndarray:
    """Smallest profile >= g that never falls faster than G per metre: fills dips a road can't drive through."""
    f = g.copy()
    for i in range(1, len(f)):
        f[i] = max(f[i], f[i - 1] - G * STEP)
    for i in range(len(f) - 2, -1, -1):
        f[i] = max(f[i], f[i + 1] - G * STEP)
    return f


def _paved(slug: str, xy: np.ndarray) -> float:
    """Mean asphalt + concrete weight of the level-11 material mask (1.25 m) at the points."""
    from .features import Mosaic
    x0, y0 = xy.min(0) - 4
    x1, y1 = xy.max(0) + 4
    m = Mosaic(slug, "m", 11, float(x0), float(y0), float(x1), float(y1), mode="RGBA")
    v = m.sample(xy[:, 0], xy[:, 1]) / 255.0
    return float(np.mean(np.minimum(1.0, v[:, 0] + v[:, 1])))


def find(r: Region) -> list[dict]:
    import region as reg
    dem = _Dem(r.slug)
    seen, out = set(), []
    for f in sorted((reg.region_dir(r.slug) / "r").glob("*.json")):
        for rec in json.loads(f.read_text())["r"]:
            key = tuple(round(v, 1) for v in rec[2:6])
            if key in seen:
                continue
            seen.add(key)
            cls, width = int(rec[0]), float(rec[1])
            pts = np.array(rec[2:], float).reshape(-1, 2)
            if len(pts) < 2:
                continue
            st, xy = _stations(pts)
            if len(st) < 12:
                continue
            g = np.array([dem.at(x, y) for x, y in xy])
            if np.isnan(g).any():
                continue
            env = _envelope(g)
            gap = env - g
            under = gap > 1.0
            k = 0
            while k < len(st):
                if not under[k]:
                    k += 1
                    continue
                e = k
                while e + 1 < len(st) and under[e + 1]:
                    e += 1
                a, b = k, e
                k = e + 1
                if a == 0 or b == len(st) - 1:
                    continue                          # an end of the record: its other half is another record
                L = st[b] - st[a]
                clear = float(gap[a:b + 1].max())
                if L < 6 or L > MAX_LEN or clear < MIN_CLEAR:
                    continue
                # abutments: where the deck was cut out the ground falls away near-vertically (>= 1.5 m within 4 m)
                # at both ends; a road descending a steep valley side has no such wall
                def wall(i0, dirn):
                    for i in range(i0, i0 + dirn * 12, dirn):
                        j = i + dirn * 4
                        if 0 <= j < len(g) and 0 <= i < len(g) and g[i] - g[j] >= 1.5:
                            return True
                    return False
                if not (wall(a - 1, 1) and wall(b + 1, -1)):
                    continue
                # the deck: straight between the abutments (the envelope's ends), clamped above the envelope
                za, zb = g[a - 1], g[b + 1]
                s = st[a - 1:b + 2]
                deck = za + (zb - za) * (s - s[0]) / max(s[-1] - s[0], 1)
                if float(np.max(deck - g[a - 1:b + 2])) < MIN_CLEAR:
                    continue
                # the photo sees the deck from above: paved (asphalt or concrete material) along the span, not water
                # (a road TIGER drew over a shoreline dips into the water but has no deck in the photo)
                if _paved(r.slug, xy[a:b + 1]) < 0.35:
                    continue
                q = np.concatenate([xy[a - 1:b + 2], deck[:, None]], 1)
                keep = sorted(set([0] + list(range(5, len(q) - 1, 5)) + [len(q) - 1]))
                out.append({"cls": cls, "width_m": round(width, 1), "pts": [[round(float(v), 2) for v in q[i]] for i in keep],
                            "clear_m": round(float(np.max(deck - g[a - 1:b + 2])), 1), "len_m": round(float(s[-1] - s[0]), 1)})
    return out


def find_low(r: Region) -> list[dict]:
    """Low road bridges over open water that `find` leaves out (over 600 m long, or under 2.5 m clear): a road that runs 60 m
    and more over levelled water (tools/flatwater.py), dry at both ends, with the road there in the photo. A tunnel is not."""
    import flatwater

    import region as reg
    from .night import _seen
    if flatwater.mask(r.slug) is None:
        return []
    dem = _Dem(r.slug)
    seen, out = set(), []
    for f in sorted((reg.region_dir(r.slug) / "r").glob("*_*.json")):
        for rec in json.loads(f.read_text())["r"]:
            key = tuple(round(v, 1) for v in rec[2:6])
            pts = np.array(rec[2:], float).reshape(-1, 2)
            if key in seen or rec[0] > 6 or len(pts) < 2:
                continue
            seen.add(key)
            st, xy = _stations(pts)
            i = np.flatnonzero(flatwater.at(r.slug, xy[:, 0], xy[:, 1])) if len(xy) else np.zeros(0, int)
            if len(i) < 60:
                continue
            for run in np.split(i, np.flatnonzero(np.diff(i) > 25) + 1):          # (an islet under it splits nothing)
                a, b = run[0] - 6, run[-1] + 6                                   # 6 m onto the bank
                if len(run) < 60 or a < 0 or b >= len(xy) or not _seen(r.slug, xy[run][::5]):
                    continue
                g = np.array([dem.at(x, y) for x, y in xy[a:b + 1]])
                w = float(np.nanmedian(g[6:-6]))
                deck = np.linspace(max(g[0], w + 1.5), max(g[-1], w + 1.5), len(g))
                keep = sorted(set(range(0, len(g) - 1, 5)) | {len(g) - 1})
                out.append({"cls": int(rec[0]), "width_m": round(float(rec[1]), 1), "clear_m": round(float(np.max(deck - g)), 1), "len_m": float(len(g) - 1),
                            "pts": [[round(float(v), 2) for v in (*xy[a + k], deck[k])] for k in keep]})
    return out


# ---- long bridges over water, traced through the lidar (WORKPLAN 13.10)
CELL = 2.0
DEBUG = False
SEED_H = 8.0         # m over the water before a road's returns are a deck and not a pier or a barge
HALF_X = 46.0        # m either side a cross-section looks


def _surface(r: Region):
    """Heights above ground (nDSM) over the region at CELL, mapped water, and the roads' corridors."""
    import rasterio
    from PIL import Image, ImageDraw
    from rasterio.enums import Resampling

    import region as reg
    d = reg.region_dir(r.slug)
    m = reg.load(r.slug)
    wi = m.get("water_info") or {}
    if not wi.get("nhd_file") or not (d / wi["nhd_file"]).exists():
        return None
    fs = sorted((_fsp.CACHE / r.slug / "lidar").glob("*_ndsm.tif"))
    if not fs:
        return None
    ox, oy = m["centre_utm"]
    bs = []
    for f in fs:
        with rasterio.open(f) as t:
            bs.append(t.bounds)
    x0, y1 = min(b.left for b in bs) - ox, max(b.top for b in bs) - oy
    nx, ny = int((max(b.right for b in bs) - ox - x0) / CELL), int((y1 - (min(b.bottom for b in bs) - oy)) / CELL)
    H = np.full((ny, nx), -1, np.int16)                       # decimetres
    for f, b in zip(fs, bs):
        with rasterio.open(f) as t:
            h, w = int((b.top - b.bottom) / CELL), int((b.right - b.left) / CELL)
            a = t.read(1, out_shape=(h, w), resampling=Resampling.average, masked=True).filled(-0.1)
        r0, c0 = int(round((y1 - (b.top - oy)) / CELL)), int(round((b.left - ox - x0) / CELL))
        H[r0:r0 + h, c0:c0 + w] = np.clip(a[:ny - r0, :nx - c0] * 10, -1, 32000)
    Image.MAX_IMAGE_PIXELS = None
    W = np.asarray(Image.open(d / wi["nhd_file"]).convert("L"))
    half, px = wi["half_m"], wi["nhd_px_m"]
    cc = np.clip(((x0 + (np.arange(nx) + 0.5) * CELL + half) / px).astype(int), 0, W.shape[1] - 1)
    rr = np.clip(((half - y1 + (np.arange(ny) + 0.5) * CELL) / px).astype(int), 0, W.shape[0] - 1)
    water = W[rr][:, cc] > 127
    im = Image.new("L", (nx, ny), 0)
    dr = ImageDraw.Draw(im)
    for f in (d / "r").glob("*.json"):
        for rec in json.loads(f.read_text())["r"]:
            p = np.array(rec[2:], float).reshape(-1, 2)
            if int(rec[0]) <= 3 and len(p) > 1:
                dr.line([((x - x0) / CELL, (y1 - y) / CELL) for x, y in p], fill=1, width=max(3, int((float(rec[1]) + 12) / CELL)))
    return H, water, np.asarray(im, bool), x0, y1


def _track(z, c, u, zc, w0):
    """Walk a deck from c along u in 5 m steps; z(xy) gives the lidar surface and the ground under it."""
    s = np.arange(-HALF_X, HALF_X + 0.1, CELL)
    top = lambda v, z0: float(np.nanpercentile(v, 95)) if np.isfinite(v).any() else z0
    out, miss, c, u = [], 0, np.array(c, float), np.array(u, float)
    for _ in range(1200):
        c = c + u * 5
        n = np.array([-u[1], u[0]])
        a, g = z(c[None] + s[:, None] * n[None])
        if np.isnan(a).all():
            break
        side = np.abs(s) < w0 / 2 + 3
        near = np.abs(a - zc) < 9                             # rails, trusses and cables stand over the road
        near &= side
        if near.sum() * CELL < 0.4 * w0:                      # a tower's legs, a gap in the returns, or the end
            miss += 1
            if miss > 8:
                out = out[:-8]
                break
            out.append([*c, zc, 0.0, float(np.nanmedian(g)), top(a[side], zc)])
            continue
        miss = 0
        zm = float(np.percentile(a[near], 20))
        zc += float(np.clip(zm - zc, -0.45, 0.45))            # 9 %: no road is steeper
        lo = hi = int(np.argmin(np.where(near, np.abs(s), 1e9)))
        while lo > 0 and a[lo - 1] > zc - 4:
            lo -= 1
        while hi < len(s) - 1 and a[hi + 1] > zc - 4:
            hi += 1
        width = (hi - lo + 1) * CELL
        if width < 1.35 * w0:                                 # wider: a building or a second deck beside it, hold course
            off = float((s[lo] + s[hi]) / 2)
            u = u + n * np.clip(off * 0.012, -0.03, 0.03)
            u /= np.hypot(*u)
            c = c + n * np.clip(off, -1.0, 1.0)
        gr = float(np.nanmedian(g))
        out.append([*c, zc, width if width < 1.35 * w0 else 0.0, gr, top(a[side], zc)])
        if zc - gr < 3.0:
            break
    return out


def find_long(r: Region) -> list[dict]:
    """Roads on tall decks over mapped water. Lidar sees the deck as a solid block, and buildings_tiles.py drew it as
    one: East River bridges came out as 40 m apartment blocks across the river."""
    from scipy import ndimage
    q = _surface(r)
    if q is None:
        return []
    H, water, road, x0, y1 = q
    dem = _Dem(r.slug)
    ny, nx = H.shape

    def z(xy):
        c, k = ((xy[:, 0] - x0) / CELL).astype(int), ((y1 - xy[:, 1]) / CELL).astype(int)
        ok = (c >= 0) & (k >= 0) & (c < nx) & (k < ny)
        h = np.where(ok, H[np.clip(k, 0, ny - 1), np.clip(c, 0, nx - 1)] / 10.0, np.nan)
        g = np.array([dem.at(a, b) for a, b in xy])
        return np.where(h < 0, np.nan, h) + g, g

    lab, n = ndimage.label(ndimage.binary_closing((H > SEED_H * 10) & water & road, iterations=3))
    out: list = []
    for k, box in enumerate(ndimage.find_objects(lab), 1):
        rc = np.argwhere(lab[box] == k) + [box[0].start, box[1].start]
        if len(rc) * CELL ** 2 < 600:
            continue
        xy = np.stack([x0 + (rc[:, 1] + 0.5) * CELL, y1 - (rc[:, 0] + 0.5) * CELL], 1)
        c = xy.mean(0)
        ev, vec = np.linalg.eigh(np.cov((xy - c).T))
        u = vec[:, 1]
        t = (xy - c) @ u
        L = float(np.ptp(t))
        w0 = len(rc) * CELL ** 2 / max(L, 1)
        if DEBUG:
            print("seed", c.round(), "L", round(L), "w", round(w0, 1))
        if L < 60 or L < 2.0 * w0 or not 6 <= w0 <= 60:
            continue
        # a trace can lose the deck at a tower, by where it starts and how wide it takes the deck to be (another shoreline moved
        # the seed, and the Williamsburg Bridge ended at its towers): the longest of nine stands
        P = np.zeros((0, 6))
        for f in (0.0, -0.25, 0.25):
            near = xy[np.abs(t - f * L) < 15]
            if not len(near):
                continue
            c0, zc = near.mean(0), float(np.nanpercentile(z(near)[0], 20))
            for w in (w0, 0.85 * w0, 1.15 * w0):
                q = _track(z, c0, -u, zc, w)[::-1] + _track(z, c0, u, zc, w)
                if len(q) > 1.05 * len(P):
                    P = np.array(q)
        if len(P) < 20:
            continue
        # a road runs straight or in long curves and grades: 5 m stations smoothed over ~90 and ~60 m, about the
        # chord from end to end so the ends stay put
        q = np.linspace(0, 1, len(P))[:, None]
        ch = P[0, :3] * (1 - q) + P[-1, :3] * q
        dv = P[:, :3] - ch
        P[:, :2] = ch[:, :2] + ndimage.gaussian_filter1d(dv[:, :2], 18, axis=0, mode="mirror")
        P[:, 2] = ch[:, 2] + ndimage.gaussian_filter1d(dv[:, 2], 12, mode="mirror")
        ws = P[:, 3][P[:, 3] > 0]
        width = float(np.percentile(ws, 75)) if len(ws) else w0
        # towers of a suspension bridge: the lidar caught the main cables, so the surface rises to a peak at each
        # tower, 25 m and more over the deck, in or beside the water
        over = P[:, 5] - P[:, 2]
        cc, kk = np.clip(((P[:, 0] - x0) / CELL).astype(int), 0, nx - 1), np.clip(((y1 - P[:, 1]) / CELL).astype(int), 0, ny - 1)
        wet = ndimage.binary_dilation(water[kk, cc], iterations=10)
        towers = []
        for i in np.flatnonzero((over > 25) & wet & (over >= ndimage.maximum_filter1d(over, 61))):
            if towers and i - towers[-1][0] < 30:
                continue
            towers.append([int(i), round(float(P[i, 5]), 1)])
        towers = [[*(round(float(v), 1) for v in P[i, :2]), h] for i, h in towers] if len(towers) == 2 else []
        keep = sorted(set(range(0, len(P), 2)) | {len(P) - 1})
        out.append({"cls": 0, "width_m": round(width, 1), "pts": [[round(float(v), 2) for v in P[i, :3]] for i in keep],
                    "clear_m": round(float(np.max(P[:, 2] - P[:, 4])), 1), "len_m": round(len(P) * 5.0, 1), "long": 1, "towers": towers})
    # a bridge seeded from two pieces is traced twice: the longer one stands
    out.sort(key=lambda b: -b["len_m"])
    keep: list = []
    for b in out:
        p = np.array(b["pts"])[:, :2]
        if not any((np.hypot(*(p[:, None] - np.array(o["pts"])[None, :, :2]).transpose(2, 0, 1)).min(1) < o["width_m"] / 2 + 8).mean() > 0.3 for o in keep):
            keep.append(b)
    return keep


def drop_blocks(r: Region, decks: list[dict]) -> int:
    """Take the building parts that are really these decks and towers out of the building tiles."""
    import region as reg
    from shapely import make_valid
    from shapely.geometry import LineString, Polygon
    area = [LineString([p[:2] for p in b["pts"]]).buffer(b["width_m"] / 2 + 5, cap_style="flat") for b in decks]
    n = 0
    for f in (reg.region_dir(r.slug) / "b").glob("*.json"):
        j = json.loads(f.read_text())
        keep = []
        for b in j["b"]:
            if not isinstance(b, list):
                p = make_valid(Polygon(np.array(b["o"], float).reshape(-1, 2)))
                if any(p.intersects(a) and p.intersection(a).area > 0.5 * p.area for a in area):
                    n += 1
                    continue
            keep.append(b)
        if len(keep) < len(j["b"]):
            j["b"] = keep
            f.write_text(json.dumps(j, separators=(",", ":")))
    return n


def st_bridges(r: Region) -> dict:
    import region as reg
    if not any((_fsp.CACHE / r.slug / "lidar").glob("*_ndsm.tif")) or not (_fsp.CACHE / r.slug / "height_region.json").exists():
        return {"skipped": "no lidar or DEM"}
    b, long = find(r), find_long(r)
    for q in find_low(r):
        x, y = q["pts"][len(q["pts"]) // 2][:2]
        if not any(math.hypot(x - p[0], y - p[1]) < 30 for o in b + long for p in o["pts"]):
            b.append(q)
    # a short span found along a road that runs on one of the long decks
    on = [(np.array(q["pts"]), q["width_m"] / 2 + 6) for q in long]
    def ridden(q):
        x, y, h = q["pts"][len(q["pts"]) // 2]
        for p, w in on:
            i = int(np.argmin(np.hypot(p[:, 0] - x, p[:, 1] - y)))
            if math.hypot(p[i, 0] - x, p[i, 1] - y) < w and abs(p[i, 2] - h) < 8:
                return True
        return False
    b = [q for q in b if not ridden(q)] + long
    blocks = drop_blocks(r, long)
    (reg.region_dir(r.slug) / "bridges.json").write_text(json.dumps({"bridges": b}))
    m = reg.load(r.slug)
    m["files_extra"] = sorted(set(m.get("files_extra", [])) | {"bridges.json"})
    reg.save(r.slug, m)
    return {"bridges": len(b), "long": len(long), "blocks_dropped": blocks, "total_m": round(sum(x["len_m"] for x in b)), "max_clear_m": max([x["clear_m"] for x in b], default=0)}
