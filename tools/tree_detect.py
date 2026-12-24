"""Individual trees from the lidar canopy height model (WORKPLAN 4.1).

    tools/.venv/bin/python -I tools/tree_detect.py <slug> [--only i_j,...] [--jobs 4]
    tools/.venv/bin/python -I tools/tree_detect.py <slug> --score       # against the hand labels (label.html)

Per 1,280 m lidar tile (cache/<slug>/lidar/<i>_<j>_chm.tif, 0.5 m):
  1. pit-free CHM (chm.fill: empty cells and returns that fell through the crown take their neighbourhood)
  2. light smoothing (gaussian, 0.5 m)
  3. tree tops: local maxima >= 3 m in a window that grows with height (Popescu & Wynne 2004, deciduous:
     width = 2.51 + 0.00901 h^2 m), keeping the highest top when two sit within 1 m
  4. crowns: marker-controlled watershed on the inverted CHM, each crown limited to cells >= 45 % of its top
Per tree: position, height, crown radius (equal-area) and the radius in 4 directions (N, E, S, W).

Writes regions/<slug>/t/<i>_<j>.bin: uint16 header count, then per tree 10 bytes little-endian:
  x, y  uint16  metres from the tile's SW corner x 50 (2 cm steps)
  h     uint8   height, 0.25 m steps (to 63.75 m)
  r     uint8   equal-area crown radius, 0.1 m steps
  rN rE rS rW   uint8 x 4, crown extent from the top in each direction, 0.1 m steps
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import fspaths as _fsp  # noqa: E402  (FS_CACHE / FS_REGIONS)

import numpy as np
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parent))
import chm as chmlib  # noqa: E402
import flatwater  # noqa: E402
import tree_exclude as exclude  # noqa: E402
import bldg  # noqa: E402

ROOT_DIR = Path(__file__).resolve().parents[1]
ROOT = 655360.0
S9 = ROOT / 2 ** 9
RES = 0.5
MIN_H = 3.0
CROWN_FRAC = 0.45
WINDOWS = (3, 5, 7, 9, 11, 13, 15, 17, 21, 25)             # max-filter sizes (cells)
REC = np.dtype([("x", "<u2"), ("y", "<u2"), ("h", "u1"), ("r", "u1"), ("rn", "u1"), ("re", "u1"), ("rs", "u1"), ("rw", "u1")])


# Detector settings. DEFAULT ("d", picked by eye 2026-12-17) is written to t/; the others are look-dev variants (t_<name>/, shown
# in the sim with ?treeset=t_<name>), compared side by side on 2026-12-17.
#   sigma   smoothing of the CHM (cells of 0.5 m)        win     local-maximum window = w0 + wk * h metres
#   dip     merge neighbours whose dip < max(dm, df * h)  near    ... and whose tops are closer than d0 + dk * h m
PRESETS = {
    "a": {"sigma": 0.75, "win": (1.0, 0.10), "dip": (0.6, 0.03), "near": (0.8, 0.08), "label": "more, smaller crowns"},
    "b": {"sigma": 1.0, "win": (1.5, 0.15), "dip": (1.0, 0.05), "near": (1.0, 0.12), "label": "balanced"},
    "c": {"sigma": 2.0, "win": (2.0, 0.20), "dip": (2.0, 0.10), "near": (1.5, 0.20), "label": "fewer, whole crowns"},
    # by context: closed canopy uses b, open ground (lone and yard trees) c, blended by canopy closure
    "d": {"closed": "b", "open": "c", "label": "by context: b in forest, c in the open"},
}
DEFAULT = "d"
P = PRESETS[DEFAULT]


def use(variant: str) -> None:
    global P
    P = PRESETS[variant]


def out_dir(slug: str, variant: str) -> Path:
    return _fsp.REGIONS / slug / ("t" if variant == DEFAULT else f"t_{variant}")


def window_cells(h: np.ndarray, op=0.0) -> np.ndarray:
    """Local-maximum window width in cells for canopy height h (m): about half a crown's width, so neighbouring
    crowns in closed forest keep their own tops (Popescu's open-grown rule gave 10 m windows at 28 m height and
    a third of the crowns); over-split crowns are merged afterwards by the dip between them."""
    w = (param("win", 0, op) + param("win", 1, op) * h) / RES
    return np.clip(np.round(w), 3, WINDOWS[-1])


def openness(h: np.ndarray) -> np.ndarray:
    """0 inside closed canopy, 1 for a tree standing in the open: canopy cover (CHM > 2 m) within ~15 m."""
    cover = ndimage.uniform_filter((h > 2.0).astype(np.float32), 31)
    t = np.clip((0.9 - cover) / 0.4, 0, 1)
    return t * t * (3 - 2 * t)


def param(name: str, k: int | None, op: np.ndarray | float):
    """A preset value, blended between the closed and open presets for a context variant."""
    if "closed" not in P:
        v = P[name]
        return v if k is None else v[k]
    a, b = PRESETS[P["closed"]][name], PRESETS[P["open"]][name]
    if k is not None:
        a, b = a[k], b[k]
    return a + (b - a) * op


GAP_CELL = 10                                    # cells of 0.5 m: one gap tree per 5 m cell
GAP_FILL = 0.35                                  # share of the cell that is canopy no drawn crown covers
GAP_H = 2.5                                      # m, smoothed CHM
GAP_ON = os.environ.get("FILL_GAPS", "1") == "1"  # 4.2; FILL_GAPS=0 for the detector alone


def drawn(shape: tuple, rows: np.ndarray, cols: np.ndarray, rad: np.ndarray) -> np.ndarray:
    """Cells inside the crown discs the sim draws (radius in cells), row 0 north."""
    m = np.zeros(shape, bool)
    for r0, c0, R in zip(rows, cols, rad):
        k = int(math.ceil(R))
        a0, a1, b0, b1 = max(r0 - k, 0), min(r0 + k + 1, shape[0]), max(c0 - k, 0), min(c0 + k + 1, shape[1])
        if a0 >= a1 or b0 >= b1:
            continue
        yy, xx = np.ogrid[a0 - r0:a1 - r0, b0 - c0:b1 - c0]
        m[a0:a1, b0:b1] |= yy * yy + xx * xx <= R * R
    return m


def gap_trees(big: np.ndarray, B: int, n: int, rows: np.ndarray, cols: np.ndarray, cr: np.ndarray, bad: np.ndarray,
              veg: np.ndarray | None, key: str) -> np.ndarray:
    """4.2: trees where the lidar has canopy (>= MIN_H) that none of the detected crowns, drawn as the sim draws them
    (1.15 x the mean N/E/S/W extent, src/scatter_worker.ts), covers. Mostly young dense stands, whose tops the
    detector merges, and understorey trees beside a big crown. One tree per 5 m cell that is >= 35 % such canopy
    (smoothed CHM >= 2.5 m), after an opening that drops fringes narrower than ~2 m. Same record as the trees."""
    rad = 1.15 * cr[:, 1:5].mean(axis=1) / RES
    cov = drawn(big.shape, rows, cols, rad)
    # the smoothed CHM: young stands 3-6 m tall are pitted at 0.5 m and a raw threshold leaves only fragments
    sm = ndimage.gaussian_filter(big, 1.0)
    m = (sm >= GAP_H) & ~cov & ~bad
    m = ndimage.binary_opening(m, iterations=2)[B:B + n, B:B + n]
    if veg is not None:
        ix = np.clip((np.arange(n) * RES / 1.25).astype(int), 0, veg.shape[0] - 1)
        m &= veg[np.ix_(ix, ix)] >= VEG_MIN
    core = sm[B:B + n, B:B + n]
    k = GAP_CELL
    nc = n // k
    mc = m[:nc * k, :nc * k].reshape(nc, k, nc, k)
    frac = mc.mean((1, 3))
    rows_, cols_ = np.nonzero(frac >= GAP_FILL)
    if not len(rows_):
        return np.zeros(0, REC)
    hc = np.where(mc, core[:nc * k, :nc * k].reshape(nc, k, nc, k), -1.0)
    blk = hc[rows_, :, cols_, :].reshape(len(rows_), -1)
    h90 = np.nanpercentile(np.where(blk >= 0, blk, np.nan), 90, axis=1)
    top = blk.argmax(axis=1)                       # the trunk under the cell's highest uncovered canopy
    rr, cc = rows_ * k + top // k, cols_ * k + top % k
    x = (cc + 0.5) * RES
    y = n * RES - (rr + 0.5) * RES
    r = np.clip(np.sqrt(frac[rows_, cols_] * (k * RES) ** 2 / np.pi) * 1.1, 1.3, 3.0)
    rec = np.zeros(len(rows_), REC)
    rec["x"], rec["y"] = np.round(np.clip(x, 0, S9 - 0.01) * 50), np.round(np.clip(y, 0, S9 - 0.01) * 50)
    rec["h"] = np.clip(np.round(h90 / 0.25), 1, 255)
    rec["r"] = np.clip(np.round(r / 0.1), 1, 255)
    re_ = np.clip(np.round(r / 1.15 / 0.1), 1, 255)     # the sim draws 1.15 x the mean extent
    for f in ("rn", "re", "rs", "rw"):
        rec[f] = re_
    return rec


def detect(h: np.ndarray) -> dict:
    """Trees in a CHM array (row 0 north, RES m cells). Returns arrays in cell coordinates."""
    op = openness(h) if "closed" in P else 0.0
    if "closed" in P:
        s0, s1 = PRESETS[P["closed"]]["sigma"], PRESETS[P["open"]]["sigma"]
        hs = ndimage.gaussian_filter(h, s0) * (1 - op) + ndimage.gaussian_filter(h, s1) * op
    else:
        hs = ndimage.gaussian_filter(h, P["sigma"])
    want = window_cells(hs, op)
    top = np.zeros(h.shape, bool)
    for w in WINDOWS:
        sel = (want <= w) & (want > (WINDOWS[WINDOWS.index(w) - 1] if w != WINDOWS[0] else 0))
        if not sel.any():
            continue
        top |= sel & (hs >= ndimage.maximum_filter(hs, size=w)) & (hs >= MIN_H)
    # plateaus (equal neighbours) give several tops: keep one per connected group
    lab, n = ndimage.label(top, np.ones((3, 3), bool))
    if n == 0:
        return {"row": np.zeros(0, int), "col": np.zeros(0, int), "h": np.zeros(0), "labels": np.zeros(h.shape, np.int32),
                "n": 0, "rough": np.zeros(0)}
    pos = np.array(ndimage.center_of_mass(top, lab, range(1, n + 1)))
    rr, cc = np.round(pos[:, 0]).astype(int), np.round(pos[:, 1]).astype(int)
    markers = np.zeros(h.shape, np.int32)
    markers[rr, cc] = np.arange(1, n + 1)
    # watershed on the inverted, smoothed CHM; background marker on open ground
    inv = (np.clip(hs.max() - hs, 0, 655) * 100).astype(np.uint16)
    ground = hs < 2.0
    mk = markers.copy()
    mk[ground & (mk == 0)] = n + 1
    ws = ndimage.watershed_ift(inv, mk)
    ws[ws == n + 1] = 0
    opt = op[rr, cc] if isinstance(op, np.ndarray) else np.zeros(len(rr))
    ws, keep = merge_shallow(ws, hs, hs[rr, cc], rr, cc, opt)
    rr, cc = rr[keep], cc[keep]
    top_h = np.concatenate([[0.0], hs[rr, cc]])
    ws[hs < CROWN_FRAC * top_h[ws]] = 0
    # roughness: crowns are rough at 0.5 m, roof planes smooth (older lidar leaves roofs unclassified and
    # footprints can be undersized): median over the crown of the 5 x 5 median |laplacian| of the CHM
    rough = ndimage.median_filter(np.abs(ndimage.laplace(h)), 5)
    nn = len(rr)
    rmed = np.asarray(ndimage.median(rough, ws, np.arange(1, nn + 1))) if nn else np.zeros(0)
    return {"row": rr, "col": cc, "h": hs[rr, cc], "labels": ws, "n": nn, "rough": np.nan_to_num(rmed, nan=0.0)}




def merge_shallow(ws: np.ndarray, hs: np.ndarray, top: np.ndarray, rr: np.ndarray, cc: np.ndarray,
                  opt: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Merge neighbouring crowns whose boundary is barely lower than the smaller top (two branches of one crown,
    not two trees): dip = smaller top - highest saddle on the shared boundary < max(DIP_M, DIP_FRAC x top), and
    the tops closer than MERGE_D(h) (closed-canopy neighbours also meet with shallow dips, but further apart).
    Returns relabelled crowns 1..m (in the order of the kept tops) and the mask of kept tops."""
    n = len(top)
    sad = {}
    for a, b, ha, hb in ((ws[:, :-1], ws[:, 1:], hs[:, :-1], hs[:, 1:]), (ws[:-1], ws[1:], hs[:-1], hs[1:])):
        m = (a != b) & (a > 0) & (b > 0)
        la, lb, v = a[m], b[m], np.minimum(ha[m], hb[m])
        lo, hi = np.minimum(la, lb).astype(np.int64), np.maximum(la, lb).astype(np.int64)
        code = lo * (n + 2) + hi
        order = np.argsort(code)
        code, v = code[order], v[order]
        if len(code):
            u, start = np.unique(code, return_index=True)
            mx = np.maximum.reduceat(v, start)
            for c, x in zip(u, mx):
                if x > sad.get(c, -1):
                    sad[c] = x
    parent = np.arange(n + 1)

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    t = np.concatenate([[0.0], top])
    # strongest connections first, so chains merge toward the highest top
    for c, x in sorted(sad.items(), key=lambda kv: -kv[1]):
        a, b = divmod(c, n + 2)
        ra, rb = find(a), find(b)
        if ra == rb:
            continue
        lo = min(t[ra], t[rb])
        dist = math.hypot(float(rr[a - 1] - rr[b - 1]), float(cc[a - 1] - cc[b - 1])) * RES
        o = float(max(opt[a - 1], opt[b - 1]))
        if lo - x < max(param("dip", 0, o), param("dip", 1, o) * lo) and dist < param("near", 0, o) + param("near", 1, o) * lo:
            if t[ra] >= t[rb]:
                parent[rb] = ra
            else:
                parent[ra] = rb
    root = np.array([find(k) for k in range(n + 1)])
    keep = root[1:] == np.arange(1, n + 1)
    new = np.zeros(n + 1, np.int32)
    new[np.nonzero(keep)[0] + 1] = np.arange(1, int(keep.sum()) + 1)
    return new[root][ws], keep


def crowns(d: dict) -> np.ndarray:
    """Equal-area radius and N/E/S/W extents (m) per tree."""
    n = len(d["row"])
    ws = d["labels"]
    area = ndimage.sum(np.ones_like(ws), ws, range(1, n + 1)) * RES * RES
    r = np.sqrt(np.asarray(area) / math.pi)
    out = np.zeros((n, 5), np.float32)
    out[:, 0] = r
    objs = ndimage.find_objects(ws, max_label=n)
    for k, sl in enumerate(objs):
        if sl is None:
            continue
        r0, c0 = d["row"][k], d["col"][k]
        out[k, 1] = (r0 - sl[0].start + 0.5) * RES        # north: rows above the top
        out[k, 2] = (sl[1].stop - c0 - 0.5) * RES         # east
        out[k, 3] = (sl[0].stop - r0 - 0.5) * RES         # south
        out[k, 4] = (c0 - sl[1].start + 0.5) * RES        # west
    return out


def footprints(slug: str, i: int, j: int, B: int, n: int) -> np.ndarray:
    """Building footprints (regions/<slug>/b, world metres) rasterised on the bordered tile, grown by 3 m."""
    from PIL import Image, ImageDraw
    size = n + 2 * B
    img = Image.new("L", (size, size), 0)
    d = ImageDraw.Draw(img)
    ox, oy = -ROOT / 2 + i * S9 - B * RES, -ROOT / 2 + (j + 1) * S9 + B * RES      # west edge, north edge
    px = lambda x, y: ((x - ox) / RES, (oy - y) / RES)
    for dj in (-1, 0, 1):
        for di in (-1, 0, 1):
            f = _fsp.REGIONS / slug / "b" / f"{i + di}_{j + dj}.json"
            if not f.exists():
                continue
            for b in json.loads(f.read_text())["b"]:
                pts = [px(x, y) for x, y in bldg.rec_ring(b)]
                if len(pts) >= 3:
                    d.polygon(pts, fill=255)
    m = np.asarray(img) > 0
    return ndimage.binary_dilation(m, iterations=6)          # 3 m: detected footprints run ~2 m small


VEG_MIN = 0.35
MIN_R = 1.2                                      # m, equal-area crown radius
ROAD_SHIFT_MAX = 4.0                             # m a trunk may move off a road (4.5)
ROUGH_MIN = 1.3                                  # m; roofs 0.45-0.65 (higher where footprints cut them), crowns 2.2+ (p10) on pax


def paved_grid(slug: str, i: int, j: int) -> np.ndarray | None:
    """Asphalt + concrete >= 0.3 at 1.25 m (L11 masks) over lidar tile (i, j), grown by 4 px (5 m); row 0 north.
    Shrubs (4.4) stay off it: cars, traffic, fences and guardrails stand on or beside pavement."""
    from PIL import Image
    n = 1024
    out = np.zeros((n, n), bool)
    for dj in range(4):
        for di in range(4):
            f = _fsp.REGIONS / slug / "m" / "11" / f"{4 * i + di}_{4 * j + dj}.webp"
            if not f.exists():
                continue
            m = np.asarray(Image.open(f).convert("RGBA"))[1:-1, 1:-1].astype(np.float32) / 255.0
            out[(3 - dj) * 256:(4 - dj) * 256, di * 256:(di + 1) * 256] = (m[..., 0] + m[..., 1]) >= 0.3
    return ndimage.binary_dilation(out, iterations=4)          # the mask misses outer lanes by a few metres


def veg_grid(slug: str, i: int, j: int) -> np.ndarray | None:
    """Grass + forest weight at 1.25 m (L11 masks) over lidar tile (i, j), 3 x 3 mean; row 0 north."""
    from PIL import Image
    n = 1024
    out = np.full((n, n), np.nan, np.float32)
    for dj in range(4):
        for di in range(4):
            f = _fsp.REGIONS / slug / "m" / "11" / f"{4 * i + di}_{4 * j + dj}.webp"
            if not f.exists():
                continue
            m = np.asarray(Image.open(f).convert("RGBA"))[1:-1, 1:-1].astype(np.float32) / 255.0
            out[(3 - dj) * 256:(4 - dj) * 256, di * 256:(di + 1) * 256] = m[..., 2] + m[..., 3]
    if np.isnan(out).all():
        return None
    return ndimage.uniform_filter(np.nan_to_num(out, nan=1.0), 3)


# Dry land (6B.3): desert scrub, sagebrush, chaparral, sparse (LANDFIRE palettes, tools/rb/veg_palettes.json). The
# photo's material mask calls olive-brown desert shrubs bare ground, so there the lidar alone decides (luke_dev: the
# CHM has ~200 shrubs a hectare, 0.9 m tall and ~4 m2 at the median; the mask kept 30 plants in 300 ha). Shrubs there
# are discrete plants on bare soil, so each one is recorded (not one per 3 m cell of continuous low growth).
DRY_PALETTES = ("desert_scrub", "sagebrush", "chaparral", "sparse", "salt_desert")
DRY_SHRUB_H = (0.4, 3.0)                         # m: below the tree detector's 3 m tops
DRY_MIN_A = 1.0                                  # m2 after an opening that drops fences and kerbs (lines <= 1 m wide)
DRY_ONE_A = 16.0                                 # m2: a larger blob is a thicket, one shrub per 3 m cell of it


def dry_grid(slug: str, i: int, j: int) -> np.ndarray | None:
    """Dry-land palette cells over lidar tile (i, j) at 1.25 m (forest_type.png, 30 m), row 0 north; None if none."""
    from PIL import Image
    import region as reg
    meta = reg.load(slug)
    ft = meta.get("forest_type")
    if not ft or not (reg.region_dir(slug) / ft["file"]).exists():
        return None
    names = ft.get("palettes", [])
    dry = [k for k, nm in enumerate(names) if nm in DRY_PALETTES]
    if not dry:
        return None
    g = np.asarray(Image.open(reg.region_dir(slug) / ft["file"]).convert("RGB"))[..., 1]
    n = 1024
    x = -ROOT / 2 + i * S9 + (np.arange(n) + 0.5) * 1.25
    y = -ROOT / 2 + (j + 1) * S9 - (np.arange(n) + 0.5) * 1.25
    c = np.clip(((x + ft["half_m"]) / ft["px_m"]).astype(int), 0, g.shape[1] - 1)
    r = np.clip(((ft["half_m"] - y) / ft["px_m"]).astype(int), 0, g.shape[0] - 1)
    out = np.isin(g[np.ix_(r, c)], dry)
    return out if out.any() else None


def dry_shrubs(big: np.ndarray, B: int, n: int, bad: np.ndarray, dry: np.ndarray, key: str,
               paved: np.ndarray | None = None) -> np.ndarray:
    """6B.3: every shrub in dry-land cells, from the raw CHM (0.4-3 m blobs). Same record as the trees: h the
    blob's top, r its equal-area radius; thickets (> DRY_ONE_A) one per 3 m cell, as shrubs() does."""
    raw = big[B:B + n, B:B + n]
    ix = np.clip((np.arange(n) * RES / 1.25).astype(int), 0, dry.shape[0] - 1)
    m = (raw >= DRY_SHRUB_H[0]) & (raw < DRY_SHRUB_H[1]) & ~bad[B:B + n, B:B + n] & dry[np.ix_(ix, ix)]
    m &= ~ndimage.binary_dilation(raw >= DRY_SHRUB_H[1], iterations=2)     # the tree detector's crowns
    if paved is not None:
        m &= ~paved[np.ix_(ix, ix)]
    m = ndimage.binary_opening(m, iterations=1)
    lab, nl = ndimage.label(m)
    if not nl:
        return np.zeros(0, REC)
    idx = np.arange(1, nl + 1)
    area = ndimage.sum(m, lab, idx) * RES * RES
    top = ndimage.maximum(raw, lab, idx)
    com = np.array(ndimage.center_of_mass(m, lab, idx)).reshape(-1, 2)
    one = (area >= DRY_MIN_A) & (area <= DRY_ONE_A)
    xs, ys = (com[one, 1] + 0.5) * RES, n * RES - (com[one, 0] + 0.5) * RES
    hs, rs = top[one], np.sqrt(area[one] / np.pi)
    # thickets: one shrub per 3 m cell that is >= 40 % thicket
    thick = np.isin(lab, idx[area > DRY_ONE_A])
    k = SHRUB_CELL
    nc = n // k
    mc = thick[:nc * k, :nc * k].reshape(nc, k, nc, k)
    frac = mc.mean((1, 3))
    rr, cc = np.nonzero(frac >= SHRUB_FILL)
    if len(rr):
        hc = np.where(mc, raw[:nc * k, :nc * k].reshape(nc, k, nc, k), np.nan)
        th = np.nanmax(hc[rr, :, cc, :].reshape(len(rr), -1), axis=1)
        import zlib
        rng = np.random.default_rng(zlib.crc32(key.encode()) + 7)
        jit = rng.uniform(-0.3, 0.3, (len(rr), 2)) * k * RES
        xs = np.r_[xs, (cc + 0.5) * k * RES + jit[:, 0]]
        ys = np.r_[ys, n * RES - (rr + 0.5) * k * RES + jit[:, 1]]
        hs = np.r_[hs, th]
        rs = np.r_[rs, np.clip(np.sqrt(frac[rr, cc] * (k * RES) ** 2 / np.pi) * 1.15, 0.8, 2.5)]
    rec = np.zeros(len(xs), REC)
    rec["x"], rec["y"] = np.round(np.clip(xs, 0, S9 - 0.01) * 50), np.round(np.clip(ys, 0, S9 - 0.01) * 50)
    rec["h"] = np.clip(np.round(hs / 0.25), 1, 255)
    rr_ = np.clip(np.round(rs / 0.1), 1, 255)
    for f in ("r", "rn", "re", "rs", "rw"):
        rec[f] = rr_
    return rec


SHRUB_H = (0.5, 4.0)                             # m: low growth the tree detector (MIN_H 3 m, crowns >= 1.2 m) leaves out
SHRUB_CELL = 6                                   # cells of 0.5 m: one shrub per 3 m cell that is >= 40 % low growth
SHRUB_FILL = 0.4


def shrubs(big: np.ndarray, B: int, n: int, bad: np.ndarray, veg: np.ndarray | None, key: str,
           paved: np.ndarray | None = None) -> np.ndarray:
    """Understory (4.4): one shrub per 3 m cell where the CHM is 0.5-4 m over vegetation, away from exclusions.
    Same record as the trees; h is the cell's 90th percentile height, r from the low-growth area."""
    raw = big[B:B + n, B:B + n]
    core = ndimage.gaussian_filter(big, 1.0)[B:B + n, B:B + n]
    m = (raw >= SHRUB_H[0]) & (raw < SHRUB_H[1]) & ~bad[B:B + n, B:B + n]
    # fences, guardrails and kerbs are lines one or two cells wide in the raw CHM: an opening by two cells
    # removes anything narrower than ~2.5 m (2026-12-17: tennis-court fences read as rings of shrubs)
    m = ndimage.binary_opening(m, iterations=2)
    if paved is not None:
        ix = np.clip((np.arange(n) * RES / 1.25).astype(int), 0, paved.shape[0] - 1)
        m &= ~paved[np.ix_(ix, ix)]
    if veg is not None:
        v = veg[np.clip((np.arange(n) * RES / 1.25).astype(int), 0, veg.shape[0] - 1)]
        v = v[:, np.clip((np.arange(n) * RES / 1.25).astype(int), 0, veg.shape[1] - 1)]
        m &= v >= VEG_MIN
    k = SHRUB_CELL
    nc = n // k
    mc = m[:nc * k, :nc * k].reshape(nc, k, nc, k)
    frac = mc.mean((1, 3))
    rows, cols = np.nonzero(frac >= SHRUB_FILL)
    if not len(rows):
        return np.zeros(0, REC)
    hc = np.where(mc, core[:nc * k, :nc * k].reshape(nc, k, nc, k), np.nan)
    h90 = np.nanpercentile(hc[rows, :, cols, :].reshape(len(rows), -1), 90, axis=1)
    # a stable seed: hash() of a str changes with every process (PYTHONHASHSEED), so the understory moved on each
    # rebuild (found in WORKPLAN 11.4, comparing builds)
    import zlib
    rng = np.random.default_rng(zlib.crc32(key.encode()))
    jit = rng.uniform(-0.3, 0.3, (len(rows), 2)) * k * RES
    x = (cols + 0.5) * k * RES + jit[:, 0]
    y = n * RES - (rows + 0.5) * k * RES + jit[:, 1]
    r = np.clip(np.sqrt(frac[rows, cols] * (k * RES) ** 2 / np.pi) * 1.15, 0.8, 2.5)
    rec = np.zeros(len(rows), REC)
    rec["x"], rec["y"] = np.round(np.clip(x, 0, S9 - 0.01) * 50), np.round(np.clip(y, 0, S9 - 0.01) * 50)
    rec["h"] = np.clip(np.round(h90 / 0.25), 1, 255)
    rr = np.clip(np.round(r / 0.1), 1, 255)
    for f in ("r", "rn", "re", "rs", "rw"):
        rec[f] = rr
    return rec


ROOFLIKE = 0.55                                  # roof_share at a trunk above which its "crown" is a roof
MIN_KEEP_R = 1.0                                 # m: a crown squeezed smaller than this beside a wall goes
WALL_SHIFT_MAX = 2.0                             # m a trunk may move away from a wall


def roof_heights(slug: str, i: int, j: int, B: int, n: int) -> np.ndarray:
    """Height (m) of the drawn buildings on the bordered 0.5 m tile, 0 outside them"""
    from PIL import Image, ImageDraw
    size = n + 2 * B
    img = Image.new("F", (size, size), 0)
    d = ImageDraw.Draw(img)
    ox, oy = -ROOT / 2 + i * S9 - B * RES, -ROOT / 2 + (j + 1) * S9 + B * RES
    recs = []
    for dj in (-1, 0, 1):
        for di in (-1, 0, 1):
            f = _fsp.REGIONS / slug / "b" / f"{i + di}_{j + dj}.json"
            if f.exists():
                for b in json.loads(f.read_text())["b"]:
                    recs.append((float(b["e"] if isinstance(b, dict) else b[1]), bldg.rec_ring(b)))
    for e, ring in sorted(recs, key=lambda q: q[0]):              # the highest part wins
        pts = [((x - ox) / RES, (oy - y) / RES) for x, y in ring]
        if len(pts) >= 3 and max(p[0] for p in pts) > 0 and min(p[0] for p in pts) < size:
            d.polygon(pts, fill=e)
    return np.asarray(img)


def roof_like(slug: str, i: int, j: int, B: int, n: int) -> np.ndarray | None:
    """buildings_tiles.roof_share on the bordered 0.5 m tile"""
    import buildings_tiles as bt
    lid = _fsp.CACHE / slug / "lidar"
    nd = bt.mosaic(lid, i, j)
    s = bt.roof_share(lid, i, j, nd) if nd is not None else None
    if s is None:
        return None
    k = int(bt.MARGIN - B * RES)
    return np.repeat(np.repeat(np.nan_to_num(s[k:s.shape[0] - k, k:s.shape[1] - k], nan=0.0), 2, 0), 2, 1)


def clear_walls(rec: np.ndarray, roof: np.ndarray, blocked: np.ndarray, B: int, n: int) -> np.ndarray:
    """No crown through a wall (WORKPLAN 12.3). A crown beside a wall as high as itself stops at it: the trunk moves
    up to WALL_SHIFT_MAX away from the wall, then the crown narrows to the room it has. Over a low roof a tall
    tree may reach out by a third of its crown, as real ones do. What has no room for a crown goes."""
    if not len(rec) or not (roof > 0).any():
        return rec
    dist, (ir, ic) = ndimage.distance_transform_edt(roof <= 0, return_indices=True)
    dist = dist * RES - 0.25
    rec = rec.copy()
    c = np.clip((rec["x"] / 50 / RES).astype(int) + B, 0, roof.shape[1] - 1)
    r = np.clip(((S9 - rec["y"] / 50) / RES).astype(int) + B, 0, roof.shape[0] - 1)
    R = 1.15 * (rec["rn"].astype(float) + rec["re"] + rec["rs"] + rec["rw"]) / 40      # the drawn crown (scatter_worker)
    h = rec["h"] * 0.25
    d = dist[r, c]
    wall = roof[ir[r, c], ic[r, c]]
    over = np.where(wall > 0.6 * h, 0.3, 0.35 * R)
    keep = d > 0
    q = np.flatnonzero(keep & (R > d + over))
    if len(q):
        # away from the wall, as far as needed and allowed, to a free cell
        dr, dc = r[q] - ir[r[q], c[q]], c[q] - ic[r[q], c[q]]
        L = np.maximum(np.hypot(dr, dc), 1e-6)
        s = np.minimum(R[q] - d[q] - over[q], WALL_SHIFT_MAX) / RES
        nr, nc = np.round(r[q] + dr / L * s).astype(int), np.round(c[q] + dc / L * s).astype(int)
        ok = (nr >= B) & (nr < B + n) & (nc >= B) & (nc < B + n)
        nr, nc = np.where(ok, nr, r[q]), np.where(ok, nc, c[q])
        ok &= ~blocked[nr, nc] & (dist[nr, nc] > d[q])
        nr, nc = np.where(ok, nr, r[q]), np.where(ok, nc, c[q])
        R2 = np.minimum(R[q], dist[nr, nc] + over[q])
        keep[q[R2 < np.minimum(MIN_KEEP_R, 0.8 * R[q])]] = False
        rec["x"][q[ok]] = np.round((nc[ok] - B + 0.5) * RES * 50)
        rec["y"][q[ok]] = np.round((n - (nr[ok] - B) - 0.5) * RES * 50)
        e = np.clip(np.floor(R2 / 1.15 * 10), 1, 255)
        for f in ("rn", "re", "rs", "rw"):
            rec[f][q] = e
        rec["r"][q] = np.minimum(rec["r"][q], np.clip(np.round(R2 * 10), 1, 255))
        rec["h"][q] = np.clip(np.round(h[q] * np.clip(np.sqrt(R2 / R[q]), 0.6, 1) * 4), 1, 255)
    return rec[keep]


def run_tile(slug: str, key: str, variant: str = DEFAULT) -> tuple[str, int, float]:
    use(variant)
    t = time.time()
    lid = _fsp.CACHE / slug / "lidar"
    i, j = map(int, key.split("_"))
    # read the tile with a 30 m border from its neighbours so crowns on the edge are whole
    B = int(30 / RES)
    n = int(S9 / RES)
    big = np.zeros((n + 2 * B, n + 2 * B), np.float32)
    for dj in (-1, 0, 1):
        for di in (-1, 0, 1):
            p = lid / f"{i + di}_{j + dj}_chm.tif"
            if not p.exists():
                continue
            r0, c0 = B - dj * n, B + di * n                  # row 0 north: the tile to the north is dj = +1
            rs, cs = max(r0, 0), max(c0, 0)
            re, ce = min(r0 + n, n + 2 * B), min(c0 + n, n + 2 * B)
            if rs < re and cs < ce:                          # only the part of a neighbour inside the border
                big[rs:re, cs:ce] = chmlib.read(p, (rs - r0, re - r0), (cs - c0, ce - c0))
    big0 = big.copy()
    big[footprints(slug, i, j, B, n)] = 0.0         # roofs are not crowns (older lidar leaves them unclassified)
    like = roof_like(slug, i, j, B, n)
    if like is not None:                             # nor are the ones no footprint took (piers, decks, wrecked roofs)
        big[ndimage.binary_opening(like > ROOFLIKE, iterations=3)] = 0.0
    d = detect(big)
    cr = crowns(d)
    keep = (d["row"] >= B) & (d["row"] < B + n) & (d["col"] >= B) & (d["col"] < B + n)
    # a top must stand on vegetation in the photo's material mask (roofs the footprints missed read as
    # concrete or asphalt): grass + forest weight >= VEG_MIN over 3 x 3 mask pixels (3.75 m)
    keep &= d["rough"] >= ROUGH_MIN
    keep &= cr[:, 0] >= MIN_R                     # slivers (roof edges, poles, wires) are not crowns
    veg = veg_grid(slug, i, j)
    dry = dry_grid(slug, i, j) if variant == DEFAULT else None
    if veg is not None and dry is not None:
        veg = np.where(dry, np.maximum(veg, 1.0), veg)   # dry land: the lidar alone decides (see DRY_PALETTES)
    if veg is not None:
        vr = np.clip(((d["row"] - B) * RES / 1.25).astype(int), 0, veg.shape[0] - 1)
        vc = np.clip(((d["col"] - B) * RES / 1.25).astype(int), 0, veg.shape[1] - 1)
        keep &= veg[vr, vc] >= VEG_MIN
    # 4.5: no trunk on a road, runway, water or roof (tools/tree_exclude.py). A crown over a road is real (lanes and
    # drives run under canopy), so its trunk moves to the nearest roadside cell and the crown stays where it was;
    # if that is more than ROAD_SHIFT_MAX or most of the crown's radius away, the tree goes. Water and runways drop.
    row, col = d["row"].copy(), d["col"].copy()
    cr = cr.copy()
    ex = exclude.masks(slug, i, j, B, n, RES)
    keep &= ~(ex["water"] | ex["runway"] | ex["building"])[row, col]
    on = keep & ex["road"][row, col]
    if on.any():
        dist, (ir, ic) = ndimage.distance_transform_edt(ex["road"], return_indices=True)
        q = np.flatnonzero(on)
        sh = dist[row[q], col[q]] * RES
        ok = sh <= np.minimum(ROAD_SHIFT_MAX, 0.8 * cr[q, 0])
        keep[q[~ok]] = False
        q = q[ok]
        nr, nc = ir[row[q], col[q]], ic[row[q], col[q]]
        dn, de = (row[q] - nr) * RES, (nc - col[q]) * RES          # metres the trunk moves north, east
        cr[q, 1] -= dn; cr[q, 3] += dn; cr[q, 2] -= de; cr[q, 4] += de
        row[q], col[q] = nr, nc
        # the new spot must itself be allowed (a causeway's roadside is water) and inside this tile
        bad = (ex["water"] | ex["runway"] | ex["building"])[nr, nc] | (nr < B) | (nr >= B + n) | (nc < B) | (nc >= B + n)
        keep[q[bad]] = False
    x = (col[keep] - B + 0.5) * RES
    y = (n - (row[keep] - B) - 0.5) * RES
    rec = np.zeros(int(keep.sum()), REC)
    rec["x"], rec["y"] = np.round(x * 50), np.round(y * 50)
    rec["h"] = np.clip(np.round(d["h"][keep] / 0.25), 0, 255)
    for f, c in zip(("r", "rn", "re", "rs", "rw"), cr[keep].T):
        rec[f] = np.clip(np.round(c / 0.1), 1, 255)
    if GAP_ON and variant == DEFAULT:
        # coverage from every accepted crown in the bordered window, not only this tile's, so a neighbour's crown
        # that reaches over the edge counts
        q = d["rough"] >= ROUGH_MIN
        q &= cr[:, 0] >= MIN_R
        g = gap_trees(big, B, n, row[q], col[q], cr[q], ex["water"] | ex["runway"] | ex["building"] | ex["road"],
                      veg, key)
        rec = np.concatenate([rec, g])
    roof = roof_heights(slug, i, j, B, n)
    rec = clear_walls(rec, roof, ex["water"] | ex["runway"] | ex["building"] | ex["road"], B, n)
    rec = flatwater.trees_ashore(slug, key, rec)
    out = out_dir(slug, variant)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / f"{key}.bin", "wb") as f:
        f.write(np.uint32(len(rec)).tobytes())
        f.write(rec.tobytes())
    if variant == DEFAULT:
        bad = ex["water"] | ex["runway"] | ex["building"] | ex["road"]
        pv = paved_grid(slug, i, j)
        if dry is not None:
            # dry cells: every shrub (dry_shrubs); the 3 m-cell understory only where the land isn't dry
            dbig = np.zeros_like(bad)
            dd = dry[np.clip((np.arange(n) * RES / 1.25).astype(int), 0, dry.shape[0] - 1)][:, np.clip((np.arange(n) * RES / 1.25).astype(int), 0, dry.shape[1] - 1)]
            dbig[B:B + n, B:B + n] = dd
            sh = np.concatenate([shrubs(big0, B, n, bad | dbig, veg, key, pv), dry_shrubs(big0, B, n, bad, dry, key, pv)])
        else:
            sh = shrubs(big0, B, n, bad, veg, key, pv)
        sh = flatwater.trees_ashore(slug, key, clear_walls(sh, roof, bad, B, n))
        u = _fsp.REGIONS / slug / "u"
        u.mkdir(exist_ok=True)
        if len(sh):
            with open(u / f"{key}.bin", "wb") as f:
                f.write(np.uint32(len(sh)).tobytes())
                f.write(sh.tobytes())
        else:
            (u / f"{key}.bin").unlink(missing_ok=True)
    return key, len(rec), time.time() - t


def load(slug: str, key: str, variant: str = DEFAULT) -> np.ndarray:
    b = (out_dir(slug, variant) / f"{key}.bin").read_bytes()
    n = int(np.frombuffer(b[:4], "<u4")[0])
    return np.frombuffer(b[4:], REC, count=n)


def score(slug: str) -> dict:
    """Detected trees vs hand-labelled tops (reference/labels/<slug>): F1, matched by distance."""
    from scipy.optimize import linear_sum_assignment
    sys.path.insert(0, str(ROOT_DIR / "tools"))
    from rb import spec
    r = spec.load(slug)
    idx = json.loads((ROOT_DIR / "reference" / "labels" / slug / "index.json").read_text())
    res = {}
    for p in idx["patches"]:
        if p["task"] != "trees":
            continue
        lf = ROOT_DIR / "reference" / "labels" / slug / f"{p['name']}.json"
        if not lf.exists():
            continue
        lab = json.loads(lf.read_text())
        if not lab["trees"]:
            continue
        x0, y0, S = p["x0"], p["y0"], p["size_m"]
        # labels: x east from the west edge, y south from the north edge -> world
        L = np.array([(x0 + t["x"], y0 + S - t["y"]) for t in lab["trees"]])
        D = []
        for jj in range(math.floor((y0 + ROOT / 2) / S9), math.floor((y0 + S + ROOT / 2) / S9) + 1):
            for ii in range(math.floor((x0 + ROOT / 2) / S9), math.floor((x0 + S + ROOT / 2) / S9) + 1):
                try:
                    t = load(slug, f"{ii}_{jj}")
                except FileNotFoundError:
                    continue
                wx = -ROOT / 2 + ii * S9 + t["x"] / 50
                wy = -ROOT / 2 + jj * S9 + t["y"] / 50
                m = (wx >= x0) & (wx < x0 + S) & (wy >= y0) & (wy < y0 + S)
                D += list(zip(wx[m], wy[m], t["r"][m] / 10, t["h"][m] / 4))
        D = np.array(D) if D else np.zeros((0, 4))
        # match within max(1.5 m, half the detected crown radius)
        if len(D):
            dist = np.hypot(L[:, None, 0] - D[None, :, 0], L[:, None, 1] - D[None, :, 1])
            tol = np.maximum(1.5, 0.5 * D[None, :, 2])
            cost = np.where(dist <= tol, dist, 1e6)
            a, b = linear_sum_assignment(cost)
            tp = int((cost[a, b] < 1e6).sum())
        else:
            tp = 0
        prec = tp / max(len(D), 1)
        rec = tp / len(L)
        res[p["name"]] = {"labelled": len(L), "detected": len(D), "matched": tp, "precision": round(prec, 3),
                          "recall": round(rec, 3), "f1": round(2 * prec * rec / max(prec + rec, 1e-9), 3), "finished": lab.get("done", False)}
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("slug")
    ap.add_argument("--only")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--score", action="store_true")
    ap.add_argument("--variant", default=DEFAULT, choices=sorted(PRESETS))
    a = ap.parse_args()
    if a.score:
        print(json.dumps(score(a.slug), indent=1))
        return
    lid = _fsp.CACHE / a.slug / "lidar"
    keys = [k for k in a.only.split(",") if k != "none"] if a.only else sorted(f.name[:-8] for f in lid.glob("*_chm.tif"))
    t0, total = time.time(), 0
    flatwater.mask(a.slug)                              # once here, so the workers find it on disk
    counts = {}
    with ProcessPoolExecutor(a.jobs) as ex:
        for k, n, dt in ex.map(run_tile, [a.slug] * len(keys), keys, [a.variant] * len(keys)):
            total += n
            counts[k] = n
            print(f"  {k}: {n} trees ({dt:.0f} s)", flush=True)
    if a.variant == DEFAULT:                            # variants leave the manifest alone
        import region
        if a.only:                                      # a partial run (--area, 11.5): merge into the index
            old = region.load_or_new(a.slug).get("layers", {}).get("trees", {}).get("tiles", {})
            counts = {**old, **counts}
            total = sum(counts.values())
        tiles = {k: v for k, v in sorted(counts.items()) if v}
        for k, v in counts.items():
            if not v:
                (_fsp.REGIONS / a.slug / "t" / f"{k}.bin").unlink(missing_ok=True)
        region.update_layer(a.slug, "trees", level=9, tiles=tiles, count=total,
                            record="uint32 count, then per tree uint16 x, y (2 cm from the tile's SW corner), "
                                   "uint8 h (0.25 m), r, rN, rE, rS, rW (0.1 m)")
        ut = {}
        for f in sorted((_fsp.REGIONS / a.slug / "u").glob("*.bin")):
            ut[f.stem] = int(np.frombuffer(f.read_bytes()[:4], np.uint32)[0])
        region.update_layer(a.slug, "understory", level=9, tiles=ut, count=sum(ut.values()),
                            record="as trees: shrubs where the CHM is 0.5-4 m, one per 3 m cell (WORKPLAN 4.4)")
        print(f"understory: {sum(ut.values())} shrubs in {len(ut)} tiles")
    print(f"trees: {total} in {len(keys)} tiles, {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
