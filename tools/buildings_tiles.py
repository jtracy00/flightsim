"""Buildings for the whole world: footprints, heights and roof form detected from the lidar tiles
(tools/lidar_tiles.py) plus NAIP, ported from the retired Unreal-era pipeline (terrapipe buildings.py).
Public-domain sources only (3DEP lidar, NAIP); no OSM/Overture (ODbL) or FEMA USA Structures (CC BY).

Footprints  smooth surfaces >= 2.5 m above ground that are not green in NAIP (NDVI), cleaned
            morphologically and squared up to rectangles where the shape allows.
Height      the nDSM inside the (eroded) footprint: eave = 25th, ridge = 92nd percentile.
Roof        gable along the long axis when the lidar shows a ridge, else flat (parapet in the runtime).
Colour      median dehazed NAIP colour over the roof (the same calibration as the world colour tiles).

Writes compact records, not meshes (src/buildings_worker.ts builds the geometry at runtime):
    regions/<world>/b/<i>_<j>.json   per level-9 tile: {"b": [[kind, eave, ridge, pitched, r, g, b, seed,
                                          shape...], ...]}  kind 0 house, 1 commercial; shape = [0, cx, cy, half
                                          long, half short, angle] (rectangle) or [1, x0, y0, x1, y1, ...]
                                          (polygon); world frame metres (x east, y north, origin world centre)
    manifest layer "buildings" (tools/region.py): tile list and counts

    tools/.venv/bin/python tools/buildings_tiles.py knhk [--only i_j,...]
"""
from __future__ import annotations

import argparse
import functools
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import rasterio
import shapely
from rasterio.features import shapes
from rasterio.transform import from_origin
from scipy import ndimage
from shapely.geometry import shape

sys.path.insert(0, str(Path(__file__).parent))
import bldg  # noqa: E402
import flatwater  # noqa: E402
import footprint  # noqa: E402
from webtiles import ROOT, ROOT_DIR, cache_dir, dehaze, haze_at, haze_field, world  # noqa: E402
from rb import truecolour  # noqa: E402

NO_WATER = np.array([1, 1, 1, 1, 1, 1, 1, 1, 0, 1], np.float32)       # (a roof on the shore keeps its own colour)

L = 9
RES = 1.0
MAX_HAG = 600                  # tallest building height kept (m); lidar_tiles.MAX_HAG
ROOF_NDVI, ROOF_ROUGH, ROOF_BRIGHT = 0.12, 2.5, 60.0   # detect(): the rough-roof path
SPIKE_M2, SPIKE_H = 400.0, 40.0        # m2, m: smaller blocks standing taller are dropped (block_parts)
DROPS: dict = {}                # why blocks/parts were dropped (debug counts)
DENSE_URBAN = False             # set from tools/regions.json in main()
MARGIN = 80                     # metres of neighbouring tiles around a tile, so edge buildings are whole
MIN_H, MAX_NDVI, MAX_ROUGH, MIN_AREA, RECT_FIT = 2.5, 0.35, 0.8, 30.0, 0.65
GROW_M = 2.0                    # the 0.5 m mask grows back to the eaves by up to this much (tile())
DEBUG_AT = [tuple(map(float, p.split(','))) for p in os.environ.get('BLDG_DEBUG_AT', '').split(';') if p]  # dump parts near x,y;x,y


def tile_origin(w, i, j):
    S = ROOT / 2 ** L
    return -ROOT / 2 + i * S, -ROOT / 2 + j * S, S          # world frame (relative to the centre)


def mosaic(lid: Path, i: int, j: int, product: str = "ndsm", res: float = RES) -> np.ndarray | None:
    """A lidar product of tile (i, j) plus MARGIN metres of its neighbours (rows north-down), or None if missing."""
    S = int(round(ROOT / 2 ** L / res))
    m = int(MARGIN / res)
    out = np.full((S + 2 * m, S + 2 * m), -9999, np.float32)
    have = False
    for dj in (-1, 0, 1):
        for di in (-1, 0, 1):
            p = lid / f"{i + di}_{j + dj}_{product}.tif"
            if not p.exists():
                if di == 0 and dj == 0:
                    return None
                continue
            r0 = m + (-dj) * S
            c0 = m + di * S
            rs, re = max(r0, 0), min(r0 + S, out.shape[0])
            cs, ce = max(c0, 0), min(c0 + S, out.shape[1])
            with rasterio.open(p) as src:
                if (src.height, src.width) != (S, S):
                    continue
                # only the part inside the margin (WORKPLAN 11.4: neighbours were read whole)
                from rasterio.windows import Window
                out[rs:re, cs:ce] = src.read(1, window=Window(cs - c0, rs - r0, ce - cs, re - rs))
            have = True
    return out if have else None


def roof_surface(lid: Path, i: int, j: int, nd: np.ndarray) -> np.ndarray:
    """Height above ground at 0.5 m: the 0.5 m canopy grid where it holds roofs (lidar without a building class),
    else the 1 m nDSM; gaps filled from the nearest return."""
    nd2 = np.repeat(np.repeat(nd, 2, 0), 2, 1)
    chm = mosaic(lid, i, j, "chm", bldg.RES)
    if chm is None or chm.shape != nd2.shape:
        D = nd2.copy()
    else:
        # Empty 0.5 m cells (2014 lidar: ~1.4 returns per cell) take the nearest 0.5 m return within ~1 m, not the
        # 1 m maximum: mixing the two grids put a 0.2-0.4 m sawtooth on every slope, and the slope tests read
        # it as noise (gable vs hip, 5B.3 2026-12-19). The 1 m value fills only wider gaps.
        ok = (chm > -1) & (chm <= MAX_HAG)
        if ok.any():
            filled, dist = bldg.fill_gaps(chm, ok)
            D = np.where(dist <= 3, filled, nd2)
            D = np.where(D > nd2 - 1.5, D, nd2)             # the canopy grid lost the roof (class filter): nDSM
        else:
            D = nd2.copy()
    bad = (D < -1) | (D > MAX_HAG)
    if bad.any() and (~bad).any():
        _, idx = ndimage.distance_transform_edt(bad, return_indices=True)
        D = D[idx[0], idx[1]]
    return D.astype(np.float32)


class Naip:
    """4-band NAIP from the world bake's mid ring cache (2.5 m), sampled at arbitrary world points."""
    def __init__(self, w):
        # regions: the 1.25 m RGBN raster the imagery bake writes; legacy worlds: the 2.5 m mid ring
        ring = "colour_region" if (cache_dir(w) / "colour_region.json").exists() else "colour_mid"
        meta = json.loads((cache_dir(w) / f"{ring}.json").read_text())
        self.n, self.r, self.half = meta["n"], meta["spacing"], meta["half"]
        self.a = np.memmap(cache_dir(w) / f"{ring}.raw", dtype=np.uint8, mode="r", shape=(self.n, self.n, 4))

    def grid(self, x0, y1, n, res):
        """Bilinear RGBN on an n x n grid of res-metre pixels whose NW corner is (x0, y1), rows north-down."""
        c = (x0 + (np.arange(n) + 0.5) * res + self.half) / self.r - 0.5
        rr = (self.half - (y1 - (np.arange(n) + 0.5) * res)) / self.r - 0.5
        c0, c1 = int(max(0, np.floor(c.min()))), int(min(self.n - 1, np.ceil(c.max()) + 1))
        r0, r1 = int(max(0, np.floor(rr.min()))), int(min(self.n - 1, np.ceil(rr.max()) + 1))
        blk = np.asarray(self.a[r0:r1 + 1, c0:c1 + 1]).astype(np.float32)
        R, C = np.meshgrid(rr - r0, c - c0, indexing="ij")
        return np.stack([ndimage.map_coordinates(blk[..., k], [R, C], order=1, mode="nearest") for k in range(4)], -1)


# Dry land (6B.3; desert scrub, sagebrush, chaparral, sparse: LANDFIRE palettes, tools/tree_detect.py DRY_PALETTES):
# dormant desert trees (mesquite, palo verde) are neither green in NAIP nor rough at 3 m, and passed as roofs
# (luke_dev: 200-600 "buildings" a lidar tile in open desert, none in the photo). There a roof must be clearly
# unvegetated and smooth, and the bright rough-roof path is off.
DRY_NDVI, DRY_ROUGH = 0.08, 0.35


def dry_mask(w, x0: float, y1: float, n: int, res: float) -> np.ndarray | None:
    """Dry-land palette cells on an n x n grid of res-metre pixels, NW corner (x0, y1); None if the region has none."""
    from PIL import Image
    import region as reg
    from tree_detect import DRY_PALETTES
    meta = reg.load(w["name"])
    ft = meta.get("forest_type")
    if not ft or not (reg.region_dir(w["name"]) / ft["file"]).exists():
        return None
    dry = [k for k, nm in enumerate(ft.get("palettes", [])) if nm in DRY_PALETTES]
    if not dry:
        return None
    g = np.asarray(Image.open(reg.region_dir(w["name"]) / ft["file"]).convert("RGB"))[..., 1]
    c = np.clip(((x0 + (np.arange(n) + 0.5) * res + ft["half_m"]) / ft["px_m"]).astype(int), 0, g.shape[1] - 1)
    r = np.clip(((ft["half_m"] - (y1 - (np.arange(n) + 0.5) * res)) / ft["px_m"]).astype(int), 0, g.shape[0] - 1)
    out = np.isin(g[np.ix_(r, c)], dry)
    return out if out.any() else None


def detect(nd: np.ndarray, rgbn: np.ndarray, x0: float, y1: float, mask_only: bool = False, dry: np.ndarray | None = None, share: np.ndarray | None = None):
    """Footprints (world-frame polygons) from an nDSM window and NAIP on the same grid."""
    nd = nd.copy()
    nd[(nd < -1) | (nd > MAX_HAG)] = 0
    nd = ndimage.grey_closing(nd, size=3)       # fill dropouts between returns
    m = ndimage.uniform_filter(nd, 3)
    rough = np.sqrt(np.maximum(ndimage.uniform_filter(nd * nd, 3) - m * m, 0))   # roofs smooth, crowns not
    r, nir = rgbn[..., 0], rgbn[..., 3]
    ndvi = (nir - r) / np.maximum(nir + r, 1)
    cand = (nd >= MIN_H) & (ndvi < MAX_NDVI) & (rough < MAX_ROUGH)
    # sparse lidar (NYC 2013, ~4 pts/m2) leaves dropouts that make flat roofs as rough as crowns at 3 x 3 m:
    # clearly non-vegetated, unshadowed pixels may be rougher (measured on the Staten Island courts: roof
    # candidates 0.18 -> 0.31 of the window, crowns added 0.0002)
    bright = rgbn[..., :3].astype(np.float32).mean(-1)
    cand |= (nd >= MIN_H) & (ndvi < ROOF_NDVI) & (rough < ROOF_ROUGH) & (bright > ROOF_BRIGHT) & (True if dry is None else ~dry)
    if dry is not None:
        # (plane_rms, not the plain spread: a tile roof's pitch alone is as "rough" as a desert shrub, and the bites
        # that took out of every hip and valley came back as zigzag walls at 45 degrees; WORKPLAN 12.5)
        even = plane_rms(nd) < 0.35
        cand &= ~dry | ((ndvi < DRY_NDVI) & ((rough < DRY_ROUGH) | even))
        if share is not None:
            cand |= dry & (nd >= MIN_H) & (ndvi < DRY_NDVI) & even & (np.nan_to_num(share, nan=0.0) > 0.15)
    if share is not None:
        # the returns' own evidence (roof_share): roofs the photo shows dark or green, crowns it shows bare
        s = np.nan_to_num(share, nan=0.0)
        cand |= (nd >= MIN_H) & (s > 0.7) & (plane_rms(nd) < 0.4) & (ndvi < 0.5) & (True if dry is None else ~dry)
        cand &= (s > 0.15) | (rough < 0.4)
    if dry is None:
        cand = ndimage.binary_opening(cand, iterations=2)
        cand = ndimage.binary_closing(cand, iterations=2)
    else:                                       # square: corners stay corners, along the grid and across it
        box = np.ones((3, 3), bool)
        o = ndimage.binary_opening(cand, box) & ndimage.binary_dilation(ndimage.binary_erosion(cand, iterations=2), iterations=4)
        cand = np.where(dry, o, ndimage.binary_opening(cand, iterations=2))
        cand = ndimage.binary_closing(cand, iterations=2)
    cand = fill_roof_holes(cand, nd, share)     # courtyards stay open; pinholes and plant up on the roof fill
    lab, n = ndimage.label(cand)
    if not n:
        return (np.zeros(nd.shape, bool) if mask_only else []), nd
    sizes = ndimage.sum(cand, lab, index=np.arange(1, n + 1)) * RES * RES
    keep = np.isin(lab, np.nonzero(sizes >= MIN_AREA)[0] + 1)
    lab = np.where(keep, lab, 0).astype(np.int32)
    if mask_only:
        return lab > 0, nd
    tr = from_origin(x0, y1, RES, RES)
    out = []
    for gj, _ in shapes(lab, mask=lab > 0, transform=tr):
        poly = shape(gj).buffer(0).buffer(-1.0, join_style=2).buffer(1.0, join_style=2)
        if poly.is_empty or poly.area < MIN_AREA:
            continue
        if poly.geom_type == "MultiPolygon":
            poly = max(poly.geoms, key=lambda q: q.area)
        poly = poly.simplify(RES, preserve_topology=True)
        rect = poly.minimum_rotated_rectangle
        # small shapes square up; a big building only when it nearly fills its box (an L-shaped school
        # boxed at 0.65 swallows its parking lot)
        if poly.area / max(rect.area, 1e-6) > (RECT_FIT if poly.area < 600 else 0.9):
            poly = rect
        else:
            poly = poly.simplify(1.0, preserve_topology=True)
        if poly.geom_type == "Polygon" and poly.is_valid:
            out.append(poly)
    return out, nd


def plane_rms(a: np.ndarray, k: int = 5) -> np.ndarray:
    """Residual (m) of the best plane through each k x k window: roofs are planes, crowns aren't."""
    a = a.astype(np.float64)
    r = np.arange(k) - (k - 1) / 2
    X = np.tile(r, (k, 1)) / (k * k)
    v = (r ** 2).mean()
    u = lambda z: ndimage.uniform_filter(z, k)
    m = u(a)
    gx, gy = ndimage.correlate(a, X) / v, ndimage.correlate(a, X.T) / v
    return np.sqrt(np.maximum(u(a * a) - m * m - (gx ** 2 + gy ** 2) * v, 0))


def roof_share(lid: Path, i: int, j: int, nd: np.ndarray) -> np.ndarray | None:
    """0..1 per 1 m cell: how roof-like the lidar's returns are within 2.5 m, among the cells above MIN_H. Pulses
    scatter down through a crown (returns of one cell spread over metres) and stop at a roof (they agree to
    centimetres); lidar with a building class says it outright (a tall cell without a vegetation return).
    NaN where nothing around is tall; None without the statistics."""
    p = lid / f"{i}_{j}_veg.tif"
    if not p.exists():
        return None
    out = np.zeros((2, *nd.shape), np.float32)
    S, m = int(round(ROOT / 2 ** L)), int(MARGIN)
    for dj in (-1, 0, 1):
        for di in (-1, 0, 1):
            p = lid / f"{i + di}_{j + dj}_veg.tif"
            if not p.exists():
                continue
            r0, c0 = m - dj * S, m + di * S
            rs, re, cs, ce = max(r0, 0), min(r0 + S, nd.shape[0]), max(c0, 0), min(c0 + S, nd.shape[1])
            from rasterio.windows import Window
            with rasterio.open(p) as src:
                if (src.height, src.width) == (S, S):
                    out[:, rs:re, cs:ce] = src.read([1, 3], window=Window(cs - c0, rs - r0, ce - cs, re - rs))
    cnt, sd = out
    tall = (nd >= MIN_H) & (nd <= MAX_HAG)
    known = tall & ((cnt >= 2) | (cnt < 1))
    roof = known & ((cnt < 1) | (sd < 0.35))
    u = lambda z: ndimage.uniform_filter(z.astype(np.float32), 5)
    k = u(known)
    return np.where(k > 0.06, u(roof) / np.maximum(k, 1e-3), np.nan)


def fill_roof_holes(b: np.ndarray, nd: np.ndarray, share: np.ndarray | None) -> np.ndarray:
    """Close the holes of a building mask that are roof: pinholes, and enclosed plant that stands up there everywhere.
    A courtyard stays open, also one full of trees: its crowns are as high as the roof, but there is ground between
    them and the pulses scatter (Brooklyn's garden blocks were roofed over from wall to wall, WORKPLAN 12.3)."""
    holes = ndimage.binary_fill_holes(b) & ~b
    hl, hn = ndimage.label(holes)
    if not hn:
        return b
    ix = np.arange(1, hn + 1)
    size = ndimage.sum(holes, hl, ix) * RES * RES
    full = ndimage.mean(nd >= MIN_H, hl, ix)
    fill = np.asarray(full) >= 0.8
    if share is not None:
        fill &= (np.asarray(ndimage.mean(np.nan_to_num(share, nan=0.0), hl, ix)) >= 0.12) | (np.asarray(ndimage.median(nd, hl, ix)) > TREE_TOP)
    return b | np.isin(hl, np.nonzero((size < bldg.MIN_HOLE_M2) | fill)[0] + 1)


GAP_MIN_SIDE_M2 = 80.0


def leafy_cells(nd: np.ndarray, share: np.ndarray | None) -> np.ndarray | None:
    """1 m cells whose pulses scatter through and whose top is not a plane either: plants. Solar canopies and shade
    roofs let pulses through too, but their top is flat to centimetres."""
    if share is None:
        return None
    a = ndimage.grey_closing(np.nan_to_num(nd), size=3)
    return (np.nan_to_num(share, nan=1.0) < 0.05) & (nd < TREE_TOP) & (ndimage.uniform_filter(plane_rms(a), 5) > 0.12)


def gap_cells(lid: Path, i: int, j: int, nd: np.ndarray) -> np.ndarray:
    """1 m cells where the lidar sees down between two roofs: lower than both sides, or pulses that ended on the roof
    and on the ground in one cell."""
    a = np.nan_to_num(nd)
    g = ndimage.grey_closing(a, size=5) - a > 1.0
    sd = mosaic_band(lid, i, j, nd.shape, 3)
    return g | (sd > 0.95) if sd is not None else g


def mosaic_band(lid: Path, i: int, j: int, shape, band: int) -> np.ndarray | None:
    """one band of the return statistics over the tile's window"""
    if not (lid / f"{i}_{j}_veg.tif").exists():
        return None
    from rasterio.windows import Window
    out = np.zeros(shape, np.float32)
    S, m = int(round(ROOT / 2 ** L)), int(MARGIN)
    for dj in (-1, 0, 1):
        for di in (-1, 0, 1):
            p = lid / f"{i + di}_{j + dj}_veg.tif"
            if not p.exists():
                continue
            r0, c0 = m - dj * S, m + di * S
            rs, re, cs, ce = max(r0, 0), min(r0 + S, shape[0]), max(c0, 0), min(c0 + S, shape[1])
            with rasterio.open(p) as src:
                if (src.height, src.width) == (S, S):
                    out[rs:re, cs:ce] = src.read(band, window=Window(cs - c0, rs - r0, ce - cs, re - rs))
    return out


def longest_run(a: np.ndarray) -> np.ndarray:
    """longest run of True in each row"""
    c = np.cumsum(a, 1)
    return (c - np.maximum.accumulate(np.where(a, 0, c), 1)).max(1)


def cut_gaps(M: np.ndarray, G: np.ndarray, D: np.ndarray, depth: int = 0) -> list:
    """Split a block (0.5 m mask) into its houses. Side yards 1-2 m wide are lost in the mask; the lidar still saw down
    into them (G). A cut is a straight line that no 2.5 m of unbroken roof crosses, with 5 m of it 2-5 m away on both
    sides. Along the block's own walls; in any direction only where hardly anything joins the two (a row and the house
    that stands turned at its end). Both sides must be house-sized and solid. [M] when there is nothing to cut."""
    r5 = bldg.RES
    if depth > 40 or M.sum() * r5 * r5 < 2.5 * GAP_MIN_SIDE_M2:
        return [M]
    solid = M & ~G
    y, x = np.nonzero(M)
    inner = ndimage.distance_transform_edt(np.pad(solid, 1))[1:-1, 1:-1][y, x] * r5
    cy, cx = y.mean(), x.mean()
    R = int(np.hypot(y - cy, x - cx).max()) + 2
    g = np.arange(-R, R + 1)
    phi = footprint.block_angle(M, D)

    def scan(t, roof, most):
        """best cut whose lines have the normal (cos t, sin t): score, place, distance of every mask cell"""
        c, s = math.cos(t), math.sin(t)
        r, q = np.rint(cy + g[:, None] * s + g[None] * c).astype(int), np.rint(cx + g[:, None] * c - g[None] * s).astype(int)
        ok = (r >= 0) & (q >= 0) & (r < M.shape[0]) & (q < M.shape[1])
        run = np.where(ok, roof[np.clip(r, 0, M.shape[0] - 1), np.clip(q, 0, M.shape[1] - 1)], False)
        run = longest_run(run) * r5
        lo = np.stack([np.roll(run, k) for k in range(4, 11)]).max(0)
        hi = np.stack([np.roll(run, -k) for k in range(4, 11)]).max(0)
        v = np.where((run <= most) & (np.minimum(lo, hi) >= 5), np.minimum(lo, hi) - 2 * run, 0)
        u = (x - cx) * c + (y - cy) * s + R
        for z in np.argsort(-v)[:8]:
            if v[z] <= 0:
                break
            w = np.nonzero((v > 0) & (run <= run[z] + 0.5) & (abs(np.arange(len(v)) - z) <= 3))[0].mean()
            a, b = u < w - 1.0, u > w + 1.0
            if min(a.sum(), b.sum()) * r5 * r5 >= GAP_MIN_SIDE_M2 and min(inner[a].max(), inner[b].max()) >= 3.0:
                return v[z], a, b
        return None
    cuts = [scan(phi + q * math.pi / 2 + math.radians(d), solid, 2.5) for q in (0, 1) for d in (-4, -2, 0, 2, 4)]
    if not any(cuts):
        cuts = [scan(t, solid, 1.5) for t in np.radians(np.arange(0, 180, 10.0))]
    cuts = [c for c in cuts if c]
    if not cuts:
        return [M]
    _, a, b = max(cuts, key=lambda c: c[0])
    out = []
    for keep in (a, b):                                    # a 1 m slit: the walls stay apart
        m = np.zeros_like(M)
        m[y[keep], x[keep]] = True
        lab, n = ndimage.label(m)
        for z in range(1, n + 1):
            p = lab == z
            if p.sum() * r5 * r5 >= MIN_AREA:
                out += cut_gaps(p, G, D, depth + 1)
    return out


TREE_TOP = 28.0                 # m: nothing taller than this in a city is a tree


def city_mask(nd: np.ndarray, share: np.ndarray | None) -> np.ndarray:
    """Buildings of a dense city from the lidar alone (1 m grid). The photo can't decide there: towers lean across
    their neighbours and shade the streets, so its green and dark pixels belong to other things than the lidar cell
    under them (that cut pieces out of NYC's blocks)."""
    nd = nd.copy()
    nd[(nd < -1) | (nd > MAX_HAG)] = 0
    nd = ndimage.grey_closing(nd, size=3)
    tall = nd >= MIN_H
    flat = plane_rms(nd) < 0.3
    if share is None:
        t9 = np.maximum(ndimage.uniform_filter(tall.astype(np.float32), 9), 1e-3)
        share = ndimage.uniform_filter((tall & flat).astype(np.float32), 9) / t9
    s = np.nan_to_num(share, nan=0.0)
    b = tall & ((nd > TREE_TOP) | (s > 0.3) | (flat & (s > 0.15)))
    b = ndimage.binary_opening(b, iterations=2)
    # it must hold real roof somewhere: 12 m2 of clearly roof-like, even cells
    core = tall & ((s > 0.6) & (flat | (nd > 12)) | (nd > TREE_TOP))
    lab, n = ndimage.label(b)
    if n:
        b &= (ndimage.sum(core, lab, np.arange(n + 1)) >= 12)[lab]
    # roof cells between accepted ones (plant, parapets, stair heads: rough but enclosed)
    b |= ndimage.binary_closing(b, iterations=3) & tall
    lab, n = ndimage.label(b)
    if n:
        size = ndimage.sum(b, lab, np.arange(n + 1))
        b &= (size >= MIN_AREA)[lab]
    return fill_roof_holes(b, nd, share)


def values(a: np.ndarray, g, x0, y1, erode=0.0):
    """Pixels of grid a (NW corner x0, y1; RES) inside polygon g (eroded when it stays big enough)."""
    from rasterio.features import geometry_mask
    gg = g.buffer(-erode) if erode and g.buffer(-erode).area > 4 else g
    minx, miny, maxx, maxy = gg.bounds
    c0, c1 = int(max(0, math.floor((minx - x0) / RES))), int(min(a.shape[1], math.ceil((maxx - x0) / RES)))
    r0, r1 = int(max(0, math.floor((y1 - maxy) / RES))), int(min(a.shape[0], math.ceil((y1 - miny) / RES)))
    if c1 <= c0 or r1 <= r0:
        return a[:0, :0].reshape(0, *a.shape[2:])
    mask = geometry_mask([gg], out_shape=(r1 - r0, c1 - c0), transform=from_origin(x0 + c0 * RES, y1 - r0 * RES, RES, RES), invert=True)
    return a[r0:r1, c0:c1][mask]


def tile(w, lid: Path, naip: Naip, hz, i: int, j: int, hero: list):
    """Record format v2 (WORKPLAN 5B.2/5B.3): one dict per building part, see block_parts()."""
    tx0, ty0, S = tile_origin(w, i, j)
    nd = mosaic(lid, i, j)
    if nd is None:
        return None
    x0, y1 = tx0 - MARGIN, ty0 + S + MARGIN
    rgbn = naip.grid(x0, y1, nd.shape[0], RES)
    dry = dry_mask(w, x0, y1, nd.shape[0], RES)
    # (the lidar's vegetation-only CHM can't veto roofs: luke_dev's 2020 lidar leaves buildings unclassified, so the
    # CHM holds every house; tried 2026-12-21, it removed 3/4 of the subdivision)
    share = roof_share(lid, i, j, nd)
    cand1 = city_mask(nd, share) if DENSE_URBAN else detect(nd, rgbn, x0, y1, mask_only=True, dry=dry, share=share)[0]
    sh5 = np.repeat(np.repeat(np.nan_to_num(share, nan=0.0), 2, 0), 2, 1) if share is not None else None
    D = roof_surface(lid, i, j, nd)
    r5 = bldg.RES
    cand = np.repeat(np.repeat(cand1, 2, 0), 2, 1) & (D >= MIN_H - 0.5)
    cand = ndimage.binary_opening(cand, iterations=1)
    rgb5 = naip.grid(x0, y1, D.shape[0], r5)
    # The 1 m mask loses its edge pixels (their 3 x 3 roughness window takes in the ground) and thin wings (the
    # opening): every outline came out ~1 m short per side, wings and porches missing (labels 2026-12-19).
    # Grow it back at 0.5 m over roof-high, non-vegetated pixels, up to GROW_M.
    ndvi5 = (rgb5[..., 3] - rgb5[..., 0]) / np.maximum(rgb5[..., 3] + rgb5[..., 0], 1)
    ok = (D >= MIN_H - 0.5) & (ndvi5 < MAX_NDVI)
    if DENSE_URBAN:                            # as in city_mask: a taller cell, or one as flat as a roof, whatever the photo shows
        ok = (D >= MIN_H - 0.5) & ((D > TREE_TOP) | (sh5 > 0.25 if sh5 is not None else ndvi5 < 0.1))
    crown = (D >= MIN_H) & ~ok                 # under a crown the mask says little about the wall
    core = cand.copy()
    for _ in range(int(round(GROW_M / r5))):
        cand |= ndimage.binary_dilation(cand) & ok
    roads = road_mask(w, i, j, x0, y1, D.shape[0], r5)
    lab, n = ndimage.label(cand, np.ones((3, 3), bool))
    # party walls are the rule in a dense city, side yards everywhere else
    gaps = None if DENSE_URBAN else np.repeat(np.repeat(gap_cells(lid, i, j, nd), 2, 0), 2, 1)
    lf = leafy_cells(nd, share)
    leafy = np.repeat(np.repeat(lf, 2, 0), 2, 1) if lf is not None else None
    G = None if DENSE_URBAN else roof_grids(nd, share, rgbn)
    recs = []
    for k, sl in enumerate(ndimage.find_objects(lab), 1):
        if sl is None:
            continue
        pad = 6
        r0, r1 = max(0, sl[0].start - pad), min(D.shape[0], sl[0].stop + pad)
        c0, c1 = max(0, sl[1].start - pad), min(D.shape[1], sl[1].stop + pad)
        M = lab[r0:r1, c0:c1] == k
        area = M.sum() * r5 * r5
        if area < MIN_AREA:
            DROPS["min_area"] = DROPS.get("min_area", 0) + 1; continue
        if leafy is not None and leafy[r0:r1, c0:c1][M].mean() > 0.35:
            DROPS["hedge"] = DROPS.get("hedge", 0) + 1; continue          # orchard rows and clipped hedges
        rc = np.argwhere(M).mean(0)
        cx, cy = x0 + (c0 + rc[1] + 0.5) * r5, y1 - (r0 + rc[0] + 0.5) * r5
        if not (tx0 <= cx < tx0 + S and ty0 <= cy < ty0 + S):
            continue            # belongs to a neighbouring tile
        if any(h[0] <= cx <= h[2] and h[1] <= cy <= h[3] for h in hero):
            continue
        houses = [M]
        if gaps is not None and area > 2.5 * GAP_MIN_SIDE_M2:
            houses = cut_gaps(M, gaps[r0:r1, c0:c1], D[r0:r1, c0:c1])
        for q, H in enumerate(houses):
            part = lambda **o: block_parts(D[r0:r1, c0:c1], H, rgb5[r0:r1, c0:c1], x0 + c0 * r5, y1 - r0 * r5, hz,
                                           (i, j, k) if len(houses) == 1 else (i, j, k, q),
                                           roads[r0:r1, c0:c1], H & core[r0:r1, c0:c1], crown[r0:r1, c0:c1], **o)
            was = DROPS.get("ragged", 0)
            got = part()
            if G is not None and DROPS.get("ragged", 0) > was:
                # a crown's outline is ragged, and so is that of a house with wings and trees at its corners
                got = part(ragged=True)
                if not got or max(roof_score(b["o"], G, x0, y1) for b in got) < RAGGED_MIN:
                    continue
            # (the whole block or nothing: a stair head or a low wing alone shows little)
            if G is not None and got and no_roof(w["name"], got, G, x0, y1).all():
                DROPS["no_roof"] = DROPS.get("no_roof", 0) + 1; continue
            recs += got
    wet = afloat(w["name"], recs, nd, share, rgbn, x0, y1)
    if wet.any():
        DROPS["afloat"] = DROPS.get("afloat", 0) + int(wet.sum())
        recs = [b for b, q in zip(recs, wet) if not q]
    front_dirs(recs, roads, x0, y1, r5)
    return recs


# A building shows some sign of a roof (WORKPLAN 12.3). Boulder's pine foothills came out with 6,000 "buildings" of
# trees and boulders: each is tall, not green and a few metres across, which is all detect() asks for. The score weighs
# what tells the two apart, from the lidar and the photo; fitted on boulder, pax and
# luke_dev (developed land against open foothills) and read off photo sheets. > 0 is a roof.
ROOF_W = np.array([7.571, 3.845, 3.630, 0.825, 6.614, 5.651, 0.008, -14.182, 6.497])
ROOF_C = -37.392
RAGGED_MIN = 2.5                 # least score of a block whose outline is as ragged as a crown's
ROOF_MIN = (-3.0, -1.0, 0.5)     # least score on developed land (LANDFIRE), within 30 m of it, and beyond


def roof_grids(nd: np.ndarray, share: np.ndarray | None, rgbn: np.ndarray):
    """what roof_score() reads, once per tile (1 m grids)"""
    a = ndimage.grey_closing(np.nan_to_num(nd), size=3)
    return a, plane_rms(a, 3), np.nan_to_num(share, nan=0.0) if share is not None else None, rgbn.astype(np.float32)


def roof_score(ring, G, x0: float, y1: float) -> float:
    """How much the footprint (world x, y pairs) looks like a roof; NaN without return statistics."""
    from PIL import Image, ImageDraw
    a, rms, share, rgbn = G
    if share is None:
        return float("nan")
    o = np.array(ring, float).reshape(-1, 2)
    P = np.stack([o[:, 0] - x0, y1 - o[:, 1]], 1)
    lo = np.maximum(P.min(0).astype(int) - 9, 0)
    hi = np.minimum(P.max(0).astype(int) + 10, a.shape[0])
    if (hi - lo < 3).any():
        return float("nan")
    im = Image.new("1", tuple(int(v) for v in hi - lo))
    ImageDraw.Draw(im).polygon([tuple(q) for q in P - lo], fill=1)
    m = np.asarray(im)
    w = (slice(lo[1], hi[1]), slice(lo[0], hi[0]))
    n, r, s, g = a[w], rms[w], share[w], rgbn[w]
    e = ndimage.binary_erosion(m)
    if e.sum() < 8:
        e = m
    grow = lambda k: ndimage.binary_dilation(m, iterations=k)
    near, far = grow(3) & ~grow(1), grow(7) & ~grow(2)
    if not e.any() or not near.any() or not far.any():
        return float("nan")
    lab, k = ndimage.label(m & (r < 0.15) & (n >= 2.2))
    big = np.bincount(lab.ravel())[1:].max() if k else 0
    c = np.median(g[e][:, :3], 0)
    L = g[..., :3].mean(-1)
    nv = (g[..., 3] - g[..., 0]) / np.maximum(g[..., 3] + g[..., 0], 1)
    f = [(r[e] < 0.1).mean(), big / m.sum(), s[e].mean(), min(np.median(n[e]), 8.0), (n[near] < 1.0).mean(),
         math.log(min(m.sum(), 400)), min(abs(np.median(L[e]) - np.median(L[far])), 60.0),
         np.median(nv[e]) - np.median(nv[far]), (c[2] - c[0]) / max(c.mean(), 1)]
    return float(ROOF_W @ np.array(f) + ROOF_C)


def roof_floor(slug: str, xy: np.ndarray, m2: np.ndarray) -> np.ndarray:
    """least roof_score() at points (n, 2): little on developed land, a clear sign away from it, clearer still for a
    large footprint (m2): the score takes size for a roof, and a thicket can be any size"""
    from rb.features import developed
    out = np.full(len(xy), ROOF_MIN[2])
    for grow in (1, 0):
        d = developed(slug, xy, grow)
        if d is None:
            return np.full(len(xy), ROOF_MIN[0])
        out[d] = ROOF_MIN[grow]
    return np.where(out > ROOF_MIN[0], out + 4.0 * np.clip((m2 - 200) / 100, 0, 1), out)


def no_roof(slug: str, recs: list, G, x0: float, y1: float) -> np.ndarray:
    """which records show too little sign of a roof for where they stand"""
    if not recs:
        return np.zeros(0, bool)
    rs = [np.array(b["o"], float).reshape(-1, 2) for b in recs]
    m2 = np.array([shapely.Polygon(r).area for r in rs])
    return np.array([roof_score(r, G, x0, y1) for r in rs]) < roof_floor(slug, np.array([r.mean(0) for r in rs]), m2)      # (NaN: never)


# What stands on open water (WORKPLAN 19.7). The lidar sees a moored yacht as a block 3-6 m tall, and in a marina they came
# out as brick sheds afloat. But most "buildings" on Pax's water are real: boathouses and covered docks. Read off photo
# sheets of all 165 there; a record on the levelled water goes when it is
#   gone    the photo shows plain water under it (a ship or barge that lay there when the lidar flew; glint, a sandbar)
#   a deck  flat and under 3 m: a pier
#   leaves  returns scattered as in a crown
#   boats   light and dark side by side, on a surface with little plane in it; or rows of hulls with water between them
WET_MIN = 0.25                   # least share of a footprint over water to be judged at all
DECK_H = 3.0


@functools.lru_cache(maxsize=2)
def _afloat_points(slug: str) -> np.ndarray:
    """Centres of records seen on the photo to be ships (reference/labels/<region>/afloat.json), if the region has a list."""
    p = Path(__file__).resolve().parents[1] / "reference/labels" / slug / "afloat.json"
    return np.array(json.loads(p.read_text())["points"] if p.exists() else [], float).reshape(-1, 2)


def afloat(slug: str, recs: list, nd: np.ndarray, share: np.ndarray | None, rgbn: np.ndarray, x0: float, y1: float) -> np.ndarray:
    """which records are boats, piers or nothing on open water (grids of 1 m, north-west corner (x0, y1))"""
    from PIL import Image, ImageDraw
    out = np.zeros(len(recs), bool)
    n = nd.shape[0]
    wat = flatwater.window(slug, x0, y1, n, RES) if recs else None
    if wat is None or not wat.any():
        return out
    rms = None
    seen = _afloat_points(slug)
    for q, b in enumerate(recs):
        o = np.array(b["o"], float).reshape(-1, 2)
        if len(seen) and np.hypot(*(seen - o.mean(0)).T).min() < 3:
            out[q] = True
            continue
        P = np.stack([o[:, 0] - x0, y1 - o[:, 1]], 1)
        lo, hi = np.maximum(P.min(0).astype(int) - 14, 0), np.minimum(P.max(0).astype(int) + 15, n)
        if (hi - lo < 3).any():
            continue
        s = (slice(lo[1], hi[1]), slice(lo[0], hi[0]))
        if not wat[s].any():
            continue
        im = Image.new("1", tuple(int(v) for v in hi - lo))
        ImageDraw.Draw(im).polygon([tuple(v) for v in P - lo], fill=1)
        m = np.asarray(im)
        on = wat[s][m].mean() if m.any() else 0.0
        if on < WET_MIN:
            continue
        if b["r"] < DECK_H:
            out[q] = True
            continue
        if b["r"] < 4.6:                    # a walkway on piles: long, thin, no taller than a man under a roof (Liberty Island's pier)
            e = np.diff(np.vstack([o, o[:1]]), axis=0)
            per = float(np.hypot(e[:, 0], e[:, 1]).sum())
            area = abs(float(np.sum(o[:, 0] * np.roll(o[:, 1], -1) - o[:, 1] * np.roll(o[:, 0], -1)))) / 2
            if per > 100 and 2 * area / per < 14 and area / (per / 2) ** 2 < 0.16:
                out[q] = True
                continue
        if rms is None:
            a = ndimage.grey_closing(np.nan_to_num(nd), size=3)
            rms = plane_rms(a, 3)
        e = ndimage.binary_erosion(m)
        e = e if e.sum() >= 8 else m
        g = rgbn[s].astype(np.float32)
        far = ndimage.binary_dilation(m, iterations=10)
        ring = far & ~ndimage.binary_dilation(m, iterations=3) & wat[s]      # the water round it
        if ring.sum() < 20:
            continue
        Y = g[..., :3].mean(-1)
        if (np.abs(g - np.percentile(g[ring], 30, axis=0)).max(-1)[m] < 14).mean() >= 0.4:
            out[q] = True
            continue
        if on < 0.6:
            continue                        # half ashore: a house on the quay
        sd = float(Y[e].std())
        lab, k = ndimage.label(m & (rms[s] < 0.15) & (a[s] >= 2.2))
        big = np.bincount(lab.ravel())[1:].max() / m.sum() if k else 0.0
        sh = float(np.nan_to_num(share[s])[e].mean()) if share is not None else 1.0
        tex = float(np.median(np.abs(Y - ndimage.median_filter(Y, 5))[e]))
        dark = float((Y[e] < np.percentile(Y[ring], 30) + 14).mean())
        boat = sd >= 24 and tex >= 6.5 and sh + big < 1.0 and m.sum() < 210
        rows = sd >= 35 and tex > 8.5 and dark > 0.1 and m.sum() > 500
        out[q] = sh < 0.2 or boat or rows
    return out


FRONT_M = 60.0      # a road farther than this from the footprint's centre gives the building no front


def front_dirs(recs: list, roads: np.ndarray, x0: float, y1: float, r5: float) -> None:
    """Which way each building faces (WORKPLAN 5B.4): the direction from its centre to the nearest TIGER road,
    radians in world x/y, as rec["d"]. The renderer puts porches, front doors and garage doors on that side."""
    if not recs or not roads.any():
        return
    dist, ind = ndimage.distance_transform_edt(~roads, return_indices=True)
    for rec in recs:
        o = np.array(rec["o"], float).reshape(-1, 2)
        cx, cy = o.mean(0)
        r, c = int((y1 - cy) / r5), int((cx - x0) / r5)
        if 0 <= r < dist.shape[0] and 0 <= c < dist.shape[1] and dist[r, c] * r5 < FRONT_M:
            rr, cc = ind[0][r, c], ind[1][r, c]
            wx, wy = x0 + (cc + 0.5) * r5, y1 - (rr + 0.5) * r5
            rec["d"] = round(math.atan2(wy - cy, wx - cx), 3)


def road_mask(w, i, j, x0, y1, n, res) -> np.ndarray:
    """TIGER roads (regions/<r>/r, the roads layer) drawn at their width on the window grid."""
    from PIL import Image, ImageDraw
    img = Image.new("L", (n, n), 0)
    d = ImageDraw.Draw(img)
    rdir = region_dir_of(w) / "r"
    for dj in (-1, 0, 1):
        for di in (-1, 0, 1):
            f = rdir / f"{i + di}_{j + dj}.json"
            if not f.exists():
                continue
            for r in json.loads(f.read_text())["r"]:
                width, xy = r[1], r[2:]
                pts = [((xy[k] - x0) / res, (y1 - xy[k + 1]) / res) for k in range(0, len(xy) - 1, 2)]
                if len(pts) >= 2:
                    d.line(pts, fill=255, width=max(1, int(round(width / res))))
    return np.asarray(img) > 0


def region_dir_of(w):
    import region
    return region.region_dir(w["name"])


def block_parts(D: np.ndarray, M: np.ndarray, rgb: np.ndarray, cx0: float, cy1: float, hz, key, roads=None, core=None, crown=None, ragged=False) -> list:
    """Parts of one block. D, M, rgb: the block's crop at 0.5 m whose NW corner is (cx0, cy1). core: M before it
    grew to the eaves (tile()); the crown test judges its shape, since the grown edge is ragged on any roof.
    ragged: let a ragged block through (tile() asks roof_score() about it instead)."""
    r5 = bldg.RES
    # wall direction from the core: the grown edge adds stray pixels that can tip the angle
    phi = footprint.block_angle(core if core is not None and core.sum() >= 40 else M, D)
    F = bldg.Frame(M.shape, phi)
    Da = F.to_aligned(np.where(M, D, 0), 1)
    Ma = F.to_aligned(M.astype(np.float32), 1) > 0.5
    rgba = np.stack([F.to_aligned(rgb[..., c], 1) for c in range(3)], -1)
    nir_a = F.to_aligned(rgb[..., 3], 1) if rgb.shape[-1] > 3 else None
    green = ((nir_a - rgba[..., 0]) / np.maximum(nir_a + rgba[..., 0], 1) >= MAX_NDVI) if nir_a is not None else np.zeros(Ma.shape, bool)
    Ra = F.to_aligned(roads.astype(np.float32), 1) > 0.5 if roads is not None else np.zeros(Ma.shape if False else F.shape, bool)
    # block-level checks (tree crowns that slipped through, vehicles)
    bb = np.argwhere(Ma)
    if len(bb) == 0:
        return []
    bp = bldg.outline(Ma)
    if bp is None:
        return []
    area = bp.area * r5 * r5
    Ca = F.to_aligned(core.astype(np.float32), 1) > 0.5 if core is not None and core.any() else Ma
    cp = bldg.outline(Ca) or bp
    rectness = cp.area / max(cp.minimum_rotated_rectangle.area, 1e-6)
    if not ragged and ((rectness < 0.7 and area < 250) or (rectness < 0.6 and area < 500)):
        DROPS["ragged"] = DROPS.get("ragged", 0) + 1; return []
    hv = Da[Ma]
    if (hv > 2.0).mean() < 0.4:
        DROPS["low"] = DROPS.get("low", 0) + 1; return []
    if area < SPIKE_M2 and np.median(hv) > SPIKE_H:
        # a lone column of returns tens of metres up (birds, cranes, masts, air noise over the Hudson): no
        # building that tall stands on so small a footprint (the slenderest NYC towers have 1000 m2+)
        DROPS["spike"] = DROPS.get("spike", 0) + 1; return []
    lab = bldg.split_parts(Da, Ma)
    ids = [k for k in np.unique(lab) if k]
    Sa = F.to_aligned(crown.astype(np.float32), 1) > 0.5 if crown is not None else np.zeros(Ma.shape, bool)
    level = {k: float(np.median(Da[lab == k])) for k in ids}
    u = (math.cos(phi), -math.sin(phi))               # aligned +col direction in the world (x east, y north)

    org = np.zeros(2)                                 # NW corner of the part's window (below) in the aligned block

    def world(rc: np.ndarray) -> np.ndarray:          # aligned centre coords (r, c) -> world (x, y)
        ic = F.back(np.asarray(rc, float) + org)
        return np.stack([cx0 + (ic[:, 1] + 0.5) * r5, cy1 - (ic[:, 0] + 0.5) * r5], 1)

    def ring_world(coords) -> list:                   # aligned corner coords (x = col, y = row) -> flat world list
        a = np.array(coords, float)
        w = world(np.stack([a[:, 1] - 0.5, a[:, 0] - 0.5], 1))
        return [round(float(v), 2) for xy in w for v in xy]

    out = []
    block = dict(Da=Da, lab=lab, Sa=Sa, Ra=Ra, rgba=rgba, green=green)
    boxes = ndimage.find_objects(lab)
    for k in ids:
        # a city block holds hundreds of parts: work in the part's own window
        win = tuple(slice(max(0, q.start - 14), q.stop + 14) for q in boxes[k - 1])
        org[:] = win[0].start, win[1].start
        Da, lab, Sa, Ra, rgba, green = (block[n][win] for n in ("Da", "lab", "Sa", "Ra", "rgba", "green"))
        P = lab == k
        # Parts are drawn one by one, so a lower one runs 1.5 m on under its taller neighbours and right through the
        # ones standing on it: no slits between them, and its walls are its own outer walls
        higher = np.isin(lab, [q for q in np.unique(lab) if q and q != k and level[q] > level[k] + 1.0])
        Pn = P
        if higher.any():
            Pn = P | (ndimage.binary_dilation(P, iterations=3) & higher)
            Pn |= ndimage.binary_fill_holes(Pn) & higher
        poly = footprint.regular(Pn, Sa | higher, turn=len(ids) > 1 or area > 1500)
        if poly is None or poly.area * r5 * r5 < 12:
            DROPS["no_outline"] = DROPS.get("no_outline", 0) + 1; continue
        inner = ndimage.binary_erosion(P, iterations=2)
        if inner.sum() < 8:
            inner = P
        # crowns over the roof (green in the photo) don't shape it or set its height (5B.3: small houses read
        # 6 m eaves / 9 m ridges and "hip" under overhanging trees)
        clear = inner & ~green
        if clear.sum() >= 0.5 * inner.sum() and clear.sum() >= 8:
            inner = clear
        hv = Da[inner]
        area = poly.area * r5 * r5
        if Ra[P].mean() > 0.45 and np.median(hv) < 25:
            DROPS["road"] = DROPS.get("road", 0) + 1; continue                  # an elevated road, ramp or bridge deck (TIGER road under most of it)
        bx = poly.bounds
        rect_frac = poly.area / max((bx[2] - bx[0]) * (bx[3] - bx[1]), 1e-6)
        # a terrace no deeper than a house is a row of houses, however long: its roof and type are judged as theirs
        deep, wide = sorted(((bx[2] - bx[0]) * r5, (bx[3] - bx[1]) * r5))
        house_m2 = min(area, 390.0) if deep < 14 and wide < 90 and rect_frac > 0.7 and np.median(hv) < 10 else area
        vault = bldg.vault_bays(Da, P)
        if vault:
            form, pitch, axis = bldg.ARCHED, vault[2], vault[0]
        else:
            form, pitch, axis = bldg.classify(Da, inner, rect_frac, house_m2)
        if DEBUG_AT:
            c_ = world(np.argwhere(P).mean(0)[None, :])[0]
            for (dx, dy) in DEBUG_AT:
                if math.hypot(c_[0] - dx, c_[1] - dy) < 8:
                    np.savez(f"/tmp/claude-501/bdbg_{int(dx)}_{int(dy)}.npz", D=Da, P=P, inner=inner, green=green, form=form)
        ridge = float(np.percentile(hv, 97))
        eave = float(np.percentile(hv, 8)) if form != bldg.FLAT else float(np.median(hv))
        if form == bldg.FLAT:
            ridge = eave
        eave, ridge = max(eave, 2.5), max(ridge, max(eave, 2.5))
        if not DENSE_URBAN:
            if area < 1500 and eave > 12.0:
                DROPS["crown_guard"] = DROPS.get("crown_guard", 0) + 1; continue              # a crown (or a house hidden under one): small footprint, 12 m+ eaves
            if area < 400 and eave > 6.5:
                eave, ridge = 6.0, min(ridge, 9.0)
        # neighbours that share a wall (rowhouses, city blocks)
        nb = len([q for q in np.unique(lab[ndimage.binary_dilation(P, iterations=2) & ~P]) if q and q != k])
        if area < 60 and ridge < 4.5 and nb == 0:
            DROPS["vehicle"] = DROPS.get("vehicle", 0) + 1; continue                  # vehicles and sign gantries (an attached garage stays)
        btype = bldg.building_type(form, eave, ridge, house_m2, nb, DENSE_URBAN)
        # bridges and long sheds: very long, thin parts are dropped (the 2.7 TIGER filter's job, done by shape)
        if min(bx[2] - bx[0], bx[3] - bx[1]) * r5 < 25 and max(bx[2] - bx[0], bx[3] - bx[1]) / max(min(bx[2] - bx[0], bx[3] - bx[1]), 1) > 8:
            DROPS["bridge_shape"] = DROPS.get("bridge_shape", 0) + 1; continue
        # roof colour: median dehazed NAIP over the part
        cv = rgba[inner]
        if len(cv) > 2:
            med = np.median(cv[:, :3], 0)
            c = world(np.array([[np.argwhere(P).mean(0)[0], np.argwhere(P).mean(0)[1]]]))[0]
            px, D = med[None, None, :].round().clip(0, 255).astype(np.uint8), haze_at(hz, np.array([[c[0]]]), np.array([[c[1]]]))
            tc = _W.get("true")
            rgb = (dehaze(px, D) if tc is None else truecolour.correct(px, D, truecolour.at(tc, np.array([c[0]]), np.array([c[1]])) * NO_WATER))[0, 0]
        else:
            rgb = np.array([110, 110, 110])
        rec = {"t": btype, "f": form, "e": round(eave, 2), "r": round(ridge, 2), "p": round(pitch, 3),
               "a": round(math.atan2(u[1], u[0]), 4), "c": [int(v) for v in rgb],
               "s": int(abs(hash((*key, int(k)))) % 65536), "n": nb,
               "o": ring_world(poly.exterior.coords[:-1])}
        if poly.interiors:
            rec["h"] = [ring_world(h.coords[:-1]) for h in poly.interiors]
        # pitched: rectangles with their own ridge, extended into neighbours along the ridge
        if vault:
            ax_, bays, _ = vault
            pr, pc = np.nonzero(P)
            q = []
            for a_, b_ in bays:
                if ax_ == 0:     # bays split along rows: each bay spans the part's cols, ridge along cols
                    x0r, x1r, y0r, y1r = pc.min(), pc.max() + 1, a_, b_
                else:
                    x0r, x1r, y0r, y1r = a_, b_, pr.min(), pr.max() + 1
                ctr = world(np.array([[(y0r + y1r) / 2 - 0.5, (x0r + x1r) / 2 - 0.5]]))[0]
                q.append([round(float(ctr[0]), 2), round(float(ctr[1]), 2), round((x1r - x0r) * r5 / 2, 2),
                          round((y1r - y0r) * r5 / 2, 2), bldg.ARCHED, ax_])
            rec["q"] = q
            rec["e"] = round(float(np.percentile(hv, 5)), 2)
        elif form != bldg.FLAT:
            Pr = footprint.raster(poly, P.shape)           # wings of the drawn outline, not of the ragged mask
            rects = bldg.wings(Pr) or bldg.rectangles(poly)
            # each wing its own form (5B.3): an L of two gables read as one hip when classified whole
            wform = {}
            if len(rects) > 1:
                for kk, (x0r, y0r, x1r, y1r) in enumerate(rects):
                    Wm = np.zeros_like(P)
                    Wm[int(y0r):int(y1r), int(x0r):int(x1r)] = True
                    Wi = Wm & inner
                    if Wi.sum() >= 12:
                        f_, p_, a_ = bldg.classify(Da, Wi, 1.0, Wi.sum() * r5 * r5)
                        wform[kk] = (f_ if f_ != bldg.FLAT else form, a_)
                if 0 in wform:
                    rec["f"] = wform[0][0]
            q = []
            for kk, (x0r, y0r, x1r, y1r) in enumerate(rects[:6]):
                w_, h_ = x1r - x0r, y1r - y0r                 # along cols (u), along rows (v)
                if w_ * r5 < 2.0 or h_ * r5 < 2.0:
                    continue
                if len(rects) > 1:
                    ra = wform[kk][1] if kk in wform else (0 if w_ >= h_ else 1)   # each wing: its own ridge
                    if len(rects) > 1:                          # reach into the neighbour up to its ridge
                        for other in rects:
                            if other is None or other == [x0r, y0r, x1r, y1r]:
                                continue
                            ow, oh = other[2] - other[0], other[3] - other[1]
                            if ra == 0 and other[1] - 1e-6 <= y0r and y1r <= other[3] + 1e-6:
                                if abs(other[0] - x1r) < 1e-6:
                                    x1r += min(ow, oh) / 2
                                if abs(other[2] - x0r) < 1e-6:
                                    x0r -= min(ow, oh) / 2
                            if ra == 1 and other[0] - 1e-6 <= x0r and x1r <= other[2] + 1e-6:
                                if abs(other[1] - y1r) < 1e-6:
                                    y1r += min(ow, oh) / 2
                                if abs(other[3] - y0r) < 1e-6:
                                    y0r -= min(ow, oh) / 2
                else:
                    ra = axis
                ctr = world(np.array([[(y0r + y1r) / 2 - 0.5, (x0r + x1r) / 2 - 0.5]]))[0]
                q.append([round(float(ctr[0]), 2), round(float(ctr[1]), 2), round(w_ * r5 / 2, 2) if len(rects) == 1 else round((x1r - x0r) * r5 / 2, 2),
                          round(h_ * r5 / 2, 2) if len(rects) == 1 else round((y1r - y0r) * r5 / 2, 2), wform.get(kk, (form,))[0], ra])
            if q:
                rec["q"] = q
            else:
                rec["f"], rec["r"] = bldg.FLAT, rec["e"]
        if rec["f"] == bldg.FLAT:
            objs = bldg.rooftop_objects(Da, inner, eave, DENSE_URBAN)
            if objs:
                rec["x"] = []
                for kind_, rr_, cc_, hh_, ww_, h_ in objs:
                    ctr = world(np.array([[rr_, cc_]]))[0]
                    rec["x"].append([kind_, round(float(ctr[0]), 2), round(float(ctr[1]), 2), round(ww_ / 2, 2), round(hh_ / 2, 2), round(h_, 2)])
        out.append(rec)
    return out


_W: dict = {}


def _init(name: str, dense: bool):
    global DENSE_URBAN
    DENSE_URBAN = dense
    w = world(name)
    _W.update(w=w, lid=cache_dir(w) / "lidar", naip=Naip(w), hz=haze_field(w), true=truecolour.load(w["name"], "s10"))


def _one(k: str):
    i, j = map(int, k.split("_"))
    return k, tile(_W["w"], _W["lid"], _W["naip"], _W["hz"], i, j, [])


def main():
    from concurrent.futures import ProcessPoolExecutor
    ap = argparse.ArgumentParser()
    ap.add_argument("world")
    ap.add_argument("--only")
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--out", help="write the tiles there and leave the region alone (look-dev)")
    a = ap.parse_args()
    w = world(a.world)
    lid = cache_dir(w) / "lidar"
    spec = json.loads((Path(__file__).parent / "regions.json").read_text())["regions"].get(w["name"], {})
    dense = bool(spec.get("dense_urban"))
    import region
    out = Path(a.out) if a.out else region.region_dir(w["name"]) / "b"
    out.mkdir(parents=True, exist_ok=True)
    # every tile gets its buildings, hero area included: the runtime hides them under an AOI that brings its own
    keys = [k for k in a.only.split(",") if k != "none"] if a.only else sorted(p.name[:-9] for p in lid.glob("*_ndsm.tif"))
    m = region.load_or_new(w["name"])
    idx = {"level": L, "tiles": dict(m.get("layers", {}).get("buildings", {}).get("tiles", {}))}
    save_idx = lambda: region.update_layer(w["name"], "buildings", level=L, tiles=idx["tiles"], format=2, dense_urban=dense) if not a.out else None
    t0 = time.time()
    flatwater.mask(w["name"])                    # once here, so the workers find it on disk
    with ProcessPoolExecutor(a.jobs, initializer=_init, initargs=(w["name"], dense)) as ex:
        for n, (k, recs) in enumerate(ex.map(_one, keys)):
            if recs is None:
                continue
            (out / f"{k}.json").write_text(json.dumps({"v": 2, "b": recs}, separators=(",", ":")))
            idx["tiles"][k] = len(recs)
            if n % 20 == 0 or n == len(keys) - 1:
                save_idx()
                print(f"  {n + 1}/{len(keys)} {k}: {len(recs)} parts ({time.time() - t0:.0f}s)", flush=True)
    save_idx()
    import lean
    lean.run(w["name"], out, keys, a.jobs)
    print(f"buildings: {sum(idx['tiles'].values())} parts in {len(idx['tiles'])} tiles, {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
