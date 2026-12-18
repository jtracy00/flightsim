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
import json
import math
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
from webtiles import ROOT, ROOT_DIR, cache_dir, dehaze, haze_at, haze_field, world  # noqa: E402

L = 9
RES = 1.0
MAX_HAG = 600                  # tallest building height kept (m); lidar_tiles.MAX_HAG
DENSE_URBAN = False             # set from tools/regions.json in main()
MARGIN = 80                     # metres of neighbouring tiles around a tile, so edge buildings are whole
MIN_H, MAX_NDVI, MAX_ROUGH, MIN_AREA, RECT_FIT = 2.5, 0.35, 0.8, 30.0, 0.65


def tile_origin(w, i, j):
    S = ROOT / 2 ** L
    return -ROOT / 2 + i * S, -ROOT / 2 + j * S, S          # world frame (relative to the centre)


def mosaic(lid: Path, i: int, j: int) -> np.ndarray | None:
    """nDSM of tile (i, j) plus MARGIN metres of its neighbours (rows north-down), or None if not streamed."""
    S = int(ROOT / 2 ** L / RES)
    m = int(MARGIN / RES)
    out = np.full((S + 2 * m, S + 2 * m), -9999, np.float32)
    have = False
    for dj in (-1, 0, 1):
        for di in (-1, 0, 1):
            p = lid / f"{i + di}_{j + dj}_ndsm.tif"
            if not p.exists():
                if di == 0 and dj == 0:
                    return None
                continue
            with rasterio.open(p) as s:
                a = s.read(1)
            have = True
            # destination rows: north first, so the tile to the north (dj = +1) is on top
            r0 = m + (-dj) * S
            c0 = m + di * S
            rs, re = max(r0, 0), min(r0 + S, out.shape[0])
            cs, ce = max(c0, 0), min(c0 + S, out.shape[1])
            out[rs:re, cs:ce] = a[rs - r0:re - r0, cs - c0:ce - c0]
    return out if have else None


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


def detect(nd: np.ndarray, rgbn: np.ndarray, x0: float, y1: float):
    """Footprints (world-frame polygons) from an nDSM window and NAIP on the same grid."""
    nd = nd.copy()
    nd[(nd < -1) | (nd > MAX_HAG)] = 0
    nd = ndimage.grey_closing(nd, size=3)       # fill dropouts between returns
    m = ndimage.uniform_filter(nd, 3)
    rough = np.sqrt(np.maximum(ndimage.uniform_filter(nd * nd, 3) - m * m, 0))   # roofs smooth, crowns not
    r, nir = rgbn[..., 0], rgbn[..., 3]
    ndvi = (nir - r) / np.maximum(nir + r, 1)
    cand = (nd >= MIN_H) & (ndvi < MAX_NDVI) & (rough < MAX_ROUGH)
    cand = ndimage.binary_opening(cand, iterations=2)
    cand = ndimage.binary_closing(cand, iterations=2)
    cand = ndimage.binary_fill_holes(cand)
    lab, n = ndimage.label(cand)
    if not n:
        return [], nd
    sizes = ndimage.sum(cand, lab, index=np.arange(1, n + 1)) * RES * RES
    keep = np.isin(lab, np.nonzero(sizes >= MIN_AREA)[0] + 1)
    lab = np.where(keep, lab, 0).astype(np.int32)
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
    tx0, ty0, S = tile_origin(w, i, j)
    nd = mosaic(lid, i, j)
    if nd is None:
        return None
    x0, y1 = tx0 - MARGIN, ty0 + S + MARGIN
    rgbn = naip.grid(x0, y1, nd.shape[0], RES)
    polys, ndc = detect(nd, rgbn, x0, y1)
    recs = []
    for g in polys:
        c = g.centroid
        if not (tx0 <= c.x < tx0 + S and ty0 <= c.y < ty0 + S):
            continue            # belongs to a neighbouring tile
        if any(h[0] <= c.x <= h[2] and h[1] <= c.y <= h[3] for h in hero):
            continue            # the hero AOI carries its own buildings
        hv = values(ndc, g, x0, y1, 1.0)
        if hv.size == 0 or (hv > 2.0).mean() < 0.4:
            continue
        ridge, eave = float(np.percentile(hv, 92)), float(np.percentile(hv, 25))
        rect = g.minimum_rotated_rectangle
        rectness = g.area / max(rect.area, 1e-6)
        # small ragged blobs are tree crowns that slipped past the 2.5 m NDVI (real small buildings square up)
        if (rectness < 0.8 and g.area < 250) or (rectness < 0.7 and g.area < 500):
            continue
        pitched = (ridge - eave) > 1.2 and rectness > 0.8 and g.area < 900
        if not pitched:
            eave = ridge = float(np.percentile(hv, 60))
        eave = max(eave, 2.5)
        ridge = max(ridge, eave)
        # Lidar without a building class puts canopy into the nDSM: a small footprint with 12 m+ eaves is a
        # crown (or a house hidden under one). House-sized footprints are capped at two storeys.
        # Off in dense cities (regions.json "dense_urban"), where small tall footprints are real; 5B.2 replaces
        # these guards with a roof/crown test.
        if not DENSE_URBAN and g.area < 1500 and eave > 12.0:
            continue
        if not DENSE_URBAN and g.area < 400 and eave > 6.5:
            eave, ridge = 6.0, (min(ridge, 9.0) if pitched else 6.0)
        # vehicles and sign gantries: small, low, on pavement
        if g.area < 60 and ridge < 4.5:
            continue
        cv = values(rgbn, g, x0, y1, 0.6)
        if len(cv) > 2:
            med = np.median(cv[:, :3], axis=0)
            rgb = dehaze(med[None, :].round().astype(np.uint8), haze_at(hz, np.array([c.x]), np.array([c.y])))[0]
        else:
            rgb = np.array([110, 110, 110])
        kind = 0 if g.area < 350 else 1
        seed = int(abs(hash((i, j, round(c.x), round(c.y)))) % 65536)
        rec = [kind, round(eave, 2), round(ridge, 2), int(pitched), *[int(v) for v in rgb], seed]
        if rectness > 0.97 or pitched:
            cs = np.array(rect.exterior.coords)[:4]
            e0, e1 = cs[1] - cs[0], cs[2] - cs[1]
            long, short = (e0, e1) if np.linalg.norm(e0) >= np.linalg.norm(e1) else (e1, e0)
            ang = math.atan2(long[1], long[0])
            rc = rect.centroid
            rec += [0, round(rc.x, 2), round(rc.y, 2), round(np.linalg.norm(long) / 2, 2), round(np.linalg.norm(short) / 2, 2), round(ang, 4)]
        else:
            ring = shapely.geometry.polygon.orient(g, 1.0).exterior.coords[:-1]
            rec += [1, *[round(v, 2) for p in ring for v in p]]
        recs.append(rec)
    return recs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("world")
    ap.add_argument("--only")
    a = ap.parse_args()
    w = world(a.world)
    lid = cache_dir(w) / "lidar"
    global DENSE_URBAN
    spec = json.loads((Path(__file__).parent / "regions.json").read_text())["regions"].get(w["name"], {})
    DENSE_URBAN = bool(spec.get("dense_urban"))
    import region
    out = region.region_dir(w["name"]) / "b"
    out.mkdir(parents=True, exist_ok=True)
    naip, hz = Naip(w), haze_field(w)
    # every tile gets its buildings, hero area included: the runtime hides them under an AOI that brings its own
    hero: list = []
    keys = a.only.split(",") if a.only else sorted(p.name[:-9] for p in lid.glob("*_ndsm.tif"))
    m = region.load_or_new(w["name"])
    idx = {"level": L, "tiles": dict(m.get("layers", {}).get("buildings", {}).get("tiles", {}))}
    save_idx = lambda: region.update_layer(w["name"], "buildings", level=L, tiles=idx["tiles"])
    t0 = time.time()
    for n, k in enumerate(keys):
        i, j = map(int, k.split("_"))
        recs = tile(w, lid, naip, hz, i, j, hero)
        if recs is None:
            continue
        (out / f"{k}.json").write_text(json.dumps({"b": recs}, separators=(",", ":")))
        idx["tiles"][k] = len(recs)
        if n % 20 == 0 or n == len(keys) - 1:
            save_idx()
            print(f"  {n + 1}/{len(keys)} {k}: {len(recs)} buildings ({time.time() - t0:.0f}s)", flush=True)
    save_idx()
    print(f"buildings: {sum(idx['tiles'].values())} in {len(idx['tiles'])} tiles")


if __name__ == "__main__":
    main()
