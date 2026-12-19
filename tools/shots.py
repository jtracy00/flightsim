"""Region-relative look-dev shot list (WORKPLAN.md 0.1).

Picks one example of each target type (forest interior, forest edge, open field, road, parking lot, house,
commercial building, shoreline, runway, suburb) inside a region from the world's own baked data, and writes
the cameras for a fixed shot list (2 m eye level to 5000 m) to reference/regions/shots/<region>/<set>.json
(tracked; the sim fetches it from /__shots/<region>/<set>.json in dev).
The sim loads it with ?shots=<set> (default set "region") or sim.useShots("<set>"); then
`await sim.sheet("<tag>")` captures every shot and `await sim.perf("<tag>")` times them.

    tools/.venv/bin/python -I tools/shots.py knhk                       # set "region", world centre
    tools/.venv/bin/python -I tools/shots.py knhk --set north --centre -9000,8000 --radius 6000

Inputs (all local, written by the bake): level-10 material masks m/10 (asphalt, concrete, grass, forest floor,
2.5 m), water from the colour tiles' alpha c/10, building records b/ (tools/buildings_tiles.py) and runways
airfield.json (tools/airfields.py). Everything is resampled to a 5 m grid for picking. Missing layers just drop
the shots that need them (a region without water gets no shoreline shots).

Selection is deterministic (same inputs -> same file). Each target prefers points near the centre, and views
are front-lit for the fixed sun (the camera stands between the sun and the target), except where noted.
Conditions are fixed in the file so sheets repeat exactly: sun, exposure by height, buffer size, animation time.
"""
from __future__ import annotations

import argparse
import json
import sys
import math
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import region  # noqa: E402
import bldg  # noqa: E402
from PIL import Image, ImageDraw
from scipy import ndimage as ndi

ROOT = Path(__file__).resolve().parents[1]
L = 10            # level of the mask/colour tiles used for picking (640 m tiles, 2.5 m pixels)
GRID = 5.0        # picking grid, metres
SUN = {"az": 205.0, "el": 34.0}
EXPOSURE = {"ground": 10.0, "air": 6.0, "split_m": 20.0}
SIZE = [1280, 800]


def photo_sun(world: str, solar_hour: float = 11.0) -> dict | None:
    """The sun the region's NAIP was most likely flown under, for nadir shots compared with the ortho (WORKPLAN 4.7):
    the middle of the listed flight dates at `solar_hour` local solar time (NAIP flies around midday; the exact time
    isn't in the catalog, so this is an estimate). Lighting the render with the sheet's low look-dev sun instead gave
    the forest 17 points more gap fraction than the photo on pax (2026-12-18). Azimuth clockwise from grid north."""
    import datetime as dt
    meta = region.load(world)
    dates = sorted(d for src in meta.get("sources", []) for d in (src.get("flown") or []))
    if not dates:
        return None
    day = dt.datetime.strptime(dates[len(dates) // 2], "%Y%m%d").timetuple().tm_yday
    lat = math.radians(meta["lonlat"][1])
    dec = math.radians(-23.44) * math.cos(2 * math.pi / 365 * (day + 10))
    ha = math.radians(15 * (solar_hour - 12))
    el = math.asin(math.sin(lat) * math.sin(dec) + math.cos(lat) * math.cos(dec) * math.cos(ha))
    az = math.atan2(-math.sin(ha) * math.cos(dec), math.cos(lat) * math.sin(dec) - math.sin(lat) * math.cos(dec) * math.cos(ha))
    return {"az": round(math.degrees(az) % 360, 1), "el": round(math.degrees(el), 1)}


def load_layers(wdir: Path, centre: tuple[float, float], radius: float):
    """Masks resampled to GRID metres over the square around the region: dict of float32 arrays 0..1."""
    w = region.load(wdir.name)
    idx = region.index(w)
    root, half = w["root"], w["root"] / 2
    S = root / 2 ** L
    x0, x1 = centre[0] - radius, centre[0] + radius
    y0, y1 = centre[1] - radius, centre[1] + radius
    i0, i1 = math.floor((x0 + half) / S), math.floor((x1 + half) / S)
    j0, j1 = math.floor((y0 + half) / S), math.floor((y1 + half) / S)
    px = int(S / 2.5)                       # 256 interior pixels per tile
    nx, ny = (i1 - i0 + 1) * px, (j1 - j0 + 1) * px
    mask = np.zeros((ny, nx, 4), np.uint8)
    water = np.zeros((ny, nx), np.uint8)
    have = np.zeros((ny, nx), bool)
    mkeys = set(idx.get("mask", {}).get(str(L), {}))
    for j in range(j0, j1 + 1):
        for i in range(i0, i1 + 1):
            k = f"{i}_{j}"
            r0, c0 = (j1 - j) * px, (i - i0) * px           # row 0 = north
            pm, pc = wdir / "m" / str(L) / f"{k}.webp", region.colour_tile(wdir, L, k)
            if k in mkeys and pm.exists():
                mask[r0:r0 + px, c0:c0 + px] = np.asarray(Image.open(pm).convert("RGBA"))[1:-1, 1:-1]
                have[r0:r0 + px, c0:c0 + px] = True
            if pc.exists():
                water[r0:r0 + px, c0:c0 + px] = np.asarray(Image.open(pc).convert("RGBA"))[1:-1, 1:-1, 3]
    # 2.5 m -> GRID by block mean
    f = int(GRID / 2.5)
    def down(a):
        a = a[: a.shape[0] // f * f, : a.shape[1] // f * f].astype(np.float32) / 255.0
        return a.reshape(a.shape[0] // f, f, a.shape[1] // f, f, *a.shape[2:]).mean((1, 3))
    m = down(mask)
    out = {"asphalt": m[..., 0], "concrete": m[..., 1], "grass": m[..., 2], "forest": m[..., 3],
           "water": down(water), "have": down(have.astype(np.uint8) * 255) > 0.99}
    origin = (-half + i0 * S, -half + (j1 + 1) * S)        # world x of column 0, world y of row 0 (top edge)
    out["forest_src"] = "material mask"
    canopy = lidar_canopy(ROOT / "cache" / wdir.name / "lidar", w, origin, out["forest"].shape)
    if canopy is not None:
        cov, chm, void = canopy
        lid = np.isfinite(chm)
        # The imagery mask calls dense rough grass and crop fields "forest", and the 2014 lidar leaves buildings
        # unclassified, so its "canopy" includes roofs (a KNHK hangar reads 17 m). Forest = tall in the lidar AND
        # green in the imagery (forest or grass material, not pavement/roof). Water: the imagery's NDWI misses dark
        # ponds and calls them asphalt; open water returns no lidar, so no returns counts as water too.
        green = np.clip(out["forest"] + out["grass"], 0, 1)
        out["forest"] = np.where(lid, np.nan_to_num(chm) * green, out["forest"]).astype(np.float32)
        out["water"] = np.where(lid, np.maximum(out["water"], np.nan_to_num(void)), out["water"]).astype(np.float32)
        for k in ("asphalt", "concrete", "grass"):
            out[k] = (out[k] * (1 - out["water"])).astype(np.float32)
        out["forest_src"] = f"lidar (> {CANOPY_M} m and green; no returns = water) where covered ({cov:.0%}), imagery masks elsewhere"
    return out, origin, w


CANOPY_M = 5.0


def lidar_canopy(ldir: Path, w: dict, origin, shape):
    """From the cached 1 m lidar tiles of tools/lidar_tiles.py (level-9 tiles <i>_<j>_{ndsm,chm}.tif), per GRID cell:
    the share with vegetation taller than CANOPY_M, and the share with no returns at all (open water); both NaN
    outside lidar tiles. The nDSM says where lidar saw anything; the CHM's no-data means "no vegetation" there,
    not "no lidar". Returns (coverage, canopy, void) or None if there are no tiles."""
    if not ldir.is_dir():
        return None
    import rasterio
    half, S9 = w["root"] / 2, w["root"] / 2 ** 9
    ny, nx = shape
    x0, y1 = origin
    x1, y0 = x0 + nx * GRID, y1 - ny * GRID
    can = np.full(shape, np.nan, np.float32)
    void = np.full(shape, np.nan, np.float32)
    f = int(GRID)
    for j in range(math.floor((y0 + half) / S9), math.floor((y1 + half) / S9) + 1):
        for i in range(math.floor((x0 + half) / S9), math.floor((x1 + half) / S9) + 1):
            pn, pc = ldir / f"{i}_{j}_ndsm.tif", ldir / f"{i}_{j}_chm.tif"
            if not pn.exists():
                continue
            with rasterio.open(pn) as r:
                nd = r.read(1); nn = r.nodata
            seen = (nd != nn) & np.isfinite(nd) if nn is not None else np.isfinite(nd)
            if not seen.any():
                continue                                    # a tile with no returns at all: no lidar here
            tall = np.zeros_like(seen)
            if pc.exists():
                with rasterio.open(pc) as r:
                    ch = r.read(1); cn = r.nodata
                tall = ((ch != cn) if cn is not None else np.isfinite(ch)) & (ch > CANOPY_M)
                if tall.shape != nd.shape:   # the CHM is often 0.5 m against the 1 m nDSM: bring it to the nDSM grid
                    k = tall.shape[0] // nd.shape[0]
                    m = nd.shape[0]
                    tall = tall[: m * k, : m * k].reshape(m, k, m, k).mean((1, 3)) > 0.5
            n = nd.shape[0] // f
            blk = lambda a: a[: n * f, : n * f].reshape(n, f, n, f).mean((1, 3))
            tx0, ty1 = -half + i * S9, -half + (j + 1) * S9            # tile's west edge, north edge
            c0, r0 = int(round((tx0 - x0) / GRID)), int(round((y1 - ty1) / GRID))
            rs, cs = max(0, -r0), max(0, -c0)
            re, ce = min(n, ny - r0), min(n, nx - c0)
            if re > rs and ce > cs:
                can[r0 + rs:r0 + re, c0 + cs:c0 + ce] = blk(tall.astype(np.float32))[rs:re, cs:ce]
                void[r0 + rs:r0 + re, c0 + cs:c0 + ce] = blk((~seen).astype(np.float32))[rs:re, cs:ce]
    if not np.isfinite(can).any():
        return None
    return float(np.isfinite(can).mean()), can, void


def buildings(wdir: Path, frame: dict, shape, origin, centre, radius):
    """Building records near the region, and a footprint raster on the picking grid."""
    bdir = wdir / "b"
    recs = []
    bi = region.load(wdir.name).get("layers", {}).get("buildings")
    if bi:
        S = frame["root"] / 2 ** bi["level"]
        half = frame["root"] / 2
        for k, n in bi["tiles"].items():
            if not n:
                continue
            i, j = map(int, k.split("_"))
            tx, ty = -half + (i + 0.5) * S, -half + (j + 0.5) * S
            if abs(tx - centre[0]) > radius + S or abs(ty - centre[1]) > radius + S:
                continue
            for r in json.loads((bdir / f"{k}.json").read_text())["b"]:
                inf = bldg.rec_info(r)
                ring = inf["ring"]
                if len(ring) < 3:
                    continue
                xs, ys = zip(*ring)
                area = abs(sum(xs[k2] * ys[(k2 + 1) % len(xs)] - xs[(k2 + 1) % len(xs)] * ys[k2] for k2 in range(len(xs)))) / 2
                rec = {"kind": inf["kind"], "eave": inf["eave"], "ridge": inf["ridge"], "ring": ring, "area": area,
                       "c": (sum(xs) / len(xs), sum(ys) / len(ys)), "rect": False, "type": inf["type"], "form": inf["form"]}
                if inf["rect"]:
                    rc = inf["rect"]
                    rec.update({"c": rc["c"], "u": rc["u"], "v": rc["v"], "hl": rc["hl"], "hw": rc["hw"], "rect": True})
                recs.append(rec)
    img = Image.new("L", (shape[1], shape[0]), 0)
    d = ImageDraw.Draw(img)
    for b in recs:
        d.polygon([((x - origin[0]) / GRID, (origin[1] - y) / GRID) for x, y in b["ring"]], fill=255)
    return recs, np.asarray(img, np.float32) / 255.0


class Picker:
    def __init__(self, lay, bmask, origin, centre, radius):
        self.lay, self.origin, self.centre, self.radius = lay, origin, centre, radius
        self.b = bmask
        ny, nx = bmask.shape
        ys = origin[1] - (np.arange(ny) + 0.5) * GRID
        xs = origin[0] + (np.arange(nx) + 0.5) * GRID
        self.X, self.Y = np.meshgrid(xs, ys)
        self.dist = np.hypot(self.X - centre[0], self.Y - centre[1])
        self.inside = (self.dist <= radius) & lay["have"]
        self.cache: dict = {}

    def frac(self, name: str, metres: float) -> np.ndarray:
        """Box-mean of a layer over a window of `metres`."""
        k = (name, metres)
        if k not in self.cache:
            a = self.b if name == "building" else self.lay[name]
            self.cache[k] = ndi.uniform_filter(a, size=max(1, int(round(metres / GRID))), mode="nearest")
        return self.cache[k]

    def at(self, a: np.ndarray, x: float, y: float) -> float:
        c, r = int((x - self.origin[0]) / GRID), int((self.origin[1] - y) / GRID)
        if 0 <= r < a.shape[0] and 0 <= c < a.shape[1]:
            return float(a[r, c])
        return float("nan")

    def best(self, score: np.ndarray, ok: np.ndarray, w_dist=0.3):
        s = np.where(ok & self.inside, score - w_dist * self.dist / self.radius, -np.inf)
        k = int(np.argmax(s))
        if not np.isfinite(s.flat[k]):
            return None
        r, c = divmod(k, s.shape[1])
        return float(self.X[r, c]), float(self.Y[r, c]), float(score[r, c])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("world")
    ap.add_argument("--set", default="region")
    ap.add_argument("--centre", default="0,0", help="world metres x,y (default: the world origin)")
    ap.add_argument("--radius", type=float, default=9080.0, help="metres (default 9080 = 100 sq mi circle)")
    ap.add_argument("--review", action="store_true", help="also write renders/targets_<set>.jpg: each target on the imagery")
    ap.add_argument("--buildings", action="store_true", help="the building shot set (WORKPLAN 5B.1) instead of the look-dev set")
    a = ap.parse_args()
    wdir = region.region_dir(a.world)
    centre = tuple(float(v) for v in a.centre.split(","))
    lay, origin, frame = load_layers(wdir, centre, a.radius)
    print("forest from:", lay["forest_src"])
    recs, bmask = buildings(wdir, frame, lay["forest"].shape, origin, centre, a.radius)
    P = Picker(lay, bmask, origin, centre, a.radius)
    az = math.radians(SUN["az"])
    to_sun = (math.sin(az), math.cos(az))          # horizontal direction toward the sun
    shots: dict[str, dict] = {}
    targets: dict[str, dict] = {}
    land = 1 - lay["water"]
    openg = lay["grass"] * (1 - lay["forest"]) * land * (1 - bmask)

    def front(x, y, dist):                         # a point on the sun side of (x, y)
        return x + to_sun[0] * dist, y + to_sun[1] * dist

    nadir_sun = photo_sun(a.world)

    def add(name, kind, at, look, fov, note=""):
        shots[name] = {"kind": kind, "at": [round(v, 2) for v in at], "look": [round(v, 2) for v in look], "fov": fov}
        if note:
            shots[name]["note"] = note
        if kind == "nadir" and nadir_sun:
            shots[name]["sun"] = nadir_sun          # lit like the ortho it is compared with (4.7)

    if a.buildings:
        building_set(P, recs, add, front, targets, to_sun, centre, a.radius, lay, wdir)
    else:
        lookdev_set(P, recs, add, front, targets, to_sun, centre, a, lay, wdir, openg, origin)
    finish(a, centre, lay, targets, shots)


def lookdev_set(P, recs, add, front, targets, to_sun, centre, a, lay, wdir, openg, origin):
    # --- overview (always): oblique from the sun side, and a top-down view of the centre
    cx, cy = centre
    add("region_1500m", "overview", (*front(cx, cy, 5000), 1500), (cx, cy, 0), 60)
    add("region_5000m", "overview", (*front(cx, cy, 15000), 5000), (cx, cy, 0), 60)

    # --- forest interior: the most closed canopy near the centre
    fi = P.best(P.frac("forest", 150) * (1 - P.frac("water", 150)), P.frac("forest", 150) > 0.85)
    if fi:
        x, y, s = fi
        targets["forest_interior"] = {"x": x, "y": y, "forest_150m": round(s, 3)}
        add("forest_top_400m", "nadir", (x, y - 3.5, 400), (x, y, 0), 40, "near-nadir, north up: compare with the ortho")
        add("forest_top_1500m", "nadir", (x, y - 13, 1500), (x, y, 0), 40, "near-nadir, north up: compare with the ortho")
        add("forest_150m", "forest", (*front(x, y, 400), 150), (x, y, 0), 60)
        add("forest_canopy_60m", "forest", (*front(x, y, 250), 60), (x, y, 0), 60)

    # --- forest edge seen from open ground 50 m away (prefer front-lit)
    fe20, op30, f30 = P.frac("forest", 20), ndi.uniform_filter(openg, 6, mode="nearest"), P.frac("forest", 30)
    best = None
    rr, cc = np.nonzero((fe20 > 0.4) & (fe20 < 0.6) & P.inside)
    sel = slice(None, None, max(1, len(rr) // 40000))
    for r, c in zip(rr[sel], cc[sel]):
        x, y = float(P.X[r, c]), float(P.Y[r, c])
        for k in range(8):
            t = k * math.pi / 4
            d = (math.sin(t), math.cos(t))
            o = P.at(op30, x + 50 * d[0], y + 50 * d[1])
            b = P.at(f30, x - 30 * d[0], y - 30 * d[1])
            if not (o > 0.8 and b > 0.8):
                continue
            s = o + b + 0.2 * (d[0] * to_sun[0] + d[1] * to_sun[1]) - 0.3 * P.dist[r, c] / a.radius
            if best is None or s > best[0]:
                best = (s, x, y, d)
    if best:
        _, x, y, d = best
        targets["forest_edge"] = {"x": x, "y": y, "dir": [round(d[0], 3), round(d[1], 3)]}
        add("forest_edge_eye", "forest_edge", (x + 50 * d[0], y + 50 * d[1], 1.7), (x, y, 6), 70)
        add("forest_edge_8m", "forest_edge", (x + 8 * d[0], y + 8 * d[1], 1.7), (x, y, 6), 70)

    # --- open field: biggest open grass area
    fl = P.best(ndi.uniform_filter(openg, 40, mode="nearest"), ndi.uniform_filter(openg, 40, mode="nearest") > 0.7)
    if fl:
        x, y, s = fl
        targets["field"] = {"x": x, "y": y, "open_200m": round(s, 3)}
        lx, ly = x - to_sun[0] * 200, y - to_sun[1] * 200    # look away from the sun
        add("field_eye", "field", (x, y, 1.7), (lx, ly, 0.5), 70)
        add("field_60m", "field", (*front(x, y, 250), 60), (x, y, 0), 60)

    # --- road: narrow, straight, open-sky asphalt
    A = lay["asphalt"]
    g = ndi.gaussian_filter(A, 1.0)
    gx, gy = ndi.sobel(g, 1), -ndi.sobel(g, 0)              # gx east, gy north
    Jxx, Jxy, Jyy = (ndi.gaussian_filter(v, 3) for v in (gx * gx, gx * gy, gy * gy))
    tr, det = Jxx + Jyy, Jxx * Jyy - Jxy ** 2
    disc = np.sqrt(np.maximum(tr * tr / 4 - det, 0))
    l1, l2 = tr / 2 + disc, tr / 2 - disc
    coh = np.where(tr > 1e-6, (l1 - l2) / (l1 + l2 + 1e-9), 0)
    theta = 0.5 * np.arctan2(2 * Jxy, Jxx - Jyy) + np.pi / 2  # along-road angle (from +x, counter-clockwise)
    road_ok = (P.frac("asphalt", 10) > 0.5) & (P.frac("asphalt", 40) > 0.12) & (P.frac("asphalt", 40) < 0.4) & \
              (P.frac("forest", 30) < 0.3) & (P.frac("building", 30) < 0.05) & (coh > 0.6)
    best = None
    rr, cc = np.nonzero(road_ok & P.inside)
    sel = slice(None, None, max(1, len(rr) // 20000))
    for r, c in zip(rr[sel], cc[sel]):
        x, y, t = float(P.X[r, c]), float(P.Y[r, c]), float(theta[r, c])
        d = (math.cos(t), math.sin(t))
        cont = min(P.at(P.frac("asphalt", 10), x + s * d[0], y + s * d[1]) for s in (-60, -30, 30, 60, 100))
        if not cont > 0.4:
            continue
        s = cont + float(coh[r, c]) - 0.3 * P.dist[r, c] / a.radius
        if best is None or s > best[0]:
            best = (s, x, y, d)
    if best:
        _, x, y, d = best
        n = (-d[1], d[0])
        targets["road"] = {"x": x, "y": y, "dir": [round(d[0], 3), round(d[1], 3)]}
        add("road_eye", "road", (x + 3 * n[0], y + 3 * n[1], 1.7), (x + 60 * d[0], y + 60 * d[1], 1.0), 70)
        add("road_30m", "road", (x - 60 * d[0], y - 60 * d[1], 30), (x + 100 * d[0], y + 100 * d[1], 0), 70)

    # --- parking lot: a big asphalt area
    lot = P.best(P.frac("asphalt", 60), (P.frac("asphalt", 60) > 0.7) & (P.frac("building", 60) < 0.05) & (P.frac("water", 100) < 0.02))
    if lot:
        x, y, s = lot
        targets["lot"] = {"x": x, "y": y, "asphalt_60m": round(s, 3)}
        add("lot_eye", "lot", (*front(x, y, 30), 1.7), (x - to_sun[0] * 30, y - to_sun[1] * 30, 1.0), 70)

    # --- buildings: a house and a commercial building, seen from open ground 25-40 m in front of a wall
    def building_shot(pred, dist, name, kind):
        cand = [b for b in recs if b["rect"] and pred(b) and math.hypot(b["c"][0] - cx, b["c"][1] - cy) < a.radius]
        cand.sort(key=lambda b: math.hypot(b["c"][0] - cx, b["c"][1] - cy))
        for b in cand[:400]:
            for sgn, ax, h in ((1, "v", "hw"), (-1, "v", "hw"), (1, "u", "hl"), (-1, "u", "hl")):
                nrm = (sgn * b[ax][0], sgn * b[ax][1])
                if nrm[0] * to_sun[0] + nrm[1] * to_sun[1] < 0.2:      # wall must face the sun side (front-lit)
                    continue
                wx, wy = b["c"][0] + nrm[0] * b[h], b["c"][1] + nrm[1] * b[h]
                px, py = wx + nrm[0] * dist, wy + nrm[1] * dist
                line = [(wx + nrm[0] * s, wy + nrm[1] * s) for s in np.linspace(3, dist, 6)]
                if all(P.at(P.b, *q) < 0.05 and P.at(lay["forest"], *q) < 0.3 and P.at(lay["water"], *q) < 0.1 for q in line):
                    targets[name] = {"x": b["c"][0], "y": b["c"][1], "area_m2": round(b["area"]), "eave_m": b["eave"]}
                    add(f"{name}_eye", kind, (px, py, 1.7), (wx, wy, b["eave"] * 0.5), 70)
                    add(f"{name}_150m", kind, (*front(b["c"][0], b["c"][1], 350), 150), (b["c"][0], b["c"][1], 0), 50)
                    return
    building_shot(lambda b: b["kind"] == 0 and 80 < b["area"] < 400, 25, "house", "building")
    building_shot(lambda b: b["kind"] != 0 and 1500 < b["area"] < 20000, 40, "commercial", "building")

    # --- shoreline: land with open water from 40 m out
    W = lay["water"]
    best = None
    rr, cc = np.nonzero((P.frac("water", 30) > 0.2) & (P.frac("water", 30) < 0.6) & P.inside & (W < 0.1))
    sel = slice(None, None, max(1, len(rr) // 20000))
    for r, c in zip(rr[sel], cc[sel]):
        x, y = float(P.X[r, c]), float(P.Y[r, c])
        for k in range(8):
            t = k * math.pi / 4
            d = (math.sin(t), math.cos(t))
            if min(P.at(W, x + s * d[0], y + s * d[1]) for s in (40, 80, 150, 300)) < 0.9:
                continue
            if P.at(W, x - 20 * d[0], y - 20 * d[1]) > 0.1:
                continue
            s = 1 + 0.2 * (d[0] * to_sun[0] + d[1] * to_sun[1]) - 0.3 * P.dist[r, c] / a.radius
            if best is None or s > best[0]:
                best = (s, x, y, d)
    if best:
        _, x, y, d = best
        targets["shore"] = {"x": x, "y": y, "dir": [round(d[0], 3), round(d[1], 3)]}
        add("shore_30m", "water", (x, y, 30), (x + 300 * d[0], y + 300 * d[1], 0), 70)
        add("water_300m", "water", (x + 800 * d[0], y + 800 * d[1], 300), (x, y, 0), 60, "looks back at the shore (back-lit possible)")

    # --- runway: the longest paved runway inside the region
    apath = wdir / "airfield.json"
    if apath.exists():
        rws = [r for r in json.loads(apath.read_text())["runways"]
               if r["length_m"] >= 1000 and math.hypot((r["a"][0] + r["b"][0]) / 2 - cx, (r["a"][1] + r["b"][1]) / 2 - cy) < a.radius]
        if rws:
            r = max(rws, key=lambda q: q["length_m"])
            (ax_, ay_), (bx_, by_) = r["a"], r["b"]
            ln = math.hypot(bx_ - ax_, by_ - ay_)
            u = ((bx_ - ax_) / ln, (by_ - ay_) / ln)
            targets["runway"] = {"airport": r["airport"], "id": r["id"], "a": r["a"], "b": r["b"]}
            add("rwy_eye", "runway", (ax_ - 20 * u[0], ay_ - 20 * u[1], 2.5), (ax_ + 400 * u[0], ay_ + 400 * u[1], 1.5), 70)
            add("rwy_final", "runway", (ax_ - 2000 * u[0], ay_ - 2000 * u[1], 110), (ax_ + 300 * u[0], ay_ + 300 * u[1], 0), 60)

    # --- suburb: mixed houses and trees, top-down for comparison with the ortho
    # houses per hectare (house-kind records, by centroid) over 300 m, with some tree cover
    hc = np.zeros_like(P.b)
    for b in recs:
        if b["kind"] == 0:
            r, c = int((origin[1] - b["c"][1]) / GRID), int((b["c"][0] - origin[0]) / GRID)
            if 0 <= r < hc.shape[0] and 0 <= c < hc.shape[1]:
                hc[r, c] += 1
    houses_ha = ndi.uniform_filter(hc, 60, mode="constant") * 60 * 60 / 9.0
    sub_ok = (houses_ha > 3) & (P.frac("forest", 300) > 0.15) & (P.frac("forest", 300) < 0.6) & (P.frac("water", 300) < 0.1)
    sb = P.best(np.minimum(houses_ha, 8) / 8, sub_ok)
    if sb:
        x, y, _ = sb
        targets["suburb"] = {"x": x, "y": y}
        add("suburb_top_400m", "nadir", (x, y - 3.5, 400), (x, y, 0), 40, "near-nadir, north up: compare with the ortho")
        add("suburb_150m", "suburb", (*front(x, y, 400), 150), (x, y, 0), 60)



def finish(a, centre, lay, targets, shots):
    out = {"version": 1, "world": a.world, "set": a.set, "centre": list(centre), "radius_m": a.radius,
           "sun": SUN, "exposure": EXPOSURE, "size": SIZE, "time": 0,
           "source": "tools/shots.py (picked from m/10, c/10 alpha, b/, airfield.json)", "forest_source": lay["forest_src"],
           "targets": {k: {kk: (round(vv, 1) if isinstance(vv, float) else vv) for kk, vv in v.items()} for k, v in targets.items()},
           "shots": shots}
    dst = ROOT / "reference" / "regions" / "shots" / a.world / f"{a.set}.json"     # harness input, tracked in git
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(out, indent=1))
    print(f"{dst.relative_to(ROOT)}: {len(shots)} shots, targets: {', '.join(targets)}")
    want = BUILDING_TARGETS if a.buildings else {"forest_interior", "forest_edge", "field", "road", "lot", "house", "commercial", "shore", "runway", "suburb"}
    missing = want - set(targets)
    if missing:
        print("  not found in this region:", ", ".join(sorted(missing)))
    if a.review:
        review(a.world, a.set, out["targets"])


BUILDING_TARGETS = {"house", "suburb", "hangar", "dense", "street", "towers"}


def building_set(P, recs, add, front, targets, to_sun, centre, radius, lay, wdir=None):
    """WORKPLAN 5B.1: one shot set that serves a suburb (pax) and a downtown (nyc); a target the region lacks is
    skipped. house 8/30 m, suburb 150 m, hangar 30 m, densest block 400 m nadir, a street with buildings on both
    sides at 2 and 30 m, the tallest towers from a rooftop 150 m and a 1500 m skyline oblique."""
    cx, cy = centre
    near = lambda b: math.hypot(b["c"][0] - cx, b["c"][1] - cy) < radius
    # building height grid (max ridge per GRID cell), for streets and towers
    img = Image.new("I", (P.b.shape[1], P.b.shape[0]), 0)
    d = ImageDraw.Draw(img)
    def elongation(b):
        q = np.array(b["ring"]) - np.mean(b["ring"], 0)
        ev = np.linalg.eigvalsh(q.T @ q)
        return math.sqrt(ev[1] / max(ev[0], 1e-6))
    for b in sorted(recs, key=lambda b: b["ridge"]):
        if elongation(b) > 6:
            continue                     # bridge decks and long sheds the detector calls buildings
        d.polygon([((x - P.origin[0]) / GRID, (P.origin[1] - y) / GRID) for x, y in b["ring"]], fill=int(b["ridge"] * 10))
    H = np.asarray(img, np.float32) / 10.0

    # suburb: most houses per hectare over 300 m
    hc = np.zeros_like(P.b)
    for b in recs:
        if b["kind"] == 0:
            r, c = int((P.origin[1] - b["c"][1]) / GRID), int((b["c"][0] - P.origin[0]) / GRID)
            if 0 <= r < hc.shape[0] and 0 <= c < hc.shape[1]:
                hc[r, c] += 1
    houses_ha = ndi.uniform_filter(hc, 60, mode="constant") * 60 * 60 / 9.0
    sb = P.best(np.minimum(houses_ha, 10) / 10, (houses_ha > 4) & (P.frac("water", 300) < 0.1))
    if sb:
        x, y, _ = sb
        targets["suburb"] = {"x": x, "y": y}
        add("suburb_150m", "suburb", (*front(x, y, 400), 150), (x, y, 0), 60)
        add("suburb_top_400m", "nadir", (x, y - 3.5, 400), (x, y, 0), 40, "near-nadir, north up: compare with the ortho")

    # house: front-lit wall from open ground, at 8 m and 30 m
    hx, hy = (targets["suburb"]["x"], targets["suburb"]["y"]) if "suburb" in targets else (cx, cy)
    for b in sorted((b for b in recs if b["rect"] and b["kind"] == 0 and 80 < b["area"] < 400 and 5 < b["ridge"] < 12 and near(b)),
                    key=lambda b: math.hypot(b["c"][0] - hx, b["c"][1] - hy))[:400]:
        hit = False
        for sgn, ax, h in ((1, "v", "hw"), (-1, "v", "hw"), (1, "u", "hl"), (-1, "u", "hl")):
            nrm = (sgn * b[ax][0], sgn * b[ax][1])
            if nrm[0] * to_sun[0] + nrm[1] * to_sun[1] < 0.2:
                continue
            wx, wy = b["c"][0] + nrm[0] * b[h], b["c"][1] + nrm[1] * b[h]
            line = [(wx + nrm[0] * s, wy + nrm[1] * s) for s in np.linspace(3, 25, 6)]
            if all(P.at(P.b, *q) < 0.05 and P.at(lay["forest"], *q) < 0.3 and P.at(lay["water"], *q) < 0.1 for q in line):
                targets["house"] = {"x": b["c"][0], "y": b["c"][1], "area_m2": round(b["area"]), "ridge_m": b["ridge"]}
                add("house_8m", "building", (wx + nrm[0] * 22, wy + nrm[1] * 22, 8), (wx, wy, b["eave"] * 0.6), 60)
                add("house_30m", "building", (wx + nrm[0] * 55, wy + nrm[1] * 55, 30), (b["c"][0], b["c"][1], 2), 55)
                hit = True
                break
        if hit:
            break

    # hangar: the biggest low, wide building (pax's hangars), seen from the sun side across open apron
    rws = json.loads((wdir / "airfield.json").read_text())["runways"] if wdir and (wdir / "airfield.json").exists() else []
    def to_rwy(x, y):
        best_d = float("inf")
        for r in rws:
            (ax_, ay_), (bx_, by_) = r["a"], r["b"]
            vx, vy = bx_ - ax_, by_ - ay_
            t = max(0.0, min(1.0, ((x - ax_) * vx + (y - ay_) * vy) / max(vx * vx + vy * vy, 1e-6)))
            best_d = min(best_d, math.hypot(x - ax_ - t * vx, y - ay_ - t * vy))
        return best_d
    big = [b for b in recs if 1500 < b["area"] < 40000 and 8 < b["ridge"] < 30 and near(b) and 150 < to_rwy(*b["c"]) < 900]
    if big:
        # hangars open onto a concrete apron: open concrete (concrete minus roofs, which the mask also calls
        # concrete) around them; an office block is ringed by roofs and parking instead
        apron = P.frac("concrete", 300) - P.frac("building", 300)
        b = max(big, key=lambda b: math.sqrt(b["area"]) * np.nan_to_num(max(P.at(apron, *b["c"]), 0.0)))
        dist = math.sqrt(b["area"]) * 1.6 + 40
        targets["hangar"] = {"x": b["c"][0], "y": b["c"][1], "area_m2": round(b["area"]), "ridge_m": b["ridge"]}
        add("hangar_30m", "building", (*front(b["c"][0], b["c"][1], dist), 30), (b["c"][0], b["c"][1], b["ridge"] * 0.4), 60)

    # dense: the most built-up 400 m square, straight down
    dn = P.best(P.frac("building", 400), (P.frac("building", 400) > 0.15) & (P.frac("water", 400) < 0.3))
    if dn:
        x, y, s = dn
        targets["dense"] = {"x": x, "y": y, "built_400m": round(s, 3)}
        add("dense_top_400m", "nadir", (x, y - 3.5, 400), (x, y, 0), 40, "near-nadir, north up: compare with the ortho")

    # street: open pavement with buildings close on both sides, the taller the better; look along it
    tall = ndi.maximum_filter(H, 5)
    best = None
    rr, cc = np.nonzero((P.b < 0.05) & (P.frac("building", 40) > 0.3) & P.inside & (P.frac("water", 150) < 0.2)
                        & (P.frac("asphalt", 20) + P.frac("concrete", 20) > 0.3))
    sel = slice(None, None, max(1, len(rr) // 20000))
    for r, c in zip(rr[sel], cc[sel]):
        x, y = float(P.X[r, c]), float(P.Y[r, c])
        for k in range(8):
            t = k * math.pi / 8
            dv = (math.sin(t), math.cos(t))
            nv = (-dv[1], dv[0])
            along = [P.at(P.b, x + s * dv[0], y + s * dv[1]) for s in range(-120, 121, 10)]
            if not along or max(along) > 0.1:
                continue                      # the street must stay clear 120 m each way
            side = []
            for sg in (1, -1):
                hs = [max(P.at(tall, x + s * dv[0] + sg * o * nv[0], y + s * dv[1] + sg * o * nv[1]) for o in (8, 12, 16, 20)) for s in range(-60, 61, 20)]
                side.append(float(np.nanmean(hs)))
            if min(side) < 6:
                continue                      # buildings on both sides
            wet = [P.at(lay["water"], x + s * dv[0] + sg * 14 * nv[0], y + s * dv[1] + sg * 14 * nv[1])
                   for sg in (1, -1) for s in range(-60, 61, 20)]
            if np.nanmax(wet) > 0.3:
                continue                      # ... on land (a bridge deck reads as a building)
            sc = math.log1p(min(side)) - 0.3 * P.dist[r, c] / radius
            if best is None or sc > best[0]:
                best = (sc, x, y, dv, min(side))
    if best:
        _, x, y, dv, h = best
        targets["street"] = {"x": x, "y": y, "dir": [round(dv[0], 3), round(dv[1], 3)], "wall_m": round(h, 1)}
        add("street_2m", "street", (x - 40 * dv[0], y - 40 * dv[1], 2.0), (x + 120 * dv[0], y + 120 * dv[1], 6), 70)
        add("canyon_30m", "street", (x - 80 * dv[0], y - 80 * dv[1], 30), (x + 150 * dv[0], y + 150 * dv[1], 0), 70)

    # towers: where the tallest buildings stand (only if any reach 60 m)
    t = ndi.uniform_filter(H, int(200 / GRID))
    if H.max() >= 60:
        tw = P.best(t / max(t.max(), 1e-6), t > 0)
        if tw:
            x, y, _ = tw
            targets["towers"] = {"x": x, "y": y, "max_m": round(float(H.max()), 1)}
            add("rooftop_150m", "building", (*front(x, y, 350), 150), (x, y, 40), 60)
            add("skyline_1500m", "overview", (*front(x, y, 4500), 1500), (x, y, 100), 50)
            # 5B.7 budget shot: over the towers at 300 m, looking across them
            add("perf_towers_300m", "perf", (*front(x, y, 1900), 300), (x, y, 40), 60,
                "5B.7: >= 45 fps over the towers at 300 m")


def review(world: str, set_: str, targets: dict) -> None:
    """Contact sheet of every target on the baked imagery (300 m square; runway 3 km), red ring = target,
    yellow line = 50 m toward the camera side for edge/shore, along the road for roads."""
    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    from metrics import ortho
    tiles = []
    for k, t in targets.items():
        x, y = (t["x"], t["y"]) if "x" in t else ((t["a"][0] + t["b"][0]) / 2, (t["a"][1] + t["b"][1]) / 2)
        w = 3000 if k == "runway" else 300
        img = Image.fromarray(ortho(world, x, y, w, w, (400, 400))[0].astype(np.uint8))
        d = ImageDraw.Draw(img)
        d.ellipse((195, 195, 205, 205), outline=(255, 0, 0), width=2)
        if "dir" in t:
            dx, dy = t["dir"]
            d.line((200, 200, 200 + dx * 50 * 400 / w, 200 - dy * 50 * 400 / w), fill=(255, 255, 0), width=2)
        d.rectangle((0, 0, 170, 16), fill=(0, 0, 0))
        d.text((3, 2), k, fill=(255, 255, 255))
        tiles.append(img)
    sheet = Image.new("RGB", (400 * 5, 400 * math.ceil(len(tiles) / 5)))
    for n, img in enumerate(tiles):
        sheet.paste(img, ((n % 5) * 400, (n // 5) * 400))
    dst = ROOT / "renders" / f"targets_{world}_{set_}.jpg"
    sheet.save(dst, quality=88)
    print(f"review: {dst.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
