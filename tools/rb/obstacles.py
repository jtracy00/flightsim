"""Towers, masts, poles, stacks and tanks from the FAA Digital Obstacle File (public domain), WORKPLAN 6.4.

The DOF lists every surveyed obstacle with its height above ground (AGL) and above sea level, its lighting and an
accuracy code (horizontal 1 = ±20 ft ... 4 = ±250 ft ... 5 = ±500 ft). Most entries here are 4D (±76 m), so each one
is snapped to the lidar: the highest nDSM point within its horizontal accuracy (≤ 80 m) whose height is plausibly
the obstacle's (0.75–1.45 × AGL + 3 m, obstacles >= 20 m only: below that crowns and roofs crowd the window) and stands clear of its surroundings (a spike, not a crown). The height drawn is the DOF's (the surveyed value); the lidar's is kept beside it
as a check.

    regions/<r>/obstacles.json  {"source", "obstacles": [{"type", "kind", "x", "y", "agl_m", "lidar_m", "snap_m",
                                  "light", "acc"}], "buildings": [...same for DOF buildings, not drawn: the lidar
                                  buildings carry them; listed for the height check]}

kind: mast (guyed lattice, >= 60 m), lattice (self-supporting tower < 60 m), pole (monopole), stack, tank (water
tower), pylon (transmission tower), turbine.

Power lines come from the lidar itself (no public-domain line dataset: HIFLD's licence is "government works" with
an unstated upstream): conductors are one-pixel lines of returns over cleared ground in the 1 m nDSM, chained,
joined across gaps and simplified; pylons are the spikes on them standing in open surroundings. A run with two or
more pylons 120-480 m apart is transmission (its other pylons placed at the measured spacing), the rest are
distribution lines on poles every ~45 m.
    "lines": [{"kind", "pts": [[x, y], ...], "wire_m", "span_m", "pylons": [[x, y, h, seen_in_lidar], ...]}] light: R red, D dual red/white, W white strobe, N none (DOF codes).
"""
from __future__ import annotations

import csv
import io
import json
import math
import zipfile

import numpy as np

from . import net
from .spec import Region
from .spec import fspaths as _fsp  # noqa: E402

URL = "https://aeronav.faa.gov/Obst_Data/DAILY_DOF_CSV.ZIP"
FT = 0.3048
H_ACC_FT = {"1": 20, "2": 50, "3": 100, "4": 250, "5": 500, "6": 1000, "7": 3000}
SKIP = {"BRIDGE", "CATENARY", "SIGN", "FENCE", "SOLAR PANELS", "ELEVATOR", "CRANE", "NAVAID", "AG EQUIP"}


def _kind(t: str, agl: float) -> str:
    t = t.upper()
    if "T-L" in t or "UTILITY" in t:
        return "pylon"
    if "STACK" in t or "CHIMNEY" in t:
        return "stack"
    if "TANK" in t or "SILO" in t:
        return "tank"
    if "WINDMILL" in t or "WIND" in t:
        return "turbine"
    if "POLE" in t or "ANTENNA" in t or "LIGHTHOUSE" in t or "VERTICAL" in t:
        return "pole"
    if "TOWER" in t or "TWR" in t:
        return "mast" if agl >= 60 else "lattice"
    return "pole"


def fetch() -> "Path":
    d = net.SOURCES / "faa" / "dof"
    d.mkdir(parents=True, exist_ok=True)
    z = d / "DAILY_DOF_CSV.ZIP"
    if not z.exists():
        _get(URL, z)
    return z


def _get(url, path):
    import requests
    part = path.with_suffix(".part")
    with requests.get(url, headers={"User-Agent": net.UA}, stream=True, timeout=120) as r:
        r.raise_for_status()
        with open(part, "wb") as f:
            for b in r.iter_content(1 << 20):
                f.write(b)
    part.rename(path)


class Ndsm:
    """The region's 1 m nDSM tiles (cache/<slug>/lidar/<i>_<j>_ndsm.tif), sampled by window."""

    def __init__(self, slug: str):
        import rasterio
        self.tiles = []
        for p in sorted((_fsp.CACHE / slug / "lidar").glob("*_ndsm.tif")):
            with rasterio.open(p) as d:
                self.tiles.append((d.bounds, p))

    def window_max(self, x: float, y: float, r: float):
        """(height, x, y) of the highest point within r of (x, y), in UTM; None without lidar."""
        import rasterio
        from rasterio.windows import from_bounds
        best = None
        for b, p in self.tiles:
            if b.right < x - r or b.left > x + r or b.top < y - r or b.bottom > y + r:
                continue
            with rasterio.open(p) as d:
                w = from_bounds(max(b.left, x - r), max(b.bottom, y - r), min(b.right, x + r), min(b.top, y + r), d.transform)
                w = w.round_offsets().round_lengths()
                a = d.read(1, window=w).astype(np.float32)
                if not a.size:
                    continue
                a[a == d.nodata] = -1
                t = d.window_transform(w)
                jj, ii = np.mgrid[0:a.shape[0], 0:a.shape[1]]
                px = t.c + (ii + 0.5) * t.a
                py = t.f + (jj + 0.5) * t.e
                a[(px - x) ** 2 + (py - y) ** 2 > r * r] = -1
                yield a, px, py
        return best


def _snap(nd: Ndsm, x: float, y: float, agl: float, r: float):
    """Highest lidar point within r whose height is plausible for this obstacle, nearest the DOF point on ties."""
    best = None
    for a, px, py in nd.window_max(x, y, r):
        # a mast is a spike: well above the median of a 6-10 m ring around it (a tree crown is not, nor a roof)
        from scipy import ndimage as ndi
        yy, xx = np.mgrid[-10:11, -10:11]
        ring = (np.hypot(yy, xx) >= 6) & (np.hypot(yy, xx) <= 10)
        around = ndi.percentile_filter(np.maximum(a, 0), 60, footprint=ring, mode="nearest")
        ok = (a >= 0.75 * agl) & (a <= 1.45 * agl + 3) & (a - around >= 0.4 * a)
        if not ok.any():
            continue
        # tallest plausible return; 2 m height ties broken toward the listed position
        score = np.where(ok, a - 0.02 * np.hypot(px - x, py - y), -1e9)
        k = np.unravel_index(np.argmax(score), a.shape)
        cand = (float(a[k]), float(px[k]), float(py[k]))
        if best is None or cand[0] - 0.02 * math.hypot(cand[1] - x, cand[2] - y) > best[0] - 0.02 * math.hypot(best[1] - x, best[2] - y):
            best = cand
    return best


REC = np.dtype([("x", "<u2"), ("y", "<u2"), ("h", "u1"), ("r", "u1"), ("rn", "u1"), ("re", "u1"), ("rs", "u1"), ("rw", "u1")])


def footprint_m(o: dict) -> float:
    """Radius the structure occupies at the ground (as src/obstacles.ts builds it), plus 3 m."""
    h = o["agl_m"]
    rb = {"lattice": max(1.2, h * 0.075), "pylon": max(2.2, h * 0.16) * 1.42, "mast": 1.2, "stack": max(1.2, h * 0.035) * 1.3,
          "tank": 1.4 if h > 15 else max(3, h * 0.9), "turbine": 2.2}.get(o["kind"], max(0.3, h * 0.012) * 1.6)
    return rb + 3.0


def _clear_trees(slug: str, obs: list, lines: list | None = None) -> int:
    """The lidar tree detector reads a tower's spike as a crown and a conductor as a row of crowns: drop trees inside
    a structure and on the wires (t/ tiles; the detector's originals kept in cache/<slug>/t_orig)."""
    import region as reg
    S9 = 655360.0 / 2 ** 9
    tdir = reg.region_dir(slug) / "t"
    if not tdir.exists() or not (obs or lines):
        return 0
    import shapely
    from shapely.geometry import LineString, box
    # the detector reads conductors as a row of crowns; transmission corridors are kept clear by the utility
    wires = [(LineString(l["pts"]), 12.0 if l["kind"] == "transmission" and l.get("spacing_m", 0) >= 220 else 4.0) for l in (lines or []) if len(l["pts"]) >= 2]
    import hashlib
    odir = _fsp.CACHE / slug / "t_orig"
    odir.mkdir(parents=True, exist_ok=True)
    bf = odir / "edited.json"
    book = json.loads(bf.read_text()) if bf.exists() else {}

    def put(f, data):
        if f.read_bytes() != data:
            f.write_bytes(data)
        if data != (odir / f.name).read_bytes():
            book[f.name] = hashlib.sha1(data).hexdigest()
        else:
            book.pop(f.name, None)
    removed, counts = 0, {}
    for f in sorted(tdir.glob("*.bin")):
        i, j = map(int, f.stem.split("_"))
        x0, y0 = -655360.0 / 2 + i * S9, -655360.0 / 2 + j * S9
        near = [o for o in obs if x0 - 40 <= o["x"] <= x0 + S9 + 40 and y0 - 40 <= o["y"] <= y0 + S9 + 40]
        tile = box(x0 - 20, y0 - 20, x0 + S9 + 20, y0 + S9 + 20)
        lnear = [(g, w) for g, w in wires if g.intersects(tile)]
        # filter from the detector's own output, kept in the cache (so reruns are idempotent); a tile whose hash
        # isn't the one this stage wrote was rewritten by the trees stage and becomes the new original
        orig = odir / f.name
        cur = f.read_bytes()
        if orig.exists() and book.get(f.name) == hashlib.sha1(cur).hexdigest():
            b = orig.read_bytes()                 # t/ holds what this stage wrote: start again from the original
        else:
            b = cur                               # first edit, or the trees stage rewrote the tile
            orig.write_bytes(b)
            book.pop(f.name, None)
        n = int(np.frombuffer(b[:4], np.uint32)[0])
        t = np.frombuffer(b, REC, offset=4, count=n)
        counts[f.stem] = n
        if not near and not lnear:
            put(f, b)
            continue
        tx, ty = x0 + t["x"] / 50.0, y0 + t["y"] / 50.0
        keep = np.ones(n, bool)
        for o in near:
            keep &= np.hypot(tx - o["x"], ty - o["y"]) > footprint_m(o)
        for g, w in lnear:
            cand = np.flatnonzero(keep)
            if len(cand):
                dist = shapely.distance(g, shapely.points(tx[cand], ty[cand]))
                keep[cand[dist <= w]] = False
        if keep.all():
            put(f, b)
            continue
        removed += int((~keep).sum())
        k = t[keep]
        put(f, np.uint32(len(k)).tobytes() + k.tobytes())
        counts[f.stem] = len(k)
    bf.write_text(json.dumps(book))
    if True:
        m = reg.load(slug)
        lay = m["layers"]["trees"]
        lay["tiles"] = {**lay.get("tiles", {}), **{k: v for k, v in counts.items() if k in lay.get("tiles", {})}}
        reg.save(slug, m)
    return removed


def st_obstacles(r: Region) -> dict:
    from pyproj import Transformer
    import region as reg
    z = fetch()
    lo0, la0, lo1, la1 = r.box_lonlat(100.0)
    tr = Transformer.from_crs(4326, r.epsg, always_xy=True)       # DOF is NAD83 decimal degrees (~WGS84 at 1 m)
    cx, cy = r.centre
    nd = Ndsm(r.slug)
    obs, bldg = [], []
    with zipfile.ZipFile(z) as zf, zf.open("DOF.CSV") as f:
        for row in csv.DictReader(io.TextIOWrapper(f, "latin-1")):
            la, lo = float(row["LATDEC"]), float(row["LONDEC"])
            if not (lo0 <= lo <= lo1 and la0 <= la <= la1):
                continue
            ux, uy = tr.transform(lo, la)
            if abs(ux - cx) > r.half or abs(uy - cy) > r.half:
                continue
            t = row["TYPE"].strip().upper()
            if t in SKIP:
                continue
            agl = int(row["AGL"]) * FT
            acc = row["ACCURACY"].strip()
            rad = min(80.0, max(15.0, H_ACC_FT.get(acc[:1], 250) * FT))
            rec = {"type": t, "x": round(ux - cx, 1), "y": round(uy - cy, 1), "agl_m": round(agl, 1),
                   "amsl_m": round(int(row["AMSL"]) * FT, 1), "light": row["LIGHTING"].strip() or "U", "acc": acc,
                   "mark": row["MARKING"].strip() or "U", "oas": row["OAS"].strip(), "quantity": int(row["QUANTITY"] or 1)}
            s = _snap(nd, ux, uy, agl, rad) if nd.tiles and agl >= 20 else None
            if s:
                rec["lidar_m"] = round(s[0], 1)
                rec["snap_m"] = round(math.hypot(s[1] - ux, s[2] - uy), 1)
                if t not in ("BLDG", "BLDG-TWR"):
                    rec["x"], rec["y"] = round(s[1] - cx, 1), round(s[2] - cy, 1)
            if t in ("BLDG", "BLDG-TWR"):
                bldg.append(rec)
                continue
            rec["kind"] = _kind(t, agl)
            if any(abs(o["x"] - rec["x"]) < 3 and abs(o["y"] - rec["y"]) < 3 and abs(o["agl_m"] - rec["agl_m"]) < 1 for o in obs):
                continue                          # the same structure filed twice (two studies)
            obs.append(rec)
    # not in a dense city: there the nDSM's long thin raised features are elevated rail, catenary, pier-roof
    # ridges and crane rails (nyc, all 34 checked against the photo were false), and Manhattan's lines are buried
    dense = bool(reg.load(r.slug).get("layers", {}).get("buildings", {}).get("dense_urban"))
    lines = supports(_merge(power_lines(r.slug, r)), _Surface(r.slug, r)) if nd.tiles and not dense else []
    poles = [{"kind": "pylon", "agl_m": p[2], "x": p[0], "y": p[1]} for l in lines if l["kind"] == "transmission" for p in l["pylons"]]
    removed = _clear_trees(r.slug, obs + poles, lines)
    out = reg.region_dir(r.slug) / "obstacles.json"
    out.write_text(json.dumps({"source": f"FAA Digital Obstacle File ({URL})", "obstacles": obs, "buildings": bldg, "lines": lines}, indent=0))
    m = reg.load(r.slug)
    m["files_extra"] = sorted(set(m.get("files_extra", [])) | {"obstacles.json"})
    reg.save(r.slug, m)
    reg.add_source(r.slug, {"name": "FAA Digital Obstacle File (daily)", "url": URL, "licence": "public domain (FAA)",
                            "used_for": "towers, masts, poles, stacks, tanks: obstacles.json (heights as surveyed; positions snapped to the lidar)"})
    snapped = [o for o in obs if "lidar_m" in o]
    dh = [abs(o["lidar_m"] - o["agl_m"]) for o in snapped]
    return {"obstacles": len(obs), "trees_removed": removed, "lines": len(lines),
            "line_km": {k: round(sum(l["span_m"] for l in lines if l["kind"] == k) / 1000, 2) for k in ("transmission", "distribution")}, "snapped": len(snapped), "buildings_listed": len(bldg),
            "lidar_vs_dof_median_m": round(float(np.median(dh)), 1) if dh else None,
            "kinds": {k: sum(1 for o in obs if o["kind"] == k) for k in sorted({o["kind"] for o in obs})}}


# ---- transmission lines from the lidar (WORKPLAN 6.4) -------------------------------------------------------------
# A conductor shows in the 1 m nDSM as a one-pixel line of returns 8-40 m up over open ground (the corridor is
# cleared), the pylons as spikes on it. Wire pixels: well above the 7 m grey opening of the surface (thin), at most
# 2 m across; long straight chains of them become lines, simplified to the pylons' angle points.

def _wire_pixels(h: np.ndarray) -> np.ndarray:
    from scipy import ndimage as ndi
    g = np.maximum(h, 0)
    base = ndi.grey_opening(g, size=(7, 7))
    thin = (g >= 7) & (g <= 60) & (g - base >= 0.7 * g)
    # nothing wide: a crown or a roof edge survives a 3 m opening, a wire doesn't
    wide = ndi.binary_opening(g >= 5, structure=np.ones((3, 3), bool))
    return thin & ~ndi.binary_dilation(wide, iterations=2)


def _rdp(p: np.ndarray, eps: float) -> list[int]:
    if len(p) < 3:
        return list(range(len(p)))
    a, b = p[0], p[-1]
    d = b - a
    L = np.hypot(*d) or 1.0
    dist = np.abs((p[:, 0] - a[0]) * d[1] - (p[:, 1] - a[1]) * d[0]) / L
    k = int(np.argmax(dist))
    if dist[k] <= eps:
        return [0, len(p) - 1]
    left = _rdp(p[:k + 1], eps)
    right = _rdp(p[k:], eps)
    return left[:-1] + [k + i for i in right]


def power_lines(slug: str, r: Region) -> list[dict]:
    """[{"pts": [[x, y], ...] (region metres, angle points), "wire_m": median conductor height, "pylons": [[x, y, h]]}]"""
    import rasterio
    from scipy import ndimage as ndi
    cx, cy = r.centre
    pts_all = []
    for p in sorted((_fsp.CACHE / slug / "lidar").glob("*_ndsm.tif")):
        with rasterio.open(p) as d:
            a = d.read(1).astype(np.float32)
            a[a == d.nodata] = 0
            t = d.transform
        w = _wire_pixels(a)
        jj, ii = np.nonzero(w)
        pts_all.append(np.stack([t.c + (ii + 0.5) * t.a - cx, t.f + (jj + 0.5) * t.e - cy, a[jj, ii]], 1))
    if not pts_all:
        return []
    P = np.concatenate(pts_all)
    if not len(P):
        return []
    # chains: wire pixels within 6 m of each other (a gap where the wire crosses a crown or a road), on a 2 m grid
    G = 2.0
    x0, y0 = P[:, 0].min() - 10, P[:, 1].min() - 10
    W, H = int((P[:, 0].max() - x0) / G) + 12, int((P[:, 1].max() - y0) / G) + 12
    grid = np.zeros((H, W), bool)
    gi, gj = ((P[:, 0] - x0) / G).astype(int), ((P[:, 1] - y0) / G).astype(int)
    grid[gj, gi] = True
    lab, n = ndi.label(ndi.binary_dilation(grid, iterations=3), structure=np.ones((3, 3)))
    pl = lab[gj, gi]
    lines = []
    for k in range(1, n + 1):
        q = P[pl == k]
        if len(q) < 25:
            continue
        c = q[:, :2].mean(0)
        u, s, vt = np.linalg.svd(q[:, :2] - c, full_matrices=False)
        ax = vt[0]
        t = (q[:, :2] - c) @ ax
        span = t.max() - t.min()
        if span < 80 or len(q) < span * 0.12:
            continue                                  # short, or too sparse to be a strung conductor
        # order along the main axis, smooth in 20 m bins (several conductors -> one corridor centre), simplify
        o = np.argsort(t)
        q, t = q[o], t[o]
        bins = np.arange(t.min(), t.max() + 20, 20)
        cen = []
        for b0 in bins:
            m = (t >= b0) & (t < b0 + 20)
            if m.sum() >= 2:
                cen.append(np.median(q[m, :2], 0))
        cen = np.array(cen)
        if len(cen) < 4:
            continue
        perp = (q[:, :2] - c) @ np.array([-ax[1], ax[0]])
        keep = _rdp(cen, 4.0)
        poly = cen[keep]
        # straightness check: corridor pixels within 8 m of the simplified line
        from shapely.geometry import LineString, Point
        ls = LineString(poly)
        dd = np.array([ls.distance(Point(x, y)) for x, y in q[::max(1, len(q) // 400), :2]])
        if np.mean(dd < 8) < 0.85:
            continue
        lines.append({"pts": [[round(float(x), 1), round(float(y), 1)] for x, y in poly], "wire_m": round(float(np.median(q[:, 2])), 1),
                      "span_m": round(float(ls.length), 0), "pixels": int(len(q))})
    return lines


def _merge(lines: list[dict], gap: float = 90.0, ang: float = 15.0) -> list[dict]:
    """Join runs whose ends meet within gap metres heading the same way (a wire lost over a crown or a road)."""
    L = [dict(l, pts=[list(p) for p in l["pts"]]) for l in lines]
    def dirn(a, b):
        d = np.subtract(b, a); return d / (np.hypot(*d) or 1)
    changed = True
    while changed:
        changed = False
        for i in range(len(L)):
            for j in range(len(L)):
                if i == j or L[i] is None or L[j] is None:
                    continue
                for ri in (False, True):
                    for rj in (False, True):
                        a = L[i]["pts"][::-1] if ri else L[i]["pts"]
                        b = L[j]["pts"][::-1] if rj else L[j]["pts"]
                        e, s = a[-1], b[0]
                        g = math.hypot(s[0] - e[0], s[1] - e[1])
                        if g > gap:
                            continue
                        da, db = dirn(a[-2], a[-1]), dirn(b[0], b[1])
                        dj = dirn(e, s) if g > 1 else da
                        if np.dot(da, db) < math.cos(math.radians(ang)) or np.dot(da, dj) < math.cos(math.radians(ang)):
                            continue
                        n_a, n_b = L[i]["pixels"], L[j]["pixels"]
                        L[i] = {"pts": a + b, "wire_m": round((L[i]["wire_m"] * n_a + L[j]["wire_m"] * n_b) / (n_a + n_b), 1),
                                "pixels": n_a + n_b}
                        L[j] = None
                        changed = True
                        break
                    if changed: break
                if changed: break
            if changed: break
    out = []
    for l in L:
        if l is None:
            continue
        p = np.array(l["pts"])
        l["pts"] = [[round(float(x), 1), round(float(y), 1)] for x, y in p[_rdp(p, 4.0)]]
        l["span_m"] = round(float(np.sum(np.hypot(*np.diff(p, axis=0).T))), 0)
        out.append(l)
    return out


class _Surface:
    """nDSM sampler over the region (tiles loaded on demand)."""
    def __init__(self, slug, r):
        self.slug, self.c = slug, r.centre
        self.tiles = {}
        import rasterio
        for p in sorted((_fsp.CACHE / slug / "lidar").glob("*_ndsm.tif")):
            with rasterio.open(p) as d:
                self.tiles[p] = (d.bounds, None, d.transform, d.nodata)

    def at(self, x, y):
        import rasterio
        X, Y = x + self.c[0], y + self.c[1]
        for p, (b, a, t, nd) in self.tiles.items():
            if b.left <= X < b.right and b.bottom <= Y < b.top:
                if a is None:
                    with rasterio.open(p) as d:
                        a = d.read(1).astype(np.float32)
                    a[a == nd] = 0
                    self.tiles[p] = (b, a, t, nd)
                i, j = int((X - t.c) / t.a), int((Y - t.f) / t.e)
                return float(a[min(max(j, 0), a.shape[0] - 1), min(max(i, 0), a.shape[1] - 1)])
        return 0.0


def supports(lines: list[dict], surf: _Surface) -> list[dict]:
    """Pylons: spikes along the line at least 5 m above its conductors; with two or more 120-480 m apart the line is
    transmission and the rest of its supports are interpolated at that spacing, else distribution on poles ~45 m apart."""
    for l in lines:
        p = np.array(l["pts"], float)
        seg = np.hypot(*np.diff(p, axis=0).T)
        s_tot = float(seg.sum())
        st = np.arange(0, s_tot, 1.0)
        cum = np.concatenate([[0], np.cumsum(seg)])
        xy = np.stack([np.interp(st, cum, p[:, 0]), np.interp(st, cum, p[:, 1])], 1)
        k = np.clip(np.searchsorted(cum, st, side="right") - 1, 0, len(seg) - 1)
        d = (p[k + 1] - p[k]) / seg[k, None]
        nrm = np.stack([-d[:, 1], d[:, 0]], 1)
        hmax = np.array([max(surf.at(*(q + nrm[i] * o)) for o in (-6, -3, 0, 3, 6)) for i, q in enumerate(xy)])
        thr = l["wire_m"] + 5.0
        peaks = []
        for i in np.argsort(-hmax):
            if hmax[i] < thr:
                break
            if hmax[i] > 70:
                continue
            if not all(abs(st[i] - st[j]) > 80 for j in peaks):
                continue
            # a pylon stands in its cleared corridor: low surroundings 9 m out (a crown over the wire doesn't)
            q = xy[i]
            ring = np.median([surf.at(q[0] + 9 * math.cos(a), q[1] + 9 * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 12, endpoint=False)])
            if ring < 0.35 * hmax[i]:
                peaks.append(i)
        peaks.sort()
        sp = np.diff(st[peaks]) if len(peaks) > 1 else np.array([])
        good = sp[(sp >= 120) & (sp <= 480)]
        if len(good) >= 1 and l["wire_m"] >= 9:
            l["kind"] = "transmission"
            spacing = float(np.median(good))
            h = float(np.median(hmax[peaks]))
            pos = list(st[peaks])
            # fill gaps (and the ends) at the measured spacing
            full = []
            anchors = [0.0] + pos + [s_tot]
            for a, b in zip(anchors[:-1], anchors[1:]):
                n = max(1, round((b - a) / spacing))
                full += [a + (b - a) * q / n for q in range(n)]
            full.append(s_tot)
            full = sorted(set(round(v, 1) for v in full))
            l["pylons"] = [[round(float(np.interp(s, cum, p[:, 0])), 1), round(float(np.interp(s, cum, p[:, 1])), 1),
                            round(h, 1), 1 if any(abs(s - q) < 3 for q in pos) else 0] for s in full]
            l["spacing_m"] = round(spacing, 0)
        else:
            l["kind"] = "distribution"
            n = max(1, round(s_tot / 45.0))
            l["pylons"] = [[round(float(np.interp(s_tot * q / n, cum, p[:, 0])), 1), round(float(np.interp(s_tot * q / n, cum, p[:, 1])), 1),
                            round(l["wire_m"] + 1.5, 1), 0] for q in range(n + 1)]
    return lines
