"""City streets (WORKPLAN 13.3): between tall buildings the photo shows leaning walls, shadows and traffic smears, not a
street. Where buildings line both sides of a TIGER street, the ground between them is redrawn as what is there: asphalt
between kerbs, concrete sidewalks up to the facades, crosswalks at the junctions. It goes into the photo and the
material mask (so it holds at every distance and costs nothing to draw) and into regions/<r>/r/<tile>.json, beside TIGER's
own lines, for what stands along the street (src/scatter_worker.ts keeps trees off the roadway):

    "s": [[roadway_half_width_m, sidewalk_m, x0, y0, x1, y1, ...], ...]   fitted centrelines, one a block

How a block (one edge between junctions) is fitted: every 4 m a ray goes out each way to the first building. The block
counts as a city street when both sides hit on most rays within REACH_M. The gap between the two building lines (a low
percentile: doors and setbacks don't count) gives the centre, so TIGER's few metres of error drop out, and the width.
The roadway's share of it is fitted to New York's standard sections (60 ft: 34 ft roadway; 100 ft: 70 ft).
A block that fails keeps its photo: suburbs, parks, plazas, waterfronts, highways.
"""
from __future__ import annotations

import json
import math

import numpy as np

CLASSES = (1, 2, 4, 6)      # secondary, local, service, alley (highways and ramps are often on viaducts)
REACH_M = 30.0              # farthest building line from the centreline
STEP = 4.0
FRONT = 0.6                 # share of rays each side that must find a building
END_M = 9.0                 # stations this near a junction look down the cross street: left out of the fit
WALK_RGB, KERB_RGB, PAINT_RGB = (172, 168, 161), (188, 185, 178), (206, 206, 202)
CROSS_M, CROSS_GAP = 3.2, 1.0     # crosswalk depth and its distance from the crossing kerb line


def section(W: float) -> tuple[float, float]:
    """(roadway half width, sidewalk width) in a gap of W metres between building lines."""
    if W < 7.5:
        return W / 2, 0.0                                    # alley: paved wall to wall
    walk = float(np.interp(W, [7.5, 11, 15, 18.3, 24, 30.5, 45], [1.0, 1.9, 3.0, 4.0, 4.8, 4.9, 6.0]))
    return min(W / 2 - walk, 14.0), walk


def model(slug: str) -> list[dict]:
    """Fitted blocks of the whole region (one pass, so neighbouring tiles draw the same street)."""
    import shapely
    from shapely.geometry import LineString
    import region as reg
    wdir = reg.region_dir(slug)
    lines, polys = [], []
    for p in sorted((wdir / "r").glob("*.json")):
        for r in json.loads(p.read_text())["r"]:
            if int(r[0]) in CLASSES and len(r) >= 6:
                lines.append(LineString(np.array(r[2:], float).reshape(-1, 2)))
    for p in sorted((wdir / "b").glob("*.json")):
        for b in json.loads(p.read_text())["b"]:
            if isinstance(b, dict) and b["r"] > 3.0:
                polys.append(shapely.Polygon(np.array(b["o"], float).reshape(-1, 2)))
    if not lines or not polys:
        return []
    polys = np.array(polys, object)
    polys[~shapely.is_valid(polys)] = shapely.buffer(polys[~shapely.is_valid(polys)], 0)
    tree = shapely.STRtree(polys)
    net = shapely.unary_union(shapely.set_precision(np.array(lines, object), 0.25), grid_size=0.25)   # noded at junctions
    edges = [g for g in getattr(net, "geoms", [net]) if g.length >= 3.0]
    out = []
    X, N, own = [], [], []
    for e, g in enumerate(edges):
        t = np.arange(min(END_M, g.length / 2), max(g.length - END_M, g.length / 2) + 0.01, STEP)
        a, b = shapely.get_coordinates(shapely.line_interpolate_point(g, np.maximum(t - 2, 0))), shapely.get_coordinates(shapely.line_interpolate_point(g, np.minimum(t + 2, g.length)))
        d = b - a
        d /= np.maximum(np.hypot(d[:, 0], d[:, 1]), 1e-6)[:, None]
        X.append((a + b) / 2); N.append(np.stack([-d[:, 1], d[:, 0]], 1)); own += [e] * len(t)
    X, N, own = np.concatenate(X), np.concatenate(N), np.array(own)
    hit = np.full((2, len(X)), np.nan)
    pts = shapely.points(X)
    inside = np.zeros(len(X), bool)
    inside[tree.query(pts, predicate="within")[0]] = True
    for s, sg in enumerate((1.0, -1.0)):
        rays = shapely.linestrings(np.stack([X, X + sg * N * REACH_M], 1))
        i, k = tree.query(rays, predicate="intersects")
        dd = shapely.distance(pts[i], shapely.intersection(rays[i], polys[k]))
        best = np.full(len(X), np.inf)
        np.minimum.at(best, i, dd)
        hit[s] = np.where(np.isfinite(best), best, np.nan)
    for e, g in enumerate(edges):
        m = own == e
        L, R, n = hit[0, m], hit[1, m], int(m.sum())
        rec = {"g": np.array(g.coords), "ok": False}
        if n and inside[m].mean() < 0.3 and min(np.isfinite(L).mean(), np.isfinite(R).mean()) >= FRONT:
            dl, dr = float(np.nanpercentile(L, 30)), float(np.nanpercentile(R, 30))
            W = dl + dr
            if 3.5 <= W <= 46:
                hw, walk = section(W)
                rec.update(ok=True, W=W, shift=(dl - dr) / 2, hw=hw, walk=walk)
        out.append(rec)
    ends: dict = {}
    for e, r in enumerate(out):
        for z in (0, -1):
            ends.setdefault(tuple(np.round(r["g"][z], 1)), []).append((e, z))
    # a short block (under ~5 stations: between twin junctions) is a street when the blocks at both ends are
    for r in out:
        if r["ok"] or LineString(r["g"]).length > 40:
            continue
        nb = [[out[e] for e, _ in ends[tuple(np.round(r["g"][z], 1))] if out[e] is not r and out[e]["ok"]] for z in (0, -1)]
        if nb[0] and nb[1]:
            q = min((x for s in nb for x in s), key=lambda x: x["W"])
            r.update(ok=True, W=q["W"], shift=0.0, hw=q["hw"], walk=q["walk"])
    # junctions: how wide the crossing roadway is, at each end of each block
    for k, legs in ends.items():
        for e, z in legs:
            r = out[e]
            r.setdefault("x", {})[z] = 0.0
            if not r["ok"] or len(legs) < 3:
                continue
            d = _dir(r["g"], z)
            cr = [out[f]["hw"] for f, y in legs if f != e and out[f]["ok"] and abs(_cross(d, _dir(out[f]["g"], y))) > 0.6]
            r["x"][z] = max(cr) if cr else 0.0
    keep = []
    for r in out:
        if r["ok"]:
            keep.append({"p": offset(r["g"], r["shift"]), "hw": r["hw"], "walk": r["walk"], "W": r["W"], "x0": r["x"].get(0, 0.0), "x1": r["x"].get(-1, 0.0)})
    return keep


def _dir(g, z):
    a, b = (g[0], g[min(1, len(g) - 1)]) if z == 0 else (g[-1], g[-2])
    d = b - a
    return d / max(np.hypot(*d), 1e-6)


def _cross(a, b):
    return float(a[0] * b[1] - a[1] * b[0])


def offset(g: np.ndarray, s: float) -> np.ndarray:
    d = np.gradient(g, axis=0)
    d /= np.maximum(np.hypot(d[:, 0], d[:, 1]), 1e-6)[:, None]
    return g + np.stack([-d[:, 1], d[:, 0]], 1) * s


def noise(X: np.ndarray, Y: np.ndarray, scale: float, seed: int) -> np.ndarray:
    """Smooth value noise 0..1 on world coordinates: the same in every tile."""
    def h(a, b):
        v = np.sin(a * 127.1 + b * 311.7 + seed * 74.7) * 43758.5453
        return (v - np.floor(v)).astype(np.float32)
    u, v = X / scale, Y / scale
    i, j = np.floor(u), np.floor(v)
    f, g = (u - i).astype(np.float32), (v - j).astype(np.float32)
    f, g = f * f * (3 - 2 * f), g * g * (3 - 2 * g)
    return (h(i, j) * (1 - f) + h(i + 1, j) * f) * (1 - g) + (h(i, j + 1) * (1 - f) + h(i + 1, j + 1) * f) * g


def draw(blocks: list[dict], cm, roof: np.ndarray, tone: tuple) -> tuple | None:
    """(zone, colour, asphalt, roofs) on a mosaic's pixels: where the ground is redrawn, its colour, and where it is roadway."""
    from PIL import Image, ImageDraw
    from scipy import ndimage as ndi
    H, W = cm.a.shape[:2]
    x0, y1, x1, y0 = cm.ox, cm.oy, cm.ox + W * cm.px, cm.oy - H * cm.px
    near = [b for b in blocks if b["p"][:, 0].max() > x0 - 40 and b["p"][:, 0].min() < x1 + 40 and b["p"][:, 1].max() > y0 - 40 and b["p"][:, 1].min() < y1 + 40]
    if not near:
        return None
    im = {k: Image.new("1", (W, H)) for k in ("zone", "road", "cross")}
    dr = {k: ImageDraw.Draw(v) for k, v in im.items()}
    P = lambda q: [((x - cm.ox) / cm.px, (cm.oy - y) / cm.px) for x, y in q]
    def band(d, p, half, ext):
        q = p.copy()
        q[0] -= _dir(p, 0) * ext
        q[-1] -= _dir(p, -1) * ext
        for a, b in zip(q[:-1], q[1:]):
            t = (b - a) / max(np.hypot(*(b - a)), 1e-6)
            n = np.array([-t[1], t[0]]) * half
            d.polygon(P([a + n, b + n, b - n, a - n]), fill=1)
        for c in q[1:-1]:
            (u, v), = P([c]); r = half / cm.px
            d.ellipse([u - r, v - r, u + r, v + r], fill=1)
    for b in near:
        band(dr["zone"], b["p"], b["W"] / 2 + 1.5, 0.0)
        band(dr["road"], b["p"], b["hw"], 2.0)
    for b in near:
        if b["hw"] < 3.2:
            continue
        for z, xw in ((0, b["x0"]), (-1, b["x1"])):
            if xw <= 0:
                continue
            for s in crosswalk(b, z, xw):
                dr["cross"].polygon(P(s), fill=1)
    zone, road, cross = (np.asarray(im[k]).copy() for k in ("zone", "road", "cross"))
    zone &= ~roof
    road &= zone
    # kerb corners are rounded (3.5 m): cut the sidewalk's sharp corners off, buildings counted as solid
    solid = ~road
    r = max(1, round(3.5 / cm.px))
    d_in = ndi.distance_transform_edt(solid)
    core = d_in > r
    rounded = ndi.distance_transform_edt(~core) <= r
    cut = solid & ~rounded & zone
    # only at corners: a thin strip of sidewalk is all cut otherwise
    lab, n = ndi.label(cut)
    if n:
        area = ndi.sum(cut, lab, np.arange(1, n + 1)) * cm.px ** 2
        road |= np.isin(lab, 1 + np.flatnonzero(area < 6.0))
    walk = zone & ~road
    yy, xx = cm.oy - (np.arange(H) + 0.5) * cm.px, cm.ox + (np.arange(W) + 0.5) * cm.px
    X, Y = np.meshgrid(xx, yy)
    col = np.zeros((H, W, 3), np.float32)
    n1, n2, n3 = noise(X, Y, 9.0, 1), noise(X, Y, 1.7, 2), noise(X, Y, 45.0, 3)
    k = 0.90 + 0.10 * n1 + 0.05 * n2 + 0.10 * n3
    k *= 1 - 0.05 * np.clip((noise(X, Y, 13.0, 4) - 0.72) / 0.05, 0, 1)                # resurfaced patches, a touch darker
    col[:] = np.array(tone, np.float32) * k[..., None]
    w = np.array(WALK_RGB, np.float32) * (0.90 + 0.09 * n2 + 0.10 * n3)[..., None]
    col = np.where(walk[..., None], w, col)
    dk = ndi.distance_transform_edt(~road) * cm.px                                     # metres from the kerb, on the walk
    col = np.where((walk & (dk <= 0.33))[..., None], np.array(KERB_RGB, np.float32), col)
    dg = ndi.distance_transform_edt(road | roof) * cm.px
    col = np.where((road & (dg <= 0.45))[..., None], col * 0.82, col)                  # gutter
    col = np.where((cross & road)[..., None], np.array(PAINT_RGB, np.float32) * (0.80 + 0.2 * n2)[..., None], col)
    return zone, col, road, roof


def crosswalk(b: dict, z: int, xw: float) -> list:
    """Bars of the crosswalk over this block at its end z, just outside the crossing roadway."""
    p = b["p"] if z == 0 else b["p"][::-1]
    a, d = p[0], _dir(p, 0)
    L = float(np.hypot(*(p[-1] - p[0])))
    s0 = xw + CROSS_GAP
    if L < 2 * (s0 + CROSS_M) + 6:
        return []
    n = np.array([-d[1], d[0]])
    out = []
    w = 2 * b["hw"] - 0.8
    cnt = max(2, int(w / 1.25))
    for k in range(cnt):
        c = -w / 2 + (k + 0.5) * w / cnt
        q0, q1 = a + d * s0 + n * c, a + d * (s0 + CROSS_M) + n * c
        out.append([q0 + n * 0.31, q1 + n * 0.31, q1 - n * 0.31, q0 - n * 0.31])
    return out


def paint(blocks: list[dict], x0: float, y0: float, x1: float, y1: float) -> list:
    """Lane lines of the blocks that start in this rectangle: white, dashed, between travel lanes of ~3.3 m (a parking
    lane of 2.4 m along each kerb). Same records as the painted lines found in the photo."""
    out = []
    for b in blocks:
        p = b["p"]
        if not (x0 <= p[0, 0] < x1 and y0 <= p[0, 1] < y1):
            continue
        L = float(np.hypot(*np.diff(p, axis=0).T).sum())
        trim0, trim1 = (b[k] + CROSS_GAP + CROSS_M + 1.5 if b[k] > 0 else 0.0 for k in ("x0", "x1"))
        travel = 2 * b["hw"] - 4.8
        lanes = int(round(travel / 3.3))
        if lanes < 2 or L - trim0 - trim1 < 15:
            continue
        s = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(p, axis=0).T))])
        t = np.unique(np.concatenate([[trim0, L - trim1], s[(s > trim0) & (s < L - trim1)]]))
        q = np.stack([np.interp(t, s, p[:, 0]), np.interp(t, s, p[:, 1])], 1)
        for k in range(1, lanes):
            o = offset(q, -travel / 2 + travel * k / lanes)
            out.append([2, 0.12, 0.0, *[round(float(v), 2) for v in o.ravel()]])
    return out


def tone(slug: str, blocks: list[dict]) -> tuple:
    """The region's own sunlit asphalt: the middle of the photo's colour on roadway the mask calls asphalt."""
    from .features import Mosaic, S9_M, lum
    got = []
    big = sorted(blocks, key=lambda b: -b["hw"])[:400]
    for b in big[::10]:
        c = b["p"].mean(0)
        try:
            cm = Mosaic(slug, "c", 11, c[0] - 10, c[1] - 10, c[0] + 10, c[1] + 10)
            mm = Mosaic(slug, "m", 11, c[0] - 10, c[1] - 10, c[0] + 10, c[1] + 10, mode="RGBA")
        except Exception:
            continue
        t = np.linspace(0, 1, 60)[:, None]
        q = b["p"][0] * (1 - t) + b["p"][-1] * t
        v, m = cm.sample(q[:, 0], q[:, 1]), mm.sample(q[:, 0], q[:, 1], 0)
        got.append(v[m > 150])
    a = np.concatenate(got) if got else np.zeros((0, 3))
    if len(a) < 50:
        return (118.0, 118.5, 118.0)
    l = lum(a)
    lit = float(np.median(l[l > np.percentile(l, 40)]))
    g = min(138.0, max(100.0, lit))
    return (g, g * 1.005, g)


def write(slug: str, blocks: list[dict]) -> None:
    """The fitted streets of each level-9 tile (by the block's bounds), into the road files."""
    import region as reg
    from .spec import ROOT
    S = ROOT / 2 ** 9
    for p in sorted((reg.region_dir(slug) / "r").glob("*.json")):
        i, j = (int(v) for v in p.stem.split("_"))
        a, b = -ROOT / 2 + i * S - 15, -ROOT / 2 + j * S - 15
        d = json.loads(p.read_text())
        d["s"] = [[round(q["hw"], 2), round(q["walk"], 2), *[round(float(v), 2) for v in q["p"].ravel()]] for q in blocks
                  if q["p"][:, 0].max() > a and q["p"][:, 0].min() < a + S + 30 and q["p"][:, 1].max() > b and q["p"][:, 1].min() < b + S + 30]
        p.write_text(json.dumps(d, separators=(",", ":")))
