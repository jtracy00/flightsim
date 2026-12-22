"""How far the photo leans tall things off their footprints, per building (WORKPLAN 12.3).

An orthophoto is laid flat on the bare ground, so a roof h metres up is drawn h * tan(view angle) away from where it
stands. All roofs of one flight line lean the same way: the lean per metre of height is measured on 640 m cells by
sliding the outlines, each by its own height, over the photo until they sit on its edges, then every tall building
settles on its own best place close to that. Written into b/<i>_<j>.json as "l": [dx, dy] (m, only when over 0.6 m);
the runtime takes the roof's picture from there and "c", the roof colour, is measured there.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

CELL = 640.0
VMAX = 0.7
MARGIN = 60.0
MAX_SHIFT = 38.0        # what the runtime can encode (buildings_worker.ts LEAN_STEP)


def photo(d: Path, root: float, x0: float, y1: float, size: float, L: int = 12):
    """RGB mosaic (float32) of a square with NW corner (x0, y1), and its pixel size"""
    import region as reg
    S = root / 2 ** L
    px = S / 256
    n = int(round(size / px))
    im = Image.new("RGB", (n, n))
    for i in range(int((x0 + root / 2) // S), int((x0 + size + root / 2) // S) + 1):
        for j in range(int((y1 - size + root / 2) // S), int((y1 + root / 2) // S) + 1):
            p = reg.colour_tile(d, L, f"{i}_{j}")
            if p.exists():
                im.paste(Image.open(p).convert("RGB").crop((1, 1, 257, 257)), (round((-root / 2 + i * S - x0) / px), round((y1 - (-root / 2 + (j + 1) * S)) / px)))
    return np.asarray(im).astype(np.float32), px


def edges(rgb: np.ndarray):
    lum = ndimage.gaussian_filter(rgb.mean(-1), 1.0)
    gy, gx = np.gradient(lum)
    return gx, -gy                                  # x east, y north


def outline(b: dict, step: float = 1.0):
    """points along the walls and the walls' unit normals"""
    r = np.asarray(b["o"], float).reshape(-1, 2)
    P, N = [], []
    for a, c in zip(r, np.roll(r, -1, 0)):
        L = float(np.hypot(*(c - a)))
        if L < 2:
            continue
        t = (np.arange(max(1, int(L / step))) + 0.5) / max(1, int(L / step))
        P.append(a + (c - a) * t[:, None])
        N.append(np.tile([(c - a)[1] / L, -(c - a)[0] / L], (len(t), 1)))
    return (np.concatenate(P), np.concatenate(N)) if P else (np.zeros((0, 2)), np.zeros((0, 2)))


def response(g, x0, y1, px, P, N):
    """edge strength across the wall at points P (.., 2), saturating: one glaring edge must not outvote a street"""
    c = np.clip(((P[..., 0] - x0) / px).astype(np.int32), 0, g[0].shape[1] - 1)
    r = np.clip(((y1 - P[..., 1]) / px).astype(np.int32), 0, g[0].shape[0] - 1)
    e = np.abs(g[0][r, c] * N[..., 0] + g[1][r, c] * N[..., 1])
    return e / (e + 6.0)


def height(b: dict) -> float:
    return 0.5 * (b["e"] + b["r"])


def cell_lean(g, x0, y1, px, bs, rng):
    """(vx, vy, how far the best stands above the rest in sigmas) from the buildings of one cell"""
    P, N, H, W = [], [], [], []
    for b in bs:
        h = height(b)
        if h < 5:
            continue
        p, n = outline(b)
        if len(p) < 12:
            continue
        k = rng.choice(len(p), min(len(p), 80), replace=False)
        P.append(p[k]); N.append(n[k]); H.append(np.full(len(k), h)); W.append(np.full(len(k), 1.0 / math.sqrt(len(k))))
    if len(P) < 6:
        return None
    P, N, H, W = map(np.concatenate, (P, N, H, W))
    if len(P) > 12000:
        k = rng.choice(len(P), 12000, replace=False)
        P, N, H, W = P[k], N[k], H[k], W[k]
    W = W / W.sum()

    def score(vs):
        return np.array([float((response(g, x0, y1, px, P + v * np.minimum(H, MAX_SHIFT / max(1e-6, np.hypot(*v)))[:, None], N) * W).sum()) for v in vs])

    a = np.arange(-VMAX, VMAX + 1e-6, 0.05)
    V = np.stack(np.meshgrid(a, a), -1).reshape(-1, 2)
    V = V[np.hypot(V[:, 0], V[:, 1]) <= VMAX]
    s = score(V)
    v = V[s.argmax()]
    for st in (0.02, 0.01):
        q = v + np.stack(np.meshgrid(np.arange(-3, 4), np.arange(-3, 4)), -1).reshape(-1, 2) * st
        v = q[score(q).argmax()]
    return float(v[0]), float(v[1]), float((s.max() - np.median(s)) / (s.std() + 1e-9)), len(H)


BLOCK = 160.0


def _load(slug: str, bdir: str, k: str):
    import region as reg
    d = reg.region_dir(slug); root = reg.load(slug)["root"]
    S = root / 512
    i, j = map(int, k.split("_"))
    x0, y1 = -root / 2 + i * S - MARGIN, -root / 2 + (j + 1) * S + MARGIN
    rgb, px = photo(d, root, x0, y1, S + 2 * MARGIN)
    doc = json.loads((Path(bdir) / f"{k}.json").read_text())
    return doc, rgb, px, x0, y1, S


def _scan(a):
    slug, bdir, k = a
    doc, rgb, px, x0, y1, S = _load(slug, bdir, k)
    g, bs = edges(rgb), [b for b in doc["b"] if isinstance(b, dict)]
    rng, m, out = np.random.default_rng(1), int(round(S / CELL)), []
    for a_ in range(m):
        for c in range(m):
            cx, cy = x0 + MARGIN + a_ * CELL, y1 - MARGIN - S + c * CELL
            r = cell_lean(g, x0, y1, px, [b for b in bs if 0 <= b["o"][0] - cx < CELL and 0 <= b["o"][1] - cy < CELL], rng)
            if r:
                out.append((cx + CELL / 2, cy + CELL / 2, *r))
    return out


def gradient(R: list) -> np.ndarray:
    """how the lean grows per metre east (vx) and north (vy): 1 / flying height across a strip, ~0 along it"""
    D = {(r[0], r[1]): r for r in R if r[4] > 3}
    k = []
    for ax, step in ((2, (CELL, 0)), (3, (0, CELL))):
        q = [D[(x + step[0], y + step[1])][ax] - r[ax] for (x, y), r in D.items() if (x + step[0], y + step[1]) in D]
        q = np.array([v for v in q if abs(v) < 0.25])           # larger: the seam between two strips
        k.append(float(np.median(q)) / CELL if len(q) >= 12 else 0.0)
    return np.clip(k, 0, 0.0003)


def _apply(a):
    slug, bdir, k, R, grad = a
    doc, rgb, px, x0, y1, S = _load(slug, bdir, k)
    bs = [b for b in doc["b"] if isinstance(b, dict)]
    g = edges(rgb)
    rng = np.random.default_rng(1)
    blocks: dict = {}
    pts = []
    for n, b in enumerate(bs):
        r = np.asarray(b["o"], float).reshape(-1, 2)
        c = (r.min(0) + r.max(0)) / 2
        p, nn = outline(b)
        pts.append((c, p, nn, height(b)))
        blocks.setdefault((int(c[0] // BLOCK), int(c[1] // BLOCK)), []).append(n)
    gain = [0.0, 0.0, 0, 0.0, 0.0]
    for (bx, by), own in blocks.items():
        cen = np.array([(bx + 0.5) * BLOCK, (by + 0.5) * BLOCK])
        # what the cells around say, carried here along the strip's own gradient, and "no lean"
        cand = [np.zeros(2)]
        for r in R:
            if abs(r[0] - cen[0]) < 2.6 * CELL and abs(r[1] - cen[1]) < 2.6 * CELL and r[4] > 2.5:
                v = np.array(r[2:4]) + grad * (cen - np.array(r[:2]))
                if np.hypot(*v) <= VMAX + 0.05:
                    cand.append(v)
        near = [n for a_ in (-1, 0, 1) for b_ in (-1, 0, 1) for n in blocks.get((bx + a_, by + b_), []) if pts[n][3] >= 4 and len(pts[n][1]) >= 12]
        v, alts = cand[0], []
        if near and len(cand) > 1:
            P, N, H, W = [], [], [], []
            for n in near:
                q = rng.choice(len(pts[n][1]), min(60, len(pts[n][1])), replace=False)
                P.append(pts[n][1][q]); N.append(pts[n][2][q]); H.append(np.full(len(q), pts[n][3])); W.append(np.full(len(q), len(q) ** -0.5))
            P, N, H, W = map(np.concatenate, (P, N, H, W))
            if len(P) > 4000:
                q = rng.choice(len(P), 4000, replace=False)
                P, N, H, W = P[q], N[q], H[q], W[q]
            W = W / W.sum()
            sc = np.array([float((response(g, x0, y1, px, P + c * H[:, None], N) * W).sum()) for c in cand])
            # the neighbourhood of cells is right far more often than one street: weigh each by how many others agree
            C = np.stack(cand)
            agree = (np.hypot(*(C[:, None] - C[None]).transpose(2, 0, 1)) < 0.06).sum(1)
            sc = sc + 0.004 * np.minimum(agree, 6)
            v = cand[int(np.argmax(sc))]
            # the best of each other lean measured nearby: where two flight strips meet, the next roof may be on the other
            for n in np.argsort(-sc):
                if all(np.hypot(*(cand[n] - q)) > 0.15 for q in alts) and np.hypot(*(cand[n] - v)) > 0.15 and len(alts) < 3 and agree[n] > 1:
                    alts.append(cand[n])
        for n in own:
            b, (c, p, nn, h) = bs[n], pts[n]
            b.pop("l", None)
            o = (v + grad * (c - cen)) * h
            inn = inside(b) if len(p) >= 12 and h >= 6 else None
            if alts and inn is not None:
                q = [o] + [(a_ + grad * (c - cen)) * h for a_ in alts]
                fit = lambda t: float(response(g, x0, y1, px, p + t, nn).mean()) - 0.4 * green(rgb, x0, y1, px, inn + t)
                e = [fit(t) + (0.03 if k_ == 0 else 0) for k_, t in enumerate(q)]
                o = q[int(np.argmax(e))]
            if len(p) >= 12 and h >= 10 and np.hypot(*o) > 1.5:
                # its own best place: heights and outlines are off by a metre or two
                m = min(5.0, 0.12 * h)
                t = np.arange(-m, m + 0.01, 0.6)
                q = np.stack(np.meshgrid(t, t), -1).reshape(-1, 2)
                e = np.array([float(response(g, x0, y1, px, p + o + d_, nn).mean()) for d_ in q]) - 0.012 * np.hypot(q[:, 0], q[:, 1])
                e -= 0.4 * np.array([green(rgb, x0, y1, px, inn + o + d_) for d_ in q])
                o = o + q[int(e.argmax())]
            f = np.hypot(*o)
            if f > MAX_SHIFT:
                o = o * MAX_SHIFT / f
            if len(p) >= 12 and h >= 10:
                gain[0] += float(response(g, x0, y1, px, p, nn).mean()); gain[1] += float(response(g, x0, y1, px, p + o, nn).mean()); gain[2] += 1
                gain[3] += green(rgb, x0, y1, px, inn); gain[4] += green(rgb, x0, y1, px, inn + o)
            if f > 0.6:
                b["l"] = [round(float(o[0]), 1), round(float(o[1]), 1)]
            if f > 1.5:
                col = roof_colour(rgb, x0, y1, px, b, o)
                if col is not None:
                    b["c"] = col
    (Path(bdir) / f"{k}.json").write_text(json.dumps(doc, separators=(",", ":")))
    return gain


def inside(b, step: float = 2.0) -> np.ndarray:
    """points within the outline"""
    import shapely
    r = np.asarray(b["o"], float).reshape(-1, 2)
    st = max(step, math.sqrt(max(1.0, float(np.prod(np.ptp(r, 0)))) / 200))
    X, Y = np.meshgrid(np.arange(r[:, 0].min() + st / 2, r[:, 0].max(), st), np.arange(r[:, 1].min() + st / 2, r[:, 1].max(), st))
    m = shapely.contains_xy(shapely.Polygon(r).buffer(-0.8), X.ravel(), Y.ravel())
    q = np.stack([X.ravel(), Y.ravel()], -1)[m]
    return q if len(q) else r.mean(0)[None]


def green(rgb, x0, y1, px, P) -> float:
    """share of the points on something green: trees and lawns, hardly ever a roof"""
    c = np.clip(((P[:, 0] - x0) / px).astype(np.int32), 0, rgb.shape[1] - 1)
    r = np.clip(((y1 - P[:, 1]) / px).astype(np.int32), 0, rgb.shape[0] - 1)
    q = rgb[r, c]
    return float((2 * q[:, 1] - q[:, 0] - q[:, 2] > 0.12 * q.sum(1) + 4).mean())


def roof_colour(rgb, x0, y1, px, b, o):
    from PIL import ImageDraw
    r = np.asarray(b["o"], float).reshape(-1, 2) + o
    c0, r0 = np.floor(((r[:, 0].min() - x0) / px, (y1 - r[:, 1].max()) / px)).astype(int)
    c1, r1 = np.ceil(((r[:, 0].max() - x0) / px, (y1 - r[:, 1].min()) / px)).astype(int)
    if c0 < 0 or r0 < 0 or c1 >= rgb.shape[1] or r1 >= rgb.shape[0]:
        return None
    im = Image.new("L", (c1 - c0 + 1, r1 - r0 + 1), 0)
    ImageDraw.Draw(im).polygon([((x - x0) / px - c0, (y1 - y) / px - r0) for x, y in r], fill=1)
    m = np.asarray(im) > 0
    e = ndimage.binary_erosion(m, iterations=2)
    m = e if e.sum() >= 12 else m
    q = rgb[r0:r1 + 1, c0:c1 + 1][m]
    return [int(v) for v in np.median(q, 0)] if len(q) >= 6 else None


def run(slug: str, bdir: Path, keys: list, jobs: int = 6) -> dict:
    """measure on every tile of the region, write into the tiles of `keys`"""
    from concurrent.futures import ProcessPoolExecutor
    al = sorted(p.stem for p in Path(bdir).glob("*_*.json"))
    with ProcessPoolExecutor(jobs) as ex:
        R = [r for q in ex.map(_scan, [(slug, str(bdir), k) for k in al]) for r in q]
        grad = gradient(R)
        G = np.array(list(ex.map(_apply, [(slug, str(bdir), k, R, grad) for k in keys if k in set(al)]))).reshape(-1, 5).sum(0)
    n = max(1, G[2])
    out = {"cells": len(R), "per_km": [round(float(v) * 1000, 3) for v in grad], "tall": int(G[2]),
           "edge_match": [round(float(G[0] / n), 3), round(float(G[1] / n), 3)],
           "green": [round(float(G[3] / n), 4), round(float(G[4] / n), 4)]}
    print(f"  lean: {json.dumps(out)}", flush=True)
    return out


if __name__ == "__main__":
    import sys
    import region
    bd = Path(sys.argv[2]) if len(sys.argv) > 2 else region.region_dir(sys.argv[1]) / "b"
    run(sys.argv[1], bd, sorted(p.stem for p in bd.glob("*_*.json")))
