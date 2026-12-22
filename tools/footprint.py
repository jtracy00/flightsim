"""Regular building outlines from lidar masks (WORKPLAN 12.3: "many buildings have very funky shapes").

A mask from lidar is right about where a building is and wrong about its edge by a cell or two, more where a tree
leans over it. Tracing it gives every one of those errors a corner. Buildings are drawn by people with set squares:
so each part gets the simplest shape that explains its mask. Candidates are a rectangle, right-angled outlines at
several step sizes, and outlines with straight oblique walls (corner lots, bays, curved fronts); each is charged for
the area where it disagrees with the mask plus a price per extra pair of corners, and the cheapest wins. The price
grows with the building: a 2 m2 notch is noise on a school and nothing on a house either.

Coordinates: the block's aligned grid (tools/bldg.py Frame), cells of RES metres; polygons in cell corners, x = col,
y = row.
"""
from __future__ import annotations

import math

import numpy as np
from PIL import Image, ImageDraw
from rasterio.features import shapes
from scipy import ndimage
from shapely.geometry import Polygon

RES = 0.5
MIN_WALL = 1.5            # m: no wall shorter than this
SNAP = math.radians(14)   # walls this close to the building's own axes are put on them
SOFT = 0.2                # weight of cells a tree crown covers: they say little about where the wall is


def raster(poly: Polygon, shape) -> np.ndarray:
    """cells whose centre is inside (PIL fills at pixel centres when the ring is shifted by half a cell)"""
    k = 4                                          # quarter cells: a wall may stand anywhere between two centres
    im = Image.new("L", (shape[1] * k, shape[0] * k), 0)
    d = ImageDraw.Draw(im)
    f = lambda r: [(x * k - 0.5, y * k - 0.5) for x, y in r]
    d.polygon(f(poly.exterior.coords[:-1]), fill=1)
    for h in poly.interiors:
        d.polygon(f(h.coords[:-1]), fill=0)
    return np.asarray(im)[k // 2::k, k // 2::k] > 0


def corner_price(area_m2: float) -> float:
    """m2 of disagreement an extra pair of corners must save"""
    return 1.5 + 0.3 * math.sqrt(area_m2)


def _best_rect(m: np.ndarray, w: np.ndarray) -> list:
    """Axis-aligned rectangle [x0, y0, x1, y1] with the least weighted disagreement (each side moved in turn)."""
    g = np.where(m, 1.0, -w)                       # gain of including a cell
    I = np.pad(g.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    cols, rows = np.nonzero(m.any(0))[0], np.nonzero(m.any(1))[0]
    cs, rs = np.cumsum(m.sum(0)), np.cumsum(m.sum(1))
    q = lambda c, f: int(np.searchsorted(c, f * c[-1]))
    r = [q(cs, .05), q(rs, .05), q(cs, .95) + 1, q(rs, .95) + 1]
    H, W = m.shape
    for _ in range(12):
        old = list(r)
        x = np.arange(0, r[2]); v = I[r[3], r[2]] - I[r[1], r[2]] - I[r[3], x] + I[r[1], x]; r[0] = int(x[np.argmax(v)])
        x = np.arange(r[0] + 1, W + 1); v = I[r[3], x] - I[r[1], x] - I[r[3], r[0]] + I[r[1], r[0]]; r[2] = int(x[np.argmax(v)])
        y = np.arange(0, r[3]); v = I[r[3], r[2]] - I[y, r[2]] - I[r[3], r[0]] + I[y, r[0]]; r[1] = int(y[np.argmax(v)])
        y = np.arange(r[1] + 1, H + 1); v = I[y, r[2]] - I[r[1], r[2]] - I[y, r[0]] + I[r[1], r[0]]; r[3] = int(y[np.argmax(v)])
        if r == old:
            break
    return r


def _rings(m: np.ndarray, min_hole: float) -> tuple[list, list] | None:
    """Outer ring (largest piece) and the holes worth keeping, as cell-corner rings"""
    best = None
    for g, v in shapes(m.astype(np.uint8), mask=m, connectivity=4):
        p = Polygon(g["coordinates"][0], g["coordinates"][1:])
        if best is None or p.area > best.area:
            best = p
    if best is None:
        return None
    return list(best.exterior.coords[:-1]), [list(h.coords[:-1]) for h in best.interiors if Polygon(h).area * RES * RES >= min_hole]


def _centre_walls(ring: list, m: np.ndarray) -> list:
    """Move each axis-aligned wall to the median position of the mask's edge along it (rings alternate x and y)."""
    n = len(ring)
    if n < 4:
        return ring
    p = [list(q) for q in ring]
    lim = int(round(2.0 / RES))
    pos = []
    for k in range(n):
        a, b = ring[k], ring[(k + 1) % n]
        vert = abs(a[0] - b[0]) < 1e-6
        c = a[0] if vert else a[1]
        lo, hi = sorted((a[1], b[1]) if vert else (a[0], b[0]))
        lo, hi = int(round(lo)), int(round(hi))
        if hi - lo > 4:                            # corners are the least certain part of a wall
            lo, hi = lo + 1, hi - 1
        c0 = int(round(c))
        line = (m[lo:hi, max(0, c0 - lim):c0 + lim] if vert else m[max(0, c0 - lim):c0 + lim, lo:hi].T).astype(np.int8)
        if line.shape[0] < 2 or line.shape[1] < 2 * lim:
            pos.append(c)
            continue
        # inside is right of the wall or left of it: from the ring's own mask around it
        inside_after = line[:, lim:].sum() > line[:, :lim].sum()
        s = line.sum(1)
        e = (c0 + lim - s) if inside_after else (c0 - lim + s)
        pos.append(float(np.median(e)))
    for k in range(n):
        a, b = ring[k], ring[(k + 1) % n]
        i = 0 if abs(a[0] - b[0]) < 1e-6 else 1
        p[k][i] = pos[k]
        p[(k + 1) % n][i] = pos[k]
    return [tuple(q) for q in p]


def _oblique(ring: list, eps: float) -> list | None:
    """Straight walls through the traced edge: simplify, put near-axis walls on the axes, meet neighbours in corners."""
    q = Polygon(ring)
    s = q.simplify(eps / RES)
    if s.geom_type != "Polygon" or s.is_empty:
        return None
    c = np.array(s.exterior.coords[:-1])
    if len(c) < 4:
        return None
    pts = np.array(ring, float)
    # dense points of the traced edge, each given to its nearest simplified wall, fit a line to each
    lines = []
    n = len(c)
    seg = np.concatenate([np.linspace(pts[k], pts[(k + 1) % len(pts)], max(2, int(np.abs(pts[(k + 1) % len(pts)] - pts[k]).sum()) + 1))[:-1] for k in range(len(pts))])
    d = []
    for k in range(n):
        a, b = c[k], c[(k + 1) % n]
        ab = b - a
        L = max(np.hypot(*ab), 1e-6)
        t = np.clip(((seg - a) @ ab) / L ** 2, 0, 1)
        d.append(np.hypot(*(seg - a - t[:, None] * ab).T))
    own = np.argmin(np.array(d), 0)
    for k in range(n):
        a, b = c[k], c[(k + 1) % n]
        ab = b - a
        L = float(np.hypot(*ab))
        S = seg[own == k]
        th = math.atan2(ab[1], ab[0])
        if len(S) >= 4 and L * RES > 3:
            z = S - S.mean(0)
            u = np.linalg.svd(z, full_matrices=False)[2][0]
            t2 = math.atan2(u[1], u[0])
            if math.cos(t2 - th) < 0:
                t2 += math.pi
            if abs(math.remainder(t2 - th, 2 * math.pi)) < 0.3:
                th = t2
        ax = round(th / (math.pi / 2)) * (math.pi / 2)
        if abs(th - ax) < SNAP:
            th = ax
        o = np.median(S, 0) if len(S) >= 4 else (a + b) / 2
        o = o if abs(math.sin(2 * th)) > 1e-6 else np.array([np.median(S[:, 0]), np.median(S[:, 1])]) if len(S) else o
        lines.append((o, np.array([math.cos(th), math.sin(th)]), L))
    # merge parallel neighbours
    changed = True
    while changed and len(lines) > 3:
        changed = False
        for k in range(len(lines)):
            (o1, u1, L1), (o2, u2, L2) = lines[k], lines[(k + 1) % len(lines)]
            if abs(u1[0] * u2[1] - u1[1] * u2[0]) < 0.12:
                off = abs((o2 - o1) @ np.array([-u1[1], u1[0]])) * RES
                if off < 1.5:
                    keep = lines[k] if L1 >= L2 else lines[(k + 1) % len(lines)]
                    lines[k] = ((o1 * L1 + o2 * L2) / (L1 + L2), keep[1], L1 + L2)
                    lines.pop((k + 1) % len(lines))
                else:                              # a step between two parallel walls: a wall across
                    m_ = (o1 + o2) / 2
                    lines.insert(k + 1, (m_, np.array([-u1[1], u1[0]]), off / RES))
                    if len(lines) > 60:
                        return None
                    continue
                changed = True
                break
    out = []
    for k in range(len(lines)):
        (o1, u1, _), (o2, u2, _) = lines[k - 1], lines[k]
        det = u1[0] * -u2[1] + u1[1] * u2[0]
        if abs(det) < 1e-3:
            return None
        t = ((o2 - o1)[0] * -u2[1] + (o2 - o1)[1] * u2[0]) / det
        out.append(tuple(o1 + t * u1))
    p = Polygon(out)
    if not p.is_valid or p.area < 0.6 * q.area or p.area > 1.4 * q.area:
        return None
    return out


def _square(m: np.ndarray, k: int) -> np.ndarray:
    """close then open with a k-cell square: bumps and notches narrower than that go"""
    s = np.ones((k, k))
    p = np.pad(m, k + 1)
    p = ndimage.binary_opening(ndimage.binary_closing(p, s), s)
    return p[k + 1:-k - 1, k + 1:-k - 1]


def regular(P: np.ndarray, soft: np.ndarray | None = None, min_hole: float = 25.0, turn: bool = False) -> Polygon | None:
    """The simplest outline that explains part mask P. soft: cells under tree crowns (little evidence either way).
    turn: the part may stand at its own angle to the block (wings of a complex, neighbours that share a wall)."""
    a = _fit(P, soft, min_hole)
    if a is None or not turn:
        return a and a[1]
    from bldg import Frame, dominant_angle
    phi = dominant_angle(ndimage.binary_opening(P, iterations=2) if P.sum() > 400 else P)
    if abs(phi) > math.radians(0.7):
        F = Frame(P.shape, phi)
        b = _fit(F.to_aligned(P.astype(np.float32), 1) > 0.5, None if soft is None else F.to_aligned(soft.astype(np.float32), 1) > 0.5, min_hole)
        if b is not None and b[0] < a[0] - corner_price(P.sum() * RES * RES):
            back = lambda r: F.back(np.array(r.coords[:-1])[:, ::-1] - 0.5)[:, ::-1] + 0.5   # corners (x, y) <-> (r, c) centres
            return Polygon(back(b[1].exterior), [back(h) for h in b[1].interiors])
    return a[1]


def _fit(P: np.ndarray, soft: np.ndarray | None, min_hole: float) -> tuple[float, Polygon] | None:
    from bldg import ortho_simplify
    if P.sum() < 8:
        return None
    rr, cc = np.nonzero(P)
    pad = 8
    r0, c0 = max(0, rr.min() - pad), max(0, cc.min() - pad)
    m = P[r0:rr.max() + pad + 1, c0:cc.max() + pad + 1]
    w = np.where(soft[r0:rr.max() + pad + 1, c0:cc.max() + pad + 1] & ~m, SOFT, 1.0) if soft is not None else np.ones(m.shape)
    a2 = RES * RES
    area = m.sum() * a2
    price = corner_price(area)
    best = None

    def consider(ring, holes=()):
        nonlocal best
        if ring is None or len(ring) < 4:
            return
        try:
            p = Polygon(ring, [h for h in holes if len(h) >= 4])
        except ValueError:
            return
        if not p.is_valid:
            p = p.buffer(0)
            if p.geom_type != "Polygon" or p.is_empty:
                return
        e = np.diff(np.array(p.exterior.coords), axis=0)
        L = np.hypot(*e.T) * RES
        if L.min() < min(MIN_WALL, 0.25 * math.sqrt(area)) - 1e-6:
            return
        off = np.minimum(np.abs(e[:, 0]), np.abs(e[:, 1])) * RES > 0.05      # walls off the axes
        n = len(e) + sum(len(h.coords) - 1 for h in p.interiors)
        x = raster(p, m.shape) != m
        cost = float((x * w).sum()) * a2 + price * ((n - 4) / 2 + (0.6 if area > 400 else 1.5) * off.sum())
        if best is None or cost < best[0]:
            best = (cost, p)

    r = _best_rect(m, w)
    consider([(r[0], r[1]), (r[2], r[1]), (r[2], r[3]), (r[0], r[3])])
    for J in ((10.0, 7.0, 5.0) if area > 2500 else ()) + (4.0, 3.0, 2.0, 1.5):
        k = max(2, int(round(J / RES)))
        if min(rr.max() - rr.min(), cc.max() - cc.min()) + 1 < 2 * k:
            continue
        g = _rings(_square(m, k), min_hole)
        if g is None:
            continue
        o = ortho_simplify(g[0], J / RES)
        hs = [ortho_simplify(h, J / RES) for h in g[1]]
        hs = [_centre_walls(h, m) for h in hs if len(h) >= 4]
        if len(o) >= 4:
            consider(o, hs)
            consider(ortho_simplify(_centre_walls(o, m), MIN_WALL / RES), hs)
    if area > 60:
        g = _rings(_square(m, 4), min_hole) or _rings(m, min_hole)
        if g:
            hs = [ortho_simplify(h, 3 / RES) for h in g[1]]
            for eps in (5.0, 3.0, 2.0, 1.4) if area > 2500 else (3.0, 2.0, 1.4) if area > 400 else (2.0, 1.4):
                consider(_oblique(g[0], eps), hs)
    if best is None:
        return None
    from shapely.affinity import translate
    return best[0], translate(best[1], c0, r0)


def block_angle(M: np.ndarray, D: np.ndarray | None = None) -> float:
    """Main wall direction (radians, image x = col, y = row, mod 90 degrees). Big blocks: the edge gradients settle it.
    Small ones have few edge cells, ragged ones: the angle whose upright rectangle fits the mask best, helped by the
    edges and by the way the roof slopes (a pitched roof falls square to its walls)."""
    from bldg import dominant_angle
    phi0 = dominant_angle(M)
    if M.sum() * RES * RES > 1500:
        return phi0
    y, x = np.nonzero(M)
    p = np.stack([x - x.mean(), y - y.mean()], 1)
    th = np.radians(np.arange(0, 90, 2.0))
    edge = _order4(M.astype(np.float32), None)
    slope = _order4(ndimage.gaussian_filter(np.where(M, D, 0), 1.0), ndimage.binary_erosion(M, iterations=3)) if D is not None else 0j

    def score(t):
        c, s = math.cos(t), math.sin(t)
        u, v = p[:, 0] * c + p[:, 1] * s, -p[:, 0] * s + p[:, 1] * c
        a0, a1 = np.quantile(u, (.03, .97)); b0, b1 = np.quantile(v, (.03, .97))
        ins = ((u >= a0) & (u <= a1) & (v >= b0) & (v <= b1)).sum()
        iou = ins / (max((a1 - a0) * (b1 - b0), 1) + len(u) - ins)
        r = np.exp(-4j * t)
        return iou + 0.25 * (edge * r).real + 0.25 * (slope * r).real
    k = max(th, key=score)
    k = max(k + np.radians(np.arange(-2, 2.01, 0.5)), key=score)
    return float(math.remainder(k, math.pi / 2))


def _order4(f: np.ndarray, m: np.ndarray | None) -> complex:
    """Strength and direction (x4) of the gradients of f: |z| = 1 when all are parallel mod 90 degrees"""
    if m is None:
        f = ndimage.gaussian_filter(f, 1.0)
    gy, gx = ndimage.sobel(f, 0), ndimage.sobel(f, 1)
    w = np.hypot(gx, gy)
    if m is not None:
        w = np.where(m & (w > 0.8), np.minimum(w, 4.0), 0)       # sobel: 8 x slope per cell; roofs, not steps
        if (w > 0).sum() < 30:
            return 0j
    return complex((w * np.exp(4j * np.arctan2(gy, gx))).sum() / max(w.sum(), 1e-6))


def selftest() -> None:
    """An L-shaped house with a ragged edge comes back as an L, a rectangle as four corners, a bumpy disc round-ish."""
    rng = np.random.default_rng(1)
    y, x = np.mgrid[0:80, 0:80]
    def rag(m):
        return ndimage.gaussian_filter(m.astype(float), 1.2) + rng.normal(0, .12, m.shape) > .5
    L = ((x > 15) & (x < 55) & (y > 20) & (y < 42)) | ((x > 15) & (x < 35) & (y > 20) & (y < 62))
    R = (x > 15) & (x < 55) & (y > 20) & (y < 42)
    corner = (x > 10) & (x < 70) & (y > 10) & (y < 70) & (x + y < 105)
    for nm, m, want in (("L", L, 6), ("rectangle", R, 4), ("cut corner", corner, 5)):
        m = ndimage.binary_opening(rag(m), iterations=1)
        p = regular(m)
        got = len(p.exterior.coords) - 1
        iou = (raster(p, m.shape) & m).sum() / (raster(p, m.shape) | m).sum()
        print(f"{nm}: {got} corners (want {want}), IoU {iou:.3f}")
        assert got == want and iou > .93


if __name__ == "__main__":
    selftest()
