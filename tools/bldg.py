"""Building parts and roof forms from a 0.5 m roof surface (WORKPLAN 5B.2 and 5B.3).

Used by tools/buildings_tiles.py. Works per block (a connected patch of building cells) in the block's own
frame: the block is rotated so its main wall direction lies along the grid, which gives right-angled outlines
for free (rasterio polygonises along grid edges).

    block  -> parts       split where the roof surface jumps by more than JUMP_M (podium/tower, setbacks,
                          rowhouses of different heights, a garage beside a house)
    part   -> outline     rectilinear polygon with courtyards as holes; 1 m jogs removed
    part   -> roof form   flat, shed, gable, hip, half-hip, gambrel, mansard, pyramid, arched, dome, from the
                          areas of roof facing each way and the cross-section profile
    part   -> rectangles  a pitched L/T/U plan is covered by rectangles, each with its own ridge, extended
                          into its neighbours so the roofs meet the way cross-gables do
    part   -> objects     what stands above a flat roof but is too small to be a part: plant, bulkheads,
                          water towers (round, tall, NYC)

Method notes (5B.0): roofer's data-driven planes would be the reference, but its build needs network
fetches this machine won't run; this is the fallback the plan names, model-driven like the German LoD2
products, fitted to the lidar.
"""
from __future__ import annotations

import math

import numpy as np
from rasterio.features import shapes
from scipy import ndimage
from shapely.geometry import Polygon

RES = 0.5               # roof surface grid (m)
JUMP_M = 2.2            # roof height step that separates two parts
MIN_PART_M2 = 25.0      # smaller parts fold into their neighbour (and become rooftop objects)
MIN_HOLE_M2 = 25.0      # courtyards smaller than this are filled
JOG_M = 1.01            # outline steps shorter than this are removed
FLAT_SLOPE = 0.12       # rise/run below which a roof cell is flat
DEBUG = None            # a list to collect classifier numbers (tools/bldg_debug.py)

# roof forms (record field "f")
FLAT, SHED, GABLE, HIP, HALF_HIP, GAMBREL, MANSARD, PYRAMID, ARCHED, DOME = range(10)
FORMS = ["flat", "shed", "gable", "hip", "half-hip", "gambrel", "mansard", "pyramid", "arched", "dome"]
# building types (record field "t"), for walls and windows (5B.4)
HOUSE, ROWHOUSE, SHOP, OFFICE, TOWER, WAREHOUSE, HANGAR, MIDRISE, CHURCH = range(9)
TYPES = ["house", "rowhouse", "shop", "office", "tower", "warehouse", "hangar", "midrise", "church"]
# rooftop objects (record field "x")
OBJ_BOX, OBJ_WATERTOWER = 0, 1


def dominant_angle(mask: np.ndarray) -> float:
    """Main wall direction of a block mask (radians, image x = col, y = row), from boundary gradients mod 90."""
    f = ndimage.gaussian_filter(mask.astype(np.float32), 1.0)
    gy, gx = ndimage.sobel(f, 0), ndimage.sobel(f, 1)
    w = np.hypot(gx, gy)
    if w.sum() < 1e-6:
        return 0.0
    a = np.arctan2(gy, gx)
    z = (w * np.exp(4j * a)).sum()
    return float(np.angle(z) / 4)


class Frame:
    """Rotation between a crop of the world grid and an aligned grid (both RES, index coords at cell centres)."""

    def __init__(self, shape_in, phi: float):
        self.phi = phi
        h, w = shape_in
        n = int(math.ceil(math.hypot(h, w))) + 4
        self.shape = (n, n)
        c, s = math.cos(phi), math.sin(phi)
        self.M = np.array([[c, s], [-s, c]])                       # out (r, c) -> in (r, c)
        self.ic = np.array([(h - 1) / 2, (w - 1) / 2])
        self.oc = np.array([(n - 1) / 2, (n - 1) / 2])
        self.off = self.ic - self.M @ self.oc

    def to_aligned(self, a: np.ndarray, order: int, cval=0.0) -> np.ndarray:
        return ndimage.affine_transform(a, self.M, self.off, output_shape=self.shape, order=order, cval=cval)

    def back(self, rc: np.ndarray) -> np.ndarray:
        """aligned (r, c) centre coords -> input (r, c) centre coords; rc shape (n, 2)."""
        return rc @ self.M.T + self.off


def ortho_simplify(pts: list, min_len: float) -> list:
    """Remove steps shorter than min_len from a closed axis-aligned ring (list of (x, y), no repeat): the shortest
    first, each slid onto its longer neighbour (a step) or cut off at its base (a notch or bump). A linked list and
    a heap: a ragged city block has thousands of steps, and rescanning the ring for each one took most of the
    buildings stage (WORKPLAN 12.3)."""
    import heapq
    X, Y = [float(q[0]) for q in pts], [float(q[1]) for q in pts]
    n = len(X)
    P, N = [(k - 1) % n for k in range(n)], [(k + 1) % n for k in range(n)]
    live, ver, left = [True] * n, [0] * n, n
    heap = []

    def push(k):
        ver[k] += 1
        j = N[k]
        heapq.heappush(heap, (abs(X[j] - X[k]) + abs(Y[j] - Y[k]), k, ver[k]))

    def tidy(todo):
        """drop vertices that turn nowhere, around the ones just moved"""
        nonlocal left
        while todo:
            k = todo.pop()
            if not live[k] or left <= 3:
                continue
            a, c = P[k], N[k]
            if abs((X[k] - X[a]) * (Y[c] - Y[k]) - (Y[k] - Y[a]) * (X[c] - X[k])) <= 1e-6:
                live[k] = False
                left -= 1
                N[a], P[c] = c, a
                todo += [a, c]
    tidy(list(range(n)))
    for k in range(n):
        if live[k]:
            push(k)
    while heap and left > 4:
        L, B, v = heapq.heappop(heap)
        if not live[B] or v != ver[B]:
            continue
        if L >= min_len:
            break
        C = N[B]
        A, D = P[B], N[C]
        d1x, d1y, d3x, d3y = X[B] - X[A], Y[B] - Y[A], X[D] - X[C], Y[D] - Y[C]
        cx, cy = X[C] - X[B], Y[C] - Y[B]
        first = abs(d1x) + abs(d1y) < abs(d3x) + abs(d3y)
        if d1x * d3x + d1y * d3y > 0:             # a step: slide the shorter neighbour onto the other's line
            if first:
                X[A] += cx; Y[A] += cy; gone = B
            else:
                X[D] -= cx; Y[D] -= cy; gone = C
        elif first:                               # a notch or bump: cut it off at the base
            X[C] -= d1x; Y[C] -= d1y; gone = B
        else:
            X[B] += d3x; Y[B] += d3y; gone = C
        live[gone] = False
        left -= 1
        N[P[gone]], P[N[gone]] = N[gone], P[gone]
        near = [A, B, C, D, P[A], N[D]]
        tidy([q for q in near if live[q]])
        # edges that changed: those starting at any live vertex around here
        seen = set()
        for q in near:
            while not live[q]:
                q = P[q]
            for e in (P[q], q, N[q]):
                if e not in seen and live[e]:
                    seen.add(e)
                    push(e)
    k0 = next((k for k in range(n) if live[k]), None)
    if k0 is None:
        return []
    out, k = [], k0
    while True:
        out.append((X[k], Y[k]))
        k = N[k]
        if k == k0 or len(out) > n:
            break
    return out


def outline(mask: np.ndarray) -> Polygon | None:
    """Rectilinear polygon (aligned index coords: x = col, y = row, cell corners) of a part mask."""
    m = ndimage.binary_closing(mask, np.ones((3, 3)), iterations=1, border_value=0) & ndimage.binary_dilation(mask, iterations=1)
    m = ndimage.binary_opening(m, np.ones((3, 3)))
    if not m.any():
        return None
    best = None
    for gj, v in shapes(m.astype(np.uint8), mask=m):
        if v != 1:
            continue
        rings = gj["coordinates"]
        outer = ortho_simplify(rings[0][:-1], JOG_M / RES)
        perim = Polygon(rings[0]).length * RES
        if len(outer) > max(10, perim / 6):
            # edges off the block's main direction stay staircased: let them run diagonal instead
            outer = list(Polygon(rings[0]).simplify(1.2 / RES).exterior.coords[:-1])
        if len(outer) < 4:
            continue
        holes = []
        for h in rings[1:]:
            hp = Polygon(h)
            if hp.area * RES * RES >= MIN_HOLE_M2:
                hs = ortho_simplify(h[:-1], JOG_M / RES)
                if len(hs) >= 4:
                    holes.append(hs)
        poly = Polygon(outer, holes).buffer(0)
        if poly.geom_type == "MultiPolygon":
            poly = max(poly.geoms, key=lambda q: q.area)
        if best is None or poly.area > best.area:
            best = poly
    return best


def split_parts(D: np.ndarray, M: np.ndarray) -> np.ndarray:
    """Label the parts of one aligned block: regions without roof steps above JUMP_M, small ones folded in."""
    Ds = ndimage.median_filter(D, 3)
    jump = np.zeros(D.shape, bool)
    for ax in (0, 1):
        d = np.abs(np.diff(Ds, axis=ax)) > JUMP_M
        if ax == 0:
            jump[1:] |= d
            jump[:-1] |= d
        else:
            jump[:, 1:] |= d
            jump[:, :-1] |= d
    lab, n = ndimage.label(M & ~jump)
    if n == 0:
        return M.astype(np.int32)
    min_cells = MIN_PART_M2 / (RES * RES)
    sizes = ndimage.sum(np.ones_like(lab), lab, np.arange(1, n + 1))
    keep = np.zeros(n + 1, bool)
    keep[1:] = sizes >= min_cells
    if not keep.any():
        keep[1 + int(np.argmax(sizes))] = True
    lab = np.where(keep[lab], lab, 0)
    # every block cell joins its nearest kept part
    _, idx = ndimage.distance_transform_edt(lab == 0, return_indices=True)
    lab = np.where(M, lab[idx[0], idx[1]], 0)
    # merge neighbours whose heights barely differ (noise split a roof): lowest difference first
    for _ in range(3):
        n = int(lab.max())
        if n < 2:
            break
        med = np.concatenate([[0.0], np.nan_to_num(np.asarray(ndimage.median(D, lab, np.arange(1, n + 1)), float))])
        pairs = set()
        for a, b in ((lab[1:], lab[:-1]), (lab[:, 1:], lab[:, :-1])):
            q = (a != b) & (a > 0) & (b > 0)
            pairs |= set(zip(*np.sort(np.stack([a[q], b[q]]), 0).tolist()))
        to = np.arange(n + 1)

        def root(k):
            while to[k] != k:
                k = to[k]
            return k
        merged = False
        for a, b in sorted(pairs, key=lambda q: (abs(med[q[0]] - med[q[1]]), q)):
            if abs(med[a] - med[b]) >= 1.0:
                break
            ra, rb = root(a), root(b)
            # chained merges must not add up to a step: compare against what each side already is
            if ra != rb and abs(med[ra] - med[rb]) < 1.0:
                to[rb] = ra
                merged = True
        if not merged:
            break
        lab = np.array([root(k) for k in range(n + 1)])[lab]
    out = np.zeros_like(lab)
    for new, k in enumerate([k for k in np.unique(lab) if k], 1):
        out[lab == k] = new
    return out.astype(np.int32)


def _largest_rect(m: np.ndarray) -> tuple[int, int, int, int, int]:
    """Largest axis-aligned all-True rectangle in a boolean grid: (area, r0, c0, r1, c1), r1/c1 exclusive."""
    h = np.zeros(m.shape[1], np.int32)
    best = (0, 0, 0, 0, 0)
    for r in range(m.shape[0]):
        h = np.where(m[r], h + 1, 0)
        st: list[int] = []
        for c in range(len(h) + 1):
            cur = h[c] if c < len(h) else 0
            while st and h[st[-1]] >= cur:
                top = st.pop()
                height = int(h[top])
                left = st[-1] + 1 if st else 0
                a = height * (c - left)
                if a > best[0]:
                    best = (a, r - height + 1, left, r + 1, c)
            st.append(c)
    return best


def wings(P: np.ndarray, min_side_m: float = 3.0, max_n: int = 3, min_frac: float = 0.15) -> list:
    """Roof wings of an aligned part mask: the largest rectangle, then the largest in what is left, while it is at
    least min_side_m wide and min_frac of the part. Rectangles [x0, y0, x1, y1] in outline coords (cell corners,
    x = col). What no wing covers keeps the flat cap under the roof (buildings_worker.ts). Squaring up the
    outline polygon instead cut ragged or diagonal outlines into a slab per vertex (four parallel wings on a
    plain house, 5B.3 2026-12-19)."""
    left = P.copy()
    total = P.sum()
    ms = int(round(min_side_m / RES))
    out = []
    while len(out) < max_n and left.sum() >= min_frac * total:
        a, r0, c0, r1, c1 = _largest_rect(left)
        if a == 0 or min(r1 - r0, c1 - c0) < ms or a < min_frac * total:
            break
        out.append([c0, r0, c1, r1])
        left[r0:r1, c0:c1] = False
    return out


def rectangles(poly: Polygon) -> list:
    """Cover a rectilinear polygon (aligned coords) by slabs merged into rectangles [x0, y0, x1, y1]."""
    if poly.area >= 0.9 * (poly.bounds[2] - poly.bounds[0]) * (poly.bounds[3] - poly.bounds[1]):
        return [list(poly.bounds)]
    best = None
    for axis in (0, 1):
        cs = sorted({round(c[axis], 3) for c in poly.exterior.coords})
        rects = []
        for a, b in zip(cs[:-1], cs[1:]):
            if b - a < 1e-6:
                continue
            slab = Polygon([(a, -1e6), (b, -1e6), (b, 1e6), (a, 1e6)]) if axis == 0 else Polygon([(-1e6, a), (1e6, a), (1e6, b), (-1e6, b)])
            g = poly.intersection(slab)
            for q in getattr(g, "geoms", [g]):
                if q.geom_type != "Polygon" or q.area < 1e-6:
                    continue
                x0, y0, x1, y1 = q.bounds
                rects.append([x0, y0, x1, y1])
        # merge rectangles that line up across slabs
        changed = True
        while changed:
            changed = False
            for i in range(len(rects)):
                for j in range(len(rects)):
                    if i == j:
                        continue
                    r, s = rects[i], rects[j]
                    if axis == 0 and abs(r[2] - s[0]) < 1e-6 and abs(r[1] - s[1]) < 1e-6 and abs(r[3] - s[3]) < 1e-6:
                        rects[i] = [r[0], r[1], s[2], r[3]]
                    elif axis == 1 and abs(r[3] - s[1]) < 1e-6 and abs(r[0] - s[0]) < 1e-6 and abs(r[2] - s[2]) < 1e-6:
                        rects[i] = [r[0], r[1], r[2], s[3]]
                    else:
                        continue
                    rects.pop(j)
                    changed = True
                    break
                if changed:
                    break
        if best is None or len(rects) < len(best):
            best = rects
    return best or [list(poly.bounds)]


def fill_gaps(a: np.ndarray, ok: np.ndarray, sigma: float = 1.5, max_gap: float = 3.0) -> np.ndarray:
    """Empty lidar cells filled with a Gaussian-weighted mean of the returns around them (normalized convolution).
    Scan lines ~1.5 m apart leave rows of empty 0.5 m cells; nearest-return filling turns slopes into terraces
    that the slope tests read as noise. Cells farther than max_gap cells from any return take the nearest one.
    Measured cells keep their value. Returns the filled grid and the distance to the nearest return (cells)."""
    w = ok.astype(np.float32)
    v = np.where(ok, a, 0).astype(np.float32)
    num = ndimage.gaussian_filter(v, sigma)
    den = ndimage.gaussian_filter(w, sigma)
    dist, idx = ndimage.distance_transform_edt(~ok, return_indices=True)
    near = a[idx[0], idx[1]]
    nc = np.where(den > 1e-3, num / np.maximum(den, 1e-6), near)
    out = np.where(ok, a, np.where(dist <= max_gap, nc, near))
    return out.astype(np.float32), dist


def classify(D: np.ndarray, M: np.ndarray, rect_frac: float, area_m2: float):
    """Roof form of one aligned part, its pitch (rise/run) and ridge axis (0: ridge along x/cols, 1: along y/rows).
    D aligned roof heights, M the part's cells (walls eroded off)."""
    if M.sum() < 12:
        return FLAT, 0.0, 0
    z0 = D[M]
    rr, cc = np.nonzero(M)
    H, W = np.ptp(rr) + 1, np.ptp(cc) + 1
    long_axis = 0 if W >= H else 1                            # 0: long along cols (x)
    # arched / dome: smooth quadratic cross-section, many cells of every slope
    z = z0
    n = len(z)
    for axis in (0, 1):
        t = (cc if axis == 1 else rr).astype(float) * RES   # across the ridge running along the other axis
        t0 = t.mean()
        A = np.stack([np.ones_like(t), (t - t0) ** 2], 1)
        coef, res, *_ = np.linalg.lstsq(A, z, rcond=None)
        span = np.ptp(t)
        rise = -coef[1] * (span / 2) ** 2
        if coef[1] < 0 and rise > 2.0 and span > 18 and res.size and math.sqrt(res[0] / n) < 0.06 * rise + 0.3:
            # gable check: piecewise linear in |t - t0|
            A2 = np.stack([np.ones_like(t), np.abs(t - t0)], 1)
            _, res2, *_ = np.linalg.lstsq(A2, z, rcond=None)
            if res2.size and res[0] < 0.6 * res2[0]:
                ridge_axis = 0 if axis == 0 else 1            # cross-section across rows -> ridge along cols
                if rect_frac < 0.85 and abs(H - W) < 0.2 * max(H, W):
                    return DOME, rise / (span / 2), 0
                return ARCHED, rise / (span / 2), ridge_axis
    # A house's shallow gable: 3 in 12 over 9 m rises about 1 m, which the level test below takes for flat (a quarter of
    # pax_dev's houses, all shops with flat roofs then; WORKPLAN 12.5). Fit the ridge itself: heights falling evenly to
    # both sides of a line explain most of what the roof does, and more than a tilt or nothing.
    if area_m2 < 400:
        best = None
        for axis, t in ((0, rr * RES), (1, cc * RES)):      # ridge along the cols (0) or the rows (1)
            span = np.ptp(t) + RES
            if span < 3:
                continue
            for off in (-0.12, 0.0, 0.12):
                A = np.stack([np.ones(n), np.abs(t - (t.min() + t.max()) / 2 - off * span)], 1)
                w = np.ones(n)
                for _ in range(3):                             # vents, chimneys and a branch count little
                    k = np.linalg.lstsq(A * w[:, None], z * w, rcond=None)[0]
                    e = z - A @ k
                    w = 1 / np.maximum(np.abs(e) / (1.5 * max(np.median(np.abs(e)), 0.03)), 1)
                left = np.average(e ** 2, weights=w) / max(np.average((z - np.average(z, weights=w)) ** 2, weights=w), 1e-6)
                if -k[1] * span / 2 > 0.3 and (best is None or left < best[0]):
                    best = (left, float(-k[1]), axis)
        if best and best[0] < 0.4 and 0.07 < best[1] < 0.35:
            return GABLE, best[1], best[2]
    # robust flat test: one level (+-0.35 m) holds most of the roof; what stands above it is plant (5B.3)
    hist, edges = np.histogram(z0, bins=np.arange(z0.min(), z0.max() + 0.26, 0.25))
    if len(hist) <= 3:
        return FLAT, 0.0, long_axis
    win = np.convolve(hist, np.ones(3), "same")
    if win.max() / len(z0) > 0.55:
        return FLAT, 0.0, long_axis
    # slopes on a 1.5-cell smoothed surface; outside cells take the nearest roof value (no wall slopes)
    _, idx = ndimage.distance_transform_edt(~M, return_indices=True)
    Dsm = ndimage.gaussian_filter(D[idx[0], idx[1]], 1.5)
    gy, gx = np.gradient(Dsm, RES)                           # rows (y down), cols
    gx, gy = gx[M], gy[M]
    s = np.hypot(gx, gy)
    flat = s < 0.2
    n = len(s)
    # facing direction (down-slope): -grad
    fx, fy = -gx, -gy
    east = (~flat) & (np.abs(fx) >= np.abs(fy)) & (fx > 0)
    west = (~flat) & (np.abs(fx) >= np.abs(fy)) & (fx < 0)
    south = (~flat) & (np.abs(fy) > np.abs(fx)) & (fy > 0)      # +row = south in the aligned image
    north = (~flat) & (np.abs(fy) > np.abs(fx)) & (fy < 0)
    fr = {k: v.sum() / n for k, v in (("f", flat), ("e", east), ("w", west), ("s", south), ("n", north))}
    sloped = 1 - fr["f"]
    if sloped < 0.45:
        return FLAT, 0.0, long_axis
    pitch = float(np.clip(np.median(s[~flat]), 0.15, 2.0))
    ew, ns = fr["e"] + fr["w"], fr["n"] + fr["s"]
    # a pitched roof is planes: fit one per facing class; clutter on a flat roof fits badly
    xs, ys = cc.astype(float) * RES, rr.astype(float) * RES
    sse, cnt = 0.0, 0
    for cls in (east, west, south, north):
        # one plane per connected patch: the two east faces of an L (cross-gable) are separate planes (5B.3)
        img = np.zeros(M.shape, bool)
        img[rr[cls], cc[cls]] = True
        lab, nl = ndimage.label(img)
        lv = lab[rr, cc]
        for k in range(1, nl + 1):
            sel = lv == k
            if sel.sum() >= 6:
                A = np.stack([np.ones(sel.sum()), xs[sel], ys[sel]], 1)
                coef, *_ = np.linalg.lstsq(A, z0[sel], rcond=None)
                sse += float(((A @ coef - z0[sel]) ** 2).sum())
                cnt += int(sel.sum())
    plane_rms = math.sqrt(sse / max(cnt, 1))
    if DEBUG is not None:
        DEBUG.append({"area": area_m2, "rms": plane_rms, "sloped": sloped, **fr, "pitch": pitch})
    if plane_rms > (0.55 if area_m2 < 400 else 0.35) or (area_m2 > 1500 and plane_rms > 0.25):
        return FLAT, 0.0, long_axis
    # model forms from facing areas
    if max(fr["e"], fr["w"], fr["n"], fr["s"]) > 0.75 * sloped:
        axis = 1 if ew > ns else 0
        # a shed's one slope spans the whole roof; half a gable (the other half under a crown, or lost) doesn't
        dom = max((("e", east), ("w", west), ("s", south), ("n", north)), key=lambda kv: kv[1].sum())[1]
        acr = cc if axis == 1 else rr                             # across the ridge
        if np.ptp(acr[dom]) + 1 >= 0.75 * (np.ptp(acr) + 1):
            return SHED, pitch, axis
    # mansard: a flat or low top ringed by steep faces on all four sides
    edge = ~ndimage.binary_erosion(M, iterations=max(2, int(min(H, W) * 0.2)))[M]
    steep = (~flat) & (s > 1.0)
    if (0.2 < fr["f"] < 0.6 and min(fr["e"], fr["w"], fr["n"], fr["s"]) > 0.06 and steep.sum() > 0.5 * (~flat).sum()
            and (steep & edge).sum() > 0.7 * steep.sum()):
        return MANSARD, float(np.clip(np.percentile(s[~flat], 70), 0.8, 2.5)), long_axis
    if area_m2 > 800 and rect_frac < 0.8:
        return FLAT, 0.0, long_axis                           # big irregular plans: flat roofs with plant
    # ridge direction: the facing split when it is clear (roof faces east/west -> ridge along rows), else the long side
    if max(ew, ns) > 0.7 * sloped:
        axis = 1 if ew > ns else 0
    else:
        axis = 0 if long_axis == 0 else 1
    # Ridge ends (5B.3 2026-12-19): on a gable the ridge runs at full height out to the end walls, on a hip it
    # drops to the eaves, on a half-hip partway. Facing fractions alone confused the two (a hip's end planes
    # are only W / 2L of a long roof; cross-gabled plans face every way).
    t = (cc if axis == 0 else rr).astype(int)                # position along the ridge (cells)
    across = (rr if axis == 0 else cc)
    span_l = (np.ptp(t) + 1) * RES
    span_w = (np.ptp(across) + 1) * RES
    zl, zh = np.percentile(z0, 10), np.percentile(z0, 95)
    rise = max(zh - zl, 1e-3)
    # ridge profile: the high side of each slice across the roof; where it first reaches 85 % of the rise, from
    # each end, as a share of the half width (a hip's ridge starts half the width in; a gable's at the wall;
    # M is the eroded interior, so ~1 m of the wall side is already off both)
    lo = t.min()
    prof = np.full(np.ptp(t) + 1, np.nan)
    for k in range(len(prof)):
        zz = z0[t == lo + k]
        if len(zz) >= 3:
            prof[k] = np.percentile(zz, 95)
    good = ~np.isnan(prof)
    if good.sum() >= 4:
        pv = ndimage.median_filter(np.where(good, prof, np.nanmin(prof)), 3)
        # the ridge's own height from the profile (a slice's top, not the roof's p95: one slice holds few ridge cells)
        rz = np.percentile(pv, 75)
        top = pv >= zl + 0.8 * (rz - zl)
        if top.any():
            first, last = int(np.argmax(top)), int(len(top) - 1 - np.argmax(top[::-1]))
            erode_m = 1.0                                     # interior erosion (2 cells)
            d_end = [(first * RES + erode_m), ((len(top) - 1 - last) * RES + erode_m)]
            kk = [min(2.0, max(0.0, (d - erode_m * 0.6) / max(span_w / 2 + erode_m, 1.0))) for d in d_end]
            k_hip = max(kk)
        else:
            k_hip = 1.0
    else:
        k_hip = 0.0
    if DEBUG is not None:
        DEBUG[-1].update(er=k_hip, axis=axis)
    if k_hip > 0.58:
        if abs(span_l - span_w) < 0.15 * max(span_l, span_w):
            return PYRAMID, pitch, axis
        return HIP, pitch, axis
    if k_hip > 0.45:                                          # half-hips are rare here: a narrow band
        return HALF_HIP, pitch, axis
    ss = s[~flat]
    if (ss > 1.0).mean() > 0.25 and (ss < 0.7).mean() > 0.25:
        return GAMBREL, pitch, axis
    return GABLE, pitch, axis


def rooftop_objects(D: np.ndarray, M: np.ndarray, roof_z: float, dense_urban: bool):
    """Blobs standing 0.8 m+ above a flat roof: [type, r, c, h_cells, w_cells, height] in aligned index coords."""
    r = np.where(M, D - roof_z, 0)
    # inside the roof only: crowns overhanging the edge and edge dropouts read as objects otherwise
    inner = ndimage.binary_erosion(M, iterations=int(round(1.5 / RES)))
    blob = ndimage.binary_opening((r > 0.8) & inner, iterations=1)
    lab, n = ndimage.label(blob)
    out = []
    for k, sl in enumerate(ndimage.find_objects(lab), 1):
        if sl is None:
            continue
        cells = lab[sl] == k
        a = cells.sum() * RES * RES
        if a < 1.5 or a > 400:
            continue
        h = float(np.percentile(r[sl][cells], 90))
        hh, ww = (sl[0].stop - sl[0].start) * RES, (sl[1].stop - sl[1].start) * RES
        rc = ((sl[0].start + sl[0].stop - 1) / 2, (sl[1].start + sl[1].stop - 1) / 2)
        fill = a / max(hh * ww, 1e-6)
        if fill < 0.45 or h < 1.0:
            continue                       # ragged speckle, not a box
        kind = OBJ_BOX
        if dense_urban and 3.0 <= max(hh, ww) <= 9.5 and abs(hh - ww) < 0.35 * max(hh, ww) and 0.55 < fill < 0.9 and h >= 4.0:
            kind = OBJ_WATERTOWER
        out.append([kind, rc[0], rc[1], hh, ww, min(h, 14.0)])
    out.sort(key=lambda o: -o[3] * o[4])
    return out[:12]


def building_type(form: int, eave: float, ridge: float, area: float, n_neighbours: int, dense_urban: bool) -> int:
    h = ridge
    if form == ARCHED:
        return HANGAR
    if h >= 45:
        return TOWER
    if form in (GABLE, HIP, HALF_HIP, GAMBREL, PYRAMID, MANSARD) and area < 450 and h < 14:
        return ROWHOUSE if n_neighbours >= 1 and dense_urban else HOUSE
    if dense_urban and h >= 9 and area < 4000:
        return ROWHOUSE if (h < 16 and area < 250 and n_neighbours >= 1) else MIDRISE
    if area >= 2500 and eave < 16 and form in (FLAT, GABLE, SHED):
        return WAREHOUSE
    if h >= 12:
        return OFFICE
    if area < 450 and h < 12 and n_neighbours == 0 and form != FLAT:
        return HOUSE
    return SHOP


# ---------------------------------------------------------------- reading records (v1 lists and v2 dicts)
def rec_ring(rec) -> list:
    """Outer footprint ring of a building record, world metres [(x, y), ...] (v1 list or v2 dict)."""
    if isinstance(rec, dict):
        o = rec["o"]
        return [(o[k], o[k + 1]) for k in range(0, len(o) - 1, 2)]
    sh = rec[8:]
    if sh[0] == 0:
        cx, cy, hl, hw, a = sh[1:6]
        ca, sa = math.cos(a), math.sin(a)
        return [(cx + ca * u - sa * v, cy + sa * u + ca * v) for u, v in ((hl, hw), (-hl, hw), (-hl, -hw), (hl, -hw))]
    xy = sh[1:]
    return [(xy[k], xy[k + 1]) for k in range(0, len(xy) - 1, 2)]


def rec_info(rec) -> dict:
    """Common fields: kind (0 house-like, 1 other), eave, ridge, ring, and the rectangle (c, u, v, hl, hw)
    when the footprint is one."""
    ring = rec_ring(rec)
    if isinstance(rec, dict):
        kind = 0 if rec["t"] in (HOUSE, ROWHOUSE) else 1
        out = {"kind": kind, "eave": rec["e"], "ridge": rec["r"], "ring": ring, "rect": None, "type": rec["t"], "form": rec["f"]}
        q = rec.get("q") or []
        if len(q) == 1 and not rec.get("h") and len(ring) == 4:
            cx, cy, hx, hy = q[0][:4]
            u = (math.cos(rec["a"]), math.sin(rec["a"]))
            v = (u[1], -u[0])
            hl, hw, uu, vv = (hx, hy, u, v) if hx >= hy else (hy, hx, v, u)
            out["rect"] = {"c": (cx, cy), "u": uu, "v": vv, "hl": hl, "hw": hw}
        return out
    kind, eave, ridge = rec[0], rec[1], rec[2]
    out = {"kind": kind, "eave": eave, "ridge": ridge, "ring": ring, "rect": None, "type": None, "form": 1 if rec[3] else 0}
    if rec[8] == 0:
        cx, cy, hl, hw, a = rec[9:14]
        u = (math.cos(a), math.sin(a))
        out["rect"] = {"c": (cx, cy), "u": u, "v": (-u[1], u[0]), "hl": hl, "hw": hw}
    return out


def vault_bays(D: np.ndarray, M: np.ndarray):
    """Side-by-side barrel vaults (hangars): the cross-section has valleys 2 m+ deep between arches.
    Returns (axis, [(start, stop) cells], rise_over_halfspan) where axis 0 means bays split along rows
    (ridges run along cols), or None."""
    if M.sum() * RES * RES < 1500:
        return None
    best = None
    for axis in (0, 1):
        prof = np.array([np.median(D[k][M[k]]) if M[k].sum() > 10 else np.nan for k in range(D.shape[0])]) if axis == 0 else \
            np.array([np.median(D[:, k][M[:, k]]) if M[:, k].sum() > 10 else np.nan for k in range(D.shape[1])])
        idx = np.nonzero(np.isfinite(prof))[0]
        if len(idx) < 60:
            continue
        p = ndimage.gaussian_filter1d(np.interp(np.arange(idx[0], idx[-1] + 1), idx, prof[idx]), 4)
        lo = idx[0]
        # valleys: local minima at least 2 m below the highest point on each side within the profile
        cuts = [0]
        for k in range(8, len(p) - 8):
            if p[k] == p[k - 8:k + 9].min() and p[:k].max() - p[k] > 2.0 and p[k:].max() - p[k] > 2.0:
                if k - cuts[-1] > 30:
                    cuts.append(k)
        cuts.append(len(p))
        if len(cuts) < 3:
            continue
        bays, rises = [], []
        for a, b in zip(cuts[:-1], cuts[1:]):
            seg = p[a:b]
            t = (np.arange(len(seg)) - (len(seg) - 1) / 2) * RES
            A = np.stack([np.ones_like(t), t ** 2], 1)
            coef, res, *_ = np.linalg.lstsq(A, seg, rcond=None)
            rise = -coef[1] * (t.max()) ** 2
            if coef[1] >= 0 or rise < 1.5 or (res.size and math.sqrt(res[0] / len(seg)) > 0.25 * rise):
                break
            bays.append((lo + a, lo + b))
            rises.append(rise / max(t.max(), 1))
        else:
            if len(bays) >= 2 and (best is None or len(bays) > len(best[1])):
                best = (axis, bays, float(np.median(rises)))
    return best
