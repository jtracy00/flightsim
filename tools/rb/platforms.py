"""Wide decks over water (WORKPLAN 19.9): concrete piers, ferry landings, footbridges and trestles, 2.5 to 45 m wide.

rb/docks.py reads narrow timber docks off the photo. These are wider than it looks, but the lidar has them: level, 1 to 9 m
above water that the height model has levelled. The photo has to show something there too (the lidar may be ten years older).
Each piece is taken apart into the largest rectangles, turned any way, biggest first.

    tile(slug, i, j) -> [[x0, y0, x1, y1, width, r, g, b, deck height], ...] for one level-9 tile"""
from __future__ import annotations

import math

import numpy as np

import fspaths as _fsp

S9, ROOT, PAD = 1280.0, 655360.0, 160.0
LOW, HIGH = 1.0, 9.0


def _ndsm(slug: str, X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """The lidar's height above ground (north up grids of x, y), 0 without data."""
    import rasterio
    out = np.zeros(X.shape, np.float32)
    I, J = np.floor((X + ROOT / 2) / S9).astype(int), np.floor((Y + ROOT / 2) / S9).astype(int)
    for i, j in {(int(a), int(b)) for a, b in zip(I[::64, ::64].ravel(), J[::64, ::64].ravel())} | {(int(I[a, b]), int(J[a, b])) for a in (0, -1) for b in (0, -1)}:
        f = _fsp.CACHE / slug / "lidar" / f"{i}_{j}_ndsm.tif"
        m = (I == i) & (J == j)
        if f.exists() and m.any():
            a = rasterio.open(f).read(1)
            r = np.clip((-ROOT / 2 + (j + 1) * S9 - Y[m]).astype(int), 0, 1279)
            c = np.clip((X[m] + ROOT / 2 - i * S9).astype(int), 0, 1279)
            out[m] = np.nan_to_num(a[r, c])
    return np.where(out < -50, 0, out)


def _biggest(m: np.ndarray, lo: int) -> tuple:
    """Largest upright all-true rectangle at least lo wide: (area, r0, r1, c0, c1)."""
    best = (0, 0, 0, 0, 0)
    h = np.zeros(m.shape[1] + 1, int)
    for r in range(m.shape[0]):
        h[:-1] = np.where(m[r], h[:-1] + 1, 0)
        if h.max() < lo or h.max() * (h > 0).sum() <= best[0]:
            continue
        st: list = []
        for c, v in enumerate(h.tolist()):
            s = c
            while st and st[-1][1] >= v:
                s, q = st.pop()
                if q >= lo and c - s >= lo and q * (c - s) > best[0]:
                    best = (q * (c - s), r - q + 1, r + 1, s, c)
            st.append((s, v))
    return best


def _turned(m: np.ndarray, a: float) -> tuple[np.ndarray, tuple]:
    """The mask turned by a (radians) about its middle; map from its pixels back."""
    from scipy import ndimage as ndi
    n = int(math.hypot(*m.shape)) + 3
    c, s = math.cos(a), math.sin(a)
    M = np.array([[c, -s], [s, c]])
    o = (np.array(m.shape) - 1) / 2 - M @ np.array([(n - 1) / 2] * 2)
    return ndi.affine_transform(m.astype(np.float32), M, o, (n, n), order=1) > 0.5, (M, o)


def rects(m: np.ndarray, px: float) -> list:
    """Largest rectangles of a mask, one after another: [(p, q, width px)], ends as (row, col)."""
    out: list = []
    lo = max(2, round(2.5 / px))
    m = m.copy()
    for _ in range(14):
        if m.sum() * px * px < 45:
            break
        r, c = np.nonzero(m)
        r0, c0 = r.min(), c.min()
        w = m[r0:r.max() + 1, c0:c.max() + 1]
        got = max(((_biggest(_turned(w, math.radians(d))[0], lo), d) for d in range(0, 90, 6)), key=lambda t: t[0][0])
        got = max([got] + [(_biggest(_turned(w, math.radians(got[1] + d))[0], lo), got[1] + d) for d in (-4, -2, -1, 1, 2, 4)], key=lambda t: t[0][0])
        (area, a, b, e, f), deg = got
        if area * px * px < 45 or max(b - a, f - e) * px < 9:
            break
        M, o = _turned(w, math.radians(deg))[1]
        if b - a >= f - e:
            p, q, wd = (a - 0.5, (e + f - 1) / 2), (b - 0.5, (e + f - 1) / 2), f - e
        else:
            p, q, wd = ((a + b - 1) / 2, e - 0.5), ((a + b - 1) / 2, f - 0.5), b - a
        p, q = M @ np.array(p) + o + (r0, c0), M @ np.array(q) + o + (r0, c0)
        rr, cc = np.nonzero(m)
        d = (q - p) / np.hypot(*(q - p))
        al, ac = (rr - p[0]) * d[0] + (cc - p[1]) * d[1], np.abs(-(rr - p[0]) * d[1] + (cc - p[1]) * d[0])
        k = (al > -1.5) & (al < np.hypot(*(q - p)) + 1.5) & (ac < wd / 2 + 1.5)
        m[rr[k], cc[k]] = False
        out.append((p, q, float(wd)))
    return out


def _gap(p, q, a, b) -> float:
    """Least distance between two segments' ends and the other segment."""
    def d(x, u, v):
        e = v - u
        return float(np.hypot(*(u + e * np.clip((x - u) @ e / max(e @ e, 1e-9), 0, 1) - x)))
    return min(d(p, a, b), d(q, a, b), d(a, p, q), d(b, p, q))


def tile(slug: str, i: int, j: int, why: list | None = None) -> list[list]:
    from scipy import ndimage as ndi
    import flatwater
    from .docks import _wet
    from .features import Mosaic, lum, roofs_on
    x0, y0 = -ROOT / 2 + i * S9, -ROOT / 2 + j * S9
    cm = Mosaic(slug, "c", 11, x0 - PAD, y0 - PAD, x0 + S9 + PAD, y0 + S9 + PAD)
    H, W = cm.a.shape[:2]
    px = cm.px
    X, Y = np.meshgrid(cm.ox + (np.arange(W) + 0.5) * px, cm.oy - (np.arange(H) + 0.5) * px)
    wat = _wet(slug, X, Y)
    if not wat.any():
        return []
    lev = flatwater.at(slug, X, Y)                               # (levelled water: not a pond or a sand pit of the survey's)
    nd = _ndsm(slug, X, Y)
    mid = ndi.median_filter(nd, 5)
    up = wat & (mid > LOW) & (mid < HIGH) & (ndi.median_filter(np.abs(nd - mid), 5) < 0.35)
    # level: a deck's own height round it (a hull, a heap or a crown is not)
    lo, hi = ndi.percentile_filter(nd, 25, 5), ndi.percentile_filter(nd, 75, 5)
    up &= hi - lo < 0.9
    rgb = cm.a.astype(np.float32)
    L = lum(rgb)
    # the photo: not open water. The water's own level: the darker third of the water 40 m round
    q = 32
    h, w = H // q, W // q
    B = np.where(wat & (nd < 0.6) & (rgb.max(-1) > 0), L, np.nan)[:h * q, :w * q].reshape(h, q, w, q).transpose(0, 2, 1, 3).reshape(h, w, -1)
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            lv = np.nanpercentile(B, 35, axis=-1)
    lv = np.where(np.isfinite(lv), lv, np.nanmedian(lv) if np.isfinite(lv).any() else 50)
    lv = np.pad(np.repeat(np.repeat(lv, q, 0), q, 1), ((0, H - h * q), (0, W - w * q)), mode="edge")
    # (where the lidar has a level deck well clear of the water a dark one counts too: brown planks at Hoboken's Pier C)
    seen = ndi.uniform_filter(((L - lv) > np.where((mid > 2) & (hi - lo < 0.4), 7, 14)).astype(np.float32), 3) > 0.4
    roof = roofs_on(slug, cm, 1.0)
    up &= ~roof
    # the photo alone (built since the lidar, or too few returns): solid, of one tone, tied to the bank; not a white hull
    C = L - lv
    mu = ndi.uniform_filter(L, 3)
    sd = np.sqrt(np.maximum(ndi.uniform_filter(L * L, 3) - mu * mu, 0))
    # (a deck's edge is a step, so the tone is judged inside and grown back)
    core = ndi.binary_opening((C > 24) & ((C < 135) | (rgb[..., 0] - rgb[..., 2] > 14)) & (ndi.minimum_filter(C, 3) > 16) & (sd < 15) & wat & ~roof, np.ones((2, 2)))
    lab, n = ndi.label(core, np.ones((3, 3)))
    if n:
        size = ndi.sum(core, lab, np.arange(1, n + 1)) * px * px
        bank = ndi.binary_dilation(~wat, iterations=4)
        tied = np.unique(lab[bank & core])
        tall = ndi.mean((mid > 0.8) & (mid < HIGH), lab, np.arange(1, n + 1)) > 0.4
        good = np.zeros(n + 1, bool)
        good[1:] = (size > 25) & tall
        good[tied[size[tied - 1] > 25] if len(tied) and tied[0] > 0 else [t for t in tied if t and size[t - 1] > 25]] = True
        good[0] = False
        photo = ndi.binary_dilation(good[lab], iterations=1) & (C > 14) & wat & ~roof
    else:
        photo = np.zeros_like(up)
    m = ndi.binary_opening((ndi.binary_closing(up, iterations=2) | photo) & wat, np.ones((2, 2)))
    lab, n = ndi.label(m, np.ones((3, 3)))
    out = []
    for k, sl in enumerate(ndi.find_objects(lab)):
        c = lab[sl] == k + 1
        a = c.sum() * px * px
        if a < 60:
            continue
        ok = (c & seen[sl]).sum() / c.sum()
        if ok < 0.6:
            if why is not None:
                why.append(["unseen", cm.ox + sl[1].start * px, cm.oy - sl[0].start * px, cm.ox + sl[1].stop * px, cm.oy - sl[0].stop * px])
            continue
        kept: list = []
        again: list = []
        todo = [(*u, False) for u in rects(c, px)]
        while todo:
            p, q_, wd, second = todo.pop(0)
            if second and not any(_gap(p, q_, *k[:2]) < (wd + k[2]) / 2 + 4 for k in kept):
                continue
            t = np.linspace(0.02, 0.98, 40)[:, None]
            P = (p + (q_ - p) * t).round().astype(int).clip(0, np.array(c.shape) - 1)
            z = nd[sl][P[:, 0], P[:, 1]]
            if seen[sl][P[:, 0], P[:, 1]].mean() < 0.6 or not 2.5 <= wd * px <= 45:
                continue
            T = float(np.hypot(*(q_ - p)))
            nn = np.array([-(q_ - p)[1], (q_ - p)[0]]) / T
            o = np.array([sl[0].start, sl[1].start])
            at = lambda A, off: A[tuple((p + (q_ - p) * t + nn * off + o).round().astype(int).clip(0, [H - 1, W - 1]).T)]
            # a deck ends at its edge: how much brighter it is than the water just beyond, on the sides that have water
            step = []
            for sg in (-1, 1):
                wet = at(wat, sg * (wd / 2 + 2.5)) & (at(nd, sg * (wd / 2 + 2.5)) < 0.8)
                if wet.sum() > 8:
                    step.append(float(np.median((at(L, sg * max(wd / 2 - 1, 0)) - at(L, sg * (wd / 2 + 2.5)))[wet])))
            stands = float(((z > 0.8) & (z < HIGH)).mean())
            slim = T / wd
            bad = (f"stands {stands:.1f} slim {slim:.1f} step " + "/".join(f"{v:.0f}" for v in step)) if (
                (stands < 0.5 and (slim < (1.4 if second else 3.2) or T * px < (9 if second else 15) or not step or min(step) < (12 if second else 17) or at(lev, 0).mean() < 0.7))
                or (stands >= 0.5 and (step and max(step) < 8 or slim < 1.7 and a < 300))) else ""
            if bad and not second:
                again.append((p, q_, wd, True))
            if not todo and again and kept:
                todo, again = again, []
            if bad:
                if why is not None:
                    why.append([bad, cm.ox + (sl[1].start + p[1]) * px, cm.oy - (sl[0].start + p[0]) * px, cm.ox + (sl[1].start + q_[1]) * px, cm.oy - (sl[0].start + q_[0]) * px])
                continue
            kept.append((p, q_, wd))
            if not todo and again:
                todo, again = again, []
            g = [cm.ox + (sl[1].start + p[1] + 0.5) * px, cm.oy - (sl[0].start + p[0] + 0.5) * px, cm.ox + (sl[1].start + q_[1] + 0.5) * px, cm.oy - (sl[0].start + q_[0] + 0.5) * px]
            mx, my = (g[0] + g[2]) / 2, (g[1] + g[3]) / 2
            if x0 <= mx < x0 + S9 and y0 <= my < y0 + S9:
                v = rgb[sl][P[:, 0], P[:, 1]]
                out.append([*g, wd * px, *(int(u) for u in np.median(v, 0)), float(np.median(z[(z > 0.8) & (z < HIGH)])) if stands >= 0.5 else 2.2])
    return out
