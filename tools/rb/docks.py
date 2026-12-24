"""Piers, docks and boardwalks over the water (WORKPLAN 19.8), as straight decks the runtime builds from the Blender library
(tools/blender/docks, src/docks.ts).

    regions/<r>/docks.json  {"docks": [[x0, y0, x1, y1, width_m, deck_m, root, r, g, b], ...]}
        ends of the deck's centre line, its width, its height above the water; root 1: it starts from the bank at (x0, y0),
        2: a wide deck of concrete on piles (rb/platforms.py), 3: one that floats (a barge, a pontoon, a helipad);
        its colour in the photo, 0..255 sRGB

A deck is grey or tan and clearly brighter than the water of the levelled height model (tools/flatwater.py) in the 0.3 m
photo, straight, even in width, and joined to the bank or to another deck: whatever floats alone is a boat, a wake or glint
and is left out. Lines are taken greedily, the best first: along a line deck counts for it, open water against it, and a boat
lying across it for nothing. The height is the lidar's, one for all decks that hang together.

    tools/.venv/bin/python tools/region.py build <slug> --stages docks --force docks"""
from __future__ import annotations

import functools
import json
import math

import numpy as np

from .spec import Region, fspaths as _fsp

S9, ROOT = 1280.0, 655360.0
PAD = 120.0          # m round a tile: a pier longer than this from its middle is found in pieces and joined
MIN_FIRST, MIN_MORE = 5.5, 3.2      # m of deck a line needs: to start with, and beside a deck already found
ANG = 60
WHY: list | None = None        # a list here collects the lines turned down, for tuning


def _boats_on(slug: str, cm) -> np.ndarray:
    """The boats rb/boats.py found, on a mosaic's pixels."""
    from PIL import Image, ImageDraw
    import region as reg
    H, W = cm.a.shape[:2]
    im = Image.new("1", (W, H))
    dr = ImageDraw.Draw(im)
    for i in range(math.floor((cm.ox + ROOT / 2) / S9), math.floor((cm.ox + W * cm.px + ROOT / 2) / S9) + 1):
        for j in range(math.floor((cm.oy - H * cm.px + ROOT / 2) / S9), math.floor((cm.oy + ROOT / 2) / S9) + 1):
            f = reg.region_dir(slug) / "f" / f"{i}_{j}.json"
            for b in json.loads(f.read_text()).get("boats", []) if f.exists() else []:
                h = math.radians(b[2])
                u, v = np.array([math.sin(h), math.cos(h)]) * (b[3] / 2), np.array([math.cos(h), -math.sin(h)]) * (b[4] * 0.42)
                dr.polygon([((b[0] + s * u[0] + t * v[0] - cm.ox) / cm.px, (cm.oy - b[1] - s * u[1] - t * v[1]) / cm.px) for s, t in ((1, 1), (1, -1), (-1, -1), (-1, 1))], fill=1)
    return np.asarray(im)


def _evidence(slug: str, x0: float, y0: float, x1: float, y1: float):
    """(per pixel of the 0.3 m photo: 1 deck, 0 boat or roof, -1 open water, -2 land), its mosaic, or None."""
    from PIL import Image
    from scipy import ndimage as ndi
    import flatwater
    from .features import Mosaic, lum, roofs_on, wide_blur
    cm = Mosaic(slug, "c", 13, x0, y0, x1, y1)
    if not cm.have.all():                                         # 0.6 m photos over part of it (New York's east side)
        c12 = Mosaic(slug, "c", 12, x0, y0, x1, y1)
        dr, dc = round((c12.oy - cm.oy) / cm.px), round((cm.ox - c12.ox) / cm.px)
        for r, c in zip(*np.nonzero(~cm.have)):
            u, v = (r * 256 + dr) // 2, (c * 256 + dc) // 2
            t = c12.a[u:u + 128, v:v + 128]
            cm.a[r * 256:r * 256 + 256, c * 256:c * 256 + 256] = np.asarray(Image.fromarray(t).resize((256, 256), Image.BILINEAR))
    H, W = cm.a.shape[:2]
    k = np.arange(0, max(H, W), 4)
    gx, gy = cm.ox + (k[k < W] + 2) * cm.px, cm.oy - (k[k < H] + 2) * cm.px
    wat = np.repeat(np.repeat(flatwater.at(slug, *np.meshgrid(gx, gy)), 4, 0), 4, 1)[:H, :W]
    if not wat.any():
        return None
    rgb = cm.a.astype(np.float32)
    seen = rgb.max(-1) > 0
    L = lum(rgb)
    ref = wat & seen
    if not ref.any():
        return None
    # the water's own level round each spot (pale over shallows, dark over the channel): the darker third within 30 m
    q = 16
    h, w = H // q, W // q
    B = np.where(ref, L, np.nan)[:h * q, :w * q].reshape(h, q, w, q).transpose(0, 2, 1, 3).reshape(h, w, -1)
    some = np.isfinite(B).sum(-1) > q * q / 4
    low = np.full((h, w), np.nan, np.float32)
    low[some] = np.nanpercentile(B[some], 40, axis=-1)
    low[~some] = 999.0                                            # (sorts last: not among the dark ones)
    near = ndi.uniform_filter(some.astype(np.float32), 13)
    lv = np.sort(np.lib.stride_tricks.sliding_window_view(np.pad(low, 6, constant_values=999.0), (13, 13)).reshape(h, w, 169), -1)
    lv = np.take_along_axis(lv, (near * 169 * 0.3).astype(int)[..., None], -1)[..., 0]
    lv = np.where(lv > 900, np.median(L[ref]), lv).astype(np.float32)
    lv = np.pad(np.repeat(np.repeat(lv, q, 0), q, 1), ((0, H - h * q), (0, W - w * q)), mode="edge")
    dk = (ref & (L < lv + 16)).astype(np.float32)
    d = wide_blur(dk, 30)
    C = np.where(ref & (d > 0.02), L - wide_blur(L * dk, 30) / np.maximum(d, 1e-3), 0.0)
    ev = np.full((H, W), -2, np.int8)
    ev[wat] = -1
    green = rgb[..., 1] - np.maximum(rgb[..., 0], rgb[..., 2] * 0.9) > np.maximum(7, 0.09 * L)
    ev[(C > 26) & ~green] = 1
    hull = ndi.binary_opening(C > 118, np.ones((8, 8)))           # white and over 2.4 m wide
    lab, n = ndi.label(hull)
    for k, sl in enumerate(ndi.find_objects(lab)):
        ln = math.hypot(sl[0].stop - sl[0].start, sl[1].stop - sl[1].start) * cm.px
        if ln > 11 and (lab[sl] == k + 1).sum() * cm.px ** 2 / ln < 0.16 * ln and (lab[sl] == k + 1).sum() * cm.px ** 2 / ln < 3.4:
            hull[sl] &= lab[sl] != k + 1                          # long and narrow: new timber or concrete in the sun
    hull = ndi.binary_dilation(hull, iterations=2)                # and its half-bright edge
    ev[wat & hull] = 0
    ev[wat & roofs_on(slug, cm, 1.8)] = 0
    ev[wat & _boats_on(slug, cm)] = 0
    return ev, C, cm


def _lines(E: np.ndarray, px: float, lo: float) -> list:
    """The straight lines that collect the most deck in a small score window, best first: up to three from each of ANG
    directions as (score m, r0, c0, r1, c1). The caller checks each against what the ones before it used up."""
    H, W = E.shape
    ys, xs = np.nonzero(E > 0)
    if not len(ys):
        return []
    F = np.full((H + 2, W + 2), -1.6, np.float32)                 # a border to fall on
    F[1:-1, 1:-1] = E
    my, mx = (ys.min() + ys.max()) / 2, (xs.min() + xs.max()) / 2
    got = []
    for a in range(ANG):
        t = math.pi * a / ANG
        dr, dc = math.sin(t), math.cos(t)
        al, ac = (ys - my) * dr + (xs - mx) * dc, (ys - my) * dc - (xs - mx) * dr
        u = np.arange(math.floor(al.min()) - 1, al.max() + 2, dtype=np.float32)
        o = np.arange(math.floor(ac.min()) - 1, ac.max() + 2, dtype=np.float32)
        r = np.clip(my + u[None] * dr + o[:, None] * dc + 1.5, 0, H + 1).astype(np.int32)
        c = np.clip(mx + u[None] * dc - o[:, None] * dr + 1.5, 0, W + 1).astype(np.int32)
        A = F[r, c]
        B = A.copy()
        B[1:] += A[:-1]
        B[:-1] += A[1:]
        S = np.zeros((len(o), len(u) + 1), np.float32)
        np.cumsum(B / 3, 1, out=S[:, 1:])
        m = np.minimum.accumulate(S, 1)
        G = S - m
        top = G.max(1)
        for _ in range(3):
            i = int(top.argmax())
            if top[i] * px < lo:
                break
            j = int(G[i].argmax())
            j0 = int(np.flatnonzero(S[i, :j + 1] <= m[i, j] + 1e-4)[-1])
            a0, a1 = float(u[min(j0, len(u) - 1)]), float(u[max(j - 1, 0)])
            got.append((float(top[i]) * px, my + a0 * dr + o[i] * dc, mx + a0 * dc - o[i] * dr, my + a1 * dr + o[i] * dc, mx + a1 * dc - o[i] * dr))
            top[max(0, i - 6):i + 7] = 0
    return sorted(got, reverse=True)


def _score(E: np.ndarray, p, q, px: float) -> float:
    n = max(2, int(np.hypot(*(q - p))))
    t = np.linspace(0, 1, n)[:, None]
    d = (q - p) / max(np.hypot(*(q - p)), 1e-6)
    P = p + (q - p) * t
    tot = 0.0
    for o in (-1, 0, 1):
        r = np.clip(np.rint(P[:, 0] + o * d[1]).astype(int), 0, E.shape[0] - 1)
        c = np.clip(np.rint(P[:, 1] - o * d[0]).astype(int), 0, E.shape[1] - 1)
        tot += float(E[r, c].sum())
    return tot / 3 * px


def _fit(ev: np.ndarray, p: np.ndarray, q: np.ndarray, px: float):
    """Middle, width and direction of a deck from its own pixels: two passes over cross-sections 1 px apart."""
    from scipy import ndimage as ndi
    w = 3.0
    for lim in (5, 22):
        d = q - p
        ln = float(np.hypot(*d))
        if ln < 4:
            return None
        d = d / ln
        n = np.array([-d[1], d[0]])
        s = np.arange(0, ln, 1.0)
        o = np.arange(-lim, lim + 0.1, 0.5)
        P = p[None, None] + s[:, None, None] * d + o[None, :, None] * n
        V = ndi.map_coordinates(ev, [P[..., 0], P[..., 1]], order=0, mode="constant", cval=-2, prefilter=False)
        on = V == 1
        mid = len(o) // 2
        # the run of deck round the line in each section, bounded by water on both sides to count for the width
        # (what is not deck, grown out from the line: the first on either side)
        off = ~on
        off[:, mid - 1:mid + 2] = False
        up = np.where(off[:, mid:].any(1), off[:, mid:].argmax(1), len(o) - mid) - 1
        dn = np.where(off[:, mid::-1].any(1), off[:, mid::-1].argmax(1), mid + 1) - 1
        hit = on[:, mid - 1:mid + 2].any(1)
        iu, il = np.clip(mid + up + 1, 0, len(o) - 1), np.clip(mid - dn - 1, 0, len(o) - 1)
        k = np.arange(len(s))
        clean = hit & (V[k, iu] < 0) & (V[k, il] < 0) & (up + 0 < len(o) - mid - 1) & (dn < mid)
        tight = clean.mean() < 0.2
        if tight:
            clean = hit & (V[k, iu] < 1) & (V[k, il] < 1) & (up < len(o) - mid - 1) & (dn < mid)
        if clean.sum() < max(3, 0.08 * len(s)):
            if lim == 5 and hit.sum() >= 3:                       # wider than this pass looks
                continue
            return p, q, w * px, float(hit.mean()), 0.0, 9.0
        c = (o[mid] + (up - dn) * 0.25)[clean]
        wd = ((up + dn + 1) * 0.5)[clean]
        good = wd < np.median(wd) * 1.5 + 1                       # sections without a finger or a boat beside them
        if tight:                                                # (what is seen of a boat widens it: the narrowest are the deck)
            good = wd <= np.percentile(wd, 35) + 0.5
        sc, cc = s[clean][good], c[good]
        if np.ptp(sc) > 0.4 * ln and len(sc) > 6:
            k1, k0 = np.polyfit(sc, cc, 1)
        else:
            k1, k0 = 0.0, float(np.median(cc))
        w = float(np.median(wd[good]))
        if tight and w * px > 4:                                  # deck and hulls as one
            return None
        p, q = p + n * k0, q + n * (k0 + k1 * ln)
        # past the deck's end the line may run on over a boat: cut where a gap comes shortly before an end
        a, b = 0, len(s)
        g3, g23 = round(1.3 / px), round(8 / px)
        gap = np.convolve(~hit, np.ones(g3), "valid") >= g3
        for g in np.flatnonzero(gap):
            if g < g23 and g + g3 > a and g < len(s) / 2:
                a = g + g3
            if g > len(s) - g23 - g3 and g < b and g > len(s) / 2:
                b = g
        if (a or b < len(s)) and b - a > 4:
            d = q - p
            p, q = p + d * (a / len(s)), p + d * (b / len(s))
            hit = hit[a:b]
    return p, q, w * px, float(hit.mean()), float(clean.mean()), float(np.std(wd[good]) * px)


def find(slug: str, i: int, j: int) -> list[list]:
    """Decks whose middle lies in level-9 tile i, j: [x0, y0, x1, y1, width, r, g, b]."""
    from scipy import ndimage as ndi
    x0, y0 = -ROOT / 2 + i * S9, -ROOT / 2 + j * S9
    got = _evidence(slug, x0 - PAD, y0 - PAD, x0 + S9 + PAD, y0 + S9 + PAD)
    if got is None:
        return []
    ev, C, cm = got
    px = cm.px
    near = ndi.binary_dilation(ev >= 0, iterations=2)
    lab, n = ndi.label(near, np.ones((3, 3)))
    size = ndi.sum(ev == 1, lab, np.arange(1, n + 1)) if n else []
    out = []
    for k, sl in enumerate(ndi.find_objects(lab)):
        h, w = sl[0].stop - sl[0].start, sl[1].stop - sl[1].start
        if size[k] * px * px < 4 or math.hypot(h, w) * px < 5:
            continue
        g = 3
        r0, c0 = max(0, sl[0].start - g), max(0, sl[1].start - g)
        win = (slice(r0, sl[0].stop + g), slice(c0, sl[1].stop + g))
        e = np.where((lab[win] == k + 1) | (ev[win] < 0), ev[win], -1).astype(np.int8)
        E = np.choose(e + 2, [-1.6, -1.6, -0.12, 1.0]).astype(np.float32)
        rr, cc = np.mgrid[0:E.shape[0], 0:E.shape[1]].astype(np.float32)
        con = C[win]
        got: list = []                                              # (start, end, width px, contrast)
        for _ in range(12):
            new = 0
            for sc, *b in _lines(E, px, MIN_MORE if got else MIN_FIRST):
                p, q = np.array(b[:2]), np.array(b[2:])
                if sc < (MIN_MORE if got else MIN_FIRST) or _score(E, p, q, px) < 0.8 * sc:
                    continue
                new += 1
                f = _fit(e, p, q, px)
                wd = f[2] if f else 1.0
                if f:
                    p, q = f[0], f[1]
                # used up, whether it is kept or not: deck once drawn counts for no other line
                d = q - p
                ln = max(float(np.hypot(*d)), 1e-3)
                d = d / ln
                al, ac = (rr - p[0]) * d[0] + (cc - p[1]) * d[1], np.abs(-(rr - p[0]) * d[1] + (cc - p[1]) * d[0])
                E[(al > -2) & (al < ln + 2) & (ac < wd / px / 2 + 1.2) & (E > 0)] = -0.12
                def no(why):
                    if WHY is not None:
                        WHY.append([why, *(round(float(v), 1) for v in (cm.ox + (c0 + p[1]) * px, cm.oy - (r0 + p[0]) * px, cm.ox + (c0 + q[1]) * px, cm.oy - (r0 + q[0]) * px))])
                if not f:
                    no("fit")
                    continue
                _, _, wd, hit, clean, un = f
                T = ln * px
                if hit < 0.55 or clean < 0.12 or un > 0.35 * wd + 0.35 or not 0.45 <= wd <= 9 or T < 1.7 * wd or T < 2.8:
                    no(f"shape hit {hit:.2f} clean {clean:.2f} un {un:.2f} w {wd:.1f}")
                    continue
                if wd > 3.4 and T / wd < 2.6 and not got:        # a raft or a barge
                    no("raft")
                    continue
                # solid: glint on waves lines up too, with water all through it
                z = e[(al > 1) & (al < ln - 1) & (ac < max(0.7, wd / px / 2 - 1.0))]
                o2 = (ac > wd / px / 2 + 1.0 / px) & (ac < wd / px / 2 + 3.5 / px) & (al > 1) & (al < ln - 1) & (e != 0) & (e != -2)
                calm = o2.sum() > 20 and (e[o2] == 1).mean() < 0.06          # (a deck partly in shade has quiet water beside it)
                if (z == 1).sum() < (0.72 if calm else 0.9) * (z != 0).sum():
                    no(f"glint {(z == 1).sum() / max((z != 0).sum(), 1):.2f}")
                    continue
                # wide: planks all over, not two hulls with a deck between
                if wd > 3.2 and (e[(al > 1) & (al < ln - 1) & (ac < wd / px / 2 - 0.5)] == 1).mean() < 0.86:
                    no("gaps")
                    continue
                # planks are one colour from end to end; what is seen inside a boat is not
                v = con[(al > 1) & (al < ln - 1) & (ac < max(0.7, wd / px / 2 - 0.8)) & (e == 1)]
                if len(v) < 6:
                    continue
                q1, tone, q3 = np.percentile(v, (20, 50, 80))
                if q3 - q1 > 38 + (12 if T > 20 else 0):
                    no(f"tone {q3 - q1:.0f}")
                    continue
                # a deck ends at its edge; sand showing through the shallows fades out
                o2 = (ac > wd / px / 2 + 0.7 / px) & (ac < wd / px / 2 + 1.8 / px) & (al > 1) & (al < ln - 1) & (e != 0) & (e != -2)
                sd = (cc - p[1]) * d[0] - (rr - p[0]) * d[1] > 0
                if any((o2 & z).sum() > 8 and tone - np.percentile(con[o2 & z], 25) < 18 for z in (sd, ~sd)):
                    no("soft")
                    continue
                if T < 14 and got:                      # a finger or a head: square to a deck it touches, and of its colour
                    ok = False
                    for p2, q2, w2, t2 in got:
                        e2 = (q2 - p2) / np.hypot(*(q2 - p2))
                        if min(abs(d @ e2), 1) > 0.26 and abs(d @ e2) < 0.966 or abs(tone - t2) > 28:
                            continue
                        if min(_dist(p, p2, q2)[0], _dist(q, p2, q2)[0], _dist((p + q) / 2, p2, q2)[0], _dist(p2, p, q)[0], _dist(q2, p, q)[0]) < w2 / 2 + 1.8 / px:
                            ok = True
                    if not ok:
                        no("apart")
                        continue
                got.append((p, q, wd / px, float(tone)))
                X = [cm.ox + (c0 + p[1] + 0.5) * px, cm.oy - (r0 + p[0] + 0.5) * px, cm.ox + (c0 + q[1] + 0.5) * px, cm.oy - (r0 + q[0] + 0.5) * px]
                mx, my = (X[0] + X[2]) / 2, (X[1] + X[3]) / 2
                if x0 <= mx < x0 + S9 and y0 <= my < y0 + S9:
                    v = cm.a[win][(al > 1) & (al < ln - 1) & (ac < max(0.7, wd / px / 2 - 0.8)) & (e == 1)]
                    out.append([*X, float(np.clip(wd, 0.7, 9)), *(int(c) for c in np.median(v, 0))])
            if not new:
                break
    return out


def _tile(a):
    return find(*a)


def _dist(p, a, b):
    d = b - a
    t = float(np.clip(((p - a) @ d) / max(d @ d, 1e-9), 0, 1))
    return float(np.hypot(*(p - a - t * d))), t


def _cross(s, q) -> bool:
    """Do two centre lines cross?"""
    def side(a, b, p):
        return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])
    return side(s[0], s[1], q[0]) * side(s[0], s[1], q[1]) < 0 and side(q[0], q[1], s[0]) * side(q[0], q[1], s[1]) < 0


def _heights(slug: str, D: np.ndarray) -> np.ndarray:
    """Lidar's height above the water along each deck (its lower half: boats and people stand above), nan without returns."""
    import rasterio
    h, open_ = np.full(len(D), np.nan), {}
    for k, (xa, ya, xb, yb, _) in enumerate(D):
        n = max(3, int(math.hypot(xb - xa, yb - ya)))
        t = (np.arange(n) + 0.5) / n
        x, y = xa + (xb - xa) * t, ya + (yb - ya) * t
        v = []
        for u, w in zip(x, y):
            key = (math.floor((u + ROOT / 2) / S9), math.floor((w + ROOT / 2) / S9))
            if key not in open_:
                f = _fsp.CACHE / slug / "lidar" / f"{key[0]}_{key[1]}_ndsm.tif"
                if len(open_) > 40:
                    open_.clear()
                open_[key] = rasterio.open(f).read(1) if f.exists() else None
            a = open_[key]
            if a is not None:
                v.append(a[min(1279, int(-ROOT / 2 + (key[1] + 1) * S9 - w)), min(1279, int(u + ROOT / 2 - key[0] * S9))])
        v = np.array(v)
        v = v[(v > 0.35) & (v < 3.6)]
        if len(v) >= max(2, 0.25 * n):
            h[k] = np.percentile(v, 35)
    return h


def _bridges(slug: str) -> list:
    import region as reg
    f = reg.region_dir(slug) / "bridges.json"
    return [(np.array(b["pts"], float)[:, :2], b["width_m"] / 2 + 6) for b in json.loads(f.read_text())["bridges"]] if f.exists() else []


def _on(s, p: np.ndarray, w: float) -> bool:
    """Is a line (part of) a road bridge?"""
    c = (s[0] + s[1]) / 2
    if (c < p.min(0) - w).any() or (c > p.max(0) + w).any():
        return False
    return min(_dist(c, a, b)[0] for a, b in zip(p, p[1:])) < w


@functools.lru_cache(maxsize=1)
def _drawn(slug: str):
    import region as reg
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    w = reg.load(slug).get("water_info") or {}
    return (np.asarray(Image.open(reg.region_dir(slug) / w["nhd_file"])), w["nhd_px_m"], w["half_m"]) if w.get("nhd_file") else None


def _wet(slug: str, x, y) -> np.ndarray:
    """Water by the levelled heights or the drawn shoreline (the levelled sheets have seams far out, which are no bank)."""
    import flatwater
    o = np.array(flatwater.at(slug, x, y))
    if (d := _drawn(slug)) is not None:
        a, px, half = d
        c, r = np.floor((np.asarray(x) + half) / px).astype(int), np.floor((half - np.asarray(y)) / px).astype(int)
        ok = (c >= 0) & (r >= 0) & (c < a.shape[1]) & (r < a.shape[0])
        o |= ok & (a[np.clip(r, 0, a.shape[0] - 1), np.clip(c, 0, a.shape[1] - 1)] > 127)
    return o


def _stands(slug: str, S: list) -> float:
    """Share of the way along some decks with a lidar return over 0.5 m within 2 m: pilings, boats alongside."""
    import rasterio
    hit = n = 0
    open_: dict = {}
    for s in S:
        t = (np.arange(max(3, int(np.hypot(*(s[1] - s[0]))))) + 0.5)[:, None]
        for x, y in s[0] + (s[1] - s[0]) * t / len(t):
            k = (math.floor((x + ROOT / 2) / S9), math.floor((y + ROOT / 2) / S9))
            if k not in open_:
                f = _fsp.CACHE / slug / "lidar" / f"{k[0]}_{k[1]}_ndsm.tif"
                open_[k] = rasterio.open(f).read(1) if f.exists() else np.zeros((1280, 1280), np.float32)
            r, c = int(-ROOT / 2 + (k[1] + 1) * S9 - y), int(x + ROOT / 2 - k[0] * S9)
            n += 1
            hit += bool((open_[k][max(r - 2, 0):r + 3, max(c - 2, 0):c + 3] > 0.5).any())
    return hit / max(n, 1)


def join(slug: str, S: list[list]) -> tuple[list[list], dict]:
    """Pieces of one pier joined, doubles and loose decks dropped, ends brought to the bank or the deck they meet."""
    S = sorted(([np.array(s[:2]), np.array(s[2:4]), s[4], s[5:8]] for s in S), key=lambda s: -float(np.hypot(*(s[1] - s[0]))))
    n0 = len(S)
    B = _bridges(slug)
    S = [s for s in S if not any(_on(s, p, w) for p, w in B)]
    keep: list = []
    grid: dict = {}

    def cells(s):
        n = int(np.hypot(*(s[1] - s[0])) / 10) + 2
        return {(int(p[0] // 25), int(p[1] // 25)) for p in s[0] + (s[1] - s[0]) * np.linspace(0, 1, n)[:, None]}

    def by(s):
        o = set()
        for a, b in cells(s):
            for i in (-1, 0, 1):
                for j in (-1, 0, 1):
                    o |= grid.get((a + i, b + j), set())
        return o
    for s in S:
        d = s[1] - s[0]
        ln = float(np.hypot(*d))
        d = d / ln
        near = by(s)
        t = np.linspace(0.04, 0.96, 12)[:, None]
        P = np.concatenate([s[0] + (s[1] - s[0]) * t + np.array([-d[1], d[0]]) * s[2] * f for f in (-0.35, 0, 0.35)])
        under = np.zeros(len(P), bool)
        for k in near:
            q = keep[k]
            e = q[1] - q[0]
            le = float(np.hypot(*e))
            al, ac = (P - q[0]) @ e / le, (P - q[0]) @ np.array([-e[1], e[0]]) / le
            under |= (al > 0) & (al < le) & (np.abs(ac) < q[2] / 2)
        drop = bool(under.mean() > 0.45)                            # already decked
        for k in () if drop else near:
            q = keep[k]
            e = q[1] - q[0]
            le = float(np.hypot(*e))
            e = e / le
            if abs(d @ e) < 0.985:
                # a short one inside a wide one
                if max(_dist((s[0] + s[1]) / 2, q[0], q[1])[0], 0) < q[2] / 2 and ln < q[2] * 1.3:
                    drop = True
                continue
            n = np.array([-e[1], e[0]])
            off = [(p - q[0]) @ n for p in (s[0], s[1])]
            if max(map(abs, off)) > (q[2] + s[2]) / 2 * 0.8:
                continue
            u = sorted((p - q[0]) @ e for p in (s[0], s[1]))
            over = min(u[1], le) - max(u[0], 0)
            if over > 0.5 * ln:
                drop = True
            elif over > (-14.0 if min(le, ln) > 10 and abs(d @ e) > 0.999 else -3.0) and max(map(abs, off)) < 0.9:      # goes on from it (cut by a tile's edge or a boat)
                q[0], q[1] = q[0] + e * min(0, u[0]), q[0] + e * max(le, u[1])
                drop = True
            if drop:
                break
        if not drop:
            keep.append(list(s))
            for c in cells(s):
                grid.setdefault(c, set()).add(len(keep) - 1)
    # which end meets what: the bank, or the side or end of another deck
    root = [0] * len(keep)
    link: list[set] = [set() for _ in keep]
    for k, s in enumerate(keep):
        for e in (0, 1):
            p, d = s[e], s[e] - s[1 - e]
            d = d / np.hypot(*d)
            t = np.arange(0.0, 5.1, 0.5)
            wet = _wet(slug, p[0] + d[0] * t, p[1] + d[1] * t)
            side = np.array([-d[1], d[0]]) * (s[2] / 2 + 1.5)
            if not wet.all():
                s[e] = p + d * (float(t[np.argmin(wet)]) + 0.6)
                root[k] |= 1 << e
            elif not _wet(slug, np.array([p[0] + side[0], p[0] - side[0]]), np.array([p[1] + side[1], p[1] - side[1]])).all():
                root[k] |= 4                                    # a walk along the bank
        for m in by(s):
            if m == k:
                continue
            q = keep[m]
            for e in (0, 1):
                g, t = _dist(s[e], q[0], q[1])
                if e == 0 and _cross(s, q):
                    link[k].add(m)
                    link[m].add(k)
                    break
                if g < q[2] / 2 + 2.2:
                    link[k].add(m)
                    link[m].add(k)
                    # its end goes to the other's near side, its root under the edge
                    d = s[e] - s[1 - e]
                    d = d / np.hypot(*d)
                    f = q[1] - q[0]
                    f = f / np.hypot(*f)
                    c = abs(d @ np.array([-f[1], f[0]]))
                    if c > 0.5 and 0.02 < t < 0.98:
                        n = np.array([-f[1], f[0]])
                        o = float((s[1 - e] - q[0]) @ n)
                        want = math.copysign(q[2] / 2 - 0.05, o)
                        now = float((s[e] - q[0]) @ n)
                        if abs(o) > q[2] / 2 + 1:
                            s[e] = s[e] + d * (now - want) / max(-(d @ n) * math.copysign(1, o), 0.3) * math.copysign(1, o)
    seen, out, loose = set(), [], 0
    H = _heights(slug, [np.array([*s[0], *s[1], s[2]]) for s in keep])
    for k in range(len(keep)):
        if k in seen:
            continue
        g, todo = [], [k]
        seen.add(k)
        while todo:
            a = todo.pop()
            g.append(a)
            for b in link[a] - seen:
                seen.add(b)
                todo.append(b)
        T = [float(np.hypot(*(keep[a][1] - keep[a][0]))) for a in g]
        lid = [t for t, a in zip(T, g) if np.isfinite(H[a])]
        tied = any(root[a] & 3 for a in g)
        if not tied:                    # its way ashore may be hidden by a crown: straight on from an end, the nearest one
            far = []
            for a, t in zip(g, T):
                for e in (0, 1):
                    p, d = keep[a][e], (keep[a][e] - keep[a][1 - e]) / max(t, 1e-6)
                    u = np.arange(5.0, 5.1 + min(12.0, 0.6 * t), 0.5)
                    wet = _wet(slug, p[0] + d[0] * u, p[1] + d[1] * u)
                    free = all(_dist(p, keep[b][0], keep[b][1])[0] > keep[b][2] / 2 + 2.5 for b in link[a])
                    if free and not wet.all():
                        far.append((float(u[np.argmin(wet)]), a, e))
            if far:
                u, a, e = min(far)
                d = keep[a][e] - keep[a][1 - e]
                keep[a][e] = keep[a][e] + d / np.hypot(*d) * (u + 0.6)
                root[a] |= 1 << e
                tied = True
        # a marina whose way to the bank is under a crown, or a gangway too thin to see; one pier near the bank likewise
        c = keep[g[0]]
        by_bank = not _wet(slug, *np.concatenate([c[e][:, None] + 22 * np.array([np.cos(np.arange(16) * 0.393), np.sin(np.arange(16) * 0.393)]) for e in (0, 1)], 1)).all()
        # nothing ashore within 30 m and nothing standing there in the lidar: a boat's wake
        out_at_sea = not tied and all(_wet(slug, *(keep[a][e][:, None] + 30 * np.array([np.cos(np.arange(16) * 0.393), np.sin(np.arange(16) * 0.393)]))).all() for a in g for e in (0, 1)) and _stands(slug, [keep[a] for a in g]) < 0.15
        if out_at_sea or not tied and not (len(g) > 1 and sum(T) > 25 and (sum(lid) > 0.4 * sum(T) or len(g) > 3)) and not (T[0] > 8 and T[0] > 4.5 * c[2] and lid and by_bank):
            loose += len(g)
            if WHY is not None:
                WHY.extend(["loose", *(float(v) for v in (*keep[a][0], *keep[a][1]))] for a in g)
            continue
        if len(g) == 1:                  # alone and all along the bank: a beach's edge, a sunk log, a wall
            t = np.linspace(0.15, 0.95, 9)[:, None]
            P, d = c[0] + (c[1] - c[0]) * t, (c[1] - c[0]) / T[0]
            o = np.array([-d[1], d[0]]) * (c[2] / 2 + 3)
            if (~_wet(slug, *(P + o).T) | ~_wet(slug, *(P - o).T)).mean() > 0.6:
                loose += 1
                continue
        L = np.array([np.hypot(*(keep[a][1] - keep[a][0])) for a in g])
        h = H[g]
        ok = np.isfinite(h)
        deck = float(np.clip(np.average(h[ok], weights=L[ok]), 0.6, 2.6)) if ok.any() else 1.2
        for a in g:
            s, r = keep[a], root[a]
            if np.hypot(*(s[1] - s[0])) < 2.5:
                continue
            p, q = (s[1], s[0]) if r & 2 and not r & 1 else (s[0], s[1])
            out.append([*(round(float(v), 2) for v in (*p, *q)), round(s[2], 2), round(deck, 2), int(bool(r & 3)), *s[3]])
    return out, {"lines": n0, "joined": len(keep), "loose": loose, "with_lidar": int(np.isfinite(H).sum())}


def _platform(a):
    from . import platforms
    return platforms.tile(*a)


def wide(slug: str, W: list[list], narrow: list[list]) -> tuple[list[list], list[list]]:
    """The wide decks (rb/platforms.py) as records, brought to the bank or the deck they meet, and the narrow ones left beside them."""
    import region as reg
    boats = []
    for f in (reg.region_dir(slug) / "f").glob("*_*.json"):
        boats += [b[:4] for b in json.loads(f.read_text()).get("boats", [])]
    B = np.array(boats, float).reshape(-1, 4)
    seg = [(np.array(w[:2]), np.array(w[2:4]), w[4]) for w in W]
    br = _bridges(slug)
    out, keep = [], []
    for k, (p, q, wd) in enumerate(seg):
        T = float(np.hypot(*(q - p)))
        d = (q - p) / T
        if any(_on([p, q], pts, w) for pts, w in br):
            continue
        if wd < 6.5:                                # timber, and measured better as such (at 0.3 m)
            P = p + (q - p) * np.linspace(0.05, 0.95, 13)[:, None]
            if np.mean([any(_dist(x, np.array(s[:2]), np.array(s[2:4]))[0] < s[4] / 2 + 0.5 for s in narrow) for x in P]) >= 0.5:
                continue
        if T < 40 and len(B):                       # boats where the photo has them too
            al, ac = (B[:, :2] - p) @ d, np.abs((B[:, :2] - p) @ np.array([-d[1], d[0]]))
            if ((al > 0) & (al < T) & (ac < wd / 2)).any():
                continue
        p, q = p.copy(), q.copy()
        end = []
        for e in (0, 1):
            x, v = (p, -d) if e == 0 else (q, d)
            t = np.arange(0.0, 12.1, 0.5)
            dry = ~_wet(slug, x[0] + v[0] * t, x[1] + v[1] * t)
            to = float(t[np.argmax(dry)]) + 0.6 if dry.any() else None
            for m, (a, b, w2) in enumerate(seg):    # another wide deck that way
                if m == k:
                    continue
                for u in t[t < 8]:
                    if _dist(x + v * u, a, b)[0] < w2 / 2 and (to is None or u < to):
                        to = float(u) + 0.3
                        break
            end.append(dry.any())
            if to is not None:
                if e == 0:
                    p = p - d * to
                else:
                    q = q + d * to
        n = np.array([-d[1], d[0]])
        s = np.linspace(0, 1, max(4, int(T / 6)))[:, None]
        rim = np.concatenate([p + (q - p) * s + n * o * (wd / 2 + 9) for o in (-1, 1)])
        ashore = any(end) or T > 60 and not _wet(slug, rim[:, 0], rim[:, 1]).all()       # (a short one that only lies along a quay is a boat or a pontoon)
        touch = any(m != k and min(_dist(p, a, b)[0], _dist(q, a, b)[0], _dist(a, p, q)[0], _dist(b, p, q)[0]) < (wd + w2) / 2 + 5 for m, (a, b, w2) in enumerate(seg))
        keep.append((p, q, wd))
        out.append([*(round(float(v), 2) for v in (*p, *q)), round(wd, 2), round(float(np.clip(W[k][8], 0.8, 9)), 2), 2 if ashore or touch else 3, *W[k][5:8]])
    left = []
    for s in narrow:
        a, b = np.array(s[:2]), np.array(s[2:4])
        P = a + (b - a) * np.linspace(0.1, 0.9, 7)[:, None]
        if np.mean([any(_dist(x, p, q)[0] < wd / 2 + 1.0 for p, q, wd in keep) for x in P]) < 0.5:
            left.append(s)
    return out, left


def _beside(a):
    """How a deck stands out from the photo beside it: (0.3 m photo?, step over the darker side, over the brighter side, share of its
    length over the darker side, its colour, how much its brightness varies along it)."""
    from .features import Mosaic, lum
    slug, d = a
    p0, p1, w = np.array(d[:2]), np.array(d[2:4]), d[4]
    T = float(np.hypot(*(p1 - p0)))
    u = (p1 - p0) / T
    n = np.array([-u[1], u[0]])
    lo, hi = np.minimum(p0, p1) - w / 2 - 12, np.maximum(p0, p1) + w / 2 + 12
    c = Mosaic(slug, "c", 13, *lo, *hi)
    fine = bool(c.have.all())
    if not fine:
        c = Mosaic(slug, "c", 12, *lo, *hi)
    A = c.a.astype(np.float32)
    L = lum(A)
    t = np.arange(1, max(T - 1, 2), 0.6)[:, None]

    def at(M, o):
        P = p0 + u * t + n * o
        return M[((c.oy - P[:, 1]) / c.px).astype(int).clip(0, L.shape[0] - 1), ((P[:, 0] - c.ox) / c.px).astype(int).clip(0, L.shape[1] - 1)]
    m = np.median([at(L, o) for o in (-w * 0.2, 0, w * 0.2)], 0)
    q = [np.median([at(L, s * (w / 2 + e)) for e in (1.5, 2.2, 3)], 0) for s in (-1, 1)]
    dark = np.minimum(*q)
    return fine, float(np.median(m - dark)), float(np.median(m - np.maximum(*q))), float((m > dark + 8).mean()), np.median(at(A, 0), 0), float(m.std())


def _long_beside(p, q, a, b) -> bool:
    """Is p-q a long deck that a-b runs along (within 6 degrees)?"""
    e, f = q - p, b - a
    n = float(np.hypot(*e))
    return n > 60 and abs(e[0] * f[1] - e[1] * f[0]) < 0.1 * n * float(np.hypot(*f))


def sift(slug: str, D: list[list], M: list) -> tuple[list[list], int]:
    """A last look at every deck against the photo beside it (M: _beside of each). What goes: a wide one hardly brighter than the
    water, a green one (an islet); in a 0.6 m photo a thin or short line (glint, an oil boom) and one with no edge on one side (it
    crosses a barge); a line along a road bridge (its cables seen over the water); one that only doubles the rim of a wide deck."""
    br = _bridges(slug)
    big = []
    out = []
    for d, (fine, s1, s2, share, rgb, sd) in sorted(zip(D, M), key=lambda v: v[0][6] < 2):       # (the wide ones first)
        a, b = np.array(d[:2]), np.array(d[2:4])
        T = float(np.hypot(*(b - a)))
        if d[6] > 1:
            # (2.2: no lidar height, the photo's word alone; then it must end on both sides: a beach does not)
            # (a row of moored boats: white, dark, white)
            if (fine and T < 60 and sd > 22.8) or (T < 65 and s1 < 25) or (d[5] == 2.2 and s2 < 12) or (T < 45 and rgb[1] - rgb[0] >= 3 and rgb[1] - rgb[2] >= 8 and rgb[0] < 120):
                continue
            big.append((a, b, d[4]))
        else:
            if not fine and (d[4] < 1.7 or T < 22 and s2 < 60 or s2 < 12 or share < 0.7):
                continue
            P = a + (b - a) * np.linspace(0.05, 0.95, 7)[:, None]
            if np.mean([any(_dist(x, p, q)[0] < w / 2 + (6 if _long_beside(p, q, a, b) else 2.5) for p, q, w in big) for x in P]) > 0.7:
                continue
            c, u = (a + b) / 2, (b - a) / T
            along = False
            for p, w in br:
                k = min(range(len(p) - 1), key=lambda i: _dist(c, p[i], p[i + 1])[0])
                v = (p[k + 1] - p[k]) / max(np.hypot(*(p[k + 1] - p[k])), 1e-6)
                along |= _dist(c, p[k], p[k + 1])[0] < w + 35 and abs(u[0] * v[1] - u[1] * v[0]) < 0.21 and np.hypot(*(p[-1] - p[0])) > 200
            if along:
                continue
        out.append(d)
    return out, len(D) - len(out)


def st_docks(r: Region) -> dict:
    from concurrent.futures import ProcessPoolExecutor
    import flatwater
    import region as reg
    if flatwater.mask(r.slug) is None:
        return {"skipped": "no levelled heights"}
    m = reg.load(r.slug)
    half = flatwater.mask(r.slug)[2]
    n = math.ceil(half / S9)
    g = np.arange(10.0, S9, 20.0)
    keys, sea = [], []
    for i in range(256 - n, 256 + n):
        for j in range(256 - n, 256 + n):
            w = _wet(r.slug, *np.meshgrid(-ROOT / 2 + i * S9 + g, -ROOT / 2 + j * S9 + g))
            if w.any():
                sea.append((r.slug, i, j))          # (a barge lies in open water too)
            if w.any() and not w.all():
                keys.append((r.slug, i, j))
    S = []
    with ProcessPoolExecutor(4) as ex:
        for s in ex.map(_tile, keys):
            S += s
        W = [w for t in ex.map(_platform, sea) for w in t]
    out, info = join(r.slug, S)
    big, out = wide(r.slug, W, out)
    out += big
    with ProcessPoolExecutor(4) as ex:
        out, info["sifted_out"] = sift(r.slug, out, list(ex.map(_beside, [(r.slug, d) for d in out], chunksize=8)))
    # what the boat finder took for boats on a barge is its cargo
    hull = [(np.array(d[:2]), np.array(d[2:4]), d[4]) for d in out if d[6] == 3]
    for f in (reg.region_dir(r.slug) / "f").glob("*_*.json"):
        J = json.loads(f.read_text())
        keep = [b for b in J.get("boats", []) if not any(_dist(np.array(b[:2]), p, q)[0] < w / 2 + 1 for p, q, w in hull)]
        if len(keep) < len(J.get("boats", [])):
            info["cargo"] = info.get("cargo", 0) + len(J["boats"]) - len(keep)
            J["boats"] = keep
            f.write_text(json.dumps(J, separators=(",", ":")))
    info["wide"], info["afloat"] = sum(d[6] > 1 for d in out), sum(d[6] == 3 for d in out)
    (reg.region_dir(r.slug) / "docks.json").write_text(json.dumps({"docks": out}, separators=(",", ":")))
    m["files_extra"] = sorted(set(m.get("files_extra", [])) | {"docks.json"})
    reg.save(r.slug, m)
    return {"tiles": len(keys), "docks": len(out), "total_m": round(sum(math.hypot(d[2] - d[0], d[3] - d[1]) for d in out)), **info}
