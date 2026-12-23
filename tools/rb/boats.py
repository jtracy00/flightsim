"""Boats (WORKPLAN 13.4): bright, boat-shaped objects lying on open water in the 0.3 m photo, drawn as 3D boats where they
are and taken out of the photo's finest levels, like the parked cars (rb/features.py).

    regions/<r>/f/<tile>.json  "boats": [[x, y, heading_deg, length_m, width_m, r, g, b], ...]

A boat is much brighter than the water round it, 4.5-32 m long, 2-6 times as long as wide, solid, and has water along most
of its outline. Piers and finger docks are under 2 m wide or far longer than a boat: an opening cuts them off. Anything
that fails stays in the photo. Heading: the bow is the narrower end."""
from __future__ import annotations

import math

import numpy as np

MIN_L, MAX_L = 4.5, 32.0


def erode(m: np.ndarray, n: int = 1) -> np.ndarray:
    """Erosion by the 4-neighbour cross, n times (outside counts as empty): scipy's to the bit, ~10x faster."""
    for _ in range(n):
        o = m.copy()
        o[1:] &= m[:-1]; o[:-1] &= m[1:]; o[:, 1:] &= m[:, :-1]; o[:, :-1] &= m[:, 1:]
        o[0] = o[-1] = False
        o[:, 0] = o[:, -1] = False
        m = o
    return m


def dilate(m: np.ndarray, n: int = 1) -> np.ndarray:
    for _ in range(n):
        o = m.copy()
        o[1:] |= m[:-1]; o[:-1] |= m[1:]; o[:, 1:] |= m[:, :-1]; o[:, :-1] |= m[:, 1:]
        m = o
    return m


def pieces(mask: np.ndarray, lo: float, hi: float, st, split: float = 0.0, reach: float = 0.0):
    """Connected pieces of a mask as (mask, window), lo to hi pixels each. A bigger one is also taken apart: eroded until
    it falls into pieces, each grown back inside it (hulls against a pier, cars side by side): only those over `split`
    pixels. reach: the least extent, pixels, worth looking at."""
    from scipy import ndimage as ndi
    lab, _ = ndi.label(mask, st)
    size = np.bincount(lab.ravel())
    for k, sl in enumerate(ndi.find_objects(lab)):
        if size[k + 1] < lo:
            continue
        if math.hypot(sl[0].stop - sl[0].start, sl[1].stop - sl[1].start) < reach:
            continue
        m0 = lab[sl] == k + 1
        if size[k + 1] <= hi:
            yield m0, sl
        if size[k + 1] < max(2 * lo, split):
            continue
        er = m0
        for e in (1, 2, 3, 4, 5):
            er = erode(er)
            l2, n2 = ndi.label(er, st)
            if n2 == 0:
                break
            if n2 < 2:
                continue
            n_ = np.bincount(l2.ravel())
            for q, s2 in enumerate(ndi.find_objects(l2)):
                if n_[q + 1] > hi or math.hypot(s2[0].stop - s2[0].start, s2[1].stop - s2[1].start) + 2 * e + 2 < reach:
                    continue
                a0, b0 = max(0, s2[0].start - e - 1), max(0, s2[1].start - e - 1)
                w2 = (slice(a0, min(m0.shape[0], s2[0].stop + e + 1)), slice(b0, min(m0.shape[1], s2[1].stop + e + 1)))
                m = dilate(l2[w2] == q + 1, e) & m0[w2]
                if lo <= m.sum() <= hi:
                    yield m, (slice(sl[0].start + w2[0].start, sl[0].start + w2[0].stop), slice(sl[1].start + w2[1].start, sl[1].start + w2[1].stop))


def water_at(slug: str, cm) -> np.ndarray | None:
    """Surveyed open water (river, pond, lake, bay: water_nhd.png) on the mosaic's pixels. The photo's own idea of water
    has shaded streets in it."""
    import region as reg
    from PIL import Image
    m, d = reg.load(slug), reg.region_dir(slug)
    wi = m.get("water_info")
    if not wi or not wi.get("nhd_file") or not (d / wi["nhd_file"]).exists():
        return None
    Image.MAX_IMAGE_PIXELS = None
    a, px = np.asarray(Image.open(d / wi["nhd_file"])), wi["nhd_px_m"]
    H, W = cm.a.shape[:2]
    c = ((cm.ox + (np.arange(W) + 0.5) * cm.px + wi["half_m"]) / px).astype(int)
    r = ((wi["half_m"] - (cm.oy - (np.arange(H) + 0.5) * cm.px)) / px).astype(int)
    ok, rk = (c >= 0) & (c < a.shape[1]), (r >= 0) & (r < a.shape[0])
    return (a[np.clip(r, 0, a.shape[0] - 1)][:, np.clip(c, 0, a.shape[1] - 1)] > 127) & ok[None, :] & rk[:, None]


def find(slug: str, cm, mm_, roof: np.ndarray, x0: float, y0: float, x1: float, y1: float, stats: dict):
    """(records of boats centred in the tile, mask of every boat found, water colour to fill it with) or ([], None, None)."""
    from scipy import ndimage as ndi
    from .features import lum, wide_blur
    wat = water_at(slug, cm)
    if wat is None or not wat.any():
        return [], None, None
    rgb = cm.a.astype(np.float32)
    seen = rgb.max(-1) > 0                                         # no photo at this level: black
    L_ = lum(rgb)
    # the water's own level: the darker half of what is mapped as water, at 25 m
    shore = ndi.distance_transform_edt(~wat) * cm.px
    zone = (shore < 25) & seen & ~roof     # the survey cuts whole piers out
    med = float(np.median(L_[wat & seen])) if (wat & seen).any() else 0.0
    dark = zone & (L_ < med + 18) & (np.ptp(rgb, axis=-1) < 45)
    dark &= (shore < 14) | (mm_.onto(cm, (0,)) < 0.5)                                 # a car park by the water is as dark: asphalt in the mask
    dark = ndi.binary_opening(dark, iterations=2)
    dark &= wide_blur(wat.astype(np.float32), 16 / cm.px) > 0.15     # woods and roofs in shade behind the shore
    # water is one big dark sheet that covers the mapped water; a dark car park beside it is not joined to it
    lab, n = ndi.label(ndi.binary_opening(dark, iterations=round(1.6 / cm.px)))
    if n:
        ids = np.arange(1, n + 1)
        area, on = ndi.sum(dark, lab, ids), ndi.sum(wat, lab, ids)
        big = np.concatenate([[False], (area * cm.px ** 2 > 150) & (on > 30 / cm.px ** 2)])[lab]
        dark &= ndi.binary_dilation(big, iterations=round(2.5 / cm.px))
    w = dark.astype(np.float32)
    d = wide_blur(w, 40)
    bg = wide_blur(L_ * w, 40) / np.maximum(d, 1e-3)
    near = zone & (d > 0.15)
    body = near & (L_ - bg > 38)
    it = max(1, round(0.75 / cm.px))                                # opening: 2 x 0.75 m wide or less is a dock
    st = ndi.generate_binary_structure(2, 1)
    out, keep = [], np.zeros(L_.shape, bool)
    a_px = cm.px ** 2

    def shape(m, sl):
        r_, c_ = np.nonzero(m)
        P = np.stack([(c_ + sl[1].start + 0.5) * cm.px, -(r_ + sl[0].start + 0.5) * cm.px], 1)
        mu = P.mean(0)
        ev, evec = np.linalg.eigh(np.cov((P - mu).T) + np.eye(2) * 1e-6)
        d_ = evec[:, 1]
        pr, pq = (P - mu) @ d_, (P - mu) @ np.array([-d_[1], d_[0]])
        ln, wd = pr.max() - pr.min() + cm.px, pq.max() - pq.min() + cm.px
        mid = mu + d_ * (pr.max() + pr.min()) / 2 + np.array([-d_[1], d_[0]]) * (pq.max() + pq.min()) / 2
        # bow: the end whose last quarter is narrower
        def wide(s):
            q = pq[s]
            return np.percentile(q, 95) - np.percentile(q, 5) if len(q) > 3 else 0.0
        e0, e1, md = wide(pr < pr.min() + ln / 5), wide(pr > pr.max() - ln / 5), wide(np.abs(pr - (pr.max() + pr.min()) / 2) < ln / 8)
        if e1 > e0:
            d_ = -d_
        return mid, d_, ln, wd, m.sum() * a_px / max(ln * wd, 1e-6), min(e0, e1) / max(md, 0.3)

    def good(m, sl, above):
        a = m.sum() * a_px
        if a < 6:
            return None
        mid, d_, ln, wd, fill, taper = shape(m, sl)
        if not (MIN_L <= ln <= MAX_L and 1.6 <= wd <= 8.5 and 1.9 <= ln / wd <= 6.5 and fill > 0.6):
            return None
        g = 5
        s2 = (slice(max(0, sl[0].start - g), sl[0].stop + g), slice(max(0, sl[1].start - g), sl[1].stop + g))
        mm = np.zeros(L_[s2].shape, bool)
        oy, ox = sl[0].start - s2[0].start, sl[1].start - s2[1].start
        mm[oy:oy + m.shape[0], ox:ox + m.shape[1]] = m
        ring = dilate(mm, 4) & ~dilate(mm, 1)
        rim = dark[s2][ring].mean()
        if rim < (0.42 if above < 60 else 0.25):                     # water along most of it; white hulls lie side by side
            return None
        q = rgb[s2][mm]
        con, sat = float(np.median(L_[s2][mm] - bg[s2][mm])), float(np.median(np.ptp(q, axis=-1)))
        # weathered wood and concrete: a piece of a dock is grey, not white or coloured
        if con < 84 and sat < 40:
            return None
        if taper > 0.86 and sat < 40 and (con < 112 or ln / wd > 4.2):                                # no bow: a slab
            return None
        # a pier goes on at both ends; a boat has water off one of them
        n_ = np.array([-d_[1], d_[0]])
        ends = []
        for sg in (1, -1):
            p = (mid + sg * d_ * (ln / 2 + np.array([0.9, 1.5, 2.1]))[:, None, None] + n_ * (np.linspace(-0.3, 0.3, 5) * wd)[None, :, None]).reshape(-1, 2)
            c_, r_ = np.clip((p[:, 0] / cm.px).astype(int), 0, L_.shape[1] - 1), np.clip((-p[:, 1] / cm.px).astype(int), 0, L_.shape[0] - 1)
            ends.append(float(dark[r_, c_].mean()))
        if max(ends) < 0.5:
            return None
        return mid, d_, ln, wd, s2, mm

    # boats lie against docks and each other at any one brightness cut: try several, and let each spot be the largest thing
    # that is boat-shaped at any of them
    cand = []
    for above in (38, 55, 72, 90, 108):
        core = dilate(erode(near & (L_ - bg > above), it), it)
        for m, sl in pieces(core, 6 / a_px, 260 / a_px, st):
            g = good(m, sl, above)
            if g is not None:
                cand.append((m.sum(), g))
    for _, (mid, d_, ln, wd, s2, mm) in sorted(cand, key=lambda c: -c[0]):
        if keep[s2][mm].mean() > 0.15:
            continue
        keep[s2] |= mm
        wx, wy = cm.ox + mid[0], cm.oy + mid[1]
        if not (x0 <= wx < x1 and y0 <= wy < y1):
            continue
        col = np.percentile(rgb[s2][mm], 60, axis=0)
        hd = (math.degrees(math.atan2(d_[0], d_[1])) + 360) % 360
        out.append([round(wx, 2), round(wy, 2), round(hd, 1), round(float(ln), 2), round(float(min(wd, 0.42 * ln)), 2), *[int(v) for v in np.clip(col, 0, 255)]])
    stats["boats"] = len(out)
    if not keep.any():
        return out, None, None
    # rigging, cockpits and glare round the hull go with it
    keep = dilate(keep, 4)
    keep |= dilate(keep, 3) & near & (L_ - bg > 18) & ~ndi.binary_dilation(body & ~keep, iterations=2)
    w2 = (dark & ~keep).astype(np.float32)
    d1, d2 = wide_blur(w2, 14), wide_blur(w2, 40)
    t = np.clip(d1 / 0.1, 0, 1)[..., None]
    fill = np.stack([wide_blur(rgb[..., c] * w2, 14) / np.maximum(d1, 1e-4) for c in range(3)], -1) * t \
        + np.stack([wide_blur(rgb[..., c] * w2, 40) / np.maximum(d2, 1e-4) for c in range(3)], -1) * (1 - t)
    keep &= d2 > 1e-3
    return out, keep, fill
