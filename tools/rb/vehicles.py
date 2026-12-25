"""Vehicles on the ground (WORKPLAN 13.4), found in the 0.3 m photo. Replaces the blob search of 6.5, which put cars on
the painted lines of empty car parks and on Arizona's gravel, and missed most of those on city streets (the material mask
rarely calls a shaded or busy street asphalt).

Where: road corridors from the map (and the fitted city streets), car parks and yards the mask calls asphalt, and
driveways (near both a road and a house). Never on roofs, water, runways or under trees.
What: at several cuts of brighter / darker / more colourful than the ground around, every connected piece that is a
solid rectangle of car to bus size, standing on ground that is even and nothing like it on all sides. The largest such
piece at any cut wins a spot. What fails stays in the photo."""
from __future__ import annotations

import math

import numpy as np

from .boats import dilate, erode, pieces


def domain(cm, mm, roof, roads, blocks, place) -> tuple[np.ndarray, np.ndarray]:
    """(where vehicles may stand, which of that is mapped road) on the mosaic."""
    from PIL import Image, ImageDraw
    from scipy import ndimage as ndi
    H, W = cm.a.shape[:2]
    rgb = cm.a.astype(np.float32)
    green = 2 * rgb[..., 1] - rgb[..., 0] - rgb[..., 2] > 0.07 * rgb.sum(-1) + 3
    road, near = Image.new("L", (W, H)), Image.new("L", (W, H))
    d0, d1 = ImageDraw.Draw(road), ImageDraw.Draw(near)
    for r in roads:
        if int(r[0]) > 6:
            continue
        p = np.array(r[2:], np.float64).reshape(-1, 2)
        c = [((x - cm.ox) / cm.px, (cm.oy - y) / cm.px) for x, y in p]
        d0.line(c, fill=1, width=max(1, int((float(r[1]) + 3.0) / cm.px)), joint="curve")
        d1.line(c, fill=1, width=int((float(r[1]) + 50.0) / cm.px))
    road, near = np.asarray(road) > 0, np.asarray(near) > 0
    asph = np.where(roof, 0.0, mm.onto(cm, (0,))) > 0.45
    k = round(1.5 / cm.px)
    lot = ndi.binary_opening(asph, iterations=k)
    lab, n = ndi.label(lot)
    if n:
        a = np.bincount(lab.ravel()) * cm.px ** 2 > 350
        a[0] = False
        lot = a[lab]
    lot = ndi.binary_dilation(ndi.binary_closing(lot, iterations=2 * k), iterations=round(3.0 / cm.px))
    if place is not None:
        q = np.repeat(np.repeat(place, 8, 0), 8, 1)[:H, :W]
        lot &= q
        house = ndi.distance_transform_edt(~roof) * cm.px < 14 if roof.any() else np.zeros((H, W), bool)
        drive = near & house & q
    else:
        drive = np.zeros((H, W), bool)
    return (road | lot | drive) & ~roof & (rgb.max(-1) > 0), road & ~roof, green


def find(slug: str, cm, mm, roof: np.ndarray, roads: list, blocks: list, place, x0, y0, x1, y1, stats: dict):
    """(records of the vehicles centred in the tile, mask of all of them and their shadows, ground colour under them)."""
    from scipy import ndimage as ndi
    from scipy.signal import find_peaks
    from .features import lum, wide_blur
    ok, road, green = domain(cm, mm, roof, roads, blocks, place)
    if not ok.any():
        return [], None, None
    rgb = cm.a.astype(np.float32)
    L_ = lum(rgb)
    # the ground's own colour: a wide median of what is neither roof nor plant, on a quarter grid
    base = (~roof & ~green & (rgb.max(-1) > 0))
    s = 4
    H, W = L_.shape
    h, w = H // s, W // s
    def quarter(a, m):
        A = np.where(m, a, np.nan)[:h * s, :w * s].reshape(h, s, w, s).transpose(0, 2, 1, 3).reshape(h, w, -1)
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return np.nanmedian(A, -1)
    bg = np.zeros_like(rgb)
    for c in range(3):
        q = quarter(rgb[..., c], base & ok)
        miss = np.isnan(q)
        if miss.all():
            return [], None, None
        if miss.any():
            i_ = ndi.distance_transform_edt(miss, return_distances=False, return_indices=True)
            q = q[tuple(i_)]
        q = ndi.median_filter(q, size=9)                           # 11 m
        q = np.pad(q, ((0, 2), (0, 2)), mode="edge")
        bg[..., c] = ndi.map_coordinates(q, np.meshgrid((np.arange(H) - 1.5) / s, (np.arange(W) - 1.5) / s, indexing="ij"), order=1, mode="nearest")
    dL = L_ - lum(bg)
    ch = rgb - rgb.mean(-1, keepdims=True) - (bg - bg.mean(-1, keepdims=True))
    dC = np.abs(ch).max(-1)
    a_px, px = cm.px ** 2, cm.px
    st = ndi.generate_binary_structure(2, 1)

    def good(m, sl, kind):
        a = m.sum() * a_px
        if not 4.0 <= a <= 42:
            return None
        r_, c_ = np.nonzero(m)
        P = np.stack([(c_ + sl[1].start + 0.5) * px, -(r_ + sl[0].start + 0.5) * px], 1)
        mu = P.mean(0)
        _, evec = np.linalg.eigh(np.cov((P - mu).T) + np.eye(2) * 1e-6)
        d_ = evec[:, 1]
        n_ = np.array([-d_[1], d_[0]])
        pr, pq = (P - mu) @ d_, (P - mu) @ n_
        ln, wd = pr.max() - pr.min() + px * 0.6, pq.max() - pq.min() + px * 0.6
        car = 3.5 <= ln <= 6.6 and 1.45 <= wd <= (3.0 if kind == "a" else 2.65) and ln / wd >= 1.55
        big = 6.6 < ln <= 13.5 and 2.0 <= wd <= 3.3 and ln / wd >= 2.4 and kind == "b"
        fill = a / (ln * wd)
        if not (car or big) or fill < (0.7 if car else 0.78):
            return None
        mid = mu + d_ * (pr.max() + pr.min()) / 2 + n_ * (pq.max() + pq.min()) / 2
        ri, ci = int(-mid[1] / px), int(mid[0] / px)
        if not (0 <= ri < H and 0 <= ci < W) or not ok[ri, ci]:
            return None
        def at(u, v):                                               # samples in the vehicle's frame, metres
            q = mid + np.asarray(u)[..., None] * d_ + np.asarray(v)[..., None] * n_
            return np.clip((-q[..., 1] / px).astype(int), 0, H - 1), np.clip((q[..., 0] / px).astype(int), 0, W - 1)
        U, V = np.meshgrid(np.linspace(-0.42, 0.42, 9) * ln, np.linspace(-0.36, 0.36, 5) * wd)
        inn = at(U, V)
        col = np.median(rgb[sl][m], 0)
        t = np.linspace(-0.4, 0.4, 7)
        o = np.array([0.55, 0.9, 1.25])
        sides = [at(t[None] * ln, sg * (wd / 2 + o[:, None]) + 0 * t[None]) for sg in (1, -1)] + \
                [at(sg * (ln / 2 + o[:, None]) + 0 * t[None], t[None] * wd) for sg in (1, -1)]
        cs = np.array([np.median(rgb[s_], (0, 1)) for s_ in sides])
        gr = np.array([green[s_].mean() for s_ in sides])
        diff = np.abs(cs - col).max(1)
        lc = float(lum(col[None])[0])
        ls = lum(cs)
        need = 16 if kind != "d" else 13
        # car-sized to the decimetre and on a road or car park: one flank may be a neighbour just like it
        neat = 3.9 <= ln <= 5.7 and 1.55 <= wd <= (2.9 if kind == "a" else 2.35) and fill > 0.74 and bool(road[ri, ci] or asph_near[ri, ci])
        if (diff < need).sum() > (1 if neat and diff[2:].min() >= need else 0):                                     # the same stuff goes on past it: a strip, a line, a patch
            return None
        if gr[:2].max() > 0.5 and not (gr[:2].min() < 0.25 and road[ri, ci]):   # a walk or bed in a lawn
            return None
        if gr.max() > 0.5 and not road[ri, ci] and kind != "b":
            return None
        # ground on at least one long side and one end: even, close to the ground's own colour
        g_ = bg[ri, ci]
        near = np.abs(cs - g_).max(1) < 26
        even = np.array([np.percentile(L_[s_], 80) - np.percentile(L_[s_], 20) for s_ in sides]) < 24
        pair = [np.abs(cs[i] - cs[k]).max() < 18 for i, k in ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))]
        if (near & even).sum() < 1 or not (near.sum() >= 2 or neat or (road[ri, ci] and any(pair))):
            return None
        # on a car park's or road's paint the middle is asphalt
        icol = np.median(rgb[inn], (0, 1))
        odd = np.maximum(np.abs(dL[inn]), 1.5 * dC[inn]) > 13
        if odd.mean() < 0.72 or odd.mean(0).min() < 0.5:            # stripes: a crosswalk, marked bays
            return None
        # bars across it, light - dark - light - dark: a crosswalk
        nu = max(8, round(ln / 0.2))
        prof = L_[at(*np.meshgrid(np.linspace(-0.5, 0.5, nu) * ln, np.linspace(-0.3, 0.3, 5) * wd))].mean(0)
        if kind != "d" and len(find_peaks(np.concatenate([[lc - 40], prof, [lc - 40]]), prominence=8)[0]) >= 4:
            return None
        # bare earth and concrete: slabs, aprons and sand-coloured gaps between plants
        if col[0] >= col[1] - 1 and col[1] >= col[2] + 2 and 10 <= col[0] - col[2] <= 60 and lc < 225 and not (road[ri, ci] and lc > 150):
            return None
        if kind == "d":
            # shadows, manholes, patches, plants: a dark car is car-shaped, neutral or coloured, darker than all four sides,
            # and stands on open pavement, never against green
            if green[inn].mean() > 0.2 or gr.max() > 0.3 or not car or fill < 0.76 or np.sort(ls - lc)[1 if neat else 0] < 12 or not 1.55 <= wd <= 2.3 or not 3.9 <= ln <= 5.8:
                return None
            if not (road[ri, ci] or asph_near[ri, ci]):
                return None
        if kind == "a":
            col = np.percentile(rgb[sl][m], 62, axis=0)              # its paint, not its glass
            # its shadow is part of the shape: a car is not wider than this
            wd = min(wd, 2.1)
            if gr.max() > 0.3 or green[inn].mean() > 0.2 or not (road[ri, ci] or asph_near[ri, ci]):
                return None
        if big and (lc - ls[:2]).min() < 30:
            return None
        return mid, d_, ln, wd, col

    asph_near = ndi.binary_dilation(np.where(roof, 0, mm.onto(cm, (0,))) > 0.45, iterations=round(3 / px))
    cand = []
    reach = dilate(ok, 3)
    odd_ = np.maximum(np.abs(dL), dC * 1.5)
    B, G = 384, 52                                                  # 120 m blocks and their margin: only those with somewhere to park
    for b0 in range(0, H, B):
        for b1 in range(0, W, B):
            if not ok[b0:b0 + B, b1:b1 + B].any():
                continue
            o0, o1 = max(0, b0 - G), max(0, b1 - G)
            win = (slice(o0, min(H, b0 + B + G)), slice(o1, min(W, b1 + B + G)))
            rw, bright, dcol, od = reach[win], dL[win], dC[win], odd_[win]
            for kind, field, cuts in (("b", bright, (22, 34, 48, 66, 88)), ("c", dcol, (14, 22, 34)), ("d", -bright, (18, 28, 40)),
                                      ("a", od, (18, 24, 32, 42))):   # a: roof, glass and trim together
                for cut in cuts:
                    m = rw & (field > cut)
                    if m.sum() * a_px < 4:
                        break
                    if kind != "d":
                        m = erode(dilate(m))
                    n = 2 if kind == "a" else 1                     # 2: painted lines go
                    m = dilate(erode(m, n), n)
                    for m1, sl in pieces(m, 4.0 / a_px, 46 / a_px, st, 9.5 / a_px, 3.5 / px):
                        sl = (slice(sl[0].start + o0, sl[0].stop + o0), slice(sl[1].start + o1, sl[1].stop + o1))
                        if not (b0 <= (sl[0].start + sl[0].stop) // 2 < b0 + B and b1 <= (sl[1].start + sl[1].stop) // 2 < b1 + B):
                            continue
                        g = good(m1, sl, kind)
                        if g is not None:
                            cand.append(({"b": 1.0, "c": 1.0, "d": 0.6, "a": 0.9}[kind] * m1.sum(), m1, sl, g, kind))
    keep = np.zeros((H, W), bool)
    out = []
    for _, m, sl, (mid, d_, ln, wd, col), kind in sorted(cand, key=lambda c: -c[0]):
        if keep[sl][m].mean() > 0.1:
            continue
        keep[sl] |= m
        wx, wy = cm.ox + mid[0], cm.oy + mid[1]
        if not (x0 <= wx < x1 and y0 <= wy < y1):
            continue
        hd = (math.degrees(math.atan2(d_[0], d_[1])) + 360) % 180
        out.append([round(wx, 2), round(wy, 2), round(hd, 1), round(float(max(ln, 3.8)), 2), round(float(np.clip(wd, 1.65, 2.6)), 2),
                    *[int(v) for v in np.clip(col, 0, 255)]])
    stats["cars"] = stats.get("cars", 0) + len(out)
    if not keep.any():
        return out, None, None
    return out, *cover(rgb, L_, keep, bg, dL, dC, base & ok, green, asph_near & ~roof, px)


def cover(rgb, L_, cars, bg, dL, dC, base, green, paved, px):
    """(mask, colour): the ground where vehicles stood. Glass, trim, doors and shadow go with each one, and so do the
    leavings between them on pavement: cars the search was not sure of, which otherwise stay as white and dark smears.
    What takes their place is the open ground nearest by, with the grain that ground has."""
    from scipy import ndimage as ndi
    from .features import lum, wide_blur
    m1 = lambda m: max(1, round(m / px))
    near = ndi.distance_transform_edt(~cars) * px
    # pavement as it is between the cars: the median about a car park is part car, so again without them
    solid = near < 1.0
    odd = (np.maximum(np.abs(dL), 1.4 * dC) > 15) & ~green
    clean = base & ~solid & ~ndi.binary_dilation(ndi.binary_opening(odd, iterations=1), iterations=m1(0.6))
    def around(sig, w):
        d = wide_blur(w, sig / px)
        return np.stack([wide_blur(rgb[..., c] * w, sig / px) for c in range(3)], -1) / np.maximum(d, 1e-4)[..., None], d
    w = clean.astype(np.float32)
    g2, d2 = around(2.5, w)
    g10, d10 = around(12.0, w)
    t10 = np.clip(d10 / 0.08, 0, 1)[..., None]
    ground = g10 * t10 + bg * (1 - t10)
    t2 = np.clip((d2 - 0.05) / 0.25, 0, 1)[..., None]
    ground = g2 * t2 + ground * (1 - t2)
    off = L_ - lum(ground)
    # its shadow and rim: dark or light pixels that touch it
    big = np.zeros(cars.shape, bool)
    lab, n = ndi.label(ndi.binary_opening((np.abs(off) > 20) & ~solid, iterations=m1(0.9)))
    if n:
        a = np.bincount(lab.ravel()) * px * px
        a[0] = 0
        big = ndi.binary_dilation((a > 45)[lab], iterations=m1(0.9))     # a wall, a roof, a bed: not the car's
    rim = ((near < 2.8) & (off < -12) | (near < 1.3) & (np.abs(off) > 10)) & ~big
    # leavings on the pavement around: lumps, not lines (paint is under half a metre wide and is drawn anew from its records)
    lump = ndi.binary_opening((np.abs(off) > 14) & ~green, iterations=m1(0.45))
    lab, n = ndi.label(lump)
    if n:
        a = np.bincount(lab.ravel()) * px * px
        a[0] = 1e9
        # more than that is another pavement, a roof or its shade; so is what stands on other ground
        on = np.bincount(lab.ravel(), (paved & (near < 14)).ravel()) * px * px
        lump = ((a < 45) & (on > 0.8 * a))[lab]
    keep = solid & ~(green & (near > 0.3)) | (rim | lump) & ~green
    keep = ndi.binary_closing(ndi.binary_dilation(keep, iterations=1), iterations=m1(0.5)) & ~big | solid & ~(green & (near > 0.3))
    # the grain of clean ground, scattered: fine noise as strong as what is there
    hp = L_ - ndi.gaussian_filter(L_, 0.8 / px)
    sd = np.sqrt(wide_blur(np.minimum(hp * hp, 16) * w, 6 / px) / np.maximum(wide_blur(w, 6 / px), 1e-3))
    rng = np.random.default_rng(int(cars.sum()) % 65536)
    z = ndi.gaussian_filter(rng.standard_normal(L_.shape).astype(np.float32), 0.7)
    fill = ground + (z / max(float(z.std()), 1e-6) * np.clip(0.7 * sd, 0.6, 2.2))[..., None]
    # over half a metre into the photo
    a = np.clip(1 - ndi.distance_transform_edt(~keep) * px / 0.6, 0, 1).astype(np.float32)
    a = np.where(green & ~keep, 0, a)
    return a > 0, fill * a[..., None] + rgb * (1 - a[..., None])
