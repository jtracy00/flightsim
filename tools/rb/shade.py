"""The photo's own shadows taken out (WORKPLAN 13.7, Phase 15).

An aerial photo holds the shadows of the hour it was flown. The sim casts its own, so a tree or a house had two: one that
follows the sun and one that never moves. The heights are known (lidar canopy, drawn buildings) and so is the flight date,
which leaves the time of day: solved per 160 m cell from open ground beside trees and houses, because one tile can hold
two flights (pax_dev 255_255: 8:40 and 11:00 solar). Ground in such a shadow, where the photo is dark too, is painted anew as
the kind of sunlit ground it matches: brightened by the tile's measured sun : shade ratio it says which kind (grass,
asphalt, soil ...), and that kind's sunlit pixels nearby give the colour, noise with that
kind's own spectrum the fine grain. Lines the
photo shows in the shade stay. The material weights follow, and shade the photo step took for water dries."""
from __future__ import annotations

import json
import math

import numpy as np

ROOT, S9 = 655360.0, 1280.0
ON = True                    # not in dense cities (features.bake_tile): towers lean over their streets in the photo
F = 2                        # everything but the fine grain is worked out at half the photo's resolution (0.625 m)
CELL = 160.0                 # m; the sun is solved per cell
KINDS = 7                    # kinds of sunlit ground told apart in a tile
MIN_SCORE = 0.15             # correlation of cast shadows with the photo's dark ground below which nothing is touched
MIN_H = 1.8                  # m; shorter things cast shadows about as wide as the photo's blur
LUM = np.array([0.2126, 0.7152, 0.0722], np.float32)


def heights(slug: str, ox: float, oy: float, px: float, shape) -> tuple[np.ndarray, np.ndarray]:
    """Height above ground on a grid (rows north to south): lidar canopy and drawn buildings; and the buildings alone."""
    import chm as chmlib
    import region as reg
    from PIL import Image, ImageDraw
    from .spec import fspaths as _fsp
    H, W = shape
    h = np.zeros((H, W), np.float32)
    im = Image.new("F", (W, H))
    d = ImageDraw.Draw(im)
    xx, yy = ox + (np.arange(W) + 0.5) * px, oy - (np.arange(H) + 0.5) * px
    for i in range(math.floor((ox + ROOT / 2) / S9), math.floor((ox + W * px + ROOT / 2) / S9) + 1):
        for j in range(math.floor((oy - H * px + ROOT / 2) / S9), math.floor((oy + ROOT / 2) / S9) + 1):
            x0, y1 = -ROOT / 2 + i * S9, -ROOT / 2 + (j + 1) * S9
            p = _fsp.CACHE / slug / "lidar" / f"{i}_{j}_chm.tif"
            if p.exists():
                n = int(round(S9 / 0.5))
                cr, cc = np.floor((y1 - yy) / 0.5).astype(int), np.floor((xx - x0) / 0.5).astype(int)
                a, b = (cr >= 0) & (cr < n), (cc >= 0) & (cc < n)
                if a.any() and b.any():
                    c = np.nan_to_num(chmlib.read(p, (cr[a].min(), cr[a].max() + 1), (cc[b].min(), cc[b].max() + 1))).astype(np.float32)
                    h[np.ix_(a, b)] = c[np.ix_(cr[a] - cr[a].min(), cc[b] - cc[b].min())]
            p = reg.region_dir(slug) / "b" / f"{i}_{j}.json"
            if p.exists():
                for q in json.loads(p.read_text())["b"]:
                    if isinstance(q, dict):
                        o = np.array(q["o"], float).reshape(-1, 2)
                        d.polygon([((x - ox) / px, (oy - y) / px) for x, y in o], fill=float((q["e"] + q["r"]) / 2 if q["r"] > q["e"] else q["e"]))
    b = np.asarray(im)
    return np.maximum(np.where(h > 90, 0, h), b), b


def roadway(slug: str, ox: float, oy: float, px: float, shape) -> np.ndarray:
    """Mapped roads at their own width (0/1, blurred ~1 m: the map can be a little off)."""
    import region as reg
    from PIL import Image, ImageDraw
    H, W = shape
    im = Image.new("L", (W, H))
    d = ImageDraw.Draw(im)
    for i in range(math.floor((ox + ROOT / 2) / S9), math.floor((ox + W * px + ROOT / 2) / S9) + 1):
        for j in range(math.floor((oy - H * px + ROOT / 2) / S9), math.floor((oy + ROOT / 2) / S9) + 1):
            p = reg.region_dir(slug) / "r" / f"{i}_{j}.json"
            if p.exists():
                for q in json.loads(p.read_text())["r"]:
                    if q[0] <= 6:
                        d.line([((x - ox) / px, (oy - y) / px) for x, y in zip(q[2::2], q[3::2])], fill=1, width=max(1, round(q[1] / px)))
    return blur(np.asarray(im), 1.0 / px)


def cast(h: np.ndarray, px: float, az: float, el: float, reach: float = 400.0) -> np.ndarray:
    """Ground in the shadow of h: every height swept along the sun's direction."""
    t = math.tan(math.radians(el))
    dx, dy = -math.sin(math.radians(az)), -math.cos(math.radians(az))
    sh = np.zeros(h.shape, bool)
    top = float(h.max())
    k, hh = 1, h
    while k * px * t < top and k * px < reach:
        sr, sc = int(round(-dy * k)), int(round(dx * k))
        a = slice(max(sr, 0), h.shape[0] + min(sr, 0)), slice(max(sc, 0), h.shape[1] + min(sc, 0))
        b = slice(max(-sr, 0), h.shape[0] + min(-sr, 0)), slice(max(-sc, 0), h.shape[1] + min(-sc, 0))
        sh[a] |= hh[b] - k * px * t > 0.5 + h[a]
        k += 1 if k * px < 60 else 2
    return sh


def sun(lat: float, day: int, ha: float) -> tuple[float, float]:
    dec = math.radians(23.44) * math.sin(2 * math.pi * (284 + day) / 365)
    la, H = math.radians(lat), math.radians(ha)
    el = math.asin(math.sin(la) * math.sin(dec) + math.cos(la) * math.cos(dec) * math.cos(H))
    az = math.atan2(-math.sin(H) * math.cos(dec), math.cos(la) * math.sin(dec) - math.sin(la) * math.cos(dec) * math.cos(H))
    return math.degrees(az) % 360, math.degrees(el)


def grow(a: np.ndarray, d: int) -> np.ndarray:
    """Enlarged d times, bilinear, cell centres kept (scipy's zoom with grid_mode, several times faster)."""
    H, W = a.shape
    a = np.pad(a.astype(np.float32), 1, mode="edge")
    rows = np.empty((H * d, W + 2), np.float32)
    o = np.empty((H * d, W * d), np.float32)
    for k in range(d):
        u = (k + 0.5) / d - 0.5
        i, f = (0, u + 1) if u < 0 else (1, u)
        rows[k::d] = a[i:i + H] * (1 - f) + a[i + 1:i + 1 + H] * f
    for k in range(d):
        u = (k + 0.5) / d - 0.5
        i, f = (0, u + 1) if u < 0 else (1, u)
        o[:, k::d] = rows[:, i:i + W] * (1 - f) + rows[:, i + 1:i + 1 + W] * f
    return o


def blur(a: np.ndarray, s: float) -> np.ndarray:
    """Gaussian blur; wide ones on block means."""
    from scipy import ndimage as ndi
    d = 1
    while s / d >= 4 and d < 16:
        d *= 2
    if d == 1:
        return ndi.gaussian_filter(a.astype(np.float32), s, truncate=3)
    H, W = a.shape
    b = np.pad(a.astype(np.float32), ((0, -H % d), (0, -W % d)), mode="edge")
    b = b.reshape(b.shape[0] // d, d, b.shape[1] // d, d).mean((1, 3))
    return grow(ndi.gaussian_filter(b, s / d, truncate=3), d)[:H, :W]


def suns(lin: np.ndarray, h: np.ndarray, p: float, lat: float, day: int):
    """The sun of each CELL: [(azimuth, elevation, hour angle)] (up to three flights), the cells' index into it, and the
    score. Cast shadows are correlated with the photo's darkness against its surroundings, on open ground within 25 m of
    something tall; forests are left out (their gaps are dark at any hour and pulled the sun overhead)."""
    from scipy import ndimage as ndi
    y = np.log(np.maximum(lin @ LUM, 2e-3))
    tall = h > MIN_H
    g = (h < 1.2) & ~ndi.binary_dilation(tall, iterations=1) & (lin.max(-1) > 0.001)
    g &= ndi.uniform_filter((~tall).astype(np.float32), round(24 / p)) > 0.55
    g &= ndi.binary_dilation(tall, iterations=round(25 / p))
    if g.sum() < 3000:
        return None
    gf = g.astype(np.float32)
    q = np.where(g, -np.clip(y - blur(np.where(g, y, 0), 12 / p) / np.maximum(blur(gf, 12 / p), 1e-3), -1.2, 0.6), 0)
    hh, c = np.where(tall, np.minimum(h, 60), 0), round(CELL / p)
    H, W = y.shape
    nr, nc = -(-H // c), -(-W // c)
    lab = ((np.arange(H) // c)[:, None] * nc + (np.arange(W) // c)[None]).ravel()

    def cells(a):
        return ndi.gaussian_filter(np.bincount(lab, a.ravel(), nr * nc).reshape(nr, nc), 0.7, mode="constant")
    n = cells(gf)
    nn = np.maximum(n, 1)
    mq = cells(q) / nn
    vq = cells(q * q) / nn - mq ** 2
    hs = [a for a in range(-65, 66, 5) if sun(lat, day, a)[1] > 22]
    C = []
    for a in hs:
        s = ndi.gaussian_filter(cast(hh, p, *sun(lat, day, a)[:2]).astype(np.float32), 0.8) * gf
        ms = cells(s) / nn
        C.append((cells(s * q) / nn - ms * mq) / np.sqrt(np.maximum((cells(s * s) / nn - ms ** 2) * vq, 1e-9)))
    C = np.array(C)
    w = np.minimum(n, 3000) * (n > 300)
    if not w.any():
        return None

    def tot(P):
        return float((C[P].max(0) * w).sum() / w.sum())
    pick = [int((C * w).sum((1, 2)).argmax())]
    for _ in range(2):
        t0, cand = tot(pick), [k for k in range(len(hs)) if min(abs(hs[k] - hs[o]) for o in pick) >= 10]
        if not cand:
            break
        b, k = max((tot(pick + [k]), k) for k in cand)
        if b - t0 < 0.012 or ((C[k] - C[pick].max(0) > 0.05) & (w > 0)).sum() < 4:
            break
        pick.append(k)
    # a cell with little to go by follows its neighbours
    L = np.stack([ndi.gaussian_filter(C[k] * w, 1.0, mode="constant") for k in pick]).argmax(0)
    score = float((np.take_along_axis(C[pick], L[None], 0)[0] * w).sum() / w.sum())
    return [(*sun(lat, day, hs[k]), hs[k]) for k in pick], L, score


def _feat(q: np.ndarray) -> np.ndarray:
    """log colour -> what tells kinds of ground apart: hue first, brightness less (the lift isn't exact)"""
    return np.stack([(q[..., 0] - q[..., 1]) * 3, (q[..., 2] - q[..., 1]) * 3, q[..., 1] * 0.9], -1)


def fill(rgb: np.ndarray, h: np.ndarray, blk: np.ndarray, wet: np.ndarray, mats: np.ndarray, road: np.ndarray, px: float, lat: float, day: int,
         stats: dict, seed: int = 1):
    """rgb: the photo (uint8, px m), the rest at half its resolution: heights, drawn buildings (bool), mapped water (bool),
    material weights (0..1), mapped roads (0..1). Returns (share, colour 0..255, half-resolution share, material weights) or None."""
    from scipy import ndimage as ndi
    from webtiles import lin_to_srgb, srgb_to_lin
    H, W = rgb.shape[:2]
    p, z2 = px * F, lambda a: grow(a, F)
    lin = srgb_to_lin(rgb).astype(np.float32)
    half = lambda a: a.reshape(a.shape[0] // 2, 2, a.shape[1] // 2, 2, *a.shape[2:]).mean((1, 3))
    l2 = half(lin)
    sol = suns(half(l2), half(h), p * 2, lat, day)
    if sol is None:
        return None
    S, L, score = sol
    stats["shade"] = {"suns": [[round(float(v), 1) for v in q] for q in S], "score": round(score, 3)}
    if score < MIN_SCORE:
        return None
    y, lg = np.log(np.maximum(l2 @ LUM, 2e-3)), np.log(np.maximum(l2, 2e-3))
    tall = h > MIN_H
    c, sh = round(CELL / (p * 2)) * 2, np.zeros(y.shape, bool)
    for k, (az, el, _) in enumerate(S):
        r = np.kron((L == k).astype(np.uint8), np.ones((c, c), np.uint8)) > 0
        r = np.pad(r, ((0, max(0, y.shape[0] - r.shape[0])), (0, max(0, y.shape[1] - r.shape[1]))), mode="edge")[:y.shape[0], :y.shape[1]]
        if r.any():
            q = cast(np.where(tall, h, 0), p, az, el)
            if r.all():
                sh |= q
                continue
            # where two flights meet, a shadow is taken whole or not at all, by the sun most of it lies under; only shadows
            # run together over a wood are cut
            lb, nl = ndi.label(q)
            n_ = np.bincount(lb.ravel(), minlength=nl + 1)
            mine = np.bincount(lb.ravel(), r.ravel(), nl + 1) > 0.5 * n_
            big = n_ * p * p > 6000
            big[0] = mine[0] = False
            sh |= mine[lb] & ~big[lb] | big[lb] & r
    # a speck under ~4 m across (a post, a hoop, a sapling) is no crown to leave alone: it casts, but the ground runs on under it
    lt, nt = ndi.label(tall & ~blk)
    if nt:
        tall &= ~np.concatenate([[False], np.bincount(lt.ravel())[1:] * p * p < 16])[lt]
    ground = ~tall & ~blk & ~wet & (l2.max(-1) > 0.001)
    clear = ground & ~ndi.binary_dilation(tall, iterations=round(1 / p))
    core = ndi.binary_erosion(sh, iterations=2) & clear
    # the heights fall short of the photo's shade by some metres (trees grow, crowns lean): a small patch
    # beside a cast shadow that looks just like the shade in it is shade too. The whole patch has to be small and close: a
    # sunlit road can look like shaded grass, but it runs on
    s1 = 0.7 / p
    soft = np.stack([blur(np.where(ground, lg[..., b], 0), s1) for b in range(3)], -1) / np.maximum(blur(ground, s1), 1e-3)[..., None]
    onr = road > 0.5
    like = np.zeros(y.shape, bool)
    for part in (onr, ~onr):                               # a road's shade is told by shade on the road, a lawn's by the lawn's
        m = core & part
        cw = blur(m, 5 / p)
        cm_ = np.stack([blur(np.where(m, lg[..., b], 0), 5 / p) for b in range(3)], -1) / np.maximum(cw, 1e-3)[..., None]
        like |= part & clear & (cw > 0.02) & (np.abs((soft - cm_) @ LUM) < 0.15) & (((_feat(soft) - _feat(cm_))[..., :2] ** 2).sum(-1) < 0.16 ** 2)
    like = ndi.binary_opening(like & ~sh, iterations=1)
    lb, nl = ndi.label(like)
    if nl:
        ids = np.arange(1, nl + 1)
        gap = ndi.distance_transform_edt(~sh) * p
        keep_ = (ndi.sum(like, lb, ids) * p * p < 600) & (ndi.maximum(gap, lb, ids) < 14) & (ndi.minimum(gap, lb, ids) < 1.5)
        sh |= ndi.binary_dilation(np.concatenate([[False], keep_])[lb], iterations=1)
    def sides(sh):
        lit = clear & ~ndi.binary_dilation(sh, iterations=round(1.8 / p))
        return lit, lit & ndi.binary_dilation(sh, iterations=round(8 / p))
    lit, near = sides(sh)
    # a tree felled since the lidar casts a shadow the photo has not: ground inside no darker than ground beside it. Left in,
    # it pulled the ratio down (real shade then went unmatched) and dark asphalt was repainted as concrete
    s6 = 6 / p
    mean_ = lambda m: (blur(np.where(m, y, 0), s6), blur(m, s6))
    (i1, i0), (o1, o0) = mean_(core), mean_(near)
    drop = o1 / np.maximum(o0, 1e-4) - i1 / np.maximum(i0, 1e-4)
    none = (o0 > 0.02) & (i0 > 0.02) & (drop < 0.28)
    lb, nl = ndi.label(sh)
    if nl:
        # small shadows whole, by their middle value; shadows run together part by part
        n_ = np.bincount(lb.ravel(), minlength=nl + 1) * p * p
        share = np.bincount(lb.ravel(), none.ravel(), nl + 1) / np.maximum(np.bincount(lb.ravel(), minlength=nl + 1), 1)
        gone = np.where(n_ < 1500, share > 0.5, False)
        sh &= ~(gone[lb] | none & (n_ >= 1500)[lb])
        core &= sh
        lit, near = sides(sh)
        stats["shade"]["unseen"] = round(float(none[lb > 0].mean()), 3)
    # sunlit : shaded, from ground on both sides of the same shadows, 20 m cell by cell
    n = round(20 / p)
    hh, ww = y.shape[0] // n * n, y.shape[1] // n * n
    box = lambda a: a[:hh, :ww].reshape(hh // n, n, ww // n, n).sum((1, 3))
    c1, c2 = box(core.astype(np.float32)), box(near.astype(np.float32))
    ok = (c1 > 25) & (c2 > 25)
    if ok.sum() < 12:
        return None
    R = np.array([np.median((box(lg[..., b] * near) / np.maximum(c2, 1) - box(lg[..., b] * core) / np.maximum(c1, 1))[ok]) for b in range(3)], np.float32)
    R = np.clip(R, 0, math.log(6.0))
    Ry = float(R @ LUM)
    if Ry < 0.2:
        return None
    # shade nothing here explains (trees younger than the lidar) must not pass for a kind of dark sunlit ground: near
    # something tall, darker than its surroundings and, brightened, of just their hue
    wide_ = np.maximum(blur(lit, 10 / p), 1e-3)
    loc = np.stack([blur(np.where(lit, lg[..., b], 0), 10 / p) for b in range(3)], -1) / wide_[..., None]
    off = _feat(soft + R)[..., :2] - _feat(loc)[..., :2]
    lit &= ~(((soft - loc) @ LUM < -0.55 * Ry) & ((off ** 2).sum(-1) < 0.35 ** 2) & (ndi.uniform_filter(tall.astype(np.float32), round(30 / p)) > 0.02))
    # ---- kinds of sunlit ground: colours over ~1 m
    wl = blur(lit, s1)
    fl = _feat(np.stack([blur(np.where(lit, lg[..., b], 0), s1) for b in range(3)], -1) / np.maximum(wl, 1e-3)[..., None])
    good = lit & (wl > 0.6)
    if good.sum() < 5000:
        return None
    rng = np.random.default_rng(seed)
    smp = fl[good]
    smp = smp[rng.integers(0, len(smp), 20000)]
    C = smp[:1]
    while len(C) < KINDS:
        d = ((smp[:, None] - C[None]) ** 2).sum(-1).min(1) + 1e-9
        C = np.vstack([C, smp[rng.choice(len(smp), p=d / d.sum())]])
    for _ in range(12):
        a = ((smp[:, None] - C[None]) ** 2).sum(-1).argmin(1)
        C = np.array([smp[a == k].mean(0) if (a == k).any() else C[k] for k in range(KINDS)])
    kind = np.full(y.shape, -1, np.int8)
    kind[good] = np.concatenate([((q[:, None] - C[None]) ** 2).sum(-1).argmin(1) for q in np.array_split(fl[good], 16)])
    # ---- shaded ground, brightened by the ratio, says which kind it is; sunlit ground of that kind nearby, what it looks like
    wg = np.maximum(blur(ground, s1), 1e-3)
    up = np.stack([blur(np.where(ground, lg[..., b], 0), s1) for b in range(3)], -1) / wg[..., None] + R
    at_ = np.nonzero(ndi.binary_dilation(sh, iterations=round(5 / p)).ravel())[0]        # worked out near shadows only
    pick = lambda a: a.reshape(-1, *a.shape[2:])[at_]
    fu, f0 = _feat(pick(up)), _feat(pick(up) - R)
    ro = pick(road)
    odds = [float(road[kind == k].mean()) if (kind == k).sum() >= 500 else 0.0 for k in range(KINDS)]   # which kinds the roads here are
    # a scarce kind that is another one's shade (cast by something the heights lack) is no road surface
    nr = np.array([float(road[kind == k].sum()) for k in range(KINDS)])
    dR = _feat(R[None])[0]
    for k in range(KINDS):
        if any(nr[k] < 0.15 * nr[j] and ((C[k] + dR - C[j]) ** 2).sum() < 0.7 ** 2 for j in range(KINDS)):
            odds[k] = 0.0
    top = max(max(odds), 0.05)
    T_, M_ = np.zeros((len(at_), 3), np.float32), np.zeros((len(at_), 4), np.float32)
    N_, shady, sunny = np.zeros(len(at_), np.float32), np.zeros(len(at_), np.float32), np.zeros(len(at_), np.float32)
    far, wk = np.full(len(at_), 9, np.float32), {}
    for k in range(KINDS):
        m = kind == k
        if m.sum() < 500:
            continue
        v, t = np.full(len(at_), 1e-5, np.float32), np.empty((len(at_), 3), np.float32)
        t[:] = 1e-5 * lg[m].mean(0)
        for sg, wt in ((3, 1.0), (10, 0.1), (30, 0.005)):
            q = pick(blur(m, sg / p))
            v += wt * q
            v10 = q + 1e-5 if sg == 10 else 0 if sg == 3 else v10
            for b in range(3):
                t[:, b] += wt * pick(blur(np.where(m, lg[..., b], 0), sg / p))
        d1, d0 = ((fu - C[k]) ** 2).sum(-1), ((f0 - C[k]) ** 2).sum(-1)
        far = np.minimum(far, d1)
        sim = np.exp(-d1 / (2 * 0.35 ** 2)) + 1e-5
        sim *= 1 - ro + ro * (odds[k] / top + 0.02)      # on a mapped road, what roads here are made of
        w = sim * v
        shady += sim * v10
        sunny += np.exp(-d0 / (2 * 0.25 ** 2)) * v10
        wk[k] = w
        T_ += t / v[:, None] * w[:, None]
        M_ += mats[m].mean(0) * w[:, None]
        N_ += w

    def grid(a, fill_=0.0):
        g_ = np.full((y.size, *a.shape[1:]), fill_, np.float32)
        g_[at_] = a
        return g_.reshape(*y.shape, *a.shape[1:])
    if not wk:
        return None
    tgt, mat = grid(T_ / N_[:, None], -7.0), grid(M_ / N_[:, None])
    wk = {k: grid(w / N_) for k, w in wk.items()}
    # ground like none of the kinds even when brightened (a painted court, a sunlit shrub too low to count as tall) is left alone
    fit = np.maximum(np.clip((1.15 - np.sqrt(far)) / 0.4, 0, 1), ro)
    told = grid(np.clip(2.0 * shady / (shady + sunny) - 0.5, 0, 1) * fit)
    # the half-shaded rim, brightened, overshoots every kind: it takes after the shadow it edges
    inner = ndi.binary_erosion(sh, iterations=round(1 / p))
    w = inner * told
    bw = blur(w, 1.2 / p)
    e = np.where(inner, 0, np.clip(bw / 0.05, 0, 1) * (1 - told))
    nb = np.maximum(bw, 1e-4)
    for q in (tgt, mat):
        for b in range(q.shape[-1]):
            q[..., b] = q[..., b] * (1 - e) + blur(q[..., b] * w, 1.2 / p) / nb * e
    told = np.maximum(told, e)
    # ---- how far into the shade: inside the cast shadow, by the photo's own darkness (stricter at its rim)
    ty = np.log(np.maximum(np.exp(tgt) @ LUM, 1e-3))
    dark = (ty - blur(y, 0.5 / p)) / Ry
    wide = ndi.binary_dilation(sh, iterations=round(2 / p))
    rim = min(1.0, 0.45 / Ry)                              # deep shade shows a rim well before it is 0.3 dark
    a = np.where(inner, np.clip((dark - 0.15) / 0.25, 0, 1), np.where(wide, np.clip((dark - 0.3 * rim) / (0.35 * rim), 0, 1), 0))
    # wires and trees since felled cast shadows the photo hasn't: a pixel that passes, as it is, for sunlit ground of a kind
    # found here is left alone unless shaded ground explains it better
    a = a * told
    # the gaps inside a forest stay dark: they are its relief, and 3D trees stand there
    airy = ndi.uniform_filter((~tall).astype(np.float32), round(16 / p))
    a = blur(a, 0.5 / p) * np.clip((airy - 0.3) / 0.2, 0, 1) * ground
    a[a < 0.02] = 0
    stats["shade"].update(ratio=np.exp(R).round(2).tolist(), share=round(float((a > 0.3).mean()), 4))
    # the photo's own light and dark over ~1 m, within limits, on the matched colour
    low = tgt + np.clip(0.6 * (np.log(np.maximum(np.exp(up) @ LUM, 1e-3)) - ty), -0.18, 0.15)[..., None]
    # ---- fine grain of the same kind: sunlit patches of this tile give its spectrum
    A = z2(a)
    hot = A > 0
    if not hot.any():
        return None
    Y = np.log(np.maximum(lin @ LUM, 2e-3))
    hp = Y - blur(Y, 1.0 / px)
    T, P = 1024, 48
    win = np.outer(np.hanning(P + 2)[1:-1], np.hanning(P + 2)[1:-1]).astype(np.float32)
    rows, cols = np.nonzero(hot)
    # bilinear from the half grid, at the shaded pixels only
    u, v_ = np.clip((rows - 0.5) / 2, 0, H // 2 - 1.001), np.clip((cols - 0.5) / 2, 0, W // 2 - 1.001)
    r0, c0 = u.astype(np.int32), v_.astype(np.int32)
    fu_, fv = (u - r0).astype(np.float32), (v_ - c0).astype(np.float32)
    at = lambda b: (b[r0, c0] * (1 - fv) + b[r0, c0 + 1] * fv) * (1 - fu_) + (b[r0 + 1, c0] * (1 - fv) + b[r0 + 1, c0 + 1] * fv) * fu_
    # lines the photo itself shows in the shade (paint, kerbs) stay; away from the shadow's own edge
    deep = blur(ndi.binary_erosion(a > 0.6, iterations=round(1 / p)), 0.6 / p)
    own = ndi.gaussian_filter(hp, 0.6)[rows, cols]
    grain = np.clip(np.sign(own) * np.maximum(np.abs(own) - 0.10, 0) * 1.2, -0.3, 0.5) * at(deep)
    # patches with paint, kerbs or cars in them would sow lines that aren't there: only the plainest third
    busy = ndi.maximum_filter(np.abs(half(hp)), P // F)[::4, ::4]
    for k, w in wk.items():
        f = ndi.uniform_filter((kind == k).astype(np.float32), P // F)[::4, ::4]
        r, c = np.nonzero(f > (0.9 if (f > 0.9).sum() >= 8 else max(0.4, f.max() * 0.95)))
        if not len(r):
            continue
        z = busy[r, c]
        r, c = r[z <= np.quantile(z, 0.33)], c[z <= np.quantile(z, 0.33)]
        r, c = np.clip(r * 8 - P // 2, 0, H - P), np.clip(c * 8 - P // 2, 0, W - P)
        # noise with these patches' own spectrum and spread: the patches themselves carried bits of paint and kerb along
        q = rng.integers(len(r), size=64)
        pp = np.stack([hp[r[o]:r[o] + P, c[o]:c[o] + P] for o in q])
        pw = (np.abs(np.fft.fft2(pp * win)) ** 2).mean(0)
        fr = np.hypot(*np.meshgrid(np.fft.fftfreq(P) * P, np.fft.fftfreq(P) * P)).round().astype(int)
        pw = (np.bincount(fr.ravel(), pw.ravel()) / np.bincount(fr.ravel()))[fr]      # the same in every direction: no stripes
        ker = np.fft.fftshift(np.fft.ifft2(np.sqrt(pw)).real)
        big = np.zeros((T, T))
        big[:P, :P] = ker
        sheet = np.fft.irfft2(np.fft.rfft2(big) * np.fft.rfft2(rng.standard_normal((T, T))), (T, T)).astype(np.float32)
        sheet *= 1.48 * float(np.median(np.abs(pp))) / max(float(sheet.std()), 1e-6)
        grain += sheet[rows % T, cols % T] * at(w)
    out = rgb.astype(np.float32)
    out[hot] = lin_to_srgb(np.exp(np.stack([at(low[..., b]) for b in range(3)], -1) + grain[:, None]))
    return A, out, a, mat


def without(slug: str, cm, mm, keep, fillc, lat: float, day: int, stats: dict, seed: int = 1):
    """fill() for a features mosaic (level 13): the photo with this stage's vehicles taken out first."""
    from scipy import ndimage as ndi
    from . import boats
    H, W = cm.a.shape[0] // F, cm.a.shape[1] // F
    h, blk = heights(slug, cm.ox, cm.oy, cm.px * F, (H, W))
    rgb = cm.a if keep is None else np.where(keep[..., None], np.clip(fillc, 0, 255), cm.a).astype(np.uint8)
    wat = boats.water_at(slug, cm)
    wet = np.zeros((H, W), bool) if wat is None else ndi.binary_dilation(wat[::F, ::F], iterations=round(2 / (cm.px * F)))
    mats = np.stack([mm.onto(cm, [b])[::F, ::F] for b in range(4)], -1)
    # a wood in the lidar where the photo shows no tree at all: felled and built on since, it casts nothing
    n40 = max(3, round(40 / (cm.px * F)))
    wood = ndi.uniform_filter(((h > MIN_H) & (blk == 0)).astype(np.float32), n40) > 0.5
    felled = wood & (ndi.uniform_filter(mats[..., 3].astype(np.float32), n40) < 0.08)
    h = np.where(ndi.binary_dilation(felled, iterations=round(10 / (cm.px * F))) & (blk == 0), 0, h)
    return fill(rgb, h, blk > 0, wet, mats, roadway(slug, cm.ox, cm.oy, cm.px * F, (H, W)), cm.px, lat, day, stats, seed)
