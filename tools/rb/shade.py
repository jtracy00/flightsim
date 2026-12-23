"""The photo's own shadows taken out (WORKPLAN 13.7).

An aerial photo holds the shadows of the hour it was flown. The sim casts its own, so a tree or a house had two: one that
follows the sun and one that never moves. The heights are known (lidar canopy, drawn buildings) and so is the flight date,
which leaves one unknown per tile, the time of day: solved by casting the shadows for each hour and keeping the hour whose
shadows fall on the photo's dark ground. Open ground in a cast shadow is lit by the sky alone; it is brightened by the
measured ratio of sunlit to shaded ground, one number per band and tile, so grass stays grass and asphalt asphalt."""
from __future__ import annotations

import json
import math

import numpy as np

ROOT, S9 = 655360.0, 1280.0
ON = False                   # experimental: close up the lifted shadows are still blotchy (13.7); set True to try
F = 2                        # shadows are cast on the mosaic at half resolution (0.625 m)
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


def solve(lum: np.ndarray, h: np.ndarray, use: np.ndarray, px: float, lat: float, day: int) -> dict | None:
    """The hour whose shadows fall on dark ground: the largest gap between the mean log brightness in and out of them."""
    q = lambda a, f=2: a[::f, ::f]
    L, hh, u, p2 = q(lum), q(h), q(use), px * 2
    best = []

    def score(ha):
        az, el = sun(lat, day, ha)
        if el < 25:
            return -1.0
        s = cast(np.minimum(hh, 40), p2, az, el) & u
        n = int(s.sum())
        if n < 1500:
            return -1.0
        o = u & ~s
        return float((L[o].mean() - L[s].mean()) / L[u].std())
    for ha in range(-60, 61, 10):
        best.append((score(ha), ha))
    s0, a0 = max(best)
    if s0 <= 0:
        return None
    fine = [(score(a), a) for a in (a0 - 6, a0 - 3, a0, a0 + 3, a0 + 6)]
    s1, a1 = max(fine)
    az, el = sun(lat, day, a1)
    return {"gap": round(s1, 3), "ha": a1, "az": round(az, 1), "el": round(el, 1), "other": round(float(np.median([b for b, _ in best])), 3)}


def lift(lin: np.ndarray, h: np.ndarray, blk: np.ndarray, open_: np.ndarray, px: float, lat: float, day: int, stats: dict):
    """lin: linear photo; h / blk heights; open_: ground the lift may touch (no water). Returns the lifted photo's
    ratio (rows, cols, 3) at the grid's resolution, or None where the tile's shadows can't be told."""
    from scipy import ndimage as ndi
    y = np.log(np.maximum(lin @ LUM, 1e-3))
    ground = (h < 0.7) & ~ndi.binary_dilation(h > MIN_H, iterations=max(1, round(1.0 / px))) & open_
    if ground.sum() < 20000:
        return None
    s = solve(y, np.where(h > MIN_H, h, 0), ground, px, lat, day)
    if s is None or s["gap"] < 0.45:
        stats["shade"] = {"skipped": s}
        return None
    sh = cast(np.where(h > MIN_H, h, 0), px, s["az"], s["el"])
    core = ndi.binary_erosion(sh, iterations=2) & ground
    near = ndi.binary_dilation(sh, iterations=round(8 / px)) & ~ndi.binary_dilation(sh, iterations=round(2.5 / px)) & ground
    # sunlit : shaded, from ground on both sides of the same shadows, cell by cell
    n = round(20 / px)
    H, W = (y.shape[0] // n) * n, (y.shape[1] // n) * n
    box = lambda a: a[:H, :W].reshape(H // n, n, W // n, n).sum((1, 3))
    c1, c2 = box(core.astype(np.float32)), box(near.astype(np.float32))
    ok = (c1 > 25) & (c2 > 25)
    if ok.sum() < 12:
        return None
    R = []
    for b in range(3):
        lb = np.log(np.maximum(lin[..., b], 1e-3))
        R.append(np.median((box(lb * near) / np.maximum(c2, 1) - box(lb * core) / np.maximum(c1, 1))[ok]))
    R = np.clip(np.array(R, np.float32), 0.0, math.log(7.0))
    if R @ LUM < 0.25:
        return None
    # how far into the shade each pixel is: the cast shadow says where, the photo's darkness how much (its edges are
    # where the photo has them, not where the heights put them to a metre)
    sig = 6 / px
    lit = ground & ~ndi.binary_dilation(sh, iterations=round(1.5 / px))
    wl = ndi.gaussian_filter(lit.astype(np.float32), sig)
    ref = ndi.gaussian_filter(np.where(lit, y, 0).astype(np.float32), sig) / np.maximum(wl, 1e-4)
    mean = float(y[lit].mean())
    k = np.clip(wl / 0.05, 0, 1)
    ref = ref * k + mean * (1 - k)
    Ry = float(R @ LUM)
    # judged over ~1 m: pixel by pixel the photo's noise in the dark comes up as speckle
    dark = np.clip((ref - ndi.gaussian_filter(y, 0.7 / px)) / Ry, 0, 1.0)
    may = ndi.gaussian_filter(ndi.binary_dilation(sh, iterations=max(1, round(1.2 / px))).astype(np.float32), 0.8 / px)
    # clearings, streets and yards; the gaps inside a forest stay dark (they are its relief, and 3D trees stand there)
    airy = ndi.uniform_filter((h < MIN_H).astype(np.float32), round(16 / px))
    may = may * np.clip((airy - 0.35) / 0.2, 0, 1)
    a = np.clip(dark * 1.25 - 0.12, 0, 1) * may * ((h < MIN_H) & open_ & (blk <= 0))
    stats["shade"] = {**s, "ratio": np.exp(R).round(2).tolist(), "share": round(float((a > 0.3).mean()), 3)}
    # colour from the sunlit ground beside the shadow (nearest first), light and dark from the photo: brightened as they
    # are, near-black pixels came out as yellow and blue specks
    tgt, got = np.zeros_like(lin), np.zeros(y.shape, np.float32)
    for sg in (1.5, 4.0, 12.0):
        wg = ndi.gaussian_filter(lit.astype(np.float32), sg / px)
        t = np.stack([ndi.gaussian_filter(np.where(lit, lin[..., b], 0), sg / px) for b in range(3)], -1) / np.maximum(wg, 1e-4)[..., None]
        k = np.clip(wg / 0.08, 0, 1) * (1 - got)
        tgt += t * k[..., None]
        got += k
    a = a * np.clip(got, 0, 1)
    tgt /= np.maximum(got, 1e-3)[..., None]
    ys = ndi.gaussian_filter(y, 0.5 / px)
    rel = np.exp(np.clip(ys + Ry - np.log(np.maximum(tgt @ LUM, 1e-3)), math.log(0.72), math.log(1.12)))
    full = np.clip(a * 1.6, 0, 1)[..., None]
    out = lin * (1 - full) + tgt * rel[..., None] * full
    return np.clip(out / np.maximum(lin, 1e-3), 0.6, 60).astype(np.float32)


def ratio_on(slug: str, cm, lat: float, day: int, stats: dict):
    """lift() for a features mosaic (level 13), at half its resolution; back on its grid, or None."""
    from scipy import ndimage as ndi
    from webtiles import srgb_to_lin
    H, W = cm.a.shape[0] // F * F, cm.a.shape[1] // F * F
    lin = np.stack([srgb_to_lin(cm.a[:H, :W, b]).astype(np.float32).reshape(H // F, F, W // F, F).mean((1, 3)) for b in range(3)], -1)
    h, blk = heights(slug, cm.ox, cm.oy, cm.px * F, (H // F, W // F))
    r = lift(lin, h, blk, lin.max(-1) > 0.001, cm.px * F, lat, day, stats)
    if r is None:
        return None
    r = np.stack([ndi.zoom(r[..., b], F, order=1, grid_mode=True, mode="nearest") for b in range(3)], -1)
    return r if r.shape == cm.a.shape else None
