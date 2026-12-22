"""Cultural features up close (WORKPLAN 6.1, 6.5): road paint and parking stalls found in the 0.3 m photo, parked
cars found in the photo (and taken out of its finest levels), structured by the TIGER roads and the asphalt mask.

    regions/<r>/f/<i>_<j>.json   one level-9 tile (1280 m):
      "paint":  [[style, width_m, u0, x0, y0, x1, y1, ...], ...]   painted lines, world metres. style: bit 0 yellow,
                bits 1-2 pattern (0 solid, 1 dashed 3 m on / 9 m off, 2 dotted), bit 3 double. u0: distance along
                the line at its first point, phased so drawn dashes fall on the photo's dashes.
      "cars":   [[x, y, heading_deg, length_m, width_m, r, g, b], ...]   parked cars (colour 0..255 sRGB)
      "stats":  per tile counts and the fit residuals
    manifest layer "features"

Paint: each road (classes primary..private) is resampled every metre; cross-profiles of the photo's luminance
(0.15 m steps, out to the road's half width + 8 m, so TIGER's offset doesn't matter) are taken per 15 m block.
A painted line is a narrow bright peak (white top-hat over 1.2 m) on pavement; its colour (yellow / white) comes
from the peak's chroma, solid vs dashed from how many of the block's profiles show it. Peaks are linked block to
block into lines, short gaps (cars, shade) bridged, and the offsets smoothed: the drawn line sits on the photo's
line by construction, and the residual (drawn vs detected) is reported.

Stalls: on asphalt away from the road corridors, bright thin straight components (top-hat over 0.9 m) 2.5-6.5 m
long and under 0.5 m wide are stall lines; rows of them get the stalls hidden under cars filled in at the row's
own spacing.
"""
from __future__ import annotations

import json
import os
import math
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

from .spec import ROOT, Region

L9 = 9
S9_M = 655360.0 / 2 ** 9   # level-9 (lidar) tile size, m
ONLY = os.environ.get("FEATURES_ONLY", "")   # "shrubs": skip paint, stalls and cars (look-dev on a dry site)
LC = 13                 # colour level of the photo used (0.3125 m)
LM = 11                 # material mask level (1.25 m)
MARGIN_M = 40.0
ROAD_CLASSES = (0, 1, 2, 3, 4, 5)
STEP = 0.15             # cross-profile sampling, m
BLOCK = 15              # stations (1 m apart) per block
HOP = 5                 # block hop, stations
STALL_KER = 11          # oriented filter half length, px (3.4 m)
STALL_RESP = 2.0        # mean top-hat along the filter
STALL_MIN = 2.0         # shortest visible stall line piece, m
STALL_THR = 9.0         # top-hat (0-255 luminance) of stall paint at 0.3 m: faint, ~1 px wide


_BOOK: dict = {}


def _book(slug: str) -> dict:
    from .spec import fspaths as _fsp
    if slug not in _BOOK:
        bp = _fsp.CACHE / slug / "c_orig" / "edited.json"
        _BOOK[slug] = json.loads(bp.read_text()) if bp.exists() else {}
    return _BOOK[slug]


def _orig_of(slug: str, L: int, p: Path):
    """The kept original of a colour tile this stage edited, if the tile still holds that edit."""
    import hashlib
    from .spec import fspaths as _fsp
    key = f"{L}/{p.stem}"
    b = _book(slug)
    if key not in b:
        return None
    o = _fsp.CACHE / slug / "c_orig" / str(L) / p.name
    if not o.exists() or hashlib.sha256(p.read_bytes()).hexdigest()[:16] != b[key]:
        return None                                   # rebaked since: the tile itself is the photo
    return o


# ---------------------------------------------------------------- tile mosaics
class Mosaic:
    """One layer's tiles of level L over a world rectangle, as an array (rows north to south) with its transform."""

    def __init__(self, slug: str, layer: str, L: int, x0: float, y0: float, x1: float, y1: float, mode: str = "RGB"):
        import region as reg
        m = reg.load(slug)
        wdir = reg.region_dir(slug)
        root = m["root"]
        S = root / 2 ** L
        self.px = S / 256
        idx = m["layers"]["colour" if layer == "c" else "mask"]["tiles"].get(str(L), {})
        i0, i1 = math.floor((x0 + root / 2) / S), math.floor((x1 + root / 2) / S)
        j0, j1 = math.floor((y0 + root / 2) / S), math.floor((y1 + root / 2) / S)
        nb = len(mode)
        self.a = np.zeros(((j1 - j0 + 1) * 256, (i1 - i0 + 1) * 256, nb), np.uint8)
        self.have = np.zeros(((j1 - j0 + 1), (i1 - i0 + 1)), bool)
        self.keys = {}
        for j in range(j0, j1 + 1):
            for i in range(i0, i1 + 1):
                k = f"{i}_{j}"
                if k not in idx:
                    continue
                p = reg.colour_tile(wdir, L, k) if layer == "c" else wdir / "m" / str(L) / f"{k}.webp"
                src = p
                if layer == "c":
                    o = _orig_of(slug, L, p)
                    if o is not None:
                        src = o                           # this stage edited the tile: read the photo as baked
                t = np.asarray(Image.open(src).convert(mode))[1:-1, 1:-1]
                if t.ndim == 2:
                    t = t[..., None]
                r0, c0 = (j1 - j) * 256, (i - i0) * 256
                self.a[r0:r0 + 256, c0:c0 + 256] = t
                self.have[j1 - j, i - i0] = True
                self.keys[k] = (r0, c0, p)
        self.ox = -root / 2 + i0 * S              # world x of column 0's west edge
        self.oy = -root / 2 + (j1 + 1) * S        # world y of row 0's north edge

    def rc(self, x, y):
        """fractional (row, col) of pixel centres for world points"""
        return (self.oy - np.asarray(y)) / self.px - 0.5, (np.asarray(x) - self.ox) / self.px - 0.5

    def sample(self, x, y, band: int | None = None, order: int = 1) -> np.ndarray:
        from scipy import ndimage as ndi
        r, c = self.rc(x, y)
        bands = range(self.a.shape[2]) if band is None else [band]
        out = [ndi.map_coordinates(self.a[..., b].astype(np.float32), [r.ravel(), c.ravel()], order=order, mode="nearest").reshape(np.shape(r))
               for b in bands]
        return np.stack(out, -1) if band is None else out[0]

    def onto(self, o: "Mosaic", bands) -> np.ndarray:
        """These bands (0..1, their sum) on another mosaic's pixel grid, bilinear; both grids are axis-aligned, so rows
        and columns interpolate apart (coordinate grids of the whole mosaic took 1.5 GB)."""
        H, W = o.a.shape[:2]
        r, _ = self.rc(np.zeros(H), o.oy - (np.arange(H) + 0.5) * o.px)
        _, c = self.rc(o.ox + (np.arange(W) + 0.5) * o.px, np.zeros(W))
        a = sum(self.a[..., b].astype(np.float32) for b in bands) / 255.0
        r, c = np.clip(r, 0, a.shape[0] - 1), np.clip(c, 0, a.shape[1] - 1)
        i, j = np.minimum(r.astype(int), a.shape[0] - 2), np.minimum(c.astype(int), a.shape[1] - 2)
        f, g = (r - i).astype(np.float32)[:, None], (c - j).astype(np.float32)
        a = a[:, j] * (1 - g) + a[:, j + 1] * g
        return a[i] * (1 - f) + a[i + 1] * f


def roofs_on(slug: str, o: Mosaic, grow_m: float = 1.0) -> np.ndarray:
    """Drawn building footprints on a mosaic's pixels: pale roofs read as pavement, and what stands on them as cars
    (Newport mall lost its rooftop plant to a grey smear). Nothing here belongs up there."""
    from PIL import ImageDraw
    from scipy import ndimage as ndi
    import region as reg
    H, W = o.a.shape[:2]
    im = Image.new("1", (W, H))
    d = ImageDraw.Draw(im)
    S, root = S9_M, ROOT
    x1, y0 = o.ox + W * o.px, o.oy - H * o.px
    for i in range(math.floor((o.ox + root / 2) / S), math.floor((x1 + root / 2) / S) + 1):
        for j in range(math.floor((y0 + root / 2) / S), math.floor((o.oy + root / 2) / S) + 1):
            p = reg.region_dir(slug) / "b" / f"{i}_{j}.json"
            if p.exists():
                for b in json.loads(p.read_text())["b"]:
                    if isinstance(b, dict):
                        q = np.array(b["o"], float).reshape(-1, 2)
                        d.polygon([((x - o.ox) / o.px, (o.oy - y) / o.px) for x, y in q], fill=1)
    m = np.asarray(im)
    return ndi.binary_dilation(m, iterations=max(1, round(grow_m / o.px))) if m.any() else m


def wide_blur(a: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian blur of a wide sigma (12+ px), on 4 x 4 block means: the same to a fraction of a level, ~20x faster
    (these blurs were 58 % of the features stage, WORKPLAN 12.4)."""
    from scipy import ndimage as ndi
    H, W = a.shape
    h, w = (H + 3) // 4, (W + 3) // 4
    b = np.pad(a, ((0, h * 4 - H), (0, w * 4 - W)), mode="edge").reshape(h, 4, w, 4).mean((1, 3), dtype=np.float32)
    b = ndi.gaussian_filter(b, sigma / 4)
    # back up, bilinear (block centres sit at 4 k + 1.5)
    def ax(n, m):
        u = np.clip((np.arange(n) - 1.5) / 4, 0, m - 1)
        i = np.minimum(u.astype(int), max(m - 2, 0))
        return i, np.minimum(i + 1, m - 1), (u - i).astype(np.float32)
    i0, i1, f = ax(H, h)
    j0, j1, g = ax(W, w)
    c = b[:, j0] * (1 - g) + b[:, j1] * g
    return c[i0] * (1 - f)[:, None] + c[i1] * f[:, None]


def lum(rgb: np.ndarray) -> np.ndarray:
    return rgb[..., 0] * 0.3 + rgb[..., 1] * 0.59 + rgb[..., 2] * 0.11


# ---------------------------------------------------------------- road paint
def resample(pts: np.ndarray, step: float = 1.0):
    seg = np.diff(pts, axis=0)
    sl = np.hypot(seg[:, 0], seg[:, 1])
    s = np.concatenate([[0], np.cumsum(sl)])
    if s[-1] < step * 3:
        return None
    t = np.arange(0, s[-1], step)
    x = np.interp(t, s, pts[:, 0])
    y = np.interp(t, s, pts[:, 1])
    dx, dy = np.gradient(x), np.gradient(y)
    from scipy import ndimage as ndi
    dx, dy = ndi.uniform_filter1d(dx, 9, mode="nearest"), ndi.uniform_filter1d(dy, 9, mode="nearest")
    n = np.maximum(np.hypot(dx, dy), 1e-6)
    return x, y, dx / n, dy / n, t


def tophat1d(p: np.ndarray, width_px: int) -> np.ndarray:
    from scipy import ndimage as ndi
    return p - ndi.grey_opening(p, size=(1, width_px) if p.ndim == 2 else width_px)


def road_paint(cm: Mosaic, mm: Mosaic, pts: np.ndarray, width: float, cls: int, stats: dict) -> list:
    rs = resample(pts)
    if rs is None:
        return []
    x, y, tx, ty, t = rs
    nx, ny = -ty, tx                                       # left normal
    R = width / 2 + 12.0
    offs = np.arange(-R, R + 1e-6, STEP)
    X = x[:, None] + nx[:, None] * offs[None, :]
    Y = y[:, None] + ny[:, None] * offs[None, :]
    rgb = cm.sample(X, Y)
    Lm = lum(rgb)
    asph = mm.sample(X, Y, band=0) / 255.0
    th = tophat1d(Lm, int(round(1.2 / STEP)) | 1)
    peaks = []                                             # per block: list of (offset, strength, yellow, solid frac)
    centres = list(range(BLOCK // 2, len(t) - BLOCK // 2, HOP))
    for bc in centres:
        sl = slice(bc - BLOCK // 2, bc + BLOCK // 2 + 1)
        q = np.percentile(th[sl], 80, axis=0)
        a = asph[sl].mean(0)
        # pavement on at least one side within 1 m (edge lines sit at the asphalt's edge)
        from scipy import ndimage as ndi
        a1 = ndi.maximum_filter1d(a, int(round(1.0 / STEP)) * 2 + 1)
        base = np.percentile(Lm[sl], 50, axis=0)
        found = []
        thr = 9.0
        for k in range(2, len(offs) - 2):
            if q[k] < thr or q[k] < q[k - 1] or q[k] < q[k + 1] or a1[k] < 0.35:
                continue
            # narrow: falls to half within 0.45 m on both sides
            h = q[k] / 2
            w = int(round(0.45 / STEP))
            if q[max(0, k - w)] > h or q[min(len(q) - 1, k + w)] > h:
                continue
            # not a car or kerb: the profile 1 m either side is pavement-dark
            if base[k] > 175:
                continue
            col = rgb[sl, k].mean(0)
            yellow = ((col[0] + col[1]) / 2 - col[2]) > 18 and col[0] > col[2] + 12
            frac = float((th[sl, k] > thr * 0.6).mean())
            # sub-step offset from a parabola through the peak
            den = q[k - 1] - 2 * q[k] + q[k + 1]
            dk = 0.5 * (q[k - 1] - q[k + 1]) / den if abs(den) > 1e-6 else 0.0
            found.append((offs[k] + dk * STEP, float(q[k]), bool(yellow), frac))
        peaks.append(found)
    # link block to block
    tracks: list[dict] = []
    for b, found in enumerate(peaks):
        used = set()
        for tr in tracks:
            if tr["last"] < b - 4:
                continue
            best, bd = None, 0.6
            for fi, f in enumerate(found):
                if fi in used or f[2] != tr["yellow"]:
                    continue
                d = abs(f[0] - tr["off"][-1])
                if d < bd:
                    best, bd = fi, d
            if best is not None:
                used.add(best)
                f = found[best]
                tr["b"].append(b); tr["off"].append(f[0]); tr["frac"].append(f[3]); tr["last"] = b
        for fi, f in enumerate(found):
            if fi not in used:
                tracks.append({"b": [b], "off": [f[0]], "frac": [f[3]], "yellow": f[2], "last": b})
    out = []
    good = [tr for tr in tracks if len(tr["b"]) >= 3]
    for tr in good:
        tr["med"] = float(np.median(tr["off"]))
        f_ = float(np.median(tr["frac"]))
        tr["solid"] = f_ > 0.72 or f_ <= 0.12
        tr["span"] = (min(tr["b"]), max(tr["b"]))
    def overlap(p, q):
        return min(p["span"][1], q["span"][1]) - max(p["span"][0], q["span"][0]) >= 2
    for tr in good:
        if not tr["solid"]:
            continue
        others = [q for q in good if q is not tr and overlap(tr, q)]
        for q in others:
            dd = q["med"] - tr["med"]
            if q["solid"] and 0.25 <= abs(dd) <= 4.0 and not any(
                    min(tr["med"], q["med"]) < z["med"] < max(tr["med"], q["med"]) for z in others if z is not q):
                tr["pair"] = True
        tr["others"] = others
    for tr in tracks:
        if len(tr["b"]) < 3:
            continue
        bs = np.array(tr["b"])
        of = np.array(tr["off"])
        # median 3 then mean 3, over the blocks the track saw; blocks in its gaps interpolated
        from scipy import ndimage as ndi
        of_s = ndi.uniform_filter1d(ndi.median_filter(of, 3, mode="nearest"), 3, mode="nearest")
        resid = np.abs(of_s - of)
        stats.setdefault("resid", []).extend(resid.tolist())
        full_b = np.arange(bs[0], bs[-1] + 1)
        off_full = np.interp(full_b, bs, of_s)
        frac = float(np.median(tr["frac"]))
        pat = 0 if frac > 0.72 else (1 if frac > 0.12 else 0)
        # Colour by position (the photo can't tell: 0.1 m yellow paint at 0.3 m reads neutral grey). MUTCD: yellow
        # separates opposing traffic: a single carriageway's centre line, and a divided road's median-side edges.
        mb = int(np.median(bs))
        a_prof = asph[centres[mb] - BLOCK // 2:centres[mb] + BLOCK // 2 + 1].mean(0)
        k0 = int(round((np.median(of) + R) / STEP))
        def paved(lo, hi):
            ks = slice(max(0, k0 + int(lo / STEP)), max(0, min(len(offs), k0 + int(hi / STEP))))
            v = a_prof[ks]
            return v.size > 0 and float(v.mean()) > 0.4
        left_p, right_p = paved(0.4, 2.0), paved(-2.0, -0.4)
        yellow = tr["yellow"]
        if left_p != right_p and cls > 1:
            continue                                       # an edge on a local or service road is the curb and gutter
        if left_p and right_p:
            # interior line: the centre of a pavement band under 13 m wide is the centre line
            run = a_prof > 0.4
            lo = k0
            while lo > 0 and run[lo - 1]:
                lo -= 1
            hi = k0
            while hi < len(run) - 1 and run[hi + 1]:
                hi += 1
            bw = (hi - lo) * STEP
            if bw < 13.0 and abs((lo + hi) / 2 - k0) * STEP < 1.2 and cls <= 4:
                yellow = True
        elif left_p != right_p and cls <= 1:
            # edge line: yellow where more of this road's paint lies beyond its unpaved side (a grass median),
            # white where the road ends there (a lot past the verge is not the other carriageway)
            u = -1.0 if left_p else 1.0                    # the unpaved side's direction (offsets grow to the left)
            def carriage(q):                             # a long line running beside this one, not a lot mark
                ov = min(tr["span"][1], q["span"][1]) - max(tr["span"][0], q["span"][0])
                return ov >= 0.6 * min(tr["span"][1] - tr["span"][0], q["span"][1] - q["span"][0]) and q["span"][1] - q["span"][0] >= 6
            if any(3.0 < (q["med"] - tr["med"]) * u < 30.0 and carriage(q) for q in tr.get("others", [])):
                yellow = True
        if tr.get("pair"):
            yellow = True                                  # a painted median: two solid lines, nothing between
        style = (1 if yellow else 0) | (pat << 1)
        if yellow and pat == 0 and left_p and right_p and not tr.get("pair"):
            style |= 8                                    # solid centre line: double yellow (no passing)
        st = np.array([centres[b] for b in full_b])
        px = x[st] + nx[st] * off_full
        py = y[st] + ny[st] * off_full
        # dash phase: the photo's along-track signal at the line, correlated with the 12 m pattern
        u0 = 0.0
        if pat == 1:
            s0, s1 = st[0] - BLOCK // 2, st[-1] + BLOCK // 2
            prof = []
            for si in range(max(0, s0), min(len(t), s1 + 1)):
                o = np.interp(si, st, off_full)
                k = int(round((o + R) / STEP))
                if 0 <= k < len(offs):
                    prof.append((t[si] - t[st[0]], th[si, k]))
            if prof:
                uu, vv = np.array(prof).T
                best, bv = 0.0, -1e9
                for ph in np.arange(0, 12, 0.5):
                    on = ((uu + ph) % 12.0) < 3.0
                    v = vv[on].mean() - vv[~on].mean() if on.any() and (~on).any() else -1e9
                    if v > bv:
                        best, bv = ph, v
                u0 = best
        w = 0.15 if not tr["yellow"] else 0.12
        coords = np.round(np.stack([px, py], 1), 2).ravel().tolist()
        out.append([style, w, round(u0, 2), *coords])
        stats["lines"] = stats.get("lines", 0) + 1
        stats["length_m"] = stats.get("length_m", 0.0) + float(np.hypot(np.diff(px), np.diff(py)).sum())
    return out


# ---------------------------------------------------------------- parking stalls
def developed(slug: str, xy: np.ndarray, grow: int = 0):
    """Which points (n, 2) lie on the land-cover map's developed cells (30 m), or within `grow` cells of one.
    None where the region has no land-cover map."""
    import csv
    from .spec import fspaths as _fsp
    f = _fsp.CACHE / slug / "landfire"
    if not (f / "evt.tif").exists():
        return None
    import rasterio
    with open(f / "LF2024_EVT.csv", encoding="utf-8-sig") as h:
        dev = [int(q["VALUE"]) for q in csv.DictReader(h) if q["EVT_PHYS"].startswith("Developed")]
    with rasterio.open(f / "evt.tif") as src:
        e, px, half = src.read(1), src.res[0], (src.bounds.right - src.bounds.left) / 2
    e = np.isin(e, dev)
    if grow:
        from scipy import ndimage as ndi
        e = ndi.binary_dilation(e, iterations=grow)
    r = np.clip(((half - xy[:, 1]) / px).astype(int), 0, e.shape[0] - 1)
    c = np.clip(((xy[:, 0] + half) / px).astype(int), 0, e.shape[1] - 1)
    return e[r, c]


def by_runway(slug: str, xy: np.ndarray, side_m: float, end_m: float) -> np.ndarray:
    """Which points (n, 2) lie within side_m of a runway's edge, or end_m past its ends (airfield.json, FAA)."""
    import region as reg
    f = reg.region_dir(slug) / "airfield.json"
    hit = np.zeros(len(xy), bool)
    if not f.exists() or not len(xy):
        return hit
    lo, hi = xy.min(0) - 1000, xy.max(0) + 1000
    for q in json.loads(f.read_text())["runways"]:
        a, b = np.array(q["a"], float), np.array(q["b"], float)
        if (np.maximum(a, b) < lo).any() or (np.minimum(a, b) > hi).any():
            continue
        n = max(float(np.hypot(*(b - a))), 1.0)
        u = (b - a) / n
        t, v = (xy - a) @ u, (xy - a) @ np.array([-u[1], u[0]])
        hit |= (np.abs(v) < q["width_m"] / 2 + side_m) & (t > -end_m) & (t < n + end_m)
    return hit


def car_places(slug: str, cm: "Mosaic", roof: np.ndarray, bays: list):
    """Where a parked vehicle makes sense, on a grid of 8 photo pixels: developed land, or within 45 m of a building.
    Boulders and bushes on asphalt-grey desert scrub otherwise pass for cars (luke_dev had hundreds)."""
    from scipy import ndimage as ndi
    k = 8
    H, W = roof.shape[0] // k + 1, roof.shape[1] // k + 1
    X, Y = np.meshgrid(cm.ox + (np.arange(W) + 0.5) * k * cm.px, cm.oy - (np.arange(H) + 0.5) * k * cm.px)
    xy = np.stack([X.ravel(), Y.ravel()], 1)
    dev = developed(slug, xy)
    if dev is None:
        dev = np.ones(len(xy), bool)
    # nothing parks on or beside a runway (its stripes, numbers and rubber passed for cars and buses); on the
    # taxiways and aprons around it only next to a building or among marked bays
    rwy = by_runway(slug, xy, 45, 200).reshape(H, W)
    dev = dev & ~by_runway(slug, xy, 600, 600)
    near = np.pad(roof, ((0, H * k - roof.shape[0]), (0, W * k - roof.shape[1]))).reshape(H, k, W, k).any((1, 3))
    if near.any():
        near = ndi.distance_transform_edt(~near) * k * cm.px < 45
    lot = np.zeros((H, W), bool)
    if bays:
        b = np.array(bays, float)
        r, c = ((cm.oy - b[:, 1]) / cm.px / k).astype(int), ((b[:, 0] - cm.ox) / cm.px / k).astype(int)
        lot[np.clip(r, 0, H - 1), np.clip(c, 0, W - 1)] = True
        lot = ndi.distance_transform_edt(~lot) * k * cm.px < 20
    return (dev.reshape(H, W) | near | lot) & ~rwy


def is_lot(slug: str, L_: np.ndarray, cm: "Mosaic", segs: list) -> np.ndarray:
    """Which stall lines belong to a real car park: at least 3 within 20 m, running one way (or square to it), and, off
    the land-cover map's developed cells, on ground as smooth as asphalt. Desert scrub is as grey as asphalt and full
    of short bright lines: one luke_dev tile had 4,800 stalls painted on it (WORKPLAN 12.5)."""
    from scipy.spatial import cKDTree
    if not segs:
        return np.zeros(0, bool)
    A, B = np.array([q[0] for q in segs]), np.array([q[1] for q in segs])
    mid, d = (A + B) / 2, B - A
    ln = np.maximum(np.hypot(*d.T), 1e-3)
    u = d / ln[:, None]
    z = np.exp(4j * np.arctan2(u[:, 1], u[:, 0])) * ln
    near = cKDTree(mid).query_ball_point(mid, 20)
    ok = np.array([len(q) >= 3 and abs(z[q].sum()) > 0.8 * ln[q].sum() for q in near])
    nr = np.stack([-u[:, 1], u[:, 0]], 1)
    v = []
    for side in (-1.25, -0.9, 0.9, 1.25):
        for t in (-1, -0.5, 0, 0.5, 1):
            p = mid + nr * side + u * t
            c = np.clip(((p[:, 0] - cm.ox) / cm.px).astype(int), 0, L_.shape[1] - 1)
            r = np.clip(((cm.oy - p[:, 1]) / cm.px).astype(int), 0, L_.shape[0] - 1)
            v.append(L_[r, c])
    v = np.array(v)
    rough = np.median(np.abs(v - np.median(v, 0)), 0)
    smooth = np.array([np.median(rough[q]) < 3.5 for q in near])
    built = developed(slug, mid)
    if built is None:
        built = np.zeros(len(segs), bool)
    return ok & (built | smooth) & ~by_runway(slug, mid, 45, 200)


def stalls(slug: str, cm: Mosaic, mm: Mosaic, road_corr: np.ndarray, x0: float, y0: float, x1: float, y1: float, stats: dict) -> list:
    """Stall lines in the tile's lots: [[style, width, u0, ax, ay, bx, by], ...] (white solid)."""
    from scipy import ndimage as ndi
    L_ = lum(cm.a.astype(np.float32))
    # asphalt at the photo's resolution (mask is 1.25 m: upsample nearest-ish by sampling)
    asph = mm.onto(cm, (0,))
    lot = (asph > 0.45) & ~road_corr
    lot = ndi.binary_opening(lot, iterations=2)
    if lot.sum() * cm.px ** 2 < 200:
        return []
    th = L_ - ndi.grey_opening(L_, size=(3, 3))           # 0.9 m: stall paint is 0.1 m, cars are 1.8 m
    th = np.where(lot & (L_ < 230), th, 0.0)
    # Stall paint is faint (~10 levels) and broken up at 0.3 m. Lines in a lot share a few directions: find them
    # from the structure tensor, then average the top-hat along each direction (2.2 m) before thresholding.
    gs = ndi.gaussian_filter(th, 0.7)
    gx, gy = ndi.sobel(gs, 1), ndi.sobel(gs, 0)
    Jxx, Jyy, Jxy = (ndi.gaussian_filter(v, 2.0) for v in (gx * gx, gy * gy, gx * gy))
    ang = (0.5 * np.degrees(np.arctan2(2 * Jxy, Jxx - Jyy)) + 90.0) % 180.0   # image frame: line direction
    coh = np.sqrt((Jxx - Jyy) ** 2 + 4 * Jxy ** 2) / np.maximum(Jxx + Jyy, 1e-6)
    sel = (th > STALL_THR * 0.7) & (coh > 0.5)
    if sel.sum() < 30:
        return []
    hist, _ = np.histogram(ang[sel], bins=60, range=(0, 180), weights=th[sel])
    hist = ndi.uniform_filter1d(hist, 3, mode="wrap")
    peaks = [k for k in range(60) if hist[k] >= hist[k - 1] and hist[k] >= hist[(k + 1) % 60] and hist[k] > 0.25 * hist.max()]
    peaks = sorted(peaks, key=lambda k: -hist[k])[:3]
    out = []
    segs = []
    for pk in peaks:
        a_img = (pk + 0.5) * 3.0                            # degrees, image frame (x right, y down)
        n_px = STALL_KER
        ker = np.zeros((n_px * 2 + 1, n_px * 2 + 1), np.float32)
        ca, sa = math.cos(math.radians(a_img)), math.sin(math.radians(a_img))
        for tq in np.linspace(-n_px * 0.5, n_px * 0.5, 4 * n_px):
            ker[int(round(n_px + sa * tq)), int(round(n_px + ca * tq))] = 1.0
        ker /= ker.sum()
        resp = ndi.convolve(th, ker, mode="constant")
        # ridges only: a pixel that tops its neighbours 1-2 px across the line, so neighbouring stalls (9 px apart)
        # and the lot's texture don't merge into blobs
        nr, nc = ca, -sa                                   # image (row, col) step across the line
        ridge = resp > STALL_RESP
        for q in (1, 2):
            for sg in (-1, 1):
                dr_, dc_ = int(round(sg * q * nr)), int(round(sg * q * nc))
                ridge &= resp >= np.roll(np.roll(resp, dr_, 0), dc_, 1)
        paint = ridge & lot
        lab, n = ndi.label(paint, structure=np.ones((3, 3)))
        if not n:
            continue
        for k, sl in enumerate(ndi.find_objects(lab)):
            m = lab[sl] == k + 1
            cnt = int(m.sum())
            if cnt < 8 or cnt > 200:
                continue
            r_, c_ = np.nonzero(m)
            X = cm.ox + (c_ + sl[1].start + 0.5) * cm.px
            Y = cm.oy - (r_ + sl[0].start + 0.5) * cm.px
            P = np.stack([X, Y], 1)
            mu = P.mean(0)
            ev, evec = np.linalg.eigh(np.cov((P - mu).T) + np.eye(2) * 1e-6)
            d = evec[:, 1]
            # world direction of the filter: image y runs south
            dw = np.array([ca, -sa])
            if abs(float(d @ dw)) < math.cos(math.radians(10)):
                continue
            proj = (P - mu) @ d
            length = proj.max() - proj.min()
            trim = STALL_KER * cm.px * 0.5
            if not (STALL_MIN + 2 * trim - 1.0 <= length <= 13.0 + 2 * trim and math.sqrt(max(ev[0], 0)) <= 0.3):
                continue
            if not (x0 <= mu[0] < x1 and y0 <= mu[1] < y1):
                continue
            # the filter smears 1.1 m past each end: trim
            a_ = mu + d * (proj.min() + trim)
            b_ = mu + d * (proj.max() - trim)
            segs.append((a_, b_, d, mu, length - 2 * trim))
    # Rows: a stall line has a parallel neighbour 2.2-3.3 m away across it with its ends aligned (or one 2-5
    # stalls away, cars hiding those between). Lone lines are texture, kerbs or bus ends: dropped. Stalls hidden
    # between two kept lines are filled in at the row's own spacing.
    def rel(i, j):
        a, b, d, mu, ln = segs[i]
        a2, b2, d2, mu2, ln2 = segs[j]
        if abs(float(d @ d2)) < 0.9945:
            return None
        nrm = np.array([-d[1], d[0]])
        v = mu2 - mu
        return float(v @ d), float(v @ nrm)
    near = [[] for _ in segs]
    # only lines whose centres are within reach (every pair of a desert tile's 8,000 candidates took 100 s)
    from scipy.spatial import cKDTree
    close = [sorted(q) for q in cKDTree(np.array([q[3] for q in segs])).query_ball_point([q[3] for q in segs], 14.6)] if segs else []
    for i in range(len(segs)):
        for j in close[i]:
            if i == j:
                continue
            r_ = rel(i, j)
            if r_ is None or abs(r_[0]) > 1.2 or abs(r_[1]) > 14.5:
                continue
            near[i].append(r_[1])
    keep = []
    for i, nb in enumerate(near):
        direct = [g for g in nb if 2.2 <= abs(g) <= 3.3]
        multi = [g for g in nb if any(abs(abs(g) / k - 2.75) < 0.3 for k in (2, 3, 4, 5))]
        if direct or len(multi) >= 2:
            keep.append(i)
    kept = set(keep)
    filled = 0
    segs_out = [(segs[i][0], segs[i][1]) for i in keep]
    for i in keep:
        a, b, d, mu, ln = segs[i]
        nrm = np.array([-d[1], d[0]])
        pos = sorted(g for j in close[i] if j in kept and j != i for r_ in [rel(i, j)] if r_ and abs(r_[0]) <= 1.2 and 0 < r_[1] <= 14.5 for g in [r_[1]])
        if not pos or pos[0] <= 3.3:
            continue
        g = pos[0]
        k = round(g / 2.75)
        if 2 <= k <= 5 and abs(g / k - 2.75) < 0.4:
            sp = g / k
            for q in range(1, k):
                segs_out.append((a + nrm * sp * q, b + nrm * sp * q))
                filled += 1
    segs = [segs[i] for i in keep]
    segs_out = [q for q, ok in zip(segs_out, is_lot(slug, L_, cm, segs_out)) if ok]
    for a, b in segs_out:
        out.append([0, 0.1, 0.0, round(float(a[0]), 2), round(float(a[1]), 2), round(float(b[0]), 2), round(float(b[1]), 2)])
    stats["stall_lines"] = stats.get("stall_lines", 0) + len(segs)
    stats["stall_filled"] = stats.get("stall_filled", 0) + filled
    return out



# ---------------------------------------------------------------- parked cars (WORKPLAN 6.5, 6.1)
CAR_MIN_LEN, CAR_MAX_LEN = 3.2, 14.8


def cars(slug: str, cm: Mosaic, mm: Mosaic, roof: np.ndarray, bays: list, x0: float, y0: float, x1: float, y1: float, stats: dict):
    """Vehicles on pavement: compact objects brighter, darker or more colourful than the asphalt around them, of
    car to bus size and shape. Returns (records for cars centred in the tile, mask of every vehicle and its shadow
    over the mosaic, the smooth pavement to fill it with)."""
    from scipy import ndimage as ndi
    rgb = cm.a.astype(np.float32)
    L_ = lum(rgb)
    pave = np.where(roof, 0.0, mm.onto(cm, (0, 1)))
    # asphalt or concrete (driveways), grown 2 m: a car hides the pavement under it, so the mask is patchy there
    paved = ndi.binary_dilation(pave > 0.45, iterations=6) & ~roof
    if not paved.any():
        return [], None, None
    # brighter (wth, 3.4 m) or darker (bth: dark cars, shadows) than the pavement around, or more colourful (sat_x);
    # in 60 m blocks, and only those with pavement (most of a rural tile has none)
    wth, bth, sat_x = (np.zeros(L_.shape, np.float32) for _ in range(3))
    B, G = 192, 12                                         # margin: past the filters' reach
    H, W = L_.shape
    for r0 in range(0, H, B):
        for c0 in range(0, W, B):
            if not paved[max(0, r0 - 4):r0 + B + 4, max(0, c0 - 4):c0 + B + 4].any():
                continue
            ra, ca_ = max(0, r0 - G), max(0, c0 - G)
            w_ = (slice(ra, min(H, r0 + B + G)), slice(ca_, min(W, c0 + B + G)))
            i_ = (slice(r0 - ra, min(H, r0 + B) - ra), slice(c0 - ca_, min(W, c0 + B) - ca_))
            o_ = (slice(r0, min(H, r0 + B)), slice(c0, min(W, c0 + B)))
            l_, q_ = L_[w_], rgb[w_]
            wth[o_] = (l_ - ndi.grey_opening(l_, size=(11, 11)))[i_]
            bth[o_] = (ndi.grey_closing(l_, size=(11, 11)) - l_)[i_]
            sat = q_.max(-1) - q_.min(-1)
            sat_x[o_] = (sat - np.asarray(Image.fromarray(sat.astype(np.uint8)).filter(ImageFilter.MedianFilter(9)), np.float32))[i_]
    # brightness above the pavement's own level (a top-hat alone misses clusters of vehicles wider than it)
    pave_w = (paved & ~ndi.binary_dilation((wth > 28) | (bth > 24) | (sat_x > 28), iterations=3)).astype(np.float32)
    bg = wide_blur(L_ * pave_w, 15) / np.maximum(wide_blur(pave_w, 15), 1e-3)
    body = paved & ((wth > 28) | (L_ - bg > 34) | (sat_x > 28))
    body = ndi.binary_opening(ndi.binary_closing(body, iterations=1), iterations=1)
    dark = paved & (bth > 24)
    out = []
    keep = np.zeros(body.shape, bool)
    a_px = cm.px * cm.px

    def shape(m, sl):
        r_, c_ = np.nonzero(m)
        P = np.stack([(c_ + sl[1].start + 0.5) * cm.px, -(r_ + sl[0].start + 0.5) * cm.px], 1)
        mu = P.mean(0)
        ev, evec = np.linalg.eigh(np.cov((P - mu).T) + np.eye(2) * 1e-6)
        d = evec[:, 1]
        pr = (P - mu) @ d
        pq = (P - mu) @ np.array([-d[1], d[0]])
        ln = pr.max() - pr.min() + cm.px
        wd = pq.max() - pq.min() + cm.px
        return mu, d, ln, wd, m.sum() * a_px / max(ln * wd, 1e-6)

    def ok(ln, wd, fill):
        return CAR_MIN_LEN - 0.4 <= ln <= CAR_MAX_LEN and 1.2 <= wd <= 3.8 and ln / wd >= 1.5 and fill > 0.55

    pv = pave > 0.45
    place = car_places(slug, cm, roof, bays)

    def stands(mu, d, ln, wd, col) -> bool:
        """Is this a thing standing on pavement, not a piece of it? A driveway's apron or a length of sidewalk is as
        bright and as big as a van (pax's suburbs filled with buses, their lawns painted grey). A vehicle ends on all
        four sides, does not lie between lawns, and a long one is far from the ground's own brightness."""
        nr = np.array([-d[1], d[0]])
        t = np.linspace(-0.4, 0.4, 7)
        o = np.array([0.45, 0.8, 1.15])
        st = []
        for u, v, hu, hv in ((nr, d, wd / 2, ln), (-nr, d, wd / 2, ln), (d, nr, ln / 2, wd), (-d, nr, ln / 2, wd)):
            q = (mu + u * (hu + o)[:, None, None] + v * (t * hv)[None, :, None]).reshape(-1, 2)
            c_ = np.clip((q[:, 0] / cm.px).astype(int), 0, rgb.shape[1] - 1)
            r_ = np.clip((-q[:, 1] / cm.px).astype(int), 0, rgb.shape[0] - 1)
            st.append(rgb[r_, c_])
        gr = [float((2 * q[:, 1] - q[:, 0] - q[:, 2] > 0.08 * q.sum(1) + 2).mean()) for q in st]
        df = [float(np.abs(np.median(q, 0) - col).max()) for q in st]
        lc = float(lum(np.asarray(col, np.float32)[None])[0])
        lq = [float(np.median(lum(q))) for q in st]
        con = min(abs(lc - v) for v in lq[:2])              # against the ground along both flanks
        if min(df) < 14:                                    # the same stuff goes on past it
            return False
        # the colour of bare earth: Arizona's yards were full of sand-coloured buses and cars (strips of dirt and
        # walk). A beige car lost this way stays in the photo.
        if col[0] >= col[1] - 1 and col[1] >= col[2] and 12 <= col[0] - col[2] <= 60:
            return False
        if ln > 6.5:
            return max(gr[:2]) < 0.35 and con > 38
        if max(gr[:2]) > 0.5:                               # a lawn along one flank: a strip of walk, unless it stands out
            return min(gr[:2]) < 0.3 and wd > 1.6 and con > 45
        return True

    def add(mu, d, ln, wd, col, m, sl):
        # pavement around it (a sidewalk strip or a roof edge has grass or roof around)
        ring = ndi.binary_dilation(m, iterations=4) & ~ndi.binary_dilation(m, iterations=1)
        if ring.any() and pv[sl][ring].mean() < 0.5:
            return
        if place is not None and not place[int(-mu[1] / cm.px) // 8, int(mu[0] / cm.px) // 8]:
            return
        keep[sl] |= m
        wx, wy = cm.ox + mu[0], cm.oy + mu[1]
        if not (x0 <= wx < x1 and y0 <= wy < y1):
            return
        hd = (math.degrees(math.atan2(d[0], d[1])) + 360) % 180
        out.append([round(wx, 2), round(wy, 2), round(hd, 1), round(float(np.clip(ln, 3.6, CAR_MAX_LEN)), 2),
                    round(float(np.clip(wd, 1.6, 2.6)), 2), *[int(v) for v in np.clip(col, 0, 255)]])

    lab, n = ndi.label(body)
    for k, sl in enumerate(ndi.find_objects(lab)):
        m0 = lab[sl] == k + 1
        area = m0.sum() * a_px
        if area < 2.5:
            continue
        pieces = [(m0, sl)]
        mu, d, ln, wd, fill = shape(m0, sl)
        if not ok(ln, wd, fill) and area > 6.0:
            # touching vehicles: erode until they come apart, then grow each piece back inside the blob
            for it in (1, 2, 3, 4):
                er = ndi.binary_erosion(m0, iterations=it)
                l2, n2 = ndi.label(er)
                if n2 >= 2:
                    # each in its own window (a car park is one blob of hundreds of pieces)
                    pieces = []
                    g = it + 6
                    for q, s2 in enumerate(ndi.find_objects(l2)):
                        a0, b0 = max(0, s2[0].start - g), max(0, s2[1].start - g)
                        w2 = (slice(a0, min(m0.shape[0], s2[0].stop + g)), slice(b0, min(m0.shape[1], s2[1].stop + g)))
                        pieces.append((ndi.binary_dilation(l2[w2] == q + 1, iterations=it) & m0[w2],
                                       (slice(sl[0].start + a0, sl[0].start + w2[0].stop), slice(sl[1].start + b0, sl[1].start + w2[1].stop))))
                    break
        for m, sl in pieces:
            if m.sum() * a_px < 2.5:
                continue
            mu, d, ln, wd, fill = shape(m, sl)
            col = np.median(rgb[sl][m], 0)
            if not stands(mu, d, ln, wd, col):
                continue
            if ok(ln, wd, fill):
                add(mu, d, ln, wd, col, m, sl)
                continue
            # vehicles parked side by side with no gap the photo resolves: k abreast across the blob
            kk = int(round(wd / 3.0))
            if CAR_MIN_LEN <= ln <= CAR_MAX_LEN and fill > 0.55 and 2 <= kk <= 4:
                nrm = np.array([-d[1], d[0]])
                for q in range(kk):
                    off = (q - (kk - 1) / 2) * wd / kk
                    add(mu + nrm * off, d, ln, wd / kk - 0.3, col, m if q == 0 else np.zeros_like(m), sl)
    # dark cars: car-shaped, solidly dark blobs not next to a bright body (those darks are its shadow)
    near_body = ndi.binary_dilation(keep, iterations=4)
    dk = ndi.binary_opening(dark & ~near_body, iterations=1)
    lab, n = ndi.label(dk)
    for k, sl in enumerate(ndi.find_objects(lab)):
        m = lab[sl] == k + 1
        if not (3.5 <= m.sum() * a_px <= 13.0):
            continue
        mu, d, ln, wd, fill = shape(m, sl)
        if not (3.6 <= ln <= 6.0 and 1.5 <= wd <= 2.6 and fill > 0.7):
            continue
        if stands(mu, d, ln, wd, np.median(rgb[sl][m], 0)):
            add(mu, d, ln - 0.3, wd - 0.2, np.percentile(rgb[sl][m], 30, axis=0), m, sl)
    # the vehicles' shadows go with them
    keep |= dark & ndi.binary_dilation(keep, iterations=5)
    keep = ndi.binary_dilation(keep, iterations=2)
    if not keep.any():
        stats["cars"] = stats.get("cars", 0)
        return out, None, None
    # smooth pavement under the cars: the pavement's own colour around them, every vehicle candidate (found or
    # not) and its shadow left out, at 5 m; 12 m where a big removed area leaves nothing nearby
    w = (pave_w > 0) & ~ndi.binary_dilation(body | dark, iterations=2)
    w = w.astype(np.float32)
    fillc = np.zeros_like(rgb)
    d1, d2 = wide_blur(w, 16), wide_blur(w, 40)
    for c in range(3):
        f1 = wide_blur(rgb[..., c] * w, 16) / np.maximum(d1, 1e-4)
        f2 = wide_blur(rgb[..., c] * w, 40) / np.maximum(d2, 1e-4)
        t = np.clip(d1 / 0.15, 0, 1)
        fillc[..., c] = f1 * t + f2 * (1 - t)
    fillc = np.where((np.maximum(d1, d2) < 1e-3)[..., None], rgb, fillc)
    stats["cars"] = stats.get("cars", 0) + len(out)
    return out, keep, fillc


def inpaint(slug: str, cm: Mosaic, keep: np.ndarray, fillc: np.ndarray, x0: float, y0: float, x1: float, y1: float) -> int:
    """Take the vehicles out of the photo's two finest levels (13, 12) inside the tile, so the 3D cars aren't drawn
    over their own smears; coarser levels keep them (the 3D cars fade out before those are used). The tiles as
    baked are kept once in cache/<r>/c_orig (detection always reads those), so the stage can re-run."""
    import hashlib
    import region as reg
    from webtiles import save_colour
    from .spec import fspaths as _fsp
    orig = _fsp.CACHE / slug / "c_orig"
    book = _book(slug)
    wdir = reg.region_dir(slug)
    a = cm.a.copy()
    k3 = keep[..., None]
    a = np.where(k3, np.clip(fillc + 0.5, 0, 255).astype(np.uint8), a)
    n = 0
    edited_now: set = set()
    root = reg.load(slug)["root"]
    for k, (r0, c0, path) in cm.keys.items():
        i, j = (int(v) for v in k.split("_"))
        S = root / 2 ** LC
        tx, ty = -root / 2 + i * S, -root / 2 + j * S
        if not (x0 <= tx + S / 2 < x1 and y0 <= ty + S / 2 < y1):
            continue
        if not keep[r0:r0 + 256, c0:c0 + 256].any():
            continue
        if r0 < 1 or c0 < 1 or r0 + 257 > a.shape[0] or c0 + 257 > a.shape[1]:
            continue
        o13 = orig / str(LC) / Path(str(path)).name
        if _orig_of(slug, LC, Path(str(path))) is None:   # unedited (or rebaked): this is the original
            o13.parent.mkdir(parents=True, exist_ok=True)
            o13.write_bytes(Path(str(path)).read_bytes())
        src = np.asarray(Image.open(o13).convert("RGBA"))
        t = src.copy()
        t[..., :3] = a[r0 - 1:r0 + 257, c0 - 1:c0 + 257]
        p = save_colour(Path(str(path)).with_suffix(""), t)
        book[f"{LC}/{k}"] = hashlib.sha256(p.read_bytes()).hexdigest()[:16]
        n += 1
        # level 12: the parent tile, rebuilt from the edited level 13 where its quarter was edited
        pi, pj = i // 2, j // 2
        pk = f"{pi}_{pj}"
        pp = reg.colour_tile(wdir, 12, pk)
        if pp.exists():
            orig_p = orig / "12" / f"{pk}{pp.suffix}"
            if _orig_of(slug, 12, pp) is None and f"12/{pk}" not in edited_now:
                orig_p.parent.mkdir(parents=True, exist_ok=True)
                orig_p.write_bytes(pp.read_bytes())
            # the parent may have been edited for a sibling in this run already: build on the current tile then
            par = np.asarray(Image.open(pp if f"12/{pk}" in edited_now else orig_p).convert("RGBA")).copy()
            qi, qj = i - 2 * pi, j - 2 * pj
            # quarter of the parent's interior covered by this child (rows run south)
            pr0, pc0 = 1 + (1 - qj) * 128, 1 + qi * 128
            ch = a[r0:r0 + 256, c0:c0 + 256].astype(np.float32)
            half = (ch[0::2, 0::2] + ch[1::2, 0::2] + ch[0::2, 1::2] + ch[1::2, 1::2]) / 4
            km = keep[r0:r0 + 256, c0:c0 + 256]
            kh = (km[0::2, 0::2] | km[1::2, 0::2] | km[0::2, 1::2] | km[1::2, 1::2])[..., None]
            cur = par[pr0:pr0 + 128, pc0:pc0 + 128, :3]
            par[pr0:pr0 + 128, pc0:pc0 + 128, :3] = np.where(kh, np.clip(half + 0.5, 0, 255).astype(np.uint8), cur)
            p2 = save_colour(pp.with_suffix(""), par)
            book[f"12/{pk}"] = hashlib.sha256(p2.read_bytes()).hexdigest()[:16]
            edited_now.add(f"12/{pk}")
    _EDITED.update({k: book[k] for k in [f"{LC}/{q}" for q in cm.keys] + list(edited_now) if k in book})
    return n


_EDITED: dict = {}             # tiles this process edited: the stage merges them into the book (bake)


def _job(a) -> tuple[str, dict, dict]:
    """One tile in a worker process; a batch's tiles never touch (bake), so files and the book are safe."""
    slug, i, j, roads, book = a
    _BOOK[slug] = book
    _EDITED.clear()
    return f"{i}_{j}", bake_tile(slug, i, j, roads), dict(_EDITED)


# ---------------------------------------------------------------- dry-land shrubs (6B.3)
SHRUB_MIN_H = 0.4          # m, lidar CHM
SHRUB_FILL_SIGMA_M = 2.5   # soil colour around a plant: normalised Gaussian of the unmasked photo


def _photo_sun(slug: str) -> tuple[float, float]:
    """Azimuth (deg, clockwise from north) and elevation of the sun the photo was flown under (tools/shots.py
    photo_sun); 11:00 solar on 21 June when the manifest has no flight dates."""
    import shots
    s = shots.photo_sun(slug)
    if s:
        return s["az"], s["el"]
    import region as reg
    lat = math.radians(reg.load(slug)["lonlat"][1])
    dec, ha = math.radians(23.44), math.radians(-15)
    el = math.asin(math.sin(lat) * math.sin(dec) + math.cos(lat) * math.cos(dec) * math.cos(ha))
    az = math.atan2(-math.sin(ha) * math.cos(dec), math.cos(lat) * math.sin(dec) - math.sin(lat) * math.cos(dec) * math.cos(ha))
    return math.degrees(az) % 360, math.degrees(el)


def shrubs_out(slug: str, cm: Mosaic, i: int, j: int, stats: dict):
    """Desert shrubs and trees taken out of the photo's finest levels where the sim draws them in 3D (dry-land
    palette cells; tools/tree_detect.py dry_shrubs). Without it each 3D plant stood beside its own dark blob and
    shadow in the imagery (luke_dev at 2-8 m). Only the two finest colour levels change (inpaint). Mask: lidar CHM >= SHRUB_MIN_H, swept along the photo's shadow
    direction by the shadow length h / tan(el) (sun of the flight dates), grown one pixel; fill: the soil
    around it. Returns (keep, fillc) on the mosaic grid, or None."""
    from scipy import ndimage as ndi
    from tree_detect import DRY_PALETTES
    import chm as chmlib
    import region as reg
    from .spec import fspaths as _fsp
    p = _fsp.CACHE / slug / "lidar" / f"{i}_{j}_chm.tif"
    meta = reg.load(slug)
    ft = meta.get("forest_type")
    if not p.exists() or not ft:
        return None
    dry_ids = [k for k, nm in enumerate(ft.get("palettes", [])) if nm in DRY_PALETTES]
    if not dry_ids:
        return None
    H, W = cm.a.shape[:2]
    yy = cm.oy - (np.arange(H) + 0.5) * cm.px
    xx = cm.ox + (np.arange(W) + 0.5) * cm.px
    g = np.asarray(Image.open(reg.region_dir(slug) / ft["file"]).convert("RGB"))[..., 1]
    fr = np.clip(((ft["half_m"] - yy) / ft["px_m"]).astype(int), 0, g.shape[0] - 1)
    fc = np.clip(((xx + ft["half_m"]) / ft["px_m"]).astype(int), 0, g.shape[1] - 1)
    dry = np.isin(g[np.ix_(fr, fc)], dry_ids)
    if not dry.any():
        return None
    n = int(round(S9_M / 0.5))
    chm = np.nan_to_num(chmlib.read(p, (0, n), (0, n))).astype(np.float32)
    tx0, ty1 = -ROOT / 2 + i * S9_M, -ROOT / 2 + (j + 1) * S9_M
    cr = ((ty1 - yy) / 0.5).astype(int)
    cc = ((xx - tx0) / 0.5).astype(int)
    inr, inc = (cr >= 0) & (cr < n), (cc >= 0) & (cc < n)
    h = np.zeros((H, W), np.float32)
    h[np.ix_(inr, inc)] = chm[np.ix_(cr[inr], cc[inc])]
    m = ndi.binary_opening(h >= SHRUB_MIN_H, iterations=1) & dry
    if not m.any():
        return None
    az, el = _photo_sun(slug)
    # shadow direction on the grid (rows run south): away from the sun
    dx, dy = -math.sin(math.radians(az)), -math.cos(math.radians(az))
    k = 1.0 / max(math.tan(math.radians(el)), 0.2)
    hh = np.where(m, h, 0)
    sweep = m.copy()
    for step in np.arange(cm.px, 3.0 * k + cm.px, cm.px):     # up to a 3 m tall plant's shadow
        sr, sc = int(round(-dy * step / cm.px)), int(round(dx * step / cm.px))
        src = np.roll(np.roll(hh, sr, 0), sc, 1)
        sweep |= src * k >= step
    keep = ndi.binary_dilation(sweep, iterations=1) & dry
    # this lidar tile's own ground only: the margin's photo tiles belong to the neighbour's run (writing them here put
    # the neighbour's plants back from the original, a band of tiles with every shrub in it)
    own = ((xx >= tx0) & (xx < tx0 + S9_M))[None, :] & ((yy < ty1) & (yy >= ty1 - S9_M))[:, None]
    keep &= own
    rgb = cm.a.astype(np.float32)
    # nearest soil first, then a little wider. Thickets (washes) with no open soil within ~5 m keep the photo: a single
    # 2.5 m blur divided by ~0 weight there painted them black, and 40 m blurs left smooth blotches at 1500 m
    fillc = np.zeros_like(rgb)
    done = np.zeros(keep.shape, bool)
    for sig_m in (SHRUB_FILL_SIGMA_M, 2 * SHRUB_FILL_SIGMA_M):
        sig = sig_m / cm.px
        wgt = ndi.gaussian_filter((~keep).astype(np.float32), sig)
        f = np.stack([ndi.gaussian_filter(rgb[..., q] * ~keep, sig) for q in range(3)], -1) / np.maximum(wgt, 1e-6)[..., None]
        ok = (wgt > 0.25) & ~done
        fillc[ok] = f[ok]
        done |= ok
    keep &= done                                         # nothing to fill from: leave the photo
    stats["shrub_px"] = stats.get("shrub_px", 0) + int(keep.sum())
    return keep, fillc


# ---------------------------------------------------------------- stage
def bake_tile(slug: str, i: int, j: int, roads: list, cars_on: bool = True) -> dict:
    S = ROOT / 2 ** L9
    x0, y0 = -ROOT / 2 + i * S, -ROOT / 2 + j * S
    x1, y1 = x0 + S, y0 + S
    cm = Mosaic(slug, "c", LC, x0 - MARGIN_M, y0 - MARGIN_M, x1 + MARGIN_M, y1 + MARGIN_M)
    if not cm.keys:
        return {}
    mm = Mosaic(slug, "m", LM, x0 - MARGIN_M, y0 - MARGIN_M, x1 + MARGIN_M, y1 + MARGIN_M, mode="RGBA")
    stats: dict = {}
    paint = []
    if ONLY == "shrubs":                                   # look-dev: the dry-land shrub step alone (minutes, not hours)
        roads = []
    seen = set()
    uniq = []
    for r in roads:                                        # TIGER repeats some roads (county files, ramps): once each
        key = tuple(np.round(r[2:], 0))
        if key not in seen:
            seen.add(key)
            uniq.append(r)
    roads = uniq
    for r in roads:
        cls, width = int(r[0]), float(r[1])
        if cls not in ROAD_CLASSES:
            continue
        pts = np.array(r[2:], np.float64).reshape(-1, 2)
        paint += road_paint(cm, mm, pts, width, cls, stats)
    # road corridors (roads' own pavement and paint) kept out of the lot search
    from PIL import ImageDraw
    corr = Image.new("L", (cm.a.shape[1], cm.a.shape[0]), 0)
    dr = ImageDraw.Draw(corr)
    for r in roads:
        if int(r[0]) > 5:
            continue
        pts = np.array(r[2:], np.float64).reshape(-1, 2)
        c = [((px - cm.ox) / cm.px, (cm.oy - py) / cm.px) for px, py in pts]
        dr.line(c, fill=255, width=max(1, int((float(r[1]) + 3.0) / cm.px)))
    corr = np.asarray(corr) > 0
    roof = roofs_on(slug, cm)
    st = stalls(slug, cm, mm, corr | roof, x0, y0, x1, y1, stats)
    bays = [q[3:5] for q in st]
    paint += st
    car_recs = []
    keep = fillc = None
    if cars_on and ONLY != "shrubs":
        car_recs, keep, fillc = cars(slug, cm, mm, roof, bays, x0, y0, x1, y1, stats)
    sh = shrubs_out(slug, cm, i, j, stats)
    if sh is not None:
        sk, sf = sh
        if keep is None:
            keep, fillc = sk, sf
        else:
            fillc = np.where((sk & ~keep)[..., None], sf, fillc)
            keep = keep | sk
    if keep is not None:
        stats["tiles_inpainted"] = inpaint(slug, cm, keep, fillc, x0, y0, x1, y1)
    res = stats.pop("resid", [])
    if res:
        stats["resid_m"] = {"mean": round(float(np.mean(res)), 3), "p95": round(float(np.percentile(res, 95)), 3), "n": len(res)}
    return {"paint": paint, "cars": car_recs, "stats": stats}


def bake(r: Region) -> dict:
    import region as reg
    wdir = reg.region_dir(r.slug)
    rd = wdir / "r"
    out = wdir / "f"
    out.mkdir(exist_ok=True)
    from .stages_more import detail_tiles
    tiles = detail_tiles(r)
    m = reg.load(r.slug)
    prev = (m.get("layers", {}).get("features") or {}).get("tiles", {}) if r.area() else {}
    index = dict(prev)
    tot = {"lines": 0, "length_m": 0.0, "stall_lines": 0, "stall_filled": 0, "cars": 0, "tiles_inpainted": 0}
    resid = []
    t0 = time.time()
    # Side by side (WORKPLAN 12.4: one tile at a time took 13 of pax_dev's 19 build minutes). A tile reads 40 m of
    # its neighbours' photo and edits its own, so each batch takes every other row and column: no two of them touch.
    from concurrent.futures import ProcessPoolExecutor
    from .spec import fspaths as _fsp
    book = _book(r.slug)
    bp = _fsp.CACHE / r.slug / "c_orig" / "edited.json"
    bp.parent.mkdir(parents=True, exist_ok=True)
    if not r.area():
        # start from the photo as baked: a tile that has no cars this time must not keep an earlier run's paint-over
        # (originals kept since the photo was baked count too: a run that was killed has edits its book doesn't list)
        from .build import load_state
        at = load_state(r.slug).get("bake_imagery", {}).get("at")
        baked = time.mktime(time.strptime(at[:19], "%Y-%m-%dT%H:%M:%S")) if at else time.time()
        for o in (_fsp.CACHE / r.slug / "c_orig").glob("*/*_*.*"):
            L, k = int(o.parent.name), o.stem
            p = reg.colour_tile(wdir, L, k)
            if p.exists() and p.suffix == o.suffix and (_orig_of(r.slug, L, p) is not None or o.stat().st_mtime > baked):
                p.write_bytes(o.read_bytes())
        book.clear()
        bp.write_text("{}")

    def roads_of(k):
        p = rd / f"{k}.json"
        return json.loads(p.read_text())["r"] if p.exists() else []
    with ProcessPoolExecutor(int(os.environ.get("FEATURES_JOBS", "2"))) as ex:
        for ph in range(4):
            batch = [(i, j) for i, j in tiles if (i % 2) + 2 * (j % 2) == ph]
            for k, res, ed in ex.map(_job, [(r.slug, i, j, roads_of(f"{i}_{j}"), book) for i, j in batch]):
                book.update(ed)
                if not res:
                    continue
                (out / f"{k}.json").write_text(json.dumps(res, separators=(",", ":")))
                index[k] = len(res["paint"])
                for q in tot:
                    tot[q] += res["stats"].get(q, 0)
                if "resid_m" in res["stats"]:
                    resid.append(res["stats"]["resid_m"])
                print(f"    {k}: {len(res['paint'])} paint records ({time.time() - t0:.0f} s)", flush=True)
            bp.write_text(json.dumps(book))
    reg.update_layer(r.slug, "features", level=L9, tiles=dict(sorted(index.items())))
    tot["length_m"] = round(tot["length_m"])
    if resid:
        n = sum(q["n"] for q in resid)
        tot["resid_mean_m"] = round(sum(q["mean"] * q["n"] for q in resid) / n, 3)
        tot["resid_p95_max_m"] = max(q["p95"] for q in resid)
    return tot


def st_features(r: Region) -> dict:
    return bake(r)
