"""Pack a baked region into the form the sim ships with (WORKPLAN 12.1).

    tools/.venv/bin/python -I tools/pack.py <slug> [--q13 60] [--jobs 6] [--out DIR]

The bake writes thousands of 258 px tiles. They are working files: this step writes them once more, smaller, as
    regions/<slug>/pack.bin    every tile layer in one file, read with HTTP range requests
    regions/<slug>/pack.json   {"files": {path or unit key: [offset, bytes, coding]}}
and moves the working tiles to cache/<slug>/tiles (linked from the region, so every tool still finds them there).

What it saves, at the full 0.3 m:
  - colour is coded in units of 4 x 4 tiles (1028 px with a 2 px apron): one image codes better than 16 small ones,
    and only units with water in them carry a water channel (stored inverted, so land is "opaque");
  - level 12 is the 2 x 2 mean of level 13, level 10 that of level 11 (that is how they are baked): not stored;
  - the photo is smoothed where nothing can show it: under closed forest (the sim draws its trees there, over the
    floor colour) and under drawn buildings. Level 11 and coarser, which the far view and the roof drapes use, stay
    as they are;
  - heights: wavelet coding (src/codec.ts), 2 cm typical error, exact along unit edges;
  - material weights as AVIF units; tree lists range coded (exact); json gzipped.
"""
from __future__ import annotations

import argparse
import gzip
import io
import json
import os
import re
import shutil
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fspaths as _fsp  # noqa: E402
import region as reg  # noqa: E402

VERSION = 1
A = 2                                  # unit apron (px): level L-1's one-pixel apron is made from it
U = 4 * 256 + 2 * A
Q_COLOUR = {13: 55, 12: 57}            # AVIF quality by level; the others Q_FAR
Q_FAR = 60
Q_MASK = 50
# height quantiser step (m) by level: the error is ~0.2 step typical, 1.3 step at worst, a small part of what the
# level's own node spacing already leaves out
H_STEP = {11: 0.10, 10: 0.14, 9: 0.20, 8: 0.3, 7: 0.5, 6: 0.8, 5: 1.2, 4: 2.0}
RAW, GZ, TREES = 0, 1, 2
TREE = np.dtype([("x", "<u2"), ("y", "<u2"), ("h", "u1"), ("r", "u1"), ("rn", "u1"), ("re", "u1"), ("rs", "u1"), ("rw", "u1")])
FOLDERS = ("h", "c", "m", "v", "b", "r", "t", "u", "hydro", "f")


def avif(a: np.ndarray, q: int, sub: str, speed: int = 6) -> bytes:
    b = io.BytesIO()
    Image.fromarray(np.ascontiguousarray(a), "RGBA" if a.shape[2] == 4 else "RGB").save(
        b, "AVIF", quality=q, subsampling=sub, speed=speed, max_threads=1)
    return b.getvalue()


def _fill(a: np.ndarray, have: np.ndarray) -> np.ndarray:
    """nearest known pixel where a unit has no tile"""
    if have.all():
        return a
    from scipy import ndimage
    k = 8                                       # tiles are whole blocks: a coarse search is exact enough
    ii = ndimage.distance_transform_edt(~have[::k, ::k], return_distances=False, return_indices=True)
    r = np.repeat(np.repeat(ii[0] * k, k, 0), k, 1)[:a.shape[0], :a.shape[1]]
    c = np.repeat(np.repeat(ii[1] * k, k, 0), k, 1)[:a.shape[0], :a.shape[1]]
    out = a[r, c]
    out[have] = a[have]
    return out


def unit(d: Path, folder: str, L: int, I: int, J: int, keys: set) -> np.ndarray:
    """4 x 4 tiles as one RGBA image, rows from the north, with the apron"""
    a = np.zeros((U, U, 4), np.uint8)
    have = np.zeros((U, U), bool)
    ext = ".avif" if folder == "c" else ".webp"
    for tj in range(4):
        for ti in range(4):
            k = f"{4 * I + ti}_{4 * J + 3 - tj}"
            if k not in keys:
                continue
            t = np.asarray(Image.open(d / folder / str(L) / f"{k}{ext}").convert("RGBA"))
            r0, c0 = tj * 256 + A - 1, ti * 256 + A - 1
            # the outer ring of a tile repeats its neighbours: inside the unit the neighbour itself wins
            rs, cs = (0 if tj == 0 else 1), (0 if ti == 0 else 1)
            re_, ce = (258 if tj == 3 else 257), (258 if ti == 3 else 257)
            a[r0 + rs:r0 + re_, c0 + cs:c0 + ce] = t[rs:re_, cs:ce]
            have[r0 + rs:r0 + re_, c0 + cs:c0 + ce] = True
    n = U - 1
    a[0], a[n], have[0], have[n] = a[1], a[n - 1], have[1], have[n - 1]
    a[:, 0], a[:, n], have[:, 0], have[:, n] = a[:, 1], a[:, n - 1], have[:, 1], have[:, n - 1]
    return _fill(a, have)


M = 48                                  # what the water's wide mean sees past a unit's edge (px)
_K: dict = {}


def surround(d: Path, L: int, I: int, J: int, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The unit x with M px of its neighbours all round, and where there is a photo. Smoothed on its own, each unit's
    water ended in its own mean: steps of 7-13 levels along the unit borders, large faint squares on the bay."""
    if d not in _K:
        _K[d] = {int(q): set(ks) for q, ks in json.loads((d / "manifest.json").read_text())["layers"]["colour"]["tiles"].items()}
    ks, n = _K[d].get(L, set()), U + 2 * M
    a, have = np.zeros((n, n, 4), np.uint8), np.zeros((n, n), bool)
    for tj in range(-1, 5):
        for ti in range(-1, 5):
            k = f"{4 * I + ti}_{4 * J + 3 - tj}"
            if (0 <= tj < 4 and 0 <= ti < 4) or k not in ks:
                continue
            t = np.asarray(Image.open(d / "c" / str(L) / f"{k}.avif").convert("RGBA"))[1:257, 1:257]
            r0, c0 = tj * 256 + A + M, ti * 256 + A + M
            rs, cs, re_, ce = max(0, -r0), max(0, -c0), min(256, n - r0), min(256, n - c0)
            a[r0 + rs:r0 + re_, c0 + cs:c0 + ce] = t[rs:re_, cs:ce]
            have[r0 + rs:r0 + re_, c0 + cs:c0 + ce] = True
    a[M + A:-M - A, M + A:-M - A] = x[A:-A, A:-A]
    have[M + A:-M - A, M + A:-M - A] = True
    ap = np.zeros((n, n), bool)
    ap[M:-M, M:-M] = True
    ap &= ~have
    a[ap] = np.pad(x, ((M, M), (M, M), (0, 0)))[ap]              # the edge of the photo: the unit's own apron
    return a, have | ap


def smooth_hidden(a: np.ndarray, w: np.ndarray, sigma: float) -> np.ndarray:
    """replace the colour by a wide mean where w (0..1) says nothing shows it"""
    from scipy import ndimage
    if w.max() < 0.05:
        return a
    s = 4                                       # the mean varies slowly: a quarter-size blur is the same to the eye
    h = a.shape[0] // s * s
    f = a[:h, :h, :3].reshape(h // s, s, h // s, s, 3).mean((1, 3))
    g = w[:h, :h].reshape(h // s, s, h // s, s).mean((1, 3))
    den = np.maximum(ndimage.gaussian_filter(g, sigma / s), 1e-3)
    sm = np.stack([ndimage.gaussian_filter(f[..., c] * g, sigma / s) / den for c in range(3)], -1)
    sm = np.stack([ndimage.zoom(sm[..., c], a.shape[0] / (h // s), order=1, mode="nearest", grid_mode=True) for c in range(3)], -1)
    out = a.copy()
    t = w[..., None]
    out[..., :3] = np.clip(a[..., :3] * (1 - t) + sm * t + 0.5, 0, 255).astype(np.uint8)
    return out


def canopy_weight(d: Path, i: int, j: int, n: int) -> np.ndarray | None:
    """1 where the level-11 material weights say closed forest for 2.5 m around, over an n px unit"""
    from scipy import ndimage
    p = d / "m" / "11" / f"{i}_{j}.webp"
    if not p.exists():
        return None
    f = np.asarray(Image.open(p).convert("RGBA"))[..., 3].astype(np.float32) / 255
    f = ndimage.minimum_filter(f, 5)
    at = (np.arange(n) - A + 0.5) * 256 / (n - 2 * A) + 0.5
    w = ndimage.map_coordinates(f, np.meshgrid(at, at, indexing="ij"), order=1, mode="nearest")
    t = np.clip((w - 0.86) / 0.11, 0, 1)
    return t * t * (3 - 2 * t)


def crown_weight(d: Path, root: float, L: int, I: int, J: int) -> np.ndarray | None:
    """1 under the closed canopy of the trees the sim draws: their own crowns, gaps under 2.5 m closed, 1.5 m in from
    the edge. The photo's forest class (canopy_weight) wavers with every shaded crown and misses most of it."""
    from scipy import ndimage
    S = root / 2 ** (L - 2)                      # unit side (m)
    x0, y1 = -root / 2 + I * S, -root / 2 + (J + 1) * S
    px, B = 0.625, 8.0                           # working cell and margin (m): crowns reach in from outside
    n = int(round((S + 2 * B) / px))
    s9, sh = root / 512, L - 2 - 9
    im = Image.new("L", (n, n), 0)
    dr = ImageDraw.Draw(im)
    some = False
    for i, j in {((I + di) >> sh, (J + dj) >> sh) for di in (-1, 0, 1) for dj in (-1, 0, 1)}:
        p = d / "t" / f"{i}_{j}.bin"
        if not p.exists():
            continue
        t = np.frombuffer(p.read_bytes(), TREE, offset=4)
        x = -root / 2 + i * s9 + t["x"] / 50 - x0 + B
        y = y1 + B - (-root / 2 + j * s9 + t["y"] / 50)
        r = (t["rn"].astype(np.float32) + t["re"] + t["rs"] + t["rw"]) / 40
        ok = (x > -B) & (x < S + 3 * B) & (y > -B) & (y < S + 3 * B) & (t["h"] >= 16) & (r > 1.2)      # 4 m and up
        for u, v, q in zip(x[ok] / px, y[ok] / px, r[ok] / px):
            dr.ellipse((u - q, v - q, u + q, v + q), fill=1)
            some = True
    if not some:
        return None
    a = np.pad(np.asarray(im, bool), 4, mode="edge")
    a = ndimage.distance_transform_edt(~a) <= 1.25 / px                       # close gaps narrower than 2.5 m ...
    holes, nh = ndimage.label(~a)                                             # ... and enclosed ones under 50 m2
    if nh:
        a |= (np.bincount(holes.ravel()) < 50 / px ** 2)[holes]
    w = np.clip((ndimage.distance_transform_edt(a)[4:-4, 4:-4] * px - 1.25 - 1.0) / 1.0, 0, 1)      # ... and step in
    if w.max() <= 0:
        return None
    at = ((np.arange(U) - A + 0.5) * S / 1024 + B) / px - 0.5
    return ndimage.map_coordinates(w.astype(np.float32), np.meshgrid(at, at, indexing="ij"), order=1, mode="nearest")


def ring_of(b) -> np.ndarray:
    if not isinstance(b, list):
        return np.asarray(b["o"], float).reshape(-1, 2)
    s = b[8:]
    if s[0] == 0:
        _, cx, cy, hl, hw, a = s[:6]
        c, n = np.cos(a), np.sin(a)
        return np.array([[cx + u * hl * c - v * hw * n, cy + u * hl * n + v * hw * c] for u, v in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
    return np.asarray(s[1:], float).reshape(-1, 2)


_B: dict = {}


def roof_weight(d: Path, root: float, L: int, I: int, J: int) -> np.ndarray | None:
    """1 inside drawn buildings, 0.6 m in from the walls"""
    from scipy import ndimage
    S = root / 2 ** (L - 2)                      # unit side (m)
    x0, y1 = -root / 2 + I * S, -root / 2 + (J + 1) * S
    s = L - 2 - 9
    polys = []
    for i, j in {((I + di) >> s, (J + dj) >> s) for di in (-1, 0, 1) for dj in (-1, 0, 1)}:
        k = f"{i}_{j}"
        if k not in _B:
            p = d / "b" / f"{k}.json"
            if len(_B) > 40:
                _B.clear()
            _B[k] = [ring_of(b) for b in json.loads(p.read_text())["b"]] if p.exists() else []
        for r in _B[k]:
            if r[:, 0].max() > x0 and r[:, 0].min() < x0 + S and r[:, 1].max() > y1 - S and r[:, 1].min() < y1:
                polys.append(r)
    if not polys:
        return None
    im = Image.new("L", (U, U), 0)
    dr = ImageDraw.Draw(im)
    px = S / 1024
    for r in polys:
        dr.polygon([((x - x0) / px + A, (y1 - y) / px + A) for x, y in r], fill=1)
    m = ndimage.binary_erosion(np.asarray(im) > 0, iterations=max(1, round(0.6 / px)))
    return ndimage.uniform_filter(m.astype(np.float32), 3) if m.any() else None


_WT: dict = {}


def water_types(d: Path, half_unit: tuple, n: int) -> np.ndarray | None:
    """The water stage's type (0 none, 1-6 water, 7 veto) on an n px unit; half_unit: (x0, y1, px)"""
    if d not in _WT:
        m = json.loads((d / "manifest.json").read_text()).get("water_info")
        _WT[d] = (np.asarray(Image.open(d / m["file"]).convert("RGBA"))[..., 0], m["half_m"], m["px_m"]) if m and (d / m["file"]).exists() else None
    if _WT[d] is None:
        return None
    t, half, px = _WT[d]
    x0, y1, p = half_unit
    at = (np.arange(n) - A + 0.5) * p
    c, r = np.floor((x0 + at + half) / px).astype(int), np.floor((half - (y1 - at)) / px).astype(int)
    ok = ((r >= 0) & (r < len(t)))[:, None] & ((c >= 0) & (c < len(t)))[None, :]
    return np.where(ok, t[np.clip(r, 0, len(t) - 1)][:, np.clip(c, 0, len(t) - 1)], 1)     # outside the square: as the photo says


_WN: dict = {}


def open_water(d: Path, x0: float, y1: float, p: float, n: int, inset: bool = True) -> np.ndarray | None:
    """0..1 on an n px unit: mapped open water (NHD), one raster pixel in from its shore. The runtime draws water
    there whatever the photo shows (world.wgsl wmask), so sun glint and waves in the photo are never seen: on pax a
    strip of glint over the bay took a third of the photo's bytes."""
    from scipy import ndimage
    if (d, inset) not in _WN:
        m = json.loads((d / "manifest.json").read_text()).get("water_info") or {}
        f = d / (m.get("nhd_file") or "-")
        _WN[d, inset] = (ndimage.minimum_filter(np.asarray(Image.open(f).convert("L")), 5 if inset else 1), m["half_m"], m["nhd_px_m"]) if f.exists() else None
    if _WN[d, inset] is None:
        return None
    t, half, px = _WN[d, inset]
    at = (np.arange(n) - A + 0.5) * p
    c, r = (x0 + at + half) / px - 0.5, (half - (y1 - at)) / px - 0.5
    if r[-1] < 0 or c[-1] < 0 or r[0] > len(t) or c[0] > len(t):
        return None
    w = ndimage.map_coordinates(t, np.meshgrid(r, c, indexing="ij"), order=1, mode="constant", output=np.float32) / 255
    return np.clip((w - 0.9) * 10, 0, 1) if inset else np.clip(w * 2 - 0.5, 0, 1)


_WC: dict = {}


def water_colour(d: Path, root: float) -> tuple | None:
    """The colour of mapped open water, 10 m cells over the water raster: from water well off the shore (nearer in,
    the satellite's 30 m pixels are half land and turn it brown), without wakes, boats and glint, carried in to the
    banks. One map for every level and unit."""
    from scipy import ndimage
    if d not in _WC:
        _WC[d] = None
        m = json.loads((d / "manifest.json").read_text())
        wi = m.get("water_info") or {}
        ks = set(m["layers"]["colour"]["tiles"].get("8", []))
        f = d / (wi.get("nhd_file") or "-")
        if ks and f.exists():
            half, px = wi["half_m"], root / 2 ** 8 / 256
            n = int(np.ceil(half / px)) * 2
            h2 = n * px / 2
            W = np.asarray(Image.open(f).convert("L"))
            at = np.clip(((np.arange(n) + 0.5) * px - h2 + half) / wi["nhd_px_m"], 0, len(W) - 1).astype(int)
            wet = W[at][:, at] > 200
            c = np.zeros((n, n, 3), np.float32)
            have = np.zeros((n, n), bool)
            # tile grid aligned to the raster: both are centred on the origin in whole cells
            for k in ks:
                i, j = map(int, k.split("_"))
                c0, r0 = int(round((i * 256 * px - root / 2 + h2) / px)), int(round((h2 - ((j + 1) * 256 * px - root / 2)) / px))
                a, b, e, g = max(0, r0), min(n, r0 + 256), max(0, c0), min(n, c0 + 256)
                if a >= b or e >= g:
                    continue
                t = np.asarray(Image.open(d / "c" / "8" / f"{k}.avif").convert("RGB"))[1:257, 1:257]
                c[a:b, e:g] = t[a - r0:b - r0, e - c0:g - c0]
                have[a:b, e:g] = True
            wet &= have
            if wet.sum() > 50:
                off = ndimage.distance_transform_edt(wet) * px
                lum = c.mean(-1)
                low = ndimage.percentile_filter(np.where(wet, lum, 255.0), 25, size=9)
                lab, nl = ndimage.label(wet)                  # bodies wider than 120 m: a dock or a pool keeps its photo
                big = np.concatenate([[False], ndimage.maximum(off, lab, np.arange(1, nl + 1)) >= 60])[lab]
                g = np.where(big, np.clip((off - 15) / 235, 0, 1) ** 4 + 1e-6, 0) * np.exp(-(np.maximum(lum - low - 3, 0) / 5) ** 2)
                num, den = np.zeros_like(c), np.zeros_like(lum)
                for sg, k in ((12, 1.0), (30, 1e-3)):         # 120 m; where that finds nothing, 300 m
                    num += k * np.stack([ndimage.gaussian_filter(c[..., q] * g, sg) for q in range(3)], -1)
                    den += k * ndimage.gaussian_filter(g, sg)
                _WC[d] = (num / np.maximum(den, 1e-12)[..., None], ndimage.uniform_filter(ndimage.binary_dilation(big, iterations=2).astype(np.float32), 3), h2, px)
    return _WC[d]


def job_colour(a) -> tuple[str, bytes]:
    d, L, I, J, keys, q, root = a
    d = Path(d)
    x = unit(d, "c", L, I, J, keys)
    S = root / 2 ** (L - 2)
    roof = roof_weight(d, root, L, I, J) if L >= 11 else None
    ow = open_water(d, -root / 2 + I * S, -root / 2 + (J + 1) * S, S / 1024, U) if L >= 9 else None
    if x[..., 3].max() > 0 or ow is not None and ow.max() > 0:
        y, have = surround(d, L, I, J, x)
        p, n = S / 1024, U + 2 * M
        at = (-root / 2 + I * S - M * p, -root / 2 + (J + 1) * S + M * p)
        ow = open_water(d, *at, p, n) if L >= 9 else None
        al = y[..., 3].astype(np.float32)
        t = water_types(d, (*at, p), n) if L >= 9 else None
        if t is not None:
            al[t == 7] = 0                                 # dark pavement and shade the photo took for water
        if roof is not None:
            al[M:-M, M:-M] *= 1 - roof
        if ow is not None:
            al = np.maximum(al, ow * 255)                  # glint speckles the photo's own water mask: solid there
        # the runtime shades water itself and takes only a tint from the photo: no bits for waves and glint there. The
        # shore band keeps the photo
        w = np.clip((al / 255 - 0.5) * 4, 0, 1)
        if t is not None:
            w *= (t > 0) & (t < 7)
        if ow is not None:
            w = np.maximum(w, ow)
        y[..., 3] = al.astype(np.uint8)
        x = smooth_hidden(y, w * have, 12)[M:-M, M:-M].copy()
        wc = water_colour(d, root) if ow is not None and ow[M:-M, M:-M].max() > 0 else None
        if wc is not None:
            from scipy import ndimage
            mp, ok, h2, cell = wc
            at2 = (np.arange(U) - A + 0.5) * p
            g = np.meshgrid((h2 - (at[1] - M * p - at2)) / cell - 0.5, (at[0] + M * p + at2 + h2) / cell - 0.5, indexing="ij")
            # the shore band too, where the photo and the map both say water: it was a pale halo round every pier
            band = open_water(d, at[0] + M * p, at[1] - M * p, p, U, inset=False)
            k = (np.maximum(ow, w)[M:-M, M:-M] * np.maximum(ow[M:-M, M:-M], band) * ndimage.map_coordinates(ok.astype(np.float32), g, order=1, mode="nearest"))[..., None]
            v = np.stack([ndimage.map_coordinates(mp[..., c], g, order=1, mode="nearest") for c in range(3)], -1)
            x[..., :3] = np.clip(x[..., :3] * (1 - k) + v * k + 0.5, 0, 255).astype(np.uint8)
    if L >= 12:
        w = canopy_weight(d, I, J, U) if L == 13 else None
        cw = crown_weight(d, root, L, I, J) if L == 13 else None
        if cw is not None:
            w = cw if w is None else np.maximum(w, cw)
        if w is not None:
            x = smooth_hidden(x, w, 12)
        if roof is not None:
            x = smooth_hidden(x, roof, 12)
    if x[..., 3].max() < 8:
        x = x[..., :3]
    else:
        x[..., 3] = 255 - x[..., 3]
    return f"c{L}/{I}_{J}", avif(x, q, "4:2:0")


def job_mask(a) -> tuple[str, bytes]:
    d, L, I, J, keys, root = a
    d = Path(d)
    x = unit(d, "m", L, I, J, keys)
    S = root / 2 ** (L - 2)
    ow = open_water(d, -root / 2 + I * S, -root / 2 + (J + 1) * S, S / 1024, U) if L >= 9 else None
    if ow is not None:                                     # glint on the bay read as asphalt and a quarter forest
        x = (x * (1 - ow[..., None]) + 0.5).astype(np.uint8)
    cw = crown_weight(d, root, L, I, J) if L == 11 else None
    if cw is not None:                                     # one canopy, one class mix: not every crown's own shade
        al = smooth_hidden(np.repeat(x[..., 3:], 3, 2), cw, 8)
        x = smooth_hidden(x, cw, 8)
        x[..., 3] = al[..., 0]
    return f"m{L}/{I}_{J}", avif(x, Q_MASK, "4:4:4")


def units(tiles) -> dict:
    out: dict = {}
    for k in tiles:
        i, j = map(int, k.split("_"))
        out.setdefault((i >> 2, j >> 2), set()).add(k)
    return out


def derivable(fine, coarse) -> set:
    """coarse tiles whose four children all exist (made from them at load)"""
    f = set(fine)
    out = set()
    for k in coarse:
        i, j = map(int, k.split("_"))
        if all(f"{2 * i + a}_{2 * j + b}" in f for a in (0, 1) for b in (0, 1)):
            out.add(k)
    return out


def pack(slug: str, q13: int | None = None, jobs: int = 6, out: Path | None = None) -> dict:
    d = reg.region_dir(slug)
    m = reg.load(slug)
    if m.get("coarse_only"):
        raise SystemExit("not a baked region")
    root = m["root"]
    t0 = time.time()
    lay = m["layers"]
    dst = out or d
    dst.mkdir(parents=True, exist_ok=True)
    tmp = dst / "pack.bin.part"
    qs = dict(Q_COLOUR)
    if q13:
        qs[13] = q13
        qs[12] = q13 + 2
    entries: dict = {}
    by: dict = {}
    secs: dict = {}
    pos = 0
    done_paths: set = set()
    with open(tmp, "wb") as f, ProcessPoolExecutor(jobs) as ex:
        def add(key: str, data: bytes, coding: int = RAW, group: str | None = None) -> None:
            nonlocal pos
            entries[key] = [pos, len(data), coding] if coding else [pos, len(data)]
            f.write(data)
            pos += len(data)
            g = group or key.split("/")[0]
            by[g] = by.get(g, 0) + len(data)

        for name, folder, job in (("colour", "c", job_colour), ("mask", "m", job_mask)):
            if name not in lay:
                continue
            t = time.time()
            tiles = {int(L): set(ks) for L, ks in lay[name]["tiles"].items() if ks}
            drop: dict = {}
            for fine, coarse in ((13, 12), (11, 10)):
                if fine in tiles and coarse in tiles:
                    drop[coarse] = derivable(tiles[fine], tiles[coarse])
            todo = []
            for L in sorted(tiles, reverse=True):
                if L < 4:
                    continue
                keep = tiles[L] - drop.get(L, set())
                for (I, J), ks in sorted(units(keep).items()):
                    ks = {k for k in tiles[L] if k in ks} if L not in drop else ks
                    todo.append((str(d), L, I, J, frozenset(ks), qs.get(L, Q_FAR), root) if folder == "c" else (str(d), L, I, J, frozenset(ks), root))
                done_paths |= {f"{folder}/{L}/{k}{lay[name]['ext']}" for k in tiles[L]}
            for key, data in ex.map(job, todo, chunksize=2):
                add(key, data)
            secs[folder] = round(time.time() - t)

        # heights and tree lists: src/codec.ts under node, a few processes side by side
        t = time.time()
        w = _fsp.CACHE / slug / "pack_tmp"
        shutil.rmtree(w, ignore_errors=True)
        w.mkdir(parents=True)
        hj, tj = [], []
        hs = m["height_scale"]
        for L, ks in ((int(a), b) for a, b in lay["height"]["tiles"].items()):
            if L < 4 or not ks:
                continue
            for (I, J), kk in sorted(units(ks).items()):
                hj.append({"out": str(w / f"h{L}_{I}_{J}"), "step": H_STEP[L] / hs,
                           "tiles": [[str(d / "h" / str(L) / f"{k}.h16z"), int(k.split("_")[0]) - 4 * I, 4 * J + 3 - int(k.split("_")[1])] for k in sorted(kk)]})
            done_paths |= {f"h/{L}/{k}.h16z" for k in ks}
        for name, folder in (("trees", "t"), ("understory", "u")):
            for k in lay.get(name, {}).get("tiles", []):
                tj.append({"in": str(d / folder / f"{k}.bin"), "out": str(w / f"{folder}_{k}")})
                done_paths.add(f"{folder}/{k}.bin")
        alljobs = [("h", x) for x in hj] + [("t", x) for x in tj]

        def node(part):
            r = subprocess.run(["node", str(_fsp.ROOT_DIR / "tools" / "pack_codec.ts")], input=json.dumps(
                {"h": [x for k, x in part if k == "h"], "t": [x for k, x in part if k == "t"]}), capture_output=True, text=True)
            if r.returncode:
                raise RuntimeError(r.stderr[-1500:])
            return [json.loads(x) for x in r.stdout.splitlines()]
        with ThreadPoolExecutor(jobs) as tx:
            res = [y for x in tx.map(node, [alljobs[k::jobs] for k in range(jobs)]) for y in x]
        worst = max((x.get("max", 0) for x in res if "/h11_" in x["out"]), default=0) * hs
        for _, x in alljobs:
            n = Path(x["out"]).name
            data = Path(x["out"]).read_bytes()
            if n[0] == "h":
                L, I, J = n[1:].split("_")
                add(f"h{L}/{I}_{J}", data)
            else:
                add(f"{n[0]}/{n[2:]}.bin", data, TREES)
        shutil.rmtree(w)
        secs["h,t"] = round(time.time() - t)

        # everything else in the tile folders, as it is (json gzipped)
        for p in sorted(set(reg.tile_paths({k: v for k, v in m.items() if k not in ("pack", "files_extra")})) - done_paths):   # the tiles, not an earlier pack
            data = (d / p).read_bytes()
            if p.endswith(".json"):
                add(p, gzip.compress(data, 9, mtime=0), GZ)
            else:
                add(p, data)
    idx = {"version": VERSION, "apron": A, "files": entries}
    (dst / "pack.json").write_text(json.dumps(idx, separators=(",", ":")))
    tmp.replace(dst / "pack.bin")
    info = {"version": VERSION, "bytes": pos, "by": {k: v for k, v in sorted(by.items())}, "height_worst_m": round(worst, 3),
            "q": {str(k): v for k, v in qs.items()}, "tools": reg.git_rev(), "seconds": round(time.time() - t0), "stage_seconds": secs}
    if out is None:
        store(slug)
        m = reg.load(slug)
        m["pack"] = info
        m["sealed"] = False
        reg.save(slug, m)
    return info


def store(slug: str) -> None:
    """Move the working tiles out of the region (to cache/<slug>/tiles), leaving links."""
    d = reg.region_dir(slug)
    w = _fsp.CACHE / slug / "tiles"
    w.mkdir(parents=True, exist_ok=True)
    for n in FOLDERS:
        p = d / n
        if p.is_symlink() or not p.exists():
            continue
        if (w / n).exists():
            os.rename(w / n, w / f"{n}.old-{int(time.time())}")   # tiles of an earlier build of this region
        shutil.move(str(p), str(w / n))
        p.symlink_to(os.path.relpath(w / n, d))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("slug")
    ap.add_argument("--q13", type=int)
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--out", help="write pack.bin and pack.json there and leave the region alone")
    a = ap.parse_args()
    i = pack(a.slug, a.q13, a.jobs, Path(a.out) if a.out else None)
    print(json.dumps(i, indent=1))


if __name__ == "__main__":
    main()
