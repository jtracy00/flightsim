"""Procedural tree meshes (vendored from the UE pipeline; outputs go straight into public/assets/trees): branch geometry + individual leaves (or needle tufts), one atlas.

Everything is generated here, offline: no external textures.

Textures (2048x1024, colour+alpha and a DirectX normal map with the same layout):
  left half   leaves: a 4x4 grid of 256 px leaves drawn from shape functions (oak, tulip-poplar,
              sweetgum/maple, elliptic), each with petiole, midrib, secondary veins, colour
              gradients and mottling; the normal map carries vein grooves and blade puckering.
              Pines get a 2x2 grid of needle-fascicle tufts instead.
  right half  bark: tileable furrowed plates (oak-like grey-brown or pine-like red-brown plates).

Geometry: space colonization grows the limbs (Runions et al. 2007, pipe-model radii). Each twig tip
carries short shoots, and every leaf is its own small mesh (8 triangles hugging the leaf outline,
folded along the midrib and arching), placed by phyllotaxis and turned toward the light. Vertex
normals blend the leaf's own facing with the crown's outward direction, so crowns read as soft
masses from altitude while individual leaves still catch light up close.

    tools/.venv/bin/python tools/make_trees.py [--only a,b]

Outputs in public/assets/trees (LOD0 .glb is not written: the web app never loads it): tree_*.glb, shrub_*.glb, leaf5_{hardwood,pine}.png,
leaf5_{hardwood,pine}_n.png, trees.json (measured size + crown geometry per variant).
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

OUT = Path(__file__).resolve().parents[1] / "public" / "assets" / "trees"
AW = 2048                    # atlas width; left half foliage, right half bark
HW_AH, PINE_AH = 2048, 1024  # atlas heights (hardwood: leaf grid on top, leaf-spray cards below)
CELL = 256                   # leaf cell (px): 4 x 4 grid in the top-left 1024 x 1024
SPRAY, SPRAY_M = 512, 0.6    # leaf-spray card cell (px) and its size on the tree (m), for the LOD cards
MARGIN = 0.04                # leaf base/tip inset in a cell, fraction of the cell
LEAF_ROWS = {"oak": 0, "tulip": 1, "palmate": 2, "elliptic": 3}
LEAF_MEAN = np.array([64.0, 82.0, 50.0])   # sRGB mean leaf colour: real summer leaves, blue/green ~0.5 in linear light incl. sheen
NEEDLE_MEAN = np.array([62.0, 76.0, 46.0])


# ================================================================ texture helpers
def _noise(rng, shape, sigma, wrap=False):
    n = ndimage.gaussian_filter(rng.normal(0, 1, shape), sigma, mode="wrap" if wrap else "reflect")
    return (n - n.mean()) / (n.std() + 1e-9)


def _normal_from_height(h, strength):
    """DirectX (UE) tangent-space normal map from a height field (rows go down the image = +V)."""
    gy, gx = np.gradient(h)
    n = np.dstack([-gx * strength, -gy * strength, np.ones_like(h)])
    n /= np.linalg.norm(n, axis=2, keepdims=True)
    return np.clip((n * 0.5 + 0.5) * 255, 0, 255).astype(np.uint8)


def _bleed(rgb, alpha):
    """Copy the nearest opaque colour into transparent texels so mip-mapped edges keep the leaf colour."""
    m = alpha > 0
    if m.any() and not m.all():
        idx = ndimage.distance_transform_edt(~m, return_distances=False, return_indices=True)
        rgb = rgb[idx[0], idx[1]]
    return rgb


# ================================================================ leaves
def leaf_field(kind, rng, S):
    """Leaf on an S x S grid. Returns (inside mask, vein strength 0..1, blade coordinate s 0..1 base->tip,
    across coordinate x in leaf lengths). Base at the bottom, tip at the top."""
    L = S * (1 - 2 * MARGIN)
    rows, cols = np.mgrid[0:S, 0:S].astype(np.float32) + 0.5
    t = (S * (1 - MARGIN) - rows) / L               # 0 base of petiole .. 1 tip
    x = (cols - S / 2) / L
    ax = np.abs(x)
    tp = {"oak": 0.07, "tulip": 0.16, "palmate": 0.0, "elliptic": 0.08}[kind] * rng.uniform(0.8, 1.2)
    s = (t - tp) / (1 - tp)
    wj = rng.uniform(0.88, 1.12)                    # per-variant width
    ph = rng.uniform(-0.12, 0.12)                   # per-variant lobe phase
    bend = rng.uniform(-0.04, 0.04)                 # slight asymmetric curl of the midrib
    xm = x - bend * np.clip(s, 0, 1) ** 2
    axm = np.abs(xm)
    veins = np.zeros_like(x)

    if kind == "palmate":                           # sweetgum / maple: 5 pointed lobes from one point
        yc, R = 0.5, 0.5 * wj ** 0.3
        dy, dx = t - yc, x
        r = np.hypot(dx, dy) / R
        th = np.arctan2(dy, dx) - np.pi / 2
        lobe = 0.5 + 0.5 * np.cos(5 * th)
        edge = 0.42 + 0.58 * lobe ** (1.5 + ph * 3)
        edge *= 1 - 0.035 * np.abs(((th * 60 / np.pi) % 2) - 1)            # fine serration
        blade = r <= edge
        pet = (np.abs(x) < 0.008) & (t >= 0) & (t < yc)
        inside = blade | pet
        dth = np.abs(((th * 5 / (2 * np.pi) + 0.5) % 1) - 0.5) * (2 * np.pi / 5)   # angle to nearest lobe axis
        prim = np.exp(-((dth * r * R) / 0.006) ** 2) * (r < edge * 0.95)
        sec_ang = ((th * 5 / (2 * np.pi)) % 1)                              # secondaries off each primary
        sec = np.exp(-(np.abs(((r * 7 - sec_ang * 2) % 1) - 0.5) / 0.05) ** 2) * 0.35 * (r > 0.15)
        veins = np.maximum(prim, sec * (r < edge * 0.9))
        s = np.clip(r, 0, 1)
        return inside, veins, s, x

    if kind == "oak":                               # white-oak-like rounded lobes
        env = 0.33 * wj * np.clip(np.sin(np.pi * np.clip(s, 0, 1) ** 0.8), 0, 1) ** 0.65
        lobe = 0.5 + 0.5 * np.cos(2 * np.pi * (3.6 * s + ph + 0.25))
        W = env * (0.52 + 0.48 * lobe ** 0.55)
        nsec = 3.6
    elif kind == "tulip":                           # tulip poplar: squarish, two side lobes, notched top
        W = 0.44 * wj * np.clip(s / 0.22, 0, 1) ** 0.6
        W = W * (1 - 0.28 * np.exp(-((s - 0.58 - ph * 0.3) / 0.075) ** 2))
        top = 0.9 + 0.1 * np.clip(axm / (0.44 * wj), 0, 1) ** 0.8          # shallow notch, truncated tip
        W = np.where(s > top, -1, W)
        nsec = 4.5
    else:                                           # elliptic, serrate (cherry / beech / birch-like)
        W = 0.24 * wj * np.clip(np.sin(np.pi * np.clip(s, 0, 1) ** 0.9), 0, 1) ** 0.8
        W = W * (1 - 0.06 * np.abs((s * 26 % 1) - 0.5) * 2)
        nsec = 9.0
    blade = (s >= 0) & (s <= 1) & (axm <= W)
    pet = (t >= 0) & (s < 0.02) & (np.abs(x) < 0.009)
    inside = blade | pet
    Wsafe = np.maximum(W, 1e-3)
    mid = np.exp(-(axm / (0.005 + 0.006 * (1 - np.clip(s, 0, 1)))) ** 2)
    ph2 = (s - 0.9 * axm) * nsec + ph
    sec = np.exp(-((np.abs((ph2 % 1) - 0.5) - 0.5) / 0.035) ** 2) * np.clip(1 - axm / Wsafe, 0, 1) ** 0.6
    veins = np.maximum(mid, 0.55 * sec)
    return inside, veins, np.clip(s, 0, 1), x


def leaf_cell(kind, rng):
    """One leaf: RGBA (sRGB) and normal map, CELL x CELL, plus its half-width profile for the mesh hull."""
    SS = CELL * 2
    inside, veins, s, x = leaf_field(kind, rng, SS)
    # 2x supersampled alpha and fields
    def down(a):
        return a.reshape(CELL, 2, CELL, 2).mean((1, 3))
    alpha = down(inside.astype(np.float32))
    v = down(veins)
    s_ = down(s)
    # Colour: deep green upper surface, lighter toward the base and along the veins, darker rim,
    # mottling at two scales, rare yellowing.
    hue = rng.uniform(-1, 1)
    base = np.array([50, 68, 24], np.float32) * rng.uniform(0.85, 1.12) + np.array([6, 2, -4]) * hue
    mott = _noise(rng, (CELL, CELL), 6) * 0.07 + _noise(rng, (CELL, CELL), 1.5) * 0.04
    shade = 1 + 0.12 * (1 - s_) + mott
    rgb = base[None, None, :] * shade[..., None]
    rgb = rgb + v[..., None] * np.array([34, 30, 6], np.float32)                  # pale veins
    rim = ndimage.distance_transform_edt(alpha > 0.5)
    rgb *= (0.86 + 0.14 * np.clip(rim / 4, 0, 1))[..., None]
    if rng.random() < 0.35:                                                         # a sun-yellowed patch
        sp = np.clip(_noise(rng, (CELL, CELL), 14) - 1.2, 0, 1)
        rgb = rgb * (1 - sp[..., None] * 0.4) + sp[..., None] * 0.4 * np.array([110, 104, 34])
    pet = (alpha > 0) & (np.abs(down(x)) < 0.012) & (s_ < 0.03)
    rgb[pet] = [78, 72, 34]
    rgb = np.clip(rgb, 0, 255)
    a8 = (alpha * 255).astype(np.uint8)
    # Height: veins are grooves on the upper surface; the blade puckers between them.
    h = -1.2 * ndimage.gaussian_filter(v, 0.8) + 0.25 * _noise(rng, (CELL, CELL), 2.5)
    nrm = _normal_from_height(h, 2.2)
    rgb = _bleed(rgb.astype(np.uint8), a8)
    nrm = _bleed(nrm, a8)
    # Half-width profile (in leaf lengths) along the leaf, for a tight mesh hull.
    Lpx = CELL * (1 - 2 * MARGIN)
    rows = np.arange(CELL)
    tt = (CELL * (1 - MARGIN) - (rows + 0.5)) / Lpx
    cols = np.abs(np.arange(CELL) + 0.5 - CELL / 2) / Lpx
    prof = np.array([cols[a8[r] > 20].max() if (a8[r] > 20).any() else 0.0 for r in rows])
    return rgb, a8, nrm, (tt, prof)


def leaf_hull(profile, stations=(0.0, 0.45, 1.0)):
    """Conservative piecewise-linear hull: each station's half-width is the profile maximum over the
    neighbouring segments, so the hull always contains the leaf."""
    tt, prof = profile
    hw = []
    for i, t in enumerate(stations):
        lo = stations[i - 1] if i else t
        hi = stations[i + 1] if i + 1 < len(stations) else t
        m = (tt >= lo - 0.02) & (tt <= hi + 0.02)
        hw.append(float(prof[m].max()) + 2.0 / CELL if m.any() else 0.01)
    return list(stations), hw


# ================================================================ needles
def needle_cell(rng, S=512):
    """A loblolly shoot: a twig with needle fascicles (3 needles, 15-23 cm) bristling forward, tip burst."""
    SS = S * 2
    img = Image.new("RGBA", (SS, SS), (0, 0, 0, 0))
    nimg = Image.new("RGB", (SS, SS), (128, 128, 255))
    d, dn = ImageDraw.Draw(img), ImageDraw.Draw(nimg)
    x0, y0 = SS * 0.5 + rng.uniform(-0.05, 0.05) * SS, SS * 0.98
    ang = math.radians(-90 + rng.uniform(-10, 10))
    tl = SS * rng.uniform(0.5, 0.62)
    x1, y1 = x0 + math.cos(ang) * tl, y0 + math.sin(ang) * tl
    px_m = SS / 0.55                                     # cell spans 0.55 m
    fas = []
    for k in range(70):
        f = rng.uniform(0.15, 1.0) ** 0.7
        px, py = x0 + (x1 - x0) * f, y0 + (y1 - y0) * f
        for _ in range(3):
            spread = math.radians(rng.uniform(15, 60) * (1.2 - 0.5 * f)) * rng.choice([-1, 1])
            a = ang + spread
            L = px_m * rng.uniform(0.15, 0.22) * abs(math.cos(rng.uniform(0, 1.1)))   # foreshortened
            fas.append((px, py, a, L))
    for _ in range(45):                                   # tip burst
        a = ang + rng.normal(0, 0.55)
        fas.append((x1, y1, a, px_m * rng.uniform(0.13, 0.2)))
    fas.sort(key=lambda q: rng.random())
    d.line((x0, y0, x1, y1), fill=(84, 64, 44, 255), width=9)
    for px, py, a, L in fas:
        ex, ey = px + math.cos(a) * L, py + math.sin(a) * L
        k = rng.uniform(0.8, 1.2)
        c0 = (int(40 * k), int(56 * k), int(26 * k), 255)
        c1 = (int(78 * k), int(92 * k), int(38 * k), 255)
        steps = 4
        for i in range(steps):
            f0, f1 = i / steps, (i + 1) / steps
            col = tuple(int(c0[j] + (c1[j] - c0[j]) * (f0 + f1) / 2) for j in range(4))
            d.line((px + (ex - px) * f0, py + (ey - py) * f0, px + (ex - px) * f1, py + (ey - py) * f1),
                   fill=col, width=4)
        # needles are round: tilt the normal across each needle by a random side lean
        tilt = rng.uniform(-0.5, 0.5)
        nx, ny = -math.sin(a) * tilt, math.cos(a) * tilt
        dn.line((px, py, ex, ey), fill=(int(128 + 127 * nx), int(128 + 127 * ny), 230), width=4)
    a = np.asarray(img.resize((S, S), Image.LANCZOS)).astype(np.float32)
    rgb = a[..., :3] / np.maximum(a[..., 3:] / 255, 1e-3)
    al = np.clip(a[..., 3] * 1.25, 0, 255).astype(np.uint8)        # keep thin needles from thinning out
    n = np.asarray(nimg.resize((S, S), Image.LANCZOS))
    return _bleed(np.clip(rgb, 0, 255).astype(np.uint8), al), al, _bleed(n, al)


# ================================================================ bark
def bark(rng, style="oak", rows=1024):
    """Tileable bark (wraps horizontally): albedo and normal, rows x 1024. Rows run along the limb."""
    N = 1024
    if style == "pine":                       # loblolly: broad red-brown plates, dark fissures
        n1 = _noise(rng, (rows, N), (22, 9), wrap=True)
        n2 = _noise(rng, (rows, N), (5, 5), wrap=True)
        fiss = 1 - np.exp(-(n1 / 0.4) ** 2)
        h = fiss * (0.75 + 0.25 * np.clip(n2, -1, 1))
        col = np.array([112, 80, 60]) * (0.45 + 0.6 * h)[..., None]
        flake = np.clip(_noise(rng, (rows, N), 3, wrap=True) - 0.8, 0, 1)
        col = col + flake[..., None] * np.array([30, 18, 10])
    else:                                     # oak/poplar: long interlacing ridges, grey-brown, lichen
        n1 = _noise(rng, (rows, N), (45, 9), wrap=True)
        n2 = _noise(rng, (rows, N), (10, 3), wrap=True)
        fiss = np.exp(-((n1 + 0.25 * n2) / 0.45) ** 2)               # interlacing furrows between ridges
        h = (1 - fiss) * (0.85 + 0.15 * np.clip(n2, -1, 1))
        col = np.array([118, 110, 98]) * (0.5 + 0.55 * h)[..., None]
        lichen = np.clip(_noise(rng, (rows, N), 30, wrap=True) * 0.8 - 0.4, 0, 1) * h
        col = col * (1 - lichen[..., None] * 0.5) + lichen[..., None] * 0.5 * np.array([128, 132, 112])
    col *= (1 + 0.06 * _noise(rng, (rows, N), 1.2, wrap=True))[..., None]
    return np.clip(col, 0, 255).astype(np.uint8), _normal_from_height(h * 6.0, 1.0)


# ================================================================ atlases
def _match_mean(rgb, alpha, target):
    m = alpha > 128
    gain = target / np.maximum(rgb[m].reshape(-1, 3).mean(0), 1)
    return np.clip(rgb * gain, 0, 255).astype(np.uint8)


def _place_leaf(rgb, a8, nrm, length_px, ang, squash):
    """Scale a leaf cell so the leaf is length_px long, squash its width (foreshortening), and rotate it
    to point along image angle ang (radians, y down). Returns RGBA, a normal field (-1..1, rotated with
    the image), and the leaf base's position in the result."""
    s = length_px / (CELL * (1 - 2 * MARGIN))
    w, h = max(2, int(CELL * s * squash)), max(2, int(CELL * s))
    th = -90.0 - math.degrees(ang)                       # PIL rotates counter-clockwise on screen
    im = Image.fromarray(np.dstack([rgb, a8])).resize((w, h), Image.LANCZOS).rotate(th, expand=True,
                                                                                     resample=Image.BICUBIC)
    nm = Image.fromarray(nrm).resize((w, h), Image.LANCZOS).rotate(th, expand=True, resample=Image.BICUBIC,
                                                                    fillcolor=(128, 128, 255))
    n = np.asarray(nm).astype(np.float32) / 127.5 - 1
    t = math.radians(th)
    c, sn = math.cos(t), math.sin(t)
    n = np.dstack([n[..., 0] * c + n[..., 1] * sn, -n[..., 0] * sn + n[..., 1] * c, n[..., 2]])
    off = h * (0.5 - MARGIN)
    base = (im.width / 2 + off * sn, im.height / 2 + off * c)
    return np.asarray(im).astype(np.float32), n, base


def spray_card(cells, leaf_len, rng):
    """A leafy shoot for the mid/far LOD cards: a stem with side shoots, each carrying life-size leaves
    (taken from this species' leaf cells) alternating along it, foreshortened at random."""
    S = SPRAY
    col = np.zeros((S, S, 3), np.float32)
    nor = np.zeros((S, S, 3), np.float32)
    alp = np.zeros((S, S), np.float32)
    px_m = S / SPRAY_M

    def paste(img, n, base, at):
        x0, y0 = int(round(at[0] - base[0])), int(round(at[1] - base[1]))
        hh, ww = img.shape[:2]
        xs, ys = max(0, x0), max(0, y0)
        xe, ye = min(S, x0 + ww), min(S, y0 + hh)
        if xe <= xs or ye <= ys:
            return
        sub = img[ys - y0:ye - y0, xs - x0:xe - x0]
        a = sub[..., 3:] / 255.0
        k = rng.uniform(0.8, 1.1)                       # leaves further back read a little darker
        col[ys:ye, xs:xe] = col[ys:ye, xs:xe] * (1 - a) + sub[..., :3] * k * a
        nor[ys:ye, xs:xe] = nor[ys:ye, xs:xe] * (1 - a) + n[ys - y0:ye - y0, xs - x0:xe - x0] * a
        alp[ys:ye, xs:xe] = alp[ys:ye, xs:xe] * (1 - a[..., 0]) + a[..., 0]

    stem_a = math.radians(-90 + rng.uniform(-10, 10))
    x0, y0 = S * 0.5, S * 0.99
    L = S * 0.74
    shoots = []
    for i in range(7):
        f = 0.1 + 0.8 * i / 6
        bx, by = x0 + math.cos(stem_a) * L * f, y0 + math.sin(stem_a) * L * f
        side = 1 if i % 2 else -1
        a = stem_a + side * math.radians(rng.uniform(35, 60))
        shoots.append((bx, by, a, S * rng.uniform(0.2, 0.32) * (1.15 - 0.45 * f)))
    shoots.append((x0 + math.cos(stem_a) * L * 0.55, y0 + math.sin(stem_a) * L * 0.55, stem_a, L * 0.4))
    # stems (drawn under the leaves)
    st = Image.new("L", (S, S), 0)
    d = ImageDraw.Draw(st)
    d.line((x0, y0, x0 + math.cos(stem_a) * L, y0 + math.sin(stem_a) * L), fill=255, width=4)
    for bx, by, a, sl in shoots:
        d.line((bx, by, bx + math.cos(a) * sl, by + math.sin(a) * sl), fill=255, width=2)
    sa = np.asarray(st).astype(np.float32) / 255
    col += sa[..., None] * np.array([80, 66, 44])
    alp = np.maximum(alp, sa)
    nor[..., 2] = 1
    for bx, by, a, sl in shoots:
        n_l = int(rng.integers(5, 8))
        for j in range(n_l):
            f = 0.2 + 0.8 * j / max(n_l - 1, 1)
            px, py = bx + math.cos(a) * sl * f, by + math.sin(a) * sl * f
            side = 1 if j % 2 else -1
            la = a + side * math.radians(rng.uniform(35, 75)) if j < n_l - 1 else a
            rgb, a8, n = cells[int(rng.integers(len(cells)))]
            img, nn, base = _place_leaf(rgb, a8, n, px_m * leaf_len * rng.uniform(0.8, 1.15), la,
                                        rng.uniform(0.55, 1.0))
            paste(img, nn, base, (px, py))
    nor[..., 2] = np.where(alp > 0, nor[..., 2], 1)
    nl = nor / (np.linalg.norm(nor, axis=2, keepdims=True) + 1e-6)
    n8 = np.clip((nl * 0.5 + 0.5) * 255, 0, 255).astype(np.uint8)
    a8 = np.clip(alp * 255, 0, 255).astype(np.uint8)
    return _bleed(np.clip(col / np.maximum(alp, 1e-3)[..., None] * (alp > 0)[..., None], 0, 255).astype(np.uint8),
                  a8), a8, _bleed(n8, a8)


SPRAY_LEAF_LEN = {"oak": 0.17, "tulip": 0.15, "palmate": 0.15, "elliptic": 0.11}


def hardwood_atlas(rng, path):
    AH = HW_AH
    col = np.zeros((AH, AW, 3), np.uint8)
    alp = np.zeros((AH, AW), np.uint8)
    nrm = np.full((AH, AW, 3), (128, 128, 255), np.uint8)
    hulls = {}
    for kind, r in LEAF_ROWS.items():
        cells = []
        for c in range(4):
            rgb, a8, n, prof = leaf_cell(kind, rng)
            ys, xs = slice(r * CELL, (r + 1) * CELL), slice(c * CELL, (c + 1) * CELL)
            col[ys, xs], alp[ys, xs], nrm[ys, xs] = rgb, a8, n
            hulls[(kind, c)] = leaf_hull(prof)
            cells.append((rgb, a8, n))
        rgb, a8, n = spray_card(cells, SPRAY_LEAF_LEN[kind], rng)        # LOD card for this species
        sy, sx = 1024 + (r // 2) * SPRAY, (r % 2) * SPRAY
        col[sy:sy + SPRAY, sx:sx + SPRAY], alp[sy:sy + SPRAY, sx:sx + SPRAY], nrm[sy:sy + SPRAY, sx:sx + SPRAY] = rgb, a8, n
    col[:, :AW // 2] = _match_mean(col[:, :AW // 2], alp[:, :AW // 2], LEAF_MEAN)
    bc, bn = bark(rng, "oak", rows=AH)
    col[:, AW // 2:], nrm[:, AW // 2:], alp[:, AW // 2:] = bc, bn, 255
    Image.fromarray(np.dstack([col, alp])).save(path)
    Image.fromarray(nrm).save(path.with_name(path.stem + "_n.png"))
    return hulls


def pine_atlas(rng, path):
    AH = PINE_AH
    col = np.zeros((AH, AW, 3), np.uint8)
    alp = np.zeros((AH, AW), np.uint8)
    nrm = np.full((AH, AW, 3), (128, 128, 255), np.uint8)
    for r in range(2):
        for c in range(2):
            rgb, a8, n = needle_cell(rng)
            ys, xs = slice(r * 512, (r + 1) * 512), slice(c * 512, (c + 1) * 512)
            col[ys, xs], alp[ys, xs], nrm[ys, xs] = rgb, a8, n
    col[:, :AW // 2] = _match_mean(col[:, :AW // 2], alp[:, :AW // 2], NEEDLE_MEAN)
    bc, bn = bark(rng, "pine", rows=AH)
    col[:, AW // 2:], nrm[:, AW // 2:], alp[:, AW // 2:] = bc, bn, 255
    Image.fromarray(np.dstack([col, alp])).save(path)
    Image.fromarray(nrm).save(path.with_name(path.stem + "_n.png"))


# ================================================================ geometry
def _unit(v):
    return v / (np.linalg.norm(v) + 1e-9)


class Mesh:
    def __init__(self, ah):
        self.v, self.n, self.uv, self.f = [], [], [], []
        self.nv = 0
        self.ah = ah                # atlas height (px), for pixel -> UV

    def add(self, v, n, uv, f):
        self.v.append(np.asarray(v, float))
        self.n.append(np.asarray(n, float))
        self.uv.append(np.asarray(uv, float))
        self.f.append(np.asarray(f, int) + self.nv)
        self.nv += len(v)

    def limb(self, p0, p1, r0, r1, sides=6):
        """Tapered cylinder p0 -> p1, bark UVs in the right half of the atlas."""
        p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
        axis = p1 - p0
        L = np.linalg.norm(axis)
        if L < 1e-4:
            return
        axis /= L
        ref = np.array([1.0, 0, 0]) if abs(axis[0]) < 0.9 else np.array([0, 0, 1.0])
        u = _unit(np.cross(axis, ref))
        w = np.cross(axis, u)
        ang = np.linspace(0, 2 * np.pi, sides + 1)
        ring = np.cos(ang)[:, None] * u + np.sin(ang)[:, None] * w
        v = np.concatenate([p0 + ring * r0, p1 + ring * r1])
        n = np.concatenate([ring, ring])
        # Bark tiles every ~1.5 m along the limb.
        uu = 0.5 + 0.5 * (ang / (2 * np.pi))
        vv = min(L / 1.5, 1.0)
        uv = np.concatenate([np.column_stack([uu, np.zeros_like(uu)]),
                             np.column_stack([uu, np.full_like(uu, vv)])])
        f = []
        k = sides + 1
        for i in range(sides):
            f += [[i, i + 1, k + i + 1], [i, k + i + 1, k + i]]
        self.add(v, n, uv, f)

    def leaf(self, base, e1, nrm, length, hull, cell, soft_n, fold=0.3, droop=0.18):
        """One leaf: 3 stations x (left edge, midrib, right edge) = 9 vertices, 8 triangles.
        hull = (stations t, half-widths in leaf lengths); cell = (u0, v0) of its atlas cell."""
        side = np.cross(nrm, e1)
        st, hw = hull
        cf, sf = math.cos(fold), math.sin(fold)
        S, L = CELL, CELL * (1 - 2 * MARGIN)
        v, n, uv = [], [], []
        for t, w in zip(st, hw):
            c = base + e1 * length * t - nrm * droop * length * t * t
            for sgn in (-1, 0, 1):
                p = c + side * sgn * w * length * cf + nrm * abs(sgn) * w * length * sf
                v.append(p)
                ln = _unit(nrm - side * sgn * sf * 0.8)
                n.append(_unit(soft_n + 0.6 * ln))
                col = S / 2 + sgn * w * L
                row = S * (1 - MARGIN) - t * L
                uv.append([cell[0] + col / AW, cell[1] + row / self.ah])
        f = []
        for i in range(len(st) - 1):
            a, b = 3 * i, 3 * (i + 1)
            f += [[a, a + 1, b + 1], [a, b + 1, b], [a + 1, a + 2, b + 2], [a + 1, b + 2, b + 1]]
        v = np.array(v)
        f = np.array(f)
        fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])     # wind toward the leaf's top
        flip = (fn @ nrm) < 0
        f[flip] = f[flip][:, ::-1]
        self.add(v, n, uv, f)

    def card(self, c, normal, up, size, cell, soft_n):
        """Square spray card centred at c; image 'up' along `up`. cell = (u0, v0, du, dv)."""
        normal = _unit(normal)
        right = np.cross(up, normal)
        if np.linalg.norm(right) < 1e-3:
            right = np.array([1.0, 0, 0])
        right = _unit(right)
        upv = np.cross(normal, right)
        h = size / 2
        c = c + upv * h * 0.8                      # the spray's stem starts near the twig
        corners = [c - right * h - upv * h, c + right * h - upv * h, c + right * h + upv * h, c - right * h + upv * h]
        u0, v0, du, dv = cell
        uv = [[u0, v0 + dv], [u0 + du, v0 + dv], [u0 + du, v0], [u0, v0]]
        self.add(corners, [soft_n] * 4, uv, [[0, 1, 2], [0, 2, 3]])

    def tuft(self, c, d, size, cell, soft_n, rng):
        """Needle tuft: two crossed cards along shoot direction d (one roughly facing the sky)."""
        up = np.array([0, 1.0, 0])
        a = _unit(np.cross(d, up) if abs(d[1]) < 0.95 else np.cross(d, [1.0, 0, 0]))
        b = _unit(np.cross(d, a))
        rot = rng.uniform(0, np.pi)
        for side in (a * math.cos(rot) + b * math.sin(rot), -a * math.sin(rot) + b * math.cos(rot)):
            p0 = c - d * size * 0.05
            corners = [p0 - side * size / 2, p0 + side * size / 2,
                       p0 + side * size / 2 + d * size, p0 - side * size / 2 + d * size]
            uv = [[cell[0], cell[1] + 0.5], [cell[0] + 0.25, cell[1] + 0.5],
                  [cell[0] + 0.25, cell[1]], [cell[0], cell[1]]]
            self.add(corners, [soft_n] * 4, uv, [[0, 1, 2], [0, 2, 3]])

    def export(self, path: Path):
        import trimesh
        v = np.concatenate(self.v)
        n = np.concatenate(self.n)
        uv = np.concatenate(self.uv)
        f = np.concatenate(self.f)
        uv = uv.copy()
        uv[:, 1] = 1.0 - uv[:, 1]        # trimesh writes glTF UVs flipped from its own (GL) convention
        m = trimesh.Trimesh(vertices=v, faces=f, vertex_normals=n, process=False,
                            visual=trimesh.visual.TextureVisuals(uv=uv))
        m.export(path)
        return len(f)


# ---------------------------------------------------------------- space colonization
def _lobes(rng, n=5):
    """Smooth random function of direction, for lumpy, irregular crown outlines."""
    dirs = rng.normal(size=(n, 3))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    amp = rng.uniform(0.08, 0.2, n)
    return lambda u: 1.0 + (np.clip(u @ dirs.T, 0, None) ** 2 * amp).sum(-1) - amp.mean() * 0.4


def envelope(rng, H, cb, R, shape, n, clusters=0, uniform_share=0.05):
    """n attraction points inside the crown: base at cb*H, top at H, radius R."""
    y0, y1 = cb * H, H
    cy, hh = (y0 + y1) / 2, (y1 - y0) / 2
    lob = _lobes(rng)
    pts = []
    while len(pts) < n * 3:
        q = rng.uniform(-1, 1, (n * 3, 3))
        r = np.linalg.norm(q, axis=1)
        u = q / np.maximum(r, 1e-6)[:, None]
        ye = q[:, 1]
        if shape == "dome":        # oak / open-grown: broad, full top, flatter base
            horiz = (np.abs(q[:, 0]) ** 2.4 + np.abs(q[:, 2]) ** 2.4) ** (1 / 2.4)
            ok = horiz ** 2 + np.where(ye > 0, ye ** 2, (ye / 0.7) ** 2) <= lob(u) ** 2
        elif shape == "tall":      # tulip poplar: narrow, egg-shaped, widest above the middle
            w = 1.0 - 0.35 * np.clip(-ye, 0, 1)
            ok = (q[:, 0] / w) ** 2 + (q[:, 2] / w) ** 2 + ye ** 2 <= lob(u) ** 2
        elif shape == "cone":      # eastern red cedar: narrow, pointed, widest near the ground
            w = np.clip(0.5 - 0.5 * ye, 0.05, 1.0)
            ok = (q[:, 0] / w) ** 2 + (q[:, 2] / w) ** 2 <= lob(u) ** 2 * 0.9
        elif shape == "pine":      # loblolly: broad, shallow, flat-topped; tufts on the outside
            ok = (q[:, 0] ** 2 + q[:, 2] ** 2 + (np.where(ye > 0, ye * 1.4, ye * 0.9)) ** 2 <= lob(u) ** 2) & (r > 0.35)
        else:                      # round: maple / sweetgum
            ok = r <= lob(u)
        sel = q[ok]
        pts.extend((sel * np.array([R, hh, R]) + np.array([0, cy, 0])).tolist())
    pts = np.array(pts)
    # Clump: real crowns are separate limb masses with gaps. Resample so most points sit near a few
    # cluster centres (one per major limb), keeping a uniform share to tie the crown together.
    k = clusters or max(5, int(R * 1.6))
    centres = pts[rng.choice(len(pts), k, replace=False)]
    d2 = ((pts[:, None, :] - centres[None]) ** 2).sum(-1).min(1)
    sigma = R * 0.3
    w = np.exp(-d2 / (2 * sigma * sigma)) + uniform_share
    sel = rng.choice(len(pts), n, replace=False, p=w / w.sum()) if len(pts) > n else np.arange(len(pts))
    return pts[sel], np.array([0.0, cy, 0.0]), (R, hh, R), centres


def colonize(rng, attract, trunk_top, step, d_infl, d_kill, tropism, iters=260):
    from scipy.spatial import cKDTree
    nodes = [np.zeros(3)]
    parent = [-1]
    k = 1
    while nodes[-1][1] < trunk_top - 1e-6:                       # straight trunk (slight lean)
        lean = rng.normal(0, 0.01, 3) * np.array([1, 0, 1])
        nodes.append(nodes[-1] + (np.array([0, 1.0, 0]) + lean) * min(step, trunk_top - nodes[-1][1]))
        parent.append(k - 1)
        k += 1
    attract = attract.copy()
    trop = np.array(tropism)
    for _ in range(iters):
        if len(attract) == 0:
            break
        N = np.array(nodes)
        dist, idx = cKDTree(N).query(attract)
        near = dist < d_infl
        if not near.any():
            break
        grow = {}
        for ai in np.nonzero(near)[0]:
            v = attract[ai] - N[idx[ai]]
            grow.setdefault(idx[ai], []).append(v / (np.linalg.norm(v) + 1e-9))
        added = 0
        for j, vs in grow.items():
            d = np.sum(vs, axis=0)
            d = d / (np.linalg.norm(d) + 1e-9) + trop
            d /= np.linalg.norm(d) + 1e-9
            nodes.append(N[j] + d * step)
            parent.append(j)
            added += 1
        if not added:
            break
        killed = cKDTree(np.array(nodes)).query(attract)[0] < d_kill
        attract = attract[~killed]
    return np.array(nodes), np.array(parent)


CLUMPS = None   # limb-mass centres of the tree being built (set in build_tree)


def _crown_out(p, crown_c, radii):
    """Outward direction of the crown at p (ellipsoid-normalised), tipped a little skyward, and the
    normalised radius rho (0 centre .. 1 surface)."""
    d = (p - crown_c) / np.array([radii[0], radii[1], radii[2]])
    rho = float(np.linalg.norm(d))
    out = _unit(d)
    if CLUMPS is not None:   # half crown-outward, half outward from the nearest limb mass
        c = CLUMPS[np.argmin(((CLUMPS - p) ** 2).sum(1))]
        out = _unit(0.5 * out + 0.5 * _unit(p - c + 1e-6))
    out = _unit(out + np.array([0, 0.35, 0]))
    return out, rho


def _soft(nrm, out):
    """Vertex-normal basis: mostly crown-outward (soft crown shading from afar), part the leaf's own
    facing, flipped to the outside so leaves on the crown's underside don't cancel out."""
    ln = nrm if np.dot(nrm, out) >= 0 else -nrm
    return _unit(0.65 * out + 0.35 * ln)


def build_tree(rng, H, cb, R, shape, n_attr, leader=0.0, tropism=(0, 0.1, 0), base_r=None, clusters=0,
               leaf="oak", leaf_len=0.15, leaf_density=80.0, max_leaves=40000,
               tuft=False, tuft_size=0.55, tufts_per_tip=7, hulls=None, lod0=False):
    """Grow one tree. Returns three meshes (LOD0 individual leaves or fine tufts, LOD1 leaf-spray cards,
    LOD2 fewer larger cards and only the big limbs), crown centre, radii and the LOD0 leaf count."""
    global CLUMPS
    attract, crown_c, radii, clumps = envelope(rng, H, cb, R, shape, n_attr, clusters)
    CLUMPS = clumps
    step = max(0.16, R * 0.065)
    trunk_top = cb * H + leader * (H - cb * H)
    nodes, parent = colonize(rng, attract, trunk_top, step, d_infl=max(1.1, R * 0.7), d_kill=step * 2.0,
                             tropism=tropism)
    n = len(nodes)
    children = [[] for _ in range(n)]
    for i in range(1, n):
        children[parent[i]].append(i)
    r = np.zeros(n)
    for i in range(n - 1, -1, -1):
        if not children[i]:
            r[i] = 0.012
        elif len(children[i]) == 1:
            r[i] = r[children[i][0]] * 1.006
        else:
            r[i] = np.sqrt(sum(r[c] ** 2 for c in children[i]) * 1.1)
    target = base_r if base_r is not None else 0.016 * H
    r *= target / max(r[0], 1e-6)
    r = np.maximum(r, 0.008)
    ah = PINE_AH if tuft else HW_AH
    lods = [Mesh(ah), Mesh(ah), Mesh(ah)]
    for m, rmin, flare_sides in zip(lods, (0.012, 0.035, 0.09), (12, 8, 6)):
        m.limb([0, -0.25, 0], [0, 0.35, 0], r[0] * 1.5, r[0] * 1.05, sides=flare_sides)   # root flare
        for i in range(1, n):
            if r[i] < rmin or (r[i] < max(0.02, rmin * 1.6) and children[i]):
                continue
            base_sides = 10 if r[i] > 0.12 else 6 if r[i] > 0.05 else 4
            sides = max(3, base_sides - (2 if m is lods[1] else 4 if m is lods[2] else 0))
            m.limb(nodes[parent[i]], nodes[i], r[i] * 1.03, r[i], sides=sides)

    tips = [i for i in range(1, n) if not children[i] or r[i] < 0.03]
    up = np.array([0, 1.0, 0])
    # Fewer leaves deep inside the crown (shaded out), none in the core, most on the outer shell.
    rho = np.array([_crown_out(nodes[i], crown_c, radii)[1] for i in tips])
    # No foliage hugging the trunk below the crown centre (colonization sprouts a knot of short twigs
    # where the trunk ends, which reads as a ball of leaves).
    axial = np.array([math.hypot(nodes[i][0], nodes[i][2]) < 0.15 * radii[0] and nodes[i][1] < crown_c[1]
                      for i in tips])
    w = np.where((rho < 0.3) | axial, 0.0, 0.25 + 0.75 * np.clip(rho, 0, 1) ** 2)
    if tuft:
        for m, per, sz, keep in ((lods[0], tufts_per_tip, 1.0, 1.0), (lods[1], 2, 1.6, 1.0),
                                 (lods[2], 1, 2.8, 0.4)):
            for i in tips:
                if rng.random() > keep:
                    continue
                twig = _unit(nodes[i] - nodes[parent[i]])
                out, _ = _crown_out(nodes[i], crown_c, radii)
                for _ in range(per):
                    d = _unit(twig + 0.5 * up + 0.3 * out + rng.normal(0, 0.35, 3))
                    c = nodes[i] + twig * rng.uniform(-0.6, 0.2) * tuft_size * sz + rng.normal(0, 0.06, 3)
                    cell = (0.25 * rng.integers(2), 0.5 * rng.integers(2))
                    m.tuft(c, d, tuft_size * sz * rng.uniform(0.75, 1.15), cell, _unit(0.7 * out + 0.3 * d), rng)
        return lods, crown_c, radii, 0

    a_y, a_r = radii[1], radii[0]
    surface = 4 * np.pi * ((a_r * a_r + 2 * a_r * a_y) / 3)
    n_leaves = int(min(max_leaves, leaf_density * surface))
    per_tip = rng.poisson(n_leaves * w / max(w.sum(), 1e-9))
    row = LEAF_ROWS[leaf]
    spray_cell = ((row % 2) * SPRAY / AW, (1024 + (row // 2) * SPRAY) / HW_AH, SPRAY / AW, SPRAY / HW_AH)
    total = 0
    m0 = lods[0]
    for i, k in zip(tips, per_tip):
        if k == 0:
            continue
        twig = _unit(nodes[i] - nodes[parent[i]])
        out, _ = _crown_out(nodes[i], crown_c, radii)
        # LOD1 / LOD2: spray cards standing for this tip's leaves (one spray holds ~30 leaves).
        for m, leaves_per_card, sz in ((lods[1], 9.0, 1.0), (lods[2], 30.0, 1.6)):
            nc = rng.poisson(k / leaves_per_card) if k < leaves_per_card else int(round(k / leaves_per_card))
            for _ in range(nc):
                c = nodes[i] + twig * rng.uniform(-0.3, 0.3) * SPRAY_M * sz + rng.normal(0, step * 0.3, 3)
                upd = _unit(twig + 0.4 * out - np.array([0, 0.3, 0]) + rng.normal(0, 0.35, 3))
                nrm = out - upd * np.dot(out, upd) + rng.normal(0, 0.4, 3)
                nrm = _unit(nrm - upd * np.dot(nrm, upd))
                size = SPRAY_M * sz * rng.uniform(0.8, 1.2) * leaf_len / SPRAY_LEAF_LEN[leaf]
                m.card(c, nrm, upd, size, spray_cell, _unit(0.75 * out + 0.25 * (nrm if np.dot(nrm, out) >= 0 else -nrm)))
        # LOD0: individual leaves on short shoots (heavy: ~350k tris; the web app doesn't load it).
        if not lod0:
            continue
        n_shoots = max(1, int(round(k / 9)))
        for s_ in range(n_shoots):
            sd = _unit(twig + 0.45 * out + 0.15 * up + rng.normal(0, 0.45, 3))
            slen = rng.uniform(0.22, 0.45) * leaf_len / 0.15
            start = nodes[i] + rng.normal(0, 0.06, 3)
            m0.limb(start, start + sd * slen, 0.0055, 0.0025, sides=3)
            nk = k // n_shoots + (1 if s_ < k % n_shoots else 0)
            ref = np.array([1.0, 0, 0]) if abs(sd[0]) < 0.9 else np.array([0, 0, 1.0])
            ax = _unit(np.cross(sd, ref))
            bx = np.cross(sd, ax)
            phi0 = rng.uniform(0, 2 * np.pi)
            for j in range(nk):
                f = 0.12 + 0.88 * (j / max(nk - 1, 1)) ** 0.8
                p = start + sd * slen * f
                phi = phi0 + j * 2.39996                                  # golden-angle phyllotaxis
                sdir = ax * math.cos(phi) + bx * math.sin(phi)
                div = math.radians(rng.uniform(40, 75)) if j < nk - 1 else math.radians(rng.uniform(0, 20))
                e1 = _unit(sd * math.cos(div) + sdir * math.sin(div) - up * rng.uniform(0.0, 0.35))
                nn = up * 0.9 + out * 0.45 + rng.normal(0, 0.4, 3)          # blades turn toward the light
                nn = _unit(nn - e1 * np.dot(nn, e1))
                c = int(rng.integers(4))
                m0.leaf(p, e1, nn, leaf_len * rng.uniform(0.8, 1.2), hulls[(leaf, c)],
                        (c * CELL / AW, row * CELL / HW_AH), _soft(nn, out),
                        fold=rng.uniform(0.15, 0.45), droop=rng.uniform(0.05, 0.3))
                total += 1
    return lods, crown_c, radii, total


VARIANTS = {
    # name: builder kwargs (sizes are measured from the mesh afterwards)
    "tree_hardwood_a": dict(seed=1, H=17.0, cb=0.22, R=8.0, shape="dome", n_attr=1700, leader=0.15,
                            leaf="oak", leaf_len=0.17),                                  # oak-like
    "tree_hardwood_b": dict(seed=2, H=26.0, cb=0.38, R=5.8, shape="tall", n_attr=1700, leader=0.55,
                            leaf="tulip", leaf_len=0.15),                                # tulip poplar
    "tree_hardwood_c": dict(seed=4, H=16.0, cb=0.20, R=6.4, shape="round", n_attr=1700, leader=0.2,
                            leaf="palmate", leaf_len=0.15),                              # sweetgum/maple
    "tree_hardwood_open_a": dict(seed=7, H=13.0, cb=0.2, R=8.0, shape="dome", n_attr=1800, leader=0.1,
                                 leaf="oak", leaf_len=0.17),
    "tree_hardwood_open_b": dict(seed=8, H=15.0, cb=0.2, R=7.0, shape="round", n_attr=1800, leader=0.15,
                                 leaf="palmate", leaf_len=0.15),
    "shrub_a": dict(seed=9, H=2.8, cb=0.05, R=1.6, shape="round", n_attr=350, leader=0.0, base_r=0.04,
                    leaf="elliptic", leaf_len=0.09, leaf_density=190),
    "shrub_b": dict(seed=10, H=4.5, cb=0.10, R=2.0, shape="dome", n_attr=400, leader=0.0, base_r=0.06,
                    leaf="elliptic", leaf_len=0.11, leaf_density=170),
    # Forest-edge saplings: young trees in the edge light, leafy right down to the ground.
    "shrub_sapling_a": dict(seed=11, H=7.5, cb=0.03, R=2.6, shape="tall", n_attr=700, leader=0.35, base_r=0.07,
                            leaf="palmate", leaf_len=0.13, leaf_density=170, max_leaves=16000),
    "shrub_sapling_b": dict(seed=12, H=6.5, cb=0.03, R=2.8, shape="round", n_attr=700, leader=0.25, base_r=0.07,
                            leaf="elliptic", leaf_len=0.11, leaf_density=180, max_leaves=16000),
    # 2026-12-13: more crown variety from above (clumpy veteran oak, tall poplar) and the narrow evergreen of
    # Maryland old fields and forest edges (eastern red cedar, foliage to the ground).
    "tree_hardwood_d": dict(seed=21, H=21.0, cb=0.30, R=8.5, shape="dome", n_attr=1900, leader=0.1,
                            clusters=6, leaf="oak", leaf_len=0.17),                      # white oak, clumpy
    "tree_hardwood_e": dict(seed=22, H=30.0, cb=0.48, R=5.2, shape="tall", n_attr=1700, leader=0.65,
                            clusters=5, leaf="tulip", leaf_len=0.15),                    # tall tulip poplar
    "tree_cedar_a": dict(seed=23, H=10.0, cb=0.05, R=2.1, shape="cone", n_attr=800, leader=0.85,
                         tropism=(0, 0.05, 0), tuft=True, clusters=10, tuft_size=0.45, tufts_per_tip=9),
    "tree_pine_a": dict(seed=3, H=25.0, cb=0.5, R=5.2, shape="pine", n_attr=900, leader=0.8,
                        tropism=(0, 0.03, 0), tuft=True, clusters=9),
    "tree_pine_b": dict(seed=6, H=27.0, cb=0.56, R=4.6, shape="pine", n_attr=850, leader=0.8,
                        tropism=(0, 0.03, 0), tuft=True, clusters=8),
}


def main() -> None:
    import argparse
    import trimesh
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", help="comma-separated variant names (default: all)")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(5)
    hulls = hardwood_atlas(rng, OUT / "leaf5_hardwood.png")
    pine_atlas(rng, OUT / "leaf5_pine.png")
    print("atlases: leaf5_hardwood, leaf5_pine (+ _n normal maps)")

    meta_path = OUT / "trees.json"
    meta = json.loads(meta_path.read_text()) if args.only and meta_path.exists() else {}
    names = args.only.split(",") if args.only else list(VARIANTS)
    for name in names:
        kw = dict(VARIANTS[name])
        lods, crown_c, radii, nl = build_tree(np.random.default_rng(kw.pop("seed")), hulls=hulls, **kw)
        tris = [0] + [m.export(OUT / f"{name}_lod{k}.glb") for k, m in ((1, lods[1]), (2, lods[2]))]
        bb = trimesh.load(OUT / f"{name}_lod1.glb").bounds
        h = float(bb[1][1] - max(bb[0][1], 0.0))
        r = float(max(bb[1][0] - bb[0][0], bb[1][2] - bb[0][2]) / 2)
        conifer = "pine" in name or "cedar" in name
        kind = ("evergreen" if conifer else "shrub" if "shrub" in name
                else "deciduous_open" if "open" in name else "deciduous")
        form = {"tree_hardwood_a": "broad", "tree_hardwood_b": "tall", "tree_hardwood_c": "round",
                "tree_hardwood_d": "broad", "tree_hardwood_e": "tall", "tree_cedar_a": "cedar"}.get(
            name, "pine" if "pine" in name else "open" if "open" in name
            else "sapling" if "sapling" in name else "shrub")
        meta[name] = {"kind": kind, "form": form, "height_m": h, "crown_radius_m": r,
                      "atlas": "leaf5_pine" if conifer else "leaf5_hardwood",
                      "crown_centre_cm": [0.0, 0.0, float(crown_c[1] * 100)],
                      "crown_radii_cm": [float(radii[0] * 100), float(radii[2] * 100), float(radii[1] * 100)],
                      "tris": int(tris[0]), "lod_tris": [int(t) for t in tris],
                      "lods": [f"{name}_lod1.glb", f"{name}_lod2.glb"], "leaves": int(nl)}
        print(f"{name}: tris per LOD {tris}, {nl} leaves, {h:.1f} m tall, crown r {r:.1f} m")
    meta_path.write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
