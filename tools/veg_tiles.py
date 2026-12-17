"""Vegetation tiles for the runtime forest scatter (src/scatter.ts), derived from the baked world tiles.

For every level-10 material tile (640 m, written by webtiles.py) with any forest in it, writes
regions/<name>/v/10/<i>_<j>.webp: 128 x 128 pixel-centred (5 m), no apron,
    RGB = canopy colour (the dehazed NAIP colour, forest-weighted over each 2 x 2 block)
    A   = forest density (material forest weight x land, 0..1)
plus the manifest layer "veg" (tools/region.py): the tile list, the median linear canopy colour of dense forest
(the tint reference) and the linear mean albedo of each leaf atlas (for the tint calibration, as prep_web).

RGB is only meaningful where A > 0 (the scatter never places a tree where there is no forest), so the
browser's premultiplied canvas decode is fine here, unlike the colour tiles (whose alpha is water).

    tools/.venv/bin/python tools/veg_tiles.py knhk
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
L = 10
N = 128


def srgb_to_lin(c):
    c = np.asarray(c, np.float32) / 255.0
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def forest_clean(wdir: Path, k: str, f10: np.ndarray) -> np.ndarray:
    """Forest weight for tree placement, without the thin false-forest lines that a 0.3 m classification leaves
    along shadowed edges (ditches, field borders, taxiway shoulders), judged at 1.25 m (L11) by shape: long thin
    components go, compact crowns and stands stay; then averaged back to 2.5 m."""
    from scipy import ndimage
    i, j = map(int, k.split("_"))
    up = np.kron(f10, np.ones((2, 2), np.float32))               # fallback where an L11 tile is missing
    for dy in (0, 1):
        for dx in (0, 1):
            p = wdir / "m" / "11" / f"{2 * i + dx}_{2 * j + dy}.webp"
            if p.exists():
                t = np.asarray(Image.open(p).convert("RGBA"))[1:-1, 1:-1, 3].astype(np.float32)
                r0, c0 = (1 - dy) * 256, dx * 256                # row 0 = north
                up[r0:r0 + 256, c0:c0 + 256] = t
    # thin elongated forest (up to ~7.5 m wide, much longer than wide) is an edge artefact, not crowns: open
    # with a 7.5 m disc, then of what the opening removed keep the compact pieces (lone trees, small groups) and
    # drop the elongated ones (area > 3 x pi r^2 for the piece's largest inscribed radius r)
    bw = up > 128
    yy, xx = np.mgrid[-3:4, -3:4]
    disc = xx * xx + yy * yy <= 9
    kept = ndimage.binary_opening(bw, disc)
    rest = bw & ~kept
    lab, n = ndimage.label(rest, np.ones((3, 3), bool))
    if n:
        idx = np.arange(1, n + 1)
        r = ndimage.maximum(ndimage.distance_transform_edt(rest), lab, idx)
        area = ndimage.sum(rest, lab, idx)
        thin = area > 3.0 * np.pi * np.maximum(r, 1.0) ** 2
        up = np.where(np.concatenate([[False], thin])[lab], 0.0, up)
    return up.reshape(256, 2, 256, 2).mean((1, 3))


def main(name: str) -> None:
    import region
    wdir = region.region_dir(name)
    idx = region.index(region.load(name))
    keys = sorted(idx["mask"][str(L)])
    out = wdir / "v" / str(L)
    out.mkdir(parents=True, exist_ok=True)
    tiles, dense = [], []
    for n, k in enumerate(keys):
        c = np.asarray(Image.open(region.colour_tile(wdir, L, k)).convert("RGBA")).astype(np.float32)
        m = np.asarray(Image.open(wdir / "m" / str(L) / f"{k}.webp").convert("RGBA")).astype(np.float32)
        c, m = c[1:-1, 1:-1], m[1:-1, 1:-1]          # drop the one-pixel apron: 256 x 256 covering the tile
        m[..., 3] = forest_clean(wdir, k, m[..., 3])
        dens = (m[..., 3] / 255.0) * (1.0 - c[..., 3] / 255.0)
        if dens.max() < 0.08:
            continue
        b = lambda a: a.reshape(N, 2, N, 2, *a.shape[2:])
        w = b(dens) + 1e-4
        rgb = (b(c[..., :3]) * w[..., None]).sum((1, 3)) / w.sum((1, 3))[..., None]
        d2 = b(dens).mean((1, 3))
        rgba = np.dstack([rgb, d2 * 255]).round().clip(0, 255).astype(np.uint8)
        Image.fromarray(rgba, "RGBA").save(out / f"{k}.webp", "WEBP", quality=88, alpha_quality=100, method=4, exact=True)
        tiles.append(k)
        sel = rgb[d2 > 0.85]
        if len(sel):
            dense.append(sel[:: max(1, len(sel) // 400)])
        if n % 500 == 0:
            print(f"  {n}/{len(keys)} tiles, {len(tiles)} with forest")
    ref = np.median(srgb_to_lin(np.concatenate(dense)), axis=0) if dense else np.array([0.04, 0.06, 0.03])
    atlas = {}
    for a in ("leaf5_hardwood", "leaf5_pine"):
        im = np.asarray(Image.open(ROOT / "public" / "assets" / "trees" / f"{a}.png").convert("RGBA")).astype(np.float32)
        op = im[..., 3] > 127
        op[:, im.shape[1] // 2:] = False          # foliage only (right half is bark)
        atlas[a] = srgb_to_lin(im[..., :3][op]).mean(axis=0).round(5).tolist()
    meta = {"level": L, "px": N, "tiles": tiles, "forest_ref_lin": ref.round(5).tolist(), "atlas_mean_lin": atlas}
    region.update_layer(name, "veg", level_dirs=True, **meta)
    print(f"veg tiles: {len(tiles)} of {len(keys)}; dense-forest colour (linear) {ref.round(4).tolist()}; atlas means {atlas}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "knhk")
