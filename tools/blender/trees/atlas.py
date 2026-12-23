"""Assemble a species' atlas in the sim's layout from the baked sprays and the bark.

    tools/.venv/bin/python -I tools/blender/trees/atlas.py white_oak [bare]

bare: <atlas>_bare.png, the leaf half in winter (sprays.py bare), 1024 x 1024; the bark is the summer atlas's.

2048 x 1024: left half = 2 x 2 spray tiles (512 px each, twig base at the bottom centre), right half = bark
(tiles vertically). <atlas>.png is colour + alpha, <atlas>_n.png the DirectX normal map, both written to
public/assets/trees/. Leaf colour is scaled (in linear light) so the foliage mean matches the species'
target, the measured summer-leaf mean the sim's existing atlases were calibrated to (make_trees.LEAF_MEAN).
Colour is bled into transparent pixels so mips don't darken leaf edges.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "public" / "assets" / "trees"


def lin(c):
    c = np.asarray(c, np.float32) / 255
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def srgb(c):
    c = np.clip(c, 0, 1)
    return (np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055) * 255 + 0.5).astype(np.uint8)


def bleed(rgb: np.ndarray, a: np.ndarray) -> np.ndarray:
    """Fill transparent pixels with the colour of the nearest opaque one."""
    idx = ndimage.distance_transform_edt(a < 128, return_distances=False, return_indices=True)
    return rgb[idx[0], idx[1]]


def main() -> None:
    name = sys.argv[1]
    sp = json.loads((Path(__file__).parent / "species" / f"{name}.json").read_text())
    B = ROOT / "cache" / "trees_build" / name
    if "bare" in sys.argv[2:]:
        out = np.zeros((1024, 1024, 4), np.uint8)
        for k in range(4):
            a = np.asarray(Image.open(B / f"spray_{k}_bare.png").convert("RGBA"))
            y0, x0 = (k // 2) * 512, (k % 2) * 512
            out[y0:y0 + 512, x0:x0 + 512, :3] = bleed(a[..., :3], a[..., 3])
            out[y0:y0 + 512, x0:x0 + 512, 3] = a[..., 3]
        Image.fromarray(out, "RGBA").save(OUT / f"{sp['atlas']}_bare.png", optimize=True)
        print(f"{sp['atlas']}_bare: {100 * (out[..., 3] > 128).mean():.1f} % covered")
        return
    col = np.zeros((1024, 2048, 4), np.uint8)
    nrm = np.zeros((1024, 2048, 3), np.uint8)
    tiles = []
    for k in range(4):
        a = np.asarray(Image.open(B / f"spray_{k}.png").convert("RGBA"))
        n = np.asarray(Image.open(B / f"spray_{k}_n.png").convert("RGB"))
        tiles.append((a, n))
    # one colour scale for all four tiles: foliage mean (linear) -> target
    px = np.concatenate([lin(a[..., :3])[a[..., 3] > 200] for a, _ in tiles])
    green = px[px[:, 1] > px[:, 0]]                      # foliage, not twig
    gain = lin(sp["leaves"]["target_srgb"]) / green.mean(0)
    for k, (a, n) in enumerate(tiles):
        y0, x0 = (k // 2) * 512, (k % 2) * 512
        # the gain is for foliage: twigs and petioles keep their own colour (blend by how green a pixel is)
        lc = lin(a[..., :3])
        g = np.clip((lc[..., 1] - np.maximum(lc[..., 0], lc[..., 2])) / (0.08 * lc[..., 1] + 1e-4), 0, 1)[..., None]
        rgb = srgb(lc * (1 + (gain - 1) * g))
        col[y0:y0 + 512, x0:x0 + 512, :3] = bleed(rgb, a[..., 3])
        col[y0:y0 + 512, x0:x0 + 512, 3] = a[..., 3]
        nn = n.copy()
        nn[a[..., 3] < 128] = (128, 128, 255)
        nrm[y0:y0 + 512, x0:x0 + 512] = nn
    bark = np.asarray(Image.open(B / "src" / "bark.png").convert("RGB"))
    col[:, 1024:, :3] = bark
    col[:, 1024:, 3] = 255
    nrm[:, 1024:] = np.asarray(Image.open(B / "src" / "bark_n.png").convert("RGB"))
    Image.fromarray(col, "RGBA").save(OUT / f"{sp['atlas']}.png", optimize=True)
    Image.fromarray(nrm, "RGB").save(OUT / f"{sp['atlas']}_n.png", optimize=True)
    print(f"{sp['atlas']}: leaf gain {np.round(gain, 2).tolist()}")


if __name__ == "__main__":
    main()
