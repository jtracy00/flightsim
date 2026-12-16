"""Close-range ground detail from CC0 photo-scanned materials (ambientCG, CC0 1.0 public-domain dedication).

    tools/.venv/bin/python -I tools/ground_textures.py <dir with unzipped ambientCG 1K-JPG sets>

Fetch (build time only):  curl -L -o X.zip "https://ambientcg.com/get?file=X_1K-JPG.zip"  for each id in SETS.

Writes public/assets/ground/{k}_c.jpg (detail colour) and {k}_n.png (RGBA: normal x, normal y, roughness,
height) for k = 0..4 in the world shader's material order, plus ground.json (tile size in metres, mean colour).
The colour is *flattened*: everything coarser than ~1/2 of the tile is divided out, so repeats don't show and
the orthophoto stays in charge of colour; the shader multiplies photo colour by (detail / mean).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "public" / "assets" / "ground"
# shader order: asphalt, concrete, grass, forest floor, other (bare soil / sparse)
SETS = [("Asphalt031", 1.2), ("Concrete034", 1.1), ("Grass004", 1.4), ("Ground078", 1.6), ("Ground037", 2.1)]
N = 1024


def lin(a):
    return np.where(a <= 0.04045, a / 12.92, ((a + 0.055) / 1.055) ** 2.4)


def srgb(a):
    a = np.clip(a, 0, 1)
    return np.where(a <= 0.0031308, a * 12.92, 1.055 * a ** (1 / 2.4) - 0.055)


def wrap_blur(img: np.ndarray, r: float) -> np.ndarray:
    """Periodic Gaussian blur (FFT): the textures tile, so the blur wraps around."""
    h, w = img.shape[:2]
    fy, fx = np.fft.fftfreq(h)[:, None], np.fft.fftfreq(w)[None, :]
    g = np.exp(-2 * (np.pi * r) ** 2 * (fx * fx + fy * fy))
    if img.ndim == 2:
        return np.real(np.fft.ifft2(np.fft.fft2(img) * g))
    return np.stack([np.real(np.fft.ifft2(np.fft.fft2(img[..., c]) * g)) for c in range(img.shape[2])], -1)


def main(src: Path):
    OUT.mkdir(parents=True, exist_ok=True)
    meta = []
    for k, (name, size_m) in enumerate(SETS):
        d = src / name
        f = lambda kind: Image.open(d / f"{name}_1K-JPG_{kind}.jpg").resize((N, N), Image.LANCZOS)
        c = lin(np.asarray(f("Color").convert("RGB"), np.float32) / 255)
        low = wrap_blur(c, N / 2 / 2.5)
        mean = c.reshape(-1, 3).mean(0)
        flat = c / np.maximum(low, 1e-3) * mean
        Image.fromarray((srgb(flat) * 255 + 0.5).astype(np.uint8)).save(OUT / f"{k}_c.jpg", quality=92)
        nrm = np.asarray(f("NormalGL").convert("RGB"), np.uint8)
        rough = np.asarray(f("Roughness").convert("L"), np.uint8)
        hgt = np.asarray(f("Displacement").convert("L"), np.float32)
        hgt = hgt - wrap_blur(hgt, N / 2 / 2.5) + 128          # same flattening for the relief
        rgba = np.dstack([nrm[..., 0], nrm[..., 1], rough, np.clip(hgt, 0, 255).astype(np.uint8)])
        Image.fromarray(rgba, "RGBA").save(OUT / f"{k}_n.png", optimize=True)
        meta.append({"source": f"ambientCG {name} (CC0)", "tile_m": size_m, "mean_lin": [round(float(v), 5) for v in mean]})
        print(name, "mean", np.round(mean, 4))
    (OUT / "ground.json").write_text(json.dumps({"layers": meta}, indent=1))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
