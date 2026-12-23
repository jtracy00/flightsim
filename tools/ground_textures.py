"""Close-range ground detail from CC0 photo scans (Poly Haven and ambientCG, both CC0 1.0) and a synthetic relief map.

    tools/.venv/bin/python -I tools/ground_textures.py <dir>

<dir> holds, for a Poly Haven id X: X_c.jpg, X_n.jpg, X_r.jpg, X_h.jpg (Diffuse, nor_gl, Rough, Displacement at 2k from
https://api.polyhaven.com/files/X), and for an ambientCG id its unzipped 1K-JPG set in <dir>/<id>/. Build time only.

Writes public/assets/ground/{k}_c.jpg (detail colour) and {k}_n.png (RGBA: normal x, normal y, roughness, height) for each
layer in the world shader's order, ground.json (tile size in metres, mean colour), and relief_0.png / relief_1.png: what
lies between the scans (under ~0.5 m) and the 0.3 m photo, which neither shows: grass tussocks, soil clods and stones over
a 24 m tile (heights, then their slopes).
The colour is *flattened*: everything coarser than ~a third of the tile is divided out, so repeats don't show and the
orthophoto stays in charge of colour; the shader multiplies photo colour by (detail / mean).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "public" / "assets" / "ground"
# shader order: asphalt, concrete, green grass, forest floor, bare soil, dry grass, stony desert sand, gravel
SETS = [("asphalt_04", 4.04), ("Concrete034", 1.1), ("grass_ground", 2.51), ("forest_leaves_03", 2.3), ("dry_ground_rocks", 4.0),
        ("withered_grass", 2.0), ("gravelly_sand", 2.48), ("gravel_ground_01", 3.0)]
RELIEF_M = 24.0          # relief tile (m)
SLOPE_MAX = 1.5          # slope stored as 0..1 over -SLOPE_MAX..SLOPE_MAX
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


def noise(rng, lo_m: float, hi_m: float, n=N) -> np.ndarray:
    """Periodic noise with wavelengths between lo_m and hi_m, zero mean, unit deviation."""
    f = np.hypot(np.fft.fftfreq(n)[:, None], np.fft.fftfreq(n)[None, :]) * n / RELIEF_M      # cycles per metre
    band = np.where((f > 1 / hi_m) & (f < 1 / lo_m), 1 / np.maximum(f, 1e-6), 0)
    a = np.real(np.fft.ifft2(np.fft.fft2(rng.standard_normal((n, n))) * band))
    return a / a.std()


def domes(rng, count: int, r_lo: float, r_hi: float, squash=0.5) -> np.ndarray:
    """Heights (m) of `count` half-buried domes on the tile, radii from a power law (many small, few large)."""
    px = RELIEF_M / N
    h = np.zeros((N, N), np.float32)
    u = rng.random(count)
    rad = (r_lo ** -1.8 + u * (r_hi ** -1.8 - r_lo ** -1.8)) ** (-1 / 1.8)
    for r, x, y, ax, an in zip(rad, rng.random(count) * N, rng.random(count) * N, rng.uniform(0.6, 1, count), rng.random(count) * np.pi):
        k = int(r / px) + 2
        yy, xx = np.mgrid[-k:k + 1, -k:k + 1]
        dx, dy = (xx + int(x) - x) * px, (yy + int(y) - y) * px
        a, b = dx * np.cos(an) + dy * np.sin(an), (dy * np.cos(an) - dx * np.sin(an)) / ax
        d = 1 - (a * a + b * b) / (r * r)
        iy, ix = np.ix_((np.arange(-k, k + 1) + int(y)) % N, (np.arange(-k, k + 1) + int(x)) % N)
        h[iy, ix] = np.maximum(h[iy, ix], np.sqrt(np.maximum(d, 0)) * r * squash)
    return h


def relief() -> None:
    rng = np.random.default_rng(14)
    px = RELIEF_M / N
    # grass: ragged tufts 5-25 cm across, crowded in some places and thin in others (smooth domes read as cobbles)
    crowd = np.clip(0.5 + 0.5 * noise(rng, 0.8, 5), 0.1, 1)
    tuft = domes(rng, 60000, 0.03, 0.14, 0.5) * (0.3 + 0.7 * crowd)
    grass = tuft * (1 + 0.55 * noise(rng, 0.045, 0.14)) + 0.014 * noise(rng, 0.045, 0.2) + 0.014 * noise(rng, 0.2, 0.9)
    # soil: low swells and rills with stones of 4-30 cm lying on it, in drifts
    drift = np.clip(0.5 + 0.7 * noise(rng, 1.0, 6), 0, 1)
    soil = domes(rng, 9000, 0.03, 0.16, 0.5) * np.clip((drift - 0.3) * 4, 0, 1) + 0.014 * noise(rng, 0.08, 1.2)
    out0, out1 = [], []
    for h in (grass, soil):
        h = h - wrap_blur(h, 0.7 / px)               # the photo holds what is wider than about a metre
        sx = (np.roll(h, -1, 1) - np.roll(h, 1, 1)) / (2 * px)
        sy = (np.roll(h, -1, 0) - np.roll(h, 1, 0)) / (2 * px)
        out0.append(np.clip(0.5 + h / h.std() / 6, 0, 1))
        out1 += [np.clip(0.5 + v / SLOPE_MAX / 2, 0, 1) for v in (sx, sy)]
    # third: where dry stems or bare soil show between the green (patches 0.3-3 m); fourth: slow tone
    out0 += [np.clip(0.5 + noise(rng, 0.25, 3) / 6, 0, 1), np.clip(0.5 + noise(rng, 1.5, 12) / 6, 0, 1)]
    for k, o in enumerate((out0, out1)):
        Image.fromarray((np.dstack(o) * 255 + 0.5).astype(np.uint8), "RGBA").save(OUT / f"relief_{k}.png", optimize=True)


def main(src: Path):
    OUT.mkdir(parents=True, exist_ok=True)
    meta = []
    for k, (name, size_m) in enumerate(SETS):
        if (src / name).is_dir():
            who = "ambientCG"
            f = lambda kind: Image.open(src / name / f"{name}_1K-JPG_{kind}.jpg")
        else:
            who = "Poly Haven"
            f = lambda kind: Image.open(src / f"{name}_{dict(Color='c', NormalGL='n', Roughness='r', Displacement='h')[kind]}.jpg")
        g, f = f, lambda kind: g(kind).convert("L" if kind in ("Roughness", "Displacement") else "RGB").resize((N, N), Image.LANCZOS)
        c = lin(np.asarray(f("Color").convert("RGB"), np.float32) / 255)
        low = wrap_blur(c, N / 6)
        mean = c.reshape(-1, 3).mean(0)
        flat = c / np.maximum(low, 1e-3) * mean
        Image.fromarray((srgb(flat) * 255 + 0.5).astype(np.uint8)).save(OUT / f"{k}_c.jpg", quality=92)
        nrm = np.asarray(f("NormalGL").convert("RGB"), np.uint8)
        rough = np.asarray(f("Roughness").convert("L"), np.uint8)
        hgt = np.asarray(f("Displacement").convert("L"), np.float32)
        hgt = hgt - wrap_blur(hgt, N / 2 / 2.5) + 128          # same flattening for the relief
        rgba = np.dstack([nrm[..., 0], nrm[..., 1], rough, np.clip(hgt, 0, 255).astype(np.uint8)])
        Image.fromarray(rgba, "RGBA").save(OUT / f"{k}_n.png", optimize=True)
        meta.append({"source": f"{who} {name} (CC0)", "tile_m": size_m, "mean_lin": [round(float(v), 5) for v in mean]})
        print(name, "mean", np.round(mean, 4))
    relief()
    (OUT / "ground.json").write_text(json.dumps({"layers": meta, "relief": {"tile_m": RELIEF_M, "slope_max": SLOPE_MAX}}, indent=1))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
