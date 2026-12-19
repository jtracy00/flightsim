"""Building surface materials (WORKPLAN 5B.4): CC0 photo-scanned sets plus a few generated ones, packed for the
facade shader as two texture arrays.

    tools/.venv/bin/python -I tools/building_materials.py            # fetch what's missing, then pack
    tools/.venv/bin/python -I tools/building_materials.py --sheet    # also renders/materials_sheet.jpg

Sources (build time only, all CC0 1.0): ambientCG (ambientcg.com) and Poly Haven (polyhaven.com). American
asphalt shingles, vinyl lap siding and standing-seam metal have no CC0 scans, so they are generated here from
their real dimensions (ours, CC0 too). Downloads go to cache/materials/<id>/ (zips unpacked there).

Writes public/assets/buildings/{k}_c.jpg (colour, sRGB) and {k}_n.png (RGBA: normal x, normal y, roughness,
height) for every layer k in LAYERS order, and materials.json: per layer its name, source, tile size in metres
(u, v), mean linear colour and mode:
  tint   - the shader keeps only the texture's detail (colour / mean) and takes the colour from the building
           (paint, vinyl, stucco, roofing whose colour comes from the photo);
  albedo - the texture's own colour, nudged toward the building's (brick, stone, slate, clay).
"""
from __future__ import annotations

import argparse
import io
import json
import math
import zipfile
from pathlib import Path

import numpy as np
import requests
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "public" / "assets" / "buildings"
CACHE = ROOT / "cache" / "materials"
UA = {"User-Agent": "material-fetch/1.0"}
N = 1024

# name, source ("acg" id | "ph" id | "gen" kind), tile (u, v) metres (None: measured from brick coursing), mode,
# target mean albedo (linear luminance) for albedo-mode layers (scans are exposed arbitrarily)
LAYERS = [
    ("vinyl_siding", ("gen", "vinyl"), (3.81, 2.032), "tint", None),
    ("brick_red", ("acg", "Bricks101"), None, "albedo", 0.13),
    ("brick_buff", ("acg", "Bricks094"), None, "albedo", 0.2),
    ("stucco", ("ph", "beige_wall_002"), (2.0, 2.0), "tint", None),
    ("cmu", ("ph", "concrete_block_wall_03"), (2.4, 2.4), "tint", None),
    ("precast", ("ph", "concrete_slab_wall_02"), (6.0, 6.0), "tint", None),
    ("metal_panel", ("acg", "CorrugatedSteel007A"), (1.8, 1.8), "tint", None),
    ("ashlar", ("acg", "Bricks066"), (3.0, 3.0), "tint", None),
    ("wood_shingle", ("acg", "WoodSiding011"), (2.0, 2.0), "tint", None),
    ("asphalt_shingle", ("gen", "shingle"), (3.0, 2.002), "tint", None),
    ("standing_seam", ("gen", "seam"), (1.6, 1.6), "tint", None),
    ("membrane", ("ph", "bitumen"), (3.0, 3.0), "tint", None),
    ("gravel", ("acg", "Gravel022"), (1.5, 1.5), "tint", None),
    ("slate", ("acg", "RoofingTiles003"), (2.0, 2.0), "albedo", 0.07),
    ("clay_tile", ("ph", "clay_roof_tiles_02"), (2.0, 2.0), "albedo", 0.22),
    ("corrugated", ("ph", "corrugated_iron_02"), (2.0, 2.0), "tint", None),
]
BRICK_COURSE_M = 0.0677          # US modular brick: 3 courses = 8 in
# how much of a tint layer's contrast the shader keeps: dressed stone and precast joints are fine and shallow, the
# scans' dark mortar lines read as brick from across a street
DETAIL = {"ashlar": 0.45, "precast": 0.6, "stucco": 0.8, "cmu": 0.8}


def lin(a):
    return np.where(a <= 0.04045, a / 12.92, ((a + 0.055) / 1.055) ** 2.4)


def srgb(a):
    a = np.clip(a, 0, 1)
    return np.where(a <= 0.0031308, a * 12.92, 1.055 * a ** (1 / 2.4) - 0.055)


def wrap_blur(img: np.ndarray, r: float) -> np.ndarray:
    h, w = img.shape[:2]
    fy, fx = np.fft.fftfreq(h)[:, None], np.fft.fftfreq(w)[None, :]
    g = np.exp(-2 * (np.pi * r) ** 2 * (fx * fx + fy * fy))
    if img.ndim == 2:
        return np.real(np.fft.ifft2(np.fft.fft2(img) * g))
    return np.stack([np.real(np.fft.ifft2(np.fft.fft2(img[..., c]) * g)) for c in range(img.shape[2])], -1)


def wrap_noise(shape, scale_px: float, rng) -> np.ndarray:
    """Tileable band-limited noise, unit variance."""
    n = wrap_blur(rng.standard_normal(shape), scale_px)
    return (n - n.mean()) / (n.std() + 1e-9)


# ---------------------------------------------------------------------------------------------- fetching
def fetch(src) -> dict:
    """Paths of colour, normal (GL), roughness and height images for one scanned set."""
    kind, sid = src
    d = CACHE / sid
    d.mkdir(parents=True, exist_ok=True)
    if kind == "acg":
        if not any(d.glob("*Color.jpg")):
            r = requests.get(f"https://ambientcg.com/get?file={sid}_1K-JPG.zip", headers=UA, timeout=300)
            r.raise_for_status()
            with zipfile.ZipFile(io.BytesIO(r.content)) as z:
                for m in z.namelist():
                    if m.lower().endswith(".jpg") and "/" not in m and ".." not in m:
                        (d / m).write_bytes(z.read(m))
        g = lambda k: next(iter(sorted(d.glob(f"*_{k}.jpg"))), None)
        return {"c": g("Color"), "n": g("NormalGL"), "r": g("Roughness"), "h": g("Displacement")}
    files = {"c": "Diffuse", "n": "nor_gl", "r": "Rough", "h": "Displacement"}
    out = {}
    meta = None
    for k, key in files.items():
        p = d / f"{key}.jpg"
        if not p.exists():
            if meta is None:
                meta = requests.get(f"https://api.polyhaven.com/files/{sid}", headers=UA, timeout=60).json()
            ent = meta.get(key, {}).get("1k", {})
            url = (ent.get("jpg") or ent.get("png") or {}).get("url")
            if not url:
                out[k] = None
                continue
            r = requests.get(url, headers=UA, timeout=300)
            r.raise_for_status()
            Image.open(io.BytesIO(r.content)).convert("RGB").save(p, quality=95)
        out[k] = p
    return out


# --------------------------------------------------------------------------------------------- generated
def gen(kind: str, tile, rng) -> tuple:
    """Colour (linear, ~mid grey with real tonal variation), height (metres), roughness (0-1) for a generated
    material, N x N, tiling."""
    tu, tv = tile
    y = (np.arange(N) + 0.5) / N * tv
    x = (np.arange(N) + 0.5) / N * tu
    X, Y = np.meshgrid(x, y)
    if kind == "vinyl":
        # double 4" Dutch-lap-free plain lap siding: 101.6 mm exposure, each lap a sloped face ending in a 12 mm
        # butt, faint embossed grain, panel ends (12 ft 6 in) overlapping once per tile
        e = 0.1016
        t = (Y % e) / e                                    # 0 at the butt (bottom of a lap) .. 1 at the top
        h = 0.012 * (1 - t) ** 0.8                         # face slopes out toward the butt
        h -= 0.002 * np.exp(-((1 - t) / 0.04) ** 2)        # lock groove under the next lap
        # embossed grain runs along u: noise blurred strongly in x only
        fy, fx = np.fft.fftfreq(N)[:, None], np.fft.fftfreq(N)[None, :]
        aniso = np.real(np.fft.ifft2(np.fft.fft2(rng.standard_normal((N, N))) * np.exp(-2 * np.pi ** 2 * ((fx * 40) ** 2 + (fy * 1.2) ** 2))))
        aniso /= aniso.std() + 1e-9
        h += 0.00015 * aniso
        joint = np.abs(((X / tu + 0.37) % 1.0) - 0.5) * tu       # metres from the panel overlap
        h += 0.0015 * (joint < 0.01)
        c = np.full((N, N, 3), 0.5) * (1 + 0.015 * aniso[..., None] + 0.02 * wrap_noise((N, N), 40, rng)[..., None])
        c *= (0.88 + 0.12 * t)[..., None] ** 0.5               # butt edge slightly darker (dirt line)
        c *= (1 - 0.5 * np.exp(-((1 - t) / 0.07) ** 2))[..., None]   # the lap above shades the top of this one
        r = np.full((N, N), 0.45) + 0.03 * aniso
        return c, h, r
    if kind == "shingle":
        # laminated architectural shingles: 143 mm exposure (5 5/8 in), random-width dark/light tabs on each
        # course, colour from granule blends, a shadow line under every course
        e = 0.143
        ncourse = int(round(tv / e))
        rows = np.minimum((Y / e).astype(int), ncourse - 1)
        t = (Y % e) / e
        h = 0.006 * (1 - t) + 0.0
        tone = np.zeros((N, N))
        tabh = np.zeros((N, N))
        for k in range(ncourse):
            # tabs: widths 0.10-0.35 m, wrapping in u, each with its own tone and its own laminate thickness
            edges = [0.0]
            while edges[-1] < tu - 0.12:
                edges.append(edges[-1] + rng.uniform(0.1, 0.35))
            edges[-1] = tu
            off = rng.uniform(0, tu)
            sel = rows == k
            xs = (X[sel] + off) % tu
            idx = np.searchsorted(edges, xs, side="right") - 1
            tones = rng.normal(0, 1, len(edges))
            lam = rng.uniform(0.3, 1.0, len(edges)) * (rng.random(len(edges)) < 0.55)
            # laminated "dragon tooth" pads cover the lower part of some tabs
            lower = t[sel] < 0.62
            tone[sel] = tones[idx] * 0.6 - 0.9 * (lower & (lam[idx] > 0))
            tabh[sel] = 0.003 * (lower & (lam[idx] > 0))
            # tab gaps: narrow dark slots between tabs (lower part only)
            dx = np.minimum(xs - np.take(edges, idx), np.take(edges, idx + 1) - xs)
            gap = (dx < 0.004) & (t[sel] < 0.55)
            tone[sel] -= 2.5 * gap
            tabh[sel] -= 0.004 * gap
        h += tabh
        shadow = np.exp(-(t / 0.05) ** 2)                      # the course's butt edge (t = 0) shades what's under it
        gran = wrap_noise((N, N), 0.7, rng)                    # granules ~1-2 mm
        speck = (rng.random((N, N)) < 0.04) * rng.normal(0, 1, (N, N))
        lum = 0.5 * np.exp(0.17 * tone + 0.12 * gran + 0.15 * speck) * (1 - 0.35 * shadow)
        tint = 1 + 0.03 * wrap_noise((N, N), 30, rng)[..., None] * np.array([1.0, 0.6, -0.4])
        c = lum[..., None] * tint
        h += 0.0006 * gran
        r = np.clip(0.88 + 0.04 * gran, 0, 1)
        return c, h, r
    if kind == "seam":
        # standing-seam metal: 406 mm (16 in) pans, 25 mm seams, slight oil-canning in the pans
        p = 0.406
        d = np.abs(((X / p) % 1.0) - 0.5) * p                 # metres from the pan centre... seam at d = p/2
        s = p / 2 - d
        h = 0.025 * np.exp(-(s / 0.006) ** 2) + 0.0015 * wrap_noise((N, N), 60, rng) * (s > 0.02)
        h += 0.0008 * np.exp(-((s - 0.03) / 0.004) ** 2)      # stiffening rib beside each seam
        c = np.full((N, N, 3), 0.5) * (1 + 0.04 * wrap_noise((N, N), 80, rng)[..., None])
        r = np.full((N, N), 0.35) + 0.05 * wrap_noise((N, N), 50, rng)
        return c, h, r
    raise ValueError(kind)


def normal_from_height(h: np.ndarray, tile) -> np.ndarray:
    tu, tv = tile
    dx = (np.roll(h, -1, 1) - np.roll(h, 1, 1)) / (2 * tu / N)
    dy = (np.roll(h, -1, 0) - np.roll(h, 1, 0)) / (2 * tv / N)
    # image rows run down = -v; GL normal maps: +y is up the image
    n = np.dstack([-dx, dy, np.ones_like(h)])
    n /= np.linalg.norm(n, axis=2, keepdims=True)
    return n


def course_period(img: np.ndarray) -> float:
    """Brick course height in pixels from the vertical autocorrelation of the height/luma map."""
    a = img - img.mean()
    prof = a.mean(1)
    ac = np.real(np.fft.ifft(np.abs(np.fft.fft(prof)) ** 2))
    ac /= ac[0]
    lo = 20                                   # a course spans 20+ px at 1K (scans cover 0.5-3 m)
    k = lo + int(np.argmax(ac[lo:N // 3]))
    # first strong peak, not a multiple: walk back to the smallest peak with most of the max
    for m in range(2, 6):
        kk = int(round(k / m))
        if kk >= lo and ac[max(kk - 2, 0):kk + 3].max() > 0.6 * ac[k]:
            k = kk + int(np.argmax(ac[kk - 2:kk + 3])) - 2
    return float(k)


# ------------------------------------------------------------------------------------------------- pack
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sheet", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(5)
    meta = []
    previews = []
    for k, (name, src, tile, mode, target) in enumerate(LAYERS):
        if src[0] == "gen":
            c, h, rough = gen(src[1], tile, rng)
            if src[1] in ("vinyl", "shingle"):
                # generated with t = 0 (the butt) at the top of each period; image rows run down the wall, so flip
                # to put each lap's and course's butt edge at its bottom
                c, h, rough = c[::-1].copy(), h[::-1].copy(), rough[::-1].copy()
            nrm = normal_from_height(h, tile)
            hh = (h - h.min()) / max(np.ptp(h), 1e-6)
            source = "generated (tools/building_materials.py, CC0)"
        else:
            p = fetch(src)
            load = lambda q, m="RGB": np.asarray(Image.open(q).convert(m).resize((N, N), Image.LANCZOS), np.float32) / 255
            c = lin(load(p["c"]))
            hh = load(p["h"], "L") if p.get("h") else c.mean(2)
            if tile is None:
                per = course_period(hh if p.get("h") else c.mean(2))
                t = N / per * BRICK_COURSE_M
                tile = (t, t)
                print(f"  {name}: course {per:.1f} px -> tile {t:.2f} m")
            nrm = load(p["n"]) * 2 - 1 if p.get("n") else normal_from_height(hh * 0.01, tile)
            rough = load(p["r"], "L") if p.get("r") else np.full((N, N), 0.8)
            source = f"{'ambientCG' if src[0] == 'acg' else 'Poly Haven'} {src[1]} (CC0)"
        # flatten big-scale shading the scan carries (repeats show otherwise), keep detail
        low = wrap_blur(c, N / 2 / 2.5)
        mean = c.reshape(-1, 3).mean(0)
        c = c / np.maximum(low, 1e-4) * mean
        if mode == "albedo" and target:
            c *= target / max(float(np.dot(mean, [0.2126, 0.7152, 0.0722])), 1e-4)
            mean = c.reshape(-1, 3).mean(0)
        hh = hh - wrap_blur(hh, N / 2 / 2.5)
        hh = (hh - hh.min()) / max(np.ptp(hh), 1e-6)
        col8 = (srgb(c) * 255 + 0.5).astype(np.uint8)
        Image.fromarray(col8).save(OUT / f"{k}_c.jpg", quality=92)
        n8 = np.clip((nrm[..., :2] * 0.5 + 0.5) * 255 + 0.5, 0, 255).astype(np.uint8)
        rgba = np.dstack([n8, (np.clip(rough, 0, 1) * 255).astype(np.uint8), (hh * 255).astype(np.uint8)])
        Image.fromarray(rgba, "RGBA").save(OUT / f"{k}_n.png", optimize=True)
        meta.append({"name": name, "source": source, "tile_m": [round(tile[0], 4), round(tile[1], 4)], "mode": mode,
                     "detail": DETAIL.get(name, 1.0),
                     "mean_lin": [round(float(v), 5) for v in mean]})
        print(k, name, tile, mode, np.round(mean, 4))
        if a.sheet:
            lit = np.clip(0.55 + 0.45 * (nrm[..., 0] * -0.6 + nrm[..., 1] * 0.6), 0, 1.4)[..., None]
            show = srgb(c / max(mean.max(), 1e-3) * 0.45 * lit)
            previews.append((name, Image.fromarray((show * 255).astype(np.uint8)).resize((256, 256))))
    (OUT / "materials.json").write_text(json.dumps({"n": N, "layers": meta}, indent=1))
    if a.sheet:
        cols = 8
        sheet = Image.new("RGB", (cols * 256, math.ceil(len(previews) / cols) * 272), "white")
        for i, (nm, im) in enumerate(previews):
            x, y = (i % cols) * 256, (i // cols) * 272
            sheet.paste(im, (x, y))
            ImageDraw.Draw(sheet).text((x + 3, y + 258), f"{i} {nm}", fill="black")
        sheet.save(ROOT / "renders" / "materials_sheet.jpg", quality=88)


if __name__ == "__main__":
    main()
