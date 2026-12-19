"""Facade look against real photos (WORKPLAN 5B.4): the same statistics on sim shots and on reference photos of the
same kind of view, and a side-by-side sheet.

    tools/.venv/bin/python -I tools/facade_compare.py <tag> --kind street|house|oblique [--region nyc] [--shots a,b]

References come from reference/regions/buildings_census.json (entries with use: true and the matching kind and
region); sim shots from renders/<tag>/. Both are cut to the built part of the frame: sky (bright, blue, smooth,
touching the top) and vegetation (excess green) are masked out.

Statistics, per image, on the built pixels:
  lum_med, lum_iqr   linear luminance after a per-image exposure normalisation (the 90th percentile of the whole
                     frame -> 0.8), so a photo's exposure and the sim's tone curve cancel
  chroma             median |a*b*| (CIELAB chroma) of the built pixels: how colourful the city is
  warm               share of built pixels with hue in the brick/brownstone range (a* > 8, b* > 8)
  detail_fine/coarse RMS of band-passed log luminance at 1-2 px and 4-16 px of a 1280 px wide frame: how busy
                     the surfaces are (flat procedural walls score low)
Writes renders/<tag>/facade_<kind>.json and renders/<tag>/facade_<kind>.jpg.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]
CENSUS = ROOT / "reference" / "regions" / "buildings_census.json"
PHOTOS = ROOT / "reference" / "regions" / "photos"
W = 1280


def lin(a):
    return np.where(a <= 0.04045, a / 12.92, ((a + 0.055) / 1.055) ** 2.4)


def lab(rgb_lin):
    M = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]])
    xyz = rgb_lin @ M.T / np.array([0.9505, 1.0, 1.089])
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


def load(p: Path, crop=None) -> np.ndarray:
    im = Image.open(p).convert("RGB")
    if crop:
        w, h = im.size
        im = im.crop((int(crop[0] * w), int(crop[1] * h), int(crop[2] * w), int(crop[3] * h)))
    h = int(round(im.size[1] * W / im.size[0]))
    return np.asarray(im.resize((W, h), Image.LANCZOS), np.float32) / 255


def built_mask(a: np.ndarray) -> np.ndarray:
    L = lin(a)
    lum = L @ [0.2126, 0.7152, 0.0722]
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    exg = 2 * g - r - b
    veg = exg > 0.07
    var = ndimage.uniform_filter(lum ** 2, 9) - ndimage.uniform_filter(lum, 9) ** 2
    sat = a.max(2) - a.min(2)
    # clear (blue) or overcast (bright, grey, smooth) sky, in regions that reach the top of the frame
    skyish = ((b > r + 0.02) | (sat < 0.08)) & (lum > np.percentile(lum, 50)) & (var < 4e-4)
    lab_, n = ndimage.label(skyish)
    top = np.unique(lab_[:3][lab_[:3] > 0])
    sky = np.isin(lab_, top)
    sky = ndimage.binary_dilation(sky, iterations=2)
    m = ~(veg | sky)
    return ndimage.binary_opening(m, iterations=2)


def stats(a: np.ndarray, skip_bottom: float = 0.0) -> dict:
    m = built_mask(a)
    if skip_bottom > 0:            # street views: the pavement fills the bottom of the frame in sim and photo alike
        m[int((1 - skip_bottom) * m.shape[0]):] = False
    L = lin(a)
    lum = L @ [0.2126, 0.7152, 0.0722]
    k = 0.8 / max(np.percentile(lum[m], 90) if m.sum() > 500 else np.percentile(lum, 90), 1e-3)   # built area's own exposure
    lum_n = lum * k
    lg = np.log(np.maximum(lum, 1e-4))
    fine = ndimage.gaussian_filter(lg, 1.0) - ndimage.gaussian_filter(lg, 2.0)
    coarse = ndimage.gaussian_filter(lg, 4.0) - ndimage.gaussian_filter(lg, 16.0)
    me = ndimage.binary_erosion(m, iterations=8)
    if me.sum() < 500:
        me = m
    Lb = lab(np.clip(L * k, 0, 1))
    ch = np.hypot(Lb[..., 1], Lb[..., 2])
    q = lambda x, p: float(np.percentile(x[m], p)) if m.any() else float("nan")
    return {"built": round(float(m.mean()), 3),
            "lum_med": round(q(lum_n, 50), 4), "lum_iqr": round(q(lum_n, 75) - q(lum_n, 25), 4),
            "chroma": round(q(ch, 50), 2),
            "warm": round(float(((Lb[..., 1] > 8) & (Lb[..., 2] > 8))[m].mean()) if m.any() else float("nan"), 3),
            "detail_fine": round(float(np.sqrt((fine[me] ** 2).mean())) if me.any() else float("nan"), 4),
            "detail_coarse": round(float(np.sqrt((coarse[me] ** 2).mean())) if me.any() else float("nan"), 4)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tag")
    ap.add_argument("--kind", required=True)
    ap.add_argument("--region", default=None)
    ap.add_argument("--shots", default=None)
    ap.add_argument("--skip-bottom", type=float, default=None, help="fraction of the frame bottom left out (default 0.3 for street)")
    a = ap.parse_args()
    sb = a.skip_bottom if a.skip_bottom is not None else (0.3 if a.kind == "street" else 0.0)
    census = json.loads(CENSUS.read_text())["photos"]
    refs = [c for c in census if c.get("use") and c.get("kind") == a.kind and (not a.region or c.get("region") == a.region)]
    rdir = ROOT / "renders" / a.tag
    shots = a.shots.split(",") if a.shots else [p.stem for p in sorted(rdir.glob("*.png")) if not p.stem.endswith("_ortho")]
    out = {"refs": {}, "sim": {}}
    imgs = []
    for c in refs:
        p = PHOTOS / c["file"]
        if not p.exists():
            continue
        im = load(p, c.get("crop"))
        out["refs"][c["file"]] = stats(im, sb)
        imgs.append(("ref", Path(c["file"]).stem[:40], im))
    for s in shots:
        im = load(rdir / f"{s}.png")
        out["sim"][s] = stats(im, sb)
        imgs.append(("sim", s, im))
    summ = {}
    for side in ("refs", "sim"):
        vals = list(out[side].values())
        if vals:
            summ[side] = {k: round(float(np.nanmedian([v[k] for v in vals])), 4) for k in vals[0]}
    if "refs" in summ and "sim" in summ:
        summ["sim_over_ref"] = {k: round(summ["sim"][k] / summ["refs"][k], 3) if summ["refs"][k] else None for k in summ["sim"]}
    out["summary"] = summ
    (rdir / f"facade_{a.kind}.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(summ, indent=1))
    # sheet: refs on top rows, sim below, 4 across
    th = 300
    tiles = []
    for side, name, im in imgs:
        t = Image.fromarray((im * 255).astype(np.uint8))
        t.thumbnail((400, th))
        cell = Image.new("RGB", (400, th + 16), "white")
        cell.paste(t, (0, 0))
        ImageDraw.Draw(cell).text((3, th + 2), f"{side}: {name}", fill="black")
        tiles.append(cell)
    if tiles:
        cols = 4
        sheet = Image.new("RGB", (cols * 400, ((len(tiles) + cols - 1) // cols) * (th + 16)), "white")
        for i, t in enumerate(tiles):
            sheet.paste(t, ((i % cols) * 400, (i // cols) * (th + 16)))
        sheet.save(rdir / f"facade_{a.kind}.jpg", quality=85)


if __name__ == "__main__":
    main()
