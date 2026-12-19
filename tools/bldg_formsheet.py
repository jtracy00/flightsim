"""Roof-shape check sheet (WORKPLAN 5B.3): for sampled pitched building parts, the photo and a lidar hillshade side
by side, with the outline, each wing's ridge line and its detected form drawn on. For judging the classifier by
eye between rounds of hand labels.

    tools/.venv/bin/python -I tools/bldg_formsheet.py pax [--n 24] [--seed 4] [--tile 249_256] [--out renders/x.jpg]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import rasterio
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bldg  # noqa: E402
import metrics  # noqa: E402
import region  # noqa: E402
from webtiles import ROOT, cache_dir, world  # noqa: E402

ROOT_DIR = Path(__file__).resolve().parents[1]
PXS = 320
SIZE_M = 40.0


def chm_crop(w, cx: float, cy: float, size: float) -> np.ndarray:
    """0.5 m CHM (roofs and crowns; this lidar has no building class) around (cx, cy), north up."""
    S = ROOT / 2 ** 9
    lid = cache_dir(w) / "lidar"
    n = int(size / 0.5)
    out = np.full((n, n), -9999, np.float32)
    x0, y1 = cx - size / 2, cy + size / 2
    rows = (y1 - (np.arange(n) + 0.5) * 0.5)
    cols = (x0 + (np.arange(n) + 0.5) * 0.5)
    ti = np.floor((cols + ROOT / 2) / S).astype(int)
    tj = np.floor((rows + ROOT / 2) / S).astype(int)
    for i in np.unique(ti):
        for j in np.unique(tj):
            p = lid / f"{i}_{j}_chm.tif"
            if not p.exists():
                continue
            with rasterio.open(p) as src:
                a = src.read(1)
                res = src.res[0]
            tx0, ty1 = -ROOT / 2 + i * S, -ROOT / 2 + (j + 1) * S
            cm, rm = ti == i, tj == j
            cc = ((cols[cm] - tx0) / res).astype(int).clip(0, a.shape[1] - 1)
            rr = ((ty1 - rows[rm]) / res).astype(int).clip(0, a.shape[0] - 1)
            out[np.ix_(rm, cm)] = a[np.ix_(rr, cc)]
    from scipy import ndimage
    ok = out > -1
    if ok.any() and (~ok).any():
        out, _ = bldg.fill_gaps(out, ok)
    return out


def hillshade(z: np.ndarray) -> np.ndarray:
    gy, gx = np.gradient(z, 0.5)
    az, alt = math.radians(315), math.radians(40)
    sl = np.arctan(np.hypot(gx, gy))
    asp = np.arctan2(-gx, gy)
    hs = np.sin(alt) * np.cos(sl) + np.cos(alt) * np.sin(sl) * np.cos(az - asp)
    tint = np.clip(z / 12.0, 0, 1)
    g = np.clip(hs, 0, 1) * 255
    return np.stack([g * (0.6 + 0.4 * tint), g, g * (1.0 - 0.3 * tint)], -1).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("region")
    ap.add_argument("--n", type=int, default=24)
    ap.add_argument("--seed", type=int, default=4)
    ap.add_argument("--tile")
    ap.add_argument("--out")
    ap.add_argument("--labels", action="store_true", help="the hand-labelled roofs, with your answer on each")
    a = ap.parse_args()
    w = world(a.region)
    recs = []
    for f in sorted((region.region_dir(a.region) / "b").glob("*.json")):
        if a.tile and f.stem != a.tile:
            continue
        for r in json.loads(f.read_text())["b"]:
            if isinstance(r, dict) and r["f"] != bldg.FLAT and r["t"] in (bldg.HOUSE, bldg.ROWHOUSE):
                recs.append(r)
    rng = np.random.default_rng(a.seed)
    pick = [recs[k] for k in rng.choice(len(recs), min(a.n, len(recs)), replace=False)]
    notes = [""] * len(pick)
    if a.labels:
        lab = ROOT_DIR / "reference" / "labels" / a.region
        st = json.loads((lab / "bldg_set.json").read_text())
        ans = json.loads((lab / "bldg_answers.json").read_text()).get("roofs", {})
        allr = [r for f in sorted((region.region_dir(a.region) / "b").glob("*.json")) for r in json.loads(f.read_text())["b"]]
        cen = np.array([np.mean(bldg.rec_ring(r), 0) for r in allr])
        pick, notes = [], []
        for it in st["roofs"]:
            an = ans.get(it["id"])
            if not an or not an.get("form") or "centre" not in it:
                continue
            k = int(np.argmin(np.hypot(*(cen - np.array(it["centre"])).T)))
            pick.append(allr[k])
            notes.append(f"you: {an['form']}")
    tiles = []
    for r, note in zip(pick, notes):
        ring = bldg.rec_ring(r)
        cx, cy = float(np.mean([p[0] for p in ring])), float(np.mean([p[1] for p in ring]))
        img, _, _ = metrics.ortho(a.region, cx, cy, SIZE_M, SIZE_M, (PXS, PXS))
        ph = Image.fromarray(img.astype(np.uint8))
        hs = Image.fromarray(hillshade(chm_crop(w, cx, cy, SIZE_M))).resize((PXS, PXS))
        m = SIZE_M / PXS
        to = lambda x, y: ((x - (cx - SIZE_M / 2)) / m, ((cy + SIZE_M / 2) - y) / m)
        for im in (ph, hs):
            d = ImageDraw.Draw(im)
            d.line([to(*p) for p in ring + [ring[0]]], fill=(255, 220, 0), width=2)
            ua = r["a"]
            u = (math.cos(ua), math.sin(ua))
            v = (u[1], -u[0])
            for q in r.get("q") or []:
                qx, qy, hu, hv, form, axis = q[:6]
                # axis 0: ridge along u (the aligned cols direction)
                if axis == 0:
                    L_ = hu - (hv if form in (bldg.HIP, bldg.PYRAMID) else 0)
                    p0, p1 = (qx - u[0] * L_, qy - u[1] * L_), (qx + u[0] * L_, qy + u[1] * L_)
                else:
                    L_ = hv - (hu if form in (bldg.HIP, bldg.PYRAMID) else 0)
                    p0, p1 = (qx - v[0] * L_, qy - v[1] * L_), (qx + v[0] * L_, qy + v[1] * L_)
                d.line([to(*p0), to(*p1)], fill=(255, 60, 60), width=2)
                d.text(to(qx, qy), bldg.FORMS[form][:4], fill=(0, 255, 255))
        cell = Image.new("RGB", (PXS * 2, PXS))
        cell.paste(ph, (0, 0))
        cell.paste(hs, (PXS, 0))
        ImageDraw.Draw(cell).text((4, 4), f"{bldg.FORMS[r['f']]} e{r['e']:.1f} r{r['r']:.1f} @{cx:.0f},{cy:.0f}  {note}", fill=(255, 255, 0))
        tiles.append(cell)
    cols = 3
    out = Image.new("RGB", (cols * PXS * 2, math.ceil(len(tiles) / cols) * PXS))
    for k, t in enumerate(tiles):
        out.paste(t, ((k % cols) * PXS * 2, (k // cols) * PXS))
    dst = Path(a.out) if a.out else ROOT_DIR / "renders" / f"forms_{a.region}.jpg"
    out.save(dst, quality=86)
    print(dst)


if __name__ == "__main__":
    main()
