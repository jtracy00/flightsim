"""How far each building's lidar outline sits from its roof in the photo (WORKPLAN 5B.2/5B.5).

The ortho and the lidar disagree in two ways:
  - the photo's ground is off by a few metres (NAIP's horizontal accuracy is metres, not decimetres), the same
    for everything nearby;
  - roofs lean away from the camera's nadir by height x distance / flying height (relief displacement), so a
    roof's shift grows with its height.

Per building part: rasterise its outline at the photo's 0.3125 m and find the shift (within +-SEARCH_M) that puts
the outline on the strongest photo edges. Per 320 m block, fit shift = e + k * height to the confident parts
(robust least squares), so e is the block's ground offset and k its lean per metre of height.

    tools/.venv/bin/python -I tools/bldg_register.py pax            # measure, write cache/<r>/bldg_shift.json
    tools/.venv/bin/python -I tools/bldg_register.py pax --sheet N  # also a contact sheet of N parts, before/after
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bldg  # noqa: E402
import metrics  # noqa: E402
import region  # noqa: E402

ROOT_DIR = Path(__file__).resolve().parents[1]
PX = 0.3125                 # level-13 photo pixel (m)
BLOCK = 320.0               # fit cell (m): one level-11 tile
MARGIN = 24.0               # photo read past the block (m), for parts on its edge and the search
SEARCH_M = 6.0              # largest shift searched (m)
MIN_M2 = 40.0               # smaller parts have too little outline to place
PEAK_MIN = 1.25             # confident: best edge score over the median score of all shifts


def records(slug: str, only: set[str] | None = None) -> list[dict]:
    out = []
    for f in sorted((region.region_dir(slug) / "b").glob("*.json")):
        if only and f.stem not in only:
            continue
        for k, r in enumerate(json.loads(f.read_text())["b"]):
            inf = bldg.rec_info(r)
            ring = inf["ring"]
            if len(ring) < 3:
                continue
            a = np.array(ring)
            area = 0.5 * abs(np.dot(a[:, 0], np.roll(a[:, 1], 1)) - np.dot(a[:, 1], np.roll(a[:, 0], 1)))
            if area < MIN_M2:
                continue
            inf.update(tile=f.stem, idx=k, area=area, cx=float(a[:, 0].mean()), cy=float(a[:, 1].mean()))
            out.append(inf)
    return out


def edges(img: np.ndarray) -> np.ndarray:
    """Photo edge strength: gradient magnitude of luminance, lightly blurred (an edge is ~2 px wide at 0.3 m)."""
    lum = img @ np.array([0.3, 0.59, 0.11], np.float32)
    lum = ndimage.gaussian_filter(lum, 0.8)
    g = np.hypot(ndimage.sobel(lum, 1), ndimage.sobel(lum, 0))
    return ndimage.gaussian_filter(g, 0.8)


def outline_px(ring, x0: float, y1: float, shape) -> np.ndarray:
    """Pixels (row, col) on the outline, in the block mosaic's frame."""
    im = Image.new("L", (shape[1], shape[0]), 0)
    ImageDraw.Draw(im).line([((x - x0) / PX, (y1 - y) / PX) for x, y in ring] + [((ring[0][0] - x0) / PX, (y1 - ring[0][1]) / PX)],
                            fill=1, width=1)
    return np.argwhere(np.asarray(im) > 0)


def best_shift(G: np.ndarray, pts: np.ndarray) -> tuple[float, float, float]:
    """(dx, dy) in metres (east, north) maximising mean edge strength on the shifted outline, and the peak ratio."""
    n = int(SEARCH_M / PX)
    d = np.arange(-n, n + 1)
    rr = pts[:, 0][None, None, :] + d[:, None, None]            # rows shift (south positive)
    cc = pts[:, 1][None, None, :] + d[None, :, None]
    ok = (rr >= 0) & (rr < G.shape[0]) & (cc >= 0) & (cc < G.shape[1])
    v = np.where(ok, G[np.clip(rr, 0, G.shape[0] - 1), np.clip(cc, 0, G.shape[1] - 1)], 0.0)
    sc = v.sum(-1) / np.maximum(ok.sum(-1), 1)
    i, j = np.unravel_index(np.argmax(sc), sc.shape)
    peak = float(sc[i, j] / max(np.median(sc), 1e-6))
    return float(d[j] * PX), float(-d[i] * PX), peak


def fit_block(parts: list[dict]) -> dict:
    """shift = e + k * h (h: eave height), IRLS with Huber weights; k only when heights vary enough."""
    good = [p for p in parts if p["peak"] >= PEAK_MIN]
    if len(good) < 3:
        return {"n": len(good), "e": None, "k": None}
    h = np.array([p["eave"] for p in good])
    s = np.array([[p["dx"], p["dy"]] for p in good])
    w = np.array([min(4.0, p["peak"] - 1.0) for p in good])
    lean = h.std() > 3.0
    A = np.stack([np.ones_like(h), h], 1) if lean else np.ones((len(h), 1))
    wt = np.ones(len(h))
    for _ in range(10):
        W = (w * wt)[:, None]
        X, *_ = np.linalg.lstsq(A * W, s * W, rcond=None)
        r = np.hypot(*(s - A @ X).T)
        wt = np.minimum(1.0, 1.0 / np.maximum(r, 1e-6))        # Huber at 1 m
    e = X[0]
    k = X[1] if lean else np.zeros(2)
    res = float(np.median(np.hypot(*(s - A @ X).T)))
    return {"n": len(good), "e": [round(float(e[0]), 2), round(float(e[1]), 2)],
            "k": [round(float(k[0]), 4), round(float(k[1]), 4)], "resid_m": round(res, 2), "lean_fit": bool(lean)}


def measure(slug: str, only: set[str] | None = None):
    recs = records(slug, only)
    by: dict[tuple[int, int], list] = {}
    for r in recs:
        by.setdefault((math.floor(r["cx"] / BLOCK), math.floor(r["cy"] / BLOCK)), []).append(r)
    blocks = {}
    for n, ((bi, bj), parts) in enumerate(sorted(by.items())):
        x0, y0 = bi * BLOCK - MARGIN, bj * BLOCK - MARGIN
        size = BLOCK + 2 * MARGIN
        npx = int(round(size / PX))
        try:
            img, L, px = metrics.ortho(slug, x0 + size / 2, y0 + size / 2, size, size, (npx, npx))
        except SystemExit:
            continue
        G = edges(img)
        for p in parts:
            pts = outline_px(p["ring"], x0, y0 + size, G.shape)
            if len(pts) < 20:
                p.update(dx=0.0, dy=0.0, peak=0.0)
                continue
            p["dx"], p["dy"], p["peak"] = best_shift(G, pts)
        blocks[f"{bi}_{bj}"] = {**fit_block(parts), "parts": len(parts)}
        if n % 25 == 0:
            print(f"  block {n + 1}/{len(by)}", flush=True)
    return recs, blocks


def sheet(slug: str, recs: list[dict], blocks: dict, n: int, dst: Path):
    rng = np.random.default_rng(5)
    pick = [recs[k] for k in rng.choice(len(recs), min(n, len(recs)), replace=False)]
    tiles = []
    for p in pick:
        size = 48.0
        img, _, _ = metrics.ortho(slug, p["cx"], p["cy"], size, size, (384, 384))
        im = Image.fromarray(img.astype(np.uint8))
        d = ImageDraw.Draw(im)
        b = blocks.get(f"{math.floor(p['cx'] / BLOCK)}_{math.floor(p['cy'] / BLOCK)}", {})
        fx, fy = (0.0, 0.0)
        if b.get("e"):
            fx, fy = b["e"][0] + b["k"][0] * p["eave"], b["e"][1] + b["k"][1] * p["eave"]
        m = size / 384
        to = lambda x, y, sx=0.0, sy=0.0: ((x + sx - (p["cx"] - size / 2)) / m, ((p["cy"] + size / 2) - (y + sy)) / m)
        ring = p["ring"] + [p["ring"][0]]
        d.line([to(x, y) for x, y in ring], fill=(255, 220, 0), width=2)                 # lidar
        d.line([to(x, y, fx, fy) for x, y in ring], fill=(0, 255, 255), width=2)         # block fit
        d.text((4, 4), f"part {p['dx']:+.1f},{p['dy']:+.1f} pk {p['peak']:.2f}  fit {fx:+.1f},{fy:+.1f}", fill=(255, 255, 255))
        tiles.append(im)
    cols = 4
    out = Image.new("RGB", (cols * 384, math.ceil(len(tiles) / cols) * 384))
    for k, t in enumerate(tiles):
        out.paste(t, ((k % cols) * 384, (k // cols) * 384))
    out.save(dst, quality=88)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("region")
    ap.add_argument("--sheet", type=int, default=0)
    ap.add_argument("--only", help="level-9 tiles i_j,... (default all)")
    a = ap.parse_args()
    recs, blocks = measure(a.region, set(a.only.split(",")) if a.only else None)
    good = [r for r in recs if r.get("peak", 0) >= PEAK_MIN]
    mag = np.array([math.hypot(r["dx"], r["dy"]) for r in good])
    es = np.array([math.hypot(*b["e"]) for b in blocks.values() if b.get("e")])
    summary = {"parts": len(recs), "confident": len(good),
               "part_shift_m": {"p50": round(float(np.median(mag)), 2), "p90": round(float(np.percentile(mag, 90)), 2)} if len(mag) else None,
               "block_offset_m": {"p50": round(float(np.median(es)), 2), "p90": round(float(np.percentile(es, 90)), 2)} if len(es) else None,
               "blocks": len(blocks)}
    out = ROOT_DIR / "cache" / a.region / "bldg_shift.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"summary": summary, "blocks": blocks,
                               "parts": {f"{r['tile']}/{r['idx']}": [r.get("dx", 0), r.get("dy", 0), round(r.get("peak", 0), 2)] for r in recs}}))
    print(json.dumps(summary, indent=1))
    if a.sheet:
        dst = ROOT_DIR / "renders" / f"register_{a.region}.jpg"
        sheet(a.region, recs, blocks, a.sheet, dst)
        print(dst)


if __name__ == "__main__":
    main()
