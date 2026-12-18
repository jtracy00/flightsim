"""Where trees may not stand (WORKPLAN 4.5): road corridors, runways, water, building footprints.

`mask(slug, i, j, B, n, res)` rasterises the exclusions over lidar tile (i, j) with a B-cell border (row 0 north),
for tools/tree_detect.py to drop crown tops that land on them. `scan` counts the trees a region's t/ holds on each,
the 4.5 check ("zero trees on roofs, roads or water in a full-region scan"):

    tools/.venv/bin/python -I tools/tree_exclude.py scan pax [--dir t]

Sources, all already in the region: roads r/ (TIGER centrelines, width per class, 2.6), runways airfield.json
(FAA NASR ends and width, 2.8), water = the alpha of the level-11 colour tiles (1.25 m, 2.5), footprints b/ (2.7).
"""
from __future__ import annotations

import argparse
import json
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

ROOT_DIR = Path(__file__).resolve().parents[1]
ROOT = 655360.0
S9 = ROOT / 2 ** 9

ROAD_MARGIN = 0.5        # m beyond the paved half-width: a trunk at the kerb is fine, on the lane is not
RUNWAY_MARGIN = 20.0     # m each side of the paved runway (graded strip: kept clear of trees at real fields)
RUNWAY_END = 60.0        # m beyond each end (runway safety area, short of the full RSA)
WATER_MIN = 0.5          # water-mask weight

KINDS = ("road", "runway", "water", "building")


def _canvas(i: int, j: int, B: int, n: int, res: float):
    size = n + 2 * B
    ox, oy = -ROOT / 2 + i * S9 - B * res, -ROOT / 2 + (j + 1) * S9 + B * res      # west edge, north edge
    return size, (lambda x, y: ((x - ox) / res, (oy - y) / res))


def roads(slug: str, i: int, j: int, B: int, n: int, res: float) -> np.ndarray:
    size, px = _canvas(i, j, B, n, res)
    img = Image.new("L", (size, size), 0)
    d = ImageDraw.Draw(img)
    for dj in (-1, 0, 1):
        for di in (-1, 0, 1):
            f = ROOT_DIR / "regions" / slug / "r" / f"{i + di}_{j + dj}.json"
            if not f.exists():
                continue
            for r in json.loads(f.read_text())["r"]:
                w = max(1, round((r[1] + 2 * ROAD_MARGIN) / res))
                pts = [px(r[k], r[k + 1]) for k in range(2, len(r) - 1, 2)]
                d.line(pts, fill=255, width=w, joint="curve")
                rr = w / 2                                   # round caps, so segment ends join
                for x, y in (pts[0], pts[-1]):
                    d.ellipse((x - rr, y - rr, x + rr, y + rr), fill=255)
    return np.asarray(img) > 0


def runways(slug: str, i: int, j: int, B: int, n: int, res: float) -> np.ndarray:
    size, px = _canvas(i, j, B, n, res)
    img = Image.new("L", (size, size), 0)
    d = ImageDraw.Draw(img)
    f = ROOT_DIR / "regions" / slug / "airfield.json"
    if f.exists():
        for rw in json.loads(f.read_text()).get("runways", []):
            (ax, ay), (bx, by) = rw["a"], rw["b"]
            L = math.hypot(bx - ax, by - ay)
            if L < 1:
                continue
            ux, uy = (bx - ax) / L, (by - ay) / L
            hw = rw["width_m"] / 2 + RUNWAY_MARGIN
            a0 = (ax - ux * RUNWAY_END, ay - uy * RUNWAY_END)
            b0 = (bx + ux * RUNWAY_END, by + uy * RUNWAY_END)
            pts = [px(a0[0] - uy * hw, a0[1] + ux * hw), px(b0[0] - uy * hw, b0[1] + ux * hw),
                   px(b0[0] + uy * hw, b0[1] - ux * hw), px(a0[0] + uy * hw, a0[1] - ux * hw)]
            d.polygon(pts, fill=255)
    return np.asarray(img) > 0


def water(slug: str, i: int, j: int, B: int, n: int, res: float) -> np.ndarray:
    """Water weight >= WATER_MIN from the level-11 colour tiles' alpha (1.25 m), resampled to the bordered grid."""
    m = np.zeros((6 * 256, 6 * 256), np.float32)                       # 4 x 4 tiles plus one ring around
    for dj in range(-1, 5):
        for di in range(-1, 5):
            f = ROOT_DIR / "regions" / slug / "c" / "11" / f"{4 * i + di}_{4 * j + dj}.avif"
            if not f.exists():
                continue
            im = Image.open(f)
            if im.mode != "RGBA":                                   # the encoder drops an all-255 alpha: all water
                a = np.ones((256, 256), np.float32)
            else:
                a = np.asarray(im)[1:-1, 1:-1, 3].astype(np.float32) / 255.0
            m[(4 - dj) * 256:(5 - dj) * 256, (di + 1) * 256:(di + 2) * 256] = a
    size = n + 2 * B
    # grid cell (r, c) centre -> mask pixel: the mask starts one L11 tile (320 m) west and north of the lidar tile
    k = res / 1.25
    off = (320.0 - B * res) / 1.25
    rr = np.clip((np.arange(size) + 0.5) * k + off, 0, m.shape[0] - 1).astype(int)
    return m[np.ix_(rr, rr)] >= WATER_MIN


def buildings(slug: str, i: int, j: int, B: int, n: int, res: float) -> np.ndarray:
    size, px = _canvas(i, j, B, n, res)
    img = Image.new("L", (size, size), 0)
    d = ImageDraw.Draw(img)
    for dj in (-1, 0, 1):
        for di in (-1, 0, 1):
            f = ROOT_DIR / "regions" / slug / "b" / f"{i + di}_{j + dj}.json"
            if not f.exists():
                continue
            for b in json.loads(f.read_text())["b"]:
                sh = b[8:]
                if sh[0] == 0:
                    cx, cy, hl, hs_, a = sh[1:6]
                    ca, sa = math.cos(a), math.sin(a)
                    pts = [px(cx + ca * u - sa * v, cy + sa * u + ca * v) for u, v in ((hl, hs_), (-hl, hs_), (-hl, -hs_), (hl, -hs_))]
                else:
                    xy = sh[1:]
                    pts = [px(xy[k], xy[k + 1]) for k in range(0, len(xy) - 1, 2)]
                if len(pts) >= 3:
                    d.polygon(pts, fill=255)
    return np.asarray(img) > 0


def masks(slug: str, i: int, j: int, B: int, n: int, res: float) -> dict[str, np.ndarray]:
    return {"road": roads(slug, i, j, B, n, res), "runway": runways(slug, i, j, B, n, res),
            "water": water(slug, i, j, B, n, res), "building": buildings(slug, i, j, B, n, res)}


def mask(slug: str, i: int, j: int, B: int, n: int, res: float) -> np.ndarray:
    m = masks(slug, i, j, B, n, res)
    return m["road"] | m["runway"] | m["water"] | m["building"]


REC = np.dtype([("x", "<u2"), ("y", "<u2"), ("h", "u1"), ("r", "u1"), ("rn", "u1"), ("re", "u1"), ("rs", "u1"), ("rw", "u1")])


def _scan_tile(args) -> tuple[str, int, dict, list]:
    slug, d, key = args
    i, j = map(int, key.split("_"))
    b = (ROOT_DIR / "regions" / slug / d / f"{key}.bin").read_bytes()
    t = np.frombuffer(b, REC, offset=4, count=int(np.frombuffer(b[:4], np.uint32)[0]))
    res = 0.5
    n = int(S9 / res)
    B = int(30 / res)                                  # the same bordered grid tools/tree_detect.py draws
    m = masks(slug, i, j, B, n, res)
    c = B + np.clip((t["x"] / 50.0 / res).astype(int), 0, n - 1)
    r = B + np.clip(n - 1 - (t["y"] / 50.0 / res).astype(int), 0, n - 1)
    out, ex = {}, []
    for k in KINDS:
        hit = m[k][r, c]
        out[k] = int(hit.sum())
        for q in np.flatnonzero(hit)[:3]:
            ex.append((k, -ROOT / 2 + i * S9 + t["x"][q] / 50.0, -ROOT / 2 + j * S9 + t["y"][q] / 50.0))
    return key, len(t), out, ex


def scan(slug: str, d: str = "t", workers: int = 8) -> dict:
    keys = sorted(p.stem for p in (ROOT_DIR / "regions" / slug / d).glob("*.bin"))
    tot = {k: 0 for k in KINDS}
    n, ex = 0, []
    with ProcessPoolExecutor(workers) as pool:
        for key, cnt, out, e in pool.map(_scan_tile, [(slug, d, k) for k in keys], chunksize=4):
            n += cnt
            ex += e
            for k in KINDS:
                tot[k] += out[k]
    return {"slug": slug, "dir": d, "tiles": len(keys), "trees": n, "on": tot, "examples": ex[:40]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("scan")
    s.add_argument("slug")
    s.add_argument("--dir", default="t")
    s.add_argument("--json")
    a = ap.parse_args()
    r = scan(a.slug, a.dir)
    print(f"{r['slug']}: {r['trees']:,} trees in {r['tiles']} tiles; on " + ", ".join(f"{k} {v:,}" for k, v in r["on"].items()))
    if a.json:
        Path(a.json).write_text(json.dumps(r, indent=1))


if __name__ == "__main__":
    main()
