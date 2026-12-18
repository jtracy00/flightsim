"""Find straight forest edges in a region's lidar trees and write a shot set looking at them (WORKPLAN 4.4).

An edge point has closed canopy (crowns from t/) for >= 40 m on one side and open grass (material mask, not water,
road or roof) for >= 80 m on the other, and the edge runs straight for +-30 m. Picks spread-out points nearest the
region centre and writes reference/regions/shots/<slug>/edges.json, same format as region.json, with per edge:
  edge_<k>_50m   eye level (1.7 m), 50 m out on the open side, looking at the edge (the 4.4 measure)
  edge_<k>_8m    eye level, 8 m out
  edge_<k>_150m  150 m out at 40 m, looking down at the edge (approach view)
and an "edges" list (point, outward normal) for tools/edge_cover.py.

    tools/.venv/bin/python -I tools/edge_shots.py pax [--count 6]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tree_exclude as te  # noqa: E402

ROOT_DIR = te.ROOT_DIR
ROOT, S9 = te.ROOT, te.S9
G = 2.0                                     # canopy grid, m


def canopy(slug: str):
    keys = sorted(p.stem for p in (ROOT_DIR / "regions" / slug / "t").glob("*.bin"))
    ij = np.array([list(map(int, k.split("_"))) for k in keys])
    i0, j0 = ij.min(0)
    i1, j1 = ij.max(0) + 1
    n = int(S9 / G)
    W, H = (i1 - i0) * n, (j1 - j0) * n
    c = np.zeros((H, W), bool)
    west, north = -ROOT / 2 + i0 * S9, -ROOT / 2 + j1 * S9
    allr, allc, allk = [], [], []
    for k in keys:
        i, j = map(int, k.split("_"))
        b = (ROOT_DIR / "regions" / slug / "t" / f"{k}.bin").read_bytes()
        t = np.frombuffer(b, te.REC, offset=4, count=int(np.frombuffer(b[:4], np.uint32)[0]))
        X = -ROOT / 2 + i * S9 + t["x"] / 50.0
        Y = -ROOT / 2 + j * S9 + t["y"] / 50.0
        allc.append(((X - west) / G).astype(int))
        allr.append(((north - Y) / G).astype(int))
        allk.append(np.clip(np.round(t["r"] / 10.0 / G).astype(int), 1, 6))
    row, col, rk = np.concatenate(allr), np.concatenate(allc), np.concatenate(allk)
    ok = (row >= 0) & (row < H) & (col >= 0) & (col < W)
    row, col, rk = row[ok], col[ok], rk[ok]
    for rr in range(1, 7):                                  # one dilation per crown-radius class, whole region
        m = np.zeros_like(c)
        sel = rk == rr
        m[row[sel], col[sel]] = True
        yy, xx = np.mgrid[-rr:rr + 1, -rr:rr + 1]
        c |= ndimage.binary_dilation(m, structure=(xx * xx + yy * yy) <= rr * rr)
    return c, west, north


class Grass:
    """Open land (not paved, not water) from the level-10 material mask and colour alpha (2.5 m), read on demand."""
    def __init__(self, slug: str):
        self.slug, self.cache = slug, {}
        self.T = ROOT / 2 ** 10

    def _tile(self, i: int, j: int):
        if (i, j) not in self.cache:
            fm = ROOT_DIR / "regions" / self.slug / "m" / "10" / f"{i}_{j}.webp"
            fc = ROOT_DIR / "regions" / self.slug / "c" / "10" / f"{i}_{j}.avif"
            if not (fm.exists() and fc.exists()):
                self.cache[(i, j)] = None
            else:
                m = np.asarray(Image.open(fm).convert("RGBA")).astype(np.float32) / 255.0
                im = Image.open(fc)
                w = np.asarray(im)[..., 3].astype(np.float32) / 255.0 if im.mode == "RGBA" else np.ones(m.shape[:2], np.float32)
                self.cache[(i, j)] = np.clip(1 - m[..., 0] - m[..., 1], 0, 1) * (w < 0.3)
        return self.cache[(i, j)]

    def __call__(self, x: float, y: float) -> float:
        i, j = int((x + ROOT / 2) // self.T), int((y + ROOT / 2) // self.T)
        a = self._tile(i, j)
        if a is None:
            return 0.0
        c = int((x - (-ROOT / 2 + i * self.T)) / self.T * 256) + 1
        r = int(((-ROOT / 2 + (j + 1) * self.T) - y) / self.T * 256) + 1
        return float(a[min(max(r, 0), 257), min(max(c, 0), 257)])


def find(slug: str, count: int) -> list[dict]:
    c, west, north = canopy(slug)
    H, W = c.shape
    sm = ndimage.gaussian_filter(c.astype(np.float32), 4)            # 8 m
    gy, gx = np.gradient(sm)                                         # rows (south+), cols (east+)
    bound = c & ~ndimage.binary_erosion(c)
    rows, cols = np.nonzero(bound)
    rng = np.random.default_rng(1)
    order = rng.permutation(len(rows))
    xy = lambda r, cc: (west + (cc + 0.5) * G, north - (r + 0.5) * G)
    at = lambda x, y: (int((north - y) / G), int((x - west) / G))
    def inside(x, y):
        r, cc = at(x, y)
        return 0 <= r < H and 0 <= cc < W
    grass = Grass(slug)
    found: list[dict] = []
    for q in order[:400000]:
        r, cc = rows[q], cols[q]
        # outward normal (towards open ground) in world axes: -gradient of canopy; image rows run south
        nx, ny = -gx[r, cc], gy[r, cc]
        L = math.hypot(nx, ny)
        if L < 0.02:
            continue
        nx, ny = nx / L, ny / L
        x, y = xy(r, cc)
        if math.hypot(x, y) > 6000 or any(math.hypot(x - f["p"][0], y - f["p"][1]) < 700 for f in found):
            continue
        ok = True
        for k in range(4, 84, 4):                                    # open grass for 80 m outward
            px, py = x + nx * k, y + ny * k
            if not inside(px, py) or c[at(px, py)] or grass(px, py) < 0.5:
                ok = False
                break
        if not ok:
            continue
        for k in range(4, 44, 4):                                    # closed canopy for 40 m inward
            px, py = x - nx * k, y - ny * k
            if not inside(px, py) or not c[at(px, py)]:
                ok = False
                break
        if not ok:
            continue
        tx, ty = -ny, nx                                             # along the edge: straight for +-30 m
        for s in (-30, -15, 15, 30):
            px, py = x + tx * s, y + ty * s
            if not (inside(px, py) and c[at(px - nx * 6, py - ny * 6)] and not c[at(px + nx * 6, py + ny * 6)]):
                ok = False
                break
        if not ok:
            continue
        found.append({"p": [round(float(x), 1), round(float(y), 1)], "n": [round(float(nx), 3), round(float(ny), 3)]})
        if len(found) >= count:
            break
    return sorted(found, key=lambda f: math.hypot(*f["p"]))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("slug")
    ap.add_argument("--count", type=int, default=6)
    a = ap.parse_args()
    edges = find(a.slug, a.count)
    base = json.loads((ROOT_DIR / "reference" / "regions" / "shots" / a.slug / "region.json").read_text())
    shots = {}
    for k, e in enumerate(edges):
        (x, y), (nx, ny) = e["p"], e["n"]
        for name, d, z, lz, fov in (("50m", 50, 1.7, 5, 50), ("8m", 8, 1.7, 3, 75), ("150m", 150, 40, 8, 55)):
            shots[f"edge_{k}_{name}"] = {"kind": "forest_edge", "at": [round(x + nx * d, 1), round(y + ny * d, 1), z],
                                        "look": [x, y, lz], "fov": fov}
    out = {**{k: base[k] for k in base if k not in ("shots", "targets")}, "set": "edges", "edges": edges, "shots": shots}
    p = ROOT_DIR / "reference" / "regions" / "shots" / a.slug / "edges.json"
    p.write_text(json.dumps(out, indent=1))
    print(f"{len(edges)} edges -> {p}")
    for k, e in enumerate(edges):
        print(k, e)


if __name__ == "__main__":
    main()
