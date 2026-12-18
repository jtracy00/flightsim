"""Cut hand-labelling patches for a region (WORKPLAN 4.1, 4.3, 2.5) for the labelling page (label.html).

    tools/.venv/bin/python -I tools/label_patches.py <slug> [--near <other_slug>] [--points 300]

Writes cache/labels/<slug>/<patch>/{photo.jpg, chm.png, patch.json} (rebuilt from the region at any time) and
reference/labels/<slug>/index.json (the patch list, tracked in git). Labels are saved by the page to
reference/labels/<slug>/<patch>.json (tracked in git: they are our own work on public-domain imagery).

Tree patches (4.1, and conifer/broadleaf for 4.3), picked from the region's forest mask, buildings and lidar:
  dense   100 m square, forest >= 85 %, no buildings
  open    150 m square, forest 25-60 %, no buildings
  suburb  200 m square, forest 20-60 %, >= 8 buildings
Point set (2.5 mask confusion matrix): N stratified random points, each a 64 m chip centred on the point.
Photo at the region's finest colour level (0.3125 m); CHM (lidar canopy height, 0.5 m) as 8-bit, 0.2 m a step.
--near <slug> prefers patches inside another region's square (pax_dev inside pax: labels where look-dev is).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import chm as chmlib  # noqa: E402
import region  # noqa: E402
import bldg  # noqa: E402
from rb import spec  # noqa: E402

ROOT = 655360.0
ROOT_DIR = Path(__file__).resolve().parents[1]
CL = 13                                     # colour level of the photo (0.3125 m)
CHM_STEP = 0.2                              # m per CHM grey level
KINDS = {"dense": (100, (0.85, 1.01), 0, 0), "open": (150, (0.25, 0.60), 0, 0), "suburb": (200, (0.20, 0.60), 8, 10**9)}


def tsize(L: int) -> float:
    return ROOT / 2 ** L


def photo(wdir: Path, x0: float, y0: float, size: float) -> np.ndarray:
    """RGB mosaic of [x0, x0+size] x [y0, y0+size] (world m) at level CL, row 0 north."""
    S = tsize(CL)
    px = 256 / S
    n = int(round(size * px))
    out = np.zeros((n, n, 3), np.uint8)
    i0, i1 = math.floor((x0 + ROOT / 2) / S), math.floor((x0 + size + ROOT / 2 - 1e-6) / S)
    j0, j1 = math.floor((y0 + ROOT / 2) / S), math.floor((y0 + size + ROOT / 2 - 1e-6) / S)
    mos = np.zeros(((j1 - j0 + 1) * 256, (i1 - i0 + 1) * 256, 3), np.uint8)
    for j in range(j0, j1 + 1):
        for i in range(i0, i1 + 1):
            p = region.colour_tile(wdir, CL, f"{i}_{j}")
            if p.exists():
                t = np.asarray(Image.open(p).convert("RGB"))[1:-1, 1:-1]
                mos[(j1 - j) * 256:(j1 - j + 1) * 256, (i - i0) * 256:(i - i0 + 1) * 256] = t
    ox, oy = -ROOT / 2 + i0 * S, -ROOT / 2 + (j1 + 1) * S          # mosaic's west edge, north edge
    c0, r0 = int(round((x0 - ox) * px)), int(round((oy - (y0 + size)) * px))
    out[:] = mos[r0:r0 + n, c0:c0 + n]
    return out


def chm(slug: str, r: spec.Region, x0: float, y0: float, size: float) -> np.ndarray | None:
    """Lidar canopy height (m, 0.5 m cells, row 0 north) or None where any tile is missing."""
    S = tsize(9)
    cx, cy = r.centre
    n = int(round(size / 0.5))
    out = np.full((n, n), np.nan, np.float32)
    for j in range(math.floor((y0 + ROOT / 2) / S), math.floor((y0 + size + ROOT / 2 - 1e-6) / S) + 1):
        for i in range(math.floor((x0 + ROOT / 2) / S), math.floor((x0 + size + ROOT / 2 - 1e-6) / S) + 1):
            p = ROOT_DIR / "cache" / slug / "lidar" / f"{i}_{j}_chm.tif"
            if not p.exists():
                return None
            a = chmlib.read(p)                                  # whole tile, pit-free, row 0 north
            tx0, ty0 = -ROOT / 2 + i * S, -ROOT / 2 + j * S
            ax0, ay0 = max(x0, tx0), max(y0, ty0)
            ax1, ay1 = min(x0 + size, tx0 + S), min(y0 + size, ty0 + S)
            if ax1 <= ax0 or ay1 <= ay0:
                continue
            sr0, sc0 = int(round((ty0 + S - ay1) / 0.5)), int(round((ax0 - tx0) / 0.5))       # in the tile
            nr, nc_ = int(round((ay1 - ay0) / 0.5)), int(round((ax1 - ax0) / 0.5))
            r0, c0 = int(round((y0 + size - ay1) / 0.5)), int(round((ax0 - x0) / 0.5))       # in the patch
            nr, nc_ = min(nr, n - r0), min(nc_, n - c0)
            out[r0:r0 + nr, c0:c0 + nc_] = a[sr0:sr0 + nr, sc0:sc0 + nc_]
    return np.nan_to_num(out, nan=0.0)


def forest_grid(wdir: Path, idx: dict) -> tuple[dict, dict]:
    """Per 2.5 m mask pixel at L10: forest weight and water, keyed by tile."""
    out, wet = {}, {}
    for k in idx["mask"]["10"]:
        out[k] = np.asarray(Image.open(wdir / "m" / "10" / f"{k}.webp").convert("RGBA"))[1:-1, 1:-1, 3] / 255.0
        c = region.colour_tile(wdir, 10, k)
        wet[k] = np.asarray(Image.open(c).convert("RGBA"))[1:-1, 1:-1, 3] / 255.0 if c.exists() else np.zeros((256, 256))
    return out, wet


def sample(grids: dict, x: float, y: float, size: float) -> float:
    """Mean of a 2.5 m L10 grid over a square (world m); nan where tiles are missing."""
    S = tsize(10)
    vals = []
    for yy in np.arange(y + 1.25, y + size, 2.5)[::2]:
        for xx in np.arange(x + 1.25, x + size, 2.5)[::2]:
            i, j = math.floor((xx + ROOT / 2) / S), math.floor((yy + ROOT / 2) / S)
            g = grids.get(f"{i}_{j}")
            if g is None:
                return float("nan")
            c, rr = int((xx + ROOT / 2 - i * S) / 2.5), int(((j + 1) * S - (yy + ROOT / 2)) / 2.5)
            vals.append(g[rr, c])
    return float(np.mean(vals))


def buildings(wdir: Path) -> np.ndarray:
    pts = []
    for f in (wdir / "b").glob("*.json"):
        for b in json.loads(f.read_text())["b"]:
            ring = bldg.rec_ring(b)
            pts.append((sum(x for x, _ in ring) / len(ring), sum(y for _, y in ring) / len(ring)))
    return np.array(pts) if pts else np.zeros((0, 2))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("slug")
    ap.add_argument("--near", help="prefer patches inside this region's square")
    ap.add_argument("--points", type=int, default=300)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    r = spec.load(a.slug)
    wdir = region.region_dir(a.slug)
    idx = region.index(region.load(a.slug))
    out = ROOT_DIR / "cache" / "labels" / a.slug
    ref = ROOT_DIR / "reference" / "labels" / a.slug
    out.mkdir(parents=True, exist_ok=True)
    ref.mkdir(parents=True, exist_ok=True)
    forest, wet = forest_grid(wdir, idx)
    blds = buildings(wdir)
    lid = {f.name[:-8] for f in (ROOT_DIR / "cache" / a.slug / "lidar").glob("*_chm.tif")}
    nc = (0.0, 0.0)
    near_half = None
    if a.near:
        o = spec.load(a.near)
        nc = (o.centre[0] - r.centre[0], o.centre[1] - r.centre[1])
        near_half = o.radius_m
    patches = []
    rng = np.random.default_rng(a.seed)
    for kind, (size, (f0, f1), b0, b1) in KINDS.items():
        best = None
        # candidates on a 50 m grid, nearest the preferred centre first
        R = near_half or r.radius_m
        g = np.arange(-R, R - size, 50.0)
        cands = sorted(((x + nc[0], y + nc[1]) for x in g for y in g), key=lambda p: math.hypot(p[0] + size / 2 - nc[0], p[1] + size / 2 - nc[1]))
        for x, y in cands:
            i9, j9 = math.floor((x + ROOT / 2) / tsize(9)), math.floor((y + ROOT / 2) / tsize(9))
            i9b, j9b = math.floor((x + size + ROOT / 2) / tsize(9)), math.floor((y + size + ROOT / 2) / tsize(9))
            if not all(f"{i}_{j}" in lid for i in (i9, i9b) for j in (j9, j9b)):
                continue
            f = sample(forest, x, y, size)
            if not (f0 <= f < f1) or sample(wet, x, y, size) > 0.02:
                continue
            nb = int(((blds[:, 0] >= x) & (blds[:, 0] < x + size) & (blds[:, 1] >= y) & (blds[:, 1] < y + size)).sum()) if len(blds) else 0
            if not (b0 <= nb <= (b1 if b1 else 0)):
                continue
            best = (x, y, f, nb)
            break
        if best is None:
            print(f"  {kind}: no patch found")
            continue
        x, y, f, nb = best
        name = f"{kind}_{int(x)}_{int(y)}"
        d = out / name
        d.mkdir(exist_ok=True)
        Image.fromarray(photo(wdir, x, y, size)).save(d / "photo.jpg", quality=92)
        h = chm(a.slug, r, x, y, size)
        Image.fromarray((h / CHM_STEP).round().clip(0, 255).astype(np.uint8)).save(d / "chm.png")
        meta = {"name": name, "kind": kind, "x0": x, "y0": y, "size_m": size, "photo_m_px": tsize(CL) / 256,
                "chm_m_px": 0.5, "chm_step_m": CHM_STEP, "forest": round(f, 3), "buildings": nb, "task": "trees"}
        (d / "patch.json").write_text(json.dumps(meta, indent=1))
        patches.append(meta)
        print(f"  {kind}: {name} forest {f:.2f}, {nb} buildings")
    # point set: stratified over the region (one point per cell of a sqrt(N) x sqrt(N) grid), 64 m chips
    n = int(math.ceil(math.sqrt(a.points)))
    cell = 2 * r.radius_m / n
    pts = []
    chips = out / "points"
    chips.mkdir(exist_ok=True)
    for gj in range(n):
        for gi in range(n):
            if len(pts) >= a.points:
                break
            x = -r.radius_m + (gi + rng.random()) * cell
            y = -r.radius_m + (gj + rng.random()) * cell
            k = len(pts)
            try:
                img = photo(wdir, x - 32, y - 32, 64)
            except ValueError:
                continue
            if img.mean() < 1:
                continue
            Image.fromarray(img).save(chips / f"{k:03d}.jpg", quality=90)
            pts.append({"id": k, "x": round(x, 2), "y": round(y, 2)})
    pmeta = {"name": "points", "kind": "points", "task": "points", "count": len(pts), "chip_m": 64,
             "photo_m_px": tsize(CL) / 256, "points": pts}
    (chips / "patch.json").write_text(json.dumps(pmeta, indent=0))
    patches.append({k: v for k, v in pmeta.items() if k != "points"})
    (ref / "index.json").write_text(json.dumps({"region": a.slug, "centre_utm": r.centre, "epsg": r.epsg, "patches": patches}, indent=1))
    print(f"  points: {len(pts)}; index -> {ref.relative_to(ROOT_DIR)}/index.json")


if __name__ == "__main__":
    main()
