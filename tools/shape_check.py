"""Common sense for buildings and trees, checked on every build (WORKPLAN 12.3).

    tools/.venv/bin/python -I tools/shape_check.py <slug> [--b DIR]     prints the numbers; exit 1 when a limit is broken

    ragged     footprints under 400 m2 with more than 12 corners (a house has 4 to 10)              limit 2 %
    shards     walls shorter than 1 m                                                               limit 1 %
    askew      more than a quarter of the walls' length off the building's own two directions       limit 12 %
    over_open  footprint area (2 m in from the walls) where the lidar shows open ground, or tree crowns in patches
               8 m wide or more: yards and thickets. Narrower scraps are eaves under a crown and the noise of
               stepped roofs (2.6 % of Boulder's roofs, two thirds of it not green)                  limit 0.5 %
    no_roof    lone buildings without a sign of a roof (buildings_tiles.roof_score; not in a dense city)  limit 0.5 %
    trunk_in   trees and shrubs standing inside a building                                           limit 0.05 % (grid rounding)
    crown_in   crowns through a wall at least 60 % as high as the tree, by more than 0.75 m          limit 0.5 %

The finalize stage runs it (tools/rb/stages_more.py): a region that breaks a limit fails its build.
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fspaths as _fsp  # noqa: E402

LIMITS = {"ragged": 0.02, "shards": 0.01, "askew": 0.12, "over_open": 0.005, "no_roof": 0.005, "trunk_in": 0.0005, "crown_in": 0.005}


def _shapes(p: Path) -> np.ndarray:
    """n, small, ragged, walls, shards, askew"""
    out = np.zeros(6)
    for b in json.loads(p.read_text())["b"]:
        if not isinstance(b, dict):
            continue
        r = np.array(b["o"], float).reshape(-1, 2)
        e = np.roll(r, -1, 0) - r
        L = np.hypot(*e.T)
        area = abs((r[:, 0] * np.roll(r[:, 1], -1) - np.roll(r[:, 0], -1) * r[:, 1]).sum()) / 2
        th = np.arctan2(e[:, 1], e[:, 0])
        z = (L * np.exp(4j * th)).sum()
        off = np.abs(np.sin(2 * (th - np.angle(z) / 4))) > 0.12
        out += [1, area < 400, area < 400 and len(r) > 12, len(L), (L < 1.0).sum(), L[off].sum() > 0.25 * L.sum()]
    return out


_NAIP: dict = {}


def _naip(slug: str):
    import buildings_tiles as bt
    if slug not in _NAIP:
        _NAIP[slug] = bt.Naip(bt.world(slug))
    return _NAIP[slug]


def _open(a) -> np.ndarray:
    """footprint cells, of them over ground or crowns (1 m lidar grid of the build, holes left out); lone buildings,
    of them without a sign of a roof"""
    from PIL import Image, ImageDraw
    from scipy import ndimage

    import buildings_tiles as bt
    slug, p, dense = a
    i, j = map(int, p.stem.split("_"))
    lid = _fsp.CACHE / slug / "lidar"
    if not (lid / f"{i}_{j}_ndsm.tif").exists():
        return np.zeros(4)
    nd = raw = bt.mosaic(lid, i, j)
    share = bt.roof_share(lid, i, j, nd)
    S9 = 655360.0 / 512
    x0, y1 = -327680 + i * S9 - bt.MARGIN, -327680 + (j + 1) * S9 + bt.MARGIN
    im = Image.new("1", nd.shape[::-1])
    d = ImageDraw.Draw(im)
    recs = [b for b in json.loads(p.read_text())["b"] if isinstance(b, dict)]
    px = lambda r: [(x - x0, y1 - y) for x, y in np.array(r, float).reshape(-1, 2)]
    for fill, key in ((1, "o"), (0, "h")):
        for b in recs:
            for r in [b["o"]] if key == "o" else b.get("h", []):
                d.polygon(px(r), fill=fill)
    for b in recs:                                    # a tower standing in another part's courtyard
        if not b.get("h"):
            d.polygon(px(b["o"]), fill=1)
    m = ndimage.binary_erosion(np.asarray(im), iterations=2)
    leafy = bt.leafy_cells(nd, share)
    nd = ndimage.grey_closing(np.nan_to_num(nd), size=5)
    bad = nd < 1.5
    if leafy is not None:
        q, k = ndimage.label(m & leafy)
        wide = ndimage.maximum(ndimage.distance_transform_edt(q > 0), q, np.arange(k + 1)) >= 4 if k else np.zeros(1, bool)
        bad |= np.asarray(wide)[q] & (q > 0)
    lone = [b for b in recs if not b.get("n")]
    no = np.zeros(0, bool)
    if not dense:
        rgbn = _naip(slug).grid(x0, y1, raw.shape[0], bt.RES)
        no = bt.no_roof(slug, lone, bt.roof_grids(raw, share, rgbn), x0, y1)
    return np.array([m.sum(), (m & bad).sum(), len(recs), no.sum()], float)


def _trees(a) -> np.ndarray:
    """trees, trunk inside, crown through a wall"""
    from scipy import ndimage

    import tree_detect as td
    slug, key = a
    i, j = map(int, key.split("_"))
    B, n = int(30 / td.RES), int(td.S9 / td.RES)
    roof = td.roof_heights(slug, i, j, B, n)
    out = np.zeros(3)
    dist, (ir, ic) = ndimage.distance_transform_edt(roof <= 0, return_indices=True) if (roof > 0).any() else (None, (None, None))
    for d in ("t", "u"):
        p = _fsp.REGIONS / slug / d / f"{key}.bin"
        if not p.exists():
            continue
        t = np.frombuffer(p.read_bytes(), td.REC, offset=4)
        out[0] += len(t)
        if dist is None or not len(t):
            continue
        c = np.clip((t["x"] / 50 / td.RES).astype(int) + B, 0, roof.shape[1] - 1)
        r = np.clip(((td.S9 - t["y"] / 50) / td.RES).astype(int) + B, 0, roof.shape[0] - 1)
        R = 1.15 * (t["rn"].astype(float) + t["re"] + t["rs"] + t["rw"]) / 40 if d == "t" else t["r"] / 10.0
        m = dist[r, c] * td.RES - 0.25
        inside = dist[r, c] <= 0
        wall = roof[ir[r, c], ic[r, c]]
        out += [0, inside.sum(), (~inside & (wall > 0.6 * t["h"] * 0.25) & (R > m + 0.75)).sum()]
    return out


def check(slug: str, bdir: Path | None = None, workers: int = 6) -> dict:
    d = _fsp.REGIONS / slug
    bs = sorted((bdir or d / "b").glob("*.json"))
    spec = json.loads((Path(__file__).parent / "regions.json").read_text())["regions"].get(slug, {})
    dense = bool(spec.get("dense_urban"))
    with ProcessPoolExecutor(workers) as ex:
        s = sum(ex.map(_shapes, bs, chunksize=4), np.zeros(6))
        o = sum(ex.map(_open, [(slug, p, dense) for p in bs], chunksize=2), np.zeros(4))
        t = np.zeros(3) if bdir else sum(ex.map(_trees, [(slug, p.stem) for p in sorted((d / "t").glob("*.bin"))], chunksize=2), np.zeros(3))
    q = lambda a, b: round(float(a / b), 4) if b else 0.0
    v = {"ragged": q(s[2], s[1]), "shards": q(s[4], s[3]), "askew": q(s[5], s[0]), "over_open": q(o[1], o[0]), "no_roof": q(o[3], o[2]), "trunk_in": q(t[1], t[0]), "crown_in": q(t[2], t[0])}
    return {"buildings": int(s[0]), "trees": int(t[0]), **v, "broken": [k for k, x in v.items() if x > LIMITS[k]]}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("slug")
    ap.add_argument("--b", help="check the footprints in this folder instead (look-dev)")
    a = ap.parse_args()
    r = check(a.slug, Path(a.b) if a.b else None)
    print(json.dumps(r))
    sys.exit(1 if r["broken"] else 0)
