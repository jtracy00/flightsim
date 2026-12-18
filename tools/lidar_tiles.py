"""Lidar for the whole world, tile by tile: USGS 3DEP point clouds (public domain, streamed from the public
Entwine Point Tiles) rasterised per level-9 world tile (1280 m) into

    cache/<world>/lidar/<i>_<j>_ndsm.tif   max height above ground of every return (buildings + trees), 1 m
    cache/<world>/lidar/<i>_<j>_chm.tif    the same for vegetation only (ground, buildings, water removed), at
                                            --chm-res (0.5 m where the project has >= 4 pts/m2, WORKPLAN 2.4)
    cache/<world>/lidar/<i>_<j>_veg.tif    vegetation return statistics per 1 m cell: count, mean and stdev of
                                            height above ground (crown base estimate for Phase 4)

These feed tools/buildings_tiles.py (building detection) and the canopy heights of the forest scatter.
Only this step touches the network. Resumable: finished tiles are skipped. Tiles that are all water (no land
in the world's material tiles) are skipped too.

    tools/.venv/bin/python tools/lidar_tiles.py knhk [--only i_j,...] [--jobs 3] [--limit N]
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import requests

sys.path.insert(0, str(Path(__file__).parent))
from webtiles import ROOT, ROOT_DIR, cache_dir, world  # noqa: E402

MAX_HAG = 600                 # metres; tallest kept return (One WTC with spire is 541 m; was 80, cut every tower)
L = 9                         # world quadtree level of a lidar tile (1280 m)
RES = 1.0
BUF = 20.0                    # metres of overlap, so crowns and roofs on a tile edge are whole
EPT_INDEX = "https://raw.githubusercontent.com/hobuinc/usgs-lidar/master/boundaries/resources.geojson"
EPT_URL = "https://s3-us-west-2.amazonaws.com/usgs-lidar-public/{dataset}/ept.json"
# Vegetation for the CHM: not ground (2), building (6), water (9), bridge deck (17); noise (7, 18) is dropped first.
CANOPY = "Classification != 2 && Classification != 6 && Classification != 9 && Classification != 17"


def ept_index(w: dict):
    import shapely
    from shapely.geometry import shape
    p = cache_dir(w) / "lidar" / "usgs_ept_resources.geojson"
    p.parent.mkdir(parents=True, exist_ok=True)
    if not p.exists():
        p.write_bytes(requests.get(EPT_INDEX, timeout=120).content)
    out = []
    for f in json.loads(p.read_text())["features"]:
        name = f["properties"]["name"]
        years = [int(y) for y in re.findall(r"(?<!\d)(20\d\d|19\d\d)(?!\d)", name)]
        # the earliest year in the name is the flight year (USGS_LPC_MD_VA_Sandy_NCR_2014_LAS_2015: flown 2014)
        out.append((shape(f["geometry"]), min(years) if years else 0, name))
    return out, shapely


def land_tiles(w: dict) -> set[str]:
    """Level-9 tiles with at least 1 % land, from the water mask (alpha) of the level-10 colour tiles."""
    from PIL import Image
    cache = cache_dir(w) / "lidar" / "land_tiles.json"
    if cache.exists():
        return set(json.loads(cache.read_text()))
    import region
    idx = region.index(region.load(w["name"]))
    out = set()
    ext = region.load(w["name"])["layers"]["colour"]["ext"]
    for k in idx.get("mask", {}).get("10", {}):
        im = np.asarray(Image.open(region.region_dir(w["name"]) / "c" / "10" / f"{k}{ext}"))
        # alpha is the water mask (255 = water); the encoders drop a fully opaque alpha, so no alpha = all water
        if im.ndim == 3 and im.shape[2] == 4 and (im[..., 3] < 128).mean() > 0.01:
            i, j = map(int, k.split("_"))
            out.add(f"{i // 2}_{j // 2}")
    cache.write_text(json.dumps(sorted(out)))
    return out


def tile_bounds(w: dict, i: int, j: int) -> tuple[float, float, float, float]:
    """(minx, miny, maxx, maxy) in the world CRS (UTM)."""
    S = ROOT / 2 ** L
    cx, cy = w["centre"]
    x0, y0 = cx - ROOT / 2 + i * S, cy - ROOT / 2 + j * S
    return x0, y0, x0 + S, y0 + S


def choose(index, shapely, w, b) -> str | None:
    from pyproj import Transformer
    t = Transformer.from_crs(w["epsg"], 4326, always_xy=True)
    xs, ys = t.transform([b[0], b[2], b[0], b[2]], [b[1], b[1], b[3], b[3]])
    box = shapely.box(min(xs), min(ys), max(xs), max(ys))
    found = []
    for g, year, name in index:
        if not g.intersects(box):
            continue
        cover = g.intersection(box).area / box.area
        found.append(((cover > 0.98, round(cover, 1), year, cover), name))
    found.sort(reverse=True)
    if not found:
        return None
    # merge every project with a real share of the tile. Coverage outlines are coarse: the 2014 NJ project's
    # outline spans all of Lower Manhattan's west tile but its points stop at the state line in the Hudson,
    # so picking one project by outline dropped One WTC (2026-12-18). Max-height grids don't mind the overlap.
    return "+".join(n for k, n in found if k[3] >= 0.05) or found[0][1]


_EPT_META: dict = {}


def depth_spacing(dataset: str, target: float) -> float:
    """PDAL's readers.ept `resolution` reads down to the first octree depth whose point spacing is at or below the
    value, and spacing halves per depth (cube / span / 2^d), so asking for a spacing between two depths reads the
    finer one. Return the spacing of the deepest depth that is still >= target (plus 1 %), so the read stops there."""
    if dataset not in _EPT_META:
        _EPT_META[dataset] = requests.get(EPT_URL.format(dataset=dataset), timeout=60).json()
    m = _EPT_META[dataset]
    cube = m["bounds"][3] - m["bounds"][0]
    d = 0
    while cube / m["span"] / 2 ** (d + 1) >= target:
        d += 1
    return round(cube / m["span"] / 2 ** d * 1.01, 4)


def run_tile(w: dict, i: int, j: int, dataset: str, out: Path, chm_res: float = RES, ept_res: float | None = None) -> float:
    from pyproj import Transformer
    b = tile_bounds(w, i, j)
    to3857 = Transformer.from_crs(w["epsg"], 3857, always_xy=True)
    xs, ys = to3857.transform([b[0] - BUF, b[2] + BUF, b[0] - BUF, b[2] + BUF], [b[1] - BUF, b[1] - BUF, b[3] + BUF, b[3] + BUF])
    n = int(round((b[2] - b[0]) / RES))
    grid = {"dimension": "HeightAboveGround", "output_type": "max", "resolution": RES, "radius": RES,
            "origin_x": b[0], "origin_y": b[1], "width": n, "height": n, "nodata": -9999, "data_type": "float32",
            "override_srs": f"EPSG:{w['epsg']}", "gdalopts": "COMPRESS=DEFLATE,PREDICTOR=3,TILED=YES"}
    nd, ch, vg = out / f"{i}_{j}_ndsm.tif", out / f"{i}_{j}_chm.tif", out / f"{i}_{j}_veg.tif"
    nc = int(round((b[2] - b[0]) / chm_res))
    grid_chm = dict(grid, resolution=chm_res, radius=chm_res * 0.75, width=nc, height=nc)
    grid_veg = dict(grid, output_type="count,mean,stdev")
    readers = []
    for ds in dataset.split("+"):
        reader = {"type": "readers.ept", "filename": EPT_URL.format(dataset=ds),
                  "bounds": f"([{min(xs)},{max(xs)}],[{min(ys)},{max(ys)}])", "threads": 6, "tag": f"r{len(readers)}"}
        if ept_res:                 # dense projects: read only the octree depth the grids need
            reader["resolution"] = depth_spacing(ds, ept_res)
        readers.append(reader)
    if len(readers) > 1:
        readers.append({"type": "filters.merge", "inputs": [r["tag"] for r in readers]})
    pipe = [
        *readers,
        {"type": "filters.range", "limits": "Classification![7:7],Classification![18:18]"},
        {"type": "filters.reprojection", "out_srs": f"EPSG:{w['epsg']}"},
        {"type": "filters.hag_nn"},
        {"type": "filters.range", "limits": f"HeightAboveGround[-1:{MAX_HAG}]"},
        {"type": "writers.gdal", "filename": str(nd) + ".part", **grid},
        {"type": "filters.expression", "expression": CANOPY},
        {"type": "writers.gdal", "filename": str(ch) + ".part", **grid_chm},
        {"type": "writers.gdal", "filename": str(vg) + ".part", **grid_veg},
    ]
    t = time.time()
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
        json.dump(pipe, f)
    r = subprocess.run(["pdal", "pipeline", f.name], capture_output=True, text=True)
    Path(f.name).unlink()
    if r.returncode:
        raise RuntimeError(r.stderr[-800:])
    Path(str(ch) + ".part").rename(ch)
    Path(str(vg) + ".part").rename(vg)
    Path(str(nd) + ".part").rename(nd)   # ndsm last: its presence marks the tile done
    return time.time() - t


PRODUCTS = ("chm", "veg", "ndsm")          # ndsm last: its presence marks a tile done


def shared_dir(w: dict) -> Path:
    """Tiles by their UTM corner, shared by every region on the same 1,280 m grid (decision 6)."""
    from webtiles import ROOT_DIR as RD
    d = RD / "cache" / "lidar_shared" / str(w["epsg"])
    d.mkdir(parents=True, exist_ok=True)
    return d


def _skey(w: dict, k: str, chm_res: float) -> str:
    i, j = map(int, k.split("_"))
    x0, y0, _, _ = tile_bounds(w, i, j)
    return f"{x0:.0f}_{y0:.0f}_chm{chm_res:g}"


def _link(src: Path, dst: Path) -> None:
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        import shutil
        shutil.copy2(src, dst)


def share_out(w: dict, out: Path, k: str, chm_res: float, ept_res: float | None, dataset: str | None) -> None:
    """Publish a finished region tile to the shared cache (hard links: no extra disk)."""
    sd, sk = shared_dir(w), _skey(w, k, chm_res)
    if not (out / f"{k}_ndsm.tif").exists():
        return
    if (sd / f"{sk}_ndsm.tif").exists():
        old = json.loads((sd / f"{sk}.json").read_text()).get("dataset") if (sd / f"{sk}.json").exists() else None
        if not dataset or not old or not (set(dataset.split("+")) > set(old.split("+"))):
            return
        aside = sd / "replaced"                            # a fuller tile replaces it; keep the old one aside
        aside.mkdir(exist_ok=True)
        for p in [*(sd / f"{sk}_{q}.tif" for q in PRODUCTS), sd / f"{sk}.json"]:
            if p.exists():
                p.rename(aside / p.name)
    for p in PRODUCTS:
        _link(out / f"{k}_{p}.tif", sd / f"{sk}_{p}.tif.part" if p == "ndsm" else sd / f"{sk}_{p}.tif")
    (sd / f"{sk}.json").write_text(json.dumps({"dataset": dataset, "ept_res": ept_res, "from": w["name"]}))
    (sd / f"{sk}_ndsm.tif.part").rename(sd / f"{sk}_ndsm.tif")


def share_in(w: dict, out: Path, k: str, chm_res: float, ept_res: float | None, dataset: str | None = None) -> dict | None:
    """Take a tile from the shared cache if one at least as dense, from every wanted project, exists."""
    sd, sk = shared_dir(w), _skey(w, k, chm_res)
    if not (sd / f"{sk}_ndsm.tif").exists():
        return None
    meta = json.loads((sd / f"{sk}.json").read_text()) if (sd / f"{sk}.json").exists() else {}
    if dataset and meta.get("dataset") and set(dataset.split("+")) - set(meta["dataset"].split("+")):
        return None                                       # cached tile lacks a project this tile needs
    have = meta.get("ept_res")
    if have and (ept_res is None or have > ept_res):       # cached tile is sparser than wanted
        return None
    for p in PRODUCTS:
        _link(sd / f"{sk}_{p}.tif", out / f"{k}_{p}.tif")
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("world")
    ap.add_argument("--only")
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--chm-res", type=float, default=RES)
    ap.add_argument("--ept-res", type=float, default=0.0, help="cap the point spacing read (0: all points)")
    ap.add_argument("--full-radius", type=float, default=0.0, help="no cap for tiles centred within this many metres of the centre")
    ap.add_argument("--share-only", action="store_true", help="publish this region's finished tiles to the shared cache")
    a = ap.parse_args()
    w = world(a.world)
    out = cache_dir(w) / "lidar"
    out.mkdir(parents=True, exist_ok=True)
    meta_old = json.loads((out / "tiles.json").read_text()) if (out / "tiles.json").exists() else {}
    for f in out.glob("*_ndsm.tif"):              # publish tiles made before the shared cache existed
        k = f.name[: -len("_ndsm.tif")]
        share_out(w, out, k, a.chm_res, None, (meta_old.get(k) or {}).get("dataset"))
    if a.share_only:
        return
    index, shapely = ept_index(w)
    keys = a.only.split(",") if a.only else sorted(land_tiles(w))
    cx, cy = w["centre"]
    S = ROOT / 2 ** L
    # nearest the world centre first: the area around the airfield is usable early
    keys.sort(key=lambda k: np.hypot(*(np.array(list(map(int, k.split("_")))) * S + S / 2 - ROOT / 2)))
    todo = [k for k in keys if not (out / f"{k}_ndsm.tif").exists()]
    if a.limit:
        todo = todo[: a.limit]
    print(f"lidar: {len(keys)} land tiles, {len(todo)} to stream ({a.jobs} at a time)", flush=True)
    t0, done = time.time(), 0
    log = out / "tiles.json"
    meta = json.loads(log.read_text()) if log.exists() else {}

    def one(k):
        i, j = map(int, k.split("_"))
        ds = choose(index, shapely, w, tile_bounds(w, i, j))
        if not ds:
            return k, None, 0.0, "no EPT coverage"
        try:
            near = np.hypot(i * S + S / 2 - ROOT / 2, j * S + S / 2 - ROOT / 2) < a.full_radius
            cap = None if near else (a.ept_res or None)
            if share_in(w, out, k, a.chm_res, cap, ds) is not None:
                return k, ds, 0.0, None
            for attempt in range(4):
                try:
                    dt = run_tile(w, i, j, ds, out, a.chm_res, cap)
                    break
                except RuntimeError:
                    if attempt == 3:
                        raise
                    time.sleep(10 * 2 ** attempt)        # S3 reads fail now and then; a burst at start-up
            share_out(w, out, k, a.chm_res, cap, ds)
            return k, ds, dt, None
        except Exception as e:  # noqa: BLE001
            return k, ds, 0.0, str(e)

    with ThreadPoolExecutor(a.jobs) as ex:
        for k, ds, dt, err in ex.map(one, todo):
            done += 1
            meta[k] = {"dataset": ds, "seconds": round(dt), **({"error": err} if err else {})}
            log.write_text(json.dumps(meta, indent=0))
            el = time.time() - t0
            print(f"  {done}/{len(todo)} {k} {ds or ''} {dt:.0f}s {('ERROR ' + err[:200]) if err else ''} "
                  f"(elapsed {el / 60:.0f} min, eta {el / done * (len(todo) - done) / 60:.0f} min)", flush=True)
    missing = [k for k in keys if not (out / f"{k}_ndsm.tif").exists() and meta.get(k, {}).get("error") != "no EPT coverage"]
    if missing:
        raise SystemExit(f"lidar: {len(missing)} tiles failed: {', '.join(missing[:12])}")


if __name__ == "__main__":
    main()
