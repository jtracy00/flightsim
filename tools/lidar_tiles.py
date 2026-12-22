"""Lidar for the whole world, tile by tile: USGS 3DEP point clouds (public domain, streamed from the public
Entwine Point Tiles) rasterised per level-9 world tile (1280 m) into

    cache/<world>/lidar/<i>_<j>_ndsm.tif   max height above ground of every return (buildings + trees), 1 m
    cache/<world>/lidar/<i>_<j>_chm.tif    the same for vegetation only (ground, buildings, water removed), at
                                            --chm-res (0.5 m where the project has >= 4 pts/m2, WORKPLAN 2.4)
    cache/<world>/lidar/<i>_<j>_veg.tif    vegetation return statistics per 1 m cell: count, mean and stdev of
                                            height above ground (crown base estimate for Phase 4)

These feed tools/buildings_tiles.py (building detection) and the canopy heights of the forest scatter.

Newest lidar per tile (WORKPLAN 5B.2): newer USGS projects are often published only as 1 km LAZ tiles (no EPT
yet), e.g. pax's 2024 MD_4County_D24. Where such tiles cover a world tile at least as well as the EPT project,
with --laz they are downloaded to cache/lidar_laz/ (public domain, rockyweb.usgs.gov), rasterised, and removed once no
pending tile needs them. --redo-older moves tiles made from older lidar to lidar_<year>/ and rebuilds them.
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
sys.path.insert(0, str(Path(__file__).resolve().parent))
import fspaths as _fsp  # noqa: E402  (FS_CACHE / FS_REGIONS)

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
# 3DEP 2020+ classes 20 (ignored ground near breaklines), 21 (snow), 22 (temporal exclusion) aren't vegetation.
CANOPY = ("Classification != 2 && Classification != 6 && Classification != 9 && Classification != 17 && "
          "Classification != 20 && Classification != 21 && Classification != 22")
TNM = "https://tnmaccess.nationalmap.gov/api/v1/products"
UA = {"User-Agent": "lidar-tiles-fetch/1.0"}
CHUNK, RANGES = 8 << 20, 12     # LAZ download: range size, ranges in flight per file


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


def ds_year(name: str) -> int:
    """Flight year of a dataset name or '+'-joined names (the newest part): 2014 from ..._2014_LAS_2015, 2024
    from work units like MD_4County_D24."""
    ys = []
    for n in name.split("+"):
        y = [int(v) for v in re.findall(r"(?<!\d)(19[89]\d|20[0-4]\d)(?!\d)", n)]
        y += [2000 + int(v) for v in re.findall(r"_[A-Z](\d{2})(?=$|_|/)", n)]
        ys.append(min(y) if y else 0)
    return max(ys) if ys else 0


def laz_index(w: dict) -> list[dict]:
    """USGS LAZ tiles (TNM 'Lidar Point Cloud') over the world: url, project, year, bbox (lon/lat). Cached."""
    p = cache_dir(w) / "lidar" / "tnm_lpc.json"
    if p.exists():
        return json.loads(p.read_text())
    from pyproj import Transformer
    t = Transformer.from_crs(w["epsg"], 4326, always_xy=True)
    S = ROOT / 2 ** L
    ks = [tuple(map(int, k.split("_"))) for k in land_tiles(w)]
    x0 = min(i for i, _ in ks) * S - ROOT / 2 + w["centre"][0]
    x1 = (max(i for i, _ in ks) + 1) * S - ROOT / 2 + w["centre"][0]
    y0 = min(j for _, j in ks) * S - ROOT / 2 + w["centre"][1]
    y1 = (max(j for _, j in ks) + 1) * S - ROOT / 2 + w["centre"][1]
    lo, la = t.transform([x0, x1, x0, x1], [y0, y0, y1, y1])
    out, off = [], 0
    while True:
        for attempt in range(5):
            try:
                r = requests.get(TNM, params={"datasets": "Lidar Point Cloud (LPC)", "bbox": f"{min(lo)},{min(la)},{max(lo)},{max(la)}",
                                              "max": 1000, "offset": off, "outputFormat": "JSON"}, headers=UA, timeout=120)
                r.raise_for_status()
                d = r.json()
                break
            except Exception:  # noqa: BLE001
                if attempt == 4:
                    raise
                time.sleep(5 * 2 ** attempt)
        items = d.get("items", [])
        for it in items:
            u = it.get("downloadURL", "")
            m = re.search(r"/Projects/([^/]+)/", u)
            if not m or not u.lower().endswith(".laz") or m.group(1) == "legacy":
                continue
            bb = it["boundingBox"]
            out.append({"url": u, "project": m.group(1), "year": ds_year(m.group(1)), "size": it.get("sizeInBytes", 0),
                        "bbox": [bb["minX"], bb["minY"], bb["maxX"], bb["maxY"]]})
        off += len(items)
        if not items or off >= d.get("total", 0):
            break
    p.write_text(json.dumps(out))
    return out


def choose_laz(laz: list[dict], shapely, w, b, ept: str | None) -> list[dict]:
    """LAZ tiles of the newest project newer than the EPT pick that covers the tile (plus BUF) at least as well."""
    from pyproj import Transformer
    t = Transformer.from_crs(w["epsg"], 4326, always_xy=True)
    xs, ys = t.transform([b[0] - BUF, b[2] + BUF, b[0] - BUF, b[2] + BUF], [b[1] - BUF, b[1] - BUF, b[3] + BUF, b[3] + BUF])
    box = shapely.box(min(xs), min(ys), max(xs), max(ys))
    base = ds_year(ept) if ept else 0
    by: dict[int, list] = {}
    for it in laz:
        if it["year"] > base and shapely.box(*it["bbox"]).intersects(box):
            by.setdefault(it["year"], []).append(it)
    for year in sorted(by, reverse=True):
        got = by[year]
        cover = shapely.union_all([shapely.box(*it["bbox"]) for it in got]).intersection(box).area / box.area
        if cover >= 0.9:
            return got
    return []


class LazCache:
    """Downloads LAZ tiles once into cache/lidar_laz/, and removes each when the last tile needing it is done
    (they are 50-120 MB each and fully re-downloadable)."""
    def __init__(self, need: dict[str, list[str]]):
        import threading
        from webtiles import ROOT_DIR as RD
        self.dir = _fsp.CACHE / "lidar_laz"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.refs: dict[str, int] = {}
        for urls in need.values():
            for u in urls:
                self.refs[u] = self.refs.get(u, 0) + 1
        self.lock = threading.Lock()
        self.flocks: dict[str, threading.Lock] = {u: threading.Lock() for u in self.refs}

    def path(self, url: str) -> Path:
        return self.dir / url.rsplit("/", 1)[1]

    def get(self, url: str) -> Path:
        """rockyweb holds each connection to ~100 KB/s, but connections add up: fetch 8 MB ranges, RANGES at once."""
        p = self.path(url)
        with self.flocks[url]:
            if p.exists():
                return p
            size = int(requests.head(url, headers=UA, timeout=60, allow_redirects=True).headers["Content-Length"])
            part = Path(str(p) + ".part")
            with open(part, "wb") as f:
                f.truncate(size)

            def chunk(lo: int) -> None:
                hi = min(size, lo + CHUNK) - 1
                for attempt in range(8):
                    try:
                        r = requests.get(url, headers={**UA, "Range": f"bytes={lo}-{hi}"}, timeout=120)
                        r.raise_for_status()
                        if len(r.content) != hi - lo + 1:
                            raise IOError(f"short range {lo}-{hi}: {len(r.content)}")
                        with open(part, "r+b") as f:
                            f.seek(lo)
                            f.write(r.content)
                        return
                    except Exception:  # noqa: BLE001
                        if attempt == 7:
                            raise
                        time.sleep(3 * 2 ** min(attempt, 4))
            with ThreadPoolExecutor(RANGES) as ex:
                list(ex.map(chunk, range(0, size, CHUNK)))
            part.rename(p)
        return p

    def release(self, urls: list[str]) -> None:
        with self.lock:
            for u in urls:
                self.refs[u] -= 1
                if self.refs[u] <= 0 and self.path(u).exists():
                    self.path(u).unlink()


def land_tiles(w: dict) -> set[str]:
    """Level-9 tiles with at least 1 % land, from the water mask (alpha) of the level-10 colour tiles."""
    from PIL import Image
    cache = cache_dir(w) / "lidar" / "land_tiles.json"
    if cache.exists():
        return set(json.loads(cache.read_text()))
    import region
    m = region.load_or_new(w["name"])
    if "colour" not in m.get("layers", {}) or not m["layers"]["colour"].get("tiles"):
        # the build runs lidar beside the imagery bake (WORKPLAN 11.1), before the water mask exists: every tile
        # counts as land (open water returns few lidar points, so those tiles are cheap). Not cached.
        from rb import spec as rbspec
        keys = [f"{i}_{j}" for i, j in rbspec.load(w["name"]).tiles(9)]
        print(f"lidar: no water mask yet, all {len(keys)} tiles treated as land", flush=True)
        return set(keys)
    idx = region.index(m)
    out = set()
    ext = m["layers"]["colour"]["ext"]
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


def dem_tile(w: dict, b: tuple, path: Path) -> Path | None:
    """The region's 3DEP bare-earth DEM (cache/<slug>/height_region.raw, 1.25 m) around one lidar tile as a GeoTIFF,
    for filters.hag_dem. None if the region has no DEM ring (legacy worlds)."""
    import rasterio
    from rasterio.transform import from_origin
    mp = cache_dir(w) / "height_region.json"
    if not mp.exists():
        return None
    meta = json.loads(mp.read_text())
    n, sp, half = meta["n"], meta["spacing"], meta["half"]
    A = np.memmap(cache_dir(w) / "height_region.raw", dtype=np.float32, mode="r", shape=(n, n))
    cx, cy = w["centre"]
    m = BUF + 5
    c0 = max(0, int(np.floor((b[0] - m - (cx - half)) / sp)))
    c1 = min(n, int(np.ceil((b[2] + m - (cx - half)) / sp)) + 1)
    r0 = max(0, int(np.floor(((cy + half) - (b[3] + m)) / sp)))
    r1 = min(n, int(np.ceil(((cy + half) - (b[1] - m)) / sp)) + 1)
    if c0 >= c1 or r0 >= r1:
        return None
    sub = np.array(A[r0:r1, c0:c1])
    tr = from_origin(cx - half + c0 * sp - sp / 2, cy + half - r0 * sp + sp / 2, sp, sp)   # corner samples as pixel centres
    with rasterio.open(path, "w", driver="GTiff", width=sub.shape[1], height=sub.shape[0], count=1, dtype="float32",
                       crs=f"EPSG:{w['epsg']}", transform=tr) as d:
        d.write(sub, 1)
    return path


class MemBudget:
    """PDAL holds a tile's points in memory: ~1.7 GB for a 1280 m tile at 18.6 pts/m2 (luke10, measured
    2026-12-19), ~60 bytes a point. Six of those on an 8 GB machine swapped (28 GB written, 33 % system time).
    Tiles start only while their estimate fits the budget; one always may run. The budget is the machine's
    whole memory: 70 % made luke10 slower (44 tiles in 15 min vs 64 in 15 min swapping at 6 jobs; macOS
    compresses PDAL's arrays well), so it only stops the worst cases (6 x 2+ GB tiles of 20+ pts/m2)."""

    def __init__(self, gb: float = 0.0):
        import threading
        try:
            import psutil
            tot = psutil.virtual_memory().total / 1e9
        except ImportError:
            tot = 8.0
        self.total = gb or tot
        self.used = 0.0
        self.cv = threading.Condition()

    @staticmethod
    def need(dens: float) -> float:
        S = ROOT / 2 ** 9
        return 0.15 + S * S * dens * 60e-9

    def hold(self, gb: float):
        import contextlib

        @contextlib.contextmanager
        def cm():
            with self.cv:
                while self.used > 0 and self.used + gb > self.total:
                    self.cv.wait()
                self.used += gb
            try:
                yield
            finally:
                with self.cv:
                    self.used -= gb
                    self.cv.notify_all()
        return cm()


def run_tile(w: dict, i: int, j: int, dataset: str, out: Path, chm_res: float = RES, ept_res: float | None = None,
             files: list[Path] | None = None, hag: str = "nn", veg: bool = False) -> float:
    """hag "nn": height above the nearest ground return of the same survey (filters.hag_nn); "dem": above the
    region's 3DEP DEM (filters.hag_dem), ~40 % less CPU after the read, median 4-7 cm from "nn" on pax_dev (p95
    0.3 m), but wrong where the ground changed between the DEM's survey and the points' (WORKPLAN 11.2): used
    outside the hero radius only. veg: also write the vegetation statistics raster (no reader uses it yet)."""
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
    if files:                       # LAZ tiles: crop each to the tile (+BUF) in its own CRS before merging
        from pyproj import CRS
        for fp in files:
            info = json.loads(subprocess.run(["pdal", "info", "--metadata", str(fp)], capture_output=True, text=True).stdout)
            srs = info["metadata"]["srs"]["horizontal"]
            tr = Transformer.from_crs(w["epsg"], CRS.from_wkt(srs), always_xy=True)
            cx, cy = tr.transform([b[0] - BUF, b[2] + BUF, b[0] - BUF, b[2] + BUF], [b[1] - BUF, b[1] - BUF, b[3] + BUF, b[3] + BUF])
            tag = f"r{len(readers)}"
            readers.append({"type": "readers.las", "filename": str(fp), "tag": tag})
            readers.append({"type": "filters.crop", "bounds": f"([{min(cx)},{max(cx)}],[{min(cy)},{max(cy)}])", "inputs": [tag], "tag": "c" + tag})
        crops = [r["tag"] for r in readers if r["type"] == "filters.crop"]
        if len(crops) > 1:
            readers.append({"type": "filters.merge", "inputs": crops})
    for ds in ([] if files else dataset.split("+")):
        reader = {"type": "readers.ept", "filename": EPT_URL.format(dataset=ds),
                  "bounds": f"([{min(xs)},{max(xs)}],[{min(ys)},{max(ys)}])", "threads": 6, "tag": f"r{len(readers)}"}
        if ept_res:                 # dense projects: read only the octree depth the grids need
            reader["resolution"] = depth_spacing(ds, ept_res)
        readers.append(reader)
    if not files and len(readers) > 1:
        readers.append({"type": "filters.merge", "inputs": [r["tag"] for r in readers]})
    dem = dem_tile(w, b, out / f"{i}_{j}_dem.part.tif") if hag == "dem" else None
    pipe = [
        *readers,
        {"type": "filters.range", "limits": "Classification![7:7],Classification![18:18]"},
        {"type": "filters.reprojection", "out_srs": f"EPSG:{w['epsg']}"},
        {"type": "filters.hag_dem", "raster": str(dem)} if dem else {"type": "filters.hag_nn"},
        {"type": "filters.range", "limits": f"HeightAboveGround[-1:{MAX_HAG}]"},
        {"type": "writers.gdal", "filename": str(nd) + ".part", **grid},
        {"type": "filters.expression", "expression": CANOPY},
        {"type": "writers.gdal", "filename": str(ch) + ".part", **grid_chm},
    ] + ([{"type": "writers.gdal", "filename": str(vg) + ".part", **grid_veg}] if veg else [])
    t = time.time()
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
        json.dump(pipe, f)
    r = subprocess.run(["pdal", "pipeline", f.name], capture_output=True, text=True)
    Path(f.name).unlink()
    if dem:
        dem.unlink(missing_ok=True)
    if r.returncode:
        raise RuntimeError(r.stderr[-800:])
    Path(str(ch) + ".part").rename(ch)
    if veg:
        Path(str(vg) + ".part").rename(vg)
    Path(str(nd) + ".part").rename(nd)   # ndsm last: its presence marks the tile done
    return time.time() - t


PRODUCTS = ("chm", "veg", "ndsm")          # ndsm last: its presence marks a tile done
OPTIONAL = ("veg",)                        # written with --veg only (WORKPLAN 11.2: nothing reads it)


def shared_dir(w: dict) -> Path:
    """Tiles by their UTM corner, shared by every region on the same 1,280 m grid (decision 6)."""
    from webtiles import ROOT_DIR as RD
    d = _fsp.CACHE / "lidar_shared" / str(w["epsg"])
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


def chm_ok(f: Path, chm_res: float) -> bool:
    """is this canopy tile really at chm_res? (a run by hand once filled a region with the default resolution)"""
    import rasterio
    try:
        with rasterio.open(f) as r:
            return abs(r.res[0] - chm_res) < 0.01 * chm_res
    except rasterio.errors.RasterioIOError:
        return False


def share_out(w: dict, out: Path, k: str, chm_res: float, ept_res: float | None, dataset: str | None, hag: str = "nn") -> None:
    """Publish a finished region tile to the shared cache (hard links: no extra disk)."""
    sd, sk = shared_dir(w), _skey(w, k, chm_res)
    if not (out / f"{k}_ndsm.tif").exists() or not chm_ok(out / f"{k}_chm.tif", chm_res):
        return
    if (sd / f"{sk}_ndsm.tif").exists():
        old = json.loads((sd / f"{sk}.json").read_text()).get("dataset") if (sd / f"{sk}.json").exists() else None
        newer = bool(dataset and old and ds_year(dataset) > ds_year(old))
        fuller = (out / f"{k}_veg.tif").exists() and not (sd / f"{sk}_veg.tif").exists()
        if not newer and not fuller and (not dataset or not old or not (set(dataset.split("+")) > set(old.split("+")))):
            return
        aside = sd / "replaced"                            # a fuller tile replaces it; keep the old one aside
        aside.mkdir(exist_ok=True)
        for p in [*(sd / f"{sk}_{q}.tif" for q in PRODUCTS), sd / f"{sk}.json"]:
            if p.exists():
                p.rename(aside / p.name)
    for p in PRODUCTS:
        if p in OPTIONAL and not (out / f"{k}_{p}.tif").exists():
            continue
        _link(out / f"{k}_{p}.tif", sd / f"{sk}_{p}.tif.part" if p == "ndsm" else sd / f"{sk}_{p}.tif")
    (sd / f"{sk}.json").write_text(json.dumps({"dataset": dataset, "ept_res": ept_res, "from": w["name"], "hag": hag}))
    (sd / f"{sk}_ndsm.tif.part").rename(sd / f"{sk}_ndsm.tif")


def share_in(w: dict, out: Path, k: str, chm_res: float, ept_res: float | None, dataset: str | None = None,
             hag: str = "nn", veg: bool = True) -> dict | None:
    """Take a tile from the shared cache if one at least as dense, from every wanted project, exists."""
    sd, sk = shared_dir(w), _skey(w, k, chm_res)
    if not (sd / f"{sk}_ndsm.tif").exists() or not chm_ok(sd / f"{sk}_chm.tif", chm_res):
        return None
    meta = json.loads((sd / f"{sk}.json").read_text()) if (sd / f"{sk}.json").exists() else {}
    if dataset and meta.get("dataset") and set(dataset.split("+")) - set(meta["dataset"].split("+")):
        return None                                       # cached tile lacks a project this tile needs
    if dataset and ds_year(meta.get("dataset") or "") < ds_year(dataset):
        return None                                       # cached tile is from older lidar
    if veg and not (sd / f"{sk}_veg.tif").exists():
        return None
    have = meta.get("ept_res")
    if have and (ept_res is None or have > ept_res):       # cached tile is sparser than wanted
        return None
    if meta.get("hag", "nn") == "dem" and hag == "nn":       # cheap height above ground where full is wanted
        return None
    for p in PRODUCTS:
        if p in OPTIONAL and not (sd / f"{sk}_{p}.tif").exists():
            continue
        _link(sd / f"{sk}_{p}.tif", out / f"{k}_{p}.tif")
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("world")
    ap.add_argument("--only")
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--chm-res", type=float, default=RES)
    ap.add_argument("--density", type=float, default=10.0, help="the project's points per m2, for the memory "
                    "budget (WORKPLAN 11.2)")
    ap.add_argument("--mem-gb", type=float, default=0.0, help="memory for PDAL processes (0: the machine's)")
    ap.add_argument("--ept-res", type=float, default=0.0, help="cap the point spacing read (0: all points)")
    ap.add_argument("--full-radius", type=float, default=0.0, help="no cap for tiles centred within this many metres of the centre")
    ap.add_argument("--cheap-beyond", type=float, default=0.0, help="tiles centred farther than this many metres from "
                    "the centre take their height above ground from the 3DEP DEM (filters.hag_dem; WORKPLAN 11.2)")
    ap.add_argument("--veg", action=argparse.BooleanOptionalAction, default=True, help="write <tile>_veg.tif (vegetation return "
                    "statistics: how tools/buildings_tiles.py tells a roof from a crown); --no-veg to leave it out")
    ap.add_argument("--share-only", action="store_true", help="publish this region's finished tiles to the shared cache")
    ap.add_argument("--laz", action="store_true", help="also use newer LAZ-only projects (slow: rockyweb serves ~100 KB/s per "
                    "connection, hours for a full region; off by default, WORKPLAN 5B.2)")
    ap.add_argument("--redo-older", action="store_true", help="rebuild tiles whose lidar is older than what exists now")
    a = ap.parse_args()
    w = world(a.world)
    out = cache_dir(w) / "lidar"
    out.mkdir(parents=True, exist_ok=True)
    meta_old = json.loads((out / "tiles.json").read_text()) if (out / "tiles.json").exists() else {}
    for f in out.glob("*_ndsm.tif"):              # publish tiles made before the shared cache existed
        k = f.name[: -len("_ndsm.tif")]
        share_out(w, out, k, a.chm_res, None, (meta_old.get(k) or {}).get("dataset"), (meta_old.get(k) or {}).get("hag", "nn"))
    if a.share_only:
        return
    index, shapely = ept_index(w)
    keys = [k for k in a.only.split(",") if k != "none"] if a.only else sorted(land_tiles(w))
    if a.only and keys:                           # an --area run (11.5): its land tiles only
        land = land_tiles(w)
        keys = [k for k in keys if k in land]
    cx, cy = w["centre"]
    S = ROOT / 2 ** L
    laz = laz_index(w) if a.laz else []
    pick: dict[str, tuple[str | None, list[dict]]] = {}
    for k in keys:
        i, j = map(int, k.split("_"))
        ds = choose(index, shapely, w, tile_bounds(w, i, j))
        lz = choose_laz(laz, shapely, w, tile_bounds(w, i, j), ds) if laz else []
        pick[k] = ("+".join(sorted({it["project"] for it in lz})), lz) if lz else (ds, [])
    if a.redo_older:                              # move tiles made from older lidar aside (lidar_<year>/), rebuild
        for k in keys:
            have = (meta_old.get(k) or {}).get("dataset")
            want = pick[k][0]
            if (out / f"{k}_ndsm.tif").exists() and have and want and ds_year(want) > ds_year(have):
                aside = out.parent / f"lidar_{ds_year(have)}"
                aside.mkdir(exist_ok=True)
                for q in PRODUCTS:
                    f = out / f"{k}_{q}.tif"
                    if f.exists():
                        f.rename(aside / f.name)
    if laz:
        # row by row, so each LAZ tile's neighbours finish together and it can be released
        keys.sort(key=lambda k: tuple(reversed(list(map(int, k.split("_"))))))
    else:
        # nearest the world centre first: the area around the airfield is usable early
        keys.sort(key=lambda k: np.hypot(*(np.array(list(map(int, k.split("_")))) * S + S / 2 - ROOT / 2)))
    for k in keys:                                # tiles left at another resolution: made (or taken) again
        if (out / f"{k}_ndsm.tif").exists() and (not chm_ok(out / f"{k}_chm.tif", a.chm_res) or a.veg and not (out / f"{k}_veg.tif").exists()):
            for q in PRODUCTS:
                (out / f"{k}_{q}.tif").unlink(missing_ok=True)
    todo = [k for k in keys if not (out / f"{k}_ndsm.tif").exists()]
    if a.limit:
        todo = todo[: a.limit]
    print(f"lidar: {len(keys)} land tiles, {len(todo)} to stream ({a.jobs} at a time)", flush=True)
    t0, done = time.time(), 0
    log = out / "tiles.json"
    meta = json.loads(log.read_text()) if log.exists() else {}

    lc = LazCache({k: [it["url"] for it in pick[k][1]] for k in todo if pick[k][1]})
    n_laz = len(lc.refs)
    if n_laz:
        gb = sum(it["size"] for k in todo for it in pick[k][1] if it["url"] in lc.refs) / max(1, sum(lc.refs.values())) * n_laz / 1e9
        print(f"lidar: {sum(1 for k in todo if pick[k][1])} tiles from LAZ ({n_laz} files, ~{gb:.0f} GB streamed)", flush=True)

    hags: dict[str, str] = {}

    def one(k):
        i, j = map(int, k.split("_"))
        ds, lz = pick[k]
        if not ds:
            return k, None, 0.0, "no EPT coverage"
        if lz:
            urls = [it["url"] for it in lz]
            try:
                files = [lc.get(u) for u in urls]
                for attempt in range(3):
                    try:
                        dt = run_tile(w, i, j, ds, out, a.chm_res, None, files, veg=a.veg)
                        break
                    except RuntimeError:
                        if attempt == 2:
                            raise
                        time.sleep(5)
                share_out(w, out, k, a.chm_res, None, ds)
                return k, ds, dt, None
            except Exception as e:  # noqa: BLE001
                return k, ds, 0.0, str(e)
            finally:
                lc.release(urls)
        try:
            dist = np.hypot(i * S + S / 2 - ROOT / 2, j * S + S / 2 - ROOT / 2)
            near = dist < a.full_radius
            cap = None if near else (a.ept_res or None)
            hag = "dem" if a.cheap_beyond and dist >= a.cheap_beyond else "nn"
            hags[k] = hag
            if share_in(w, out, k, a.chm_res, cap, ds, hag, a.veg) is not None:
                return k, ds, 0.0, None
            dens = min(a.density, 1.33 / cap ** 2) if cap else a.density
            need = mem.need(dens)
            with mem.hold(need):
                for attempt in range(4):
                    try:
                        dt = run_tile(w, i, j, ds, out, a.chm_res, cap, hag=hag, veg=a.veg)
                        break
                    except RuntimeError:
                        if attempt == 3:
                            raise
                        time.sleep(10 * 2 ** attempt)    # S3 reads fail now and then; a burst at start-up
            share_out(w, out, k, a.chm_res, cap, ds, hag)
            return k, ds, dt, None
        except Exception as e:  # noqa: BLE001
            return k, ds, 0.0, str(e)

    mem = MemBudget(a.mem_gb)
    print(f"lidar: memory budget {mem.total:.1f} GB ({mem.need(a.density):.1f} GB a full-density tile at "
          f"{a.density:.1f} pts/m2)", flush=True)
    with ThreadPoolExecutor(a.jobs) as ex:
        for k, ds, dt, err in ex.map(one, todo):
            done += 1
            meta[k] = {"dataset": ds, "seconds": round(dt), "hag": hags.get(k, "nn"), **({"error": err} if err else {})}
            log.write_text(json.dumps(meta, indent=0))
            el = time.time() - t0
            print(f"  {done}/{len(todo)} {k} {ds or ''} {dt:.0f}s {('ERROR ' + err[:200]) if err else ''} "
                  f"(elapsed {el / 60:.0f} min, eta {el / done * (len(todo) - done) / 60:.0f} min)", flush=True)
    missing = [k for k in keys if not (out / f"{k}_ndsm.tif").exists() and meta.get(k, {}).get("error") != "no EPT coverage"]
    if missing:
        raise SystemExit(f"lidar: {len(missing)} tiles failed: {', '.join(missing[:12])}")


if __name__ == "__main__":
    main()
