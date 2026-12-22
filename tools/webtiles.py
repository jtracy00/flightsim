"""Build the offline world tile pyramid around a hero airfield (Phase 1 world streaming).

    tools/.venv/bin/python tools/webtiles.py knhk fetch     # internet: rings -> cache/
    tools/.venv/bin/python tools/webtiles.py knhk tiles     # offline: cache -> regions/<name>/ (then tools/region.py seal)

Only the `fetch` step touches the network (public-domain USGS 3DEP elevation and USDA NAIP imagery from the
USGS TNM ImageServers). Its output is cached; `tiles` bakes a static quadtree the sim reads from local disk,
so the packaged sim runs fully offline.

World frame: x east, y north, metres, origin at the world centre (the hero airfield, snapped to 10 m) in the
local UTM zone. Root tile = ROOT metres square; level L tile size S_L = ROOT / 2^L, 256 cells per tile.

Height tiles: 259 x 259 corner samples (k = -1 .. 257, one-sample apron for normals), uint16 stored as row deltas,
h = (v - 32768) / 32 m, gzip -> h/<L>/<i>_<j>.h16z. Sea-floor bathymetry is clamped to 0 (water surface).
Colour tiles: 258 x 258 pixel-centred (one-pixel apron), RGB = NAIP, A = water (NDWI), WebP -> c/<L>/<i>_<j>.webp.
Tile (i, j): i east, j north, counted from the root's south-west corner.
"""
from __future__ import annotations

import gzip
import io
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import fspaths as _fsp  # noqa: E402  (FS_CACHE / FS_REGIONS)

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import requests
from PIL import Image
from rasterio.io import MemoryFile

ROOT_DIR = Path(__file__).resolve().parent.parent
ELEV = "https://elevation.nationalmap.gov/arcgis/rest/services/3DEPElevation/ImageServer/exportImage"
NAIP = "https://imagery.nationalmap.gov/arcgis/rest/services/USGSNAIPImagery/ImageServer/exportImage"
ROOT = 655360.0
CELLS = 256

WORLDS = {
    "knhk": {
        "title": "NAS Patuxent River (KNHK) and the Chesapeake",
        "lonlat": (-76.4118, 38.2860),
        "epsg": 6347,                     # NAD83(2011) / UTM 18N
        # (name, half-size m, spacing m). Each ring is a square raster centred on the world origin.
        "height": [("horizon", 327680, 160.0), ("far", 81920, 10.0), ("mid", 20480, 2.5), ("hero", 10240, 1.25)],
        "colour": [("horizon", 327680, 160.0), ("far", 81920, 20.0), ("mid", 20480, 2.5), ("hero", 5120, 0.625)],
        # full-resolution local rasters (RGB + NIR GeoTIFF in the world CRS) baked into the finest level
        "colour_insets": [("knhk_hero", "cache/sources/naip/knhk_hero_0.3m.tif", 13)],
    },
}


def session() -> requests.Session:
    s = requests.Session()
    s.headers["User-Agent"] = "flightsim-webtiles/0.1"
    return s


_S = session()


def get(url: str, params: dict, tries: int = 6) -> bytes:
    for attempt in range(tries):
        try:
            r = _S.get(url, params=params, timeout=600)
            r.raise_for_status()
            if not r.content.startswith((b"II*\x00", b"MM\x00*")):
                raise RuntimeError(f"not a TIFF: {r.content[:200]!r}")
            return r.content
        except Exception as e:   # noqa: BLE001 - network flakiness, retried
            if attempt == tries - 1:
                raise
            print(f"    retry {attempt + 1}: {e}")
            time.sleep(3 * 2 ** attempt)
    raise RuntimeError("unreachable")


def world(name: str) -> dict:
    """A legacy world from WORLDS, or a region from tools/regions.json (tools/rb, WORKPLAN Phase 2)."""
    from pyproj import Transformer
    if name not in WORLDS:
        from rb import build as rbbuild, spec as rbspec
        return rbbuild.world(rbspec.load(name))
    w = dict(WORLDS[name])
    x, y = Transformer.from_crs(4326, w["epsg"], always_xy=True).transform(*w["lonlat"])
    w["centre"] = (round(x / 10) * 10, round(y / 10) * 10)
    w["name"] = name
    return w


def cache_dir(w: dict) -> Path:
    d = _fsp.CACHE / w["name"]
    d.mkdir(parents=True, exist_ok=True)
    return d


# ------------------------------------------------------------------ fetch (the only network step)
def fetch_ring(w: dict, kind: str, ring: str, half: float, r: float):
    """Height rings are corner-registered (N+1 samples, sample p at X0 + p r); colour rings pixel-centred."""
    cx, cy = w["centre"]
    X0, Y1 = cx - half, cy + half                       # west edge, north edge
    if kind == "height":
        n = int(round(2 * half / r)) + 1
        chunk, shape, dtype = int(np.clip(164000 / r, 512, 4000)), (n, n), np.float32
        off = -0.5                                       # pixel p centre at X0 + p r
    else:
        n = int(round(2 * half / r))
        # NAIP mosaics on the fly: server time grows with the ground area of a request, so coarse rings use
        # small chunks (a 655 km request times out)
        chunk, shape, dtype = int(np.clip(64000 / r, 256, 2000)), (n, n, 4), np.uint8
        off = 0.0                                        # pixel p centre at X0 + (p + 0.5) r
    path = cache_dir(w) / f"{kind}_{ring}.raw"
    done_path = path.with_suffix(".done.json")
    done = set(json.loads(done_path.read_text())) if done_path.exists() else set()
    mm = np.memmap(path, dtype=dtype, mode="r+" if path.exists() else "w+", shape=shape)
    jobs = [(r0, c0) for r0 in range(0, n, chunk) for c0 in range(0, n, chunk) if f"{r0}_{c0}" not in done]
    print(f"{kind} {ring}: {n} px at {r} m, {len(jobs)} chunks to fetch")

    def region(r0: int, c0: int, h: int, wd: int, depth: int = 0):
        """Fetch rows r0..r0+h, cols c0..c0+wd; a request the server keeps failing is split into quarters."""
        bbox = (X0 + (c0 + off) * r, Y1 - (r0 + h + off) * r, X0 + (c0 + wd + off) * r, Y1 - (r0 + off) * r)
        p = dict(bbox=",".join(f"{v:.3f}" for v in bbox), bboxSR=w["epsg"], imageSR=w["epsg"], size=f"{wd},{h}",
                 format="tiff", interpolation="RSP_BilinearInterpolation", f="image")
        if kind == "height":
            p.update(pixelType="F32")
        else:
            p.update(pixelType="U8", bandIds="0,1,2,3")
        try:
            content = get(ELEV if kind == "height" else NAIP, p, tries=3 if min(h, wd) > 128 and depth < 3 else 6)
        except Exception as e:   # noqa: BLE001
            if min(h, wd) <= 128 or depth >= 3:
                print(f"    giving up on {r0},{c0} {h}x{wd}: {e}  (left empty)")
                return
            print(f"    splitting {r0},{c0} {h}x{wd}")
            h2, w2 = h // 2, wd // 2
            for rr, hh in ((r0, h2), (r0 + h2, h - h2)):
                for cc, ww in ((c0, w2), (c0 + w2, wd - w2)):
                    region(rr, cc, hh, ww, depth + 1)
            return
        with MemoryFile(io.BytesIO(content)) as mf, mf.open() as src:
            a = src.read()
            nod = src.nodata
        if a.shape[1:] != (h, wd):
            raise RuntimeError(f"chunk shape {a.shape} != {(h, wd)}")
        if kind == "height":
            v = a[0].astype(np.float32)
            if nod is not None:
                v[v == nod] = np.nan
            v[v < -1e4] = np.nan
            mm[r0:r0 + h, c0:c0 + wd] = v
        else:
            mm[r0:r0 + h, c0:c0 + wd] = np.moveaxis(a[:4], 0, -1)

    def one(job):
        r0, c0 = job
        region(r0, c0, min(chunk, n - r0), min(chunk, n - c0))
        return job

    t = time.time()
    with ThreadPoolExecutor(4) as ex:
        for k, (r0, c0) in enumerate(ex.map(one, jobs)):
            done.add(f"{r0}_{c0}")
            if k % 4 == 3 or k == len(jobs) - 1:
                mm.flush()
                done_path.write_text(json.dumps(sorted(done)))
                print(f"  {k + 1}/{len(jobs)}  {time.time() - t:.0f}s", flush=True)
    mm.flush()
    meta = {"kind": kind, "ring": ring, "half": half, "spacing": r, "n": n}
    path.with_suffix(".json").write_text(json.dumps(meta))


def fetch(w: dict, only: str | None = None):
    # coarse first: the world is viewable (and testable) long before the hero ring lands
    order = sorted([("height", *x) for x in w["height"]] + [("colour", *x) for x in w["colour"]], key=lambda t: -t[3])
    for kind, ring, half, r in order:
        if only and only not in (ring, kind, f"{kind}_{ring}"):
            continue
        fetch_ring(w, kind, ring, half, r)


# ------------------------------------------------------------------ tiles (offline)
def ring_mips(w: dict, kind: str, ring: str):
    """Yield (spacing, array) from the ring's native spacing up, halving each time. Heights: [1 2 1] decimation
    (stays corner-registered); colour: 2x2 box (stays pixel-centred)."""
    meta = json.loads((cache_dir(w) / f"{kind}_{ring}.json").read_text())
    n, r = meta["n"], meta["spacing"]
    if kind == "height":
        a = np.array(np.memmap(cache_dir(w) / f"{kind}_{ring}.raw", dtype=np.float32, mode="r", shape=(n, n)))
        a = np.nan_to_num(a, nan=0.0)
        np.maximum(a, 0.0, out=a)          # bathymetry -> water surface; Maryland has no land below sea level
    else:
        a = np.memmap(cache_dir(w) / f"{kind}_{ring}.raw", dtype=np.uint8, mode="r", shape=(n, n, 4))
    while True:
        yield r, a, meta
        if (a.shape[0] < 2 * CELLS):
            return
        if kind == "height":
            a = half_corner(half_corner(a).T).T
        else:
            m = (a.shape[0] // 2) * 2
            f = a[:m, :m].astype(np.uint16)
            a = ((f[0::2, 0::2] + f[1::2, 0::2] + f[0::2, 1::2] + f[1::2, 1::2] + 2) // 4).astype(np.uint8)
        r *= 2


def window(a, r0: int, c0: int, n: int) -> np.ndarray:
    """a[r0:r0+n, c0:c0+n] with indices clamped to the array (the apron at a ring's outer edge repeats the edge)."""
    rows = np.clip(np.arange(r0, r0 + n), 0, a.shape[0] - 1)
    cols = np.clip(np.arange(c0, c0 + n), 0, a.shape[1] - 1)
    lo, hi = rows.min(), rows.max() + 1
    return np.asarray(a[lo:hi])[rows - lo][:, cols]


def half_corner(a: np.ndarray) -> np.ndarray:
    """Corner-registered 2x decimation along axis 1: out[k] = [1 2 1]/4 around a[2k] (edges clamped)."""
    even, odd = a[:, 0::2], a[:, 1::2]
    b = even * 0.5
    b[:, 1:] += odd[:, : b.shape[1] - 1] * 0.25
    b[:, :-1] += odd[:, : b.shape[1] - 1] * 0.25
    b[:, 0] += a[:, 0] * 0.25
    b[:, -1] += a[:, -1] * 0.25
    return np.ascontiguousarray(b, dtype=np.float32)


def water_mask(rgbn: np.ndarray) -> np.ndarray:
    """Open water from NAIP: it reflects almost no NIR. NDWI (green vs NIR) catches clear deep water; the NIR/green
    ratio catches turbid shallows and shoreline water (ratio ~0.8-1.0, while pavement and roofs, bright in NIR,
    sit at 1.2+); a darkness term keeps shadowed pavement out."""
    g = rgbn[..., 1].astype(np.float32)
    nir = rgbn[..., 3].astype(np.float32)
    ndwi = (g - nir) / np.maximum(g + nir, 1.0)
    w = np.clip((ndwi - 0.02) / 0.12, 0, 1)
    ratio = nir / np.maximum(g, 1.0)
    t = np.clip((1.12 - ratio) / 0.12, 0, 1) * np.clip((110 - nir) / 30, 0, 1)
    w = np.maximum(w, t)
    # NAIP has no quarter-quads over open water (and none offshore): no data means water
    w[rgbn[..., :3].max(axis=-1) == 0] = 1.0
    return w


# ---------------------------------------------------------------- imagery calibration (generic, data-driven)
# Aerial orthoimagery carries the atmosphere of its own flight: path radiance adds a bluish offset that lifts the
# darks (forest canopy reads cyan-grey). The renderer adds its own aerial perspective, so the source haze is removed
# here by dark-object subtraction: per ~2.5 km block, the 0.5th percentile of land pixels per band is the haze
# offset; the block field is outlier-filtered, filled, smoothed and sampled bilinearly. Correction is in linear
# light and keeps white white: L' = f + (L - D) (1 - f) / (1 - D), with f the reflectance of the darkest real
# objects (deep canopy shade, about 1 %).
HAZE_BLOCK_M = 2560.0
DARK_FLOOR = 0.012


def srgb_to_lin(v):
    v = np.asarray(v, np.float32) / 255.0
    return np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)


def lin_to_srgb(l):
    l = np.clip(l, 0.0, 1.0)
    v = np.where(l <= 0.0031308, l * 12.92, 1.055 * np.power(l, 1 / 2.4) - 0.055)
    return np.clip(np.round(v * 255.0), 0, 255).astype(np.uint8)


def haze_field(w: dict) -> dict:
    """Dark-object haze offsets (linear, per band) on a block grid over the world's haze ring (cached)."""
    path = cache_dir(w) / "haze.npz"
    if path.exists():
        z = np.load(path)
        return {"x0": float(z["x0"]), "y1": float(z["y1"]), "block": float(z["block"]), "field": z["field"]}
    from scipy import ndimage
    ring = w.get("haze_ring", "mid")
    meta = json.loads((cache_dir(w) / f"colour_{ring}.json").read_text())
    n, r, half = meta["n"], meta["spacing"], meta["half"]
    a = np.memmap(cache_dir(w) / f"colour_{ring}.raw", dtype=np.uint8, mode="r", shape=(n, n, 4))
    B = int(round(HAZE_BLOCK_M / r))
    sub = max(1, B // 512)
    nb = (n + B - 1) // B
    f = np.full((nb, nb, 3), np.nan, np.float32)
    for bj in range(nb):
        for bi in range(nb):
            blk = np.asarray(a[bj * B:(bj + 1) * B:sub, bi * B:(bi + 1) * B:sub])
            land = (water_mask(blk) < 0.3) & (blk[..., :3].min(-1) > 0)
            if land.mean() < 0.1:
                continue
            f[bj, bi] = np.percentile(blk[..., :3][land], 0.5, axis=0)
    # blocks touching no-data edges or dominated by bright surfaces give implausible offsets: drop them
    med = np.nanmedian(f.reshape(-1, 3), axis=0)
    bad = np.any((f < 0.45 * med) | (f > 1.8 * med), axis=-1)
    f[bad] = np.nan
    valid = ~np.isnan(f[..., 0])
    idx = ndimage.distance_transform_edt(~valid, return_distances=False, return_indices=True)
    f = f[idx[0], idx[1]]
    f = np.stack([ndimage.gaussian_filter(f[..., k], 1.0, mode="nearest") for k in range(3)], -1)
    field = srgb_to_lin(f).astype(np.float32)
    print(f"haze field {nb}x{nb} from {ring}: median sRGB {np.round(med)}, {valid.mean():.0%} blocks measured")
    np.savez(path, x0=-half, y1=half, block=B * r, field=field)
    return {"x0": -half, "y1": half, "block": B * r, "field": field}


def haze_at(h: dict, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Bilinear haze offset (linear RGB) at world coordinates; clamps to the edge blocks outside the field."""
    f = h["field"]
    u = np.clip((x - h["x0"]) / h["block"] - 0.5, 0, f.shape[1] - 1)
    v = np.clip((h["y1"] - y) / h["block"] - 0.5, 0, f.shape[0] - 1)
    i0, j0 = np.floor(u).astype(int), np.floor(v).astype(int)
    i1, j1 = np.minimum(i0 + 1, f.shape[1] - 1), np.minimum(j0 + 1, f.shape[0] - 1)
    fu, fv = (u - i0)[..., None], (v - j0)[..., None]
    top = f[j0, i0] * (1 - fu) + f[j0, i1] * fu
    bot = f[j1, i0] * (1 - fu) + f[j1, i1] * fu
    return top * (1 - fv) + bot * fv


def dehaze(rgb: np.ndarray, D: np.ndarray) -> np.ndarray:
    """Remove the source haze D (linear, broadcastable to rgb) from sRGB uint8 pixels; no-data stays black."""
    L = srgb_to_lin(rgb)
    out = DARK_FLOOR + (L - D) * (1 - DARK_FLOOR) / (1 - D)
    o = lin_to_srgb(out)
    o[rgb.max(axis=-1) == 0] = 0
    return o


# ---------------------------------------------------------------- material masks (imagery-only, generic)
# Soft per-pixel weights for the close-range ground materials, from 4-band NAIP alone (no vectors, no lidar):
#   R asphalt (dark impervious)  G concrete (bright impervious)  B grass (low vegetation, incl. dry grass)
#   A forest floor (under canopy).  Whatever is left (bare soil, sand, water) falls back to the photo.
# Canopy vs grass: in NAIP, crowns are greener in NIR (NDVI ~0.5 vs ~0.3), darker (mean DN ~64 vs ~84)
# and rougher at metre scale (shadowed gaps); the texture cue is used only where pixels resolve it.
MASK_MAX_SPACING = 2.5


def _ss(x, a, b):
    t = np.clip((x - a) / (b - a), 0.0, 1.0)
    return t * t * (3 - 2 * t)


# Region format v2 (WORKPLAN 3.0): colour tiles are AVIF (q60 4:4:4 matched WebP q82 on SSIMULACRA2, 82.5 vs
# 81.9, at 69 % of the bytes on raw source crops; 80 % on real, dehazed land tiles of pax_north; speed 8 on one
# thread per bake worker: 30 ms a tile, +1.6 % bytes). Pre-v2 worlds (knhk) keep .webp; readers take the extension from the manifest.
COLOUR_EXT = ".avif"


# The tiles are working files: tools/pack.py codes them once more for the region that ships (q55 units). At q60 here
# that second pass cost 6 SSIMULACRA2 points against coding the photo directly; at q82 under 2.
WORK_Q = 82


def save_colour(stem: Path, rgba: np.ndarray) -> Path:
    """Write one colour tile (RGB + water alpha, RGB kept under alpha 0) at `stem` + COLOUR_EXT."""
    p = stem.with_suffix(COLOUR_EXT)
    p.parent.mkdir(parents=True, exist_ok=True)
    w = rgba[..., 3].astype(np.float32) / 255
    if w.max() >= 0.5:
        # the runtime shades water itself and uses the photo only as a tint: under clear water, keep a smooth
        # version of the photo (waves and glint cost bits for nothing; -22 % on tiles with water, measured on
        # pax_north), the shore band keeps the photo
        from scipy import ndimage
        rgba = rgba.copy()
        den = np.maximum(ndimage.gaussian_filter(w, 12), 1e-3)
        ww = np.clip((w - 0.5) * 4, 0, 1)[..., None]
        sm = np.stack([ndimage.gaussian_filter(rgba[..., c] * w, 12) / den for c in range(3)], -1)
        rgba[..., :3] = np.clip(rgba[..., :3] * (1 - ww) + sm * ww + 0.5, 0, 255).astype(np.uint8)
    Image.fromarray(np.ascontiguousarray(rgba), "RGBA").save(p, "AVIF", quality=WORK_Q, subsampling="4:4:4", speed=9, max_threads=1)
    return p


def classify(rgbn: np.ndarray, spacing: float) -> np.ndarray:
    from scipy import ndimage
    r, g, b, n = (rgbn[..., k].astype(np.float32) for k in range(4))
    ndvi = (n - r) / np.maximum(n + r, 1.0)
    bright = (r + g + b) / 3
    chroma = np.maximum(np.maximum(r, g), b) - np.minimum(np.minimum(r, g), b)
    water = water_mask(rgbn)
    dry = _ss(ndvi, 0.14, 0.2) * _ss(chroma, 18, 28) * _ss(r - b, 10, 18)        # late-summer straw-coloured grass
    veg = np.maximum(_ss(ndvi, 0.18, 0.26), dry)
    k = max(1, int(round(2.0 / spacing)))
    m = ndimage.uniform_filter(bright, k) if k > 1 else bright
    dark = _ss(82 - m, 0, 22)
    green = _ss(ndvi, 0.38, 0.52)
    if spacing <= 0.7:
        k4 = max(3, int(round(4.0 / spacing)))
        m4 = ndimage.uniform_filter(bright, k4)
        sd = np.sqrt(np.maximum(ndimage.uniform_filter(bright * bright, k4) - m4 * m4, 0))
        canopy_score = 0.3 * green + 0.2 * dark + 0.5 * _ss(sd, 6.0, 10.0)
        canopy_score = ndimage.gaussian_filter(canopy_score, 1.5 / spacing)
        canopy = _ss(canopy_score, 0.5, 0.62) * (1 - dry)
    else:
        canopy = _ss(0.6 * green + 0.4 * dark, 0.42, 0.6) * (1 - dry)
    land = 1 - water
    forest = veg * canopy * land
    grass = veg * (1 - canopy) * land
    imperv = (1 - veg) * land * (1 - _ss(chroma, 18, 30) * _ss(r - b, 8, 20))  # warm bare soil/sand is "other"
    concrete = imperv * _ss(bright, 105, 135)
    asphalt = imperv - concrete
    out = np.stack([asphalt, concrete, grass, forest], -1)
    return np.clip(np.round(out * 255), 0, 255).astype(np.uint8)


def classify_halo(spacing: float) -> int:
    """Rows of context classify() reads around a pixel: its box filters and the gaussian (truncate 4) chained."""
    k = max(1, int(round(2.0 / spacing)))
    k4 = max(3, int(round(4.0 / spacing))) if spacing <= 0.7 else 0
    g = int(4.0 * 1.5 / spacing + 0.5) if spacing <= 0.7 else 0
    return k + k4 + g + 4


def by_strips(fn, arrays: list, halo: int = 0, rows: int = 384, out_dtype=None):
    """fn(*row_slices) over horizontal strips of the arrays (same height), each read with `halo` rows of context
    above and below and cropped back: the same result as fn on the whole arrays for any fn whose output row
    depends only on input rows within `halo` (pointwise maths, or filters narrower than the halo; the strips at
    the top and bottom see the real array edge, so edge modes match), with a fraction of the temporaries
    (WORKPLAN 11.0: classify at 0.3 m held ~620 MB per bake worker)."""
    n = arrays[0].shape[0]
    out = None
    for r0 in range(0, n, rows):
        r1 = min(n, r0 + rows)
        a0, a1 = max(0, r0 - halo), min(n, r1 + halo)
        res = fn(*[x[a0:a1] for x in arrays])[r0 - a0:r0 - a0 + (r1 - r0)]
        if out is None:
            out = np.empty((n,) + res.shape[1:], out_dtype or res.dtype)
        out[r0:r1] = res
    return out


def save_mask(out: Path, L: int, i: int, j: int, rgbn: np.ndarray, spacing: float, index: dict):
    p = out / "m" / str(L) / f"{i}_{j}.webp"
    p.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(classify(rgbn, spacing), "RGBA").save(p, "WEBP", quality=85, method=4, exact=True)
    index.setdefault("mask", {}).setdefault(str(L), {})[f"{i}_{j}"] = 1


def colour_insets(w: dict, out: Path, index: dict, hz: dict):
    """Bake full-resolution RGBN rasters into colour tiles at their level (tiles fully inside the raster only)."""
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.windows import from_bounds
    cx, cy = w["centre"]
    for name, path, L in w.get("colour_insets", []):
        src = rasterio.open(ROOT_DIR / path)
        S = ROOT / 2 ** L
        r = S / CELLS
        b = src.bounds
        lo_i = int(np.ceil((b.left - cx + ROOT / 2) / S + r / S)); hi_i = int(np.floor((b.right - cx + ROOT / 2) / S - r / S))
        lo_j = int(np.ceil((b.bottom - cy + ROOT / 2) / S + r / S)); hi_j = int(np.floor((b.top - cy + ROOT / 2) / S - r / S))
        lv = index["colour"].setdefault(str(L), {})
        count = 0
        for j in range(lo_j, hi_j):
            for i in range(lo_i, hi_i):
                x0 = -ROOT / 2 + i * S
                y1 = -ROOT / 2 + (j + 1) * S
                # tile plus one-pixel apron, pixel-centred
                win = from_bounds(cx + x0 - r, cy + y1 - S - r, cx + x0 + S + r, cy + y1 + r, src.transform)
                a = src.read([1, 2, 3, 4], window=win, out_shape=(4, CELLS + 2, CELLS + 2), resampling=Resampling.average)
                rgbn = np.moveaxis(a, 0, -1)
                xs = x0 + (np.arange(CELLS + 2) - 0.5) * r
                ys = y1 - (np.arange(CELLS + 2) - 0.5) * r
                rgba = np.empty((CELLS + 2, CELLS + 2, 4), np.uint8)
                rgba[..., :3] = dehaze(rgbn[..., :3], haze_at(hz, xs[None, :], ys[:, None]))
                rgba[..., 3] = (water_mask(rgbn) * 255).astype(np.uint8)
                save_colour(out / "c" / str(L) / f"{i}_{j}", rgba)
                save_mask(out, L, i, j, rgbn, r, index)
                lv[f"{i}_{j}"] = 1
                count += 1
        print(f"colour inset {name}: level {L} ({r} m) {count} tiles", flush=True)


TILE_THREADS = 8


def tiles(w: dict, only: str | None = None, slug: str | None = None, keep: dict | None = None):
    """Bake the cached rings into regions/<slug>/ (default: the world name); see the module docstring.
    keep: {level: {"i_j", ...}} tiles another stage owns (the region's imagery at levels 5-9): not written, and
    the existing colour and mask index is kept and added to instead of replaced (WORKPLAN 11.0: the surroundings'
    colour is baked after the imagery, once the slow 40 m ring has arrived)."""
    slug = slug or w["name"]
    import region
    out = region.region_dir(slug)
    cx, cy = w["centre"]
    index: dict = {"height": {}, "colour": {}}
    hz = haze_field(w)
    hs, ho = w.get("height_scale", 1 / 32), w.get("height_offset", 32768)
    if only:   # re-bake one kind: keep the other kind's index entries
        index = region.index(region.load_or_new(slug))
        if not keep:
            index[only] = {}
            if only == "colour":
                index["mask"] = {}
    for kind, rings in (("height", w["height"]), ("colour", w["colour"])):
        if only and kind != only:
            continue
        index.setdefault(kind, {})
        # coarse rings first; finer rings overwrite tiles they fully contain
        for ring, half, _ in sorted(rings, key=lambda t: -t[1]):
            if not (cache_dir(w) / f"{kind}_{ring}.json").exists():
                print(f"{kind} {ring}: not fetched, skipped")
                continue
            for r, a, meta in ring_mips(w, kind, ring):
                L = int(round(np.log2(ROOT / (r * CELLS))))
                if abs(ROOT / 2 ** L / CELLS - r) > 1e-6 * r:
                    continue
                S = ROOT / 2 ** L
                # ring extent in tile indices (only tiles fully inside the ring, apron included)
                lo = int(np.ceil((-half + ROOT / 2) / S - 1e-9))
                hi = int(np.floor((half + ROOT / 2) / S + 1e-9))    # exclusive upper tile index
                lv = index[kind].setdefault(str(L), {})

                def one(ij, a=a, r=r, S=S, L=L, kind=kind, half=half):
                    i, j = ij
                    x0 = -ROOT / 2 + i * S               # tile west edge, world metres
                    y1 = -ROOT / 2 + (j + 1) * S         # tile north edge
                    c = int(round((x0 - (-half)) / r))   # ring column of the tile's west corner / pixel
                    rr = int(round((half - y1) / r))     # ring row of the tile's north corner / pixel
                    if kind == "height":
                        win = window(a, rr - 1, c - 1, CELLS + 3)
                        # height = (q - offset) * scale (manifest height_scale / height_offset; the runtime
                        # decodes with the manifest's values): 1/32 m and 32768 unless the region chose others
                        q = np.clip(np.round(win / hs + ho), 0, 65535).astype("<u2")
                        path = out / "h" / str(L) / f"{i}_{j}.h16z"
                        path.parent.mkdir(parents=True, exist_ok=True)
                        # row deltas (mod 2^16) compress ~25% better than raw heights
                        dq = np.diff(q.astype(np.int32), axis=1, prepend=0).astype(np.int64) % 65536
                        path.write_bytes(gzip.compress(dq.astype("<u2").tobytes(), 9, mtime=0))
                        return f"{i}_{j}", [float(win.min()), float(win.max())], None
                    win = window(a, rr - 1, c - 1, CELLS + 2)
                    rgba = win.copy()
                    # pixel centres of the window (apron of one pixel), world metres
                    xs = x0 + (np.arange(CELLS + 2) - 0.5) * r
                    ys = y1 - (np.arange(CELLS + 2) - 0.5) * r
                    D = haze_at(hz, xs[None, :], ys[:, None])
                    rgba[..., :3] = dehaze(win[..., :3], D)
                    rgba[..., 3] = (water_mask(win) * 255).astype(np.uint8)
                    save_colour(out / "c" / str(L) / f"{i}_{j}", rgba)   # alpha is the water mask
                    m = None
                    if r <= MASK_MAX_SPACING:
                        m = {}
                        save_mask(out, L, i, j, win, r, m)
                    return f"{i}_{j}", 1, m

                # tiles side by side (WORKPLAN 11.0): gzip, AVIF and WebP encoders and most NumPy work release the GIL
                skip = (keep or {}).get(str(L), set())
                jobs = [(i, j) for j in range(lo, hi) for i in range(lo, hi) if f"{i}_{j}" not in skip]
                with ThreadPoolExecutor(TILE_THREADS) as ex:
                    for key, val, m in ex.map(one, jobs):
                        lv[key] = val
                        if m:
                            for L2, tt in m.get("mask", {}).items():
                                index.setdefault("mask", {}).setdefault(L2, {}).update(tt)
                count = len(jobs)
                print(f"{kind} {ring}: level {L} ({r} m) {count} tiles", flush=True)
    if only in (None, "colour") and not keep:
        colour_insets(w, out, index, hz)
    # grid and tile indexes go into the region manifest (tools/region.py); seal it after the other build steps
    region.set_fields(slug, name=w["name"], title=w["title"], epsg=w["epsg"], centre_utm=list(w["centre"]),
                      lonlat=list(w["lonlat"]), root=ROOT, cells=CELLS, height_coding="rowdelta-u16-gzip",
                      colour_calibration="dark-object-subtraction", height_scale=hs, height_offset=ho)
    levels = lambda k: sorted(int(x) for x in index.get(k, {}))
    if index.get("height"):
        region.update_layer(slug, "height", levels=levels("height"), tiles=index["height"])
    if index.get("colour"):
        region.update_layer(slug, "colour", levels=levels("colour"), tiles=index["colour"])
    if index.get("mask"):
        region.update_layer(slug, "mask", levels=levels("mask"), channels=["asphalt", "concrete", "grass", "forest_floor"], tiles=index["mask"])
    region.add_source(slug, {"name": "USGS 3DEP elevation", "url": ELEV.rsplit("/", 1)[0], "licence": "public domain (USGS)",
                                  "fetched": time.strftime("%Y-%m-%d", time.localtime((cache_dir(w) / "height_hero.json").stat().st_mtime)) if (cache_dir(w) / "height_hero.json").exists() else None,
                                  "used_for": "height tiles h/"})
    region.add_source(slug, {"name": "USDA NAIP (USGS TNM ImageServer)", "url": NAIP.rsplit("/", 1)[0], "licence": "public domain (USDA FSA)",
                                  "used_for": "colour and material tiles c/, m/"})
    print(f"-> {out} (run tools/region.py seal {slug} when the other layers are built)")


if __name__ == "__main__":
    # tools/webtiles.py <world> fetch [kind] | tiles [kind] [--as=<slug>]  (--as: bake into another region folder)
    args = [a for a in sys.argv[1:] if not a.startswith("--as=")]
    as_slug = next((a[5:] for a in sys.argv[1:] if a.startswith("--as=")), None)
    w = world(args[0])
    step = args[1]
    if step == "fetch":
        fetch(w, args[2] if len(args) > 2 else None)
    elif step == "tiles":
        tiles(w, args[2] if len(args) > 2 else None, as_slug)
    else:
        raise SystemExit("step: fetch | tiles")
