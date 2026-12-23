"""Seasons (WORKPLAN 18): how the ground's colour changes through the year, measured from satellite photos of the place.

    regions/<r>/season.webp   KEYS stacked north up, 1024 x 1024 cells of 40 m each: the ground's colour at that time of year over
                              its colour when the aerial photos were flown, per band: 0.5 + log2(ratio) / 4
    manifest "season"         the days the keys stand for, and the mean ratios of forest and of open land (past the map's edge)

The storage goal allows one photo set, so a season is a colour change laid over it: which fields are green in January,
which are bare, which woods are pine. Landsat 8/9 surface reflectance (USGS, public domain) has every month of ten years;
the median of the clearest snow-free views in a window round each key. The low winter sun shades slopes the summer photo
shows lit: each view is evened out with the ground's height first. Water keeps its own colour.

The year is counted from two local days, by latitude and height (Hopkins' rule): green-up, when broadleaf trees are half out,
and peak, their best autumn colour (src/season.ts has the same two lines)."""
from __future__ import annotations

import io
import json
import math
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image

from . import net, surround, truecolour as tc
from .spec import Region

HALF, N, PX = 20480.0, 1024, 40.0
KEYS = ["winter", "bud", "fresh", "turn", "peak"]
YEARS = "2016-01-01/2026-12-31"
PER = 9                                      # views a key


def days(lat: float, elev: float) -> tuple[float, float]:
    """Day of the year of green-up and of peak colour."""
    k = max(0.0, elev) / 100
    return 110 + 3.0 * (lat - 38.3) + 1.0 * k, 307 - 2.2 * (lat - 38.3) - 1.1 * k


def windows(up: float, peak: float) -> dict:
    """key -> (first day, last day, the day it stands for)"""
    return {"winter": (peak + 38, up - 25 + 365, None), "bud": (up - 12, up + 8, up - 2), "fresh": (up + 14, up + 38, up + 26),
            "turn": (peak - 28, peak - 8, peak - 18), "peak": (peak - 4, peak + 14, peak + 4)}


def catalogue(r: Region) -> list[dict]:
    import shapely
    from pyproj import Transformer
    from shapely.geometry import shape
    t = Transformer.from_crs(r.epsg, 4326, always_xy=True)
    cx, cy = r.centre
    c = [t.transform(cx + a * HALF, cy + b * HALF) for a in (-1, 1) for b in (-1, 1)]
    bbox = [min(p[0] for p in c), min(p[1] for p in c), max(p[0] for p in c), max(p[1] for p in c)]
    out, body = [], {"collections": ["landsat-c2-l2"], "bbox": bbox, "datetime": YEARS, "limit": 250,
                     "query": {"eo:cloud_cover": {"lt": 40}, "platform": {"in": ["landsat-8", "landsat-9"]}, "landsat:collection_category": {"eq": "T1"}}}
    for _ in range(12):
        def f():
            q = net.session().post(tc.STAC, json=body, timeout=120)
            q.raise_for_status()
            return q.json()
        j = net.retry(f, 5, "landsat catalogue")
        out += j["features"]
        nx = [q for q in j.get("links", []) if q.get("rel") == "next"]
        if not nx:
            break
        body = nx[0]["body"]
    b = shapely.box(*bbox)
    return [dict(q, share=shape(q["geometry"]).intersection(b).area / b.area) for q in out]


def view(r: Region, q: dict, lit) -> np.ndarray | None:
    """One pass over the square: reflectance (row, col, RGB), NaN under cloud, shadow, snow; and where it is water."""
    from rasterio.io import MemoryFile
    cx, cy = r.centre
    u = f"{tc.CROP}/{cx - HALF:.1f},{cy - HALF:.1f},{cx + HALF:.1f},{cy + HALF:.1f}/{N}x{N}.tif"
    p = [("collection", "landsat-c2-l2"), ("item", q["id"]), *[("assets", a) for a in ("red", "green", "blue", "qa_pixel")],
         ("coord_crs", f"EPSG:{r.epsg}"), ("dst_crs", f"EPSG:{r.epsg}"), ("resampling", "nearest")]
    c = net.SOURCES / "landsat_seasons" / r.slug / f"{q['id']}.tif"
    if not c.exists():
        def f():
            a = net.session().get(u, params=p, timeout=120)
            a.raise_for_status()
            return a.content
        try:
            data = net.retry(f, 3, f"landsat {q['id'][-28:]}")
        except Exception as e:  # noqa: BLE001 - one view fewer
            print(f"  {q['id']}: {str(e)[:120]}")
            return None
        c.parent.mkdir(parents=True, exist_ok=True)
        c.write_bytes(data)
    with MemoryFile(c.read_bytes()) as mf, mf.open() as src:
        a = src.read([1, 2, 3, 4])
    qa, ref = a[3], np.moveaxis(a[:3].astype(np.float32) * 2.75e-5 - 0.2, 0, -1)
    bad = ((qa & 0b111111) != 0) | (ref.min(-1) < -0.03) | (ref.max(-1) > 0.9)
    s = q["properties"]
    ref = np.maximum(ref, 0.002) * lit(math.radians(s["view:sun_azimuth"]), math.radians(s["view:sun_elevation"]))[..., None]
    ref[bad] = np.nan
    return np.concatenate([ref, np.where(bad, np.nan, ((qa >> 7) & 1).astype(np.float32))[..., None]], -1)


def lighting(r: Region):
    """f(sun azimuth, height) -> factor that takes a slope's brightness to level ground's (C correction, c = the sky's share)."""
    d = surround.cache_dir(r.slug)
    m = json.loads((d / "height_s10.json").read_text())
    k = int(round(PX / m["spacing"]))
    raw = np.memmap(d / "height_s10.raw", dtype=np.float32, mode="r", shape=(m["n"], m["n"]))
    o = int(round((m["half"] - HALF) / m["spacing"]))
    z = np.asarray(raw[o:o + N * k + 1, o:o + N * k + 1])
    gy, gx = np.gradient(z, m["spacing"])
    bl = lambda q: q[:N * k, :N * k].reshape(N, k, N, k).mean((1, 3))
    sx, sy = bl(gx), -bl(gy)                                 # rows run south
    nz = 1 / np.sqrt(1 + sx * sx + sy * sy)

    def f(az: float, el: float) -> np.ndarray:
        ci = nz * (math.sin(el) - math.cos(el) * (sx * math.sin(az) + sy * math.cos(az)))
        c = 0.25
        return np.clip((math.sin(el) + c) / (np.maximum(ci, 0) + c), 0.5, 2.2)
    return f, 1 - nz


def st_season(r: Region) -> dict:
    import region as reg
    from scipy import ndimage as ndi
    from . import build
    d = reg.region_dir(r.slug)
    lit, steep = lighting(r)
    elev = float(np.median(np.memmap(surround.cache_dir(r.slug) / "height_s10.raw", dtype=np.float32, mode="r")[::997]))
    up, peak = days(r.lat, elev)
    win = windows(up, peak)
    months, _ = tc.season(build.imagery_selection(r))        # when the photos were flown
    cat = catalogue(r)
    from datetime import date
    doy = lambda q: date.fromisoformat(q["properties"]["datetime"][:10]).timetuple().tm_yday
    pick = {}
    for k in ["base", *KEYS]:
        if k == "base":
            v = [q for q in cat if int(q["properties"]["datetime"][5:7]) in months]
        else:
            a, b, _ = win[k]
            v = [q for q in cat if a <= doy(q) <= b or a <= doy(q) + 365 <= b]
        pick[k] = sorted(v, key=lambda q: q["properties"]["eo:cloud_cover"] + 60 * (1 - q["share"]))[:PER]
    todo = {q["id"]: q for v in pick.values() for q in v}
    with ThreadPoolExecutor(12) as ex:
        got = dict(zip(todo, ex.map(lambda q: view(r, q, lit), todo.values())))
    comp, water = {}, None
    for k, v in pick.items():
        A = [got[q["id"]] for q in v if got[q["id"]] is not None]
        if len(A) < 2:
            raise RuntimeError(f"season {k}: only {len(A)} clear views")
        A = np.stack(A)
        with np.errstate(all="ignore"):
            import warnings
            warnings.simplefilter("ignore", RuntimeWarning)
            comp[k] = np.nanmedian(A[..., :3], 0)
            if k == "base":
                water = np.nan_to_num(np.nanmean(A[..., 3], 0)) > 0.4
    base = comp["base"]
    lum = np.array([0.2126, 0.7152, 0.0722], np.float32)
    land = ~ndi.binary_dilation(water) & np.isfinite(base[..., 0])
    lb = base @ lum
    forest = land & (lb < 0.055) & (base[..., 1] > 1.12 * base[..., 0])
    openl = land & (lb > 0.06) & (lb < 0.2)
    sheet, stats = [], {}
    for k in KEYS:
        ok = land & np.isfinite(comp[k][..., 0])
        q = np.log2(np.where(ok[..., None], comp[k] / np.maximum(base, 0.004), 1))
        q = np.clip(q, -2, 2)
        l = q @ lum
        flat = ok & (steep < 0.012)
        mean = {}
        for c, m in (("forest", forest), ("open", openl)):
            w = m & (flat if (m & flat).sum() > 2000 else ok)
            mean[c] = np.median(q[w], 0) if w.sum() > 300 else np.zeros(3, np.float32)
            stats.setdefault(k, {})[c] = [round(float(x), 3) for x in 2 ** mean[c]]
        # on steep ground what is left of the slope's own shade (blue) and of old snow in the woods is not a season: there
        # mostly the mean change of forest or open land; in autumn the gold of the aspens stays
        s = np.clip((steep - 0.008) / 0.03, 0, 1) * {"winter": 0.9, "bud": 0.8, "peak": 0.6}.get(k, 0.35)
        if k in ("winter", "bud"):
            s = np.maximum(s, np.clip((l - 0.9) / 0.5, 0, 1) * (steep > 0.004))
        q = q + (np.where(forest[..., None], mean["forest"], mean["open"]) - q) * s[..., None]
        # holes and water take the nearest land's, so the bank is not a step
        q = q[tuple(ndi.distance_transform_edt(~ok, return_distances=False, return_indices=True))]
        q = np.clip(np.where(ndi.binary_erosion(water, iterations=3)[..., None], 0, q), -1.98, 1.98)
        sheet.append((np.clip(q / 4 + 0.5, 0, 1) * 255 + 0.5).astype(np.uint8))
    Image.fromarray(np.concatenate(sheet, 0), "RGB").save(d / "season.webp", quality=88, method=6)
    m = reg.load(r.slug)
    m["files_extra"] = sorted(set(m.get("files_extra", [])) | {"season.webp"})
    reg.save(r.slug, m)
    reg.set_fields(r.slug, season={"file": "season.webp", "half_m": HALF, "px_m": PX, "keys": KEYS, "elev_m": round(elev),
                                   "up": round(up, 1), "peak": round(peak, 1), "ratio": stats})
    reg.add_source(r.slug, {"name": "USGS Landsat 8/9 Collection 2 Level 2 (seasonal composites)", "url": tc.STAC, "licence": "public domain (USGS)",
                            "used_for": "season.webp: how the ground's colour changes through the year"})
    return {"views": {k: len(v) for k, v in pick.items()}, "bytes": (d / "season.webp").stat().st_size, "up": round(up), "peak": round(peak), **stats}
