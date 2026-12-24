"""Water type, flow and size from the USGS National Hydrography Dataset (public domain), WORKPLAN 6.6.

The runtime finds water itself (NAIP NDWI in the colour tiles' alpha, at 0.3 m); what it lacks is what kind of water
each pixel belongs to. This stage writes one small raster over the region square:

    regions/<r>/water_info.png   RGBA8, north up, 2048 px over the baked square (pax ~10 m, pax_dev 2.5 m)
      R  type: 0 none, 1 stream/creek, 2 river, 3 pond, 4 lake/reservoir, 5 bay/estuary/sea, 6 marsh,
               7 veto (the photo calls it water, the NHD has nothing near: dark pavement, shade, roofs)
      G,B flow direction (x east, y north) * 127 + 128, on streams and rivers (from the flowlines, nearest one)
      A  distance to the shore, sqrt-coded: d = (A / 255)^2 * 1024 m (inside water; 0 on land)
    regions/<r>/hydro/<i>_<j>.json   level-9 tiles: NHD flowlines narrower than the photo resolves (streams, ditches,
      canals the NDWI misses, mostly under canopy), [[kind, width_m, x0, y0, x1, y1, ...], ...] (kind 1 stream,
      2 canal/ditch), drawn by the runtime as water ribbons near the camera.
    regions/<r>/water_nhd.png    8 bit, up to 4096 px over the square (pax_dev 1.25 m, pax 5 m): open water the runtime adds
      to the photo's, off the canopy. "nhd_coding" distance: metres to the water's edge, see shoreline(); coverage
      (regions built before 19.8 or without 1 m heights): the NHD outlines (river, pond, lake, bay)
    manifest "water_info": {"file", "half_m", "px_m", "types", "counts"}

Sources: the NHD high-resolution GeoPackages staged per HU8 watershed (prd-tnm, found through the WBD service),
tables NHDFlowline, NHDArea and NHDWaterbody read through their R-trees for the region's lon/lat box (the NHD map
service's area layers time out). Pond vs lake by area (4 ha). The NDWI water at the raster's resolution is
merged in (open water the NHD maps as land, e.g. new ponds) and assigned the type of the nearest NHD water within
60 m, else pond (small) or lake.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from PIL import Image

from . import net
from .spec import ROOT, ROOT_DIR, Region
from .spec import fspaths as _fsp  # noqa: E402

SERVICE = "https://prd-tnm.s3.amazonaws.com/StagedProducts/Hydrography/NHD/HU8/GPKG/"
N = 2048
T_STREAM, T_RIVER, T_POND, T_LAKE, T_BAY, T_MARSH, T_VETO = 1, 2, 3, 4, 5, 6, 7
TYPES = {"1": "stream", "2": "river", "3": "pond", "4": "lake", "5": "bay", "6": "marsh", "7": "veto"}
POND_M2 = 40000.0
# NHD FType -> water type (waterbody layer 12 and area layer 9)
WB = {390: None, 436: T_LAKE, 466: T_MARSH, 493: T_BAY, 361: None, 378: None}       # 390 LakePond: by area
AREA = {460: T_RIVER, 445: T_BAY, 336: T_RIVER, 431: T_RIVER, 403: None, 484: None, 537: None, 398: None, 485: None}
L9 = 9


WBD = "https://hydro.nationalmap.gov/arcgis/rest/services/wbd/MapServer/4/query"
GPKG = "https://prd-tnm.s3.amazonaws.com/StagedProducts/Hydrography/NHD/HU8/GPKG/NHD_H_{}_HU8_GPKG.zip"
TABLES = {6: "NHDFlowline", 9: "NHDArea", 12: "NHDWaterbody"}


def _hu8s(bbox: tuple) -> list[str]:
    d = net.get_json(WBD, {"where": "1=1", "geometry": ",".join(f"{v:.6f}" for v in bbox), "geometryType": "esriGeometryEnvelope",
                           "inSR": 4269, "spatialRel": "esriSpatialRelIntersects", "outFields": "huc8", "returnGeometry": "false",
                           "f": "json"}, timeout=120)
    if "error" in d:
        raise RuntimeError(f"WBD: {d['error']}")
    return sorted({f["attributes"]["huc8"] for f in d["features"]})


def _gpkg_geom(blob: bytes):
    """GeoPackage binary -> shapely (header: 'GP', version, flags, srs id, envelope; then ISO WKB)."""
    import shapely
    flags = blob[3]
    env = (0, 32, 48, 48, 64)[(flags >> 1) & 7]
    return shapely.force_2d(shapely.from_wkb(bytes(blob[8 + env:])))


def _query(layer: int, bbox: tuple, cache: Path) -> list:
    """NHD features of one layer (6 flowline, 9 area, 12 waterbody) touching the lon/lat box, from the staged HU8
    GeoPackages (the NHD map service's area layers time out). Returns [(props, shapely geometry in EPSG:4269)]."""
    import sqlite3
    import zipfile
    out = []
    for h in _hu8s(bbox):
        z = net.SOURCES / "nhd" / f"NHD_H_{h}_HU8_GPKG.zip"
        net.download(GPKG.format(h), z, workers=4, label=z.name)
        g = z.with_suffix(".gpkg")
        if not g.exists():
            with zipfile.ZipFile(z) as zf:
                name = [n for n in zf.namelist() if n.endswith(".gpkg")][0]
                tmp = g.with_suffix(".part")
                tmp.write_bytes(zf.read(name))
                tmp.replace(g)
        con = sqlite3.connect(f"file:{g}?mode=ro", uri=True)
        t = TABLES[layer]
        info = list(con.execute(f"PRAGMA table_info({t})"))
        cols = {r[1].lower(): r[1] for r in info}
        pk = next(r[1] for r in info if r[5] == 1)
        gcol = con.execute("SELECT column_name FROM gpkg_geometry_columns WHERE lower(table_name)=lower(?)", (t,)).fetchone()[0]
        want = [c for c in ("ftype", "fcode", "flowdir", "areasqkm") if c in cols]
        rt = f"rtree_{t}_{gcol}"
        q = (f"SELECT {', '.join(cols[c] for c in want)}, {gcol} FROM {t} WHERE {pk} IN (SELECT id FROM {rt} "
             f"WHERE maxx >= ? AND minx <= ? AND maxy >= ? AND miny <= ?)")
        for row in con.execute(q, (bbox[0], bbox[2], bbox[1], bbox[3])):
            if row[-1] is None:
                continue
            out.append((dict(zip(want, row[:-1])), _gpkg_geom(row[-1])))
        con.close()
    return out


def _ndwi(slug: str, half: float, px: float) -> np.ndarray:
    """The photo's water (colour alpha, 0..1) resampled to the raster: from the colour level nearest px."""
    import region as reg
    m = reg.load(slug)
    wdir = reg.region_dir(slug)
    idx = m["layers"]["colour"]["tiles"]
    root = m["root"]
    have = sorted(int(k) for k in idx)
    L = min(max(int(round(math.log2(root / 256 / px))), have[0]), have[-1])
    S = root / 2 ** L
    tp = S / 256
    i0, i1 = math.floor((root / 2 - half) / S), math.ceil((root / 2 + half) / S) - 1
    n = (i1 - i0 + 1) * 256
    mos = np.zeros((n, n), np.float32)
    for j in range(i0, i1 + 1):
        for i in range(i0, i1 + 1):
            k = f"{i}_{j}"
            if k not in idx[str(L)]:
                continue
            a = np.asarray(Image.open(reg.colour_tile(wdir, L, k)).convert("RGBA"))[1:-1, 1:-1, 3]
            r0, c0 = (i1 - j) * 256, (i - i0) * 256
            mos[r0:r0 + 256, c0:c0 + 256] = a / 255.0
    # mosaic covers [-root/2 + i0 S, ...]; crop and resample to the raster
    ox = -root / 2 + i0 * S
    oy = -root / 2 + (i1 + 1) * S
    c0, r0 = (-half - ox) / tp, (oy - half) / tp
    im = Image.fromarray(mos).resize((N, N), Image.Resampling.BILINEAR, box=(c0, r0, c0 + 2 * half / tp, r0 + 2 * half / tp))
    return np.asarray(im, np.float32)


def _built(slug: str, half: float, px: float) -> np.ndarray:
    """Building footprints and mapped roads on the raster: dry land, whatever the photo looks like."""
    import region as reg
    from PIL import ImageDraw
    im = Image.new("1", (N, N))
    d = ImageDraw.Draw(im)
    wdir = reg.region_dir(slug)
    S9 = ROOT / 2 ** L9
    n = math.ceil(half / S9)
    for i in range(2 ** L9 // 2 - n, 2 ** L9 // 2 + n):
        for j in range(2 ** L9 // 2 - n, 2 ** L9 // 2 + n):
            p = wdir / "b" / f"{i}_{j}.json"
            if p.exists():
                for b in json.loads(p.read_text())["b"]:
                    if isinstance(b, dict):
                        q = np.array(b["o"], float).reshape(-1, 2)
                        d.polygon([((x + half) / px, (half - y) / px) for x, y in q], fill=1, outline=1)
            p = wdir / "r" / f"{i}_{j}.json"
            if p.exists():
                for q in json.loads(p.read_text())["r"]:
                    c = np.array(q[2:], float).reshape(-1, 2)
                    d.line([((x + half) / px, (half - y) / px) for x, y in c], fill=1, width=max(1, round((float(q[1]) + 4) / px)))
    return np.asarray(im)


def bake(r: Region) -> dict:
    import shapely
    from pyproj import Transformer
    from rasterio import features as rfeat
    from rasterio.transform import from_origin
    from scipy import ndimage as ndi
    import region as reg
    half = r.half
    px = 2 * half / N
    bbox = r.box_lonlat(200.0)
    cache = net.SOURCES / "nhd" / r.slug
    tr = Transformer.from_crs(4269, r.epsg, always_xy=True)
    cx, cy = r.centre

    def to_world(g):
        return shapely.transform(g, lambda c: np.stack(tr.transform(c[:, 0], c[:, 1]), axis=1) - np.array([cx, cy]))

    def geoms(layer):
        out = []
        for props, g in _query(layer, bbox, cache):
            g = to_world(g)
            if not g.is_valid:
                g = g.buffer(0)
            out.append((props, g))
        return out

    wbs, areas, flows = geoms(12), geoms(9), geoms(6)
    transform = from_origin(-half, half, px, px)
    typ = np.zeros((N, N), np.uint8)
    shapes = []
    for props, g in areas:
        t = AREA.get(int(props.get("ftype") or 0))
        if t:
            shapes.append((g, t))
    for props, g in wbs:
        ft = int(props.get("ftype") or 0)
        if ft not in WB:
            continue
        t = WB[ft]
        if t is None and ft == 390:
            t = T_POND if g.area < POND_M2 else T_LAKE
        if t:
            shapes.append((g, t))
    # paint larger features first so ponds inside a bay or marsh keep their own type
    shapes.sort(key=lambda s: -s[0].area)
    for g, t in shapes:
        rfeat.rasterize([(g, t)], out=typ, transform=transform, all_touched=False)
    nhd_poly = typ > 0
    # open water outlines at a finer grid (the photo's NDWI misses dark, weedy ponds): antialiased coverage, 8 bit
    NF = int(min(4096, 2 ** math.ceil(math.log2(2 * half / 1.25))))
    pxf = 2 * half / NF
    fine = np.zeros((NF * 2, NF * 2), np.uint8)
    open_shapes = [g for g, t in shapes if t in (T_RIVER, T_POND, T_LAKE, T_BAY)]
    if open_shapes:
        rfeat.rasterize([(g, 1) for g in open_shapes], out=fine, transform=from_origin(-half, half, pxf / 2, pxf / 2))
    fine = (fine.reshape(NF, 2, NF, 2).mean((1, 3)) * 255).astype(np.uint8)
    shore = shoreline(r.slug, open_shapes, fine, half)     # (None: no levelled heights, the survey as it is)

    # flowlines: direction raster (nearest flowline wins) and narrow streams for the ribbon tiles
    dirx = np.zeros((N, N), np.float32)
    diry = np.zeros((N, N), np.float32)
    has = np.zeros((N, N), bool)
    hydro: dict[str, list] = {}
    S9 = ROOT / 2 ** L9
    clip = shapely.box(-half, -half, half, half)
    nstream = 0
    for props, g in flows:
        ft = int(props.get("ftype") or 0)
        if ft not in (460, 558, 336):            # stream/river, artificial path (centre of polygons), canal/ditch
            continue
        for ln in getattr(g, "geoms", [g]):
            c = np.asarray(ln.coords)[:, :2]            # NHD flowlines are digitised downstream
            if len(c) < 2:
                continue
            # direction per segment, burned along the segment
            for a, b in zip(c[:-1], c[1:]):
                d = b - a
                L = float(np.hypot(*d))
                if L < 1e-3:
                    continue
                n_ = max(2, int(L / (px * 0.5)))
                for f in np.linspace(0, 1, n_):
                    q = a + d * f
                    col, row = int((q[0] + half) / px), int((half - q[1]) / px)
                    if 0 <= col < N and 0 <= row < N:
                        dirx[row, col], diry[row, col] = d[0] / L, d[1] / L
                        has[row, col] = True
            if ft == 558:
                continue                          # artificial paths run through mapped polygons: no ribbon
            ln2 = ln.intersection(clip)
            if ln2.is_empty:
                continue
            kind = 2 if ft == 336 else 1
            width = 2.5 if kind == 1 else 3.0
            for part in getattr(ln2, "geoms", [ln2]):
                if part.geom_type != "LineString" or part.length < 5:
                    continue
                part = part.simplify(0.5)
                x0, y0, x1, y1 = part.bounds
                for j in range(math.floor((y0 + ROOT / 2) / S9), math.floor((y1 + ROOT / 2) / S9) + 1):
                    for i in range(math.floor((x0 + ROOT / 2) / S9), math.floor((x1 + ROOT / 2) / S9) + 1):
                        tb = shapely.box(-ROOT / 2 + i * S9, -ROOT / 2 + j * S9, -ROOT / 2 + (i + 1) * S9, -ROOT / 2 + (j + 1) * S9)
                        piece = part.intersection(tb.buffer(10))
                        for pp in getattr(piece, "geoms", [piece]):
                            if pp.geom_type == "LineString" and len(pp.coords) >= 2:
                                hydro.setdefault(f"{i}_{j}", []).append([kind, width, *[round(v, 2) for q in pp.coords for v in q[:2]]])
                                nstream += 1
    # streams too narrow for a polygon: type stream along the flowline (1-2 px), unless a polygon is there
    if has.any():
        st = ndi.binary_dilation(has, iterations=1) & ~nhd_poly
        typ[st] = T_STREAM

    # the photo's water: merge, give it the nearest NHD type within 60 m; veto small blobs far from any NHD water
    ndwi = _ndwi(r.slug, half, px)
    photo = ndwi > 0.5
    # The photo's water test is a guess from colour: shade and some flights' haze pass it too (a strip over Jersey City
    # and lower Manhattan came out as bay, streets, roofs and all). Roofs and roads are its check: they are never water,
    # so where more than 6 % of them within ~400 m pass, the test is worth nothing and only the survey counts; and
    # nowhere are they, or the ground within 10 m of them, water the survey doesn't know.
    nhd_near = ndi.distance_transform_edt(~(nhd_poly | ndi.binary_dilation(has, iterations=1))) * px
    built = _built(r.slug, half, px) & (nhd_near > 15)
    claimed = photo.copy()
    if built.any():
        sg = 400.0 / px / 2
        den = ndi.gaussian_filter(built.astype(np.float32), sg)
        bad = ndi.gaussian_filter((built & photo).astype(np.float32), sg) / np.maximum(den, 1e-6)
        junk = (bad > 0.06) & (den > 0.02)
        photo &= ~((junk | ndi.binary_dilation(built, iterations=max(1, round(10 / px)))) & (nhd_near > 5))
    lab, nl = ndi.label(photo)
    near_px = max(1, int(round(60.0 / px)))
    dist_nhd, (ri, ci) = ndi.distance_transform_edt(typ == 0, return_indices=True)
    vetoed = 0
    if nl:
        sizes = ndi.sum(np.ones_like(lab), lab, index=np.arange(1, nl + 1)) * px * px
        mind = ndi.minimum(dist_nhd, lab, index=np.arange(1, nl + 1))
        for k in range(nl):
            blob = lab == (k + 1)
            if mind[k] <= near_px:
                fill = blob & (typ == 0)
                typ[fill] = typ[ri[fill], ci[fill]]
            elif sizes[k] < 1500.0:
                typ[blob] = T_VETO
                vetoed += 1
            else:
                typ[blob] = T_POND if sizes[k] < POND_M2 else T_LAKE
    refused = claimed & ~photo & (typ == 0)
    typ[ndi.binary_dilation(refused, iterations=1) & (typ == 0)] = T_VETO
    # flow: nearest flowline direction, on streams and rivers
    fx = np.zeros((N, N), np.float32)
    fy = np.zeros((N, N), np.float32)
    if has.any():
        _, (fr, fc) = ndi.distance_transform_edt(~has, return_indices=True)
        flowing = (typ == T_RIVER) | (typ == T_STREAM)
        fx[flowing] = dirx[fr[flowing], fc[flowing]]
        fy[flowing] = diry[fr[flowing], fc[flowing]]
        # smooth the field so polygon interiors don't show nearest-line seams
        fx, fy = ndi.gaussian_filter(fx, 2.0), ndi.gaussian_filter(fy, 2.0)
        mag = np.maximum(np.hypot(fx, fy), 1e-6)
        fx, fy = np.where(flowing, fx / mag, 0), np.where(flowing, fy / mag, 0)
    # distance to the shore inside water (photo or NHD polygon water; streams count as water)
    wet = ((typ > 0) & (typ != T_VETO) & (typ != T_MARSH)) | photo & (typ != T_VETO)
    dshore = ndi.distance_transform_edt(wet) * px
    a = np.where(wet, np.sqrt(np.clip(dshore / 1024.0, 0, 1)) * 255, 0)
    rgba = np.stack([typ, np.clip(fx * 127 + 128, 0, 255), np.clip(fy * 127 + 128, 0, 255), a], -1).astype(np.uint8)
    out = reg.region_dir(r.slug)
    Image.fromarray(rgba, "RGBA").save(out / "water_info.png", optimize=True)
    Image.fromarray(fine if shore is None else shore, "L").save(out / "water_nhd.png", optimize=True)
    hd = out / "hydro"
    hd.mkdir(exist_ok=True)
    for f in hd.glob("*.json"):
        f.unlink()
    for k, recs in hydro.items():
        (hd / f"{k}.json").write_text(json.dumps({"h": recs}, separators=(",", ":")))
    counts = {TYPES[str(t)]: int((typ == t).sum()) for t in range(1, 8)}
    m = reg.load(r.slug)
    m["files_extra"] = sorted(set(m.get("files_extra", [])) | {"water_info.png", "water_nhd.png"})
    reg.save(r.slug, m)
    reg.update_layer(r.slug, "hydro", level=L9, tiles={k: len(v) for k, v in sorted(hydro.items())})
    reg.set_fields(r.slug, water_info={"file": "water_info.png", "half_m": half, "px_m": round(px, 4), "types": TYPES,
                                       "shore_coding": "d = (A/255)^2 * 1024 m", "counts_px": counts,
                                       "nhd_file": "water_nhd.png", "nhd_px_m": round(pxf, 4),
                                       "nhd_coding": "coverage" if shore is None else "distance"})
    reg.add_source(r.slug, {"name": "USGS National Hydrography Dataset (NHD, large scale)", "url": SERVICE,
                            "licence": "public domain (USGS)",
                            "used_for": "water_info.png: water type, flow direction, shore distance; hydro/ narrow streams"})
    return {"px_m": round(px, 2), "nhd": {"waterbody": len(wbs), "area": len(areas), "flowline": len(flows)},
            "types_px": counts, "photo_blobs": int(nl), "vetoed_blobs": vetoed, "refused_km2": round(float(refused.sum()) * px * px / 1e6, 3), "stream_pieces": nstream}


PAVED = 100.0        # median brightness (0..255) from which a dry patch is pavement or sand
SHORE_M = 8.0        # water_nhd.png as distance: 0..255 = 8 m ashore .. 8 m out, 127.5 the water's edge


def phantoms(slug: str, out: np.ndarray, half: float) -> int:
    """Water of the survey that is gone, taken out of the drawn edge: a patch over 1000 m2, none of it levelled, its ground not
    even, and grey or sandy and bright as pavement in the photo (a filled basin that is a container yard at New York's Red
    Hook, a roof with parked cars). Dark or green ones stay: under trees neither the heights nor the photo tells a pond from
    a wood; a swimming pool is bright too, but blue, and one full of algae green (WORKPLAN 19.9)."""
    import flatwater
    from scipy import ndimage as ndi
    d = _fsp.CACHE / slug
    if not (d / "colour_region.json").exists():
        return 0
    J, C = (json.loads((d / f"{k}_region.json").read_text()) for k in ("height", "colour"))
    H = np.memmap(d / "height_region.raw", np.float32, "r").reshape(J["n"], J["n"])
    P = np.memmap(d / "colour_region.raw", np.uint8, "r").reshape(C["n"], C["n"], 4)
    N = out.shape[0]
    px = 2 * half / N
    lab, n = ndi.label(out > 127)
    size = np.bincount(lab.ravel(), minlength=n + 1) * px * px
    gone, k = 0, int(SHORE_M / px) + 2
    for q, sl in enumerate(ndi.find_objects(lab), 1):
        if not 1000 < size[q] < 1e6:
            continue
        r, c = np.nonzero(lab[sl] == q)
        x, y = -half + (c + sl[1].start + 0.5) * px, half - (r + sl[0].start + 0.5) * px
        if flatwater.at(slug, x, y).any():
            continue
        cell = lambda D: (np.clip(((D["half"] - y) / D["spacing"]).astype(int), 1, D["n"] - 2), np.clip(((x + D["half"]) / D["spacing"]).astype(int), 1, D["n"] - 2))
        i, j = cell(J)
        z = np.stack([H[i + a, j + b] for a in (-1, 0, 1) for b in (-1, 0, 1)])
        v = P[cell(C)][:, :3].astype(int)
        if (z.max(0) - z.min(0) < 0.05).mean() >= 0.5 or np.median(v.mean(1)) <= PAVED or np.median(v[:, 2] - v[:, 0]) >= 40 or np.median(v[:, 1] - v[:, 0]) >= 8:
            continue
        w = tuple(slice(max(a.start - k, 0), a.stop + k) for a in sl)
        near = ndi.binary_dilation(lab[w] == q, iterations=k) & ((lab[w] == q) | (lab[w] == 0))
        out[w][near] = 0
        print(f"    no water there any more: {size[q]:.0f} m2 at {x.mean():.0f},{y.mean():.0f}", flush=True)
        gone += 1
    return gone


def shoreline(slug: str, shapes: list, nhd: np.ndarray, half: float) -> np.ndarray | None:
    """The water's edge as a distance (WORKPLAN 19.8): from the levelled height model (tools/flatwater.py), which follows
    quays to ~2 m where the survey is up to 20 m off, plus the survey's own water where that model has none: small ponds,
    narrow creeks, and next to levelled water only ground no higher than it. A distance keeps a straight quay straight
    between raster pixels many times wider than the edge."""
    import flatwater
    from rasterio import features as rfeat
    from rasterio.transform import from_origin
    from scipy import ndimage as ndi
    np.save(_fsp.CACHE / slug / "nhd_open.npy", nhd)          # the survey alone: what flatwater checks itself against
    m = flatwater.mask(slug)
    if m is None:
        return None
    bits, px, h2 = m
    n = bits.shape[0]
    H = np.memmap(_fsp.CACHE / slug / "height_region.raw", np.float32, "r").reshape(n, n)
    NF = nhd.shape[0]
    out = np.zeros((NF, NF), np.uint8)
    # the output's pixel centres on the height grid (corner samples, spacing px)
    at = ((np.arange(NF) + 0.5) * (2 * half / NF) - half + h2) / px
    pad, step = 64, 2048
    for r0 in range(0, n, step):
        a, b = max(r0 - pad, 0), min(r0 + step + pad, n)
        flat = np.unpackbits(bits[a:b], axis=1)[:, :n].astype(bool)
        sv = np.zeros(flat.shape, np.uint8)
        if shapes:
            rfeat.rasterize([(g, 1) for g in shapes], out=sv, transform=from_origin(-h2 - px / 2, h2 + px / 2 - a * px, px, px))
        wet = flat | (sv > 0)
        extra = (sv > 0) & ~flat
        if extra.any() and flat.any():
            d, (ri, ci) = ndi.distance_transform_edt(~flat, return_indices=True)
            q = np.nonzero(extra & (d * px < 60.0))
            z = np.array(H[a:b])
            # against the highest levelled sheet near by: two surveys meet at sea with a step of 0.7 m between their waters,
            # and the higher side's ragged edge is no land. Level ground just above the water is a creek's own sheet
            k = 2 * int(60.0 / px) + 1
            top = np.maximum(ndi.maximum_filter(np.where(flat, z, -1e4), k)[q], z[ri[q], ci[q]])
            even = ndi.maximum_filter(z, 3) - ndi.minimum_filter(z, 3) < 0.05
            dry = (z[q] > top + 0.25) & ~(even[q] & (z[q] < top + 0.8))
            wet[q[0][dry], q[1][dry]] = False
            wet = ndi.binary_opening(wet, iterations=1) | flat  # single cells left on a bank
            lab, k = ndi.label(~wet)                             # specks left along such a seam
            size = np.bincount(lab.ravel(), minlength=k + 1) * px * px
            for i, sl in enumerate(ndi.find_objects(lab)):
                if size[i + 1] < 120:
                    c = lab[sl] == i + 1
                    y0, x0 = max(sl[0].start - 20, 0), max(sl[1].start - 20, 0)
                    w = (slice(y0, sl[0].stop + 20), slice(x0, sl[1].stop + 20))
                    if flat[w].any() and z[sl][c].max() < z[w][flat[w]].max() + 0.4:
                        wet[sl] |= c
        if wet.all():
            sd = np.full(wet.shape, 99.0, np.float32)
        elif not wet.any():
            sd = np.full(wet.shape, -99.0, np.float32)
        else:
            sd = ((ndi.distance_transform_edt(wet) - ndi.distance_transform_edt(~wet)) * px).astype(np.float32)
            sd -= np.sign(sd) * px / 2                           # from cell centres to the edge between them
        rows = np.flatnonzero((at >= r0) & (at < min(r0 + step, n)) if r0 + step < n else at >= r0)
        if len(rows):
            v = ndi.map_coordinates(sd, np.meshgrid(np.minimum(at[rows], n - 1) - a, np.minimum(at, n - 1), indexing="ij"), order=1)
            out[rows] = np.clip(np.round((v / (2 * SHORE_M) + 0.5) * 255), 0, 255).astype(np.uint8)
    phantoms(slug, out, half)
    return out


def st_water(r: Region) -> dict:
    return bake(r)
