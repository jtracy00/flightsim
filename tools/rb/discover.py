"""Plan stage (WORKPLAN 2.1): what public data exists for a region, which of it a build will use, and the cost.

Every query runs at once; nothing large is downloaded (the FAA airport file, 8 MB, is fetched into the cache
because counting airports needs it, and the build needs it anyway). The plan is written to
cache/builds/<slug>/plan.json and printed.
"""
from __future__ import annotations

import io
import json
import math
import re
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from .spec import fspaths as _fsp  # noqa: E402  (FS_CACHE / FS_REGIONS)

from . import net
from .spec import CELLS, ROOT, ROOT_DIR, Region, level_spacing

STAC = "https://planetarycomputer.microsoft.com/api/stac/v1/search"
TNM = "https://tnmaccess.nationalmap.gov/api/v1/products"
EPT_INDEX = "https://raw.githubusercontent.com/hobuinc/usgs-lidar/master/boundaries/resources.geojson"
EPA = "https://geodata.epa.gov/arcgis/rest/services/ORD/USEPA_Ecoregions_Level_III_and_IV/MapServer/7/query"
TIGERWEB = "https://tigerweb.geo.census.gov/arcgis/rest/services/TIGERweb/State_County/MapServer/1/query"
TIGER_YEAR = 2025
TIGER_ROADS = "https://www2.census.gov/geo/tiger/TIGER{y}/ROADS/tl_{y}_{fips}_roads.zip"
FAA_EDITION = "https://external-api.faa.gov/apra/nfdc/nasr/chart?edition=current"
FAA_APT = "https://nfdc.faa.gov/webContent/28DaySub/extra/{d}_APT_CSV.zip"
NGS = "https://geodesy.noaa.gov/api/nde/bounds"
SURROUND_KM = 40.0          # airports and runways drawn this far out (surroundings)
LINE_MBPS = 5.0             # measured line speed (MB/s), for the time estimate
# measured on KNHK (USGS_LPC_MD_VA_Sandy_NCR_2014, ~2.6 pts/m2): 0.26 job-minutes per km2 of land
LIDAR_JOBMIN_PER_KM2_PER_PT = 0.26 / 5.58
LIDAR_CAP_PTS = 9.0              # points/m2 read from denser EPT projects
RGB_PX_M2 = 0.3125 ** 2          # level-13 pixel
IMG_B_PER_PX = 0.18              # Planetary Computer JPEG q90, measured
NAIP_OVERLAP = 1.12              # quad-chunks per chunk (footprints overlap)
IMG_BPS = 4.0e6                  # measured throughput with 16 requests in flight
LIDAR_JOBS = 4


def builds_dir(slug: str) -> Path:
    d = _fsp.CACHE / "builds" / slug
    d.mkdir(parents=True, exist_ok=True)
    return d


def _years(name: str) -> list[int]:
    ys = [int(y) for y in re.findall(r"(?<!\d)(19[89]\d|20[0-4]\d)(?!\d)", name)]
    # newer USGS work units end in a letter and a two-digit year: NJ_NE6County_B23, MD_4County_2_D24
    ys += [2000 + int(y) for y in re.findall(r"_[A-Z](\d{2})(?=$|_|/)", name)]
    return ys


# ------------------------------------------------------------------ NAIP
def naip(r: Region) -> dict:
    import shapely
    from shapely.geometry import shape
    box = r.box_polygon_lonlat()
    body = {"collections": ["naip"], "intersects": shapely.geometry.mapping(box), "limit": 500}
    items, url = [], STAC
    for _ in range(20):
        d = net.post_json(url, body)
        items += d["features"]
        nxt = next((l for l in d.get("links", []) if l.get("rel") == "next"), None)
        if not nxt:
            break
        body = nxt.get("body", body)
        url = nxt.get("href", url)
    recs = []
    for f in items:
        p = f["properties"]
        m = re.search(r"_(\d{8})(?:_|$)", f["id"])
        recs.append({"id": f["id"], "year": int(p.get("naip:year") or p["datetime"][:4]), "gsd": float(p.get("gsd", 1.0)),
                     "state": p.get("naip:state", ""), "date": (m.group(1) if m else p["datetime"][:10].replace("-", "")),
                     "href": f["assets"]["image"]["href"], "geom": shape(f["geometry"])})
    by_year: dict[int, list] = {}
    for x in recs:
        by_year.setdefault(x["year"], []).append(x)
    years = []
    for y in sorted(by_year, reverse=True):
        u = shapely.union_all([x["geom"] for x in by_year[y]])
        years.append({"year": y, "gsd": min(x["gsd"] for x in by_year[y]), "states": sorted({x["state"] for x in by_year[y]}),
                      "cover": round(u.intersection(box).area / box.area, 4), "quads": len(by_year[y])})
    # newest quad per quarter-quad cell (m_3807646_sw): older years of the same cell have slightly larger
    # footprints, which must not count as extra coverage; NAIP has no quads over open water, so cover < 100 %
    # near coasts is normal (the colour of water comes from the surroundings and the water mask)
    cell = lambda x: (re.search(r"m_(\d{7})_(ne|nw|se|sw)", x["id"]) or re.search(r"(.*)", x["id"])).group(0)
    newest: dict[str, dict] = {}
    for x in sorted(recs, key=lambda x: (-x["year"], -int(x["date"]), x["id"])):
        newest.setdefault(cell(x), x)
    chosen = sorted(newest.values(), key=lambda x: (-x["year"], x["id"]))
    have = shapely.union_all([x["geom"].intersection(box) for x in chosen]) if chosen else shapely.Polygon()
    with ThreadPoolExecutor(8) as ex:
        sizes = list(ex.map(lambda x: net.size_of(net.pc_sign(x["href"])), chosen))
    for x, s in zip(chosen, sizes):
        x["bytes"] = s
    # 0.3 m level wherever any of the region was flown at 0.3 m (the bake decides block by block)
    area = {}
    for x in chosen:
        area[x["gsd"]] = area.get(x["gsd"], 0) + x["geom"].intersection(box).area
    gsd = max(area, key=area.get) if area else None
    return {"years": years, "cover": round(have.area / box.area, 4),
            "gsd_m": gsd, "finest_level": 13 if any(g <= 0.35 for g in area) else 12,
            "dates": sorted({x["date"] for x in chosen}),
            "quads": [{k: v for k, v in x.items() if k != "geom"} | {"bounds": list(x["geom"].bounds)} for x in chosen],
            "bytes": sum(sizes)}


# ------------------------------------------------------------------ 3DEP DEM
def dem(r: Region) -> dict:
    import shapely
    box = r.box_polygon_lonlat()
    b = r.box_lonlat()
    out = {}
    for ds, key in (("Digital Elevation Model (DEM) 1 meter", "1m"), ("Seamless 1-m DEM (S1M)", "s1m")):
        d = net.get_json(TNM, {"datasets": ds, "bbox": ",".join(f"{v:.5f}" for v in b), "max": 500, "outputFormat": "JSON"}, timeout=120)
        items = d.get("items", [])
        recs = []
        for it in items:
            bb = it.get("boundingBox") or {}
            if not bb:
                continue
            g = shapely.box(bb["minX"], bb["minY"], bb["maxX"], bb["maxY"])
            url = it["downloadURL"]
            m = re.search(r"/Projects/([^/]+)/", url)
            tile = re.search(r"(x\d+y\d+)", it["title"])
            recs.append({"title": it["title"], "url": url, "project": m.group(1) if m else "", "tile": tile.group(1) if tile else it["title"],
                         "published": it.get("publicationDate", ""), "bytes": int(it.get("sizeInBytes") or 0), "geom": g})
        best: dict[str, dict] = {}
        for x in recs:          # newest published product per tile
            if not x["geom"].intersects(box):
                continue
            k = x["tile"]
            if k not in best or (x["published"], max(_years(x["project"]) or [0])) > (best[k]["published"], max(_years(best[k]["project"]) or [0])):
                best[k] = x
        u = shapely.union_all([x["geom"] for x in best.values()]) if best else shapely.Polygon()
        out[key] = {"tiles": [{k: v for k, v in x.items() if k != "geom"} for x in sorted(best.values(), key=lambda x: x["tile"])],
                    "projects": sorted({x["project"] for x in best.values()}),
                    "cover": round(u.intersection(box).area / box.area, 4), "bytes": sum(x["bytes"] for x in best.values())}
    use = "1m" if out["1m"]["cover"] >= 0.98 or out["1m"]["cover"] >= out["s1m"]["cover"] else "s1m"
    return {"use": use, **out[use], "alternatives": {k: {"cover": v["cover"], "tiles": len(v["tiles"])} for k, v in out.items()},
            "fallback": "3DEP ImageServer at 10 m (the surroundings) where 1 m is missing"}


# ------------------------------------------------------------------ 3DEP lidar
def lidar(r: Region) -> dict:
    import shapely
    from pyproj import Transformer
    from shapely.geometry import shape
    from shapely.ops import transform
    p = net.SOURCES / "usgs_lidar" / "resources.geojson"
    if not p.exists() or time.time() - p.stat().st_mtime > 30 * 86400:
        net.download(EPT_INDEX, p.with_suffix(".tmp"))
        p.with_suffix(".tmp").replace(p)
    box = r.box_polygon_lonlat()
    to_utm = Transformer.from_crs(4326, r.epsg, always_xy=True).transform
    found = []
    for f in json.loads(p.read_text())["features"]:
        g = shape(f["geometry"])
        if not g.intersects(box):
            continue
        name = f["properties"]["name"]
        gu = transform(to_utm, g)
        area_m2 = gu.area
        found.append({"name": name, "year": min(_years(name) or [0]), "geom": g, "points": f["properties"]["count"],
                      "density": round(f["properties"]["count"] / max(area_m2, 1), 2),
                      "cover": round(g.intersection(box).area / box.area, 4), "url": f["properties"]["url"]})
    # full cover wins; then cover to the nearest 10% (a newer project covering a corner must not beat an
    # older one covering the region), then year
    found.sort(key=lambda x: (x["cover"] >= 0.98, round(x["cover"], 1), x["year"], x["cover"]), reverse=True)
    best = found[0] if found else None
    union = shapely.union_all([x.pop("geom") for x in found]).intersection(box).area / box.area if found else 0.0
    # newer lidar published only as LAZ tiles (no EPT yet): flag it, a later build may want it
    b = r.box_lonlat()
    d = net.get_json(TNM, {"datasets": "Lidar Point Cloud (LPC)", "bbox": ",".join(f"{v:.5f}" for v in b), "max": 1000,
                           "outputFormat": "JSON"}, timeout=120)
    lpc = {}
    for it in d.get("items", []):
        m = re.search(r"/Projects/([^/]+)/", it.get("downloadURL", ""))
        if m:
            lpc.setdefault(m.group(1), it.get("publicationDate", ""))
    newer = sorted(k for k in lpc if best and max(_years(k) or [0]) > best["year"])
    res = 0.5 if best and best["density"] >= 4.0 else 1.0
    return {"ept": found, "use": best["name"] if best else None, "year": best["year"] if best else None,
            "density": best["density"] if best else None, "cover": best["cover"] if best else 0.0,
            "cover_all_projects": round(union, 4),
            "chm_res_m": res, "newer_laz_only": newer}


# ------------------------------------------------------------------ FAA, EPA, TIGER, NGS
def faa(r: Region) -> dict:
    def f():
        rr = net.session().get(FAA_EDITION, headers={"Accept": "application/json"}, timeout=60)
        rr.raise_for_status()
        return rr.json()
    d = net.retry(f, 5, "FAA edition")
    ed = d["edition"][0]["editionDate"]                      # MM/DD/YYYY
    mo, dd, yy = ed.split("/")
    tag = f"{dd}_{time.strftime('%b', time.strptime(mo, '%m'))}_{yy}"
    url = FAA_APT.format(d=tag)
    z = net.SOURCES / "faa" / f"{tag}_APT_CSV.zip"
    net.download(url, z, workers=1)
    import csv
    from pyproj import Geod
    geod = Geod(ellps="GRS80")
    zf = zipfile.ZipFile(z)
    names = {n.split("/")[-1]: n for n in zf.namelist()}
    apts = {}
    with zf.open(names["APT_BASE.csv"]) as f:
        for row in csv.DictReader(io.TextIOWrapper(f, "latin-1")):
            try:
                la, lo = float(row["LAT_DECIMAL"]), float(row["LONG_DECIMAL"])
            except (KeyError, ValueError):
                continue
            dist = geod.inv(r.lon, r.lat, lo, la)[2]
            if dist < SURROUND_KM * 1000:
                apts[row["SITE_NO"]] = {"id": row.get("ARPT_ID", ""), "name": row.get("ARPT_NAME", ""), "use": row.get("FACILITY_USE_CODE", ""),
                                        "km": round(dist / 1000, 1), "in_region": dist < r.radius_m}
    return {"cycle": ed, "zip": _fsp.rel(z), "url": url, "airports_in_region": sorted(a["id"] for a in apts.values() if a["in_region"]),
            "airports_within_km": {"km": SURROUND_KM, "count": len(apts)}}


def ecoregion(r: Region) -> dict:
    """EPA Level III/IV ecoregion at the centre (one layer query; an identify over all layers takes a minute)."""
    d = net.get_json(EPA, {"geometry": f"{r.lon},{r.lat}", "geometryType": "esriGeometryPoint", "inSR": 4326,
                           "spatialRel": "esriSpatialRelIntersects", "returnGeometry": "false", "f": "json",
                           "outFields": "US_L4CODE,US_L4NAME,US_L3CODE,US_L3NAME,NA_L2CODE"})
    for f in d.get("features", []):
        a = f["attributes"]
        return {"l3": f"{a.get('US_L3CODE')} {a.get('US_L3NAME')}", "l4": f"{a.get('US_L4CODE')} {a.get('US_L4NAME')}",
                "na_l2": a.get("NA_L2CODE", "")}
    return {}


def tiger(r: Region) -> dict:
    x0, y0, x1, y1 = r.box_lonlat()
    d = net.get_json(TIGERWEB, {"geometry": f"{x0},{y0},{x1},{y1}", "geometryType": "esriGeometryEnvelope", "inSR": 4269,
                                "spatialRel": "esriSpatialRelIntersects", "outFields": "GEOID,NAME", "returnGeometry": "false", "f": "json"})
    counties = sorted((f["attributes"]["GEOID"], f["attributes"]["NAME"]) for f in d.get("features", []))
    files = [{"fips": g, "county": n, "url": TIGER_ROADS.format(y=TIGER_YEAR, fips=g)} for g, n in counties]
    with ThreadPoolExecutor(8) as ex:
        for f, s in zip(files, ex.map(lambda f: net.size_of(f["url"]), files)):
            f["bytes"] = s
    return {"year": TIGER_YEAR, "counties": files, "bytes": sum(f["bytes"] for f in files)}


def benchmarks(r: Region) -> dict:
    x0, y0, x1, y1 = r.box_lonlat()
    d = net.get_json(NGS, {"minlat": y0, "maxlat": y1, "minlon": x0, "maxlon": x1}, timeout=120)
    good = [m for m in d if (m.get("orthoHt") or "").strip() and (m.get("vertDatum") or "").strip().startswith("NAVD 88")]
    return {"marks": len(d), "navd88_orthometric": len(good)}


# ------------------------------------------------------------------ plan
def estimate(r: Region, p: dict) -> dict:
    """Size and time from measured per-tile averages (region knhk) and the source sizes."""
    side = 2 * r.half
    finest_c = p["naip"]["finest_level"] if p["naip"].get("gsd_m") else 12
    per_tile = {"c": 14500, "m": 11000, "h": 15500}          # bytes, measured on knhk L13 / L11 tiles
    tiles = lambda L: (side / (ROOT / 2 ** L)) ** 2
    region_bytes = 0.0
    for L in range(5, finest_c + 1):
        region_bytes += tiles(L) * (per_tile["c"] + per_tile["m"])
    for L in range(5, 12):
        region_bytes += tiles(L) * per_tile["h"]
    region_bytes += 0.25e9                                   # veg, buildings, roads, surroundings
    # server-side compressed fetch (rb/imagery, rb/elevation): measured on pax, 2026-12-15
    area = side * side
    nb = area / RGB_PX_M2 * (IMG_B_PER_PX * 1.25) * NAIP_OVERLAP     # RGB + quarter-size NIR, quad overlap
    eb = area / (1.25 * 1.25) * 0.43 + 60e6                           # LERC 1 cm + surroundings rings
    dl = nb + eb + p["tiger"]["bytes"]
    land_km2 = (side / 1000) ** 2                            # upper bound: water tiles are skipped
    dens = min(p["lidar"]["density"] or 0, LIDAR_CAP_PTS)    # dense projects are read to the cap (stages_more)
    lidar_min = land_km2 * LIDAR_JOBMIN_PER_KM2_PER_PT * dens / LIDAR_JOBS
    bake_min = tiles(finest_c) / 60 / 60 * 2.0               # ~2 tiles/s per job over 4 jobs, calibrated later
    dl_min = nb / IMG_BPS / 60 + eb / 1.2e6 / 60
    return {"box_km": round(side / 1000, 2), "download_gb": round(dl / 1e9, 2), "naip_cache_gb": round(nb / 1e9, 2),
            "region_folder_gb": round(region_bytes / 1e9, 2),
            "minutes": {"download": round(dl_min), "lidar": round(lidar_min), "bake": round(bake_min)},
            "total_minutes": round(dl_min + lidar_min + bake_min)}


def plan(r: Region, quiet: bool = False) -> dict:
    t0 = time.time()
    jobs = {"naip": naip, "dem": dem, "lidar": lidar, "faa": faa, "ecoregion": ecoregion, "tiger": tiger, "benchmarks": benchmarks}
    out: dict = {}
    errors = {}
    with ThreadPoolExecutor(len(jobs)) as ex:
        futs = {k: ex.submit(f, r) for k, f in jobs.items()}
        for k, f in futs.items():
            try:
                out[k] = f.result()
            except Exception as e:  # noqa: BLE001 - reported in the plan
                errors[k] = str(e)[:300]
                out[k] = {"error": errors[k], "bytes": 0, "density": 0, "finest_level": 12}
    from pyproj import Transformer
    zone_lo = int((r.box_lonlat()[0] + 180) // 6) + 1
    zone_hi = int((r.box_lonlat()[2] + 180) // 6) + 1
    p = {"slug": r.slug, "id": r.id, "title": r.title, "lat": r.lat, "lon": r.lon, "radius_mi": r.radius_mi,
         "area_sqmi": round(r.area_sqmi, 1), "epsg": r.epsg, "centre_utm": list(r.centre), "half_m": r.half,
         "box_lonlat": [round(v, 5) for v in r.box_lonlat()],
         "utm_zones": sorted({zone_lo, zone_hi}), **out, "errors": errors,
         "planned": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "seconds": None}
    if "error" not in out.get("naip", {}) and "error" not in out.get("dem", {}):
        p["estimate"] = estimate(r, p)
    p["seconds"] = round(time.time() - t0, 1)
    (builds_dir(r.slug) / "plan.json").write_text(json.dumps(p, indent=1))
    if not quiet:
        print_plan(p)
    return p


def print_plan(p: dict) -> None:
    n, d, l, f, e = p["naip"], p["dem"], p["lidar"], p["faa"], p["ecoregion"]
    print(f"\n{p['id']} {p['slug']}: {p['title']}  ({p['lat']}, {p['lon']}, r {p['radius_mi']} mi = {p['area_sqmi']} sq mi)")
    print(f"  grid      EPSG:{p['epsg']} (UTM zone{'s ' + ', '.join(map(str, p['utm_zones'])) + ' -> reprojected to the centre zone' if len(p['utm_zones']) > 1 else ' ' + str(p['utm_zones'][0])}), "
          f"baked square {2 * p['half_m'] / 1000:.2f} km")
    if "error" in n:
        print(f"  NAIP      ERROR {n['error']}")
    else:
        yrs = ", ".join(f"{y['year']} {y['gsd']} m ({y['cover']:.0%})" for y in n["years"][:4])
        print(f"  NAIP      use {', '.join(sorted({q['year'].__str__() for q in n['quads']}))} at {n['gsd_m']} m -> level {n['finest_level']}; "
              f"{len(n['quads'])} quads, source files {n['bytes'] / 1e9:.1f} GB (not downloaded), cover {n['cover']:.1%}; flown {', '.join(n['dates'][:3])}{'...' if len(n['dates']) > 3 else ''}")
        print(f"            available: {yrs}")
    if "error" in d:
        print(f"  DEM       ERROR {d['error']}")
    else:
        print(f"  DEM       {d['use']}: {len(d['tiles'])} tiles from {', '.join(d['projects'])}; cover {d['cover']:.1%}, {d['bytes'] / 1e9:.2f} GB"
              f"{'' if d['cover'] >= 0.999 else ' (rest: ' + d['fallback'] + ')'}")
    if "error" in l:
        print(f"  lidar     ERROR {l['error']}")
    elif l["use"]:
        print(f"  lidar     {l['use']} ({l['year'] or 'year unknown'}), {l['density']} pts/m2, cover {l['cover']:.1%} "
              f"(all {len(l['ept'])} projects {l['cover_all_projects']:.1%}) -> CHM at {l['chm_res_m']} m"
              f"{'; newer, LAZ only: ' + ', '.join(l['newer_laz_only']) if l['newer_laz_only'] else ''}")
    else:
        print("  lidar     none: trees fall back to imagery (WORKPLAN 4.6)")
    if "error" not in f:
        print(f"  FAA       NASR cycle {f['cycle']}: in region {', '.join(f['airports_in_region']) or 'none'}; "
              f"{f['airports_within_km']['count']} within {f['airports_within_km']['km']:.0f} km")
    if e:
        print(f"  ecoregion L3 {e.get('l3')}; L4 {e.get('l4')}")
    if "error" not in p["tiger"]:
        print(f"  roads     TIGER {p['tiger']['year']}: {', '.join(c['county'] for c in p['tiger']['counties'])}")
    if "error" not in p["benchmarks"]:
        print(f"  survey    NGS marks {p['benchmarks']['marks']}, with NAVD 88 heights {p['benchmarks']['navd88_orthometric']}")
    if "estimate" in p:
        s = p["estimate"]
        m = s["minutes"]
        print(f"  estimate  download {s['download_gb']} GB (~{m['download']} min), lidar ~{m['lidar']} min, "
              f"bake ~{m['bake']} min; region folder ~{s['region_folder_gb']} GB, imagery cache ~{s['naip_cache_gb']} GB")
    if p["errors"]:
        print(f"  ERRORS    {', '.join(p['errors'])}")
    print(f"  planned in {p['seconds']} s")
