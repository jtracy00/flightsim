"""Build stages after the terrain and imagery bake: lidar, vegetation, buildings, airfields, roads, finalize."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

from . import bridges, discover, docks, features, fields, floor, forest_type, landmarks, night, obstacles, paved, roads, season, water
from .spec import ROOT_DIR, Region
from .spec import fspaths as _fsp  # noqa: E402  (FS_CACHE / FS_REGIONS)

PY = [sys.executable, "-I"]


def plan_of(r: Region) -> dict:
    p = discover.builds_dir(r.slug) / "plan.json"
    if not p.exists():
        return discover.plan(r, quiet=True)
    return json.loads(p.read_text())


def run(cmd: list[str]) -> None:
    print("  $ " + " ".join(str(c) for c in cmd[1:]), flush=True)
    res = subprocess.run(cmd, cwd=ROOT_DIR)
    if res.returncode:
        raise RuntimeError(f"{cmd[2]} exited {res.returncode}")


HERO_M = 3000.0             # full-quality radius around the centre (WORKPLAN 11.1); regions.json "hero_m" overrides


def hero_m(r: Region) -> float:
    return float(r.extra.get("hero_m", HERO_M))


def detail_m(r: Region) -> float | None:
    """Lidar, buildings and trees reach (WORKPLAN 11.1): the circle plus the skirt, not the corners of its bounding
    square (a third of the square; half of it for a 10 sq mi region after rounding to 1280 m blocks). Outside it
    the region keeps its imagery and terrain, like the surroundings. regions.json "detail_m": metres, or
    "square" for the whole baked square (as built before 2026-12-19)."""
    from .spec import SKIRT_M
    v = r.extra.get("detail_m")
    if v == "square":
        return None
    return float(v) if v else r.radius_m + SKIRT_M


def detail_tiles(r: Region) -> list[tuple[int, int]]:
    """Level-9 tiles that get lidar products: inside the detail reach, and touching the --area circle if any. Tiles
    past the reach that an earlier, wider build left with lidar count too: they ship, so every stage must keep them up
    to date (nyc's 11 corner tiles kept their old buildings and trees through each rebuild, WORKPLAN 12.3)."""
    from .spec import ROOT
    reach = detail_m(r)
    S = ROOT / 2 ** 9
    lid = _fsp.CACHE / r.slug / "lidar"
    named = r.extra.get("tiles")               # --tiles: just these (19.7)
    if named:
        return [t for t in r.tiles(9) if f"{t[0]}_{t[1]}" in named]
    out = []
    for i, j in r.area_tiles(9):
        x0, y0 = -ROOT / 2 + i * S, -ROOT / 2 + j * S
        dx = max(x0, 0.0, -(x0 + S))           # distance from the centre (0, 0) to the tile
        dy = max(y0, 0.0, -(y0 + S))
        if reach is None or dx * dx + dy * dy <= reach * reach or (lid / f"{i}_{j}_ndsm.tif").exists():
            out.append((i, j))
    return out


def area_only(r: Region, have: str | None = None) -> list[str]:
    """--only arguments for the level-9 tile tools: the tiles within the detail reach (and touching the --area
    circle under --area, 11.5), limited to those with a lidar product `have` (e.g. "ndsm") when given. [] when
    that is every tile."""
    tiles = detail_tiles(r)
    if not r.area() and len(tiles) == len(r.tiles(9)):
        return []
    keys = [f"{i}_{j}" for i, j in tiles]
    if have:
        lid = _fsp.CACHE / r.slug / "lidar"
        keys = [k for k in keys if (lid / f"{k}_{have}.tif").exists()]
    return ["--only", ",".join(keys)] if keys else ["--only", "none"]


def st_lidar(r: Region) -> dict:
    p = plan_of(r)
    lid = p.get("lidar", {})
    if not lid.get("use"):
        return {"skipped": "no 3DEP lidar covers the region (trees fall back to imagery, WORKPLAN 4.6)"}
    chm = float(lid.get("chm_res_m") or 1.0)
    dens = float(lid.get("density") or 0)
    # 6 PDAL processes: CPU-bound (decoding the EPT is ~45 % of a tile), ~0.6-1 GB each (WORKPLAN 11.2: 8 tiles
    # took 120 s with 4 jobs, 90 s with 8, on the 8 GB M1)
    cmd = PY + ["tools/lidar_tiles.py", r.slug, "--jobs", os.environ.get("LIDAR_JOBS", "6"), "--chm-res", str(chm),
                "--cheap-beyond", str(hero_m(r)), "--density", str(dens or 10.0)] + area_only(r)
    if dens > discover.LIDAR_CAP_PTS:              # dense projects: read the octree only to ~9 pts/m2 (2+ per 0.5 m cell)
        # target spacing for ~LIDAR_CAP_PTS pts/m2 (all octree levels down to a spacing s hold ~1.33 / s^2 per m2)
        cmd += ["--ept-res", str(round((1.33 / discover.LIDAR_CAP_PTS) ** 0.5, 3))]
        cmd += ["--full-radius", "1500"]          # full density within 1.5 km of the centre (decision 5; 3 km took ~20 min a tile on boulder)
    t = time.time()
    run(cmd)
    log = json.loads((_fsp.CACHE / r.slug / "lidar" / "tiles.json").read_text())
    errs = {k: v["error"][:120] for k, v in log.items() if v.get("error")}
    return {"tiles": len(log), "datasets": sorted({v["dataset"] for v in log.values() if v.get("dataset")}),
            "chm_res_m": chm, "errors": errs, "seconds": round(time.time() - t)}


def st_veg(r: Region) -> dict:
    run(PY + ["tools/veg_tiles.py", r.slug])
    import region as reg
    return {"tiles": len(reg.load(r.slug)["layers"]["veg"]["tiles"])}


def st_trees(r: Region) -> dict:
    """Individual trees from the lidar canopy (WORKPLAN 4.1); after buildings (roofs are masked out)."""
    if not any((_fsp.CACHE / r.slug / "lidar").glob("*_chm.tif")):
        return {"skipped": "no lidar tiles (the runtime scatters trees from the forest mask, 4.6)"}
    t = time.time()
    run(PY + ["tools/tree_detect.py", r.slug, "--jobs", os.environ.get("TREE_JOBS", "6")] + area_only(r, "chm"))
    import region as reg
    lay = reg.load(r.slug)["layers"]["trees"]
    return {"tiles": len(lay["tiles"]), "trees": lay["count"], "seconds": round(time.time() - t)}


def st_buildings(r: Region) -> dict:
    if not any((_fsp.CACHE / r.slug / "lidar").glob("*_ndsm.tif")):
        return {"skipped": "no lidar tiles"}
    run(PY + ["tools/buildings_tiles.py", r.slug] + area_only(r, "ndsm"))
    import region as reg
    t = reg.load(r.slug)["layers"]["buildings"]["tiles"]
    return {"tiles": len(t), "buildings": sum(t.values())}


def st_airfields(r: Region) -> dict:
    p = plan_of(r)
    z = _fsp.ROOT_DIR / p["faa"]["zip"]
    run(PY + ["tools/airfields.py", r.slug, str(z)])
    d = json.loads((_fsp.REGIONS / r.slug / "airfield.json").read_text())
    return {"cycle": p["faa"]["cycle"], "runways": len(d["runways"]), "airports": len({x["airport"] for x in d["runways"]})}


def st_roads(r: Region) -> dict:
    p = plan_of(r)
    zips = roads.fetch(r, p["tiger"])
    return roads.bake(r, zips)


def st_pack(r: Region) -> dict:
    """The working tiles -> pack.bin, the form the region ships in (tools/pack.py, WORKPLAN 12.1)."""
    import pack
    i = pack.pack(r.slug)
    return {k: i[k] for k in ("bytes", "by", "height_worst_m", "stage_seconds")}


def st_finalize(r: Region) -> dict:
    """Region fields and sources in the manifest, then seal and verify."""
    import region as reg
    from . import build
    p = plan_of(r)
    st = build.load_state(r.slug)
    sel = json.loads((discover.builds_dir(r.slug) / "imagery_selection.json").read_text())
    reg.set_fields(r.slug, region={"id": r.id, "title": r.title, "lat": r.lat, "lon": r.lon, "radius_mi": r.radius_mi,
                                                 "radius_m": round(r.radius_m, 1), "half_m": r.half, "area_sqmi": round(r.area_sqmi, 1),
                                                 "ecoregion": p.get("ecoregion", {})})
    today = time.strftime("%Y-%m-%d")
    reg.add_source(r.slug, {"name": f"USDA NAIP {sel['primary']} ({sel['gsd_m']} m, {len(sel['quads'])} quarter-quads)",
                            "url": "https://planetarycomputer.microsoft.com/dataset/naip", "licence": "public domain (USDA FSA)",
                            "via": "Microsoft Planetary Computer render API (server-side crop, JPEG q90); host only, licensor USDA FSA "
                                   "(the catalog's 'proprietary' tag means 'see licensor'); fallback host: USGS TNM NAIP ImageServer",
                            "flown": sel["dates"], "fetched": st.get("fetch_imagery", {}).get("at", today)[:10],
                            "used_for": "colour and material tiles c/, m/ (levels 5-13 inside the region)"})
    reg.add_source(r.slug, {"name": "USDA NAIP (USGS TNM ImageServer)", "url": "https://imagery.nationalmap.gov/arcgis/rest/services/USGSNAIPImagery/ImageServer",
                            "licence": "public domain (USDA FSA)", "used_for": "surroundings colour (10 m, 40 m)"})
    reg.add_source(r.slug, {"name": "USGS 3DEP elevation", "url": "https://elevation.nationalmap.gov/arcgis/rest/services/3DEPElevation/ImageServer",
                            "licence": "public domain (USGS)", "projects": p.get("dem", {}).get("projects", []),
                            "fetched": st.get("fetch_elevation", {}).get("at", today)[:10],
                            "used_for": "height tiles h/: region at 1.25 m from the 1 m DEM (LERC 1 cm), surroundings at 10, 40, 160 m"})
    lid = st.get("lidar", {}).get("result", {})
    if lid.get("datasets"):
        reg.add_source(r.slug, {"name": "USGS 3DEP lidar point clouds (EPT)", "url": "https://registry.opendata.aws/usgs-lidar/",
                                "licence": "public domain (USGS)", "projects": lid["datasets"],
                                "used_for": "building detection b/, canopy heights (cache)"})
    reg.add_source(r.slug, {"name": f"FAA NASR airport data (cycle {p['faa']['cycle']})", "url": p["faa"]["url"],
                            "licence": "public domain (FAA)", "used_for": "airfield.json runways"})
    reg.add_source(r.slug, {"name": f"Census TIGER/Line {p['tiger']['year']} roads", "url": "https://www.census.gov/geographies/mapping-files/time-series/geo/tiger-line-file.html",
                            "licence": "public domain (US Census Bureau)", "counties": [c["county"] for c in p["tiger"]["counties"]],
                            "used_for": "road centrelines r/"})
    m = reg.load(r.slug)
    m["sources"] = [s for s in m.get("sources", []) if s.get("name") != "FAA NASR airport data (26_Nov_2026_APT_CSV.zip)"]
    reg.save(r.slug, m)
    reg.seal(r.slug)
    problems = reg.verify(r.slug)
    if problems:
        raise RuntimeError("verify: " + "; ".join(problems[:10]))
    # common sense for buildings and trees (WORKPLAN 12.3): the region is sealed and can be flown, but the build
    # says it failed
    if any((_fsp.REGIONS / r.slug / "b").glob("*.json")):
        import shape_check
        sc = shape_check.check(r.slug)
        print("    shapes: " + json.dumps(sc), flush=True)
        if sc["broken"]:
            raise RuntimeError(f"shape_check: {', '.join(k + ' ' + str(sc[k]) for k in sc['broken'])} (limits {shape_check.LIMITS})")
    m = reg.load(r.slug)
    return {"files": m["stats"]["total"]["files"] if "total" in m["stats"] else sum(v["files"] for v in m["stats"].values()),
            "bytes": sum(v["bytes"] for v in m["stats"].values() if isinstance(v, dict) and "bytes" in v)}


STAGES = [("lidar", st_lidar), ("veg", st_veg), ("buildings", st_buildings), ("airfields", st_airfields),
          ("roads", st_roads), ("forest_type", forest_type.st_forest_type), ("trees", st_trees), ("water", water.st_water), ("features", features.st_features), ("obstacles", obstacles.st_obstacles), ("bridges", bridges.st_bridges), ("docks", docks.st_docks), ("landmarks", landmarks.st_landmarks), ("fields", fields.st_fields), ("floor", floor.st_floor), ("paved", paved.st_paved), ("night", night.st_night), ("season", season.st_season), ("pack", st_pack), ("finalize", st_finalize)]
