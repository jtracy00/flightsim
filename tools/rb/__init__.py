"""Region builder (WORKPLAN Phase 2): tools/region.py plan|build|validate drive these modules.

    spec.py        region geometry and specs (tools/regions.json)
    net.py         HTTP with retries, parallel ranged downloads into the shared source cache
    discover.py    the plan stage: what data exists for a region, and what a build will cost
    imagery.py     NAIP at native resolution: fetch (Planetary Computer render API), balance, bake colour and
                   material tiles
    elevation.py   3DEP 1 m DEM (LERC): fetch, mosaic, blend into the surroundings
    roads.py       Census TIGER/Line roads
    surround.py    coarse surroundings from the TNM ImageServers
    build.py       stage runner: plan -> fetch -> bake -> seal, resumable; terrain and imagery bake stages
    stages_more.py lidar (tools/lidar_tiles.py), vegetation, buildings, airfields, roads, finalize
    validate.py    checks against independent data: NGS heights, tile integrity, seams, GSD, size
"""
