# FlightSim

An F/A-18C flight simulator that runs in the browser on WebGPU, flying over photoreal terrain baked
from public US data (USGS 3DEP elevation and lidar, USDA NAIP imagery, FAA airport data). The goal is
a region builder: pick a place and a radius (up to ~100 sq mi), bake it at full resolution, and fly it
fully offline on any machine.

- `PLAN.md`: architecture and the platform decision (WebGPU in the system browser plus a small native
  helper for disk and UDP).
- `GOALS.md`: what "realistic" means here and how it's measured against reference photos.
- `WORKPLAN.md`: the phased work plan, with each phase's checks and status.
- `COCKPIT.md`: the cockpit model and its references.

The jet's exterior model (Blender master, skin pipeline, fitting tools) lives in
[jtracy00/f18](https://github.com/jtracy00/f18); this repo carries the exported model
(`public/aircraft/f18.jet`) and the code that draws and flies it.

## Running

Requirements: Node 22+ and a browser with WebGPU (current Chrome or Edge, or Safari on macOS 26+).

```sh
npm install
npm run dev
```

Then open `http://localhost:5173/`. With no parameter it loads the region `knhk` (Patuxent River, MD)
from `regions/knhk/`. Regions are not in git (each is hundreds of MB): build one with the tools below,
or copy a region folder from another machine and check it with `tools/region.py verify <slug>`.

Useful URL parameters: `?region=<slug>`, `?aois=` (no hand-built hero area), `?fly=` (start flying).

## Building data

The build tools are Python plus the PDAL command-line tool (lidar) and, for tree assets, Blender.

```sh
sh tools/setup.sh                                   # creates tools/.venv from tools/requirements.txt
tools/.venv/bin/python -I tools/region.py plan pax       # what data exists there, and the cost
tools/.venv/bin/python -I tools/region.py build pax      # fetch, bake, seal; resumable (re-run after a stop)
tools/.venv/bin/python -I tools/region.py validate pax   # heights vs NGS survey marks, seams, resolution, size
```

Regions are defined in `tools/regions.json` (name, centre, radius up to 5.64 mi = 100 sq mi). A build
downloads about 1.3 GB (imagery and elevation compressed server-side, cached in `cache/sources/` and shared
between overlapping regions), streams lidar, and bakes `regions/<slug>/`; see `tools/rb/` and WORKPLAN.md
Phase 2 for the stages and their measured times.

Network access happens only in the build tools; the sim itself is offline (a Content-Security-Policy
blocks every outside request).

## Layout

| Path | What |
|---|---|
| `src/` | the sim: renderer, terrain and region streaming, trees, buildings, cockpit, flight model (`src/sim/`) |
| `src/shaders/` | WGSL shaders |
| `public/aircraft/` | the exported F/A-18C model |
| `public/assets/` | shared assets for every region: procedural trees, CC0 ground textures (`assets.json` has hashes and sources) |
| `tools/` | data pipeline (`region.py` and the region builder `rb/`, plus `webtiles.py`, `lidar_tiles.py`, `veg_tiles.py`, `buildings_tiles.py`, `airfields.py`), measurement harness (`shots.py`, `metrics.py`), flight test cards |
| `reference/` | reference photo ledgers and shot lists; cockpit reference images with their licences |
| `baselines/` | saved measurement runs that later work is compared against |

## Licences of included material

- Cockpit reference images: public domain or Creative Commons; author, source and licence of each are in
  `reference/cockpit_images/ledger.csv`.
- Ground textures: ambientCG, CC0. Trees, vehicles, boats, piers and airfield models: made by the Blender scripts in `tools/blender/` (the older trees by `tools/make_trees.py`).
- Region data built by the tools is public domain (USGS, USDA, FAA, US Census); the sources are listed in
  each region's `manifest.json`. NAIP imagery is fetched through Microsoft's Planetary Computer (a host;
  the licensor is USDA FSA), the rest from USGS, FAA and Census services.
