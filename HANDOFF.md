# Hand-off prompt: start Phase 5B (buildings)

Paste everything below the line into a fresh Claude Code session opened in this folder.

---

You're picking up a WebGPU F/A-18C flight sim that runs in the browser over terrain baked from public US data
(repo: this folder; GitHub `jtracy00/flightsim`, public). The jet lives in a separate repo (f18); don't touch it
here.

**Read first, in this order:**
1. `WORKPLAN.md` → "Open threads (read this first in a new session)". These are loose ends carried between
   sessions. Keep that list current: strike items you finish, add any you leave.
2. `WORKPLAN.md` → "Phase 5B: Buildings: every roof shape, suburb to downtown". That's the job now.
3. `WORKPLAN.md` 4.7 and 4.8, to see how the forest was brought up to the photo. The buildings should follow
   the same method:
   - a measurement tool;
   - photo-matched sun;
   - numbers per cause;
   - a blind A/B page;
   - results tables written into the plan.
4. `GOALS.md` for the quality bar ("can't tell it apart from the photo at that range").

**Where things stand (2026-12-18):**
- Trees are done to the current bar.
  - Lidar-placed crowns with ellipse outlines.
  - One leaf hue for all species.
  - Far trees calibrated to the photo's forest brightness: per-LOD gains `lodGain`, and `canopyShadow` in
    `src/shaders/trees.wgsl`.
  - The terrain shades forest by view and sun past the instances (`CAN_C0..C2` in `src/shaders/world.wgsl`), so
    the hand-over is invisible (ΔE 1.5).
  - Tree heights were checked against a 2024 USGS lidar tile: right, slightly short.
- Buildings are the weak spot: the user finds them cartoonish next to the trees.
  - Today: `tools/buildings_tiles.py` writes records from lidar and NAIP (rectangle or polygon footprint, eave
    and ridge, gable or flat).
  - `src/buildings_worker.ts` builds the geometry and `src/shaders/meshes.wgsl` shades it.
  - Phase 5B lists why they look cartoonish and what to build.
- Test regions for 5B:
  - R1 pax (`regions/pax`, built), the suburb and base around NAS Patuxent River;
  - R5 Lower Manhattan, **not built yet**. USGS lidar there is 2013 (`NY_CMPG_2013`). Newer NYC data exists
    (2017 lidar, NYC footprints with heights), but its licence must be checked. **Ask the user before using
    anything that isn't public domain.**
- Both lidar scripts cap heights at 80 m (`tools/lidar_tiles.py` `HeightAboveGround[-1:80]`,
  `tools/buildings_tiles.py` `nd > 80`). Lift this before building NYC.

**Suggested first steps:**
1. 5B.0: a short survey of roof reconstruction from lidar (3DBAG/roofer, CityGML LoD2, MSFS and X-Plane
   buildings). Write the chosen method per step into 5B.
2. 5B.1: run `tools/region.py plan` for a ~3 km Lower Manhattan region (add it to `tools/regions.json`). Check
   data and licences, then build it. Add building shot sets for pax and NYC with `tools/shots.py`. Gather
   public-domain reference photos (DVIDS for NAS Patuxent River; Library of Congress HABS/HAER and NARA), and
   record each in the ledger.
3. Make a baseline review sheet of today's buildings at 8, 30, 150 and 400 m in both regions, and show the user
   before changing anything.
4. Then 5B.2 (footprints, parts, heights, LAZ reader, newest lidar per tile) and 5B.3 (roof planes and forms).

**How to run and measure:**
- Dev server: preview config "flightsim" (`.claude/launch.json`, port 5173). Sim page:
  `http://localhost:5173/?region=pax`.
- In the page:
  - `sim.sheet(tag, shotNames)` captures shots into `renders/<tag>/` with `shots.json`. Set
    `sim.settings.size = [1280, 800]` for repeatable sizes.
  - `sim.SHOTS` holds the shot list; you can add probe shots to it at runtime.
  - `sim.world.setDebug(3)` shows the material masks.
  - `sim.scatter.visible = false` hides trees.
  - `sim.scatter.trees.setLodGain([...])` changes LOD brightness live.
- JS calls in the browser time out after ~45 s: start long sheets asynchronously and wait with sleeps.
- `tools/metrics.py topdown <region> renders/<tag> [--ab N]` runs the top-down forest metrics and cuts blind
  pairs for `ab.html?tag=<tag>`; adapt it for buildings.
- Frame time: use requestAnimationFrame medians at 1280 x 800 with the window in front, not `sim.perf` (which
  reads 33 ms when unfocused). Check `ps` first: Spotlight or `mobileassetd` load skews the numbers.
- Python: `tools/.venv/bin/python -I`. Region tools: `tools/region.py` (`plan`, `build`, `verify`, `seal`,
  `mask-pyramid`, `seal-assets`).

**Rules the user has set (keep them):**
- Public domain / CC0 data only for anything shipped (no OSM, Overture or FEMA USA Structures). Build-time
  downloads of PD/CC0 data are pre-approved. Use a generic User-Agent (e.g. `tree-reference-fetch/1.0`), never
  personal details.
- Commit locally as you go. Push only when asked, or when a phase is complete. End commit messages with the
  Co-Authored-By line the session gives you.
- Never delete old region folders: rename them (e.g. `pax_v1`). Ask before permanently deleting any data.
- Never commit reference photos (`reference/regions/photos/`, `reference/trees/photos/` are git-ignored) or
  `reference/cockpit_images/user_supplied/`.
- Don't commit others' untracked files: `reference/labels/pax/dense_-2597_-2597.json`,
  `reference/regions/shots/pax_north/`, `reference/regions/shots/pax_north_v1/`,
  `reference/labels/pax/ab_t47_base.json`.
- Captures keep the cockpit (never `?pit=0`).
- Don't couple `src/sim` with rendering. The renderer will later be driven by an external pose.
- Don't toggle system settings (Wi-Fi, Spotlight). Stop only processes you started.
- When idle, leave the browser tab off region pages (e.g. `/regions/none.json`).
- UI work follows the ui-design-principles skill.
- Show renders every iteration: before and after, photo-matched where possible. Write measured results and
  anything left undone into WORKPLAN.md.
