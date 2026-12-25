# Work plan: any-region photoreal terrain, real trees, portable app, visuals/physics split

Written 2026-12-14. Companion to GOALS.md (method, quality bar) and PLAN.md (original platform plan).
Where this file conflicts with PLAN.md on terrain coverage, this file wins: the product is now a
**region** (any US location, area up to 100 sq mi) baked at full source resolution, not a 650 km world
with low-res rings around one hero airfield.

Every work item below has the same three parts:
- **Do**: what gets built or changed.
- **Validate**: how we check it (a script, a render, a measurement), so anyone can re-run it.
- **Done when**: pass/fail criteria. A number where one can be measured; a side-by-side with a real photo
  where the quality bar is visual (GOALS.md: "can't tell it apart from the photo at that range").

Items marked **(gate)** block the next phase.

*Revised 2026-12-16 after Phase 2 (your review):* no quality tiers inside a region; size comes from a
compact region format instead (new 3.0); trees move up to start right after it, with a far-field forest
item (4.8) and research notes (5.0); Phase 6 widens to every cultural feature, checked feature by feature
against photos like the trees.

---

## Contents
0. Measurement harness and baseline
1. Portable, self-contained toolchain
2. Region builder: data
3. Compact region format, then terrain rendering at full resolution
4. Trees placed from lidar
5. Realistic tree assets built in Blender
5B. Buildings: every roof shape, suburb to downtown (built; closed 2026-12-19 with deferrals)
11. Fast builds: a region in minutes (closed 2026-12-19 with deferrals; numbered 11 to keep 6-10 as they are)
6. Cultural features up close (roads, buildings, water, fields, power lines, towers, fences, cars)
6B. More biomes: urban, desert, mountain, wetland (added 2026-12-18)
12. Review of everything so far: frame rate, storage, build speed (added 2026-12-21; next up)
7. Acceptance across biomes and conditions
8. Packaging and machine-to-machine
9. Visuals/physics split (design now, build later)
10. Order, effort and risks
15. The photo's own shadows taken out (paused 2026-12-23)
16. Weather, sky and light (built 2026-12-23)
17. Night: ground lights (built)
18. Seasons (built 2026-12-23)
19. Realism pass: rain, vehicles, airfield models, trees, clouds (built 2026-12-24)
20. Closer to real photographs (built 2026-12-25)
21. Smooth in real play (built 2026-12-25)

---

## Open threads (read this first in a new session)

- **Phase 21 (smooth in real play)** (2026-12-25): 1.05-1.4 times the frame rate at full size, 1.25-1.9 times in the smooth setting (key O). Smooth is the default (Jay's choice). Open: low flight over forest and 300 m over Manhattan still miss 60 fps; street views only partly won back (21.6).
- **Phase 20 (closer to real photographs) is built** (2026-12-25): light and tone, city streets and facades, photo shadows and cars, trees, moving traffic, harbor ships.
  What is left is ranked in 20.8.
- **Phase 19 (realism pass) is built** (2026-12-24): rain that mirrors the scene, Blender vehicles, boats and parked aircraft, street and ramp lamps,
  trees with true-size leaves, storm undersides and dusk. Results per step in 19.1-19.6; what is left is ranked in 19.6.
  Marina, shoreline and piers at pax: 19.7, 19.8. New York harbor: 19.9. Statue of Liberty: 19.10.
- **Phase 18 (seasons) is built** (2026-12-23). Left over: snow on cars and masts, winter frame time (18.1: the ground seen through bare trees is what is left), an eye-level spring photo.
Loose ends, so none gets lost between sessions. Each says where it lives now. Strike items when done.

**Where we are (2026-12-23)**
- **Phases 12 and 13 are done.** 12: 56-60 fps, regions 2-5x smaller at 0.3 m, common-sense buildings and trees checked on every build, East
  Coast ~0.55 TB. 13: no pop-in, streets with sidewalks, more cars and boats, wave-spectrum water, satellite-true colour, clouds, long
  bridges, stucco Arizona. 14: close-up ground.
  **Next: the ranked list in 13.13, then the parked list below, 6B.2 (urban trees), 6B.4 (mountain, wetland).**
- **Phases 16 (weather, sky) and 17 (night lights) are built and matched to photos**; see their "Still wrong" lists. 18 (seasons) is built.
  15 (photo shadows) is finished in 20.3.
- A region is flown from `pack.bin` + `pack.json`. The working tiles live in `cache/<region>/tiles/` (links in the region folder): a rebuild
  needs them, flying doesn't. `region.py build <slug> --stale` re-runs what the code or an earlier stage made old. If a stage after `pack` was
  forced, the sim reads the loose tiles (water streaks) until the region is packed again.
- Page switches: `?cpages=N` (photo cache; default 1280, use 896 on the 8 GB Mac beside other work), `?clouds=0..1`, `?weather=clear|fair|highs|towering|broken|overcast|rain|storm|snow|fog`, `?sunaz=`, `?sunel=`,
  `?cloudres=1` (a cloud ray per pixel, for a stronger machine; default 2), `?forest=`, `?grass=0..3` (3D grass
  reach and density; default 1, 0 = off).
- Without true colour yet: `fallon_dev`, `knhk`, `pax_north` (not rebuilt; fallon_dev has no `_veg` lidar tiles and would switch to a 2019 0.6 m photo).
- Seen, not fixed: most real driveway cars in Arizona are missed (they stay in the photo); unmatched cars leave white smears in lots; pax
  outlines sit slightly inside the eaves; a leaned roof's print stays on the street beside it in nyc; a few small "buildings" in Prospect Park's
  woods near (3840, -4190); barges typed as midrise wear windows; the Gowanus viaduct is short; some frames
  of 31-35 ms (p95) at pax region_1500m, forest_150m, forest_canopy_60m, water_300m.
- Parked: Fallon's missing shrubs, then the R4 and R6 builds.
- 6B.0 (western conifers) is done except two Boulder 1500 m near-misses (crown +21.6 %, gap -0.094; open question: score 1500 m without
  aerial perspective, since NAIP has none?).
- Licences: Phase 5's tree reference photos include CC BY-SA / CC BY images (ledger in reference/trees/photos);
  the 6B.0 ones are PD/CC0 only. Decide whether to replace the older ones (PD/CC0-only rule).
- Phases 0-6 and 11 are closed (6 on 2026-12-19, results under Phase 6). 11 is closed with its deferrals below:
  its targets aren't met on this M1, and the gap is measured (see 11's Results). Build small areas first (`pax_dev`, 2 sq mi, cold in
  8 min; `--area` look-dev runs in seconds) and expand once a stage is right.
- Snapshot gallery: `renders/snapshots/` (52 pictures: pax, boulder, nyc; terrain, weather, vehicles, ramp, night, jet orbits, wingtip vapour,
  cockpit, sunset). Refresh each round: `tools/snapshots.py clean`, then `sim.snapshots()` on each region's page
  and again with `&fly=approach` (pax and nyc once more with `&shots=night`; on pax with `&shots=p19` also `sim.snapshots([...])` for the
  rain, vehicle, ramp, tree and storm pictures by name), all with `&cpages=896`, then `tools/snapshots.py index`. The gallery is committed
  (rest of `renders/` ignored). Captures now hold the jet still and wait until everything has loaded.
- Imagery cache: when a view wants more colour pages than the cache holds, the detail distance shrinks to what fits (`World.fitCache`,
  `stats.detailFit`; 1 = full). The spare pages hold what lies ahead (`World.ring`).
- Keep `renders/` to the gallery and pending A/B folders; test renders go to the scratchpad.
- Untracked files that aren't Claude's; never commit them: `reference/labels/pax/dense_-2597_-2597.json`,
  `reference/regions/shots/pax_north/`, `reference/regions/shots/pax_north_v1/`,
  `reference/labels/pax/ab_t47_base.json`.

**Your turn (doesn't block the next phase)**
- Blind A/B at 400 m nadir (5B.8 gate: photo picked 75 % or less): never judged; its folders b8_nyc and b8_pax were deleted on 2026-12-24, so it needs new ones.
  The forest A/B folders (t48, t49) were cleared with the old renders; `tools/metrics.py topdown pax <tag> --ab 24`
  makes new ones.
- Labels: `bldg_label.html?region=pax` (16 of 100 roofs done) and `?region=nyc` (none yet), then
  `tools/bldg_labels.py <r> --score` (5B.2, 5B.3).

**Rebuilds done with Phase 11** (old folders kept as `regions/pax_pre11` and `regions/nyc_pre11`)
- Done: pax imagery with the yard water veto, pax `forest_type`, NYC buildings and trees with the 5B.2 outline fix.
  Snapshot gallery refreshed (before set kept in the session scratchpad only): pax and Boulder terrain views
  unchanged (mean |Δ| ≤ 0.2); NYC street views changed a lot: the outline fix gives new parts, so many facades
  were reassigned, e.g. the brick walk-ups in `row_street_15m` are now glass curtain walls. **Check this in
  Phase 6.2 / 5B.4**: brick rows read more like the photos; facade choice should not hang on part ids.
  Jet orbit views differ run to run (open-loop approach restart), so they say nothing about the regions.
- Waiting: pax 2024 lidar, 4 of 86 tiles done this round (log `cache/builds/pax_laz2024.log`). Stopped on
  2026-12-19: one PDAL process reaches ~10 GB on these 0.5 m tiles, so it swaps the 8 GB machine even at 1 job.
  Run `cache/builds/pax_lidar2024_overnight.sh` when the machine is free (resumable; ~10-20 min a tile, so a
  night or two); it then rebuilds pax buildings, trees and finalize. The 2014 products it replaces were deleted
  (re-streamable from EPT if a tile fails).
  Parked (not needed to fly: `regions/pax` still holds the buildings and trees made from 2014). Until it runs,
  the ~86 tiles waiting for 2024 have no lidar products in `cache/pax/lidar`; before rebuilding pax buildings
  or trees, refill them from the 2014 EPT (`tools/lidar_tiles.py pax`, no `--laz`; ~15 min, network-bound). Faster option: fetch the LAZ files over many connections and
  process tiles in 640 m pieces (a quarter of the memory).

- Phase 6.6 blind sort: `renders/blind_water/sheet.jpg` (the five `p6_water` `*_400m` shots, shuffled A-E,
  rendered 2026-12-20); write a guess for each, then open `key.txt`. My own read: the river and bay shots are
  both open water at 400 m and may not be separable from each other.

**Deferred from Phase 6 (cultural features)**
- Ground under bridge decks shows the photo's deck (asphalt) and stretched texture on the DEM's cut; needs an
  under-deck mask (soil, riprap or the stream).
- Pond emergent vegetation renders grey-purple; lake beds show the orthophoto's tile seams through the water.
- Fences (1 m lidar lines) aren't modelled; moving traffic; light poles, signs, docks (6.5 "where the data
  has them").
- NYC rooftop antennas: DOF heights vs lidar differ by a median 9.2 m (DOF locations or AGL convention);
  drawn at the DOF height.
- Boulder's rejected tree variant `t_a/` moved out of the region to `cache/boulder/rejected/t_a` (1.4 MB;
  it broke the seal).

**Deferred from Phase 11 (fast builds; take up when build time blocks something)**
- Targets not met on this M1 / 11.8 MB/s line: 10 sq mi needs ~6 700 CPU-s (~19 min) and ~9 GB of downloads.
  The biggest costs left: imagery bake (CPU; pax 17-31 min), lidar bytes (100-180 MB per 1280 m tile), buildings
  and trees (~4-5 min each for pax).
- Levers not tried: coarse imagery levels made from the finished fine level (11.3); trees made at load time on the
  GPU from the CHM (11.4); lidar products on one national grid shared between regions (11.2); a coarser EPT read
  beyond the hero radius (11.1; needs a visual check: it changes trees and roofs out there); terrain over the hero
  radius first (94 s for pax before the centre pass starts).
- In a cold build the imagery's water veto sees roads but not buildings (buildings need the imagery's colour
  raster), so a cold build and a later imagery rebuild differ on yard-water pixels.
- USGS servers cache answers: a repeat of a "cold" build downloads much faster (fetch_far 219 s → 3 s). Time
  cold downloads on a region not fetched before.
- Detail reach is new: regions built before keep their old trees and buildings in the corner tiles outside the
  circle + skirt until rebuilt with `"detail_m": "square"` or cleaned.

**Deferred to Phase 6B (mountain biome): western conifers** (taken up in 6B.0; results there)
- 4.7 on Boulder, measured 2026-12-19 (forest at -1152, -108 after a shots.py CHM fix): gap fraction passes, crown
  radius fails (+63 % at 400 m, +80 % at 1500 m), R/G fails (-0.13). Cause: no conical conifer model. The library's
  pines are flat-topped loblolly, and Boulder's forest is 99.5 % conifer (ponderosa, Douglas fir) per LANDFIRE.
- Built and kept, opt-in: `tools/rb/forest_type.py` (LANDFIRE EVT, public domain, 30 m conifer/hardwood/mixed;
  a build stage before trees) and `?ftype=1` in the sim (conifer stands drawn as pines, tints follow the region's
  forest hue; `&conif=cedar` tries the cedar cone). Off by default: with the loblolly models it looked worse.
  Tested and rejected: narrowing crowns (fixes size, breaks gap fraction), detector variant `a` (no change).
- Needs: a ponderosa / Douglas fir model in the Blender tree generator (Phase 5 tooling), then turn `ftype` on.
- Also here: the far-canopy fit (`CAN_C0..C2`, world.wgsl) is fitted on pax only, under a 34° sun.

**Deferred to a performance pass (with 5B.7's LODs; schedule when frame rate blocks something)**
- Trees, GPU throughput (`busy_ms`, pax, 1280 x 800): forest_canopy_60m 24.6 ms (target 22.2), region_1500m
  17.7 ms (target 16.7); forest_150m passes. Tree shadows cost ~2.6-3.7 ms. Next idea: no tree shadow casting at
  high altitude (the photo already carries the shadows).
- 5B.7: building LODs, instanced modules, Hi-Z occlusion, per-pass budgets. Manhattan at 300 m already 60 fps.
- Measure on a quiet machine (Spotlight `mds` and big downloads inflate timings).

**Deferred to Phase 6.2 (buildings up close)**
- 5B.3: dormers, sawtooth, spires and crowns, chimneys, solar panels; roof form beyond 43.8 % needs your labels.
- 5B.4: Maryland suburb references, stoops, Blender kit, texture compression.
- 5B.5: lean correction for tall roofs; NYC roof ΔE (5.2, 6.5) and the bright pax core (11.9).
- 5B.6: street luminance now 0.80 (row street) and 0.69 (street + canyon) of the photos; target within 15 %.
  Canyon light from the real opposite building is in (sky visibility, facade bounce, ground fill).

**Deferred to Phase 7 (acceptance)**
- 4.8 slow-climb video check (frame ΔE < 2 where trees hand over to the ground).
- 2.4 hand checks (30 trees, 20 building heights), 2.5 mask confusion matrix, 2.7 precision/recall vs traced
  footprints (with 5B.2's labels).
- Pine plantation fill from the CHM; crown outlines from watershed polygons; lower crown base for edge trees.

**Fixed this session (2026-12-19)**
- Approach start fell out of the sky above ~1000 m (trim diverged): solved at the on-speed AoA. The hero region's
  buildings didn't draw since 5B.4 (shader bindings): fixed. Chunked tree culling, canyon light, NYC yard water,
  street trees off roadways, zoom-aware tree reach, LOD1 gain by view angle, understory hue limit.

---

## Fixed definitions

- **Region**: a circle of radius r around (lat, lon), area <= 100 sq mi, so r <= 5.64 mi (9.08 km).
  Baked as the bounding square plus a 1 km skirt, so a 100 sq mi region is about a 20 x 20 km square
  (about 400 km² of data).
- **Surroundings**: everything outside the region, out to the visible horizon (about 150 km from 10 km
  altitude). Coarse data only (10 m elevation, 10–20 m imagery), so the world doesn't end at the edge.
- **Test regions** (acceptance suite, chosen to cover different cases):
  | Id | Place | Why |
  |---|---|---|
  | R1 | NAS Patuxent River, MD (KNHK) | coast, eastern forest, base, existing references |
  | R2 | a Front Range site near Boulder, CO | mountains, conifers, steep 1 m DEM |
  | R3 | a central Iowa farm county | fields, shelterbelts, flat, sparse trees |
  | R4 | Luke AFB / west Phoenix, AZ | desert, urban grid, palms, little lidar canopy |
  | R5 | Lower Manhattan, NY (changed 2026-12-18 from "e.g. Baltimore") | towers, setbacks, street canyons, water towers; the buildings test (5B) |
- **Reference machine**: the 8 GB M1 MacBook Air (GOALS.md). All performance targets are measured there,
  with the window in front (background tabs throttle).
- **Licences**: public domain (USGS, USDA, FAA, Census, EPA) or CC0 (ambientCG, Poly Haven) only.
  CC BY, ODbL (OpenStreetMap) and commercial sources stay out unless you decide otherwise.
  Every downloaded source goes into the region manifest with URL, date and licence.

---

## Phase 0: Measurement harness and baseline (gate)

Status 2026-12-14: Phase 0 done (0.3 for R1 only; R2 references after the R2 choice). Baseline: `baselines/2026-12-14_knhk/`.

Without numbers, "looks better" can't be checked. This phase makes every later criterion measurable.

### 0.1 Region-relative shot list
- **Do**: move `SHOTS` out of `src/world_main.ts` into a shot spec that is defined relative to the
  region rather than hard-coded KNHK coordinates. Each shot is a camera height above ground (2 m, 8 m,
  60 m, 150 m, 300 m, 1500 m, 5000 m), a pitch, a target type (forest, field, road, building, water,
  runway) and a time of day. The builder (2.10) picks targets of each type in each region from its own
  masks.
- **Validate**: `sim.sheet("baseline")` runs the same list in R1 and in a second baked region with no code
  changes.
- **Done when**: one call produces a full contact sheet for any baked region, and two runs give the same
  measurements (fixed sun, size and animation time; streaming fully settled before each capture).
  *Revised 2026-12-14:* "pixel-identical" was too strict: dense-tree views differ by sub-pixel leaf sparkle
  between runs (tree draw order), so the test is metric repeatability: every metric of 0.2 within 0.5%
  between two runs, and pixel-identical for shots without dense trees.
- **Status (2026-12-14): built.** `tools/shots.py <world> [--set --centre --radius] --review` picks targets
  (forest interior and edge, field, road, lot, house, commercial, shore, runway, suburb) from the world's own
  masks, lidar and building records and writes 23 cameras to `reference/regions/shots/<region>/<set>.json`
  plus `renders/targets_<set>.jpg` to check the picks on the imagery. In the sim: `?shots=<set>` or
  `sim.useShots(set)`, then `sim.sheet(tag)` writes `renders/<tag>/<shot>.png`, `renders/<tag>/shots.json`
  and a half-size grid `renders/sheet_<tag>.png`. Two KNHK areas (`region` at the base, `north` around
  Solomons) found all 10 target types, all correct on the imagery, with no code changes between them.
  Repeatability: 10–15 of 23 shots pixel-identical between runs, the rest within 0.24% on every metric.
  The second-*world* test waits for Phase 2 (only knhk is baked).
  Findings on the way (they matter for Phases 2 and 4):
  - the imagery material mask calls rough grass and crop fields "forest" and dark ponds "asphalt"; the NDWI
    water mask misses dark ponds;
  - the 2014 lidar leaves buildings unclassified, so its "canopy" height includes roofs (a hangar reads 17 m);
  - the CHM's no-data means "no vegetation", not "no lidar": lidar coverage has to come from the nDSM;
  - open water has no lidar returns, a better water test than the imagery.
  The picker therefore uses lidar height x green imagery for forest and no-returns for water.

### 0.2 Image metrics tool
- **Do**: `tools/metrics.py render.png photo.png --crop ...` reports:
  luminance p5/p50/p95, R/G and B/G ratios, a radially averaged power spectrum (texture energy by
  feature size in metres, using the shot's ground sample distance), edge density, and for top-down
  forest crops the gap fraction and crown-size distribution (watershed on luminance).
- **Validate**: run it on two photos of the same scene (different exposures) and on photo vs a blurred
  copy of the photo.
- **Done when**: same-scene photos agree within 5% on all ratios; the blurred copy is clearly flagged
  (high-frequency energy down > 50%). *Revised 2026-12-14 (see status):* same-material numbers (`--class`)
  of two same-scene photos agree within 5% on B/G and contrast; R/G is allowed the measured ~10%, and a
  render counts as off only when it falls outside the spread of its reference photos.
- **Status (2026-12-14): built** as `tools/metrics.py` (`stats`, `compare`, `ortho`, `nadir`, `repeat`).
  On a 0.31 m NAIP forest patch: a 15% brighter copy changes only luma (R/G, B/G, spectrum, edges, forest
  texture identical); a 3 px blur drops fine detail by 99% and edges by 92%.
  Two-photo test (2026-12-14), two pairs taken seconds apart: whole-frame numbers fail (auto-exposure moved
  median luma 63%; clouds and the wing in frame moved R/G, B/G 7–9%). Added `--class veg|ground`, which
  measures one material only (foliage; or ground without sky, cloud, airframe): B/G within 1.6% and 3.8%,
  contrast within 7.7% and 1.5%, but R/G still 9% and 11%, which is real (one frame sunlit leaves, the other
  shade; phone white balance). So the tolerance is the spread between references, and every shot type gets
  2+ photos: `metrics.py refs renders/<tag> reference/regions/R1_photo_map.json` marks each number ok / LOW /
  HIGH against the photos' range widened by half its width (5% when there is one photo). Crown segmentation by luma watershed was tried and dropped (it splits 0.3 m
  NAIP crowns into 1.5 m leaf clumps at every setting); canopy texture is described by gap fraction,
  autocorrelation half-length, ACF ripple ("polka dots") and dominant feature size instead.

### 0.3 Reference photo set per test region
- **Do**: for each region and shot type, collect 3–5 public-domain or CC photos (viewed and measured only,
  not shipped; GOALS.md rule). Record source, view height and angle in `reference/regions/<id>.md`.
  The NAIP orthophoto itself is the reference for top-down shots.
- **Done when**: every shot in 0.1 has at least one reference in R1 and R2; the rest before Phase 7.
- **Status (2026-12-14): done for R1.** Top-down shots use the baked NAIP of the same footprint
  automatically (`metrics.py nadir`; alignment checked by overlay). 26 photos (Wikimedia Commons: 7 public
  domain, 1 CC0, 18 CC BY/BY-SA; 9 of them in St. Mary's or Calvert County) in the git-ignored
  `reference/regions/photos/`, licences in `reference/regions/photos_ledger.json` (tracked: metadata only);
  `reference/regions/R1_photo_map.json` (tracked, names only) maps 19 of 23 shots to 1–5 photos, and the 3
  top-down shots use NAIP. Missing: field_60m (no leaf-on low oblique over a field found), and second photos
  for house_eye, rwy_eye and rwy_final (their verdicts rest on one photo; the runway photos are asphalt
  GA strips, KNHK is concrete). R2 not started (needs the R2 choice, Phase 1).

### 0.4 Performance capture
- **Do**: `sim.perf(shot)` logs GPU ms per pass (terrain, trees, impostors, shadows, buildings, composite),
  CPU ms, resident tiles, GPU memory estimate, and JS heap, averaged over 300 frames.
- **Done when**: two runs agree within 5%.
- **Done when** *(revised 2026-12-14)*: frame interval p50 matches per shot (vsync steps aside) and GPU ms
  summed over the sheet agree within 5%; CPU ms and JS heap are reported but too noisy to gate on.
- **Status (2026-12-14): done.** `sim.perf(tag)` writes `renders/<tag>/perf.json` (frame interval p50/p95,
  CPU ms, GPU ms per pass, streamed counts, GPU MB from a wrapper on texture/buffer creation, JS heap). Two
  runs with the page visible (`baselines/2026-12-14_knhk/perf_a.json`, `perf_b.json`): identical content
  and GPU MB; frame p50 equal on 22/23 shots (one flips a vsync step); GPU ms 2.0% apart for the median shot,
  2.6% summed; CPU ms median 4% (1–2 ms values); JS heap 40 vs 19 MB (GC timing, not comparable). Per-pass
  GPU timestamps on Apple overlap, so use them relative to each other, not as a frame cost. Baseline speed:
  12 fps at 60–150 m over forest, 20 fps at 1500 m, 30 fps at eye level (Phase 3 targets: 45 and 60).

### 0.5 Baseline
- **Do**: capture R1 today: sheet, metrics against references, perf. Save under `baselines/` (tracked;
  `renders/` is git-ignored).
- **Done when**: committed numbers exist for every later "better than" claim.
- **Status (2026-12-14): done for images**, in `baselines/2026-12-14_knhk/` (README has the table). Perf
  numbers wait for 0.4. Headline: over forest at 400 m the render is 45% brighter, much greener (R/G 0.65 vs
  0.87), has 2.5x the gaps, and its texture is dominated by 13.6 m round crowns where the photo's is 2 m.

---

## Phase 1: Portable, self-contained toolchain (gate)

Before this phase the tools ran on `~/Documents/UE/pipeline/.venv` and read inputs from `~/Documents/UE/data`
(0.3 m inset, FAA CSV, hero AOI builds via `prep_web.py`). This phase removes every outside path.

### 1.1 Project Python environment
- **Do**: `tools/requirements.txt` with pinned versions (numpy, rasterio, pyproj, pdal or laspy, Pillow,
  scipy, scikit-image, requests), and `tools/setup.sh` that creates `tools/.venv` (uv or venv). All tool
  docstrings use `tools/.venv/bin/python`.
- **Validate**: fresh clone into an empty folder, run `tools/setup.sh`, then `tools/.venv/bin/python -I -c
  "import rasterio, pyproj, pdal"`.
- **Done when**: works on a clean clone; `grep -rn "Documents/UE" tools src` finds nothing.
- **Status (2026-12-15): done.** `tools/requirements.txt` pins the eight packages the tools import (numpy,
  scipy, pillow, rasterio, pyproj, shapely, requests, trimesh; scikit-image and laspy aren't used). Lidar uses
  the PDAL *CLI* (`pdal pipeline`), not the Python binding, so `setup.sh` checks for `pdal` on the PATH and
  for Blender (needed only for asset work). `sh tools/setup.sh` creates `tools/.venv` with uv if installed,
  else `python3.15 -m venv` + pip; `--check` only verifies. Clean-copy test: every non-ignored file copied
  into an empty folder, setup ran in 17 s (uv) and 36 s (pip, uv hidden from the PATH), all imports and
  `region.py` work. The two UE-only inputs were copied into the project's source cache with their hashes
  checked: `cache/sources/naip/knhk_hero_0.3m.tif` (+ its DOQQ catalog) and
  `cache/sources/faa/26_Nov_2026_APT_CSV.zip`. Every tool docstring now says `tools/.venv/bin/python`.
  `grep` still finds `Documents/UE` in `prep_web.py` and `compare.py` only: they exist to read UE builds and
  go with the AOIs (1.2).

### 1.2 Retire the UE-built hero AOIs
- **Do**: `knhk_hero`, `lexpark_2km`, `guntersville_island` (public/data, 322 MB) come from the UE
  pipeline. Their content (lidar trees, buildings, roads) gets rebuilt by the region builder (Phases 2
  and 4), then they're deleted along with `prep_web.py` and `compare.py`'s UE paths.
- **Validate**: R1 sheet with the old AOIs off vs on, before deletion.
- **Done when**: the region-built R1 is equal or better on every hero shot (metrics from 0.2), and nothing
  in `src` loads `/data/<aoi>`.
- **Status (2026-12-15): validated, not done; waits for Phase 4 (as planned).** What changed now:
  - The region carries its own content in the hero square too: `buildings_tiles.py` no longer skips the
    AOI rectangle (24 hero tiles rebuilt), and the runtime hides region buildings and forest only under an
    AOI that is actually loaded. So `?region=knhk&aois=` shows the region alone, `?aois=knhk_hero` (the
    default) shows today's look.
  - Shared assets no longer live under `/data/` (moved to `public/assets/`, 1.3), so the only `/data/`
    loads left in `src` are the AOI itself (`world_main.ts`, behind `aois`) and the old AOI viewer
    (`main.ts`, only with `?aoi=<name>`; a bare URL now opens `?region=knhk`).
  - Capture fix found on the way: a shot could pass the streaming check and still be grabbed before the
    forest was drawn (house_150m had tree shadows without trees). `sheet` now captures until two frames
    0.5 s apart agree (`stableCapture`).
  Validation (`baselines/2026-12-15_knhk_aoi_off/`): the AOI-off sheet, scored against the reference
  photos per material, is worse on 7 hero shots (all forest shots, road_eye, water_300m, rwy_eye), better
  on 3 (shore_30m, rwy_final, region_1500m), the same on 3. Top-down at 400 m the scatter is far too dark
  (luma p50 51 with a black floor, p5 9.5) with evenly spaced round crowns. The AOI's lidar-placed trees
  are better than the scatter from the air; Phase 4 (trees from lidar) has to beat them. So the AOIs,
  `prep_web.py` and `compare.py` stay until then; deletion needs your OK anyway (322 MB, not in git).
  With the AOI on, the migrated region renders as the Phase 0 baseline: 12 of 23 shots pixel-identical,
  worst metric change 1.3% (field_eye, horizon leaf sparkle: 0.14% of pixels).

### 1.3 Region folder format
- **Do**: one folder per region, everything the runtime needs and nothing else:
  ```
  regions/<slug>/
    manifest.json   format version, centre, radius, CRS, bounds, level range, per-layer stats,
                    sources (URL, acquisition date, licence), build tool version, sha256 per file
    h/ c/ m/ v/     height, colour, material, vegetation tiles (as today)
    t/              trees per tile (Phase 4)
    b/              buildings per tile
    roads/          road vectors per tile (Phase 6)
    airfield.json
    surround/       coarse horizon data
  ```
  Shared assets (tree library, ground textures) live in `public/assets/` with their own version.
- **Validate**: `tools/region.py verify <slug>` checks hashes, that every indexed tile exists, and that
  the manifest's format version matches the runtime's.
- **Done when**: the runtime loads `?region=<slug>` purely from the manifest; corrupt or missing files are
  reported by `verify`, not discovered as black tiles in flight.
- **Status (2026-12-15): done.** `tools/region.py` (library + CLI: `info`, `seal`, `verify`, `migrate`,
  `seal-assets`). Decisions:
  - Regions live in `regions/<slug>/` at the project root (git-ignored), not under `public/`, so a `vite
    build` never copies gigabytes into `dist/`; the dev server serves them at `/regions/` (vite.config.ts).
  - The manifest holds the grid, every layer's tile index (the old `world.json`, `index.json`,
    `v/veg.json` and `b/index.json` are folded in and gone), per-layer stats (files, bytes, finest level and
    its extent), sources with URL, date and licence, build info (tools git revision) and the hash of
    `files.sha256`. Per-file hashes sit in `files.sha256` next to it (51k lines; `shasum -a 256 -c` reads
    it), not inside the manifest the runtime downloads.
  - `seal` refuses a folder with files no layer indexes or indexed files that are missing, so "nothing
    else" is enforced. Build tools write their layer through `region.update_layer` and leave the manifest
    unsealed; the runtime warns on an unsealed manifest, `verify` fails it.
  - Shot lists are harness inputs, not region data: `reference/regions/shots/<slug>/<set>.json` (tracked),
    served in dev at `/__shots/`.
  - Shared assets moved to `public/assets/{trees,ground}` with `assets.json` (version 1, sha256 per file);
    `verify` checks them too.
  - The runtime's format version is `REGION_FORMAT` in `src/region.ts`; `verify` reads it from there.
  Migration: `public/world/knhk` moved (no copy) to `regions/knhk`: 50,904 files, 860 MB, sealed in 3 s,
  verify 3 s. Tests: a corrupted tile, a deleted tile and a stray file are each reported by `verify`
  (and pass again once restored); re-running `shots.py`, `airfields.py` and `veg_tiles.py` against the
  region reproduces every file byte for byte, and a full terrain re-bake from the cache
  (`webtiles.py knhk tiles --as=knhkbake`, 18.5 min) gives the same 47,794 height/colour/mask tiles and
  indexes, byte for byte (it also caught a crash in the new manifest write, now fixed); the sim loads `?region=knhk` with no console errors and no
  failed requests, and the AOI-on sheet matches the Phase 0 baseline (after the capture fix in 1.2).
  `?world=knhk` still works as an alias. Not done here: `t/`, `roads/`, `surround/` (Phases 2, 4, 6).

### 1.4 Offline at runtime
- **Validate**: `read_network_requests` during a 5-minute flight; and a run with Wi-Fi off.
- **Done when**: every request goes to the local server; nothing fails with the network off.
- **Status (2026-12-15): done except the Wi-Fi-off run, which needs you.** Enforced, not just checked:
  `index.html` has a Content-Security-Policy that only allows this origin (plus the dev server's
  websocket), so the browser refuses any outside fetch, image, font, script or worker; `main.ts` records
  every refusal and every resource from another host in `window.__offline = {blocked, foreign}` and logs
  it. Tested: a deliberate `fetch("https://example.com/")` was refused and recorded. Flight: from a bare
  URL (now the KNHK region with the AOI), a 25 km low pass at 150 m AGL corner to corner, then a pass at
  1,500 m, 19 minutes in all: about 3,200 requests, every one to `localhost:5173`, none failed,
  `__offline` empty. A Wi-Fi-off run wasn't done: switching the network off is a system setting and would
  have cut this session. To do it: turn Wi-Fi off, reload `http://localhost:5173/`, fly, and check
  `__offline` in the console (empty) and that no tile is missing.

---

## Phase 2: Region builder: data

One command: `tools/.venv/bin/python tools/region.py build --name pax --lat 38.286 --lon -76.412
--radius-mi 5.6`. Stages are **plan → fetch → bake → verify**, each resumable. Downloads are cached by
source tile in a shared cache (`cache/sources/`), so a second region that overlaps the first reuses them.

### 2.1 Plan stage: data discovery
- **Do**: before downloading anything, query what exists for the region and print a plan:
  newest NAIP year and its resolution (0.3 or 0.6 m), 3DEP DEM resolution (1 m, else 1/3 arc-second),
  3DEP lidar projects (EPT) covering it with years and point density, FAA airports, EPA Level III/IV
  ecoregion (picks the tree species palette), estimated download size, disk size and build time.
  Pick the UTM zone from the longitude (NAD83(2011)); refuse regions whose box straddles a zone edge
  until 2.9 handles it.
- **Validate**: run `plan` for R1–R5.
- **Done when**: each plan matches a manual check on the USGS/USDA viewers (years, resolutions, lidar
  coverage) and takes under 30 s.
- **Status (2026-12-15): done.** `tools/region.py plan <slug|all>` (`tools/rb/discover.py`, regions in
  `tools/regions.json`): NAIP years/resolution/cover (Planetary Computer STAC), 1 m DEM tiles and projects (TNM),
  3DEP EPT lidar projects with year, density and cover (plus newer LAZ-only projects), FAA airports in and near the
  region (current NASR cycle), EPA L3/L4 ecoregion, TIGER counties, NGS survey marks, and a size/time estimate from
  measured rates. Writes `cache/builds/<slug>/plan.json`. R1–R5 plan in 4–11 s each (network). Spot-checked against
  the services: pax 2023 0.3 m NAIP, 1 m DEM from MD_4County_D24 (2024), Sandy 2014 lidar 5.6 pts/m²; boulder 2023
  0.3 m, DRCOG 2020 lidar 21.6 pts/m²; story 0.6 m (Iowa is flown at 0.6 m); luke 2023/2025 0.3 m; baltimore 2023
  0.3 m. Not done: a side-by-side check on the USGS/USDA web viewers by eye. Zone-straddling boxes are not refused
  yet (none of R1–R5 straddles; the box is projected into the centre's zone).

### 2.2 Imagery at native resolution everywhere in the region
- **Do**: fetch NAIP at its native resolution over the whole region (not 2.5 m). Evaluate two sources and
  keep the faster reliable one: the USGS TNM ImageServer (current, request-size limited) and NAIP
  cloud-optimised GeoTIFFs (free STAC catalogues). Keep NIR (needed for the masks). Mosaic
  quarter-quads, balance colour across seamlines (NAIP strips are flown on different days), dehaze as
  today.
- **Validate**: (a) ground sample distance of the baked finest level vs the source;
  (b) colour difference across every seamline: mean ΔE2000 in a 50 m band on each side;
  (c) visual: 1500 m and 300 m top-down shots over the worst seam.
- **Done when**: finest colour level is the source resolution (L13 = 0.31 m when NAIP is 0.3 m, L12 =
  0.625 m when 0.6 m) across 100% of the region; seam ΔE < 3; no visible seams at 300 m.
- **Status (2026-12-15): done for pax.** The download was the problem (the original plan fetched 20–38 GB of
  source GeoTIFFs per region, about an hour). Now each NAIP quarter-quad is cropped server-side onto our UTM tile
  grid and JPEG-compressed by Microsoft Planetary Computer's render API (same public-domain USDA imagery; Microsoft
  hosts it): 0.85–0.96 GB per region in 3.6–4 min with 16 requests in flight (the USGS NAIP ImageServer, also
  tested, managed ~1/5 of that). RGB at 0.3125 m, NIR at 0.625 m, in 625 m chunks cached per quad
  (`cache/sources/naip/pc/`), so overlapping regions share them. Selection: finest, then newest year among years
  covering ≥ 90 % of the best cover, gaps filled per cell from other years. Mosaic: feathered (40 m) nearest-
  centroid cutlines inside shrunk footprints; per-quad gains from overlaps (log least squares); per-band tone curves
  matched to the USGS 10 m surroundings (keeps the water rule and colour look calibrated, removes the edge step); haze
  field calibrated at 2.5 m (see below). Bake: level-10 blocks in 4 worker processes (~0.8 GB each), tiles L13→L10
  per block, L9–L5 composited from a 2.5 m raster inside the surroundings, WebP effort 2 (2.5× faster than 4 for
  4–5 % larger files). pax: 1,024 blocks in 21 min alone (35 min while lidar ran beside it).
  Validation (`region.py validate pax`): GSD: finest level 13 (0.3125 m) for 0.3 m imagery, 100 % of the box;
  seams on the same ground: cutlines ΔE2000 0.07 mean over 15,229 30 m cells (quads of one flight are cut from one
  state mosaic); region edge vs surroundings ΔE 2.2 mean (target < 3) before the 600 m blend. Found and fixed on the
  way: the year rule had picked 2021 0.6 m over 2023 0.3 m (cover tolerance); 2021's raw NIR made pavement read as
  water; the haze field measured on the 10 m ring was 2–3× too strong (greens went blue-grey).
  Not met yet: the 300 m look at full sharpness — the renderer draws imagery one level coarser than each patch,
  and patches far from the camera are coarse, so at 400 m the ground shows 1–2 m imagery although 0.3 m tiles
  exist. That is Phase 3.1 (uniform levels), not data.

### 2.3 Elevation
- **Do**: 3DEP 1 m DEM over the region (fallback 1/3 arc-second where 1 m is missing, recorded in the
  manifest); bathymetry clamped as today; height tiles down to 1 m spacing.
- **Validate**: (a) compare baked heights against 20 NGS survey benchmarks (public) in each region;
  (b) hillshade the baked tiles and diff against a hillshade of the source DEM; (c) 2 m and 8 m shots on
  a hillside and a road cut.
- **Done when**: benchmark error < 0.5 m RMS where 1 m DEM exists; no tile-edge cracks or steps in the
  hillshade; roads don't climb over culverts that aren't there.
- **Status (2026-12-15): done for pax.** 3DEP 1 m DEM through the 3DEPElevation ImageServer as LERC with a 1 cm
  tolerance (~0.43 bytes per sample; decoded by the `lerc` package), resampled to 1.25 m on an absolute UTM grid in
  5 km chunks (`cache/sources/3dep/`), 25 chunks in 78 s; the outer 600 m blends into the 10 m surroundings; height
  tiles to level 11 (1.25 m). Validation: NGS marks with NAVD 88 heights in the box, scored on marks with surveyed
  (not map-scaled) positions that sit on the ground: 70 marks, RMS 0.20 m, median 0.00 m, p95 0.26 m (all 132
  marks incl. map-scaled positions and piers: 0.93 m); boulder: 64 marks, RMS 0.40 m, median 0.00 m, p95 0.99 m
  (VERTCON-converted heights excluded too). Tile check: every corner sample of all 4,096 level-11 tiles
  against the source raster, max error 0.0157 m (the 1/64 m quantisation), 0 mismatches on shared tile edges. Not
  done: the 2 m / 8 m hillside shots. Fixed on the way: the u16 height coding (1/32 m around 0) only held
  ±1,024 m — Boulder was clipped ~640 m low, and even pax's surroundings (Appalachian ridges to 1,036 m) were cut;
  each region now picks the finest of 1/32–1/4 m that holds its whole range (pax 1/32, boulder 1/16 m) and the
  runtime reads it from the manifest (knhk keeps the old coding and its clipped far ridges). Known limit: negative
  heights are clamped to 0 (fine for R1–R5, wrong for Death Valley or the Salton Sea).

### 2.4 Lidar products
- **Do**: from the newest 3DEP EPT covering the region: CHM and nDSM at 0.5 m (1 m if density < 4 pts/m²),
  plus per-tree point statistics kept for Phase 4 (height percentiles per 1 m cell, to estimate crown
  base). Record the acquisition year. Parallelise across all cores. Projected: KNHK took 105 min for
  1,600 km² with 4 jobs, so about 25 min for a 400 km² region.
- **Validate**: CHM vs a hand check of 30 trees (lidar tree tops vs shadow length in NAIP at known sun
  angle); nDSM building heights vs 20 buildings of known height (public records, or counted floors ×
  3.2 m).
- **Done when**: tree-height error < 1.5 m RMS, building-height error < 1 m RMS; regions without lidar are
  flagged in the plan and fall back (4.6).
- **Status (2026-12-15): built for pax; the hand checks are open.** `lidar_tiles.py` now works on regions: per
  level-9 tile it picks the EPT project with full cover, then cover to 10 %, then year (flight year = the earliest
  year in the name); CHM at 0.5 m where the project has ≥ 4 pts/m² (else 1 m), nDSM at 1 m, and per-cell vegetation
  return statistics (count, mean, stdev of height above ground) for Phase 4. Dense projects are read only to
  ~5–9 pts/m²: PDAL reads down to the first octree depth at or finer than the requested spacing, so the
  depth is chosen from the project's ept.json (boulder: depth 10, 0.52 m spacing). pax: 156 land tiles
  (open water skipped; the land test was inverted — WebP drops an all-water alpha) from Sandy 2014 and Calvert
  2011, 42 min with the imagery bake running beside it. Not done: the 30-tree and 20-building hand checks; the
  newer LAZ-only projects (e.g. baltimore) are listed by the plan but not read yet. **Lidar is now the slow
  part of a build**: even capped, boulder's DRCOG 2020 tiles download ~170 MB each, ~1.3 tiles/min on this line,
  so ~3 h for the region; boulder was sealed with 15 of 256 lidar tiles (resume with `region.py build boulder`).

### 2.5 Masks at native resolution
- **Do**: water, material (asphalt/concrete/grass/soil/forest) and vegetation masks from NAIP at its
  native resolution (today: 2.5 m), lidar-assisted where lidar exists (low + flat + dark = asphalt,
  tall + green = canopy, low + green = grass).
- **Validate**: confusion matrix against 300 hand-labelled points per region (labelled from the 0.3 m photo).
- **Done when**: overall accuracy >= 90%, water >= 97%, asphalt vs concrete >= 85%.
- **Status (2026-12-15): native resolution done; accuracy not measured.** Water (alpha of the colour tiles) and the
  four material channels are classified at every level from 0.3 m (L13) to 2.5 m (L10); pax water share matches the
  Phase 1 world (40.0 % vs 40.6 % over the base) with pavement no longer read as water. Lidar-assisted classes and
  the 300-point confusion matrix are still to do.

### 2.6 Roads (vectors)
- **Do**: Census TIGER/Line roads (public domain): centrelines with road class; widths from class,
  refined against the asphalt mask. Used for markings (Phase 6), the building filter and keeping trees
  off roads.
- **Validate**: overlay on NAIP for 5 sample areas per region; measure centreline offset.
- **Done when**: median offset < 2 m, 95th percentile < 5 m; widths within 1 m on 90% of sampled segments.
- **Status (2026-12-15): centrelines done; offset and width checks open.** TIGER/Line 2025 roads per county
  (`tools/rb/roads.py`, pyshp), clipped per level-9 tile into `regions/<slug>/r/` with class and a typical width per
  MAF/TIGER class; manifest layer `roads` (the runtime ignores it until Phase 6). pax: 2,696 segments in 181 tiles,
  3 s. Width refinement against the asphalt mask and the 5-area overlay check are not done.

### 2.7 Buildings
- **Do**: the existing lidar detector, run on native-resolution NDVI (today 2.5 m) and the TIGER road
  filter; footprints regularised to right angles. Flag regions whose lidar is old (newer houses will be
  missing) in the manifest.
- **Validate**: precision/recall against 200 hand-traced footprints per region; IoU per matched building.
- **Done when**: precision >= 0.9, recall >= 0.85 (for buildings that exist in the lidar year), median IoU
  >= 0.75; no buildings on roads or in water.
- **Status (2026-12-15): runs on regions; accuracy not measured.** The detector now takes NDVI from the region's
  own 1.25 m RGBN (was 2.5 m). pax: 12,722 buildings in 156 tiles, 2 min. Not done: the TIGER road filter, the
  old-lidar flag in the manifest, and the precision/recall check against hand-traced footprints. Note pax lidar is
  2011/2014, so newer buildings are missing.

### 2.8 Airfields
- **Do**: fetch the current FAA NASR APT cycle at build time (no path to `~/Documents/UE`).
- **Done when**: every public paved runway in the region and surroundings is drawn with correct ends and
  width (spot-check 5 against the FAA diagram).
- **Status (2026-12-15): done.** The plan stage downloads the current NASR APT cycle (11/26/2026) from the FAA
  APRA API; `airfields.py` reads it (no UE path). pax: 65 paved runways at 46 airports within 120 km. The 5-runway
  diagram spot check is not done.

### 2.9 Surroundings
- **Do**: coarse height (10 m, then 30 m, then 90 m) and imagery (10 m, then 30 m) out to ~150 km, blended
  into the region over the 1 km skirt. Handle UTM zone edges here (the surroundings can be large).
- **Validate**: 1500 m and 5000 m shots looking out of the region; a flight across the region boundary.
- **Done when**: no visible line at the region edge from 1500 m; no height step > 0.5 m at the boundary;
  surroundings add < 300 MB.
- **Status (2026-12-15): done for pax; boulder shows a seam.** Heights at 160/40/10 m (LERC) out to ±164 km and imagery at 40/10 m (USGS
  NAIP ImageServer, the only part of a build still on that slower service: ~6 min with 6 requests in flight, run
  beside the other downloads) out to ±164 km; the region blends into them over 600 m. Zone edges are not handled
  (surroundings that cross a zone are projected into the centre's zone, which distorts slowly with distance).
  Boulder: the USGS service serves 2019 0.6 m imagery in Colorado, not 2023, so the surroundings are another year
  and season: edge step ΔE 6.3 (pax 2.2), and the tone curves pull the region toward 2019's look. Fix next: build
  the 10 m ring from the region's own flight through Planetary Computer (per-quad crops at 10 m).

### 2.10 Build, cache and verify (gate)
- **Do**: `region.py build` runs all stages, resumes after interruption, writes the manifest, picks the
  shot targets for 0.1, then runs `verify`.
- **Validate**: build R1 and R2 cold; kill the build mid-stage and resume; build an overlapping region.
- **Done when**:
  - cold build of a 100 sq mi region < 2 h on the reference machine (lidar dominates), warm rebuild
    (cache hit) < 10 min;
  - region folder < 2.5 GB at 0.3 m imagery (tightened by 3.0: no 0.6 m option);
  - a resumed build produces byte-identical output to an uninterrupted one;
  - the overlapping region downloads only the non-overlapping part.
- **Status (2026-12-16): R1 passes; R2 built without most of its lidar; not closed.**
  - `region.py build <slug>` runs plan → fetch (three downloads side by side) → terrain → imagery → lidar →
    vegetation → buildings → airfields → roads → finalize (seal + verify); stage records in
    `cache/builds/<slug>/state.json` (a stage is marked started before it runs, so a killed stage re-runs).
  - Cold build, pax (R1), stage by stage on this M1/8 GB: plan 3 s; downloads ~6 min side by side (imagery 4 min,
    elevation 2.6 min, surroundings imagery 6–9 min); terrain 5.3 min; imagery 21 min alone; lidar 42 min (with the
    imagery bake beside it; ~30 min alone); vegetation 7 s; buildings 2 min; airfields/roads 2 s; seal 28 s:
    **about 75 min, under the 2 h target**. Boulder (R2): same except lidar (~3 h at its density, see 2.4).
  - Size: pax 2.30 GB (passes < 2.5 GB). **Boulder 5.58 GB fails**: all textured land (pax is 40 % water); the
    0.3 m material masks alone are 2.7 GB. Options in the open questions.
  - Kill and resume: pax_north's imagery stage killed partway and re-run: all 70,744 colour and mask tiles and
    the index byte-identical to an uninterrupted bake. Found on the way: the runner kept an earlier run's "done"
    record for a killed stage (fixed), and a terrain re-run after the imagery bake replaced the region's coarse
    colour (fixed: heights only; `build.reindex_imagery` repairs a region).
  - Overlap: pax_north (12.8 km, 66 % inside pax) fetched 308 of 1,080 imagery requests (136 of 401 MB, = its
    34 % outside pax) and 4 of 12 elevation chunks. Not shared yet: lidar products and the coarse surroundings
    rings are per region (lidar tiles sit on each region's own grid).
  - Warm rebuild from cache: every download stage is a no-op (0–1 s); the bakes are local CPU (~30 min).

---

### 2.11 Carry-overs from the Phase 2 run (do with 3.0, since 3.0 rebuilds the regions anyway)
- Boulder edge seam (ΔE 6.3): build the 10 m surroundings ring from the region's own NAIP flights through
  the Planetary Computer instead of the USGS service's 2019 imagery.
- Dense lidar (~3 h for boulder): pick one of: a coarser read everywhere, full density only near the centre,
  or accept the time (decision 5 below). Then finish boulder's lidar and buildings.
- Hand checks still open: 30 trees and 20 buildings (2.4), the 300-point mask confusion matrix (2.5).
- **Done when**: pax and boulder rebuilt in the v2 format pass every 2.10 check, boulder's seam included.
- **Status (2026-12-16):** pax done (see 3.0). Boulder: 10 m ring now from the Planetary Computer, 221 NAIP
  quarter-quads, primary year first, 0 % USGS fill (73–81 s). Finding: neighbouring quarter-quads are cut from
  one statewide mosaic, so their overlaps are identical pixels (763 overlaps, median log ratio 0.000); per-quad
  gains do nothing and the cutline score passes by construction. The seams that remain are flight-date lines
  inside that mosaic (boulder: 21 Aug vs 19 Oct 2023). Lidar: full density within 1.5 km of the centre (a
  full-density tile takes ~18 min on this machine), capped beyond; it streams in the background and resumes
  where it stopped.
- **Boulder rebuilt in v2 (2026-12-17): 1.67 GB (was 5.58), passes every check, the edge seam included**:
  region-edge ΔE mean 1.8, p95 3.2–3.7 per side (was 6.3, failing); cutlines 0.08; heights RMS 0.40 m; bake
  85 min. The seam scan's top candidates are ridge shading, roads and suburb edges (no imagery joins). The tree
  fix shows here too: the v1 masks had put a forest on a sports field.
  **Not done: lidar.** 30 of 256 tiles; 226 failed on a network outage overnight and were restarted (they
  resume); ~6 h at 3 jobs. Then rerun `veg,buildings,finalize`.

## Phase 3: Compact region format, then terrain rendering at full resolution

### 3.0 Region format v2: smaller with no loss of resolution (gate)
Principle: **every metre of the region keeps the source's full resolution (0.3 m where NAIP has it).**
No 0.6 m option, no hero/ring split inside the region. The coarser levels (L12–L5) are the same pixels
averaged for distance, not a lower-quality product; only the surroundings outside the region (to
~150 km) are coarser, because full resolution there would be ~175 GB.
Measured 2026-12-16 (pax 2.30 GB, boulder 5.58 GB): the material masks take as many bytes as the colour
(pax: masks 1,107 MB, colour 1,056 MB, heights 112 MB). Steps, each measured before adoption:
- **Do**:
  1. *Masks*: the four material channels are smooth fields; the photo carries the sharp edges. Store them
     at 1.25 m (L11) and upsample in the shader, guided by the 0.3 m colour (joint-bilateral), or derive
     them in the shader from colour and height. Measured on 40 boulder L13 tiles: 4-channel WebP at 1.25 m
     = 9.5 % of today's bytes, a 1-byte class map at 1.25 m = 3.2 %.
  2. *Colour codec*: AVIF (every browser decodes it; we can also ship a WASM decoder for any codec, since the
     app serves its own files). Measured on 8 boulder NAIP crops at equal PSNR (38 dB): AVIF q60 = 72 % of
     WebP q82's bytes; JPEG XL q80 = 82 %. Choose by SSIMULACRA2/Butteraugli vs the source, not PSNR.
  3. *Stop paying for noise*: the source arrives as JPEG q90 from the Planetary Computer (its artefacts and
     sensor grain cost bits); test fetching lossless, light denoising before encode, and putting fine
     grain back with the detail layer (3.4).
  4. *Pyramid redundancy*: levels 12–10 are ~33 % on top of L13. Test a residual pyramid (each level stored
     as the difference from the upsampled coarser level) or a progressive codec whose first bytes are the
     coarse level.
  5. *Our own codec (experiment, time-boxed to 2 sessions)*: a learned image codec trained on NAIP itself
     (public domain, so unlimited training data), with its decoder in WGSL running on the GPU while
     streaming. Published learned codecs beat AVIF by ~20–30 % on general photos; a codec trained only on
     aerial imagery should do better. Adopt only if it beats step 2 by >= 30 % at equal SSIMULACRA2 and
     decodes a 256² tile in < 2 ms on the M1.
- **Validate**: `region.py validate --checks size,quality` reports bytes per layer and SSIMULACRA2 of each
  colour level against the source mosaic; decode time per tile in a browser worker; 8 m / 60 m / 400 m shots
  before vs after (0.2 metrics) must not change.
- **Done when**: pax <= 1.0 GB and boulder <= 2.5 GB with 0.3 m everywhere in the region; colour
  SSIMULACRA2 no worse than today's WebP q82; tile decode <= 4 ms in a worker; shot metrics within the
  repeatability of 0.2. (Steps 1–2 alone are expected to give pax ~0.95 GB and boulder ~2.2 GB.)
- **Status (2026-12-16): steps 1–2 built.** AVIF colour (q60 4:4:4, speed 8, one thread per worker) and masks at
  L11/L10 only, upsampled per page on the GPU guided by the colour (`src/shaders/mask_up.wgsl`). pax_north:
  976 → 413 MB (masks 440 → 40 MB, colour 469 → 382 MB: less than the 69 % measured on land crops, to look at on
  pax_dev); 13 shots unchanged in mean luminance (±0.5); browser decode 2.4 ms a tile (WebP 1.7). Bake is
  slower (AVIF encoding): pax_north imagery 34 min vs ~17. Steps 3–5 not started.
- **How we iterate from here**: look-dev and format work on `pax_dev` (D1, a 5 km square inside pax: suburb,
  forest, roads, commercial; full bake 7 min, imagery re-bake 4.5 min). Full regions (pax, boulder) are rebuilt
  only for gate checks, run in the background or overnight.
- **pax rebuilt in v2 (2026-12-16): 0.98 GB, passes every check** (was 2.6 GB): colour 725 MB, masks 125 MB,
  heights 112 MB; heights RMS 0.20 m; cutlines ΔE 0.07; imagery bake 69 min on a busy machine. Water-containing
  tiles now smooth the RGB under clear water before encoding (22 % fewer bytes on those tiles); pax was baked
  just before that change, so its next rebuild will be a little smaller again.
  Forest masks changed character with the 0.3 m classification: the v1 masks (classified at 2.5 m) called mown
  dark grass around the airfield forest and planted a forest on it; the v2 ones are right there but drew thin
  forest lines along shadowed edges, which became rows of trees. The tree stage now drops thin elongated forest
  (opened with a 7.5 m disc; removed pieces kept only if compact, i.e. lone trees). Phase 4's hand labels will
  measure this properly.

### 3.1 Uniform levels across the region
- **Do**: drop the ring/hero distinction in the runtime. Every point of the region streams to its finest
  level; the surroundings to theirs. Screen-space error drives level choice (texel ≈ pixel).
- **Validate**: debug overlay coloured by level and by texels per pixel, at 60 m, 300 m, 1500 m.
- **Done when**: everywhere in the region, texels per pixel <= 1.5 down to the source limit; no
  region of 2.5 m imagery at low altitude.
- **Status (2026-12-16): done for the median, not the tail.** Colour is now resolved at the patch's own level
  (was one coarser), patches are 32² cells (was 64²), the finest level is L14 (0.3 m colour stays at L13) and the
  page cache holds 512 colour pages. `sim.stats.texelsPerPx` reports it per frame. pax_north shots: median
  1.33–1.48 texels per pixel (was ~3); p95 2–3 on close shots; top-down zooms read 2.7–2.9, which is the
  source's 0.3 m. Detail measure (Laplacian) up 40–90 % across shots. Texture memory 583 MB.

### 3.2 Memory and streaming budget
- **Do**: LRU tile cache with a GPU budget; prefetch along the velocity vector; decode in workers.
  Evaluate GPU-compressed textures (BC7/ASTC via KTX2) vs WebP for memory and decode time.
- **Validate**: 10-minute scripted flight at 150 m AGL and 500 kt across the region; log stalls,
  resident memory and tile misses.
- **Done when**: GPU memory < 1.5 GB, no frame > 50 ms from streaming, < 1% of frames show a coarser
  level than wanted at 150 m AGL; first frame < 5 s after load on a warm disk.
- **Status (2026-12-16): built; the numbers wait for an idle machine.** The selection also runs from where the
  camera will be in 1.5 s and queues those tiles behind the visible ones; a request for a level two or more
  below what's loaded also asks for the wanted level directly (was one level at a time); 16 requests in flight
  (was 8). The flythrough reports `coarseFramePct` (frames where >10 % of patches wait on imagery). pax_north,
  150 m AGL, 250 m/s, with a bake and lidar running: 10.6 % → 4.3 % on one leg; a 7-leg, 5-minute run gave
  0.9–3.7 % per leg, 0.6–1.2 % of frames over 50 ms, GPU textures 583 MB. Not yet: the 10-minute run on an
  idle machine, workers for decode (`createImageBitmap` already decodes off the main thread), KTX2.

### 3.3 Level transitions and the eye-level seam
- **Do**: fix GOALS.md open item 1 (patches differing in material weights); geomorph height between
  levels; blend colour levels over a distance band instead of switching.
- **Validate**: frame-difference video of a slow descent and a slow pan; 2 m and 8 m shots straddling
  tile edges.
- **Done when**: no pop larger than ΔE 2 between consecutive frames; no visible tile edge at eye level.
- **Status (2026-12-16): colour blend built; the descent test waits.** Each patch blends its imagery toward
  the parent level's across the morph zone, matching the height geomorph, so the 2× texel step at a ring
  boundary is spread out instead of a line. On the pax_north shots it changes nothing visible (the ring-line
  measure moves by < 0.05): with mipmaps the step was already below what shows. Material weights per patch
  (GOALS open item 1) now come from one upsampled L11 source everywhere, which removes that cause of patch
  edges. The frame-difference descent needs an idle machine to be meaningful.

### 3.4 Close-range detail retuned for a sharper base
- **Do**: retune the detail-texture blend (ambientCG sets) so it only adds detail below the photo's
  resolution (now 0.3 m, not 2.5 m) and keeps the photo's colour.
- **Validate**: power spectrum (0.2) of 8 m and 60 m shots vs reference photos at the same distance.
- **Done when**: texture energy at 0.1–2 m feature sizes within 30% of the photos; median luminance within
  10%; asphalt p5/p95 spread within 20% of the measured lot (GOALS.md anchors: 64/113/149).
- **Status (2026-12-16): not started.** Do it on pax_dev with trees in (Phase 4/5), since forest and roadside
  views are where it shows; pax_north has no trees, so its eye-level shots read as bare ground.

### 3.5 Performance
- **Done when** (reference machine, 1440p window): >= 60 fps at 1500 m, >= 45 fps at 60–300 m over dense
  forest with trees on, terrain pass < 4 ms.
- **Status (2026-12-16): not measured.** Every perf number tonight was taken with a region bake and lidar
  running, so none counts. Run `sim.perf` on an idle machine before Phase 4.
- **Status (2026-12-18, 06:50 UTC): measured idle, targets not met.** pax, `sim.perf` (render fixed at 1280 x 800,
  devicePixelRatio 2, in the app's browser pane, page unfocused, so frame times snap to vsync steps):
  region_1500m p50 50 ms / p95 67 ms (20 fps); forest_top_1500m 33 / 35 ms; forest_150m 67 / 133 ms (15 fps);
  forest_canopy_60m 67 / 133 ms; forest_edge_8m 16.7 / 18.6 ms (60 fps); suburb_150m 65 / 69 ms. The trees are not
  the new cost: forest_150m with the old tree set, no understory and no edge treatment is also 67 ms p50
  (236k near instances vs 377k). GPU pass timings look unreliable here (composite 43-53 ms, pass totals above the
  frame time), so the next step is a run in a focused Chrome window at 1440p with the timestamp queries checked.
- **Status (2026-12-18, afternoon): terrain cost found and fixed; 1500 m target met, low level not yet.** Measured in
  the app's browser pane with the pane shown and the tab focused (rAF frame times, 1280 x 800, 4x MSAA, idle):
  - **Cause.** The terrain fragment shader cost ~28 ms at forest_150m even when it returned on its first line; a
    pipeline with a one-line flat shader cost nothing. The runway glyph tables (`SEG`, `GLY` in world.wgsl) were
    `var<private>` arrays, which Metal copies into every fragment thread's memory before the shader runs. Making
    them `const` (constant memory) removed it: terrain alone 45 -> 16.7 ms (the vsync floor). The other small
    function-scope arrays (terrain seg7 digits, tree billboard corners, water quad, touchdown-zone table) are `const`
    now too. Rule for new WGSL: lookup tables are `const`, never `var`/`var<private>`.
  - **Draw order.** Terrain draws last among the opaque world (after buildings and trees), so the depth test drops
    the ground under crowns and roofs before shading: a further 36 -> 28 ms at forest_150m.
  - **Exact skips.** Ground-material noise octaves that `oct()` already zeroes at a pixel footprint are not computed
    there (asphalt, concrete, grass, forest floor, other): same image, less work up close.
  - **After** (p50 / p95 ms): region_1500m 18.6 / 22.5 (54 fps, vsync-limited near 60); forest_top_1500m 18.2 / 21;
    forest_150m 27.8 / 32.3 (36 fps; was 65 / 71); forest_150m without shadows 21 / 24; forest_canopy_60m
    32.5 / 38.1 (31 fps); suburb_150m 23.1 / 27.4; forest_edge_8m 16.2 / 20.4; rwy_final 24.2 / 29.9.
  - **Still open.** The 45 fps (22 ms) target at 60-300 m over forest: trees and their shadow cascades are now the
    main cost (~7 ms of shadows at 150 m). Next: tree shadow casters by distance (impostors or none past cascade 1),
    and cascade update rates. Not yet run at 1440p on the reference machine.
  - **Tree shadows (same day).** At forest_150m the shadows cost ~6 ms: ~3 ms trees casting (cascades 0-1;
    terrain and buildings casting cost nothing measurable) and ~3 ms the 9-tap lookups while shading. The lookup is
    now 4 bilinear compare taps at +-0.5 texel (a 3-texel tent instead of 4): 27.4 -> 25.6 ms. Tried and dropped:
    discarding empty leaf-card fragments early (no change; flat-colour leaves save only ~3.5 ms, so leaf shading
    is not the bottleneck); staggering cascade 0 (would make the jet's own shadow lag); skipping far slots in
    the shadow culls (~0.3 ms).
  - **The remaining lever is the mesh LOD split** (`scatter.ts` lodScreen[0], crown radius as a fraction of half
    the screen height where LOD0 gives way to LOD1): 0.3 now; 0.45 gives forest_150m 24.1 ms and
    forest_canopy_60m 26.4; 0.6 gives 24.2 and 22.4. LOD1 crowns read slightly softer and darker, with fewer crisp
    sunlit clumps, so this is a look call, not taken yet. All-impostor near trees look visibly flat (rejected).
  - **0.45 chosen (2026-12-18).** With it (p50 / p95 ms): forest_150m 24.7 / 29 (40 fps), forest_canopy_60m
    25.4 / 29.4 (39 fps), region_1500m 17.9 / 21.2. The 45 fps low-level target is still ~3 ms away at 1280 x 800,
    and has not been run at 1440p on the reference machine.

### 3.6 Seam check (validation only)
Imagery joins are already balanced and measured (2.2, 2.10: pax cutlines ΔE 0.07); no visible breaks found so
far. This adds a whole-region check so a new region can't regress silently.
- **Do**: `region.py validate --checks seams_scan`: render or assemble the region top-down at 1.25 m, detect
  straight colour or texture steps anywhere (not only on known cutlines and tile edges), and write a map of
  flagged spots plus a list with crops.
  Found 2026-12-16: neighbouring NAIP quads are cut from one statewide mosaic, so their overlaps hold the same
  pixels (boulder: 763 overlaps, median difference 0.000) and the 2.10 cutline score passes by construction. The
  real seams are flight-date seamlines inside the mosaic (boulder's ring: 21 Aug vs 19 Oct 2023, a visible
  green/tan step). The scan targets those; a fix, if one is needed, is a low-frequency colour correction against
  a seam-free public-domain reference (a single-season Landsat composite at 30 m).
- **Validate**: plant a synthetic step (ΔE 3) in a copy of pax_dev; the scan must find it.
- **Done when**: run on every region at its gate and each candidate crop reviewed.
- **Status (2026-12-16): built as a review aid.** `region.py validate <slug> --checks seams_scan` compares like
  with like (the same land class either side of a line, averaged along 800 m), writes `seams_scan.png` and up to
  12 crops. A fixed ΔE pass/fail doesn't work on natural scenes: on pax_north the top candidates were forest
  stands, a creek and field patterns (same-class steps of ΔE 4–6 over a kilometre), none a seam.

---

## Phase 4: Trees placed from lidar

### 4.1 Individual tree detection
- **Do**: from the CHM: smooth, find local maxima with a height-dependent window (larger window for
  taller trees), grow crowns by marker-controlled watershed. Per tree: position, height, crown radius
  (and asymmetry: radius in 4 directions), crown base from the point height percentiles (2.4).
  Compact binary per tile in `regions/<slug>/t/`.
- **Validate**: hand-label tree tops in 3 patches per region (dense forest, open woodland, suburb; about
  200 trees each) from the 0.3 m photo and lidar.
- **Done when**: F1 >= 0.8 for canopy-dominant trees in open and suburban patches, >= 0.7 in dense
  forest; height error < 1.5 m RMS; crown-radius error < 25%.
- **Status (2026-12-17): detector built, labels needed to tune it.** `tools/tree_detect.py` (also the `trees`
  build stage, after buildings): pit-free CHM (`tools/chm.py`), tops in a window of 1.5 + 0.15 h m, marker
  watershed, neighbouring tops merged when the dip between them is shallow and they are close; roofs removed
  three ways (footprints grown 3 m, crowns as smooth as a roof plane, tops not on vegetation in the mask).
  10 bytes a tree in `regions/<slug>/t/<i>_<j>.bin`; 18 s per 1.28 km tile. The runtime (`scatter_worker.ts`)
  puts each 3D tree on a detected crown with its measured height and crown radius when the region has them.
  On pax by eye: ~80 trees/ha in dense forest, roofs clean, lone open-grown trees still split 2–3 ways.
  **Labelling page**: `npm run dev`, then http://localhost:5173/label.html. Patches are cut by
  `tools/label_patches.py <slug> [--near pax_dev]` (3 tree patches and 300 ground-cover points per region);
  labels save to `reference/labels/<slug>/` (tracked). `tree_detect.py <slug> --score` reports F1 per patch.
  **Settings picked by eye (2026-12-17)** instead of labelling: four presets (`PRESETS` in tree_detect.py) run on
  pax_dev, compared as crowns on the photo patches and as sim renders (`?region=pax_dev&shots=trees`,
  `?treeset=t_<v>` for a variant): A more/smaller (130/108/86 per ha on dense/edge/suburb), B balanced (76/60/50),
  C fewer/whole crowns (47/35/26), D = B in closed canopy blended to C where canopy within ~15 m is sparse
  (76/56/46). **D is the default**: B's forest, and lone/yard trees no longer split. Closed-canopy density stays a
  judgement call (crowns merge in photo and lidar alike); labels remain optional for a later check.

### 4.2 Canopy check against the lidar
- **Do**: rasterise the placed trees (their meshes' heights) to a synthetic CHM.
- **Validate**: compare with the real CHM.
- **Done when**: canopy cover within 5 percentage points; height RMSE < 2.5 m over forest; gap locations
  correlate (r >= 0.7 at 5 m cells).
- **Status (2026-12-18): two of three met on pax_dev; height RMSE met at 10 m, not 5 m.** `tools/canopy_maps.py`
  rasterises every tree model's LOD1 mesh top-down (atlas alpha >= 0.5, 0.15 m) and writes each model's
  crown_cover_radius_m (the disc it covers at the lidar's ~0.5 m footprint) into the manifests.
  `tools/canopy_check.py <slug>` stamps those maps for every record as the sim places it (saplings under 7 m,
  open-grown models for wide crowns, a variant near the record's height, scaled and rotated) and compares the
  result with the lidar CHM, roofs and water left out. First run: cover 35.6 vs 56.3 %, height RMSE 5.6 m, gap r
  0.74; discs of the equal-area radius centred on the tops left a third of the canopy open, the meshes covered
  only 50-70 % of their widest-leaf disc, and young stands 3-6 m tall were dropped. Changes: the sim draws
  1.15 x the mean N/E/S/W extent, sized by the covered area; crowns wider than 0.32 x height take open-grown
  models; the detector adds a gap tree per 5 m cell that is >= 35 % canopy no drawn crown covers (smoothed CHM
  >= 2.5 m). pax_dev now: cover 52.9 vs 56.3 % (within 5), gap r 0.89 median, 0.85 p10 (>= 0.7), height RMSE
  3.28 m at 5 m cells, 2.41 m at 10 m cells. The 5 m target is out of reach for symmetric models: the lidar
  against itself shifted 1.5 m scores 2.3-2.7 m there. Raw lidar tops instead of smoothed ones remove the -0.7 m
  bias but not the RMSE. Rerun with the gap trees (every 4th tile): pax cover 56.8 vs 59.8 %, gap r 0.895
  (p10 0.83), RMSE 3.38 m at 5 m, 2.29 m at 10 m: met but for the 5 m RMSE. Boulder cover 29.8 vs 35.8 % (6
  points short), gap r 0.775 (p10 0.64), RMSE 3.6 / 2.84 m, bias -1.6 m: its open ponderosa and riparian stands
  get the eastern models; Front Range species are the fix.

### 4.3 Species and form
- **Do**: assign each tree a species from the region's ecoregion palette using: conifer vs broadleaf
  (crown shape from lidar, NIR texture from NAIP), crown colour, height, and position (forest interior,
  edge, open-grown, wet ground near water). Forest-grown trees get a high crown base and narrow crowns,
  open-grown trees low and wide (from 4.1's measurements, not a rule of thumb).
- **Validate**: hand-label 300 trees per region as conifer/broadleaf (and species where the photo allows).
- **Done when**: conifer/broadleaf accuracy >= 90%; species mix in the scene matches the USFS Forest
  Inventory & Analysis (public) proportions for that county within 15 points for the top 4 species.

### 4.4 Understory and forest edges
- **Do**: shrubs and saplings where the CHM is 0.5–4 m; forest edges filled with foliage to the ground
  (edges get light, so real edges are walls of leaves, not trunks).
- **Validate**: 2 m and 8 m shots at forest edges vs reference photos.
- **Done when**: at an edge viewed from 50 m, foliage covers >= 80% of the height band 0–5 m (real edges);
  no "rows of bare poles".
- **Status (2026-12-17): edges built; understory and the measure open.** `src/scatter_worker.ts` rasterises the
  lidar crowns (this and the neighbouring tiles) at 2 m and calls a tree an edge tree when two neighbouring of 8
  directions are open at r + 4 and r + 10 m. Edge trees take an open-grown variant of their kind (crowns to the
  ground on the lit side) and get 3-5 saplings and shrubs (1.3-6.5 m) under and beyond the crown's outer half,
  spread along the edge; far tiles get one. `tools/edge_shots.py pax` found 4 straight lidar edges (closed canopy
  >= 40 m, open land >= 80 m) and wrote `reference/regions/shots/pax/edges.json` (50 m, 8 m and 150 m views each).
  By eye the rows of bare poles are gone (renders/report_forest_edges.jpg). pax near-field instances 149k -> 179k;
  frame time unchanged (p50 33.5 ms, p95 52 ms). Open: (1) the "foliage >= 80 % of 0-5 m" number: the pixel test
  in `tools/edge_cover.py` scores 92-99 % after but also 68-95 % before, because the dark interior between
  stems reads as foliage; it needs the depth buffer (foliage within 15 m of the edge line). (2) Shrubs where the
  CHM is 0.5-4 m (the detector's MIN_H is 3 m, so low growth isn't in t/ yet). (3) Edge shrubs use the old
  library's shrub and sapling models until Blender ones exist.
- **Status (2026-12-18): understory built; edge cover measured, short of 80 %.** (2) `tools/tree_detect.py` writes
  `u/` (region layer "understory"): one shrub or sapling per 3 m cell that is >= 40 % CHM 0.5-4 m over
  vegetation, opened by 2 cells (fences), 5 m clear of pavement (cars). pax 675,326, pax_dev 126,952; loaded on
  near tiles only. (1) `sim.edgeCover(edges)` projects the crown envelopes of instances within 15 m of an edge
  onto it and returns the share of the 0-5 m band covered. pax_dev, pax edges 1 and 2: before 3.9 / 10.3 %;
  edges + understory 63.7 / 80 %. After the 4.2 canopy changes the baseline (no edge treatment) is 23.6 / 42.5 %
  and the default 44.5 / 72.5 %: gap trees now stand in the fringe and fewer trees count as edge trees. Edge
  trees get up to 18 shrubs in a band at the drip line. Still open: 80 % on edge 1; (3) Blender shrubs.

### 4.5 Keep trees where trees are
- **Do**: exclude building footprints, road corridors (2.6), water and runways.
- **Done when**: zero trees on roofs, roads or water in a full-region scan.
- **Status (2026-12-17): done for pax, pax_dev and Boulder.** `tools/tree_exclude.py` rasterises the exclusions
  per lidar tile at 0.5 m: road corridors (TIGER width + 0.5 m), runways (FAA width + 20 m each side, 60 m past
  each end), water (colour-tile alpha >= 0.5) and footprints. `tree_detect.py` drops crown tops on water, runways
  and roofs; a top over a road keeps its crown (lanes and drives run under canopy in the photo) and moves its trunk
  to the nearest roadside cell, unless that is > 4 m or 0.8 x the crown radius away, or the roadside is water or
  outside the tile. `tree_exclude.py scan <slug>` is the check. Before: pax 12,445 trees on roads and 1,352 in
  water, Boulder 11,793 and 5,145, pax_dev 792 and 1. After: 0 on roads, runways, water and roofs in all three
  (pax 1,457,987 -> 1,453,595 trees, Boulder 1,972,135 -> 1,962,749). Open: TIGER centreline offsets (2.6) are
  unmeasured, so a road drawn a few metres off can still put trunks at the real road's edge.

### 4.6 No-lidar fallback
- **Do**: where there's no lidar (or it's very old), the current scatter (`src/scatter.ts`), with heights
  and crown sizes drawn from the ecoregion and canopy-colour statistics.
- **Done when**: R4 (sparse lidar canopy) and an artificially lidar-less copy of R1 build and render with
  no holes; the R1 copy's canopy cover is within 10 points of the lidar version.

### 4.7 Top-down realism (gate for Phase 5 sign-off)
- **Validate**: 400 m and 1500 m top-down shots vs NAIP at the same scale, with 0.2 metrics; plus a blind
  A/B: you see unlabelled pairs (render vs photo crop) and pick the photo.
- **Done when**: gap fraction within 5 points, crown-size distribution median within 20%, R/G within 0.05
  of the photo; you pick the photo no better than 70% of the time at 1500 m. ("Polka dots" gone.)
- **Status (2026-12-18): measure built; the numbers pass on pax; the blind A/B is yours to run.**
  - `tools/metrics.py topdown <region> renders/<tag> [--ab N]` scores every forest nadir shot against the ortho
    over the photo's forest only (foliage, shrunk 3 m from stand edges): gap fraction, crown radius median and
    R/G, each against its tolerance. Crown size is by granulometry (grey openings of growing radius: the radius at
    which half the bright canopy is gone). It doesn't split crowns into leaf clumps the way the watershed did.
    Diagnostics: crown-to-crown brightness spread (luma CV over 3 m) and pale-crown share.
  - The nadir shots are now lit like the photo: `tools/shots.py photo_sun` takes the middle NAIP flight date at
    11:00 solar time (pax: el 66.5°, az 142°; an estimate, as the catalog has no times). Under the look-dev sun
    (34°) the forest had 17 points more gap fraction than the photo.
  - Blind A/B: `ab.html?tag=<tag>` shows unlabelled render/photo pairs. One brightness gain per shot matches
    the frame medians, so camera exposure doesn't decide the pick. Answers go to
    `reference/labels/<region>/ab_<tag>.json`. Pairs for today's state: `ab.html?tag=t48_tint` (24 pairs).
  - pax, 1280 x 800, after today's 4.8 changes (`renders/t48_tint`):
    | Shot | gap fraction | crown r median | R/G |
    |---|---|---|---|
    | 400 m | +0.029 (0.073 vs 0.044) | 3.77 vs 3.79 m | -0.008 |
    | 1500 m | -0.035 (0.021 vs 0.057) | 3.91 vs 4.31 m (-9 %) | -0.007 |

    Baseline under the photo sun (`t47_b0`): 400 m failed gap (+0.063); 1500 m passed.
  - Not done: the A/B run (the 70 % gate). Boulder measured 2026-12-19 and deferred to 6B (no western conifer
    model): gap passes, crown radius +63 / +80 %, R/G -0.13. The forest test now classifies the photo at stand
    scale (1.5 m) with a conifer-tolerant green test; on pax it passes (t72 state), where the old test failed gap.

---

### 4.8 Forest from altitude: the photo's crowns, not dots
Why trees look wrong today: they are scattered at random density from a vegetation mask, every crown is a
round lollipop from one generator, and from the air each one is drawn as a separate blob on top of a photo
that already shows the real trees, so the scene reads as evenly spaced polka dots, never as a canopy.
- **Do**: every 3D tree stands on a crown found in the lidar (4.1), with that crown's own outline
  (watershed polygon, not a circle) and its colour sampled from the photo under it, so the 3D crowns and
  the photo's crowns coincide. Neighbouring crowns interlock (crown radius from the outline, not a minimum
  spacing). Past a distance where single trees are below a few pixels, stop drawing instances and shade the
  forest as a canopy material on the terrain, lit by view and sun direction (hot spot, self-shadowing, gaps
  from the CHM), as in Bruneton & Neyret 2012 "Real-time realistic rendering and lighting of forests";
  cross-fade the two.
- **Validate**: 400 m, 1500 m and 5000 m shots of R1 and R2 forest vs NAIP crops at the same scale (0.2);
  the transition band in a slow climb video.
- **Done when**: 4.7's criteria at 400 and 1500 m; no visible band where instances stop (frame ΔE < 2 in the
  climb video); no round or evenly spaced crowns in a 1 km² scan.
- **Status (2026-12-18): crowns, colour and the far-canopy brightness match done; not done: the climb video
  check and frame time (the machine was busy indexing when measured).**
  - Crowns are the ellipse of each lidar segment's N/E/S/W extents (stretch up to 1.35:1). Each is centred on
    the segment rather than the top, shifted at most half its radius. Meshes and impostors are stretched in world
    space; the cull sphere holds the long axis. Round discs are gone and neighbours interlock.
  - Colour: crown-to-crown brightness spread from above was 2.5x the photo's (luma CV 0.21 vs 0.085 at 400 m) and
    7 % of the canopy was pale "lollipop" crowns (the photo has none). Three causes, two fixed:
    1. Evergreens had a tint 2.5x darker than deciduous, and the scatter also puts pines where the photo is
       darkest. In the photo, pax's pine stand is as bright as its hardwoods. Evergreens now take the deciduous
       tint with red x 0.94.
    2. The tulip poplar atlas is 40 % brighter than the other species. Every variant's leaves are now pulled 80 %
       of the way to the trees' mean (`leaf_lum_lin`, written by `tools/canopy_maps.py`).
    3. Per-tree hue variation: tested, not a cause.

    Result: spread 0.21 → 0.18, pale crowns 7 % → 1.8 %. The rest is lighting: crowns are lit as smooth balls
    where the photo's have dark self-shadowed holes (5.6 crown self-shadowing).
  - Seen at 60 and 150 m: scattered orange-yellow crowns, which read as autumn in a July scene. Fixed in round 2
    of the colour work below (one leaf hue).
  - Found: young dense pine stands (pax's plantation, ~7 m tall) get ~23 trees/ha from the detector, as tops can't
    be separated at 0.5 m. They show as bare photo with a soft blotchy layer. They need a fill from the CHM where
    canopy is detected but tops are sparse.
  - Found: a marsh opening in the 2023 photo still has trees in the 2014 lidar (likely dieback). Old lidar is
    flagged under 2.7.
  - Frame time (rAF, 1280 x 800): forest_150m 24.9-25.1 ms (24.7 before), forest_canopy_60m 26.8 ms (25.4).
    The LOD choice uses the unstretched crown radius; using the stretched one cost ~1.5 ms.
  - **Blind A/B, round 1 (`t48_tint`): you picked the sim in all 24 pairs**, so it was always identifiable.
    You saw more varied colour; the numbers agreed. Exposure was not it: the pairs were already brightness
    matched, and a lower sim exposure made the canopy's contrast worse (p95/p50 1.44 → 1.55), since highlights
    are no longer compressed. Round 2 (2026-12-18), measured at crown scale (3 m) from above at 400 m:
    | | photo | before | after |
    |---|---|---|---|
    | R/G spread (SD) | 0.020 | 0.050 | 0.032 |
    | B/G mean | 0.705 | 0.639 | 0.660 |
    | saturation | 0.35 | 0.44 | 0.41 |
    | luma CV | 0.085 | 0.178 | 0.147 |
    | warm crowns | 0 % | 7 % | 0 % |

    Changes:
    - One leaf hue for all species in the shader: each texel keeps its brightness and 30 % of its own colour.
      Red maple and sweetgum sprays are sparse, so their red-brown stems averaged into yellow-olive crowns
      from 60–150 m (rendered R/G 0.94 and 1.01 vs 0.80). These were the "orange crowns" seen in the obliques.
    - Per-tree random hue narrowed to mostly brightness.
    - The photo under a tree sets its brightness but moves its hue at most 6 %.
    - Canopy tint blue x 1.22.
    - Impostor shade floor 0.3: light scattered in the canopy fills the shade. 0.5 overshot at 1500 m.
    - Ruled out: per-tree hue as the brightness cause, leaf translucency, and transparent-texel bleed (small).
    - Round-2 pairs: `ab.html?tag=t49_leaf`. 1500 m crown size is now +19 % (limit 20 %); the far canopy
      will change that view.
  - **Far canopy.** Trees already thin out past 2 km and fade away (dithered) by 4 km, where a crown is ~2-3 px
    wide at a 60° field of view. Past that the photo is the forest. At the hand-over the trees were far brighter
    and greener than the photo ground (region_1500m: ΔE 16-20 at 2-3 km). Three causes, all fixed:
    1. Far trees were too bright. The full mesh (LOD0) from above matches the photo's forest (G 0.107 vs the
       ground's 0.093 at 400 m). The simpler LODs read brighter at the same tint: LOD1 1.33-1.66x, impostors
       1.0-1.2x. The main canopy at 400 m is LOD1, not impostors. Per-LOD foliage gains `lodGain`
       [1, 0.7, 0.88] (scatter.ts). The old `impostorGain` 1.5 is gone.
    2. From high up, the shadow map's texels grow to metres, and trees cast only into the first two cascades.
       Crowns lost their dark insides: LOD0 at 1500 m was 1.8x the photo. Foliage now gets a fixed share of
       sunlight (0.5) as texels grow from 0.3 to 2 m (`canopyShadow`, trees.wgsl).
    3. The photo is taken straight down, so the ground forest had no view or sun dependence. The terrain now
       shades forest (mask channel 4) with ln K = C0 + C1 cos(phase) + C2 (1 - mu) per channel, fading in from
       0.8-2 km. It was fitted to the trees over one forest from 14 views (4 heights x 4 sun-relative directions;
       fit error ≤ 11 %): x1.5 with the sun behind the viewer down to x0.7 looking toward it, at a low angle.
       The masks stopped at level 10 (640 m pages), so far pages had no forest weight. `tools/region.py
       mask-pyramid` now averages them down to level 5 (390 tiles, 12 MB for pax); the imagery bake runs it too.

    Results (pax, photo sun for nadir shots):
    | | before | after |
    |---|---|---|
    | trees vs ground, region_1500m 2-2.5 km (ΔE) | 20.2 | 1.6 |
    | same, 2.5-3 km | 16.0 | 1.5 |
    | 14-view probe, trees / ground (G) | 0.89-2.7 | 0.89-1.15 (one view at 0.71, half water) |
    | forest_top_400m: gap / crown / rg | +0.027 / -0.026 / -0.001 | +0.027 / -0.084 / +0.001, pass |
    | forest_top_1500m: crown | +0.193 | +0.135, pass |
    | luma CV, 400 / 1500 m (photo 0.085 / 0.199) | 0.147 / 0.181 | 0.142 / 0.146 |

    Not done:
    - The climb video check (ΔE < 2 frame to frame).
    - Frame time. Spotlight and a system download used ~150 % CPU and the GPU while measuring, so even the old
      build read 20-40 % slower than this morning. The new shading adds a few ALU ops per pixel and no
      fetches, but this needs a quiet-machine check.
    - Fade distance by screen size rather than metres, so zoomed views keep trees.
  - **Tree heights checked against newer lidar (2026-12-18).** You thought the trees looked tall. USGS now has
    a 2024 delivery over pax (`MD_4County_2_D24`, LAZ only; the plan stage doesn't list it yet). One 1 km tile
    over the test forest (7,610 trees), CHM at 0.5 m, highest return within 1.5 m of each tree:
    | | records minus that lidar (median) | RMS |
    |---|---|---|
    | 2014 lidar (the one we use) | -0.8 m | 2.5 m |
    | 2024 lidar | -2.4 m | 7.1 m (crowns moved and grew in 10 years) |

    Trees over 20 m grew 1-2 m since 2014; the tall stand's median is 32 m today. Rendered trees are exactly
    their record height (model tops checked against `height_m`). So heights are right for 2014 and a little
    short for the 2023 photo. If they still look tall, the cause is proportion, not height: forest-grown
    models have high bare trunks, which show at forest edges and in gaps. Follow-ups: read LAZ-only projects
    so pax uses the 2024 lidar (also fixes the marsh that died back after 2014); crown base by stand position
    (edge trees keep low branches).
  - Next: the climb video and frame time, then crown outlines from the watershed polygons if the ellipses aren't
    enough.

## Phase 5: Realistic tree assets built in Blender

Replaces `tools/make_trees.py` (formula-drawn leaves and bark, one atlas, lollipop forms). Starts right
after 3.0, in parallel with Phase 4 (it needs no region data).

### 5.0 What others do (survey 2026-12-16)
- Nobody publishes an end-to-end "lidar → photoreal individual trees in a browser" pipeline; research tools
  (CAMP3D, Southampton's forest generator) make forests for training data, not real-time flight.
- Generators to learn from (parameters, branching, LOD), not to ship as-is: EZ-Tree (MIT, three.js, dozens of
  parameters and LOD generation), Modular Tree / MTree (Blender), Blender's Sapling (Weber–Penn), the Blender
  Studio geometry-nodes tree example. Their looks are clean-stylised; photoreal comes from measured species
  form, scanned leaves and bark, and leaf clustering, which is where 5.2–5.4 spend the effort.
- Distance representation: octahedral impostors (Ryan Brucks' method; three.js: agargaro/octahedral-impostor,
  shown with 200k trees; Godot-Octahedral-Impostors; Unity IMP), and for far forest the Bruneton & Neyret
  canopy shading (Proland). Industry standard is SpeedTree (commercial, not used).
- Licences: code read for ideas only; nothing copied from repos without a permissive licence; textures
  CC0/PD only (5.1).

### 5.1 Sources and ledger
- **Do**: CC0 photo-scanned bark and leaf/needle textures (ambientCG, Poly Haven) and CC0 reference tree
  models for comparison only; leaf reflectance spectra from the USGS Spectral Library (public domain) to
  set physically plausible albedo. Ledger in `tools/blender/trees/SOURCES.md`.
- **Done when**: every texture in the build traces to a CC0/PD source in the ledger.

### 5.2 Species list
- **Do**: start with the R1 (eastern) palette, then add per biome as Phase 7 needs them:
  - Eastern: loblolly pine, Virginia pine, white oak, southern red oak, tulip poplar, red maple, sweetgum,
    American beech, eastern red cedar, black gum.
  - Later: ponderosa pine, Douglas fir, Engelmann spruce, aspen (R2); cottonwood, bur oak, windbreak
    cedar/spruce (R3); palo verde, mesquite, date and fan palms, desert shrubs (R4); street trees (R5).
  Each species: 4–6 individuals × 3 ages, forest-grown and open-grown forms.
- **Validate**: for each species, 3 reference photos (side view, open-grown and forest-grown) and botanical
  form descriptions (USFS Silvics Manual, public domain).

### 5.3 Generator in Blender
- **Do**: `blender -b -P tools/blender/trees/build.py --species white_oak` builds the trees from a species
  parameter file: trunk lean and sweep, branch angles by order, crown shape ratio, apical dominance,
  dead/broken limbs, gaps from shading, twig density; leaves as real geometry from scanned leaf textures,
  grouped into shoots. Deterministic by seed.
- **Validate**: Blender review sheet per species (`renders/trees/<species>_{side,top,close}.png`) next to
  its reference photos, same view angle, matched sun.
- **Done when**, per species:
  - crown width/height and crown-base ratios within 10% of the reference photos' mean;
  - silhouette gap fraction (sky through the crown, side view) within 10 points of the photos;
  - no visible repetition between individuals of the same species (blind: you can't find twins in a
    sheet of 12);
  - you accept it on the review sheet.

### 5.4 Materials
- **Do**: leaves: albedo, normal, roughness, translucency (backlit leaves glow yellow-green), two-sided.
  Bark: albedo, normal, roughness, ambient occlusion. Albedo set from spectra (5.1), not by eye.
- **Validate**: backlit and front-lit renders vs backlit/front-lit photos (0.2 colour stats).
- **Done when**: front-lit crown median luminance within 10% and R/G within 0.05 of the measured photos
  (GOALS.md anchor: R/G 0.82, B/G 0.51); backlit crowns show visible translucency.

### 5.5 LOD chain, baked in Blender
- **Do**:
  | LOD | Use | Content | Budget |
  |---|---|---|---|
  | 0 | < 40 m | full leaves and twigs | 60–150k tris |
  | 1 | 40–150 m | leaf clusters as small cards | 8–15k tris |
  | 2 | 150–600 m | crown as ~30–60 volume cards | 1–2k tris |
  | 3 | > 600 m | octahedral impostor: albedo, normal, depth, translucency, AO; rendered in Cycles | 2 tris |
  Exported as glTF + impostor atlases + `trees.json` into `public/assets/trees/`.
- **Validate**: render each LOD at its switch distance from 8 directions; diff neighbours.
- **Done when**: at each switch distance, silhouette IoU >= 0.9 and mean ΔE < 3 between neighbouring
  LODs; total library < 300 MB on disk.

### 5.6 Runtime tree shading
- **Do**: translucency and two-sided lighting, crown self-shadowing (impostor depth), dithered LOD
  cross-fade, gentle wind sway (trunk, branch, leaf flutter, scaled by height), per-tree colour variation
  from the photo's crown colour (as today).
- **Validate**: in-sim shots `tree_8m`, `tree_20m`, `tree_40m`, `canopy_300m`, `forest_edge_50m`, front-lit
  and backlit, vs references; LOD transition video.
- **Done when**:
  - colour stats within the 5.4 tolerances in-sim (not just in Blender);
  - no LOD pop visible in the slow fly-by video (frame ΔE < 2);
  - blind A/B at 40 m and 150 m: you pick the photo no better than 75% of the time;
  - trees cost < 6 ms GPU at 60 m AGL over dense forest on the reference machine.

---

## Phase 5B: Buildings: every roof shape, suburb to downtown
*Added 2026-12-18. **Next** after this session's tree work.* The trees now match the photo; the buildings look
cartoonish beside them. This phase gives buildings the trees' treatment: real data first, then assets and
shading, checked against public-domain photos with numbers and a blind A/B. Tested in two places: **R1 pax**
(houses, base buildings and hangars, the Lexington Park commercial strip) and **R5 Lower Manhattan** (towers,
setbacks, street canyons). Public domain / CC0 only, as everywhere.

What exists (2026-12-18):
- `tools/buildings_tiles.py` writes one record per building: kind (house or commercial), eave and ridge height,
  pitched flag, NAIP roof colour, seed, and a shape. The shape is a rectangle, or a polygon when it isn't
  rectangular enough. pax: 12,722 buildings.
- `src/buildings_worker.ts` builds the geometry at runtime: walls with window-bay UVs, gable roofs along the long
  axis with 0.4 m overhangs, flat roofs with parapets and a few rooftop units. `src/shaders/meshes.wgsl` shades
  them.

Why they look cartoonish:
- shapes: footprints squared to rectangles, only two roof forms, no building parts (podium, tower, garage,
  porch);
- walls: one flat colour from a palette of 8, a shader-drawn window grid, no texture, normal maps, depth or
  reflections;
- roofs: the photo's colour pulled into a "shingle range", so they don't match the photo from above;
- light: no occlusion where walls meet the ground, under eaves or in street canyons.

### 5B.0 What others do (short survey first, as 5.0 did for trees)
- **Do**: note how others build roofs and buildings from lidar and footprints, and what they ship:
  - 3DBAG / roofer (LoD2.2 roof planes from lidar, the Netherlands);
  - CityGML LoD2 reconstructions;
  - Microsoft Flight Simulator's procedural buildings outside photogrammetry cities;
  - X-Plane autogen and facades;
  - procedural rule systems (CityEngine-style).

  Licences: a build-time tool's licence doesn't reach the shipped data, but record it anyway.
- **Done when**: a page of notes with the chosen method per step below.

**Notes (2026-12-18)**
- **3DBAG / roofer** (TU Delft; github.com/3DBAG/roofer). Input: a footprint and its lidar points. Output:
  LoD1.2, 1.3 and 2.2 for all 10 M Dutch buildings, no hand work.
  - Method: detect roof planes by region growing; detect lines where planes meet and at step edges; cut the
    footprint into faces along those lines; label each face with one plane by graph cut. The data term is the
    volume between the points and the plane; the smoothness term is the length of the cuts (after Zebedin et
    al. 2008). Then extrude.
  - The roof comes out data-driven, so odd shapes survive. Dormers and step edges come out as faces.
  - Needs good footprints. The Dutch BAG footprints are surveyed; ours come from the nDSM, so 5B.2 must do
    that job.
  - C++ tool. Its licence binds only the tool, not our output data, but check it before we run it.
- **CityGML LoD2, German state agencies** (e.g. NRW, Bavaria). These fit a library of roof models to lidar
  over cadastral footprints: flat, shed, gable, hip, half-hip, mansard, pyramid, and cross forms for L/T
  plans.
  - Robust on houses and gives clean, symmetric roofs.
  - Fails on unusual roofs, which a data-driven step handles.
- **Microsoft Flight Simulator** (outside its photogrammetry cities). Footprints come from machine learning on
  aerial images, heights are estimated, and the result is procedural: a small roof set and regional facade
  textures. People call them generic boxes. The photogrammetry cities look "melted" up close. Lessons:
  - from 150 m up, the roof colour matching the photo matters most;
  - at street level, facade variety and depth matter most;
  - avoid photogrammetry-style melting: build clean geometry and drape the photo onto it (5B.5).
- **X-Plane autogen and facades** (.fac). Footprints are extruded with facade kits. A kit is a wall made of
  floor-high modules (bottom, middle and top floors, corners) plus a roof texture, picked by height and region.
  Lesson: modules at real floor heights, chosen per building, read as believable at 30 m and up. Repeated
  textures give the game away.
- **CityEngine CGA** (Müller et al. 2006). Split grammars:
  - a facade splits into floors, a floor into tiles, a tile into window, sill and frame;
  - the ground floor and top floor get their own rules.
  This is the standard way to make varied facades from a few rules.
- **Glass and interiors**: interior mapping (van Dongen 2008) fakes rooms behind windows at the cost of one
  texture lookup.
- **Leaning in NAIP**: NAIP is an ortho, but not a true ortho, so tall buildings lean away from the camera.
  The lean is the building height times the ground distance from the nadir point, divided by the camera's
  flying height. NAIP flies ~6-9 km up, so a 300 m tower leans by tens of metres. Measure the lean per
  building as the shift between its 3D footprint and the photo's roof.

**Chosen method per step**
- 5B.2 footprints:
  - segment the nDSM;
  - square up to the building's main directions (right angles kept, small jogs merged);
  - split blocks into buildings and parts at height jumps (watershed on the nDSM inside each block).
  - Prove it at 0.5 m.
- 5B.3 roofs: roofer's method, plane detection plus a graph-cut partition of the footprint. Then a fitting step
  that snaps near-symmetric planes to library forms (equal slopes, level ridges, as the German LoD2 does), and
  tags the form for 5B.4.
  - Try roofer itself first (build-time tool; licence to check).
  - Reimplement in Python only if roofer won't build or won't run here.
- 5B.4 walls: CGA-style split rules in `buildings_worker.ts` (floors, bays, ground floor, top floor) over CC0
  materials. The window, door and rooftop modules come from a Blender kit. Interior mapping behind the glass.
- 5B.5 roofs from above: drape the photo per roof, shifted by the measured lean. Rebuild the ground under 3D
  buildings from masks and TIGER.
- 5B.6 light: per-vertex baked AO and sky visibility from the nDSM height field (cheap, fits canyons). The
  shadow cascades already reach far enough for long tower shadows.
- 5B.7 speed: GPU culling and LODs as for trees. Hi-Z occlusion culling in Manhattan.

**Data found for R5 (2026-12-18)**
- USGS EPT `NY_NewYorkCity` (the plan picks it, "year unknown"). GPS times in the points date it to
  2013-08 to 2014-04: the CMGP Sandy collection, public domain.
  - About 4 pts/m².
  - **No building class**: buildings are class 1. The CHM therefore holds buildings too, and the
    house-height guards in `buildings_tiles.py` would delete Manhattan's mid-rises. They are off for regions
    flagged `dense_urban` until 5B.2.
- USGS `NJ_NE6County_B23` (2023, LAZ only, published 2026-09) covers the New Jersey waterfront only, not
  Manhattan. `discover.lidar` misses it as "newer": it reads no year from the `B23` suffix. Fix in 5B.2.
- Newer for Manhattan, licence not confirmed:
  - 2017 NYC topobathy lidar (NYC; NOAA InPort 64728);
  - NYC building footprints with heights (NYC Open Data).

  NYC's open data law (Local Law 11 of 2012) says city datasets carry no licence or use restrictions, but
  nothing labels them public domain or CC0. **Decided 2026-12-18: public domain only.** R5 uses the 2013-14
  USGS lidar, so towers built since then are missing.
- National lidar: USGS 3DEP is the one source for every region, with the newest project per tile, EPT or
  LAZ-only (5B.2).

### 5B.1 Test regions, shots and references
- **Do**:
  - Build R5 as a region: about 3 km radius centred near Lower Manhattan (40.708, -74.011), with Jersey City
    and Brooklyn waterfronts in view. Run the plan stage first; it decides the data.
    - USGS lidar is `NY_CMPG_2013` (2013, misses everything since, e.g. Hudson Yards).
    - Newer: the 2017 NYC topobathymetric lidar and NYC's building footprints with heights. **Check their
      licences first; ask you before using anything that isn't public domain.**
    - NAIP NY and TIGER as for pax.
  - Shot sets per region:
    - pax: house 8 m and 30 m, suburb 150 m, hangar 30 m, base 400 m;
    - NYC: street 2 m, street canyon 30 m, rooftop 150 m, nadir 400 m, skyline oblique 1500 m.
  - Reference photos, public domain only, with the ledger (photos git-ignored):
    - DVIDS (US military) for NAS Patuxent River;
    - HABS/HAER and other Library of Congress PD collections, and NARA, for houses and Manhattan;
    - Wikimedia only when the file itself is PD or CC0.
- **Done when**: R5 is built and sealed; both shot sets exist; 10+ references per building type.
- **Result (2026-12-18)**: done except the reference triage.
  - R5 `nyc` built and sealed: 11,840 files, 236 MB, radius 1.9 mi, `dense_urban`.
  - Lidar: the NYC tiles merge every 3DEP project that covers them (`NY_NewYorkCity` 2013-14 plus
    `NJ_NE6County_B23` on the NJ shore), fail loudly on missing tiles, and retry transient EPT errors.
  - Shot sets: `reference/regions/shots/{pax,nyc}/buildings.json` (`tools/shots.py <r> --buildings`); NYC adds
    `perf_towers_300m` (5B.7) and the hand-placed `perf_manhattan_300m`.
  - References: `tools/building_refs.py`, 15 each for pax_base, hangar and the NYC types; Maryland house (2) and
    shop (1) still short. None triaged by eye.

### 5B.2 Footprints, parts and heights
- **Do**:
  - Lift the 80 m height cap in `lidar_tiles.py` and `buildings_tiles.py` (One WTC is 541 m including its
    spire).
  - Read LAZ-only lidar projects and take the newest per tile (pax 2024, see Open threads).
  - Footprints from the nDSM at 0.5 m as polygons regularised to right angles, not forced rectangles.
  - Courtyards as holes.
  - Party walls: rowhouses and city blocks share walls, so split a block into buildings by height and roof
    breaks.
  - Building parts by height jumps: podium and tower, setbacks, attached garage, porch.
  - Carry over from 2.7: the TIGER road filter, the old-lidar flag, and precision/recall against 200
    hand-traced footprints per region.
- **Done when**: precision ≥ 0.9, recall ≥ 0.85, median IoU ≥ 0.75 (pax and NYC); part heights within 1 m RMS of
  the lidar; no tower clipped.
- **Result (2026-12-18)**: built; precision/recall wait for your labels.
  - Method: `tools/bldg.py` (building roofer, GPL-3.0, from source was blocked in this session's permissions,
    so its method is reimplemented in Python). Each block is
    rotated to its main wall direction, polygonised at 0.5 m with right angles kept and jogs under 1 m merged,
    split into parts at 2.2 m height jumps (podium/tower, setbacks, garages), courtyards kept as holes when they
    reach the ground.
  - Record format v2 (`{"v":2,"b":[...]}`, one part per record, documented in `buildings_worker.ts`); all
    readers (trees, labels, shots, scatter, the runtime) read v1 and v2.
  - Height cap 600 m: One WTC roof 432 m (p97), Woolworth 238 m, 70 Pine 265 m, 8 Spruce 278 m; no tower clipped.
  - Filters: TIGER road mask (elevated ramps), bridge shapes, vehicles, ragged crown blocks, and "spikes"
    (blocks under 400 m² standing 40 m+: two 309 m columns of air returns over the Hudson).
  - Sparse 2013 NYC lidar made flat roofs as rough as crowns: a second path accepts clearly non-vegetated,
    unshadowed pixels up to 2.5 m roughness. Staten Island courts went from fragments to whole blocks; pax
    suburb tile unchanged (307 vs 310 parts).
  - Counts: NYC 27,408 parts in 59 tiles; pax 11,905 in 156.
  - Labels: `bldg_label.html?region=pax` and `?region=nyc` (100 roofs + 25 "missed buildings" chips each, cut
    by `tools/bldg_labels.py`); `tools/bldg_labels.py <r> --score` gives precision, recall and form accuracy.
    Median IoU needs traced outlines: not set up.
  - Part heights come from the same lidar they're checked against, so the 1 m RMS check isn't independent
    (NYC's own heights are not public domain).
  - **Outline fix (2026-12-19), from your first labels**: only 5 of 16 outlines sat on the house. The 1 m
    mask lost every edge pixel (its 3 x 3 roughness window takes in the ground) and thin wings (the opening),
    so outlines came out ~1 m short per side, without wings, porches or garages; garages under 60 m² were
    also dropped as "vehicles". Now the 0.5 m mask grows back to the eaves over roof-high, non-vegetated
    pixels (up to 2 m), the wall direction and the crown test use the ungrown core (rotation-free
    rectness), and small low parts that touch a building stay. Pax: 11,905 -> 13,833 parts, rebuilt in 4 min;
    suburb roof ΔE 2.4 -> 1.9. Before/after: `renders/outline_v2.jpg`, `outline_v3.jpg` (yellow before,
    cyan after).
  - **Photo vs lidar registration**: `tools/bldg_register.py` finds, per part, the shift that puts the outline
    on the photo's edges. With the fixed outlines the median shift is ~0.3 m: the photo and lidar agree; the
    per-part estimates are mostly noise (shadows, neighbouring roofs). No shift is applied.
  - **2024 LAZ lidar** (`lidar_tiles.py --laz`, opt-in): reads newer LAZ-only projects (pax: MD_4County_D24,
    12.7 pts/m² vs 5.6 in 2014). On test tile 249_256 it changed outlines little next to the outline fix, and
    rockyweb serves ~100 KB/s per connection (4-5 h for pax with ranged parallel downloads). Not used; the
    test tile's products are in `cache/pax/lidar_2024/`. Time budgets are Phase 11's job.
  - Roof form against your 16 labels: 37.5 % (was 31 %). Gables are often called hip (cross-gabled L plans),
    and e 6.0 / r 9.0 marks the small-building height clamp firing on tree-inflated heights. Next.
  - `tools/bldg_labels.py --score` now also scores your answers against the current build ("now"); label sets
    store each roof's world centre.

### 5B.3 Roof shapes from the lidar
- **Do**:
  - Fit roof planes to the lidar points of each building part (region growing or RANSAC, from points rather
    than the raster where density allows), then build the plane adjacency graph.
  - Classify, with a straight-skeleton fallback: flat, shed, gable, hip, half-hip, gambrel, mansard, pyramid,
    cross-gable and cross-hip (L, T, U plans), dormers, barrel and arched (pax's hangars), sawtooth
    (industrial), domes, stepped setbacks, spires and crowns.
  - Watertight roof meshes from plane intersections.
  - Rooftop objects from what stands above the fitted planes: parapets, HVAC, elevator bulkheads, mechanical
    penthouses, NYC water towers, skylights, solar panels, chimneys.
- **Validate**: hand labels of roof form on 100 pax and 100 NYC buildings; roof surface vs lidar.
- **Done when**: roof form ≥ 85 % right; roof surface RMS < 0.5 m on houses; ridge height within 0.5 m.
- **Result (2026-12-18)**: built; form accuracy waits for your labels.
  - `bldg.classify` on the 0.5 m roof surface (CHM where it holds the roof, else the 1 m nDSM): arch/dome by a
    quadratic fit first, then a robust flat test, facing-area fractions, plane-fit RMS, shed, mansard, gable,
    gambrel, pyramid, half-hip, hip. L/T/U plans become rectangles extended into each other (cross-gables).
  - Multi-bay barrel vaults (`vault_bays`): pax's flight-line hangar is two arches (valleys 9 m, crowns 17 m),
    now drawn as two vaults; it was a brick office block.
  - Plane-fit RMS on pax houses: p50 0.25 m, p90 0.44 m (suburb tile 249_256).
  - NYC forms: 24,000+ flat, 1,343 hip, 417 shed, 337 gable, 278 pyramid, 38 half-hip, 18 arched.
  - Rooftop objects: boxes (HVAC, bulkheads; 12 at most per roof, inside the roof edge) and NYC water towers
    (round, 3-9.5 m, 4 m+ tall): 915 in NYC. Not done: dormers, sawtooth, spires and crowns, chimneys, solar.
- **Result, round 2 (2026-12-19)**: form accuracy **43.8 %** on your 16 labels (was 37.5 %); far from 85 %.
  - Check sheet `tools/bldg_formsheet.py <r> [--labels] [--tile i_j]`: photo beside a lidar hillshade, with each
    wing's ridge and form drawn on (`renders/forms_labels.jpg`). `BLDG_DEBUG_AT="x,y;..."` dumps chosen parts
    from `buildings_tiles.py` for inspection; it changes nothing.
  - Lidar gaps: the 2014 scan leaves rows of empty 0.5 m cells. They used to take the 1 m nDSM, a sawtooth on every
    slope. Now a Gaussian-weighted fill of the returns nearby (`bldg.fill_gaps`).
  - Crown pixels (NDVI over 0.35 in the photo) no longer shape a roof or set its height.
  - Wings: `bldg.wings` takes the largest rectangle, then the largest in what is left (at most 3, each at least
    3 m wide and 15 % of the part). The old slab cover gave plain houses four parallel strips. Each wing is
    classified on its own, so an L of two gables is no longer one hip. Pax houses: 7,167 one-wing, 1,304 two, 14 three.
  - Gable vs hip by the ridge, not facing areas: the 95th-percentile profile along the ridge shows how far in
    from each end it reaches 80 % of its height, as a share of the half width. Hip above 0.58, half-hip
    0.45-0.58, else gable. A shed needs one slope across the whole width.
  - Plane-fit gate: one plane per connected facing patch. Cross-gables had been failing it and turning flat.
  - Pax houses now: gable 4,048, hip 2,527, pyramid 743, half-hip 606, shed 560 (was hip 3,190, gable 2,848).
  - Roof ΔE on pax suburb_top_400m 2.27 (pass; 1.93 before). Renders: `renders/b13_pax_beforeafter.jpg`.
  - Misses left: your two "flat" roofs read pitched in the 2014 lidar, with clean plane fits (RMS 0.12 m),
    so the roof may have changed since 2014 or the photo misleads. T-plans whose stem is under 15 % stay one
    wing. Some roofs look shallower after the gap fill. The 6.0/9.0 m clamp still fires on 15 % of houses: probably
    real two-storey houses, so the clamp, not the heights, needs a look.
  - Sixteen labels can't separate a few points of accuracy: a second labelling round (30-50 pitched houses,
    form only, in the label page) is the next real check.

### 5B.4 Walls, roofs, windows and materials: the look, driven by photos (rewritten 2026-12-19)
Your priority (2026-12-19): buildings should look like real cultural features. Roof geometry is good enough;
what's missing is what surfaces are made of and how deep they look. Four goals, each with a photo check:
1. **Roof texture**: shingles, standing seam, membrane, gravel ballast, slate and tile that read as such at
   8-150 m, also on photo-draped roofs (the 0.3 m ortho gives the colour, a detail layer gives the courses).
2. **Siding texture**: vinyl lap siding, brick, stucco, CMU, precast, metal panel, limestone and curtain wall
   as CC0 PBR sets (colour, normal, roughness) at real scale, not flat procedural stripes.
3. **Depth**: eaves with fascia and soffit, rake trim, gutters, recessed windows with frames and sills, doors,
   garage doors, porches and stoops, chimneys, foundation band, corner trim; normal maps on every material;
   contact shading.
4. **Material guess**: wall material picked per building from type, size, height, roof and region priors,
   calibrated against a census of the reference photos. NYC was far too brick-heavy: shader rule "warm colour
   = brick" painted half of Manhattan red.

**Photo validation drives every step.**
- References: PD only (Library of Congress / Highsmith / HABS, DVIDS, NARA, PD or CC0 Wikimedia), with
  the ledger; at least 20 per type (Maryland house, Maryland commercial, base, NYC street, NYC tower,
  NYC rowhouse). Each is tagged by hand for wall material, roof material and view distance (the census).
- Matched shots: sim shots at the same kinds of view (street 2 m, house 8 m, 30 m oblique, 150 m oblique)
  placed in the sim's regions, and a side-by-side sheet: sim beside the references of the same type.
- Metrics (`tools/metrics.py facade`): per type, wall-material shares vs the census; facade luminance
  and colour (median, spread) vs the references; detail energy (band-pass contrast at 5-50 cm and 0.5-5 m
  scales) vs the references, which is what "flat" and "cartoonish" look like in numbers.
- **Done when**:
  - material shares within 15 points of the census per region;
  - facade luminance and colour medians within 15 % of the references per type;
  - detail energy within 30 % of the references at both scales, at 8 and 30 m;
  - review sheets at 8, 30 and 150 m signed off by you;
  - Manhattan at 300 m still at least 45 fps.
- **Do (order)**: references and census, comparison harness, CC0 PBR texture arrays, material IDs in the
  renderer, roof detail, material guess, depth (geometry and parallax), weathering and contact shading,
  then the measured round and sheets. LOD-0 window interiors (parallax interior mapping), curtain-wall
  wobble and a Blender kit of parts come after, if the checks still say they matter.
- **Result (2026-12-18)**: partly done.
  - Building types from form, size, height and neighbours: house, rowhouse, shop, office, tower, warehouse,
    hangar, mid-rise, church; floor heights 2.8-8 m by type; wall palettes per type (mid-rise brick and
    limestone, tower glass and stone, hangar metal).
  - The facade shader (`meshes.wgsl`) already had brick, siding, block, panel, windows with frames, sills,
    shutters, blinds, storefronts, loading doors, downspouts and rain streaks.
  - Not done: CC0 PBR texture sets, interior mapping, the Blender kit, curtain-wall wobble, porches. The
    references aren't triaged, so the 15 % facade check hasn't been run.
- **Result (2026-12-19, overnight round)**: much of it done; the photo checks are only partly run.
  - **Materials**: 16 CC0 PBR layers (`tools/building_materials.py`, ambientCG and Poly Haven, plus generated
    vinyl lap siding, asphalt shingle courses and standing seam). Sampled in world space at real scale, with
    normal maps and roughness, in `public/assets/buildings/` (40 MB). Each layer has its own detail strength
    (stone and precast joints toned down so they don't read as brick across a street).
  - **Material guess**: pax uses priors by type (houses 70 % vinyl, 16 % red brick, ...). Masonry gets a
    masonry colour (muted red-brown Maryland brick); a siding colour on brick had given salmon walls.
    NYC (`dense_urban` in the manifest) picks a whole facade plan: material, window style and colour together:
    - towers: 52 % glass curtain wall, 28 % limestone, 12 % precast, 8 % buff brick;
    - mid-rises: brick, buff brick, limestone, precast, some glass;
    - rows: 54 % red brick, 20 % brownstone, 14 % limestone, a few painted. Calibrated on a census of 11
      Manhattan row photos (56 % brick, 40 % stone).
    Commercial glass is tinted per building (grey, blue-green, bronze, silver).
  - **Depth**:
    - chimneys on 45 % of pitched houses;
    - eave fascia and soffit;
    - recessed windows with parallax jambs and a head shadow;
    - colonial six-over-six grilles on 40 % of houses; darker house glass (it read pale blue);
    - panel front doors with a frame and step; sectional garage doors (one ground-floor bay in ~16);
      downspouts and corner boards on sided houses;
    - cornices (two stepped bands) on 80 % of masonry mid-rises, rows and stone towers;
    - shop fronts with a sign band on punched-window ground floors; stone sills and lintels above.
  - **Weathering**:
    - algae streaks down asphalt roofs, worst on north faces;
    - granule-loss patchiness;
    - ponding stains on flat roofs;
    - soot runs and base grime on masonry.
  - **Lighting**:
    - shaded walls get a neutral fill instead of a second helping of blue sky;
    - shaded ground gets bounce from its sunlit surroundings (streets in shadow had read blue).
  - **References**: `reference/regions/buildings_census.json` tags 22 usable photos (wall-material shares,
    view kind). The earlier pulls were mostly unusable: the base set is indoor ceremonies, nyc_street was NYSE
    events, nyc_tower was bridges. `building_refs.py` now pulls Highsmith street facades and skips event
    photos; the md_house set is historic West Virginia homes, not 1960s-2000s suburbs.
  - **Harness**: `tools/facade_compare.py <tag> --kind street --region nyc` masks out sky and vegetation, then
    compares luminance (median, IQR at the built area's own exposure), chroma, warm share and detail energy.
    It writes a side-by-side sheet. First NYC street run (b17): detail fine 0.83x, coarse 0.97x, chroma 1.4x,
    luminance median 0.31x. The low luminance is the shaded street counted as built; to fix.
  - **Performance**: Manhattan at 300 m, 55 fps (p50 18.3 ms, p95 34.7; scene pass 16 ms, up from 13).
  - **Renders**: `renders/b16_*` to `b22_*`; before/after `renders/b21_pax_ba.jpg`, NYC `renders/b18_nyc_grid.jpg`.
  - **Second half of the night**:
    - **Fronts**: `buildings_tiles.py front_dirs` stores each building's bearing to the nearest TIGER road
      (`d`, within 60 m). A house's best-aligned wall facing it is its front (house wall style 1): front door
      in bay 1, a sectional garage door in bay 3 on ~45 %, a porch over bays 0-2 on ~35 % (deck, four
      columns, shed roof in the house's roofing, white ceiling). Brick-front colonials: 18 % of sided houses
      get the front wall in brick. Other walls of a house with a known front get no doors (style 2).
    - **Glass**: commercial windows reflect the real sky (`skyRadiance`) with a slight per-pane tilt, fading
      to the facades opposite when the reflection points low and dimmed low in canyons. Curtain walls have
      thin mullions and glass spandrels. Interior mapping behind commercial windows: ceiling with light panels
      (lights on in ~65 % of rooms), floor, side walls, back wall 4-7 m deep.
    - **NYC character**: fire escapes on 22 % of two-bay runs of brick punched walls (platforms, see-through
      balusters, drop ladders, the platform's shadow); stone cornices on towers; awnings over retail glazing.
    - **Palettes**: stone, precast and buff brick darkened (the aerial references are mid-greys and beiges);
      mid-rises shifted to brick. The 150 m oblique still measures luminance median 2.7x the references:
      from that height most built pixels are flat roofs, coloured from the ortho, which is pale. That is
      an ortho tone problem, not a facade one.
    - **Ground**: baked ortho shadows (dark, blue) lifted toward a neutral sunlit tone (`deshadow`,
      world.wgsl); forest canopy left alone. Shaded NYC streets went from navy to blue-grey.
    - **References**: census now 45 photos. 18 post-war suburb street views (`md_suburb`, mostly ranch
      houses, many Californian, so stucco is over-represented): brick ~31 %, vinyl ~23 %. House prior moved to
      vinyl 64 / brick 25. Towers: 3 Lower Manhattan tower photos (stone 48 %, glass 35 %) moved the tower
      prior to glass 44 / stone 36; too few to call calibrated. 11 Manhattan rows, 3 strip malls (stucco/EIFS first: shop prior moved), aerials.
      The Highsmith street query matched "Broadway and 14th Street" in other cities; fixed, and 27 wrong
      pulls moved to `photos/buildings/_rejected/`, marked in the ledger.
    - **Performance, re-measured after all of it** (machine load ~15 from other apps): Manhattan at 300 m
      54 fps (p50 18.6 ms), canyon_30m 54 fps, row_street_15m 60 fps. Interior mapping on every window had
      cost 22 fps at 300 m (32 fps; the per-pass GPU timer barely showed it, the frame interval did); it now
      fades out between 40 and 120 m, where a room is a few pixels anyway. A/B against the shader before
      the second half: 53.5 fps, so the rest of the night's facade work is free at this view.
    - **Facade metric, last round** (`facade_compare.py`, street kind, pavement left out, sim / refs):
      rowhouse street (row_street_15m vs 22 NYC street refs) detail fine 0.92, coarse 1.13, warm share
      1.02, contrast IQR 0.84, luminance median 0.56, chroma 0.64; tower canyon (street_2m + canyon_30m)
      0.82 / 1.13 / 0.08 (no brick there, as expected) / 1.20 / 0.74 / 1.05. Detail and spread meet the
      30 % target; mid-tone luminance and row-street chroma don't yet (the 15 % target). Shaded walls got a
      stronger neutral fill (0.5 -> 0.9 of sky luminance), which moved luminance 0.50 -> 0.56 and 0.59 -> 0.74.
    - **Material shares vs census** (priors, per type): rows brick 54 / stone 34 / painted 7 against
      56 / 40 / 4; towers glass 44 / stone 36 / precast 12 against 35 / 48 / 17 (3 photos): within 15
      points. Houses: brick 25 against 31; vinyl 64 against 23, but those references are mostly Californian
      ranches (stucco 28 %), so the vinyl gap is left on purpose until Maryland suburb photos turn up.
    - **Review sheets**: `renders/review_pax.jpg` (b13, before 5B.4, vs b31) and `renders/review_nyc.jpg`
      (b16, the first materials pass, vs b31), each with census references underneath.
    - **Textures**: WebP doesn't pay: lossless saves 4 %, lossy (4:2:0 chroma) wrecks the normal maps
      (mean error 12/255). Keep PNG; a GPU-compressed format (KTX2/BC7) would be the real saving.
  - **Not done**:
    - stoops on rowhouses (fronts are computed for houses only);
    - the facade metric on houses (no suburban references yet);
    - material-share check per type against a larger census;
    - window interiors;
    - a curtain-wall look past dark grids (mullion depth, spandrel panels);
    - trees standing in NYC roadways (`row_street_2m`): street trees from the CHM land on the carriageway;
      a road veto in the scatter;
    - texture compression for the 35 MB of material maps.

### 5B.5 The view from above
- **Do**:
  - Roof colour from the photo: drape the 0.3 m NAIP roof onto the 3D roof, shift it for lean, and take out
    the photo's shadows.
  - No doubled roofs: remove the photo's own roof beside the 3D one.
  - **NAIP is not a true ortho**: tall buildings lean away from the camera, by tens of metres in Manhattan.
    The photo shows their facades and deep shadows on the streets. Where 3D buildings stand, the ground is
    rebuilt:
    - streets, sidewalks and plazas from TIGER and the masks, as materials;
    - the photo kept only for low-frequency colour;
    - no photo shadows under the sim's own.
- **Done when**: no doubled roofs or leaning photo facades in a 1 km² scan of each region; roof ΔE vs the photo
  < 5 at 400 m nadir.
- **Result (2026-12-18)**: drape and water fix done; lean correction and ground rebuild not done.
  - Roof drape: roofs up to 25 m, and roofs up to 60 m that are 4+ heights wide, take the ortho itself (1.25 m,
    the region's level-11 colour tiles plus an 80 m border from the neighbours, so roofs crossing a tile edge
    are covered; one texture layer per nearby level-9 tile, 24 layers, slots follow the camera). Rooftop boxes
    on draped roofs take it too. Other roofs keep their median colour.
  - Roof ΔE (`tools/metrics.py buildings <r> renders/<tag>`, CIE76 after one luma gain per shot, median, < 5
    passes):

    | shot (400 m nadir) | before drape | now |
    |---|---|---|
    | pax suburb (52 roofs) | n/a | **2.4** pass |
    | pax base core (12) | n/a | 11.9 |
    | NYC suburb (21) | 8.5 | 5.2 |
    | NYC downtown (8) | 5.1 | 6.5 (tall roofs 4.7) |

    The pax core misses are bright industrial roofs: in linear light the ground renders at 2.4x the photo and
    these roofs at 1.5x, so the tone curve's shoulder squeezes them toward white and one gain can't undo that.
    It's the capture exposure, not the roof colour; a fair check would compare before tone mapping.
  - Water on streets: NAIP read shadowed street canyons as water. The imagery bake now keeps water only where
    the hydro-flattened DEM is level over 25 m (streets 0.4-1.1 m of relief, open water 0.00), and only vetoes
    it on TIGER streets and building footprints, so unflattened creeks keep theirs. NYC rebaked; pax not
    (its bake predates the change and has no street water).
  - Not done: lean correction for tall roofs, removing the photo's leaning facades and shadows, rebuilding the
    ground under tall buildings.

### 5B.6 Light in streets and canyons
- **Do**:
  - Ambient occlusion per building (baked) and at contact with the ground.
  - Sky visibility in street canyons: today's ambient light is unoccluded, so canyons look too bright.
  - Long tower shadows: check the cascade reach (now up to 16 km).
  - Bounce light from sunlit facades into shaded streets.
- **Done when**: street-canyon luminance at 2 and 30 m within 15 % of references.
- **Result (2026-12-18)**: first pass.
  - Walls lose sky light low in a canyon: ambient x 0.45 at street level rising to 1 over ten floors (houses
    0.7 at the base). A heuristic from height on the wall, not a baked sky-visibility field.
  - Not done: per-building baked AO, ground AO at wall bases, bounce from sunlit facades, the luminance check
    against references.
- **Result (2026-12-19)**: canyon light from the real opposite building. The building worker casts a ray from
  each wall across the street (60 m) and packs street width and the opposite eave height into the wall normal's
  length; the shader takes sky visibility from it, adds bounce off the sunlit opposite facade and a neutral fill
  on shaded ground. Street luminance vs photos (`tools/facade_compare.py`): row street 0.56 -> 0.80, street +
  canyon 0.74 -> 0.69 (the canyon frame is dominated by shaded street and dark glass). Target within 15 %: open,
  moved to 6.2. Baked per-building AO: not done (not needed so far).

### 5B.7 Scale and performance (Manhattan is the test)
- **Do**:
  - GPU culling and an LOD chain like the trees:
    - LOD0 detailed within ~300 m;
    - LOD1 textured shells;
    - LOD2 merged blocks.
  - Instanced window and rooftop modules.
  - Hi-Z occlusion culling (canyons hide most buildings).
  - Per-tile streaming within the 8 GB budget.
- **Done when**, on the reference machine:
  - ≥ 45 fps over Lower Manhattan at 300 m;
  - buildings ≤ 3 ms GPU at 150 m over the pax suburb and ≤ 8 ms at 300 m over Manhattan;
  - no visible LOD pop (frame ΔE < 2 in a fly-by).
- **Result (2026-12-18)**: frame rate met; LODs not built.
  - Building tiles are culled per pass: camera frustum, and each shadow cascade's square. Lower Manhattan at
    300 m (`perf_manhattan_300m`, 1280 x 800): 30 fps before, 56 fps after (p50 17.8 ms) while 8 build
    processes ran; on a quiet machine **60 fps (vsync), p50 16.7 ms, p95 33.4 ms**. GPU: shadow cascades 12 ms
    (0.8 ms without buildings), scene 13 ms. 27,400 parts, all loaded.
  - Not done: LOD chain, instanced modules, Hi-Z occlusion, the per-pass building GPU budgets.

### 5B.8 Sign-off
- **Validate**: blind A/B (`ab.html`, as for the forest) at 150 and 400 m nadir and at 150 m oblique, pax and
  NYC; review sheets per building type at 8, 30, 150 and 400 m.
- **Done when**: you pick the photo no better than 75 % of the time; 5B.2-5B.7 criteria met.

---

## Phase 11: Fast builds: a region in minutes (added 2026-12-19)
Numbered 11 so the numbers of Phases 6-10 (and everything that points at them) stay as they are; it runs
right after 5B (see Phase 10's order).

**Goal**: pick a place and fly it minutes later. Today a cold 100 sq mi build takes ~75 min (pax) to 3 h+
(Boulder), and a code change often means hours of re-baking. The pipeline was meant to be quick and
lightweight; every stage gets a time budget and anything slow becomes opt-in.

**Where the time goes now** (pax, R1, 100 sq mi, M1 / 8 GB; from 2.10, 4.x and 5B):
| Stage | Time | Bound by |
|---|---|---|
| Downloads (imagery, elevation, surroundings, side by side) | ~6 min | network |
| Terrain | 5.3 min | CPU |
| Imagery bake (colour + masks, AVIF) | 21 min (10 min for NYC's smaller area) | CPU (encoding, to be confirmed) |
| Lidar products (EPT streamed from S3) | ~42 min (~30 alone); Boulder ~3 h at 21.6 pts/m² | network + PDAL |
| Buildings | 4 min (7 processes) | CPU |
| Trees (detect + understory, 1.7 M trees) | 30 min | CPU, Python |
| Seal | 30 s | disk |
| Newer LAZ-only lidar (opt-in since 2026-12-19) | 4-5 h | rockyweb: ~100 KB/s per connection |

**Targets** (Done when, on the same machine):
- 10 sq mi region, cold: **under 3 minutes** to flyable at full detail.
- 100 sq mi region, cold: flyable around the centre in **under 5 minutes**, full detail everywhere in **under
  15 minutes**.
- Warm rebuild after changing one stage's code: **under 2 minutes** for that stage over the whole region.
- No stage over its budget without saying so: the build prints each stage's time against its budget.

### Results (2026-12-19, M1 / 8 GB, 11.8 MB/s line measured from S3)
**Verdict**: the targets are not met on this machine. Cold builds are 2-3x faster than before, look-dev runs
take seconds, and every stage prints its time, cores, bytes and bound-by against a budget. What is left is
measured: a 10 sq mi region at full detail needs ~6 700 CPU-seconds and ~9 GB of downloads (~19 min of CPU on
this M1's ~6 effective cores, ~13 min of line), so "3 minutes" would need ~6x less work per km² or a much faster
machine and line. The levers left are filed in Open threads ("After Phase 11").

| Build | Before | Now | Notes |
|---|---|---|---|
| pax_dev, 2 sq mi (26 km² baked), cold | 23.1 min | **7.9 min** | tiles checked identical or explained, stage by stage |
| luke10, 10 sq mi (105 km² baked), cold | (not built before) | 32.7 min, then ~24 min | second figure: lidar beside the imagery, detail reach (44 of 64 lidar tiles) |
| pax, 100 sq mi, flyable around the centre | ~75 min (whole build) | **7.4 min** after downloads (+~4 min of downloads cold) | `--centre-first`: terrain 94 s, then imagery, lidar, buildings, trees over 3 km (343 s), seal |
| pax, 100 sq mi, whole region | ~75 min (2.10's table sums to more) | 50.5 min | downloads cached; imagery 31 min with lidar (14 min, 9.9 GB) beside it; trees 5 min, buildings 4 min |
| Look-dev `--area 600 --force buildings,trees` (pax_dev) | whole-region rebuild | **22 s** | imagery for the same area: 8 s |
| Warm one-stage rebuild, pax_dev | | bake_terrain 9 s, bake_imagery 68 s, bake_surroundings 28 s | 10 sq mi: imagery 7 min (over the 2 min target) |

**Per stage, luke10 cold** (first run; luke10 = Luke AFB, 33.535, -112.383, radius 1.78 mi; the test region was
deleted afterwards to save space: add it back to regions.json to rebuild it):
| Stage | Wall s | Cores | Bytes | Bound by |
|---|---|---|---|---|
| fetch (elevation 52 s, imagery 156 s, 10 m ring 96 s, side by side) | 156 | 0.2 | 2.0 GB | network (USGS 502s, Planetary Computer 5.9 MB/s) |
| fetch_far (40 m ring, background) | 219 | 1.1 | 0.9 GB | USGS NAIP server (capped; hidden behind the bakes) |
| bake_terrain | 64 | 3.6 | | CPU |
| bake_imagery (256 blocks) | 427 | 3.8 | | CPU (4 workers; 6 and 8 were slower: memory) |
| lidar (64 tiles, 18.6 pts/m²) | 910 | 3.2 | ~11 GB | network: 8.1 GB for 44 tiles at 9.2 MB/s on the re-run |
| bake_surroundings | 28 | 6.5 | | CPU |
| buildings | 242 | 5.4 | | CPU |
| trees | 112 | 5.3 | | CPU |
| finalize (seal) | 4 | 1.7 | | disk |

**What changed** (each speed-up checked tile by tile against the previous build):
- 11.0: per-stage timer (wall, CPU incl. children, bytes per host, machine network unwrapped from macOS's 32-bit
  counters, disk, bound-by, budget) in the build state; `region.py timings`; `FS_CACHE` / `FS_REGIONS` for cold
  builds in a scratch folder.
- Downloads: all elevation rings and region chunks side by side (195 → 33 s on pax_dev; one big request beats
  many small ones on 3DEP); the 10 m ring's gaps filled from the 40 m ring instead of the USGS 10 m service (the
  gap fill took ~500 s for 0.4 % of the pixels); the 40 m ring fetched in the background and baked after the
  imagery (`fetch_far`, `bake_surroundings`).
- Terrain and imagery: tiles written on 8 threads; imagery filters in strips (worker peak 1.65 → 1.1 GB, so no
  swapping at 4 workers). AVIF speed 9 rejected (2x faster, ~4 dB PSNR worse; 3.0's decision stands).
- Lidar: `hag_dem` (height above the 3DEP DEM, ~40 % less CPU after the read, median 4-7 cm from `hag_nn`)
  beyond the hero radius only (pax's DEM is 2024 and its EPT 2014); the unused veg raster is opt-in (`--veg`);
  6 jobs; a memory budget (whole machine; 70 % was slower); lidar runs beside the imagery bake (luke10: 979 s for
  both vs 1286 s one after the other). Without a water mask yet, every tile counts as land.
- Detail reach (11.1): lidar, buildings and trees cover the circle plus the 1 km skirt, not the corners of its
  rounded bounding square (luke10 64 → 44 tiles, pax 256 → 224). regions.json `"detail_m": "square"` restores the
  whole square.
- Trees: neighbour CHMs read as windows (a tile 24.5 → 8.5 s, same trees); understory seeded with crc32 instead of
  Python's randomised `hash()` (outputs now repeatable; jitter differs from earlier builds). Buildings: plain-float
  `ortho_simplify` and windowed neighbour reads (same output).
- Build order: roads and airfields now run before the imagery and buildings (a cold build ran buildings before
  roads, so its output differed from a rebuild).
- 11.5: `region.py build <slug> --area x,y,r|r --force/--stages ...` (look-dev: only the tiles touching the circle;
  the region is sealed after, so it flies at once); stage code stamps: changing a stage's files marks it and what
  depends on it stale (printed every build; `--stale` re-runs them); tree_detect `--only` merges into the
  manifest.
- 11.1: `--centre-first auto|on|off` (auto for regions wider than the hero radius + 1.5 km): imagery, lidar,
  buildings and trees over the hero radius, seal, then the whole region.

### 11.0 Measure first
- Per-stage timer in the build state, split into network wait, CPU and disk, plus bytes downloaded.
- Profile the Python stages (py-spy) on pax and a 10 sq mi region: find the few functions that dominate.
- Measure the floor: bytes each source must send for 100 sq mi (imagery ~0.4 GB; EPT lidar to be measured)
  and the throughput each host gives us. That says what "minutes" can mean on a given connection.
- **Done when**: a table of stage, time, bound-by, bytes, written here; the targets above re-checked
  against the floor.

### 11.1 Detail where it's needed (biggest lever)
- Full density only inside a hero radius (the airfield, the start point); outside it, read the EPT at a
  coarser octree depth (`--ept-res`, already in `lidar_tiles.py`) and run the cheaper paths for trees and
  buildings. A 100 sq mi region rarely needs full lidar density at its far edge.
- Build the centre first and make the region flyable as soon as it is done; the rest fills in behind,
  tile by tile, nearest first (the sim already streams tiles).
- Skip work with no result: all-water tiles, tiles with no candidates for buildings or trees.

### 11.2 Lidar
- One PDAL pass per tile already writes all three products; check point decoding vs network, and tune the
  number of jobs to the network (more readers) rather than to the cores.
- Lidar products on one national grid (not each region's own grid), so overlapping regions reuse tiles
  (2.10 found lidar isn't shared between pax and pax_north).
- Slow sources stay opt-in: LAZ-only projects (`--laz`), anything over its budget. When USGS publishes a
  project as EPT/COPC, use it by default.

### 11.3 Imagery bake
- Profile the 21 min: likely the AVIF encoder. Try a faster encoder speed setting (check the size and
  quality cost with 0.2's metrics), more processes, or encoding the coarse levels from the finished fine level
  instead of re-reading the sources.
- Drop intermediate full-region rasters (`colour_region.raw`, 1 GB each) where tiles can be made directly.

### 11.4 Trees and buildings
- Trees (30 min) are the slowest bake: vectorise or compile the hot loops (NumPy / Numba), process tiles
  in parallel like buildings, and skip tiles without canopy.
- Consider generating trees at load time from the CHM on the GPU (the sim already culls and draws them on
  the GPU), removing the bake.
- Buildings: keep under 5 min for 100 sq mi as roof work (5B) adds steps.

### 11.5 Caching and partial rebuilds
- Each stage's output keyed by its inputs and its code version: change the building code and only buildings
  re-run; change one area and only its tiles re-run.
- A `--only` area and `--stage` option everywhere, so look-dev iterations are seconds, not a region rebuild.

### 11.6 Sign-off
- **Validate**: cold builds of a 10 sq mi and a 100 sq mi region (R1 and a new one) with the per-stage table;
  a warm one-stage rebuild; blind check that the fast build looks the same as today's full build near the
  centre (0.2 metrics within tolerance).
- **Done when**: the targets above are met, or the gap is explained by measured network limits.

---

## Phase 6: Cultural features up close

These carry over the open items from GOALS.md, and treat every man-made feature the way Phase 5 treats
trees: a review sheet per feature (8 m, 30 m, 150 m, 400 m) next to reference photos of the same feature
type, with numbers where they can be measured.

### 6.1 Road and parking markings
- **Do**: markings from TIGER road class (centre lines, edge lines) and detected parking stalls; car
  shadows in the photo replaced (removed from the photo, optionally 3D cars).
- **Validate**: 8 m and 30 m shots on a road and a lot vs reference photos.
- **Done when**: markings sit on the asphalt (offset < 0.5 m from the photo's lines where visible); no
  smeared car shadows at < 30 m.

### 6.2 Buildings
Moved to its own phase, **5B** (2026-12-18).

### 6.3 Fields, fences and hedgerows
- **Do**: crop rows and tillage direction from the photo's dominant texture orientation; field edges,
  fence lines and hedgerows (lidar 0.5–4 m linear features); bare-soil and stubble materials by season.
- **Done when**: at 30 m and 150 m, row direction matches the photo in >= 90 % of fields; hedgerows present
  where the lidar shows them.

### 6.4 Power lines, towers and obstacles
- **Do**: towers, masts and stacks from the FAA Digital Obstacle File (public domain, with heights);
  transmission lines from public-domain federal data (licence checked per source) or the lidar (wires show as
  linear returns); pylons and sagging catenary wires; aviation lighting.
- **Done when**: every DOF obstacle in the region exists at its height ± 2 m; lines follow their corridor in
  the photo within 3 m.

### 6.5 Cars, bridges, small structures
- **Do**: parked cars on detected stalls (and the photo's cars removed), moving traffic later; bridges as
  decks from road class and lidar; light poles, signs, piers and docks where the data has them.
- **Done when**: no photo-car smears at < 30 m; bridges have open space beneath them in the 8 m shots.

### 6.6 Water
The runtime already finds water (NDWI, colour alpha) and shades its own; the photo is only a tint (and since
format v2 it is smoothed under water). What's missing is that every water body looks the same.
- **Do**:
  - water type and flow from the USGS National Hydrography Dataset (public domain): stream, river, lake,
    pond, reservoir, bay/estuary, with flow direction on flowlines; the water mask from NDWI and NHD outlines
    together (fixes dark asphalt read as water, adds streams narrower than the photo resolves);
  - looks by type: flow-aligned ripples and foam on rivers and streams, near-still ponds with sharp
    reflections, wind waves on lakes and bays scaled by fetch, small streams mostly hidden under canopy;
  - colour by depth and turbidity (dark centre, lighter or browner margins), calibrated on reference photos;
  - shorelines: wet band, foam lines on lakes and bays, banks meeting the water without a step.
- **Validate**: 30 m, 300 m and 1500 m shots of one water body of each type in R1–R3 vs reference photos.
- **Done when**: shoreline matches the water mask within 2 m; reflections and colour within 15% of
  reference photos at 300 m; each water type recognisable in a blind sort of the 300 m shots.

### Phase 6 results (2026-12-19, closed)
New build stages after trees: `water, features, obstacles, bridges, fields` (tools/rb/*.py). Run on pax_dev,
pax, nyc and boulder, except `features` (pax_dev only; see Open threads). Shot sets: pax_dev `p6_water`,
`p6_roads`, `p6_obst`; pax `p6_water`, `p6_fields`, `p6_bridge` (tools/feature_shots.py makes 8/30/150/400 m).
- **6.1 markings** (pax_dev): 882 paint lines (52 km) and 3,337 stall lines fitted to the photo's own lines:
  offset mean 0.031 m, p95 0.159 m (target < 0.5 m). 7,020 photo cars removed (inpainted; originals in
  cache/<slug>/c_orig) and drawn as 3D sedans, SUVs and buses (src/cars.ts). No smears at 8/30 m. **Pass.**
- **6.2 buildings**: NYC facade reassignment fixed: facades seeded by position; walk-up offices and shops
  (<= 6 floors) and 6-9 floor mid-rises are masonry, not curtain glass (row_street_15m brick and limestone).
  The 5B deferrals stay in Open threads.
- **6.3 fields**: row direction per 10 m block from the photo, one direction per field; farmland only
  (LANDFIRE EVT Agricultural >= 30 % of the patch; nyc's park lawns had rows before). An independent
  re-measure on the 0.31 m photo agrees within 15 deg on pax 39/41 striped fields (95 %), boulder 15/15.
  0.76 m rows drawn near the camera, gone by ~100 m where the photo's own streaks take over. Hedgerows:
  thin 0.5-4 m lidar runs along field edges get shrubs; pax coverage 16 % -> 82 %. **Pass.**
- **6.4 obstacles**: FAA DOF (public domain), snapped to the lidar peak when >= 20 m tall; drawn at the DOF
  height with FAA paint and lights. Lidar vs DOF median: pax 1.5 m, pax_dev 1.9 m, boulder 1.2 m, nyc 9.2 m
  (rooftop antennas). Power lines from the lidar's wire returns (HIFLD rejected: licence unclear): pax 7.6 km
  transmission + 12.5 km distribution, boulder 13.6 + 25.2 km, nyc none (dense cities skipped: all 34 nyc
  hits were elevated rail, catenary, pier roofs). Lines fitted on the wires (RDP 4 m); overlays on the photo
  (pax_dev, boulder) follow the corridors, substations and tower shadows; trees cleared from corridors.
  **Pass** (corridor offset checked by eye on overlays, not measured per line).
- **6.5**: cars as 6.1. Bridges from the road envelope over the hydro-flattened DEM with abutment and paved
  checks: pax 3 (all real in the photo), nyc 69, boulder 43, pax_dev 0 (culverts, checked by profile). 8 m
  shots under the pax decks show open space beneath. **Pass**, with the ground-under-deck deferral below.
- **6.6 water**: NHD types (stream, river, pond, lake, bay, marsh) with flow; looks by type. Colour from the
  photo plus type tints: river/land ratio 0.76 vs the orthophoto's 0.72 (was 0.49); pax bay at 300 m
  (81,95,95) vs the Swan Island reference water (92,110,101), within 12 %. Shorelines follow the 0.31 m
  photo mask, NHD fills at 2.5 m coverage; marsh-creek foam steps fixed. Blind sort: by my sort of the 300 m
  shots each type reads differently (green still pond, fetch-wave lake, wind-lane bay, flowing river, creek in
  marsh grass); a real blind sort is on your list. **Pass, pending your sort.**

---

## Phase 6B: More biomes: urban, desert, mountain, wetland
*Added 2026-12-18 at your request.* Everything up to Phase 6 is tuned on R1 (eastern forest and coast) and R2
(Front Range). Phase 7 then checks R3–R5 "with no code changes beyond species", but a downtown or a desert
needs things that don't exist yet. This phase builds them, one biome at a time, the way Phases 4–6 did for
forest: real data first, then assets checked against photos. Public domain / CC0 only, as everywhere.
**Organised by vegetation class, not by region (decided 2026-12-20).** The goal is any area in the lower 48, so
every look is keyed to a class read per 30 m cell from LANDFIRE EVT (national, public domain):
`tools/rb/veg_palettes.json` maps EVT groups to palettes (west_dry_pine, west_fir, lodgepole, subalpine,
pinyon_juniper, southern_pine, default broadleaf, ...), and `forest_type.png` stores class + palette per cell.
Test regions are check sites for a class, never tuning targets: a fix must be generic (GOALS.md).

### 6B.0 Carried in: western conifers (from 4.7, 2026-12-19)
- Boulder's foothills are 99.5 % conifer (LANDFIRE). Build a ponderosa pine and a Douglas fir in the Blender tree
  generator (conical, open, olive), then turn on the LANDFIRE forest type (`?ftype=1`, `tools/rb/forest_type.py`)
  by default and rerun 4.7's top-down check on Boulder (crown radius and R/G failed with the loblolly models).
- **Status (2026-12-21): done except two 1500 m near-misses on Boulder** (crown radius +21.6 %, limit 20 %; gap
  fraction -0.094, mostly aerial perspective, see below). 400 m passes on Boulder and pax; pax 1500 m sits at the
  gap limit (-0.050) and passes crown and R/G.

  Done:
  - Species: `ponderosa_pine` and `douglas_fir` (tools/blender/trees/species), checked against 8 PD/CC0 photos
    each (reference/trees/photos, ledger.json; gitignored). Needle crowns pass part of the sun in the shadow pass
    (`crown_transmittance` 0.4 / 0.25) and scatter less light inside the crown than broad leaves
    (`canopy_scatter` 0.2; the broadleaf bounce made shaded sides half as bright as lit ones).
  - National palettes: `veg_palettes.json` + `forest_type.py` (RGB png, palette share in the manifest). `ftype` on
    by default. Rebaked boulder, pax, nyc.
  - Scatter: lidar segments in western conifer stands split into crowns by sunflower placement, then relaxed apart
    to touching; hash-ordered truncation at the tile cap (thins evenly); far tiles not split; lidar-void fill where
    the density raster says forest and the lidar shows nothing for 6 m (steep slopes where ground follows crowns).
  - Impostors: shaded where the view ray meets the crown ellipsoid (self-shading by the crown's own normal; the card
    runs through the tree's middle), sky seen by that surface, transmittance in the shadow pass.
  - Terrain: NAIP water only on flat ground (the water test fired on shaded slopes); forest floor shade at coarse
    shadow texels (`FLOOR_VIS`) and canopy-transmitted fill where the map resolves crowns (`FLOOR_FILL`); the photo's
    own slope shading divided out with the flight-date sun (`captureSun`, world.ts; `DL_SKY`).
  - Forest floor (`floor` stage, tools/rb/floor.py -> regions/<r>/floor.png, 10 m): the colour of the photo's
    sunlit open ground (lidar nDSM < 1 m, off crown edges, brighter than 0.9x its surroundings) within 30 m, else
    90 m at half weight. The terrain uses it as albedo under forest where trees are drawn (fading out with them),
    instead of the photo's own crowns and shadows. pax 0.20 of the square covered (nDSM only near the hero area),
    boulder 0.96, nyc 0.82.
  - Renderer, all views: cascade 0 fitted to the depth actually in view (world node boxes + the jet's sphere;
    1.1x ladder). From 1500 m AGL its texels went from ~2 m to ~0.8 m. Terrain LOD ranges scale with zoom
    (narrower than 75 deg), as the tree scatter already did: the 40 deg nadir shots drew 0.6 m imagery at 1.2 m
    texels blended with the 2.4 m parent, and the forest floor was 3-4 m mush.

  Results (4.7 top-down, photo sun; tolerances gap ±0.05, crown ±20 %, R/G ±0.05):
  | | before 6B.0 | after |
  |---|---|---|
  | Boulder 400 m: gap / crown / R/G | +0.038 / +0.659 / -0.113 | -0.034 / +0.082 / -0.028, **pass** |
  | Boulder 1500 m | -0.045 / +0.889 / -0.105 | -0.094 / +0.216 / -0.040, fail (near) |
  | Boulder 1500 m, no floor, without aerial perspective | | +0.011 / +0.317 / +0.004 |
  | pax 400 m | pass | -0.030 / -0.073 / -0.024, pass |
  | pax 1500 m | gap -0.069 fail | -0.050 / -0.005 / -0.014, at the gap limit |
  Before/after sheet: photo, before, after at 60 / 150 / 400 / 1500 m (scratchpad of 2026-12-21; regenerate with
  `sim.sheet` on the before commit 4a2a1be^ and now).

  Not done / why:
  - Boulder 1500 m crown +21.6 % (was +31 % before the floor layer). Drawn crown cover matches the lidar (60 % vs
    the segments' 65 %, 900 crowns/ha from 118 segments/ha). Left: the render's dense stands still read as one dark
    mass where the photo shows separate crowns; tried and dropped (no effect): Beer-Lambert darkening with depth
    in the crown, a higher self-shade floor, 4096 shadow maps (+36 % instead of +43 %, 4x memory).
  - Boulder 1500 m gap fails mostly with aerial perspective: the render adds ~1.5 km of Rayleigh in-scatter
    (blue shade pixels), the reference NAIP was haze-corrected at bake. Not a tree error; the 4.7 protocol could
    compare surface reflectance (render without aerial perspective) at 1500 m. Your call.
  - `CAN_C0..C2` not refitted. A 16-view probe on Boulder (4 heights x 4 sun-relative directions, 2.2 km slant,
    trees on/off) gave trees/ground ratios from 0.4 to 2.5 per view: in mountains the view centre lands on ridges,
    rock and occluding slopes. Needs a probe that averages forest-mask pixels only, over flat-ish forest.
  - Oblique forest views (60 m, 150 m) came out darker than before; no oblique photo reference yet to judge them.
  - Build-runner gotcha hit here: `region.py build <r> --force floor` also runs every stale stage before it; on pax
    that started `features` (car inpainting, ~5 h) and edited 118 colour tiles before it was stopped. All were
    restored from `cache/pax/c_orig` (hashes matched); the book and the two paint files are in the session's
    scratchpad. Run a single stage by calling its function (`rb.floor.st_floor(spec.load(r))`) when others are stale.
  - Seen in the gallery, not investigated: a few lime-green trees among Boulder's conifers (default palette?),
    white specks on the hills in Boulder's jet_side.

### 6B.1 More test regions
- Keep R1–R5. Add, for later: R6 NAS Fallon, NV (high desert, sagebrush, playa, Navy ranges), R7 NAS Whidbey
  Island, WA (Douglas fir, wet coast), R8 a Gulf coast swamp (e.g. NAS Pensacola or the Atchafalaya: cypress,
  marsh), R9 a sprawling Sun Belt city edge (e.g. Dallas–Fort Worth: freeways, warehouses, subdivisions).
  Swap any for your own picks.
### 6B.2 Urban
- **Do**: tall buildings come from 5B (tested in Lower Manhattan). This item adds the rest of a city: street
  trees from the lidar, freeway interchanges and elevated roads (TIGER + lidar heights), Sun Belt sprawl (R9).
- **Done when**: R9 passes 5B's criteria; 150 m and 1500 m sheets vs photos; frame time held at
  ≥ 45 fps over downtown at 300 m.
### 6B.3 Desert and dry land
- **Do**: ground materials for desert pavement, washes, caliche and rock outcrops (from imagery + slope);
  sparse shrub scatter (creosote, sagebrush, mesquite) from the lidar CHM and the 4.6 fallback where there
  is no canopy; cacti, Joshua trees and planted palms in Blender (Phase 5 pipeline); irrigated fields and
  lawns that read as green islands.
- **Done when**: R4 and R6 pass 4.7's top-down criteria at 400 and 1500 m and the 0.2 colour metrics vs NAIP.
- **Status (2026-12-21): in progress. The Sonoran look-dev site passes; R4 (full) and R6 are not built.**
  luke_dev (D2, 0.8 mi around 33.545 N 112.47 W: creosote flats, a mesquite / palo verde wash, a canal, a farm edge
  and a subdivision) passes the top-down criteria and the colour metrics at 400 and 1500 m:

  | luke_dev vs NAIP (photo sun)  | plant cover | plant radius | plant R/G | view R/G | view B/G |
  |-------------------------------|-------------|--------------|-----------|----------|----------|
  | 400 m                         | +0.019      | -7.5 %       | +0.041    | +0.002   | -0.007   |
  | 1500 m                        | -0.012      | +4.0 %       | +0.008    | -0.004   | +0.011   |

  Fine detail (0.2 hf) +4.6 % / -3.1 %. Before/after sheet: session scratchpad `p6b3_luke_dev_before_after.jpg`
  (photo | before 6B.3 | now at 400 m, 1500 m, 150 m oblique, 8 m).

  Tolerances as 4.7 (±0.05, ±20 %, ±0.05). `metrics.py topdown` scores nadir shots named `dry_*` this way
  (`topdown_dry`): open shrubland has no canopy to find gaps in, so cover is the share of open ground darker than
  0.8 x its 15 m median (plants with their shadows), radius is `crown_sizes` on the inverted luma, R/G is of those
  pixels. The reference ortho now reads the photo as baked, not the features stage's edits (`_photo_of`); scores
  taken against edited tiles before that were wrong.

  Done:
  - Exposure metering (renderer.ts, composite.wgsl `meter`): bright scenes are turned down to a mean of 0.21
    (gain 0.25-1; forests and snowless scenes unchanged, 4.7 on Boulder and pax unchanged). Desert at a fixed
    exposure was R/G -0.06, B/G +0.05 at 1500 m (ACES shoulder); metered, both within 0.01.
  - Lidar shrubs (tools/tree_detect.py `dry_shrubs`): in dry palette cells (desert_scrub, sagebrush, chaparral,
    sparse) the lidar alone decides; the photo's material mask called the plants bare ground and kept ~2 %. Every
    0.4-3 m CHM blob is a record. luke_dev: 543k shrubs (207/ha, median 1.0 m, r 1.7 m; the lidar's own count is
    ~200/ha, 20 % cover) and 21.7k trees.
  - Buildings: in dry cells a roof must be unvegetated and smooth (NDVI < 0.08, roughness < 0.35 m); dormant
    mesquite passed as roofs (200-600 per lidar tile in open desert, now 5-36).
  - Species (Blender, USFS FEIS forms, PD photos in reference/trees/photos): creosote, foothill palo verde (green
    bark), velvet mesquite. `desert_scrub` draws low growth as creosote and lidar trees as palo verde / mesquite.
    Great Basin: `sagebrush` (big sagebrush, junipers as its trees) and a new `salt_desert` palette (LANDFIRE salt
    desert, greasewood flats, shadscale; greasewood), appended last so stored palette indices hold. Mojave,
    Chihuahuan and chaparral still use the eastern shrub rules. tree.py: forked limbs end at min(3 cm, 0.4 x base);
    shrub limbs had widened upward to a fixed 3 cm tip (creosote rebuilt; luke_dev scores unchanged).
  - Colour: dry plants take the photo's colour under them (1.25 m tiles, decoded unpremultiplied: the alpha is the
    water mask) through the shader's leaf model, leaf albedo capped at 0.18 (dry-season creosote / bursage, USGS
    spectral library range 0.1-0.2); uncapped they were cream-white from the side.
  - Photo shrubs out (features stage `shrubs_out`): the finest two colour levels lose the photo's own shrubs and
    their flight-date shadows (lidar CHM >= 0.4 m, swept along the shadow), filled with the soil within ~5 m;
    thickets with no soil near keep the photo. Without it each 3D plant stood beside its painted twin.
    `FEATURES_ONLY=shrubs` runs just this (luke_dev ~25 min; the full stage with cars is ~7 min a lidar tile).

  Not done:
  - R4 full region (5.6 mi; build-time: features ~7 min a lidar tile, ~10 h for ~85 tiles) and R6 Fallon
    (Great Basin: sagebrush, rabbitbrush, greasewood, playa; needs a spec in tools/regions.json, a dev site first
    and the species).
  - Eye level: the ground is the photo's 0.3 m texture, smooth and featureless at 2-8 m (desert pavement, gravel,
    wash sand and caliche materials are the next item); creosote leaves read too broad at 2 m.
  - Cacti (saguaro, cholla), Joshua trees, planted palms; irrigated fields and lawns are the photo's own green today.
  - luke_dev's `features` stage ran shrubs-only (no road paint, cars); run it whole before luke_dev is used for
    anything else.
  - Two mesquite crowns still pass as 3 m houses at (18, 21) and (48, 25) in luke_dev: their LANDFIRE cell is
    `grassland`, not a dry palette, so the dry roof test doesn't apply. The lidar's vegetation-only CHM can't veto
    roofs here: the 2020 Maricopa lidar leaves buildings unclassified, so the CHM holds every house (tried; it removed
    3/4 of the subdivision). Next idea: roof planarity at 0.5 m (a plane fit's residual), for every class.
  - Reference photos for the Great Basin (reference/trees/photos, PD/CC0, ledger): big sagebrush 12, greasewood 8,
    Carson Sink aerials 8; none yet for shadscale or rabbitbrush. Specs added: `fallon_dev` (D3, 39.395 N
    118.655 W, Lahontan playas ecoregion; NAIP 0.6 m, 2020 lidar 5.2 pts/m2) and `fallon` (R6).
  - fallon_dev is built and sealed (2026-12-21, every stage but `features`), and **does not pass**. LANDFIRE: 57 % salt
    desert, 28 % sparse, 5 % desert scrub. Only 2,951 shrubs came out of the lidar (luke_dev: 543k): 5.2 pts/m2 against
    18, plants ~1 m wide, and the 0.4 m floor plus the opening removes them; the photo plainly shows thousands. The
    400 / 1500 m scores (cover +0.067 fail / +0.030, radius +10 / +8 %, R/G +0.04 / +0.03) mean little: the render is the
    photo's own painted shrubs. Next: place shrubs from the photo's dark spots (0.6 m, darker than 0.8x their 15 m
    median) in dry cells where the lidar is under ~8 pts/m2, heights from the nDSM; then `FEATURES_ONLY=shrubs`.
    A top-down score should also be taken with the plants hidden, to catch this case. Shots:
    `reference/regions/shots/fallon_dev/dry.json`. At 8 m the ground is a blur (0.6 m photo), as at luke_dev.
  - Fixed 2026-12-21: the dry species had leaked into the shared open-grown list, so lone trees everywhere drew as
    mesquite and palo verde (12k in one Boulder view; pax and nyc too). They are now drawn only by palettes that name
    them. Lone trees near western conifer stands follow those stands (`westNear`), the old cedar model has conifer
    shading, and treeless palettes (salt desert) drop tall lidar blobs (poles). Boulder and pax top-down scores
    unchanged (Boulder 400 m pass, 1500 m gap -0.094 / crown +22 %; pax 400 m pass, 1500 m gap -0.051 against 0.05).

### 6B.4 Mountain, snow and wetland
- **Do**: talus, cliffs and alpine meadow by slope and elevation; a snow line (season-aware, with 7.2);
  marsh grass, cypress and tidal flats for R8.
- **Done when**: R2 above treeline and R8 pass the 0.2 metrics vs NAIP; 8 m and 150 m sheets vs photos.

---

## Phase 12: Review of everything built so far: frame rate, storage, build speed (added 2026-12-21)
Goal (user, 2026-12-21): go back over all completed phases, fix and improve what can be, with special emphasis on
frame rate and storage. Yardstick: a full East Coast build smaller than 350 GB (another product's size) at this
terrain quality.

### 12.0 Where storage stands (measured 2026-12-21, region folders, 419 km2 each)
| MB per km2 | pax (~40 % water) | boulder (all land) |
|---|---|---|
| colour L13 (0.31 m) | 1.25 | 2.04 |
| colour L12 (0.62 m) | 0.32 | 0.57 |
| colour L11 + L10 | 0.09 | 0.18 |
| material masks | 0.32 | 0.59 |
| heights (L9-L11) | 0.22 | 0.39 |
| trees, understory, veg | 0.07 | 0.11 |
| buildings | 0.01 | 0.02 |
| **total** | **2.28** | **3.88** |

- East Coast = the 14 Atlantic states' land (ME to FL, without PA, VT, WV), ~903,000 km2: **~2.1 TB at pax's rate,
  ~3.5 TB at Boulder's**. 350 GB is **0.39 MB per km2**: 6-9x smaller. Estimate only: two regions, and neither is
  Appalachia, Florida or farmland.
- L13 off: ~0.9-1.7 TB. L13 and L12 off: ~0.64-1.15 TB. So dropping resolution alone doesn't get there: masks and
  heights by themselves (0.54 MB/km2 at pax) are over the whole budget. Every layer has to shrink.
- Conflict to settle with the user first: Phase 3.0's rule is "0.3 m everywhere, no 0.6 m option". 350 GB can't hold
  that with any known codec. Likely answer: full detail near airfields, cities and chosen areas; a compact base plus
  synthesised detail elsewhere. Show renders of both before asking.
- Download floor: lidar is 100-180 MB per 1.28 km tile, i.e. ~60-110 MB/km2, 55-100 TB for the coast; not possible on
  one 11.8 MB/s line. A coast build needs coarser lidar reads, USGS 1 m DEMs for heights, or trees from imagery +
  LANDFIRE away from detail areas. Work out bytes and hours for each before promising anything.

### 12.1 Levers to measure (small areas first: pax_dev, luke_dev; keep what wins at equal quality)
1. Many tiny files: 65,536 L13 tiles average 8 kB, each a 256 px AVIF with its own header, and disk blocks round up.
   Try 512-1024 px coding units and one packed archive per region with an index (also fixes slow copies).
2. Pyramid redundancy: L10-L12 repeat what L13 holds (~25 % of colour). Residual coding, or build them on load.
3. Quality curve: AVIF q60 4:4:4 today. Plot bytes against SSIMULACRA2 for lower q, 4:2:0, denoise + grain put back
   in the shader, JPEG XL. Judge by renders at 150 / 400 / 1500 m, not only by the number.
4. Imagery under drawn trees: the forest floor layer replaces the photo there, so L13/L12 under closed canopy is
   mostly unseen near the camera. Drop or heavily compress it (large share of the East). Same for open water.
5. Masks: derive in the shader or at load from colour + height, or a 1-byte class map (3.2 % of the old mask bytes).
6. Heights: u16 row-delta + gzip at 3 cm steps today. Try a better predictor, a coarser step where lidar noise is
   larger, error-bounded coding, zstd or brotli.
7. Tiered detail with detail synthesis (ground materials, learned super-resolution trained on public-domain NAIP).

#### 12.1 results (2026-12-22): one packed file per region, 0.3 m kept everywhere (user rule)
Own data (levels 9-13, without the shared surroundings), MB per km2:
| layer | pax before | pax after | pax_dev before | pax_dev after | how |
|---|---|---|---|---|---|
| colour L13 (0.31 m) | 1.25 | 0.23 | 0.99 | 0.30 | 1024 px AVIF units (4x4 tiles), 4:2:0, q55; smoothed where nothing shows it (under drawn crowns, roofs, open water) |
| colour L12 | 0.32 | 0 | 0.29 | 0 | made at load from L13 |
| colour L9-11 | 0.09 | 0.05 | 0.11 | 0.07 | L10 made at load from L11 |
| material masks | 0.32 | 0.06 | 0.35 | 0.10 | AVIF q50 units, L10 made at load, smoothed under crowns |
| heights | 0.22 | 0.04 | 0.40 | 0.06 | 9/7 wavelet + adaptive range coder (`src/codec.ts`), 0.10 m steps at L11, worst error 0.125 m, rms 2.3 cm |
| trees, shrubs, veg | 0.07 | 0.05 | 0.15 | 0.09 | trees and shrubs lossless, sorted by 10 m cell |
| buildings, other | 0.01 | 0.01 | 0.04 | 0.02 | gzip |
| **total** | **2.29** | **0.42** | **2.32** | **0.64** | |
- Whole folders with their ~25 MB of surroundings: pax 1,005 -> 201 MB, boulder ~1.8 GB -> 673 MB, nyc 227 -> 115 MB (and its photo went from 0.6 m to 0.3 m), pax_dev 104 -> 42 MB.
- The rule that hides the photo under the crowns the sim draws (`crown_weight`) gave the last third: the photo's own forest class misses most
  of a canopy. Forest views at 60-400 m: same sharpness, no visible difference.
- `pack.bin` + `pack.json` per region (`tools/pack.py`, stage `pack`), read with HTTP ranges (`src/pack.ts`). The working tiles
  move to `cache/<region>/tiles/` (links stay in the region): needed for rebuilds, not for flying.
- Working tiles are AVIF q82: packing from the old q60 tiles cost ~6 SSIMULACRA2 points, from q82 ~2.
- Renders packed against single files: mean difference 1.5-2.3 of 255, no bias, same sharpness, not told apart at 2x.

### 12.2 Frame rate (reference machine: 8 GB M1 Air; window in front, no build running)
- Last numbers (1280 x 800): forest_150m 24.7 ms, forest_canopy_60m 25.4 ms, region_1500m 17.9 ms; target 22 ms at
  60-300 m. They predate the western conifers, desert shrubs and 6.x: run `sim.perf()` first and record a baseline.
- Suspects: trees and their shadow passes, 4x MSAA alpha-to-coverage overdraw, 583 MB of uncompressed terrain pages
  (GPU-compressed ASTC/BC7 pages: 4-8x less memory, room for more detail), `room()`/sort work per frame while loading.

#### 12.2 results (2026-12-21, done): 60 fps in every measured view
Work per frame in ms / median fps, 1280 x 800, `sim.perf` (baselines/2026-12-21_p12/):
| region | view | before | after |
|---|---|---|---|
| pax | region_1500m | 31.7 / 30 | 14.4 / 60 |
| pax | region_5000m | 17.7 / 60 | 7.3 / 60 |
| pax | forest_top_400m | 19.3 / 60 | 11.9 / 60 |
| pax | forest_top_1500m | 20.8 / 60 | 10.4 / 60 |
| pax | forest_150m | 33.3 / 30 | 18.5 / 60 |
| pax | forest_canopy_60m | 37.3 / 29 | 22.1 / 59 |
| pax | forest_edge_8m | 3.5 / 60 | 3.1 / 60 |
| pax | suburb_150m | 31.4 / 30 | 15.7 / 60 |
| pax | commercial_150m | 25.1 / 30 | 13.4 / 60 |
| pax | rwy_final | 30.3 / 30 | 14.3 / 60 |
| pax | shore_30m | 24.8 / 30 | 13.5 / 60 |
| pax | road_eye | 15.6 / 60 | 9.5 / 60 |
| boulder | region_1500m | 41.4 / 20 | 21.3 / 60 |
| boulder | region_5000m | 16.9 / 60 | 8.3 / 60 |
| boulder | forest_top_400m | 23.3 / 60 | 14.7 / 60 |
| boulder | forest_top_1500m | 33.0 / 30 | 21.3 / 59 |
| boulder | forest_150m | 26.9 / 30 | 19.4 / 60 |
| boulder | forest_canopy_60m | 24.6 / 31 | 17.4 / 60 |
| boulder | forest_edge_8m | 20.0 / 59 | 16.8 / 60 |
| boulder | suburb_150m | 27.7 / 30 | 18.9 / 60 |
| boulder | commercial_150m | 21.0 / 59 | 13.7 / 60 |
| boulder | rwy_final | 23.5 / 57 | 13.3 / 60 |
| boulder | shore_30m | 24.7 / 31 | 16.6 / 60 |
| boulder | road_eye | 17.7 / 60 | 14.3 / 60 |
| nyc | suburb_150m | 29.1 / 30 | 15.4 / 60 |
| nyc | suburb_top_400m | 20.9 / 60 | 10.8 / 60 |
| nyc | house_8m | 22.8 / 60 | 13.9 / 60 |
| nyc | house_30m | 14.0 / 60 | 9.3 / 60 |
| nyc | dense_top_400m | 13.8 / 60 | 6.8 / 60 |
| nyc | street_2m | 25.9 / 30 | 14.7 / 60 |
| nyc | canyon_30m | 25.9 / 31 | 14.1 / 60 |
| nyc | rooftop_150m | 21.0 / 60 | 11.9 / 60 |
| nyc | skyline_1500m | 52.5 / 20 | 16.0 / 60 |
| nyc | perf_manhattan_300m | 30.9 / 30 | 14.2 / 60 |
| nyc | row_street_2m | 16.3 / 60 | 10.5 / 60 |
| nyc | row_street_15m | 13.6 / 60 | 7.8 / 60 |

- GPU memory: textures 2302 -> 967 MB (pax), buildings 919 -> 284-412 MB (nyc).
- What did it: terrain patches drop triangles by measured height error (520k -> ~20k, 1 px tolerance) and take their
  normals from baked slope pages; terrain pages, tree atlases and impostors compressed to BC7 on the GPU at load
  (`src/bc7.ts`, files unchanged); trees pass 5 outputs per vertex instead of 11 and write coverage before colour; only the
  tree species a region uses are loaded; above 300 m each frame renders one shadow map instead of up to three; building
  trim (parapets, cornices, eaves boards, porches) exists only within 1.5 km (7.4M -> 2-3M triangles in nyc).
- Checked against the old build in 41 views (3 regions): no visible difference; mean pixel change 0.2-4.8 of 255.
- `sim.ablate(shot, {name: [on, off]})` times variants interleaved: the fanless M1 drifts 30 % with heat, so runs
  minutes apart can't be compared.
- Again after all of 12.1 and 12.3 (pax, 23 views, `final_pax.json`): 22 at a 60 fps median, forest_canopy_60m 54. Some frames in
  forest_150m, suburb_150m and water_300m still take 31-35 ms (p95).
- After the last building rebuild (2026-12-22): pax 22 of 23 views at 60, forest_canopy_60m 58; boulder 20 of 23 at 60, the lowest
  forest_top_1500m at 56. Boulder takes 20-40 s to fill in a new forest view the first time (over a million trees); pax a few seconds.
- Slowest left: boulder region_1500m and forest_top_1500m (21 ms, some 33 ms frames), a million real trees in view.

### 12.3 Review of finished phases (0-6, 11, 6B.0, 6B.3)
- Per phase: rerun its Done-when checks, list what fails or was waived, fix what is worth it, note the rest.
- The 2026-12-21 finds show the kind of thing to look for: desert trees had leaked into every region's lone trees,
  the cedar drew lime green, snapshots were taken half loaded. None was caught by a metric: look at pictures.

#### 12.3 results: buildings, trees and photos (2026-12-22)
User: "many buildings have very funky shapes", "trees and buildings overlapping in ways I would not at all expect".
| nyc | before | after | limit |
|---|---|---|---|
| houses with more than 12 corners | 8.2 % | 1.0 % | 2 % |
| buildings with walls off their own two directions | 27.8 % | 3.1 % | 12 % |
| crowns through a wall | 6.4 % | 0.05 % | 0.5 % |
| footprint over open ground or wide crowns | 0.9 % | 0.3 % | 0.5 % |
| lone buildings without a sign of a roof | (boulder: 18.8 %) | (boulder: 0 %) | 0.5 % |
- `tools/shape_check.py` measures these in `finalize`; a region over a limit fails its build.
- Footprints come from the lidar's own evidence (`roof_share`: pulses agree on a roof and scatter in a crown), outlines from the
  cheapest regular shape (`tools/footprint.py`), courtyards stay open. Trees: none on roofs, none through walls as high as
  themselves; a tall tree may reach over a low roof by a third of its crown.
- **Roofs take their picture from where the photo shows them** (`tools/lean.py`, after `buildings`). An orthophoto is laid flat on
  the ground, so a roof h metres up is drawn off its footprint: nyc up to 0.5 m per metre of height (14 m on a six-storey row,
  which wore the trees and yard beside it). The lean is measured per 640 m cell by sliding all outlines over the photo's edges; it
  came out purely east-west, growing 0.17 per km across a flight strip, with a jump where strips meet: the camera's own geometry.
  Every building then takes the strip that fits it (roofs are not green) and its own metre or two. Edge match of 17,621 tall
  roofs 0.37 -> 0.50, green roofs halved, 55 s for the region, `"l": [dx, dy]` in `b/*.json`, carried in the roof vertex's unused
  canyon bits. Left: the leaned roof's print on the street beside it (one photo cannot show what it hid).
- Lidar tiles check their own resolution and always carry the return statistics (`_veg`); a hand run once left 36 pax tiles coarse.
- Packing a packed region again gave a doubled pack (the build's verify caught it); it now gives the same one.
- **Houses stand apart** (`cut_gaps`): side yards 1-2 m wide were lost in the 1 m mask, so an Arizona street came out as one
  zigzag strip. The lidar sees down into every one of them (returns of one cell spread over metres), so a block is cut along
  straight lines that no unbroken roof crosses. The zigzag itself came from a roughness test that took a roof's pitch for scrub.
- **Shallow gables**: "one level holds most of the roof" called a quarter of pax_dev's house-sized roofs flat, and flat meant shop.
  A ridge is now fitted to the heights: 267 -> 102 flat of 1,019 (half of those really are); nyc's flat rows stay flat (33 of 3,548 changed).
  Terraces are judged as houses however long they are.
- **Parked cars**: 7 in 10 were driveway aprons, lengths of sidewalk or empty bays, and the photo under them was painted over with
  asphalt (grey lawns). A vehicle now has to end on all four sides and stand out from its ground (pax_dev 5,651 -> 1,930, nyc 24,070 -> 9,699);
  the stage puts the original photo back before each run. It misses some real cars; a missed one stays in the photo.
- **Stall lines**: 4,800 parking bays were painted on one tile of desert scrub (now 36; a real lot keeps 522 of 575): one direction, and
  either developed land cover or ground as smooth as asphalt.
- **Cars in the desert** (`car_places`, `stands`): the first Arizona build with cars put hundreds on empty scrub and sand-coloured
  buses in back yards. A vehicle now needs developed land or a building within 45 m, and can't be the colour of bare earth
  (scrub tile 326 -> 2, suburb tile 418 -> 73, a Maryland lot tile 150 -> 135). Still weak there: most real driveway cars are missed (left in the photo).
- **Airfields** (`by_runway`): 118 of pax's vehicles stood on or beside a runway (stripes, numbers and rubber pass for cars), and buses sat on
  closed aprons. Nothing within 45 m of a runway now; within 600 m only beside a building or among marked bays.
- **Buildings that aren't** (`roof_score`): 7,600 of Boulder's 40,700 "buildings" were pines, shrubs and boulders in the foothills. The region's
  average looked nearly fine, and most of what the check complained about was lidar noise on real stepped roofs. A block now has to show a
  sign of a roof (even 3 m patches, pulses that agree, open ground beside it, size, a photo colour unlike what is around it), and a
  clearer one away from developed land. It also drops boats, pier ends and parked trucks. The check counts open ground and crown patches 8 m
  wide or more at 0.5 % (was: every scrap, at 1.5 %); the old nyc data fails it, the new passes.
- **Houses thrown away for a ragged outline** (`RAGGED_MIN`): a rule meant for crowns dropped real houses with wings or trees at their corners.
  They now stay when the roof score is good: pax +1,200 buildings, about one in ten in Boulder. Still missed: houses mostly under crowns.
- **Roof colours** (`meshes.wgsl` fsBuilding, `buildings_worker.ts`): roofs wear the photo at 1.25 m, where one tree's shadow covers a third of a house,
  so suburbs looked smudged. The photo may now vary only a little round the roof's own median (more on flat roofs); far darker or greener
  texels are not the roof. Roof colour error against the photo: pax 4.7 -> 3.8, boulder 5.7 -> 5.2 (limit 5).
- **Bay water** (`world.wgsl`): the photo goes black toward a flight strip's edge and is missing in some bay quads; only its hue counts there.
  A jagged pale blob and dark lines off pax's runway are gone.
- Found by looking, not by a number (each now a rule in the build): tiles past the reach never rebuilt; nyc on 2015 photos though
  0.3 m from 2023 existed; 0.6 m photos of 2025 mixed into luke_dev; a cloudy flight over Brooklyn; surroundings from another year;
  black roofs and shaded yards smoothed over as water; cars "found" on roofs.

### 12.4 Build speed
- Phase 11's results and untried levers are in Open threads. Priorities: imagery encode, lidar bytes, resumability,
  stages that wait on memory (a build beside an open sim page swaps: fallon_dev buildings took 11 min for 16 tiles).

#### 12.4 results (2026-12-22)
| pax stage, s | before | after |
|---|---|---|
| imagery (encode, now in larger units) | 2,114 | 813 |
| trees | 745 | 369 |
| buildings (more work than before) | 240-300 | 482 |
| features (paint, stalls, cars; never run on all of pax before, estimated at 5 h) | - | 1,608 |
| pack (new) | - | 757 |
- All of pax's compute stages: 76 min (11 s per km2, 40 % water). Boulder: ~25 s per km2 without its lidar stage (all land, dense lidar, 3.2 M trees).
- Small sites, all stages, downloads cached: pax_dev 7.6 min, nyc 34 min. About 13-18 s of compute per km2 on this M1; features is the largest part.
- **Coarser lidar read** (`--ept-res 0.94`, one octree level up): half the bytes, 95 % of buildings matched at IoU 0.955, same tree
  counts and heights. Right for a coast build; dev regions keep the full read.
- Lidar bytes, MB per km2 (EPT, ~1 m read / everything): Maryland 10 / 20, New York 23 / 37, Boulder 39 / 107, Phoenix 9 / 116.

### 12.5 The East Coast (2026-12-22)
14 Atlantic states, 904,000 km2 of land, 1.035 M km2 with their inland and coastal water. 0.3 m photo everywhere.
| | estimate | how, and how sure |
|---|---|---|
| size | **~0.55 TB** (0.53 MB/km2) | pack bytes of 320 tiles (pax + nyc) fitted to land cover (r2 0.69), weighted by the coast's own shares: forest 57 %, farm/open 18 %, built 13 %, water 13 % (LANDFIRE). Bootstrap 0.52-0.58, but that only covers these two places: no Appalachia, Florida or big farmland was measured, so read it as 0.4-0.75 |
| download | ~12 TB: lidar ~9 (coarser read), photos ~2.2, heights ~0.45 | rates measured per km2 on pax and nyc; ~12 days at 11.8 MB/s. Full lidar would be ~18 TB on its own |
| compute | 135-190 days on this M1 (up to ~300 at Boulder's rate) | 13-18 s per km2; tiles don't depend on each other, so 20 such machines need 7-10 days |
| before Phase 12 | 2.1-3.5 TB | 12.0 |
- 85 % of the coast has true 0.3 m photos (386 points sampled); nearly all the rest is New York state (0.5-0.6 m) and part of Maine.
- **350 GB is not reached** (it is 0.34-0.39 MB/km2 over this area). Where the bytes are: the 0.3 m photo is 57 %, coarser colour 13 %, masks 11 %,
  trees 11 %, heights 7 %. Even with everything but the photo free it would be 0.31 TB, so the last 200 GB have to come out of the photo.
- **Recommendation:** plan for ~0.55 TB and don't chase 350 GB. It fits a 1 TB drive at the same quality everywhere, and lower photo quality is the
  only lever big enough to close the gap. If 350 GB is a hard limit, cover less at full quality (about 60 % of the area) before
  covering all of it worse. Build it region by region; a whole-coast build isn't practical on this machine or line.
- To firm it up: build one 10 km site each in the Appalachians, Florida and Carolina farmland (~1 h each) and refit.

### Done when
- A before/after table (MB/km2 per layer, fps per shot, build minutes) for pax_dev and one full region, with
  photo-anchored renders showing no visible loss; an East Coast size and build-time estimate with its method; a
  recommendation on 350 GB that says plainly what quality it buys.

---

## Phase 13: No pop-in, streets, vehicles, water, true colour (added 2026-12-22)

### 13.1 Pop-in (done, fdd6030)
Photo tiles blend from their parent and load ahead of the camera; near and far trees change over one by one; tree tiles stay on one worker.
`?forest=` (0.75-2) sets how far trees reach, `?cpages=` how many photo pages: settings a stronger machine can raise.

### 13.3 City streets and roofs
- `rb/streets.py` fits blocks between the buildings and redraws the roadway, curbs, sidewalks and crosswalks into the photo and the material mask
  (dense cities only), so they are in the tiles and any engine that reads them shows them.
- Flat roofs: roofing colours from a neutral set, the photo may move their brightness by +-12 % only.
- `rb/water.py`: photo water is refused where it also covers over 6 % of the roofs and roads around it. Jersey City and lower Manhattan had been
  drawn as bay: a hazy flight passed the photo's water test.

### 13.4 Vehicles and boats
- `rb/vehicles.py` (replaces features.cars): solid rectangles at several brightness cuts, only on road corridors, paved lots and driveways, with
  tests against stripes, crosswalks and gravel. One downtown nyc tile: 923 cars (289 before); luke_dev's false cars on gravel gone. Recall in lots
  is about half; missed cars stay flat in the photo.
- `rb/boats.py`: boats on surveyed water, drawn as open or cabin boats (`cars.ts` kinds 3 and 4). A few dock pieces pass.

### 13.5 Water
- `src/ocean.ts`: wind waves with a real spectrum (JONSWAP, short fetch), three patches of 231, 53 and 11.3 m by FFT on the GPU each frame.
  `world.wgsl water()`: sky reflection over the slopes the pixel can't resolve, sun glitter from the slope statistics (Cox and Munk), gusts and
  slicks, light scattered back out of the water. The surface itself stays flat.

### 13.6 True colour
- `rb/truecolour.py`: every aerial photo is matched to Landsat 8/9 surface reflectance (USGS, public domain; Planetary Computer, no login), a
  cloud-free composite of the flight's season. Gain per band and contrast on 80 m cells by medians (flight borders stay sharp); open water takes
  the satellite's colour, the photo keeps boats, wakes and piers. State borders, flight strips and black missing quads are gone.
  Cost: ~0.7-1 GB and 1-2 min per region (two rings).
- K = 1.8 (tile value per unit of reflectance) keeps the brightness the looks were tuned to. Landsat views where cloud or glint win far offshore
  give way to the usual sea colour.
- Found on the way and fixed: forest beyond the drawn trees (past ~4 km) kept a fifth of its sunlight, as if trees stood over it, and drew a
  navy block; a dark frame around each region, where blurred photo was classed as pavement; the surroundings' forest got no view-dependent
  brightening while the region's did.

### 13.7 Photo shadows (tried, off; done another way in Phase 15 and 20.3)
`rb/shade.py` casts the photo's shadows from lidar and building heights and solves the hour it was flown: neighbouring tiles agree
within a quarter hour (pax_dev 11:20 and 11:32 solar), so the geometry works. Lifting the shaded ground is not clean up close: the darkest pixels hold too
little (blotches, specks). `shade.ON = False`. Next try: fill large shadows by matching texture from sunlit ground of the same class.

### 13.8 Clouds
One drifting layer of fair-weather cumulus (base 1300 m, tops to 2250 m), `src/clouds.ts` + `src/shaders/clouds.wgsl`: a noise volume made
once on the GPU, marched at a third of the resolution up to the scene's depth and averaged over frames, haze included. Their shadows come from
one periodic map read by `shadowAt`, so land, trees, buildings and water all get them. Cover: slider, `?clouds=0..1` (0.4). Sheets, perf and
photo comparisons run with a clear sky unless their shot set asks. Cost on the M1 at 1280x800: 9.6 -> 11.2 ms a frame, 60 fps held.

### 13.9 Seams and oddities
- `tools/pack.py` smoothed water one 4x4-tile unit at a time with a 2 px margin, so each unit's water ended in its own mean: the 95th percentile
  step at unit borders was 7 levels (2.2 elsewhere), large faint squares on the bay. It now sees 48 px of the neighbours: 2.7 (2.0 elsewhere).
- fallon_dev's ponds step at every tile edge: its tiles date from when the bake smoothed water tile by tile. A rebuild clears it (see Open threads
  for why it isn't rebuilt).
- Houses in the hot south-west (south of 37 N, west of 103 W) wear stucco under clay tile instead of siding and brick; chosen at load, no rebuild.

### 13.10 Long bridges
The lidar sees a bridge deck as a solid block, and the filter that refuses roadways stopped at 25 m, so the East River bridges were 40 m
apartment blocks across the river. `rb/bridges.py find_long` seeds on roads over mapped water, walks each deck through the 1 m lidar both ways
(5 m stations, height, width), finds suspension towers as the two peaks of the cable profile, and takes the blocks out of the building tiles.
`src/obstacles.ts buildLong` draws deck, piers, abutments, towers, cables and hangers. Found: Brooklyn, Manhattan, Williamsburg and one more
in nyc; the Thomas Johnson Bridge (48 m) at pax. Not handled: short viaducts over water (the Gowanus), arch and truss shapes (drawn as plain decks).

### 13.11 Open-water colour
Packs take the colour of mapped open water from one 10 m map (`pack.py water_colour`): clean water well off the shore, carried in to the banks.
No wakes, boat ghosts, photo glint or brown shore bands, and a unit of open water packs to ~1 KB.

### 13.12 Shade
- Tree shade on water and dark ground was navy: it saw only blue sky. Shaded water now gets sunlight scattered in through the water and a smaller,
  leaf-tinted share of sky; dark blue photo ground (the photo's own shadows) takes a leaf-litter hue. Desert trees wear olive leaves
  (they had taken the soil's colour once the photo was true-coloured); roofs always keep their measured colour.
- Clouds stand 1300 m over the region's own ground (`cloudGround`), not over sea level: at Boulder they lay on the roofs.
- boulder after the rebuild: pack 679.1 -> 635.8 MB; 37 502 buildings, 3.2 M trees, none broken; 60 fps median with clear sky (p95 33 ms in forest_150m,
  suburb_150m, water_300m), 39-50 fps in those views with clouds on the M1.
- pax from straight above (`topdown`): gaps (+0.013..0.016) and colour (R/G +0.008..0.033) pass; crown radius +24 % / +30 % fails the 20 % limit (it passed in
  4.7, when the photo's own crowns measured 3.8 m; the same measure gives 2.2 m on today's photo tiles). Cause not looked into.
- pax after the rebuild: pack 200.9 -> 191.9 MB; 16 763 buildings and 2.1 M trees, none broken; 57-60 fps in all 23 views (clouds off).

### 13.13 Next, best value first
1. ~~Close-up ground detail for low flight~~ (done, Phase 14).
2. ~~The photo's baked-in shadows (13.7)~~ (done, Phase 15 and 20.3).
3. Elevated highways, arch and truss bridges from the same lidar trace as the long bridges.
4. ~~Moving traffic and boats with wakes on the traced roads and channels~~ (done, 20.5, 20.6).
5. Build speed: `features` and `bake_imagery` on a GPU, plus downloads kept in the cloud region of the source.
6. Ships at anchor in the 10 m surroundings read as pale sandbars (New York harbour south of the region, near (-1800, -5700)): in
   `bake_surroundings`, fill small "land" that stands no higher than the water in the elevation data. Then the crown radius above.
7. ~~Glass for towers~~ (done, 20.2), better car matching in Arizona, viaduct ends.

## Phase 14: Close-up ground (added 2026-12-23)

### 14.1 Ground materials
- Eight CC0 scans (was five): asphalt, concrete, green grass, dry grass, leaf litter, stony soil, sand, gravel, plus a synthetic 24 m relief tile
  (`tools/ground_textures.py`). The tile's material class picks the family, the photo's colour picks within it (green or dry, soil, sand or
  gravel), and the photo keeps the overall colour. Everything fades out by pixel footprint, so views from height don't change.
- Soil is never purple: `earth()` moves mauve photo tints to an earth hue at the same brightness.

### 14.2 3D grass (`src/grass.ts`, `src/shaders/grass.wgsl`)
- Tufts grown on the GPU each frame on world-fixed cells, in three rings out to 90 m; coloured from the photo; none on pavement, runways or
  water (the photo's or the mapped one). They shrink away between 18 and 35 m above ground: from higher they are under a pixel and still cost 4 ms.
- Moving the camera 5 cm changes the grass band by 6.3 levels a frame against 3.6 without grass (7.4 before contrast was cut with distance). No shadows cast by the blades.

### 14.3 Where pavement can be (`tools/rb/paved.py`, stage "paved")
- `webtiles.classify` calls any grey ground asphalt, so desert soil, levee banks and forest shade came out as smooth pavement. `paved.png` (5 m)
  allows it only within 15 m of a road, 25 m of a building, 600 m of a runway, or in solid paved areas touching those; steep ground is never
  paved. Up to 2 min a region (pax), no repack needed.
- Water seen only by the photo now needs ground flatter than ~5 degrees (it drew puddles down a Boulder hillside).

### 14.4 Results (M1, pax)
- 60 fps at 2-30 m (p95 18.7 ms); a 150 m/s pass at 30 m: nothing late, nothing popping. forest_canopy_60m 56 fps, p95 35 ms, as before.
- luke_dev 60 fps (p95 18 ms). boulder 60 fps median at field_2m and house_5m (p95 31-33 ms); edge_4m 32 fps: of 25 ms a frame the trees take 13,
  the grass 2.4. Trees at a dense forest edge are the next frame-rate target.
- Built for pax, pax_dev, luke_dev, boulder and nyc; `region.py verify` passes on all five. Other regions need `--stages paved,finalize`.
- Power lines no longer make a dotted screen from afar: wires are blended in the late (emissive) pass, whose alpha now hides what is behind it.
- Shot sets: `&shots=ground` in pax, boulder, luke_dev, nyc.
- Not done: a dark bare strip under Boulder's forest edge (edge_4m) is photo shade (13.7); overruns and sidewalks are still smooth close up; street and
  sidewalk edges are soft at 2 m, the photo's 0.3 m showing.

## Phase 7: Acceptance across biomes and conditions

### 7.1 Build and fly R2–R5
- **Do**: build each region with no code changes beyond adding species to the library and ecoregion
  palettes. Any per-site tweak is a bug (GOALS.md: generic, data-driven).
- **Done when**: each region passes the Phase 2–6 criteria with its own references.

### 7.2 Conditions
- **Do**: dawn/dusk and overcast are in Phase 16; night lights are Phase 17; leaf-off and the other seasons are Phase 18.
- **Done when**: each condition has a reference-matched sheet in R1.

### 7.3 Final sign-off
- **Done when**: you fly each region for 10 minutes and the honest list of "still wrong" is short enough
  that you accept it.

---

## Phase 8: Packaging and machine-to-machine

### 8.1 App bundle
- **Do**: `npm run package -- --regions pax,boulder` writes a folder: built app (`dist/`), the chosen
  regions, shared assets and the prebuilt `simhost` helper for each OS (PLAN.md §1: serves files, disk
  writes, UDP bridge, opens Chrome/Edge in app mode). The only requirement on the target machine is a
  WebGPU browser. Check the helper's size (target: a few MB) and that it needs no installed runtime.
- **Validate**: copy the folder to a second Mac (or a fresh user account) with no Node, Python or
  repo, with Wi-Fi off; double-click.
- **Done when**: the sim runs within 30 s of the double-click; `verify` passes on the copy.

### 8.2 Region exchange
- **Do**: `region.py export <slug>` → one zip; `import` unpacks and verifies it.
- **Done when**: a region built on one machine loads on another; a corrupted zip is rejected with a clear
  message.

---

## Phase 9: Visuals/physics split (design now, build later)

Goal: a pure visual app that loads any model and is driven by an external stream of position and
attitude. The F/A-18 flight model becomes just one source.

### 9.1 Interfaces (design doc only, now)
- **Do**: write `docs/pose_interface.md`:
  - `PoseSource`: per tick, time, position (lat/lon/alt or region-local metres), attitude quaternion,
    optional velocity and angular rate (for interpolation), and an open `channels` map (gear, flaps,
    control surfaces, lights, afterburner) the model's manifest knows how to animate.
  - Sources: the built-in F18 sim, a replay file (CSV/JSON), and a network bridge: browsers can't open
    UDP, so `simhost` (PLAN.md §1) receives UDP from another sim and forwards it over a WebSocket.
  - `VisualModel`: glTF plus a manifest that maps channels to node rotations/translations/visibility,
    with the eye point for cockpit view.
- **Done when**: you agree with the doc.

### 9.2 Don't make it worse in the meantime
- **Do**: no new imports from `src/sim` into rendering modules (`renderer.ts`, `terrain.ts`, `trees.ts`,
  `world*.ts`, `scatter*.ts`, `buildings*.ts`). `src/flight.ts` is today's coupling point (it creates
  `F18`, `Aircraft`, `Cockpit`, `Hud`, audio).
- **Validate**: a dependency check script (`tools/deps.ts`) that fails if a rendering module imports
  `src/sim/*`.
- **Done when**: the check runs in `npm run typecheck`.

### 9.3 Build (later)
- **Done when**: the app flies a recorded CSV with the F/A-18 model and the internal sim disabled; loads a
  different CC0 glTF aircraft via its manifest and drives it the same way; pose-to-pixel latency < 1
  frame plus network.

---

## Phase 10: Order, effort and risks

### Order
```
0 Harness ─> 1 Portable ─> 2 Region builder ─> 3.0 Format v2 ─┬─> 4 Trees from lidar ─┐
                                                               ├─> 5 Blender trees ─────┼─> 5B Buildings ─> 6 Cultural ─> 6B More biomes ─> 7 Acceptance ─> 8 Package
                                                               └─> 3.1–3.5 Rendering ───┘
Revised 2026-12-16: 3.0 first (it changes the region format, so regions are rebuilt once), then trees are
the main line of work; 3.1–3.5 run alongside because the tree shots need 3.1's sharp imagery.
9.1–9.2 any time (small); 9.3 after 8.
Revised 2026-12-18: 5B Buildings next, before the rest of Phase 6, with Phase 4's open threads alongside.
Revised 2026-12-19: 11 Fast builds right after 5B, before 6 (5B ─> 11 ─> 6).
```

### Milestones
| M | Contents | You'll be able to |
|---|---|---|
| M1 | 0, 1 | measure every claim; build the toolchain on a clean machine |
| M2 | 2, 3 (R1 only) | build any US region and fly it with sharp imagery and 1 m terrain |
| M3 | 4, 5 (eastern species) | see real-placed, realistic trees in R1 |
| M4 | 6, 7 | fly five different biomes |
| M5 | 8, 9.1–9.2 | copy a zip to another machine and fly |

### Rough effort (working sessions like today's)
| Phase | Sessions |
|---|---|
| 0 | 1–2 |
| 1 | 1–2 |
| 2 | 4–6 |
| 3 | 2–4 for 3.0 (more if the own-codec experiment is adopted), 2–4 for 3.1–3.5 |
| 4 | 3–4 |
| 5 | 6–10 (the hardest to get to photo level) |
| 5B | 8–12 (two regions, roof reconstruction, urban scale) |
| 11 | 3–5 (profiling, hero-radius detail, imagery and tree bakes, caching) |
| 6 | 3–5 |
| 6B | 5–8 (one or two per biome) |
| 7 | 4–6 |
| 8 | 1–2 |
| 9 | 1 now, 3–4 later |

### Risks
| Risk | Effect | Mitigation |
|---|---|---|
| Lidar is old or missing in places (R1 is 2014) | new buildings missing; tree fallback | flag in plan stage; fallback 4.6; newest project per tile |
| NAIP mixes years/seasons across strips | colour seams | seam balancing (2.2) with a hard ΔE criterion |
| 8 GB Air memory with 0.3 m everywhere | stalls or crashes | GPU budget + compressed textures (3.2); compact format (3.0) |
| Photo-level trees up close | the most iteration-heavy part | per-species review sheets and blind A/B; ship LOD1+ first, LOD0 last |
| Download servers slow or rate-limited | long cold builds | shared source cache; alternative NAIP source (2.2) |
| Licence creep (CC BY/ODbL data looks tempting) | can't ship freely | PD/CC0 only unless you decide otherwise, per source |
| UTM zone edges | distorted or rejected regions | refuse at first, handle in 2.9 |
| NYC's public-domain lidar is 2013 | newer towers missing | check the 2017 NYC lidar and NYC footprints' licences; ask before using non-PD (5B.1) |
| NAIP leans tall buildings | photo facades and shadows on the streets | rebuild the ground under and around 3D buildings (5B.5) |

### Decisions needed from you
1. ~~Imagery resolution default~~ Decided 2026-12-16: 0.3 m everywhere in the region; size comes from 3.0.
2. ~~Surroundings size~~ Decided 2026-12-18: up to 300 MB per region is fine. Measured today the v2 format
   uses far less: pax ~50 MB, boulder ~82 MB for a ±164 km square (≈108,000 km²). For scale, the lower 48
   (≈8.1 M km², ~75 such squares) would be roughly 6 GB at today's surroundings resolutions (40 m imagery,
   10 m within ±41 km), ~25 GB with 10 m imagery everywhere, and ~30 TB if all of it were full regions at
   0.3 m (pax/boulder average ~1.5 GB per 420 km²). So a whole-country coarse layer is practical; full
   resolution stays per region.
3. ~~Test regions~~ Decided 2026-12-18: keep R1–R5; urban, desert and other biomes get their own phase (6B).
4. ~~Non-PD data~~ Decided 2026-12-18: no. Public domain / CC0 only.
5. ~~Dense lidar~~ Decided 2026-12-17: download it (full density within 1.5 km of the centre, capped beyond;
   boulder's 256 tiles took one day in the background).
6. ~~Centre snapping~~ Decided 2026-12-17: yes. New regions snap to a 1,280 m grid (`snap_m` keeps the built
   ones where they are; `snap_to` aligns with another region: pax_dev with pax). Lidar tiles are shared through
   `cache/lidar_shared/<epsg>/` by UTM corner (hard links, no extra disk), taken only when at least as dense.
7. **Open:** newer NYC data (2017 NYC lidar, NYC building footprints with heights) if its licence turns out not
   to be public domain (5B.1). The default is USGS 2013 only.

## Phase 15: the photo's own shadows taken out (paused 2026-12-23, finished in 20.3)

`tools/rb/shade.py`, run by the features stage (dense cities skipped). It replaces 13.7's plain brightening: shaded ground is
repainted as the kind of sunlit ground it matches, roads are held to what roads nearby are made of, ground like no known kind is left alone.

- Done: pax_dev rebuilt and looked at in the sim (shots `pax_dev/shade.json`), verify and shape_check OK, pack 36.8 -> 37.2 MB.
  One Boulder tile (255_256) looked at as a flat photo only, before the last rule changes (stricter unknown ground, shadows taken whole).
- After that build only `grow()` changed (faster enlarging, output within 1/255; a tile 19 s alone), so pax_dev shows as stale.
- Known leftovers: painted sports courts keep part of their shadow with grey smudges; a dark patch can stay in a road's shade.
- Next: check Boulder 255_256 again; build boulder and pax with `--stale` (412 tiles, no sim page open; naming `--stages features`
  alone skips it as done); verify, shape_check, ground shots, perf; retake the gallery; rewrite 13.7 and 13.13; push.

## Phase 16: Weather, sky and light (built 2026-12-23)

**Method.** Twelve public-domain NASA and NOAA photos (and one of lightning) (`reference/sky/photos`, sources in `ledger.json`) each have a sim shot with roughly the same view, sun
and weather (`shots/pax/sky_photos.json`). `tools/sky_compare.py` puts the two side by side with brightness, colour and detail numbers.
The first cloud version was tuned by eye and looked it; judge every later change on these sheets.

**Built** (`src/weather.ts`, `clouds.ts`, `light.ts`, `precip.ts` and their shaders)
- Clouds: cumulus, towering cumulus, broken and solid decks, altocumulus, cirrus, thunderstorms with anvils, ground fog. Rain, snow, lightning,
  wet ground, drops on the canopy. Weather changes blend over 12 s.
- Light: sunset and sunrise with a partial camera white balance, blue twilight, afterglow on high cloud, moon, stars.
- Clouds are marched at half resolution, a quarter of the rays per frame; storms at 2.5 pixels per ray (`settings.cloudScale`).
- Storms are no height map (it cannot hold an upright wall): `stormAt()` builds each from round-topped columns, a flared bell and an anvil lens as
  a distance in metres, worked out once into a 256x256x64 volume (`Clouds.storms`). Undersides take light only through the cloud above them.
- While weather blends, the cloud map and the shadow map are remade in turns, one every third frame.

**Frame rate** (1280x800, M1): storms 4.7-8.3 ms of clouds (13-15 before the volume), 3.5-4.2 ms in flight. During a 12 s change of weather
the median is 17 ms, p95 34, worst 67. In flight on the pax approach a median of 16.7 ms in all six weathers tried, with p95 33-35 ms. On the photo shots
clouds cost 2.4-8 ms (1.0-1.6 before this phase), and some views run at 33 ms: air_cumulus, and at times golden_cumulus and anvil_day.

**Checked**: clear-sky pax views, nyc in sun and rain, boulder in fair weather, cockpit and chase in flight, lightning by day and dusk, type check, production build.

**Still wrong**
- Storms: the base seen from below is flatter and darker than the photo's (storm_belly 32-108 against 52-159), while the shelf's darkest part is
  still twice too bright and too blue (91 against 41): haze in front of it. All storms share four shapes, repeating every 49 km.
- Rain in sunlight at a storm's edge has a hard shadow line on it over the sea.
- Dusk and moonrise are darker than their photos; dusk has less orange at the horizon.
- Fine cloud edges are softer than the photos at half resolution.
- Not checked: sound; storms and rain over boulder; luke_dev, fallon_dev and knhk.

## Phase 17: Night: ground lights (built 2026-12-23)

**Method.** Real photos first (`reference/night/photos`, sources in `ledger.json`: New York from the Empire State Building by night and at dusk, a
street from above, the city from the ISS, a lit airfield, a night landing). Shot sets `shots/pax/night.json` and `shots/nyc/night.json`.

**Built** (`src/night.ts`, `shaders/night.wgsl`; build stage `night`)
- Airfield: edge, threshold, centreline, touchdown and approach lights by the FAA layouts, PAPI, blue taxiway lights, apron masts.
- Street lamps along the roads (wide avenues bright, side streets faint), lot, porch and wall lamps, moving traffic lights, lit windows by building
  type and hour. Outside the region, and in city blocks without road data, lamps come from NASA's night-lights map.
- Lamplight on the ground, walls, trees and water; town glow in the haze and on cloud undersides; the jet's lights, landing light and cockpit.
- A compute pass picks the lamps in view, so the scene draws one triangle for each. `?night=0` turns the lights off.
- Film's dark toe at night, a darker sky and far fewer stars: the photos have true blacks and almost no stars.

**Frame rate** (1280x800, M1, day and night alternated in one session, frames a second): Manhattan skyline 48 day / 42 night; Manhattan 300 m
58 / 49; pax town 46 / 43; pax approach 54 / 50. **The goal of the day rate is missed by 6-15 %.** No single part stands out any more: what is
left is spread over lamplight on every surface, water reflections and the light maps.

**Checked**: day view of nyc against the gallery (mean difference 0.06 of 255), type check, production build.

**Still wrong**
- Traffic is lights only: no car bodies on the moving cars. The hour is judged from the sun's depth, not a clock.
- No floodlit tower tops, signs or traffic signals; New York is less warm than the 2000s photo (its lamps are LED now).
- The sky is still lighter than in the photos. The edge of nyc's road data can still be made out from high up.
- Not looked at by night: boulder, luke_dev.

## Phase 18: Seasons (built 2026-12-23)
One region, recoloured and re-dressed while flying. With no date the sim is as before (checked: forest_150m pixel for pixel the same as
the committed picture; region_1500m the same from the old and the new code).

- **Use**: `?date=MM-DD&time=15.5&snow=0-1` (standard time), or the date, hour and snow sliders. Picking the weather "snow" with no date
  set lays snow and takes it away again after. Shots may carry `date`, `time_h`, `snow`.
- **Ground**: build stage `season` (tools/rb/season.py) measures how the place itself changes from Landsat (USGS, public domain):
  five maps (winter, buds, fresh leaf, turning, peak) at 40 m, as a ratio to the summer photo, about 1 MB per region. Built for pax, boulder, nyc;
  a region without one uses pax's mean change. 20 s to 2 min, no tile is rebuilt:
  `tools/.venv/bin/python -I tools/region.py build <slug> --stages season`.
- **Trees**: each has its own days by species and by chance; colour by species (oak russet, tulip poplar gold, maple red to orange, aspen and
  cottonwood gold in the dry west); leaves fall card by card on to bare-twig textures (tools/blender/trees `bare`), near and far. Days by
  latitude and height: pax peaks 3 Nov and greens 20 Apr, boulder 10 Oct and 14 May.
- **Snow**: on ground, roofs, roads (ploughed, streaks and banks left), and a little on trees; patchy when thin, gone first from south slopes; closed
  woods stay dark from above, as on the satellite; a snow line by date and latitude; snow throws light back into the shade; the exposure
  opens so it comes out white. Ice on creeks, ponds and lakes, from the banks out.
- **Matched to**: reference/seasons (22 pictures with a ledger: Landsat by season, Shenandoah, Colorado, Camp David);
  sheet renders/season_photo_vs_sim.jpg by tools/season_compare.py. Autumn woods red/green 1.96 against 2.32 in the photo, blue/green 0.20 against 0.20.
  Boulder under snow 61 % white against 68 %; pax 11 % against 15 %. From 25 km the sim is bluer than the satellite pictures: those have the
  air's own light taken out, the sim's do not.
- **Cost** (boulder suburb, 1920x1200, this Mac): summer 39 ms, autumn 42, bare trees 52, snow 56. One sees through bare trees, so more is drawn.
- **Not done**: no eye-level spring photo was found, spring is held to the satellite only; cars and masts carry no snow; the season maps of the dev
  areas are not built; crops change with the satellite's mean, not field by field through ploughing and harvest.

### 18.1 Winter by name, seasonal light, winter frame time (2026-12-23)
- **Season list** in the panel and `?season=spring|autumn|winter|snow`. "winter" is bare trees and brown grass with nothing lying; only the high
  mountains keep their own snow and still water its ice. The sliders follow whatever else moves the date, sun or snow.
- **Light**: with a date set the air is the month's own. Daily NOAA SURFRAD measurements (2015-2023; Penn State for the humid east, Table
  Mountain at Boulder for the dry west; tools/season_air.py) give the haze and how strongly it takes blue out: July holds 2-4 times January's.
  At the same sun height summer light is the more orange (blue/red 0.49 against 0.57 at 25 degrees) and distance is milky; winter light is whiter
  and distance clear. By the clock it is the other way about at noon, as the winter sun stands so low (0.73 July, 0.63 January).
  No date: the air as before.
- **Winter frame time** (1920x1200, this Mac, old and new code timed alternately in one page): pax woods bare 57.7 -> 52.4 ms, snow 60.5 -> 52.8;
  boulder suburb bare 47.2 -> 46.6, snow 52.0 -> 50.6; summer unchanged. Leafless trees turn to cards sooner (tree_cull.wgsl BARE_LOD), twigs
  have their own light shading (trees.wgsl twigs), a tree's date is worked out per vertex, and ground under snow is not worked out at all.
- **What is left**: most of winter's extra time is the ground seen through the trees (without any trees the pax woods still take 44 ms against 38 in leaf);
  the ground shader is about half the frame in a suburb, spread over many small terms. Tried and dropped: only the two strongest
  materials a pixel (slower in woods), one view a small tree (cost summer 1 ms), shader versions without rain and night (under 1 ms).

## Phase 19: Better models and weather (built 2026-12-23/24)
Real photos drive each item; no view may end slower than it began. The starting code was kept frozen beside the new one, so both could be
timed in the same hour on the same warm Mac.

### 19.0 Baseline
- Shot sets `shots/pax/p19.json`, `shots/nyc/p19.json`; numbers in `baselines/2026-12-23_p19/`. Harness fixed: a shot's season and weather no longer
  leak into the next one.
- **60 frames a second is not where this Mac starts from.** At 1280x800 the region views take 10 to 27 ms of GPU work; woods, open water and
  bare trees were at 30. In flight (new jet and cockpit) the starting point is 31 to 37 frames a second in fair weather, 30 to 40 in rain or storm.
- **Ranked by how fake times how often seen**: rain on the ground (grey blobs, scratches for streaks, nothing mirrored); wedge-shaped cars; empty
  airfield; metre-wide leaves on near trees; clouds (already the best of the five). So the airfield models moved ahead of trees.

### 19.1 Rain and snow
- **What the photos say** (reference/weather, with ledger): rain is a dark road mirroring what stands on it. The streaks hardly show.
- **Wet ground mirrors the scene**: the ground writes how wet it is into the picture's alpha and the last pass walks the mirrored ray over the
  screen (composite.wgsl `wetGround`): sharp in puddles, smeared on wet paving, rings where drops strike. Puddles are metres wide with a clean edge, rare on grass.
- **Drops by measurement**: Marshall-Palmer sizes, Atlas fall speeds, a 1/60 s exposure; thin and faint. Splashes near the eye. Flakes
  2.6 to 8 mm half width, soft-edged, twice as many. Snow now hides the distance about as far as the photos.
- **Light**: the hard shadow line across sunlit rain is gone (each drop scatters the beam, so the edge blurs with depth). A closed deck at dusk
  is slate grey, not pink: no sunset gets under it.
- **Cost**: paid for by drawing one shadow map a frame instead of up to three under a closed deck and at night, where no shadow shows. Old / new:
  wet road by day 17.6 / 17.5 ms, by night 20.2 / 20.1.
- **Correction to the notes**: puddle rings and drops on the canopy already existed (Phase 16); the rings were too faint to see.
- **Still wrong**: a mirror only shows what is on the screen, so tall things cut off by the top edge vanish from the puddle; roofs do not
  look wet; the storm's rain shaft still darkens the land under it to one blue tone.

### 19.2 Vehicles and boats
- **Twelve Blender models** (tools/blender/vehicles): sedan, hatchback, SUV, pickup, van, box truck, tractor-trailer, bus; open boat, cabin cruiser, sloop,
  workboat. Lofted from class-average dimensions (`spec.py`), no real make's shape or badge. Wheel wells, load bed and cockpits are cut out; glass,
  lamps, shut lines and trim are painted by the same numbers. Three versions by distance (4000 / 1340 / 290 triangles for a car), 1.2 MB in all. Remake:
  `tools/.venv/bin/python -I tools/blender/vehicles/atlas.py` and `blender -b --factory-startup -P tools/blender/vehicles/build.py`.
- **Placing** is as before, measured from the photo. The kind follows the length class and US fleet shares, the same car every time. Yellow and long is a school bus.
- **Paint**: a grey roof mirrors blue sky and a red one photographs pink, so greys go to the greys cars are sold in and colours get their depth back.
- **Glass** shows seats, and daylight through the far windows, near by. Snow lies on roofs and bonnets. Boats rock.
- **They used to seem to float.** They stood right: what was missing was the dark under a car in the shade. Each now has a soft one on the ground.
- **Cost**, cars on against off in one page: new code 0.2 less to 0.9 ms more; whole frame old / new on the same warm Mac: car park 21.9 / 19.5 ms,
  150 m over it 24.9 / 25.4, street 20.4 / 19.1. Only vehicles in view are drawn.
- **Still wrong**: no larger ship (nothing in the data places one: the longest boat found is 31 m); moving traffic is still lights only; the ground photo
  keeps smudges where cars were taken out; some lamp edges are ragged from 2 m.

### 19.3 What stands on airfields and along streets
- **Models** (`tools/blender/airfield/build.py`, one script, 1.3 MB): parked Hornet thinned from the sim's own jet (18,900 / 4,100 / 2,300 triangles, plus a
  centreline tank, as in the photos), light high-wing four-seater, ramp refueller, tow tractor, cobra-head street light, twin-head car-park light, 26 m
  floodlight mast, taxiway and runway edge lights, PAPI box, wind cone, distance signs 1 to 13. Drawn by `src/props.ts`.
- **Placing** (`tools/rb/ramps.py`, in the `night` stage; pax and boulder re-run, taxi lights and `night.png` unchanged):
  - *Hornets* only at Navy fields (FAA ownership), in rows of two or more in front of a hangar, nose out: whole footprint on apron, 4 m from
    any building, 110 m from a runway, open pavement ahead to taxi out, no parked car in the way. 34 at NAS Patuxent River, with 3 refuellers and 3 tractors.
  - *Light aircraft* where the photo shows one: a cross of the common size matched at 24 headings. Boulder Municipal: 26 found, none false, about 6 missed.
  - *Distance signs*: every 1000 ft on the left of runways over 1800 m, on grass. *Wind cones*: 300 m in from the ends of lighted runways; they turn and lift with the weather's wind.
  - *Lamps*: the posts stand exactly where the night's light already came from. Both now use the lane lines found in the photo to stand clear
    of wide roads; posts that would be in a crossing road, a building or a car are left out. 19 floodlight masts that stood in hangars are gone.
- **Water towers** are a ball on a flared column, not a diamond.
- **Cost**, on against off: ramp row +0.7 ms (10.7 in all), 150 m over the ramps -0.1, road 0.0, 60 m over the road -0.2.
- **Left out**: traffic signals (no data says which junctions have them), dock pieces (the photo's docks are not told apart from boats), approach-light
  masts, hold signs (no taxiway names in the data).
- **Still wrong**: Boulder's photo still has the flat aircraft under the models; big transport aircraft in Pax's photo stay flat; Hornets carry no unit markings;
  the ramps' positions are a rule, not a record of any day.

### 19.4 Trees
Against the photos in `reference/trees/photos`, worst first:
- **Leaves half a metre long.** A spray was one shoot of 20 leaves drawn 1.3 to 1.9 times life size. `sprays.py` now builds a real twig system of
  the size it is drawn at: a main twig, side shoots (in pairs on maples), leaves of true size on stalks, 80 to 190 a spray, bundles of needles
  round the shoot ends on pines. The leaves underneath and further in are darker, so a spray no longer goes flat green at 30 m.
- **Solid patches at middle distance.** The atlas mips swelled each leaf (coverage +33 % every two levels); they now hold it within a few percent.
- **Stretched foliage.** Lidar crowns are slimmer or wider than the models were, so models were squeezed to half or pulled to 2.2 x width. Each form
  now has a slim, a middling and a wide individual at the widths the lidar asks for, and the placer takes the closest. Three individuals a form, not two.
- **Frosting.** The leaves' waxy shine turned sunlit sprays white: cut to a quarter; half of what it gave from straight above went back into the tint.
- **Edge-on cards** smeared into streaks: gone below about 5 degrees.
- **Eastern redcedar** is a species of its own (`eastern_redcedar.json`, cords of scale leaves); the last old-library tree is out of the regions.
- **Bare twigs** follow the new sprays: fine twigs, no orange stars.

Old and new, same Mac, one after the other (busy ms a frame; GPU memory 1.51 to 1.62 GB with vehicles and airfield models):

| view | before | after |
|---|---|---|
| forest 150 m | 18.7 | 17.3 |
| forest edge 60 m | 25.7 | 23.2 |
| under the trees | 17.6 | 15.8 |
| forest 1500 m | 17.6 | 17.8 |
| bare forest 150 m | 23.7 | 21.9 |
| tree line 20 m | 10.1 | 10.0 |

Colour against the old match: 1500 m within 1 %, straight down at 400 m 6 % darker.
**Still wrong**: desert plants keep their old sprays; needles don't show singly beyond 15 m; pine crowns are rounder than a loblolly's flat tiers;
trunks are smooth tubes with a bark picture.

### 19.5 Clouds
Against `reference/sky/photos`, worst first (all in `clouds.wgsl` and `atmosphere.wgsl`; no new textures, so no Blender volumes were needed):
- **Flat, dark storm undersides.** More small relief, light through the thin places twice as strong, grey instead of blue, and
  half of the haze in front of a near storm is in its shade. `storm_belly` brightness (5th, 50th, 95th percentile) was 32, 49, 104 and is 38, 61, 122;
  the photo has 52, 84, 159, so it is still darker than that photo.
- **Four storm shapes in a square.** A slow field over 200 km makes each round of them up to 30 % lower. Slimming them the same way tore the
  flanking towers loose from their storm and was dropped. The four shapes themselves are still four.
- **Towers cut off square.** Found by looking down from 9 km: the bell under a storm went on up through its top. It now ends 4.5 km up.
- **Dusk.** After sunset the band over the sun is orange and brighter, and the sky across from it a greener blue; clouds in the last light are
  grey-violet, not maroon. This is a correction fitted to the photos, not computed scattering.
- **Edges.** The crisp heads start in 15 m instead of 24, drying ones in 120 instead of 220. The rest of the softness is the half resolution.
- **Rain at a storm's edge.** Far, long steps take the mean of the shadows: no hard line, less grain.

Cost, busy ms, frozen old build against new: anvil 18.2 to 18.1, storm underside 11.4 to 11.9, shelf 11.2 to 11.6, golden cumulus 21.1 to 20.0,
clear dusk 12.5 to 11.6. The cloud pass alone is 0.1 to 0.4 ms dearer in storms.

Still wrong: the shelf stays brighter and bluer than its photo; seen side on it is a band, not a wedge; cumulus bases far off run together in
stripes; storm shapes repeat, only their height differs.

### 19.6 Checks, timings and what is left
**Checked**: default summer, spring, autumn, winter and snow, every weather, dusk and night at pax; seasons, storm and night at Boulder; rain, storm, dusk
and night at nyc (not nyc in snow). No console errors from the sim. `region.py verify` OK for pax, boulder, nyc, knhk, pax_dev and luke_dev: the shared asset
list had gone stale when the tree library was rebuilt, and nyc had not been sealed since Phase 18.

**Timings**, old code against new, same warm Mac, 1280x800 (`baselines/2026-12-23_p19/after.json`):

| view | busy ms old | new | p95 old | new |
|---|---|---|---|---|
| region 1500 m | 18.8 | 19.3 | 33.4 | 33.4 |
| runway final | 16.6 | 15.7 | 18.6 | 18.6 |
| suburb 150 m | 17.7 | 17.4 | 33.3 | 33.2 |
| water 300 m | 21.2 | 21.5 | 35.1 | 35.3 |
| forest 150 m | 21.9 | 20.5 | 35.3 | 34.4 |
| bare forest 150 m | 24.2 | 22.4 | 35.3 | 35.2 |
| forest edge 60 m | 26.2 | 24.5 | 35.2 | 35.3 |
| rain, eye level | 16.7 | 17.1 | 18.5 | 31.8 |
| rain 300 m | 19.7 | 19.3 | 34.1 | 33.4 |
| ramp 30 m | 13.7 | 13.7 | 18.6 | 17.9 |
| car park 30 m | 17.0 | 16.6 | 31.9 | 32.4 |
| snow, eye level | 18.1 | 17.7 | 33.4 | 33.3 |

Rain at eye level is the one view whose slow frames got worse. In flight, mean frame, cockpit / chase: fair 22.1 / 26.7 old, 22.5 / 27.7 new; rain 22.5 / 27.9, 22.7 / 27.8;
storm 28.2 / 32.9, 25.8 / 31.5. The last pair came after a speed-up: storms had been 1.5 to 2 ms slower in flight, so puddles are no longer worked out where none can
show, the mirrored ray stops at 600 m, and a storm draws one shadow map a frame above 60 m. GPU memory: +113 MB (1.51 to 1.62 GB).
60 frames a second holds in the median of most still views, not of the forest edge, nor in the chase view.

**Still wrong, ranked**
1. ~~Marina at pax: sheds and trees standing in the water~~ (fixed, 19.7). ~~Docks and piers hardly visible, quay drawn as water~~ (fixed, 19.8).
2. Smudges in the ground photo where cars were taken out; a dark patch shows beside parked cars at eye level.
3. The shelf cloud is too bright and blue, and a band instead of a wedge; storm shapes repeat, only their height differs.
4. Pine crowns are rounder than loblolly's flat tiers; trunks are smooth tubes; desert plants still have the old sprays.
5. Car lamps have ragged edges closer than about 2 m; moving traffic is still lights only.
6. A mirror in a puddle loses what the top of the screen cuts off; roofs do not look wet.
7. Snow ground in the ramp view has greenish patches; a cedar under a lamp at night is too green.

**Dropped**: slimmer storms (their side towers came loose); traffic signals, dock pieces, approach-light masts, hold signs and a larger ship (no reliable data to place them, or not reached);
Blender-baked cloud volumes (not tried: the worst cloud faults were in light and shape, not in the noise).

**Superseded**: `renders/b8_nyc`, `renders/b8_pax` (46 MB) were deleted on 2026-12-24. The old procedural trees (`public/assets/trees/trees.json`, `tree_{cedar,hardwood,pine}*`, `leaf5_*`,
23 MB) were listed here too, but are still in use, so they stay: `src/scatter.ts` loads `trees.json` in every region, the `veg` stage reads `leaf5_*`, and the small look-dev areas draw the models.

### 19.7 Marina: nothing on the water that isn't there (2026-12-24)
**Cause**: the lidar sees a moored yacht as a block 3 to 6 m tall and its mast as a small crown, so they became sheds and trees. The two water maps
could not veto them: the national survey is up to 20 m off along the quay, and the photo's water test stops at every boat.

**New water map** (`tools/flatwater.py`): the government height model is levelled exactly flat over open water, with boats and docks taken out. Cells that
differ by under 3 mm from their neighbours, in sheets over 2000 m2 that the survey or photo partly confirms, are water. It follows the quay to about 2 m.

**Buildings**: being on water is no reason to go. All 165 building records on Pax's water were read off photo sheets, and 107 are real boathouses and covered
docks. A record goes when the photo shows plain water there, when it is a flat deck under 3 m (a pier), or when it is rough, scattered and light beside dark
(boats). Against those hand labels: 49 of 53 false ones caught; two debatable real ones lost (a houseboat, one small boathouse). Still there: a few boats and a sandbar.

**Trees**: a crown over water moves its trunk to the bank if that is within 4 m, stays if the photo is green there (reeds, islets), and goes otherwise.
The first version took 360 real reed-bed shrubs off a pond in pax_dev; the greenness test came from that.

**Run**: pax_dev counted first (nothing lost, 22 trunks moved ashore), then the four marina tiles, looked at in the sim, then the rest of pax. 49 building records,
282 trees and 18 shrubs taken out, 950 trunks moved ashore. The rules were applied to the existing records (`tools/flatwater.py pax`), so nothing else in them changed;
`features` ran again on the 19 affected tiles (`region.py build --tiles`), so boats could be found where the sheds had been, then `night` and `pack`.
Future builds use the same rules inside the building and tree stages.

**Not run then** (done in 19.9): nyc. The same rules would take out 138 of 213 records there (ships and barges of 2013 standing as blocks in the rivers), checked on a photo sheet only.
Boulder has two islands with a "building" on them.

**Result**: 3D boats 669 to 679, `region.py verify` and `shape_check` OK. Marina from 60 m, old packed region against new: 20.3 to 20.9 ms of work a frame (boats stand close where
the sheds were); ramp view 13.4 to 13.6. (The display was pacing both at 30 frames a second that day, so only the work is comparable.)

**Next here**: covered docks still wear shop or warehouse walls down to the water. (The quay drawn as water and the docks: 19.8.)

### 19.8 Shoreline and piers (2026-12-24)
**Shoreline** (`rb/water.py shoreline`): the water's edge the sim draws came from the national survey, up to 20 m off along the quay, so a strip of car park was water.
It now comes from the levelled height model (19.7), with the survey kept only for what that model lacks: small ponds, narrow creeks, regions without 1 m heights.
Beside levelled water the survey's water also has to be no higher than it (0.25 m). `water_nhd.png` holds the distance to the edge, 8 m either way, instead of coverage
(`nhd_coding` "distance"): at 5 m a pixel an edge interpolates to a straight quay where coverage gave steps. 118 to 328 KB for pax. Regions not rebuilt read as before.

**Finding piers** (stage `docks`, `rb/docks.py` -> `docks.json`): a deck is grey or tan, clearly brighter than the water round it, straight, even in width, and tied to the bank or to
another deck. Lines are taken greedily, best first: deck counts for a line, water against it, a boat lying across for nothing. Height is the lidar's, one for decks that hang
together. What it had to learn, each from looking at photo sheets:
- Brightness is judged against the water within 30 m. One level for a whole tile hid every dock over pale shallows.
- Sun glint lines up into dozens of parallel "decks": a deck is solid between its edges, glint has water all through it.
- Boats have grey insides: a finger has to be square to a deck it touches and of its colour, and one colour from end to end.
- Sand under shallow water fades out at its edges, a deck does not.

**Models** (`tools/blender/docks/build.py`, 16 KB): one bay of deck (planks, stringers, caps; 250, 20 and 20 triangles) and one piling (106, 19, 10). Vertices hold on to an edge, the deck or
the water instead of being scaled, so planks keep their size at any width. `src/docks.ts` lays the bays: planks to 38 m, plain bays to 260 m, one long box beyond, to 5 km.
Colour is the photo's for that pier.

**Two survey levels**: at pax two height surveys meet at sea with 0.00 m on one side and -0.75 m on the other. The higher side looked like land beside its neighbour
and left 931 false islets and slivers. Ground is now compared with the highest levelled water within 60 m, and low level ground counts as a creek's own sheet: 70 were left,
mostly single cells, before a last pass for specks. The twelve largest places that changed were read off photos; all are water, and no quay moved.

**Water colour**: a dock or boat in the photo tinted the drawn water brown and red. Where the photo is brighter than the places 6 m round it, the shader takes their
brightness and the water type's own hue. The photo's forest class no longer puts ground in open water more than about 2 m from the edge.

**A swapped setting, old**: `world.ts` wrote the water raster's and the forest floor's settings into each other's places (since 6B.0). Harmless where both rasters have the
same size (pax, boulder); in nyc and pax_dev, where they differ, water types and shore distances were read from the wrong cell. Fixed.

**Result**: pax has 1,299 decks, 34.1 km, the longest 248 m. pax_dev has none, rightly. Of 60 picked at random, 58 were piers and two were boat wakes; wakes are now
refused (no bank within 30 m and nothing standing in the lidar). Work a frame, old shader / new with piers: marina from 60 m 21.8 / 22.2 ms, beside a pier 18.3 / 18.4,
from above 17.5 / 17.9; repeat runs differ by 0.6. Turning the piers off saves nothing measurable, and they take 1 MB. (The display ran at 30 a second that day, so only the
work compares.) Looked at in rain, snow, dusk, night and storm.

**Still wrong**: some heads of T piers and short docks under crowns are missed; a wide ladder-shaped trestle near (-1537, -2117) is two thin decks; now and then a boat's inside
is a short finger dock; decks may run a few metres past the bank; faint smudges of the photo's boats remain in the water from above.

### 19.9 New York harbor: islands, piers, barges (2026-12-24)
Asked for: "little things out in the middle of the harbor that seem to be getting ignored". Each kind was traced to its own cause.

| What stood or lacked | Cause | Fix |
|---|---|---|
| Little Island cut off, quays wrong | survey older than the island | shoreline of 19.8 run at nyc |
| 135 records of ships, barges, pier decks as buildings | 2013 lidar, no water check then | rules of 19.7 (`flatwater.py nyc`) |
| 28 more ships, ferries, round caissons | look like boathouses to the rules | read one by one off the photo: `reference/labels/nyc/afloat.json`; a rebuild leaves them out |
| Rows of street lamps and traffic across the water | the map draws the Battery, Holland and Midtown tunnels as roads | `rb/night.py tunnels`: 429 cells of 20 m, no lamp, car or sign there. A road the photo shows stays (a low bridge at pax) |
| Two clumps of trees in open water | dark green water passed for forest the lidar had missed (rule of 6B.0, made for steep slopes) | that rule now needs a slope (0.8 m over 16 m). Boulder's forest tiles come out the same to the tree |
| No footbridges, no concrete piers | the pier finder takes timber decks up to 9 m wide | wide decks, below |
| A container yard and part of a rail yard drawn as water | filled basins still in the survey | `rb/water.py phantoms`: big, uneven, grey and bright patches go |

**Wide decks** (`rb/platforms.py`, in the stage `docks`): level ground 1 to 9 m over levelled water in the lidar, or, for what was built since, solid and of one tone in the photo and tied to
the bank; cut into the largest turned rectangles up to 45 m wide. Every deck, wide or narrow, is then compared with the photo beside it (`docks.py sift`): glint, oil booms, bridge
cables over the water, beaches, islets and lines across moored barges go. The cuts were read off photo sheets of about 190 of the 458 first finds, then all 137 rejects and 141 of those kept were looked at.
`docks.json` kind 2 is concrete on rows of piles, kind 3 floats: a hull to the waterline, no piles (`src/docks.ts`, `docks.wgsl`).

**Result**: nyc has 306 decks: Ellis and Liberty footbridges, both bridges of Little Island, the piers of Liberty and Governors, Morris Canal marina, the moored barge. pax gains the tug
pier's concrete. Piers on against off, interleaved: footbridge 17.5 / 17.5 ms, marina 15.3 / 15.7, Governors 20.5 / 20.7: nothing measurable.

**Tried and dropped**: judging every survey pond by evenness and the photo's water test. Most of pax's real ponds lie under trees and failed both, so only bright grey ones go.

**Still wrong**
1. Port cranes at Red Hook stand as apartment towers. ~~The Statue of Liberty is a brick tower on a star~~ (19.10).
2. Little Island: its photo runs down the sides in streaks, and it has no trees (it is newer than the lidar).
3. Ships over 32 m, ferries and their slips are not drawn: no model, and the photo leaves a pale smudge of them on the water.
4. In the half with 0.6 m photos (Brooklyn, Red Hook) narrow finger docks are mostly missing. A few small moored boats are drawn as flat hulls.
5. The south-west and north edges have a blurred photo; what stands in the water there cannot be checked.

**Bridges** (`rb/bridges.py`). Checking the tunnel rule turned up a 633 m low road bridge at pax, (541, 1975) to (1158, 2114): over the 600 m limit of the short-bridge rule, so its road ran
under water. `find_low` adds such decks: dry at both ends, over levelled water, and a road in the photo. Its map line lies up to 8 m off the photo's road, so there is a small jog at the ends.
The new shoreline had also moved the seeds of the long-bridge trace, and a re-run cut the Williamsburg Bridge from 2130 to 580 m; the trace now takes the longest of nine starts.

### 19.10 The Statue of Liberty (2026-12-24)
Asked for: the statue and its base modelled in Blender. Cranes and ships were left out on purpose.

**Sources**: the measured drawings and photographs of HAER NY-138 (public domain; `reference/landmarks/liberty/ledger.json`) and USGS lidar.

**Model** (`tools/blender/liberty`, three scripts, about a minute in all):
1. `refs.py` cuts the four statue elevations out of the sheets.
2. `sculpt.py <work dir> [robe|bare|head|flame]` makes solids as distance grids: bodies from their outlines in two views and four plan sections, folds carved from the lines of the
   drawings, face and hair by hand against the close-up photos.
3. `build.py` (Blender) skins and thins them and adds what has edges: crown with 25 windows and 7 rays, torch, tablet with its date, pedestal, two terraces, the star of Fort Wood.
   Open sky per vertex by rays. Four versions: 114,000, 31,000, 7,600 and 2,700 triangles; the next takes over at 170, 480 and 1500 m. 3.5 MB.

**Place**: `reference/landmarks/<name>/place.json` holds latitude, longitude, height and heading. The star outline was fitted to the lidar; both terrace floors then agree within 4 cm. The flame ends 0.7 m
above the highest lidar point (92.74 against 92.03 m): a tip that thin is easily missed between pulses.
A new stage `landmarks` (`rb/landmarks.py`, 1 s, after `docks`) writes `landmarks.json` for any region the place lies in and takes out what stood there: the building records within 45 m, trees on
the fort's ground, and the FAA obstacle that drew her as a 92 m pole. `src/landmarks.ts` and `landmarks.wgsl` draw it: patina, coursed granite, gilded flame, rain, snow, floodlights after dark.

**Cost**, on against off, interleaved: 22.7 / 24.1 ms, close up 15.9 / 16.4, whole island 24.8 / 24.9: nothing measurable.

**Not modelled**: planters, railings and lamps on the plaza, the entrance pavilion of 2018-19 and the new museum (the lidar's block stands there). The folds are the drawings' own, so between
the drawn lines the cloth is plain. The torch gallery is a relief of arches, not open work. Floodlights throw no shadow.

## Phase 20: Closer to real photographs (2026-12-24, overnight)

**Method.** Fourteen fixed views (`reference/regions/shots/{nyc,pax,boulder}/p20.json`, 1280x800): eye level to 1500 m, midday and low sun, each beside a real photo of a like scene.
Rendered before anything changed, and again after every step; a change stays only if the picture came closer. Speed: frozen old build against new, one after the other, `sim.perf`.
`p20w.json` holds some of the views in rain, snow, dusk and night.

**First giveaway in each pair, before**

| View | What gave it away |
|---|---|
| nyc street_eye | shaded street navy and smeared, no paint or kerb, no shops, one flat window grid |
| nyc row_15m | one endless brick wall: no houses, cornices or stoops |
| nyc canyon_30m | the same grid again, thin parapets, bare roof |
| nyc city_300m | pale, evenly lit towers; One World Trade in stone |
| nyc downtown_low | far too dark and blue; the photo glows orange |
| pax road_eye | asphalt a pale smear without edges |
| pax lot_30m | dark blotches and white smears where cars were; flat light-green trees |
| pax edge_eye | trees evenly lit, no deep shade |
| pax town_300m | navy roads, dull milky forest |
| pax forest_150m_low | much too dark, no warmth |
| pax field_1500m | milky haze |
| boulder lot_eye | blotchy asphalt, blue smudges |
| boulder airport_110m | lime trees |
| boulder forest_150m | near-black holes |

They agree with the order of work asked for.

### 20.1 Light and tone
Photos hold more contrast (darkest tenth 15-50, lightest 210-250 of 255; the sim 50-100 and 195-205) and their shade is grey, not blue.
- Skylight in shade by day is 70 % grey (`SHADE_GREY`, atmosphere.wgsl): it was the blue of the open sky alone, without what walls, ground and clouds send back.
- composite.wgsl: the exposure opens for dark scenes (up to 1.75x, 2.8x at low sun), an S-curve (`CONTRAST`), 35 % less haze light near by (`VEIL`), and a low sun keeps its orange (`WB_LOW` 0.38 -> 0.04). All off at night.
- Leaves: less yellow-green, darker inside the crown, less glow through (trees.wgsl). Walls no lighter than 0.36.
- Contact shading (`contact()`): eight depth samples within 0.9 m, against the plane of the pixel's neighbours, to 220 m.

Tried and dropped: half-grey shade (still navy), contact shading by opposed pairs (lines on tarmac at grazing angles, halos round poles), twelve samples at more strength (0.7 ms, and street trees went black).

### 20.2 City streets and buildings
No region was rebuilt: all of it is made in the page from the records there are. Kinds by rule (`City` in buildings_worker.ts, `cityWall()` in meshes.wgsl), dense regions only.
- **Towers**: parts that touch are one building with one facade. A tall building that keeps most of its floor to the roof is modern (76 % glass); one that climbs in steps to a small top is pre-war (stone, brick). One World Trade comes out glass, the Empire State stone.
- **Rows**: lots of 6.4 m, each its own house: brick or paint, windows, lintels, cornice; a shop front with sign, shutter or awning (78 % of lots on avenues, 32 % on side streets), else a front door up a stoop; fire escapes on some. Lofts, stone towers, glass towers and ribbon offices each have their own walls and ground floors.
- **Windows**: blinds, shades and curtains that differ by room, air conditioners, deeper reveals. Glass is no longer lit like paint.
- **Roofs**: stair heads, air handlers, vents and water tanks by roof size.
- **Streets** (`cityStreet()` in world.wgsl): the fitted street sections were in the region already and only painted, blurred, into the photo. They are now drawn sharp within about 500 m: asphalt with patches, tar and iron covers, gutter, kerb, flags to the building line, crosswalks and stop lines by the rule the photo was painted with.
- Trees and shrubs no longer grow on a roadway (`paved()` in scatter_worker.ts); that holds in every region.

Speed: made everywhere, the new geometry cost 490 MB and 5 ms. Now cornices, stoops and fire escapes stream in cells of 160 m within 330 m, and blocks past 320 m and ground outside the lines' window use shaders compiled without the close-up code.

Tried and dropped: sealed cracks as long curves (cartoonish), blinds in 60 % of windows (white facades).

Still wrong: some front doors stand a little low on sloping streets; side streets no fitted block covers keep the blurred photo; shop signs are strokes, not words; stone rows show blocks too large.

### 20.3 The photo's own shadows and cars (tools/rb/shade.py, vehicles.py)
- Boulder tile 255_256 rechecked first: road and lawn shadows gone, no pale blotches. Faint soft dark patches stay under trees and one tennis court is slightly smudged.
- A shadow the heights predict but the photo does not show (less than 0.28 log darker than its surroundings) is left alone: old lidar against a newer photo.
- **Felled woods.** pax's shopping centre stands where the lidar still has forest. Lidar canopy over half of 40 m with no forest in the photo is taken as felled: no shadow is removed there (shade.py), and near
  roads or buildings no trees are planted (scatter_worker.ts). That took a phantom wood out of the pax car park.
- Cars: the whole patch goes (car, rim, shadow, what is left over), filled from the nearest clean ground with matching grain and a soft edge; walls, roofs and beds are kept out of it.
- Known gaps: a slanted row of cars parked bumper to bumper is not found and stays flat in the photo; buildings' shadows on asphalt stay in part.

Proved on pax_dev and luke_dev (both `verify` OK). luke_dev's photo has too few shadows to work with (score 0.07), so the step skips itself there.

### 20.4 Trees from 10 to 150 m (trees.wgsl, trees.ts)
- `clump()`: light and dark over 2-3 m inside a crown, the same in the mesh and in the far picture of it. This made the largest difference of all the tree work.
- Trees differ more in brightness and lean to yellow or blue; needles have their own olive (Boulder's pines were blue-grey).
- The far pictures of trees still used the old crown depth (0.38); far forest was too dark for it. Loblolly foliage is drawn into tiers. Bark has plates and dark between them.

Tried and dropped: needles without the green (Boulder's forest went brown), bark at full contrast (pine trunks black), the felled-wood rule everywhere (it bared a Boulder hillside).

### 20.5 Movement (src/traffic.ts, src/boating.ts, wake.wgsl)
- **Cars** drive the traced roads and fitted streets: right side, lanes, signals, giving way, following, one-way streets, bridge decks, none in tunnels. Within 1000 m in a city, 1500 m elsewhere; they shrink away at the edge, so none pops.
  After dark the near ones carry their own lamps and the far ones stay the moving lights they were. `?traffic=0` turns cars and boats off.
- **Kerbs**: three in four spaces along fitted city streets hold a parked car, by rule, within 480 m.
- **Boats**: closed courses over the depth-from-shore map, keeping right and off docks, with a wake that follows the course. Places come from the clock.
- Offline test (ten minutes each): pax no overlap, no car stuck; nyc some overlaps in crossings, mostly at the start, and 4-9 cars that wait long.

### 20.6 Harbor ships, dusk, evening sky
- **Ships** (tools/blender/vehicles/boats.py, `BOATS`): an orange double-ended ferry (94 m), a commuter ferry (27 m) and a bulk carrier (180 m), written from general proportions, no drawing or photo copied. A dense city's
  water gets three ferries and five commuter ferries, wide water three ships; big ones keep further from shore. Vehicle files 1.2 -> 1.5 MB.
- Wakes work out no foam noise where there is none: a ship's strip is 900 m long and had cost about 1 ms at downtown_low.
- **Dusk**: the exposure opens through dusk as well, so streets and lots are readable; under a storm it stays down.
- **Evening sky**: 20.1's warmer low sun had turned shaded clouds yellow. The old white balance is back on sky and land past 20 km, the ground keeps its gold (`WB_SKY`, `WB_LOW`).

Tried and dropped, shelf cloud: a wedge ahead of the storm with less haze before it (harsh contrast, blue contour lines, no wedge to be seen from the photo's place), and a softer underside (nearer to
`shelf.jpg`, further from `storm_belly.jpg`, and far too pale). clouds.wgsl is unchanged; the shelf still reads as a flat band.

### 20.7 Region builds and frame times
Proved on pax_dev and luke_dev, then features, pack and finalize only, three jobs, `verify` OK for both:

| region | features | pack | finalize |
|---|---|---|---|
| pax (239 tiles) | 4865 s | 967 s | 52 s |
| boulder | 8626 s | 1377 s | 83 s |

pax gained most: the car park's smears and orange blob are gone. In Boulder's three fixed views the new photo changes little, and the blue smudges on the airport ramp are still there (faded paint, not cars).
nyc was not rebuilt: its photo keeps its shadows and car smudges, under the streets that are now drawn.

Frame times at 1280x800, `?cpages=896`, frozen old build (2d06e48) against the finished code on the finished regions, interleaved, two passes on a warm machine. Busy = GPU work a frame, ms. The interval comes in the screen's 16.7 ms steps.

| view | busy old | busy new | p50 old | p50 new | p95 old | p95 new |
|---|---|---|---|---|---|---|
| nyc street_eye | 16.3, 14.9 | 14.0, 13.8 | 16.7, 16.7 | 16.7, 16.7 | 18.6, 18.0 | 18.1, 18.6 |
| nyc row_15m | 9.6, 9.6 | 12.0, 12.3 | 16.7, 16.7 | 16.7, 16.7 | 18.0, 18.7 | 18.4, 18.6 |
| nyc canyon_30m | 10.9, 10.9 | 14.7, 14.0 | 16.7, 16.6 | 16.7, 16.7 | 18.6, 18.7 | 18.7, 18.5 |
| nyc city_300m | 19.3, 18.4 | 19.3, 18.6 | 16.7, 16.7 | 17.0, 16.7 | 34.0, 33.4 | 35.2, 34.5 |
| nyc downtown_low | 21.5, 20.2 | 21.6, 21.9 | 17.5, 17.0 | 17.6, 17.3 | 33.8, 34.7 | 35.2, 35.0 |
| pax road_eye | 17.4, 17.6 | 18.8, 17.4 | 16.7, 16.7 | 16.7, 16.7 | 32.5, 33.4 | 33.4, 33.4 |
| pax lot_30m | 20.2, 20.1 | 21.1, 20.6 | 17.3, 16.8 | 17.9, 17.1 | 34.2, 35.3 | 34.6, 34.8 |
| pax edge_eye | 12.1, 11.9 | 13.4, 13.1 | 16.7, 16.7 | 16.7, 16.7 | 18.5, 18.6 | 18.6, 17.9 |
| pax town_300m | 20.1, 20.2 | 19.7, 21.0 | 17.1, 17.2 | 16.8, 17.4 | 35.0, 34.4 | 34.3, 34.7 |
| pax forest_150m_low | 22.9, 22.8 | 22.8, 23.6 | 31.8, 31.5 | 32.2, 32.5 | 35.3, 35.2 | 35.2, 35.0 |
| pax field_1500m | 20.4, 19.9 | 20.8, 19.1 | 17.3, 17.4 | 16.9, 16.7 | 35.1, 35.2 | 35.2, 34.5 |
| boulder lot_eye | 20.0, 18.7 | 19.4, 19.2 | 16.7, 16.7 | 16.7, 16.8 | 34.3, 33.4 | 34.7, 34.1 |
| boulder airport_110m | 20.8, 19.6 | 19.7, 20.0 | 16.8, 17.0 | 17.1, 16.7 | 35.2, 35.2 | 34.1, 34.9 |
| boulder forest_150m | 22.4, 22.4 | 23.0, 22.6 | 31.3, 18.7 | 31.6, 31.5 | 35.3, 35.3 | 35.1, 34.6 |

GPU memory, MB, old to new: nyc 1687-1699 to 1687-1731, pax unchanged (1630-1644), boulder 1756-1779 to 1758-1791.
**Over the limit set for this phase**: row_15m (+2.5 ms), canyon_30m (+3.4 ms) and pax edge_eye (+1.3 ms) do more work than before. They still hold 60 fps with the same p95; no saving elsewhere was found to pay for it. The rest is within noise.
Not at a steady 60 fps, before or after: pax forest_150m_low and boulder forest_150m drop to about 32 fps (31-32 ms) when the machine is hot.

The last gallery round found two faults the fixed views had missed, both fixed:
- The felled-woods rule took real trees off Ellis and Liberty Island. It now also needs asphalt and concrete over 60 % of the place in the photo (98 % of pax's shopping centre passes, nothing on the islands). `shade.py` still has the looser rule: there it
  only leaves some tree shadows in the photo. Change it with the next features build.
- Trees seen from beneath went nearly black. From below, a crown now shows the light that comes through its leaves (`under`, trees.wgsl).

### 20.8 Still wrong, ranked
1. Asphalt from eye level away from nyc (pax road_eye, boulder lot_eye): smooth and blotchy, no edges, cracks or crisp paint; the ramp's blue smudges. Town roads look navy with pale verges.
2. nyc side streets without a fitted block keep the blurred photo, and its photo still holds shadows and car smudges.
3. Facades close by: shop signs are strokes, not words; stone rows show blocks too large; some doors stand low on slopes. Downtown towers are plain.
4. Trees from 10 to 60 m still read as cards and clumps, not branches.
5. Shelf cloud: a flat band.
6. Night: unlit streets, the harbor and the ground towards an evening horizon are nearly black.
7. A slanted, tight row of cars is missed and stays flat in the photo; building shadows on asphalt stay in part.
8. pax, forest_150m: a wood by the shore (about 1000, -3400) is bare. The lidar has it as 3 m saplings, the photo as grown forest, and since 19.9 trees are filled in on slopes only. Older than this phase.
   A fix has to tell it from crops, marsh and dark green water.
9. A cloud close to the camera at a low sun is too orange (region_1500m_sunset).
10. Traffic: some overlaps at nyc crossings, 4-9 cars that wait long. One small boat turns too tightly, with a hooked wake.

Unchecked: tunnel mouths on screen (the rule keeps cars out; only the offline test covers it); right-hand driving was looked at in one nyc street only.
Superseded files: none found.

## Phase 21: Smooth in real play (2026-12-25)
Goal: 60 fps median and p95 under 20 ms on fixed flights at the real window size, hot too, with nothing lost that a player would notice.

### 21.1 The flight test (src/flighttest.ts)
`?fly=air&ft=all` flies four fixed 15 s paths and saves `ft_<tag>_<region>.json`: `low` (over forest or town, 120-130 m), `cross` (300 m; Manhattan at nyc), `approach` (a 3 degree glide slope, from
the cockpit), `turn` (78 degrees of bank, 1000 m radius). `&ftsoak=600` flies them for ten minutes first; `&ft=0` gives the console API `sim.ft`. Paths exist for pax, nyc and boulder.
`tools/serve.mjs` serves a production build. A frame runs from one flight update to the next, so a stall is logged against the work that caused it. (The first runs logged it one frame late and
made tile arrivals look guilty; the tables below hold, but not their lists of long frames.)

### 21.2 Before: commit 25e7eda, Chrome 159, 1440x709 (full window), default settings, M1 8 GB
Cool machine, fps / p50 / p95 / p99, ms, and GPU time from first pass to last, p50:

| | low | cross | approach | turn |
|---|---|---|---|---|
| pax | 26.5 / 36.8 / 64.8 / 113, GPU 31.9 | 35.4 / 27.5 / 39.4 / 81, GPU 23.4 | 45.2 / 21.5 / 37.7 / 48, GPU 18.9 | 30.8 / 31.8 / 39.0 / 51, GPU 26.7 |
| nyc | 32.7 / 29.8 / 56.6 / 96, GPU 27.9 | 31.0 / 32.0 / 56.2 / 81, GPU 28.4 | 45.4 / 21.7 / 38.0 / 48, GPU 18.9 | 34.5 / 28.1 / 44.6 / 75, GPU 24.5 |
| boulder | 24.0 / 40.0 / 69.2 / 133, GPU 35.1 | 31.6 / 29.9 / 50.6 / 144, GPU 24.3 | 40.6 / 23.0 / 40.4 / 53, GPU 20.3 | 27.1 / 33.6 / 57.9 / 168, GPU 27.9 |
| pax after 10 minutes | 24.1 / 40.9 / 50.6 / 68, GPU 36.3 | 31.9 / 30.7 / 38.5 / 56, GPU 25.8 | 42.3 / 23.3 / 42.8 / 46, GPU 21.3 | 29.3 / 34.0 / 40.7 / 49, GPU 28.1 |

nyc `cross` and `turn` had not finished loading when they started. GPU memory 1.6-1.7 GB of textures and 0.3-0.4 GB of buffers; 1.7-4.2 GB of swap in use.

### 21.3 What causes the lag, ranked (written before any fix was timed)
1. **The GPU has 19-35 ms of work a frame and about 12 ms to do it in.** The page draws at the window's full CSS size; there is no upscaling and no automatic resolution (`renderer.render`
   multiplies the CSS size by the fixed `?scale=`; Chrome stretches the result to the screen's 2880 px). Savings with parts switched off, on held views (pax low / boulder low / nyc cross):
   - 0.707 scale (half the pixels): 6.8 / 8.1 / 8.7 ms. The biggest single lever.
   - the jet seen from outside: 7.9 / 8.5 / 8.4 ms, of which about 3.4 in its additive pass, where nothing should show in level flight.
   - ground: 1.0 / 6.0 / 5.3. Trees: 1.3 / 6.2 / 0.7, and 1.2-1.4 for their shadows. All shadow maps: 2.4 / 3.7 / 2.5. Clouds: 2.6 / 3.1 / 3.5. City buildings: 2.3 and 1.1 for shadows.
   - everything off still leaves 5 ms.
2. **The main thread stalls for 100-250 ms at a time**, which is the hitching (p99, and up to 1 s of each 15). Found by CPU profile, most of it new in Phase 20: `traffic.drop` rebuilt its
   whole lane index (115 ms), `traffic.read` built a tile of roads at once (50-100), `obstacles.rebuild` rebuilt every pylon, wire and bridge of the region when the ground under any one of them moved (100-300), the
   cockpit map asked for 66,000 ground heights at once (115), road lines (20), street lamps (20-30). `world.heightAt`, which they all use, looked up string keys through twelve levels.
3. **Memory**: 2 GB on the GPU and 100-380 MB of heap on an 8 GB machine that is already swapping. Garbage collection 250-410 ms in 15 s, up to 95 ms at once.
4. **Heat**: ten minutes of flying adds 2-4 ms of GPU time and takes 2-4 fps.
5. **Chrome itself, little**: compositing and waiting add 4-5 ms a frame. Hardware acceleration is on for everything. The user's own Chrome, a clean one, the app's browser pane at the same size (54 against 47 fps, a cooler
   machine), the dev server and a production build all come out alike. A second, hidden tab of the sim adds about 2 ms. Energy Saver could not be read.

Tile uploads, first blamed, cost about 2 ms a tile on the GPU.

### 21.4 What was changed
**Stalls** (`src/slice.ts`: long jobs give way after 2.5 ms, one job a frame): the lane index is kept up instead of rebuilt; roads, lamps, painted lines and the cockpit map are made in slices; each pylon, wire
and bridge is laid again alone; `heightAt` remembers the page over a point; height errors are worked out in the worker. Every frame: cockpit controls get a new matrix only when moved, building tiles are chosen
every third frame, a debug statistic is no longer worked out unless asked for (3 ms of CPU a frame together on pax `cross`).
**GPU, same picture**: the additive pass is skipped when no flame or vapour shows (3.4 ms); the jet and cockpit are drawn from coarser copies where their detail is finer than a pixel or a shadow texel
(`src/aircraft/lod.ts`, made at load, the model itself untouched); shadow maps the jet's shadow is not in are drawn half as often; tree cards skip the depth-first pass when the scene is drawn small.
**Smooth setting** (the default, chosen by Jay on 2026-12-25; key O switches to full size and is remembered, `?detail=1` forces it): the scene is drawn at 0.58-1 of the window, as large as 12.5 ms of GPU time allows (`Pace`), and brought up with an edge-following filter
and light sharpening (`upscale.wgsl`). The jet, cockpit, HUD and text stay at full size in their own layer. Captures are always full size.

### 21.5 After: fps / p95 ms, 15 s flights at 1440x709, old = 25e7eda
Cool = after a four-minute rest; hot = the same flights again after 20 minutes of flying.

| path | old, cool | full, cool | smooth, cool | old, hot | full, hot | smooth, hot |
|---|---|---|---|---|---|---|
| pax low | 28 / 59 | 34 / 45 | 49 / 28 | 24 / 56 | 32 / 45 | 45 / 32 |
| pax cross | 36 / 37 | 40 / 34 | 57 / 23 | 32 / 45 | 37 / 35 | 53 / 25 |
| pax approach | 48 / 36 | 54 / 30 | 60 / 18 | 42 / 42 | 50 / 36 | 60 / 19 |
| pax turn | 32 / 38 | 40 / 31 | 55 / 23 | 30 / 40 | 37 / 33 | 50 / 25 |
| nyc low | 32 / 57 | 44 / 41 | 58 / 23 | 30 / 64 | 39 / 46 | 54 / 33 |
| nyc cross | 31 / 54 | 39 / 42 | 52 / 29 | 28 / 62 | 30 / 57 | 50 / 35 |
| nyc approach | 45 / 38 | 51 / 31 | 60 / 19 | 42 / 41 | 45 / 38 | 60 / 19 |
| nyc turn | 31 / 52 | 44 / 32 | 57 / 24 | 31 / 49 | 40 / 33 | 55 / 23 |
| boulder low | 20 / 84 | 26 / 58 | 36 / 44 | 21 / 78 | 25 / 54 | 36 / 42 |
| boulder cross | 29 / 47 | 32 / 42 | 44 / 34 | 28 / 55 | 30 / 58 | 47 / 30 |
| boulder approach | 40 / 44 | 45 / 40 | 51 / 34 | 33 / 54 | 28 / 102 | 60 / 18 |
| boulder turn | 25 / 73 | 32 / 40 | 44 / 36 | 26 / 69 | 22 / 121 | 46 / 29 |

Boulder full size, hot `approach` and `turn`, had stalls of 200-430 ms that did not come back in two repeats (44 / 41, 45 / 40 and 32 / 41, 30 / 46). The cause was not found.
On most smooth flights the scene sat at the smallest size, 0.58. p95 under 20 ms is met only by the three approaches, in smooth, hot too (one cool Boulder approach had stalls: 51 / 35).
Pictures looked at: rain, snow, dusk, night, afterburner, cockpit, on the ground, New York, Boulder. Full size matches the old build. Smooth: forest and grass are a little softer; flicker between close frames is the same.

A floor of 0.7 instead of 0.58 (one cool run each, fps full / 0.7 / smooth): pax low 35 / 45 / 49, turn 41 / 51 / 56; nyc low 44 / 57 / 60, turn 46 / 55 / 58; boulder low 31 / 39 / 42, turn 37 / 48 / 50.
Most of the softness comes with the first step down, so Jay chose smooth. In the city small distant windows smear and small cars lose shape; that is smooth's visible cost besides the trees.

### 21.6 The three views that got slower in Phase 20 (full size, 1280x800, busy ms, two passes)
| view | old | new | lost in Phase 20 |
|---|---|---|---|
| nyc row_15m | 11.5, 11.5 | 10.4, 10.3 | 2.5 |
| nyc canyon_30m | 14.7, 14.7 | 13.7, 13.3 | 3.4 |
| pax edge_eye | 12.1, 12.1 | 11.3, 11.3 | 1.3 |

About half, a third and two thirds won back. The rest is the new streets and house fronts themselves.

### 21.7 Tried and dropped, and what still costs most
Dropped: leaving out tree cards under 2-3 pixels (no gain; under 5 pixels 1.6-2.2 ms, not taken further); no depth-first pass for tree cards at full size (nothing gained); hiding buildings (the ground behind them costs more).
Left, at 0.58 scale: ground, trees and their shadows about 8.5 ms of 17 (pax low); the jet and cockpit 2.5; clouds 1.7; about 5-6 ms with nothing drawn at all (sky tables, upscaling, clears).
