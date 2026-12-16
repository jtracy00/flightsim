# Baseline: KNHK, 2026-12-14 (WORKPLAN.md 0.5)

The state of the world renderer before Phases 1–5, for every later "better than" claim.
Code: branch `cockpit-representative-panel` working tree of 2026-12-14 (forest scatter, lidar buildings,
Phase 0 harness). Machine: MacBook Air M1, 8 GB (the reference machine). Capture: 1280 x 800, sun az 205°
el 34°, exposure 10 below 20 m AGL / 6 above, animation time frozen.

Re-create: `tools/shots.py knhk --review`, open `?world=knhk`, `await sim.sheet("<tag>")`, then
`tools/metrics.py sheet renders/<tag>` and `tools/metrics.py nadir knhk renders/<tag>`.

| File | What |
|---|---|
| shots_region.json | the shot list (tools/shots.py, set "region", centre = KNHK, radius 9.08 km) |
| targets_region.jpg | each picked target on the imagery (all 10 checked correct) |
| cameras.json | the exact cameras captured (positions, ground heights, fov, exposure) |
| sheet.jpg | the 23 shots, half size |
| sheet_metrics.json | luma percentiles, colour ratios, spectrum, sharpness, edges per shot |
| nadir_metrics.json, nadir_vs_naip.jpg | top-down shots vs the NAIP imagery of the same footprint |
| repeat.json | the same sheet captured twice: 10 of 23 pixel-identical, every metric within 0.24% |
| refs_metrics.json, R1_photo_map.json | every oblique/eye-level shot vs its reference photos (`metrics.py refs`), per material; photos themselves are not in git (see reference/regions/R1_knhk.md) |
| perf_a.json, perf_b.json | two perf runs, page visible throughout (see Performance below) |

## Measured against the imagery (top-down)

| Shot | Metric | Render | NAIP | Verdict |
|---|---|---|---|---|
| forest_top_400m | luma p5/p50/p95 | 20 / 78 / 131 | 30 / 54 / 72 | 45% too bright, ~2x too contrasty |
| | R/G, B/G | 0.65, 0.58 | 0.87, 0.80 | far too green and too little blue |
| | gap fraction | 0.18 | 0.07 | 2.5x too many dark gaps |
| | dominant feature size | 13.6 m | 2.2 m | whole round crowns ("polka dots/broccoli") instead of a continuous canopy |
| forest_top_1500m | luma p50 | 78 | 67 | 17% too bright |
| | gap fraction | 0.18 | 0.09 | 2x |
| | look | roads and roofs blurred | sharp | terrain picks a coarse imagery level at 1500 m even inside the 0.3 m inset |
| suburb_top_400m | sharpness (hf) | 0.129 | 0.022 | trees add round high-contrast blobs; roads under them blurred |
| | look | crowns on roofs and roads | | scatter density from the imagery mask, not real tree positions |

## Measured against reference photos (oblique and eye level)
Numbers only on one material (foliage, or ground without sky/cloud); "photos" is the range over 1–5 photos
of the same kind of scene, which is the tolerance (WORKPLAN 0.2).

| Shot | Metric | Render | Photos | Verdict |
|---|---|---|---|---|
| forest_edge_eye | foliage contrast p95/p5 | 4.0 | 9.2–11.0 | far too flat: no shade inside the forest |
| forest_edge_8m | foliage contrast, R/G | 3.6, 0.61 | 10.1–14.4, 0.78–0.84 | flat and too green |
| road_eye / lot_eye / field_eye | ground contrast | 1.8 / 1.5 / 1.2 | 5.9–10.3 / 3.5–5.6 / 2.3–4.0 | evenly lit, no texture or shadows |
| forest_canopy_60m | foliage saturation, B/G | 0.53, 0.53 | 0.34, 0.91 | too saturated, too little blue |
| forest_150m / suburb_150m | foliage saturation | 0.45 / 0.43 | 0.31–0.34 / 0.16–0.31 | too saturated |
| region_1500m | ground R/G, B/G | 0.76, 1.01 | 1.01–1.10, 0.85–0.87 | haze cyan instead of warm |
| shore_30m | ground contrast | 19 | 2.4–3.3 | pond rendered as dark mud |
| commercial_eye, road_30m, region_5000m | all | | | within the photos' spread |

## Seen in the oblique and eye-level shots
- Forest from 60–150 m: uniform bright-green broccoli canopy with rows of bare trunks along edges.
- Forest edge at 8–50 m: flat leaf cards, crowns too pale and too saturated, no undergrowth.
- Field, lot and road at eye level: smeared photo texels with no ground detail; the "road" target here is a taxiway.
- rwy_eye: concrete blown out to near-white (median luma 200).
- shore_30m: the pond reads as grey mud, because the imagery water mask misses it (lidar shows no returns there: water).
- Buildings: flat-shaded walls, stock window grid on a base office block.

## Performance (perf_a.json, perf_b.json)
M1 Air 8 GB, 1280 x 800, 300 frames per shot after streaming settles, page visible (not focused). Both runs
stream the same content: 260,961 trees, 7,309 buildings, ~745 MB GPU textures + buffers in every shot.

| | runs agree? |
|---|---|
| frame interval p50 | 22 of 23 shots identical; region_5000m flips between the 20 and 30 fps vsync steps |
| GPU ms (pass sums) | median shot 2.0% apart, all shots summed 2.6%; 17 of 23 within 5%, worst 11% |
| CPU ms | median 4%, noisy (1–2 ms values) |
| JS heap | not comparable: one sample, depends on when GC ran (40 vs 19 MB) |

Frame rate today (fps): forest_150m and forest_canopy_60m 12, forest_top_400m and rwy_final 15,
region_1500m / road_30m / shore / water / suburb_150m 20, eye-level shots 30, forest_edge_8m 60.
The Phase 3 targets are >= 60 fps at 1500 m and >= 45 fps at 60–300 m over forest: today 20 and 12.
Largest GPU pass everywhere is the main scene pass (40–80 ms at 60–300 m), then composite.
