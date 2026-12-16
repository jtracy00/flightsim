# KNHK with the UE hero AOI off (WORKPLAN 1.2), 2026-12-15

The same 23 shots as `../2026-12-14_knhk/` (AOI on), captured with `?region=knhk&aois=`: inside the
6.1 km hero square the region's own content replaces the UE build (forest from the vegetation scatter,
buildings from lidar records, no UE road mesh). Same machine, sun, size and frozen time.

| File | What |
|---|---|
| sheet.jpg | the 23 shots, half size |
| aoi_on_vs_off.jpg | 12 hero shots, AOI on (left, baseline p0_f) vs off (right) |
| refs_metrics.json, nadir_metrics.json | `metrics.py refs` / `nadir` for the AOI-off sheet |
| cameras.json | the cameras captured |

## Result: the AOI can't go yet
Error = how far each material number (R/G, B/G, saturation, contrast) falls outside the reference photos'
range, summed (0 = inside on everything). Shots inside the hero square:

| Shot | AOI on | AOI off | |
|---|---|---|---|
| forest_150m | 0.33 | 0.35 | worse |
| forest_canopy_60m | 1.52 | 1.87 | worse |
| forest_edge_eye | 0.43 | 0.50 | worse |
| forest_edge_8m | 0.52 | 0.79 | worse |
| road_eye | 0.23 | 0.33 | worse |
| water_300m | 0.14 | 0.17 | worse |
| rwy_eye | 1.46 | 1.57 | worse |
| road_30m, field_eye, lot_eye | | | same |
| shore_30m | 7.00 | 6.26 | better |
| rwy_final | 4.67 | 2.86 | better |
| region_1500m | 0.58 | 0.40 | better |

Top-down at 400 m vs NAIP: AOI off has fewer gaps (0.15 vs 0.18; NAIP 0.07) and smaller features
(8.7 m vs 13.6 m; NAIP 2.2 m) but is far too dark (luma p5/p50 9.5/51 vs 19.6/78; NAIP 29.9/53.5):
evenly spaced dark round crowns on a black floor ("polka dots").
By eye: the scatter's eye-level trees are taller with visible trunks (closer to the photos' 25–30 m
trunks), but its canopy from the air is speckled where the AOI's lidar-placed trees read as one canopy.

So the region builder has to beat these numbers (Phase 4, trees placed from lidar) before the AOI is
deleted. Until then `?region=knhk` loads the AOI by default and `&aois=` turns it off.
