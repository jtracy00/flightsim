# Baseline 2026-12-16: boulder (R2), built by the region builder, lidar incomplete

`tools/region.py build boulder`, sealed with 15 of 256 lidar tiles (dense DRCOG 2020 lidar streams ~3 h on
this line; resume with the same command) and so without buildings. Region folder 5.58 GB (not in git).

- `validate.json`: heights vs 64 NGS marks RMS 0.40 m (after the height-range fix); seams: cutlines dE 0.11,
  region edge dE 6.3 (fails: the USGS surroundings imagery is 2019 0.6 m here, the region is 2023 0.3 m); size
  5.58 GB (fails the 2.5 GB target).
- `sheet_boulder.jpg` and four full shots; `cameras.json`.
Known look problems: the forested foothills read pale/tan (tone curves pulled toward the 2019 surroundings; forest
mask without lidar), imagery drawn one level coarse at altitude (Phase 3.1).
