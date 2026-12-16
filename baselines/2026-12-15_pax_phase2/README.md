# Baseline 2026-12-15: pax, the first region built by the region builder (WORKPLAN Phase 2)

Region R1 `pax` (NAS Patuxent River, 5.6 mi radius, 20.48 km square) built with `tools/region.py build pax`.
The region folder is not in git (2.30 GB); these files record what it was and how it scored.

- `validate.json`: `tools/region.py validate pax` (heights vs 70 NGS marks RMS 0.20 m; tile check max 0.0157 m;
  seams on the same ground: cutlines dE2000 0.07, region edge 2.2; GSD level 13; size 2.30 GB).
- `timings.json`: seconds per build stage.
- `sheet_pax.jpg`: the 23-shot region sheet (`reference/regions/shots/pax/region.json`), downscaled.
- `ba_<shot>.jpg`: before/after, the same camera on `knhk` (Phase 1 world plus the UE-era hero AOI, as shipped)
  and on `pax` (Phase 2 build, no AOI). Cameras for knhk: `reference/regions/shots/knhk/pax_views.json`.
- `cameras.json`: cameras and conditions of the pax sheet.
