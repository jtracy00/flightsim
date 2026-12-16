# R1 references: NAS Patuxent River (KNHK), shot set `region`

WORKPLAN.md 0.3. Shot cameras: `public/world/knhk/shots/region.json` (tools/shots.py; targets checked on the
imagery in `renders/targets_region.jpg`). Photos are viewed and measured only, never committed or shipped
(GOALS.md rule); local copies, if any, go in `reference/regions/photos/` (git-ignored).

## Automatic references (no download needed)
Top-down shots compare against the baked, dehazed NAIP over exactly the same footprint:
`tools/metrics.py nadir knhk renders/<tag>` writes `<shot>_ortho.png` and `nadir_metrics.json`.
Alignment checked by 50/50 overlay on 2026-12-14 (roads, roofs and the river line up; phase correlation
finds scale 1.00, shift 0).

| Shot | Reference |
|---|---|
| forest_top_400m | NAIP level 13 (0.31 m) |
| forest_top_1500m | NAIP level 13 (0.31 m) |
| suburb_top_400m | NAIP level 12 (0.625 m): outside the 0.3 m inset |

## Photo references (downloaded 2026-12-14)
26 photos from Wikimedia Commons in `reference/regions/photos/` (git-ignored, never committed or shipped);
title, page URL, author, licence and date per file in `reference/regions/photos_ledger.json` (tracked,
no image data). Shot -> photos mapping, crops and materials: `R1_photo_map.json` (tracked). Measure with
`tools/metrics.py refs renders/<tag> reference/regions/R1_photo_map.json`.

| Shot type | Shots | Photos (file stem) | Notes |
|---|---|---|---|
| Overview | region_1500m, region_5000m | pax_p8_p3_overview (PD, Pax itself, ~1 km); annapolis_oblique_june (CC0); airliner_sep_maryland + _b (~10 km, Sept) | |
| Forest 60–150 m | forest_150m, forest_canopy_60m | osprey_over_lexpark (PD, Lexington Park, summer); annapolis_oblique_june | canopy_60m has one photo |
| Forest edge | forest_edge_eye, forest_edge_8m | smd_road_forest_aug + _b (Charles Co., Aug), pine_stand_edge_aug, md2_4_treelines_may (Calvert), md712_sunny_may (Lexington Park), calvert_forest_interior (July) | _b is the same road 17 s later: the pair test |
| Field | field_eye | point_lookout_field (St. Mary's, May), monocacy_field (PD), md712_sunny_may | field_60m: none yet |
| Road | road_eye, road_30m | md235_stmarys_may, great_mills_rd, md235_nas_gate2 (Lexington Park), md712_sunny_may; md4_overpass_oct, rt29_216_suburb_sep | |
| Lot | lot_eye | parkland_lot (CC BY), great_mills_rd | |
| House / commercial | house_eye, house_150m, commercial_eye, commercial_150m | calvert_house; md235_commercial, great_mills_rd; arundel_mills_sep, rt29_216_suburb_sep | house_eye has one photo |
| Shore / water | shore_30m, water_300m | hail_cove_marsh (PD), swan_island_bay (PD), point_lookout_field | |
| Runway | rwy_eye, rwy_final | suburban_threshold, w18_final | asphalt GA fields; KNHK is concrete: colour verdicts weak |
| Suburb | suburb_150m | rt29_216_suburb_sep (Sept), annapolis_oblique_june | |

Still wanted: a leaf-on low oblique over farmland (field_60m), a concrete military runway at eye level and on
final (DVIDS/Navy, often mirrored on Commons), a second house photo.

## Findings: baseline vs photos (2026-12-14, `baselines/2026-12-14_knhk/refs_metrics.json`)
Material-only numbers; "off" means outside the photos' own spread.
- **Eye-level contrast is far too low everywhere** (p95/p5 luma within the material): forest edge 4.0 vs
  photos 9.2–11.0, under the canopy 3.6 vs 10–14, road 1.8 vs 5.9–10.3, lot 1.5 vs 3.5–5.6, field 1.2 vs
  2.3–4.0, house 1.5 vs 12. Real scenes have deep shade under and between trees, cast shadows and dark
  trunks; the render is evenly lit. By eye: trees are short round crowns without visible trunks where the
  photos show 25–30 m trunks rising to a closed canopy.
- **Canopy from the air is too saturated and not blue enough**: forest_150m, canopy_60m, suburb_150m,
  commercial_150m, shore_30m all have foliage saturation high and B/G low (e.g. canopy_60m sat 0.53 vs 0.34,
  B/G 0.53 vs 0.91). Agrees with the top-down NAIP result (B/G 0.58 vs 0.80). Part is foliage colour, part
  missing aerial haze at 150 m+.
- **region_1500m is cyan where the photos are warm** (ground R/G 0.76 vs 1.01–1.10, B/G 1.01 vs 0.85–0.87):
  the distance haze colour is too blue-green.
- **Shore**: water/ground contrast 19 vs 2.4–3.3: the pond renders as dark mud (water mask miss, known).
- **Within the photo spread**: commercial_eye, region_5000m, road_30m, and the colour (not contrast) of
  road, lot and field at eye level.

## Anchors already measured (from GOALS.md, photos not on disk)
- Open-grown tree, front-lit: crown sRGB mean (78,95,48), R/G 0.82, B/G 0.51, luma p5/50/95 31/83/166.
- Treeline at ~120 m, back-lit: mean (53,64,42), median 54.
- Parking lot asphalt at eye level: shade (83,82,88) p5/50/95 67/82/97; sun (111,110,112) 64/113/149.
