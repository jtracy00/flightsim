# Goals and working method (read this first)

Set by the user on 2026-12-04/05. These override anything in PLAN.md that conflicts.

## The goal
A **generic, script-based terrain pipeline**: public-domain data in (orthoimagery + elevation + lidar +
vectors), lifelike world out, lightweight enough to run and edit in a browser on an 8 GB M1 Air, fully offline
at runtime. Pax River (KNHK) and Guntersville are **test sites**, not the product. Every improvement must be
data-driven and location-agnostic; no per-site hand tuning.

"Lifelike" means it holds up against real photos/videos at every range:
- altitude (haze, colour, water), low level (canopy, fields, roads), and very close (ground texture,
  trees, buildings, cultural features: roads, markings, lots, fences, poles, cars).
- other conditions: night (lights), dawn/dusk, overcast, seasons.
- other biomes: urban, desert, farmland, mountains, wetlands, beach.

## Transferable and self-contained
The app must be portable: everything it needs ships inside the project (code, baked tiles, textures,
models). No runtime downloads, no system installs, no external services; a static web server and a WebGPU
browser are the only requirements. Build-time tools may use Python etc., but their outputs are committed
data. Any public-domain (or CC0) asset may be downloaded at build time and vendored into the project.

## The working method: fast iteration, not rebuilds
Moving off Unreal was about iteration speed. The loop must be **seconds, not 20-minute rebuilds**:
1. Small **look-dev sites** (about 1 km square each), baked once, chosen to cover many cases
   (base apron + hangars, suburb, forest edge, marsh/shoreline, farmland; later urban core, desert, etc.).
2. **Shader/runtime changes hot-reload** (Vite). Prefer fixing looks in shaders/runtime over re-baking.
3. A fixed **shot list per site** captured in one call to a single contact sheet
   (`sim.sheet()` → `renders/sheet_<tag>.png`), compared against real reference photos.
4. Only re-bake data when a pipeline change truly needs it, and only for the small sites.
5. Large areas (rings, 6 km hero) are for flying, not for look iteration.

## Honest quality bar (raised 2026-12-05)
Don't call something lifelike unless a side-by-side with a real photo at a similar view supports it.
Note what is still wrong in every report.

**Anchor every task in real images first.** Before working on any element (asphalt, concrete, grass, tree
bark/leaves/crowns, forest floor, building walls/roofs, road paint, water, night lighting...), find real
photos of that element at the ranges that matter (eye level, 10–50 m, 100–500 m), measure them (colour,
contrast, texture scale), and keep them next to the render on the contact sheet. The target is "can't tell
it apart from the photo at that range", not "better than before".

## Reference photos
Public sources only (Wikimedia Commons, DVIDS). View, measure (colour/texture stats), don't redistribute.
Found so far: P-8/P-3 over Pax (clear, ~1 km), Global Hawk over Pax (hazy, high), Osprey over Lexington Park
(~400 m: canopy texture), helicopter over Maryland marsh (low level), A400M over Delmarva (winter, high).

## Status (2026-12-05, end of session)
Loop: `?world=knhk` then `await sim.sheet("tag", [shot names])` → `renders/sheet_<tag>.png` (~10 s per shot).
Shots live in `SHOTS` in src/world_main.ts; shader edits hot-reload (wait ~3 s after an edit).

Done (all generic): dark-object haze removal of imagery at bake; chromatic aerial transmittance;
imagery-only material classifier (NDVI/brightness/texture → asphalt/concrete/grass/forest masks, `m/` tiles);
NIR/green water mask; 0.3 m inset level 13; world-shader close-range materials; photo-derived canopy relief;
low-pass photo + procedural detail where photo texels are magnified; tree tints calibrated to dehazed photo
canopy colour (prep_web); hero 3D trees/buildings/roads loaded via offset frames.

Open, in priority order:
1. Eye-level seam between neighbouring patches (one shows photo stripes, the other the low-pass material):
   probably a node without material weights or at a different colour level; check `hasMat` per node.
2. Parking/road paint and car shadows smear at 5–30 m: need lane/stall paint from vectors or detection,
   and car-shadow removal (or 3D cars) instead of the photo.
3. Trees up close read as blobby card clusters; buildings: walls copy roof colour, roofs blow out.
4. Perf: 24–29 fps close to the ground (ground() runs 3× per pixel for the detail normal).
5. Shrubs not colour-calibrated (no photo colour in shrubs.csv); only 1 of 3 runways detected.
6. Small look-dev sites in other biomes (urban, desert, farmland, mountains) + night/dusk/overcast.
7. Parallel tile bake (all cores).

## Trees and buildings pass (2026-12-05 night)
Measured against real photos (Commons, G. Edward Johnson's Montgomery County MD parking-lot series, CC-BY,
viewed only): a front-lit open-grown tree (Parkland MS, Rockville) has crown sRGB mean (78,95,48), R/G 0.82,
B/G 0.51, luminance p5/50/95 31/83/166; a backlit treeline at ~120 m (Aspen Hill) mean (53,64,42), median 54.
Scripts: `sim.sheet()` shots `tree_8m/20m/40m`, `canopy_300m`, `bldg_25m/60m`; colour stats by cropping the
sheet (green-dominant pixels, R/G, B/G, luminance percentiles); overhead calibration = same shot with trees
off vs on, compared over the photo canopy.

Fixed (all generic):
- Trees were 3x too dark (tint calibration double-counted crown shading) -> LEAF_GAIN in trees.wgsl (1.6),
  canopy multiple-scattering fill, softer/greener transmission, faint cuticle sheen. Lone tree now median 79
  vs 83 real; overhead canopy within ~25% of the ortho canopy.
- Leaf atlas was far too yellow (linear B/G 0.24; calibration hue clamp couldn't reach real leaves) ->
  LEAF_MEAN (64,82,50).
- 69k of 110k lidar shrubs/saplings stood inside taller crowns (the tree's own low returns) and turned every
  tree into a hedge to the ground -> dropped in prep_web. Trees now stand with visible trunks; also a perf win.
- Bark got the leaf tint (cream trunks, orange pines) -> bark untinted and muted, in meshes and impostors.
- Impostors had no self-shadowing -> crown-depth term baked into the impostor normal alpha.
- Pines 1.9x too bright -> measured per-kind render efficiency in prep_web.
- Open-grown trees' photo samples mix in lawn -> they share the closed-canopy deciduous colour target.
- Crown shading follows limb clumps (make_trees: half crown-outward, half clump-outward normals, sharper
  clumps); open-grown forms limbed up (crown base 0.2 H).
- Self-contained: tree generator vendored as tools/make_trees.py (7 s, writes public/assets/trees, no LOD0);
  all symlinks into ~/Documents/UE replaced by copies; prep_web copies instead of linking.
- Buildings: warehouses no longer get storefront glazing on every wall (sparse personnel/roll-up doors);
  commercial walls get CMU coursing or precast panel joints, rain streaks, a darker splash zone, downspouts,
  parapet coping; wall albedo capped at 0.5 (weathered paint); physically sized ground bounce + sky fill.
- MSAA silhouettes: the composite drew sky only where sample 0 was empty and the HDR target clears to black,
  so every edge against the sky (leaves, poles, roof lines) was darkened into a black outline. Now the sky
  is mixed in by sample coverage (and the geometry average un-mixed from the black clear).
- Trees: leaf normal map (generated but unused) applied with a screen-space cotangent frame; anti-aliased
  alpha test (no alpha-to-coverage screen-door veil); LOD1 cards 40% denser.
- Perf: street level now ~50 fps (was 24-29), mostly from dropping 69k buried shrubs.

Still wrong (honest):
- Trees up close: spray cards read as flat paper cut-outs with dark outlines; at 8 m from below the crown
  is too uniformly lit (little leaf-to-leaf shadowing). No individual-leaf LOD near the camera.
- Buildings: plain walls still read as flat slabs at 25 m; shaded facades ~3x too dark vs the Parkland brick
  (palette browns are dull, brick test misses them); terrain berms bury some wall bases. Facade choices are
  baked in the UE pipeline's vertex colours (move the palette/style choice into the shader or tools/).
- Pines: undersides read pale/minty from below; needle tufts look like cards at <15 m.
- The composite pass reports ~12 ms GPU time (may include the MSAA resolve); worth a look.
- Ground at eye level (asphalt aggregate, paint, car shadows) untouched this pass.

## Reference anchors collected
- Parking lot asphalt at eye level (Parkland MS lot, Rockville, morning): shade mean (83,82,88) p5/50/95
  67/82/97; sun (111,110,112) 64/113/149: slightly blue-neutral, low contrast at 10-40 m. Curb (129,119,109).
- Asphalt next to concrete at eye level (Commons "Asphalt_and_concrete.jpg"): aggregate stones 5–20 mm, high
  local contrast (luminance p5 34 / p50 103 / p95 212 incl. the concrete). Our procedural asphalt is fine
  noise and does not match: needs real stone-scale structure.
- Proposed: CC0 photo-scanned detail textures (ambientCG via Commons "Category:Asphalt textures by ambientCG",
  ~300 asphalt sets; also concrete, grass, bark, forest floor). CC0 is a public-domain dedication, works
  offline, and gives real close-range structure the imagery can't. Needs the user's OK to download.

## Gen 2, pass 1 (2026-12-05)
- **Runways from FAA NASR** (`tools/airfields.py knhk` -> `regions/knhk/airfield.json`): 65 paved runways
  within 120 km, ends/width/marking class/displaced thresholds straight from the public-domain APT CSV. The
  world shader draws FAA AC 150/5340-1 markings (threshold bars by width, numerals, centreline, aiming point,
  TDZ, side stripes) plus touchdown rubber, for the 16 runways nearest the camera. Replaces the UE-era path
  (imagery-detected runways, only 1 of 3 at KNHK, and only in `?aoiterrain=1` mode, which is off by default).
- **CC0 photo-scanned ground detail** (`tools/ground_textures.py`, ambientCG Asphalt031/Concrete034/Grass004/
  Ground078/Ground037) as a detail ratio over the photo, with anti-tiling and scanned normal maps; this replaced
  the 3-evaluations-per-pixel procedural relief.
- Shots added: `rwy06_eye`, `rwy06_final`, `rwy_tdz_20m`, `rwy_x_300m`.

## Gen 2, pass 2 (2026-12-05): jet, cockpit, asphalt, all checked against PD Navy photos
References: six PD U.S. Navy photos of fleet F/A-18Cs from Wikimedia Commons (viewed only, not vendored),
matched by new orbit views `ref_r6` (high front 3/4), `ref_r1` (overhead from the nose), `ref_r3` (low rear 3/4),
plus `nose_close`, `wing_close`, `tail_close`, `rear_low`, `rear_q` in `JET_VIEWS`.

Jet (src/shaders/aircraft.wgsl, src/aircraft/geometry.ts, markings.ts):
- "Mesh lines": per-cell paint tones (up to +-13%) on a near-regular grid read as a checkerboard. Now 1-3% on
  real fuselage panels only, none on wing/stab grid cells; panel-line darkening 0.32 -> 0.18.
- Countershading cut to 35% (fleet photos are near-uniform light grey); radome matches the body, darker grey
  tip instead of a tan boot.
- Dark non-skid walkways on the upper LEX beside the canopy (overhead photo).
- Aft body rebuilt from the rear photo: the flat deck now runs out over both nozzle cans and collapses to the
  centre fairing inside the shrouds (no more pinched "Y" spine between pods); monotone interpolation for
  those keys only; fairing ends at s 16.62. Fin roots moved to the deck edge (y 0.95, z 0.84, span 2.13);
  stabilator TE 0.14 m forward. TP-3478 fit: side IoU 0.968 -> 0.972, plan 0.882 -> 0.890, front 0.60 -> 0.67;
  aft plan half-width errors <= 0.14 m (were 0.25).
Cockpit (src/cockpit/geometry.ts):
- DDIs were half buried: the glareshield lip hung 2.8 cm aft over them below their top edge, and the upper
  housing face sat aft of the toed-in DDIs' outer edges. Lip raised/trimmed, housing face moved 3.5 cm forward.
- Sky gap (white line) between windscreen arch and canopy bow closed; mirrors 0.9 -> 0.42 reflectance.
Terrain: asphalt now neutral-blue and darker, with seal-coat patches, ravelling, oil drips. Eye-level lot:
median 124 (near) / 116 (mid) vs real 113; p5/p95 109/132 and 96/132 vs real 64/149 (still too flat).

Still wrong (honest):
- Asphalt spread still ~half the real lot's; seam where the 0.3 m imagery inset ends (street_3m).
- Runway overrun (rwy06_eye) is a flat pale cream; NASR has no blast-pad lengths, so no chevrons yet.
- Jet: nozzles read too large/dark at the exit vs photos; no stencils, fasteners only near; canopy frame
  details, intake shape vs the FS 441 section, and gear details not rechecked this pass.
- Cockpit: thick black bow from the eye (shape not re-measured), HUD combiner frame heavier than real,
  console panels are flat art, no pilot torso/arms.
- Not started: runway/taxiway lights, taxiway lines, cars/poles/fences, other biomes, night.

Earlier pass-1 notes: Still wrong (measured): asphalt at 3 m eye height has luminance p5/50/95 127/136/142 vs the real lot's
64/113/149: too bright, too warm, ~5x too little spread. The scan's aggregate is below pixel size at 5-40 m;
the real spread there comes from 0.1-2 m patching, stains and oil, which still needs adding. Runway overrun
(rwy06_eye foreground) reads as pale cream. Eye-level seam between patches (open item 1) is still there.
Exterior and cockpit gen-2 work not started in this pass.

## Forest everywhere (2026-12-13)
Outside the 6 km lidar hero the world was flat photo: fine at 1500 m, flat at 300 m, a smeared floor at 60 m.
- `tools/veg_tiles.py <world>` (30 s): 128 px (5 m) vegetation tiles per level-10 material tile, RGB = dehazed
  canopy colour, A = forest density; plus `v/veg.json` (dense-forest reference colour). 2,339 tiles, 22 MB.
- `src/scatter.ts` + `src/scatter_worker.ts`: a worker grows trees per 640 m tile around the camera
  (deterministic hashes, nothing stored per tree): full density within 2 km, a quarter with wider crowns to
  4.2 km, then thinned out by distance into the photo. Species from canopy darkness + stand noise (pine), forest
  edge (saplings/shrubs/cedar rim), open ground (open-grown, cedar). ~130-450k trees resident. `?scatter=0` off.
- `src/trees.ts`: one tree library (trees.json) shared by every AOI and the scatter (AOI indices remapped by
  name), streamed pools with capped mesh lists (overflow -> impostor), one impostor draw for all variants,
  per-set fade, shadow-cascade limit and impostor gain.
- New species in make_trees.py: tree_hardwood_d (clumpy white oak), tree_hardwood_e (tall tulip poplar),
  tree_cedar_a (eastern red cedar). Review sheet: `blender -b -P tools/blender/tree_review.py` -> renders/trees_{side,top}.png.
Measured: overhead closed canopy at 400 m, median luminance 58 vs the photo's 61 (was 41); R/G 0.66 vs photo 0.91
(real foliage ~0.82, NAIP reads grey). Cost: ~+6-7 ms/frame at 60-400 m AGL (shadow cascade 0 ~4 ms, impostor
fill ~2.5 ms, cull ~1 ms).
Still wrong (honest): crowns from above read as round discs ("polka dots") and are see-through in the LOD1
cards (review sheet); forest edges at eye level are still mostly bare trunks; trees can stand on house roofs
where the mask calls yard trees forest; no canopy height outside the hero (heights are noise, not lidar).

## Buildings everywhere, from lidar (2026-12-13)
Ported the UE pipeline's lidar building detector (terrapipe/buildings.py). Public domain only: FEMA USA
Structures stays rejected (CC BY 4.0; it was downloaded, compared and deleted: 75% overlap with the lidar
footprints in the hero, but heights on only 5% of buildings).
- `tools/lidar_tiles.py knhk --jobs 4`: streams 3DEP EPT points (2014 Sandy NCR, ~3 pts/m2) per level-9 tile
  (1280 m) into cache/knhk/lidar/<i>_<j>_{ndsm,chm}.tif at 1 m. 988 land tiles, ~75 s each (4 at a time,
  ~5-6 h), ~7 MB per tile, resumable.
- `tools/buildings_tiles.py knhk`: detection per tile with an 80 m margin of its neighbours (nDSM >= 2.5 m,
  NDVI < 0.35 from the cached 2.5 m NAIP, roughness < 0.8 m, rectangle fit), eave/ridge from the nDSM, gable
  vs flat, dehazed NAIP roof colour; small ragged blobs (rectness < 0.8, < 250 m2) dropped as crowns.
  Writes compact records to regions/knhk/b/<i>_<j>.json (+ the manifest layer); since 2026-12-15 the hero rect is included and the runtime hides it under a loaded AOI.
- `src/buildings.ts` + `src/buildings_worker.ts`: tiles within 7 km are turned into facade-shader meshes in
  a worker (UE _Builder port: bay/floor UVs, gables with overhangs, parapets, rooftop units). `?bldg=0` off.
- The forest scatter skips building footprints (1.5 m clearance).
Test tile 250_253: 235 buildings, 4.3k triangles; subdivision, apartments, farm and commercial read right.
Still wrong (honest): 2014 lidar misses everything built since; footprints are from 2.5 m NDVI (blurrier than
UE's 0.6 m NAIP), so roofs under overhanging trees can be clipped; no road filter (UE used TIGER) beyond a
small-and-low vehicle rule; the photo's own roofs still show under and beside the 3D ones.
World run (2026-12-14): lidar stream 105 min for 987 tiles; 770 have nDSM, 218 have no 3DEP EPT coverage
(no buildings there). Detection: 30,606 buildings in 770 tiles, 5.4 MB of records, ~8.5 min.
Overlays on NAIP (250_255 Lexington Park, 252_254 apartments, 240_258 subdivision) found two rule fixes:
big non-rectangular buildings were boxed at rectness 0.65 (a school's box swallowed its parking lot), now
>= 0.9 above 600 m2; ragged tree rows under 500 m2 with rectness < 0.7 are dropped as crowns.
In the sim near Lexington Park at 150 m: 10,979 buildings resident, 345k triangles, 103 tile draws; hiding
them made no measurable fps difference (absolute fps not trusted: the window was not in front).
Still wrong: subdivisions built after 2014 (e.g. 240_258, about half its houses) are missing; houses
deep under canopy are often missed; the photo's roofs show beside the 3D ones.
