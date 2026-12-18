# To kick off tonight (unattended)

Long jobs that don't need Jay's eye. Kept current during the day; started at bedtime.

1. **Phase 4 checks (4.2–4.5)**: canopy check (placed trees vs the lidar CHM: cover, height RMSE, gaps),
   pine vs broadleaf from the photo + lidar shape, understory shrubs, exclusions (roads, runways, water).
   Rerun the `trees` stage on pax and Boulder after any detector change (~13 + 25 min), then reseal.
2. **Blender trees, remaining species**: once white oak and loblolly pine are approved, build the rest of
   the R1 palette (tulip poplar done 2026-12-17; Virginia pine, southern red oak, red maple, sweetgum, beech, red cedar,
   black gum) with the same generator (`tools/blender/trees/`: prep.py, sprays.py, atlas.py, tree.py);
   review sheets ready for the morning. Also: 4-6 individuals x 3 ages per species (today: 2 per form).
   Leaf/bark sources needed per species (ambientCG/Poly Haven CC0; add to SOURCES.md).
3. **Blender tree fixes still open**: open-grown oak LOD1 is ~21k tris (budget 8-15k; forest oaks 11k and
   pines 8-15k are in); open-grown loblolly needs long near-horizontal limbs with dense end-tufts (large-crown
   photo) rather than upturned brushes; no forest-grown oak individual photo yet (find one); the 5.3 measures
   against the photos in reference/trees/photos (crown width/height and base ratios within 10 %, gap fraction).
   Done today: forked open oaks, denser foliage, crossed pine tufts, darker bark, twig tubes dropped at LOD1.
4. **LOD switch checks (5.5)**: render each LOD at its switch distance from 8 directions; IoU and ΔE.
5. **Full pax + Boulder sheets** with the new trees (`sim.sheet`), plus a frame-time run on pax.

Added 2026-12-17 evening:
- **4.4 understory**: shrubs where the CHM is 0.5-4 m (detector MIN_H is 3 m today); rerun pax, pax_dev, Boulder.
- **4.4 measure**: a depth-aware edge cover test (foliage within 15 m of the edge line, 0-5 m band, from 50 m)
  for the 4 pax edges in reference/regions/shots/pax/edges.json; tools/edge_cover.py's pixel test can't tell
  shaded interior from foliage.
- **Blender shrubs and saplings** (spicebush/holly/dogwood understory) to replace the old library's edge shrubs.

