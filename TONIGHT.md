# To kick off tonight (unattended)

Long jobs that don't need Jay's eye. Kept current during the day; started at bedtime.

1. **Phase 4 checks (4.2–4.5)**: canopy check (placed trees vs the lidar CHM: cover, height RMSE, gaps),
   pine vs broadleaf from the photo + lidar shape, understory shrubs, exclusions (roads, runways, water).
   Rerun the `trees` stage on pax and Boulder after any detector change (~13 + 25 min), then reseal.
2. **Blender trees, remaining species**: once white oak and loblolly pine are approved, build the rest of
   the R1 palette (Virginia pine, southern red oak, tulip poplar, red maple, sweetgum, beech, red cedar,
   black gum) with the same generator (`tools/blender/trees/`: prep.py, sprays.py, atlas.py, tree.py);
   review sheets ready for the morning. Also: 4-6 individuals x 3 ages per species (today: 2 per form).
   Leaf/bark sources needed per species (ambientCG/Poly Haven CC0; add to SOURCES.md).
3. **Blender tree fixes known today**: open-grown oak needs a forked (decurrent) trunk with heavy low limbs
   and a crown wider than tall; LOD1 is 11-27k tris (plan says 8-15k) -> fewer, larger sprays or merged
   cards; reference photos (Wikimedia Commons, local only) beside the review sheets and the 5.3 measures
   (crown width/height and base ratios within 10 %, gap fraction).
4. **LOD switch checks (5.5)**: render each LOD at its switch distance from 8 directions; IoU and ΔE.
5. **Full pax + Boulder sheets** with the new trees (`sim.sheet`), plus a frame-time run on pax.
