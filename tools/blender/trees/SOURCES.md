# Tree sources (WORKPLAN 5.1)

Every texture in the Blender tree build. Downloads go to `cache/tree_src/<id>/` (not committed); the built
atlases in `public/assets/trees/` are derived from them.

| Used for | Source | Licence | Downloaded |
|---|---|---|---|
| White oak leaves (6 scanned leaves, colour, opacity, normal) | ambientCG LeafSet016, https://ambientcg.com/a/LeafSet016 (2K PNG) | CC0 1.0 | 2026-12-17 |
| Loblolly needles (10 three-needle bundles; recoloured dead → live) | ambientCG PineNeedles001, https://ambientcg.com/a/PineNeedles001 (2K PNG) | CC0 1.0 | 2026-12-17 |
| White oak bark (colour, normal; greyed 55 %) | ambientCG Bark012, https://ambientcg.com/a/Bark012 (2K PNG) | CC0 1.0 | 2026-12-17 |
| Loblolly bark (colour, normal) | Poly Haven pine_bark, https://polyhaven.com/a/pine_bark (2K PNG) | CC0 1.0 | 2026-12-17 |
| Spare: conifer sprays (cedar later) | ambientCG LeafSet019 | CC0 1.0 | 2026-12-17 |
| Spare: fir bark | ambientCG Bark014 | CC0 1.0 | 2026-12-17 |

Form and size: USFS Silvics of North America (Agriculture Handbook 654, public domain), species chapters for
Quercus alba and Pinus taeda; numbers are in `species/<name>.json`.

Leaf colour: scaled to the measured summer-leaf mean the sim's existing atlases use (`make_trees.LEAF_MEAN`,
sRGB 64/82/50 for broadleaf); the USGS spectral-library calibration (5.4) is still to do.
