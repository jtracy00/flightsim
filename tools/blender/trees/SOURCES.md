# Tree sources (WORKPLAN 5.1)

Every texture in the Blender tree build. Downloads go to `cache/tree_src/<id>/` (not committed); the built
atlases in `public/assets/trees/` are derived from them.

| Used for | Source | Licence | Downloaded |
|---|---|---|---|
| White oak leaves (6 scanned leaves, colour, opacity, normal) | ambientCG LeafSet016, https://ambientcg.com/a/LeafSet016 (2K PNG) | CC0 1.0 | 2026-12-17 |
| Loblolly needles (10 three-needle bundles; recoloured dead → live) | ambientCG PineNeedles001, https://ambientcg.com/a/PineNeedles001 (2K PNG) | CC0 1.0 | 2026-12-17 |
| White oak bark (colour, normal; greyed 55 %) | ambientCG Bark012, https://ambientcg.com/a/Bark012 (2K PNG) | CC0 1.0 | 2026-12-17 |
| Loblolly bark (colour, normal) | Poly Haven pine_bark, https://polyhaven.com/a/pine_bark (2K PNG) | CC0 1.0 | 2026-12-17 |
| Tulip poplar leaves (6 scanned leaves; the pointed tip cut square with a shallow notch in prep.py, since no CC0 *Liriodendron* scan exists) | ambientCG LeafSet004, https://ambientcg.com/a/LeafSet004 (2K PNG) | CC0 1.0 | 2026-12-17 |
| Tulip poplar bark (colour, normal; grey with interlacing furrows) | Poly Haven tree_bark_03, https://polyhaven.com/a/tree_bark_03 (2K PNG) | CC0 1.0 | 2026-12-17 |
| Sweetgum leaves (4 scanned five-lobed leaves) | ambientCG LeafSet010, https://ambientcg.com/a/LeafSet010 (2K PNG) | CC0 1.0 | 2026-12-18 |
| Sweetgum bark (colour, normal; deep rounded ridges) | Poly Haven bark_willow_02, https://polyhaven.com/a/bark_willow_02 (2K PNG) | CC0 1.0 | 2026-12-18 |
| Red maple leaves (8 scanned three-lobed leaves; autumn colour recoloured to summer green in prep.py) | ambientCG LeafSet021, https://ambientcg.com/a/LeafSet021 (2K PNG) | CC0 1.0 | 2026-12-18 |
| Red maple bark (colour, normal; smooth grey with shallow plates) | ambientCG Bark007, https://ambientcg.com/a/Bark007 (2K PNG) | CC0 1.0 | 2026-12-18 |
| Virginia pine needles (PineNeedles001 again, sized to 6-9 cm) | ambientCG PineNeedles001 | CC0 1.0 | 2026-12-18 |
| Virginia pine bark (colour, normal; thin scaly plates) | Poly Haven knotted_pine_bark, https://polyhaven.com/a/knotted_pine_bark (2K PNG) | CC0 1.0 | 2026-12-18 |
| Understory saplings and shrubs (4.4): red maple's leaves (LeafSet021) and bark (Bark007) again | ambientCG | CC0 1.0 | 2026-12-18 |
| Spare: conifer sprays (cedar later) | ambientCG LeafSet019 | CC0 1.0 | 2026-12-17 |
| Spare: fir bark | ambientCG Bark014 | CC0 1.0 | 2026-12-17 |

Form and size: USFS Silvics of North America (Agriculture Handbook 654, public domain), species chapters for
Quercus alba, Pinus taeda, Liriodendron tulipifera, Liquidambar styraciflua, Acer rubrum and Pinus virginiana; numbers are in `species/<name>.json`.

Leaf colour: scaled to the measured summer-leaf mean the sim's existing atlases use (`make_trees.LEAF_MEAN`,
sRGB 64/82/50 for broadleaf; tulip poplar 74/96/50, lighter and yellower to match the Commons photos); the USGS spectral-library calibration (5.4) is still to do.
