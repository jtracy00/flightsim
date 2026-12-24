# Statue of Liberty, pedestal, Fort Wood
Rebuild (work dir anywhere outside the repo):

    tools/.venv/bin/python tools/blender/liberty/sculpt.py <work dir>
    blender -b --factory-startup -P tools/blender/liberty/build.py -- <work dir>

Writes `public/assets/landmarks/liberty.{bin,json}`. `refs.py` is only needed to cut the elevations again. Sources: `reference/landmarks/liberty/ledger.json`; notes: WORKPLAN 19.10.

Fit to the lidar (USGS 3DEP NY_NewYorkCity, m NAVD88): star outline by overlap (3.5 % of points on the wrong side), heading 146.8 true.
Model height + 47.58: lower terrace 16.03 measured, 16.06 model; upper 19.15 / 19.11; flame 92.03 / 92.74 (a thin tip). Plaza 12.0, wall top 12.72.
