"""Foliage cover of a forest edge's 0-5 m height band seen from 50 m (WORKPLAN 4.4 "Done when").

Reads the edge_<k>_50m shots that tools/edge_shots.py placed (eye 1.7 m, 50 m out on the open side, looking at
5 m above the edge point, vertical fov from the shot) from a sim.sheet folder, finds the image rows of the band
between the ground and 5 m at the edge's distance (flat ground assumed), and counts foliage pixels: green
(G above R and B), not sky, not pale trunk. Gaps showing the shaded interior count as foliage only if green.

    tools/.venv/bin/python -I tools/edge_cover.py pax renders/edge_after [renders/edge_before]
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT_DIR = Path(__file__).resolve().parents[1]


def band_cover(img: Path, fov_deg: float, eye: float = 1.7, look_z: float = 5.0, dist: float = 50.0,
               top: float = 5.0) -> tuple[float, float]:
    """(foliage, trunk) fractions of the band. Foliage: saturated yellow-green to green (sunlit or shaded leaves,
    the shaded interior between stems included); trunk: pale, unsaturated (bare boles, the "rows of poles")."""
    a = np.asarray(Image.open(img).convert("RGB")).astype(np.float32)
    H = a.shape[0]
    pitch = math.atan((look_z - eye) / dist)
    f = (H / 2) / math.tan(math.radians(fov_deg) / 2)
    row = lambda z: H / 2 - math.tan(math.atan((z - eye) / dist) - pitch) * f
    r0, r1 = int(round(row(top))), int(round(row(0.0)))
    band = a[max(r0, 0):min(r1, H)]
    R, G, B = band[..., 0], band[..., 1], band[..., 2]
    mx, mn = band.max(-1), band.min(-1)
    sat = (mx - mn) / np.maximum(mx, 1)
    foliage = (sat > 0.15) & (G >= R * 0.92) & (G > B * 1.12)
    trunk = (sat < 0.22) & (mx > 110) & ~foliage
    return float(foliage.mean()), float(trunk.mean())


def main() -> None:
    slug, dirs = sys.argv[1], sys.argv[2:]
    sh = json.loads((ROOT_DIR / "reference" / "regions" / "shots" / slug / "edges.json").read_text())["shots"]
    names = sorted(k for k in sh if k.endswith("_50m"))
    print("edge".ljust(14) + "".join((Path(d).name + " foliage/trunk").rjust(28) for d in dirs))
    for n in names:
        cells = []
        for d in dirs:
            fo, tr = band_cover(Path(d) / f"{n}.png", sh[n]["fov"])
            cells.append(f"{100 * fo:20.0f}% / {100 * tr:2.0f}%")
        print(n.ljust(14) + "".join(cells))

if __name__ == "__main__":
    main()
