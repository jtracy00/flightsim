"""Review-sheet shots for one feature type (WORKPLAN Phase 6): each named target gets four views at 8, 30, 150 and
400 m from it, front-lit for the sheet sun (the camera stands between the sun and the target), plus a nadir view
at 400 m for comparison with the ortho.

    tools/.venv/bin/python -I tools/feature_shots.py pax_dev p6_water pond:570,617 lake:1070,690,30
        -> reference/regions/shots/pax_dev/p6_water.json   (name:x,y[,azimuth the camera looks toward, deg])

Then in the sim (?region=<world>&shots=<set>): `await sim.sheet("<tag>")`, and tools/feature_sheet.py lays the
captures out next to the ortho and the reference photos.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SUN = {"az": 205.0, "el": 34.0}
# (label, horizontal distance m, camera height m, look-point height m, fov)
VIEWS = [("8m", 8.0, 1.7, 0.3, 70), ("30m", 28.0, 10.0, 0.0, 60), ("150m", 110.0, 100.0, 0.0, 55), ("400m", 260.0, 300.0, 0.0, 50)]


def shots_for(name: str, x: float, y: float, az: float | None) -> dict:
    look = (SUN["az"] + 180.0) % 360.0 if az is None else az     # front-lit: look away from the sun
    dx, dy = math.sin(math.radians(look)), math.cos(math.radians(look))
    out = {}
    for lab, d, h, lz, fov in VIEWS:
        out[f"{name}_{lab}"] = {"kind": name, "at": [round(x - dx * d, 2), round(y - dy * d, 2), h], "look": [x, y, lz], "fov": fov}
    out[f"{name}_top"] = {"kind": name, "at": [x, y - 0.5, 400], "look": [x, y, 0], "fov": 30}
    return out


def main() -> None:
    world, setname, *targets = sys.argv[1:]
    shots = {}
    for t in targets:
        name, xy = t.split(":")
        v = [float(q) for q in xy.split(",")]
        shots.update(shots_for(name, v[0], v[1], v[2] if len(v) > 2 else None))
    doc = {"version": 1, "sun": SUN, "exposure": {"ground": 10.0, "air": 6.0, "split_m": 20.0}, "size": [1280, 800], "time": 0,
           "world": world, "set": setname, "centre": [0, 0], "radius_m": 3000,
           "source": "tools/feature_shots.py " + " ".join(targets)}
    out = ROOT / "reference" / "regions" / "shots" / world / f"{setname}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    doc["shots"] = shots
    out.write_text(json.dumps(doc, indent=1))
    print(out, len(shots), "shots")


if __name__ == "__main__":
    main()
