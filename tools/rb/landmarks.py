"""Landmarks modelled by hand (WORKPLAN 19.10): the ones that stand in a region go into regions/<r>/landmarks.json, which
src/landmarks.ts draws, and what the lidar made of them (towers, trees) is taken out of the tiles.

    reference/landmarks/<name>/place.json   model, latitude and longitude, height of the model's origin (m NAVD88), heading,
                                            and the outline of its ground in the model's own metres (+x right, +y ahead)
    tools/.venv/bin/python tools/region.py build <slug> --stages landmarks --force landmarks"""
from __future__ import annotations
import json, math
from pathlib import Path
import numpy as np
from .build import Region

ROOT_DIR = Path(__file__).resolve().parents[2]
ROOT, S9 = 655360.0, 1280.0                      # the world's root square and a detail tile, m
CAP = 45.0                                       # a building whose middle is this near the origin is the landmark itself


def places(m: dict) -> list:
    """the landmarks inside a region, placed in its metres"""
    from pyproj import Transformer
    out = []
    for p in sorted((ROOT_DIR / "reference/landmarks").glob("*/place.json")):
        q = json.loads(p.read_text())
        t = Transformer.from_crs(4326, m["epsg"], always_xy=True)
        e, n = t.transform(q["lon"], q["lat"])
        x, y = e - m["centre_utm"][0], n - m["centre_utm"][1]
        if max(abs(x), abs(y)) >= m["region"]["half_m"]:
            continue
        # heading is from true north; the region's grid is turned a little against it
        e2, n2 = t.transform(q["lon"], q["lat"] + 1e-3)
        out.append({"model": q["model"], "x": round(x, 2), "y": round(y, 2), "z": q["z"], "heading": round(q["heading"] + math.degrees(math.atan2(e2 - e, n2 - n)), 2), "ground": q["ground"]})
    return out


def on_ground(q: dict, x: np.ndarray, y: np.ndarray, pad: float = 0.0) -> np.ndarray:
    import shapely
    h = math.radians(q["heading"]); dx, dy = x - q["x"], y - q["y"]
    return shapely.contains_xy(shapely.Polygon(q["ground"]).buffer(pad), dx * math.cos(h) - dy * math.sin(h), dx * math.sin(h) + dy * math.cos(h))


def st_landmarks(r: Region) -> dict:
    import region as reg
    from tree_detect import REC
    m = reg.load(r.slug); d = reg.region_dir(r.slug); L = places(m)
    if not L:
        return {"landmarks": 0}
    gone = {"b": 0, "t": 0, "u": 0, "obstacles": 0}
    p = d / "obstacles.json"                     # (the FAA's list has a monument as a pole of its height)
    if p.exists():
        J = json.loads(p.read_text())
        for k in ("obstacles", "buildings"):
            keep = [o for o in J.get(k, []) if all(math.hypot(o["x"] - q["x"], o["y"] - q["y"]) > CAP for q in L)]
            gone["obstacles"] += len(J.get(k, [])) - len(keep); J[k] = keep
        if gone["obstacles"]:
            p.write_text(json.dumps(J, separators=(",", ":")))
    for q in L:
        for i in range(int((q["x"] - 80 + ROOT / 2) // S9), int((q["x"] + 80 + ROOT / 2) // S9) + 1):
            for j in range(int((q["y"] - 80 + ROOT / 2) // S9), int((q["y"] + 80 + ROOT / 2) // S9) + 1):
                p = d / "b" / f"{i}_{j}.json"
                if p.exists():
                    J = json.loads(p.read_text())
                    c = [np.array(b["o"], float).reshape(-1, 2).mean(0) if isinstance(b, dict) else np.array([1e9, 1e9]) for b in J["b"]]
                    keep = [b for b, v in zip(J["b"], c) if math.hypot(v[0] - q["x"], v[1] - q["y"]) > CAP]
                    if len(keep) < len(J["b"]):
                        gone["b"] += len(J["b"]) - len(keep); J["b"] = keep; p.write_text(json.dumps(J, separators=(",", ":")))
                for f in "tu":
                    p = d / f / f"{i}_{j}.bin"
                    if not p.exists():
                        continue
                    rec = np.frombuffer(p.read_bytes()[4:], REC)
                    off = on_ground(q, -ROOT / 2 + i * S9 + rec["x"] / 50.0, -ROOT / 2 + j * S9 + rec["y"] / 50.0, 1.5)
                    if off.any():
                        gone[f] += int(off.sum()); new = rec[~off]; p.write_bytes(np.uint32(len(new)).tobytes() + new.tobytes())
    (d / "landmarks.json").write_text(json.dumps({"marks": [{k: v for k, v in q.items() if k != "ground"} for q in L]}, separators=(",", ":")))
    m["files_extra"] = sorted(set(m.get("files_extra", [])) | {"landmarks.json"})
    reg.save(r.slug, m)
    return {"landmarks": len(L), **{f"{k}_removed": v for k, v in gone.items()}}
