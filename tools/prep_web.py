"""Turn a terrapipe build (~/Documents/UE/data/build/<aoi>) into browser-ready files.

    tools/.venv/bin/python tools/prep_web.py guntersville_island

Writes public/data/<aoi>/:
  meta.json      bounds, height decoding, water level, graded pavement tones, runway constants,
                 sun, camera presets, tree variants
  ortho.jpg      NAIP drape (8192 px, from ortho_preview.png)
  trees.bin      Float32 x 12 per instance (trees + shrubs), see TREE_FIELDS
  height.r16, masks.png, buildings.glb, roads.glb   symlinks to the build
and public/data/_assets -> the shared procedural tree meshes.

World frame used by the app: ENU metres, x east, y north, z up (absolute elevation), origin at the
AOI's NW corner. terrapipe/UE use y south, so y_enu = -y_aoi.
"""
from __future__ import annotations

import csv
import shutil
import json
import math
import os
import random
import re
import sys
from pathlib import Path

import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None
UE = Path.home() / "Documents" / "UE"
ROOT = Path(__file__).resolve().parent.parent

# Same grade and tints as unreal/Scripts/build_level.py, so the two renderers start from equal inputs.
GROUND_GAMMA, GROUND_GAIN = 1.25, 1.05
SPECIES_TINT = {"deciduous": (0.5, 0.52, 1.1), "deciduous_open": (0.5, 0.52, 1.1),
                "evergreen": (0.4, 0.46, 0.95), "shrub": (0.5, 0.55, 0.95)}
FORM_TINT = {"tall": (1.12, 1.15, 0.85), "broad": (0.85, 0.9, 1.0), "round": (1.0, 1.0, 1.0)}
SUN_ROT = (0, -38, 135)

# capture.py presets: (camera xyz, target xyz, fov) in AOI metres (x east, y south, z absolute)
PRESETS = {
    "guntersville_island": {
        "high_wide": ((-700, 4900, 1050), (2304, 2304, 190), 60),
        "approach": ((4300, 4500, 420), (2304, 2304, 210), 60),
        "birdseye": ((2304, 2304, 3000), (2304, 2305, 0), 75),
        "neck_west": ((200, 2600, 320), (1100, 2400, 190), 65),
        "east_tip": ((4450, 2000, 250), (3500, 2250, 190), 65),
        "heli": ((1900, 2700, 330), (2450, 2150, 235), 65),
        "low": ((2600, 3300, 230), (2450, 2650, 215), 70),
        "south_shore": ((2300, 4000, 196), (2300, 2900, 200), 70),
        "grass_mid": ((335, 1820, 198), (335, 1890, 186), 70),
        "highway": ((656, 1461, 193.5), (684, 1376, 187.3), 70),
        "street": ((2218, 2736, 243), (2144, 2788, 237), 70),
        "runway_numbers": ((2164, 1486, 225), (2144, 1516, 187.4), 55),
        "runway_threshold": ((2258, 1462, 212), (1978, 1594, 187), 60),
        "runway_pilot": ((2132, 1522, 189.6), (1661, 1743, 186.5), 70),
    },
    "lexpark_2km": {
        "approach": ((2600, 1500, 250), (1200, 1000, 40), 60),
        "birdseye": ((1300, 700, 400), (1300, 701, 0), 40),
        "high_wide": ((-300, 2300, 900), (1100, 900, 30), 65),
    },
}
TREE_FIELDS = ["x", "y", "z", "yaw", "sxy", "sz", "variant", "rnd", "r", "g", "b", "pad"]


def tone(c):
    return [round(((ch ** 2.2) ** GROUND_GAMMA) * GROUND_GAIN, 5) for ch in c]


def runways(build: Path, b: dict) -> list:
    path = build / "vectors" / "runways.geojson"
    if not path.exists():
        return []
    def paved(f):
        pr = f["properties"]
        surf = str(pr.get("COMP_CODE") or pr.get("SURFACE") or "").upper()
        return "WATER" not in surf and float(pr.get("WIDTH") or 0) < 200
    feats = sorted((f for f in json.loads(path.read_text())["features"] if paved(f)),
                   key=lambda f: -float(f["properties"].get("LENGTH") or 0))[:2]
    out = []
    for f in feats:
        g = f["geometry"]
        ring = g["coordinates"][0] if g["type"] == "Polygon" else g["coordinates"][0][0]
        pts = [(x - b["minx"], y - b["maxy"]) for x, y in ring[:-1]]          # ENU, origin NW corner
        cx, cy = sum(q[0] for q in pts) / len(pts), sum(q[1] for q in pts) / len(pts)
        edges = [(pts[j], pts[(j + 1) % len(pts)]) for j in range(len(pts))]
        a0, a1 = max(edges, key=lambda e: math.dist(*e))
        L = math.dist(a0, a1)
        ax, ay = (a1[0] - a0[0]) / L, (a1[1] - a0[1]) / L
        W = min(math.dist(*e) for e in edges)
        hdg = (math.degrees(math.atan2(ax, ay)) + 360) % 360                 # heading of +axis
        nums = [int(n) for n in re.findall(r"\d+", str(f["properties"].get("DESIGNATOR", "")))[:2]] or [0, 0]
        n_lo, n_hi = (nums + nums)[:2]
        n_a, n_b = (n_lo, n_hi) if abs(((n_lo * 10 - hdg + 180) % 360) - 180) < 90 else (n_hi, n_lo)
        out.append({"centre": [cx, cy], "axis": [ax, ay], "half_length": L / 2, "half_width": W / 2,
                    "num_a": n_a, "num_b": n_b})
    return out


def link(src: Path, dst: Path):
    """Copy (not symlink): the app must be self-contained and transferable."""
    if dst.is_symlink() or dst.exists():
        dst.unlink()
    shutil.copy2(src, dst)


def main(aoi: str):
    build = UE / "data" / "build" / aoi
    out = ROOT / "public" / "data" / aoi
    out.mkdir(parents=True, exist_ok=True)
    m = json.loads((build / "manifest.json").read_text())
    b = m["bounds"]
    dem = m["layers"]["dem"]
    gl = m["layers"].get("ground", {})

    # --- height: UE landscape encoding, h_m = (loc_z_cm + (v - 32768) / 128 * scale_z) / 100
    link(build / "heightmap.r16", out / "height.r16")
    for name, dst in (("ground_masks.png", "masks.png"), ("buildings.glb", "buildings.glb"), ("roads.glb", "roads.glb")):
        if (build / name).exists():
            link(build / name, out / dst)
    jpg = out / "ortho.jpg"
    if not jpg.exists():
        Image.open(build / "ortho_preview.png").convert("RGB").save(jpg, quality=93, subsampling=0)
        print("ortho.jpg written")

    # --- sun (UE light rotation -> unit vector toward the sun, ENU)
    _, pitch, yaw = (math.radians(v) for v in SUN_ROT)
    fwd = (math.cos(pitch) * math.cos(yaw), math.cos(pitch) * math.sin(yaw), math.sin(pitch))
    sun = (-fwd[0], fwd[1], -fwd[2])   # UE y south -> ENU y north flips the y sign

    # --- trees + shrubs, same variant choice and scaling as build_level.trees()
    assets = json.loads((ROOT / "public" / "data" / "_assets" / "trees.json").read_text())
    names = sorted(assets)
    species: dict[str, list] = {}
    for i, n in enumerate(names):
        species.setdefault(assets[n]["kind"], []).append((i, n, assets[n]))
    rows = list(csv.DictReader(open(build / "trees.csv")))
    for r in rows:
        if r["kind"] == "deciduous" and r.get("open") == "1" and "deciduous_open" in species:
            r["kind"] = "deciduous_open"
    if (build / "shrubs.csv").exists():
        # Shrubs/saplings under a taller tree's crown are that tree's own lower lidar returns (or understory
        # hidden by it): placing them turns every open-grown tree into a hedge down to the ground. Drop them.
        from scipy.spatial import cKDTree
        txy = np.array([[float(r["ue_x_cm"]), float(r["ue_y_cm"])] for r in rows]) / 100
        th = np.array([float(r["height_m"]) for r in rows])
        tr = np.array([float(r["crown_radius_m"]) for r in rows])
        kd = cKDTree(txy) if len(rows) else None
        rmax = float(tr.max()) if len(rows) else 0.0
        kept = dropped = 0
        for r in csv.DictReader(open(build / "shrubs.csv")):
            sh = float(r["height_m"])
            r.update(kind="shrub", crown_radius_m=str(sh * (0.4 if r.get("form") == "sapling" else 0.55)))
            p = np.array([float(r["ue_x_cm"]), float(r["ue_y_cm"])]) / 100
            near = kd.query_ball_point(p, rmax + 1.0) if kd is not None else []
            if any(th[j] > sh + 1.5 and np.hypot(*(txy[j] - p)) < tr[j] + 0.3 * float(r["crown_radius_m"]) for j in near):
                dropped += 1
                continue
            rows.append(r)
            kept += 1
        print(f"  shrubs: {kept} kept, {dropped} dropped (under a taller crown)")
    lum = lambda r: 0.3 * float(r["leaf_r"]) + 0.59 * float(r["leaf_g"]) + 0.11 * float(r["leaf_b"])
    means = {}
    for k in species:
        ls = [lum(r) for r in rows if r["kind"] == k and r.get("leaf_r")]
        if ls:
            means[k] = sum(ls) / len(ls)
    # Colour calibration (generic): each tree's mean leaf albedo is set to the photo's own canopy colour at the
    # tree (haze removed, linear), so from above the 3D canopy matches the imagery it stands on.
    # tint = target / mean atlas albedo (opaque texels), with a factor for crown self-occlusion (crownAO mean).
    sys.path.insert(0, str(Path(__file__).parent))
    from webtiles import WORLDS, world, haze_field, haze_at, srgb_to_lin
    hz, wcen = None, None
    for wname in WORLDS:
        try:
            wd = world(wname)
            hz, wcen = haze_field(wd), wd["centre"]
        except Exception as e:
            print(f"  haze field {wname}: {e}")
            continue
        if abs(wcen[0] - (b["minx"] + b["maxx"]) / 2) < 40000 and abs(wcen[1] - (b["miny"] + b["maxy"]) / 2) < 40000:
            break
        hz = None
    atlas_mean = {}
    for n in names:
        an = assets[n]["atlas"]
        if an not in atlas_mean:
            im = np.asarray(Image.open(ROOT / "public" / "data" / "_assets" / (Path(an).name + ".png")).convert("RGBA")).astype(np.float32)
            op = im[..., 3] > 127
            atlas_mean[an] = srgb_to_lin(im[..., :3][op]).mean(axis=0)
    AO_MEAN = 0.72
    # Asset render efficiency, measured in-engine (eye-level crown luminance vs the hardwood crowns at the same
    # tint): needle tufts sit on the outside of an open crown and catch ~3x more light than leaf sprays (re-measured after the 2026-12-05 mesh rebuild).
    RENDER_EFF = {"evergreen": 0.32}
    rng = random.Random(7)
    inst = []
    cals = []
    for r in rows:
        variants = species.get(r["kind"])
        if not variants:
            continue
        want = r.get("form", "")
        match = [v for v in variants if v[2].get("form") == want]
        vi, _, meta = rng.choice(match) if match else rng.choice(variants)
        h = float(r["height_m"])
        s = h / meta["height_m"] * rng.uniform(0.95, 1.05)
        sxy = max(0.6 * s, min(1.8 * s, float(r["crown_radius_m"]) / meta["crown_radius_m"] * rng.uniform(0.95, 1.2)))
        g = SPECIES_TINT[r["kind"]]
        f = FORM_TINT.get(meta.get("form", ""), (1.0, 1.0, 1.0))
        rel = 1.0
        if r.get("leaf_r") and r["kind"] in means:
            rel = max(0.7, min(1.4, (lum(r) / means[r["kind"]]) ** 1.3))
        tint = [g[0] * f[0] * rel, g[1] * f[1] * rel, g[2] * f[2] * rel]
        cal = None
        if r.get("leaf_r") and hz is not None:
            px = np.array([[float(r["leaf_r"]), float(r["leaf_g"]), float(r["leaf_b"])]]) * 255
            ex, ny = float(r["easting"]) - wcen[0], float(r["northing"]) - wcen[1]
            D = haze_at(hz, np.array([ex]), np.array([ny]))
            L = srgb_to_lin(px)[0]
            t = np.maximum(0.004 + (L - D[0]) * (1 - 0.004) / (1 - D[0]), 0.004)
            # foliage is green-dominant: photo samples can catch grass, roofs or haze around the crown
            t[0] = min(t[0], t[1] * 1.0)
            t[2] = min(t[2], t[1] * 0.42)   # real foliage is ~0.26-0.35 B/G in linear light (eye-level refs)
            cal = (r["kind"], t)
        inst.append([float(r["ue_x_cm"]) / 100, -float(r["ue_y_cm"]) / 100, float(r["ue_z_cm"]) / 100 - 0.3,
                     rng.uniform(0, 2 * math.pi), sxy, s, vi, rng.random(), *tint, 0.0])
        cals.append(cal)
    arr = np.asarray(inst, np.float32)
    # calibrated tints: halfway to the species median target (keeps natural variation, drops outliers)
    med = {}
    for c in cals:
        if c:
            med.setdefault(c[0], []).append(c[1])
    med = {k: np.median(np.array(v), axis=0) for k, v in med.items()}
    # open-grown crowns are small in the photo, so their samples mix in the lawn around them (brighter, less
    # saturated); same species as closed-canopy deciduous, so they share that median and per-tree weight is lower
    if "deciduous" in med and "deciduous_open" in med:
        med["deciduous_open"] = med["deciduous"]
    for k, c in enumerate(cals):
        if c:
            wt = 0.25 if c[0] == "deciduous_open" else 0.5
            t = wt * c[1] + (1 - wt) * med[c[0]]
            am = atlas_mean[assets[names[int(arr[k, 6])]]["atlas"]]
            lw = np.array([0.2126, 0.7152, 0.0722])
            lt, la = float(t @ lw), float(am @ lw)
            hue = np.clip((t / lt) / (am / la), 0.75, 1.33)     # a gentle hue shift, never a channel blow-up
            arr[k, 8:11] = np.clip(lt / la * hue / AO_MEAN * RENDER_EFF.get(c[0], 1.0), 0.05, 3.0)
    print("  tree colour targets (linear) by kind:", {k: np.round(v, 3).tolist() for k, v in med.items()})
    arr.tofile(out / "trees.bin")
    counts = np.bincount(arr[:, 6].astype(int), minlength=len(names)).tolist()
    print(f"trees.bin: {len(arr)} instances")

    variants = []
    for i, n in enumerate(names):
        a = assets[n]
        variants.append({"name": n, "kind": a["kind"], "form": a.get("form"), "height_m": a["height_m"],
                         "crown_radius_m": a["crown_radius_m"], "crown_centre_m": [c / 100 for c in a["crown_centre_cm"]],
                         "crown_radii_m": [c / 100 for c in a["crown_radii_cm"]], "lods": a["lods"],
                         "atlas": a["atlas"], "count": counts[i]})

    presets = {}
    for k, (c, t, fov) in PRESETS.get(aoi, {}).items():
        presets[k] = {"pos": [c[0], -c[1], c[2]], "target": [t[0], -t[1], t[2]], "fov": fov}

    meta = {
        "aoi": aoi, "crs": m["crs"], "bounds": b,
        "size_m": [b["maxx"] - b["minx"], b["maxy"] - b["miny"]],
        "height": {"samples": dem["samples"], "resolution_m": dem["resolution_m"],
                   "offset_m": dem["location_z_cm"] / 100, "scale_m": dem["scale_z"] / 128 / 100,
                   "min_m": dem["min_m"], "max_m": dem["max_m"]},
        "water_level_m": gl.get("water_level_m"),
        "tones": {"road": tone(gl.get("road_srgb") or [0.42, 0.43, 0.41]),
                  "lot": tone(gl.get("lot_srgb") or [0.42, 0.43, 0.41]),
                  "concrete": tone(gl.get("concrete_srgb") or [0.52, 0.53, 0.5]),
                  "grass": tone(gl.get("grass_srgb") or [0.45, 0.55, 0.3]),
                  "water": tone(gl.get("water_srgb") or [0.2, 0.24, 0.22])},
        "ground_grade": {"gamma": GROUND_GAMMA, "saturation": 1.35, "gain": GROUND_GAIN},
        "runways": runways(build, b),
        "sun": [round(v, 5) for v in sun],
        "presets": presets,
        "trees": {"count": len(arr), "stride_floats": len(TREE_FIELDS), "fields": TREE_FIELDS, "variants": variants},
        "has": {k: (out / k).exists() for k in ("masks.png", "buildings.glb", "roads.glb")},
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    print(f"meta.json: {len(variants)} tree variants, {len(meta['runways'])} runways, sun {meta['sun']}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "guntersville_island")
