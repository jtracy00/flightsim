"""Phase 4.2: canopy check against the lidar.

Rasterises the trees the sim places (regions/<slug>/t/, plus the understory in u/) to a synthetic canopy height
model at the lidar's 0.5 m and compares it with the real CHM (cache/<slug>/lidar/<i>_<j>_chm.tif), tile by tile.

Each tree is drawn the way src/scatter_worker.ts sizes it: the mesh is scaled so its top is the record's height
(sz = h / model height) and its crown width follows the record's radius, clamped to 0.5-2.2 x sz. The crown is the
upper half of an ellipsoid with the Blender library's mean proportions (crown centre, horizontal and vertical radii
as fractions of the model height, from public/assets/trees/trees_blender.json); which species a record gets is a
hash in the sim, so the mean shape stands in for it.

Roofs are left out of both (building footprints, tools/tree_exclude.py): the lidar CHM of older surveys keeps them.

  cover        share of 0.5 m cells at or above 2 m                    target: within 5 points of the lidar
  height RMSE  95th-percentile height of 5 m cells that are forest     target: < 2.5 m
               (at least half covered in the lidar)
  gap r        Pearson r of the 5 m cells' gap share (cells < 2 m)     target: >= 0.7

  python tools/canopy_check.py <slug> [--only 252_262,...] [--every N] [--json]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR / "tools"))
import chm as chmlib  # noqa: E402
import tree_exclude as exclude  # noqa: E402

ROOT = 655360.0
S9 = ROOT / 512
RES = 0.5
N = int(S9 / RES)          # 2560 cells a side
B = int(30 / RES)          # border so crowns from neighbouring tiles are drawn whole
CELL = int(5 / RES)        # 5 m cells
GAP_H = 2.0
REC = np.dtype([("x", "<u2"), ("y", "<u2"), ("h", "u1"), ("r", "u1"), ("rn", "u1"), ("re", "u1"), ("rs", "u1"),
                ("rw", "u1")])


def shapes() -> dict:
    """Mean crown proportions of the Blender library, per kind (forest-grown models; the open forms only stand
    on edges)."""
    m = json.loads((ROOT_DIR / "public/assets/trees/trees_blender.json").read_text())
    out = {}
    for kind in ("deciduous", "evergreen"):
        v = [x for k, x in m.items() if x["kind"] == kind and "_forest_" in k]
        H = np.array([x["height_m"] for x in v])
        out[kind] = {
            "height": float(H.mean()),
            "cr": float(np.mean([x["crown_radius_m"] for x in v])),
            "cz": float(np.mean([x["crown_centre_cm"][2] / 100 / x["height_m"] for x in v])),
            "rv": float(np.mean([x["crown_radii_cm"][2] / 100 / x["height_m"] for x in v])),
            "rh": float(np.mean([x["crown_radii_cm"][0] / 100 / x["height_m"] for x in v])),
        }
    # one shape for the canopy: weight the kinds by how often the sim picks them (pine about one in four)
    d, e = out["deciduous"], out["evergreen"]
    res = {k: 0.75 * d[k] + 0.25 * e[k] for k in d}
    # crowns wider than 0.32 x their height get the open-grown models (src/scatter_worker.ts)
    ov = [x for k, x in m.items() if "_open_" in k]
    H = np.array([x["height_m"] for x in ov])
    res["open"] = {"height": float(H.mean()), "cr": float(np.mean([x["crown_radius_m"] for x in ov])),
                   "cz": float(np.mean([x["crown_centre_cm"][2] / 100 / x["height_m"] for x in ov])),
                   "rv": float(np.mean([x["crown_radii_cm"][2] / 100 / x["height_m"] for x in ov])),
                   "rh": float(np.mean([x["crown_radii_cm"][0] / 100 / x["height_m"] for x in ov]))}
    # lidar trees under 7 m get the sapling models (src/scatter_worker.ts: form "sapling")
    t = json.loads((ROOT_DIR / "public/assets/trees/trees.json").read_text())
    tv = t["variants"] if isinstance(t, dict) and "variants" in t else t
    sv = [x for x in (tv.values() if isinstance(tv, dict) else tv) if x.get("form") == "sapling"]
    H = np.array([x["height_m"] for x in sv])
    res["sapling"] = {"height": float(H.mean()), "cr": float(np.mean([x["crown_radius_m"] for x in sv])),
                      "cz": float(np.mean([x["crown_centre_cm"][2] / 100 / x["height_m"] for x in sv])),
                      "rv": float(np.mean([x["crown_radii_cm"][2] / 100 / x["height_m"] for x in sv])),
                      "rh": float(np.mean([x["crown_radii_cm"][0] / 100 / x["height_m"] for x in sv]))}
    return res


def load(path: Path) -> np.ndarray:
    if not path.exists():
        return np.zeros(0, REC)
    b = path.read_bytes()
    n = int(np.frombuffer(b[:4], "<u4")[0])
    return np.frombuffer(b[4:], REC, count=n)


RMODE = {"mode": "ext", "scale": 1.15}


def radius(t: np.ndarray) -> np.ndarray:
    """The crown radius the sim draws for a record (must match lidarTrees in src/scatter_worker.ts)."""
    if RMODE["mode"] == "ext":
        R = (t["rn"].astype(np.float32) + t["re"] + t["rs"] + t["rw"]) / 40.0
    elif RMODE["mode"] == "max":
        R = np.maximum(t["r"] / 10.0, (t["rn"].astype(np.float32) + t["re"] + t["rs"] + t["rw"]) / 40.0)
    else:
        R = t["r"] / 10.0
    return R * RMODE["scale"]


def draw(canvas: np.ndarray, x: np.ndarray, y: np.ndarray, top: np.ndarray, rh: np.ndarray, cz: np.ndarray,
         rv: np.ndarray) -> None:
    """Max-composite ellipsoid tops into canvas (row 0 north). x, y in metres from the canvas's SW corner."""
    H = canvas.shape[0]
    for k in range(len(x)):
        r = rh[k]
        c0, c1 = int((x[k] - r) / RES), int((x[k] + r) / RES) + 1
        r0, r1 = int(H - (y[k] + r) / RES), int(H - (y[k] - r) / RES) + 1
        c0, r0 = max(c0, 0), max(r0, 0)
        c1, r1 = min(c1, H), min(r1, H)
        if c0 >= c1 or r0 >= r1:
            continue
        cx = (np.arange(c0, c1) + 0.5) * RES - x[k]
        cy = (H - np.arange(r0, r1) - 0.5) * RES - y[k]
        q = 1 - (cx[None, :] ** 2 + cy[:, None] ** 2) / (r * r)
        z = np.where(q > 0, cz[k] + rv[k] * np.sqrt(np.clip(q, 0, 1)), 0).astype(np.float32)
        np.maximum(canvas[r0:r1, c0:c1], z, out=canvas[r0:r1, c0:c1])


_MAPS: dict | None = None


def maps() -> dict:
    """Model height maps (tools/canopy_maps.py), grouped as the sim picks them."""
    global _MAPS
    if _MAPS is None:
        d = {}
        for f in sorted((ROOT_DIR / "cache/canopy_maps").glob("*.npz")):
            z = np.load(f)
            d[f.stem] = {k: (z[k] if k == "h" else z[k].item()) for k in z.files}
            # effective radius: the disc with the area the model covers at the lidar's ~0.5 m footprint
            hm = d[f.stem]["h"]
            n3 = hm.shape[0] // 3 * 3
            pooled = hm[:n3, :n3].reshape(n3 // 3, 3, n3 // 3, 3).max(axis=(1, 3))
            d[f.stem]["r_eff"] = math.sqrt((pooled > 0).sum() * (3 * d[f.stem]["res"]) ** 2 / math.pi)  # = crown_cover_radius_m
        g = {
            "deciduous": [k for k, v in d.items() if v["kind"] == "deciduous" and "_forest_" in k],
            "evergreen": [k for k, v in d.items() if v["kind"] == "evergreen" and "_forest_" in k],
            "open_deciduous": [k for k, v in d.items() if v["kind"] == "deciduous_open"],
            "open_evergreen": [k for k, v in d.items() if v["kind"] == "evergreen" and "_open_" in k],
            "sapling": [k for k, v in d.items() if v["form"] == "sapling"],
            "shrub": [k for k, v in d.items() if v["form"] == "shrub"],
        }
        _MAPS = {"v": d, "g": g}
    return _MAPS


SUB = (np.arange(3) - 1) / 3.0 * RES       # 3 x 3 samples per 0.5 m cell: a lidar pulse is ~0.5 m wide


def stamp(canvas: np.ndarray, x: float, y: float, M: dict, sz: float, sxy: float, rot: float) -> None:
    hm, r, res = M["h"], M["r"], M["res"]
    ext = r * sxy
    H = canvas.shape[0]
    c0, c1 = max(int((x - ext) / RES), 0), min(int((x + ext) / RES) + 1, H)
    r0, r1 = max(int(H - (y + ext) / RES), 0), min(int(H - (y - ext) / RES) + 1, H)
    if c0 >= c1 or r0 >= r1:
        return
    ce = (np.arange(c0, c1) + 0.5) * RES - x
    cn = (H - np.arange(r0, r1) - 0.5) * RES - y
    E = ce[None, :, None, None] + SUB[None, None, None, :]
    Nn = cn[:, None, None, None] + SUB[None, None, :, None]
    E, Nn = np.broadcast_arrays(E, Nn)
    cs, sn = math.cos(rot), math.sin(rot)
    me, mn = (cs * E + sn * Nn) / sxy, (-sn * E + cs * Nn) / sxy
    col = ((me + r) / res).astype(int)
    row = ((r - mn) / res).astype(int)
    n = hm.shape[0]
    ok = (col >= 0) & (col < n) & (row >= 0) & (row < n)
    z = np.where(ok, hm[row.clip(0, n - 1), col.clip(0, n - 1)], 0).max(axis=(2, 3)) * sz
    np.maximum(canvas[r0:r1, c0:c1], z.astype(np.float32), out=canvas[r0:r1, c0:c1])


def pick(names: list, h: float, u: float, V: dict) -> str:
    fit = [k for k in names if 0.75 < h / V[k]["height_m"] < 1.35]
    if not fit:
        dq = {k: abs(math.log(h / V[k]["height_m"])) for k in names}
        best = min(dq.values())
        fit = [k for k in names if dq[k] < best + 0.1]
    return fit[int(u * len(fit)) % len(fit)]


def synthetic_mesh(slug: str, i: int, j: int) -> np.ndarray:
    """The CHM of the placed meshes: each record gets a model as the sim picks it (saplings under 7 m, open-grown
    models for crowns wider than 0.32 x their height, pine about one tree in four, a variant near its height), scaled
    and rotated as the sim scales it."""
    MP = maps()
    V, G = MP["v"], MP["g"]
    W = N + 2 * B
    can = np.zeros((W, W), np.float32)
    reg = ROOT_DIR / "regions" / slug
    for dj in (-1, 0, 1):
        for di in (-1, 0, 1):
            ox, oy = di * S9 + B * RES, dj * S9 + B * RES
            rng = np.random.default_rng((i + di) * 7919 + (j + dj))
            t = load(reg / "t" / f"{i + di}_{j + dj}.bin")
            if len(t):
                h = t["h"] / 4.0
                R = radius(t)
                x, y = ox + t["x"] / 50, oy + t["y"] / 50
                u = rng.random((len(t), 3))
                if RMODE.get("rawtop") and di == 0 and dj == 0:
                    # experiment: the raw lidar maximum within 1 m of the trunk instead of the smoothed top
                    from scipy import ndimage
                    real = np.nan_to_num(np.clip(chmlib.read(ROOT_DIR / "cache" / slug / "lidar" / f"{i}_{j}_chm.tif"), 0, 80))
                    mx = ndimage.maximum_filter(real, size=5)
                    cc_ = np.clip((t["x"] / 50 / RES).astype(int), 0, N - 1)
                    rr_ = np.clip((N - t["y"] / 50 / RES).astype(int), 0, N - 1)
                    h = np.maximum(h, mx[rr_, cc_])
                for k in np.flatnonzero((x > -20) & (x < W * RES + 20) & (y > -20) & (y < W * RES + 20)):
                    if h[k] < 7:
                        names = G["sapling"]
                    else:
                        kind = "evergreen" if u[k, 0] < 0.25 else "deciduous"
                        names = G["open_" + kind] if R[k] > 0.32 * h[k] else G[kind]
                    nm = pick(names, h[k], u[k, 1], V)
                    M = V[nm]
                    sz = h[k] / M["height_m"]
                    cr = M["r_eff"] if RMODE.get("eff") else M["crown_radius_m"]
                    sxy = min(max(R[k] / cr, 0.5 * sz), RMODE.get("wide", 2.2) * sz)
                    stamp(can, x[k], y[k], M, sz, sxy, u[k, 2] * 2 * math.pi)
            us = load(reg / "u" / f"{i + di}_{j + dj}.bin")
            if len(us) and di == 0 and dj == 0:
                h = us["h"] / 4.0
                rr = us["r"] / 10.0
                u = rng.random((len(us), 2))
                for k in range(len(us)):
                    names = G["sapling"] if h[k] > 2.6 else G["shrub"]
                    M = V[names[int(u[k, 0] * len(names)) % len(names)]]
                    sz = max(0.3, h[k]) / M["height_m"]
                    cr = M["r_eff"] if RMODE.get("eff") else M["crown_radius_m"]
                    sxy = min(max(rr[k] / cr, 0.6 * sz), 1.8 * sz)
                    stamp(can, ox + us["x"][k] / 50, oy + us["y"][k] / 50, M, sz, sxy, u[k, 1] * 2 * math.pi)
    return can[B:B + N, B:B + N]


def synthetic(slug: str, i: int, j: int, S: dict) -> np.ndarray:
    if RMODE.get("mesh"):
        return synthetic_mesh(slug, i, j)
    W = N + 2 * B
    can = np.zeros((W, W), np.float32)
    reg = ROOT_DIR / "regions" / slug
    for dj in (-1, 0, 1):
        for di in (-1, 0, 1):
            ox, oy = di * S9 + B * RES, dj * S9 + B * RES   # this tile's SW corner in canvas metres
            t = load(reg / "t" / f"{i + di}_{j + dj}.bin")
            if len(t):
                h = t["h"] / 4.0
                R = radius(t)
                sap = h < 7
                wide = ~sap & (R > 0.32 * h)
                pick = lambda k: np.where(sap, S["sapling"][k], np.where(wide, S["open"][k], S[k]))
                Hm, Cr = pick("height"), pick("cr")
                sz = h / Hm
                sxy = np.clip(R / Cr, 0.5 * sz, RMODE.get("wide", 2.2) * sz)
                rh = sxy * pick("rh") * Hm
                cz, rv = sz * pick("cz") * Hm, sz * pick("rv") * Hm
                x, y = ox + t["x"] / 50, oy + t["y"] / 50
                if RMODE.get("centre"):
                    x = x + (t["re"].astype(np.float32) - t["rw"]) / 20
                    y = y + (t["rn"].astype(np.float32) - t["rs"]) / 20
                m = (x > -15) & (x < W * RES + 15) & (y > -15) & (y < W * RES + 15)
                draw(can, x[m], y[m], h[m], rh[m], cz[m], rv[m])
            u = load(reg / "u" / f"{i + di}_{j + dj}.bin")
            if len(u) and di == 0 and dj == 0:
                h = u["h"] / 4.0
                rh = u["r"] / 10.0
                draw(can, ox + u["x"] / 50, oy + u["y"] / 50, h, rh, 0.45 * h, 0.55 * h)
    return can[B:B + N, B:B + N]


def blocks(a: np.ndarray) -> np.ndarray:
    k = N // CELL
    return a.reshape(k, CELL, k, CELL).transpose(0, 2, 1, 3).reshape(k, k, CELL * CELL)


def check_tile(args) -> dict | None:
    slug, key, S, rm = args
    RMODE.update(rm)
    i, j = map(int, key.split("_"))
    p = ROOT_DIR / "cache" / slug / "lidar" / f"{key}_chm.tif"
    if not p.exists():
        return None
    real = chmlib.read(p).astype(np.float32)
    real = np.nan_to_num(np.clip(real, 0, 80))
    syn = synthetic(slug, i, j, S)
    ex = exclude.masks(slug, i, j, 0, N, RES)
    ok = ~(ex["building"] | ex["water"])
    if ok.sum() < 0.1 * ok.size:
        return None
    cr, cs = float((real[ok] >= GAP_H).mean()), float((syn[ok] >= GAP_H).mean())
    rb, sb, ob = blocks(real), blocks(syn), blocks(ok)
    okc = ob.mean(axis=2) > 0.8
    gr = (rb < GAP_H).mean(axis=2)
    gs = (sb < GAP_H).mean(axis=2)
    forest = okc & (gr <= 0.5)
    hr = np.percentile(rb, 95, axis=2)
    hs = np.percentile(sb, 95, axis=2)
    rmse = float(np.sqrt(np.mean((hr[forest] - hs[forest]) ** 2))) if forest.any() else float("nan")
    bias = float(np.mean(hs[forest] - hr[forest])) if forest.any() else float("nan")
    # the same at 10 m cells (5 m cells reward crown-shape detail: the lidar against itself shifted 1.5 m scores
    # 2.3-2.7 m there, 2026-12-18)
    k10 = N // (2 * CELL)
    def b10(z):
        return z.reshape(k10, 2 * CELL, k10, 2 * CELL).transpose(0, 2, 1, 3).reshape(k10, k10, 4 * CELL * CELL)
    r10, s10, o10 = b10(real), b10(syn), b10(ok)
    f10 = (o10.mean(axis=2) > 0.8) & ((r10 < GAP_H).mean(axis=2) <= 0.5)
    e10 = np.percentile(s10, 95, axis=2)[f10] - np.percentile(r10, 95, axis=2)[f10]
    rmse10 = float(np.sqrt(np.mean(e10 ** 2))) if f10.any() else float("nan")
    a, b = gr[okc], gs[okc]
    r = float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 and b.std() > 0 else float("nan")
    return {"key": key, "cover_lidar": round(100 * cr, 1), "cover_sim": round(100 * cs, 1),
            "rmse_m": round(rmse, 2), "rmse10_m": round(rmse10, 2), "bias_m": round(bias, 2), "gap_r": round(r, 3),
            "forest_cells": int(forest.sum()), "cells": int(okc.sum())}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("slug")
    ap.add_argument("--only")
    ap.add_argument("--every", type=int, default=1)
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--rmode", default="ext")
    ap.add_argument("--rscale", type=float, default=1.15)
    ap.add_argument("--centre", action="store_true", help="crowns on their segment centre, not the top")
    ap.add_argument("--ellipsoid", action="store_true", help="ellipsoid crowns instead of the meshes' height maps")
    ap.add_argument("--widest", action="store_true", help="size meshes by their widest leaf (before 2026-12-18)")
    ap.add_argument("--rawtop", action="store_true")
    a = ap.parse_args()
    S = shapes()
    lid = ROOT_DIR / "cache" / a.slug / "lidar"
    keys = a.only.split(",") if a.only else sorted(f.name[:-8] for f in lid.glob("*_chm.tif"))[::a.every]
    with ProcessPoolExecutor(a.jobs) as ex:
        res = [r for r in ex.map(check_tile, [(a.slug, k, S, {"mode": a.rmode, "scale": a.rscale, "centre": a.centre, "mesh": not a.ellipsoid, "eff": not a.widest, "rawtop": a.rawtop}) for k in keys]) if r]
    w = np.array([r["cells"] for r in res], float)
    fw = np.array([r["forest_cells"] for r in res], float)
    agg = {
        "tiles": len(res),
        "cover_lidar": round(float(np.average([r["cover_lidar"] for r in res], weights=w)), 1),
        "cover_sim": round(float(np.average([r["cover_sim"] for r in res], weights=w)), 1),
        "rmse_m": round(math.sqrt(float(np.average([r["rmse_m"] ** 2 for r in res if r["forest_cells"]],
                                                   weights=fw[fw > 0]))), 2),
        "rmse10_m": round(math.sqrt(float(np.average([r["rmse10_m"] ** 2 for r in res if r["forest_cells"]],
                                                     weights=fw[fw > 0]))), 2),
        "bias_m": round(float(np.average([r["bias_m"] for r in res if r["forest_cells"]], weights=fw[fw > 0])), 2),
        "gap_r_median": round(float(np.nanmedian([r["gap_r"] for r in res])), 3),
        "gap_r_p10": round(float(np.nanpercentile([r["gap_r"] for r in res], 10)), 3),
        "shape": {k: round(v, 3) for k, v in S.items() if k not in ("sapling", "open")},
    }
    if a.json:
        print(json.dumps({"tiles": res, "all": agg}, indent=1))
        return
    for r in res:
        print(f"{r['key']:>9}  cover {r['cover_lidar']:5.1f} / {r['cover_sim']:5.1f} %   rmse {r['rmse_m']:5.2f} m"
              f" (10 m: {r['rmse10_m']:5.2f})  bias {r['bias_m']:+5.2f}  gap r {r['gap_r']:.3f}")
    print(json.dumps(agg))


if __name__ == "__main__":
    main()
