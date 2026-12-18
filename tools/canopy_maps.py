"""Top-down height maps of the tree models, for the 4.2 canopy check (tools/canopy_check.py).

For each variant the sim can place for a lidar tree (public/assets/trees/trees_blender.json, and the sapling and
shrub models in trees.json), the LOD1 mesh is sampled densely over every triangle; samples whose atlas alpha is
under the sim's cutoff (leaf cards are mostly transparent) are dropped, and each 0.15 m cell keeps the highest
remaining point. Model units are metres, Y up, the trunk base at the origin.

Each model's effective crown radius (the disc with the area the model covers at the lidar's ~0.5 m footprint) goes
into the manifests as crown_cover_radius_m: the sim sizes a lidar tree's mesh so that disc matches the crown (4.2).
Run it after tools/blender/trees/tree.py, which rewrites trees_blender.json.

  python tools/canopy_maps.py            -> cache/canopy_maps/<variant>.npz  (h: float32 [row north, col east])
"""
from __future__ import annotations

import json
import sys
import struct
from pathlib import Path

import numpy as np
from PIL import Image

ROOT_DIR = Path(__file__).resolve().parents[1]
TREES = ROOT_DIR / "public/assets/trees"
OUT = ROOT_DIR / "cache/canopy_maps"
RES = 0.15
ALPHA_CUT = 0.5
STEP = 0.05          # sample spacing on a triangle, m


def glb(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    b = path.read_bytes()
    jl = struct.unpack("<I", b[12:16])[0]
    j = json.loads(b[20:20 + jl])
    bin0 = 20 + jl + 8
    def acc(k: int) -> np.ndarray:
        a = j["accessors"][k]
        v = j["bufferViews"][a["bufferView"]]
        dt = {5126: np.float32, 5125: np.uint32, 5123: np.uint16}[a["componentType"]]
        n = {"SCALAR": 1, "VEC2": 2, "VEC3": 3}[a["type"]]
        off = bin0 + v.get("byteOffset", 0) + a.get("byteOffset", 0)
        return np.frombuffer(b, dt, a["count"] * n, off).reshape(a["count"], n) if n > 1 else \
            np.frombuffer(b, dt, a["count"], off)
    p = j["meshes"][0]["primitives"][0]
    return acc(p["attributes"]["POSITION"]), acc(p["attributes"]["TEXCOORD_0"]), acc(p["indices"]).reshape(-1, 3)


def height_map(pos: np.ndarray, uv: np.ndarray, tri: np.ndarray, alpha: np.ndarray) -> tuple[np.ndarray, float, float]:
    # samples on each triangle: barycentric grid with about STEP spacing along its longest edge
    P = pos[tri]                                     # (T, 3, 3)
    U = uv[tri]
    edge = np.max(np.linalg.norm(P - np.roll(P, 1, axis=1), axis=2), axis=1)
    k = np.clip(np.ceil(edge / STEP).astype(int), 1, 40)
    xs, ys, zs = [], [], []
    H, W = alpha.shape
    for kk in np.unique(k):
        sel = k == kk
        a, bb = np.meshgrid(np.arange(kk + 1), np.arange(kk + 1), indexing="ij")
        m = a + bb <= kk
        w1, w2 = a[m] / kk, bb[m] / kk
        w0 = 1 - w1 - w2
        Ps, Us = P[sel], U[sel]
        pts = w0[None, :, None] * Ps[:, None, 0] + w1[None, :, None] * Ps[:, None, 1] + w2[None, :, None] * Ps[:, None, 2]
        uvs = w0[None, :, None] * Us[:, None, 0] + w1[None, :, None] * Us[:, None, 1] + w2[None, :, None] * Us[:, None, 2]
        px = np.clip((uvs[..., 0] % 1.0) * W, 0, W - 1).astype(int)
        py = np.clip((uvs[..., 1] % 1.0) * H, 0, H - 1).astype(int)
        keep = alpha[py, px] >= ALPHA_CUT
        xs.append(pts[..., 0][keep]); ys.append(pts[..., 1][keep]); zs.append(pts[..., 2][keep])
    x, up, z = np.concatenate(xs), np.concatenate(ys), np.concatenate(zs)
    # glTF: +X east, +Y up, +Z south (Blender's -Y north exported as +Z)
    east, north = x, -z
    r = max(np.abs(east).max(), np.abs(north).max()) + RES
    n = int(np.ceil(2 * r / RES))
    col = ((east + r) / RES).astype(int).clip(0, n - 1)
    row = ((r - north) / RES).astype(int).clip(0, n - 1)
    h = np.zeros((n, n), np.float32)
    np.maximum.at(h, (row, col), up.astype(np.float32))
    return h, r, RES


def leaf_rgb(atlas: str) -> list[float]:
    """Mean linear colour of an atlas's leaves (as leaf_lum); species colours are evened out with it (4.8)."""
    a = np.asarray(Image.open(TREES / f"{atlas}.png").convert("RGBA")).astype(np.float32) / 255.0
    leaf = a[:, : a.shape[1] // 2]
    lin = leaf[..., :3][leaf[..., 3] > 0.5] ** 2.2
    return [round(float(v), 4) for v in lin.mean(0)]


def leaf_lum(atlas: str) -> float:
    """Mean linear luma of an atlas's leaves (its left half, alpha > 0.5). The sim evens species out toward their
    kind's mean with it (scatter_worker, WORKPLAN 4.8): the tulip poplar atlas is ~40 % brighter than the oaks and
    maples, and its crowns stood out from above as pale discs the photo doesn't have."""
    a = np.asarray(Image.open(TREES / f"{atlas}.png").convert("RGBA")).astype(np.float32) / 255.0
    leaf = a[:, : a.shape[1] // 2]
    m = leaf[..., 3] > 0.5
    lin = leaf[..., :3][m] ** 2.2
    return round(float((lin @ np.array([0.2126, 0.7152, 0.0722], np.float32)).mean()), 4)


def write_leaf_lum() -> None:
    for f in (TREES / "trees_blender.json", TREES / "trees.json"):
        d = json.loads(f.read_text())
        for v in d.values():
            if (TREES / f"{v['atlas']}.png").exists():
                v["leaf_lum_lin"] = leaf_lum(v["atlas"])
                v["leaf_rgb_lin"] = leaf_rgb(v["atlas"])
        f.write_text(json.dumps(d, indent=2) + "\n")


def main() -> None:
    if "--leaf-lum" in sys.argv:    # only the atlas brightness (fast); a full run writes it too
        write_leaf_lum()
        return
    OUT.mkdir(parents=True, exist_ok=True)
    b = json.loads((TREES / "trees_blender.json").read_text())
    t = json.loads((TREES / "trees.json").read_text())
    todo = {k: v for k, v in b.items()}
    todo.update({k: v for k, v in t.items() if v.get("form") in ("sapling", "shrub")})
    reff = {}
    for name, v in todo.items():
        f = TREES / f"{name}_lod1.glb"
        if not f.exists():
            continue
        atlas = Image.open(TREES / f"{v['atlas']}.png")
        alpha = np.asarray(atlas.convert("RGBA"))[..., 3].astype(np.float32) / 255.0
        pos, uv, tri = glb(f)
        h, r, res = height_map(pos, uv, tri, alpha)
        np.savez_compressed(OUT / f"{name}.npz", h=h, r=r, res=res, height_m=v["height_m"],
                            crown_radius_m=v["crown_radius_m"], kind=v["kind"], form=v["form"])
        cov = (h > 0).mean() * (2 * r) ** 2
        n3 = h.shape[0] // 3 * 3
        pooled = h[:n3, :n3].reshape(n3 // 3, 3, n3 // 3, 3).max(axis=(1, 3))
        reff[name] = round(float(np.sqrt((pooled > 0).sum() * (3 * RES) ** 2 / np.pi)), 3)
        print(f"{name:26s} top {h.max():5.1f} m (manifest {v['height_m']:5.1f}), drawn area {cov:6.1f} m2, "
              f"pi r^2 {np.pi * v['crown_radius_m'] ** 2:6.1f}, cover radius {reff[name]:.2f} m")
    for f, d in ((TREES / "trees_blender.json", b), (TREES / "trees.json", t)):
        for name in d:
            if name in reff:
                d[name]["crown_cover_radius_m"] = reff[name]
        f.write_text(json.dumps(d, indent=2) + "\n")
    write_leaf_lum()


if __name__ == "__main__":
    main()
