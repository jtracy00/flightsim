"""Cut single leaves (or needle bundles) out of a scanned CC0 leaf set and square up the bark, for one species.

    tools/.venv/bin/python -I tools/blender/trees/prep.py white_oak

Reads cache/tree_src/<source>/ (ambientCG / Poly Haven downloads, see SOURCES.md) and writes
cache/trees_build/<species>/src/: leaf_<k>.png (RGBA, stem at the bottom centre), leaf_<k>_n.png (OpenGL
normal, same crop), leaves.json (pixel sizes), bark.png and bark_n.png (1024 x 1024, DirectX normal).
Needles are recoloured from dead brown to the species' live colour, keeping the scan's own light and shade.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[3]
SRC = ROOT / "cache" / "tree_src"


def srgb_to_lin(c):
    c = np.asarray(c, np.float32) / 255
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def lin_to_srgb(c):
    c = np.clip(c, 0, 1)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055) * 255


def files(src: str) -> tuple[Path, Path, Path | None]:
    d = SRC / src
    if (d / f"{src}_2K-PNG_Color.png").exists():
        op = d / f"{src}_2K-PNG_Opacity.png"
        return d / f"{src}_2K-PNG_Color.png", d / f"{src}_2K-PNG_NormalGL.png", op if op.exists() else None
    stem = src                                                # Poly Haven naming
    return d / f"{stem}_diff_2k.png", d / f"{stem}_nor_gl_2k.png", None


def leaves(sp: dict, out: Path) -> None:
    L = sp["leaves"]
    col, nrm, op = files(L["source"])
    c = np.asarray(Image.open(col).convert("RGB"))
    n = np.asarray(Image.open(nrm).convert("RGB"))
    a = np.asarray(Image.open(op).convert("L"))
    lab, k = ndimage.label(ndimage.binary_closing(a > 40, iterations=4))
    sizes = ndimage.sum(np.ones_like(a), lab, range(1, k + 1))
    keep = [i + 1 for i, s in enumerate(sizes) if s > 0.15 * sizes.max()]
    if L["kind"] == "needles" or L.get("recolour_srgb"):
        # dead needles or autumn leaves -> summer: keep relative luminance (veins, shading), take the species' colour
        lum = srgb_to_lin(c) @ np.array([0.2126, 0.7152, 0.0722], np.float32)
        ref = np.median(lum[a > 128])
        target = srgb_to_lin(L["recolour_srgb"])
        c = lin_to_srgb(target[None, None, :] * np.clip(lum / ref, 0.3, 2.0)[..., None]).astype(np.uint8)
    meta = []
    for j, li in enumerate(keep):
        sl = ndimage.find_objects((lab == li).astype(int))[0]
        m = (lab[sl] == li)
        rgba = np.dstack([c[sl], (a[sl] * m).astype(np.uint8)])
        if L.get("tip_notch"):
            # tulip poplar: the scan's pointed tip cut square with a shallow V notch (Silvics: "truncate or
            # broadly notched at the apex"); the rest of the blade, its veins and colour stay the scan's own
            h, w = rgba.shape[:2]
            yy, xx = np.mgrid[0:h, 0:w]
            cut = 0.2 * h                                         # blade top removed
            notch = 0.07 * h * np.clip(1 - np.abs(xx - w / 2) / (0.22 * w), 0, 1)
            rgba[..., 3][yy < cut + notch] = 0
            rgba = rgba[int(cut):]
            nn_cut = int(cut)
        else:
            nn_cut = 0
        nn = n[sl][nn_cut:]
        ci, ni = Image.fromarray(rgba, "RGBA"), Image.fromarray(nn, "RGB")
        if L["kind"] == "needles":
            # bundles lie left (base) to right: stand them up, base at the bottom
            ci, ni = ci.rotate(90, expand=True), ni.rotate(90, expand=True)
            nv = np.asarray(ni).astype(np.float32) / 127.5 - 1          # rotate the normals' xy with the image
            nv = np.dstack([-nv[..., 1], nv[..., 0], nv[..., 2]])
            ni = Image.fromarray(((nv + 1) * 127.5).clip(0, 255).astype(np.uint8), "RGB")
        ci.save(out / f"leaf_{j}.png")
        ni.save(out / f"leaf_{j}_n.png")
        meta.append({"file": f"leaf_{j}.png", "w": ci.width, "h": ci.height})
    (out / "leaves.json").write_text(json.dumps({"kind": L["kind"], "size_m": L["size_m"], "leaves": meta}, indent=1))
    print(f"{len(meta)} {L['kind']} cut from {L['source']}")


def bark(sp: dict, out: Path) -> None:
    col, nrm, _ = files(sp["bark"]["source"])
    c = Image.open(col).convert("RGB").resize((1024, 1024), Image.LANCZOS)
    n = np.asarray(Image.open(nrm).convert("RGB").resize((1024, 1024), Image.LANCZOS)).copy()
    n[..., 1] = 255 - n[..., 1]                                  # OpenGL -> DirectX (the sim's convention)
    g = sp["bark"]["grey"]
    if g:
        lc = srgb_to_lin(np.asarray(c))
        lum = lc @ np.array([0.2126, 0.7152, 0.0722], np.float32)
        c = Image.fromarray(lin_to_srgb(lc * (1 - g) + lum[..., None] * g).astype(np.uint8))
    tint = sp["bark"].get("tint_srgb")                          # palo verde: green photosynthetic bark
    if tint:
        lc = srgb_to_lin(np.asarray(c))
        lum = lc @ np.array([0.2126, 0.7152, 0.0722], np.float32)
        c = Image.fromarray(lin_to_srgb(srgb_to_lin(tint)[None, None, :] * np.clip(lum / np.median(lum), 0.3, 2.0)[..., None]).astype(np.uint8))
    gain = sp["bark"].get("gain", 1.0)                          # scans are lit brighter than a trunk in a stand
    if gain != 1.0:
        c = Image.fromarray(lin_to_srgb(srgb_to_lin(np.asarray(c)) * gain).astype(np.uint8))
    c.save(out / "bark.png")
    Image.fromarray(n).save(out / "bark_n.png")


def main() -> None:
    name = sys.argv[1]
    sp = json.loads((Path(__file__).parent / "species" / f"{name}.json").read_text())
    out = ROOT / "cache" / "trees_build" / name / "src"
    out.mkdir(parents=True, exist_ok=True)
    if sp["leaves"].get("source"):                               # (redcedar has no blades to scan: sprays.py draws its cords)
        leaves(sp, out)
    bark(sp, out)


if __name__ == "__main__":
    main()
