"""Where pavement is plausible (WORKPLAN 14.3).

The tiles' material weights call any ground without plants or strong colour "asphalt" or "concrete" (webtiles.classify): right
in towns, wrong for grey desert soil, levee banks and dark shade in woods, which got a smooth road surface up close. Nothing
is paved far from everything built, so the runtime takes pavement for bare soil where this map says so.

    regions/<r>/paved.png  8 bit over the baked square, 5 m pixels, north up: 255 pavement is plausible, 0 it is soil

Plausible: within 15 m of a road's edge (tracks and paths are not roads), 25 m of a building, 600 m of a runway (taxiways, aprons), or part of a
solid paved area at least ~40 m across that touches one of those (aprons, big lots).
"""
from __future__ import annotations

import json

import numpy as np
from PIL import Image, ImageDraw

from .spec import Region

PX = 5.0
SOLID_M, SOLID = 40.0, 0.9


def st_paved(r: Region) -> dict:
    import region as reg
    from scipy import ndimage as ndi
    d, half = reg.region_dir(r.slug), r.half
    m = reg.load(r.slug)
    N = int(round(2 * half / PX))
    at = lambda x, y: ((x + half) / PX, (half - y) / PX)

    near = Image.new("L", (N, N))
    g = ImageDraw.Draw(near)
    def line(pts, w_m):
        q = [at(*p) for p in pts]
        g.line(q, fill=255, width=max(1, round(w_m / PX)))
        for x, y in q:
            s = w_m / PX / 2
            g.ellipse((x - s, y - s, x + s, y + s), fill=255)
    for f in (d / "r").glob("*.json"):
        for rec in json.loads(f.read_text())["r"]:
            if rec[0] <= 6:
                line(list(zip(rec[2::2], rec[3::2])), rec[1] + 30)
    if (d / "airfield.json").exists():
        for w in json.loads((d / "airfield.json").read_text())["runways"]:
            line([w["a"], w["b"]], w["width_m"] + 1200)          # taxiways and aprons
    near = np.asarray(near) > 0

    import bldg
    b = Image.new("L", (N, N))
    g = ImageDraw.Draw(b)
    for f in (d / "b").glob("*.json"):
        for rec in json.loads(f.read_text())["b"]:
            q = [at(x, y) for x, y in bldg.rec_ring(rec)]
            if len(q) >= 3:
                g.polygon(q, fill=255, outline=255)
    b = np.asarray(b) > 0
    if b.any():
        near |= ndi.distance_transform_edt(~b) * PX <= 25
    root = m["root"]

    # solid pavement: level-10 weights (2.5 m) averaged to 5 m
    pav = np.zeros((N, N), np.float32)
    S = root / 1024
    for f in (d / "m" / "10").glob("*.webp"):
        i, j = map(int, f.stem.split("_"))
        c0, r0 = round((-root / 2 + i * S + half) / PX), round((half - (-root / 2 + (j + 1) * S)) / PX)
        if c0 < 0 or r0 < 0 or c0 + 128 > N or r0 + 128 > N:
            continue
        t = np.asarray(Image.open(f).convert("RGBA"), np.float32)[1:-1, 1:-1, :2].sum(-1) / 255
        pav[r0:r0 + 128, c0:c0 + 128] = t.reshape(128, 2, 128, 2).mean((1, 3))
    k = int(SOLID_M / PX) + 1
    core = ndi.uniform_filter(pav, k) > SOLID
    solid = ndi.binary_dilation(core, np.ones((k, k)))
    lab, _ = ndi.label(solid)
    ok = np.zeros(lab.max() + 1, bool)
    ok[np.unique(lab[near])] = True
    ok[0] = False
    keep = near | ok[lab]
    out = np.clip(ndi.gaussian_filter(keep.astype(np.float32), 0.8) * 255 + 0.5, 0, 255).astype(np.uint8)
    Image.fromarray(out, "L").save(d / "paved.png", optimize=True)
    m["files_extra"] = sorted(set(m.get("files_extra", [])) | {"paved.png"})
    reg.save(r.slug, m)
    reg.set_fields(r.slug, paved={"file": "paved.png", "half_m": half, "px_m": PX})
    tot = float(pav.sum())
    return {"plausible_share": round(float(keep.mean()), 3), "pavement_kept": round(float((pav * keep).sum()) / max(tot, 1), 3)}
