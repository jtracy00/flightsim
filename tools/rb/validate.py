"""Checks a baked region against independent data (WORKPLAN 2 acceptance):

    heights   shipped height tiles vs NGS survey marks with NAVD 88 heights (target RMS < 0.5 m)
    seams     colour continuity across mosaic cutlines and the region/surroundings edge (Delta E 2000)
    gsd       finest colour level matches the imagery's ground sample distance
    size      region folder size (target < 2.5 GB)

    tools/.venv/bin/python -I -m rb.validate <slug>      (from tools/)
Writes cache/builds/<slug>/validate.json.
"""
from __future__ import annotations

import gzip
import json
import math
import sys
from pathlib import Path

import numpy as np

from . import discover, net
from .spec import ROOT, ROOT_DIR, Region, load
from .spec import fspaths as _fsp  # noqa: E402  (FS_CACHE / FS_REGIONS)

sys.path.insert(0, str(ROOT_DIR / "tools"))
CELLS = 256


class Heights:
    """Bilinear height from the shipped .h16z tiles at the finest level holding the point."""
    def __init__(self, slug: str):
        import region as reg
        self.m = reg.load(slug)
        self.dir = reg.region_dir(slug)
        self.tiles = self.m["layers"]["height"]["tiles"]
        self.cache: dict = {}

    def tile(self, L: int, i: int, j: int):
        k = (L, i, j)
        if k not in self.cache:
            raw = gzip.decompress((self.dir / "h" / str(L) / f"{i}_{j}.h16z").read_bytes())
            d = np.frombuffer(raw, "<u2").reshape(CELLS + 3, CELLS + 3).astype(np.int64)
            q = np.cumsum(d, axis=1) % 65536
            self.cache[k] = (q - self.m.get("height_offset", 32768)) * self.m.get("height_scale", 1 / 32)
        return self.cache[k]

    def at(self, x: float, y: float) -> tuple[float, int] | None:
        for L in sorted((int(v) for v in self.tiles), reverse=True):
            S = ROOT / 2 ** L
            i, j = math.floor((x + ROOT / 2) / S), math.floor((y + ROOT / 2) / S)
            if f"{i}_{j}" not in self.tiles[str(L)]:
                continue
            a = self.tile(L, i, j)
            r = S / CELLS
            u = (x - (-ROOT / 2 + i * S)) / r + 1          # corner samples; index 1 is the tile's west edge
            v = ((-ROOT / 2 + (j + 1) * S) - y) / r + 1
            c0, r0 = int(u), int(v)
            fu, fv = u - c0, v - r0
            h = (a[r0, c0] * (1 - fu) * (1 - fv) + a[r0, c0 + 1] * fu * (1 - fv)
                 + a[r0 + 1, c0] * (1 - fu) * fv + a[r0 + 1, c0 + 1] * fu * fv)
            return float(h), L
        return None



def _colour_ext(d: Path) -> str:
    return json.loads((d / "manifest.json").read_text())["layers"]["colour"].get("ext", ".webp")

def heights(r: Region) -> dict:
    from pyproj import Transformer
    x0, y0, x1, y1 = r.box_lonlat()
    marks = net.get_json(discover.NGS, {"minlat": y0, "maxlat": y1, "minlon": x0, "maxlon": x1}, timeout=120)
    tr = Transformer.from_crs(4326, r.epsg, always_xy=True)
    H = Heights(r.slug)
    rows = []
    for mk in marks:
        oh = (mk.get("orthoHt") or "").strip()
        if not oh or not (mk.get("vertDatum") or "").startswith("NAVD 88") or "SCALED" in (mk.get("vertSource") or ""):
            continue
        x, y = tr.transform(float(mk["lon"]), float(mk["lat"]))
        x, y = x - r.centre[0], y - r.centre[1]
        if max(abs(x), abs(y)) > r.half - 50:
            continue
        got = H.at(x, y)
        if got is None:
            continue
        st = (mk.get("setting") or "").strip()
        rows.append({"pid": mk["pid"], "name": mk.get("name", "").strip(), "survey": float(oh), "tile": round(got[0], 2), "level": got[1],
                     "d": round(got[0] - float(oh), 2), "source": (mk.get("vertSource") or "").strip(),
                     "pos": (mk.get("posSource") or "").strip(), "setting": st[:60],
                     "structure": any(k in st.upper() for k in STRUCTURE_WORDS)})
    d = np.array([x["d"] for x in rows]) if rows else np.zeros(0)
    # the test set: marks whose horizontal position is surveyed (not scaled from a map, which can be tens of metres
    # off and turns slope into height error) and that sit on the ground (not piers, sea walls, bridges, buildings)
    # and whose height was observed in NAVD 88 (VERTCON marks were converted from NGVD 29 by a model)
    good = np.array([x["pos"] != "SCALED" and not x["structure"] and not x["source"].startswith("VERTCON") for x in rows], bool)
    dg = d[good] if len(d) else d
    rms = lambda v: round(float(np.sqrt(np.mean(v ** 2))), 3) if len(v) else None
    return {"marks": len(rows), "rms_all_m": rms(d), "test_marks": int(good.sum()), "rms_m": rms(dg),
            "median_m": round(float(np.median(dg)), 3) if len(dg) else None,
            "p95_abs_m": round(float(np.percentile(np.abs(dg), 95)), 3) if len(dg) else None,
            "pass": bool(len(dg) >= 10 and np.sqrt(np.mean(dg ** 2)) < 0.5),
            "worst": sorted([x for x, g in zip(rows, good) if g], key=lambda x: -abs(x["d"]))[:8]}


STRUCTURE_WORDS = ("STRUCTURE", "BRIDGE", "BUILDING", "WALL", "PIER", "ABUTMENT", "PAVEMENT", "TANK", "PILING")


def height_tiles(r: Region, L: int = 11) -> dict:
    """The finest height tiles against the source raster they were cut from (cache/<slug>/height_region.raw):
    every corner sample of every tile, so a crack, step or shifted tile at any tile edge shows up. Also the
    edge-sample agreement between neighbouring tiles (must be exact: shared corners)."""
    d = _fsp.CACHE / r.slug
    meta = json.loads((d / "height_region.json").read_text())
    n, sp, half = meta["n"], meta["spacing"], meta["half"]
    raw = np.memmap(d / "height_region.raw", dtype=np.float32, mode="r", shape=(n, n))
    H = Heights(r.slug)
    keys = sorted(H.tiles[str(L)])
    S = ROOT / 2 ** L
    worst, sq, cnt, edge_bad = 0.0, 0.0, 0, 0
    for k in keys:
        i, j = map(int, k.split("_"))
        x0, y1 = -ROOT / 2 + i * S, -ROOT / 2 + (j + 1) * S
        c0, r0 = int(round((x0 + half) / sp)), int(round((half - y1) / sp))
        if c0 < 0 or r0 < 0 or c0 + CELLS >= n or r0 + CELLS >= n:
            continue
        t = H.tile(L, i, j)[1:CELLS + 2, 1:CELLS + 2]
        src = np.maximum(np.nan_to_num(np.asarray(raw[r0:r0 + CELLS + 1, c0:c0 + CELLS + 1]), nan=0.0), 0.0)
        dlt = np.abs(t - src)
        worst = max(worst, float(dlt.max()))
        sq += float((dlt ** 2).sum())
        cnt += dlt.size
        e = f"{i + 1}_{j}"
        if e in H.tiles[str(L)]:
            nb = H.tile(L, i + 1, j)[1:CELLS + 2, 1]
            edge_bad += int((np.abs(nb - t[:, -1]) > 1e-6).sum())
    return {"level": L, "tiles": len(keys), "samples": cnt, "max_abs_m": round(worst, 4),
            "rms_m": round(math.sqrt(sq / max(cnt, 1)), 4), "edge_mismatches": edge_bad,
            "pass": worst <= H.m.get("height_scale", 1 / 32) / 2 + 1e-4 and edge_bad == 0}


def _lab(rgb: np.ndarray) -> np.ndarray:
    """sRGB uint8 -> CIE L*a*b* (D65)."""
    v = rgb.astype(np.float64) / 255.0
    l = np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)
    M = np.array([[0.4124564, 0.3575761, 0.1804375], [0.2126729, 0.7151522, 0.0721750], [0.0193339, 0.1191920, 0.9503041]])
    xyz = l @ M.T / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > (6 / 29) ** 3, np.cbrt(xyz), xyz / (3 * (6 / 29) ** 2) + 4 / 29)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


def _de2000(lab1: np.ndarray, lab2: np.ndarray) -> np.ndarray:
    """CIEDE2000 colour difference (Sharma, Wu & Dalal 2005)."""
    L1, a1, b1 = np.moveaxis(lab1, -1, 0)
    L2, a2, b2 = np.moveaxis(lab2, -1, 0)
    C1, C2 = np.hypot(a1, b1), np.hypot(a2, b2)
    Cb = (C1 + C2) / 2
    G = 0.5 * (1 - np.sqrt(Cb ** 7 / (Cb ** 7 + 25.0 ** 7)))
    a1p, a2p = a1 * (1 + G), a2 * (1 + G)
    C1p, C2p = np.hypot(a1p, b1), np.hypot(a2p, b2)
    h1p = np.degrees(np.arctan2(b1, a1p)) % 360
    h2p = np.degrees(np.arctan2(b2, a2p)) % 360
    dLp, dCp = L2 - L1, C2p - C1p
    dh = h2p - h1p
    dh = np.where(C1p * C2p == 0, 0, np.where(dh > 180, dh - 360, np.where(dh < -180, dh + 360, dh)))
    dHp = 2 * np.sqrt(C1p * C2p) * np.sin(np.radians(dh / 2))
    Lbp, Cbp = (L1 + L2) / 2, (C1p + C2p) / 2
    hs = h1p + h2p
    hbp = np.where(C1p * C2p == 0, hs, np.where(np.abs(h1p - h2p) <= 180, hs / 2, np.where(hs < 360, (hs + 360) / 2, (hs - 360) / 2)))
    T = (1 - 0.17 * np.cos(np.radians(hbp - 30)) + 0.24 * np.cos(np.radians(2 * hbp)) + 0.32 * np.cos(np.radians(3 * hbp + 6))
         - 0.20 * np.cos(np.radians(4 * hbp - 63)))
    dth = 30 * np.exp(-(((hbp - 275) / 25) ** 2))
    Rc = 2 * np.sqrt(Cbp ** 7 / (Cbp ** 7 + 25.0 ** 7))
    Sl = 1 + 0.015 * (Lbp - 50) ** 2 / np.sqrt(20 + (Lbp - 50) ** 2)
    Sc, Sh = 1 + 0.045 * Cbp, 1 + 0.015 * Cbp * T
    Rt = -np.sin(np.radians(2 * dth)) * Rc
    return np.sqrt((dLp / Sl) ** 2 + (dCp / Sc) ** 2 + (dHp / Sh) ** 2 + Rt * (dCp / Sc) * (dHp / Sh))


def _colour_raster(slug: str, L: int, x0: float, y0: float, x1: float, y1: float) -> np.ndarray:
    """RGB mosaic of colour tiles at level L over a world-frame box (pixel-aligned to the level's grid)."""
    from PIL import Image
    import region as reg
    d = reg.region_dir(slug)
    S = ROOT / 2 ** L
    i0, i1 = math.floor((x0 + ROOT / 2) / S), math.floor((x1 + ROOT / 2 - 1e-6) / S)
    j0, j1 = math.floor((y0 + ROOT / 2) / S), math.floor((y1 + ROOT / 2 - 1e-6) / S)
    out = np.zeros(((j1 - j0 + 1) * CELLS, (i1 - i0 + 1) * CELLS, 3), np.uint8)
    for j in range(j0, j1 + 1):
        for i in range(i0, i1 + 1):
            p = d / "c" / str(L) / f"{i}_{j}{_colour_ext(d)}"
            if p.exists():
                a = np.asarray(Image.open(p).convert("RGB"))[1:-1, 1:-1]
                rr = (j1 - j) * CELLS
                cc = (i - i0) * CELLS
                out[rr:rr + CELLS, cc:cc + CELLS] = a
    return out, (-ROOT / 2 + i0 * S, -ROOT / 2 + (j1 + 1) * S, S / CELLS)


def seams(r: Region) -> dict:
    """Colour steps the mosaic has to hide, measured on the same ground (WORKPLAN 2.2b, 2.9):
    cutlines   quad A vs quad B over their overlap (after the per-quad gains and tone curves the bake applies),
               Delta E 2000 per 30 m cell;
    edge       the region imagery vs the 10 m surroundings ring at the same places, 600-1000 m inside the
               region edge (beyond the blend zone, so neither is blended yet), per 30 m cell, per side.
    Cell means, so texture and land-cover changes along a line do not count, only tone steps."""
    import shapely
    from . import imagery
    sel = json.loads((discover.builds_dir(r.slug) / "imagery_selection.json").read_text())
    an = json.loads((discover.builds_dir(r.slug) / "imagery_gains.json").read_text())
    names = [q["name"] for q in sel["quads"]]
    gains = np.array(an["gains"])
    tone = np.array(an.get("tone_lut") or [list(range(256))] * 4, np.uint8)
    lut = []
    v = np.arange(256)
    for g in gains:
        lut.append(np.stack([tone[b][imagery.lin_to_srgb(imagery.srgb_to_lin(v) * g[b])] for b in range(3)], 0))
    polys = [shapely.Polygon(q["footprint"]).buffer(-imagery.SHRINK_M) for q in sel["quads"]]
    k = 12                                            # 30 m cells of 2.5 m pixels
    cut = []
    for ia in range(len(names)):
        for ib in range(ia + 1, len(names)):
            ov = polys[ia].intersection(polys[ib])
            if ov.is_empty or ov.area < 1e4:
                continue
            x0, y0, x1, y1 = ov.bounds
            for cy in range(math.floor(y0 / imagery.CHUNK_M), math.floor(y1 / imagery.CHUNK_M) + 1):
                for cx in range(math.floor(x0 / imagery.CHUNK_M), math.floor(x1 / imagery.CHUNK_M) + 1):
                    A = imagery.read_chunk(r.epsg, {"name": names[ia]}, cx, cy, 8)
                    B = imagery.read_chunk(r.epsg, {"name": names[ib]}, cx, cy, 8)
                    if A is None or B is None:
                        continue
                    ok = (A[..., :3].max(-1) > 0) & (B[..., :3].max(-1) > 0)
                    n = A.shape[0] // k * k
                    okc = ok[:n, :n].reshape(n // k, k, n // k, k).all(axis=(1, 3))
                    if not okc.any():
                        continue
                    a = np.stack([lut[ia][b][A[:n, :n, b]] for b in range(3)], -1).astype(np.float32)
                    bb = np.stack([lut[ib][b][B[:n, :n, b]] for b in range(3)], -1).astype(np.float32)
                    am = a.reshape(n // k, k, n // k, k, 3).mean(axis=(1, 3))[okc]
                    bm = bb.reshape(n // k, k, n // k, k, 3).mean(axis=(1, 3))[okc]
                    cut.append(_de2000(_lab(np.round(am)), _lab(np.round(bm))))
    res: dict = {}
    if cut:
        c = np.concatenate(cut)
        res.update({"cutline_cells": int(len(c)), "cutline_mean": round(float(c.mean()), 2), "cutline_p95": round(float(np.percentile(c, 95)), 2)})
    # region edge: raw region mosaic at 2.5 m (cache/<slug>/colour_region_2m5.npy, before dehaze) vs the s10 ring
    d = _fsp.CACHE / r.slug
    reg = np.load(d / "colour_region_2m5.npy", mmap_mode="r")
    sp = 2 * r.half / reg.shape[0]
    meta = json.loads((d / "colour_s10.json").read_text())
    R = np.memmap(d / "colour_s10.raw", dtype=np.uint8, mode="r", shape=(meta["n"], meta["n"], 4))
    f = int(round(30 / sp))                            # 2.5 m pixels per 30 m cell
    g = int(round(30 / meta["spacing"]))               # 10 m pixels per 30 m cell
    edge_all = []
    for side in "nsew":
        lo, hi = r.half - 1000, r.half - 600           # distance band from the centre line, metres
        span = (-r.half + 1000, r.half - 1000)
        if side in "ns":
            ys = (hi, lo) if side == "n" else (-lo, -hi)
            box = (span[0], min(ys), span[1], max(ys))
        else:
            xs = (lo, hi) if side == "e" else (-hi, -lo)
            box = (min(xs), span[0], max(xs), span[1])
        def cut_raster(a, spc, half, cell):
            c0, c1 = int(round((box[0] + half) / spc)), int(round((box[2] + half) / spc))
            r0, r1 = int(round((half - box[3]) / spc)), int(round((half - box[1]) / spc))
            w = np.asarray(a[r0:r1, c0:c1, :3]).astype(np.float32)
            nr, nc = w.shape[0] // cell, w.shape[1] // cell
            w = w[:nr * cell, :nc * cell]
            okk = (w.max(-1) > 0).reshape(nr, cell, nc, cell).all(axis=(1, 3))
            return w.reshape(nr, cell, nc, cell, 3).mean(axis=(1, 3)), okk
        A, oka = cut_raster(reg, sp, r.half, f)
        B, okb = cut_raster(R, meta["spacing"], meta["half"], g)
        nr, nc = min(A.shape[0], B.shape[0]), min(A.shape[1], B.shape[1])
        ok = oka[:nr, :nc] & okb[:nr, :nc]
        de = _de2000(_lab(np.round(A[:nr, :nc][ok])), _lab(np.round(B[:nr, :nc][ok])))
        edge_all.append(de)
        res[f"edge_{side}_mean"] = round(float(de.mean()), 2)
        res[f"edge_{side}_p95"] = round(float(np.percentile(de, 95)), 2)
    e = np.concatenate(edge_all)
    res["edge_mean"] = round(float(e.mean()), 2)
    res["pass"] = bool(e.mean() < 3 and (not cut or np.concatenate(cut).mean() < 3))
    return res


FEATHER_HALF = 20.0


def scan_steps(rgbn: np.ndarray, sp: float, half_m: float = 40.0, seg_m: float = 800.0, thr: float = 3.0,
               min_len_m: float = 800.0) -> dict:
    """Long straight colour steps anywhere in an RGBN raster (WORKPLAN 3.6), compared like with like: for each
    land class (asphalt, concrete, grass, forest) and both axes, the Lab mean of that class's pixels in the strip
    either side of a line (half_m wide), differenced and averaged along the line over seg_m. A land-cover edge
    (forest beside a field) has few pixels of one class on one side and doesn't count; a seam shifts the same
    class's colour across the line. Flags: same-class dE76 > thr along >= min_len_m; water excluded."""
    from scipy import ndimage
    import webtiles
    lab = ndimage.gaussian_filter(_lab(rgbn[..., :3]).astype(np.float32), (1, 1, 0))
    cls = webtiles.classify(rgbn, sp)                          # uint8 weights: asphalt, concrete, grass, forest
    best = np.argmax(cls, -1)
    sure = cls.max(-1) >= 160
    w = max(2, int(round(half_m / sp)))
    seg = max(4, int(round(seg_m / sp)))
    flags_all = np.zeros(lab.shape[:2], bool)
    mag_all = np.zeros(lab.shape[:2], np.float32)
    found = []
    for axis in (1, 0):                                        # steps across columns (N-S lines), then across rows
        T = (lambda x: x) if axis == 1 else (lambda x: np.swapaxes(x, 0, 1))
        L = T(lab)
        mag = np.zeros(L.shape[:2], np.float32)
        n = L.shape[1]
        j = np.arange(w, n - w)
        for k in range(4):
            m = T(sure & (best == k)).astype(np.float32)
            cs = np.cumsum(np.pad(L * m[..., None], ((0, 0), (1, 0), (0, 0))), axis=1)
            cn = np.cumsum(np.pad(m, ((0, 0), (1, 0))), axis=1)
            nl, nr = cn[:, j] - cn[:, j - w], cn[:, j + w] - cn[:, j]
            ok = (nl > 0.3 * w) & (nr > 0.3 * w)
            d = np.zeros(L.shape, np.float32)
            d[:, j] = np.where(ok[..., None], (cs[:, j + w] - cs[:, j]) / np.maximum(nr, 1)[..., None]
                               - (cs[:, j] - cs[:, j - w]) / np.maximum(nl, 1)[..., None], 0)
            v = np.zeros(L.shape[:2], np.float32)
            v[:, j] = ok
            num = ndimage.uniform_filter1d(d, seg, axis=0)
            den = ndimage.uniform_filter1d(v, seg, axis=0)
            avg = num / np.maximum(den, 1e-3)[..., None]
            mk = np.where(den > 0.5, np.linalg.norm(avg, axis=-1), 0)   # the class present along most of the line
            mag = np.maximum(mag, mk)
        fl = ndimage.binary_closing(mag > thr, np.ones((3, 3), bool))
        lab_i, nlab = ndimage.label(fl)
        for sl, idx in zip(ndimage.find_objects(lab_i), range(1, nlab + 1)):
            length = (sl[0].stop - sl[0].start) * sp
            if length < min_len_m:
                continue
            mm = lab_i[sl] == idx
            rr, cc = np.nonzero(mm)
            r0, c0 = int(rr.mean()) + sl[0].start, int(cc.mean()) + sl[1].start
            if axis == 0:
                r0, c0 = c0, r0
            found.append({"row": r0, "col": c0, "length_m": round(length), "max_dE": round(float(mag[sl][mm].max()), 2),
                          "line": "north-south" if axis == 1 else "east-west"})
        flags_all |= T(fl)
        mag_all = np.maximum(mag_all, T(mag))
    found.sort(key=lambda f: -f["max_dE"] * f["length_m"])
    return {"flags": found, "mask": flags_all, "p99_dE": round(float(np.percentile(mag_all[mag_all > 0], 99)), 2) if (mag_all > 0).any() else 0.0}


def seams_scan(r: Region, raster: np.ndarray | None = None) -> dict:
    """3.6: scan the whole region (its 2.5 m mosaic, at 5 m) for long straight colour steps; map in cache/builds."""
    from PIL import Image
    import region as reg
    from . import discover, surround
    a = raster if raster is not None else np.load(surround.cache_dir(r.slug) / "colour_region_2m5.npy")
    sp = 2.5
    if a.shape[0] > 4096:                                  # memory: scan at 5 m (seams are kilometre-scale)
        a = a[: a.shape[0] // 2 * 2, : a.shape[1] // 2 * 2].astype(np.uint16)
        a = ((a[0::2, 0::2] + a[1::2, 0::2] + a[0::2, 1::2] + a[1::2, 1::2] + 2) // 4).astype(np.uint8)
        sp = 5.0
    res = scan_steps(a, sp)
    half = a.shape[0] * sp / 2
    for f in res["flags"]:
        f["x_m"], f["y_m"] = round(-half + (f["col"] + 0.5) * sp), round(half - (f["row"] + 0.5) * sp)
    out = discover.builds_dir(r.slug)
    img = a[..., :3].copy()
    img[res["mask"]] = [255, 0, 0]
    Image.fromarray(img[::2, ::2]).save(out / "seams_scan.png")
    # a review aid, not a pass/fail: natural same-class steps reach dE 4-6 along a kilometre (pax_north: forest
    # stands, creeks, fields), so each candidate gets a 2.5 km crop for a look (WORKPLAN 3.6)
    cd = out / "seams"
    cd.mkdir(exist_ok=True)
    for old in cd.glob("*.jpg"):
        old.unlink()
    for n_, f in enumerate(res["flags"][:12]):
        k = int(1250 / sp)
        crop = a[max(0, f["row"] - k):f["row"] + k, max(0, f["col"] - k):f["col"] + k, :3]
        Image.fromarray(np.ascontiguousarray(crop)).save(cd / f"{n_:02d}_{f['line']}_{f['x_m']}_{f['y_m']}_dE{f['max_dE']}.jpg", quality=85)
    return {"spacing_m": sp, "candidates": len(res["flags"]), "p99_dE": res["p99_dE"], "top": res["flags"][:8],
            "pass": None, "review": f"{min(12, len(res['flags']))} crops in {cd}", "map": str(out / "seams_scan.png")}


def gsd(r: Region) -> dict:
    import region as reg
    m = reg.load(r.slug)
    sel = json.loads((discover.builds_dir(r.slug) / "imagery_selection.json").read_text())
    L = max(int(x) for x in m["layers"]["colour"]["tiles"])
    sp = ROOT / 2 ** L / CELLS
    return {"imagery_gsd_m": sel["gsd_m"], "finest_level": L, "finest_spacing_m": sp, "pass": sp <= sel["gsd_m"] * 1.1}


def size(r: Region) -> dict:
    import region as reg
    d = reg.region_dir(r.slug)
    tot, by = 0, {}
    for p in d.rglob("*"):
        if p.is_file():
            k = p.relative_to(d).parts[0] if len(p.relative_to(d).parts) > 1 else "."
            by[k] = by.get(k, 0) + p.stat().st_size
            tot += p.stat().st_size
    return {"bytes": tot, "gb": round(tot / 1e9, 3), "by_dir_mb": {k: round(v / 1e6, 1) for k, v in sorted(by.items())}, "pass": tot < 2.5e9}


def run(r: Region, which: list[str] | None = None) -> dict:
    fns = {"heights": heights, "height_tiles": height_tiles, "seams": seams, "seams_scan": seams_scan, "gsd": gsd, "size": size}
    out = {}
    for k, f in fns.items():
        if which and k not in which:
            continue
        try:
            out[k] = f(r)
        except Exception as e:  # noqa: BLE001 - one failed check does not hide the others
            import traceback
            out[k] = {"error": traceback.format_exc()[-800:], "pass": False}
        print(f"  {k}: " + json.dumps({a: b for a, b in out[k].items() if a != "worst"}), flush=True)
    p = discover.builds_dir(r.slug) / "validate.json"
    old = json.loads(p.read_text()) if p.exists() else {}
    old.update(out)
    p.write_text(json.dumps(old, indent=1))
    return out


if __name__ == "__main__":
    run(load(sys.argv[1]), sys.argv[2].split(",") if len(sys.argv) > 2 else None)
