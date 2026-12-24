"""Open water from the government height model itself (WORKPLAN 19.7).

The 3DEP 1 m elevation is levelled over water by its makers ("hydro-flattened"): a lake, a harbour or a wide river is one
exactly even surface out to the bank, with boats, docks and bridges taken out. Nothing on land is that even. So the mask
follows quay walls and shorelines to about 2 m, where the national water survey is up to 20 m off and the photo's own
water test stops at every boat, shadow and overhanging crown.

    mask(slug) -> (bits, one per 1.25 m cell, north up; metres a cell; half extent m) or None (no 1 m heights on disk)
    at(slug, x, y), window(slug, x0, y1, n, res) -> bool

    trees_ashore(slug, key, rec)       trees and shrubs of one level-9 tile without those standing in the water
    tools/.venv/bin/python tools/flatwater.py <slug> [--only i_j,...] [--dry]
        the same rules over a region already built (buildings_tiles.afloat and trees_ashore), for one whose detection
        need not run again: nothing else in its records changes

Read from cache/<region>/height_region.raw (the stage bake_terrain). Small ponds are not levelled and are not in it.
A flat piece counts as water only if the survey or the photo agrees over part of it (a graded pad is even too)."""
from __future__ import annotations

import functools
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fspaths as _fsp  # noqa: E402

EVEN = 0.003        # m: heights within 1.25 m either way differ by less than this
MIN_M2 = 2000.0     # smallest sheet
AGREE = 0.25        # share of a sheet the survey (NHD) or the photo must call water


@functools.lru_cache(maxsize=2)
def mask(slug: str):
    from scipy import ndimage as ndi
    d = _fsp.CACHE / slug
    f, jf = d / "height_region.raw", d / "height_region.json"
    if not f.exists() or not jf.exists():
        return None
    J = json.loads(jf.read_text())
    n, px, half = J["n"], J["spacing"], J["half"]
    kept = d / "flatwater.npy"                             # packed bits, mapped: the tile workers share one copy
    if kept.exists() and kept.stat().st_mtime > max(f.stat().st_mtime, Path(__file__).stat().st_mtime):
        return np.load(kept, mmap_mode="r"), px, half
    a = np.memmap(f, np.float32, "r").reshape(n, n)
    even = np.zeros((n, n), bool)
    for r in range(0, n, 2048):                          # in strips: a 20 km region is 1 GB of heights
        r0, r1 = max(r - 1, 0), min(r + 2049, n)
        w = np.array(a[r0:r1])
        e = ndi.maximum_filter(w, 3) - ndi.minimum_filter(w, 3) < EVEN
        k = min(r + 2048, n) - r
        even[r:r + k] = e[r - r0:r - r0 + k]
    even = ndi.binary_opening(even, iterations=2)
    lab, k = ndi.label(even)
    size = np.bincount(lab.ravel(), minlength=k + 1) * px * px
    ok = size >= MIN_M2
    ok[0] = False
    ok[np.flatnonzero(ok)] &= _known(slug, lab, ok, px, half) >= AGREE
    w = np.packbits(ndi.binary_dilation(ok[lab], iterations=1), axis=1)      # (the 3 x 3 window ate one cell of shore)
    tmp = d / "flatwater.part.npy"
    np.save(tmp, w)
    tmp.replace(kept)
    return np.load(kept, mmap_mode="r"), px, half


def _known(slug: str, lab: np.ndarray, ok: np.ndarray, px: float, half: float) -> np.ndarray:
    """Share of each kept sheet that the survey or the photo's water calls water, from points 5 m apart."""
    import region as reg
    from PIL import Image
    from rb import water as rbw
    Image.MAX_IMAGE_PIXELS = None
    st = 4
    L = lab[::st, ::st]
    q = -half + np.arange(L.shape[1]) * px * st
    wet = np.zeros(L.shape, bool)
    p = reg.region_dir(slug) / "water_nhd.png"
    m = reg.load(slug)
    own = _fsp.CACHE / slug / "nhd_open.npy"            # the survey before this mask was added to it (rb/water.py)
    if (own.exists() or p.exists()) and m.get("water_info"):
        w = np.load(own) if own.exists() else np.asarray(Image.open(p))
        c = np.clip(((q + half) / m["water_info"]["nhd_px_m"]).astype(int), 0, w.shape[0] - 1)
        wet |= w[np.ix_(c, c)] > 127
    ph = rbw._ndwi(slug, half, 2 * half / rbw.N) > 0.5
    c = np.clip(((q + half) / (2 * half) * rbw.N).astype(int), 0, rbw.N - 1)
    wet |= ph[np.ix_(c, c)]
    tot = np.bincount(L.ravel(), minlength=len(ok))
    hit = np.bincount(L.ravel(), weights=wet.ravel(), minlength=len(ok))
    return (hit / np.maximum(tot, 1))[ok]


def at(slug: str, x, y, grow: int = 0) -> np.ndarray:
    """Is each world point on open water? All False without a mask."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    m = mask(slug)
    if m is None:
        return np.zeros(x.shape, bool)
    w, px, half = m
    c, r = np.rint((x + half) / px).astype(int), np.rint((half - y) / px).astype(int)
    n = w.shape[0]
    ok = (c >= 0) & (r >= 0) & (c < n) & (r < n)
    r, c = np.clip(r, 0, n - 1), np.clip(c, 0, n - 1)
    return ok & ((w[r, c >> 3] >> (7 - (c & 7))) & 1).astype(bool)


def window(slug: str, x0: float, y1: float, n: int, res: float) -> np.ndarray | None:
    """The mask on an n x n grid whose north-west corner is (x0, y1), or None."""
    if mask(slug) is None:
        return None
    k = (np.arange(n) + 0.5) * res
    return at(slug, *np.meshgrid(x0 + k, y1 - k))


S9 = 655360.0 / 512
LEAN_MAX = 4.0      # m: a bank tree's crown is highest over the water; its trunk is at most this far back


GREEN = 0.25        # NDVI in the photo from which something grows at a spot


def _green(slug: str, x, y) -> np.ndarray:
    """Does the photo show something growing at each world point (median of 3 x 3 cells of 1.25 m;
    reeds and shrubs measured 0.30-0.55, masts and rigging -0.05-0.2)?"""
    d = _fsp.CACHE / slug
    J = json.loads((d / "colour_region.json").read_text())
    n, px, half = J["n"], J["spacing"], J["half"]
    a = np.memmap(d / "colour_region.raw", np.uint8, "r").reshape(n, n, 4)
    c, r = ((np.asarray(x) + half) / px).astype(int), ((half - np.asarray(y)) / px).astype(int)
    vi = []
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            v = a[np.clip(r + dr, 0, n - 1), np.clip(c + dc, 0, n - 1)].astype(np.float32)
            vi.append((v[..., 3] - v[..., 0]) / np.maximum(v[..., 3] + v[..., 0], 1))
    return np.median(vi, axis=0) >= GREEN


def trees_ashore(slug: str, key: str, rec: np.ndarray) -> np.ndarray:
    """A crown seen over water belongs to a tree on the bank (its trunk moves there, the crown stays where it is, as for
    roads in tree_detect.py) or, farther out, to a mast, a piling or an osprey pole: that one goes. Reeds in a shallow
    arm and islets too small for the survey stay: the photo is green there."""
    from scipy import ndimage as ndi
    if not len(rec) or mask(slug) is None:
        return rec
    i, j = map(int, key.split("_"))
    x0, y0, pad, res = -327680.0 + i * S9, -327680.0 + j * S9, 10.0, 1.25
    n = round((S9 + 2 * pad) / res)
    w = window(slug, x0 - pad, y0 + S9 + pad, n, res)
    if not w.any():
        return rec
    x, y = rec["x"] / 50.0, rec["y"] / 50.0
    c = np.clip(((x + pad) / res).astype(int), 0, n - 1)
    r = np.clip(((S9 + pad - y) / res).astype(int), 0, n - 1)
    on = w[r, c]
    if not on.any():
        return rec
    if w.all():
        w = w.copy()
        w[0, 0] = False                                      # (no bank in reach: a corner to measure from)
    dist, (ir, ic) = ndi.distance_transform_edt(w, return_indices=True)
    R = rec["r"] / 10.0
    nx, ny = (ic[r, c] + 0.5) * res - pad, S9 + pad - (ir[r, c] + 0.5) * res
    ok = (dist[r, c] * res <= np.minimum(LEAN_MAX, 0.8 * R)) & (nx >= 0) & (nx < S9) & (ny >= 0) & (ny < S9)
    on[on] = ~_green(slug, x0 + x[on], y0 + y[on]) | ok[on]
    out = rec.copy()
    q = np.flatnonzero(on & ok)
    dn, de = ny[q] - y[q], nx[q] - x[q]                       # metres the trunk moves north, east
    out["x"][q], out["y"][q] = np.round(nx[q] * 50), np.round(ny[q] * 50)
    for f, d in (("rn", -dn), ("rs", dn), ("re", -de), ("rw", de)):
        out[f][q] = np.clip(np.round(rec[f][q] + d * 10), 1, 255)
    return out[~on | ok]


def _apply(a) -> tuple:
    slug, k, dry = a
    import buildings_tiles as bt
    from tree_detect import REC
    d = _fsp.REGIONS / slug
    res = {"b": 0, "t": 0, "t_moved": 0, "u": 0}
    left = {}
    p = d / "b" / f"{k}.json"
    if p.exists():
        if not bt._W:
            bt._init(slug, False)
        w, lid = bt._W["w"], bt._W["lid"]
        i, j = map(int, k.split("_"))
        x0, y0, S = bt.tile_origin(w, i, j)
        J = json.loads(p.read_text())
        nd = bt.mosaic(lid, i, j)
        win = window(slug, x0, y0 + S, 1024, S / 1024)
        if nd is not None and win is not None and win.any() and all(isinstance(b, dict) for b in J["b"]):
            x0, y1 = x0 - bt.MARGIN, y0 + S + bt.MARGIN
            off = bt.afloat(slug, J["b"], nd, bt.roof_share(lid, i, j, nd), bt._W["naip"].grid(x0, y1, nd.shape[0], bt.RES), x0, y1)
            res["b"] = int(off.sum())
            if off.any():
                J["b"] = [b for b, q in zip(J["b"], off) if not q]
                left["buildings"] = len(J["b"])
                if not dry:
                    p.write_text(json.dumps(J, separators=(",", ":")))
    for f, lay in (("t", "trees"), ("u", "understory")):
        p = d / f / f"{k}.bin"
        if not p.exists():
            continue
        rec = np.frombuffer(p.read_bytes()[4:], REC)
        new = trees_ashore(slug, k, rec)
        if len(new) == len(rec) and (new == rec).all():
            continue
        res[f] = len(rec) - len(new)
        if f == "t":
            res["t_moved"] = int((~np.isin(new, rec)).sum())
        left[lay] = len(new)
        if not dry:
            if len(new):
                p.write_bytes(np.uint32(len(new)).tobytes() + new.tobytes())
            else:
                p.unlink()
    return k, res, left


def main() -> None:
    import argparse
    from concurrent.futures import ProcessPoolExecutor
    import region as reg
    ap = argparse.ArgumentParser()
    ap.add_argument("slug")
    ap.add_argument("--only")
    ap.add_argument("--dry", action="store_true", help="count, write nothing")
    a = ap.parse_args()
    d = _fsp.REGIONS / a.slug
    keys = a.only.split(",") if a.only else sorted({p.stem for f in "btu" for p in (d / f).glob("*_*.*")})
    w, px, half = mask(a.slug)
    k9 = []
    for k in keys:                                   # tiles without open water are not even opened
        i, j = map(int, k.split("_"))
        g = np.arange(5.0, S9, 10.0)
        if at(a.slug, *np.meshgrid(-327680.0 + i * S9 + g, -327680.0 + j * S9 + g)).any():
            k9.append(k)
    tot, left = {}, {}
    with ProcessPoolExecutor(3) as ex:
        for k, res, l in ex.map(_apply, [(a.slug, k, a.dry) for k in k9]):
            if l:
                print(f"  {k}: {res}", flush=True)
            left[k] = l
            for q, v in res.items():
                tot[q] = tot.get(q, 0) + v
    print(f"{a.slug}: {len(k9)} of {len(keys)} tiles have open water; taken out or moved: {tot}")
    print("tiles with buildings taken out: " + ",".join(k for k, l in left.items() if "buildings" in l))
    if a.dry:
        return
    m = reg.load(a.slug)
    m.pop("pack", None)                              # the sim reads the loose tiles until `pack` has run
    for lay in ("buildings", "trees", "understory"):
        L = m["layers"].get(lay)
        if not L:
            continue
        for k, l in left.items():
            if lay in l:
                L["tiles"][k] = l[lay]
                if not l[lay] and lay != "buildings":
                    del L["tiles"][k]
        if "count" in L:
            L["count"] = sum(L["tiles"].values())
    reg.save(a.slug, m)


if __name__ == "__main__":
    main()
