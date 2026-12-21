"""Image metrics for render-vs-reference checks (WORKPLAN.md 0.2).

    PY=tools/.venv/bin/python
    $PY -I tools/metrics.py stats IMG [--crop x0,y0,x1,y1] [--gsd M] [--forest]
    $PY -I tools/metrics.py compare RENDER REF [--crop ...] [--crop-ref ...] [--gsd M] [--gsd-ref M] [--forest] [--class veg|ground]
    $PY -I tools/metrics.py ortho knhk renders/<tag> <shot>       # NAIP crop matching a nadir shot -> <shot>_ortho.png
    $PY -I tools/metrics.py nadir knhk renders/<tag>              # ortho + compare for every nadir shot of a sheet
    $PY -I tools/metrics.py repeat renders/<tagA> renders/<tagB>   # two captures of one sheet: are they the same?
    $PY -I tools/metrics.py sheet renders/<tag>                     # every shot's stats -> sheet_metrics.json
    $PY -I tools/metrics.py refs renders/<tag> reference/regions/R1_photo_map.json   # shots vs reference photos
    $PY -I tools/metrics.py topdown pax renders/<tag> [--ab 8]    # WORKPLAN 4.7 gate on forest nadir shots (+ A/B pairs)

Crops are fractions of the image (0..1: left, top, right, bottom). --gsd is metres per pixel at the crop (for
nadir shots it's known; for oblique views give the value at the region of interest or leave it out, and the
spectrum is reported in pixels instead of metres).

Reported (all on 8-bit sRGB, the same convention as the GOALS.md anchors):
  lum        Rec.709 luma percentiles p5/p50/p95 (0..255)
  mean_rgb   mean sRGB colour; rg, bg = mean R / mean G, mean B / mean G
  spectrum   share of luma variance per feature-size band (radially averaged power spectrum, Hann window),
             bands in metres if --gsd is given, else pixels. Exposure-independent; blur moves energy to big sizes.
  hf         share of variance at features smaller than 2 m (or 4 px): the sharpness number
  edges      share of pixels whose Sobel gradient exceeds 8% of the crop's p95-p5 luma range
  forest     (--forest, top-down canopy only) gap fraction (pixels darker than 0.6 x median luma), autocorrelation
             half-length (~ crown radius), ACF ripple (evenly spaced same-size crowns: the "polka dot" look),
             dominant feature size 2-30 m. See forest() for definitions.
  class      (--class veg|ground) the same colour numbers over one material only, so framing, sky, clouds and
             exposure don't decide them: veg = foliage pixels (G the largest channel, not sky/cloud, not black);
             ground = everything below the sky that isn't cloud or airframe. Gives share (of the crop), rg, bg,
             sat (mean chroma / luma) and contrast (p95/p5 luma within the class).
compare prints both and the differences (ratios as render/ref - 1, percentiles as differences).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

ROOT = Path(__file__).resolve().parents[1]
BANDS_M = [0.25, 0.5, 1, 2, 4, 8, 16, 32, 64]
BANDS_PX = [2, 4, 8, 16, 32, 64, 128]


def load(path: str | Path, crop: str | None = None) -> np.ndarray:
    a = np.asarray(Image.open(path).convert("RGB"), np.float32)
    if crop:
        x0, y0, x1, y1 = (float(v) for v in crop.split(","))
        h, w = a.shape[:2]
        a = a[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)]
    return a


def luma(a: np.ndarray) -> np.ndarray:
    return a[..., 0] * 0.2126 + a[..., 1] * 0.7152 + a[..., 2] * 0.0722


def spectrum(y: np.ndarray, gsd: float | None) -> tuple[dict, float]:
    """Share of variance per feature-size band, and the share below 2 m (or 4 px)."""
    h, w = y.shape
    y = y - y.mean()
    win = np.outer(np.hanning(h), np.hanning(w))
    p = np.abs(np.fft.fft2(y * win)) ** 2
    fy, fx = np.fft.fftfreq(h)[:, None], np.fft.fftfreq(w)[None, :]
    f = np.hypot(fx, fy)                                  # cycles per pixel
    p[0, 0] = 0
    size_px = np.where(f > 0, 1 / np.maximum(f, 1e-9), np.inf)   # feature size = one period, pixels
    size = size_px * gsd if gsd else size_px
    edges = BANDS_M if gsd else BANDS_PX
    total = p.sum() or 1.0
    out = {}
    lo = 0.0
    for e in edges + [math.inf]:
        m = (size >= lo) & (size < e) & (size_px >= 2)
        if lo == 0.0:
            label = f"<{e:g}"
        elif e == math.inf:
            label = f">={lo:g}"
        else:
            label = f"{lo:g}-{e:g}"
        out[label + ("m" if gsd else "px")] = round(float(p[m].sum() / total), 4)
        lo = e
    hf = float(p[(size < (2.0 if gsd else 4.0)) & (size_px >= 2)].sum() / total)
    return out, round(hf, 4)


def forest(y: np.ndarray, gsd: float) -> dict:
    """Top-down canopy texture without segmenting crowns (luma watershed on 0.3 m NAIP splits crowns into
    leaf clumps). gap_fraction: pixels darker than 0.6 x median (shadowed gaps between crowns).
    acf_half_m: lag where the radially averaged autocorrelation of luma first falls to 0.5 (~ crown radius).
    acf_ripple: highest autocorrelation beyond its first zero crossing (evenly spaced, same-size crowns ring:
    the "polka dot" look; a natural closed canopy stays near 0).
    peak_size_m: feature size (one period) with the most luma variance per octave between 2 and 30 m."""
    med = float(np.median(y))
    gaps = y < 0.6 * med
    z = y - y.mean()
    h, w = z.shape
    f = np.fft.fft2(z, s=(2 * h, 2 * w))
    acf = np.real(np.fft.ifft2(np.abs(f) ** 2))
    acf = np.fft.fftshift(acf)[h - h // 2:h + h // 2, w - w // 2:w + w // 2]
    acf /= acf.max() or 1
    cy, cx = np.array(acf.shape) // 2
    yy, xx = np.indices(acf.shape)
    rr = np.hypot(yy - cy, xx - cx).astype(int)
    prof = np.bincount(rr.ravel(), acf.ravel()) / np.maximum(np.bincount(rr.ravel()), 1)
    prof = prof[: min(cy, cx)]
    half = int(np.argmax(prof < 0.5)) if (prof < 0.5).any() else len(prof)
    zero = int(np.argmax(prof < 0)) if (prof < 0).any() else len(prof)
    ripple = float(prof[zero:].max()) if zero < len(prof) else 0.0
    # spectrum: variance per octave = P(f) * f integrated in log bins of size
    win = np.outer(np.hanning(h), np.hanning(w))
    p = np.abs(np.fft.fft2(z * win)) ** 2
    fr = np.hypot(np.fft.fftfreq(h)[:, None], np.fft.fftfreq(w)[None, :])
    size = np.where(fr > 0, gsd / np.maximum(fr, 1e-9), np.inf)
    edges = np.geomspace(2, 30, 13)
    per = [p[(size >= lo) & (size < hi)].sum() / math.log2(hi / lo) for lo, hi in zip(edges[:-1], edges[1:])]
    k = int(np.argmax(per))
    return {"gap_fraction": round(float(gaps.mean()), 4), "acf_half_m": round(half * gsd, 2),
            "acf_ripple": round(ripple, 3), "peak_size_m": round(float(math.sqrt(edges[k] * edges[k + 1])), 1)}


def _disk(p: float) -> np.ndarray:
    r = int(math.ceil(p))
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    return (xx * xx + yy * yy) <= p * p + 0.5


def crown_sizes(y: np.ndarray, gsd: float, mask: np.ndarray | None = None, rmax: float = 12.0) -> dict:
    """Crown radius distribution by granulometry (WORKPLAN 4.7): grey openings of luma with discs of growing radius;
    the luma a disc of radius r removes belongs to bright features (sunlit crowns) narrower than r. The radii at which
    25 / 50 / 75 % of what the largest disc removes is gone are the quartiles of crown radius, weighted by area. No
    segmentation, so it doesn't split 0.3 m NAIP crowns into leaf clumps the way the luma watershed did.
    Works at >= 0.5 m per pixel (finer images are block-averaged), inside `mask` when given."""
    f = max(1, int(0.5 / gsd))
    if f > 1:
        h, w = y.shape[0] // f * f, y.shape[1] // f * f
        y = y[:h, :w].reshape(h // f, f, w // f, f).mean((1, 3))
        if mask is not None:
            mask = mask[:h, :w].reshape(h // f, f, w // f, f).mean((1, 3)) > 0.5
    g = gsd * f
    m = mask if mask is not None else np.ones_like(y, bool)
    rs = np.arange(0.5, rmax + 0.01, 0.5)
    base = float(y[m].sum())
    vols = np.array([float(ndi.grey_opening(y, footprint=_disk(r / g))[m].sum()) if r / g >= 0.7 else base for r in rs])
    span = base - vols[-1]
    if span <= 0:
        return {}
    lost = np.maximum.accumulate((base - vols) / span)
    q = [float(np.interp(v, lost, rs)) for v in (0.25, 0.5, 0.75)]
    return {"crown_r_p25": round(q[0], 2), "crown_r_m": round(q[1], 2), "crown_r_p75": round(q[2], 2)}


def class_mask(a: np.ndarray, cls: str) -> np.ndarray:
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    y = luma(a)
    mx, mn = a.max(-1), a.min(-1)
    sat = (mx - mn) / np.maximum(mx, 1)
    sky = (b > r * 1.08) & (b >= g) & (y > 90)           # blue, bright
    cloud = (sat < 0.12) & (y > 170)                       # grey-white, bright
    if cls == "veg":
        # olive conifer needles sit right at G = R (Boulder ponderosa): allow a little red, but keep well above blue
        return (g >= 0.94 * r) & (g >= 1.05 * b) & (y > 8) & (y < 245) & ~sky & ~cloud & (sat > 0.08)
    if cls == "ground":
        m = ~sky & ~cloud & (y > 4)
        return ndi.binary_opening(m, iterations=2)
    raise ValueError(cls)


def class_stats(a: np.ndarray, cls: str) -> dict:
    m = class_mask(a, cls)
    if m.sum() < 500:
        return {"cls": cls, "share": round(float(m.mean()), 4)}
    px = a[m]
    y = luma(px[None])[0]
    mean = px.mean(0)
    chroma = (px.max(-1) - px.min(-1)).mean()
    p5, p95 = np.percentile(y, [5, 95])
    return {"cls": cls, "share": round(float(m.mean()), 4), "rg": round(float(mean[0] / mean[1]), 3),
            "bg": round(float(mean[2] / mean[1]), 3), "sat": round(float(chroma / max(y.mean(), 1)), 3),
            "contrast": round(float(p95 / max(p5, 1)), 2)}


def stats(a: np.ndarray, gsd: float | None = None, is_forest: bool = False, cls: str | None = None) -> dict:
    y = luma(a)
    m = a.reshape(-1, 3).mean(0)
    g = np.hypot(ndi.sobel(y, 0), ndi.sobel(y, 1)) / 8.0
    p5, p50, p95 = np.percentile(y, [5, 50, 95])
    spec, hf = spectrum(y, gsd)
    out = {"size": [a.shape[1], a.shape[0]], "gsd_m": gsd,
           "lum": [round(float(v), 1) for v in (p5, p50, p95)],
           "mean_rgb": [round(float(v), 1) for v in m],
           "rg": round(float(m[0] / max(m[1], 1e-6)), 3), "bg": round(float(m[2] / max(m[1], 1e-6)), 3),
           "spectrum": spec, "hf": hf,
           "edges": round(float((g > 0.08 * max(p95 - p5, 1.0)).mean()), 4)}
    if is_forest and gsd:
        out["forest"] = forest(y, gsd)
    if cls:
        out["class"] = class_stats(a, cls)
    return out


def diff(r: dict, f: dict) -> dict:
    rel = lambda a, b: round(a / b - 1, 3) if b else None
    d = {"lum": [round(x - y, 1) for x, y in zip(r["lum"], f["lum"])],
         "rg": round(r["rg"] - f["rg"], 3), "bg": round(r["bg"] - f["bg"], 3),
         "hf_rel": rel(r["hf"], f["hf"]), "edges_rel": rel(r["edges"], f["edges"]),
         "spectrum": {k: round(r["spectrum"].get(k, 0) - v, 4) for k, v in f["spectrum"].items()}}
    if "forest" in r and "forest" in f:
        d["forest"] = {"gap_fraction": round(r["forest"]["gap_fraction"] - f["forest"]["gap_fraction"], 4),
                       "acf_half_rel": rel(r["forest"]["acf_half_m"], f["forest"]["acf_half_m"]),
                       "acf_ripple": round(r["forest"]["acf_ripple"] - f["forest"]["acf_ripple"], 3),
                       "peak_size_rel": rel(r["forest"]["peak_size_m"], f["forest"]["peak_size_m"])}
    if "rg" in r.get("class", {}) and "rg" in f.get("class", {}):
        rc, fc = r["class"], f["class"]
        d["class"] = {k: rel(rc[k], fc[k]) for k in ("rg", "bg", "sat", "contrast")}
    return d


# ------------------------------------------------------------------ ortho reference for nadir shots
def _photo_of(world: str, L: int, p: Path):
    """The original of a colour tile that the features stage edited (cars, desert shrubs taken out), if any: the
    reference is the photo, never our edit of it."""
    from rb.features import _orig_of
    try:
        return _orig_of(world, L, p)
    except Exception:
        return None


def ortho(world: str, x: float, y: float, w_m: float, h_m: float, size: tuple[int, int]) -> np.ndarray:
    """The baked colour imagery (dehazed NAIP) over a w_m x h_m rectangle centred on (x, y), north up,
    resampled to `size` pixels from the finest level that covers it."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import region
    wdir = region.region_dir(world)
    meta = region.load(world)
    idx = meta["layers"]["colour"]["tiles"]
    half = meta["root"] / 2
    levels = sorted((int(k) for k in idx), reverse=True)
    for L in levels:
        S = meta["root"] / 2 ** L
        px = S / 256
        i0, i1 = math.floor((x - w_m / 2 + half) / S), math.floor((x + w_m / 2 + half) / S)
        j0, j1 = math.floor((y - h_m / 2 + half) / S), math.floor((y + h_m / 2 + half) / S)
        keys = [f"{i}_{j}" for j in range(j0, j1 + 1) for i in range(i0, i1 + 1)]
        if not all(k in idx[str(L)] for k in keys):
            continue
        mos = np.zeros(((j1 - j0 + 1) * 256, (i1 - i0 + 1) * 256, 3), np.uint8)
        for j in range(j0, j1 + 1):
            for i in range(i0, i1 + 1):
                ct = region.colour_tile(wdir, L, f"{i}_{j}")
                o = _photo_of(world, L, ct)                 # the photo as baked, not the features stage's edits
                t = np.asarray(Image.open(o or ct).convert("RGB"))[1:-1, 1:-1]
                r0, c0 = (j1 - j) * 256, (i - i0) * 256
                mos[r0:r0 + 256, c0:c0 + 256] = t
        ox, oy = -half + i0 * S, -half + (j1 + 1) * S          # world x of column 0 edge, y of row 0 edge
        c0, r0 = (x - w_m / 2 - ox) / px, (oy - (y + h_m / 2)) / px
        c1, r1 = c0 + w_m / px, r0 + h_m / px
        img = Image.fromarray(mos).resize(size, Image.Resampling.LANCZOS, box=(c0, r0, c1, r1))
        return np.asarray(img, np.float32), L, px
    raise SystemExit(f"no colour level covers ({x:.0f}, {y:.0f})")


def nadir_ref(world: str, tag: Path, shot: str):
    rec = json.loads((tag / "shots.json").read_text())["shots"][shot]
    h = rec["pos"][2] - rec["lookGround"]
    w_m = 2 * h * math.tan(math.radians(rec["hfov"]) / 2)
    W, H = rec["size"]
    a, L, px = ortho(world, rec["look"][0], rec["look"][1], w_m, w_m * H / W, (W, H))
    dst = tag / f"{shot}_ortho.png"
    Image.fromarray(a.astype(np.uint8)).save(dst)
    return dst, w_m / W, L, px


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("stats"); s.add_argument("img"); s.add_argument("--crop"); s.add_argument("--gsd", type=float); s.add_argument("--forest", action="store_true"); s.add_argument("--class", dest="cls")
    c = sub.add_parser("compare"); c.add_argument("render"); c.add_argument("ref"); c.add_argument("--crop"); c.add_argument("--crop-ref")
    c.add_argument("--gsd", type=float); c.add_argument("--gsd-ref", type=float); c.add_argument("--forest", action="store_true"); c.add_argument("--class", dest="cls")
    o = sub.add_parser("ortho"); o.add_argument("world"); o.add_argument("tag"); o.add_argument("shot")
    n = sub.add_parser("nadir"); n.add_argument("world"); n.add_argument("tag"); n.add_argument("--crop", default="0.1,0.1,0.9,0.9")
    rp = sub.add_parser("repeat"); rp.add_argument("a"); rp.add_argument("b")
    sh = sub.add_parser("sheet"); sh.add_argument("tag")
    rf = sub.add_parser("refs"); rf.add_argument("tag"); rf.add_argument("map")
    td = sub.add_parser("topdown"); td.add_argument("world"); td.add_argument("tag"); td.add_argument("--ab", type=int, default=0)
    bd = sub.add_parser("buildings"); bd.add_argument("world"); bd.add_argument("tag"); bd.add_argument("--ab", type=int, default=0)
    a = ap.parse_args()
    if a.cmd == "stats":
        print(json.dumps(stats(load(a.img, a.crop), a.gsd, a.forest, a.cls)))
    elif a.cmd == "compare":
        r = stats(load(a.render, a.crop), a.gsd, a.forest, a.cls)
        f = stats(load(a.ref, a.crop_ref or a.crop), a.gsd_ref or a.gsd, a.forest, a.cls)
        print(json.dumps({"render": r, "ref": f, "diff": diff(r, f)}, indent=1))
    elif a.cmd == "ortho":
        dst, gsd, L, px = nadir_ref(a.world, Path(a.tag), a.shot)
        print(f"{dst} (render gsd {gsd:.3f} m, imagery level {L} at {px:.3f} m)")
    elif a.cmd == "sheet":
        tag = Path(a.tag)
        shots = json.loads((tag / "shots.json").read_text())["shots"]
        out = {}
        for k, rec in shots.items():
            gsd = None
            if rec.get("kind") == "nadir":
                gsd = 2 * (rec["pos"][2] - rec["lookGround"]) * math.tan(math.radians(rec["hfov"]) / 2) / rec["size"][0]
            out[k] = stats(load(tag / f"{k}.png"), gsd, rec.get("kind") == "nadir" and k.startswith("forest"))
        (tag / "sheet_metrics.json").write_text(json.dumps(out, indent=1))
        for k, v in out.items():
            print(f"{k:18s} lum {v['lum']}  rg {v['rg']}  bg {v['bg']}  hf {v['hf']}  edges {v['edges']}")
    elif a.cmd == "topdown":
        topdown(a.world, Path(a.tag), a.ab)
    elif a.cmd == "buildings":
        buildings(a.world, Path(a.tag), a.ab)
    elif a.cmd == "refs":
        refs(Path(a.tag), Path(a.map))
    elif a.cmd == "repeat":
        print(json.dumps(repeat(Path(a.a), Path(a.b)), indent=1))
    elif a.cmd == "nadir":
        tag = Path(a.tag)
        shots = json.loads((tag / "shots.json").read_text())["shots"]
        out = {}
        for k, rec in shots.items():
            if rec.get("kind") != "nadir":
                continue
            dst, gsd, L, px = nadir_ref(a.world, tag, k)
            fr = k.startswith("forest")
            r = stats(load(tag / f"{k}.png", a.crop), gsd, fr)
            f = stats(load(dst, a.crop), gsd, fr)
            out[k] = {"imagery": {"level": L, "px_m": round(px, 3)}, "render": r, "ref": f, "diff": diff(r, f)}
        (tag / "nadir_metrics.json").write_text(json.dumps(out, indent=1))
        print(json.dumps({k: {"imagery": v["imagery"], "diff": v["diff"]} for k, v in out.items()}, indent=1))


TOPDOWN_TOL = {"gap_fraction": 0.05, "crown_r_rel": 0.20, "rg": 0.05}   # WORKPLAN 4.7 "Done when"
ROOF_DE_TOL = 5.0                                                       # WORKPLAN 5B.5 "Done when"


def _lab(rgb: np.ndarray) -> np.ndarray:
    """sRGB 0-255 (..., 3) to CIE L*a*b* (D65)."""
    c = rgb / 255.0
    c = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    M = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]])
    xyz = c @ M.T / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


def buildings(world: str, tag: Path, ab: int = 0, seed: int = 53) -> dict:
    """WORKPLAN 5B.5 on the building nadir shots (suburb_top_*, dense_top_*, base_*): each roof's mean colour in
    the render against the ortho, CIE76 Delta E after one luma gain per shot (exposure is a camera setting). Roofs
    are the region's building records, projected at eave height through the shot camera for the render and
    flat for the ortho, intersected and shrunk 1.5 m; roofs under 30 px are skipped. With ab > 0, also cuts
    that many unlabelled render/photo pairs per shot around buildings into <tag>/ab/ (ab.html)."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import region
    import bldg
    from PIL import ImageDraw
    shots = json.loads((tag / "shots.json").read_text())["shots"]
    meta = region.load(world)
    half, S9 = meta["root"] / 2, meta["root"] / 2 ** 9
    out, pairs = {}, []
    rng = np.random.default_rng(seed)
    for k, rec in shots.items():
        if rec.get("kind") != "nadir" or k.startswith("forest"):
            continue
        dst, gsd, L, px = nadir_ref(world, tag, k)
        r_img, f_img = load(tag / f"{k}.png"), load(dst)
        W, H = rec["size"]
        cx, cy = rec["look"][0], rec["look"][1]
        cam = rec["pos"]
        g0 = rec["lookGround"]
        x0, y1 = cx - W * gsd / 2, cy + H * gsd / 2
        recs = []
        for i in range(math.floor((x0 + half) / S9) - 1, math.floor((x0 + W * gsd + half) / S9) + 2):
            for j in range(math.floor((y1 - H * gsd + half) / S9) - 1, math.floor((y1 + half) / S9) + 2):
                f = region.region_dir(world) / "b" / f"{i}_{j}.json"
                if f.exists():
                    recs += json.loads(f.read_text())["b"]
        gain = float(np.median(luma(f_img)) / max(np.median(luma(r_img)), 1))
        rl, fl = _lab(np.clip(r_img * gain, 0, 255)), _lab(f_img)
        des, draped, ids = [], [], np.zeros((H, W), np.int32)
        for n, b in enumerate(recs):
            inf = bldg.rec_info(b)
            ring = inf["ring"]
            if len(ring) < 3:
                continue
            z = inf["eave"]
            k_ = (cam[2] - g0) / max(cam[2] - g0 - z, 1.0)
            pr = [((cam[0] + (x - cam[0]) * k_ - x0) / gsd, (y1 - (cam[1] + (y - cam[1]) * k_)) / gsd) for x, y in ring]
            po = [((x - x0) / gsd, (y1 - y) / gsd) for x, y in ring]
            if max(p[0] for p in po) < 0 or min(p[0] for p in po) > W or max(p[1] for p in po) < 0 or min(p[1] for p in po) > H:
                continue
            ma, mb = Image.new("L", (W, H), 0), Image.new("L", (W, H), 0)
            ImageDraw.Draw(ma).polygon(pr, fill=255)
            ImageDraw.Draw(mb).polygon(po, fill=255)
            m = (np.asarray(ma) > 0) & (np.asarray(mb) > 0)
            m = ndi.binary_erosion(m, iterations=max(1, int(round(1.5 / gsd))))
            if m.sum() < 30:
                continue
            ids[m] = n + 1
            d = float(np.linalg.norm(rl[m].mean(0) - fl[m].mean(0)))
            des.append(d)
            draped.append(inf["ridge"] <= 25)
        if not des:
            out[k] = {"note": "no roofs in frame"}
            continue
        des_a, dr = np.array(des), np.array(draped)
        row = {"gsd_m": round(gsd, 3), "roofs": len(des), "gain": round(gain, 3),
               "de_median": round(float(np.median(des_a)), 2), "de_p90": round(float(np.percentile(des_a, 90)), 2),
               "de_median_draped": round(float(np.median(des_a[dr])), 2) if dr.any() else None,
               "de_median_tall": round(float(np.median(des_a[~dr])), 2) if (~dr).any() else None}
        row["pass"] = row["de_median"] < ROOF_DE_TOL
        out[k] = row
        if ab:
            Sz = min(256, min(H, W) // 2)
            built = ndi.uniform_filter((ids > 0).astype(np.float32), Sz)
            ys, xs = np.nonzero(built[Sz // 2:-Sz // 2, Sz // 2:-Sz // 2] > 0.15)
            for _ in range(ab if len(ys) else 0):
                i = int(rng.integers(len(ys)))
                yy, xx = ys[i], xs[i]
                rimg = np.clip(r_img * gain, 0, 255)
                pairs.append({"shot": k, "box": [int(xx), int(yy), Sz], "photo_first": bool(rng.integers(2)),
                              "crops": [rimg[yy:yy + Sz, xx:xx + Sz], f_img[yy:yy + Sz, xx:xx + Sz]]})
    if pairs:
        d = tag / "ab"
        d.mkdir(exist_ok=True)
        order = rng.permutation(len(pairs))
        key = []
        for j, pi in enumerate(order):
            p = pairs[pi]
            rend, phot = p.pop("crops")
            first, second = (phot, rend) if p["photo_first"] else (rend, phot)
            Image.fromarray(first.astype(np.uint8)).save(d / f"{j:02d}_a.png")
            Image.fromarray(second.astype(np.uint8)).save(d / f"{j:02d}_b.png")
            key.append({"id": f"{j:02d}", "photo": "a" if p["photo_first"] else "b", "shot": p["shot"], "box": p["box"]})
        (d / "key.json").write_text(json.dumps({"world": world, "tag": tag.name, "pairs": key}, indent=1))
        print(f"{len(pairs)} blind pairs -> {d} (open /ab.html?tag={tag.name})")
    (tag / "buildings_metrics.json").write_text(json.dumps(out, indent=1))
    for k, v in out.items():
        print(k, json.dumps(v))
    return out


DRY_PLANT = 0.8           # a plant (or its shadow) is darker than 0.8 x the 15 m median of the open ground around it


def topdown_dry(world: str, tag: Path, k: str) -> dict:
    """4.7's criteria for open shrubland (WORKPLAN 6B.3; shots named dry_*): there is no closed canopy to measure gaps
    in, so the same three numbers are taken on the plants seen against bright soil, over open ground (15 m median
    luma >= 0.7 x the frame's: canals, asphalt and building shade left out). cover: share of pixels darker than
    DRY_PLANT x their 15 m median (plants with their shadows, as in the photo; tolerance as gap fraction); plant radius:
    crown_sizes on the inverted luma (dark features), tolerance as crown radius; R/G of the plant pixels."""
    dst, gsd, L, px = nadir_ref(world, tag, k)
    r_img, f_img = load(tag / f"{k}.png"), load(dst)
    row = {"gsd_m": round(gsd, 3)}
    w = max(3, int(round(15.0 / gsd)))
    yf = luma(f_img)
    medf = ndi.median_filter(yf[::4, ::4], size=max(3, w // 4))
    medf = np.kron(medf, np.ones((4, 4)))[:yf.shape[0], :yf.shape[1]]
    m = class_mask(f_img, "ground") & (medf >= 0.7 * np.median(yf))
    row["open_share"] = round(float(m.mean()), 3)
    for name, a in (("render", r_img), ("photo", f_img)):
        y = luma(a)
        med = ndi.median_filter(y[::4, ::4], size=max(3, w // 4))
        med = np.kron(med, np.ones((4, 4)))[:y.shape[0], :y.shape[1]]
        plant = (y < DRY_PLANT * med) & m
        mean = a[plant].mean(0)
        row[name] = {"gap_fraction": round(float(plant[m].mean()), 4),
                     **crown_sizes(255.0 - y, gsd, m, rmax=8.0), "rg": round(float(mean[0] / mean[1]), 3),
                     "bg": round(float(mean[2] / mean[1]), 3), "lum_plant": round(float(y[plant].mean()), 1),
                     "lum_open": round(float(np.median(y[m])), 1)}
    R, F = row["render"], row["photo"]
    checks = {"gap_fraction": R["gap_fraction"] - F["gap_fraction"],
              "crown_r_rel": R["crown_r_m"] / F["crown_r_m"] - 1 if F.get("crown_r_m") and R.get("crown_r_m") else None,
              "rg": R["rg"] - F["rg"]}
    row["checks"] = {c: {"diff": None if d is None else round(d, 3), "tol": TOPDOWN_TOL[c],
                         "pass": d is not None and abs(d) <= TOPDOWN_TOL[c]} for c, d in checks.items()}
    row["pass"] = all(v["pass"] for v in row["checks"].values())
    return row


def topdown(world: str, tag: Path, ab: int = 0, seed: int = 47) -> dict:
    """WORKPLAN 4.7 on every forest nadir shot of a sheet: the render against the ortho at the same scale, over the
    photo's forest only (foliage pixels of the ortho, opened and shrunk by 3 m so stand edges and gaps between
    stands don't count). gap fraction (pixels darker than 0.6 x that image's median luma, within the forest), crown
    radius median (crown_sizes), R/G of the forest's mean colour. Each passes within TOPDOWN_TOL. With ab > 0, also
    cuts that many unlabelled render/photo pairs per shot into <tag>/ab/ for the blind test (ab.html)."""
    shots = json.loads((tag / "shots.json").read_text())["shots"]
    out, pairs = {}, []
    rng = np.random.default_rng(seed)
    for k, rec in shots.items():
        if rec.get("kind") == "nadir" and k.startswith("dry"):
            out[k] = topdown_dry(world, tag, k)
            continue
        if rec.get("kind") != "nadir" or not k.startswith("forest"):
            continue
        dst, gsd, L, px = nadir_ref(world, tag, k)
        r_img, f_img = load(tag / f"{k}.png"), load(dst)
        # classify at stand scale (1.5 m box): pixel-level needles and crown shadows speckle the mask, and the
        # erosion below then dissolves a closed conifer stand
        kb = max(1, int(round(1.5 / gsd)))
        m = class_mask(ndi.uniform_filter(f_img.astype(np.float32), size=(kb, kb, 1)), "veg")
        m = ndi.binary_opening(m, iterations=2)
        m = ndi.binary_erosion(m, iterations=max(1, int(round(3.0 / gsd))))
        row = {"gsd_m": round(gsd, 3), "forest_share": round(float(m.mean()), 3)}
        if m.mean() < 0.05:
            row["note"] = "too little forest in frame"
            out[k] = row
            continue
        for name, a in (("render", r_img), ("photo", f_img)):
            y = luma(a)
            med = float(np.median(y[m]))
            mean = a[m].mean(0)
            # crown-to-crown colour spread (diagnostic): chromaticity g / (r + g + b) averaged over ~3 m, its SD
            # over the forest. Yellow-green and dark crowns side by side read as a scatter of separate trees.
            sig = 1.5 / gsd
            ch = ndi.gaussian_filter(a[..., 1], sig) / np.maximum(ndi.gaussian_filter(a.sum(-1), sig), 1)
            row[name] = {"gap_fraction": round(float((y[m] < 0.6 * med).mean()), 4), **crown_sizes(y, gsd, m),
                         "rg": round(float(mean[0] / mean[1]), 3), "lum_p50": round(med, 1),
                         "lum_p95": round(float(np.percentile(y[m], 95)), 1), "chroma_sd_3m": round(float(ch[m].std()), 4),
                         # crown-to-crown brightness spread: luma over ~3 m, coefficient of variation in the forest
                         "lum_cv_3m": round(float(ndi.gaussian_filter(y, sig)[m].std() / max(med, 1)), 4),
                         # share of the forest in pale crowns: 3 m luma above 1.35 x the median (the "lollipops")
                         "pale_share": round(float((ndi.gaussian_filter(y, sig)[m] > 1.35 * med).mean()), 4)}
        R, F = row["render"], row["photo"]
        checks = {"gap_fraction": R["gap_fraction"] - F["gap_fraction"],
                  "crown_r_rel": R["crown_r_m"] / F["crown_r_m"] - 1 if F.get("crown_r_m") and R.get("crown_r_m") else None,
                  "rg": R["rg"] - F["rg"]}
        row["checks"] = {c: {"diff": None if d is None else round(d, 3), "tol": TOPDOWN_TOL[c],
                             "pass": d is not None and abs(d) <= TOPDOWN_TOL[c]} for c, d in checks.items()}
        row["pass"] = all(v["pass"] for v in row["checks"].values())
        out[k] = row
        if ab:
            # one gain per shot so the render frame's median luma is the photo's: the sim's exposure is a camera
            # setting, and unequal brightness would decide every pair before the trees are looked at
            gain = float(np.median(luma(f_img)) / max(np.median(luma(r_img)), 1))
            r_img = np.clip(r_img * gain, 0, 255)
            row["ab_gain"] = round(gain, 3)
            S = min(256, min(r_img.shape[:2]) // 2)
            ys, xs = np.nonzero(m[S // 2:-S // 2, S // 2:-S // 2])
            for n in range(ab):
                i = int(rng.integers(len(ys)))
                y0, x0 = ys[i], xs[i]
                pairs.append({"shot": k, "box": [int(x0), int(y0), S], "photo_first": bool(rng.integers(2)),
                              "crops": [r_img[y0:y0 + S, x0:x0 + S], f_img[y0:y0 + S, x0:x0 + S]]})
    if pairs:
        d = tag / "ab"
        d.mkdir(exist_ok=True)
        order = rng.permutation(len(pairs))
        key = []
        for j, pi in enumerate(order):
            p = pairs[pi]
            rend, phot = p.pop("crops")
            first, second = (phot, rend) if p["photo_first"] else (rend, phot)
            Image.fromarray(first.astype(np.uint8)).save(d / f"{j:02d}_a.png")
            Image.fromarray(second.astype(np.uint8)).save(d / f"{j:02d}_b.png")
            key.append({"id": f"{j:02d}", "photo": "a" if p["photo_first"] else "b", "shot": p["shot"], "box": p["box"]})
        (d / "key.json").write_text(json.dumps({"world": world, "tag": tag.name, "pairs": key}, indent=1))
    (tag / "topdown.json").write_text(json.dumps(out, indent=1))
    for k, v in out.items():
        if "checks" not in v:
            print(f"{k:18s} {v.get('note')}")
            continue
        cs = "  ".join(f"{c} {x['diff']:+.3f} {'ok' if x['pass'] else 'FAIL'}" for c, x in v["checks"].items() if x["diff"] is not None)
        print(f"{k:18s} {'PASS' if v['pass'] else 'fail'}  {cs}   (crown r render {v['render'].get('crown_r_m')} m, photo {v['photo'].get('crown_r_m')} m)")
    if pairs:
        print(f"{len(pairs)} blind pairs -> {tag / 'ab'} (open /ab.html?tag={tag.name})")
    return out


def repeat(a: Path, b: Path) -> dict:
    """Two captures of the same sheet: share of differing pixels, and the largest change in any metric
    (luma percentiles relative to their value, ratios absolute, hf/edges relative)."""
    out, worst = {}, 0.0
    for f in sorted(a.glob("*.png")):
        if f.stem.endswith("_ortho") or not (b / f.name).exists():
            continue
        x, y = load(f), load(b / f.name)
        d = np.abs(x - y).max(-1)
        sx, sy = stats(x, 0.5, False), stats(y, 0.5, False)
        ch = max([abs(p - q) / max(q, 1) for p, q in zip(sx["lum"], sy["lum"])] +
                 [abs(sx["rg"] - sy["rg"]), abs(sx["bg"] - sy["bg"]),
                  abs(sx["hf"] / max(sy["hf"], 1e-9) - 1), abs(sx["edges"] / max(sy["edges"], 1e-9) - 1)])
        worst = max(worst, ch)
        out[f.stem] = {"identical": bool((d == 0).all()), "px_diff": round(float((d > 0).mean()), 5),
                       "px_diff8": round(float((d > 8).mean()), 5), "max_metric_change": round(ch, 4)}
    return {"shots": out, "identical": sum(v["identical"] for v in out.values()), "of": len(out), "worst_metric_change": round(worst, 4)}




# ------------------------------------------------------------------ shots vs reference photos
def refs(tag: Path, map_path: Path) -> dict:
    """Each shot's material stats against its photos. A number is OUT when the render falls outside the photos'
    range widened by half that range (or by 5% when there is one photo): the photos' own spread is the tolerance."""
    m = json.loads(map_path.read_text())
    photos = map_path.parent / "photos"
    load_small = lambda f, crop: load_resized(f, crop)
    out, lines = {}, []
    for shot, spec in m.items():
        if shot.startswith("_") or not (tag / f"{shot}.png").exists():
            continue
        crop = spec.get("crop")
        r_img = load_small(tag / f"{shot}.png", crop)
        f_imgs = {n: load_small(next(photos.glob(n + ".*")), crop) for n in spec["refs"]}
        row = {"render": {}, "refs": {}, "out": []}
        r_l = np.percentile(luma(r_img), [5, 50, 95])
        row["render"]["lum"] = [round(float(v), 1) for v in r_l]
        for n, im in f_imgs.items():
            row["refs"].setdefault(n, {})["lum"] = [round(float(v), 1) for v in np.percentile(luma(im), [5, 50, 95])]
        for c in spec["classes"]:
            rc = class_stats(r_img, c); row["render"][c] = rc
            fc = {n: class_stats(im, c) for n, im in f_imgs.items()}
            for n, v in fc.items():
                row["refs"][n][c] = v
            for k in ("rg", "bg", "sat", "contrast"):
                vals = [v[k] for v in fc.values() if k in v]
                if k not in rc or not vals:
                    continue
                lo, hi = min(vals), max(vals)
                pad = max((hi - lo) / 2, 0.05 * (lo + hi) / 2)
                verdict = "ok" if lo - pad <= rc[k] <= hi + pad else ("LOW" if rc[k] < lo - pad else "HIGH")
                if verdict != "ok":
                    row["out"].append(f"{c}.{k} {verdict}")
                lines.append(f"{shot:18s} {c:6s} {k:8s} render {rc[k]:7.3f}   photos {lo:7.3f}..{hi:7.3f}   {verdict}")
        out[shot] = row
    (tag / "refs_metrics.json").write_text(json.dumps(out, indent=1))
    print("\n".join(lines))
    print(f"-> {tag / 'refs_metrics.json'}")
    return out


def load_resized(path: Path, crop: str | None, width: int = 1280) -> np.ndarray:
    """Photos come at many sizes; measure everything at the render's width so 'contrast' and masks agree."""
    im = Image.open(path).convert("RGB")
    if im.width != width:
        im = im.resize((width, round(im.height * width / im.width)), Image.LANCZOS)
    a = np.asarray(im, np.float32)
    if crop:
        x0, y0, x1, y1 = (float(v) for v in crop.split(","))
        h, w = a.shape[:2]
        a = a[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)]
    return a


if __name__ == "__main__":
    main()
