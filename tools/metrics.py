"""Image metrics for render-vs-reference checks (WORKPLAN.md 0.2).

    PY=tools/.venv/bin/python
    $PY -I tools/metrics.py stats IMG [--crop x0,y0,x1,y1] [--gsd M] [--forest]
    $PY -I tools/metrics.py compare RENDER REF [--crop ...] [--crop-ref ...] [--gsd M] [--gsd-ref M] [--forest] [--class veg|ground]
    $PY -I tools/metrics.py ortho knhk renders/<tag> <shot>       # NAIP crop matching a nadir shot -> <shot>_ortho.png
    $PY -I tools/metrics.py nadir knhk renders/<tag>              # ortho + compare for every nadir shot of a sheet
    $PY -I tools/metrics.py repeat renders/<tagA> renders/<tagB>   # two captures of one sheet: are they the same?
    $PY -I tools/metrics.py sheet renders/<tag>                     # every shot's stats -> sheet_metrics.json
    $PY -I tools/metrics.py refs renders/<tag> reference/regions/R1_photo_map.json   # shots vs reference photos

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


def class_mask(a: np.ndarray, cls: str) -> np.ndarray:
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    y = luma(a)
    mx, mn = a.max(-1), a.min(-1)
    sat = (mx - mn) / np.maximum(mx, 1)
    sky = (b > r * 1.08) & (b >= g) & (y > 90)           # blue, bright
    cloud = (sat < 0.12) & (y > 170)                       # grey-white, bright
    if cls == "veg":
        return (g >= r) & (g >= b) & (y > 8) & (y < 245) & ~sky & ~cloud & (sat > 0.08)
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
                t = np.asarray(Image.open(region.colour_tile(wdir, L, f"{i}_{j}")).convert("RGB"))[1:-1, 1:-1]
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
