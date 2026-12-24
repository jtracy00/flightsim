"""Stage runner (WORKPLAN 2.10): plan -> fetch -> bake -> verify, resumable.

    tools/.venv/bin/python -I tools/region.py build <slug> [--stages a,b] [--force a,b]

Each stage's completion is recorded in cache/builds/<slug>/state.json; a re-run skips finished stages. Inside
a stage, fetches resume from the shared source cache and bakes overwrite their own outputs, so killing a build
at any point and re-running it gives the same region.
"""
from __future__ import annotations

import json
import sys
import threading
import time
import traceback
from pathlib import Path

import numpy as np

from . import discover, elevation, imagery, surround, timing
from .spec import ROOT, ROOT_DIR, Region

sys.path.insert(0, str(ROOT_DIR / "tools"))


def state_path(slug: str) -> Path:
    return discover.builds_dir(slug) / "state.json"


def load_state(slug: str) -> dict:
    p = state_path(slug)
    return json.loads(p.read_text()) if p.exists() else {}


def save_state(slug: str, st: dict) -> None:
    p = state_path(slug)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(st, indent=1))
    tmp.replace(p)


def height_coding(r: Region) -> tuple[float, float]:
    """u16 height coding for the region: height = (q - offset) * scale. The finest of 1/32, 1/16, 1/8, 1/4 m that
    holds every height of the region and its surroundings (the 160 m ring spans them all); offset 32768 when the
    range fits around zero (pax: unchanged from Phase 1), else centred on the range. 1/32 m covers +-1024 m only:
    Boulder (1,300-4,300 m within 164 km) needs 1/16."""
    p = surround.cache_dir(r.slug) / "height_s160.json"
    if not p.exists():
        return 1 / 32, 32768
    meta = json.loads(p.read_text())
    a = np.memmap(surround.cache_dir(r.slug) / "height_s160.raw", dtype=np.float32, mode="r", shape=(meta["n"], meta["n"]))
    lo, hi = float(np.nanmin(a)), float(np.nanmax(a))
    lo, hi = max(lo, 0.0) - 50, hi + 50                  # the bake clamps below 0 (water surface); margin either side
    for sc in (1 / 32, 1 / 16, 1 / 8, 1 / 4):
        if -32768 * sc <= lo and hi <= 32767 * sc:
            return sc, 32768
        if (hi - lo) <= 65000 * sc:
            return sc, float(32768 - round((lo + hi) / 2 / sc))
    raise SystemExit(f"{r.slug}: heights {lo:.0f}..{hi:.0f} m do not fit a u16 at 1/4 m")


def world(r: Region) -> dict:
    w = r.world()
    w["haze_ring"] = "s10"
    w["height"] = w["height"] + [("region", r.half, elevation.RES)]
    w["height_scale"], w["height_offset"] = height_coding(r)
    return w


# ------------------------------------------------------------------ stages
def st_plan(r: Region) -> dict:
    p = discover.plan(r)
    return {"seconds": p["seconds"], "errors": p["errors"], "estimate": p.get("estimate")}


def st_fetch_elevation(r: Region) -> dict:
    """The surroundings rings and the region's chunks side by side: the 3DEP service answers each request slowly
    (~20-70 s for 16 Mpx) but serves several at once (WORKPLAN 11.0)."""
    from concurrent.futures import ThreadPoolExecutor
    out = {}
    with ThreadPoolExecutor(4) as ex:
        futs = {ring: ex.submit(surround.fetch_ring, r.slug, r.epsg, r.centre, "height", ring, half, res, 3)
                for ring, half, res in sorted(r.world()["height"], key=lambda x: -x[2])}
        futs["region"] = ex.submit(elevation.fetch, r)
        for k, f in futs.items():
            out[k] = f.result()
    return out


_SEL_LOCK = threading.Lock()


def imagery_selection(r: Region) -> dict:
    with _SEL_LOCK:                                # two stages may ask at once
        return _imagery_selection(r)


def _imagery_selection(r: Region) -> dict:
    p = discover.builds_dir(r.slug) / "imagery_selection.json"
    if p.exists():
        import shapely
        d = json.loads(p.read_text())
        for q in d["quads"]:
            q["footprint"] = shapely.Polygon(q["footprint"])
        return d
    cat = imagery.catalog(r)
    imagery.screen(r, cat)
    sel = imagery.choose(r, cat)
    ser = dict(sel, quads=[dict(q, footprint=list(q["footprint"].exterior.coords)) for q in sel["quads"]])
    p.write_text(json.dumps(ser, indent=1))
    return sel


def st_fetch_imagery(r: Region) -> dict:
    sel = imagery_selection(r)
    res = imagery.fetch(r, sel)
    return {"primary_year": sel["primary"], "gsd_m": sel["gsd_m"], "quads": len(sel["quads"]), "cover": sel["cover"], **res}


def _colour_ring(r: Region, ring: str, half: float, res: float) -> dict:
    if res <= 10:                              # the ring next to the region: the region's own flights (2.11)
        # chosen here if the photo stage hasn't yet: they run side by side, and reading the file it had not written
        # left new regions (luke_dev) with other years' photos around them
        sel = imagery_selection(r)
        area: dict[int, float] = {}
        for q in sel["quads"]:
            area[q["year"]] = area.get(q["year"], 0) + q["footprint"].area
        primary = [sel.get("primary")] + sorted((y for y in area if y != sel.get("primary")), key=lambda y: -area[y])
        try:
            return surround.fetch_ring_pc(r, ring, half, res, primary)
        except Exception as e:  # noqa: BLE001
            print(f"colour {ring}: Planetary Computer failed ({e}); USGS service instead", flush=True)
            for x in (".raw", ".json", ".done.json"):       # an earlier ring's records too, or the fallback trusts them
                (surround.cache_dir(r.slug) / f"colour_{ring}{x}").unlink(missing_ok=True)
    return surround.fetch_ring(r.slug, r.epsg, r.centre, "colour", ring, half, res, workers=6)


def st_fetch_surroundings(r: Region) -> dict:
    """The 10 m colour ring, from Planetary Computer (the region's own flights, 2.11): needed by the haze
    calibration and the imagery bake's edge blend."""
    return {ring: _colour_ring(r, ring, half, res) for ring, half, res in r.world()["colour"] if res <= 10}


def st_fetch_far(r: Region) -> dict:
    """The 40 m colour ring (USGS service, ~200 s whatever the region's size: the server answers a few requests
    at a time). Runs in the background from the start of the build; only bake_surroundings waits for it (11.0)."""
    return {ring: _colour_ring(r, ring, half, res) for ring, half, res in r.world()["colour"] if res > 10}


def st_bake_surroundings(r: Region) -> dict:
    """The surroundings' colour tiles (10 m and 40 m rings), around the region's own imagery: pixels of the 10 m
    ring no NAIP quad covers take the 40 m ring first. Levels 5-9 over the region square are the imagery stage's
    composite and are left alone."""
    import webtiles
    t = time.time()
    rings = r.world()["colour"]
    fine = [ring for ring, _, res in rings if res <= 10]
    coarse = [ring for ring, _, res in rings if res > 10]
    for ring in fine:
        meta = json.loads((surround.cache_dir(r.slug) / f"colour_{ring}.json").read_text())
        if meta.get("source", "").startswith("planetary") and coarse:
            surround.fill_gaps(r.slug, ring, coarse[0])
    keep = {str(L): {f"{i}_{j}" for i, j in r.tiles(L)} for L in range(5, imagery.BLOCK_L)}
    from . import truecolour
    true = truecolour.build(r, webtiles.haze_field(world(r)), *truecolour.season(imagery_selection(r)))
    webtiles.tiles(world(r), only="colour", slug=r.slug, keep=keep)
    return {"seconds": round(time.time() - t), "true_colour": true}


def imagery_analysis(r: Region, sel: dict) -> dict:
    """Per-quad gains and tone curves (imagery.analyse), cached per imagery selection."""
    p = discover.builds_dir(r.slug) / "imagery_gains.json"
    names = [q["name"] for q in sel["quads"]]
    if p.exists():
        an = json.loads(p.read_text())
        if an.get("quads") == names and "tone_lut" in an:
            return an
    an = imagery.analyse(r, sel)
    p.write_text(json.dumps(an, indent=1))
    return an


def calibrate_haze(r: Region) -> dict:
    """The haze field (webtiles.haze_field: dark-object offsets per 2.56 km block) is measured on the 10 m
    surroundings ring, whose darkest pixels are shadows averaged with their surroundings: it reads the haze
    2-3x too high (pax: 0.029/0.044/0.042 linear vs 0.012/0.018/0.031 measured at 2.5 m on knhk), and the
    over-correction turns greens blue-grey and crushes shadows. Measure the same 0.5th percentile on the
    region's own imagery at 2.5 m, block by block, and scale the whole field per band by the median ratio, so
    the region and its surroundings share one calibrated field. Idempotent (the ratio is stored in haze.npz)."""
    import webtiles
    w = world(r)
    path = webtiles.cache_dir(w) / "haze.npz"
    hz = webtiles.haze_field(w)
    if path.exists() and "calibration" in np.load(path).files:
        return {"calibration": np.load(path)["calibration"].round(4).tolist(), "cached": True}
    sel = imagery_selection(r)
    an = imagery_analysis(r, sel)
    tone = np.array(an["tone_lut"], np.uint8)
    f = hz["field"]
    blk = hz["block"]
    pix: dict = {}
    for q, cx, cy in imagery.chunks_for(r, sel["quads"]):
        a = imagery.read_chunk(r.epsg, q, cx, cy, 8)
        if a is None:
            continue
        a = np.stack([tone[b][a[..., b]] for b in range(4)], -1)
        from scipy import ndimage
        # footprint edges carry JPEG ringing (near-black pixels just above no-data): keep 20 m away from them
        valid = ndimage.binary_erosion(a[..., :3].max(-1) > 0, iterations=8, border_value=1)
        land = (webtiles.water_mask(a) < 0.3) & (a[..., :3].min(-1) > 0) & valid
        n = a.shape[0]
        xs = cx * imagery.CHUNK_M - r.centre[0] + (np.arange(n) + 0.5) * imagery.COARSE
        ys = (cy + 1) * imagery.CHUNK_M - r.centre[1] - (np.arange(n) + 0.5) * imagery.COARSE
        inside = (np.abs(xs) < r.half)[None, :] & (np.abs(ys) < r.half)[:, None] & land
        bi = np.floor((xs - hz["x0"]) / blk).astype(int)
        bj = np.floor((hz["y1"] - ys) / blk).astype(int)
        for j in np.unique(bj):
            for i in np.unique(bi):
                m = inside & (bj == j)[:, None] & (bi == i)[None, :]
                if m.sum() > 500:
                    pix.setdefault((j, i), []).append(a[..., :3][m][::3])
    ratios = []
    for (j, i), lst in pix.items():
        v = np.concatenate(lst)
        if len(v) < 20000 or not (0 <= j < f.shape[0] and 0 <= i < f.shape[1]):
            continue
        fine = imagery.srgb_to_lin(np.percentile(v, 0.5, axis=0))
        ratios.append(fine / np.maximum(f[j, i], 1e-4))
    if len(ratios) < 3:
        return {"calibration": None, "blocks": len(ratios)}
    k = np.clip(np.median(np.array(ratios), axis=0), 0.2, 1.5).astype(np.float32)
    field = (f * k).astype(np.float32)
    np.savez(path, x0=hz["x0"], y1=hz["y1"], block=hz["block"], field=field, calibration=k)
    print(f"haze calibrated on {len(ratios)} region blocks at 2.5 m: x {k.round(3).tolist()} -> median {np.median(field.reshape(-1, 3), 0).round(4).tolist()}", flush=True)
    return {"calibration": k.round(4).tolist(), "blocks": len(ratios), "median_lin": np.median(field.reshape(-1, 3), 0).round(4).tolist()}


def st_bake_terrain(r: Region) -> dict:
    import webtiles
    t = time.time()
    haze = calibrate_haze(r)                # before any colour tile is written (surroundings included)
    ring = elevation.bake_ring(r)
    # heights only: the surroundings' colour is bake_surroundings' (after the imagery, once the 40 m ring is in)
    webtiles.tiles(world(r), only="height", slug=r.slug)
    return {"region_ring": ring, "haze": haze, "seconds": round(time.time() - t)}


def reindex_imagery(r: Region) -> dict:
    """Rebuild the colour/mask index from the tiles on disk and re-composite levels 9..5 from the saved 2.5 m
    raster: repairs a region whose colour layer was overwritten by a full terrain re-bake after the imagery bake."""
    import region as reg
    import webtiles
    d = reg.region_dir(r.slug)
    coarse = np.load(surround.cache_dir(r.slug) / "colour_region_2m5.npy")
    hz = webtiles.haze_field(world(r))
    cidx = composite_coarse(r, coarse, ROOT / 2 ** imagery.BLOCK_L / 256, hz)
    m = reg.load(r.slug)
    out = {}
    for name, folder in (("colour", "c"), ("mask", "m")):
        tiles = {}
        for Ld in sorted((d / folder).iterdir()):
            if Ld.is_dir() and Ld.name.isdigit():
                tiles[Ld.name] = {f.stem: 1 for f in Ld.iterdir() if f.suffix in (".webp", ".avif")}
        for L, tt in cidx.items():
            if name == "colour":
                tiles.setdefault(L, {}).update(tt)
        extra = {"channels": ["asphalt", "concrete", "grass", "forest_floor"]} if name == "mask" else {}
        reg.update_layer(r.slug, name, levels=sorted(int(x) for x in tiles), tiles=tiles, **extra)
        out[name] = sum(len(v) for v in tiles.values())
    return out


def mask_pyramid(slug: str, lo: int = 5) -> dict:
    """Material weights at levels 9..lo, averaged from the level-10 masks on disk (WORKPLAN 4.8): the far terrain
    needs to know where forest is to shade it as canopy, and pages coarser than level 10 had no masks. Tiles keep
    the 258 px layout (1 px of each neighbour around 256); outside the region the weights are 0. Adds the levels
    to the mask layer's index (the manifest is left unsealed)."""
    from PIL import Image
    import region as reg
    d = reg.region_dir(slug)
    m = reg.load(slug)
    lay = m["layers"]["mask"]
    t10 = lay["tiles"]["10"]
    ij = [tuple(int(v) for v in k.split("_")) for k in t10]
    f = 2 ** (10 - lo)
    i0, j0 = min(i for i, _ in ij) // f * f, min(j for _, j in ij) // f * f
    ni = (max(i for i, _ in ij) // f * f + f - i0) // f
    nj = (max(j for _, j in ij) // f * f + f - j0) // f
    # level 9 mosaic (128 px per level-10 tile), row 0 = north
    W, H = ni * f * 128, nj * f * 128
    mos = np.zeros((H, W, 4), np.uint8)
    for (i, j) in ij:
        a = np.asarray(Image.open(d / "m" / "10" / f"{i}_{j}.webp").convert("RGBA"), np.uint16)[1:-1, 1:-1]
        a = ((a[0::2, 0::2] + a[1::2, 0::2] + a[0::2, 1::2] + a[1::2, 1::2] + 2) // 4).astype(np.uint8)
        r0, c0 = (nj * f - 1 - (j - j0)) * 128, (i - i0) * 128
        mos[r0:r0 + 128, c0:c0 + 128] = a
    tiles = dict(lay["tiles"])
    n = 0
    for L in range(9, lo - 1, -1):
        if L < 9:
            x = mos.astype(np.uint16)
            mos = ((x[0::2, 0::2] + x[1::2, 0::2] + x[0::2, 1::2] + x[1::2, 1::2] + 2) // 4).astype(np.uint8)
        pad = np.pad(mos, ((1, 1), (1, 1), (0, 0)))
        k = 2 ** (L - lo)                       # tiles per side of the mosaic at this level
        ti0, tj0 = i0 >> (10 - L), j0 >> (10 - L)
        (d / "m" / str(L)).mkdir(parents=True, exist_ok=True)
        tiles[str(L)] = {}
        for tj in range(nj * k):
            for ti in range(ni * k):
                blk = pad[tj * 256:tj * 256 + 258, ti * 256:ti * 256 + 258]
                if not blk.any():
                    continue
                i, j = ti0 + ti, tj0 + nj * k - 1 - tj
                Image.fromarray(np.ascontiguousarray(blk), "RGBA").save(d / "m" / str(L) / f"{i}_{j}.webp", "WEBP", quality=85, method=4, exact=True)
                tiles[str(L)][f"{i}_{j}"] = 1
                n += 1
    reg.update_layer(slug, "mask", levels=sorted(int(x) for x in tiles), tiles=tiles,
                     **{k: v for k, v in lay.items() if k not in ("dir", "ext", "levels", "tiles")})
    return {"tiles": n, "levels": [lo, 9]}


def st_bake_imagery(r: Region, jobs: int = 4) -> dict:
    import multiprocessing as mp
    import region as reg
    import webtiles
    t = time.time()
    sel = imagery_selection(r)
    an = imagery_analysis(r, sel)
    calibrate_haze(r)
    print(f"imagery gains: {an['pairs']} overlaps, mean |log ratio| {an['overlap_log_diff_before']} -> {an['overlap_log_diff_after']}", flush=True)
    w = world(r)
    hz = webtiles.haze_field(w)
    from . import truecolour
    true = truecolour.build(r, hz, *truecolour.season(sel), only="s10")
    s10 = json.loads((surround.cache_dir(r.slug) / "colour_s10.json").read_text())
    s10["path"] = str(surround.cache_dir(r.slug) / "colour_s10.raw")
    state = {"epsg": r.epsg, "names": [q["name"] for q in sel["quads"]], "footprints": [list(q["footprint"].exterior.coords) for q in sel["quads"]],
             "gains": an["gains"], "tone_lut": an.get("tone_lut"), "gsds": [q["gsd"] for q in sel["quads"]], "centroids": an["centroids"], "centre": r.centre, "half": r.half, "blend_m": elevation.BLEND_M,
             "haze": hz, "true": truecolour.load(r.slug, "s10"), "s10": s10, "out": str(reg.region_dir(r.slug)),
             "dem": {**json.loads((surround.cache_dir(r.slug) / "height_region.json").read_text()),
                     "path": str(surround.cache_dir(r.slug) / "height_region.raw")}}
    BL = imagery.BLOCK_L
    every = r.tiles(BL)
    blocks = r.area_tiles(BL)                                  # --area: only blocks touching it (11.5)
    nb = int(round(2 * r.half / (ROOT / 2 ** BL / 256)))      # the region at the block level's spacing (2.5 m)
    d = surround.cache_dir(r.slug)
    partial = len(blocks) < len(every) and (d / "colour_region_2m5.npy").exists() and (d / "colour_region.json").exists()
    coarse = np.load(d / "colour_region_2m5.npy") if partial else np.zeros((nb, nb, 4), np.uint8)
    lo = min(i for i, _ in every)
    hi_j = max(j for _, j in every)
    index = {"colour": {}, "mask": {}}
    cov = []
    n11 = int(round(2 * r.half / 1.25))
    ring11 = np.memmap(d / "colour_region.raw", dtype=np.uint8, mode="r+" if partial else "w+", shape=(n11, n11, 4))
    ctx = mp.get_context("spawn")
    with ctx.Pool(jobs, initializer=imagery._init_worker, initargs=(state,)) as pool:
        for k, ((i9, j9), idx, px, c, px11) in enumerate(pool.imap_unordered(imagery._bake_block, blocks, chunksize=1)):
            for kind in index:
                for L, tiles in idx[kind].items():
                    index[kind].setdefault(L, {}).update(tiles)
            r0, c0 = (hi_j - j9) * 256, (i9 - lo) * 256
            coarse[r0:r0 + 256, c0:c0 + 256] = px
            f = px11.shape[0] // 256
            ring11[r0 * f:(r0 + 256) * f, c0 * f:(c0 + 256) * f] = px11
            cov.append(c)
            if k % 32 == 31 or k == len(blocks) - 1:
                el = time.time() - t
                print(f"  imagery blocks {k + 1}/{len(blocks)}  {el / 60:.1f} min (eta {el / (k + 1) * (len(blocks) - k - 1) / 60:.0f} min)", flush=True)
    ring11.flush()
    (d / "colour_region.json").write_text(json.dumps({"kind": "colour", "ring": "region", "half": r.half, "spacing": 1.25, "n": n11}))
    np.save(d / "colour_region_2m5.npy", coarse)
    coarse_idx = composite_coarse(r, coarse, ROOT / 2 ** BL / 256, hz)
    for L, tiles in coarse_idx.items():
        index["colour"].setdefault(L, {}).update(tiles)
    m = reg.load(r.slug)
    lay = m["layers"]
    for kind, name in (("colour", "colour"), ("mask", "mask")):
        tiles = dict(lay.get(name, {}).get("tiles", {}))
        for L, tt in index[kind].items():
            tiles.setdefault(L, {}).update(tt)
        extra = {"channels": ["asphalt", "concrete", "grass", "forest_floor"]} if name == "mask" else {}
        reg.update_layer(r.slug, name, levels=sorted(int(x) for x in tiles), tiles=tiles, **extra)
    mask_pyramid(r.slug)
    return {"blocks": len(blocks), **({"area": list(r.area())} if r.area() else {}), "naip_cover_in_blocks": round(float(np.mean(cov)), 4), "gains": {k: an[k] for k in ("pairs", "overlap_log_diff_before", "overlap_log_diff_after")},
            "seconds": round(time.time() - t)}


def composite_coarse(r: Region, coarse: np.ndarray, spacing: float, hz: dict) -> dict:
    """Levels 9..5 over the square: the region's own pixels (mips of the 5 m raster) inside it, the 10 m
    surroundings ring outside, so the level-of-detail switch inside the region never changes the source."""
    from PIL import Image
    import region as reg
    import webtiles
    from webtiles import dehaze, haze_at, water_mask
    d = surround.cache_dir(r.slug)
    s10 = json.loads((d / "colour_s10.json").read_text())
    R = np.memmap(d / "colour_s10.raw", dtype=np.uint8, mode="r", shape=(s10["n"], s10["n"], 4))
    out = reg.region_dir(r.slug)
    from . import truecolour
    tc = truecolour.load(r.slug, "s10")
    idx = {}
    reg_a, reg_r = coarse, spacing
    sur_a, sur_r = np.asarray(R), s10["spacing"]
    box2 = lambda a: ((lambda f: ((f[0::2, 0::2] + f[1::2, 0::2] + f[0::2, 1::2] + f[1::2, 1::2] + 2) // 4).astype(np.uint8))(a[: a.shape[0] // 2 * 2, : a.shape[1] // 2 * 2].astype(np.uint16)))
    for L in range(imagery.BLOCK_L - 1, 4, -1):
        res = ROOT / 2 ** L / 256
        while reg_r < res:
            reg_a, reg_r = box2(reg_a), reg_r * 2
        while sur_r < res:
            sur_a, sur_r = box2(sur_a), sur_r * 2
        S = ROOT / 2 ** L
        half_reg = r.half
        half_sur = s10["half"]
        for (i, j) in r.tiles(L):
            x0 = -ROOT / 2 + i * S
            y1 = -ROOT / 2 + (j + 1) * S
            xs = x0 + (np.arange(258) - 0.5) * res
            ys = y1 - (np.arange(258) - 0.5) * res
            ci = np.clip(np.floor((xs + half_sur) / sur_r).astype(int), 0, sur_a.shape[1] - 1)
            rj = np.clip(np.floor((half_sur - ys) / sur_r).astype(int), 0, sur_a.shape[0] - 1)
            tile = sur_a[rj][:, ci].copy()
            inside_x = (xs > -half_reg) & (xs < half_reg)
            inside_y = (ys > -half_reg) & (ys < half_reg)
            ri = np.clip(np.floor((xs + half_reg) / reg_r).astype(int), 0, reg_a.shape[1] - 1)
            rr = np.clip(np.floor((half_reg - ys) / reg_r).astype(int), 0, reg_a.shape[0] - 1)
            m = inside_y[:, None] & inside_x[None, :]
            tile[m] = reg_a[rr][:, ri][m]
            col = np.empty_like(tile)
            D = haze_at(hz, xs[None, :], ys[:, None])
            col[..., :3] = dehaze(tile[..., :3], D) if tc is None else truecolour.correct(tile[..., :3], D, truecolour.at(tc, xs, ys))
            col[..., 3] = (water_mask(tile) * 255).astype(np.uint8)
            webtiles.save_colour(out / "c" / str(L) / f"{i}_{j}", col)
            idx.setdefault(str(L), {})[f"{i}_{j}"] = 1
    return idx


STAGES = [("plan", st_plan), ("fetch_elevation", st_fetch_elevation), ("fetch_imagery", st_fetch_imagery),
          ("fetch_surroundings", st_fetch_surroundings), ("fetch_far", st_fetch_far), ("bake_terrain", st_bake_terrain),
          ("bake_imagery", st_bake_imagery), ("bake_surroundings", st_bake_surroundings)]


def extra_stages():
    from . import stages_more
    return stages_more.STAGES


# Build order. Roads and airfields need only the plan: they go before the imagery bake (its water veto reads the
# roads, 5B.5) and the buildings (street fronts and road masks). They used to run after both, so a cold build
# made different buildings and water than a rebuild (found comparing builds, WORKPLAN 11.0).
ORDER = ["plan", "fetch_elevation", "fetch_imagery", "fetch_surroundings", "fetch_far", "bake_terrain", "roads",
         "airfields", "bake_imagery", "lidar", "bake_surroundings", "veg", "buildings", "forest_type", "trees", "water", "features", "obstacles", "bridges", "docks", "landmarks", "fields", "floor", "paved", "night", "season", "pack", "finalize"]
# Stages run beside the others: name -> (started just before this stage, or at the start; joined before this one).
# fetch_far waits on a capped server; lidar is network-bound (luke10: 7.9 GB at 9.2 MB/s on an 11.8 MB/s line,
# 2.2 cores) while the imagery bake is CPU-bound, so they overlap.
BACKGROUND = {"fetch_far": (None, "bake_surroundings"), "lidar": ("bake_imagery", "veg")}


# Code each stage runs (tools/...), for its stamp: a stage whose code changed since it last ran is stale (11.5).
CODE = {"plan": ["rb/discover.py"], "fetch_elevation": ["rb/surround.py", "rb/elevation.py"],
        "fetch_imagery": ["rb/imagery.py"], "fetch_surroundings": ["rb/surround.py"], "fetch_far": ["rb/surround.py"],
        "bake_surroundings": ["webtiles.py", "rb/surround.py", "rb/truecolour.py"],
        "bake_terrain": ["webtiles.py", "rb/elevation.py"], "roads": ["rb/roads.py"], "airfields": ["airfields.py"],
        "bake_imagery": ["rb/imagery.py", "webtiles.py", "bldg.py", "rb/truecolour.py"], "lidar": ["lidar_tiles.py"], "veg": ["veg_tiles.py"],
        "buildings": ["buildings_tiles.py", "bldg.py", "footprint.py", "lean.py", "flatwater.py"], "forest_type": ["rb/forest_type.py"],
        "trees": ["tree_detect.py", "chm.py", "tree_exclude.py", "bldg.py", "flatwater.py"], "water": ["rb/water.py", "flatwater.py"], "features": ["rb/features.py", "rb/streets.py", "rb/boats.py", "rb/shade.py", "rb/vehicles.py"], "obstacles": ["rb/obstacles.py"], "bridges": ["rb/bridges.py"], "docks": ["rb/docks.py", "rb/platforms.py", "flatwater.py"], "landmarks": ["rb/landmarks.py"], "fields": ["rb/fields.py"], "floor": ["rb/floor.py"], "paved": ["rb/paved.py"], "night": ["rb/night.py", "rb/ramps.py", "flatwater.py"], "season": ["rb/season.py"], "pack": ["pack.py", "pack_codec.ts", "../src/codec.ts"], "finalize": ["region.py", "shape_check.py"]}
# Stages whose outputs a stage reads: when one of them ran after it, it is stale too.
DEPS = {"bake_terrain": ["fetch_elevation", "fetch_surroundings"],
        "bake_surroundings": ["fetch_surroundings", "fetch_far", "bake_terrain", "bake_imagery"],
        "bake_imagery": ["fetch_imagery", "fetch_surroundings", "bake_terrain", "roads"],
        "veg": ["bake_imagery"], "buildings": ["lidar", "bake_imagery", "roads"], "forest_type": ["plan"],
        "trees": ["lidar", "buildings", "bake_imagery", "roads", "airfields"], "water": ["bake_imagery", "buildings", "roads"], "features": ["bake_imagery", "roads", "buildings", "water"], "obstacles": ["lidar", "trees"], "bridges": ["roads", "bake_terrain", "bake_imagery", "buildings", "lidar", "water"], "docks": ["bake_terrain", "lidar", "bake_imagery", "buildings", "features", "bridges"], "landmarks": ["buildings", "trees", "obstacles"], "fields": ["lidar", "bake_imagery", "water", "forest_type"], "floor": ["lidar", "bake_imagery", "water"], "paved": ["bake_imagery", "roads", "buildings", "airfields", "features"], "night": ["bake_imagery", "airfields", "buildings", "bridges"], "season": ["fetch_surroundings"],
        "pack": ["bake_terrain", "bake_imagery", "bake_surroundings", "roads", "veg", "buildings", "trees", "features", "water", "airfields", "bridges"]}


def stamp(name: str) -> str:
    """sha256 (12 hex) of the stage's code files; the shared stage runner (build.py) is left out on purpose."""
    import hashlib
    h = hashlib.sha256()
    for f in CODE.get(name, []):
        h.update((ROOT_DIR / "tools" / f).read_bytes())
    return h.hexdigest()[:12]


def stale(slug: str) -> dict[str, str]:
    """Finished stages that need re-running, with the reason: their code changed, or a stage they read from ran
    after them. Stages recorded before stamps existed are only judged by the second rule."""
    st = load_state(slug)
    out = {}
    for name in ORDER:
        s = st.get(name, {})
        if not s.get("done"):
            continue
        if s.get("code") and s["code"] != stamp(name):
            out[name] = "code changed"
            continue
        for dep in DEPS.get(name, []):
            d = st.get(dep, {})
            if dep in out:
                out[name] = f"{dep} is stale"
                break
            if d.get("done") and d.get("at", "") > s.get("at", ""):
                out[name] = f"{dep} ran after it"
                break
    if out and "finalize" in st and "finalize" not in out:
        out["finalize"] = "other stages re-run"
    return out


def all_stages() -> list:
    d = dict(STAGES + extra_stages())
    assert set(d) == set(ORDER), sorted(set(d) ^ set(ORDER))
    return [(n, d[n]) for n in ORDER]


# downloads from different servers (Planetary Computer, USGS elevation, USGS imagery): run side by side
PARALLEL = ("fetch_elevation", "fetch_imagery", "fetch_surroundings")


CENTRE_FIRST = ["bake_imagery", "lidar", "buildings", "trees"]   # run over the hero radius first (11.1)


def centre_first_wanted(r: Region) -> bool:
    """Regions much larger than the hero radius are made flyable around the centre first."""
    from .stages_more import hero_m
    return r.radius_m > hero_m(r) + 1500


def build(r: Region, only: list[str], force: list[str], area: tuple | None = None, run_stale: bool = False,
          centre_first: bool | None = None) -> None:
    import threading
    from concurrent.futures import ThreadPoolExecutor
    lock = threading.Lock()
    stages = all_stages()
    names = [n for n, _ in stages]
    for x in only + force:
        if x not in names:
            raise SystemExit(f"unknown stage '{x}' (stages: {', '.join(names)})")
    if area:                                   # look-dev: re-run the named stages over part of the region (11.5)
        if not (only or force):
            raise SystemExit("--area needs --stages or --force: the stages to re-run inside it")
        r.extra["area"] = list(area)
        force = list(dict.fromkeys(force + only))
        only = force
    old = stale(r.slug)
    if old:
        print("stale: " + ", ".join(f"{k} ({v})" for k, v in old.items())
              + ("" if run_stale else "  [re-run them with --stale]"), flush=True)
        if run_stale and not area:
            force = list(dict.fromkeys(force + list(old)))
    t0 = time.time()
    print(f"build {r.slug}: {r.title}, square {2 * r.half / 1000:.2f} km, EPSG:{r.epsg}"
          + (f", area {area[2]:.0f} m around ({area[0]:.0f}, {area[1]:.0f})" if area else ""), flush=True)
    if force and not area:                     # forced stages are stale from the start: stages before them that
        st = load_state(r.slug)                # check another stage's record (bake_terrain checks bake_imagery) see it
        for x in force:
            if x in st:
                st[x] = {**st[x], "done": False, "forced": True}
        save_state(r.slug, st)

    said: set = set()

    def pending(name: str) -> bool:
        if only and name not in only:
            return False
        st = load_state(r.slug)
        if st.get(name, {}).get("done") and name not in force:
            if name in said:
                return False
            said.add(name)
            print(f"[{name}] done {st[name]['at']} ({st[name]['seconds']} s), skipped", flush=True)
            return False
        return True

    def run(name: str, fn) -> None:
        print(f"[{name}] ...", flush=True)
        t = time.time()
        if not name.startswith("fetch_") and name not in ("plan", "lidar", "paved", "night", "season", "docks", "pack", "finalize"):   # (paved, night and docks write maps of their own, no tile)
            with lock:                         # the tiles are about to change: the sim reads them, not the old pack
                import region as reg
                if (reg.region_dir(r.slug) / "manifest.json").exists():
                    m = reg.load(r.slug)
                    if m.pop("pack", None):
                        reg.save(r.slug, m)
        snap = timing.snapshot()
        prev = load_state(r.slug).get(name, {})
        if not area:
            with lock:                         # a stage killed midway must not keep an earlier run's "done"
                st = load_state(r.slug)
                st[name] = {"done": False, "started": time.strftime("%Y-%m-%dT%H:%M:%S")}
                save_state(r.slug, st)
        try:
            res = fn(r)
        except Exception:
            with lock:
                st = load_state(r.slug)
                st[name] = {"done": False, "error": traceback.format_exc()[-2000:], "at": time.strftime("%Y-%m-%dT%H:%M:%S")}
                save_state(r.slug, st)
            raise
        with lock:
            st = load_state(r.slug)            # another stage or build process may have recorded a stage meanwhile
            tm = timing.delta(snap, timing.snapshot(), name, r.area_sqmi)
            if area:                           # a partial run leaves the stage's own record (done or not) as it was
                st[name] = {**prev, "area_run": {"at": time.strftime("%Y-%m-%dT%H:%M:%S"), "area": list(area),
                                                 "seconds": round(time.time() - t), "result": res, "timing": tm}}
            else:
                st[name] = {"done": True, "at": time.strftime("%Y-%m-%dT%H:%M:%S"), "seconds": round(time.time() - t),
                            "result": res, "timing": tm, "code": stamp(name)}
            save_state(r.slug, st)
        over = f", OVER its {tm['budget_s']:.0f} s budget" if tm.get("over") else ""
        print(f"[{name}] done in {time.time() - t:.0f} s ({tm['cores']:.1f} cores, {max(tm.get('net_mb', 0), tm['http_mb']):.0f} MB in, {tm['bound']}{over})", flush=True)

    ran_parallel = False
    bg_pool = ThreadPoolExecutor(2)
    bg: dict = {}                              # background stage -> future (BACKGROUND)
    fns = dict(stages)

    started: set = set()                       # background stages started (a forced stage stays pending)

    def start_bg(before: str | None) -> None:
        for n, (b, _) in BACKGROUND.items():
            if b == before and n in fns and n not in started and pending(n):
                started.add(n)
                bg[n] = bg_pool.submit(run, n, fns[n])

    start_bg(None)
    for name, fn in stages:
        if name in BACKGROUND:
            continue
        if name == CENTRE_FIRST[0] and not area and (centre_first if centre_first is not None else centre_first_wanted(r)) \
                and all(pending(n) for n in CENTRE_FIRST):
            # 11.1: the centre first. The per-tile stages run over the hero radius, the region is sealed and can be
            # flown there; then the stages run again over the whole region (hero tiles are redone: ~7 % of pax)
            from .stages_more import hero_m
            tc = time.time()
            r.extra["area"] = [0.0, 0.0, hero_m(r)]
            print(f"[centre first] {hero_m(r):.0f} m around the centre: {', '.join(CENTRE_FIRST)}", flush=True)
            with ThreadPoolExecutor(1) as ex:  # lidar (network) beside the imagery (CPU), as in the full pass
                lid = ex.submit(fns["lidar"], r)
                fns["bake_imagery"](r)
                lid.result()
            for n in CENTRE_FIRST:
                if n not in ("bake_imagery", "lidar"):
                    fns[n](r)
            del r.extra["area"]
            import region as reg
            reg.seal(r.slug)
            fly = time.time() - t0
            with lock:
                st = load_state(r.slug)
                st["centre_first"] = {"at": time.strftime("%Y-%m-%dT%H:%M:%S"), "hero_m": hero_m(r),
                                      "seconds": round(time.time() - tc), "flyable_after_s": round(fly)}
                save_state(r.slug, st)
            print(f"[centre first] flyable around the centre {fly / 60:.1f} min after the start "
                  f"(hero pass {time.time() - tc:.0f} s); now the whole region", flush=True)
        start_bg(name)                         # after the centre-first pass: it runs lidar itself
        for b, (_, joiner) in BACKGROUND.items():   # a stage that needs a background stage's output waits here
            if joiner == name:
                if b not in started and b in fns and pending(b):   # its start stage wasn't reached (--stages)
                    started.add(b)
                    bg[b] = bg_pool.submit(run, b, fns[b])
                if b in bg:
                    bg.pop(b).result()
        if name in PARALLEL:
            if ran_parallel:
                continue
            ran_parallel = True
            group = [(n, f) for n, f in stages if n in PARALLEL and pending(n)]
            if group:
                snap = timing.snapshot()
                with ThreadPoolExecutor(len(group)) as ex:
                    for fut in [ex.submit(run, n, f) for n, f in group]:
                        fut.result()
                with lock:                     # the group as one row: its stages overlap, so their CPU and bytes do
                    st = load_state(r.slug)
                    st["fetch"] = {"done": True, "at": time.strftime("%Y-%m-%dT%H:%M:%S"), "group": [n for n, _ in group],
                                   "timing": timing.delta(snap, timing.snapshot(), "fetch", r.area_sqmi)}
                    save_state(r.slug, st)
            continue
        if pending(name):
            run(name, fn)
    for f in bg.values():
        f.result()
    for n in BACKGROUND:                       # neither its start nor its join stage was in this run
        if n in fns and n not in started and pending(n):
            run(n, fns[n])
    bg_pool.shutdown()
    if area:                                   # look-dev: flyable straight away
        import region as reg
        if (reg.region_dir(r.slug) / "pack.bin").exists() and not reg.load(r.slug).get("pack"):
            print("the tiles are newer than pack.bin: the sim reads the tiles; run --force pack,finalize to ship", flush=True)
        else:
            reg.seal(r.slug)
    print(f"build {r.slug}: finished in {(time.time() - t0) / 60:.1f} min", flush=True)
    print(report(r), flush=True)


def stage_order() -> list[str]:
    return ORDER[:1] + ["fetch"] + ORDER[1:]


def report(r: Region) -> str:
    """The per-stage timing table of the last run of each stage (WORKPLAN 11.0)."""
    return (f"{r.slug}: {r.area_sqmi:.1f} sq mi region, {(2 * r.half / 1000) ** 2:.0f} km2 baked\n"
            + timing.table(load_state(r.slug), r.area_sqmi, stage_order()))
