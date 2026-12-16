"""3DEP elevation for the region (WORKPLAN 2.3): 1 m DEM resampled onto the level-11 grid (1.25 m corner samples).

The 3DEP ImageServer mosaics the best available DEM (its "Best" ranking puts the newest 1 m project first,
1/3 arc-second where no 1 m exists) and returns it as LERC (1 cm tolerance). Chunks of 4000 x 4000 samples sit
on an absolute UTM grid (samples at multiples of 1.25 m), cached in cache/sources/3dep/is/EPSG/, so overlapping
regions in one zone share them.

The region ring cache/<slug>/height_region.raw is the region's square on that grid; over the outer
BLEND_M of the square it blends into the 10 m surroundings ring (height_s10), so the edge has no step.
"""
from __future__ import annotations

import json
import math
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from . import net
from .spec import ROOT, Region
from .surround import cache_dir, export_height

RES = ROOT / 2 ** 11 / 256        # 1.25 m
CHUNK = 4000                      # samples
BLEND_M = 600.0


def chunk_path(epsg: int, cx: int, cy: int) -> Path:
    return net.SOURCES / "3dep" / "is" / f"EPSG{epsg}" / "r125" / f"{cx}_{cy}.npy"


def fetch(r: Region, workers: int = 6) -> dict:
    """Chunks covering the square's samples. Chunk (cx, cy) holds samples x = (cx*CHUNK + i) RES, y likewise."""
    cx0, cy0 = r.centre[0] - r.half, r.centre[1] - r.half
    k0x, k1x = int(round(cx0 / RES)), int(round((cx0 + 2 * r.half) / RES))
    k0y, k1y = int(round(cy0 / RES)), int(round((cy0 + 2 * r.half) / RES))
    jobs = [(cx, cy) for cy in range(k0y // CHUNK, k1y // CHUNK + 1) for cx in range(k0x // CHUNK, k1x // CHUNK + 1)]
    todo = [j for j in jobs if not chunk_path(r.epsg, *j).exists()]
    print(f"elevation: {len(jobs)} chunks of {CHUNK * RES / 1000:.0f} km, {len(todo)} to fetch", flush=True)
    t0 = time.time()

    def one(j):
        cx, cy = j
        x0 = (cx * CHUNK - 0.5) * RES
        y0 = (cy * CHUNK - 0.5) * RES
        a = export_height(r.epsg, (x0, y0, x0 + CHUNK * RES, y0 + CHUNK * RES), CHUNK, CHUNK)
        p = chunk_path(r.epsg, cx, cy)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(p.stem + ".part.npy")
        np.save(tmp, a[::-1])                      # stored south-up: row k is y = (cy*CHUNK + k) RES
        tmp.replace(p)
        return j

    with ThreadPoolExecutor(workers) as ex:
        for k, _ in enumerate(ex.map(one, todo)):
            print(f"  elevation {k + 1}/{len(todo)}  {time.time() - t0:.0f}s", flush=True)
    return {"chunks": len(jobs), "fetched": len(todo), "seconds": round(time.time() - t0)}


def bake_ring(r: Region) -> dict:
    """Assemble height_region.raw (north-up, corner samples) and blend its outer band into the s10 ring."""
    d = cache_dir(r.slug)
    n = int(round(2 * r.half / RES)) + 1
    path = d / "height_region.raw"
    mm = np.memmap(path, dtype=np.float32, mode="w+", shape=(n, n))
    kx0 = int(round((r.centre[0] - r.half) / RES))
    ky1 = int(round((r.centre[1] + r.half) / RES))           # northmost sample row
    filled = 0
    for cy in range((ky1 - n + 1) // CHUNK, ky1 // CHUNK + 1):
        for cx in range(kx0 // CHUNK, (kx0 + n - 1) // CHUNK + 1):
            a = np.load(chunk_path(r.epsg, cx, cy), mmap_mode="r")     # south-up
            # overlap in absolute sample indices
            ax0, ax1 = max(kx0, cx * CHUNK), min(kx0 + n, (cx + 1) * CHUNK)
            ay0, ay1 = max(ky1 - n + 1, cy * CHUNK), min(ky1 + 1, (cy + 1) * CHUNK)
            if ax0 >= ax1 or ay0 >= ay1:
                continue
            blk = np.asarray(a[ay0 - cy * CHUNK:ay1 - cy * CHUNK, ax0 - cx * CHUNK:ax1 - cx * CHUNK])[::-1]  # north-up
            mm[ky1 - (ay1 - 1):ky1 - ay0 + 1, ax0 - kx0:ax1 - kx0] = blk
            filled += blk.size
    # holes (no DEM) and the outer band: the 10 m surroundings, bilinear
    s10 = json.loads((d / "height_s10.json").read_text())
    S = np.memmap(d / "height_s10.raw", dtype=np.float32, mode="r", shape=(s10["n"], s10["n"]))
    holes = 0
    band = int(round(BLEND_M / RES))
    rows = np.arange(n)
    for r0 in range(0, n, 1024):
        rr = rows[r0:r0 + 1024]
        blk = np.array(mm[r0:r0 + len(rr)])
        y = r.half - rr * RES                                 # metres north of the centre
        x = -r.half + np.arange(n) * RES
        # s10 sample coordinates (corner samples from -half10)
        u = (x + s10["half"]) / s10["spacing"]
        v = (s10["half"] - y) / s10["spacing"]
        i0 = np.clip(np.floor(u).astype(int), 0, s10["n"] - 2)
        j0 = np.clip(np.floor(v).astype(int), 0, s10["n"] - 2)
        fu = (u - i0)[None, :]
        fv = (v - j0)[:, None]
        sub = np.asarray(S[j0.min():j0.max() + 2])
        jj = (j0 - j0.min())[:, None]
        ii = i0[None, :]
        bil = (sub[jj, ii] * (1 - fu) * (1 - fv) + sub[jj, ii + 1] * fu * (1 - fv)
               + sub[jj + 1, ii] * (1 - fu) * fv + sub[jj + 1, ii + 1] * fu * fv)
        nan = ~np.isfinite(blk)
        holes += int(nan.sum())
        blk[nan] = bil[nan]
        # distance (samples) to the square's edge -> smoothstep weight of the region data
        de = np.minimum.outer(np.minimum(rr, n - 1 - rr), np.minimum(np.arange(n), n - 1 - np.arange(n)))
        t = np.clip(de / band, 0, 1)
        wgt = t * t * (3 - 2 * t)
        bil = np.where(np.isfinite(bil), bil, blk)
        mm[r0:r0 + len(rr)] = blk * wgt + bil * (1 - wgt)
    mm.flush()
    meta = {"kind": "height", "ring": "region", "half": r.half, "spacing": RES, "n": n}
    (d / "height_region.json").write_text(json.dumps(meta))
    return {"samples": n * n, "no_dem_fraction": round(holes / (n * n), 5), "blend_m": BLEND_M}
