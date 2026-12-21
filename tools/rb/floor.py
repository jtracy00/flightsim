"""Forest floor colour from the photo's open ground (WORKPLAN 6B.0).

Under a forest the photo is a picture of the forest: crowns and their shadows. The sim draws its own trees there,
so the ground seen between them showed the photo's trees a second time, dark and blotchy, where a real open stand
shows sunlit grass, litter or soil (Boulder from 1500 m: the render's lit crowns ran together over a dark floor,
crown radius +31 % against the photo). This stage measures what the ground between trees looks like in the photo
itself and the runtime uses it as the floor under drawn trees.

    regions/<r>/floor.png  RGBA8 over the baked square, 10 m pixels, north up
      RGB  the photo's colour of sunlit open ground near the cell (sRGB, as the colour tiles)
      A    confidence: share of open ground the estimate stands on (0 where the lidar has no tile)

Open ground: lidar nDSM < 1 m and at least 1.5 m from anything taller (crown edges). Sunlit: brighter than
0.9 x the mean of open ground around it (the crowns' cast shadows fall on open ground too). The colour is averaged
over 30 m; where a closed canopy leaves too little open ground, over 90 m.
"""
from __future__ import annotations

import numpy as np
from PIL import Image

from .spec import Region
from .spec import fspaths as _fsp  # noqa: E402

PX = 10.0          # output pixel (m)
L12 = 12           # photo level read (0.625 m)


def _tile(r: Region, key: str, mos_cls):
    """(rgb sum near, weight near, rgb sum wide, weight wide, open share) on the 10 m grid of one 1280 m lidar tile."""
    import rasterio
    from scipy import ndimage as ndi
    i, j = map(int, key.split("_"))
    root = 655360.0
    S9 = root / 512
    x0, y0 = -root / 2 + i * S9, -root / 2 + j * S9
    p = _fsp.CACHE / r.slug / "lidar" / f"{key}_ndsm.tif"
    if not p.exists():
        return None
    m = mos_cls(r.slug, "c", L12, x0 + 1, y0 + 1, x0 + S9 - 1, y0 + S9 - 1, mode="RGBA")
    n = int(S9 / 0.625)
    yy = y0 + S9 - (np.arange(n) + 0.5) * 0.625
    xx = x0 + (np.arange(n) + 0.5) * 0.625
    rr, cc = m.rc(xx[None, :], yy[:, None])
    rr = np.clip(np.round(rr).astype(int), 0, m.a.shape[0] - 1)
    cc = np.clip(np.round(cc).astype(int), 0, m.a.shape[1] - 1)
    rgba = m.a[rr, cc].astype(np.float32)
    have = m.have[np.clip(rr // 256, 0, m.have.shape[0] - 1), np.clip(cc // 256, 0, m.have.shape[1] - 1)]
    with rasterio.open(p) as d:
        a = d.read(1).astype(np.float32)
        a[a == d.nodata] = 0
    # nDSM (1 m, rows north to south over the tile) onto the 0.625 m grid
    ri = np.clip((np.arange(n) * 0.625).astype(int), 0, a.shape[0] - 1)
    tall = ndi.binary_dilation(a >= 1.0, iterations=2)[np.ix_(ri, ri)]      # 1.5-2 m off crown edges
    water = rgba[..., 3] > 76
    open_ = ~tall & ~water & have & (rgba[..., :3].max(-1) > 0)
    lum = rgba[..., 0] * 0.3 + rgba[..., 1] * 0.59 + rgba[..., 2] * 0.11
    o = open_.astype(np.float32)
    w = int(30 / 0.625)
    mean = ndi.uniform_filter(lum * o, w) / np.maximum(ndi.uniform_filter(o, w), 1e-3)
    lit = (open_ & (lum > 0.9 * mean)).astype(np.float32)
    k = int(PX / 0.625)
    sub = (slice(k // 2, None, k), slice(k // 2, None, k))
    out = []
    for win in (30, 90):
        ww = int(win / 0.625)
        wt = ndi.uniform_filter(lit, ww)[sub]
        rgb = np.stack([ndi.uniform_filter(rgba[..., c] * lit, ww)[sub] for c in range(3)], -1)
        out += [rgb, wt]
    share = ndi.uniform_filter(o, int(30 / 0.625))[sub]
    return (*out, share, (x0, y0))


def st_floor(r: Region) -> dict:
    import region as reg
    from .features import Mosaic
    half = r.half
    N = int(round(2 * half / PX))
    RGB = np.zeros((N, N, 3), np.float32)
    A = np.zeros((N, N), np.float32)
    keys = sorted(p.name[:-9] for p in (_fsp.CACHE / r.slug / "lidar").glob("*_ndsm.tif"))
    done = 0
    for key in keys:
        t = _tile(r, key, Mosaic)
        if t is None:
            continue
        rgb30, w30, rgb90, w90, share, (x0, y0) = t
        # enough sunlit open ground within 30 m (2 % of the window: ~30 photo pixels), else the 90 m estimate
        near = w30 > 0.02
        col = np.where(near[..., None], rgb30 / np.maximum(w30, 1e-6)[..., None], rgb90 / np.maximum(w90, 1e-6)[..., None])
        # the 90 m fallback is for closed canopy, whose floor is shaded and its nearest open ground often a field
        # or meadow: half weight (pax from 1500 m: the full weight took 0.2 points off the forest's dark share)
        conf = np.where(near, 1.0, 0.5 * np.clip(w90 / 0.02, 0, 1))
        nb = col.shape[0]
        c0 = int(round((x0 + half) / PX))
        r0 = int(round((half - (y0 + 1280.0)) / PX))
        rs, cs = slice(max(0, r0), min(N, r0 + nb)), slice(max(0, c0), min(N, c0 + nb))
        if rs.start >= rs.stop or cs.start >= cs.stop:
            continue
        ss = (slice(rs.start - r0, rs.stop - r0), slice(cs.start - c0, cs.stop - c0))
        RGB[rs, cs] = col[ss]
        A[rs, cs] = conf[ss]
        done += 1
    out = reg.region_dir(r.slug) / "floor.png"
    Image.fromarray(np.concatenate([np.clip(RGB, 0, 255), np.clip(A * 255, 0, 255)[..., None]], -1).round().astype(np.uint8),
                    "RGBA").save(out, optimize=True)
    m = reg.load(r.slug)
    m["files_extra"] = sorted(set(m.get("files_extra", [])) | {"floor.png"})
    reg.save(r.slug, m)
    reg.set_fields(r.slug, floor={"file": "floor.png", "half_m": half, "px_m": PX})
    return {"tiles": done, "covered_share": round(float((A > 0).mean()), 3)}
