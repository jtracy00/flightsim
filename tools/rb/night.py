"""Night lights (WORKPLAN 17): how bright each place is after dark, and where an airfield's taxiway lights stand.

    regions/<r>/night.png   8 bit, north up, 500 m pixels over 340 km: light seen by the VIIRS satellite in NASA's Black Marble
                            composite (public domain), 0 dark country, 255 a city centre
    regions/<r>/night.json  {"taxi": [x, y, ...] blue edge lights, "mast": [x, y, ...] apron floodlights}, world m; and what stands
                            on the airfield by rule: "stand", "sock", "sign" (rb/ramps.py); "tunnel": [i, j, ...] 20 m cells
                            where a road runs under open water, so nothing of it is lit, driven or posted there (19.9)

Which road has street lights is not in any free map: the satellite says which towns and roads are lit and which country roads
are dark (src/night.ts). Taxiway lights follow the edge of the pavement that touches a runway: the material tiles' asphalt
and concrete, opened so that nothing narrower than a taxiway stays.
"""
from __future__ import annotations

import io
import json
import math

import numpy as np
from PIL import Image

from . import net, ramps
from .spec import Region

PX, N = 500.0, 680
WMS = "https://gibs.earthdata.nasa.gov/wms/epsg4326/best/wms.cgi"
STEP_M, MAST_M = 30.0, 75.0


def fetch(r: Region):
    """The crop round the region, in degrees at the product's own 500 m: (image, west, north, degrees per pixel)."""
    lat, lon = r.lat, r.lon
    hy = (N * PX / 2 + 5000) / 111000
    hx = hy / math.cos(math.radians(lat))
    d = 1 / 240                                              # 15 arc seconds
    w, s = math.floor((lon - hx) / d) * d, math.floor((lat - hy) / d) * d
    nx, ny = math.ceil(2 * hx / d), math.ceil(2 * hy / d)
    p = net.SOURCES / "blackmarble" / f"{w:.4f}_{s:.4f}_{nx}x{ny}.png"
    if not p.exists():
        def get():
            q = net.session().get(WMS, params=dict(SERVICE="WMS", REQUEST="GetMap", VERSION="1.1.1", SRS="EPSG:4326", STYLES="", FORMAT="image/png",
                                                   LAYERS="VIIRS_Black_Marble", TIME="2016-01-01", BBOX=f"{w},{s},{w + nx * d},{s + ny * d}", WIDTH=nx, HEIGHT=ny), timeout=120)
            q.raise_for_status()
            if not q.content.startswith(b"\x89PNG"):
                raise RuntimeError(q.text[:200])
            return q.content
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(net.retry(get, 5, "black marble"))
    return np.asarray(Image.open(p).convert("RGB"), np.float32), w, s + ny * d, d


def glow(r: Region) -> np.ndarray:
    from pyproj import Transformer
    from scipy import ndimage as ndi
    im, w, n, d = fetch(r)
    # the composite is drawn over a dim blue land picture; lights are warm white: red over blue tells them apart in the dark
    v = np.clip(im[..., 0] - 26, 0, None) / 229
    cx, cy = r.centre
    c = (np.arange(N) + 0.5) * PX - N * PX / 2
    X, Y = np.meshgrid(c, -c)
    lon, lat = Transformer.from_crs(r.epsg, 4326, always_xy=True).transform(X + cx, Y + cy)
    return np.clip(ndi.map_coordinates(v, [(n - lat) / d - 0.5, (lon - w) / d - 0.5], order=1, mode="nearest"), 0, 1)


def airfield(r: Region, d) -> dict:
    """Edge lights and masts of every paved airfield whose runways lie on the baked square."""
    from scipy import ndimage as ndi
    from rasterio import features
    out = {"taxi": [], "mast": [], "stand": [], "sock": [], "sign": []}
    m = json.loads((d / "manifest.json").read_text())
    root, half = m["root"], r.half
    if not (d / "airfield.json").exists():
        return out
    rw = [w for w in json.loads((d / "airfield.json").read_text())["runways"]
          if all(abs(c) < half - 200 for c in (*w["a"], *w["b"])) and w["edge_lights"]]
    allr = [w for w in json.loads((d / "airfield.json").read_text())["runways"]]
    lv = max((int(p.name) for p in (d / "m").iterdir() if p.name.isdigit() and int(p.name) <= 11), default=0)
    if not rw or not lv:
        return out
    S = root / 2 ** lv
    px = S / 256
    for ap in sorted({w["airport"] for w in rw}):
        rr = [w for w in rw if w["airport"] == ap]
        xs = [c for w in rr for c in (w["a"][0], w["b"][0])]
        ys = [c for w in rr for c in (w["a"][1], w["b"][1])]
        i0, i1 = (int((v + root / 2) // S) for v in (max(min(xs) - 700, -half), min(max(xs) + 700, half - 1)))
        j0, j1 = (int((v + root / 2) // S) for v in (max(min(ys) - 700, -half), min(max(ys) + 700, half - 1)))
        P = np.zeros(((j1 - j0 + 1) * 256, (i1 - i0 + 1) * 256), np.float32)
        for j in range(j0, j1 + 1):
            for i in range(i0, i1 + 1):
                f = d / "m" / str(lv) / f"{i}_{j}.webp"
                if f.exists():
                    t = np.asarray(Image.open(f).convert("RGBA"), np.float32)
                    a = (t.shape[0] - 256) // 2
                    P[(j1 - j) * 256:(j1 - j + 1) * 256, (i - i0) * 256:(i - i0 + 1) * 256] = t[a:a + 256, a:a + 256, :2].sum(-1) / 255
        X0, Y1 = -root / 2 + i0 * S, -root / 2 + (j1 + 1) * S
        yy, xx = np.mgrid[0:P.shape[0], 0:P.shape[1]].astype(np.float32)
        wx, wy = X0 + (xx + 0.5) * px, Y1 - (yy + 0.5) * px
        on = np.zeros(P.shape, bool)         # the runways themselves
        near = np.zeros(P.shape, bool)
        dists = np.full(P.shape, 1e9, np.float32)
        for w in [q for q in allr if q["airport"] == ap]:
            ax, ay = w["a"]; L = math.dist(w["a"], w["b"]); ux, uy = (w["b"][0] - ax) / L, (w["b"][1] - ay) / L
            u, v = (wx - ax) * ux + (wy - ay) * uy, np.abs((wx - ax) * uy - (wy - ay) * ux)
            ins = (u > -5) & (u < L + 5)
            on |= ins & (v < w["width_m"] / 2)
            near |= (u > -300) & (u < L + 300) & (v < 600)
            dists = np.minimum(dists, np.where((u > -60) & (u < L + 60), v - w["width_m"] / 2, 1e9))
        pav = (ndi.gaussian_filter(P, 2.0 / px) > 0.55) | on
        pav = ndi.binary_fill_holes(pav) & (pav | (ndi.uniform_filter(pav.astype(np.float32), int(9 / px) | 1) > 0.5))
        disc = lambda m_: (lambda k: np.hypot(*np.mgrid[-k:k + 1, -k:k + 1]) <= k)(max(1, int(round(m_ / px))))
        op = ndi.binary_opening(pav & near, disc(6.0)) | on      # taxiways are 15 m and wider
        lab, _ = ndi.label(op)
        keep = np.isin(lab, np.unique(lab[on & (lab > 0)]))
        keep = ndi.binary_opening(ndi.binary_closing(keep, disc(6.0)), disc(6.0)) | on
        soft = ndi.gaussian_filter(ndi.binary_dilation(keep, disc(2.0)).astype(np.float32), 3.0 / px) > 0.5
        for g, _ in features.shapes(soft.astype(np.uint8), mask=soft):
            for ring in g["coordinates"]:
                # the pixel staircase averaged out over ~12 m
                c = np.asarray(ring[:-1], np.float64)
                seg = np.hypot(*np.diff(np.vstack([c, c[:1]]), axis=0).T) * px
                s = np.concatenate([[0], np.cumsum(seg)])
                if s[-1] < 450:
                    continue
                t = np.arange(0, s[-1], 1.5)
                q = np.stack([np.interp(t, s, np.append(c[:, k], c[0, k])) for k in (0, 1)])
                q = ndi.uniform_filter1d(q, 9, axis=1, mode="wrap")
                for k in np.linspace(0, len(t), max(1, round(s[-1] / STEP_M)), endpoint=False).astype(int):
                    ix, iy = min(int(q[0, k]), P.shape[1] - 1), min(int(q[1, k]), P.shape[0] - 1)
                    if dists[iy, ix] < 38 or not near[iy, ix]:   # along a runway stand its own edge lights
                        continue
                    out["taxi"] += [round(X0 + q[0, k] * px, 1), round(Y1 - q[1, k] * px, 1)]
        # aprons: pavement much wider than a taxiway; a mast every MAST_M along the side away from the runways
        wide = ndi.binary_opening(keep & (dists > 90), disc(32.0))
        ring = wide & ~ndi.binary_erosion(wide, disc(px * 1.5))
        bl = np.zeros(P.shape, bool)
        for f in (d / "b").glob("*.json"):
            for rec in json.loads(f.read_text())["b"]:
                ix, iy = int((rec["o"][0] - X0) / px), int((Y1 - rec["o"][1]) / px)
                if 0 <= ix < P.shape[1] and 0 <= iy < P.shape[0]:
                    bl[iy, ix] = True
        ys_, xs_ = np.nonzero(ring & (dists > 170) & (ndi.distance_transform_edt(~bl) * px < 110))
        cells, masts = {}, []
        for a, b in zip(ys_, xs_):
            cells.setdefault((int(a * px // MAST_M), int(b * px // MAST_M)), (a, b))
        for a, b in cells.values():
            masts += [round(X0 + (b + 0.5) * px, 1), round(Y1 - (a + 0.5) * px, 1)]
        apr = wide
        if max(w["width_m"] for w in rr) < 31:       # a small field: its taxiways are 7 to 11 m wide (and have no lights of their own)
            op = ndi.binary_opening(pav & near, disc(3.0)) | on
            lab, _ = ndi.label(ndi.binary_dilation(op, disc(2.5)))
            keep = op & np.isin(lab, np.unique(lab[on & (lab > 0)]))
            apr = ndi.binary_opening(keep & (dists > 60), disc(13.0))
        for k, v in ramps.place(d, ap, X0, Y1, px, keep, apr, dists, rr, masts).items():
            out[k] += v
    return out


def _seen(slug: str, P: np.ndarray) -> bool:
    """Is there a road in the photo along P (5 m steps over water)? Paved in the material map, and another brightness than the
    water 14 to 24 m to both sides. The material map alone took a stray map line through a creek for a road (0.7)."""
    from .bridges import _paved
    from .features import Mosaic
    if _paved(slug, P) < 0.35:                                   # (New York's tunnels: 0.05 at most; pax's low bridge 0.61)
        return False
    u = np.gradient(P, axis=0)
    u /= np.maximum(np.hypot(*u.T), 1e-9)[:, None]
    o = np.arange(-24, 25.0)
    X = P[:, None] + o[None, :, None] * np.stack([-u[:, 1], u[:, 0]], 1)[:, None]
    lo, hi = X.min((0, 1)) - 4, X.max((0, 1)) + 4
    v = Mosaic(slug, "c", 12, *map(float, lo), *map(float, hi)).sample(X[..., 0].ravel(), X[..., 1].ravel())
    v = v.reshape(*X.shape[:2], -1)[..., :3].mean(-1)
    a, b = np.median(v[:, o < -14], 1), np.median(v[:, o > 14], 1)
    mid = [np.median(v[:, abs(o - k) <= 2], 1) for k in range(-6, 7, 2)]          # (the map's line may lie a few metres off)
    return max((np.minimum(abs(m - a), abs(m - b)) > 7).mean() for m in mid) > 0.15


def tunnels(r: Region, d) -> list[int]:
    """The 20 m cells of roads that cross levelled open water (tools/flatwater.py) on no bridge of ours: road tunnels, which the
    map draws like any road. 19 km of them at New York (Battery, Holland, Midtown); a road beside the water is no such thing,
    so a run under 60 m stays, and so does a low bridge the bridge finder missed, seen in the photo (`_seen`)."""
    import flatwater
    from .docks import _bridges
    if flatwater.mask(r.slug) is None:
        return []
    br = _bridges(r.slug)
    A = np.concatenate([p[:-1] for p, _ in br] or [np.zeros((0, 2))])
    B = np.concatenate([p[1:] for p, _ in br] or [np.zeros((0, 2))])
    W = np.concatenate([[w + 6.0] * (len(p) - 1) for p, w in br] or [np.zeros(0)])
    cells: set[tuple[int, int]] = set()
    for f in sorted((d / "r").glob("*_*.json")):
        for q in json.loads(f.read_text()).get("r", []):
            if q[0] > 6:
                continue
            p = np.array(q[2:], float).reshape(-1, 2)
            P = np.concatenate([a + (b - a) * np.arange(0, 1, 5 / max(np.hypot(*(b - a)), 5))[:, None] for a, b in zip(p[:-1], p[1:])] or [np.zeros((0, 2))])
            on = flatwater.at(r.slug, P[:, 0], P[:, 1]) if len(P) else np.zeros(0, bool)
            if on.sum() * 5 < 60:
                continue
            P = P[on]
            if len(A):
                e = B - A
                t = np.clip(((P[:, None] - A) * e).sum(-1) / np.maximum((e * e).sum(-1), 1e-9), 0, 1)
                P = P[~(np.hypot(*np.moveaxis(A + t[..., None] * e - P[:, None], -1, 0)) < W).any(1)]
            if len(P) * 5 >= 60 and not _seen(r.slug, P):
                cells |= {(int(a), int(b)) for a, b in np.floor(P / 20)}
    return [v for c in sorted(cells) for v in c]


def st_night(r: Region) -> dict:
    import region as reg
    d = reg.region_dir(r.slug)
    g = glow(r)
    Image.fromarray((g * 255 + 0.5).astype(np.uint8), "L").save(d / "night.png", optimize=True)
    a = airfield(r, d)
    a["tunnel"] = tunnels(r, d)
    (d / "night.json").write_text(json.dumps(a, separators=(",", ":")))
    m = reg.load(r.slug)
    m["files_extra"] = sorted(set(m.get("files_extra", [])) | {"night.png", "night.json"})
    reg.save(r.slug, m)
    reg.set_fields(r.slug, night={"file": "night.png", "half_m": N * PX / 2, "px_m": PX})
    reg.add_source(r.slug, {"name": "NASA Black Marble 2016 (VIIRS night lights)", "url": "https://gibs.earthdata.nasa.gov (layer VIIRS_Black_Marble)",
                            "licence": "public domain (NASA)", "used_for": "night.png: which places are lit after dark"})
    k = int(r.half / PX)
    c = g[N // 2 - k:N // 2 + k, N // 2 - k:N // 2 + k]
    return {"taxi_lights": len(a["taxi"]) // 2, "masts": len(a["mast"]) // 2, "stands": len(a["stand"]) // 4, "socks": len(a["sock"]) // 2, "signs": len(a["sign"]) // 4, "tunnel_cells": len(a["tunnel"]) // 2, "mean_here": round(float(c.mean()), 3), "mean_all": round(float(g.mean()), 3)}
