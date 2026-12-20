"""Bridges from the lidar (WORKPLAN 6.5).

The 3DEP DEM is bare earth and hydro-flattened: where a road crosses a creek, a valley or another road on a bridge,
the deck is removed and the terrain under it is the valley floor (the lidar nDSM here doesn't carry decks either:
bridge returns are classified out). A road can't drive through such a dip: along its centreline the DEM falls far
faster than any road grade. The profile is filled with the smallest envelope that never falls faster than 6 %; where
the envelope stands more than 1 m over the DEM for >= 6 m and > 2.5 m somewhere, that stretch is a span, its deck
straight between the abutments. Culverts keep their embankment in the DEM and aren't found (correctly).

    regions/<r>/bridges.json  {"bridges": [{"cls", "width_m", "pts": [[x, y, z_deck], ...], "clear_m", "len_m"}]}
"""
from __future__ import annotations

import json
import math

import numpy as np

from .spec import Region
from .spec import fspaths as _fsp  # noqa: E402

STEP = 1.0
MIN_CLEAR = 2.5      # m between deck and bare earth somewhere on the span
MIN_LEN, MAX_LEN = 8.0, 600.0


class _Dem:
    def __init__(self, slug):
        m = json.loads((_fsp.CACHE / slug / "height_region.json").read_text())
        self.n, self.sp, self.half = m["n"], m["spacing"], m["half"]
        self.a = np.memmap(_fsp.CACHE / slug / "height_region.raw", dtype=np.float32, mode="r", shape=(self.n, self.n))

    def at(self, x, y):
        c = (x + self.half) / self.sp
        r = (self.half - y) / self.sp
        c0, r0 = int(np.floor(c)), int(np.floor(r))
        if not (0 <= c0 < self.n - 1 and 0 <= r0 < self.n - 1):
            return float("nan")
        fx, fy = c - c0, r - r0
        q = self.a[r0:r0 + 2, c0:c0 + 2]
        return float(q[0, 0] * (1 - fx) * (1 - fy) + q[0, 1] * fx * (1 - fy) + q[1, 0] * (1 - fx) * fy + q[1, 1] * fx * fy)


def _stations(pts: np.ndarray):
    seg = np.hypot(*np.diff(pts, axis=0).T)
    cum = np.concatenate([[0], np.cumsum(seg)])
    st = np.arange(0, cum[-1], STEP)
    return st, np.stack([np.interp(st, cum, pts[:, 0]), np.interp(st, cum, pts[:, 1])], 1)


GRADE = 0.06        # steepest road grade the envelope allows (AASHTO arterials ~6 %, locals up to ~12 % over short runs)


def _envelope(g: np.ndarray, G: float = GRADE) -> np.ndarray:
    """Smallest profile >= g that never falls faster than G per metre: fills dips a road can't drive through."""
    f = g.copy()
    for i in range(1, len(f)):
        f[i] = max(f[i], f[i - 1] - G * STEP)
    for i in range(len(f) - 2, -1, -1):
        f[i] = max(f[i], f[i + 1] - G * STEP)
    return f


def _paved(slug: str, xy: np.ndarray) -> float:
    """Mean asphalt + concrete weight of the level-11 material mask (1.25 m) at the points."""
    from .features import Mosaic
    x0, y0 = xy.min(0) - 4
    x1, y1 = xy.max(0) + 4
    m = Mosaic(slug, "m", 11, float(x0), float(y0), float(x1), float(y1), mode="RGBA")
    v = m.sample(xy[:, 0], xy[:, 1]) / 255.0
    return float(np.mean(np.minimum(1.0, v[:, 0] + v[:, 1])))


def find(r: Region) -> list[dict]:
    import region as reg
    dem = _Dem(r.slug)
    seen, out = set(), []
    for f in sorted((reg.region_dir(r.slug) / "r").glob("*.json")):
        for rec in json.loads(f.read_text())["r"]:
            key = tuple(round(v, 1) for v in rec[2:6])
            if key in seen:
                continue
            seen.add(key)
            cls, width = int(rec[0]), float(rec[1])
            pts = np.array(rec[2:], float).reshape(-1, 2)
            if len(pts) < 2:
                continue
            st, xy = _stations(pts)
            if len(st) < 12:
                continue
            g = np.array([dem.at(x, y) for x, y in xy])
            if np.isnan(g).any():
                continue
            env = _envelope(g)
            gap = env - g
            under = gap > 1.0
            k = 0
            while k < len(st):
                if not under[k]:
                    k += 1
                    continue
                e = k
                while e + 1 < len(st) and under[e + 1]:
                    e += 1
                a, b = k, e
                k = e + 1
                if a == 0 or b == len(st) - 1:
                    continue                          # an end of the record: its other half is another record
                L = st[b] - st[a]
                clear = float(gap[a:b + 1].max())
                if L < 6 or L > MAX_LEN or clear < MIN_CLEAR:
                    continue
                # abutments: where the deck was cut out the ground falls away near-vertically (>= 1.5 m within 4 m)
                # at both ends; a road descending a steep valley side has no such wall
                def wall(i0, dirn):
                    for i in range(i0, i0 + dirn * 12, dirn):
                        j = i + dirn * 4
                        if 0 <= j < len(g) and 0 <= i < len(g) and g[i] - g[j] >= 1.5:
                            return True
                    return False
                if not (wall(a - 1, 1) and wall(b + 1, -1)):
                    continue
                # the deck: straight between the abutments (the envelope's ends), clamped above the envelope
                za, zb = g[a - 1], g[b + 1]
                s = st[a - 1:b + 2]
                deck = za + (zb - za) * (s - s[0]) / max(s[-1] - s[0], 1)
                if float(np.max(deck - g[a - 1:b + 2])) < MIN_CLEAR:
                    continue
                # the photo sees the deck from above: paved (asphalt or concrete material) along the span, not water
                # (a road TIGER drew over a shoreline dips into the water but has no deck in the photo)
                if _paved(r.slug, xy[a:b + 1]) < 0.35:
                    continue
                q = np.concatenate([xy[a - 1:b + 2], deck[:, None]], 1)
                keep = sorted(set([0] + list(range(5, len(q) - 1, 5)) + [len(q) - 1]))
                out.append({"cls": cls, "width_m": round(width, 1), "pts": [[round(float(v), 2) for v in q[i]] for i in keep],
                            "clear_m": round(float(np.max(deck - g[a - 1:b + 2])), 1), "len_m": round(float(s[-1] - s[0]), 1)})
    return out


def st_bridges(r: Region) -> dict:
    import region as reg
    if not any((_fsp.CACHE / r.slug / "lidar").glob("*_ndsm.tif")) or not (_fsp.CACHE / r.slug / "height_region.json").exists():
        return {"skipped": "no lidar or DEM"}
    b = find(r)
    (reg.region_dir(r.slug) / "bridges.json").write_text(json.dumps({"bridges": b}))
    m = reg.load(r.slug)
    m["files_extra"] = sorted(set(m.get("files_extra", [])) | {"bridges.json"})
    reg.save(r.slug, m)
    return {"bridges": len(b), "total_m": round(sum(x["len_m"] for x in b)), "max_clear_m": max([x["clear_m"] for x in b], default=0)}
