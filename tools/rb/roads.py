"""Census TIGER/Line roads (WORKPLAN 2.6): centrelines with class and a width from the class.

Writes regions/<slug>/r/<i>_<j>.json per level-9 tile (1280 m) the road crosses:
    {"r": [[mtfcc_class, width_m, x0, y0, x1, y1, ...], ...]}   world frame metres (x east, y north, origin centre)
and the manifest layer "roads". Used by Phase 6 (markings), the building filter and keeping trees off roads.
Widths are typical paved widths per MAF/TIGER feature class; refined against the asphalt mask in Phase 6.
"""
from __future__ import annotations

import io
import json
import math
import zipfile
from pathlib import Path

from . import net
from .spec import ROOT, Region

L = 9
# MTFCC -> (class index, typical paved width m). Classes: 0 primary, 1 secondary, 2 local, 3 ramp, 4 service,
# 5 private/parking, 6 alley, 7 track (4WD), 8 path (walkway, bike, stairs; not drawn as road)
MTFCC = {"S1100": (0, 14.0), "S1200": (1, 10.0), "S1400": (2, 7.5), "S1500": (7, 3.5), "S1630": (3, 6.5),
         "S1640": (4, 6.0), "S1730": (6, 4.0), "S1740": (5, 5.5), "S1750": (5, 5.5), "S1780": (5, 6.0),
         "S1710": (8, 2.0), "S1720": (8, 2.0), "S1820": (8, 3.0), "S1830": (8, 2.5)}


def fetch(r: Region, tiger: dict) -> list[Path]:
    out = []
    for c in tiger["counties"]:
        p = net.SOURCES / "tiger" / str(tiger["year"]) / Path(c["url"]).name
        net.download(c["url"], p, workers=4, label=p.name)
        out.append(p)
    return out


def bake(r: Region, zips: list[Path]) -> dict:
    import shapefile
    import shapely
    from pyproj import Transformer
    from shapely.geometry import LineString, box
    import region as reg
    tr = Transformer.from_crs(4269, r.epsg, always_xy=True)
    cx, cy = r.centre
    clip = box(-r.half, -r.half, r.half, r.half)
    S = ROOT / 2 ** L
    tiles: dict[str, list] = {}
    seen = set()
    counts = {}
    for z in zips:
        zf = zipfile.ZipFile(z)
        base = [n[:-4] for n in zf.namelist() if n.endswith(".shp")][0]
        sf = shapefile.Reader(shp=io.BytesIO(zf.read(base + ".shp")), dbf=io.BytesIO(zf.read(base + ".dbf")),
                              shx=io.BytesIO(zf.read(base + ".shx")))
        fields = [f[0] for f in sf.fields[1:]]
        for sr in sf.iterShapeRecords():
            rec = dict(zip(fields, sr.record))
            code = rec.get("MTFCC", "")
            if code not in MTFCC:
                continue
            key = (rec.get("LINEARID"), code)
            pts = sr.shape.points
            if len(pts) < 2:
                continue
            xs, ys = tr.transform([p[0] for p in pts], [p[1] for p in pts])
            line = LineString([(x - cx, y - cy) for x, y in zip(xs, ys)])
            if not line.intersects(clip):
                continue
            if key in seen and key[0]:          # county files repeat roads on county lines
                continue
            seen.add(key)
            cls, width = MTFCC[code]
            counts[cls] = counts.get(cls, 0) + 1
            line = line.simplify(0.3)
            # assign to every level-9 tile the line passes through (clipped per tile, so tiles stand alone)
            x0, y0, x1, y1 = line.bounds
            for j in range(math.floor((y0 + ROOT / 2) / S), math.floor((y1 + ROOT / 2) / S) + 1):
                for i in range(math.floor((x0 + ROOT / 2) / S), math.floor((x1 + ROOT / 2) / S) + 1):
                    tb = box(-ROOT / 2 + i * S, -ROOT / 2 + j * S, -ROOT / 2 + (i + 1) * S, -ROOT / 2 + (j + 1) * S).intersection(clip)
                    if tb.is_empty:
                        continue
                    part = line.intersection(tb.buffer(width))
                    for g in getattr(part, "geoms", [part]):
                        if g.geom_type == "LineString" and len(g.coords) >= 2:
                            tiles.setdefault(f"{i}_{j}", []).append([cls, width, *[round(v, 2) for p in g.coords for v in p]])
    out = reg.region_dir(r.slug) / "r"
    out.mkdir(parents=True, exist_ok=True)
    for k, recs in tiles.items():
        (out / f"{k}.json").write_text(json.dumps({"r": recs}, separators=(",", ":")))
    reg.update_layer(r.slug, "roads", level=L, classes=["primary", "secondary", "local", "ramp", "service", "private", "alley", "track", "path"],
                     tiles={k: len(v) for k, v in sorted(tiles.items())})
    return {"segments_by_class": {str(k): v for k, v in sorted(counts.items())}, "tiles": len(tiles)}
