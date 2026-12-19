"""Region geometry: a circle (lat, lon, radius) baked as its bounding square plus a skirt, on the world tile grid.

World frame (as tools/webtiles.py): x east, y north, metres, origin at the region centre snapped to 10 m, in
NAD83(2011) / UTM of the centre's zone. Tile (L, i, j) is ROOT / 2^L metres square, counted east/north from the
root's south-west corner; ROOT / 2 is a multiple of every tile size used, so tile edges sit at multiples of the
tile size from the centre.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fspaths  # noqa: E402  (FS_CACHE / FS_REGIONS, WORKPLAN 11.0)

ROOT_DIR = Path(__file__).resolve().parents[2]
SPECS = ROOT_DIR / "tools" / "regions.json"
ROOT = 655360.0
CELLS = 256
MI = 1609.344
MAX_SQMI = 100.0
SKIRT_M = 1000.0           # baked beyond the circle's bounding square, blended into the surroundings
BLOCK_L = 9                # bake block (1280 m); the region box is a whole number of blocks


def level_spacing(L: int) -> float:
    return ROOT / 2 ** L / CELLS


def utm_epsg(lon: float, lat: float) -> int:
    """NAD83(2011) / UTM zone N for the contiguous US and Alaska (EPSG 6330 + zone - 1, zones 1..19)."""
    zone = int((lon + 180) // 6) + 1
    if not (1 <= zone <= 19) or lat < 0:
        raise ValueError(f"lon {lon}, lat {lat}: outside NAD83(2011) UTM zones 1N-19N (CONUS, Alaska)")
    if lat < 24.0 and lon < -150:
        raise ValueError("Hawaii uses NAD83(PA11); not supported yet")
    return 6329 + zone


@dataclass
class Region:
    slug: str
    title: str
    lat: float
    lon: float
    radius_mi: float
    id: str = ""
    epsg: int = 0
    centre: tuple[float, float] = (0.0, 0.0)      # UTM metres, snapped to 10 m
    half: float = 0.0                             # half-size of the baked square, metres (whole blocks)
    extra: dict = field(default_factory=dict)

    @property
    def radius_m(self) -> float:
        return self.radius_mi * MI

    @property
    def area_sqmi(self) -> float:
        return math.pi * self.radius_mi ** 2

    def box_utm(self, margin: float = 0.0) -> tuple[float, float, float, float]:
        cx, cy = self.centre
        h = self.half + margin
        return cx - h, cy - h, cx + h, cy + h

    def box_lonlat(self, margin: float = 0.0) -> tuple[float, float, float, float]:
        from pyproj import Transformer
        t = Transformer.from_crs(self.epsg, 4269, always_xy=True)
        x0, y0, x1, y1 = self.box_utm(margin)
        xs, ys = [], []
        for k in range(21):                       # densified edges: UTM squares aren't lat/lon rectangles
            f = k / 20
            for x, y in ((x0 + f * (x1 - x0), y0), (x0 + f * (x1 - x0), y1), (x0, y0 + f * (y1 - y0)), (x1, y0 + f * (y1 - y0))):
                lo, la = t.transform(x, y)
                xs.append(lo)
                ys.append(la)
        return min(xs), min(ys), max(xs), max(ys)

    def box_polygon_lonlat(self, margin: float = 0.0):
        import shapely
        from pyproj import Transformer
        t = Transformer.from_crs(self.epsg, 4269, always_xy=True)
        x0, y0, x1, y1 = self.box_utm(margin)
        ring = []
        for (ax, ay), (bx, by) in (((x0, y0), (x1, y0)), ((x1, y0), (x1, y1)), ((x1, y1), (x0, y1)), ((x0, y1), (x0, y0))):
            for k in range(20):
                f = k / 20
                ring.append(t.transform(ax + f * (bx - ax), ay + f * (by - ay)))
        return shapely.Polygon(ring)

    def tiles(self, L: int, margin: float = 0.0) -> list[tuple[int, int]]:
        """Tiles of level L inside the baked square (+ margin), as (i, j)."""
        S = ROOT / 2 ** L
        lo = int(math.floor((ROOT / 2 - self.half - margin) / S + 1e-9))
        hi = int(math.ceil((ROOT / 2 + self.half + margin) / S - 1e-9))
        return [(i, j) for j in range(lo, hi) for i in range(lo, hi)]

    def area(self) -> tuple[float, float, float] | None:
        """The --area of this build (x, y, radius in metres from the centre), or None for the whole region."""
        a = self.extra.get("area")
        return tuple(a) if a else None

    def area_tiles(self, L: int) -> list[tuple[int, int]]:
        """Tiles of level L inside the baked square that touch the --area circle (all of them without --area)."""
        tl = self.tiles(L)
        a = self.area()
        if not a:
            return tl
        ax, ay, ar = a
        S = ROOT / 2 ** L
        out = []
        for i, j in tl:
            x0, y0 = -ROOT / 2 + i * S, -ROOT / 2 + j * S
            dx = max(x0 - ax, 0.0, ax - (x0 + S))
            dy = max(y0 - ay, 0.0, ay - (y0 + S))
            if dx * dx + dy * dy <= ar * ar:
                out.append((i, j))
        return out

    def world(self) -> dict:
        """The dict tools/webtiles.py and the other world-based tools take (rings = the surroundings)."""
        return {"name": self.slug, "title": self.title, "lonlat": (self.lon, self.lat), "epsg": self.epsg,
                "centre": self.centre, "half": self.half, "region": True,
                # Surroundings (WORKPLAN 2.9), fetched from the TNM ImageServers. Spacings sit on the tile grid:
                # 10 m = level 8, 40 m = level 6, 160 m = level 4.
                "height": [("s160", 163840.0, 160.0), ("s40", 40960.0, 40.0), ("s10", 20480.0, 10.0)],
                "colour": [("s40", 163840.0, 40.0), ("s10", 40960.0, 10.0)],
                "colour_insets": []}


SNAP_M = 1280.0                              # region centre grid (m): one lidar tile, so tiles coincide


def load(slug: str) -> Region:
    from pyproj import Transformer
    specs = json.loads(SPECS.read_text())["regions"]
    if slug not in specs:
        raise SystemExit(f"no region '{slug}' in {SPECS.relative_to(ROOT_DIR)} (known: {', '.join(specs)})")
    s = specs[slug]
    r = Region(slug=slug, title=s["title"], lat=s["lat"], lon=s["lon"], radius_mi=s["radius_mi"], id=s.get("id", ""),
               extra={k: v for k, v in s.items() if k not in ("title", "lat", "lon", "radius_mi", "id", "snap_m", "snap_to")})
    if r.area_sqmi > MAX_SQMI + 1e-6:
        raise SystemExit(f"{slug}: radius {r.radius_mi} mi is {r.area_sqmi:.1f} sq mi; the limit is {MAX_SQMI:.0f} "
                         f"(radius <= {math.sqrt(MAX_SQMI / math.pi):.2f} mi)")
    r.epsg = utm_epsg(r.lon, r.lat)
    x, y = Transformer.from_crs(4326, r.epsg, always_xy=True).transform(r.lon, r.lat)
    # centres snap to a 1,280 m grid (one lidar tile) so overlapping regions share lidar tiles (decision 6);
    # "snap_to": <slug> aligns with another region's grid instead, "snap_m" overrides (built regions keep 10 m)
    snap = float(s.get("snap_m", SNAP_M))
    ax, ay = load(s["snap_to"]).centre if s.get("snap_to") else (0.0, 0.0)
    r.centre = (ax + round((x - ax) / snap) * snap, ay + round((y - ay) / snap) * snap)
    r.centre = (int(r.centre[0]) if float(r.centre[0]).is_integer() else r.centre[0],
                int(r.centre[1]) if float(r.centre[1]).is_integer() else r.centre[1])
    B = ROOT / 2 ** BLOCK_L
    r.half = math.ceil((r.radius_m + SKIRT_M) / B) * B
    return r


def all_slugs() -> list[str]:
    return list(json.loads(SPECS.read_text())["regions"])
