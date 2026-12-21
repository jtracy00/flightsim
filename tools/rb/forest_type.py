"""Forest type (conifer / hardwood / mixed) per 30 m cell from LANDFIRE Existing Vegetation Type (public domain,
USGS / USFS). The scatter reads it to pick needle-leaf or broadleaf tree models: the imagery alone can't tell a
ponderosa stand from an oak stand (canopy colour relative to the region's own forest calls whatever dominates
"broadleaf", which made the Boulder foothills a deciduous forest).

    regions/<r>/forest_type.png   8-bit, the region square (north up) at ~30 m: 0 none, 1 conifer, 2 hardwood, 3 mixed
    manifest "forest_type": {"file", "half_m", "px_m", "source"}

The EVT raster comes from the LANDFIRE image service (exportImage, nearest neighbour, in the region's own UTM grid);
codes map to their EVT_PHYS class through LANDFIRE's attribute CSV.
"""
from __future__ import annotations

import csv
import io
import json
import time
from pathlib import Path
import urllib.request

import numpy as np
from PIL import Image

from .spec import ROOT_DIR, Region
from .spec import fspaths as _fsp  # noqa: E402  (FS_CACHE / FS_REGIONS)

SERVICE = "https://lfps.usgs.gov/arcgis/rest/services/Landfire_LF2024/LF2024_EVT_CONUS/ImageServer"
CSV_URL = "https://landfire.gov/sites/default/files/CSV/2024/LF2024_EVT.csv"
UA = {"User-Agent": "flightsim-build/1.0"}
CLASS = {"Conifer": 1, "Hardwood": 2, "Conifer-Hardwood": 3}


def _get(url: str) -> bytes:
    for k in range(4):
        try:
            return urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=180).read()
        except Exception:
            if k == 3:
                raise
            time.sleep(5 * (k + 1))
    raise RuntimeError("unreachable")


PALETTES = Path(__file__).with_name("veg_palettes.json")


def palettes(rows: list[dict]) -> tuple[dict[int, int], list[str], dict]:
    """EVT value -> palette index, the palette names in index order, and the table (veg_palettes.json): the first
    rule whose pattern matches the EVT group name, else the EVT name, wins."""
    import re
    pal = json.loads(PALETTES.read_text())
    names = list(pal["palettes"])
    rules = [(re.compile(r["match"], re.I), r.get("phys"), names.index(r["palette"])) for r in pal["rules"]]
    out = {}
    for r in rows:
        v = int(r["VALUE"])
        for rx, ph, k in rules:
            if ph and r["EVT_PHYS"] != ph:
                continue
            if rx.search(r["EVT_GP_N"]) or rx.search(r["EVT_NAME"]):
                out[v] = k
                break
    return out, names, pal


def bake(slug: str) -> dict:
    import rasterio
    import region as reg
    m = reg.load(slug)
    cache = _fsp.CACHE / slug / "landfire"
    cache.mkdir(parents=True, exist_ok=True)
    cpath = cache / "LF2024_EVT.csv"
    if not cpath.exists():
        cpath.write_bytes(_get(CSV_URL))
    rows = list(csv.DictReader(io.StringIO(cpath.read_bytes().decode("latin-1"))))
    phys = {int(r["VALUE"]): r["EVT_PHYS"] for r in rows}
    pal_of, pal_names, pal = palettes(rows)
    half = float(m["region"]["half_m"]) if "region" in m else float(m["root"]) / 64
    cx, cy = m["centre_utm"][:2]
    epsg = int(str(m["epsg"]).split(":")[-1])
    n = int(round(2 * half / 30))
    tif = cache / "evt.tif"
    if not tif.exists():
        url = (f"{SERVICE}/exportImage?bbox={cx - half},{cy - half},{cx + half},{cy + half}&bboxSR={epsg}&imageSR={epsg}"
               f"&size={n},{n}&format=tiff&pixelType=S16&interpolation=RSP_NearestNeighbor&f=image")
        tif.write_bytes(_get(url))
    with rasterio.open(tif) as ds:
        a = ds.read(1)
    lut = np.zeros(65536, np.uint8)
    for v, p in phys.items():
        if p in CLASS:
            lut[v & 0xFFFF] = CLASS[p]
    cls = lut[a.astype(np.int64) & 0xFFFF]
    plut = np.zeros(65536, np.uint8)
    for v, k in pal_of.items():
        plut[v & 0xFFFF] = k
    pid = plut[a.astype(np.int64) & 0xFFFF]
    out = _fsp.REGIONS / slug / "forest_type.png"
    # R: conifer / hardwood / mixed; G: national palette index (veg_palettes.json); B unused
    Image.fromarray(np.dstack([cls, pid, np.zeros_like(cls)])).save(out, optimize=True)
    tree = cls > 0
    share = {k: round(float((cls == v).sum() / max(tree.sum(), 1)), 3) for k, v in CLASS.items()}
    m = reg.load(slug)
    m["files_extra"] = sorted(set(m.get("files_extra", [])) | {"forest_type.png"})
    reg.save(slug, m)
    reg.set_fields(slug, forest_type={"file": "forest_type.png", "half_m": half, "px_m": round(2 * half / n, 3),
                                      "classes": {"1": "conifer", "2": "hardwood", "3": "mixed"}, "share_of_treed": share,
                                      "treed": round(float(tree.mean()), 3),
                                      "palettes": pal_names, "palette_defs": {n: pal["palettes"][n] for n in pal_names},
                                      "fallback": pal["fallback"],
                                      "palette_share": {n: round(float((pid == k).mean()), 3) for k, n in enumerate(pal_names) if (pid == k).any()},
                                      "palette_share_treed": {n: round(float((pid[tree] == k).mean()), 3) for k, n in enumerate(pal_names) if (pid[tree] == k).any()}})
    reg.add_source(slug, {"name": "LANDFIRE LF2024 Existing Vegetation Type (EVT_PHYS)", "url": SERVICE,
                          "licence": "public domain (USGS / USDA Forest Service)", "attributes": CSV_URL,
                          "used_for": "forest_type.png: conifer / hardwood / mixed per 30 m (tree model choice)"})
    return {"px": n, "treed": round(float(tree.mean()), 3), "share_of_treed": share,
            "palette_share_treed": reg.load(slug)["forest_type"]["palette_share_treed"]}


def st_forest_type(r: Region) -> dict:
    return bake(r.slug)


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(ROOT_DIR / "tools"))
    print(json.dumps(bake(sys.argv[1]), indent=1))
