"""Runways for a baked world, straight from the FAA NASR airport data (public domain, U.S. Government).

    tools/.venv/bin/python tools/airfields.py knhk [path/to/APT_CSV.zip]

Writes regions/<name>/airfield.json: every paved runway within RADIUS_M of the world centre, with both
ends in the world frame (metres from centre_utm, x east, y north), surveyed elevations, width, displaced
thresholds and the published marking and lighting codes for each end. The renderer draws standard FAA
markings (AC 150/5340-1) from these numbers, so any airport in the NASR file gets crisp, correct runways
without per-site work. The runway paint in the imagery is only a blurred hint at close range.
"""
from __future__ import annotations

import csv
import io
import json
import sys
import zipfile
from pathlib import Path

from pyproj import Transformer

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ZIP = Path(__file__).resolve().parents[1] / "cache/sources/faa/26_Nov_2026_APT_CSV.zip"  # FAA NASR 28-day subscription, public domain
RADIUS_M = 120_000
FT = 0.3048
PAVED = ("ASPH", "CONC", "PEM", "BITU", "TURF-ASPH")


def rows(z: zipfile.ZipFile, name: str):
    with z.open(name) as f:
        yield from csv.DictReader(io.TextIOWrapper(f, "utf-8-sig"))


def num(v, default=0.0):
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def main(name: str, zpath: Path):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import region
    out_dir = region.region_dir(name)
    w = region.load(name)
    cx, cy = w["centre_utm"]
    tr = Transformer.from_crs(4326, w["epsg"], always_xy=True)
    z = zipfile.ZipFile(zpath)

    rwys = {}
    for r in rows(z, "APT_RWY.csv"):
        surf = r["SURFACE_TYPE_CODE"].upper()
        if not any(s in surf for s in PAVED) or "WATER" in surf:
            continue
        rwys[(r["SITE_NO"], r["RWY_ID"])] = r
    ends: dict = {}
    for e in rows(z, "APT_RWY_END.csv"):
        k = (e["SITE_NO"], e["RWY_ID"])
        if k not in rwys or not e["LAT_DECIMAL"]:
            continue
        x, y = tr.transform(num(e["LONG_DECIMAL"]), num(e["LAT_DECIMAL"]))
        ends.setdefault(k, []).append((e, x - cx, y - cy))

    out = []
    for k, pair in ends.items():
        if len(pair) != 2:
            continue
        (ea, xa, ya), (eb, xb, yb) = pair
        if min(xa * xa + ya * ya, xb * xb + yb * yb) > RADIUS_M ** 2:
            continue
        r = rwys[k]

        def end(e):
            return {
                "id": e["RWY_END_ID"],
                "elev_m": round(num(e["RWY_END_ELEV"]) * FT, 2),
                "displaced_m": round(num(e["DISPLACED_THR_LEN"]) * FT, 1),
                "marking": e["RWY_MARKING_TYPE_CODE"] or "BSC",   # PIR precision, NPI non-precision, BSC basic
                "ils": e["ILS_TYPE"],
                "als": e["APCH_LGT_SYSTEM_CODE"],
                "vgsi": e["VGSI_CODE"],
                "centreline_lights": e["CNTRLN_LGTS_AVBL_FLAG"] == "Y",
                "tdz_lights": e["TDZ_LGT_AVBL_FLAG"] == "Y",
                "reil": e["RWY_END_LGTS_FLAG"] == "Y",
            }
        out.append({
            "airport": r["ARPT_ID"], "id": r["RWY_ID"], "surface": r["SURFACE_TYPE_CODE"],
            "width_m": round(num(r["RWY_WIDTH"]) * FT, 2), "length_m": round(num(r["RWY_LEN"]) * FT, 1),
            "edge_lights": r["RWY_LGT_CODE"],
            "a": [round(xa, 2), round(ya, 2)], "b": [round(xb, 2), round(yb, 2)],
            "end_a": end(ea), "end_b": end(eb),
        })
    out.sort(key=lambda q: (q["airport"], q["id"]))
    (out_dir / "airfield.json").write_text(json.dumps({"source": "FAA NASR APT (public domain), " + zpath.name,
                                                       "runways": out}, indent=1))
    m = region.load(name)
    m["files_extra"] = sorted(set(m.get("files_extra", [])) | {"airfield.json"})
    m["sealed"] = False
    region.save(name, m)
    region.add_source(name, {"name": f"FAA NASR airport data ({zpath.name})", "url": "https://www.faa.gov/air_traffic/flight_info/aeronav/aero_data/NASR_Subscription/",
                             "licence": "public domain (FAA)", "used_for": "airfield.json runways"})
    print(f"{len(out)} paved runways at {len({q['airport'] for q in out})} airports -> {out_dir / 'airfield.json'}")


if __name__ == "__main__":
    main(sys.argv[1], Path(sys.argv[2]) if len(sys.argv) > 2 else DEFAULT_ZIP)
