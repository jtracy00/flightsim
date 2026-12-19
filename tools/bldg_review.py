"""Before/after review sheet for building looks (WORKPLAN 5B.4): each shot as a row, before beside after, and a
strip of the census references for the region underneath, so the sim is judged against real photos.

    tools/.venv/bin/python -I tools/bldg_review.py --before b13_pax --after b28_pax --region pax \
        --shots house_8m,house_30m,suburb_150m --out renders/review_pax.jpg
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
CW, CH = 800, 500


def cell(p: Path, label: str) -> Image.Image:
    c = Image.new("RGB", (CW, CH + 22), "white")
    if p.exists():
        im = Image.open(p).convert("RGB")
        im.thumbnail((CW, CH))
        c.paste(im, ((CW - im.size[0]) // 2, 0))
    else:
        ImageDraw.Draw(c).text((10, CH // 2), f"missing: {p.name}", fill="black")
    ImageDraw.Draw(c).text((6, CH + 5), label, fill="black")
    return c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--before", required=True)
    ap.add_argument("--after", required=True)
    ap.add_argument("--region", required=True)
    ap.add_argument("--shots", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--refs", type=int, default=6, help="how many census references to show")
    a = ap.parse_args()
    shots = a.shots.split(",")
    rows = [(cell(ROOT / "renders" / a.before / f"{s}.png", f"before ({a.before}): {s}"),
             cell(ROOT / "renders" / a.after / f"{s}.png", f"after ({a.after}): {s}")) for s in shots]
    census = json.loads((ROOT / "reference/regions/buildings_census.json").read_text())["photos"]
    refs = [c for c in census if c.get("use") and c.get("region") == a.region][: a.refs]
    rw, rh = 2 * CW // max(len(refs), 1), 300
    sheet = Image.new("RGB", (2 * CW, len(rows) * (CH + 22) + (rh + 22 if refs else 0)), "white")
    for k, (b, f) in enumerate(rows):
        sheet.paste(b, (0, k * (CH + 22)))
        sheet.paste(f, (CW, k * (CH + 22)))
    y = len(rows) * (CH + 22)
    for k, c in enumerate(refs):
        p = ROOT / "reference/regions/photos" / c["file"]
        if not p.exists():
            continue
        im = Image.open(p).convert("RGB")
        im.thumbnail((rw - 4, rh))
        sheet.paste(im, (k * rw, y))
        ImageDraw.Draw(sheet).text((k * rw + 3, y + rh + 4), f"ref: {c.get('note', '')[:44]}", fill="black")
    sheet.save(ROOT / a.out, quality=86)
    print(a.out)


if __name__ == "__main__":
    main()
