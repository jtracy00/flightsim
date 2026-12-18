"""Debug view of building records over the photo: outlines coloured by roof form, rectangles, objects.

    tools/.venv/bin/python -I tools/bldg_debug.py <region> <records.json> <cx> <cy> <size_m> <out.jpg>
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).parent))
import bldg  # noqa: E402
from metrics import ortho  # noqa: E402

COL = {bldg.FLAT: (255, 255, 255), bldg.SHED: (255, 160, 0), bldg.GABLE: (255, 0, 0), bldg.HIP: (0, 200, 255),
       bldg.HALF_HIP: (0, 120, 255), bldg.GAMBREL: (200, 0, 200), bldg.MANSARD: (255, 0, 160), bldg.PYRAMID: (0, 255, 0),
       bldg.ARCHED: (255, 255, 0), bldg.DOME: (120, 255, 120)}


def main():
    reg, path, cx, cy, size, out = sys.argv[1], sys.argv[2], *map(float, sys.argv[3:6]), sys.argv[6]
    px = 1600
    img = Image.fromarray(ortho(reg, cx, cy, size, size, (px, px))[0].astype(np.uint8)).convert("RGB")
    d = ImageDraw.Draw(img)
    s = px / size
    P = lambda x, y: ((x - cx + size / 2) * s, (cy + size / 2 - y) * s)
    recs = json.loads(Path(path).read_text())["b"]
    for r in recs:
        ring = bldg.rec_ring(r)
        if not ring:
            continue
        c = COL.get(r["f"], (128, 128, 128)) if isinstance(r, dict) else (255, 255, 255)
        d.polygon([P(*q) for q in ring], outline=c, width=2)
        if isinstance(r, dict):
            for h in r.get("h", []):
                d.polygon([P(h[k], h[k + 1]) for k in range(0, len(h) - 1, 2)], outline=(255, 80, 80), width=2)
            for x in r.get("x", []):
                cx_, cy_ = P(x[1], x[2])
                rr = max(2, max(x[3], x[4]) * s)
                d.ellipse((cx_ - rr, cy_ - rr, cx_ + rr, cy_ + rr), outline=(255, 255, 0) if x[0] == 1 else (180, 180, 180))
            lx, ly = P(*np.mean(ring, 0))
            d.text((lx - 10, ly - 5), f"{bldg.FORMS[r['f']][:3]} {r['r']:.0f}", fill=c)
    img.save(out, quality=88)
    print(out)


if __name__ == "__main__":
    main()
