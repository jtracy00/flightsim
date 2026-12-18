"""Contact sheet of a capture folder: tools/.venv/bin/python -I tools/sheet.py renders/<tag> [shot ...] -> renders/<tag>_sheet.jpg"""
import sys
from pathlib import Path
from PIL import Image, ImageDraw

d = Path(sys.argv[1])
names = sys.argv[2:] or sorted(p.stem for p in d.glob("*.png"))
W, H = 800, 500
sheet = Image.new("RGB", (W * 2, H * ((len(names) + 1) // 2)))
for k, n in enumerate(names):
    im = Image.open(d / f"{n}.png").convert("RGB").resize((W, H))
    dr = ImageDraw.Draw(im)
    dr.rectangle((0, 0, 200, 18), fill=(0, 0, 0))
    dr.text((4, 3), n, fill=(255, 255, 255))
    sheet.paste(im, ((k % 2) * W, (k // 2) * H))
out = d.parent / f"{d.name}_sheet.jpg"
sheet.save(out, quality=85)
print(out)
