"""Real pictures beside the sim through the year, one sheet (WORKPLAN Phase 18).

usage: season_compare.py pairs.json out.jpg     pairs: [{"name", "photo", "sim", "crop": [x0,y0,x1,y1] of the photo (0-1, optional), "box", "sbox": land to measure (0-1)}]

Printed per pair, over the boxes: the brighter half's median red/green and blue/green (linear light), photo / sim, and the share of white.
"""
import json, sys
import numpy as np
from PIL import Image, ImageDraw

W, H = 800, 500
def load(p, crop=None):
    im = Image.open(p).convert("RGB")
    if crop:
        im = im.crop((int(crop[0] * im.width), int(crop[1] * im.height), int(crop[2] * im.width), int(crop[3] * im.height)))
    k = max(W / im.width, H / im.height)
    im = im.resize((round(im.width * k), round(im.height * k)), Image.LANCZOS)
    x, y = (im.width - W) // 2, (im.height - H) // 2
    return im.crop((x, y, x + W, y + H))
def stat(im, b):
    b = b or [0, 0, 1, 1]
    c = np.asarray(im.crop((int(b[0] * W), int(b[1] * H), int(b[2] * W), int(b[3] * H))).reduce(4), np.float32).reshape(-1, 3) / 255
    c = np.where(c < 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    y = c @ np.array([0.2126, 0.7152, 0.0722]); k = c[y >= np.median(y)] + 1e-4
    white = (c.min(1) > 0.35) & (c.max(1) < 1.35 * c.min(1) + 0.05)
    return f"r/g {np.median(k[:, 0] / k[:, 1]):.2f}  b/g {np.median(k[:, 2] / k[:, 1]):.2f}  white {white.mean() * 100:.0f}%"

if __name__ == "__main__":
    P = json.load(open(sys.argv[1])); out = Image.new("RGB", (W * 2, (H + 24) * len(P))); d = ImageDraw.Draw(out)
    for k, q in enumerate(P):
        a, b = load(q["photo"], q.get("crop")), load(q["sim"], q.get("scrop")); y = k * (H + 24)
        out.paste(a, (0, y + 24)); out.paste(b, (W, y + 24))
        sa, sb = stat(a, q.get("box")), stat(b, q.get("sbox"))
        d.text((8, y + 6), f"REAL  {q['name']}   {sa}", fill="white"); d.text((W + 8, y + 6), f"SIM   {sb}", fill="white")
        print(f"{q['name']:28} real {sa}   sim {sb}")
    out.save(sys.argv[2], quality=88)
