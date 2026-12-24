"""The four measured elevations of the Statue of Liberty, cropped to the figure, 1 bit a pixel (WORKPLAN 19.10).
  tools/.venv/bin/python -I tools/blender/liberty/refs.py <folder with the four sheets at 3840 px wide>
-> reference/landmarks/liberty/{S,N,E,W}.png. Sheets: HAER NY-138, 17 (north), 19 (east), 21 (south) and the west one of 36; ledger.json says where."""
import glob, os, sys
import numpy as np
from PIL import Image
Image.MAX_IMAGE_PIXELS = None
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../../reference/landmarks/liberty")
for v, n in dict(S="South", N="North", E="East", W="West").items():
    a = Image.open(glob.glob(os.path.join(sys.argv[1], f"C*{n}_Pedestal_Elevation*"))[0]).convert("L"); assert a.size == (3840, 5760)
    a.crop((1450, 600, 2650, 2860)).point(lambda p: 255 if p > 140 else 0).convert("1").save(os.path.join(OUT, f"{v}.png"), optimize=True)
