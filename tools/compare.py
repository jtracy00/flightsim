"""Side-by-side look check: web render vs the UE render of the same camera preset.

    tools/.venv/bin/python tools/compare.py guntersville_island approach heli ...

Reads renders/web_<shot>.png and ~/Documents/UE/screenshots/<AOI dir>/<nn>_<shot>.jpg (or closeup_<shot>),
writes renders/compare_<shot>.jpg (UE left, web right) and prints mean colour per image region
(sky / upper / lower half) so tone differences are measurable, not just eyeballed.
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
UE_SHOTS = Path.home() / "Documents" / "UE" / "screenshots"
DIRS = {"guntersville_island": "Guntersville", "lexpark_2km": "LexPark"}


def find_ue(aoi: str, shot: str):
    d = UE_SHOTS / DIRS.get(aoi, aoi)
    for p in sorted(d.glob("*.jpg")):
        stem = p.stem
        if stem == shot or stem.endswith("_" + shot) and (stem.split("_", 1)[0].isdigit() or stem.startswith("closeup")):
            return p
    return None


def stats(im: Image.Image) -> str:
    a = np.asarray(im.convert("RGB")).astype(float)
    h = a.shape[0]
    parts = {"top": a[: h // 3], "mid": a[h // 3: 2 * h // 3], "bot": a[2 * h // 3:]}
    return "  ".join(f"{k} {v.reshape(-1, 3).mean(0).round(0).astype(int).tolist()}" for k, v in parts.items())


def main(aoi: str, shots: list[str]):
    for s in shots:
        web = ROOT / "renders" / f"web_{s}.png"
        ue = find_ue(aoi, s)
        if not web.exists() or ue is None:
            print(f"{s}: missing {'web' if not web.exists() else 'UE'} image")
            continue
        a = Image.open(ue).convert("RGB")
        b = Image.open(web).convert("RGB").resize(a.size)
        out = Image.new("RGB", (a.width * 2, a.height))
        out.paste(a, (0, 0))
        out.paste(b, (a.width, 0))
        dr = ImageDraw.Draw(out)
        dr.text((12, 10), f"UE  {ue.name}", fill=(255, 255, 255))
        dr.text((a.width + 12, 10), f"web  {web.name}", fill=(255, 255, 255))
        dst = ROOT / "renders" / f"compare_{s}.jpg"
        out.save(dst, quality=90)
        print(f"{s}:\n  UE  {stats(a)}\n  web {stats(b)}\n  -> {dst}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
