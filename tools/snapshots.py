"""Snapshot gallery: a small, current set of pictures of every region, alone and with the jet.

    tools/.venv/bin/python -I tools/snapshots.py clean     # wipe renders/snapshots/ before a fresh round
    (then in the sim, per region: sim.snapshots() on the plain page, and again on ?fly=approach for the jet,
     for pax and nyc once more with &shots=night, for pax and boulder with &shots=season;
     add &cpages=896 so the imagery cache holds the whole view, and &shots=buildings for the nyc terrain.
     Each result says loaded: true/false; retake any false)
    tools/.venv/bin/python -I tools/snapshots.py index     # renders/snapshots/index.html + one contact sheet per region

renders/ is git-ignored except this gallery, which is committed. It is regenerated every work round, so it
always shows the current state, never a mix of old and new.
"""
from __future__ import annotations

import html
import shutil
import sys
import time
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "renders" / "snapshots"
ORDER = ["pax", "boulder", "nyc"]


def clean() -> None:
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)
    print(f"wiped {OUT}")


def sheet(region: Path) -> Path | None:
    pics = sorted(p for p in region.glob("*.png"))
    if not pics:
        return None
    # terrain by day, through the year, by night, then the jet
    pics.sort(key=lambda p: (p.stem.startswith("jet_"), p.stem.startswith("night_"), p.stem.startswith("season_"), p.stem))
    w, h, cols = 640, 400, 3
    rows = (len(pics) + cols - 1) // cols
    out = Image.new("RGB", (w * cols, h * rows), "white")
    d = ImageDraw.Draw(out)
    for k, p in enumerate(pics):
        im = Image.open(p).convert("RGB").resize((w, h))
        x, y = (k % cols) * w, (k // cols) * h
        out.paste(im, (x, y))
        d.rectangle([x, y, x + 8 * len(p.stem) + 10, y + 18], fill=(0, 0, 0))
        d.text((x + 5, y + 4), p.stem, fill=(255, 255, 255))
    f = OUT / f"{region.name}_sheet.jpg"
    out.save(f, quality=88)
    return f


def index() -> None:
    regions = sorted((p for p in OUT.iterdir() if p.is_dir()), key=lambda p: (ORDER.index(p.name) if p.name in ORDER else 99, p.name))
    parts = [f"<!doctype html><meta charset=utf-8><title>Snapshots</title>",
             "<style>body{font:15px system-ui;margin:24px;background:#eef1ee;color:#1d2420}"
             "h2{font-weight:600;margin:28px 0 8px}.g{display:grid;grid-template-columns:repeat(auto-fill,minmax(360px,1fr));gap:10px}"
             "figure{margin:0;background:#fff;border:1px solid #d5dbd6;border-radius:10px;overflow:hidden}"
             "img{width:100%;display:block}figcaption{padding:6px 10px;color:#4a544d}</style>",
             f"<h1>Snapshots</h1><p>Taken {time.strftime('%Y-%m-%d %H:%M')}. Terrain by day, through the year, by night, then with the jet.</p>"]
    for r in regions:
        sheet(r)
        pics = sorted(r.glob("*.png"), key=lambda p: (p.stem.startswith("jet_"), p.stem.startswith("night_"), p.stem.startswith("season_"), p.stem))
        parts.append(f"<h2>{html.escape(r.name)}</h2><div class=g>")
        for p in pics:
            parts.append(f"<figure><a href='{r.name}/{p.name}'><img src='{r.name}/{p.name}' loading=lazy></a>"
                         f"<figcaption>{html.escape(p.stem.replace('_', ' '))}</figcaption></figure>")
        parts.append("</div>")
    (OUT / "index.html").write_text("\n".join(parts))
    print(f"{OUT / 'index.html'}: {', '.join(f'{r.name} {len(list(r.glob('*.png')))}' for r in regions)}")


if __name__ == "__main__":
    {"clean": clean, "index": index}[sys.argv[1] if len(sys.argv) > 1 else "index"]()
