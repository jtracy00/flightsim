"""Hand labels for the building gates (WORKPLAN 5B.2 precision/recall, 5B.3 roof form), for bldg_label.html.

    tools/.venv/bin/python -I tools/bldg_labels.py <region> [--roofs 100] [--chips 25]   # cut the set
    tools/.venv/bin/python -I tools/bldg_labels.py <region> --score                      # score your answers

Roofs: building parts drawn at random from the region's records (weighted so pitched and arched forms get a fair
share, not 90 % flat), each on a photo crop with its outline. You say whether the outline sits on a real building
and what the roof is; the detected form is not shown. Chips: 120 m squares around built-up spots with every
outline drawn; you click each building that has no outline. Precision = outlines on real buildings; recall =
outlined buildings over outlined + missed, in the chips.

Crops go to cache/labels/<region>/bldg/ (rebuilt any time), the set to reference/labels/<region>/bldg_set.json
and your answers to reference/labels/<region>/bldg_answers.json (both tracked: our own work on PD imagery).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bldg  # noqa: E402
import metrics  # noqa: E402
import region  # noqa: E402

ROOT_DIR = Path(__file__).resolve().parents[1]
PX = 512


def records(slug: str) -> list:
    out = []
    for f in sorted((region.region_dir(slug) / "b").glob("*.json")):
        for r in json.loads(f.read_text())["b"]:
            inf = bldg.rec_info(r)
            if len(inf["ring"]) >= 3:
                out.append(inf)
    return out


def crop(slug: str, cx: float, cy: float, size_m: float, rings: list, dst: Path) -> dict:
    a, L, px = metrics.ortho(slug, cx, cy, size_m, size_m, (PX, PX))
    Image.fromarray(a.astype(np.uint8)).save(dst, quality=90)
    m = size_m / PX
    to = lambda x, y: [round((x - (cx - size_m / 2)) / m, 1), round(((cy + size_m / 2) - y) / m, 1)]
    return {"img": dst.name, "m_per_px": round(m, 4), "rings": [[to(x, y) for x, y in ring] for ring in rings]}


def cut(slug: str, n_roofs: int, n_chips: int, seed: int = 61):
    rng = np.random.default_rng(seed)
    recs = records(slug)
    raw = [r for f in sorted((region.region_dir(slug) / "b").glob("*.json")) for r in json.loads(f.read_text())["b"]
           if len(bldg.rec_info(r)["ring"]) >= 3]
    wings = [[q[4] for q in (r.get("q") or [])] or [r["f"]] for r in raw]
    out_dir = ROOT_DIR / "cache" / "labels" / slug / "bldg"
    out_dir.mkdir(parents=True, exist_ok=True)
    forms = np.array([r["form"] for r in recs])
    w = np.where(forms == bldg.FLAT, 1.0, 6.0)
    w /= w.sum()
    pick = rng.choice(len(recs), size=min(n_roofs, len(recs)), replace=False, p=w)
    items = []
    for k, i in enumerate(pick):
        r = recs[i]
        xs, ys = zip(*r["ring"])
        cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
        size = max(40.0, 1.6 * max(max(xs) - min(xs), max(ys) - min(ys)))
        it = crop(slug, cx, cy, size, [r["ring"]], out_dir / f"roof_{k:03d}.jpg")
        items.append({"id": f"roof_{k:03d}", **it, "centre": [round(cx, 2), round(cy, 2)], "size_m": round(size, 2),
                      "det_form": bldg.FORMS[r["form"]], "det_type": r["type"],
                      "eave_m": round(r["eave"], 1), "ridge_m": round(r["ridge"], 1)})
    # chips: centred on random parts (so they land where things are built), all outlines in view
    cents = np.array([[np.mean([p[0] for p in r["ring"]]), np.mean([p[1] for p in r["ring"]])] for r in recs])
    chips = []
    for k, i in enumerate(rng.choice(len(recs), size=min(n_chips, len(recs)), replace=False)):
        cx, cy = cents[i]
        S = 120.0
        near = np.nonzero((np.abs(cents[:, 0] - cx) < S) & (np.abs(cents[:, 1] - cy) < S))[0]
        it = crop(slug, cx, cy, S, [recs[j]["ring"] for j in near], out_dir / f"chip_{k:03d}.jpg")
        chips.append({"id": f"chip_{k:03d}", **it, "centre": [round(float(cx), 1), round(float(cy), 1)]})
    dst = ROOT_DIR / "reference" / "labels" / slug / "bldg_set.json"
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps({"region": slug, "forms": bldg.FORMS, "roofs": items, "chips": chips}, indent=1))
    print(f"{len(items)} roofs, {len(chips)} chips -> {dst} (open /bldg_label.html?region={slug})")


def score(slug: str):
    base = ROOT_DIR / "reference" / "labels" / slug
    st = json.loads((base / "bldg_set.json").read_text())
    ans = json.loads((base / "bldg_answers.json").read_text())
    real = ok_form = formed = judged = 0
    by_form: dict = {}
    for it in st["roofs"]:
        a = ans.get("roofs", {}).get(it["id"])
        if not a or not a.get("outline"):
            continue
        judged += 1
        if a["outline"] in ("match", "off"):
            real += 1
            if a.get("form") and a["form"] != "unsure":
                formed += 1
                hit = a["form"] == it["det_form"]
                ok_form += hit
                b = by_form.setdefault(a["form"], [0, 0])
                b[0] += hit
                b[1] += 1
    outlined = missed = 0
    for ch in st["chips"]:
        a = ans.get("chips", {}).get(ch["id"])
        if a is None or not a.get("done"):
            continue
        outlined += len(ch["rings"])
        missed += len(a.get("missed", []))
    prec = real / judged if judged else None
    # recall over the chips: outlined parts, discounted by the precision, over those plus the missed ones
    tp = outlined * (prec if prec is not None else 1.0)
    rec = tp / (tp + missed) if tp + missed else None
    res = {"roofs_judged": judged, "precision": None if prec is None else round(prec, 3),
           "recall": None if rec is None else round(rec, 3),
           "form_accuracy": round(ok_form / formed, 3) if formed else None, "forms_labelled": formed,
           "by_form": {f: f"{h}/{n}" for f, (h, n) in sorted(by_form.items())}}
    res["now"] = rescore(slug, st, ans)
    (base / "bldg_score.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


def rescore(slug: str, st: dict, ans: dict) -> dict | None:
    """Your roof-shape answers against the current build: the part(s) now under each labelled outline. 'mixed'
    counts as right when two or more pitched parts now cover the roof."""
    from shapely.geometry import Polygon
    from shapely.strtree import STRtree
    recs = records(slug)
    raw = [r for f in sorted((region.region_dir(slug) / "b").glob("*.json")) for r in json.loads(f.read_text())["b"]
           if len(bldg.rec_info(r)["ring"]) >= 3]
    wings = [[q[4] for q in (r.get("q") or [])] or [r["f"]] for r in raw]
    polys = [Polygon(r["ring"]).buffer(0) for r in recs]
    tree = STRtree(polys)
    hit = n = 0
    by: dict = {}
    for it in st["roofs"]:
        a = ans.get("roofs", {}).get(it["id"])
        if not a or a.get("outline") not in ("match", "off") or not a.get("form") or a["form"] == "unsure" or "centre" not in it:
            continue
        cx, cy, size = it["centre"][0], it["centre"][1], it["size_m"]
        m = size / PX
        ring = Polygon([((c - 0.0) * m + cx - size / 2, cy + size / 2 - r * m) for c, r in it["rings"][0]]).buffer(0)
        over = [(polys[k].intersection(ring).area, k) for k in tree.query(ring)]
        over = [(o, k) for o, k in over if o > 0.2 * polys[k].area]
        if not over:
            ok = False
            now = "none"
        else:
            forms = [bldg.FORMS[recs[k]["form"]] for o, k in sorted(over, reverse=True)]
            wf = [bldg.FORMS[f] for o, k in over for f in wings[k]]          # every wing of every part under it
            pitched = [f for f in wf if f != "flat"]
            now = forms[0] if len(pitched) < 2 else forms[0] + "+"
            ok = (len(pitched) >= 2) if a["form"] == "mixed" else (a["form"] == forms[0])
        n += 1
        hit += ok
        b = by.setdefault(a["form"], [0, 0, {}])
        b[0] += ok
        b[1] += 1
        b[2][now] = b[2].get(now, 0) + 1
    if not n:
        return None
    return {"form_accuracy": round(hit / n, 3), "forms_labelled": n,
            "by_form": {f: f"{h}/{c} (now: {', '.join(f'{k} {v}' for k, v in sorted(d.items()))})" for f, (h, c, d) in sorted(by.items())}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("region")
    ap.add_argument("--roofs", type=int, default=100)
    ap.add_argument("--chips", type=int, default=25)
    ap.add_argument("--score", action="store_true")
    a = ap.parse_args()
    score(a.region) if a.score else cut(a.region, a.roofs, a.chips)


if __name__ == "__main__":
    main()
