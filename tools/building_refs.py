"""Public-domain / CC0 reference photos of buildings for WORKPLAN 5B.1, from Wikimedia Commons categories.

Only files whose own licence (Commons extmetadata LicenseShortName) is public domain or CC0 are kept: US Navy and
other federal photos, HABS/HAER (Library of Congress), NARA scans, and photographers' PD/CC0 uploads. Photos go to
reference/regions/photos/buildings/<type>/ (git-ignored); the ledger reference/regions/buildings_refs_ledger.json
(tracked) records file, page, licence, author, date and the source category for every one.

    tools/.venv/bin/python -I tools/building_refs.py                 # every type, up to --per photos each
    tools/.venv/bin/python -I tools/building_refs.py --type nyc_street --per 20
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reference" / "regions" / "photos" / "buildings"
LEDGER = ROOT / "reference" / "regions" / "buildings_refs_ledger.json"
API = "https://commons.wikimedia.org/w/api.php"
UA = {"User-Agent": "building-reference-fetch/1.0"}
WIDTH = 1600

# type -> Commons categories (subcategories one level down are searched too)
TYPES = {
    "pax_base": ["Naval Air Station Patuxent River", "Aerial photographs of Naval Air Station Patuxent River",
                 "Buildings in Naval Air Station Patuxent River"],
    "hangar": ["Aircraft hangars in Maryland", "Hangars of the United States Navy", "Aircraft hangars in the United States"],
    "md_house": ["Houses in St. Mary's County, Maryland", "Houses in Calvert County, Maryland", "Houses in Charles County, Maryland",
                 "Houses in Anne Arundel County, Maryland"],
    "md_commercial": ["Lexington Park, Maryland", "California, Maryland", "Shopping centers in Maryland", "Strip malls in the United States"],
    "nyc_aerial": ["Aerial photographs of Lower Manhattan", "Aerial photographs of Manhattan", "Lower Manhattan skyline"],
    "nyc_street": ["Streets in the Financial District, Manhattan", "Wall Street", "Broadway (Manhattan)", "Streets in Tribeca"],
    "nyc_tower": ["Skyscrapers in Lower Manhattan", "Skyscrapers in the Financial District, Manhattan",
                  "Historic American Buildings Survey of New York City"],
    "nyc_rooftop": ["Water towers in Manhattan", "Water towers in New York City", "Rooftops of Manhattan", "Rooftops in New York City"],
}
OK = re.compile(r"^(public domain|pd\b|pd-|cc0)", re.I)


def api(**p):
    p.update(format="json", formatversion=2)
    for k in range(6):
        time.sleep(1.0)                          # Commons asks bots to pace themselves
        r = requests.get(API, params=p, headers=UA, timeout=60)
        if r.status_code == 429 or r.status_code >= 500:
            time.sleep(float(r.headers.get("Retry-After", 0) or 0) + 5 * 2 ** k)
            continue
        r.raise_for_status()
        return r.json()
    r.raise_for_status()


def members(cat: str, kind: str, limit: int = 500) -> list[str]:
    out, cont = [], {}
    while len(out) < limit:
        d = api(action="query", list="categorymembers", cmtitle=f"Category:{cat}", cmtype=kind, cmlimit=500, **cont)
        out += [m["title"] for m in d.get("query", {}).get("categorymembers", [])]
        if "continue" not in d:
            break
        cont = d["continue"]
    return out


def info(titles: list[str]) -> list[dict]:
    out = []
    for k in range(0, min(len(titles), 600), 40):
        d = api(action="query", titles="|".join(titles[k:k + 40]), prop="imageinfo",
                iiprop="url|extmetadata|size|mime", iiurlwidth=WIDTH)
        for p in d.get("query", {}).get("pages", []):
            ii = (p.get("imageinfo") or [None])[0]
            if ii:
                out.append({"title": p["title"], **ii})
    return out


def clean(s: str) -> str:
    return re.sub(r"<[^>]+>", "", s or "").strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--type", choices=sorted(TYPES))
    ap.add_argument("--per", type=int, default=15, help="photos per type")
    a = ap.parse_args()
    ledger = json.loads(LEDGER.read_text()) if LEDGER.exists() else []
    have = {e["page"] for e in ledger}
    for t in ([a.type] if a.type else TYPES):
        got = sum(1 for e in ledger if e["type"] == t)
        cand: list[tuple[str, str]] = []
        for cat in TYPES[t]:
            try:
                files = members(cat, "file")
                for sub in members(cat, "subcat", 50)[:20]:
                    files += members(sub.split(":", 1)[1], "file", 200)
            except requests.HTTPError as e:
                print(f"  {cat}: {e}")
                continue
            cand += [(f, cat) for f in files]
        seen, uniq = set(), []
        for f, c in cand:
            if f not in seen:
                seen.add(f)
                uniq.append((f, c))
        src = dict(uniq)
        kept = 0
        for ii in info([f for f, _ in uniq]):
            if got >= a.per:
                break
            m = ii.get("extmetadata", {})
            lic = clean(m.get("LicenseShortName", {}).get("value", ""))
            page = ii["descriptionurl"]
            if not OK.match(lic) or page in have or ii.get("mime") not in ("image/jpeg", "image/png", "image/tiff"):
                continue
            if ii.get("width", 0) < 1000:
                continue
            name = re.sub(r"[^A-Za-z0-9._-]+", "_", ii["title"].split(":", 1)[1])[:120]
            name = re.sub(r"\.(tiff?|png)$", ".jpg", name, flags=re.I) if ii.get("thumburl") else name
            dst = OUT / t / name
            dst.parent.mkdir(parents=True, exist_ok=True)
            r = requests.get(ii.get("thumburl") or ii["url"], headers=UA, timeout=120)
            if r.status_code != 200:
                continue
            dst.write_bytes(r.content)
            ledger.append({"type": t, "file": f"buildings/{t}/{name}", "title": ii["title"], "page": page, "licence": lic,
                           "author": clean(m.get("Artist", {}).get("value", ""))[:200],
                           "date": clean(m.get("DateTimeOriginal", {}).get("value", ""))[:40],
                           "category": src[ii["title"]], "bytes": len(r.content), "source_px": [ii.get("width"), ii.get("height")]})
            have.add(page)
            got += 1
            kept += 1
            time.sleep(0.3)
        print(f"{t}: +{kept}, {got} in ledger ({len(uniq)} candidates)")
        LEDGER.write_text(json.dumps(ledger, indent=1))


if __name__ == "__main__":
    main()
