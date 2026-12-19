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
import os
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

# type -> sources: ("cat", category, subcategory depth) or ("highsmith", title regex) over the Carol M. Highsmith
# archive (Library of Congress, public domain). Only photos dated MIN_YEAR or later (the sim shows today's
# buildings), and none whose title says interior, detail, drawing, portrait and the like.
YEARS = range(2008, 2027)
TYPES = {
    "pax_base": [("cat", "Naval Air Station Patuxent River", 2), ("cat", "Lexington Park, Maryland", 1)],
    "hangar": [("highsmith", r"hangar"), ("cat", "Naval Air Station Patuxent River", 2)],
    # Mid-Atlantic suburbs build alike: Maryland, Virginia, Delaware, Pennsylvania and New Jersey houses all count
    "md_house": [("highsmith", r"(maryland|virginia|delaware|pennsylvania|new jersey).*\b(house|houses|home|homes|neighborhood|street|residential|subdivision|suburb|suburban|townhouses?|cottage|farmhouse|bungalow)\b|\b(house|houses|home|homes|neighborhood|residential|suburb|suburban|townhouses?)\b.*(maryland|virginia|delaware|pennsylvania|new jersey)"),
                 ("cat", "Houses in Maryland", 2), ("cat", "Houses in St. Mary's County, Maryland", 1),
                 ("cat", "Houses in Calvert County, Maryland", 1), ("cat", "Houses in Anne Arundel County, Maryland", 1),
                 ("cat", "Houses in Virginia", 1)],
    "nyc_rowhouse": [("cat", "Brownstones in Brooklyn", 1), ("cat", "Row houses in Brooklyn", 1),
                     ("cat", "Row houses in Manhattan", 1), ("cat", "Tenements in New York City", 1),
                     ("highsmith", r"(brooklyn|harlem|manhattan|queens|bronx|new york city).*\b(brownstone|row ?house|rowhouse|townhouse|tenement|apartment)")],
    "md_commercial": [("cat", "Lexington Park, Maryland", 1), ("cat", "Shopping centers in Maryland", 1),
                      ("cat", "Strip malls in the United States", 1),
                      ("highsmith", r"(virginia|delaware|pennsylvania|new jersey).*\b(shopping center|strip mall|store|main street|diner|gas station)\b"),
                      ("highsmith", r"maryland.*\b(shopping|strip|store|mall|commercial|main street|downtown|diner|gas station)\b")],
    # post-war suburbs like the ones around Pax (vinyl, asphalt shingle, split-levels, ranches, colonials); the
    # md_house pull is mostly historic homes
    "md_suburb": [("cat", "Vinyl siding", 2), ("cat", "Split-level houses in the United States", 1),
                  ("cat", "Ranch-style houses in the United States", 1), ("cat", "Houses in Montgomery County, Maryland", 1),
                  ("cat", "Houses in Prince George's County, Maryland", 1), ("cat", "Houses in Charles County, Maryland", 1),
                  ("cat", "Bowie, Maryland", 1), ("cat", "Levittown, Pennsylvania", 1), ("cat", "Asphalt shingle roofs", 1)],
    "nyc_aerial": [("cat", "Aerial photographs of Manhattan, New York City", 1),
                   ("highsmith", r"(aerial|from above|skyline).*(manhattan|new york city)|(manhattan|new york city).*(aerial|skyline)")],
    # the place must be named as New York: "Broadway and 14th Street" alone matched Galveston and Oklahoma City
    "nyc_street": [("highsmith", r"(manhattan|new york city|new york, new york|brooklyn).*\b(street|avenue|building|buildings|block|facade|façade|storefront|apartment|loft|tenement|row|corner)\b"),
                   *[("cat", f"Financial District, Manhattan in {y}", 0) for y in reversed(YEARS)]],
    "nyc_tower": [("cat", f"Lower Manhattan in {y}", 0) for y in reversed(YEARS)],
    "nyc_rooftop": [("cat", "Water towers in New York City", 1), ("highsmith", r"(rooftop|roof|water tower).*(manhattan|new york city)")],
}
MIN_YEAR = YEARS[0]
# facades change slowly: street and house types take photos from 1990 on (towers and aerials stay at 2008+)
MIN_YEAR_BY = {"nyc_street": 1990, "nyc_rowhouse": 1990, "md_house": 1990, "md_commercial": 1990, "md_suburb": 1990}
SKIP = re.compile(r"nyse|nasdaq|stock exchange|\bbell\b|visits|administrator|secretary|crew|rings|obama|shooting|evidence|"
                  r"state_of_the_union|brochure|signing|ceremony|oldsmobile|"
                  r"interior|\broom\b|hallway|stair|attic|detail|drawing|painting|portrait|plan\b|elevation|campaign|patch|"
                  r"emblem|logo|ceremony|speaks|change of command|award|map\b|diagram|night|parade|museum|exhibit|statue|"
                  r"memorial|plaque|sign\b|aircraft|helicopter|f-35|f-18|f/a-18|p-8", re.I)
HIGHSMITH = "Photographs by Carol M. Highsmith"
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


_HS: list[str] = []


def highsmith() -> list[str]:
    """Every file title in the Highsmith category (~31k), cached for the run and in cache/."""
    cache = ROOT / "cache" / "commons_highsmith_titles.json"
    if not _HS:
        if cache.exists() and time.time() - cache.stat().st_mtime < 30 * 86400:
            _HS.extend(json.loads(cache.read_text()))
        else:
            _HS.extend(members(HIGHSMITH, "file", 100000))
            cache.write_text(json.dumps(_HS))
    return _HS


def year_of(m: dict, title: str) -> int:
    for v in (m.get("DateTimeOriginal", {}).get("value", ""), m.get("DateTime", {}).get("value", ""), title):
        ys = [int(y) for y in re.findall(r"(?<!\d)(18\d\d|19\d\d|20[0-2]\d)(?!\d)", clean(v))]
        if ys:
            return min(ys)
    nv = re.search(r"\b(\d{2})(\d{2})(\d{2})-[NFDAMG]-", title)       # US military photo id: yymmdd-N-...
    return 2000 + int(nv.group(1)) if nv else 0


def info(titles: list[str]) -> list[dict]:
    out = []
    for k in range(0, min(len(titles), 1200), 40):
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
        got = sum(1 for e in ledger if e["type"] == t and not e.get("rejected"))   # rejected pulls stay in the ledger (never refetched) but do not count
        cand: list[tuple[str, str]] = []
        for kind, what, *rest in TYPES[t]:
            try:
                if kind == "highsmith":
                    rx = re.compile(what, re.I)
                    cand += [(f, HIGHSMITH) for f in highsmith() if rx.search(f)]
                    continue
                cats = [what]
                for _ in range(rest[0]):
                    cats += [c.split(":", 1)[1] for cc in list(cats) for c in members(cc, "subcat", 100)[:30]]
                for c in dict.fromkeys(cats):
                    cand += [(f, c) for f in members(c, "file", 500)]
            except requests.HTTPError as e:
                print(f"  {what}: {e}")
        cand = [(f, c) for f, c in cand if not SKIP.search(f)]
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
            if ii.get("width", 0) < 1000 or year_of(m, ii["title"]) < MIN_YEAR_BY.get(t, MIN_YEAR):
                continue
            stem, ext = os.path.splitext(re.sub(r"[^A-Za-z0-9._-]+", "_", ii["title"].split(":", 1)[1]))
            name = stem[:110] + ext           # keep the extension: a cut at 120 characters dropped it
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
