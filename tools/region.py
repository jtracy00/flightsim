"""Region folders: the one thing the sim loads (WORKPLAN.md 1.3).

    tools/.venv/bin/python -I tools/region.py info knhk
    tools/.venv/bin/python -I tools/region.py seal knhk       # after any build tool: file list, hashes, stats
    tools/.venv/bin/python -I tools/region.py verify knhk     # hashes, every indexed tile present, format version
    tools/.venv/bin/python -I tools/region.py migrate public/world/knhk knhk   # one-off: old world folder -> region
    tools/.venv/bin/python -I tools/region.py plan pax                # what data exists, cost estimate (tools/regions.json)
    tools/.venv/bin/python -I tools/region.py build pax               # plan -> fetch -> bake -> seal/verify, resumable
    tools/.venv/bin/python -I tools/region.py validate pax            # heights vs NGS marks, seams, GSD, size

Layout (everything the runtime needs, nothing else):

    regions/<slug>/
      manifest.json   format version, centre, grid, layers with their tile indexes, sources, build info,
                      file count/bytes and the sha256 of files.sha256
      files.sha256    "sha256  path" per file (shasum -a 256 -c compatible), written by seal
      h/ c/ m/        height, colour, material tiles (tools/webtiles.py)
      v/              vegetation tiles (tools/veg_tiles.py)
      b/              building records per level-9 tile (tools/buildings_tiles.py)
      airfield.json   runways (tools/airfields.py)
      (t/ roads/ surround/ arrive in Phases 2, 4 and 6)

Build tools write their outputs and their part of the manifest through this module (load / update_layer /
set_fields); `seal` then lists and hashes the files. The runtime (src/world.ts) reads manifest.json only, and
refuses a manifest whose format differs from REGION_FORMAT in src/region.ts.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import fspaths as _fsp  # noqa: E402  (FS_CACHE / FS_REGIONS)

ROOT = Path(__file__).resolve().parents[1]
REGIONS = _fsp.REGIONS
FORMAT = 1
MANIFEST = "manifest.json"
FILES = "files.sha256"

# layer -> (folder, file extension); the tile index lives in manifest["layers"][layer]["tiles"]
LAYERS = {"height": ("h", ".h16z"), "colour": ("c", ".avif"), "mask": ("m", ".webp"),
          "veg": ("v", ".webp"), "buildings": ("b", ".json"), "roads": ("r", ".json"),
          "trees": ("t", ".bin"), "understory": ("u", ".bin"),
          "hydro": ("hydro", ".json"), "features": ("f", ".json")}



def colour_tile(wdir, L, k):
    """A colour tile's path: AVIF in v2 regions, WebP in v1 (WORKPLAN 3.0)."""
    for ext in (".avif", ".webp"):
        p = Path(wdir) / "c" / str(L) / f"{k}{ext}"
        if p.exists():
            return p
    return Path(wdir) / "c" / str(L) / f"{k}.avif"

def region_dir(slug: str) -> Path:
    if not re.fullmatch(r"[a-z0-9][a-z0-9_\-]{0,63}", slug):
        raise SystemExit(f"bad region slug {slug!r}: lower-case letters, digits, - and _")
    return REGIONS / slug


def runtime_format() -> int:
    """The format version the runtime accepts (src/region.ts), so tools and runtime can't drift silently."""
    m = re.search(r"REGION_FORMAT\s*=\s*(\d+)", (ROOT / "src" / "region.ts").read_text())
    return int(m.group(1)) if m else -1


def load(slug: str) -> dict:
    p = region_dir(slug) / MANIFEST
    if not p.exists():
        raise SystemExit(f"no region {slug!r} ({p} missing)")
    return json.loads(p.read_text())


def save(slug: str, m: dict) -> None:
    d = region_dir(slug)
    d.mkdir(parents=True, exist_ok=True)
    tmp = d / (MANIFEST + ".part")
    tmp.write_text(json.dumps(m, indent=1))
    tmp.replace(d / MANIFEST)


def load_or_new(slug: str) -> dict:
    p = region_dir(slug) / MANIFEST
    return json.loads(p.read_text()) if p.exists() else {"format": FORMAT, "slug": slug, "layers": {}, "sources": []}


def set_fields(slug: str, **fields) -> dict:
    m = load_or_new(slug)
    m.update(fields)
    m["sealed"] = False
    save(slug, m)
    return m


def update_layer(slug: str, layer: str, **spec) -> dict:
    """Replace one layer's description (tiles index included); marks the manifest unsealed."""
    m = load_or_new(slug)
    folder, ext = LAYERS[layer]
    m.setdefault("layers", {})[layer] = {"dir": folder, "ext": ext, **spec}
    m["sealed"] = False
    save(slug, m)
    return m


def add_source(slug: str, src: dict) -> dict:
    """Record a data source (name, url, licence, date, used_for); replaces an entry with the same name."""
    m = load_or_new(slug)
    m["sources"] = [s for s in m.get("sources", []) if s.get("name") != src["name"]] + [src]
    save(slug, m)
    return m


def index(m: dict) -> dict:
    """The old index.json view ({"height": {L: {ij: [min, max]}}, "colour": ..., "mask": ...}) for tools."""
    return {k: m["layers"][k]["tiles"] for k in ("height", "colour", "mask") if k in m.get("layers", {})}


def tile_paths(m: dict):
    """Every tile file the manifest indexes, as paths relative to the region folder. A packed region (tools/pack.py)
    ships pack.bin + pack.json; its tiles are links to the build's working files and not part of it."""
    if m.get("pack"):
        yield from ("pack.bin", "pack.json", *m.get("files_extra", []))
        return
    for layer, spec in m.get("layers", {}).items():
        tiles = spec.get("tiles", {})
        if isinstance(tiles, dict) and tiles and all(isinstance(v, dict) for v in tiles.values()):   # per level
            for L, ks in tiles.items():
                for k in ks:
                    yield f"{spec['dir']}/{L}/{k}{spec['ext']}"
        else:                                                                                       # one level
            for k in tiles:
                yield f"{spec['dir']}/{spec['level']}/{k}{spec['ext']}" if spec.get("level_dirs") else f"{spec['dir']}/{k}{spec['ext']}"
    for f in m.get("files_extra", []):
        yield f


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def all_files(d: Path) -> list[str]:
    out = []
    for root, dirs, files in os.walk(d):
        dirs[:] = [x for x in dirs if not x.startswith(".")]
        for f in files:
            if f.startswith(".") or f.endswith(".part"):
                continue
            rel = os.path.relpath(os.path.join(root, f), d)
            if rel in (MANIFEST, FILES):
                continue
            out.append(rel.replace(os.sep, "/"))
    return sorted(out)


def git_rev() -> str:
    try:
        r = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], capture_output=True, text=True, timeout=10)
        dirty = subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain", "--", "tools"], capture_output=True, text=True, timeout=10).stdout.strip()
        return r.stdout.strip() + ("+dirty-tools" if dirty else "")
    except Exception:  # noqa: BLE001
        return "unknown"


def coverage(m: dict, spec: dict) -> dict:
    """Finest level and its extent in world metres (x0, y0, x1, y1, from the centre) for one layer."""
    tiles = spec.get("tiles", {})
    if isinstance(tiles, dict) and tiles and all(isinstance(v, dict) for v in tiles.values()):
        L = max(int(k) for k in tiles if tiles[k])
        keys = list(tiles[str(L)])
    else:
        L, keys = spec.get("level"), list(tiles)
    if L is None or not keys:
        return {}
    S, h = m["root"] / 2 ** L, m["root"] / 2
    ij = [tuple(map(int, k.split("_"))) for k in keys]
    i0, i1 = min(i for i, _ in ij), max(i for i, _ in ij)
    j0, j1 = min(j for _, j in ij), max(j for _, j in ij)
    return {"finest_level": L, "finest_m": round(S / m["cells"], 4) if spec.get("dir") in ("h", "c", "m") else None,
            "bounds_m": [-h + i0 * S, -h + j0 * S, -h + (i1 + 1) * S, -h + (j1 + 1) * S]}


def seal(slug: str) -> dict:
    """List and hash every file, record per-layer stats, mark sealed. Unindexed files are an error: the region
    must hold what the runtime needs and nothing else."""
    d = region_dir(slug)
    m = load(slug)
    files = all_files(d)
    indexed = set(tile_paths(m))
    stray = [f for f in files if f not in indexed]
    missing = sorted(indexed - set(files))
    if stray:
        raise SystemExit(f"seal {slug}: {len(stray)} files not in the manifest (e.g. {stray[:5]}); add them to a layer or files_extra, or remove them")
    if missing:
        raise SystemExit(f"seal {slug}: {len(missing)} indexed files missing (e.g. {missing[:5]})")
    t = time.time()
    with ThreadPoolExecutor(8) as ex:
        hashes = list(ex.map(lambda f: sha256(d / f), files))
    body = "".join(f"{h}  {f}\n" for h, f in zip(hashes, files))
    (d / FILES).write_text(body)
    stats = {}
    sizes = {f: (d / f).stat().st_size for f in files}
    packed = m.get("pack", {}).get("by", {})
    for layer, spec in m.get("layers", {}).items():
        if packed:                             # pack groups: a folder ("t") or a folder's level ("c13")
            b = sum(v for k, v in packed.items() if re.fullmatch(re.escape(spec["dir"]) + r"\d*", k))
            stats[layer] = {"files": 0, "bytes": b, **coverage(m, spec)}
            continue
        fs = [f for f in files if f.startswith(spec["dir"] + "/")]
        stats[layer] = {"files": len(fs), "bytes": sum(sizes[f] for f in fs), **coverage(m, spec)}
    m["format"] = FORMAT
    m["stats"] = stats
    m["files"] = {"list": FILES, "count": len(files), "bytes": sum(sizes.values()),
                  "sha256": hashlib.sha256(body.encode()).hexdigest()}
    m.setdefault("build", {})["sealed_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    m["build"]["tools_rev"] = git_rev()
    m["sealed"] = True
    save(slug, m)
    print(f"sealed {slug}: {len(files)} files, {sum(sizes.values()) / 1e6:.1f} MB, hashed in {time.time() - t:.1f} s")
    return m


def verify(slug: str, quick: bool = False) -> list[str]:
    """Problems found (empty = good): format, seal, file list hash, every indexed tile present and hashed,
    no unlisted files, and (unless quick) every file's sha256."""
    d = region_dir(slug)
    problems: list[str] = []
    try:
        m = load(slug)
    except SystemExit as e:
        return [str(e)]
    except json.JSONDecodeError as e:
        return [f"manifest.json is not valid JSON: {e}"]
    rf = runtime_format()
    if m.get("format") != FORMAT:
        problems.append(f"manifest format {m.get('format')} != tools format {FORMAT}")
    if m.get("format") != rf:
        problems.append(f"manifest format {m.get('format')} != runtime format {rf} (src/region.ts)")
    if not m.get("sealed"):
        problems.append("manifest not sealed (a build step changed it after the last seal): run region.py seal")
    for k in ("slug", "centre_utm", "epsg", "root", "cells", "layers"):
        if k not in m:
            problems.append(f"manifest lacks {k!r}")
    if m.get("slug") != slug:
        problems.append(f"manifest slug {m.get('slug')!r} != folder {slug!r}")
    fl = d / FILES
    if not fl.exists():
        return problems + [f"{FILES} missing"]
    body = fl.read_text()
    if hashlib.sha256(body.encode()).hexdigest() != m.get("files", {}).get("sha256"):
        problems.append(f"{FILES} does not match the manifest's hash (edited or stale)")
    listed = {}
    for line in body.splitlines():
        h, _, f = line.partition("  ")
        listed[f] = h
    indexed = set(tile_paths(m))
    present = set(all_files(d))
    for f in sorted(indexed - present)[:20]:
        problems.append(f"missing: {f}")
    if len(indexed - present) > 20:
        problems.append(f"... {len(indexed - present) - 20} more missing")
    for f in sorted(indexed - set(listed))[:20]:
        problems.append(f"indexed but not hashed: {f}")
    for f in sorted(present - indexed)[:20]:
        problems.append(f"unlisted file: {f}")
    if not quick:
        todo = sorted(set(listed) & present)
        with ThreadPoolExecutor(8) as ex:
            got = dict(zip(todo, ex.map(lambda f: sha256(d / f), todo)))
        bad = [f for f in todo if got[f] != listed[f]]
        for f in bad[:20]:
            problems.append(f"corrupt (sha256 differs): {f}")
        if len(bad) > 20:
            problems.append(f"... {len(bad) - 20} more corrupt")
    if m.get("pack") and not problems:
        idx = json.loads((d / "pack.json").read_text())
        end = max((e[0] + e[1] for e in idx["files"].values()), default=0)
        if end != (d / "pack.bin").stat().st_size:
            problems.append(f"pack.bin is {(d / 'pack.bin').stat().st_size} bytes, its index covers {end}")
        for name, spec in m["layers"].items():   # every indexed tile can be found: its unit, the finer level's, or itself
            t = spec.get("tiles", {})
            if not (isinstance(t, dict) and t and all(isinstance(v, dict) for v in t.values())):
                continue
            for L, ks in t.items():
                for k in ks:
                    i, j = map(int, k.split("_"))
                    if not (f"{spec['dir']}{L}/{i >> 2}_{j >> 2}" in idx["files"] or f"{spec['dir']}{int(L) + 1}/{i >> 1}_{j >> 1}" in idx["files"]
                            or f"{spec['dir']}/{L}/{k}{spec['ext']}" in idx["files"]):
                        problems.append(f"not in the pack: {name} {L}/{k}")
                        break
    for f in m.get("files_extra", []):
        if f.endswith(".json") and (d / f).exists():
            try:
                json.loads((d / f).read_text())
            except json.JSONDecodeError as e:
                problems.append(f"{f}: invalid JSON ({e})")
    return problems


# ------------------------------------------------------------------ one-off migration of the pre-region world folder
SOURCES_KNHK = [
    {"name": "USGS 3DEP elevation", "url": "https://elevation.nationalmap.gov/arcgis/rest/services/3DEPElevation/ImageServer",
     "licence": "public domain (USGS)", "fetched": "2026-12-04", "used_for": "height tiles h/ (1.25 m hero ring to 160 m horizon)"},
    {"name": "USDA NAIP (USGS TNM ImageServer)", "url": "https://imagery.nationalmap.gov/arcgis/rest/services/USGSNAIPImagery/ImageServer",
     "licence": "public domain (USDA FSA)", "fetched": "2026-12-04", "used_for": "colour and material tiles c/, m/ (0.625 m hero ring to 160 m)"},
    {"name": "USDA NAIP 0.3 m DOQQs m_3807645_{ne,nw,se,sw}, m_3807646_sw (MD 2023-07-29)",
     "url": "https://naip-analytic.s3.amazonaws.com (via the retired UE pipeline; local copy cache/sources/naip/knhk_hero_0.3m.tif)",
     "licence": "public domain (USDA FSA)", "date": "2023-07-29", "used_for": "colour/material level 13 inset (0.31 m)"},
    {"name": "USGS 3DEP lidar USGS_LPC_MD_VA_Sandy_NCR_2014_LAS_2015 (EPT)",
     "url": "https://s3-us-west-2.amazonaws.com/usgs-lidar-public/USGS_LPC_MD_VA_Sandy_NCR_2014_LAS_2015/ept.json",
     "licence": "public domain (USGS)", "date": "2014", "used_for": "vegetation v/ (canopy share) and building records b/"},
    {"name": "FAA NASR airport data (26_Nov_2026_APT_CSV.zip)", "url": "https://www.faa.gov/air_traffic/flight_info/aeronav/aero_data/NASR_Subscription/",
     "licence": "public domain (FAA)", "date": "2026-11-26", "used_for": "airfield.json runways"},
]


def migrate(src: Path, slug: str) -> None:
    """Move a pre-region world folder (world.json, index.json, h c m v b, v/veg.json, b/index.json, airfield.json)
    into regions/<slug>/ and fold its JSON indexes into manifest.json. The folded originals are kept in
    cache/<slug>/legacy_world_json/ for reference."""
    d = region_dir(slug)
    if d.exists():
        raise SystemExit(f"{d} exists")
    src = src.resolve()
    w = json.loads((src / "world.json").read_text())
    idx = json.loads((src / "index.json").read_text())
    veg = json.loads((src / "v" / "veg.json").read_text()) if (src / "v" / "veg.json").exists() else None
    bix = json.loads((src / "b" / "index.json").read_text()) if (src / "b" / "index.json").exists() else None
    keep = _fsp.CACHE / slug / "legacy_world_json"
    keep.mkdir(parents=True, exist_ok=True)
    for f in ("world.json", "index.json", "v/veg.json", "b/index.json"):
        if (src / f).exists():
            (keep / f.replace("/", "_")).write_bytes((src / f).read_bytes())
    shots = src / "shots"
    REGIONS.mkdir(exist_ok=True)
    os.rename(src, d)                          # same disk: instant, nothing copied
    for f in ("world.json", "index.json", "v/veg.json", "b/index.json"):
        if (d / f).exists():
            (d / f).unlink()
    if (d / "shots").exists():                 # shot lists are harness inputs, tracked in git, not region data
        sd = ROOT / "reference" / "regions" / "shots" / slug
        sd.mkdir(parents=True, exist_ok=True)
        for f in (d / "shots").iterdir():
            os.replace(f, sd / f.name)
        (d / "shots").rmdir()
    m = {"format": FORMAT, "slug": slug}
    m.update({k: v for k, v in w.items() if k not in ("sources", "levels")})
    m["region"] = {"radius_m": 9080, "note": "pre-region world built by tools/webtiles.py as nested rings around the "
                   "centre (hero 0.31-0.625 m within ~5 km, 2.5 m within 20 km, coarser to 330 km); Phase 2 rebuilds it as a region"}
    m["layers"] = {}
    m["layers"]["height"] = {"dir": "h", "ext": ".h16z", "levels": w["levels"]["height"], "tiles": idx["height"]}
    m["layers"]["colour"] = {"dir": "c", "ext": LAYERS["colour"][1], "levels": w["levels"]["colour"], "tiles": idx["colour"]}
    if "mask" in idx:
        m["layers"]["mask"] = {"dir": "m", "ext": ".webp", "levels": w["levels"]["mask"], "channels": w["mask_channels"], "tiles": idx["mask"]}
    if veg:
        m["layers"]["veg"] = {"dir": "v", "ext": ".webp", "level_dirs": True, **veg}
    if bix:
        m["layers"]["buildings"] = {"dir": "b", "ext": ".json", **bix}
    m["files_extra"] = [f for f in ("airfield.json", "forest_type.png") if (d / f).exists()]
    m["sources"] = SOURCES_KNHK if slug == "knhk" else [{"name": s} for s in w.get("sources", [])]
    m["build"] = {"migrated_from": str(src.relative_to(ROOT)) if src.is_relative_to(ROOT) else str(src),
                  "migrated_at": time.strftime("%Y-%m-%d"),
                  "tools": ["webtiles.py", "veg_tiles.py", "lidar_tiles.py", "buildings_tiles.py", "airfields.py"]}
    m.pop("mask_channels", None)
    save(slug, m)
    print(f"migrated {src} -> {d}")
    seal(slug)


ASSETS = ROOT / "public" / "assets"
ASSETS_VERSION = 1


def seal_assets() -> dict:
    """Shared assets (tree library, ground detail textures) used by every region: version + sha256 per file in
    public/assets/assets.json. Regions don't copy them; a package ships one set (WORKPLAN 1.3, 8)."""
    files = [f for f in all_files(ASSETS) if f != "assets.json"]
    with ThreadPoolExecutor(8) as ex:
        hashes = list(ex.map(lambda f: sha256(ASSETS / f), files))
    out = {"version": ASSETS_VERSION, "sealed_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "tools_rev": git_rev(),
           "sets": {"trees": "tools/make_trees.py (procedural, no outside data)",
                    "ground": "tools/ground_textures.py from Poly Haven asphalt_04, grass_ground, forest_leaves_03, dry_ground_rocks, withered_grass, gravelly_sand, gravel_ground_01 and ambientCG Concrete034 (CC0)"},
           "files": dict(zip(files, hashes))}
    (ASSETS / "assets.json").write_text(json.dumps(out, indent=1))
    print(f"assets v{ASSETS_VERSION}: {len(files)} files, {sum((ASSETS / f).stat().st_size for f in files) / 1e6:.1f} MB")
    return out


def verify_assets() -> list[str]:
    p = ASSETS / "assets.json"
    if not p.exists():
        return ["public/assets/assets.json missing (run region.py seal-assets)"]
    a = json.loads(p.read_text())
    probs = []
    for f, h in a["files"].items():
        if not (ASSETS / f).exists():
            probs.append(f"asset missing: {f}")
        elif sha256(ASSETS / f) != h:
            probs.append(f"asset corrupt: {f}")
    return probs


def info(slug: str) -> None:
    m = load(slug)
    print(f"{slug}: {m.get('title')}  format {m.get('format')}  sealed {m.get('sealed')}  centre {m.get('lonlat')}")
    for layer, s in m.get("stats", {}).items():
        lv = m["layers"][layer].get("levels") or [m["layers"][layer].get("level")]
        b = s.get("bounds_m")
        ext = f"  finest L{s.get('finest_level')} over {(b[2] - b[0]) / 1000:.1f} x {(b[3] - b[1]) / 1000:.1f} km" if b else ""
        print(f"  {layer:10s} {s['files']:6d} files {s['bytes'] / 1e6:8.1f} MB  levels {lv}{ext}")
    f = m.get("files", {})
    print(f"  total {f.get('count')} files {f.get('bytes', 0) / 1e6:.1f} MB; sources: {len(m.get('sources', []))}")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for c in ("info", "seal"):
        sub.add_parser(c).add_argument("slug")
    v = sub.add_parser("verify"); v.add_argument("slug"); v.add_argument("--quick", action="store_true", help="skip per-file hashing")
    mg = sub.add_parser("migrate"); mg.add_argument("src"); mg.add_argument("slug")
    sub.add_parser("seal-assets")
    mp_ = sub.add_parser("mask-pyramid", help="material weights at levels 9..5 from the level-10 masks (4.8)"); mp_.add_argument("slug")
    pl = sub.add_parser("plan", help="what data exists for a region in tools/regions.json, and the build cost")
    pl.add_argument("slugs", nargs="+", help="region slugs, or 'all'")
    b = sub.add_parser("build", help="plan -> fetch -> bake -> verify; resumable")
    b.add_argument("slug")
    b.add_argument("--stages", default="", help="comma list to run only some stages (see tools/rb/build.py)")
    b.add_argument("--force", default="", help="comma list of stages to redo even if done")
    b.add_argument("--area", default="", help="x,y,r (metres from the centre) or r: re-run the --stages/--force stages "
                   "only for tiles touching that circle (look-dev, WORKPLAN 11.5)")
    b.add_argument("--tiles", default="", help="i_j,...: as --area, for the named level-9 tiles (stages features, buildings, trees)")
    b.add_argument("--centre-first", choices=("auto", "on", "off"), default="auto", help="make the hero radius flyable "
                   "before the rest (auto: regions wider than the hero radius + 1.5 km; WORKPLAN 11.1)")
    b.add_argument("--stale", action="store_true", help="also re-run stages whose code changed or whose inputs were rebuilt")
    tm = sub.add_parser("timings", help="per-stage time, CPU, bytes and budget of the last build (11.0)")
    tm.add_argument("slug")
    va = sub.add_parser("validate", help="check a built region against independent data (tools/rb/validate.py)")
    va.add_argument("slug")
    va.add_argument("--checks", default="", help="comma list: heights,height_tiles,seams,gsd,size")
    a = ap.parse_args()
    if a.cmd == "validate":
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from rb import spec as rbspec, validate as rbval
        rbval.run(rbspec.load(a.slug), [x for x in a.checks.split(",") if x] or None)
        return
    if a.cmd in ("plan", "build"):
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from rb import spec as rbspec
    if a.cmd == "timings":
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from rb import build as rbbuild, spec as rbspec
        print(rbbuild.report(rbspec.load(a.slug)))
        return
    if a.cmd == "plan":
        from rb import discover
        for slug in (rbspec.all_slugs() if a.slugs == ["all"] else a.slugs):
            discover.plan(rbspec.load(slug))
        return
    if a.cmd == "build":
        from rb import build as rbbuild
        area = None
        if a.area:
            v = [float(x) for x in a.area.split(",")]
            area = (0.0, 0.0, v[0]) if len(v) == 1 else tuple(v)
        r = rbspec.load(a.slug)
        if a.tiles:
            named = [x for x in (a.stages + "," + a.force).split(",") if x]
            if not named or set(named) - {"features", "buildings", "trees"}:
                raise SystemExit("--tiles is for the stages features, buildings and trees only")
            r.extra["tiles"] = a.tiles.split(",")
            area = (0.0, 0.0, 1e6)
        rbbuild.build(r, [x for x in a.stages.split(",") if x], [x for x in a.force.split(",") if x],
                      area, a.stale, {"auto": None, "on": True, "off": False}[a.centre_first])
        return
    if a.cmd == "mask-pyramid":
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from rb import build as rbbuild
        print(rbbuild.mask_pyramid(a.slug))
        seal(a.slug)
        return
    if a.cmd == "info":
        info(a.slug)
    elif a.cmd == "seal":
        seal(a.slug)
    elif a.cmd == "seal-assets":
        seal_assets()
    elif a.cmd == "migrate":
        migrate(Path(a.src), a.slug)
    elif a.cmd == "verify":
        t = time.time()
        p = verify(a.slug, a.quick) + verify_assets()
        for x in p:
            print("  " + x)
        print(f"verify {a.slug}: {'OK' if not p else f'{len(p)} problem(s)'} ({time.time() - t:.1f} s)")
        sys.exit(1 if p else 0)


if __name__ == "__main__":
    main()
