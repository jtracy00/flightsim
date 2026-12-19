"""Where the build tools read and write (WORKPLAN 11.0).

    CACHE    cache/      downloads (cache/sources), per-region working rasters, lidar tiles, build state
    REGIONS  regions/    the region folders the sim loads

Both can be moved with environment variables, so a cold build can be timed in a scratch folder without
touching the real caches or regions:

    FS_CACHE=/tmp/x/cache FS_REGIONS=/tmp/x/regions tools/.venv/bin/python -I tools/region.py build pax_dev
"""
from __future__ import annotations

import os
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
CACHE = Path(os.environ["FS_CACHE"]).resolve() if os.environ.get("FS_CACHE") else ROOT_DIR / "cache"
REGIONS = Path(os.environ["FS_REGIONS"]).resolve() if os.environ.get("FS_REGIONS") else ROOT_DIR / "regions"


def rel(p: Path) -> str:
    """A path for a record: relative to the repo when inside it, else absolute."""
    p = Path(p)
    try:
        return str(p.relative_to(ROOT_DIR))
    except ValueError:
        return str(p)
