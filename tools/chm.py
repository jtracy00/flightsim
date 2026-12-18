"""Canopy height model helpers shared by tree detection (tree_detect.py) and the labelling patches."""
from __future__ import annotations

from pathlib import Path

import numpy as np


def fill(a: np.ndarray, nodata: float) -> np.ndarray:
    """Pit-free CHM. Empty 0.5 m cells (no return landed: ~5 pts/m2 leaves many) take the highest neighbour, up
    to 3 cells away, else ground; then a cell more than 2 m below its 3 x 3 median (a return that fell through a
    gap in the crown) takes the median, twice. Real gaps are wider than a cell and keep their low median."""
    from scipy import ndimage
    a = a.astype(np.float32)
    miss = a == nodata
    v = np.where(miss, -1e9, a)
    for _ in range(3):
        if not miss.any():
            break
        m = ndimage.maximum_filter(v, size=3)
        f = miss & (m > -1e8)
        v[f] = m[f]
        miss &= ~f
    v = np.where(miss, 0.0, np.maximum(v, 0.0)).astype(np.float32)
    for _ in range(2):
        med = ndimage.median_filter(v, size=3)
        pit = v < med - 2.0
        v[pit] = med[pit]
    return v


def read(path: Path) -> np.ndarray:
    """A lidar CHM tile, pit-free (row 0 north)."""
    import rasterio
    with rasterio.open(path) as d:
        return fill(d.read(1), d.nodata)
