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


FILL_REACH = 5            # cells: fill() reads 3 max-filter passes (1 cell each) and 2 median passes (1 cell each)


def read(path: Path, rows: tuple[int, int] | None = None, cols: tuple[int, int] | None = None) -> np.ndarray:
    """A lidar CHM tile, pit-free (row 0 north). rows/cols: only that part of it, filled exactly as in the whole
    tile (read with FILL_REACH + 3 cells of context, cropped back); tree_detect reads a 30 m border of each of 8
    neighbours, and filling them whole was 70 % of its time (WORKPLAN 11.4)."""
    import rasterio
    from rasterio.windows import Window
    with rasterio.open(path) as d:
        if rows is None and cols is None:
            return fill(d.read(1), d.nodata)
        H, W = d.height, d.width
        r0, r1 = rows or (0, H)
        c0, c1 = cols or (0, W)
        m = FILL_REACH + 3
        R0, R1, C0, C1 = max(0, r0 - m), min(H, r1 + m), max(0, c0 - m), min(W, c1 + m)
        a = fill(d.read(1, window=Window(C0, R0, C1 - C0, R1 - R0)), d.nodata)
        return a[r0 - R0:r1 - R0, c0 - C0:c1 - C0]
