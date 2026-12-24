"""What stands on an airfield by rule (WORKPLAN 19.3), into night.json:

    "stand"  [x, y, heading deg, kind, ...]  0 Hornet (Navy and Marine fields), 1 light aircraft (public fields, where the photo shows one), 2 refueller, 3 tow tractor
    "sock"   [x, y, ...]                     wind cones, 300 m in from each lighted runway's ends, on the grass to the left
    "sign"   [x, y, heading deg, figure, ...] runway distance remaining, thousands of feet (AC 150/5340-18: left side, double faced)

The photo decides only the light aircraft (a naval ramp in it is mostly empty): the rules keep the rest off everything that must stay
clear. A stand is a row in front of a hangar, nose out; its whole footprint lies on apron, clear of buildings, runways and the taxiway beyond,
and pavement as deep again lies ahead of it to taxi out.
"""
import csv
import io
import json
import math
import zipfile
from functools import lru_cache
from pathlib import Path

import numpy as np

FT = 0.3048
NASR = Path(__file__).resolve().parents[2] / "cache/sources/faa/26_Nov_2026_APT_CSV.zip"
# half width, half length of the footprint with its clearance; how far the row's middle stands from the hangar; most in a field; smallest hangar m2
PLANE = {0: (7.6, 10.5, 36.0, 34, 1200)}


@lru_cache
def owners() -> dict:
    with zipfile.ZipFile(NASR).open("APT_BASE.csv") as f:
        return {q["ARPT_ID"]: q["OWNERSHIP_TYPE_CODE"] for q in csv.DictReader(io.TextIOWrapper(f, "utf-8-sig"))}


def chance(x: float, y: float, k: int) -> float:
    h = (int(round(x)) * 374761393 + int(round(y)) * 668265263 + k * 1274126177) & 0xFFFFFFFF
    h = ((h ^ (h >> 13)) * 1274126177) & 0xFFFFFFFF
    return ((h ^ (h >> 16)) & 0xFFFFFFFF) / 2 ** 32


def spotted(d: Path, root: float, apron, X0: float, Y1: float, px: float) -> list:
    """Light aircraft the photo shows on a small field's apron: [x, y, heading rad, score]. A pale cross of the common size (span 11 m,
    length 8 m) on dark asphalt, matched at every 15 degrees by normalised correlation; the tailplane tells the nose from the tail."""
    from PIL import Image
    from scipy import ndimage as ndi
    from scipy.signal import fftconvolve
    S = root / 2 ** 13; q = S / 256; H, W = apron.shape
    ys, xs = np.nonzero(apron)
    if not len(ys):
        return []
    x0, x1, y0, y1 = X0 + xs.min() * px - 10, X0 + xs.max() * px + 10, Y1 - ys.max() * px - 10, Y1 - ys.min() * px + 10
    i0, i1, j0, j1 = (int((v + root / 2) // S) for v in (x0, x1, y0, y1))
    G = np.zeros(((j1 - j0 + 1) * 256, (i1 - i0 + 1) * 256), np.float32)
    for j in range(j0, j1 + 1):
        for i in range(i0, i1 + 1):
            f = d / "c/13" / f"{i}_{j}.avif"
            if f.exists():
                t = np.asarray(Image.open(f).convert("RGB"), np.float32).max(-1); a = (t.shape[0] - 256) // 2
                G[(j1 - j) * 256:(j1 - j + 1) * 256, (i - i0) * 256:(i - i0 + 1) * 256] = t[a:a + 256, a:a + 256]
    ox, oy = -root / 2 + i0 * S, -root / 2 + (j1 + 1) * S
    G = np.minimum(G, 235) - ndi.median_filter(G[::4, ::4], 25).repeat(4, 0).repeat(4, 1)[:G.shape[0], :G.shape[1]]
    n = int(7.0 / q); v, u = np.mgrid[-n:n + 1, -n:n + 1] * q; v = -v
    best = np.full(G.shape, -1, np.float32); turn = np.zeros(G.shape, np.float32)
    for k in range(24):
        a = math.radians(15 * k); y, x = u * math.sin(a) + v * math.cos(a), u * math.cos(a) - v * math.sin(a)      # along the nose, across
        T = ((abs(x) < 5.5) & (abs(y - .9) < .75) | (abs(x) < .55) & (y < 3.6) & (y > -4.6) | (abs(x) < 1.7) & (abs(y + 4.1) < .45)).astype(np.float32)
        M = (np.hypot(x, y) < 6.6).astype(np.float32); m = M.sum(); t = (T - T[M > 0].mean()) * M
        c = fftconvolve(G, t[::-1, ::-1], "same"); mu = fftconvolve(G, M, "same") / m; var = fftconvolve(G * G, M, "same") / m - mu * mu
        s = c / np.sqrt(np.maximum(var, 60) * m * (t * t).sum())
        turn[s > best] = a; best = np.maximum(best, s)
    out = []; b = best.copy(); r = int(5.5 / q)
    while True:
        j, i = np.unravel_index(b.argmax(), b.shape)
        if b[j, i] < 0.60:
            break
        x, y = ox + (i + .5) * q, oy - (j + .5) * q; b[max(0, j - r):j + r + 1, max(0, i - r):i + r + 1] = -1
        c = int((x - X0) / px), int((Y1 - y) / px)
        if 0 <= c[0] < W and 0 <= c[1] < H and apron[c[1], c[0]]:
            out.append((x, y, float(turn[j, i]), float(best[j, i])))
    return out


def place(d: Path, airport: str, X0: float, Y1: float, px: float, pav, apron, dists, runways: list, masts: list = ()) -> dict:
    """pav: pavement joined to a runway; apron: its wide parts; dists: metres from the nearest runway's edge."""
    from PIL import Image, ImageDraw
    from scipy import ndimage as ndi
    out = {"stand": [], "sock": [], "sign": [], "mast": []}
    H, W = pav.shape
    cell = lambda x, y: (int((x - X0) / px), int((Y1 - y) / px))
    im = Image.new("L", (W, H)); dr = ImageDraw.Draw(im); sheds = []
    for f in sorted((d / "b").glob("*.json")):
        for b in json.loads(f.read_text())["b"]:
            o = np.asarray(b["o"], float).reshape(-1, 2)
            i, j = cell(*o[0])
            if -200 < i < W + 200 and -200 < j < H + 200:
                dr.polygon([((x - X0) / px, (Y1 - y) / px) for x, y in o], fill=1)
                sheds.append((o, b["e"]))
    walls = np.asarray(im) > 0
    solid = ndi.distance_transform_edt(~walls) * px
    cars = []
    for f in (d / "f").glob("*.json"):
        cars += [c[:2] for c in json.loads(f.read_text()).get("cars", [])]
    cars = np.asarray(cars or [[1e9, 1e9]], float)
    own = owners().get(airport, "")
    kind = 0 if own in ("MN",) else 1 if own in ("PU", "PR") else None

    def look(x, y, a, hw, y0, y1):
        """the grid cells of a rectangle across hw, along the heading from y0 to y1"""
        u, v = np.meshgrid(np.arange(-hw, hw + .1, 1.0), np.arange(y0, y1 + .1, 1.0))
        X, Y = x + math.cos(a) * u + math.sin(a) * v, y - math.sin(a) * u + math.cos(a) * v
        i, j = ((X - X0) / px).astype(int), ((Y1 - Y) / px).astype(int)
        return (np.clip(j, 0, H - 1), np.clip(i, 0, W - 1)) if (i >= 0).all() and (j >= 0).all() and (i < W).all() and (j < H).all() else None

    if kind == 1:
        for x, y, a, _ in spotted(d, json.loads((d / "manifest.json").read_text())["root"], ndi.binary_dilation(apron, iterations=int(6 / px)), X0, Y1, px)[:60]:
            i, j = cell(x, y)
            if solid[j, i] > 6 and dists[j, i] > 30:
                out["stand"] += [round(x, 2), round(y, 2), round(math.degrees(a), 1), 1]
    if kind == 0:
        hw, hl, off, most, least = PLANE[kind]; rows = []
        for o, e in sheds:
            n = len(o); area = abs(sum(o[i][0] * o[(i + 1) % n][1] - o[(i + 1) % n][0] * o[i][1] for i in range(n))) / 2
            if area < least or e < 4:
                continue
            c = o.mean(0)
            for i in range(n):
                a, b = o[i], o[(i + 1) % n]; L = math.dist(a, b)
                if L < 2.4 * hw:
                    continue
                t = (b - a) / L; nrm = np.array([t[1], -t[0]]); m = (a + b) / 2
                nrm = -nrm if (m - c) @ nrm < 0 else nrm
                rows.append((-area, a, t, L, nrm))
        got = []
        for _, a, t, L, nrm in sorted(rows, key=lambda q: (q[0], q[1][0])):
            head = math.atan2(nrm[0], nrm[1]); row = []; k = int((L + 2 * hw) // (2 * hw)); s0 = L / 2 - (k - 1) * hw
            for q in range(k):
                x, y = a + t * (s0 + q * 2 * hw) + nrm * off
                g = look(x, y, head, hw, -hl, hl); ahead = look(x, y, head, hw * .7, hl, hl + 2.0 * hl)
                if g is None or ahead is None or not apron[g].all() or not pav[ahead].all():
                    continue
                if solid[g].min() < 4 or solid[ahead].min() < 3 or dists[g].min() < 110 or any(math.dist((x, y), p[:2]) < 2 * hw + 6 * (abs(math.sin(p[2] - head)) > .1) - .01 for p in got):
                    continue
                if np.hypot(*(cars - (x, y)).T).min() < 9:
                    continue
                row.append((x, y, head, chance(x, y, 1)))
            if len(row) > 1:                               # (one alone stands in some corner)
                got += row
        full = [p for p in got if p[3] < .68][:most]
        for x, y, a, _ in full:
            j = (chance(x, y, 2) - .5) * .03
            out["stand"] += [round(x, 2), round(y, 2), round(math.degrees(a + j) % 360, 1), kind]
        for n, (x, y, a, r) in enumerate([p for p in got if p[3] >= .68][:9]):         # in a few of the gaps, a truck or a tractor
            if n % 3 < 2:
                out["stand"] += [round(x, 2), round(y, 2), round(math.degrees(a + 1.57) % 360, 1), 2 + n % 3]
    near_pav = ndi.distance_transform_edt(~pav) * px
    # floodlight masts: none in a building or among the parked aircraft
    st = [out["stand"][i:i + 2] for i in range(0, len(out["stand"]), 4)]
    for x, y in zip(masts[::2], masts[1::2]):
        i, j = cell(x, y)
        if solid[j, i] > 2.5 and all(math.dist((x, y), p) > 14 for p in st):
            out["mast"] += [x, y]
    clear = lambda x, y, m: (lambda c: 0 <= c[0] < W and 0 <= c[1] < H and near_pav[c[1], c[0]] > m and solid[c[1], c[0]] > 12)(cell(x, y))
    for w in runways:
        L = math.dist(w["a"], w["b"]); hw = w["width_m"] / 2
        for A, B in ((w["a"], w["b"]), (w["b"], w["a"])):
            ux, uy = (B[0] - A[0]) / L, (B[1] - A[1]) / L; at = lambda u, v: (A[0] + ux * u + uy * v, A[1] + uy * u - ux * v)
            for u in (300, 260, 340, 220, 380):
                p = at(u, -(hw + 52))
                if clear(*p, 9):
                    out["sock"] += [round(p[0], 1), round(p[1], 1)]
                    break
        if L < 1800 or w["width_m"] < 44:
            continue
        ux, uy = (w["b"][0] - w["a"][0]) / L, (w["b"][1] - w["a"][1]) / L; N = int(L / (1000 * FT)); over = (L - N * 1000 * FT) / 2
        for k in range(1, N):
            u = over + k * 1000 * FT; x, y = w["a"][0] + ux * u - uy * (hw + 18), w["a"][1] + uy * u + ux * (hw + 18)
            if clear(x, y, 3.5):
                h = math.degrees(math.atan2(ux, uy))
                out["sign"] += [round(x, 2), round(y, 2), round((h + 180) % 360, 1), N - k, round(x, 2), round(y, 2), round(h % 360, 1), k]
    return out
