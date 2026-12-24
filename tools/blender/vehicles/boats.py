"""Boats for build.py and atlas.py: a runabout, an express cruiser, a sloop with its sails furled, a steel workboat. Metres, z from
the waterline, bow at +y. Class averages (length, beam, freeboard) of each kind; no real maker's boat."""
import math
import numpy as np
BOATS = {
    # sheer: [share of the length from the stern, half beam share, deck height]; chine: share of the half beam, height
    "open": dict(size=(6.4, 2.45, 1.75), sheer=[[0, .90, .62], [.25, .98, .64], [.5, 1, .70], [.7, .92, .78], [.85, .66, .87], [.95, .30, .95], [1, .03, 1.0]]),
    "cabin": dict(size=(10.4, 3.55, 3.35), sheer=[[0, .92, .92], [.25, .99, .95], [.5, 1, 1.05], [.7, .90, 1.2], [.85, .63, 1.36], [.95, .28, 1.48], [1, .03, 1.55]]),
    "sail": dict(size=(10.2, 3.35, 14.2), sheer=[[0, .70, .95], [.2, .88, .92], [.45, 1, .93], [.7, .80, 1.02], [.87, .42, 1.14], [.96, .15, 1.22], [1, .02, 1.26]]),
    "work": dict(size=(24.0, 6.6, 9.5), sheer=[[0, .93, 1.3], [.3, 1, 1.35], [.55, 1, 1.7], [.75, .88, 2.4], [.88, .58, 2.9], [.96, .24, 3.2], [1, .04, 3.35]]),
}

def boat(kind, lod, t):
    obj, fix, rbox, cut, cylinder = (t[k] for k in ("obj", "fix", "rbox", "cut", "cylinder"))
    c = BOATS[kind]; L, W, H = c["size"]; hb = W / 2; S = np.array(c["sheer"]); f = L / 2; seg = (2, 1, 0)[lod]
    n = (22, 9, 5)[lod]; u = 1 - (1 - np.linspace(0, 1, n)) ** 1.35; b = np.interp(u, S[:, 0], S[:, 1]) if lod == 2 else _smooth(S[:, 0], S[:, 1], u); z = _smooth(S[:, 0], S[:, 2], u); y = -f + u * L
    V = []; F = []
    for i in range(n):
        w = hb * b[i]; k = max(0.0, (u[i] - .55) / .45); ch = w * (.86 - .35 * k); zc = .02 + .30 * z[i] * k ** 1.5; keel = -.32 * min(1, L / 8) + (z[i] * .75) * max(0, (u[i] - .82) / .18) ** 2
        half = [(0, keel), (ch, zc), ((ch + w) / 2 + .02 * w, (zc + z[i]) / 2), (w, z[i] - .05), (w * .985, z[i]), (w * .93, z[i] + .005), (0, z[i] + .03)]
        V += [(x, y[i], q) for x, q in half] + [(-x, y[i], q) for x, q in half[-2:0:-1]]
    m = 12
    for i in range(n - 1):
        for k in range(m): F.append((i * m + k, i * m + (k + 1) % m, (i + 1) * m + (k + 1) % m, (i + 1) * m + k))
    F += [tuple(range(m)), tuple(range((n - 1) * m, n * m))[::-1]]
    hull = obj("hull", V, F); fix(hull); P = [hull]
    dk = lambda q: float(_smooth(S[:, 0], S[:, 2], (q + f) / L)); wd = lambda q: hb * float(np.interp((q + f) / L, S[:, 0], S[:, 1]))
    B = lambda *a, r=.05, m=0: P.append(rbox(*a, r, seg, m))
    def rod(a, b, r, mat=2):
        a, b = np.array(a, float), np.array(b, float); d = b - a; q = np.cross(d, [0, 0, 1.0]) if abs(d[2]) < .9 * np.linalg.norm(d) else np.cross(d, [0, 1.0, 0]); q /= np.linalg.norm(q); w = np.cross(d, q); w /= np.linalg.norm(w); k = 6 if lod == 0 else 3
        R = [q * math.cos(i / k * 2 * math.pi) * r + w * math.sin(i / k * 2 * math.pi) * r for i in range(k)]
        o = obj("rod", [a + e for e in R] + [b + e for e in R], [(i, (i + 1) % k, k + (i + 1) % k, k + i) for i in range(k)] + [tuple(range(k)), tuple(range(k, 2 * k))], mat); fix(o); P.append(o)
    if kind == "open":
        if lod < 2: cut(hull, rbox(-hb * .80, hb * .80, -f + .75, f * .42, .22, 1.5, .10, seg, 2))
        B(-.48, .48, -.35, .25, .22, 1.18, m=0); P.append(_shield(obj, fix, .46, .22, 1.12, 1.62, .34))         # the console and its screen
        B(-.50, .50, -1.35, -.90, .22, .80, m=0); B(-hb * .7, hb * .7, -f + .72, -f + 1.15, .22, .62, m=0)      # seats
        B(-.20, .20, -f - .42, -f + .12, .05, 1.12, r=.10, m=1)                                                 # outboard
        if lod < 2:
            for s in (1, -1):
                rod((s * .55, -.30, .3), (s * .60, -.35, 1.98), .022); rod((s * .55, -1.1, .3), (s * .60, -1.05, 1.98), .022)
        B(-.85, .85, -1.35, .30, 1.96, 2.02, r=.02, m=1)
    elif kind == "cabin":
        if lod < 2: cut(hull, rbox(-hb * .82, hb * .82, -f + .5, -f + 2.9, .45, 3, .08, seg, 2))
        P.append(_house(obj, fix, [(-f + 2.7, hb * .80, hb * .74), (.6, hb * .80, hb * .70), (1.9, hb * .70, hb * .50)], 1.0, 2.42, .95))
        P.append(_house(obj, fix, [(1.0, hb * .66, hb * .58), (2.6, hb * .55, hb * .46), (3.7, hb * .30, hb * .22)], 1.1, 1.62, .5))
        B(-hb * .70, hb * .70, -f + 2.2, -f + 5.0, 2.40, 2.50, r=.04); B(-hb * .55, hb * .55, -1.6, .1, 2.5, 3.0, r=.08)
        B(-1.2, 1.2, -f - .55, -f + .05, .22, .30, r=.03)
        if lod < 2:
            rod((0, -1.4, 3.0), (0, -1.7, 4.1), .03)
            q = [(s * wd(a) * .95, a, dk(a)) for s in (1, -1) for a in (1.6, 2.7, 3.8, 4.7)]
            for p in q: rod(p, (p[0], p[1], p[2] + .62), .014)
            for i in (0, 1, 2, 4, 5, 6): rod((q[i][0], q[i][1], q[i][2] + .62), (q[i + 1][0], q[i + 1][1], q[i + 1][2] + .62), .016)
    elif kind == "sail":
        if lod < 2: cut(hull, rbox(-hb * .55, hb * .55, -f + .7, -f + 3.1, .45, 3, .08, seg, 2))
        P.append(_house(obj, fix, [(-f + 3.2, hb * .62, hb * .52), (.6, hb * .62, hb * .50), (2.2, hb * .40, hb * .28)], .9, 1.42, .4))
        rod((0, .75, .9), (0, .60, 14.1), .075); rod((0, .72, 2.1), (0, -3.6, 2.15), .06); B(-.16, .16, -3.5, .55, 2.15, 2.48, r=.10, m=0)     # mast, boom, sail in its cover
        if lod < 2:
            rod((0, f - .1, 1.3), (0, .62, 13.6), .035, 2); rod((0, -f + .1, 1.0), (0, .60, 14.0), .012)
            for s in (1, -1): rod((s * hb * .95, .5, .95), (s * .02, .60, 13.6), .012); rod((s * .02, .66, 7.6), (s * .75, .60, 7.7), .03)
    else:
        P.append(_house(obj, fix, [(-2.6, hb * .70, hb * .68), (4.6, hb * .70, hb * .66), (5.4, hb * .62, hb * .56)], 1.5, 4.3, .5))
        P.append(_house(obj, fix, [(.4, hb * .56, hb * .52), (4.2, hb * .56, hb * .50), (4.7, hb * .48, hb * .40)], 4.3, 6.6, .3))
        B(-hb * .60, hb * .60, -.1, 4.9, 6.58, 6.72, r=.04); B(-.6, .6, -2.2, -1.0, 4.2, 6.2, r=.15, m=0)
        B(-1.3, 1.3, -9.6, -7.2, 1.3, 2.1, r=.12, m=1)
        rod((0, 1.4, 6.6), (0, 1.2, 9.4), .09)
        if lod < 2:
            rod((-.9, 1.3, 8.2), (.9, 1.3, 8.2), .05)
            for s in (1, -1): rod((s * wd(6) * .96, 6, dk(6) + .9), (s * wd(10) * .94, 10, dk(10) + .9), .03); rod((s * wd(6) * .96, 6, dk(6)), (s * wd(6) * .96, 6, dk(6) + .9), .03); rod((s * wd(10) * .94, 10, dk(10)), (s * wd(10) * .94, 10, dk(10) + .9), .03)
    return P, []

def _smooth(x, v, q):
    from spec import pchip
    return pchip(np.stack([x, v], 1), q)
def _shield(obj, fix, w, y, z0, z1, rake):
    o = obj("shield", [(-w, y, z0), (w, y, z0), (w * .8, y - rake, z1), (-w * .8, y - rake, z1), (-w, y - .03, z0), (w, y - .03, z0), (w * .8, y - rake - .03, z1), (-w * .8, y - rake - .03, z1)], [(0, 1, 2, 3), (7, 6, 5, 4), (0, 3, 7, 4), (1, 5, 6, 2), (3, 2, 6, 7), (0, 4, 5, 1)], 1); fix(o); return o
def _house(obj, fix, st, z0, z1, rake):
    """a deckhouse: stations (y, half width at the deck, at the roof), its front leaning back by rake"""
    V = []; F = []
    for i, (y, a, b) in enumerate(st):
        yt = y - (rake if i == len(st) - 1 else -.10 if i == 0 else 0)
        zt = z1 - (.02 if i == len(st) - 1 else 0)
        V += [(-a, y, z0), (a, y, z0), (b, yt, zt), (-b, yt, zt)]
    for i in range(len(st) - 1):
        for k in range(4): F.append((i * 4 + k, i * 4 + (k + 1) % 4, i * 4 + 4 + (k + 1) % 4, i * 4 + 4 + k))
    F += [(0, 1, 2, 3), tuple(len(V) - 4 + k for k in (3, 2, 1, 0))]
    o = obj("house", V, F); fix(o); return o

def paint(kind, g):
    """atlas.py: the boat's page"""
    P, G, B, R, K = range(5); L, W, H = BOATS[kind]["size"]; f = L / 2
    for v in ("side", "front", "rear"):
        e = f if v == "side" else W
        g.rect(v, (e, 0), (-e, .035 * min(3, L / 8)), K)
        if kind == "work": g.rect(v, (e, 0), (-e, .45), K)
    if kind == "cabin":
        g.poly("side", [(-f + 3.0, 1.62), (1.30, 1.62), (.95, 2.28), (-f + 3.1, 2.28)], K); g.poly("side", [(-f + 3.1, 1.68), (1.18, 1.68), (.90, 2.22), (-f + 3.2, 2.22)], G)
        g.rect("side", (-1.6, 1.98), (-1.45, 2.28), P); g.poly("side", [(1.4, .86), (3.4, 1.02), (3.3, .84), (1.4, .70)], K)
        for v in ("front", "rear"): g.rect(v, (-1.0, 1.72), (1.0, 2.30), K); g.rect(v, (-.92, 1.78), (.92, 2.25), G)
        g.poly("top", [(-1.15, 1.75), (1.15, 1.75), (.88, .98), (-.88, .98)], G); g.rect("top", (-.3, 3.0), (.3, 2.5), G)
        g.rect("top", (-1.4, -f + .1), (1.4, -f - .6), P)
    if kind == "sail":
        for y in (-1.4, -.5, .4): g.rect("side", (y - .3, 1.12), (y + .3, 1.28), G)
        g.rect("side", (-3.6, 2.13), (.6, 2.52), K); g.rect("top", (-.2, -3.6), (.2, .6), K); g.rect("top", (-.28, 1.6), (.28, 1.1), G); g.rect("side", (f, .80), (-f, .84), K)
    if kind == "work":
        for z, y0, y1, n in ((5.35, .7, 4.0, 5), (2.9, -2.0, 4.2, 7)):
            for y in np.linspace(y0, y1, n): g.rect("side", (y - .24, z), (y + .24, z + (.75 if z > 4 else .5)), G)
        for v in ("front", "rear"):
            for x in (-1.2, -.4, .4, 1.2): g.rect(v, (x - .33, 5.35), (x + .33, 6.1), G)
        g.rect("side", (f, 1.12), (-f, 1.24), K)
