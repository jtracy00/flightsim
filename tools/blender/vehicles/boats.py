"""Boats for build.py and atlas.py: a runabout, an express cruiser, a sloop with its sails furled, a steel workboat. Metres, z from
the waterline, bow at +y. Class averages (length, beam, freeboard) of each kind; no real maker's boat.
Phase 20 adds a double-ended harbour ferry (about 94 x 21 m, 6000 passengers: the published size of New York's large boats), a 27 m
commuter ferry and a handysize bulk carrier with her own cranes (about 180 x 30 m, laden). Shapes and paint are drawn here."""
import math
import numpy as np
BOATS = {
    # sheer: [share of the length from the stern, half beam share, deck height]; chine: share of the half beam, height
    "open": dict(size=(6.4, 2.45, 1.75), sheer=[[0, .90, .62], [.25, .98, .64], [.5, 1, .70], [.7, .92, .78], [.85, .66, .87], [.95, .30, .95], [1, .03, 1.0]]),
    "cabin": dict(size=(10.4, 3.55, 3.35), sheer=[[0, .92, .92], [.25, .99, .95], [.5, 1, 1.05], [.7, .90, 1.2], [.85, .63, 1.36], [.95, .28, 1.48], [1, .03, 1.55]]),
    "sail": dict(size=(10.2, 3.35, 14.2), sheer=[[0, .70, .95], [.2, .88, .92], [.45, 1, .93], [.7, .80, 1.02], [.87, .42, 1.14], [.96, .15, 1.22], [1, .02, 1.26]]),
    "work": dict(size=(24.0, 6.6, 9.5), sheer=[[0, .93, 1.3], [.3, 1, 1.35], [.55, 1, 1.7], [.75, .88, 2.4], [.88, .58, 2.9], [.96, .24, 3.2], [1, .04, 3.35]]),
    "ferry": dict(size=(94.0, 21.0, 24.0), sheer=[[0, .34, 3.7], [.04, .56, 3.5], [.12, .86, 3.3], [.24, 1, 3.2], [.76, 1, 3.2], [.88, .86, 3.3], [.96, .56, 3.5], [1, .34, 3.7]]),
    "fast": dict(size=(27.0, 8.2, 9.6), sheer=[[0, .96, 1.7], [.3, 1, 1.75], [.6, 1, 1.9], [.78, .90, 2.2], [.90, .60, 2.5], [.97, .26, 2.7], [1, .06, 2.8]]),
    "ship": dict(size=(180.0, 30.0, 34.0), sheer=[[0, .70, 7.4], [.05, .88, 7.2], [.14, 1, 7.0], [.86, 1, 7.0], [.92, .80, 8.6], [.965, .46, 9.8], [.99, .18, 10.2], [1, .05, 10.3]]),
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
    elif kind == "ferry":
        # car deck to the hull's side, two saloons, a wheelhouse at each end, two stacks
        for y, w, z0, z1 in ((40.5, .955, 3.1, 8.2), (37.0, .93, 8.2, 11.7), (31.0, .86, 11.7, 15.0)):
            P.append(_house(obj, fix, [(-y - 1.5, hb * w * .72, hb * w * .72), (-y + 7, hb * w, hb * w), (y - 7, hb * w, hb * w), (y + 1.5, hb * w * .72, hb * w * .72)], z0, z1, 0))
            B(-hb * w - .35, hb * w + .35, -y + 6.5, y - 6.5, z1 - .12, z1 + .16, r=.04, m=0)
        for s in (1, -1): P.append(_house(obj, fix, [(s * 23.0 - 2.6, 3.6, 3.4), (s * 23.0 + 2.6, 3.6, 3.4)], 15.0, 18.3, .1)); rod((0, s * 20.0, 15), (0, s * 20.0, 24), .16)
        for s in (1, -1): B(-1.6, 1.6, s * 6.5 - 2.2, s * 6.5 + 2.2, 15.0, 21.4, r=.5)
        if lod == 0:
            for s in (1, -1):
                for y in np.linspace(-24, 24, 7): B(s * 6.6 - .75, s * 6.6 + .75, y - 3, y + 3, 15.3, 16.7, r=.3, m=2)      # rafts and boats along the top
    elif kind == "fast":
        P.append(_house(obj, fix, [(-12.0, hb * .90, hb * .88), (6.0, hb * .90, hb * .86), (8.8, hb * .66, hb * .52)], 1.7, 4.5, 1.6))
        B(-hb * .90, hb * .90, -12.6, 5.6, 4.46, 4.62, r=.03)
        P.append(_house(obj, fix, [(1.2, hb * .60, hb * .56), (4.6, hb * .60, hb * .52), (5.6, hb * .46, hb * .38)], 4.6, 6.9, .7)); B(-hb * .62, hb * .62, .9, 5.0, 6.88, 7.0, r=.03)
        rod((0, 1.6, 6.9), (0, 1.2, 9.6), .09); B(-.5, .5, -4.6, -3.4, 4.6, 5.9, r=.12)
        if lod < 2:
            for s in (1, -1):
                rod((s * hb * .88, -12.4, 5.6), (s * hb * .88, .9, 5.6), .025)
                for y in np.linspace(-12.4, .9, 9): rod((s * hb * .88, y, 4.6), (s * hb * .88, y, 5.6), .02)
    elif kind == "ship":
        # five holds, four cranes between them, everything else in the house over the stern
        h = [(-60 + 26.5 * i, -60 + 26.5 * i + 18.5) for i in range(5)]
        for a, b in h: B(-8.6, 8.6, a, b, 6.8, 9.3, r=.12)
        for i in range(4):
            y = (h[i][1] + h[i + 1][0]) / 2; B(-1.5, 1.5, y - 1.5, y + 1.5, 6.8, 20.0, r=.4); B(-1.9, 1.9, y - 2.0, y + 1.6, 20.0, 23.6, r=.3)
            rod((0, y + 1.6, 21.0), (0, y + 25.0, 14.6), .55, 0); rod((0, y, 23.6), (0, y + 24.4, 15.4), .08)
        P.append(_house(obj, fix, [(-84.0, 10.4, 10.4), (-68.0, 10.4, 10.4)], 6.8, 24.0, 0)); B(-14.6, 14.6, -74.5, -67.6, 21.2, 24.2, r=.15); B(-5.2, 5.2, -77, -68.6, 24, 26.6, r=.2)
        B(-3.0, 3.0, -86.0, -79.0, 7.0, 29.0, r=.8); rod((0, -71, 26.4), (0, -71, 34), .22); rod((0, 82, 9), (0, 82, 20), .25)
        for s in (1, -1): B(s * 11.6 - 1.2, s * 11.6 + 1.2, -80, -72.5, 13.2, 15.4, r=.4, m=2)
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
    if kind == "ferry":
        g.rect("side", (f, 0), (-f, .7), K); g.rect("side", (f, 3.0), (-f, 3.25), K)
        for z, y, st, h in ((9.2, 36, 2.05, 1.35), (12.6, 29.5, 2.05, 1.3)):
            for q in np.arange(-y, y, st): g.rect("side", (q + .25, z), (q + st - .3, z + h), G)
        for q in np.arange(-34, 34, 4.4): g.rect("side", (q, 5.2), (q + 1.3, 6.5), G)
        for s in (1, -1): g.rect("side", (s * 23 - 2.3, 16.3), (s * 23 + 2.3, 17.6), G); g.rect("side", (s * 6.5 - 2.2, 19.8), (s * 6.5 + 2.2, 21.5), K)
        for v in ("front", "rear"):
            g.rect(v, (-6.2, 3.7), (6.2, 7.7), K); g.rect(v, (-3.2, 16.3), (3.2, 17.7), G)
            for z in (9.2, 12.6): g.rect(v, (-6.4, z), (6.4, z + 1.35), G)
        g.rect("top", (-W, f), (W, -f), B); g.rect("top", (-1.4, 8.4), (1.4, 4.6), K); g.rect("top", (-1.4, -4.6), (1.4, -8.4), K)
        for s in (1, -1): g.rect("top", (-W, s * f), (W, s * 40.5), K)
    if kind == "fast":
        g.rect("side", (f, 0), (-f, .3), K); g.poly("side", [(-11.4, 2.7), (7.0, 2.7), (6.0, 3.9), (-11.4, 3.9)], G); g.poly("side", [(1.5, 5.5), (5.2, 5.5), (4.9, 6.5), (1.5, 6.5)], G)
        for y in np.linspace(-9.2, 4.6, 7): g.rect("side", (y - .08, 2.7), (y + .08, 3.9), P)
        for v in ("front", "rear"): g.rect(v, (-2.6, 2.7), (2.6, 3.8), G); g.rect(v, (-1.9, 5.5), (1.9, 6.5), G)
        g.rect("top", (-W, .8), (W, -12.6), B)
        for y in np.arange(-11.6, -5.0, 1.1): g.rect("top", (-3.1, y), (3.1, y - .5), K)
    if kind == "ship":
        g.rect("side", (f, 0), (-f, 1.6), R); [g.rect(v, (-W, 0), (W, 1.6), R) for v in ("front", "rear")]
        g.rect("top", (-W, f), (W, -f), R)                                                           # red oxide decks
        for i in range(5): g.rect("top", (-8.6, -60 + 26.5 * i + 18.5), (8.6, -60 + 26.5 * i), K if i % 2 else R); g.line("top", [(0, -60 + 26.5 * i), (0, -60 + 26.5 * i + 18.5)], .3, B)
        g.rect("side", (-66, 7.6), (-88, 31), B); g.rect("top", (-15, -67), (15, -86), B)
        g.rect("side", (58, 9.4), (-60, 24.5), B)                                                    # cranes in white
        for v in ("front", "rear"): g.rect(v, (-15, 10.6), (15, 28), B)
        for z in (9.2, 12.0, 14.8, 17.6):
            for y in np.arange(-83, -69, 2.3): g.rect("side", (y, z), (y + .8, z + 1.0), G)
            for v in ("front", "rear"):
                if z > 10.6: [g.rect(v, (x - .4, z), (x + .4, z + 1.0), G) for x in np.arange(-9, 9.5, 2.0)]
        g.rect("side", (-67.6, 22.2), (-74.5, 23.5), G); [g.rect(v, (-14, 22.2), (14, 23.5), G) for v in ("front", "rear")]
        g.rect("side", (-79, 25.2), (-86, 27.6), K)
