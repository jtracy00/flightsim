"""The Statue of Liberty, its pedestal and Fort Wood (WORKPLAN 19.10). Step 2 of 2, after sculpt.py:
  blender -b --factory-startup -P tools/blender/liberty/build.py -- <work dir> [save.blend]
-> public/assets/landmarks/liberty.bin (16 bytes a vertex, then 32-bit indices) and liberty.json (four versions by distance)
Vertex: position in 1/65535 of the box (3 x 16 bits) + 16 bits material, normal (3 signed bytes) + open sky (AO), colour sRGB + spare.
Sizes are read off the public-domain HAER NY-138 sheets: 21 (south elevation), 31 (section B-B), 3 (plaza plan), 36 (door frames), 32 (torch, crown).
Axes as in sculpt.py: +y the way she faces, +x her right, z = 0 at the top of the pedestal; the fort's foot is at z = FOOT."""
import bpy, bmesh, json, math, os, sys
import numpy as np
import openvdb as vdb
from mathutils import Vector, Matrix
from mathutils.bvhtree import BVHTree
A = sys.argv[sys.argv.index("--") + 1:]; W = A[0]
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../..")); OUT = os.path.join(ROOT, "public/assets/landmarks")
M = .02032; FOOT = -43.53; PLAZA = -35.6
COPPER, STONE, CONC, GOLD, DARK, PAVE, FORT, GLASS = range(8)
COL = {COPPER: (140, 174, 158), STONE: (182, 171, 156), CONC: (190, 185, 176), GOLD: (236, 176, 62), DARK: (30, 30, 30), PAVE: (170, 165, 157), FORT: (146, 138, 126), GLASS: (24, 30, 32)}
XS = lambda u: (591.5 - 1.6 * u) * M
YE = lambda u: (596 - 1.6 * u) * M
YW = lambda u: (1.6 * u - 593.5) * M
ZZ = lambda v: (2242 - 1.6 * v) * M
bpy.ops.wm.read_factory_settings(use_empty=True)

class Mesh:
    """polygons of one version, by material; smooth ones share normals"""
    def __init__(s): s.P = []                      # (verts, faces, material, smooth angle in degrees)
    def add(s, V, F, m, ang=25): s.P.append((np.array(V, float), [tuple(f) for f in F], m, ang))
    def box(s, x0, x1, y0, y1, z0, z1, m, skip=""):
        V = [(x, y, z) for x in (x0, x1) for y in (y0, y1) for z in (z0, z1)]; F = dict(x=(0, 1, 3, 2), X=(4, 6, 7, 5), y=(0, 4, 5, 1), Y=(2, 3, 7, 6), z=(0, 2, 6, 4), Z=(1, 5, 7, 3))
        s.add(V, [f for k, f in F.items() if k not in skip], m, 0)
    def lathe(s, prof, n, c, m, wave=None, ang=40, start=0.):
        """profile of (radius, z) round an upright axis at c; wave(angle, row) scales the radius"""
        t = start + np.arange(n) / n * 2 * np.pi; V = []
        for i, (r, z) in enumerate(prof):
            q = r * (np.array([wave(a, i) for a in t]) if wave else 1.); V += list(np.stack([c[0] + q * np.cos(t), c[1] + q * np.sin(t), np.full(n, z)], 1))
        s.add(V, [(i * n + k, i * n + (k + 1) % n, (i + 1) * n + (k + 1) % n, (i + 1) * n + k) for i in range(len(prof) - 1) for k in range(n)], m, ang)
    def rings(s, R, m, ang=0, caps=(False, True)):
        """a skin over closed outlines of equal length, bottom to top"""
        n = len(R[0]); V = [p for r in R for p in r]; F = [(i * n + k, i * n + (k + 1) % n, (i + 1) * n + (k + 1) % n, (i + 1) * n + k) for i in range(len(R) - 1) for k in range(n)]
        if caps[0]: F.append(tuple(range(n))[::-1])
        if caps[1]: F.append(tuple(range((len(R) - 1) * n, len(R) * n)))
        s.add(V, F, m, ang)

def oct(w, z, c=0.0):
    """a square of half width w at height z, its corners cut by c"""
    if c <= 0: return [(-w, -w, z), (w, -w, z), (w, w, z), (-w, w, z)]
    a = w - c; return [(-a, -w, z), (a, -w, z), (w, -a, z), (w, a, z), (a, w, z), (-a, w, z), (-w, a, z), (-w, -a, z)]
def sides(f):
    """run f(place) for each of the four faces; place turns (along, out, z) into model space"""
    for q in range(4):
        c, s = [(1, 0), (0, 1), (-1, 0), (0, -1)][q]; f(lambda a, o, z, c=c, s=s: (a * c - o * s, a * s + o * c, z), q)
def slab(ms, at, a0, a1, o0, o1, z0, z1, m, skip=""):
    V = [at(a, o, z) for a in (a0, a1) for o in (o0, o1) for z in (z0, z1)]; F = dict(a=(0, 1, 3, 2), A=(4, 6, 7, 5), i=(0, 4, 5, 1), o=(2, 3, 7, 6), z=(0, 2, 6, 4), Z=(1, 5, 7, 3)); ms.add(V, [f for k, f in F.items() if k not in skip], m, 0)
def prism(ms, at, poly, o0, o1, m):
    """an outline in the face's own plane (along, z), standing out from o0 to o1"""
    n = len(poly); V = [at(a, o0, z) for a, z in poly] + [at(a, o1, z) for a, z in poly]; ms.add(V, [(k, (k + 1) % n, n + (k + 1) % n, n + k) for k in range(n)] + [tuple(range(n, 2 * n))], m, 0)

W_ = lambda cx: (1041.5 - cx) * M          # half width and height from the crop of sheet 21
Z_ = lambda cy: (12 - cy) * M
# the star: its outer edge at the top, pixels of the plaza plan (6.096 cm)
STAR = [(704, 188), (838, 322), (935, 318), (1064, 172), (1169, 397), (1440, 405), (1434, 668), (1638, 759), (1464, 951), (1655, 1126), (1447, 1248), (1451, 1567), (1190, 1518), (895, 1815), (591, 1506), (327, 1553), (328, 1230), (108, 1126), (291, 950), (111, 757), (329, 658), (332, 392), (612, 395)]
STAR = [((891.5 - x) * .06096, (y - 951.5) * .06096) for x, y in STAR][::-1]
def inset(P, d):
    """move every edge of an outline (counter-clockwise) in by d"""
    P = np.array(P, float); a = np.roll(P, 1, 0); b = np.roll(P, -1, 0); u = P - a; u /= np.linalg.norm(u, axis=1)[:, None]; w = b - P; w /= np.linalg.norm(w, axis=1)[:, None]
    n1, n2 = np.stack([-u[:, 1], u[:, 0]], 1), np.stack([-w[:, 1], w[:, 0]], 1); k = n1 + n2; return P + k * (d / np.maximum(1 + (n1 * n2).sum(1), .25))[:, None]
area = sum(a[0] * b[1] - a[1] * b[0] for a, b in zip(STAR, STAR[1:] + STAR[:1])); STAR = STAR if area > 0 else STAR[::-1]

def base(ms, lod):
    ring = lambda d, z: [(x, y, z) for x, y in inset(STAR, d)]
    top = FOOT + 8.67
    # Fort Wood: battered foot, capstone standing a little proud, a walk of its own width, the plaza inside
    R = [ring(-1.05, FOOT - 2.5), ring(-.85, FOOT + .1), ring(-.22, FOOT + 2.3), ring(0, FOOT + 3.4), ring(.05, top - .62)] + ([ring(-.10, top - .60), ring(-.10, top - .28)] if lod < 2 else []) + [ring(0, top - .25), ring(1.95, top)]
    ms.rings(R, FORT, 0, (False, False)); ms.rings([ring(1.95, top), ring(1.95, PLAZA)], FORT, 0, (False, False)); ms.add(ring(1.95, PLAZA), [tuple(range(len(STAR)))], PAVE, 0)
    # two terraces: a wall with a coping, a floor a metre below it
    for a, b, c, d, z1, z0 in ((45, 51, 1575, 1518, Z_(1518), PLAZA), (404, 410, 1415, 1362, Z_(1362), Z_(1575))):
        w0, w1 = W_(a), W_(b); f = z1 - (.92 if a == 45 else 1.04)
        ms.rings([oct(w0, z0), oct(w0, Z_(c)), oct(w1, Z_(c)), oct(w1, z1), oct(w1 - .45, z1), oct(w1 - .45, f)], CONC, 0, (False, True))
        if lod < 2:                                            # flights of steps up the back
            q = 1 if a == 45 else .78; at = lambda s, o, z: (s, -o, z); h = z1 - z0; mid = 7.4 * q
            for sg in (-1, 1): prism(ms, at, [(sg * 0, z0), (sg * (mid + 6.6 * q), z0), (sg * (mid + 6.4 * q), z0 + .9), (sg * (mid + 4.6 * q), z0 + 1.2), (sg * mid, z1), (0, z1)][::sg], w1 - .1, w0 + 1.7, CONC)
            if a == 45: ms.box(-3.5, 3.5, -w0 - 1.76, -w0 - 1.6, z0, z0 + 2.6, DARK)
        if a == 45 and lod < 2:
            def grilles(at, q):
                if q == 2: return
                for sg in (-1, 1):
                    for cx in (152, 257): slab(ms, at, sg * W_(cx) - .66, sg * W_(cx) + .66, w0 - .1, w0 + .03, Z_(1680), Z_(1614), DARK, "i")
            sides(lambda at, q: grilles(at, (q + 2) % 4 if q == 2 else q))
    # shaft, ledge by ledge
    foot = Z_(1362) - 1.04; k = [(580, None), (585, 1275), (590, 1242), (592, 1205), (595, 1195), (612, 1182), (618, 1172), (618, 1088), (603, 1068), (603, 1030), (612, 1020), (634, 1003), (634, 975), (641, 972), (641, 950), (656, 936), (656, 905)]
    if lod >= 2: k = [k[i] for i in (0, 3, 6, 7, 8, 9, 11, 16)]
    ms.rings([oct(W_(x), foot if y is None else Z_(y)) for x, y in k], STONE, 0, (False, True))
    pw = 121 * M; wall, lo, hi = W_(664), Z_(905), Z_(415)
    # four piers of rough stone at the corners, three open bays between square columns on each face
    ms.rings([oct(W_(676), lo), oct(W_(678), Z_(740)), oct(W_(664), Z_(738)), oct(W_(658), Z_(733)), oct(W_(658), Z_(722)), oct(W_(700) - 1.72, Z_(719)), oct(W_(700) - 1.72, hi)], STONE, 0, (False, False))
    for sx in (-1, 1):
        for sy in (-1, 1):
            if lod == 0:                                       # courses with rounded, uneven faces
                rng = np.random.default_rng(7 + sx + 3 * sy); cuts = [(876, 770, 4, 672), (718, 452, 9, 684)]
                for y0, y1, n, cx in cuts:
                    for i in range(n):
                        z0, z1 = Z_(y0 + (y1 - y0) * i / n) + .03, Z_(y0 + (y1 - y0) * (i + 1) / n) - .03; o = W_(cx - 2 * i / n * 3) + rng.uniform(-.05, .05); a = W_(800) - .02; e = .07
                        for r0, r1, zz0, zz1 in ((0, 0, z0, z1),):
                            x0, x1 = sorted((sx * a, sx * o)); y_0, y_1 = sorted((sy * a, sy * o)); q = lambda d, z: [(x0 + d * (sx < 0), y_0 + d * (sy < 0), z), (x1 - d * (sx > 0), y_0 + d * (sy < 0), z), (x1 - d * (sx > 0), y_1 - d * (sy > 0), z), (x0 + d * (sx < 0), y_1 - d * (sy > 0), z)]
                            ms.rings([q(e, z0), q(0, z0 + e), q(0, z1 - e), q(e, z1)], STONE, 0, (True, True))
            x0, x1 = sorted((sx * W_(803), sx * W_(692))); y0, y1 = sorted((sy * W_(803), sy * W_(692))); ms.box(x0, x1, y0, y1, Z_(719), hi, STONE, "zZ")
    def face(at, q):
        slab(ms, at, -W_(806), W_(806), wall - 1, wall, lo, Z_(740), STONE, "izZ")
        for cx in (807, 947): 
            for sg in (-1, 1):
                c = sg * (W_(cx) - 23 * M); slab(ms, at, c - .47, c + .47, W_(669) - 1.0, W_(669), Z_(720), Z_(474), STONE, "zZ")
                if lod < 2: slab(ms, at, c - .66, c + .66, W_(662) - 1.1, W_(662), Z_(472), Z_(450), STONE, "")
                if lod == 0:
                    for g in (-.22, 0, .22): slab(ms, at, c + g - .055, c + g + .055, W_(669) - .02, W_(669) + .004, Z_(645), Z_(485), DARK, "i")
        slab(ms, at, -W_(853), W_(853), W_(669) - .55, W_(669) - .12, Z_(719), Z_(668), STONE, "z"); slab(ms, at, -W_(806), W_(806), W_(669) - 1.2, W_(669) - .02, Z_(450), hi, STONE, "Z")
        slab(ms, at, -.62, .62, W_(700) - 1.8, W_(700) - 1.68, Z_(655), Z_(598), DARK, "i")
        if lod < 2:
            for i in range(10):
                c = at((i - 4.5) * 84 * M, 0, 0); n = 20 if lod == 0 else 10; t = np.arange(n) / n * 2 * np.pi; o = W_(618); r = 34 * M
                V = [at((i - 4.5) * 84 * M + rr * math.cos(a), o + h, Z_(1131) + rr * math.sin(a)) for rr, h in ((r, -.02), (r * .93, .10), (r * .5, .19)) for a in t] + [at((i - 4.5) * 84 * M, o + .21, Z_(1131))]
                ms.add(V, [(j * n + k_, j * n + (k_ + 1) % n, (j + 1) * n + (k_ + 1) % n, (j + 1) * n + k_) for j in range(2) for k_ in range(n)] + [(2 * n + k_, 2 * n + (k_ + 1) % n, 3 * n) for k_ in range(n)], STONE, 50)
            for i in range(8): c = (i - 3.5) * 101 * M; prism(ms, at, [(c - 21 * M, Z_(1028)), (c + 21 * M, Z_(1028)), (c + 21 * M, Z_(996)), (c, Z_(983)), (c - 21 * M, Z_(996))], W_(634) - .05, W_(608), STONE)
            slab(ms, at, -W_(858), W_(858), wall, wall + .07, Z_(856), Z_(762), STONE, "i")
        # doorway with its gable at the foot, a smaller one on the balcony
        o = W_(564); a = W_(939); prism(ms, at, [(-a, foot), (a, foot), (a, Z_(1242)), (0, Z_(1205)), (-a, Z_(1242))], W_(600), o, STONE); slab(ms, at, -.62, .62, o - .1, o + .02, foot, Z_(1304), DARK, "i")
        if lod < 2:
            for sg in (-1, 1): slab(ms, at, sg * W_(969) - .72, sg * W_(969) + .72, o - .1, o + .14, Z_(1300), Z_(1272), STONE, "i")
        prism(ms, at, [(-W_(981), Z_(334)), (W_(981), Z_(334)), (W_(981), Z_(196)), (0, Z_(164)), (-W_(981), Z_(196))], W_(740), W_(709), STONE); slab(ms, at, -W_(1012), W_(1012), W_(709) - .1, W_(709) + .015, Z_(334), Z_(222), DARK, "i")
    sides(face)
    k = [(692, 415, 0), (669, 390, 0), (642, 386, 0), (642, 352, 0), (636, 348, 0), (636, 334, 0)]
    ms.rings([oct(W_(x) + (.45 if y > 388 else 0), Z_(y)) for x, y, _ in k], STONE, 0, (True, True))
    # balcony: a solid parapet with round-headed posts
    o = W_(640); ms.rings([oct(o, Z_(334)), oct(o, Z_(274)), oct(o - .38, Z_(274)), oct(o - .38, Z_(334))], STONE, 0, (False, False))
    def posts(at, q):
        for a in (-W_(651) , -W_(806), -W_(962), W_(962), W_(806)):
            r = 15 * M; n = 8 if lod == 0 else 4; P = [(a - r, Z_(334)), (a + r, Z_(334))] + [(a + r * math.cos(t), Z_(277) + r * math.sin(t)) for t in np.linspace(0, math.pi, n)]
            prism(ms, lambda s, u, z: at(s, u, z), P, o - .5, W_(636), STONE); prism(ms, lambda s, u, z: at(-s, u, z), [(-x, z) for x, z in P], o - .3, o - .5, STONE)
    if lod < 2: sides(posts)
    cut = 56 * M; k = [(716, 334, 66), (716, 215, 66), (732, 196, 60), (732, 132, 60), (720, 112, 62), (712, 100, 62), (744, 84, 56), (744, 12, 56)]
    if lod >= 2: k = [k[i] for i in (0, 3, 5, 6, 7)]
    ms.rings([oct(W_(x), Z_(y), c * M) for x, y, c in k[:-2]] + [oct(W_(744), Z_(86), cut)], STONE, 0, (False, False)); ms.rings([oct(W_(744), Z_(84), cut), oct(W_(744), Z_(14), cut), oct(W_(744) - .4, .06, cut), oct(1.0, .10, .2)], COPPER, 0)

def torch(ms, lod):
    c = (XS(221.5), (YW(574) + YE(168.5)) / 2); u = 1.6 * M; n = (48, 24, 10, 6)[lod]; p = lambda L: [(r * u, ZZ(v)) for r, v in L]
    flute = (lambda a, i: 1 - .075 * abs(math.cos(8 * a)) ** 6) if lod == 0 else None
    ms.lathe(p([(.5, 297), (5, 295), (9, 290), (10.5, 285), (9.5, 282)]), n, c, COPPER); 
    ms.lathe(p([(9.5, 282), (13, 272), (14, 264), (18, 262), (18, 256), (16.5, 255), (16.5, 251), (14.5, 249)]), n, c, COPPER, (lambda a, i: 1 + .05 * math.cos(8 * a) * (i in (1, 2))) if lod == 0 else None, 30)
    ms.lathe(p([(14.5, 249), (14.5, 243), (16.5, 170), (17, 162), (20, 160)]), n * (2 if lod == 0 else 1), c, COPPER, (lambda a, i: flute(a, i) if 1 <= i <= 2 else 1) if flute else None, 30)
    ms.lathe(p([(20, 160), (22, 158), (22, 152), (20, 150), (19, 148), (22, 144), (30, 141), (38, 139.5), (46.5, 139), (47.5, 134), (51, 132), (51, 130), (45, 128)]), n, c, COPPER, None, 30)
    # the gallery: open tracery, read as arches in relief; a rail on posts
    if lod == 0:
        a = np.linspace(0, 2 * np.pi, 161)[:-1]; rows = np.linspace(128, 104, 9); N = len(a); V = []; q = (a * 16 / (2 * np.pi)) % 1
        for v in rows:
            t = (128 - v) / 24; r = 45 - 5 * math.sin(math.pi * min(t * 1.1, 1)) * .8 + 2.5 * t ** 4; arch = np.abs(np.hypot((q - .5) * 2, t * .95) - .92) < .17; foil = np.hypot((q - .5) * 3.2, (t - .45) * 1.6) < .45; h = np.where(arch | foil, .10, -.05)
            z = ZZ(v) + (.10 * np.cos(2 * np.pi * q) * (t > .95)); V += list(np.stack([c[0] + (r * u + h) * np.cos(a), c[1] + (r * u + h) * np.sin(a), np.broadcast_to(z, N)], 1))
        ms.add(V, [(i * N + k, i * N + (k + 1) % N, (i + 1) * N + (k + 1) % N, (i + 1) * N + k) for i in range(8) for k in range(N)], COPPER, 35)
        ms.lathe(p([(44, 104), (41, 104), (41, 131)]), n, c, COPPER); ms.lathe(p([(44, 93.5), (44.8, 93.0), (44, 92.5), (43.2, 93), (44, 93.5)]), n, c, COPPER)
        for i in range(16): t = i / 16 * 2 * math.pi; x, y = c[0] + 44 * u * math.cos(t), c[1] + 44 * u * math.sin(t); ms.box(x - .025, x + .025, y - .025, y + .025, ZZ(106), ZZ(93), COPPER, "zZ")
    else: ms.lathe(p([(45, 128), (41, 118), (43, 107), (46, 104), (41, 104), (41, 131)]), n, c, COPPER, None, 35)
    ms.lathe(p([(41, 131), (17.5, 131), (17.5, 90), (19, 88), (19, 84), (17, 82), (0.1, 82)]), n, c, COPPER, None, 35)

def crown(ms, lod):
    """the diadem: half an ellipse in a plane tilted up to the front, a band of windows, seven rays"""
    u = 1.6 * M; cx = XS(382.0); e0 = np.array([cx, YE(352), ZZ(434)]); f = np.array([0, math.cos(math.radians(26.3)), math.sin(math.radians(26.3))]); up = np.array([0, -f[2], f[1]]); right = np.array([1., 0, 0])
    a, b = 62 * u, 96 * u; P = lambda t, out, h: e0 + right * (a + out) * math.cos(t) + f * (b + out) * math.sin(t) + up * h
    n = (75, 25, 12, 6)[lod]; T = np.linspace(-.06, math.pi + .06, n + 1); H = lambda t: (.36 + .55 * max(0, math.sin(t)) ** .8)
    # (height share, how far out): lower rim, sill, lintel, the rim that flares over the hair
    prof = [(-.10, -.03), (-.10, .07), (.10, .07), (.10, .02), (.80, .10), (.80, .20), (1.04, .28), (1.04, .02), (.6, -.25)]
    V = [P(t, o * (.6 + .4 * math.sin(max(0, min(t, math.pi)))) , h * H(t)) for h, o in prof for t in T]; N = n + 1
    ms.add(V, [(i * N + k, i * N + k + 1, (i + 1) * N + k + 1, (i + 1) * N + k) for i in range(len(prof) - 1) for k in range(n)], COPPER, 30)
    if lod < 2:
        for i in range(25):
            t = math.pi * (i + .5) / 25; w = math.pi / 25 * .33; q = [P(t + s * w, o + .012, h * H(t)) for h, o in ((.14, .025), (.70, .088)) for s in (-1, 1)]; ms.add(q, [(0, 1, 3, 2)], GLASS, 0)
    c = np.array([XS(383), YE(292), ZZ(384)]); d = np.array([0, math.cos(math.radians(38)), math.sin(math.radians(38))])
    for A, base in ((0, 1.18), (45, 1.55), (-45, 1.55), (69, 1.85), (-69, 1.85), (90, 1.75), (-90, 1.75)):
        t = math.radians(A); v = d * math.cos(t) + right * math.sin(t); s = np.cross(v, np.cross(right, d)); s /= np.linalg.norm(s); m_ = np.cross(v, s); L = 78 * u; o = c + v * (base - .35); r = .235; h = .13
        o = o + np.array([0, -.62, -.62]) * (abs(A) / 90) ** 2; tip = o + v * (L + .35)
        q = [o + s * r, o + m_ * h, o - s * r, o - m_ * h, tip + s * .035, tip + m_ * .03, tip - s * .035, tip - m_ * .03]; ms.add(q, [(k, (k + 1) % 4, 4 + (k + 1) % 4, 4 + k) for k in range(4)] + [(4, 5, 6, 7)], COPPER, 0)

def tablet(ms, lod):
    P = [np.array([XS(s), YE(e), ZZ(v)]) for s, e, v in ((665, 301, 697), (583, 383, 641), (561, 316, 874))]; O, B, C = P; ac = C - O; H = np.linalg.norm(ac); ac /= H; ab = B - O; ab -= ac * (ab @ ac); L = np.linalg.norm(ab); ab /= L
    n = np.cross(ac, ab); n = n if n[1] > 0 else -n; at = lambda i, j, o: O + ab * i + ac * j + n * o
    k = [(0, .62), (.24, .62), (.24, 0), (L - .24, 0), (L - .24, .30), (L, .30), (L, H), (0, H)] if lod < 2 else [(0, 0), (L, 0), (L, H), (0, H)]; N = len(k)
    ms.add([at(i, j, -.61) for i, j in k] + [at(i, j, 0) for i, j in k], [tuple(range(N))[::-1], tuple(range(N, 2 * N))] + [(q, (q + 1) % N, N + (q + 1) % N, N + q) for q in range(N)], COPPER, 0)
    if lod == 0:
        rd = -ab if (np.cross(-ab, -ac) @ n) > 0 else ab
        for text, j, size in (("JULY", 1.55, .74), ("IV", 2.65, .74), ("MDCCLXXVI", 3.75, .74)):
            cu = bpy.data.curves.new("t", "FONT"); cu.body = text; cu.size = size; cu.extrude = .035; cu.resolution_u = 2; cu.align_x = "CENTER"; o = bpy.data.objects.new("t", cu); bpy.context.scene.collection.objects.link(o); bpy.context.view_layer.update()
            me = bpy.data.meshes.new_from_object(o.evaluated_get(bpy.context.evaluated_depsgraph_get())); q = np.array([v.co[:] for v in me.vertices]); q[:, 0] *= .92 if len(text) > 4 else 1.1
            ms.add([at(L / 2 if text != "MDCCLXXVI" else L / 2 + .15, j, .03) + rd * x - ac * y + n * z for x, y, z in q], [tuple(p.vertices) for p in me.polygons], COPPER, 0); bpy.data.objects.remove(o)

# ---------------------------------------------------------------- the carved skin
FIELD = {}
def slope(name, V):
    """the way out at points of the skin, from the field it was cut from: finer than the thinned triangles"""
    f, lo, h = FIELD[name]
    def at(P):
        q = np.clip((P - lo) / h, 0, np.array(f.shape) - 1.001); i = q.astype(int); w = q - i; o = 0.
        for c in range(8):
            k = [(c >> b) & 1 for b in range(3)]; o = o + f[i[:, 0] + k[0], i[:, 1] + k[1], i[:, 2] + k[2]] * np.prod([w[:, b] if k[b] else 1 - w[:, b] for b in range(3)], 0)
        return o
    e = 1.3 * h; N = np.stack([at(V + e * np.eye(3)[a]) - at(V - e * np.eye(3)[a]) for a in range(3)], 1); return N / np.maximum(np.linalg.norm(N, axis=1), 1e-9)[:, None]
def skin(name):
    d = np.load(os.path.join(W, name + ".npz")); f = np.clip(d["f"].astype(np.float32), -1, 1); h = float(d["h"]); f[0] = f[-1] = 1; f[:, 0] = f[:, -1] = 1; f[:, :, 0] = f[:, :, -1] = 1
    g = vdb.FloatGrid(1.0); g.copyFromArray(f); V, Q = g.convertToQuads(0.0); me = bpy.data.meshes.new(name); me.from_pydata((V * h + d["lo"]).tolist(), [], Q.tolist()); o = bpy.data.objects.new(name, me); bpy.context.scene.collection.objects.link(o)
    b = bmesh.new(); b.from_mesh(me); bmesh.ops.triangulate(b, faces=b.faces)
    # crumbs left by the carving go
    seen, drop = set(), []
    for v in b.verts:
        if v.index in seen: continue
        st, grp = [v], [v]; seen.add(v.index)
        while st:
            for e in st.pop().link_edges:
                for w in e.verts:
                    if w.index not in seen: seen.add(w.index); st.append(w); grp.append(w)
        if len(grp) < 200: drop += grp
    bmesh.ops.delete(b, geom=drop, context="VERTS"); b.to_mesh(me); b.free(); FIELD[name] = (f, d["lo"], h); return o
def thin(o, tris):
    m = o.modifiers.new("d", "DECIMATE"); m.ratio = min(1, tris / len(o.data.polygons)); m.use_collapse_triangulate = True; bpy.context.view_layer.update(); me = bpy.data.meshes.new_from_object(o.evaluated_get(bpy.context.evaluated_depsgraph_get())); o.modifiers.remove(m); return me
SHARE = dict(robe=(56000, 15000, 3600, 600), arm=(6000, 1800, 420, 90), hand=(3600, 1000, 200, 0), feet=(1600, 500, 90, 0), head=(26000, 5000, 900, 130), flame=(3200, 900, 200, 50))

def finish(ms):
    """one triangle list: corners split where the surface turns sharply; open sky from rays"""
    P, N, MA = [], [], []
    for V, F, m, ang in ms.P:
        me = bpy.data.meshes.new("q"); me.from_pydata(V.tolist(), [], F); b = bmesh.new(); b.from_mesh(me)
        if ang >= 0: bmesh.ops.remove_doubles(b, verts=b.verts, dist=1e-4); bmesh.ops.recalc_face_normals(b, faces=b.faces)
        bmesh.ops.triangulate(b, faces=b.faces); b.normal_update(); lim = math.cos(math.radians(abs(ang)))
        fn = {f.index: np.array(f.normal) for f in b.faces}; ar = {f.index: f.calc_area() for f in b.faces}; b.faces.ensure_lookup_table()
        for f in b.faces:
            if ar[f.index] < 1e-7: continue
            for l in f.loops:
                q = sum((fn[g.index] * ar[g.index] for g in l.vert.link_faces if fn[g.index] @ fn[f.index] >= lim - 1e-6), np.zeros(3)); k = np.linalg.norm(q); P.append(l.vert.co[:]); N.append(q / k if k > 0 else fn[f.index]); MA.append(m)
        b.free(); bpy.data.meshes.remove(me)
    return np.array(P), np.array(N), np.array(MA)
def orient(P, N):
    """open walls and floors can come out inside out: a triangle faces the side from which more of the sky can be reached.
    A ground sheet closes the model from below, so the hollow inside sees none"""
    g = 400.; z = FOOT - 2.4; V = [tuple(v) for v in P] + [(-g, -g, z), (g, -g, z), (g, g, z), (-g, g, z)]; n = len(P)
    t = BVHTree.FromPolygons(V, [(i, i + 1, i + 2) for i in range(0, n, 3)] + [(n, n + 1, n + 2), (n, n + 2, n + 3)])
    c, m = P.reshape(-1, 3, 3).mean(1), N.reshape(-1, 3, 3).mean(1); m /= np.maximum(np.linalg.norm(m, axis=1), 1e-9)[:, None]
    i = np.arange(48) + .5; ph = np.arccos(1 - 2 * i / 48); th = np.pi * (1 + 5 ** .5) * i; D = np.stack([np.cos(th) * np.sin(ph), np.sin(th) * np.sin(ph), np.cos(ph)], 1); f = np.zeros(len(c), bool)
    for k in range(len(c)):
        w = D @ m[k]; free = np.array([t.ray_cast(Vector(c[k] + m[k] * (.02 if q > 0 else -.02)), Vector(d), 300.)[0] is None for d, q in zip(D, w)]); f[k] = (free & (w < 0)).sum() > (free & (w > 0)).sum() + 1
    print("turned", f.sum(), "of", len(f)); P, N = P.reshape(-1, 3, 3).copy(), N.reshape(-1, 3, 3).copy(); P[f] = P[f][:, ::-1]; N[f] = -N[f][:, ::-1]; return P.reshape(-1, 3), N.reshape(-1, 3)
def sky(P, N, bvh, n=40):
    rng = np.random.default_rng(1); i = np.arange(n) + .5; ph = np.arccos(1 - i / n); th = np.pi * (1 + 5 ** .5) * i; D = np.stack([np.cos(th) * np.sin(ph), np.sin(th) * np.sin(ph), np.cos(ph)], 1); out = np.zeros(len(P))
    for k in range(len(P)):
        m = N[k]; s = D @ m; o = Vector(P[k] + m * .06); hit = tot = 0.
        for d, w in zip(D, s):
            q = d
            if w < 0: q = d - 2 * w * m; w = -w
            r = bvh.ray_cast(o, Vector(q), 14.0); tot += w; hit += w * (0 if r[0] is None else 1 - min(1, r[3] / 14.0) ** .5 * .6)
        out[k] = 1 - hit / max(tot, 1e-6)
    return out

skins = {k: skin(k) for k in SHARE}; print("SKINS", {k: len(o.data.polygons) for k, o in skins.items()}, flush=True)
LOD = []; keep = []
for lod in range(4):
    ms = Mesh(); base(ms, lod); torch(ms, lod); crown(ms, lod); tablet(ms, lod); P, N, MA = finish(ms); hard = len(P) // 3; S = []
    for k, o in skins.items():
        if not SHARE[k][lod]: continue
        me = thin(o, SHARE[k][lod]); n = len(me.vertices); V = np.zeros(n * 3); me.vertices.foreach_get("co", V); V = V.reshape(-1, 3); me.calc_loop_triangles(); T = np.zeros(len(me.loop_triangles) * 3, int); me.loop_triangles.foreach_get("vertices", T); T = T.reshape(-1, 3)
        T = T[V[T][:, :, 2].max(1) > .03]; q = V[T]; fn = np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]); l = np.linalg.norm(fn, axis=1); vn = np.zeros((n, 3)); [np.add.at(vn, T[:, i], fn) for i in range(3)]; vn /= np.maximum(np.linalg.norm(vn, axis=1), 1e-9)[:, None]
        g = slope(k, V); g = np.where(((g * vn).sum(1) > .2)[:, None], g, vn); c = g[T]; S.append((q.reshape(-1, 3), c.reshape(-1, 3), np.full(len(q) * 3, GOLD if k == "flame" else COPPER))); bpy.data.meshes.remove(me)
    P = np.vstack([P] + [s[0] for s in S]); N = np.vstack([N] + [s[1] for s in S]); MA = np.concatenate([MA] + [s[2] for s in S])
    if lod == 0: LO, HI = P.min(0) - .01, P.max(0) + .01
    if lod < 3: bvh = BVHTree.FromPolygons([tuple(v) for v in P], [(i, i + 1, i + 2) for i in range(0, len(P), 3)])
    P[:hard * 3], N[:hard * 3] = orient(P[:hard * 3], N[:hard * 3])
    N[MA == PAVE] = (0, 0, 1)
    # open sky of the built parts: a corner is judged a little inside its own triangle (it may stand in a wall), a wide floor as open
    q = P[:hard * 3].reshape(-1, 3, 3); c = q.mean(1, keepdims=True); l = np.linalg.norm(c - q, axis=2, keepdims=True); m = N[:hard * 3].reshape(-1, 3, 3)
    pt = (q + (c - q) * np.minimum(.5, 1.0 / np.maximum(l, 1e-6))).reshape(-1, 3); wide = np.repeat((m[:, :, 2].mean(1) > .98) & (np.linalg.norm(np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]), axis=1) > 16), 3)
    ho = np.full(len(P), -1.); ho[:hard * 3] = np.where(wide, .95, sky(pt, m.reshape(-1, 3), bvh, 24))
    _, g = np.unique(np.round(np.hstack([P[:hard * 3] * 100, N[:hard * 3] * 20])).astype(int), axis=0, return_inverse=True); g = g.ravel(); ho[:hard * 3] = np.round((np.bincount(g, ho[:hard * 3]) / np.bincount(g))[g] * 25) / 25
    key = np.concatenate([np.round((P - LO) / (HI - LO) * 65535), np.round(N * 127), MA[:, None], np.round(ho * 100)[:, None]], 1).astype(np.int32); q, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True); inv = inv.ravel()
    ao = ho[first]; k = ao < 0; ao[k] = sky(P[first][k], N[first][k], bvh, 40 if lod < 2 else 24); v = np.zeros(len(q), dtype=[("p", "<u2", 4), ("n", "i1", 4), ("c", "u1", 4)])
    v["p"][:, :3] = q[:, :3]; v["p"][:, 3] = q[:, 6]; v["n"][:, :3] = q[:, 3:6]; v["n"][:, 3] = np.round(np.clip(ao, 0, 1) * 127); v["c"][:, :3] = np.array([COL[m] for m in range(8)])[q[:, 6]]; v["c"][:, 3] = 255
    LOD.append((v, inv.astype("<u4"))); print("LOD", lod, "tris", len(inv) // 3, "hard", hard, "verts", len(v), flush=True); keep.append((P, N))
os.makedirs(OUT, exist_ok=True); vo = io = 0; meta = []
for v, i in LOD: meta.append([io, len(i), vo]); vo += len(v); io += len(i)
open(os.path.join(OUT, "liberty.bin"), "wb").write(b"".join(v.tobytes() for v, _ in LOD) + b"".join(i.tobytes() for _, i in LOD))
json.dump(dict(vertices=vo, indices=io, stride=16, lo=LO.tolist(), hi=HI.tolist(), foot=FOOT, plaza=PLAZA, star=[[round(float(x), 2), round(float(y), 2)] for x, y in STAR], lods=meta), open(os.path.join(OUT, "liberty.json"), "w")); print("BIN", (vo * 16 + io * 4) / 1e6, "MB")
