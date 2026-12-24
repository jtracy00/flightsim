"""The Statue of Liberty's skin, carved from the measured drawings (WORKPLAN 19.10). Step 1 of 2; build.py is the second.
  tools/.venv/bin/python tools/blender/liberty/sculpt.py <work dir>
Sources, all US government work: HAER NY-138 elevations from four sides (reference/landmarks/liberty, 1:128, 20.32 mm a pixel) and the plan
sections of the copper skin at levels 1, 3, 5 and 7 (sheet 3 of 5, 1986), read off by hand below.
A body is a stack of cross-sections: their width comes from the front drawing, their depth from the side one, their shape from the plan
sections. Every fold line then becomes a crease: the skin bulges between lines, and what hangs under another layer lies deeper.
Axes: +y the way she faces, +x her right (the torch), z up from the top of the pedestal, metres.
Drawing coordinates (u, v): 1.6 pixels, from the corner of the crop."""
import os, sys
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as nd
HERE = os.path.dirname(os.path.abspath(__file__)); REF = os.path.join(HERE, "../../../reference/landmarks/liberty"); OUT = sys.argv[1]
M = .02032
ZZ = lambda v: (2242 - 1.6 * np.asarray(v, float)) * M
XS = lambda u: (591.5 - 1.6 * np.asarray(u, float)) * M
XN = lambda u: (1.6 * np.asarray(u, float) - 593.5) * M
YE = lambda u: (596 - 1.6 * np.asarray(u, float)) * M
YW = lambda u: (1.6 * np.asarray(u, float) - 593.5) * M
lin = lambda n: {k: np.asarray(Image.open(os.path.join(REF, f"{k}.png")).convert("L")) < 128 for k in n}
LINES = lin("SNEW")

# ---------------------------------------------------------------- shapes
def poly_ext(P, z, fu):
    """a side view's polygon (u, v) -> lower and upper bound at heights z (nan outside)"""
    P = np.array(P, float); q = fu(P[:, 0]); h = ZZ(P[:, 1]); lo, hi = np.full(len(z), np.inf), np.full(len(z), -np.inf)
    for i in range(len(P)):
        j = (i + 1) % len(P); a, b = h[i], h[j]
        if a == b: continue
        m = (z >= min(a, b)) & (z <= max(a, b)); s = q[i] + (z[m] - a) / (b - a) * (q[j] - q[i]); lo[m] = np.minimum(lo[m], s); hi[m] = np.maximum(hi[m], s)
    return lo, hi
class Grid:
    def __init__(s, lo, hi, h):
        s.h = h; s.lo = np.array(lo, float); n = np.ceil((np.array(hi) - s.lo) / h).astype(int) + 1
        s.x, s.y, s.z = [s.lo[i] + h * np.arange(n[i]) for i in range(3)]; s.f = np.full(n, 9., np.float32)
        s.X, s.Y = np.meshgrid(s.x, s.y, indexing="ij")
    def add(s, f, k=0.0, at=(slice(None),) * 3):
        a = s.f[at]
        if k: t = np.clip(.5 + .5 * (a - f) / k, 0, 1); s.f[at] = f * t + a * (1 - t) - k * t * (1 - t)
        else: s.f[at] = np.minimum(a, f)
    def hull(s, A, fa, B, fb, p=2.3, k=0.0, soft=1.5):
        """a solid from its outline in the front view (A) and in a side view (B): superellipses, level by level"""
        (x0, x1), (y0, y1) = poly_ext(A, s.z, fa), poly_ext(B, s.z, fb); f = np.full(s.f.shape, 9., np.float32)
        for t in np.nonzero((x1 > x0 + .02) & (y1 > y0 + .02))[0]:
            a, b = (x1[t] - x0[t]) / 2, (y1[t] - y0[t]) / 2; X, Y = (s.X - (x0[t] + x1[t]) / 2) / a, (s.Y - (y0[t] + y1[t]) / 2) / b
            r = (np.abs(X) ** p + np.abs(Y) ** p) ** (1 / p); g = np.hypot(X / a, Y / b) / np.maximum(np.hypot(X, Y), 1e-6); f[:, :, t] = (r - 1) / np.maximum(g, 1e-3)
        f = np.where(f > 8, 9, f)
        if soft: f = nd.gaussian_filter1d(np.minimum(f, 1.5), soft, axis=2)
        s.add(f, k); return f
    def ball(s, c, r, k=0.0, rot=None, sub=False):
        P = np.stack(np.broadcast_arrays(s.X[:, :, None] - c[0], s.Y[:, :, None] - c[1], s.z[None, None] - c[2]), -1)
        if rot is not None: P = P @ np.asarray(rot).T
        r = np.broadcast_to(r, 3); q = np.linalg.norm(P / r, axis=-1); f = ((q - 1) * q / np.maximum(np.linalg.norm(P / r ** 2, axis=-1), 1e-5)).astype(np.float32)
        if sub: t = np.clip(.5 - .5 * (s.f + f) / max(k, 1e-6), 0, 1); s.f = (s.f * (1 - t) - f * t + k * t * (1 - t)).astype(np.float32)
        else: s.add(f, k)
    def limb(s, P, R, k=0.0, inner=.05, flat=None):
        """a chain of round cones through points P with radii R"""
        P = np.array(P, float); R = np.broadcast_to(R, len(P)).astype(float); g = None
        for a, b, ra, rb in zip(P, P[1:], R, R[1:]):
            lo, hi = np.minimum(a, b) - max(ra, rb) - .6, np.maximum(a, b) + max(ra, rb) + .6
            i, j, l = [slice(*np.searchsorted(w, (lo[q], hi[q]))) for q, w in enumerate((s.x, s.y, s.z))]
            d = b - a; Q = np.stack(np.broadcast_arrays(s.X[i, j][:, :, None] - a[0], s.Y[i, j][:, :, None] - a[1], s.z[None, None, l] - a[2]), -1)
            t = np.clip(Q @ d / (d @ d), 0, 1); f = (np.linalg.norm(Q - t[..., None] * d, axis=-1) - (ra + (rb - ra) * t)).astype(np.float32)
            s.add(f, k if g is None else inner, (i, j, l)); g = 1
    def save(s, name): np.savez(os.path.join(OUT, name + ".npz"), f=s.f.astype(np.float16), lo=s.lo, h=s.h); print(name, s.f.shape, flush=True)

# ---------------------------------------------------------------- creases of one drawing
def strokes(k):
    a = LINES[k].copy()
    # the levels are ruled across the figure: rows with long runs lose what is not taller than the rule
    run = nd.binary_opening(a, np.ones((1, 45))); rows = nd.binary_dilation(run.sum(1) > 130, iterations=2)[:, None]; a &= ~(rows & ~nd.binary_opening(a, np.ones((6, 1))))
    out = nd.label(~nd.binary_closing(np.pad(LINES[k], 4), iterations=2)[4:-4, 4:-4])[0]; out = out == out[0, 0]
    edge = nd.distance_transform_edt(~out) < 7                                         # the outline itself is no fold
    return a & ~edge, out
UNDER = dict(            # layers: (height of the cloth there, m, outline)
    S=[(-.42, [(533, 1118), (455, 1149), (411, 1172), (456, 1195), (420, 1222), (345, 1258), (290, 1306), (262, 1345), (255, 1400), (560, 1400), (540, 1200)]),
       (-.22, [(262, 712), (300, 676), (350, 636), (385, 603), (425, 566), (440, 545), (345, 500), (300, 470), (230, 560), (235, 640)]),
       (.12, [(447, 640), (437, 760), (430, 850), (437, 870), (425, 1010), (415, 1168), (455, 1195), (455, 1150), (535, 1100), (500, 900), (480, 780), (468, 700)])],
    N=[(-.42, [(205, 1255), (215, 1268), (250, 1313), (310, 1242), (345, 1292), (395, 1325), (440, 1322), (470, 1400), (205, 1400)]),
       (-.16, [(340, 1160), (480, 1118), (520, 1200), (520, 1270), (440, 1322), (395, 1325), (345, 1292), (310, 1240), (345, 1205)]),
       (-.20, [(300, 555), (350, 590), (400, 640), (470, 740), (500, 700), (540, 600), (560, 480), (420, 500)])],
    E=[(-.42, [(226, 1108), (300, 1196), (300, 1240), (350, 1281), (400, 1212), (398, 1273), (470, 1320), (478, 1290), (560, 1400), (215, 1400), (218, 1160)])],
    W=[(-.40, [(538, 1256), (500, 1302), (430, 1328), (370, 1348), (330, 1368), (310, 1400), (560, 1400), (560, 1250)]),
       (-.14, [(320, 1116), (400, 1121), (480, 1092), (548, 1032), (548, 1250), (430, 1328), (370, 1348), (230, 1270), (250, 1255)]),
       (.14, [(318, 575), (325, 690), (365, 800), (420, 834), (500, 812), (548, 740), (540, 700), (480, 762), (400, 772), (360, 722), (335, 600)])])
MASK = dict(S=[[(583, 636), (672, 697), (665, 780), (561, 880), (540, 868), (530, 760)], [(170, 0), (170, 420), (232, 470), (242, 512), (262, 500), (310, 420), (290, 0)], [(310, 340), (450, 340), (450, 540), (345, 540)]],
            E=[[(290, 690), (383, 640), (398, 745), (425, 760), (425, 802), (385, 845), (316, 880), (292, 800)], [(250, 350), (410, 350), (410, 520), (300, 540), (255, 460)]],
            N=[[(70, 640), (160, 630), (200, 700), (150, 800), (75, 760)], [(300, 340), (430, 340), (430, 510), (300, 510)]], W=[[(330, 350), (450, 350), (470, 520), (330, 520)], [(460, 0), (460, 500), (505, 500), (560, 0)]])
AMP, SOFT = .42, .16
def relief(k):
    ln, out = strokes(k); n, m = ln.shape; d = nd.distance_transform_edt(~ln) * M
    h = AMP * (1 - np.exp(-d / SOFT)) - AMP; im = Image.new("F", (m, n), 0.); ok = Image.new("F", (m, n), 1.)
    for v, P in UNDER[k]: ImageDraw.Draw(im).polygon([(u * 1.6, w * 1.6) for u, w in P], fill=v)
    for P in MASK[k]: ImageDraw.Draw(ok).polygon([(u * 1.6, w * 1.6) for u, w in P], fill=0.)
    # the drawing ends at the outline: carry the last value on past it
    h = h + nd.gaussian_filter(np.asarray(im), 1.2); w = nd.gaussian_filter(np.asarray(ok) * ~nd.binary_dilation(out, iterations=6), 3)
    i = nd.distance_transform_edt(w < .3, return_distances=False, return_indices=True); return nd.gaussian_filter(h, 1.0)[tuple(i)].astype(np.float32), np.maximum(w, .02).astype(np.float32)
def drape(g, sel=None, gain=1.0):
    """push the skin in along its own normal by what each drawing shows there, each seen as squarely as the skin faces it"""
    I = np.nonzero(np.abs(g.f) < 1.1 if sel is None else (np.abs(g.f) < 1.1) & sel); f = nd.gaussian_filter(np.clip(g.f, -2, 2), 1.5)
    N = []
    for q in range(3): N.append(np.gradient(f, g.h, axis=q)[I])
    l = np.sqrt(sum(v * v for v in N)) + 1e-6; nx, ny = N[0] / l, N[1] / l; x, y, z = g.x[I[0]], g.y[I[1]], g.z[I[2]]
    row = 2242 - z / M; top = bot = 0.
    for k, face, col in (("S", ny, 591.5 - x / M), ("N", -ny, 593.5 + x / M), ("E", -nx, 596 - y / M), ("W", nx, 593.5 + y / M)):
        h, w = relief(k); a = np.maximum(face, 0) ** 3 + 1e-4; c = [np.clip(row, 0, h.shape[0] - 1), np.clip(col, 0, h.shape[1] - 1)]
        a = a * nd.map_coordinates(w, c, order=1); top = top + a * nd.map_coordinates(h, c, order=1); bot = bot + a
    g.f[I] -= (gain * top / bot).astype(np.float32); g.f = nd.gaussian_filter(np.clip(g.f, -1.5, 1.5), .8)

# ---------------------------------------------------------------- plan sections: pixels of the sheet at 1920 wide, 31.05 mm each; (centre, height)
L7 = [(396, 28), (430, 30), (470, 38), (505, 52), (525, 68), (545, 80), (540, 95), (525, 110), (533, 135), (530, 165), (525, 180), (518, 206), (490, 228), (512, 232), (518, 245), (508, 254), (490, 250), (470, 232), (455, 228), (465, 240),
      (462, 262), (448, 270), (435, 262), (430, 255), (410, 268), (390, 285), (372, 293), (352, 288), (325, 285), (300, 270), (285, 250), (278, 225), (284, 195), (288, 170), (280, 150), (290, 135), (285, 110), (300, 92), (308, 75), (325, 58), (340, 40), (365, 38), (385, 42)]
L5 = [(396, 533), (415, 531), (440, 541), (450, 553), (475, 552), (503, 574), (530, 600), (550, 630), (560, 655), (550, 685), (535, 705), (510, 735), (488, 745), (460, 747), (443, 758), (447, 772), (470, 780), (474, 800), (460, 812), (438, 812), (425, 826), (390, 834), (365, 826),
      (360, 808), (330, 808), (315, 795), (318, 775), (300, 760), (288, 735), (265, 712), (245, 682), (248, 662), (272, 642), (262, 612), (266, 580), (282, 561), (310, 548), (335, 536), (358, 540), (370, 549), (380, 538)]
L3 = [(405, 1051), (430, 1056), (455, 1075), (478, 1096), (498, 1118), (505, 1155), (535, 1165), (560, 1195), (570, 1235), (562, 1265), (535, 1288), (503, 1302), (453, 1318), (405, 1302), (392, 1318), (382, 1332), (355, 1318), (320, 1302), (305, 1294), (313, 1286), (288, 1265), (278, 1250),
      (285, 1235), (276, 1215), (284, 1200), (272, 1178), (268, 1155), (252, 1140), (260, 1132), (284, 1112), (300, 1082), (325, 1068), (342, 1068), (345, 1080), (362, 1078), (355, 1062), (368, 1052), (385, 1058)]
L1 = [(440, 1562), (460, 1570), (480, 1567), (485, 1580), (480, 1605), (490, 1618), (515, 1622), (522, 1645), (545, 1665), (548, 1690), (535, 1705), (537, 1730), (550, 1745), (548, 1775), (560, 1800), (570, 1830), (550, 1838), (540, 1848), (515, 1842), (500, 1858), (470, 1866), (440, 1860), (430, 1838),
      (415, 1836), (410, 1856), (385, 1860), (350, 1832), (335, 1856), (305, 1850), (308, 1825), (285, 1810), (278, 1780), (285, 1765), (310, 1755), (308, 1715), (298, 1690), (302, 1665), (290, 1640), (262, 1632), (250, 1618), (262, 1594), (290, 1592), (318, 1588), (335, 1600), (345, 1625), (365, 1637), (385, 1620), (410, 1612), (428, 1605), (425, 1590), (430, 1570)]
def section(P):
    """a plan outline -> signed distance on a grid of -1.4..1.4, its own box being -1..1"""
    P = np.array(P, float); P = np.stack([P[:, 0], -P[:, 1]], 1); a, b = P.min(0), P.max(0); q = (P - (a + b) / 2) / ((b - a) / 2); n = 560
    im = Image.new("1", (n, n)); ImageDraw.Draw(im).polygon([tuple(v) for v in (q + 1.4) / 2.8 * n], fill=1); m = np.asarray(im).T
    d = nd.distance_transform_edt(~m) - nd.distance_transform_edt(m); return nd.gaussian_filter(d * 2.8 / n, 4).astype(np.float32)
def outline(k, side, V):
    """the figure's edge in a drawing at rows V: the first or last pixel inside"""
    ln, out = strokes(k); r = ~out[np.clip(np.round(np.asarray(V) * 1.6).astype(int), 0, len(out) - 1)]; u = np.where(side < 0, r.argmax(1), r.shape[1] - 1 - r[:, ::-1].argmax(1)); return nd.median_filter(u / 1.6, 5)

def robe():
    g = Grid((-7.9, -6.4, -.15), (6.2, 6.7, 30.6), .07); v = np.array((2242 - g.z / M) / 1.6); I = lambda T: np.interp(v, *np.array(sorted(T), float).T)
    low = outline("S", -1, v); high = I([(500, 330), (530, 300), (560, 275), (600, 264), (690, 260), (720, 258)]); xr = XS(np.where(v > 715, np.where(v > 1330, np.maximum(low, 216), low), high))
    low = outline("S", 1, v); high = I([(505, 420), (530, 428), (548, 455), (570, 470), (600, 487), (650, 499), (700, 510), (750, 520), (800, 529), (850, 535), (905, 541)]); xl = XS(np.where(v > 908, np.minimum(low, 550), high))
    low = outline("E", -1, v); high = I([(505, 312), (530, 304), (550, 285), (565, 258), (590, 236)]); yf = YE(np.where(v > 590, np.where(v > 1380, np.maximum(low, 217), low), high))
    low = outline("E", 1, v); high = I([(505, 383), (530, 388), (545, 405), (556, 425), (600, 446), (650, 460), (720, 470), (780, 477), (850, 477), (912, 476)]); bot = I([(1235, 488), (1270, 497), (1310, 500), (1350, 502), (1385, 512), (1401, 520)])
    yb = YE(np.where(v > 1235, bot, np.where(v > 1040, np.minimum(low, 486), high))); S = [section(P) for P in (L1, L3, L5, L7)]; n = 560
    uu = np.linspace(-1.4, 1.4, n); U = np.stack(np.meshgrid(uu, uu, indexing="ij")); S.append((np.sum(np.abs(U) ** 2.3, 0) ** (1 / 2.3) - 1).astype(np.float32)); at = [.1, 7.03, 14.6, 21.1, 27.0]
    for t, z in enumerate(g.z):
        if v[t] < 512: continue
        a, b = (xr[t] - xl[t]) / 2, (yf[t] - yb[t]) / 2; i = int(np.clip(np.searchsorted(at, z) - 1, 0, 3)); w = float(np.clip((z - at[i]) / (at[i + 1] - at[i]), 0, 1)); w = w * w * (3 - 2 * w)
        s = S[i] * (1 - w) + S[i + 1] * w; X, Y = (g.X - (xr[t] + xl[t]) / 2) / a, (g.Y - (yf[t] + yb[t]) / 2) / b
        g.f[:, :, t] = np.where((abs(X) < 1.39) & (abs(Y) < 1.39), nd.map_coordinates(s, [(X + 1.4) / 2.8 * (n - 1), (Y + 1.4) / 2.8 * (n - 1)], order=1, mode="nearest"), .5) * min(a, b)
    g.f = nd.gaussian_filter1d(g.f, 2, axis=2)
    # her left sleeve, hanging from the arm that holds the tablet
    g.hull([(478, 600), (505, 620), (530, 665), (546, 690), (552, 730), (572, 790), (590, 815), (590, 845), (582, 875), (570, 897), (545, 903), (518, 896), (490, 850), (470, 700)], XS,
           [(400, 600), (445, 612), (465, 650), (484, 690), (496, 730), (493, 790), (481, 862), (468, 895), (432, 911), (408, 897), (392, 850), (382, 780), (380, 740), (392, 690)], YE, 2.4, .35)
    # the sleeve that fell back from the raised arm
    g.hull([(290, 424), (262, 418), (232, 434), (207, 458), (193, 500), (201, 543), (213, 560), (222, 600), (227, 655), (240, 700), (275, 720), (330, 660), (350, 580), (345, 515), (322, 480), (304, 440)], XS,
           [(455, 420), (478, 430), (505, 470), (515, 500), (511, 522), (492, 545), (492, 580), (505, 620), (505, 700), (400, 710), (360, 640), (352, 580), (375, 510), (420, 450)], YW, 2.4, .5)
    # it opens towards the front: high behind the arm, low before it
    w = (g.Y / M + 593.5) / 1.6; edge = np.clip(424 + (w - 420) * .95, 415, 512); zc = ZZ(edge)[:, :, None]; near = (g.X > .9 + 0 * w)[:, :, None]
    c = (g.z[None, None] - zc) * .75; hollow = c - 9 * ~near; g.f = np.maximum(g.f, np.where(near & (g.z > 26.5), hollow, -9)).astype(np.float32)
    drape(g); g.save("robe")

def bare():
    """raised arm and hand, the left hand, the feet"""
    g = Grid((1.2, -.6, 25.5), (7.0, 7.6, 42.2), .045); P = lambda s, w, v: (float(XS(s)), float(YW(w)), float(ZZ(v)))
    g.hull([(214, 160), (206, 168), (205, 205), (210, 244), (209, 262), (212, 300), (211, 325), (213, 360), (217, 392), (224, 440), (240, 500), (256, 560), (305, 560), (296, 480), (277, 405), (268, 350), (259, 300), (254, 262), (256, 235), (258, 215), (255, 198), (246, 188), (234, 164)], XS,
           [(541, 160), (556, 190), (562, 215), (557, 250), (548, 290), (541, 325), (527, 385), (508, 425), (488, 470), (470, 530), (400, 530), (425, 450), (455, 385), (482, 325), (505, 270), (520, 225), (532, 185)], YW, 2.15, 0, 2)
    for a, r in (([P(207, 541, 172), P(199, 555, 160), P(195, 578, 149)], [.23, .19, .15]), ([P(207, 543, 190), P(197, 568, 181), P(200, 591, 182), P(222, 598, 185)], [.22, .20, .18, .15]),
                 ([P(208, 545, 203), P(199, 570, 195), P(202, 590, 198), P(227, 596, 204)], [.22, .20, .18, .15]), ([P(210, 547, 215), P(202, 569, 208), P(205, 587, 211), P(224, 592, 216)], [.20, .18, .16, .14]),
                 ([P(247, 552, 212), P(250, 576, 197), P(240, 597, 179)], [.27, .22, .16])): g.limb(a, r, .12)
    g.save("arm")
    g = Grid((-10.6, -2.4, 17.6), (-6.0, 3.6, 24.0), .045); A, B, C = tablet(); e, dn = (C - A) / np.linalg.norm(C - A), (B - A) / np.linalg.norm(B - A); n = np.cross(e, dn); n = n if n[1] > 0 else -n; T = .61
    at = lambda t, i, o: A + (C - A) * t + dn * i + n * o
    g.ball(at(.42, 1.0, -T - .35), (.62, .62, .85), 0); g.limb([at(.42, 1.0, -T - .4), at(.44, 1.7, -T - .6), (-7.0, -1.3, 19.9)], [.5, .47, .62], .3)
    for t, i in ((.17, .75), (.28, 1.05), (.385, 1.0), (.48, .7)): g.limb([at(t * .8 + .09, .7, -T - .3), at(t, -.12, -T - .12), at(t, -.2, .02), at(t - .02, i, .14)], [.24, .23, .21, .16], .1)
    g.limb([at(.36, .95, -T - .45), at(.24, 1.05, -T - .32), at(.12, 1.0, -T - .16)], [.3, .25, .19], .15); g.save("hand")
    g = Grid((-5.2, -6.4, -.12), (7.0, 6.4, 4.2), .05); D = lambda x, y, z: (x, y, z)
    # her right foot trails, heel up, turned out: a thick curved sandal from the heel (3.05, -5.6, 2.97) to the toes (5.5, -2.2, 0)
    d = np.array([.588, .809]); e = np.array([.809, -.588]); H = np.array([3.05, -5.6]); al = (g.X - H[0]) * d[0] + (g.Y - H[1]) * d[1]; ac = (g.X - H[0]) * e[0] + (g.Y - H[1]) * e[1]
    S = [-.2, 0, .5, 1.2, 2.0, 2.8, 3.5, 4.2]; top = np.interp(al, S, [2.98, 2.97, 2.45, 1.60, .85, .42, .32, .40]); wid = np.interp(al, S, [.45, .52, .62, .60, .70, .84, .82, .55]); top, wid = [nd.gaussian_filter(q, 4) for q in (top, wid)]
    cs = 1 / np.sqrt(1 + (np.gradient(top, g.h)[0] ** 2 + np.gradient(top, g.h)[1] ** 2)); Q = (np.abs(g.z[None, None] - (top[:, :, None] - .17)) - .17) * cs[:, :, None]; R = np.maximum(np.abs(ac) - wid, np.maximum(-al, al - 4.15))[:, :, None]
    g.f = np.minimum(g.f, np.maximum(Q, R)).astype(np.float32); at = lambda a, c, z: (H[0] + d[0] * a + e[0] * c, H[1] + d[1] * a + e[1] * c, z)
    g.limb([at(.50, 0, 2.85), at(1.3, 0, 2.05), at(2.2, 0, 1.12), at(3.0, 0, .62)], [.42, .52, .52, .34], .12); g.limb([at(.62, 0, 2.95), at(1.0, -.25, 3.7), at(1.2, -.5, 4.6)], [.42, .46, .55], .25)
    for i in range(5): c = -.58 + .29 * i; g.limb([at(2.75, c * .8, .60), at(3.3, c, .55), at(3.95 - .14 * i, c, .48)], [.2, .17, .15 + (.05 if not i else 0)], .05)
    g.limb([D(-1.5, 3.1, 1.0), D(-1.45, 4.0, .55)], [.62, .5], .2)
    for i in range(5): g.limb([D(-1.0 - .2 * i, 4.0, .4), D(-1.02 - .22 * i, 4.72 - .1 * i, .22)], [.18, .16 + (.03 if not i else 0)], .05)
    f = nd.gaussian_filter(g.f, 1); g.f = f; g.save("feet")
def tablet():
    """three corners of its face: top outer, top inner, bottom outer; 4.13 x 6.8 m by the drawings"""
    return [np.array([float(XS(s)), float(YE(e)), float(ZZ(v))]) for s, e, v in ((665, 301, 697), (583, 383, 641), (561, 316, 874))]

def head():
    g = Grid((-3.3, -3.6, 27.2), (2.2, 4.3, 34.0), .036); cx = float(XS(384.5)); P = lambda s, e, v: (float(XS(s)), float(YE(e)), float(ZZ(v)))
    neck = g.hull([(352, 480), (352, 520), (346, 545), (335, 566), (440, 566), (430, 545), (421, 520), (421, 480)], XS, [(318, 480), (308, 508), (306, 530), (302, 566), (400, 566), (386, 540), (377, 515), (372, 480)], YE, 2.0)
    # the face without its features: flat across, turning at the cheekbones
    g.hull([(350, 395), (339, 425), (338, 445), (341, 465), (346, 480), (355, 494), (368, 504), (380, 508), (389, 508), (401, 504), (414, 494), (423, 480), (428, 465), (431, 445), (430, 425), (419, 395)], XS,
           [(268, 395), (263, 407), (264, 420), (265, 430), (267, 438), (270, 446), (271, 465), (271, 474), (273, 482), (274.5, 492), (274, 499), (279, 505), (292, 508), (330, 500), (350, 480), (365, 440), (350, 395)], YE, 2.35, .12)
    # brows and nose run into each other, eyes lie deep under them
    for s in (-1, 1):
        S = lambda d: 384.5 + s * d
        g.ball(P(S(20.5), 268.5, 439.5), (.36, .20, .17), .16, sub=True)
        g.limb([P(S(7), 268.5, 432), P(S(20), 269.5, 430), P(S(33), 277, 434)], [.16, .15, .10], .16)
        g.ball(P(S(20.5), 275.2, 440), (.265, .22, .20), .0); g.limb([P(S(10.5), 271.6, 441), P(S(20), 270.0, 436.2), P(S(31), 275.5, 441)], [.04, .055, .035], .04); g.limb([P(S(11), 272.0, 442), P(S(20.5), 271.2, 444.4), P(S(30), 275.0, 442)], [.03, .045, .03], .05)
        g.ball(P(S(6.2), 267.5, 468.2), (.15, .19, .15), .08); g.ball(P(S(4.2), 265.2, 472.6), (.07, .10, .06), .05, sub=True)
        g.ball(P(S(25), 281, 459), (.36, .28, .30), .4)
        g.ball(P(S(48), 328, 455), (.16, .30, .55), .06); g.ball(P(S(52), 326, 453), (.10, .19, .36), .08, sub=True)
    g.limb([P(384.5, 267.6, 433), P(384.5, 265.2, 446), P(384.5, 262.3, 461), P(384.5, 262.8, 467)], [.14, .15, .17, .20], .14)
    g.limb([P(371, 275.6, 483.2), P(379, 271.6, 479.3), P(384.5, 270.9, 480.2), P(390, 271.6, 479.3), P(398, 275.6, 483.2)], [.03, .10, .095, .10, .03], .05, .03)
    g.limb([P(373, 275.4, 484.4), P(380, 272.3, 486.2), P(389, 272.3, 486.2), P(396, 275.4, 484.4)], [.03, .115, .115, .03], .05, .03)
    g.ball(P(384.5, 277, 499), (.42, .27, .26), .2)
    face = g.f.copy()
    # hair: a cap over the skull, open over the face along the hairline of the drawings
    h = Grid(g.lo, (g.x[-1], g.y[-1], g.z[-1]), g.h); h.f = np.full_like(g.f, 9.)
    h.hull([(384, 366), (362, 368), (345, 376), (333, 390), (330, 410), (329, 432), (322, 448), (330, 462), (440, 462), (446, 446), (439, 432), (438, 410), (435, 390), (424, 376), (406, 368)], XS,
           [(320, 366), (295, 371), (272, 384), (262, 397), (258.5, 408), (260, 420), (266, 432), (290, 455), (300, 462), (382, 462), (393, 442), (396, 422), (391, 400), (380, 382), (355, 370)], YE, 2.15)
    x = np.abs(g.X - cx) / (1.6 * M); u = (596 - g.Y / M) / 1.6                                       # hairline: up at the parting, down past the temples, behind the ears
    line = np.where(u < 300, np.interp(x, [0, 8, 20, 36, 44, 50], [407, 413, 422, 430, 434, 440]), 0); line = np.maximum(line, np.interp(u, [255, 262, 285, 296, 312, 322, 336, 345], [400, 405, 420, 430, 444, 450, 446, 470]) * (u >= 285))
    v = (2242 - g.z / M) / 1.6; cut = (v[None, None] - line[:, :, None]) * 1.6 * M; az = np.arctan2(g.X - cx, g.Y + 1.4)
    Q = np.sin(58 * az[:, :, None] / 1 + 1.5 * np.sin(g.z * 5.2)[None, None]); r = np.clip(np.hypot(g.X - cx, g.Y + 1.0) / 1.4, 0, 1)[:, :, None]
    h.f = np.maximum(h.f + .045 * r * (1 - np.abs(Q)) , cut * .8).astype(np.float32); g.add(h.f, .03)
    # knot at the back, side curls, ringlets on the neck
    b = Grid(g.lo, (g.x[-1], g.y[-1], g.z[-1]), g.h); b.f = np.full_like(g.f, 9.)
    b.hull([(350, 432), (338, 448), (336, 470), (342, 490), (356, 502), (414, 502), (428, 490), (434, 470), (432, 448), (420, 432)], XS, [(368, 436), (396, 436), (408, 446), (411, 466), (405, 482), (402, 498), (386, 507), (370, 500), (352, 472), (346, 446)], YE, 2.2)
    b.f += (.05 * (1 - np.abs(np.sin(20 * np.hypot((g.z - float(ZZ(445)))[None, None] * 1.0, ((g.Y - float(YE(366))) * .9)[:, :, None]) / 1.0)))).astype(np.float32); g.add(b.f, .05)
    [g.ball(P(384 + 9 * q, 399, 455), (.17, .42, .62), .06) for q in (-1, 0, 1)]; [g.ball(P(384 + 9 * q, 393, 487), (.17, .40, .55), .06) for q in (-1, 0, 1)]
    for s in (-1, 1):
        S = lambda d: 384.5 + s * d
        for A, B, r in ((P(S(45), 342, 447), P(S(44), 341, 494), .23), (P(S(52), 355, 465), P(S(47), 359, 515) if s > 0 else P(S(54), 359, 500), .21), (P(S(46), 352, 470), P(S(56), 366, 494), .20)):
            A, B = np.array(A), np.array(B); n = 15
            for t in np.linspace(0, 1, n): g.ball(A + (B - A) * t, (r * 1.0, r * 1.0, .105), .035)
        g.limb([P(S(42), 345, 402), P(S(47), 356, 416)], [.22, .26], .08)
    g.save("head")

def flame():
    g = Grid((3.0, 4.6, 41.6), (6.8, 8.6, 45.6), .04)
    w = lambda P: [(u, v - 7 if v > 50 else v) for u, v in P]
    g.hull([(204, 80), (200, 70), (199, 62), (206, 50), (222, 36), (230, 30), (240, 30), (247, 36), (251, 45), (252, 60), (246, 72), (240, 80)], XS, w([(155, 87), (142, 78), (133, 66), (134, 56), (147, 48), (160, 38), (180, 38), (195, 48), (207, 58), (205, 72), (190, 87)]), YE, 2.1)
    P = lambda s, e, v: (float(XS(s)), float(YE(e)), float(ZZ(v)))
    g.limb([P(240, 190, 56), P(246, 204, 44), P(252, 214, 32), P(257, 220, 15)], [.62, .48, .34, .10], .3); g.limb([P(228, 157, 46), P(229, 163, 26)], [.42, .10], .2); g.limb([P(238, 180, 46), P(240, 180, 25)], [.42, .10], .2); g.limb([P(212, 150, 60), P(206, 148, 47)], [.3, .05], .2)
    x, y = g.X - 4.75, g.Y - 6.6; a = np.arctan2(y, x)[:, :, None] + (g.z[None, None] - 41.6) * .9
    g.f += (.13 * (1 - np.abs(np.cos(3.5 * a))) ** 2 + .05 * (1 - np.abs(np.cos(8 * a + 1)))).astype(np.float32) * np.clip((g.z - 41.7) / .8, 0, 1) * np.clip((44.4 - g.z) / 1.2, .15, 1).astype(np.float32)[None, None]; g.save("flame")

if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True); todo = sys.argv[2:] or ["robe", "bare", "head", "flame"]
    for k in todo: globals()[k]()
