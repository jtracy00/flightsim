"""Airfield and street fixtures, parked aircraft and ramp vehicles (WORKPLAN Phase 19 E).
  blender -b --factory-startup -P tools/blender/airfield/build.py [-- review_dir]
-> public/assets/airfield/props.bin (20 bytes a vertex, then 16-bit indices) and props.json (each kind's three versions)
Vertex: position (3 floats), normal (3 signed bytes) + how far it sways (windsock), colour sRGB + gloss.
Axes: +y ahead, +x right, z up from the ground. The Hornet is thinned from the sim's own public/aircraft/f18.jet (read only).
Sizes: FAA AC 150/5345-27 (wind cones: 8 or 12 ft sock), AC 150/5345-46 (elevated lights at most 14 in), AC 150/5345-44 (distance signs:
size 4, 48 in face with 40 in figure), AC 150/5345-28 (PAPI), cobra-head street lights, a 5000/6000 gal class ramp refueller, a light high-wing
four-seater of the common size (span 11 m, length 8.3 m). No real make's shape, name or badge apart from the Hornet the sim flies."""
import bpy, bmesh, json, math, os, struct, sys
import numpy as np
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../..")); OUT = os.path.join(ROOT, "public/assets/airfield")
GALV, DARK, GLASS, WHITE = (150, 153, 154, 60), (34, 34, 36, 40), (12, 14, 16, 255), (226, 227, 224, 90)
YELLOW, ORANGE, TYRE = (226, 168, 28, 60), (232, 92, 24, 10), (24, 24, 25, 10)

def obj(V, F, col, fix=True):
    me = bpy.data.meshes.new("m"); me.from_pydata([tuple(map(float, v)) for v in V], [], [tuple(map(int, f)) for f in F]); me.validate()
    o = bpy.data.objects.new("m", me); bpy.context.scene.collection.objects.link(o)
    if fix:
        b = bmesh.new(); b.from_mesh(me); bmesh.ops.remove_doubles(b, verts=b.verts, dist=1e-5); bmesh.ops.recalc_face_normals(b, faces=b.faces); b.to_mesh(me); b.free()
    o["c"] = list(col); return o
def tube(p, q, r0, r1, n, col, cap=True):
    p, q = np.array(p, float), np.array(q, float); d = (q - p) / np.linalg.norm(q - p); a = np.cross(d, [0, 0, 1] if abs(d[2]) < .9 else [1, 0, 0]); a /= np.linalg.norm(a); b = np.cross(d, a)
    t = np.arange(n) / n * 2 * np.pi; ring = np.outer(np.cos(t), a) + np.outer(np.sin(t), b)
    return obj(np.vstack([p + ring * r0, q + ring * r1]), [(i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)] + ([tuple(range(n)), tuple(range(n, 2 * n))] if cap else []), col)
def lathe(prof, n, col, axis="z", at=(0, 0, 0)):
    """profile (radius, along) turned about the axis"""
    t = np.arange(n) / n * 2 * np.pi; V = []; F = []
    for r, z in prof: V += [(r * math.cos(a), r * math.sin(a), z) for a in t]
    for i in range(len(prof) - 1): F += [(i * n + k, i * n + (k + 1) % n, (i + 1) * n + (k + 1) % n, (i + 1) * n + k) for k in range(n)]
    V = np.array(V); V = V if axis == "z" else V[:, [0, 2, 1]] if axis == "y" else V[:, [2, 0, 1]]
    return obj(V + np.array(at), F, col)
def box(x0, x1, y0, y1, z0, z1, col, r=0.0, seg=1):
    o = obj([(x, y, z) for x in (x0, x1) for y in (y0, y1) for z in (z0, z1)], [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)], col)
    if r:
        b = bmesh.new(); b.from_mesh(o.data); bmesh.ops.bevel(b, geom=list(b.edges), offset=r, segments=seg, affect="EDGES", profile=.5, clamp_overlap=True); b.to_mesh(o.data); b.free()
    return o
def wheel(x, y, r, w, n):
    s = 1 if x > 0 else -1; a = [(0, x - s * w), (r * .9, x - s * w), (r, x - s * w * .8), (r, x - s * w * .2), (r * .92, x), (r * .6, x - s * .01)]
    return [lathe(a, n, TYRE, "x", (0, y, r)), lathe([(r * .6, x - s * .01), (r * .45, x - s * .06), (0, x - s * .05)], n, (170, 172, 172, 90), "x", (0, y, r))]
def loft(S, col):
    n = len(S[0]); V = [p for s in S for p in s]; F = [(i * n + k, i * n + (k + 1) % n, (i + 1) * n + (k + 1) % n, (i + 1) * n + k) for i in range(len(S) - 1) for k in range(n)] + [tuple(range(n)), tuple(range((len(S) - 1) * n, len(S) * n))]
    return obj(V, F, col)

def streetlight(lod):          # unit pole: made 9 m tall, the sim stretches the shaft (z) only a little
    n = (10, 6, 3)[lod]; P = [tube((0, 0, 0), (0, 0, 8.7), .095, .055, n, GALV)]
    arm = [(0, 0, 8.45), (0, .5, 8.86), (0, 1.1, 9.0), (0, 1.55, 9.02)] if lod == 0 else [(0, 0, 8.55), (0, 1.55, 9.02)]
    P += [tube(a, b, .032, .03, max(4, n // 2) if lod < 2 else 3, GALV) for a, b in zip(arm, arm[1:])]
    P.append(box(-.15, .15, 1.42, 2.12, 8.94, 9.08, (158, 160, 160, 60), .045 if lod == 0 else 0, 2))
    if lod == 0: P += [box(-.11, .11, 1.62, 2.05, 8.925, 8.945, (205, 205, 190, 200)), lathe([(.17, 0), (.17, .05), (.12, .09)], 12, GALV), box(-.03, .03, -.12, .02, 1.0, 1.3, GALV)]
    return P
def lotlight(lod):             # 10 m, two flat heads
    n = (4, 4, 4)[lod]; P = [tube((0, 0, .7 if lod < 2 else 0), (0, 0, 10), .085, .07, n, (92, 86, 78, 50))]
    if lod < 2: P.append(lathe([(.30, 0), (.30, .72), (.0, .74)], (14, 8)[lod], (176, 172, 164, 5)))
    for s in (1, -1): P += [box(*sorted((s * .1, s * .75)), -.17, .17, 9.86, 10.02, (92, 86, 78, 50), .02 if lod == 0 else 0)] + ([box(*sorted((s * .28, s * .7)), -.13, .13, 9.85, 9.865, (210, 210, 196, 200))] if lod == 0 else [])
    return P
def mast(lod):                 # 26 m apron floodlight mast: ring of floodlights
    n = (12, 8, 4)[lod]; P = [tube((0, 0, 0), (0, 0, 26), .30, .14, n, GALV)]
    if lod < 2: P += [lathe([(.75, 0), (.75, .35), (0, .36)], n, (176, 172, 164, 5)), lathe([(.85, 25.2), (.9, 25.2), (.9, 25.32), (.85, 25.32), (.85, 25.2)], 12, GALV)]
    k = (8, 8, 1)[lod]
    for i in range(k):
        a = i / k * 2 * math.pi; c, s = math.cos(a), math.sin(a)
        if lod == 2: P.append(box(-1.0, 1.0, -1.0, 1.0, 25.0, 25.45, (150, 152, 150, 60))); break
        d = np.array([c, s, -.75]); d /= np.linalg.norm(d); p = np.array([c * .98, s * .98, 25.2]); P.append(tube(p, p + d * .28, .17, .24, 8 if lod == 0 else 5, (122, 125, 126, 60)))
        P.append(tube(p + d * .281, p + d * .29, .22, .22, 8 if lod == 0 else 5, (215, 215, 205, 220)))
        if lod == 0: P.append(tube((c * .14, s * .14, 25.26), (c * .86, s * .86, 25.26), .025, .025, 4, GALV))
    if lod == 0: P += [box(-.02, .02, .3 - z * .005, .36 - z * .005, z, z + .03, GALV) for z in np.arange(1, 25, .9)]
    return P
def fixture(lod, lens, stem=YELLOW):       # elevated edge light
    if lod == 2: return [tube((0, 0, 0), (0, 0, .22), .03, .03, 3, stem), tube((0, 0, .22), (0, 0, .36), .06, .04, 3, lens)]
    n = (12, 6)[lod]
    return [lathe([(.14, 0), (.14, .015), (.05, .03), (.024, .05), (.024, .19), (.06, .2), (.07, .23)], n, stem), lathe([(.066, .23), (.066, .30), (.05, .345), (.02, .36), (0, .362)], n, lens)]
def papi(lod):
    P = [box(-.45, .45, -.30, .32, .28, .55, (222, 112, 30, 60), .03 if lod == 0 else 0)]
    if lod < 2: P += [box(-.38, .38, .315, .33, .33, .50, (16, 16, 18, 255))] + [tube((x, y, 0), (x, y, .3), .02, .02, 5, GALV) for x in (-.36, .36) for y in (-.22, .22)]
    return P
def sock(lod):                 # 12 ft wind cone on a 5 m frangible pole; the cone sways (third number: share along it)
    P = [tube((0, 0, 0), (0, 0, 5.1), .07, .045, (10, 6, 4)[lod], (230, 230, 226, 60))]
    n = (14, 8, 5)[lod]; k = (9, 5, 3)[lod]; L = 3.66; V = []; F = []
    for i in range(k):
        t = i / (k - 1); r = .46 - .26 * t
        V += [(r * math.cos(a), .15 + L * t, 4.95 + r * math.sin(a)) for a in np.arange(n) / n * 2 * math.pi]
    F = [(i * n + q, i * n + (q + 1) % n, (i + 1) * n + (q + 1) % n, (i + 1) * n + q) for i in range(k - 1) for q in range(n)]
    o = obj(V, F, ORANGE); o["sway"] = 1; P.append(o)
    if lod == 0: P.append(lathe([(.45, .1), (.475, .12), (.475, .18), (.45, .2)], n, GALV, "y", (0, 0, 4.95)))
    return P
def sign(lod, digit):          # runway distance remaining: black box, white figure, on two legs (the other way's figure is a sign of its own, back to back)
    w = .62 if digit < 10 else .98; P = [box(-w, w, -.10, .12, .18, 1.42, (22, 22, 23, 30), .02 if lod == 0 else 0)]
    if lod < 2:
        P += [box(x - .03, x + .03, -.03, .03, 0, .2, YELLOW) for x in (-.42, .42)]
        for s in (1,):
            c = bpy.data.curves.new("t", "FONT"); c.body = str(digit); c.size = 1.36; c.align_x = "CENTER"; c.offset = .012; c.resolution_u = (3, 1)[lod]; t = bpy.data.objects.new("t", c); bpy.context.scene.collection.objects.link(t); bpy.context.view_layer.update()
            me = bpy.data.meshes.new_from_object(t); V = np.array([v.co for v in me.vertices]); V[:, 0] -= (V[:, 0].min() + V[:, 0].max()) / 2; V[:, 1] -= (V[:, 1].min() + V[:, 1].max()) / 2
            P.append(obj(np.stack([-V[:, 0] * s, np.full(len(V), .126 * s), V[:, 1] + .80], 1), [tuple(p.vertices) for p in me.polygons], (238, 238, 232, 60), False)); bpy.data.objects.remove(t)
    return P
def refueller(lod):
    n = (20, 10, 6)[lod]; seg = (3, 1, 0)[lod]; r = .12 if lod < 2 else 0; c = (206, 208, 204, 120); P = []
    P += [box(-1.12, 1.12, 2.55, 4.35, .75, 2.55, c, r, seg), box(-1.05, 1.05, 4.0, 5.05, .62, 1.62, c, r, seg), box(-.45, .45, -4.6, 3.0, .62, .95, DARK)]
    if lod < 2: P += [box(-.98, .98, 4.22, 4.365, 1.66, 2.36, GLASS), box(-1.13, 1.13, 3.0, 4.0, 1.68, 2.32, GLASS), box(-.8, .8, 5.0, 5.07, .85, 1.35, DARK), box(-1.2, 1.2, 4.95, 5.15, .5, .72, (60, 60, 62, 60))]
    t = np.arange(n) / n * 2 * np.pi; sec = lambda y, k: [(1.18 * k * math.copysign(abs(math.cos(a)) ** .8, math.cos(a)), y, 1.95 + .82 * k * math.copysign(abs(math.sin(a)) ** .8, math.sin(a))) for a in t]
    P.append(loft([sec(-3.7, .55), sec(-3.62, .93), sec(-3.4, 1), sec(2.05, 1), sec(2.25, .93), sec(2.33, .55)] if lod < 2 else [sec(-3.7, 1), sec(2.3, 1)], c))
    P += [box(-1.2, 1.2, -5.0, -3.75, .7, 2.3, c, r, seg), box(-1.22, 1.22, -3.3, 1.6, .72, 1.12, (60, 62, 62, 60))]
    if lod == 0: P += [box(-.35, .35, -3.0, 1.6, 2.74, 2.80, DARK), box(-1.21, -1.19, -4.8, -4.0, 1.0, 2.0, DARK), box(1.19, 1.21, -4.8, -4.0, 1.0, 2.0, DARK), tube((-.6, 3.4, 2.5), (-.6, 3.4, 2.72), .09, .07, 8, (236, 130, 20, 180))]
    for y in (3.9, -2.5, -3.8): P += [w for x in (1.2, -1.2) for w in wheel(x, y, .52, .30 if y > 0 else .55, n)]
    return P
def tractor(lod):
    seg = (2, 1, 0)[lod]; r = .06 if lod < 2 else 0; n = (18, 10, 6)[lod]; c = (222, 222, 214, 90)
    P = [box(-.92, .92, -1.65, 1.75, .32, .98, c, r, seg), box(-.80, .80, .55, 1.72, .9, 1.12, c, r, seg), box(-.6, .6, -.75, -.25, .95, 1.42, DARK, r, seg)]
    P += [box(-.15, .15, -1.95, -1.6, .35, .55, DARK), box(-.12, .12, 1.7, 1.95, .35, .55, DARK)]
    if lod == 0: P += [tube((-.35, .42, 1.0), (-.35, .2, 1.28), .02, .02, 5, DARK), lathe([(.17, 0), (.19, .015), (.17, .03)], 14, DARK, "z", (-.35, .18, 1.28))] + [box(s * .6 - .1, s * .6 + .1, 1.74, 1.77, .72, .86, (230, 230, 220, 220)) for s in (1, -1)]
    for y in (1.1, -1.0): P += [w for x in (.94, -.94) for w in wheel(x, y, .36, .24, n)]
    return P
def light_aircraft(lod):       # a common high-wing four-seater's proportions
    n = (20, 12, 8)[lod]; body = (232, 232, 228, 170); P = []
    st = [(3.05, .20, 1.22, .22), (2.95, .40, 1.22, .34), (2.4, .50, 1.22, .44), (1.75, .54, 1.24, .50), (1.55, .55, 1.28, .56), (.85, .56, 1.42, .72), (.1, .56, 1.44, .74), (-.9, .53, 1.42, .70), (-1.7, .42, 1.36, .54), (-3.2, .22, 1.36, .30), (-4.7, .09, 1.40, .17), (-4.95, .03, 1.42, .10)]
    if lod == 2: st = [st[i] for i in (0, 2, 4, 5, 8, 11)]
    t = (np.arange(n) + .5) / n * 2 * np.pi
    P.append(loft([[(w * math.copysign(abs(math.cos(a)) ** .72, math.cos(a)), y, z + h * math.copysign(abs(math.sin(a)) ** .72, math.sin(a))) for a in t] for y, w, z, h in st], body))
    def plane(root, tip, tk, col, mirror=True):           # (y ahead edge, chord, x, z) at root and tip
        q = [(0, 0), (.08, .5), (.3, .62), (.65, .4), (1, 0), (.65, -.18), (.3, -.32), (.08, -.3)] if lod < 2 else [(0, 0), (.3, .6), (1, 0), (.3, -.3)]
        for s in ((1, -1) if mirror else (1,)):
            P.append(loft([[(s * x, y - c * u, z + tk * c * v) for u, v in q] for y, c, x, z in (root, tip)], col))
    plane((.95, 1.63, 0, 2.18), (.95, 1.63, 2.6, 2.24), .13, body); plane((.95, 1.63, 2.6, 2.24), (.78, 1.12, 5.5, 2.33), .13, body)
    plane((-3.95, .95, 0, 1.45), (-4.05, .72, 1.72, 1.45), .09, body)
    fin = [(-3.5, 1.5), (-4.55, 2.72), (-5.0, 2.72), (-5.05, 1.45)]; P.append(obj([(x, y, z) for x in (.035, -.035) for y, z in fin], [(0, 1, 2, 3), (7, 6, 5, 4), (0, 4, 5, 1), (1, 5, 6, 2), (2, 6, 7, 3)], (150, 30, 34, 170)))        # (its colour is each aircraft's own: props.wgsl)
    for s in (1, -1):
        P += [tube((s * .52, .55, .85), (s * 2.55, .45, 2.2), .035, .035, (8, 5, 3)[lod], body), tube((s * .45, .1, .8), (s * 1.24, 0, .22), .06, .035, (8, 5, 3)[lod], body)] + wheel(s * 1.34, 0, .21, .14, (16, 8, 5)[lod])
    P += [tube((0, 2.1, .85), (0, 2.25, .2), .04, .035, (8, 5, 3)[lod], GALV)] + wheel(.07, 2.27, .19, .14, (16, 8, 5)[lod])
    P += [lathe([(0, 3.34), (.07, 3.28), (.14, 3.12), (.15, 3.04)], (14, 8, 5)[lod], (200, 200, 198, 200), "y", (0, 0, 1.22)), box(-.05, .05, 3.13, 3.17, .28, 2.16, DARK, .015 if lod == 0 else 0)]
    return P

JETS = {}
def hornet(lod):
    path = os.path.join(ROOT, "public/aircraft/f18.jet"); b = open(path, "rb").read(); hl = struct.unpack_from("<II", b, 0)[1]; h = json.loads(b[8:8 + hl]); o = 8 + hl
    V = np.frombuffer(b, "<f4", h["nv"] * 14, o).reshape(-1, 14); I = np.frombuffer(b, "<u4", h["ni"], o + h["nv"] * 56).reshape(-1, 3)
    part, mat = V[:, 8].round().astype(int), V[:, 9].round().astype(int); M = h["mat"]; name = np.array([p["name"] for p in h["parts"]]); pn = name[part[I[:, 0]]]; mt = mat[I[:, 0]]
    gear = np.array([p.startswith(("nose", "main", "launch")) and "Door" not in p for p in pn]); door = np.array(["Door" in p for p in pn])
    drop = np.isin(mt, [M[k] for k in ("flame", "light", "mirror", "helmet", "pit")]) | np.isin(pn, ["probe"])
    if lod: drop |= np.isin(mt, [M["bay"], M["doorEdge"], M["metal"], M["seeker"]]) & ~gear
    if lod == 2: drop |= door | np.isin(pn, [p for p in name if "Torque" in p or "Jack" in p or "Brace" in p or p == "launchBar"])
    co = np.stack([V[:, 1], V[:, 0], 1.945 - V[:, 2]], 1); out = []
    C = {"glass": (20, 24, 28, 255), "dark": DARK, "nozzle": (92, 84, 78, 90), "nozzleIn": (40, 36, 34, 30), "tyre": TYRE, "strut": (224, 225, 222, 90), "hub": (200, 200, 198, 90), "rim": (214, 215, 212, 90), "metal": (170, 172, 172, 90),
         "radome": (126, 132, 138, 60), "walkway": (96, 102, 108, 20), "frame": (112, 118, 124, 60), "intake": (214, 216, 214, 50), "bay": (214, 216, 212, 40), "doorEdge": (150, 34, 36, 40), "formation": (184, 190, 130, 60), "missile": (206, 208, 206, 60), "seeker": (60, 64, 70, 160)}
    inv = {v: k for k, v in M.items()}
    # loose fittings smaller than a hand or, far off, than an arm are left out: thinning cannot join them to the skin
    small = (0.0, .30, .95)[lod]
    for sel, tris in ((~gear & ~door, (13000, 3000, 620)[lod]), (gear, (3000, 700, 150)[lod]), (door, (1100, 260, 0)[lod])):
        T = I[sel & ~drop]; mm = mt[sel & ~drop]
        if not len(T) or not tris: continue
        u, ix = np.unique(np.round(co[T.ravel()], 3), axis=0, return_inverse=True); T = ix.reshape(-1, 3); ok = (T[:, 0] != T[:, 1]) & (T[:, 1] != T[:, 2]) & (T[:, 0] != T[:, 2]); T, mm = T[ok], mm[ok]
        if small:
            root = np.arange(len(u))                                     # islands: the lowest vertex number spreads along the edges
            while True:
                low = root[T].min(1); new = root.copy()
                for q in range(3): np.minimum.at(new, T[:, q], low)
                new = new[new]
                if (new == root).all(): break
                root = new
            lo, hi = np.full((len(u), 3), 1e9), np.full((len(u), 3), -1e9); np.minimum.at(lo, root, u); np.maximum.at(hi, root, u)
            big = np.linalg.norm(hi - lo, axis=1)[root[T[:, 0]]] > small; T, mm = T[big], mm[big]
        me = bpy.data.meshes.new("jet"); me.from_pydata(u.tolist(), [], T.tolist())
        ks = sorted(set(mm.tolist()))
        for k in ks: me.materials.append(bpy.data.materials.new(inv[k]))
        me.polygons.foreach_set("material_index", [ks.index(k) for k in mm]); ob = bpy.data.objects.new("jet", me); bpy.context.scene.collection.objects.link(ob)
        bpy.context.view_layer.objects.active = ob; ob.select_set(True)
        d = ob.modifiers.new("d", "DECIMATE"); d.ratio = min(1, tris / len(T)); bpy.ops.object.modifier_apply(modifier="d")
        ob["jet"] = json.dumps([C.get(inv[k]) for k in ks]); out.append(ob)
    prof = [(0, 2.45), (.10, 2.36), (.22, 2.05), (.32, 1.45), (.345, .8), (.345, -.9), (.30, -1.6), (.18, -2.1), (0, -2.35)]
    out.append(lathe(prof if lod < 2 else prof[::2], (18, 10, 6)[lod], (150, 157, 163, 70), "y", (0, .1, .70)))
    return out

def collect(objs):
    P, N, C, W = [], [], [], []
    for o in objs:
        me = o.data; me.shade_smooth(); me.set_sharp_from_angle(angle=math.radians(38)); me.calc_loop_triangles()
        cn = np.array([c.vector for c in me.corner_normals]); co = np.array([v.co for v in me.vertices]); jet = json.loads(o["jet"]) if "jet" in o else None
        for t in me.loop_triangles:
            p = co[list(t.vertices)]; n = cn[list(t.loops)]; c = np.tile(np.array(o["c"] if jet is None else (jet[t.material_index] or (0, 0, 0, 0)), float), (3, 1))
            if jet is not None and jet[t.material_index] is None:         # two greys: darker above, lighter below
                k = np.clip(n[:, 2] * 1.4 + .3, 0, 1)[:, None]; c = np.array([172, 178, 182, 70.]) * (1 - k) + np.array([146, 154, 161, 70.]) * k
                if p[:, 1].mean() > 8.55: c[:, :3] = (134, 140, 146)
            P.append(p); N.append(n); C.append(c); W.append(np.clip((p[:, 1] - .15) / 3.66, 0, 1) if "sway" in o else np.zeros(3))
    return map(np.concatenate, (P, N, C, W))
def pack(P, N, C, W):
    v = np.zeros(len(P), dtype=[("p", "<f4", 3), ("n", "i1", 4), ("c", "u1", 4)]); v["p"] = np.round(P, 4); v["n"][:, :3] = np.round(np.clip(N, -1, 1) * 127); v["n"][:, 3] = np.round(W * 127); v["c"] = np.round(C)
    q, inv = np.unique(v.view("V20").ravel(), return_inverse=True); assert len(q) < 65536; return q.tobytes(), inv.astype("<u2"), len(q)

KINDS = dict(hornet=hornet, light=light_aircraft, refueller=refueller, tractor=tractor, street=streetlight, lot=lotlight, mast=mast, taxi=lambda l: fixture(l, (40, 80, 210, 220)),
             edge=lambda l: fixture(l, (225, 225, 215, 220)), papi=papi, sock=sock, **{f"sign{d}": (lambda l, d=d: sign(l, d)) for d in range(1, 14)})
if __name__ == "__main__":
    vb, ib, meta, vo, io = b"", [], {}, 0, 0; review = sys.argv[sys.argv.index("--") + 1] if "--" in sys.argv else None
    for k, fn in KINDS.items():
        e = meta[k] = dict(lods=[])
        for lod in range(3):
            for o in list(bpy.data.objects): bpy.data.objects.remove(o)
            P, N, C, W = collect(fn(lod)); q, i, n = pack(P, N, C, W); vb += q; ib.append(i); e["lods"].append([io, len(i), vo]); io += len(i); vo += n
            if lod == 0: e["min"], e["max"] = P.min(0).round(2).tolist(), P.max(0).round(2).tolist()
        print("KIND", k, [l[1] // 3 for l in e["lods"]], e["min"], e["max"], flush=True)
    I = np.concatenate(ib); os.makedirs(OUT, exist_ok=True); open(os.path.join(OUT, "props.bin"), "wb").write(vb + I.tobytes() + b"\0" * (len(I) % 2 * 2))
    json.dump(dict(vertices=vo, indices=io, stride=20, kinds=meta), open(os.path.join(OUT, "props.json"), "w"), indent=1); print("props.bin", (len(vb) + 2 * len(I)) // 1024, "KB")
