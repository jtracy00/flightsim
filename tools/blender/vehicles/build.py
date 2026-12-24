"""Model the vehicles from spec.py and write them for the sim (WORKPLAN Phase 19 B).
  blender -b --factory-startup -P tools/blender/vehicles/build.py [-- review_dir]
-> public/assets/vehicles/vehicles.bin (24 bytes a vertex, then 16-bit indices) and vehicles.json (each kind's three versions)
A car is lofted: cross sections along it between the curves of spec.py, wheel wells and the load bed cut out, edges sharper than
35 degrees kept. Far versions are the same loft with fewer sections, so the outline stays. Vertex: position (3 floats), normal
(3 signed bytes) + 1 for a wheel (its size does not stretch), map place (2 shares), the axle's y."""
import bpy, bmesh, json, math, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.dont_write_bytecode = True
from spec import CARS, HEAVY, KINDS, SIZE, VIEWS, pchip, uv
try: from boats import BOATS, boat
except ImportError: BOATS, boat = {}, None
ROOT = os.path.abspath(os.path.join(HERE, "../../..")); OUT = os.path.join(ROOT, "public/assets/vehicles"); os.makedirs(OUT, exist_ok=True)

def obj(name, V, F, mat=0):
    me = bpy.data.meshes.new(name); me.from_pydata([tuple(map(float, v)) for v in V], [], [tuple(map(int, f)) for f in F]); me.validate()
    o = bpy.data.objects.new(name, me); bpy.context.scene.collection.objects.link(o)
    for n in ("skin", "dark", "metal"):
        me.materials.append(bpy.data.materials.get(n) or bpy.data.materials.new(n))
    for p in me.polygons: p.material_index = mat
    return o
def fix(o):
    b = bmesh.new(); b.from_mesh(o.data); bmesh.ops.remove_doubles(b, verts=b.verts, dist=1e-4); bmesh.ops.recalc_face_normals(b, faces=b.faces); b.to_mesh(o.data); b.free()
def cut(o, tool):
    m = o.modifiers.new("cut", "BOOLEAN"); m.operation = "DIFFERENCE"; m.object = tool; m.solver = "EXACT"
    bpy.context.view_layer.objects.active = o; o.select_set(True); bpy.ops.object.modifier_apply(modifier="cut"); bpy.data.objects.remove(tool)
def cylinder(x0, x1, y, z, r, n=28, mat=1):
    a = np.arange(n) / n * 2 * np.pi; ring = np.stack([np.cos(a) * r + y, np.sin(a) * r + z], 1)
    V = [(x0, *p) for p in ring] + [(x1, *p) for p in ring]
    F = [(i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)] + [tuple(range(n))[::-1], tuple(range(n, 2 * n))]
    o = obj("tool", V, F, mat); fix(o); return o
def rbox(x0, x1, y0, y1, z0, z1, r=.05, seg=2, mat=0):
    o = obj("box", [(x, y, z) for x in (x0, x1) for y in (y0, y1) for z in (z0, z1)], [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)], mat); fix(o)
    if seg:
        b = bmesh.new(); b.from_mesh(o.data); bmesh.ops.bevel(b, geom=list(b.edges), offset=r, segments=seg, affect="EDGES", profile=.5, clamp_overlap=True); b.to_mesh(o.data); b.free()
        for p in o.data.polygons: p.material_index = mat
    return o

# where the points of half a section lie: [share of the half width, height as (under, belt, top) mix]
def section(zb, zs, zt, hw, wt, fine):
    h = max(zt - zs, 0.0); m = zb + (zs - zb) * .52
    P = [(0, zb), (hw * .80, zb), (hw * .90, zb + .03), (hw * .955, zb + .10), (hw * .985, zb + (m - zb) * .62), (hw, m), (hw * .992, m + (zs - m) * .55), (hw * .965, zs - .035), (hw * .925, zs)]
    e = max(h - .11, h * .62); wt = min(wt, hw * .925)
    P += [(hw * .925 + (wt - hw * .925) * .5 + .012 * min(h * 4, 1), zs + e * .5), (wt + .005, zs + e), (wt - .035, zs + max(h - .045, h * .82)), (wt - .12, zs + max(h - .016, h * .93)), (wt * .5, zs + h * .985 - .001), (0, zt)]
    return P if fine else [P[i] for i in (0, 2, 4, 5, 8, 10, 12, 14)]

def car_body(c, lod):
    L = c["L"]; f = L / 2
    if lod == 0: y = np.concatenate([f - np.array([0, .015, .04, .08, .14, .22, .32]), np.linspace(f - .45, -f + .45, 40), -f + np.array([.32, .22, .14, .08, .04, .015, 0])])
    elif lod == 1: y = np.concatenate([[f, f - .06, f - .22], np.linspace(f - .6, -f + .6, 13), [-f + .22, -f + .06, -f]])
    else:
        s, b = c["screen"], c["back"]; y = np.array([f, f - .2, s[0], s[1], b[0], b[1], -f + .15, -f])
        if "bed" in c: y = np.array([f, f - .2, s[0], s[1], b[0], b[1], -f + .15, -f])
    for q in (c["screen"][0], c["back"][1]) if lod < 2 else (): y[np.argmin(abs(y - q))] = q
    g = {k: pchip(c[k], y) for k in ("top", "belt", "plan", "roof", "under")}
    S = [section(g["under"][i], g["belt"][i], max(g["top"][i], g["belt"][i] + .004), g["plan"][i], g["roof"][i], lod < 2) for i in range(len(y))]
    n = len(S[0]); V = []; F = []; m = 2 * n - 2
    for i, s in enumerate(S): V += [(x, y[i], z) for x, z in s] + [(-x, y[i], z) for x, z in s[-2:0:-1]]
    for i in range(len(y) - 1):
        for k in range(m): F.append((i * m + k, i * m + (k + 1) % m, (i + 1) * m + (k + 1) % m, (i + 1) * m + k))
    F += [tuple(range(m)), tuple(range((len(y) - 1) * m, len(y) * m))[::-1]]
    o = obj("body", V, F); fix(o)
    if lod == 0:
        r, w = c["tyre"]
        for a in c["axles"]:
            for s in (1, -1): hw = float(pchip(c["plan"], a)); cut(o, cylinder(s * (hw - w - .09), s * (hw + .2), a, r + .015, r + .062))
    if "bed" in c and lod < 2:
        a, e = c["bed"]; cut(o, rbox(-c["W"] / 2 + .13, c["W"] / 2 - .13, e, a, .86, 1.7, .03, 0, 1))
    return o

def wheel_parts(axles, tyre, hw, dual, lod):
    """(vertices, normals, uv view points, axle) triangles made directly: tread, shoulder, rounded wall, face"""
    out = []; r, w = tyre; n = (22, 10, 6)[lod]
    for ai, ay in enumerate(axles):
        for s in (1, -1):
            x1 = s * (hw(ay) - .012); ws = w * (2.05 if ai in dual else 1.0)
            prof = [(r * .62, x1 - s * (.02 if lod == 0 else 0), "f"), (r * .93, x1, "f"), (r, x1 - s * .035, "t"), (r, x1 - s * ws, "t")] if lod < 2 else [(r, x1, "f"), (r, x1 - s * ws, "t")]
            rings = [(0.0, x1 - s * (.05 if lod == 0 else 0), "f")] + prof
            for (r0, xa, _), (r1, xb, t) in zip(rings, rings[1:]):
                for k in range(n):
                    a0, a1 = k / n * 2 * math.pi, (k + 1) / n * 2 * math.pi
                    q = [(xa, r0, a0), (xb, r1, a0), (xb, r1, a1), (xa, r0, a1)]; T = [(0, 1, 2), (0, 2, 3)] if r0 > 0 else [(0, 1, 2)]
                    nx, nr = (s, 0.0) if t == "f" else ((s * .6, .8) if r0 < r1 else (0.0, 1.0))
                    for t3 in T:
                        tri = [q[i] for i in t3]; tri = tri if s < 0 else tri[::-1]
                        P = [(x, ay + math.cos(a) * rr, r + math.sin(a) * rr) for x, rr, a in tri]
                        N = [(nx, nr * math.cos(a), nr * math.sin(a)) for x, rr, a in tri]
                        x0, y0, x2, y2 = VIEWS["wheel"]; cx, cy, R = (x0 + x2) / 2, (y0 + y2) / 2, (x2 - x0) / 2 - 2
                        U = [((cx + math.cos(a) * rr / r * R) / 512, (cy - math.sin(a) * rr / r * R) / 512) if t == "f" else (420 / 512, 496 / 512) for x, rr, a in tri]
                        out.append((P, N, U, ay))
    return out

def heavy_parts(kind, c, lod):
    W, L, H = c["W"] / 2, c["L"], c["H"]; f = L / 2; seg = (3, 1, 0)[lod]; P = []
    B = lambda *a, r=.08, m=0: P.append(rbox(*a, r, seg, m))
    if kind == "bus": B(-W, W, -f, f, .30, H, r=.16)
    elif kind == "boxtruck":
        B(-1.0, 1.0, f - 2.05, f - .45, .55, 2.30, r=.16); B(-.98, .98, f - 1.0, f, .50, 1.42, r=.14)       # cab, bonnet
        B(-W, W, -f, f - 2.20, .95, H, r=.04); B(-.45, .45, -f + .1, f - 2.0, .55, .95, r=.03, m=1)
    else:
        B(-1.18, 1.18, f - 3.0, f - 1.35, .80, 3.05, r=.18); B(-1.05, 1.05, f - 1.7, f, .62, 1.92, r=.20)
        B(-.45, .45, f - 7.6, f - 2.8, .70, 1.0, r=.03, m=1); B(-W, W, -f, f - 4.05, 1.10, H, r=.04)
        B(-.5, .5, -f + .3, -f + 3.4, .75, 1.1, r=.03, m=1); B(-1.0, -.85, f - 6.6, f - 6.4, .1, 1.1, r=.02, m=1); B(.85, 1.0, f - 6.6, f - 6.4, .1, 1.1, r=.02, m=1)
        if lod < 2:
            for s in (1, -1): B(s * .98 - .07, s * .98 + .07, f - 3.18, f - 3.04, .9, 3.3, r=.05, m=2)
    if lod == 0:
        r, w = c["tyre"]
        if kind == "bus":
            for a in c["axles"]:
                for s in (1, -1): cut(P[0], cylinder(s * (W - .65), s * (W + .2), a, r, r + .08))
        else: 
            for s in (1, -1): cut(P[1], cylinder(s * .6, s * 1.4, c["axles"][0], r, r + .07))
    return P

def mirrors(c, lod):
    if lod: return []
    y = c["screen"][0] - .28; z = float(pchip(c["belt"], y)) + .10; hw = float(pchip(c["plan"], y)); big = c["H"] > 1.8
    a, b = (.13, .11) if big else (.10, .075)
    return [rbox(*sorted((s * (hw - .03), s * (hw + .04 + a))), y - .05, y + .07, z - b, z + b * .9, .035, 2, 1) for s in (1, -1)]

def collect(kind, parts, wheels, solid_uv):
    """every triangle with its corner normals and place in the map"""
    P, N, U, A = [], [], [], []
    for o in parts:
        me = o.data
        me.shade_smooth() if hasattr(me, "shade_smooth") else None
        try: me.set_sharp_from_angle(angle=math.radians(35))
        except AttributeError: pass
        me.calc_loop_triangles(); cn = np.array([c.vector for c in me.corner_normals])
        co = np.array([v.co for v in me.vertices])
        for t in me.loop_triangles:
            p = co[list(t.vertices)]; fn = np.array(me.polygons[t.polygon_index].normal); m = t.material_index     # (a face goes to one view whole)
            if m or fn[2] < -.6: q = np.tile(solid_uv[2 if m == 2 else 1], (3, 1))
            else:
                v = "top" if fn[2] > .5 else "side" if abs(fn[0]) >= abs(fn[1]) * .8 else "front" if fn[1] > 0 else "rear"
                q = uv(kind, v, p)
            P.append(p); N.append(cn[list(t.loops)]); U.append(q); A.append(np.zeros(3))
    for p, n, u, ay in wheels: P.append(np.array(p)); N.append(np.array(n)); U.append(np.array(u)); A.append(np.full(3, ay))
    w = np.concatenate([np.zeros(3 * (len(P) - len(wheels))), np.ones(3 * len(wheels))])
    return np.concatenate(P), np.concatenate(N), np.concatenate(U), np.concatenate(A), w

def pack(P, N, U, A, w):
    v = np.zeros(len(P), dtype=[("p", "<f4", 3), ("n", "i1", 4), ("u", "<u2", 2), ("a", "<f4")])
    v["p"] = np.round(P, 4); v["n"][:, :3] = np.round(np.clip(N, -1, 1) * 127); v["n"][:, 3] = (w * 127).astype("i1")
    v["u"] = np.round(np.clip(U, 0, 1) * 65535); v["a"] = A
    q, inv = np.unique(v.view("V24").ravel(), return_inverse=True)
    if len(q) > 65535: raise SystemExit("too many vertices")
    return q.tobytes(), inv.astype("<u2"), len(q)

def make(kind, lod):
    for o in list(bpy.data.objects): bpy.data.objects.remove(o)
    solid = {1: np.array([420, 496]) / 512, 2: np.array([485, 496]) / 512}
    if kind in CARS:
        c = CARS[kind]; hw = lambda y: float(pchip(c["plan"], y)); parts = [car_body(c, lod)] + mirrors(c, lod); wh = wheel_parts(c["axles"], c["tyre"], hw, [], lod)
    elif kind in HEAVY:
        c = HEAVY[kind]; parts = heavy_parts(kind, c, lod); ax = []; du = []
        for i, a in enumerate(c["axles"]):
            for q in ([a + .62, a - .62] if kind == "semi" and i else [a]):
                if i in c["dual"]: du.append(len(ax))
                ax.append(q)
        w = {"bus": 1.25, "boxtruck": 1.10, "semi": 1.24}[kind]; wh = wheel_parts(ax, c["tyre"], lambda y: w - (.10 if kind != "bus" and y == ax[0] else 0), du, lod)
    else: parts, wh = boat(kind, lod, dict(obj=obj, fix=fix, rbox=rbox, cut=cut, cylinder=cylinder))
    return collect(kind, parts, wh, solid)

if __name__ == "__main__":
    vb, ib, meta, vo, io = b"", [], {}, 0, 0
    for kind in KINDS + list(BOATS):
        L, W, H = SIZE.get(kind) or BOATS[kind]["size"]; e = meta[kind] = dict(length=L, width=W, height=H, lods=[])
        for lod in range(3):
            q, i, n = pack(*make(kind, lod)); vb += q; ib.append(i); e["lods"].append([io, len(i), vo]); io += len(i); vo += n
        print("KIND", kind, [l[1] // 3 for l in e["lods"]], flush=True)
    I = np.concatenate(ib); open(os.path.join(OUT, "vehicles.bin"), "wb").write(vb + I.tobytes() + b"\0" * (len(I) % 2 * 2))
    json.dump(dict(vertices=vo, indices=io, stride=24, kinds=meta), open(os.path.join(OUT, "vehicles.json"), "w"), indent=1)
    print("vehicles.bin", (len(vb) + 2 * len(I)) // 1024, "KB", vo, "vertices")
