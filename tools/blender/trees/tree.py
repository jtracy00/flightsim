# Grow one species' trees from its parameter file and write them for the sim, plus a review sheet.
#   blender -b -P tools/blender/trees/tree.py -- white_oak [--review-only]
#
# Skeleton (Weber-Penn style, deterministic by seed): a trunk with lean and sweep; first-order limbs set by
# phyllotaxis (or pseudo-whorls for pines) through the live crown, reaching out to a crown envelope
# r(t) = R * sin(pi * t^p)^q (p puts the widest point at `widest_at`, q blunts it), bending up toward the light;
# second- and third-order branches along them. Foliage = the species' baked shoot sprays (atlas left half) as
# cards along the outer twigs, facing the sky with random roll; bark = atlas right half, wrapped once around.
#
# LOD1 (40-150 m): full skeleton to 2nd order as tubes, every spray card.  LOD2 (150-600 m): trunk and limbs
# only, one card in six scaled up 2.4x to keep the crown's coverage. Written as glTF (Y up, metres) to
# public/assets/trees/<species>_<form>_<k>_lod{1,2}.glb, listed in trees_blender.json (the sim uses them with
# ?trees=blender, in place of the old library's variants of the same forms). Review renders: renders/trees/<species>_{side,top,close}.png.
import bpy, fcntl, json, math, os, random, struct, sys
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
ARGS = sys.argv[sys.argv.index("--") + 1:]
NAME = ARGS[0]
SP = json.load(open(os.path.join(os.path.dirname(__file__), "species", NAME + ".json")))
B = os.path.join(ROOT, "cache", "trees_build", NAME)
SPRAYS = json.load(open(os.path.join(B, "sprays.json")))["sprays"]
ASSETS = os.path.join(ROOT, "public", "assets", "trees")
INDIVIDUALS = 3          # (2 repeated visibly along a road edge; each is ~4 MB of memory)


def norm(v):
    return v / (np.linalg.norm(v) + 1e-12)


def perp(d):
    a = np.array([0, 0, 1.0]) if abs(d[2]) < 0.9 else np.array([1.0, 0, 0])
    return norm(np.cross(d, a))


def rotate(v, axis, ang):
    axis = norm(axis)
    return v * math.cos(ang) + np.cross(axis, v) * math.sin(ang) + axis * np.dot(axis, v) * (1 - math.cos(ang))


class Branch:
    def __init__(self, pts, r0, r1, order):
        self.pts = np.array(pts)
        self.r0, self.r1, self.order = r0, r1, order
        seg = np.linalg.norm(np.diff(self.pts, axis=0), axis=1)
        self.s = np.concatenate([[0], np.cumsum(seg)])
        self.length = float(self.s[-1])

    def at(self, t):
        """Point, direction and radius at fraction t of the length."""
        s = t * self.length
        i = int(np.clip(np.searchsorted(self.s, s) - 1, 0, len(self.pts) - 2))
        f = (s - self.s[i]) / max(self.s[i + 1] - self.s[i], 1e-9)
        p = self.pts[i] * (1 - f) + self.pts[i + 1] * f
        return p, norm(self.pts[i + 1] - self.pts[i]), self.radius(t)

    def radius(self, t):
        return self.r0 + (self.r1 - self.r0) * t ** 0.8


def grow_path(rng, start, d, length, n, curve_up, wobble):
    pts, d = [start], norm(d)
    for i in range(n):
        d = norm(d + np.array([0, 0, curve_up / n]) + rng.normal(0, wobble / math.sqrt(n), 3))
        pts.append(pts[-1] + d * length / n)
    return pts


def grow(form, rng, k=0):
    F = SP["forms"][form]
    H = rng.uniform(*F["height_m"])
    R = rng.uniform(*F["radius_m"])
    # slim, middling and wide individuals, at the widths the lidar's crowns ask for (19.4): one shape for all was drawn squeezed to half
    # or pulled out to 2.2 x its width, and its leaves with it
    wide = F["widths"][k % len(F["widths"])] if "widths" in F else 1.0
    if wide != 1.0:
        R = sum(F["radius_m"]) / 2 * wide * rng.uniform(0.95, 1.05)
    cb = F["crown_base"] * H
    p_exp = math.log(0.5) / math.log(F["widest_at"])
    env = lambda t: R * max(math.sin(math.pi * min(max(t, 0), 1) ** p_exp), 0) ** F["blunt"]
    # trunk: lean + sweep; runs to the top for these excurrent/decurrent forms alike
    lean = math.radians(F["lean_deg"]) * rng.uniform(0.3, 1)
    az = rng.uniform(0, 2 * math.pi)
    d0 = np.array([math.sin(lean) * math.cos(az), math.sin(lean) * math.sin(az), math.cos(lean)])
    rt = F["dbh_m"] / 2 * rng.uniform(0.9, 1.1)
    fork = F.get("fork")
    if fork:
        # decurrent (open-grown oaks): a short trunk dividing into a few massive scaffold limbs that climb and
        # spread to the crown; first-order branches then hang off those, outward from the tree's axis
        hf = fork["at"] * H * rng.uniform(0.85, 1.15)
        trunk = Branch(grow_path(rng, np.zeros(3), d0, hf, 6, 0.0, F["sweep"]), rt * 1.3, rt * 0.85, 0)
        top = trunk.pts[-1]
        nk = int(rng.integers(fork["limbs"][0], fork["limbs"][1] + 1))
        scaff = []
        for k in range(nk):
            phi = (k + rng.uniform(-0.25, 0.25)) / nk * 2 * math.pi
            ang = math.radians(rng.uniform(*fork["angle_deg"]))
            d = np.array([math.sin(ang) * math.cos(phi), math.sin(ang) * math.sin(phi), math.cos(ang)])
            ln = min((H - hf) * rng.uniform(0.6, 0.8) / max(math.cos(ang), 0.35), 0.6 * R / max(math.sin(ang), 0.2))
            r0 = rt * rng.uniform(0.5, 0.65)
            # tip 3 cm for trees; on shrubs (cm-thick stems) a fixed 3 cm tip made the limbs widen upward
            scaff.append(Branch(grow_path(rng, top, d, ln, 10, 0.35, 0.12), r0, min(0.03, 0.4 * r0), 0))
        trunks = scaff
    else:
        trunk = Branch(grow_path(rng, np.zeros(3), d0, H * 0.98, 16, 0.0, F["sweep"]), rt * 1.25, 0.02, 0)
        scaff, trunks = [], [trunk]
    branches, sprays = [trunk] + scaff, []

    def parent_at(z, phi):
        """The stem a first-order branch at height z, heading phi, grows from: point and radius there."""
        best = None
        for b in trunks:
            zs = b.pts[:, 2]
            if not (zs.min() - 0.5 <= z <= zs.max()):
                continue
            t = float(np.clip(np.interp(z, zs, b.s) / b.length, 0, 0.97)) if np.all(np.diff(zs) > 0) else 0.5
            p, _, rr = b.at(t)
            az = math.atan2(p[1], p[0]) if math.hypot(p[0], p[1]) > 0.3 else phi
            score = abs((az - phi + math.pi) % (2 * math.pi) - math.pi)
            if best is None or score < best[0]:
                best = (score, p, rr)
        if best is None:
            b = trunks[int(rng.integers(len(trunks)))]
            return b.at(0.97)[0], b.at(0.97)[2]
        return best[1], best[2]
    L1, L2, L3 = F["l1"], F["l2"], F.get("l3")
    n1 = int(L1["count"] * rng.uniform(0.9, 1.1))
    whorls = L1.get("whorls")
    golden = math.radians(137.5)
    for i in range(n1):
        if whorls:                                           # pines: branches in pseudo-whorls
            w = i % whorls
            t = (w + 0.5 + rng.normal(0, 0.12)) / whorls
            phi = rng.uniform(0, 2 * math.pi)
        else:
            t = (i + rng.uniform(0.2, 0.8)) / n1
            phi = i * golden + rng.normal(0, 0.3)
        z = cb + t * (H - cb)
        p, rr = parent_at(z, phi)
        # reach from where it starts out to the crown envelope (scaffold limbs already stand away from the axis)
        reach = max(env(t) - math.hypot(p[0], p[1]), 0.35 * env(t)) * rng.uniform(0.8, 1.08)
        if reach < 0.4:
            continue
        ang = math.radians(L1["angle_deg"][0] + (L1["angle_deg"][1] - L1["angle_deg"][0]) * t + rng.normal(0, 6))
        d = np.array([math.sin(ang) * math.cos(phi), math.sin(ang) * math.sin(phi), math.cos(ang)])
        length = reach / max(math.sin(ang), 0.35)
        b1 = Branch(grow_path(rng, p, d, length, 8, L1["curve_up"] * length / R, L1["wobble"]),
                    min(rr * L1["radius_frac"] * (0.6 + 0.6 * length / R), rr * 0.8), 0.012, 1)
        branches.append(b1)
        n2 = max(1, int(L2["per_m"] / max(1.0, wide) ** 0.8 * b1.length * rng.uniform(0.8, 1.2)))
        for j in range(n2):
            t2 = 0.2 + 0.8 * (j + rng.uniform(0, 1)) / n2
            p2, d1, r1 = b1.at(t2)
            side = rotate(perp(d1), d1, rng.uniform(0, 2 * math.pi))
            side[2] = abs(side[2]) * 0.6 + 0.2                 # second-order shoots spread sideways and up
            d2 = rotate(d1, np.cross(d1, norm(side)), math.radians(L2["angle_deg"] + rng.normal(0, 10)))
            # reach out toward the crown shell from where it starts (fills the crown volume, not the limb)
            tz = (p2[2] - cb) / max(H - cb, 1)
            room = env(tz) - math.hypot(p2[0], p2[1])
            l2 = max(L2["len_frac"] * (1 - t2 * 0.6) * b1.length, room / max(math.hypot(d2[0], d2[1]), 0.5)) * rng.uniform(0.55, 1.0)
            l2 = min(l2, 0.8 * R)
            if l2 < 0.3:
                continue
            b2 = Branch(grow_path(rng, p2, d2, l2, 4, 0.25, L2["wobble"]), max(r1 * 0.55, 0.008), 0.006, 2)
            branches.append(b2)
            twigs = [b2]
            if L3:
                n3 = max(1, int(L3["per_m"] * b2.length))
                for m in range(n3):
                    t3 = 0.15 + 0.85 * (m + rng.uniform(0, 1)) / n3
                    p3, d2b, r2 = b2.at(t3)
                    ax = rotate(perp(d2b), d2b, rng.uniform(0, 2 * math.pi))
                    d3 = rotate(d2b, ax, math.radians(L3["angle_deg"] + rng.normal(0, 12)))
                    l3 = min(L3["len_frac"] * b2.length * (1 - 0.5 * t3) * rng.uniform(0.6, 1.1), 2.2)
                    if l3 > 0.15:
                        twigs.append(Branch(grow_path(rng, p3, d3, l3, 2, 0.2, 0.2), 0.006, 0.004, 3))
            for tw in twigs:                                  # sprays along the outer part of each twig
                k = int(tw.length / F["spray_every_m"])
                for m in range(max(k, 1)):
                    ts = F["spray_from"] + (1 - F["spray_from"]) * (m + rng.uniform(0.2, 0.8)) / max(k, 1)
                    ps, ds, _ = tw.at(min(ts, 1))
                    sprays.append((ps, ds, rng.integers(0, len(SPRAYS)), rng.uniform(0.85, 1.15), rng.normal(0, 0.6)))
                pe, de, _ = tw.at(1.0)
                for _ in range(int(rng.integers(*SP.get("tip_sprays", [2, 4])))):      # terminal cluster
                    dd = norm(de + rng.normal(0, 0.6, 3))
                    sprays.append((pe, dd, rng.integers(0, len(SPRAYS)), rng.uniform(0.9, 1.2), rng.normal(0, 0.6)))
            branches.extend(twigs[1:])
        # the limb's own tip carries foliage too
        pe, de, _ = b1.at(1.0)
        for _ in range(4):
            sprays.append((pe, norm(de + rng.normal(0, 0.6, 3)), rng.integers(0, len(SPRAYS)), rng.uniform(0.9, 1.2), rng.normal(0, 0.6)))
    # conifers with a pointed top (Douglas fir): foliage along the leader to its tip, not a bare spike above the crown
    ld = F.get("leader_sprays")
    if ld and not fork:
        for m in range(ld):
            t = 0.8 + 0.2 * (m + rng.uniform(0, 1)) / ld
            pl, dl, _ = trunk.at(t)
            side = rotate(perp(dl), dl, rng.uniform(0, 2 * math.pi))
            sprays.append((pl, norm(dl * 0.6 + side * 0.8), rng.integers(0, len(SPRAYS)), rng.uniform(0.75, 1.0) * (1.6 - 0.8 * t), rng.normal(0, 0.6)))
    # dead stubs on the clear bole (pines self-prune)
    for _ in range(F.get("stubs", 0)):
        z = rng.uniform(0.25, 0.95) * cb
        p, _, rr = trunk.at(z / H)
        phi = rng.uniform(0, 2 * math.pi)
        d = np.array([math.cos(phi), math.sin(phi), rng.uniform(-0.2, 0.3)])
        branches.append(Branch(grow_path(rng, p, d, rng.uniform(0.3, 1.0), 2, 0, 0.1), 0.03, 0.01, 4))
    return {"H": H, "R": R, "cb": cb, "branches": branches, "sprays": sprays,
            "spray_scale": F.get("spray_scale", SP.get("spray_scale", 1.0))}


# ---------------------------------------------------------------- meshing
# LOD1 has no tubes for 3rd-order twigs: the sprays carry their own twigs
SIDES = {1: {0: 12, 1: 6, 2: 3, 4: 4}, 2: {0: 6, 1: 4}}
RINGS = {1: {0: 18, 1: 6, 2: 3, 4: 2}, 2: {0: 7, 1: 4}}


def tube(b, lod, V, N, UV, I):
    sides = SIDES[lod].get(b.order)
    if sides is None:
        return
    rings = RINGS[lod][b.order]
    circ = 2 * math.pi * max(b.r0, 0.01)
    frame = perp(b.at(0)[1])
    base = len(V)
    for i in range(rings + 1):
        t = i / rings
        p, d, r = b.at(t)
        if b.order == 0 and t < 0.06:                         # root flare
            r *= 1 + SP.get("flare", 0.6) * (1 - t / 0.06) ** 2
        frame = norm(frame - d * np.dot(frame, d))            # parallel transport
        f2 = np.cross(d, frame)
        for j in range(sides + 1):
            a = j / sides * 2 * math.pi
            n = frame * math.cos(a) + f2 * math.sin(a)
            V.append(p + n * r); N.append(n)
            UV.append((0.5 + 0.5 * j / sides, t * b.length / circ))
    for i in range(rings):
        for j in range(sides):
            a = base + i * (sides + 1) + j
            c = a + sides + 1
            I.extend([(a, a + 1, c + 1), (a, c + 1, c)])


def cards(tree, lod, rng, V, N, UV, I):
    centre = np.array([0, 0, (tree["cb"] + tree["H"]) / 2])
    sp = tree["sprays"]
    if lod == 2:
        sp = sp[::6]
    scale = tree["spray_scale"] * (1.0 if lod == 1 else 2.4)
    for (p, d, k, s, roll) in sp:
        S = SPRAYS[k]["size_m"] * s * scale
        a = norm(d + np.array([0, 0, 0.25]))                   # spray points along its twig, a little up
        side = np.cross(a, [0, 0, 1.0])
        side = norm(side) if np.linalg.norm(side) > 1e-3 else perp(a)
        side = rotate(side, a, roll)
        face = norm(np.cross(side, a))
        if face[2] < 0:
            face, side = -face, -side
        tilt = rng.normal(0, 0.55)                             # turn the card about its own axis
        side, face = norm(rotate(side, a, tilt)), norm(rotate(face, a, tilt))
        base = p - a * S * SPRAYS[k]["base_v"]
        u0, v0 = (k % 2) * 0.25, (k // 2) * 0.5
        quad = [base - side * S / 2, base + side * S / 2, base + side * S / 2 + a * S, base - side * S / 2 + a * S]
        uvs = [(u0, v0 + 0.5), (u0 + 0.25, v0 + 0.5), (u0 + 0.25, v0), (u0, v0)]
        # normals: half the card's own facing, half outward from the crown centre (soft crown masses)
        n = norm(face * 0.5 + norm(p - centre) * 0.5)
        quads = [quad]
        if SP.get("cross_cards"):                              # a second card crossed through the shoot axis
            quads.append([base - face * S / 2, base + face * S / 2, base + face * S / 2 + a * S, base - face * S / 2 + a * S])
        for qd in quads:
            o = len(V)
            for q, uv in zip(qd, uvs):
                V.append(q); N.append(n); UV.append(uv)
            I.extend([(o, o + 1, o + 2), (o, o + 2, o + 3)])


def build_lod(tree, lod, seed):
    V, N, UV, I = [], [], [], []
    for b in tree["branches"]:
        tube(b, lod, V, N, UV, I)
    cards(tree, lod, np.random.default_rng(seed), V, N, UV, I)
    return np.array(V, np.float32), np.array(N, np.float32), np.array(UV, np.float32), np.array(I, np.uint32)


def write_glb(path, V, N, UV, I):
    """Minimal glTF 2.0 binary: one mesh, one primitive; Blender/ENU (x, y, z) -> glTF (x, z, -y)."""
    P = np.stack([V[:, 0], V[:, 2], -V[:, 1]], 1).astype(np.float32)
    Nn = np.stack([N[:, 0], N[:, 2], -N[:, 1]], 1).astype(np.float32)
    bufs = [P.tobytes(), Nn.tobytes(), UV.astype(np.float32).tobytes(), I.astype(np.uint32).tobytes()]
    views, off, blob = [], 0, b""
    for bb in bufs:
        views.append({"buffer": 0, "byteOffset": off, "byteLength": len(bb)})
        blob += bb + b"\0" * ((4 - len(bb) % 4) % 4)
        off = len(blob)
    acc = [
        {"bufferView": 0, "componentType": 5126, "count": len(P), "type": "VEC3", "min": P.min(0).tolist(), "max": P.max(0).tolist()},
        {"bufferView": 1, "componentType": 5126, "count": len(P), "type": "VEC3"},
        {"bufferView": 2, "componentType": 5126, "count": len(P), "type": "VEC2"},
        {"bufferView": 3, "componentType": 5125, "count": int(I.size), "type": "SCALAR"},
    ]
    js = {"asset": {"version": "2.0", "generator": "tools/blender/trees/tree.py"}, "scene": 0, "scenes": [{"nodes": [0]}],
          "nodes": [{"mesh": 0}], "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2}, "indices": 3}]}],
          "accessors": acc, "bufferViews": views, "buffers": [{"byteLength": len(blob)}]}
    j = json.dumps(js).encode()
    j += b" " * ((4 - len(j) % 4) % 4)
    with open(path, "wb") as f:
        f.write(struct.pack("<III", 0x46546C67, 2, 12 + 8 + len(j) + 8 + len(blob)))
        f.write(struct.pack("<II", len(j), 0x4E4F534A) + j)
        f.write(struct.pack("<II", len(blob), 0x004E4942) + blob)


# ---------------------------------------------------------------- Blender review scene
def review(trees):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE"
    scene.eevee.taa_render_samples = 32
    scene.view_settings.view_transform = "AgX"
    w = bpy.data.worlds.new("sky"); scene.world = w; w.use_nodes = True
    w.node_tree.nodes["Background"].inputs["Color"].default_value = (0.55, 0.66, 0.82, 1)
    w.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.8
    sun = bpy.data.objects.new("sun", bpy.data.lights.new("sun", "SUN"))
    sun.data.energy = 4.5; sun.data.angle = math.radians(0.6)
    sun.rotation_euler = (math.radians(90 - 34), 0, math.radians(205 - 180))   # the shot sets' sun: el 34, az 205
    scene.collection.objects.link(sun)
    img = bpy.data.images.load(os.path.join(ASSETS, SP["atlas"] + ".png"))
    imn = bpy.data.images.load(os.path.join(ASSETS, SP["atlas"] + "_n.png")); imn.colorspace_settings.name = "Non-Color"
    m = bpy.data.materials.new("tree"); m.use_nodes = True
    nt = m.node_tree; bsdf = nt.nodes["Principled BSDF"]
    tex = nt.nodes.new("ShaderNodeTexImage"); tex.image = img
    tn = nt.nodes.new("ShaderNodeTexImage"); tn.image = imn
    # DirectX -> OpenGL: flip green
    sep = nt.nodes.new("ShaderNodeSeparateColor"); comb = nt.nodes.new("ShaderNodeCombineColor")
    inv = nt.nodes.new("ShaderNodeMath"); inv.operation = "SUBTRACT"; inv.inputs[0].default_value = 1.0
    nt.links.new(tn.outputs["Color"], sep.inputs[0]); nt.links.new(sep.outputs[1], inv.inputs[1])
    nt.links.new(sep.outputs[0], comb.inputs[0]); nt.links.new(inv.outputs[0], comb.inputs[1]); nt.links.new(sep.outputs[2], comb.inputs[2])
    nmap = nt.nodes.new("ShaderNodeNormalMap"); nt.links.new(comb.outputs[0], nmap.inputs["Color"])
    nt.links.new(nmap.outputs[0], bsdf.inputs["Normal"])
    nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    clip = nt.nodes.new("ShaderNodeMath"); clip.operation = "GREATER_THAN"; clip.inputs[1].default_value = 0.45
    nt.links.new(tex.outputs["Alpha"], clip.inputs[0]); nt.links.new(clip.outputs[0], bsdf.inputs["Alpha"])
    bsdf.inputs["Roughness"].default_value = 0.6
    if "Subsurface Weight" in bsdf.inputs:
        bsdf.inputs["Transmission Weight"].default_value = 0.25          # thin leaves let light through
    if hasattr(m, "surface_render_method"):
        m.surface_render_method = "DITHERED"
    x, xs = 0.0, []
    for t in trees:
        V, N, UV, I = t["lod1"]
        me = bpy.data.meshes.new(t["name"])
        me.from_pydata([tuple(v) for v in V], [], [tuple(f) for f in I])
        uvl = me.uv_layers.new(name="UVMap")
        uvl.data.foreach_set("uv", np.array([UV[vi] * [1, -1] + [0, 1] for vi in [l.vertex_index for l in me.loops]], np.float32).ravel())
        me.normals_split_custom_set_from_vertices([tuple(n) for n in N]) if hasattr(me, "normals_split_custom_set_from_vertices") else None
        me.materials.append(m)
        ob = bpy.data.objects.new(t["name"], me); scene.collection.objects.link(ob)
        x += t["R"] + 1; ob.location.x = x; xs.append(x); x += t["R"] + 1
    bpy.ops.mesh.primitive_cylinder_add(radius=0.25, depth=1.8, location=(-0.5, 0, 0.9))
    bpy.ops.mesh.primitive_plane_add(size=1, location=(x / 2, 0, 0))
    g = bpy.context.object; g.scale = (x + 40, 80, 1)
    gm = bpy.data.materials.new("ground"); gm.use_nodes = True
    gm.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.11, 0.12, 0.07, 1)
    g.data.materials.append(gm)
    out = os.path.join(ROOT, "renders", "trees"); os.makedirs(out, exist_ok=True)
    Hmax = max(t["H"] for t in trees)
    cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam")); scene.collection.objects.link(cam); scene.camera = cam
    for view in ("side", "top", "close"):
        if view == "close":
            cam.data.type = "PERSP"; cam.data.lens = 24
            t0 = trees[len(trees) // 2]
            cam.location = (xs[len(trees) // 2] - 4, -9, 1.7)
            look = np.array([xs[len(trees) // 2], 0, t0["H"] * 0.55]) - np.array(cam.location)
            cam.rotation_euler = (math.atan2(math.hypot(look[0], look[1]), -look[2]) if False else math.pi / 2 + math.atan2(look[2], math.hypot(look[0], look[1])), 0, math.atan2(look[1], look[0]) - math.pi / 2)
            scene.render.resolution_x, scene.render.resolution_y = 1400, 1000
        else:
            cam.data.type = "ORTHO"; cam.data.ortho_scale = x + 6
            if view == "side":
                cam.location = (x / 2 - 1, -150, Hmax / 2 + 1); cam.rotation_euler = (math.radians(90), 0, 0)
                scene.render.resolution_x, scene.render.resolution_y = 2400, int(2400 * (Hmax + 4) / (x + 6))
            else:
                cam.location = (x / 2 - 1, 0, 120); cam.rotation_euler = (0, 0, 0)
                scene.render.resolution_x, scene.render.resolution_y = 2400, int(2400 * (2 * max(t["R"] for t in trees) + 6) / (x + 6))
        scene.render.filepath = os.path.join(out, f"{NAME}_{view}.png")
        bpy.ops.render.render(write_still=True)
        print("wrote", scene.render.filepath)


def main():
    meta_path = os.path.join(ASSETS, "trees_blender.json")
    meta = {}
    trees = []
    for form in SP["forms"]:
        for k in range(SP.get("individuals", INDIVIDUALS)):
            name = f"{NAME}_{form}_{k}"
            rng = np.random.default_rng(abs(hash((NAME, form, k))) % 2**32 if False else [ord(c) for c in name])
            t = grow(form, rng, k)
            t["name"] = name
            lods = [build_lod(t, lod, 1) for lod in (1, 2)]
            t["lod1"] = lods[0]
            files = []
            for lod, (V, N, UV, I) in zip((1, 2), lods):
                f = f"{name}_lod{lod}.glb"
                write_glb(os.path.join(ASSETS, f), V, N, UV, I)
                files.append(f)
            V = lods[0][0]
            h = float(V[:, 2].max()); r = float(max(np.abs(V[:, 0]).max(), np.abs(V[:, 1]).max()))
            cz = (t["cb"] + h) / 2
            meta[name] = {
                "species": NAME, "kind": SP["forms"][form].get("kind") or (SP["kind"] if form == "forest" or SP["kind"] == "evergreen" else "deciduous_open"),
                "form": SP["forms"][form]["sim_forms"][k % len(SP["forms"][form]["sim_forms"])],
                "height_m": h, "crown_radius_m": r, "atlas": SP["atlas"],
                "crown_centre_cm": [0.0, 0.0, cz * 100], "crown_radii_cm": [r * 100, r * 100, (h - t["cb"]) / 2 * 100],
                "tris": 0, "lod_tris": [0, int(len(lods[0][3])), int(len(lods[1][3]))], "lods": files,
                "crown_transmittance": SP.get("crown_transmittance", 0.0),
                "canopy_scatter": SP.get("canopy_scatter", 1.0),
                "leaves": len(t["sprays"])}
            print(f"{name}: {h:.1f} m, crown r {r:.1f} m, base {t['cb']:.1f} m, {len(t['sprays'])} sprays, "
                  f"tris LOD1 {len(lods[0][3])}, LOD2 {len(lods[1][3])}")
            trees.append(t)
    with open(meta_path + ".lock", "w") as lk:                     # (several species may be built at once)
        fcntl.flock(lk, fcntl.LOCK_EX)
        old = json.load(open(meta_path)) if os.path.exists(meta_path) else {}
        meta = {**{k: v for k, v in old.items() if v.get("species") != NAME}, **meta}
        json.dump(meta, open(meta_path, "w"), indent=2)
    if "--no-review" not in ARGS:
        review(trees)


main()
