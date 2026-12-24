# Shoot sprays for one species, built from the scanned leaves (prep.py) and baked top-down into atlas tiles.
#   blender -b -P tools/blender/trees/sprays.py -- white_oak [bare]
# bare: the same sprays in winter (spray_<k>_bare.png): the shoots without their leaves, a bud twig where each leaf sat.
# A spray is a twig with real leaf (or needle-bundle) cards on it, laid out the species' way: oak leaves crowd
# at the shoot tips, pine fascicles bristle forward along the outer shoot and burst at the tip. Each of the 4
# sprays is rendered from above in EEVEE as colour+alpha (emission, Standard view) and as a normal map
# (world normal of the leaf surface incl. its scanned normal map, Raw view), 512 x 512, the twig's base at the
# bottom centre of the tile. Writes cache/trees_build/<species>/spray_<k>.png, spray_<k>_n.png, sprays.json
# (ortho size of each tile in metres, so the tree can place cards at the true scale).
import bisect, bpy, json, math, os, random, sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
NAME = sys.argv[sys.argv.index("--") + 1]
BARE = "bare" in sys.argv[sys.argv.index("--") + 2:]
SP = json.load(open(os.path.join(os.path.dirname(__file__), "species", NAME + ".json")))
B = os.path.join(ROOT, "cache", "trees_build", NAME)
LV = json.load(open(os.path.join(B, "src", "leaves.json"))) if SP.get("leaves", {}).get("source") else {"size_m": [0.05, 0.08], "leaves": []}
N_SPRAYS, RES = 4, 512

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.engine = "BLENDER_EEVEE"
scene.eevee.taa_render_samples = 48
scene.render.film_transparent = True
scene.render.resolution_x = scene.render.resolution_y = RES
scene.render.image_settings.file_format = "PNG"
scene.render.image_settings.color_mode = "RGBA"
scene.view_settings.look = "None"
scene.world = bpy.data.worlds.new("w")


def v_add(a, b): return (a[0] + b[0], a[1] + b[1], a[2] + b[2])
def v_mul(a, s): return (a[0] * s, a[1] * s, a[2] * s)
def v_norm(a):
    l = math.sqrt(a[0] ** 2 + a[1] ** 2 + a[2] ** 2) or 1
    return (a[0] / l, a[1] / l, a[2] / l)
def v_cross(a, b): return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def mesh_obj(name, verts, faces, uvs, mat, shade=None):
    me = bpy.data.meshes.new(name)
    me.from_pydata(verts, [], faces)
    at = me.attributes.new("shade", "FLOAT", "POINT")
    at.data.foreach_set("value", shade or [1.0] * len(verts))
    uv = me.uv_layers.new(name="UVMap")
    for li, loop in enumerate(me.loops):
        uv.data[li].uv = uvs[loop.vertex_index]
    me.materials.append(mat)
    ob = bpy.data.objects.new(name, me)
    scene.collection.objects.link(ob)
    return ob


def leaf_material(k, mode):
    """mode 'albedo': emission of the scan colour; 'normal': the surface normal (scan normal map) as colour."""
    m = bpy.data.materials.new(f"leaf{k}_{mode}")
    m.use_nodes = True
    nt = m.node_tree
    for n in list(nt.nodes):
        if n.type != "OUTPUT_MATERIAL":
            nt.nodes.remove(n)
    out = nt.nodes["Material Output"]
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = bpy.data.images.load(os.path.join(B, "src", f"leaf_{k}.png"), check_existing=True)
    tex.interpolation = "Cubic"
    em = nt.nodes.new("ShaderNodeEmission")
    if mode == "albedo":
        sh = nt.nodes.new("ShaderNodeAttribute"); sh.attribute_name = "shade"
        vm = nt.nodes.new("ShaderNodeVectorMath"); vm.operation = "SCALE"
        nt.links.new(tex.outputs["Color"], vm.inputs[0]); nt.links.new(sh.outputs["Fac"], vm.inputs["Scale"])
        nt.links.new(vm.outputs[0], em.inputs["Color"])
    else:
        tn = nt.nodes.new("ShaderNodeTexImage")
        tn.image = bpy.data.images.load(os.path.join(B, "src", f"leaf_{k}_n.png"), check_existing=True)
        tn.image.colorspace_settings.name = "Non-Color"
        nm = nt.nodes.new("ShaderNodeNormalMap"); nm.uv_map = "UVMap"
        nt.links.new(tn.outputs["Color"], nm.inputs["Color"])
        mul = nt.nodes.new("ShaderNodeVectorMath"); mul.operation = "MULTIPLY_ADD"
        mul.inputs[1].default_value = (0.5, 0.5, 0.5); mul.inputs[2].default_value = (0.5, 0.5, 0.5)
        nt.links.new(nm.outputs["Normal"], mul.inputs[0])
        nt.links.new(mul.outputs[0], em.inputs["Color"])
    tr = nt.nodes.new("ShaderNodeBsdfTransparent")
    mix = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(tex.outputs["Alpha"], mix.inputs["Fac"])
    nt.links.new(tr.outputs[0], mix.inputs[1])
    nt.links.new(em.outputs[0], mix.inputs[2])
    nt.links.new(mix.outputs[0], out.inputs["Surface"])
    if hasattr(m, "surface_render_method"):
        m.surface_render_method = "DITHERED"
    return m


def twig_material(mode, rgb=(0.09, 0.075, 0.06, 1)):
    m = bpy.data.materials.new("twig_" + mode)
    m.use_nodes = True
    nt = m.node_tree
    for n in list(nt.nodes):
        if n.type != "OUTPUT_MATERIAL":
            nt.nodes.remove(n)
    em = nt.nodes.new("ShaderNodeEmission")
    if mode == "albedo":
        em.inputs["Color"].default_value = rgb
    else:
        geo = nt.nodes.new("ShaderNodeNewGeometry")
        mul = nt.nodes.new("ShaderNodeVectorMath"); mul.operation = "MULTIPLY_ADD"
        mul.inputs[1].default_value = (0.5, 0.5, 0.5); mul.inputs[2].default_value = (0.5, 0.5, 0.5)
        nt.links.new(geo.outputs["Normal"], mul.inputs[0])
        nt.links.new(mul.outputs[0], em.inputs["Color"])
    nt.links.new(em.outputs[0], nt.nodes["Material Output"].inputs["Surface"])
    return m


def card(at, axis, up_hint, length, width, roll):
    """A leaf quad: stem at `at`, blade along `axis`, facing roughly `up_hint`, rolled about its own axis."""
    side = v_norm(v_cross(axis, up_hint))
    face = v_norm(v_cross(side, axis))
    c, s = math.cos(roll), math.sin(roll)
    side, face = v_add(v_mul(side, c), v_mul(face, s)), v_add(v_mul(face, c), v_mul(side, -s))
    h = width / 2
    p0 = v_add(at, v_mul(side, -h)); p1 = v_add(at, v_mul(side, h))
    tip = v_add(at, v_mul(axis, length))
    # a gentle fold along the midrib: the blade's middle sits a little above its edges
    mid = v_add(v_add(at, v_mul(axis, length * 0.5)), v_mul(face, width * 0.08))
    p2 = v_add(tip, v_mul(side, h)); p3 = v_add(tip, v_mul(side, -h))
    return [p0, p1, p2, p3, mid]


def build_branched(rng, k):
    """A spray drawn at the size its card has on the tree (WORKPLAN 19.4). The old ones were a single shoot of 20 leaves,
    drawn 1.3 to 1.9 times life size to fill the crown: half-metre maple leaves close up. This is a real twig system of that size:
    a main twig, side shoots leaving it alternately (in pairs on maples), each with leaves of true size, on their own stalks."""
    S = SP["spray"]; W = S["drawn_m"] * 0.93
    lo, hi = LV["size_m"]; nleaf = len(LV["leaves"]); kind = S["set"]
    cards, twigs = [], []

    def shoot(base, ang, length, r0, r1, bend=0.10, n=7):
        pts, a = [base], ang
        for i in range(n):
            a += rng.gauss(0, bend)
            pts.append(v_add(pts[-1], (math.sin(a) * length / n, math.cos(a) * length / n, rng.gauss(0.1, 0.08) * length / n)))
            twigs.append((pts[-2], pts[-1], r0 + (r1 - r0) * i / n))
        return pts

    def at(pts, t):
        s_ = t * (len(pts) - 1); i = min(int(s_), len(pts) - 2); f = s_ - i
        d = v_add(pts[i + 1], v_mul(pts[i], -1))
        return v_add(v_mul(pts[i], 1 - f), v_mul(pts[i + 1], f)), math.atan2(d[0], d[1])

    def leaf(p, a, scale=1.0, petiole=0.0):
        e = v_add(p, v_mul((math.sin(a), math.cos(a), 0), petiole + hi * scale))
        if abs(e[0]) > W / 0.93 / 2 - 0.02 or not 0.01 < e[1] < W / 0.93 - 0.02:
            return                                         # would leave the tile: neither leaf nor stalk
        if petiole:
            q = v_add(p, (math.sin(a) * petiole, math.cos(a) * petiole, rng.uniform(-0.2, 0.4) * petiole))
            twigs.append((p, q, 0.0011)); p = q; a += rng.gauss(0, 0.2)
        ln = rng.uniform(lo, hi) * scale; li = rng.randrange(nleaf); m = LV["leaves"][li]
        # leaves hang and turn: some are seen on edge, which opens the clump
        ax = v_norm((math.sin(a), math.cos(a), rng.uniform(-0.55, 0.35)))
        cards.append((li, card(v_add(p, (0, 0, rng.uniform(0, 0.04))), ax, (0, 0, 1), ln, ln * m["w"] / m["h"], rng.gauss(0, 0.55))))

    def dress(pts, length, tip=True):
        """leaves along one shoot"""
        if kind == "cluster":                              # oaks: crowded at the tip, few below
            p, a = at(pts, 1.0); n = rng.randint(5, 7)
            for j in range(n):
                leaf(p, a + (j / (n - 1) - 0.5) * math.radians(rng.uniform(170, 220)) + rng.gauss(0, 0.15), rng.uniform(0.75, 1.0), 0.008)
            for j in range(int(length / 0.07)):
                p, a = at(pts, rng.uniform(0.35, 0.95)); leaf(p, a + rng.choice((-1, 1)) * rng.uniform(0.6, 1.2), rng.uniform(0.65, 0.95), 0.01)
        elif kind == "pairs":                              # maples: opposite pairs on long stalks
            n = max(2, int(length / 0.065))
            for j in range(n):
                p, a = at(pts, 0.25 + 0.75 * (j + 0.6) / n)
                for q in (-1, 1):
                    if rng.random() < 0.9: leaf(p, a + q * rng.uniform(0.7, 1.15), rng.uniform(0.65, 1.0), rng.uniform(0.03, 0.06))
            p, a = at(pts, 1.0); leaf(p, a + rng.gauss(0, 0.2), 0.8, 0.02)
        elif kind == "single":                             # tulip tree, sweetgum: one by one
            n = max(3, int(length / 0.045))
            for j in range(n):
                p, a = at(pts, 0.2 + 0.8 * (j + 0.6) / n); leaf(p, a + (1 if j % 2 else -1) * rng.uniform(0.6, 1.1), rng.uniform(0.7, 1.0), rng.uniform(0.03, 0.07))
            p, a = at(pts, 1.0); leaf(p, a + rng.gauss(0, 0.2), 0.85, 0.02)
        elif kind in ("tuft", "flat"):                     # pines: a brush of bundles round the last part of a shoot; firs: needles all along, spread flat
            L = S.get("brush_m", 0.2) if kind == "tuft" else length
            m0 = max(0.0, 1 - L / max(length, 1e-3)); n = int(min(L, length) * S["bundles_per_m"])
            for j in range(n):
                t = m0 + (1 - m0) * (j + rng.random()) / n
                p, a = at(pts, t); az = rng.uniform(0, 2 * math.pi) if kind == "tuft" else rng.choice((0, math.pi)) + rng.gauss(0, 0.35)
                el = math.radians(rng.uniform(*S.get("needle_deg", (18, 62)))) * (1.15 - 0.4 * (t - m0) / (1 - m0 + 1e-6))
                d = (math.sin(a), math.cos(a), 0.1); sd = (math.cos(a), -math.sin(a), 0.0)
                ax = v_norm(v_add(v_mul(d, math.cos(el)), v_add(v_mul(sd, math.cos(az) * math.sin(el)), (0, 0, math.sin(az) * math.sin(el)))))
                ln = rng.uniform(lo, hi) * rng.uniform(0.8, 1.0); li = rng.randrange(nleaf); m = LV["leaves"][li]
                cards.append((li, card(p, ax, (0, 0, 1), ln, S.get("needle_w", 1.0) * ln * m["w"] / m["h"], rng.uniform(-1.2, 1.2))))
        elif kind == "scale":                              # redcedar: fine cords of scale leaves, feathered, no blades at all
            def cord(p, a, ln, dep):
                n = max(2, int(ln / 0.012)); q = p
                for i in range(n):
                    a += rng.gauss(0, 0.12); e = v_add(q, (math.sin(a) * ln / n, math.cos(a) * ln / n, rng.gauss(0.15, 0.3) * ln / n))
                    twigs.append((q, e, -rng.uniform(0.0016, 0.0024))); q = e
                    if dep and i > 0:
                        for sd in (-1, 1):
                            if rng.random() < 0.8: cord(q, a + sd * rng.uniform(0.4, 0.8), ln * rng.uniform(0.3, 0.55) * (1 - 0.5 * i / n), dep - 1)
            for j in range(int(length / 0.016)):
                p, a = at(pts, 0.08 + 0.92 * rng.random()); cord(p, a + rng.choice((-1, 1)) * rng.uniform(0.35, 0.95), rng.uniform(0.03, 0.07), 1)
            p, a = at(pts, 1.0); cord(p, a, 0.06, 1)

    margin = hi * 0.55 if kind != "scale" else 0.04
    H = W - margin; thick = S.get("wood_mm", 5) / 2000
    main = shoot((0, 0, 0), rng.uniform(-0.06, 0.06), H * 0.97, thick, thick * 0.4)
    dress(main, H * 0.4)
    n = S["shoots"]; w = S.get("half_width", 0.42) * W - margin * 0.5
    for j in range(n):
        t = S.get("from", 0.16) + (0.95 - S.get("from", 0.16)) * (j + rng.uniform(0.2, 0.8)) / n
        sides = (-1, 1) if kind == "pairs" else (1 if j % 2 else -1,)
        for sd in sides:
            p, a = at(main, t); ang = sd * rng.uniform(*S.get("angle", (0.65, 1.0)))
            # an egg-shaped outline: the widest a third of the way up
            room = w * math.sin(math.pi * min(1, (t + 0.18) / 1.2) ** 0.8) * rng.uniform(0.75, 1.1)
            ln = max(0.05, room / max(math.sin(abs(ang)), 0.4)); ln = min(ln, (H - p[1]) / max(math.cos(ang), 0.3) * 1.02 + 0.02)
            q = shoot(p, a + ang, ln, thick * 0.6, thick * 0.3, 0.09, 5); dress(q, ln)
            for _ in range(int(ln * S.get("sub_per_m", 0) + rng.random())):
                p2, a2 = at(q, rng.uniform(0.25, 0.8)); l2 = ln * rng.uniform(0.25, 0.45)
                dress(shoot(p2, a2 + rng.choice((-1, 1)) * rng.uniform(0.6, 1.0), l2, thick * 0.4, thick * 0.25, 0.09, 4), l2)
    # nothing may leave the tile
    keep = [(li, p) for li, p in cards if all(abs(q[0]) < W / 0.93 / 2 - 0.004 and -0.005 < q[1] < W / 0.93 - 0.006 for q in p)]
    twigs = [t for t in twigs if all(abs(q[0]) < W / 0.93 / 2 - 0.004 and q[1] < W / 0.93 - 0.006 for q in t[:2])]
    return keep, twigs


def build_spray(rng, k):
    """Returns leaf cards [(leaf index, 5 points)] and twig segments [(a, b, radius)]."""
    L = SP["spray"]["length_m"] * rng.uniform(0.85, 1.05)
    cards, twigs = [], []
    lo, hi = LV["size_m"]
    nleaf = len(LV["leaves"])

    def shoot(base, direction, length, depth):
        pts = [base]
        d = direction
        for i in range(6):
            d = v_norm(v_add(d, (rng.gauss(0, 0.08), rng.gauss(0, 0.08), rng.gauss(0, 0.03))))
            pts.append(v_add(pts[-1], v_mul(d, length / 6)))
        for a, b in zip(pts, pts[1:]):
            twigs.append((a, b, (0.004 if depth == 0 else 0.003) * (0.45 if SP["spray"]["kind"] == "fir" else 1)))
        return pts, d

    if SP["spray"]["kind"] == "oak":
        main, d = shoot((0, 0, 0), (0, 1, 0), L * 0.62, 0)
        heads = [(main[-1], d)]
        for t, side in ((0.45, -1), (0.7, 1)) if rng.random() < 0.8 else ((0.55, rng.choice((-1, 1))),):
            p = main[int(t * 6)]
            ang = side * rng.uniform(0.6, 0.95)
            sd = (math.sin(ang), math.cos(ang), 0.05)
            sp_, sd2 = shoot(p, sd, L * rng.uniform(0.25, 0.38), 1)
            heads.append((sp_[-1], sd2))
        for (p, d) in heads:                          # leaves crowd at each shoot tip, radiating forward
            n = rng.randint(5, 7)
            base_ang = math.atan2(d[0], d[1])
            for j in range(n):
                a = base_ang + (j / (n - 1) - 0.5) * math.radians(rng.uniform(170, 230)) + rng.gauss(0, 0.12)
                ax = v_norm((math.sin(a), math.cos(a), rng.uniform(0.05, 0.3)))
                ln = rng.uniform(lo, hi)
                li = rng.randrange(nleaf)
                meta = LV["leaves"][li]
                cards.append((li, card(v_add(p, (0, 0, 0.004 * j)), ax, (0, 0, 1), ln, ln * meta["w"] / meta["h"],
                                       rng.gauss(0, 0.35))))
        for t in (0.25, 0.4):                         # a couple of single leaves further down the shoot
            p = main[int(t * 6)]
            a = rng.choice((-1, 1)) * rng.uniform(0.7, 1.2)
            ln = rng.uniform(lo, hi) * 0.85
            li = rng.randrange(nleaf); meta = LV["leaves"][li]
            cards.append((li, card(p, v_norm((math.sin(a), math.cos(a), 0.15)), (0, 0, 1), ln, ln * meta["w"] / meta["h"],
                                   rng.gauss(0, 0.3))))
    elif SP["spray"]["kind"] == "alternate":          # leaves set singly along the shoot on long petioles
        main, d = shoot((0, 0, 0), (0, 1, 0), L * 0.7, 0)
        shoots = [main]
        for t, side in ((0.35, -1), (0.6, 1)):
            p = main[int(t * 6)]
            ang = side * rng.uniform(0.6, 0.9)
            sp_, _ = shoot(p, (math.sin(ang), math.cos(ang), 0.05), L * rng.uniform(0.3, 0.42), 1)
            shoots.append(sp_)
        for pts in shoots:
            seg = len(pts) - 1
            n = 6 if pts is main else 4
            for j in range(n):
                t = 0.2 + 0.8 * (j + 0.5) / n
                i = min(int(t * seg), seg - 1)
                p = pts[i]
                ax0 = v_norm(v_add(pts[i + 1], v_mul(pts[i], -1)))
                side = 1 if j % 2 else -1
                a = math.atan2(ax0[0], ax0[1]) + side * math.radians(rng.uniform(45, 75))
                pet = rng.uniform(0.05, 0.09)                # petiole: the blade starts away from the twig
                stem_end = v_add(p, v_mul((math.sin(a), math.cos(a), 0.0), pet))
                twigs.append((p, stem_end, 0.0018))
                ax = v_norm((math.sin(a + side * 0.2), math.cos(a + side * 0.2), rng.uniform(0.0, 0.2)))
                ln = rng.uniform(lo, hi)
                li = rng.randrange(nleaf); meta = LV["leaves"][li]
                cards.append((li, card(stem_end, ax, (0, 0, 1), ln, ln * meta["w"] / meta["h"], rng.gauss(0, 0.3))))
            tip = pts[-1]
            ln = rng.uniform(lo, hi); li = rng.randrange(nleaf); meta = LV["leaves"][li]
            cards.append((li, card(tip, v_norm(v_add(v_norm(v_add(pts[-1], v_mul(pts[-2], -1))), (0, 0, 0.1))), (0, 0, 1), ln, ln * meta["w"] / meta["h"], 0)))
    elif SP["spray"]["kind"] == "fir":                # Douglas fir: a flat branchlet, short single needles in two rows
        main, d = shoot((0, 0, 0), (0, 1, 0), L * 0.75, 0)
        shoots = [main]
        for t, side in ((0.2, -1), (0.32, 1), (0.45, -1), (0.57, 1), (0.7, -1), (0.8, 1)):
            p = main[int(t * 6)]
            ang = side * rng.uniform(0.75, 1.0)
            sp_, _ = shoot(p, (math.sin(ang), math.cos(ang), 0.02), L * rng.uniform(0.22, 0.34) * (1.1 - 0.5 * t), 1)
            shoots.append(sp_)
        for pts in shoots:
            seg = len(pts) - 1
            n = 60 if pts is main else 30
            for j in range(n):
                t = 0.05 + 0.95 * j / n
                i = min(int(t * seg), seg - 1)
                f = t * seg - i
                p = v_add(v_mul(pts[i], 1 - f), v_mul(pts[i + 1], f))
                ax0 = v_norm(v_add(pts[i + 1], v_mul(pts[i], -1)))
                sd = v_norm(v_cross(ax0, (0, 0, 1)))
                for s in (-1, 1):                     # spread sideways and a little forward, mostly in the spray's plane
                    a = math.radians(rng.uniform(50, 80))
                    ax = v_norm(v_add(v_add(v_mul(ax0, math.cos(a)), v_mul(sd, s * math.sin(a))), (0, 0, rng.uniform(-0.05, 0.35))))
                    ln = rng.uniform(lo, hi)
                    li = rng.randrange(nleaf); meta = LV["leaves"][li]
                    cards.append((li, card(p, ax, (0, 0, 1), ln, 2.2 * ln * meta["w"] / meta["h"], rng.uniform(-0.4, 0.4))))
                if rng.random() < 0.5:                # a few on top of the shoot, forward
                    ax = v_norm(v_add(v_mul(ax0, 0.6), (0, 0, 0.8)))
                    ln = rng.uniform(lo, hi); li = rng.randrange(nleaf); meta = LV["leaves"][li]
                    cards.append((li, card(p, ax, (0, 0, 1), ln, ln * meta["w"] / meta["h"], rng.uniform(-1, 1))))
    else:                                             # pine: fascicles bristling forward, tip burst
        main, d = shoot((0, 0, 0), (0, 1, 0), L * 0.55, 0)
        shoots = [(main, d, 1.0)]
        for t, side in ((0.35, -1), (0.55, 1)):
            p = main[int(t * 6)]
            ang = side * rng.uniform(0.5, 0.8)
            sp_, sd2 = shoot(p, (math.sin(ang), math.cos(ang), 0.05), L * rng.uniform(0.28, 0.36), 1)
            shoots.append((sp_, sd2, 0.8))
        for pts, d, w in shoots:
            seg = len(pts) - 1
            n = int(40 * w)
            for j in range(n):
                t = 0.3 + 0.7 * j / n
                i = min(int(t * seg), seg - 1)
                f = t * seg - i
                p = v_add(v_mul(pts[i], 1 - f), v_mul(pts[i + 1], f))
                ax0 = v_norm(v_add(pts[i + 1], v_mul(pts[i], -1)))
                for _ in range(2):
                    az = rng.uniform(0, 2 * math.pi)
                    el = math.radians(rng.uniform(30, 70))
                    perp = v_norm(v_cross(ax0, (0, 0, 1)))
                    up = v_cross(perp, ax0)
                    rad = v_add(v_mul(perp, math.cos(az)), v_mul(up, math.sin(az)))
                    ax = v_norm(v_add(v_mul(ax0, math.cos(el)), v_mul(rad, math.sin(el))))
                    ln = rng.uniform(lo, hi)
                    li = rng.randrange(nleaf); meta = LV["leaves"][li]
                    cards.append((li, card(p, ax, (0, 0, 1), ln, ln * meta["w"] / meta["h"], rng.uniform(-1.2, 1.2))))
            tip = pts[-1]
            for j in range(10):                       # terminal burst around the bud
                az = j / 10 * 2 * math.pi + rng.gauss(0, 0.2)
                perp = v_norm(v_cross(d, (0, 0, 1))); up = v_cross(perp, d)
                rad = v_add(v_mul(perp, math.cos(az)), v_mul(up, math.sin(az)))
                ax = v_norm(v_add(v_mul(d, 0.75), v_mul(rad, 0.65)))
                ln = rng.uniform(lo, hi)
                li = rng.randrange(nleaf); meta = LV["leaves"][li]
                cards.append((li, card(tip, ax, (0, 0, 1), ln, ln * meta["w"] / meta["h"], rng.uniform(-1, 1))))
    return cards, twigs


def make_objects(cards, twigs, mode):
    """One mesh per leaf image and one for the wood (a branched spray has hundreds of leaves)."""
    by = {}
    # light between the leaves (branched sprays): those underneath and further in are darker, no two quite alike. Without it a
    # spray a hundred pixels wide or less is one flat patch of green
    r_ = random.Random(NAME + "shade"); zs = sorted(p[4][2] for _, p in cards); n_ = max(1, len(zs) - 1)
    for li, p in cards:
        s_ = 1.0
        if "drawn_m" in SP["spray"]:
            W = SP["spray"]["drawn_m"]; out_ = min(1, math.hypot(p[4][0], p[4][1] - 0.3 * W) / (0.5 * W))
            s_ = (0.45 + 0.65 * bisect.bisect_left(zs, p[4][2]) / n_) * (0.72 + 0.34 * out_) * r_.uniform(0.82, 1.18)
        by.setdefault(li, []).append((p, s_))
    for li, ps in by.items():
        # 4 triangles around the folded midrib point; UV: stem at the bottom centre of the leaf image
        V, F, U, S_ = [], [], [], []
        for p, s_ in ps:
            S_ += [s_] * 5
            o = len(V); V += p; U += [(0, 0), (1, 0), (1, 1), (0, 1), (0.5, 0.5)]
            F += [(o, o + 1, o + 4), (o + 1, o + 2, o + 4), (o + 2, o + 3, o + 4), (o + 3, o, o + 4)]
        mesh_obj(f"leaf{li}", V, F, U, leaf_material(li, mode), S_)
    V, F = [], []
    V2, F2 = [], []
    for a, b, r in twigs:
        d = v_norm(v_add(b, v_mul(a, -1)))
        side = v_norm(v_cross(d, (0, 0, 1)))
        up = v_cross(side, d)
        W_, F_ = (V, F) if r > 0 else (V2, F2)               # r < 0: green cords (redcedar)
        o = len(W_); r = abs(r)
        for p in (a, b):
            for j in range(6):
                t = j / 6 * 2 * math.pi
                W_.append(v_add(p, v_add(v_mul(side, r * math.cos(t)), v_mul(up, r * math.sin(t)))))
        F_ += [(o + j, o + (j + 1) % 6, o + 6 + (j + 1) % 6, o + 6 + j) for j in range(6)]
    if V:
        mesh_obj("wood", V, F, [(0, 0)] * len(V), twig_material(mode))
    if V2:
        mesh_obj("cords", V2, F2, [(0, 0)] * len(V2), twig_material(mode, (0.045, 0.085, 0.030, 1)))


def clear():
    for o in list(scene.collection.objects):
        if o.name != "cam":
            bpy.data.objects.remove(o)


cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
scene.collection.objects.link(cam)
cam.data.type = "ORTHO"
scene.camera = cam
meta = []
for k in range(N_SPRAYS):
    rng = random.Random(f"{NAME}-{k}")
    branched = "drawn_m" in SP["spray"]
    cards, twigs = (build_branched if branched else build_spray)(rng, k)
    xs = [p[0] for _, ps in cards for p in ps]; ys = [p[1] for _, ps in cards for p in ps]
    margin = 0.01
    size = 0 if branched else max(2 * max(abs(min(xs)), abs(max(xs))), max(ys) + margin) + 2 * margin
    if branched:
        size = SP["spray"]["drawn_m"]
    cam.data.ortho_scale = size
    cam.location = (0, size / 2 - margin, 5)                # base (0,0) sits `margin` above the tile's bottom edge
    cam.rotation_euler = (0, 0, 0)
    if BARE:                                                # same framing, so the card on the tree stays as it is
        tr = random.Random(f"{NAME}-{k}-bare")
        for li, ps in cards:
            a = v_mul(v_add(ps[0], ps[1]), 0.5); d = v_add(ps[4], v_mul(a, -1))
            ln = math.sqrt(sum(c * c for c in d)) or 1
            if branched and tr.random() < 0.55:             # (most leaves sat straight on the twig)
                continue
            t = tr.uniform(0.012, 0.035) if branched else tr.uniform(0.035, 0.09)
            b = v_add(a, v_mul(d, t / ln))
            twigs.append((a, b, 0.0011 if branched else 0.0016))
            if not branched and tr.random() < 0.5:                           # forked
                q = tr.choice((-1, 1)) * 0.6; e = (d[0] * math.cos(q) - d[1] * math.sin(q), d[0] * math.sin(q) + d[1] * math.cos(q), d[2])
                m_ = v_add(a, v_mul(d, 0.4 * t / ln)); twigs.append((m_, v_add(m_, v_mul(e, 0.7 * t / ln)), 0.0013))
        cards = []
    for mode in ("albedo", "normal"):
        clear()
        make_objects(cards, twigs, mode)
        scene.view_settings.view_transform = "Standard" if mode == "albedo" else "Raw"
        scene.render.filepath = os.path.join(B, f"spray_{k}{'_bare' if BARE else ''}{'' if mode == 'albedo' else '_n'}.png")
        bpy.ops.render.render(write_still=True)
    meta.append({"size_m": size, "base_v": margin / size, "leaves": len(cards)})
    print(f"spray {k}: {len(cards)} leaves, tile {size:.2f} m")
if not BARE:
    json.dump({"sprays": meta}, open(os.path.join(B, "sprays.json"), "w"), indent=1)
