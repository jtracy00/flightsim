# Tree library review: every variant in public/assets/trees/trees.json (LOD1 mesh, leaf/bark atlas, species
# tint) lined up beside a 1.8 m figure, rendered side-on and from above in EEVEE (Cycles takes many minutes
# on thousands of alpha-tested leaf cards).
# Usage: blender -b -P tools/blender/tree_review.py -- [out_dir]   (default renders/)
import bpy, json, math, os, sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
ASSETS = os.path.join(ROOT, "public", "assets", "trees")
argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
OUT = argv[0] if argv else os.path.join(ROOT, "renders")
# linear tints (prep_web medians for knhk_hero), as the sim applies them to the foliage half of the atlas
TINT = {"deciduous": (0.336, 0.486, 0.332), "deciduous_open": (0.336, 0.486, 0.332),
        "evergreen": (0.16, 0.268, 0.215), "shrub": (0.39, 0.56, 0.385)}
LEAF_GAIN = 1.6

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.engine = "BLENDER_EEVEE"
scene.eevee.taa_render_samples = 32
try:
    scene.eevee.use_shadows = True
    scene.eevee.use_raytracing = True
except AttributeError:
    pass
scene.view_settings.view_transform = "AgX"
world = bpy.data.worlds.new("sky")
scene.world = world
world.use_nodes = True
world.node_tree.nodes["Background"].inputs["Color"].default_value = (0.55, 0.65, 0.8, 1)
world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.9
sun = bpy.data.objects.new("sun", bpy.data.lights.new("sun", "SUN"))
sun.data.energy = 4.0
sun.data.angle = math.radians(0.6)
sun.rotation_euler = (math.radians(40), 0, math.radians(35))
scene.collection.objects.link(sun)


def material(name, atlas, tint):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = bpy.data.images.load(os.path.join(ASSETS, atlas + ".png"), check_existing=True)
    uv = nt.nodes.new("ShaderNodeTexCoord")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    lt = nt.nodes.new("ShaderNodeMath"); lt.operation = "LESS_THAN"; lt.inputs[1].default_value = 0.5
    mul = nt.nodes.new("ShaderNodeMix"); mul.data_type = "RGBA"; mul.blend_type = "MULTIPLY"
    mul.inputs["Factor"].default_value = 1.0
    mul.inputs[7].default_value = (*[c * LEAF_GAIN for c in tint], 1)
    pick = nt.nodes.new("ShaderNodeMix"); pick.data_type = "RGBA"
    nt.links.new(uv.outputs["UV"], sep.inputs[0])
    nt.links.new(sep.outputs["X"], lt.inputs[0])
    nt.links.new(tex.outputs["Color"], mul.inputs[6])
    nt.links.new(lt.outputs[0], pick.inputs["Factor"])
    nt.links.new(tex.outputs["Color"], pick.inputs[6])     # bark (right half): untinted
    nt.links.new(mul.outputs[2], pick.inputs[7])           # foliage (left half): species tint
    nt.links.new(pick.outputs[2], bsdf.inputs["Base Color"])
    nt.links.new(tex.outputs["Alpha"], bsdf.inputs["Alpha"])
    bsdf.inputs["Roughness"].default_value = 0.55
    if hasattr(m, "surface_render_method"):
        m.surface_render_method = "DITHERED"
    else:
        m.blend_method = "CLIP"
    bsdf.inputs["Subsurface Weight"].default_value = 0.0
    if "Transmission Weight" in bsdf.inputs:
        bsdf.inputs["Transmission Weight"].default_value = 0.0
    return m


meta = json.load(open(os.path.join(ASSETS, "trees.json")))
names = sorted(meta, key=lambda n: (meta[n]["kind"] != "shrub", meta[n]["height_m"]))
x = 0.0
for n in names:
    v = meta[n]
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=os.path.join(ASSETS, v["lods"][0]))
    new = [o for o in bpy.data.objects if o not in before]
    r = v["crown_radius_m"]
    x += r
    mat = material(n, v["atlas"], TINT.get(v["kind"], TINT["deciduous"]))
    for o in new:
        if o.type == "MESH":
            o.data.materials.clear()
            o.data.materials.append(mat)
        if o.parent is None:
            o.location.x += x
    x += r + 1.5

# 1.8 m figure and ground
bpy.ops.mesh.primitive_cylinder_add(radius=0.25, depth=1.8, location=(-1.5, 0, 0.9))
bpy.ops.mesh.primitive_plane_add(size=1, location=(x / 2, 0, 0))
g = bpy.context.object
g.scale = (x + 20, 60, 1)
gm = bpy.data.materials.new("ground"); gm.use_nodes = True
gm.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.12, 0.13, 0.08, 1)
g.data.materials.append(gm)

os.makedirs(OUT, exist_ok=True)
for view in ("side", "top"):
    cam = bpy.data.objects.new(view, bpy.data.cameras.new(view))
    scene.collection.objects.link(cam)
    cam.data.type = "ORTHO"
    cam.data.ortho_scale = x + 6
    if view == "side":
        cam.location = (x / 2 - 2, -120, 13)
        cam.rotation_euler = (math.radians(90), 0, 0)
        scene.render.resolution_x, scene.render.resolution_y = 2400, int(2400 * 36 / (x + 6))
    else:
        cam.location = (x / 2 - 2, 0, 100)
        cam.rotation_euler = (0, 0, 0)
        scene.render.resolution_x, scene.render.resolution_y = 2400, int(2400 * 22 / (x + 6))
    scene.camera = cam
    scene.render.filepath = os.path.join(OUT, f"trees_{view}.png")
    bpy.ops.render.render(write_still=True)
    print("wrote", scene.render.filepath)
print("order:", names)
