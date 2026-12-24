// GPU culling + LOD selection for every tree instance, once per pass (camera + 3 shadow cascades).
// Writes per (variant, mesh lod) instance lists plus one impostor list for all variants, and bumps the
// matching drawIndexedIndirect instance counts. A full mesh list (streamed pools cap them) drops the tree
// to its impostor.

struct CullP {
  planes: array<vec4f, 8>,   // camera-relative frustum planes (unused ones zero)
  camPos: vec4f,             // main camera (LOD is always judged from the viewer); w: min shadow-caster radius
  lod: vec4f,                // screen-size thresholds: lod0, lod1, cull; w = tan(half fov y)
  info: vec4u,               // total instances, pass index, isShadow, variants
  info2: vec4u,              // visible-list stride per pass, draws per pass, how bare the broadleaf trees are (0-1000)
  fade: vec4f,               // streamed pools: thin out by the instance's random between these distances (m); zw: near set gives way to the far set between these
};
struct VarInfo { crown: vec4f, radii: vec4f, info: vec4f, sea: vec4f };

const BARE_LOD: f32 = 0.47;
@group(0) @binding(0) var<uniform> C: CullP;
@group(0) @binding(1) var<storage, read> inst: array<vec4f>;
@group(0) @binding(2) var<storage, read> vars: array<VarInfo>;
@group(0) @binding(3) var<storage, read_write> visible: array<u32>;
@group(0) @binding(4) var<storage, read_write> args: array<atomic<u32>>;
@group(0) @binding(5) var<storage, read> meshBase: array<u32>;   // [2 nv] list offsets, then [2 nv] caps
// one (first, end) instance range per workgroup: only the pool's filled slots whose bounds touch this pass's
// frustum (Trees.ranges), so empty capacity and off-frustum tiles cost nothing
@group(0) @binding(6) var<storage, read> chunks: array<vec2u>;

@compute @workgroup_size(128)
fn cull(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  let ch = chunks[wg.x];
  let farSet = (ch.x >> 31u) == 1u;
  let i = (ch.x & 0x7fffffffu) + li;
  let total = C.info.x;
  if (i >= (ch.y & 0xffffffu) || i >= total) { return; }
  let a = inst[i * 3u];
  let b = inst[i * 3u + 1u];
  if (b.x <= 0.0) { return; }   // empty pool entry
  let v = u32(b.z);
  let vi = vars[v];
  // bounding sphere: bake centre (z = height/2) scaled by the instance
  let centre = vec3f(a.xy, a.z + vi.info.x * b.y);
  let R = vi.crown.w * max(b.x, b.y);
  let cw = inst[i * 3u + 2u].w;   // crown stretch (trees.wgsl aniso): the frustum sphere holds the longer axis;
  let Rb = R * select(1.0, max(cw, 1.0 / cw), cw > 0.0);   // LOD keeps the unstretched size (same area)
  let rel = centre - C.camPos.xyz;
  if (R < C.camPos.w) { return; }
  for (var k = 0u; k < 8u; k++) {
    let p = C.planes[k];
    if (dot(p.xyz, p.xyz) > 0.0 && dot(p.xyz, rel) + p.w < -Rb) { return; }
  }
  let dist = max(length(centre - C.camPos.xyz), 1.0);
  if (C.fade.y > 0.0 && b.w > 1.0 - smoothstep(C.fade.x, C.fade.y, dist)) { return; }
  // the near and the far set of a tile share each tree's random number, so a tree in both is drawn exactly once at every
  // distance, and the near set's extra trees go one at a time instead of a tile at a time
  if (C.fade.w > 0.0) {
    let k = (1.0 - smoothstep(C.fade.z, C.fade.w, dist)) * f32(ch.y >> 24u) / 255.0;
    if ((b.w < k) == farSet) { return; }
  }
  let ss = R / (dist * C.lod.w);
  if (ss < C.lod.z) { return; }
  var lod = 2u;
  // bare crowns hide nothing behind them and cost the most as meshes, and their twigs read the same on a card: they turn
  // to cards sooner (Phase 19: Pax woods 52 -> 45 ms)
  let near1 = C.lod.y * select(1.0, 1.0 + BARE_LOD * f32(C.info2.z) / 1000.0, vi.sea.x > 0.5);
  if (ss > max(C.lod.x, near1)) { lod = 0u; } else if (ss > near1) { lod = 1u; }
  // shadows: only the nearest trees cast with a mesh; the rest cast with their impostor card
  if (C.info.z == 1u) { lod = select(2u, 1u, lod == 0u); }
  let nv = C.info.w;
  let first = C.info.y * C.info2.y;   // this pass's first draw
  let base = C.info.y * C.info2.x;    // this pass's first visible entry
  if (lod < 2u) {
    let k = v * 2u + lod;
    let slot = atomicAdd(&args[(first + k) * 5u + 1u], 1u);
    if (slot < meshBase[2u * nv + k]) {
      visible[base + meshBase[k] + slot] = i;
      return;
    }
    atomicSub(&args[(first + k) * 5u + 1u], 1u);
  }
  let slot = atomicAdd(&args[(first + 2u * nv) * 5u + 1u], 1u);
  visible[base + slot] = i;
}
