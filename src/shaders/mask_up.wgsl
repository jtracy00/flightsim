// Material weights stored at 1.25 m (level 11, region format v2) upsampled onto a finer colour page, guided by
// its own 0.3 m colour (joint bilateral upsampling): each output texel blends the coarse texels around it,
// weighted by distance (tent) and by how close each coarse texel's average colour (the colour page's mip at the
// coarse spacing) is to the texel's own colour. Material edges then follow the photo's edges, not the 1.25 m grid.
struct U { layer: u32, sx: u32, sy: u32, lg: u32 }   // page layer; child tile's place in the coarse tile (x, y from
                                                    // north), log2 of the resolution ratio (1 for L12, 2 for L13)
@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var coarse: texture_2d<f32>;
@group(0) @binding(2) var col: texture_2d<f32>;      // the tile's own colour, padded, with mips
@group(0) @binding(3) var smp: sampler;
@group(0) @binding(4) var outM: texture_storage_2d<rgba8unorm, write>;

const N: f32 = 258.0;       // tile side (256 cells + one-texel apron each side)
const PN: f32 = 260.0;      // page side (padded to whole compression blocks)
const SIGMA: f32 = 0.06;    // colour distance scale, in sqrt(linear) units (~sRGB)

fn enc(c: vec3f) -> vec3f { return sqrt(max(c, vec3f(0.0))); }

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= 260u || id.y >= 260u) { return; }
  let px = min(id.xy, vec2u(257u));
  let R = f32(1u << u.lg);
  let off = vec2f(f32(u.sx), f32(u.sy)) * 256.0;
  let p = vec2f(px) + 0.5;                         // child page coordinate (texel k's centre at k + 0.5)
  let uc = 1.0 + (off + p - 1.0) / R;                 // the same point in the coarse tile's coordinates
  let g = enc(textureLoad(col, vec2i(px), 0).rgb);
  let base = floor(uc - 0.5);
  var acc = vec4f(0.0);
  var ws = 0.0;
  for (var dy = -1; dy <= 2; dy++) {
    for (var dx = -1; dx <= 2; dx++) {
      let q = base + vec2f(f32(dx), f32(dy));
      let qc = q + 0.5;
      let t = max(vec2f(0.0), vec2f(1.5) - abs(qc - uc));      // tent, radius 1.5 coarse texels
      let wd = t.x * t.y;
      if (wd <= 0.0) { continue; }
      let m = textureLoad(coarse, clamp(vec2i(q), vec2i(0), vec2i(257)), 0);
      let cp = 1.0 + (qc - 1.0) * R - off;                     // coarse texel centre in child page coordinates
      let gl = enc(textureSampleLevel(col, smp, cp / PN, f32(u.lg)).rgb);
      let dg = g - gl;
      let w = wd * exp(-dot(dg, dg) / (2.0 * SIGMA * SIGMA));
      acc += m * w;
      ws += w;
    }
  }
  var o = textureSampleLevel(coarse, smp, uc / N, 0.0);        // plain bilinear where no neighbour matches
  if (ws > 1e-4) { o = acc / ws; }
  textureStore(outM, vec2i(id.xy), o);
}
