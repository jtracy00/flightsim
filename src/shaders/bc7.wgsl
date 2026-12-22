// BC7 encoder, mode 6 (one RGBA line per 4 x 4 block, 7+1-bit ends, 16 steps), one invocation per block. Fast enough to run
// on each terrain page as it streams in: principal axis by power iteration, then one least-squares refit of the ends.
struct U { bw: u32, bh: u32, stride: u32, offset: u32 }   // blocks per row, rows; row stride and start in the output (16-byte blocks)
@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var src: texture_2d<f32>;           // one mip level, read as stored (no sRGB decode)
@group(0) @binding(2) var<storage, read_write> dst: array<vec4u>;

const W = array<f32, 16>(0.0, 4.0, 9.0, 13.0, 17.0, 21.0, 26.0, 30.0, 34.0, 38.0, 43.0, 47.0, 51.0, 55.0, 60.0, 64.0);

// an end quantised to 7 bits a channel plus one shared low bit: (value 0-127 per channel, low bit)
fn quant(e: vec4f) -> array<vec4u, 2> {
  let q0 = clamp(round(e * 0.5), vec4f(0.0), vec4f(127.0));
  let q1 = clamp(round((e - 1.0) * 0.5), vec4f(0.0), vec4f(127.0));
  let d0 = q0 * 2.0 - e; let d1 = q1 * 2.0 + 1.0 - e;
  let one = dot(d1, d1) < dot(d0, d0);
  return array<vec4u, 2>(vec4u(select(q0, q1, one)), vec4u(select(0u, 1u, one)));
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= u.bw || id.y >= u.bh) { return; }
  let last = vec2i(textureDimensions(src)) - 1;
  var px: array<vec4f, 16>;
  var mean = vec4f(0.0);
  var lo = vec4f(255.0); var hi = vec4f(0.0);
  for (var k = 0; k < 16; k++) {
    let c = textureLoad(src, min(vec2i(id.xy) * 4 + vec2i(k & 3, k >> 2), last), 0) * 255.0;
    px[k] = c; mean += c / 16.0; lo = min(lo, c); hi = max(hi, c);
  }
  var axis = hi - lo;
  var e0 = mean; var e1 = mean;
  if (dot(axis, axis) > 0.25) {
    var m0 = vec4f(0.0); var m1 = vec4f(0.0); var m2 = vec4f(0.0); var m3 = vec4f(0.0);
    for (var k = 0; k < 16; k++) { let d = px[k] - mean; m0 += d * d.x; m1 += d * d.y; m2 += d * d.z; m3 += d * d.w; }
    // the bounding box's diagonal has the wrong signs where channels run against each other: start from the covariance row
    // of the widest channel
    let v = vec4f(m0.x, m1.y, m2.z, m3.w);
    axis = m0;
    if (v.y > v.x) { axis = m1; }
    if (v.z > max(v.x, v.y)) { axis = m2; }
    if (v.w > max(max(v.x, v.y), v.z)) { axis = m3; }
    for (var it = 0; it < 6; it++) {
      let l = max(max(abs(axis.x), abs(axis.y)), max(abs(axis.z), abs(axis.w)));
      axis /= max(l, 1e-6);
      axis = vec4f(dot(m0, axis), dot(m1, axis), dot(m2, axis), dot(m3, axis));
    }
    axis /= max(length(axis), 1e-6);
    var a = 1e9; var b = -1e9;
    for (var k = 0; k < 16; k++) { let t = dot(px[k] - mean, axis); a = min(a, t); b = max(b, t); }
    e0 = clamp(mean + axis * a, vec4f(0.0), vec4f(255.0));
    e1 = clamp(mean + axis * b, vec4f(0.0), vec4f(255.0));
    // refit: ends that minimise the squared error for the steps the texels just fell on
    let d = e1 - e0;
    let dd = max(dot(d, d), 1e-6);
    var aa = 0.0; var ab = 0.0; var bb = 0.0; var xa = vec4f(0.0); var xb = vec4f(0.0);
    for (var k = 0; k < 16; k++) {
      let w = W[u32(clamp(round(dot(px[k] - e0, d) / dd * 15.0), 0.0, 15.0))] / 64.0;
      let v0 = 1.0 - w;
      aa += v0 * v0; ab += v0 * w; bb += w * w; xa += px[k] * v0; xb += px[k] * w;
    }
    let det = aa * bb - ab * ab;
    if (det > 1e-3) {
      e0 = clamp((xa * bb - xb * ab) / det, vec4f(0.0), vec4f(255.0));
      e1 = clamp((xb * aa - xa * ab) / det, vec4f(0.0), vec4f(255.0));
    }
  }
  var q0 = quant(e0); var q1 = quant(e1);
  var c0 = vec4f(q0[0] * 2u + q0[1]); var c1 = vec4f(q1[0] * 2u + q1[1]);
  var idx: array<u32, 16>;
  let d = c1 - c0;
  let dd = dot(d, d);
  for (var k = 0; k < 16; k++) { idx[k] = select(0u, u32(clamp(round(dot(px[k] - c0, d) / max(dd, 1e-6) * 15.0), 0.0, 15.0)), dd > 0.0); }
  // the first texel's top index bit is implied 0: swap the ends if it isn't
  if (idx[0] > 7u) {
    let t = q0; q0 = q1; q1 = t;
    for (var k = 0; k < 16; k++) { idx[k] = 15u - idx[k]; }
  }
  let a = q0[0]; let b = q1[0];
  var o = vec4u(0u);
  o.x = 64u | (a.x << 7u) | (b.x << 14u) | (a.y << 21u) | (b.y << 28u);
  o.y = (b.y >> 4u) | (a.z << 3u) | (b.z << 10u) | (a.w << 17u) | (b.w << 24u) | (q0[1].x << 31u);
  o.z = q1[1].x | (idx[0] << 1u);
  for (var k = 1u; k < 8u; k++) { o.z |= idx[k] << (k * 4u); }
  for (var k = 8u; k < 16u; k++) { o.w |= idx[k] << ((k - 8u) * 4u); }
  dst[u.offset + id.y * u.stride + id.x] = o;
}
