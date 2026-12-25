// The sky's water (WORKPLAN 13.8, Phase 16): a low deck that can be heaps, towers, a broken or closed sheet or
// thunderstorms; a rippled mid-level layer; ice cloud; and under them rain, snow, fog and the haze the clouds shade
// (sunbeams). Marched at half the screen's resolution, a quarter of its rays a frame, up to what stands in front, averaged over frames.
// Prepended: frame.wgsl, atmo_common.wgsl. What the sky holds: F.wx (frame.wgsl, src/weather.ts).
@group(0) @binding(0) var<uniform> F: Frame;
@group(0) @binding(1) var depthTex: texture_depth_multisampled_2d;
@group(0) @binding(2) var transLUT: texture_2d<f32>;
@group(0) @binding(3) var smp: sampler;
@group(0) @binding(4) var noiseT: texture_3d<f32>;
@group(0) @binding(5) var rep: sampler;
@group(0) @binding(6) var apLUT: texture_3d<f32>;
@group(0) @binding(7) var apTLUT: texture_3d<f32>;
struct Atmo { skyAmbient: vec4f, groundAmbient: vec4f, clear: vec4f };
@group(0) @binding(8) var<storage, read> atmo: Atmo;
@group(0) @binding(9) var outC: texture_storage_2d<rgba16float, write>;    // light (premultiplied), transmittance
@group(0) @binding(10) var outD: texture_storage_2d<rg32float, write>;     // distance the ray was allowed, m; distance of what it met
@group(0) @binding(11) var outS: texture_storage_2d<rgba16float, write>;   // shadow map; weather map
@group(0) @binding(12) var outN: texture_storage_3d<rgba16float, write>;
struct Prev { vp: mat4x4f, cam: vec3f, frame: f32, keep: f32 };            // last frame's view (camera-relative), its number
@group(0) @binding(13) var<uniform> Q: Prev;
@group(0) @binding(14) var histC: texture_2d<f32>;
@group(0) @binding(15) var histD: texture_2d<f32>;
@group(0) @binding(16) var mapT: texture_2d<f32>;      // where clouds stand: column top, slope factor, rain
@group(0) @binding(17) var shadeT: texture_2d<f32>;    // sunlight on the base plane
@group(0) @binding(18) var skyLUT: texture_2d<f32>;
@group(0) @binding(21) var glowT: texture_2d<f32>;     // the towns' light (night.ts)
fn townLight(p: vec2f, up: f32) -> vec3f {             // on a cloud's underside, up m over its base
  let H = F.wx[6].w;
  if (H <= 0.0 || F.wx[4].w <= 0.0) { return vec3f(0.0); }
  let q = p / (2.0 * H) * vec2f(1.0, -1.0) + 0.5;
  let g = textureSampleLevel(glowT, smp, q, 0.0).rg;
  return vec3f(1.0, 0.74, 0.45) * (0.6 * g.r + 0.4 * g.g) * 0.017 * exp(-max(up, 0.0) / 350.0) * F.wx[4].w;
}

const PER = 49152.0;            // m; the pattern repeats (render_common.wgsl cloudShade and weather.ts must match)
const EXT = 0.050;              // extinction of the densest cloud, 1/m
const RE = 6371000.0;
fn gnd() -> f32 { return F.cascadeTexel.w; }
fn cBase() -> f32 { return F.wx[0].x; }        // over the ground
fn cTop() -> f32 { return F.wx[0].y; }
fn drift() -> vec2f { return F.wx[4].xy * F.time; }

// ---------------------------------------------------------------- noise volume, periodic
fn hash3(p: vec3i, f: i32) -> vec3f {
  let q = vec3u((p % f + f) % f);
  var v = q * 1664525u + 1013904223u;
  v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y;
  v = v ^ (v >> vec3u(16u));
  v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y;
  return vec3f(v & vec3u(0xffffu)) / 65535.0;
}
fn worley(p: vec3f, f: i32) -> f32 {
  let x = p * f32(f); let c = vec3i(floor(x)); let r = fract(x);
  var d = 1.0;
  for (var k = -1; k <= 1; k++) { for (var j = -1; j <= 1; j++) { for (var i = -1; i <= 1; i++) {
    let o = vec3i(i, j, k);
    let v = vec3f(o) + hash3(c + o, f) - r;
    d = min(d, dot(v, v));
  } } }
  return 1.0 - sqrt(d);
}
fn perlin(p: vec3f, f: i32) -> f32 {
  let x = p * f32(f); let c = vec3i(floor(x)); let r = fract(x);
  let u = r * r * r * (r * (r * 6.0 - 15.0) + 10.0);
  var s = 0.0;
  for (var n = 0; n < 8; n++) {
    let o = vec3i(n & 1, (n >> 1) & 1, (n >> 2) & 1);
    let g = hash3(c + o, f) * 2.0 - 1.0;
    let w = mix(1.0 - u, u, vec3f(o));
    s += w.x * w.y * w.z * dot(g, r - vec3f(o));
  }
  return s;
}
// r: round heads with creases between them (1 on a crown, 0 in a crease), g: rolling field alone, b: billows, a: small billows
@compute @workgroup_size(4, 4, 4) fn noise(@builtin(global_invocation_id) id: vec3u) {
  let p = (vec3f(id) + 0.5) / vec3f(textureDimensions(outN));
  var pf = 0.0; var a = 1.0; var f = 4;
  for (var k = 0; k < 4; k++) { pf += a * perlin(p, f); a *= 0.5; f *= 2; }
  pf = saturate(pf * 0.62 + 0.5);
  let w1 = worley(p, 5); let w2 = worley(p, 11); let w3 = worley(p, 23);
  let wf = w1 * 0.60 + w2 * 0.27 + w3 * 0.13;
  let hd = 1.0 - worley(p + vec3f(0.31, 0.17, 0.73), 6);
  textureStore(outN, id, vec4f(1.0 - hd * hd, pf, wf, w2 * 0.55 + w3 * 0.45));
}
// half-size copies: far off, where neighbouring rays are many texels apart, the volume's own detail is only noise (and slow)
@group(0) @binding(19) var finer: texture_3d<f32>;
@compute @workgroup_size(4, 4, 4) fn halve(@builtin(global_invocation_id) id: vec3u) {
  var s = vec4f(0.0);
  for (var k = 0u; k < 8u; k++) { s += textureLoad(finer, id * 2u + vec3u(k & 1u, (k >> 1u) & 1u, k >> 2u), 0); }
  textureStore(outN, id, s / 8.0);
}
var<private> foot: f32 = 0.0;      // metres between neighbouring rays at the sample
fn n3(p: vec3f) -> vec4f { return textureSampleLevel(noiseT, rep, p, 0.0); }
fn nz(p: vec3f, tile: f32) -> vec4f { return textureSampleLevel(noiseT, rep, p, log2(max(foot * 128.0 / tile, 1.0))); }

// ---------------------------------------------------------------- where clouds stand (one period, time 0)
const CELLS = 2;
fn stormCell(c: vec2i) -> vec3f {      // centre (m) and radius; weather.ts stormCell
  let h = hash3(vec3i(c, 5), CELLS); let S = PER / f32(CELLS);
  return vec3f((vec2f(c) + 0.25 + 0.5 * h.xy) * S, 3000.0 + 2600.0 * h.z);
}
// round mounds on a jittered grid, each its own size: 1 on a crown, 0 at a mean mound's rim, below 0 between
fn mounds(xy: vec2f, L: f32, seed: i32) -> f32 {
  let n = i32(round(PER / L)); let x = xy / L; let c = vec2i(floor(x)); let r = fract(x);
  var b = -2.0;
  for (var j = -1; j <= 1; j++) { for (var i = -1; i <= 1; i++) {
    let o = vec2i(i, j); let h = hash3(vec3i(c + o, seed), n);
    let v = vec2f(o) + 0.15 + 0.7 * h.xy - r;
    b = max(b, 1.0 - dot(v, v) / (0.10 + 0.32 * h.z * h.z));
  } }
  return b;
}
// A thunderstorm in metres to its wall (> 0 inside). A height map cannot hold a wall that stands upright or leans out, so
// each storm is built of columns with round tops: the main one, a flanking line of younger and lower ones on its
// upwind side, the smooth bell the low air is drawn up through, and the anvil. Its shape does not hang on the weather, so it is
// worked out once into a volume. x: distance, y: 1 where the bell is the wall, z: distance to the anvil's lens, w: half its thickness here
fn column(l: vec2f, y: f32, R: f32, H: f32) -> f32 { return R - length(vec3f(l, max(y - (H - R), 0.0))); }
const SD = 10550.0;             // a storm's height, m
const SLOW = -500.0;            // the volume's lowest and highest level over the base
const SHIGH = 11500.0;
fn stormAt(q: vec3f, y: f32) -> vec4f {
  let D = SD; let S = PER / f32(CELLS);
  let wd = vec2f(0.832, 0.555); let fl = normalize(-wd + 0.75 * vec2f(wd.y, -wd.x));
  let c0 = vec2i(floor(q.xy / S - 0.5));
  var o = vec4f(-3.0e4, 0.0, -3.0e4, 0.0); var bu = vec2f(9.0, 0.0); var rings = 0.0;
  for (var n = 0; n < 4; n++) {
    let k = c0 + vec2i(n & 1, n >> 1); let m = ((k % CELLS) + CELLS) % CELLS;
    let c = stormCell(m); let r = c.z;
    var l = q.xy - c.xy - vec2f(k - m) * S;
    let away = length(l) - 2.0 * r;
    // the anvil: a lens under the tropopause, blown downwind, its rim lobed and drawn into fibres
    let a = l - wd * r * 1.1;
    let rim = (nz(vec3f(q.xy / 24576.0, 0.21), 24576.0).g - 0.5) * 0.7 + (nz(vec3f(q.xy / 7022.0, 0.43), 7022.0).g - 0.5) * 0.35;
    let af = 1.0 - length(vec2f(dot(a, wd) / 2.5, dot(a, vec2f(-wd.y, wd.x)) / 1.75)) / r - rim;
    let hw = 0.13 * D * sqrt(max(af, 0.0)); let mid = 0.89 * D;
    let v0 = abs(y - mid) - hw; o.w = max(o.w, hw);
    o.z = max(o.z, select(-length(vec2f(af * r * 1.5, max(abs(y - mid), 0.0))), -v0, af > 0.0));
    if (away > 1200.0) { o.x = max(o.x, -away); continue; }
    // walls bulge and lean by height
    if (bu.x > 8.0) {
      bu = nz(q / 12288.0 + 0.17, 12288.0).gb - vec2f(0.5, 0.45);
      if (y < 3500.0) { rings = (nz(vec3f(q.xy / 16384.0, (y + dot(l, wd.yx) * 0.10) / 1500.0), 1500.0).g - 0.5) * 700.0 * smoothstep(3500.0, 1800.0, y); }
    }
    l += bu * 0.75 * r * smoothstep(0.0, 2500.0, y);
    l -= wd * 0.10 * y;
    let hv = hash3(vec3i(m, 9), CELLS);
    var t = column(l, y, r * (0.60 + 0.35 * smoothstep(0.55 * D, 0.95 * D, y)), D * 0.98);
    t = smax(t, column(l - fl * r * 0.62, y, r * 0.42, D * (0.60 + 0.12 * hv.x)), 500.0);
    t = smax(t, column(l - fl * r * 1.05 + wd.yx * r * 0.2 * (hv.y - 0.5), y, r * 0.34, D * (0.38 + 0.10 * hv.y)), 400.0);
    t = smax(t, column(l - fl * r * 1.42, y, r * 0.26, D * (0.23 + 0.07 * hv.z)), 300.0);
    let e = 0.78 * exp(-max(y, 0.0) / 1300.0);
    let bell = (r * (0.52 + e) - length(l) + rings) / sqrt(1.0 + pow(e * r / 1300.0, 2.0)) - max(y - 4500.0, 0.0);
    let v = smax(t, bell, 500.0);
    if (v > o.x) { o.x = v; o.y = smoothstep(-200.0, 300.0, bell - t) * smoothstep(3200.0, 1800.0, y); }
  }
  return o;
}
@group(0) @binding(20) var stormT: texture_3d<f32>;
@compute @workgroup_size(4, 4, 4) fn storms(@builtin(global_invocation_id) id: vec3u) {
  let p = (vec3f(id) + 0.5) / vec3f(textureDimensions(outN)); let y = mix(SLOW, SHIGH, p.z);
  let v = stormAt(vec3f(p.xy * PER, y), y);
  textureStore(outN, id, vec4f(v.x / 1000.0, v.y, v.z / 1000.0, v.w / 1000.0));
}
var<private> squat: f32 = 1.0;     // how many times lower than its shape the storms round the sample stand (squatAt, once a step)
// the four shapes come round every PER; a slow field over four of those makes each round of them taller or lower
fn squatAt(xy: vec2f) { if (F.wx[1].x > 0.0) { squat = 1.0 + 0.42 * smoothstep(0.42, 0.62, n3(vec3f((xy - drift()) / (PER * 4.0), 0.87)).g); } }
fn stormVol(xy: vec2f, y0: f32) -> vec4f {
  let y = y0 * mix(1.0, squat, step(0.0, y0));
  let n = f32(textureDimensions(stormT).z); let k = clamp((y - SLOW) / (SHIGH - SLOW), 0.5 / n, 1.0 - 0.5 / n);
  return textureSampleLevel(stormT, rep, vec3f(xy / PER, k), 0.0) * vec4f(1000.0, 1.0, 1000.0, 1000.0);
}
fn smax(a: f32, b: f32, k: f32) -> f32 { let h = max(k - abs(a - b), 0.0) / k; return max(a, b) + h * h * k * 0.25; }
// height of the cloud's top over its base, m; below 0 beside clouds (a rough distance)
fn topAt(xy0: vec2f) -> f32 {
  let D = cTop() - cBase(); let cover = F.wx[0].z; let sheet = F.wx[0].w; let storm = F.wx[1].x;
  let xy = xy0 + (vec2f(n3(vec3f(xy0 / (PER / 4.0), 0.63)).g, n3(vec3f(xy0.yx / (PER / 4.0), 0.29)).g) - 0.5) * 2600.0;
  // where the air rises: clusters and streets
  let cl = (n3(vec3f(xy / (PER / 2.0), 0.31)).g - 0.5) * 1.7 + (n3(vec3f(xy / (PER / 5.0), 0.77)).g - 0.5) * 0.7;
  let u = cl + (min(cover, 1.0) - 0.55) * 1.7;
  var H = -3000.0;
  if (cover > 0.01) {
    let hv = saturate((n3(vec3f(xy / (PER / 3.0), 0.13)).g - 0.5) * 2.4 + 0.55);
    let Dl = mix(D, 0.12 * D, storm);            // the heaps between storms stay low
    H = min(Dl * mix(0.75, 1.5, hv), 4600.0) * (mounds(xy, PER / 10.0, 3) + u * 1.1 - 0.42);
    H = smax(H, min(Dl * 0.8, 1900.0) * (mounds(xy, PER / 20.0, 7) + u * 1.2 - 0.62), 260.0);
    H = smax(H, min(Dl * 0.5, 700.0) * (mounds(xy, PER / 44.0, 11) + u * 1.2 - 0.80), 120.0);
    // turrets on the mounds
    H += min(max(H, 0.0) * 0.30, 420.0) * (mounds(xy, PER / 60.0, 13) * 0.8 - 0.1);
    if (sheet > 0.0) {
      let gap = 5200.0 * (cl + (cover - 0.74) * 1.9 + 0.12 * mounds(xy, PER / 24.0, 5));
      let q = D * (0.74 + 0.9 * (n3(vec3f(xy / (PER / 7.0), 0.47)).g - 0.5) * smoothstep(0.7, 1.0, sheet) + 0.13 * max(mounds(xy, PER / 22.0, 17), -0.6) + 0.07 * max(mounds(xy, PER / 56.0, 19), -0.6));
      H = mix(H, min(gap, q), smoothstep(0.0, 0.8, sheet));
    }
  }
  return H;
}
@compute @workgroup_size(8, 8) fn wmap(@builtin(global_invocation_id) id: vec3u) {
  let xy = (vec2f(id.xy) + 0.5) / f32(textureDimensions(outS).x) * PER;
  let sheet = F.wx[0].w; let storm = F.wx[1].x; let D = cTop() - cBase();
  var H = topAt(xy);
  var g = vec2f(topAt(xy + vec2f(90.0, 0.0)) - H, topAt(xy + vec2f(0.0, 90.0)) - H) / 90.0;
  var rain = F.wx[2].x * sheet * smoothstep(0.30, 0.62, n3(vec3f(xy / (PER / 4.0), 0.55)).g + 0.12) * saturate(H / 400.0);
  if (storm > 0.0) {
    let S = PER / f32(CELLS); let c0 = vec2i(floor(xy / S));
    let wd = F.wx[4].xy / max(length(F.wx[4].xy), 1e-3);
    let wob = (n3(vec3f(xy / (PER / 2.0), 0.21)).g - 0.5) * 1.6 + (n3(vec3f(xy / (PER / 7.0), 0.43)).g - 0.5) * 0.7;
    for (var j = -1; j <= 1; j++) { for (var i = -1; i <= 1; i++) {
      let k = c0 + vec2i(i, j);
      let m = ((k % CELLS) + CELLS) % CELLS;
      let q = stormCell(m); let ctr = q.xy + vec2f(k - m) * S;
      rain = max(rain, F.wx[2].x * smoothstep(0.75, 0.25, length(xy - ctr + wd * q.z * 0.2) / q.z + wob * 0.6) * storm);
    } }
  }
  textureStore(outS, id.xy, vec4f(H / 1000.0, 1.0 / sqrt(1.0 + dot(g, g)), rain, 0.0));
}

// ---------------------------------------------------------------- density of the low deck; z = height over the ground
// The hull is a height field of mounds, read as a distance in metres; round heads of four sizes, each a third of the
// last, are cut into it, so a cloud looks alike from far and near.
// lod 0: all of it (fine: share of the smallest heads), 1: the largest heads, 2: their mean, 3: metres to the hull (> 0 inside)
var<private> above: f32;      // metres of cloud between a sample and its nearest open sky
var<private> icy: f32;        // 1 in an anvil: thin, smooth, walked in long steps
var<private> belly: f32;      // relief of a storm's torn underside, 1 on average
var<private> under: f32;      // 1 in and near a storm's tower
var<private> crease: f32;     // 0 on a crown .. 1 deep between heads, set by lod 0
fn dens(xy: vec2f, z: f32, lod: i32, fine: f32) -> f32 {
  let B = cBase(); let D = cTop() - B; let y = z - B; let h = y / D;
  if (lod != 3 && (h <= -0.05 || h >= 1.15)) { return 0.0; }
  let q = vec3f(xy - drift(), z);
  let sheet = F.wx[0].w; let storm = F.wx[1].x;
  // tall clouds bulge and lean: each height looks the flat map up a little elsewhere
  var mp = q.xy;
  let tall = smoothstep(1500.0, 8000.0, D) * (1.0 - sheet) * (1.0 - storm);
  if (tall > 0.0) {
    let r = q / vec3f(12288.0, 12288.0, 7000.0);
    mp += (vec2f(nz(r + vec3f(0.0, 0.0, 0.17), 3000.0).g, nz(r.yxz + vec3f(0.5, 0.25, 0.61), 3000.0).g) - 0.5) * tall * 4200.0 * smoothstep(0.0, 0.25, h);
  }
  let m = textureSampleLevel(mapT, rep, mp / PER, 0.0);
  // a sheet hangs lower here and there
  var hang = 0.0;
  if (sheet > 0.0) { hang = (nz(vec3f(q.xy / 5200.0, 0.4), 5200.0).g - 0.42) * 420.0 * sheet; }
  var hull = (m.r * 1000.0 - y) * m.g; var bell = 0.0; var sa = -1.0e5; var hw = 0.0; belly = 1.0; under = 0.0;
  if (storm > 0.0) {
    let s = stormVol(q.xy, y); let v = s.x - 9000.0 * (1.0 - storm); sa = s.z - 9000.0 * (1.0 - storm); hw = s.w;
    if (v > hull) { bell = s.y; }
    under = smoothstep(-2500.0, 300.0, v);
    hull = max(hull, v);
    // the underside of a storm hangs low and torn
    let u = nz(vec3f(q.xy / 7000.0, 0.7), 7000.0); 
    let u2 = nz(vec3f((q.xy + (u.gb - 0.5) * 1800.0) / 2100.0, 0.3), 2100.0);
    let tear = (u.g - 0.5) * 1.6 + (u.b - 0.45) * 0.7 + (u2.b - 0.45) * 0.8;
    hang = -storm * smoothstep(0.0, 1500.0, v) * clamp(170.0 + 330.0 * tear, 0.0, 410.0);
    // the thinner places between the tatters let light down
    var u3 = 0.45; if (lod == 0) { let v3 = nz(vec3f((q.xy + u2.gb * 260.0) / 1100.0, 0.8), 1100.0); u3 = v3.b + 0.9 * (v3.a - 0.45); }
    belly = mix(1.0, clamp(0.95 - 2.2 * tear - 2.4 * (u3 - 0.45), 0.15, 2.7), storm * smoothstep(900.0, 0.0, y));
  }
  var sd = min(hull, y - hang);
  above = max(hull, 0.0) * 1.1;
  var ice = 0.0;
  if (sa > -1500.0) {
    ice = smoothstep(-200.0, 500.0, sa - sd);
    above += 0.6 * clamp(0.89 * SD + hw - y * squat, 0.0, 2.0 * hw) * smoothstep(-1500.0, 0.0, sa);
  }
  sd = max(sd, sa);
  let c1 = mix(clamp(D * 0.34, 340.0, 1500.0), 520.0, sheet) * mix(1.0, 0.52, storm);
  if (lod == 3) { return sd + 0.20 * c1; }
  if (sd < -0.20 * c1) { return 0.0; }
  // crowns above, torn wisps below
  let up = smoothstep(0.0, clamp(0.16 * D, 90.0, 420.0), y);
  let am = mix(0.45, 1.0, up) * mix(1.0, 0.85, sheet) * mix(1.0, 0.16, ice) * mix(1.0, 0.62, bell);
  icy = ice;
  let water = mix(mix(0.45, 1.0, saturate(y / 500.0)), 0.20, ice);
  if (lod == 2) { return saturate((sd - 0.03 * c1) / (mix(150.0, 60.0, up) + 500.0 * ice + 0.25 * c1)) * water; }
  let wv = nz(q / 2600.0, 2600.0);
  // some of a cloud is growing and crisp, some is drying out and soft
  let soft = mix(150.0, mix(15.0, 120.0, smoothstep(0.54, 0.74, wv.g)), up) * mix(1.0, 1.2, sheet) + 900.0 * ice;
  let w = q + (wv.gbg - vec3f(0.5, 0.45, 0.5)) * vec3f(1.0, 1.0, 0.6) * c1 * 0.9;
  let e1 = 1.0 - nz(w / (c1 * 6.0), c1 * 6.0).r;
  var cut = e1 * 0.62 * c1;
  if (lod == 0) {
    let c2 = c1 * 0.36; let c3 = c1 * 0.13; let c4 = c1 * 0.047;
    let w2 = w + (wv.brb - 0.5) * c2 * 1.4;
    let e2 = 1.0 - nz(w2 / (c2 * 6.0) + 0.37, c2 * 6.0).r;
    cut += e2 * 0.60 * c2;
    var e3 = 0.42; var e4 = 0.42;
    if (fine > 0.0) {
      let rise = vec3f(0.0, 0.0, F.time * 1.2);
      e3 = mix(e3, 1.0 - nz((w2 - rise) / (c3 * 6.0) + 0.71, c3 * 6.0).r, saturate(fine * 2.0));
      e4 = mix(e4, 1.0 - nz((w2 - rise) / (c4 * 6.0) + 0.13, c4 * 6.0).r, saturate(fine * 2.0 - 1.0));
    }
    cut += e3 * 0.60 * c3 + e4 * 0.60 * c4;
    crease = saturate(e1 * 0.45 + e2 * 0.40 + e3 * 0.25) * am;
  } else { cut += 0.42 * 0.60 * c1 * 0.54; crease = e1 * 0.7 * am; }
  return saturate((sd + mix(0.17, 0.09, storm) * c1 - cut * am) / soft) * water;
}

fn hg(c: f32, g: f32) -> f32 { let k = 1.0 + g * g - 2.0 * g * c; return (1.0 - g * g) / (4.0 * PI * k * sqrt(k)); }
fn sunAt(z: f32) -> vec3f { let r = RG + max(z, 0.0) / 1000.0; return textureSampleLevel(transLUT, smp, transUV(r, F.sunDir.z), 0.0).rgb * risen(r, F.sunDir.z) * F.wx[5].rgb; }
fn skyAt(d: vec3f) -> vec3f {
  return textureSampleLevel(skyLUT, smp, skyViewUV(RG + max(F.camPos.z, 0.0) / 1000.0, d.z, lightViewCos(d, F.sunDir)), 0.0).rgb;
}
// where a ray crosses the shell H m over the ground of a round earth: the near and the far crossing, -1 = none ahead
fn shell(H: f32, z0: f32, dz: f32) -> vec2f {
  let a = (1.0 - dz * dz) / (2.0 * RE) + 1e-12; let c = z0 - H;
  let disc = dz * dz - 4.0 * a * c;
  if (disc < 0.0) { return vec2f(-1.0); }
  let s = sqrt(disc); let q = -0.5 * (dz + select(-s, s, dz >= 0.0));
  let u = q / a; let v = select(c / q, -1.0, abs(q) < 1e-9);
  return vec2f(min(u, v), max(u, v));
}
fn hgt(t: f32, z0: f32, dz: f32) -> f32 { return z0 + dz * t + t * t * (1.0 - dz * dz) / (2.0 * RE); }

// ---------------------------------------------------------------- mid and high layers, thin enough for one sample
fn altoAt(p: vec2f) -> f32 {
  let A = F.wx[1].y; let q = p - drift() * 1.7;
  // rolls crossed by a second set: rows of little cushions, in fields with gaps
  let fld = n3(vec3f(q / 31000.0, 0.42)).g * 0.65 + n3(vec3f(q / 9000.0, 0.18)).b * 0.35;
  let warp = (n3(vec3f(q / 5200.0, 0.66)).rg - 0.5) * 900.0;
  let r = q + warp; let u = vec2f(0.83, 0.55);
  // banks drawn out along the wind, with the little rolls on them
  let c = n3(vec3f(dot(r, u) / 9000.0, dot(r, vec2f(-u.y, u.x)) / 3000.0, 0.35)).b * 0.6 + n3(vec3f(dot(r, u) / 2300.0, dot(r, vec2f(-u.y, u.x)) / 3600.0, 0.35)).b * 0.4;
  let f = n3(vec3f(r / 620.0, 0.9)).a;
  let m = smoothstep(0.62 - 0.30 * A, 0.74 - 0.22 * A, fld);
  return saturate((c * 0.8 + f * 0.25 - 0.36) / 0.46) * m;
}
fn cirrusAt(p: vec2f) -> f32 {
  let A = F.wx[1].z; let q = p - drift() * 3.0;
  let bend = (n3(vec3f(q / 90000.0, 0.7)).gg - 0.5) * vec2f(5000.0, -4000.0);
  let r = q + bend; let u = vec2f(0.94, 0.34);
  let a = vec2f(dot(r, u), dot(r, vec2f(-u.y, u.x)));
  // combed out along the wind aloft: hooks and fibres at three widths
  let f = n3(vec3f(a / vec2f(46000.0, 9000.0), 0.24)).g * 0.5 + n3(vec3f(a / vec2f(21000.0, 2600.0), 0.53)).g * 0.3 + n3(vec3f(a / vec2f(11000.0, 1300.0), 0.81)).g * 0.13 + n3(vec3f(a / vec2f(5200.0, 520.0), 0.37)).g * 0.10;
  let fld = n3(vec3f(q / 60000.0, 0.09)).g;
  return pow(saturate((f + (fld - 0.5) * 0.7 - (0.60 - 0.17 * A)) / 0.46), 1.8) * smoothstep(0.0, 0.3, A);
}

struct Acc { L: vec3f, T: f32, t: f32, w: f32 };
fn over(front: Acc, back: Acc) -> Acc {
  return Acc(front.L + front.T * back.L, front.T * back.T, front.t + front.T * back.t, front.w + front.T * back.w);
}
fn nearer(a: Acc, b: Acc) -> bool { return a.t * b.w < b.t * a.w; }
// haze between the eye and something t metres off, over light L behind transmittance T
fn aerial(uv: vec2f, x: Acc) -> Acc {
  if (x.w < 1e-4) { return x; }
  let dk = x.t / x.w / 1000.0; let w = sqrt(saturate(dk / F.apMaxKm));
  let ap = textureSampleLevel(apLUT, smp, vec3f(uv, w), 0.0).rgb;
  let aT = textureSampleLevel(apTLUT, smp, vec3f(uv, w), 0.0).rgb;
  return Acc(x.L * aT + ap * (1.0 - x.T), x.T, x.t, x.w);
}

fn layer(kind: i32, dir: vec3f, z0: f32, far: f32, uv: vec2f, c: f32) -> Acc {
  var o = Acc(vec3f(0.0), 1.0, 0.0, 0.0);
  let H = select(4300.0, 9800.0, kind == 1);
  let s = shell(H, z0, dir.z);
  let t = select(s.x, s.y, s.x <= 0.0);
  let reach = select(130000.0, 260000.0, kind == 1);
  if (t <= 0.0 || t > min(far, reach)) { return o; }
  let p = F.camPos.xy + dir.xy * t;
  let slant = min(1.0 / max(abs(dir.z + t / RE), 0.08), 7.0);
  // the last light comes from a whole band of glowing sky, not from the red disc alone: paler, and the sky fills the shade
  let last = smoothstep(0.06, -0.01, F.sunDir.z);
  var E = sunAt(H + gnd());
  E = mix(E, dot(E, vec3f(0.2126, 0.7152, 0.0722)) * vec3f(1.75, 0.88, 0.50), 0.75 * last) * (1.0 - 0.35 * last);
  let up = saturate(F.sunDir.z * 6.0 + 0.6);
  if (kind == 0) {
    let d = altoAt(p);
    if (d <= 0.0) { return o; }
    let tau = d * d * 2.6 * min(slant, 3.0);
    // shading across each cushion from the one beside it toward the sun
    let ds = altoAt(p + F.sunDir.xy * (260.0 / max(F.sunDir.z, 0.22)));
    let lit = exp(-ds * 1.5) * mix(1.0, exp(-d * 1.1), saturate((H - z0) / 500.0));
    o.T = exp(-tau);
    o.L = (E * (lit * (0.55 * hg(c, 0.55) + 0.20 * hg(c, 0.1)) * 2.6 + 0.035) + atmo.clear.rgb * (0.75 + 0.55 * last)) * (1.0 - o.T);
  } else {
    let d = cirrusAt(p);
    if (d <= 0.0) { return o; }
    let tau = d * 0.48 * min(slant, 3.0);
    o.T = exp(-tau);
    // ice: strongly forward, and the 22 degree ring
    let ang = acos(clamp(c, -1.0, 1.0)) * 57.29578;
    let ring = exp(-pow((ang - 22.3) / 0.8, 2.0)) * 0.10 + exp(-max(ang - 22.0, 0.0) / 5.0) * step(22.0, ang) * 0.035;
    let halo = ring * mix(vec3f(0.95, 1.0, 1.05), vec3f(1.25, 0.95, 0.75), saturate((22.9 - ang) / 0.9));
    o.L = (E * (hg(c, 0.72) * 0.75 + hg(c, 0.1) * 0.75 + halo) + atmo.clear.rgb * (0.45 + 0.45 * last)) * (1.0 - o.T);
  }
  let keep = 1.0 - smoothstep(0.55, 1.0, t / reach);
  o.w = 1.0 - o.T; o.t = o.w * min(t, 150000.0);
  o = aerial(uv, o);
  o.L *= keep; o.T = mix(1.0, o.T, keep); o.w *= keep; o.t *= keep;
  return o;
}

// light from a flash inside the cloud
fn flashAt(p: vec3f) -> vec3f {
  if (F.wx[3].x <= 0.0) { return vec3f(0.0); }
  let c = vec3f(F.wx[3].yz, gnd() + mix(cBase(), cTop(), 0.35));
  let v = (p - c) / vec3f(1.0, 1.0, 1.7); let r2 = dot(v, v);
  return vec3f(0.72, 0.80, 1.0) * F.wx[3].x * (0.55 * exp(-r2 / 2.2e6) + 0.09 * exp(-r2 / 2.4e7));
}

// last frame's picture between its four nearest rays, without those that ended on something at another depth (the canopy bow)
fn past(u: vec2f, far: f32) -> vec4f {
  let dim = vec2f(textureDimensions(histC)); let p = u * dim - 0.5; let b = floor(p); let f = p - b;
  var s = vec4f(0.0); var w = 0.0;
  for (var k = 0; k < 4; k++) {
    let o = vec2f(f32(k & 1), f32(k >> 1));
    let c = vec2i(clamp(b + o, vec2f(0.0), dim - 1.0));
    let g = mix(1.0 - f.x, f.x, o.x) * mix(1.0 - f.y, f.y, o.y) * select(1.0, 1e-5, (textureLoad(histD, c, 0).r < 60.0) != (far < 60.0)) + 1e-7;
    s += textureLoad(histC, c, 0) * g; w += g;
  }
  return s / w;
}

// A quarter of the rays each frame, packed side by side: the hardware runs neighbours in step, so a marching pixel among
// three idle ones would cost as much as four. The others then keep what they had, moved with the view (carry).
fn turn() -> vec2u { return array<vec2u, 4>(vec2u(0u, 0u), vec2u(1u, 1u), vec2u(1u, 0u), vec2u(0u, 1u))[u32(Q.frame) & 3u]; }
@compute @workgroup_size(8, 8) fn march(@builtin(global_invocation_id) id: vec3u) {
  let px = select(id.xy, id.xy * 2u + turn(), Q.keep > 0.0);
  if (any(px >= textureDimensions(outC))) { return; }
  trace(px, false);
}
@compute @workgroup_size(8, 8) fn carry(@builtin(global_invocation_id) id: vec3u) {
  if (any(id.xy >= textureDimensions(outC)) || all((id.xy & vec2u(1u)) == turn())) { return; }
  trace(id.xy, true);
}
fn trace(id: vec2u, carried: bool) {
  let dim = textureDimensions(outC);
  // each frame looks through another point of the pixel; averaged, thin cloud has smooth edges
  let jit = fract(vec2f(0.7548776662, 0.5698402910) * Q.frame) - 0.5;
  let uv = (vec2f(id) + 0.5 + jit) / vec2f(dim);
  let ndc = vec2f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
  let z = textureLoad(depthTex, vec2i(uv * vec2f(textureDimensions(depthTex))), 0);
  var far = 1.0e9;
  if (z > 0.0) { let g = F.invViewProj * vec4f(ndc, z, 1.0); far = length(g.xyz / g.w); }
  // the cockpit and the jet travel with the eye: no weather worth marching in front of them, and no history that fits
  if (far < 60.0) {
    textureStore(outC, id, vec4f(0.0, 0.0, 0.0, 1.0));
    textureStore(outD, id, vec4f(far, far, 0.0, 0.0));
    return;
  }
  let pd = F.invViewProj * vec4f(ndc, 0.5, 1.0);
  let dir = normalize(pd.xyz / pd.w);
  let S = F.sunDir; let c = dot(dir, S);
  let z0 = F.camPos.z - gnd();
  if (carried) {
    let hdim = vec2f(textureDimensions(histD));        // (another size for one frame, when the scene's changes)
    let was = textureLoad(histD, vec2i((vec2f(id) + 0.5) / vec2f(dim) * hdim), 0).g;
    let c0 = Q.vp * vec4f(F.camPos + dir * min(was, far) - Q.cam, 1.0);
    let u0 = vec2f(c0.x, -c0.y) / max(c0.w, 1e-6) * 0.5 + 0.5 - jit / vec2f(dim);
    if (c0.w > 0.0 && all(u0 > vec2f(0.0)) && all(u0 < vec2f(1.0))) {
      let hd = textureLoad(histD, vec2i(u0 * vec2f(textureDimensions(histD))), 0);
      if (abs(log2(max(hd.r, 1.0) / max(far, 1.0))) < 0.35 || (hd.r > was && far > was)) {
        textureStore(outC, id, past(u0, far));
        textureStore(outD, id, vec4f(far, was, 0.0, 0.0));
        return;
      }
    }
  }
  // each frame starts its rays somewhere else along the step; the frames are averaged below
  let dn = fract(52.9829189 * fract(dot(vec2f(id), vec2f(0.06711056, 0.00583715))) + 0.61803399 * Q.frame);
  let B = cBase() - 420.0 * F.wx[1].x; let top = cTop() + 40.0;
  var t0 = 0.0; var t1 = -1.0;
  if (F.wx[0].z > 0.01 || F.wx[1].x > 0.01) {
    let sb = shell(B, z0, dir.z); let st = shell(top, z0, dir.z);
    if (z0 < B) { t0 = sb.y; t1 = st.y; if (sb.y <= 0.0) { t1 = -1.0; } }
    else if (z0 > top) { if (st.x > 0.0) { t0 = st.x; t1 = select(st.y, sb.x, sb.x > 0.0); } }
    else { t0 = 0.0; t1 = select(st.y, sb.x, sb.x > 0.0); }
  }
  let reach = 90000.0;
  t1 = min(t1, min(far, reach));

  // single scattering with a silver lining, then softer orders standing for light scattered many times
  let ph = vec4f(mix(hg(c, 0.80), hg(c, -0.18), 0.42), mix(hg(c, 0.45), hg(c, -0.10), 0.42), hg(c, 0.12), 1.0 / (4.0 * PI));
  var A = Acc(vec3f(0.0), 1.0, 0.0, 0.0); var dark = 0.0;
  // cloud lights cloud: what fills the hollows has been white on its way
  let amb0 = mix(atmo.clear.rgb, vec3f(dot(atmo.clear.rgb, vec3f(0.2126, 0.7152, 0.0722))), max(0.80 * saturate(F.sunDir.z * 5.0), 0.60 * F.wx[0].w * smoothstep(0.35, 0.1, F.sunDir.z))); let gam = atmo.groundAmbient.rgb;
  // the glow of the horizon under the sun reaches the undersides
  let low = normalize(vec3f(S.xy + vec2f(1e-4, 0.0), 0.12 * length(S.xy) + 0.01));
  let gl = skyAt(low);
  let glow = mix(vec3f(dot(gl, vec3f(0.2126, 0.7152, 0.0722))) * vec3f(1.0, 0.98, 1.25), gl, smoothstep(-0.10, 0.0, S.z)) * smoothstep(0.30, 0.02, S.z) * (1.0 - 0.95 * F.wx[0].w * smoothstep(0.8, 1.2, F.wx[0].z));    // none gets under a closed deck
  if (t1 > t0) {
    let D = cTop() - cBase();
    let s0 = clamp(D / 40.0, 26.0, 160.0);
    let stride = mix(4000.0, 2500.0, F.wx[1].x);      // an anvil's thin edge can be stepped over
    var t = t0; var skip = true; var run = 0.0; var inside = 0.0; var tl = t0; var tau = 0.0;
    t += dn * max(s0, t * 0.007);
    for (var i = 0; i < 120 && t < t1 && A.T > 0.05; i++) {
      foot = t * F.tanHalfFovY * 5.0 / f32(dim.y);
      var st = max(s0, t * 0.0085) * (1.0 + 0.03 * run);
      var p = F.camPos + dir * t; var zz = hgt(t, z0, dir.z);
      squatAt(p.xy);
      if (skip) {
        // clear air: as far as the nearest hull allows
        let away = -dens(p.xy, zz, 3, 0.0);
        if (away <= 0.0) { skip = false; } else { inside = 0.0; tl = t; t += clamp(away * 0.6, st, stride); continue; }
      }
      let fine = 1.0 - smoothstep(4000.0, 26000.0, t);
      var d = dens(p.xy, zz, select(0, 1, A.T < 0.6), fine);
      if (d <= 0.0) { run += 1.0; inside = 0.0; tl = t; if (dens(p.xy, zz, 3, 0.0) <= 0.0) { skip = true; } t += st; continue; }
      if (inside == 0.0) {
        // just gone in: find the surface between here and the last clear point, then go on in short steps
        var a0 = tl; var a1 = t;
        for (var k = 0; k < 7 && a1 - a0 > 6.0 + t * 0.0012; k++) {
          let am = 0.5 * (a0 + a1);
          if (dens(F.camPos.xy + dir.xy * am, hgt(am, z0, dir.z), 0, fine) > 0.0) { a1 = am; } else { a0 = am; }
        }
        t = a1; inside = max(8.0, t * 0.0026) + 90.0 * icy;
        p = F.camPos + dir * t; zz = hgt(t, z0, dir.z); d = dens(p.xy, zz, 0, fine);
      }
      let cr = crease; let Z = above; let be = belly; let un = under;
      st = min(st * (1.0 + 1.5 * icy), inside); inside *= 1.6;
      run = 0.0;
      if (A.T > 0.7 || (i & 1) == 0) {      // deeper in, every other sample borrows the last one's light
      tau = 0.0; var ls = clamp(D / 55.0, 22.0, 60.0) * mix(1.0, 1.5, F.wx[1].x); var lp = 0.0;
      let sz = max(S.z, 0.02);
      for (var k = 0; k < 5; k++) {
        let q = lp + ls * 0.5; tau += dens(p.xy + S.xy * q, zz + S.z * q, select(2, 1, k < 1 && A.T > 0.6), 0.0) * ls; lp += ls; ls *= mix(2.15, 2.7, F.wx[1].x);
        if (tau * EXT > 14.0) { break; }
      }
      // the anvil far overhead, past the last of those samples
      let up = 0.89 * SD / squat - (zz - cBase());
      if (F.wx[1].x > 0.5 && up > 0.0) { tau += stormVol(p.xy + S.xy * (up / sz) - drift(), 0.89 * SD).w * 0.4 / max(S.z, 0.25) * smoothstep(0.0, 3000.0, up); }
      tau *= EXT * F.wx[1].w;
      // a closed deck reaches on past the samples: a low sun has all of it to get through
      tau = max(tau, 0.5 * Z * EXT * F.wx[1].w / max(S.z, 0.03) * F.wx[0].w * smoothstep(0.8, 1.2, F.wx[0].z) * smoothstep(0.35, 0.15, S.z));
      }
      let h = saturate((zz - B) / D);
      let sun = 1.28 * (ph.x * exp(-tau) + 0.62 * ph.y * exp(-tau * 0.42) + 0.50 * ph.z * exp(-tau * 0.16));
      let powder = mix(1.0, 1.0 - 0.9 * exp(-d * 3.2), 0.85 * saturate(0.6 - 0.4 * c));
      let E = sunAt(p.z);
      // what soaks through cloud Z metres deep, scattered over and over (two-stream: 1 / (1 + 3/4 (1 - g) tau))
      let soak = 1.0 / (1.0 + 0.0056 * F.wx[1].w * Z);
      var amb = amb0 * (0.05 + 0.60 * soak) + E * max(S.z, 0.0) / PI * 0.80 * soak * (1.0 - exp(-tau * 0.25)) * mix(1.0, exp(-tau * 0.025), F.wx[1].x) + E * max(S.z, 0.0) * 0.035 * saturate((zz - B) / 1500.0) + gam * F.wx[3].w * 0.40 * exp(-(zz - B) / 500.0) + glow * 0.10 * exp(-(zz - B) / 900.0);
      amb = mix(amb, mix(1.0, 0.14 * be + 0.86 * saturate((zz - B) / 3500.0), un) * mix(vec3f(dot(amb, vec3f(0.2126, 0.7152, 0.0722))) * vec3f(0.93, 1.01, 1.01), amb, 0.12), F.wx[1].x);      // under a storm it is dark: kilometres of cloud all round
      amb += vec3f(dot(amb0, vec3f(0.2126, 0.7152, 0.0722))) * vec3f(0.94, 1.01, 0.98) * (0.10 + 0.40 * be * be) * un * exp(-max(zz - cBase(), 0.0) / 700.0);
      // little light finds its way down between the heads
      let deep = mix(1.0, 0.30, smoothstep(0.12, 0.65, cr)); amb *= mix(1.0, deep, 0.75);
      let a = 1.0 - exp(-d * EXT * F.wx[1].w * st);
      A.L += A.T * a * (E * mix(vec3f(1.0), vec3f(0.88, 1.0, 1.13), saturate(tau / 50.0)) * sun * powder * deep + amb + flashAt(p) + townLight(p.xy, zz - cBase()));
      A.t += A.T * a * t; A.w += A.T * a; dark += A.T * a * un * exp(-max(zz - cBase(), 0.0) / 1800.0);
      A.T *= 1.0 - a;
      t += st;
    }
    if (A.w > 1e-4) {
      // the air before a storm's underside stands in the storm's own shade: half its haze is unlit
      let L0 = A.L; A = aerial(uv, A); A.L = mix(A.L, L0 * (1.0 - 0.4 * (1.0 - exp(-A.t / A.w / 12000.0))), 0.38 * exp(-pow(A.t / A.w / 14000.0, 2.0)) * F.wx[1].x * saturate(dark / max(A.w, 1e-3)) * step(z0, B));
      let fade = 1.0 - smoothstep(0.55, 0.98, A.t / A.w / reach);
      A.L *= fade; A.T = mix(1.0, A.T, fade); A.w *= fade; A.t *= fade;
    }
  }
  // past the marched reach a closed deck goes on to the horizon
  if (z0 < B && dir.z > -0.02 && far > reach) {
    let u = smoothstep(0.35, 0.80, shell(B, z0, dir.z).y / reach) * smoothstep(0.55, 0.95, F.wx[0].z) * F.wx[0].w;
    let Lh = atmo.skyAmbient.rgb * 0.85;
    A = Acc(mix(A.L, Lh, u), A.T * (1.0 - u), mix(A.t, 60000.0, u), mix(A.w, 1.0, u));
  }
  // the layers over it, in the order the ray meets them (a storm's tower stands in front of the layer behind it)
  if (F.wx[1].z > 0.01) {
    let ci = layer(1, dir, z0, far, uv, c);
    if (nearer(ci, A)) { A = over(ci, A); } else { A = over(A, ci); }
  }
  if (F.wx[1].y > 0.01) {
    let ac = layer(0, dir, z0, far, uv, c);
    if (nearer(ac, A)) { A = over(ac, A); } else { A = over(A, ac); }
  }

  // ---- the air under the deck: haze out of the sun (its light was counted in the aerial perspective: taken back, which
  // leaves the beams), rain and snow hanging from the clouds, fog on the ground
  let sb = shell(B + 60.0, z0, dir.z);
  var u0 = 0.0; var u1 = min(far, 60000.0);
  if (z0 < B + 60.0) { if (sb.y > 0.0) { u1 = min(u1, sb.y); } } else { u0 = select(1.0e9, sb.x, sb.x > 0.0); }
  if (F.wx[0].z <= 0.01) { u1 = min(u1, 12000.0); }
  let rn = F.wx[2].x; let sn = F.wx[2].y; let fg = F.wx[2].w;
  var G = Acc(vec3f(0.0), 1.0, 0.0, 0.0);
  if (u1 > u0 && (F.wx[0].z > 0.01 || rn + sn + fg > 0.0)) {
    let n = select(select(6, 12, rn + sn > 0.0), 20, fg > 0.0);
    // the bow: 40.5 to 42.3 degrees round the point opposite the sun, violet inside, and the pale sky within
    let ba = acos(clamp(-c, -1.0, 1.0)) * 57.29578;
    let bow = vec3f(exp(-pow((ba - 42.2) / 0.55, 2.0)), exp(-pow((ba - 41.4) / 0.55, 2.0)), exp(-pow((ba - 40.6) / 0.60, 2.0))) * 0.30
            + 0.10 * vec3f(exp(-pow((ba - 50.6) / 0.9, 2.0)), exp(-pow((ba - 51.9) / 0.9, 2.0)), exp(-pow((ba - 53.2) / 1.0, 2.0)))
            + 0.045 * smoothstep(42.5, 39.0, ba);
    let phR = min(mix(hg(c, 0.65), 1.0 / (4.0 * PI), 0.5), mix(0.075, 0.045, F.wx[1].x));     // (light passes a whole shaft, not one drop)
    var hT = vec3f(1.0); var sub = vec3f(0.0);
    let sm = F.wx[3].w;                                  // sunlight the whole sky lets through, for the light among the drops
    let ambG = atmo.skyAmbient.rgb;
    for (var k = 0; k < n; k++) {
      let f0 = f32(k) / f32(n); let f1 = f32(k + 1) / f32(n);
      let a0 = u0 + (u1 - u0) * f0 * f0; let a1 = u0 + (u1 - u0) * f1 * f1;
      let t = mix(a0, a1, dn); let ds = a1 - a0;
      let zz = hgt(t, z0, dir.z);
      let p = F.camPos.xy + dir.xy * t;
      var shd = 1.0; var mr = 0.0;
      if (F.wx[0].z > 0.01) {
        // (each drop scatters the beam a little: a shadow's edge blurs over kilometres of rain, it never draws a line)
        let bl = (120.0 + 0.30 * (B - zz)) * step(0.01, rn + sn) * sqrt(fract(dn * 7.31 + f32(k) * 0.618)); let an = 6.2832 * fract(dn * 3.17 + f32(k) * 0.382);
        let q = p - drift() + S.xy * ((B - zz) / max(S.z, 0.1)) + vec2f(cos(an), sin(an)) * bl;
        shd = mix(textureSampleLevel(shadeT, rep, q / PER, 0.0).r, 1.0, smoothstep(B - 80.0, B + 60.0, zz));
        shd = mix(sm, shd, smoothstep(0.02, 0.10, S.z));
        // (through rain a far, long step spans many shadows: their mean, or the chance of one sample shows as grain)
        if (rn + sn > 0.0) { shd = mix(shd, sm, 0.8 * smoothstep(1500.0, 6000.0, ds)); }
        // drops lag downwind of the cloud they left
        if (rn + sn > 0.0) { mr = textureSampleLevel(mapT, rep, (p - drift() + F.wx[4].xy * (B - zz) * 0.13) / PER, 0.0).b; }
      }
      let E = sunAt(zz + gnd());
      let m = medium((zz + gnd()) / 1000.0, F.haze);
      hT *= exp(-m.ext * ds / 1000.0);
      // only as much of the beam as the haze scatters
      sub += hT * E * (m.scatM * phaseM(c) * 0.8 + m.scatR * phaseR(c) * 0.35) * (1.0 - shd) * ds / 1000.0;
      // rain hangs in shafts, streaked; snow is everywhere
      var sg = 0.0;
      if (mr > 0.0) {
        let str = n3(vec3f((p - drift()) / 2400.0, 0.4)).b;
        sg = mr * mix(0.55, 1.45, str) * mix(0.0013, 0.0011, F.wx[1].x) * smoothstep(B + 60.0, B - 150.0, zz);
      }
      sg += sn * 0.0021 * mix(0.7, 1.3, n3(vec3f((p - drift() * 0.5) / 1800.0, zz / 1800.0)).g);
      var fgd = 0.0;
      if (fg > 0.0) {
        let e = exp(-max(zz - terr(p), 0.0) / F.wx[4].z);
        fgd = fg * e * mix(0.35, 1.5, smoothstep(0.35, 0.65, n3(vec3f((p - drift()) / 4100.0, 0.3 + zz / 3000.0)).g * 0.7 + n3(vec3f((p - drift()) / 700.0, 0.6)).b * 0.3));
      }
      let sig = sg + fgd;
      if (sig > 0.0) {
        let a = 1.0 - exp(-sig * ds);
        // far off a step spans many cloud shadows: their mean, not the one it fell in
        let shR = mix(shd, sm, smoothstep(1500.0, 7000.0, ds));
        let j = E * shR * (select(vec3f(phR), vec3f(phR) + bow * smoothstep(0.45, 0.85, shd), sg > 0.0 && rn > 0.0) + fgd / sig * 0.10) + ambG * mix(0.75, 0.95, fgd / sig) * mix(1.0, mix(0.10, 0.30, shR), F.wx[1].x) + flashAt(vec3f(p, zz + gnd())) * 0.05;
        G.L += G.T * a * j;
        G.t += G.T * a * t; G.w += G.T * a;
        G.T *= 1.0 - a;
      }
    }
    G = aerial(uv, G);
    // (what the shade takes is near grey by day: light scattered many times fills it with sky)
    let sg3 = mix(sub, vec3f(dot(sub, vec3f(0.3, 0.6, 0.1))), smoothstep(0.1, 0.35, S.z) * 0.85 * (1.0 - 0.6 * F.wx[1].x)) * mix(0.8, 0.55, smoothstep(0.1, 0.35, S.z));
    G.L -= sg3 * G.T * mix(1.0, 1.7, F.wx[1].x);        // seen through all the rain in front
  }
  let front = z0 < B + 60.0;
  var X = A;
  if (front) { X = over(G, A); } else { X = over(A, G); }
  var o = vec4f(X.L, X.T);
  // the same piece of cloud in the last frames
  let dd = select(min(max(t0, 1500.0), 60000.0), A.t / max(A.w, 1e-4), A.w > 0.02);
  textureStore(outD, id, vec4f(far, dd, 0.0, 0.0));
  let pc = Q.vp * vec4f(F.camPos + dir * min(dd, far) - Q.cam, 1.0);
  let pu = vec2f(pc.x, -pc.y) / max(pc.w, 1e-6) * 0.5 + 0.5 - jit / vec2f(dim);
  if (Q.keep > 0.0 && pc.w > 0.0 && all(pu > vec2f(0.0)) && all(pu < vec2f(1.0))) {
    let hd = textureLoad(histD, vec2i(pu * vec2f(textureDimensions(histD))), 0).r;
    if (abs(log2(max(hd, 1.0) / max(far, 1.0))) < 0.35 || (hd > dd && far > dd)) { o = mix(o, past(pu, far), max(Q.keep - 0.14, 0.0)); }
  }
  textureStore(outC, id, o);
}
// height of the ground the fog lies on: only the region's own level is known here
fn terr(p: vec2f) -> f32 { return 0.0; }

// light reaching the cloud base plane along the sun's direction, over one period (at time 0: the reader drifts it)
@compute @workgroup_size(8, 8) fn shadow(@builtin(global_invocation_id) id: vec3u) {
  let n = f32(textureDimensions(outS).x);
  let xy = (vec2f(id.xy) + 0.5) / n * PER + drift();
  let S = F.sunDir; let D = cTop() - cBase();
  let sz = max(S.z, 0.1);
  let len = D * 0.98 / sz;
  squatAt(xy);
  var tau = 0.0;
  for (var k = 0; k < 18; k++) {
    let f = (f32(k) + 0.5) / 18.0;
    tau += dens(xy + S.xy * len * f, cBase() + D * 0.98 * f + 5.0, 2, 0.0) * len / 18.0;
  }
  textureStore(outS, id.xy, vec4f(0.05 + 0.95 * exp(-tau * EXT * F.wx[1].w * 0.16),
    textureSampleLevel(mapT, rep, (vec2f(id.xy) + 0.5) / n, 0.0).b, 0.0, 1.0));   // g: rain straight under the map's own point
}
