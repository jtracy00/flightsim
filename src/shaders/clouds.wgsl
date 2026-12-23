// The sky's water (WORKPLAN 13.8, Phase 16): a low deck that can be heaps, towers, a broken or closed sheet or
// thunderstorms; a rippled mid-level layer; ice cloud; and under them rain, snow, fog and the haze the clouds shade
// (sunbeams). Marched at a third of the screen's resolution up to what stands in front, averaged over frames.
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
@group(0) @binding(16) var mapT: texture_2d<f32>;      // where clouds stand: cover, column top, rain, anvil
@group(0) @binding(17) var shadeT: texture_2d<f32>;    // sunlight on the base plane
@group(0) @binding(18) var skyLUT: texture_2d<f32>;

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
// r: billows on a rolling field, g: rolling field alone, b: billows, a: small billows
@compute @workgroup_size(4, 4, 4) fn noise(@builtin(global_invocation_id) id: vec3u) {
  let p = (vec3f(id) + 0.5) / vec3f(textureDimensions(outN));
  var pf = 0.0; var a = 1.0; var f = 4;
  for (var k = 0; k < 4; k++) { pf += a * perlin(p, f); a *= 0.5; f *= 2; }
  pf = saturate(pf * 0.62 + 0.5);
  let w1 = worley(p, 5); let w2 = worley(p, 11); let w3 = worley(p, 23);
  let wf = w1 * 0.60 + w2 * 0.27 + w3 * 0.13;
  let pw = saturate((pf - (1.0 - wf)) / max(wf, 1e-3) * 0.5 + 0.5 * wf);
  textureStore(outN, id, vec4f(pw, pf, wf, w2 * 0.55 + w3 * 0.45));
}
fn n3(p: vec3f) -> vec4f { return textureSampleLevel(noiseT, rep, p, 0.0); }

// ---------------------------------------------------------------- where clouds stand (one period, time 0)
const CELLS = 3;
fn stormCell(c: vec2i) -> vec3f {      // centre (m) and radius; weather.ts stormCell
  let h = hash3(vec3i(c, 5), CELLS); let S = PER / f32(CELLS);
  return vec3f((vec2f(c) + 0.25 + 0.5 * h.xy) * S, 3000.0 + 2600.0 * h.z);
}
@compute @workgroup_size(8, 8) fn wmap(@builtin(global_invocation_id) id: vec3u) {
  let xy = (vec2f(id.xy) + 0.5) / f32(textureDimensions(outS).x) * PER;
  let cover = F.wx[0].z; let sheet = F.wx[0].w; let storm = F.wx[1].x;
  // streets and clusters of several kilometres
  let big = n3(vec3f(xy / (PER / 2.0), 0.31)).g; let mid = n3(vec3f(xy.yx / (PER / 6.0), 0.77)).b;
  let w = big * 0.6 + mid * 0.4;
  let thr = 0.74 - 0.42 * cover;
  var cv = saturate((w - thr) / mix(0.16, 0.10, sheet));
  cv = mix(cv, 1.0, saturate((cover - 0.9) * 4.0) * (0.86 + 0.14 * mid));      // an overcast has thin places, not holes
  if (cover <= 0.01) { cv = 0.0; }
  // (only broad shapes in this flat map: anything fine stands up through the whole cloud as a curtain fold)
  let vary = saturate((n3(vec3f(xy / (PER / 3.0), 0.13)).g - 0.5) * 2.2 + 0.5);
  var top = mix(mix(0.22, 1.0, cv * sqrt(cv)) * mix(0.75, 1.15, vary), mix(0.8, 1.0, vary), sheet);
  var rain = F.wx[2].x * sheet * smoothstep(0.30, 0.62, n3(vec3f(xy / (PER / 4.0), 0.55)).g + 0.12) * cv;
  var anvil = 0.0;
  if (storm > 0.0) {
    top = mix(top, 0.30 * top + 0.04, storm);           // the heaps between the storms stay low
    let S = PER / f32(CELLS); let c0 = vec2i(floor(xy / S));
    let wd = F.wx[4].xy / max(length(F.wx[4].xy), 1e-3);
    let wob = (n3(vec3f(xy / (PER / 2.0), 0.21)).g - 0.5) * 1.8;
    for (var j = -1; j <= 1; j++) { for (var i = -1; i <= 1; i++) {
      let k = c0 + vec2i(i, j);
      let m = ((k % CELLS) + CELLS) % CELLS;
      let q = stormCell(m); let ctr = q.xy + vec2f(k - m) * S;
      let d = length(xy - ctr) / q.z + wob;
      let core = smoothstep(1.15, 0.40, d) * storm;
      cv = max(cv, core);
      top = max(top, core * mix(0.55, 1.0, smoothstep(0.85, 0.45, d)) * mix(0.88, 1.04, vary));
      rain = max(rain, F.wx[2].x * smoothstep(0.62, 0.25, length(xy - ctr + wd * q.z * 0.2) / q.z + wob * 0.6) * storm);
      let a = xy - ctr - wd * q.z * 1.1; let al = dot(a, wd); let ac = dot(a, vec2f(-wd.y, wd.x));
      anvil = max(anvil, smoothstep(1.0, 0.45, length(vec2f(al / 2.5, ac / 1.75)) / q.z + wob * 0.45) * storm);
    } }
  }
  textureStore(outS, id.xy, vec4f(cv, top, rain, anvil));
}

// ---------------------------------------------------------------- density of the low deck; z = height over the ground
// lod 0: all of it (fine: share of the smallest billows), 1: without them, 2: their mean, 3: everything that could be cloud
fn dens(xy: vec2f, z: f32, lod: i32, fine: f32) -> f32 {
  let B = cBase(); let D = cTop() - B;
  let h = (z - B) / D;
  if (h <= -0.02 || h >= 1.08) { return 0.0; }
  let q = vec3f(xy - drift(), z);
  let sheet = F.wx[0].w; let storm = F.wx[1].x;
  // tall clouds bulge and lean: each height looks the flat map up a little elsewhere
  var mp = q.xy;
  if (D > 2000.0 && sheet < 0.5) {
    let r = q / vec3f(12288.0, 12288.0, 9000.0);
    mp += (vec2f(n3(r + vec3f(0.0, 0.0, 0.17)).g, n3(r.yxz + vec3f(0.5, 0.25, 0.61)).g) - 0.5) * smoothstep(2000.0, 11000.0, D) * 3400.0 * smoothstep(0.0, 0.25, h);
  }
  let m = textureSampleLevel(mapT, rep, mp / PER, 0.0);
  var prof = 0.0;
  let hh = h / max(m.g, 0.02);
  if (m.r > 0.0 && hh < 1.0) {
    // flat bases; heaps narrow upward, sheets don't
    let foot = smoothstep(0.0, clamp(70.0 / D, 0.004, 0.10), h);
    prof = foot * mix(pow(1.0 - smoothstep(0.25, 1.0, hh), 0.75), 1.0 - smoothstep(0.75, 1.0, hh), max(sheet, storm * smoothstep(0.3, 0.5, m.g))) * mix(m.r, sqrt(m.r), sheet);
  }
  // a storm leans, swells and pinches on its way up
  if (storm > 0.0) { prof *= mix(1.0, 0.72 + 0.42 * n3(vec3f(q.xy / 12288.0, q.z / 5200.0)).g + 0.12 * h, storm); }
  // the anvil: ice spreading under the tropopause, ragged below
  let av = m.a * smoothstep(0.70, 0.86, h) * (1.0 - smoothstep(0.92, 1.0, h)) * 0.85;
  if (max(prof, av) <= 0.004) { return 0.0; }
  let ice = saturate((av - prof) * 4.0) * storm;
  let s = n3(q / select(3072.0, 2048.0, D < 2000.0 && sheet < 0.5));
  var lo = s.r * 0.45 + s.b * 0.55;
  // tall clouds are built of larger billows round a solid core
  let tall = smoothstep(1300.0, 6500.0, D) * (1.0 - sheet);
  if (tall > 0.0) { let g = n3(q / 7022.0 + 0.11); lo = mix(lo, g.b * 0.6 + g.r * 0.4, 0.55 * tall); }
  // a sheet is lumpy at its underside and quilted on top
  let lo2 = mix(lo, 0.45 + 0.55 * lo, sheet * 0.75);
  // the field: above 0 is cloud. Finer billows cut into it, so they show all over and not only at the rim
  let b = lo2 + max(prof, av) * mix(mix(0.98, 1.14, tall), 0.80, sheet) - 1.0;
  let amp = mix(mix(0.44, 0.34, tall), 0.20, sheet) * mix(1.0, 0.55, ice);
  let soft = mix(0.075, 0.40, sheet);
  if (lod == 3) { return saturate(b / soft); }
  // the water content grows from the base up; anvils are thin
  let water = mix(mix(0.50, 1.0, saturate(hh * 2.5)), 0.22, ice);
  if (b <= 0.0) { return 0.0; }
  if (lod == 2) { return saturate((b - amp * 0.36) / soft) * water; }
  // heads of cauliflower on top, torn wisps underneath
  let up = saturate(hh * 4.0 - 0.15);
  let curl = (s.gbr - 0.5) * 110.0;
  let e0 = n3((q + curl) / 1330.0 + 0.37);
  var k = mix(e0.b, 1.0 - e0.b, up) * 0.62;
  if (lod == 0) {
    let e = n3((q + curl) / 430.0 - vec3f(0.0, 0.0, F.time * 0.0015));
    k += mix(0.16, mix(e.b, 1.0 - e.b, up) * 0.36, saturate(fine * 1.6));
    if (fine > 0.0) {
      let e2 = n3((q + curl * 0.4) / 118.0 + vec3f(0.0, 0.0, F.time * 0.004));
      k += (mix(e2.b, 1.0 - e2.b, up) - 0.45) * 0.22 * saturate(fine * 2.0 - 1.0);
    }
  } else { k += 0.16; }
  return saturate((b - amp * k) / soft) * water;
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
  let c = n3(vec3f(dot(r, u) / 2300.0, dot(r, vec2f(-u.y, u.x)) / 3600.0, 0.35)).b;
  let f = n3(vec3f(r / 620.0, 0.9)).a;
  let m = smoothstep(0.62 - 0.30 * A, 0.74 - 0.22 * A, fld);
  return saturate((c * 0.8 + f * 0.25 - 0.42) / 0.33) * m;
}
fn cirrusAt(p: vec2f) -> f32 {
  let A = F.wx[1].z; let q = p - drift() * 3.0;
  let bend = (n3(vec3f(q / 90000.0, 0.7)).gg - 0.5) * vec2f(5000.0, -4000.0);
  let r = q + bend; let u = vec2f(0.94, 0.34);
  let a = vec2f(dot(r, u), dot(r, vec2f(-u.y, u.x)));
  // combed out along the wind aloft: hooks and fibres at three widths
  let f = n3(vec3f(a / vec2f(46000.0, 9000.0), 0.24)).g * 0.5 + n3(vec3f(a / vec2f(21000.0, 2600.0), 0.53)).g * 0.3 + n3(vec3f(a / vec2f(11000.0, 1300.0), 0.81)).b * 0.2;
  let fld = n3(vec3f(q / 60000.0, 0.09)).g;
  return pow(saturate((f + (fld - 0.5) * 0.7 - (0.60 - 0.17 * A)) / 0.34), 1.6) * smoothstep(0.0, 0.3, A);
}

struct Acc { L: vec3f, T: f32, t: f32, w: f32 };
fn over(front: Acc, back: Acc) -> Acc {
  return Acc(front.L + front.T * back.L, front.T * back.T, front.t + front.T * back.t, front.w + front.T * back.w);
}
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
  let E = sunAt(H + gnd());
  let up = saturate(F.sunDir.z * 6.0 + 0.6);
  if (kind == 0) {
    let d = altoAt(p);
    if (d <= 0.0) { return o; }
    let tau = d * d * 2.6 * min(slant, 3.0);
    // shading across each cushion from the one beside it toward the sun
    let ds = altoAt(p + F.sunDir.xy * (260.0 / max(F.sunDir.z, 0.22)));
    let lit = exp(-ds * 1.5) * mix(1.0, exp(-d * 1.1), saturate((H - z0) / 500.0));
    o.T = exp(-tau);
    o.L = (E * (lit * (0.55 * hg(c, 0.55) + 0.20 * hg(c, 0.1)) * 2.6 + 0.035) + atmo.clear.rgb * 0.75) * (1.0 - o.T);
  } else {
    let d = cirrusAt(p);
    if (d <= 0.0) { return o; }
    let tau = d * 0.48 * min(slant, 3.0);
    o.T = exp(-tau);
    // ice: strongly forward, and the 22 degree ring
    let ang = acos(clamp(c, -1.0, 1.0)) * 57.29578;
    let ring = exp(-pow((ang - 22.3) / 0.8, 2.0)) * 0.10 + exp(-max(ang - 22.0, 0.0) / 5.0) * step(22.0, ang) * 0.035;
    let halo = ring * mix(vec3f(0.95, 1.0, 1.05), vec3f(1.25, 0.95, 0.75), saturate((22.9 - ang) / 0.9));
    o.L = (E * (hg(c, 0.72) * 0.75 + hg(c, 0.1) * 0.75 + halo) + atmo.clear.rgb * 0.45) * (1.0 - o.T);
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

@compute @workgroup_size(8, 8) fn march(@builtin(global_invocation_id) id: vec3u) {
  let dim = textureDimensions(outC);
  if (any(id.xy >= dim)) { return; }
  // each frame looks through another point of the pixel; averaged, thin cloud has smooth edges
  let jit = fract(vec2f(0.7548776662, 0.5698402910) * Q.frame) - 0.5;
  let uv = (vec2f(id.xy) + 0.5 + jit) / vec2f(dim);
  let ndc = vec2f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
  let z = textureLoad(depthTex, vec2i(uv * vec2f(textureDimensions(depthTex))), 0);
  var far = 1.0e9;
  if (z > 0.0) { let g = F.invViewProj * vec4f(ndc, z, 1.0); far = length(g.xyz / g.w); }
  // the cockpit and the jet travel with the eye: no weather worth marching in front of them, and no history that fits
  if (far < 60.0) {
    textureStore(outC, id.xy, vec4f(0.0, 0.0, 0.0, 1.0));
    textureStore(outD, id.xy, vec4f(far, far, 0.0, 0.0));
    return;
  }
  let pd = F.invViewProj * vec4f(ndc, 0.5, 1.0);
  let dir = normalize(pd.xyz / pd.w);
  let S = F.sunDir; let c = dot(dir, S);
  let z0 = F.camPos.z - gnd();
  // half the rays each frame, in a checkerboard: the others keep what they had, moved with the view
  if (Q.keep > 0.0 && ((id.x + id.y + u32(Q.frame)) & 1u) == 1u) {
    let was = textureLoad(histD, id.xy, 0).g;
    let c0 = Q.vp * vec4f(F.camPos + dir * min(was, far) - Q.cam, 1.0);
    let u0 = vec2f(c0.x, -c0.y) / max(c0.w, 1e-6) * 0.5 + 0.5 - jit / vec2f(dim);
    if (c0.w > 0.0 && all(u0 > vec2f(0.0)) && all(u0 < vec2f(1.0))) {
      let hd = textureLoad(histD, vec2i(u0 * vec2f(dim)), 0);
      if (abs(log2(max(hd.r, 1.0) / max(far, 1.0))) < 0.35 || (hd.r > was && far > was)) {
        textureStore(outC, id.xy, past(u0, far));
        textureStore(outD, id.xy, vec4f(far, was, 0.0, 0.0));
        return;
      }
    }
  }
  // each frame starts its rays somewhere else along the step; the frames are averaged below
  let dn = fract(52.9829189 * fract(dot(vec2f(id.xy), vec2f(0.06711056, 0.00583715))) + 0.61803399 * Q.frame);
  let B = cBase(); let top = cTop() + 40.0;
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
  var A = Acc(vec3f(0.0), 1.0, 0.0, 0.0);
  let amb0 = atmo.clear.rgb; let gam = atmo.groundAmbient.rgb;
  // the glow of the horizon under the sun reaches the undersides
  let low = normalize(vec3f(S.xy + vec2f(1e-4, 0.0), 0.12 * length(S.xy) + 0.01));
  let glow = skyAt(low) * smoothstep(0.30, 0.02, S.z);
  if (t1 > t0) {
    let D = cTop() - B;
    let s0 = clamp(D / 40.0, 26.0, 110.0);
    var t = t0; var skip = true; var run = 0.0;
    t += dn * max(s0, t * 0.007);
    for (var i = 0; i < 150 && t < t1 && A.T > 0.03; i++) {
      let st = max(s0, t * 0.0062) * (1.0 + 0.03 * run);
      let p = F.camPos + dir * t; let zz = hgt(t, z0, dir.z);
      if (skip) {
        // long steps through clear air; on meeting a cloud, back to just after the last clear one
        if (dens(p.xy, zz, 3, 0.0) > 0.0) { skip = false; t = max(t - st * 1.6, t0); } else { t += st * 2.6; }
        continue;
      }
      let d = dens(p.xy, zz, select(1, 0, t < 24000.0), 1.0 - smoothstep(3000.0, 16000.0, t));
      if (d <= 0.0) { run += 1.0; if (dens(p.xy, zz, 3, 0.0) <= 0.0) { skip = true; } t += st; continue; }
      run = 0.0;
      var tau = 0.0; var ls = clamp(D / 55.0, 22.0, 60.0); var lp = 0.0;
      let sz = max(S.z, 0.02);
      for (var k = 0; k < 6; k++) {
        let q = lp + ls * 0.5; tau += dens(p.xy + S.xy * q, zz + S.z * q, select(2, 1, k < 1), 0.0) * ls; lp += ls; ls *= 1.9;
        if (tau > 220.0) { break; }
      }
      tau *= EXT * F.wx[1].w;
      let h = saturate((zz - B) / D);
      let sun = 1.28 * (ph.x * exp(-tau) + 0.62 * ph.y * exp(-tau * 0.42) + 0.50 * ph.z * exp(-tau * 0.16) + 0.30 * ph.w * exp(-tau * 0.05));
      let powder = mix(1.0, 1.0 - 0.9 * exp(-d * 3.2), 0.85 * saturate(0.6 - 0.4 * c));
      let E = sunAt(p.z);
      // sky from above by how much cloud is over the sample, the ground and the horizon from below
      let open = exp(-dens(p.xy, zz + 0.10 * D + 60.0, 2, 0.0) * 1.3) * mix(0.35, 1.0, h);
      var amb = amb0 * (0.10 + 0.50 * open) + gam * 0.45 * (1.0 - h) + glow * 0.16 * (1.0 - 0.6 * h);
      amb *= mix(1.0, 0.45 + 0.55 * h, F.wx[1].x);      // the foot of a storm is dark: kilometres of cloud over it
      let a = 1.0 - exp(-d * EXT * F.wx[1].w * st);
      A.L += A.T * a * (E * mix(vec3f(1.0), vec3f(0.88, 1.0, 1.13), saturate(tau / 50.0)) * sun * powder + amb + flashAt(p));
      A.t += A.T * a * t; A.w += A.T * a;
      A.T *= 1.0 - a;
      t += st;
    }
    if (A.w > 1e-4) {
      A = aerial(uv, A);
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
  // the layers over it, in the order the ray meets them
  if (F.wx[1].z > 0.01) {
    let ci = layer(1, dir, z0, far, uv, c);
    if (z0 > 9800.0) { A = over(ci, A); } else { A = over(A, ci); }
  }
  if (F.wx[1].y > 0.01) {
    let ac = layer(0, dir, z0, far, uv, c);
    if (z0 > 4300.0) { A = over(ac, A); } else { A = over(A, ac); }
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
    let n = select(8, 18, rn + sn + fg > 0.0);
    // the bow: 40.5 to 42.3 degrees round the point opposite the sun, violet inside, and the pale sky within
    let ba = acos(clamp(-c, -1.0, 1.0)) * 57.29578;
    let bow = vec3f(exp(-pow((ba - 42.2) / 0.55, 2.0)), exp(-pow((ba - 41.4) / 0.55, 2.0)), exp(-pow((ba - 40.6) / 0.60, 2.0))) * 0.30
            + 0.10 * vec3f(exp(-pow((ba - 50.6) / 0.9, 2.0)), exp(-pow((ba - 51.9) / 0.9, 2.0)), exp(-pow((ba - 53.2) / 1.0, 2.0)))
            + 0.045 * smoothstep(42.5, 39.0, ba);
    let phR = mix(hg(c, 0.65), 1.0 / (4.0 * PI), 0.5);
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
        let q = p - drift() + S.xy * ((B - zz) / max(S.z, 0.1));
        shd = mix(textureSampleLevel(shadeT, rep, q / PER, 0.0).r, 1.0, smoothstep(B - 80.0, B + 60.0, zz));
        shd = mix(sm, shd, smoothstep(0.02, 0.10, S.z));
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
        sg = mr * mix(0.55, 1.45, str) * 0.00075 * smoothstep(B + 60.0, B - 150.0, zz);
      }
      sg += sn * 0.0010 * mix(0.7, 1.3, n3(vec3f((p - drift() * 0.5) / 1800.0, zz / 1800.0)).g);
      var fgd = 0.0;
      if (fg > 0.0) {
        let e = exp(-max(zz - terr(p), 0.0) / F.wx[4].z);
        fgd = fg * e * mix(0.35, 1.5, smoothstep(0.35, 0.65, n3(vec3f((p - drift()) / 4100.0, 0.3 + zz / 3000.0)).g * 0.7 + n3(vec3f((p - drift()) / 700.0, 0.6)).b * 0.3));
      }
      let sig = sg + fgd;
      if (sig > 0.0) {
        let a = 1.0 - exp(-sig * ds);
        let j = E * shd * (select(vec3f(phR), vec3f(phR) + bow * smoothstep(0.45, 0.85, shd), sg > 0.0 && rn > 0.0) + fgd / sig * 0.10) + ambG * mix(0.75, 0.95, fgd / sig) + flashAt(vec3f(p, zz + gnd())) * 0.25;
        G.L += G.T * a * j;
        G.t += G.T * a * t; G.w += G.T * a;
        G.T *= 1.0 - a;
      }
    }
    G = aerial(uv, G);
    // (what the shade takes is near grey by day: light scattered many times fills it with sky)
    let sg3 = mix(sub, vec3f(dot(sub, vec3f(0.3, 0.6, 0.1))), smoothstep(0.1, 0.35, S.z) * 0.85) * mix(0.8, 0.55, smoothstep(0.1, 0.35, S.z));
    G.L -= sg3 * G.T;        // seen through all the rain in front
  }
  let front = z0 < B + 60.0;
  var X = A;
  if (front) { X = over(G, A); } else { X = over(A, G); }
  var o = vec4f(X.L, X.T);
  // the same piece of cloud in the last frames
  let dd = select(min(max(t0, 1500.0), 60000.0), A.t / max(A.w, 1e-4), A.w > 0.02);
  textureStore(outD, id.xy, vec4f(far, dd, 0.0, 0.0));
  let pc = Q.vp * vec4f(F.camPos + dir * min(dd, far) - Q.cam, 1.0);
  let pu = vec2f(pc.x, -pc.y) / max(pc.w, 1e-6) * 0.5 + 0.5 - jit / vec2f(dim);
  if (Q.keep > 0.0 && pc.w > 0.0 && all(pu > vec2f(0.0)) && all(pu < vec2f(1.0))) {
    let hd = textureLoad(histD, vec2i(pu * vec2f(dim)), 0).r;
    if (abs(log2(max(hd, 1.0) / max(far, 1.0))) < 0.35 || (hd > dd && far > dd)) { o = mix(o, past(pu, far), max(Q.keep - 0.08, 0.0)); }
  }
  textureStore(outC, id.xy, o);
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
  var tau = 0.0;
  for (var k = 0; k < 18; k++) {
    let f = (f32(k) + 0.5) / 18.0;
    tau += dens(xy + S.xy * len * f, cBase() + D * 0.98 * f + 5.0, 2, 0.0) * len / 18.0;
  }
  textureStore(outS, id.xy, vec4f(0.05 + 0.95 * exp(-tau * EXT * F.wx[1].w * 0.16),
    textureSampleLevel(mapT, rep, (vec2f(id.xy) + 0.5) / n, 0.0).b, 0.0, 1.0));   // g: rain straight under the map's own point
}
