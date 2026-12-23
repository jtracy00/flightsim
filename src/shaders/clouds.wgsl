// Fair-weather cumulus (WORKPLAN 13.8): one drifting layer, marched at a third of the screen's resolution up to what
// stands in front of it, and the shadow it throws (a periodic map every scene shader reads: render_common cloudShade).
// Prepended: frame.wgsl, atmo_common.wgsl. F.cascadeSplits.w = sky cover (0 = no clouds).
@group(0) @binding(0) var<uniform> F: Frame;
@group(0) @binding(1) var depthTex: texture_depth_multisampled_2d;
@group(0) @binding(2) var transLUT: texture_2d<f32>;
@group(0) @binding(3) var smp: sampler;
@group(0) @binding(4) var noiseT: texture_3d<f32>;
@group(0) @binding(5) var rep: sampler;
@group(0) @binding(6) var apLUT: texture_3d<f32>;
@group(0) @binding(7) var apTLUT: texture_3d<f32>;
struct Atmo { skyAmbient: vec4f, groundAmbient: vec4f };
@group(0) @binding(8) var<storage, read> atmo: Atmo;
@group(0) @binding(9) var outC: texture_storage_2d<rgba16float, write>;    // light (premultiplied), transmittance
@group(0) @binding(10) var outD: texture_storage_2d<r32float, write>;      // distance the ray was allowed, m
@group(0) @binding(11) var outS: texture_storage_2d<rgba16float, write>;   // shadow map
struct Prev { vp: mat4x4f, cam: vec3f, frame: f32, keep: f32 };            // last frame's view (camera-relative), its number
@group(0) @binding(13) var<uniform> Q: Prev;
@group(0) @binding(14) var histC: texture_2d<f32>;
@group(0) @binding(15) var histD: texture_2d<f32>;
@group(0) @binding(12) var outN: texture_storage_3d<rgba8unorm, write>;

// 1300-2250 m over the region's ground (render_common.wgsl cloudShade must match)
fn cBase() -> f32 { return F.cascadeTexel.w + 1300.0; }
fn cTop() -> f32 { return F.cascadeTexel.w + 2250.0; }
const PER = 24576.0;
const DRIFT = vec2f(6.4, 4.8);
const EXT = 0.055;              // extinction of the densest cloud, 1/m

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
@compute @workgroup_size(4, 4, 4) fn noise(@builtin(global_invocation_id) id: vec3u) {
  let p = (vec3f(id) + 0.5) / vec3f(textureDimensions(outN));
  var pf = 0.0; var a = 1.0; var f = 4;
  for (var k = 0; k < 4; k++) { pf += a * perlin(p, f); a *= 0.5; f *= 2; }
  pf = saturate(pf * 0.62 + 0.5);
  let w1 = worley(p, 6); let w2 = worley(p, 12); let w3 = worley(p, 24);
  let wf = w1 * 0.62 + w2 * 0.26 + w3 * 0.12;
  let pw = saturate((pf - (1.0 - wf)) / max(wf, 1e-3) * 0.5 + 0.5 * wf);
  textureStore(outN, id, vec4f(pw, pf, wf, w2 * 0.6 + w3 * 0.4));
}

// ---------------------------------------------------------------- density
fn dens(p: vec3f, fine: bool) -> f32 {
  let h = (p.z - cBase()) / (cTop() - cBase());
  if (h <= 0.0 || h >= 1.0) { return 0.0; }
  let q = vec3f(p.xy - DRIFT * F.time, p.z - F.cascadeTexel.w);
  // where clouds stand: streets and clusters of several kilometres
  let w = textureSampleLevel(noiseT, rep, vec3f(q.xy / PER, 0.31), 0.0).g * 0.6 + textureSampleLevel(noiseT, rep, vec3f(q.yx / (PER / 3.0), 0.77), 0.0).b * 0.4;
  let cover = F.cascadeSplits.w;
  let cv = saturate((w - (0.74 - 0.42 * cover)) / 0.16);
  if (cv <= 0.0) { return 0.0; }
  // flat bases, tops as high as the cloud is wide
  let hh = h / mix(0.30, 1.0, cv);
  let prof = smoothstep(0.0, 0.07, h) * (1.0 - smoothstep(0.35, 1.0, hh)) * cv;
  let s = textureSampleLevel(noiseT, rep, q / (PER / 8.0), 0.0);
  var d = saturate((s.r * 0.55 + s.b * 0.45 - (1.0 - prof) * 0.70) / 0.46);
  if (d <= 0.0) { return 0.0; }
  if (fine) {
    let e = textureSampleLevel(noiseT, rep, q / (PER / 40.0) + vec3f(0.0, 0.0, F.time * 0.0015), 0.0);
    // wispy underneath, cauliflower on top
    let er = mix(e.a, 1.0 - e.a, saturate(h * 5.0));
    let e2 = textureSampleLevel(noiseT, rep, q / (PER / 120.0), 0.0).a;
    let k = (0.7 * er + 0.3 * e2) * 0.66;
    d = saturate((d - k * (1.0 - d * 0.55)) / (1.0 - k));
  }
  return d;
}

fn hg(c: f32, g: f32) -> f32 { let k = 1.0 + g * g - 2.0 * g * c; return (1.0 - g * g) / (4.0 * PI * k * sqrt(k)); }

@compute @workgroup_size(8, 8) fn march(@builtin(global_invocation_id) id: vec3u) {
  let dim = textureDimensions(outC);
  if (any(id.xy >= dim)) { return; }
  let uv = (vec2f(id.xy) + 0.5) / vec2f(dim);
  let ndc = vec2f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
  let z = textureLoad(depthTex, vec2i(uv * vec2f(textureDimensions(depthTex))), 0);
  var far = 1.0e9;
  if (z > 0.0) { let g = F.invViewProj * vec4f(ndc, z, 1.0); far = length(g.xyz / g.w); }
  textureStore(outD, id.xy, vec4f(far, 0.0, 0.0, 0.0));
  let pd = F.invViewProj * vec4f(ndc, 0.5, 1.0);
  let dir = normalize(pd.xyz / pd.w);
  let dz = select(dir.z, select(-1e-4, 1e-4, dir.z >= 0.0), abs(dir.z) < 1e-4);
  let ta = (cBase() - F.camPos.z) / dz; let tb = (cTop() - F.camPos.z) / dz;
  let t0 = max(min(ta, tb), 0.0);
  let t1 = min(max(ta, tb), min(far, 75000.0));
  if (t1 <= t0) { textureStore(outC, id.xy, vec4f(0.0, 0.0, 0.0, 1.0)); return; }
  // each frame starts its rays somewhere else along the step; the frames are averaged below
  let dn = fract(52.9829189 * fract(dot(vec2f(id.xy), vec2f(0.06711056, 0.00583715))) + 0.61803399 * Q.frame);
  let S = F.sunDir;
  let E = textureSampleLevel(transLUT, smp, transUV(RG + 1.8, S.z), 0.0).rgb;
  let c = dot(dir, S);
  // single scattering with a silver lining, then two softer orders standing for light scattered many times
  let ph = vec3f(mix(hg(c, 0.75), hg(c, -0.2), 0.45), mix(hg(c, 0.38), hg(c, -0.1), 0.45), 1.0 / (4.0 * PI));
  var T = 1.0; var L = vec3f(0.0); var dist = 0.0; var ws = 0.0;
  var t = t0; var skip = true;
  t += dn * max(32.0, t * 0.007);
  for (var i = 0; i < 96 && t < t1 && T > 0.015; i++) {
    let st = max(32.0, t * 0.007);
    let p = F.camPos + dir * t;
    let d = dens(p, true);
    // long steps through clear air; on meeting a cloud, back to just after the last clear one
    if (skip) { if (d > 0.0) { skip = false; t = max(t - st * 1.5, t0); } else { t += st * 2.5; } continue; }
    if (d <= 0.0) { skip = true; t += st; continue; }
    var tau = 0.0; var ls = 35.0; var lp = 0.0;
    for (var k = 0; k < 5; k++) { lp += ls; tau += dens(p + S * lp, k < 2) * ls; ls *= 1.7; }
    tau *= EXT;
    let h = saturate((p.z - cBase()) / (cTop() - cBase()));
    let sun = ph.x * exp(-tau) + 0.55 * ph.y * exp(-tau * 0.35) + 0.42 * ph.z * exp(-tau * 0.12);
    let amb = atmo.skyAmbient.rgb / PI * mix(0.45, 1.0, sqrt(h)) + atmo.groundAmbient.rgb / PI * 0.45 * (1.0 - h);
    let a = 1.0 - exp(-d * EXT * st);
    let powder = mix(1.0, 1.0 - exp(-d * 6.0), 0.35 * saturate(0.5 - 0.5 * c));
    L += T * a * (E * sun * powder * 1.35 + amb);
    dist += T * a * t; ws += T * a;
    T *= 1.0 - a;
    t += st;
  }
  if (ws > 1e-4) {
    let dk = dist / ws / 1000.0;
    let w = sqrt(saturate(dk / F.apMaxKm));
    let ap = textureSampleLevel(apLUT, smp, vec3f(uv, w), 0.0).rgb;
    let aT = textureSampleLevel(apTLUT, smp, vec3f(uv, w), 0.0).rgb;
    let fade = 1.0 - smoothstep(38.0, 70.0, dk);
    L = (L * aT + ap * (1.0 - T)) * fade;
    T = mix(1.0, T, fade);
  }
  var o = vec4f(L, T);
  // the same piece of cloud in the last frames
  let dd = select(max(t0, 1000.0), dist / max(ws, 1e-4), ws > 1e-4);
  let pc = Q.vp * vec4f(F.camPos + dir * dd - Q.cam, 1.0);
  let pu = vec2f(pc.x, -pc.y) / max(pc.w, 1e-6) * 0.5 + 0.5;
  if (Q.keep > 0.0 && pc.w > 0.0 && all(pu > vec2f(0.0)) && all(pu < vec2f(1.0))) {
    let hd = textureLoad(histD, vec2i(pu * vec2f(dim)), 0).r;
    if (abs(log2(max(hd, 1.0) / max(far, 1.0))) < 0.35 || (hd > dd && far > dd)) { o = mix(o, textureSampleLevel(histC, smp, pu, 0.0), Q.keep); }
  }
  textureStore(outC, id.xy, o);
}

// light reaching the cloud base plane along the sun's direction, over one period (at time 0: the reader drifts it)
@compute @workgroup_size(8, 8) fn shadow(@builtin(global_invocation_id) id: vec3u) {
  let n = f32(textureDimensions(outS).x);
  let xy = (vec2f(id.xy) + 0.5) / n * PER + DRIFT * F.time;
  let S = F.sunDir;
  let len = (cTop() - cBase()) / max(S.z, 0.1);
  var tau = 0.0;
  for (var k = 0; k < 20; k++) {
    tau += dens(vec3f(xy, cBase()) + vec3f(S.xy, max(S.z, 0.1)) * (len * (f32(k) + 0.5) / 20.0), false) * len / 20.0;
  }
  textureStore(outS, id.xy, vec4f(0.16 + 0.84 * exp(-tau * EXT * 0.22), 0.0, 0.0, 1.0));
}
