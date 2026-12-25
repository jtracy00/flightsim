// Final pass: sky where nothing was drawn, aerial perspective over geometry, exposure, filmic tone
// map, sRGB encode. Prepended: frame.wgsl, atmo_common.wgsl.

@group(0) @binding(0) var<uniform> F: Frame;
@group(0) @binding(1) var hdr: texture_2d<f32>;
@group(0) @binding(2) var depthTex: texture_depth_multisampled_2d;
@group(0) @binding(3) var skyLUT: texture_2d<f32>;
@group(0) @binding(4) var apLUT: texture_3d<f32>;
@group(0) @binding(5) var transLUT: texture_2d<f32>;
@group(0) @binding(6) var smp: sampler;
@group(0) @binding(7) var apTLUT: texture_3d<f32>;
@group(0) @binding(8) var emisTex: texture_2d<f32>;
// metering (see meter() below): x = metered luminance, y = exposure gain in use, z = pixels metered, w = adapt rate
@group(0) @binding(9) var<storage, read_write> meterBuf: array<f32, 4>;

@group(0) @binding(10) var cloudC: texture_2d<f32>;     // clouds.wgsl: light (premultiplied) and transmittance, a third of the size
@group(0) @binding(11) var cloudD: texture_2d<f32>;     // how far each of its rays was allowed to go, m

// The clouds in front of a pixel dist m deep: the four nearest rays, those that ended at a similar depth
fn cloudsAt(uv: vec2f, dist: f32) -> vec4f {
  let dim = vec2f(textureDimensions(cloudC));
  let p = uv * dim - 0.5;
  let b = floor(p); let f = p - b;
  var s = vec4f(0.0); var w = 0.0; var best = vec4f(0.0, 0.0, 0.0, 1.0); var bd = 1.0e30;
  for (var k = 0; k < 4; k++) {
    let o = vec2f(f32(k & 1), f32(k >> 1));
    let c = vec2i(clamp(b + o, vec2f(0.0), dim - 1.0));
    let d = textureLoad(cloudD, c, 0).r;
    let q = textureLoad(cloudC, c, 0);
    let e = abs(log2(max(d, 1.0) / max(dist, 1.0)));
    let g = mix(1.0 - f.x, f.x, o.x) * mix(1.0 - f.y, f.y, o.y) * exp2(-e * 6.0);
    s += q * g; w += g;
    if (e < bd) { bd = e; best = q; }
  }
  if (w <= 0.02 && bd > 1.5) {      // beside the canopy bow all four met the bow: look a little further out
    for (var k = 0; k < 16; k++) {
      let a = f32(k) * 0.7854; let r = select(2.0, 4.0, k > 7);
      let c = vec2i(clamp(round(p + r * vec2f(cos(a), sin(a))), vec2f(0.0), dim - 1.0));
      let e = abs(log2(max(textureLoad(cloudD, c, 0).r, 1.0) / max(dist, 1.0)));
      if (e < bd - 0.5) { bd = e; best = textureLoad(cloudC, c, 0); }
    }
  }
  return select(best, s / max(w, 1e-6), w > 0.02);
}

fn h3(p: vec3f) -> vec3f {
  var v = vec3u(vec3i(p) + 4096) * 1664525u + 1013904223u;
  v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y;
  v = v ^ (v >> vec3u(16u));
  v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y;
  return vec3f(v & vec3u(0xffffu)) / 65535.0;
}
fn vn3(p: vec3f) -> f32 {
  let i = floor(p); var f = fract(p); f = f * f * (3.0 - 2.0 * f);
  var s = 0.0;
  for (var k = 0; k < 8; k++) { let o = vec3f(f32(k & 1), f32((k >> 1) & 1), f32(k >> 2)); let w = mix(1.0 - f, f, o); s += w.x * w.y * w.z * h3(i + o).x; }
  return s;
}
// one star a cell at most, on a sphere cut into cells; its brightness follows the real counts (each magnitude 2.5 times as many)
fn stars(d: vec3f, N: f32, share: f32, top: f32) -> vec3f {
  let p = d * N; let c = floor(p);
  var s = vec3f(0.0);
  let px = 2.0 * F.tanHalfFovY / F.viewport.y;
  for (var k = 0; k < 8; k++) {
    let o = c + vec3f(f32(k & 1), f32((k >> 1) & 1), f32(k >> 2)) - step(fract(p), vec3f(0.5));
    let h = h3(o); let g = h3(o + 311.0);
    if (g.x > share) { continue; }
    let q = normalize(o + 0.2 + 0.6 * h);
    let r = distance(q, d) / max(px, 0.0004);
    let m = top * pow(max(g.y, 0.004), -0.85) * 0.022;
    let tw = 1.0 + 0.35 * sin(F.time * (5.0 + 9.0 * g.z) + h.x * 40.0) * (1.0 - d.z);
    s += exp(-r * r * 2.4) * m * tw * mix(vec3f(1.0, 0.80, 0.62), vec3f(0.72, 0.84, 1.0), g.z);
  }
  return s;
}
// what stands beyond the air: the sun's disc, the moon and the stars, seen through it
fn heavens(d: vec3f, r: f32, town: f32) -> vec3f {
  let air = textureSampleLevel(transLUT, smp, transUV(r, d.z), 0.0).rgb;
  var o = vec3f(0.0);
  let S = F.wx[7].xyz; let M = F.wx[6].xyz;
  // the sun, darker toward its edge, and the glare round it in the eye (0.27 degrees of radius)
  let a = acos(clamp(dot(d, S), -1.0, 1.0)) / 0.00471;
  let aa = 2.0 * F.tanHalfFovY / F.viewport.y / 0.00471;
  if (S.z > -0.02) {
    let limb = 0.35 + 0.65 * sqrt(max(1.0 - a * a, 0.0));
    o += air * F.wx[5].rgb * (smoothstep(1.0 + aa, 1.0 - aa, a) * limb * 2.0e4 + 0.9 / (1.0 + a * a * 0.35) + 0.018 * exp(-a / 14.0));
  }
  // the moon, a little larger than life, lit from where the sun is
  let R = 0.0070;
  let u = normalize(cross(M, vec3f(0.0, 0.0, 1.0))); let v = cross(u, M);
  let q = vec2f(dot(d, u), dot(d, v)) / R;
  let q2 = dot(q, q);
  var hide = 1.0;
  if (dot(d, M) > 0.0) {
    if (q2 < 1.1) {
      let e = smoothstep(1.0, 1.0 - 4.0 * F.tanHalfFovY / F.viewport.y / R, sqrt(q2));
      let n = u * q.x + v * q.y - M * sqrt(max(1.0 - q2, 0.0));
      let sea = smoothstep(0.42, 0.62, vn3(vec3f(q * 1.9 + 3.0, 0.5)) * 0.65 + vn3(vec3f(q * 5.0, 7.5)) * 0.35);
      let ray = vn3(vec3f(q * 14.0, 2.5));
      let lit = smoothstep(-0.03, 0.22, dot(n, S));
      o += air * e * mix(1.0, 0.62, sea) * (0.86 + 0.28 * ray) * (lit + 0.012) * mix(vec3f(0.11), vec3f(0.42, 0.41, 0.38), F.wx[5].w);
      hide = 1.0 - e;
    }
    let ma = sqrt(q2);
    o += air * F.wx[5].w * saturate(0.5 - 0.5 * dot(M, S)) * vec3f(0.75, 0.88, 1.0) * (0.020 / (1.0 + ma * ma * 0.10) + 0.0022 * exp(-ma / 16.0));
  }
  if (F.wx[5].w > 0.0) {
    var st = stars(d, 22.0, 0.08, 0.95) + stars(d.yzx, 80.0, 0.022, 0.16);
    // the Milky Way: a ragged band of unresolved stars, split by dust
    let pole = normalize(vec3f(0.55, -0.35, 0.62));
    let b = dot(d, pole);
    let cl = vn3(d * 7.0) * 0.6 + vn3(d * 19.0) * 0.4;
    let dust = smoothstep(0.42, 0.62, vn3(d * 9.0 + 5.0)) * exp(-b * b * 260.0);
    st += vec3f(0.80, 0.88, 1.0) * 0.0016 * exp(-b * b * 34.0) * (0.35 + 1.1 * cl) * (1.0 - 0.75 * dust);
    // the towns' light in the air drowns the faint ones, most of all low down
    o += st * air * F.wx[5].w * hide * smoothstep(0.02, 0.45, d.z) / (1.0 + town * 400.0);
  }
  return o;
}

struct VO { @builtin(position) pos: vec4f, @location(0) uv: vec2f };

@vertex fn vs(@builtin(vertex_index) i: u32) -> VO {
  let p = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
  var o: VO;
  o.pos = vec4f(p * 2.0 - 1.0, 0.0, 1.0);
  o.uv = vec2f(p.x, 1.0 - p.y);
  return o;
}

fn aces(x: vec3f) -> vec3f {
  return saturate((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14));
}
const WB_LOW = 0.04;      // on the ground (0.38 took the gold out of the low sun there: Phase 20)
const WB_SKY = 0.38;      // on the sky and far land, whose shaded clouds stay slate blue in the evening photos
const CONTRAST = 0.5;
const VEIL = 0.65;
const TOWN = vec3f(1.0, 0.80, 0.55);
// Aerial perspective over a geometry pixel at view distance dist_km (the composite and the meter share it).
fn applyAP(c: vec3f, uv: vec2f, dist_km: f32) -> vec3f {
  let w = sqrt(saturate(dist_km / F.apMaxKm));
  let nz = f32(textureDimensions(apLUT).z);
  var ap = textureSampleLevel(apLUT, smp, vec3f(uv, w), 0.0);
  let aT = textureSampleLevel(apTLUT, smp, vec3f(uv, w), 0.0);      // a: the towns' light in the haze
  var apT = aT.rgb;
  let first = 0.5 / nz;
  if (w < first) { ap = mix(vec4f(0.0, 0.0, 0.0, 1.0), ap, w / first); apT = mix(vec3f(1.0), apT, w / first); }
  // Phase 20: a photograph's black point takes part of the veil off the middle distance (runways and woods 3-10 km off keep
  // their darks in the photos); toward the horizon it comes back whole, so far land still melts into the sky
  let veil = mix(VEIL, 1.0, max(smoothstep(8.0, 45.0, dist_km), F.wx[5].w));
  return c * apT + ap.rgb * veil + TOWN * aT.a;
}

// Metering: a camera (and the NAIP and photo references) sets exposure from the scene, so bright ground
// (desert soil, playa, snow) comes out at its photo brightness instead of high on the tone curve's shoulder.
// The hand-set exposure stays for everything else: the gain only turns down scenes brighter than METER_REF,
// fully (a scene twice as bright gets half the exposure). Meters geometry beyond 30 m (not the sky, not the
// jet or the cockpit) after aerial perspective, on a 64 x 40 grid; the gain eases toward its target.
// METER_REF: the brightest scene of the forest/suburb/city sheets at their own exposures (2026-12-21), so
// those keep gain 1; luke_dev's desert at exposure 6 meters 2x above it (exposure 3 matches its NAIP).
const METER_REF = 0.21;
const OPEN_UP = 0.6;
var<workgroup> mSum: array<f32, 256>;
var<workgroup> mW: array<f32, 256>;
@compute @workgroup_size(256) fn meter(@builtin(local_invocation_index) li: u32) {
  let dim = vec2f(textureDimensions(hdr));
  var s = 0.0;
  var wsum = 0.0;
  for (var k = li; k < 2560u; k += 256u) {
    let g = vec2f(f32(k % 64u) + 0.5, f32(k / 64u) + 0.5) / vec2f(64.0, 40.0);
    let px = vec2i(g * dim);
    let z = textureLoad(depthTex, px, 0);
    // cloud fills a pixel like ground does, but white: it may stand well over the middle of the scale
    let q = select(vec4f(0.0, 0.0, 0.0, 1.0), textureLoad(cloudC, vec2i(g * vec2f(textureDimensions(cloudC))), 0), F.cascadeSplits.w > 0.0);
    let cl = max(q.rgb, vec3f(0.0)) * 0.55;
    if (z <= 0.0) {
      if (q.a > 0.35) { continue; }
      s += log2(max(dot(cl * F.exposure, vec3f(0.2126, 0.7152, 0.0722)), 1e-4)); wsum += 1.0;
      continue;
    }
    let ndc = vec2f(g.x * 2.0 - 1.0, 1.0 - g.y * 2.0);
    let pw = F.invViewProj * vec4f(ndc, z, 1.0);
    let dist = length(pw.xyz / pw.w);
    if (dist < 30.0) { continue; }
    let c = applyAP(textureLoad(hdr, px, 0).rgb, g, dist / 1000.0) * q.a * F.exposure + cl * F.exposure;
    let y = dot(c, vec3f(0.2126, 0.7152, 0.0722));
    s += log2(max(y, 1e-4));
    wsum += 1.0;
  }
  mSum[li] = s;
  mW[li] = wsum;
  workgroupBarrier();
  for (var st = 128u; st > 0u; st >>= 1u) {
    if (li < st) { mSum[li] += mSum[li + st]; mW[li] += mW[li + st]; }
    workgroupBarrier();
  }
  if (li == 0u) {
    var tgt = 1.0;
    var lm = 0.0;
    if (mW[0] > 64.0) {
      lm = exp2(mSum[0] / mW[0]);
      // under a dark deck a camera opens up, part of the way
      // snow is meant to come out white, not the middle grey a meter makes of it: open up, as one does with a camera
      let snowy = exp2(0.7 * saturate(F.season[2].x * 1.4) * F.season[0].x);
      tgt = clamp(METER_REF * snowy / lm, 0.25, 1.0 + 0.55 * saturate((0.6 - F.wx[3].w) / 0.45) * F.wx[0].w);
      // Phase 20: over dark ground (forest, streets in shade) and under a low sun it opens up too, part of the way, as the
      // photographs of such places show; not at night, whose dark is meant
      let up = (1.0 - F.wx[5].w) * (1.0 - 0.8 * F.wx[1].x);                               // (through dusk too: the ground is no black cut-out in its photos; a storm's dark is meant)
      let open = min(pow(max(METER_REF * snowy / lm, 1.0), OPEN_UP), mix(mix(2.2, 2.8, smoothstep(-0.03, 0.06, F.wx[7].z)), 1.75, smoothstep(0.17, 0.42, F.wx[7].z)));
      tgt = max(tgt, mix(1.0, open, up) * step(1.0, METER_REF * snowy / lm));
    }
    let g0 = meterBuf[1];
    let g = select(mix(g0, tgt, saturate(meterBuf[3])), tgt, g0 <= 0.0);
    meterBuf[0] = lm;
    meterBuf[1] = g;
    meterBuf[2] = mW[0];
  }
}

// ---- wet ground (Phase 19): world.wgsl leaves how wet a pixel is in the scene's alpha (1 + film, 2 = standing water); here
// it mirrors what stands on the screen behind it. Rain photographs as this, not as streaks: a dark road with the trees, poles
// and sky smeared down it (reference/weather/photos).
struct Atmo { skyAmbient: vec4f, groundAmbient: vec4f, clear: vec4f };
@group(0) @binding(12) var<storage, read> atmo: Atmo;
fn hh(q: vec2f) -> f32 { return fract(sin(dot(q, vec2f(127.1, 311.7))) * 43758.5453); }
fn vv(q: vec2f) -> f32 {
  let i = floor(q); var f = fract(q); f = f * f * (3.0 - 2.0 * f);
  return mix(mix(hh(i), hh(i + vec2f(1.0, 0.0)), f.x), mix(hh(i + vec2f(0.0, 1.0)), hh(i + vec2f(1.0, 1.0)), f.x), f.y);
}
fn mirrorSky(R: vec3f) -> vec3f {
  let d = normalize(vec3f(R.xy, max(R.z, 0.02)));
  let L = textureSampleLevel(skyLUT, smp, skyViewUV(RG + max(F.camPos.z, 0.0) / 1000.0, d.z, lightViewCos(d, F.sunDir)), 0.0).rgb;
  return mix(L, atmo.skyAmbient.rgb * (0.75 + 0.5 * d.z), atmo.skyAmbient.w);
}
fn toPx(ndc: vec2f) -> vec2i { return vec2i(vec2f(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5) * F.viewport); }
fn wetGround(c: vec3f, film: f32, rel: vec3f, frag: vec2f) -> vec3f {
  let dist = length(rel); let V = -rel / dist; let w = rel.xy + F.camPos.xy;
  let px = dist * 2.0 * F.tanHalfFovY / F.viewport.y; let foot = px / max(V.z, 0.04);
  // looked down on from afar it mirrors next to nothing
  if (dist > 250.0 && (0.02 + 0.98 * pow(1.0 - V.z, 5.0)) * film < 0.03) { return c; }
  let pool = smoothstep(0.80, 0.97, film);
  // the stones of the paving break a thin film up; standing water lies flat until a drop strikes it
  var g = vec2f(0.0);
  let k1 = saturate(1.0 - foot / 0.016) * (1.0 - pool); let k2 = saturate(1.0 - foot / 0.30) * (1.0 - 0.9 * pool);
  if (k1 > 0.0) { let q = w * 42.0; let a = vv(q); g += (vec2f(vv(q + vec2f(0.35, 0.0)), vv(q + vec2f(0.0, 0.35))) - a) * 0.22 * k1; }
  if (k2 > 0.0) { let q = w * 5.0; let a = vv(q); g += (vec2f(vv(q + vec2f(0.3, 0.0)), vv(q + vec2f(0.0, 0.3))) - a) * 0.055 * k2; }
  let hit = saturate((0.06 - foot) / 0.04) * F.wx[2].x * mix(0.35, 1.0, pool);
  if (hit > 0.0) {
    for (var n = 0; n < 2; n++) {       // two sets of drops, each cell struck again and again at its own time
      let q = w * select(4.1, 6.7, n == 1) + f32(n) * 37.0; let c0 = floor(q); let s = hh(c0 + 3.0) * 9.0; let t = F.time * 1.6 + s; let e = floor(t); let ph = t - e;
      let r = fract(q) - 0.28 - 0.44 * vec2f(hh(c0 + e), hh(c0 + e + 17.0)); let d = length(r); let x = (d - ph * 0.42) * 15.0;
      g += r / max(d, 0.02) * sin(x * 3.6) * exp(-x * x) * (1.0 - ph) * (1.0 - ph) * 0.30 * hit;
    }
  }
  let N = normalize(vec3f(-g, 1.0));
  let fr = (0.02 + 0.98 * pow(1.0 - saturate(dot(N, V)), 5.0)) * film;
  if (fr < 0.016) { return c; }
  var R = reflect(-V, N); R.z = max(R.z, 0.008); R = normalize(R);
  let sky = mirrorSky(R);
  if (dist > 600.0) { return c * (1.0 - fr) + sky * fr; }
  // walk the mirrored ray over the screen
  let a = F.viewProj * vec4f(rel, 1.0); let bd = F.viewProj * vec4f(R, 0.0);
  var L = 600.0; if (bd.w < 0.0) { L = min(L, (a.w - 0.2) / -bd.w); }
  let b = a + bd * L; let s0 = a.xyz / a.w; let s1 = b.xyz / max(b.w, 0.05); let ds = s1 - s0;
  let lim = min(min(select((sign(ds.x) - s0.x) / ds.x, 9.0, abs(ds.x) < 1e-5), select((sign(ds.y) - s0.y) / ds.y, 9.0, abs(ds.y) < 1e-5)), 1.0);
  let jit = fract(52.9829189 * fract(dot(frag, vec2f(0.06711056, 0.00583715))));
  const N1 = 10;
  var pr = s0; var found = false; var tp = 0.0;
  for (var i = 0; i < N1; i++) {
    let u = (f32(i) + 0.35 + 0.65 * jit) / f32(N1); let t = u * lim;
    let p = s0 + ds * t; let zs = textureLoad(depthTex, toPx(p.xy), 0);
    if (zs > p.z * 1.01 && zs < p.z * 1.6 + 2e-5) {
      var lo = tp; var hi = t;
      for (var m = 0; m < 3; m++) { let mid = 0.5 * (lo + hi); let q = s0 + ds * mid; if (textureLoad(depthTex, toPx(q.xy), 0) > q.z) { hi = mid; } else { lo = mid; } }
      pr = s0 + ds * hi; found = true; break;
    }
    tp = t;
  }
  if (!found) { pr = s1; }
  // slopes too fine to see smear the picture down the road
  let rough = mix(0.050, 0.006, pool) + 0.02 * F.wx[2].x * pool;
  let span = 2.0 * rough / F.tanHalfFovY * (0.3 + 0.7 * saturate(foot / 0.3));
  var sum = vec3f(0.0); let zh = pr.z;
  for (var k = 0; k < 4; k++) {
    let q = pr.xy + vec2f(0.0, (f32(k) - 1.5 + (jit - 0.5) * 0.6) * 0.65 * span);
    if (abs(q.x) >= 1.0 || abs(q.y) >= 1.0) { sum += sky; continue; }
    let i = toPx(q); let zs = textureLoad(depthTex, i, 0);
    var v = sky;
    if (zs > 0.0) { if (zs < zh * 1.6 || !found) { if (found || zs < s0.z * 0.8) { v = textureLoad(hdr, i, 0).rgb; } } else { v = textureLoad(hdr, toPx(pr.xy), 0).rgb; } }
    let em = textureLoad(emisTex, i, 0); v += em.rgb * (1.0 - em.a);
    sum += v;
  }
  let edge = smoothstep(1.0, 0.85, abs(pr.x)) * smoothstep(1.0, 0.9, pr.y) * smoothstep(600.0, 400.0, dist);
  return c * (1.0 - fr) + mix(sky, sum / 4.0, edge) * fr;
}

// Contact shading (Phase 20): where walls, wheels, trunks and kerbs meet the ground the sky is hidden and the shadow map is too
// coarse to say so. The depth stored is 1 / distance, straight across any flat surface on the screen: the pixel's own plane
// follows from its neighbours, and what stands over that plane within CONTACT_M of it hides sky. Only where that reach is worth
// three pixels, so nothing is spent from the air.
const CONTACT_M = 0.9;
const CONTACT_K = 1.35;
fn dz(p: vec2i) -> f32 { return textureLoad(depthTex, p, 0); }
const CONTACT_D = array<vec2f, 8>(vec2f(1.0000, 0.0000), vec2f(-0.7374, 0.6755), vec2f(0.0874, -0.9962), vec2f(0.6084, 0.7936), vec2f(-0.9847, -0.1742), vec2f(0.8437, -0.5367), vec2f(-0.2596, 0.9657), vec2f(-0.4609, -0.8874));
fn contact(px: vec2f, z: f32, dist: f32) -> f32 {
  let rp = CONTACT_M / dist * F.viewport.y / (2.0 * F.tanHalfFovY);
  if (rp < 3.0 || dist < 4.0) { return 1.0; }
  let r = min(rp, 80.0); let rm = CONTACT_M * r / rp; let c = vec2i(px);
  let xa = z - dz(c - vec2i(2, 0)); let xb = dz(c + vec2i(2, 0)) - z; let ya = z - dz(c - vec2i(0, 2)); let yb = dz(c + vec2i(0, 2)) - z;
  let gr = 0.5 * vec2f(select(xb, xa, abs(xa) < abs(xb)), select(yb, ya, abs(ya) < abs(yb))) / z;      // per pixel
  let k = dist / rm; let sq = 1.0 / sqrt(1.0 + dot(gr, gr) * r * r * k * k);
  let j = fract(52.9829189 * fract(dot(px, vec2f(0.06711056, 0.00583715)))) - 0.5;
  var o = 0.0;
  let lim = F.viewport - 1.0;
  for (var n = 0; n < 8; n++) {
    let d = CONTACT_D[n] * r * sqrt((f32(n) + 0.6 + 0.8 * j) / 8.0);
    let p = px + d;
    if (any(p < vec2f(0.0)) || any(p > lim)) { continue; }
    let q = dz(vec2i(p)) / z - 1.0;
    let h = (q - dot(gr, d)) * k * sq;                       // height over the pixel's plane, shares of the reach
    o += smoothstep(0.14, 0.45, h) * smoothstep(1.5, 1.0, q * k);
  }
  return 1.0 - min(CONTACT_K * o / 8.0, 0.62) * smoothstep(3.0, 7.0, rp);
}

fn toSRGB(c: vec3f) -> vec3f {
  return select(1.055 * pow(c, vec3f(1.0 / 2.4)) - 0.055, c * 12.92, c <= vec3f(0.0031308));
}

// the light as the camera takes it: colour lost in the dark, white balance, exposure
fn grade(c0: vec3f, zdist: f32) -> vec3f {
  var c = c0;
  let r = RG + max(F.camPos.z, 0.0) / 1000.0;
  let lowS = smoothstep(0.34, 0.10, F.wx[7].z);
  // eyes and film lose colour in the dark, blue last
  c = mix(c, dot(c, vec3f(0.18, 0.60, 0.22)) * vec3f(0.74, 0.92, 1.30), 0.55 * F.wx[5].w * (1.0 - smoothstep(0.008, 0.055, max(c.r, max(c.g, c.b)) * F.exposure)));
  // a camera's white balance goes part of the way to a low sun's colour, as the photos show (reference/sky)
  let warm = textureSampleLevel(transLUT, smp, transUV(r, max(F.wx[7].z, 0.06)), 0.0).rgb;
  c *= mix(vec3f(1.0), pow(vec3f(dot(warm, vec3f(0.2126, 0.7152, 0.0722))) / warm, vec3f(mix(WB_LOW, WB_SKY, smoothstep(1500.0, 20000.0, zdist)))), lowS * smoothstep(-0.03, 0.05, F.wx[7].z));
  // after sunset the light is the high blue sky's: film and cameras set for day record it blue
  c *= mix(vec3f(1.0), vec3f(0.80, 1.0, 1.30), smoothstep(0.03, -0.03, F.wx[7].z) * (1.0 - F.wx[5].w));
  return c * F.exposure * max(meterBuf[1], 0.01);
}
// ... and as film shows it
fn film(x0: vec3f, frag: vec2f) -> vec4f {
  var x = x0;
  let lowS = smoothstep(0.34, 0.10, F.wx[7].z);
  // film's toe: at night the unlit parts of a picture fall to black (reference/night)
  if (F.wx[5].w > 0.0) { let l = dot(x, vec3f(0.2126, 0.7152, 0.0722)); x *= mix(1.0, (l + 0.002) / (l + 0.020), F.wx[5].w); }
  var t = aces(x);
  // the curve bends each channel by itself, which turns a red sun's orange into yellow: near the horizon keep the light's own hue
  let mx = max(max(x.r, x.g), max(x.b, 1e-6));
  let hue = x / mx * aces(vec3f(mx)).x;
  let white = smoothstep(2.0, 60.0, mx);
  t = mix(t, mix(hue, vec3f(aces(vec3f(mx)).x), white * 0.5), 0.40 * lowS);
  // a print's contrast (Phase 20: the reference photos' darkest tenth stands at 15-50 of 255 and their lightest at 210-250,
  // where the bare curve left 50-100 and 195-205). On the brightness, half of it on the colours, so greens don't turn neon.
  let sg = toSRGB(t); let l0 = dot(sg, vec3f(0.2126, 0.7152, 0.0722)); let l1 = mix(l0, l0 * l0 * (3.0 - 2.0 * l0), CONTRAST * (1.0 - F.wx[5].w));
  let ch = mix(sg, sg * sg * (3.0 - 2.0 * sg), CONTRAST * (1.0 - F.wx[5].w));
  // dither against banding in the sky gradient
  let n = fract(sin(dot(frag, vec2f(12.9898, 78.233))) * 43758.5453) - 0.5;
  t = saturate(mix(ch, sg * l1 / max(l0, 1e-4), 0.5)) + n / 255.0;
  return vec4f(t, 1.0);
}

fn scene(i: VO) -> vec3f {
  let px = vec2i(i.pos.xy);
  let c4 = textureLoad(hdr, px, 0);
  var c = c4.rgb;
  // MSAA: the HDR target is the resolved average of geometry samples and the black clear colour. Count the
  // sky samples so silhouette pixels (leaves, poles, roof edges against the sky) blend with the sky instead
  // of darkening toward black. Geometry depth = the nearest covered sample (reverse-Z: largest).
  let ns = textureNumSamples(depthTex);
  let z0 = textureLoad(depthTex, px, 0);
  let z1 = textureLoad(depthTex, px, i32(ns - 1u));
  var nsky = select(0u, ns, z0 <= 0.0);
  var z = z0;
  if ((z0 <= 0.0) != (z1 <= 0.0)) {   // silhouette pixel: count sky samples (interior pixels skip this)
    nsky = 0u; z = 0.0;
    for (var k = 0u; k < ns; k++) {
      let zk = textureLoad(depthTex, px, i32(k));
      if (zk <= 0.0) { nsky++; } else { z = max(z, zk); }
    }
  }
  let fsky = f32(nsky) / f32(ns);
  let ndc = vec2f(i.uv.x * 2.0 - 1.0, 1.0 - i.uv.y * 2.0);
  let pd = F.invViewProj * vec4f(ndc, 0.5, 1.0);
  let dir = normalize(pd.xyz / pd.w);
  let r = RG + max(F.camPos.z, 0.0) / 1000.0;
  var sky = textureSampleLevel(skyLUT, smp, skyViewUV(r, dir.z, lightViewCos(dir, F.sunDir)), 0.0).rgb;
  var town = 0.0;
  if (F.wx[4].w > 0.0) { town = textureSampleLevel(apTLUT, smp, vec3f(i.uv, 1.0), 0.0).a; sky += TOWN * town; }
  if (fsky > 0.0) {
    if (raySphere(vec3f(0.0, 0.0, r), dir, RG) < 0.0) { sky += heavens(dir, r, town); }
  }
  var zdist = 1.0e9;
  if (nsky > 0u && F.cascadeSplits.w > 0.0) { let q = cloudsAt(i.uv, 1.0e9); sky = sky * q.a + q.rgb; }   // the clouds behind an edge are not those in front of it
  if (nsky == ns) {
    c += sky;                // (lamps drawn against the sky are already in it)
  } else {
    c = c / (1.0 - fsky);   // un-mix the black clear: average of the geometry samples only
    let pw = F.invViewProj * vec4f(ndc, z, 1.0);
    let dist = length(pw.xyz / pw.w) / 1000.0;
    if (c4.a > 1.01) { c = wetGround(c, min(c4.a - 1.0, 1.0), pw.xyz / pw.w, i.pos.xy); }
    if (dist < 0.22 && nsky == 0u) { c *= contact(i.pos.xy, z, dist * 1000.0); }
    c = applyAP(c, i.uv, dist);
    zdist = dist * 1000.0;
    if (F.cascadeSplits.w > 0.0) { let q = cloudsAt(i.uv, zdist); c = c * q.a + q.rgb; }
    c = mix(c, sky, fsky);
  }
  // emissive light (afterburner plumes): already depth-tested; dimmed by the same haze as what is behind it
  // its alpha hides what is behind (power wires; 0 for light)
  let em = textureLoad(emisTex, px, 0);
  c = c * (1.0 - saturate(em.a)) + em.rgb;
  c = max(c, vec3f(0.0));
  return grade(c, zdist);
}
@fragment fn fs(i: VO) -> @location(0) vec4f { return film(scene(i), i.pos.xy); }

// ---- below full size (WORKPLAN 21): the world is drawn small and brought up (upscale.wgsl) before the film curve; the jet and
// the cockpit are a layer of their own at the window's full size, laid over it here
fn pack(x: vec3f) -> vec3f { let m = max(x, vec3f(0.0)); return sqrt(m / (1.0 + max(m.r, max(m.g, m.b)))); }
fn unpack(e: vec3f) -> vec3f { let m = e * e; return m / max(1.0 - max(m.r, max(m.g, m.b)), 2e-4); }
@fragment fn fsSmall(i: VO) -> @location(0) vec4f { return vec4f(pack(scene(i)), 1.0); }

@group(0) @binding(13) var big: texture_2d<f32>;            // the world, brought up, packed
@group(0) @binding(14) var layerC: texture_2d<f32>;         // jet and cockpit: light (premultiplied), cover
@group(0) @binding(15) var layerZ: texture_depth_multisampled_2d;
@group(0) @binding(16) var<uniform> U: vec4f;               // sharpness, the eye is in the cockpit, -, -
@fragment fn fsFinal(i: VO) -> @location(0) vec4f {
  // robust contrast-adaptive sharpening, after AMD's FSR 1 (MIT)
  let p = vec2i(i.pos.xy); let hi = vec2i(textureDimensions(big)) - 1;
  let l = textureLoad(layerC, p, 0); var a = saturate(l.a);
  var x = vec3f(0.0);
  if (a < 0.999) {
    let e = textureLoad(big, p, 0).rgb;
    let b = textureLoad(big, max(p - vec2i(0, 1), vec2i(0)), 0).rgb; let d = textureLoad(big, max(p - vec2i(1, 0), vec2i(0)), 0).rgb;
    let f = textureLoad(big, min(p + vec2i(1, 0), hi), 0).rgb; let h = textureLoad(big, min(p + vec2i(0, 1), hi), 0).rgb;
    let mn = min(min(b, d), min(f, h)); let mx = max(max(b, d), max(f, h));
    let lo = min(mn, e) / max(4.0 * mx, vec3f(1e-4)); let up = (1.0 - max(mx, e)) / min(4.0 * mn - 4.0, vec3f(-1e-4));
    let q = max(-lo, up); let w = max(-0.1875, min(max(q.r, max(q.g, q.b)), 0.0)) * U.x;
    x = unpack((w * (b + d + f + h) + e) / (4.0 * w + 1.0));
  }
  if (a > 0.0 || l.r + l.g + l.b > 0.0) {
    var c = l.rgb; let k = vec2i(i.uv * F.viewport);
    if (U.y < 0.5) {
      // seen from outside, the world can stand before the jet; flames, vapour and rain are in the small picture's light
      let z = max(textureLoad(layerZ, p, 0), textureLoad(layerZ, p, 3));
      if (textureLoad(depthTex, k, 0) > z * 1.03) { a = 0.0; c = vec3f(0.0); }
      let em = textureLoad(emisTex, k, 0); c = c * (1.0 - saturate(em.a)) + em.rgb * a;
      if (a >= 0.999) { x = vec3f(0.0); }
    }
    x = x * (1.0 - a) + grade(max(c, vec3f(0.0)), 20.0);
  }
  return film(x, i.pos.xy);
}
// the small picture starts with what the layer wholly covers, two pixels in from its edge: nothing is shaded behind it
struct MO { @location(0) c: vec4f, @builtin(frag_depth) z: f32 };
@fragment fn fsMask(i: VO) -> MO {
  let dim = vec2f(textureDimensions(layerC)); let s = 2.2 / F.viewport; let hi = vec2i(dim) - 1;
  let p = vec2i(i.uv * dim); let c = textureLoad(layerC, p, 0);
  if (c.a < 0.995) { discard; }
  var z = textureLoad(layerZ, p, 0);
  for (var k = 0; k < 8; k++) {
    let o = array<vec2f, 8>(vec2f(-1.0, -1.0), vec2f(0.0, -1.0), vec2f(1.0, -1.0), vec2f(-1.0, 0.0), vec2f(1.0, 0.0), vec2f(-1.0, 1.0), vec2f(0.0, 1.0), vec2f(1.0, 1.0))[k];
    let q = clamp(vec2i((i.uv + o * s) * dim), vec2i(0), hi);
    if (textureLoad(layerC, q, 0).a < 0.995) { discard; }
    z = min(z, textureLoad(layerZ, q, 0));
  }
  if (z <= 0.0) { discard; }
  return MO(vec4f(c.rgb, 1.0), z);
}
