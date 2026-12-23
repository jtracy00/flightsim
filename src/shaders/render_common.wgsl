// Shared by every scene shader: frame constants, sun and sky light, shadows, noise.
// (prepended after frame.wgsl and atmo_common.wgsl)

struct Atmo { skyAmbient: vec4f, groundAmbient: vec4f, clear: vec4f };   // skyAmbient.w: share of the sky behind cloud

@group(0) @binding(0) var<uniform> F: Frame;
@group(0) @binding(1) var shadowMap: texture_depth_2d_array;
@group(0) @binding(2) var shadowSmp: sampler_comparison;
@group(0) @binding(3) var transLUT: texture_2d<f32>;
@group(0) @binding(4) var linSmp: sampler;
@group(0) @binding(5) var<storage, read> atmo: Atmo;
@group(0) @binding(6) var skyLUT: texture_2d<f32>;
@group(0) @binding(7) var cloudT: texture_2d<f32>;
@group(0) @binding(8) var repSmp: sampler;
@group(0) @binding(9) var lampT: texture_2d_array<f32>;
@group(0) @binding(10) var seasonT: texture_2d_array<f32>;

fn camRadiusKm() -> f32 { return RG + max(F.camPos.z, 0.0) / 1000.0; }

// Sun illuminance arriving at elevation z (m).
fn sunLight(z: f32) -> vec3f {
  let r = RG + max(z, 0.0) / 1000.0;
  return textureSampleLevel(transLUT, linSmp, transUV(r, F.sunDir.z), 0.0).rgb * risen(r, F.sunDir.z) * F.wx[5].rgb;
}

// Sky radiance in direction dir as seen from the camera (no sun disc).
fn skyRadiance(dir: vec3f) -> vec3f {
  let uv = skyViewUV(camRadiusKm(), dir.z, lightViewCos(dir, F.sunDir));
  let L = textureSampleLevel(skyLUT, linSmp, uv, 0.0).rgb;
  // a closed deck is what reflections see: grey, brighter overhead
  return mix(L, atmo.skyAmbient.rgb * (0.75 + 0.5 * max(dir.z, 0.0)), atmo.skyAmbient.w);
}

fn ambientFor(n: vec3f) -> vec3f {
  // a white landscape throws the light back: up onto walls, and from slopes, banks and trees into the shade
  let s = F.season[2].x;
  return atmo.skyAmbient.rgb * (0.5 + 0.5 * n.z) + atmo.groundAmbient.rgb * ((0.5 - 0.5 * n.z) * (1.0 + 4.0 * s) + 0.75 * s);
}

// Sunlight left by the clouds (clouds.wgsl shadow, PER): the shadow map holds the low deck seen from its base plane along
// the sun, so a point looks up where its own sun ray crosses that plane. Low suns see too much cloud for that: the sky's mean.
fn cloudShade(world: vec3f) -> f32 {
  if (F.cascadeSplits.w <= 0.0) { return 1.0; }
  if (F.wx[0].z <= 0.01) { return F.wx[7].w; }
  let h = world.z - F.cascadeTexel.w;
  let q = world.xy + F.sunDir.xy * (F.wx[0].x - h) / max(F.sunDir.z, 0.1) - F.wx[4].xy * F.time;
  let t = textureSampleLevel(cloudT, repSmp, q / 49152.0, 0.0).r * F.wx[7].w;
  return mix(mix(F.wx[3].w, t, smoothstep(0.03, 0.12, F.sunDir.z)), F.wx[7].w, smoothstep(F.wx[0].x, min(F.wx[0].y, F.wx[0].x + 2500.0), h));
}

// Sunlight at the jet, clouds over it included (its shaders have their own shadow map and are never far from the camera).
fn jetSun(z: f32) -> vec3f { return sunLight(z) * cloudShade(vec3f(F.camPos.xy, z)); }
// Sunlight the surroundings bounce about: what the sky lets through on average.
fn sunFill(z: f32) -> vec3f { return sunLight(z) * F.wx[3].w; }

// Sunlight arriving at a point: scene shadows and clouds. 1 = lit.
fn shadowAt(world: vec3f, n: vec3f) -> f32 {
  if (F.isShadow > 0.5) { return 1.0; }
  return shadowMapAt(world, n) * cloudShade(world);
}
fn shadowAt1(world: vec3f, n: vec3f) -> f32 { return shadowMapAt1(world, n) * cloudShade(world); }

// Cascaded shadow lookup, 3x3 PCF. 1 = lit.
fn shadowMapAt(world: vec3f, n: vec3f) -> f32 {
  let d = dot(world - F.camPos, F.camFwd);
  var c = 0u;
  if (d > F.cascadeSplits.x) { c = 1u; }
  if (d > F.cascadeSplits.y) { c = 2u; }
  if (d > F.cascadeSplits.z) { return 1.0; }
  let texel = F.cascadeTexel[c];
  let nl = select(n, -n, dot(n, F.sunDir) < 0.0);
  let p = world + nl * texel * 1.2 + F.sunDir * texel * 0.5 - F.camPos;
  let s = F.shadowVP[c] * vec4f(p, 1.0);
  let uv = s.xy * vec2f(0.5, -0.5) + 0.5;
  if (any(uv < vec2f(0.0)) || any(uv > vec2f(1.0)) || s.z > 1.0) { return 1.0; }
  let ts = 1.0 / vec2f(textureDimensions(shadowMap));
  // 4 bilinear compare taps half a texel either side: a smooth 3-texel tent (the 3 x 3 grid it replaced spread
  // over 4 texels at more than twice the fetches)
  var sum = 0.0;
  for (var y = 0; y < 2; y++) {
    for (var x = 0; x < 2; x++) {
      sum += textureSampleCompareLevel(shadowMap, shadowSmp, uv + (vec2f(f32(x), f32(y)) - 0.5) * ts, c, s.z);
    }
  }
  let sh = sum * 0.25;
  // fade out over the last 10% of the last cascade
  let fade = saturate((F.cascadeSplits.z - d) / (0.1 * F.cascadeSplits.z));
  return mix(1.0, sh, fade);
}

// One bilinear compare tap (2 x 2 texels) instead of four: for foliage, whose own leaf detail hides the filter's width.
fn shadowMapAt1(world: vec3f, n: vec3f) -> f32 {
  let d = dot(world - F.camPos, F.camFwd);
  var c = 0u;
  if (d > F.cascadeSplits.x) { c = 1u; }
  if (d > F.cascadeSplits.y) { c = 2u; }
  if (d > F.cascadeSplits.z) { return 1.0; }
  let texel = F.cascadeTexel[c];
  let nl = select(n, -n, dot(n, F.sunDir) < 0.0);
  let s = F.shadowVP[c] * vec4f(world + nl * texel * 1.2 + F.sunDir * texel * 0.5 - F.camPos, 1.0);
  let uv = s.xy * vec2f(0.5, -0.5) + 0.5;
  if (any(uv < vec2f(0.0)) || any(uv > vec2f(1.0)) || s.z > 1.0) { return 1.0; }
  let sh = textureSampleCompareLevel(shadowMap, shadowSmp, uv, c, s.z);
  return mix(1.0, sh, saturate((F.cascadeSplits.z - d) / (0.1 * F.cascadeSplits.z)));
}

fn lampMap(k: u32, p: vec2f) -> vec4f {
  let W = F.lamp[k];
  if (W.z <= 0.0) { return vec4f(0.0); }
  return textureSampleLevel(lampT, linSmp, (p - W.xy) / W.z * vec2f(0.5, -0.5) + 0.5, k, 0.0);
}
// Lamplight on a surface (src/night.ts): the maps hold what falls on level ground; walls take half of it, and what stands
// higher than the lamps (roofs over a wall light, crowns) next to nothing.
fn lampLight(world: vec3f, n: vec3f) -> vec3f {
  if (F.wx[4].w <= 0.0 || F.isShadow > 0.5) { return vec3f(0.0); }
  // the finest map that reaches here (each follows the camera in steps of an eighth), fading into the next at its edge
  let o = abs(world.xy - F.camPos.xy); let m = max(max(o.x, o.y), 1.0) / 440.0;
  let k = u32(clamp(ceil(log2(m) * 0.5), 0.0, 3.0));
  var t = lampMap(k, world.xy);
  let e = m / exp2(2.0 * f32(k));
  if (e > 0.84 && k < 3u) { t = mix(t, lampMap(k + 1u, world.xy), smoothstep(0.84, 1.0, e)); }
  let dz = world.z - F.lamp[0].w - t.a / max(dot(t.rgb, vec3f(0.3333)), 1e-6);
  let face = max(n.z, 0.0) + 0.55 * (1.0 - abs(n.z));
  var c = t.rgb * face * (1.0 - 0.96 * smoothstep(-1.2, 1.0, dz)) * 0.55 * F.wx[4].w;
  if (F.lamp[4].w > 0.0) {
    let r = world - F.lamp[4].xyz; let d2 = dot(r, r) + 1.0; let u = r / sqrt(d2);
    c += vec3f(1.0, 0.93, 0.80) * F.lamp[4].w / d2 * smoothstep(0.955, 0.998, dot(u, F.lamp[5].xyz)) * saturate(0.1 + dot(n, -u));
  }
  return c;
}

// Lambert + GGX under sun + sky ambient. albedo linear, f0 scalar reflectance at normal incidence.
fn shade(albedo: vec3f, n: vec3f, v: vec3f, world: vec3f, rough: f32, f0: f32, shadow: f32) -> vec3f {
  let L = F.sunDir;
  let E = sunLight(world.z);
  let ndl = max(dot(n, L), 0.0);
  let diffuse = albedo / PI * E * ndl * shadow;
  let h = normalize(L + v);
  let ndh = max(dot(n, h), 0.0);
  let ndv = max(dot(n, v), 1e-3);
  let a = max(rough * rough, 0.02);
  let a2 = a * a;
  let dd = ndh * ndh * (a2 - 1.0) + 1.0;
  let D = a2 / (PI * dd * dd);
  let k = (rough + 1.0) * (rough + 1.0) / 8.0;
  let G = ndl / (ndl * (1.0 - k) + k) * ndv / (ndv * (1.0 - k) + k);
  let Fr = f0 + (1.0 - f0) * pow(1.0 - max(dot(h, v), 0.0), 5.0);
  let spec = D * G * Fr / (4.0 * ndv * max(ndl, 1e-3)) * E * ndl * shadow;
  return diffuse + spec + albedo * (ambientFor(n) + lampLight(world, n) / PI);
}

// ---- value noise (same constants as the UE materials, so patterns match)
fn h21(q: vec2f) -> f32 { return fract(sin(dot(q, vec2f(127.1, 311.7))) * 43758.5453); }
fn vn(q: vec2f) -> f32 {
  let i = floor(q);
  var f = fract(q);
  f = f * f * (3.0 - 2.0 * f);
  return mix(mix(h21(i), h21(i + vec2f(1.0, 0.0)), f.x), mix(h21(i + vec2f(0.0, 1.0)), h21(i + vec2f(1.0, 1.0)), f.x), f.y);
}
fn fbm(q0: vec2f) -> f32 {
  var q = q0; var a = 0.5; var s = 0.0;
  for (var k = 0; k < 4; k++) { s += a * vn(q); q = q * 2.03 + 17.1; a *= 0.5; }
  return s;
}
fn crack(q: vec2f) -> f32 {
  let i = floor(q);
  let f = fract(q);
  var d1 = 8.0; var d2 = 8.0;
  for (var y = -1; y <= 1; y++) {
    for (var x = -1; x <= 1; x++) {
      let o = vec2f(f32(x), f32(y));
      let r = o + vec2f(h21(i + o), h21(i + o + 5.3)) - f;
      let d = dot(r, r);
      if (d < d1) { d2 = d1; d1 = d; } else if (d < d2) { d2 = d; }
    }
  }
  return sqrt(d2) - sqrt(d1);
}
// weight of a feature of size s metres given a pixel footprint fw: 1 when a pixel is < s/4, 0 when > s
fn oct(s: f32, fw: f32) -> f32 { return saturate((s - fw) / (0.75 * s)); }

// Aged asphalt (port of GN::asphalt)
fn asphalt(p: vec2f, tone: vec3f, fw: f32, seed: f32) -> vec3f {
  let l = dot(tone, vec3f(0.3, 0.59, 0.11)) * 1.25;
  var c = l * vec3f(0.95, 0.965, 1.0);
  c *= 1.0 + (fbm(p * 0.03 + seed) - 0.5) * 0.22;
  c *= 1.0 + (vn(p * 0.4 + seed) - 0.5) * 0.12 * oct(1.0, fw);
  c *= 1.0 + (h21(floor(p * 55.0)) - 0.5) * 0.3 * oct(0.025, fw) + (h21(floor(p * 140.0) + 7.0) - 0.5) * 0.22 * oct(0.01, fw);
  let sn = 1.0 - smoothstep(0.0, 0.015 + fw * 0.6, crack(p * 0.18 + seed));
  c = mix(c, l * 0.6 * vec3f(1.0, 1.0, 1.02), sn * 0.45 * oct(0.04, fw) * step(0.62, vn(p * 0.05 + seed)));
  return c;
}

// Ground-plane pixel footprint in metres (area-equivalent blended with largest axis), from UE ground shader.
fn footprint(p: vec2f) -> f32 {
  let dx = dpdx(p);
  let dy = dpdy(p);
  let fwA = sqrt(max(abs(dx.x * dy.y - dx.y * dy.x), 1e-10));
  let fwI = max(length(abs(dx) + abs(dy)), 1e-5);
  return max(mix(fwA, fwI, 0.2), 1e-5);
}

// ---------------------------------------------------------------- the time of year (src/season.ts, WORKPLAN Phase 18)
// What the ground's photographed colour is multiplied by on this date: the satellite's map of the place, past its edge the
// mean change of forest (dark and green in the photo) and of open land.
fn fuller(k: vec3f, by: f32) -> vec3f { let l = dot(k, vec3f(0.3, 0.59, 0.11)); return max(l + (k - l) * by, vec3f(0.05)); }
fn seasonK(p: vec2f, photo: vec3f) -> vec3f {
  let S = F.season[1];
  if (F.season[0].x <= 0.0 || (S.x < 0.0 && S.y < 0.0)) { return vec3f(1.0); }
  let l = dot(photo, vec3f(0.3, 0.59, 0.11));
  let wood = smoothstep(0.13, 0.07, l) * smoothstep(1.0, 1.18, photo.g / max(photo.r, 1e-3));
  // the satellite sees the autumn through its own haze and mixed with evergreens: the hue a little fuller, as the crowns nearby have it
  let full = 1.0 + 0.4 * smoothstep(-28.0, -8.0, F.season[0].y) * smoothstep(38.0, 14.0, F.season[0].y);
  let far = fuller(mix(F.season[4].rgb, F.season[3].rgb, wood), full);
  if (S.w <= 0.0) { return far; }
  let u = p / S.w;
  let e = smoothstep(0.93, 0.995, max(abs(u.x), abs(u.y)));
  if (e >= 1.0) { return far; }
  let uv = u * vec2f(0.5, -0.5) + 0.5;
  var a = vec3f(0.0); var b = vec3f(0.0);
  if (S.x >= 0.0) { a = textureSampleLevel(seasonT, linSmp, uv, i32(S.x), 0.0).rgb * 4.0 - 2.0; }
  if (S.y >= 0.0) { b = textureSampleLevel(seasonT, linSmp, uv, i32(S.y), 0.0).rgb * 4.0 - 2.0; }
  return mix(fuller(exp2(mix(a, b, S.z)), full), far, e);
}
const SNOW = vec3f(1.08, 1.10, 1.14);     // fresh snow on the photo tiles' scale (1.8 x reflectance), a little aged
// Share of a surface under snow. nz: how level it is. Thin snow lies in patches, first gone where the sun strikes.
fn snowOn(world: vec3f, n: vec3f, fw: f32) -> f32 {
  let S = F.season[2];
  if (F.season[0].x <= 0.0) { return 0.0; }
  let line = smoothstep(S.y - S.z, S.y + S.z, world.z + (vn(world.xy / 900.0) - 0.5) * 260.0 + 160.0 * clamp(n.y * 3.0, -1.0, 1.0));
  let amt = max(S.x, line);
  if (amt <= 0.0) { return 0.0; }
  let sunny = clamp(-n.y * 1.6, -0.35, 0.35);           // slopes facing south lose it first
  let m = amt * 1.45 - sunny * (1.0 - 0.6 * amt);
  if (m >= 1.3) { return smoothstep(0.40, 0.72, n.z); }      // deep: no patches to work out
  let o1 = oct(9.0, fw); let o2 = oct(1.7, fw);
  var h = 0.45 * vn(world.xy / 47.0) + 0.15 * (1.0 - o1) + 0.125 * (1.0 - o2);
  if (o1 > 0.0) { h += 0.3 * vn(world.xy / 9.0 + 3.1) * o1; }
  if (o2 > 0.0) { h += 0.25 * vn(world.xy / 1.7 + 8.7) * o2; }
  return smoothstep(0.0, 0.3, m - h) * smoothstep(0.40, 0.72, n.z);
}
