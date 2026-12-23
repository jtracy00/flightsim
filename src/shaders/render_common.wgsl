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
  return atmo.skyAmbient.rgb * (0.5 + 0.5 * n.z) + atmo.groundAmbient.rgb * (0.5 - 0.5 * n.z);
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
  return diffuse + spec + albedo * ambientFor(n);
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
