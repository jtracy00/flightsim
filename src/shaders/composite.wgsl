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
  return select(best, s / max(w, 1e-6), w > 0.02);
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
// Aerial perspective over a geometry pixel at view distance dist_km (the composite and the meter share it).
fn applyAP(c: vec3f, uv: vec2f, dist_km: f32) -> vec3f {
  let w = sqrt(saturate(dist_km / F.apMaxKm));
  let nz = f32(textureDimensions(apLUT).z);
  var ap = textureSampleLevel(apLUT, smp, vec3f(uv, w), 0.0);
  var apT = textureSampleLevel(apTLUT, smp, vec3f(uv, w), 0.0).rgb;
  let first = 0.5 / nz;
  if (w < first) { ap = mix(vec4f(0.0, 0.0, 0.0, 1.0), ap, w / first); apT = mix(vec3f(1.0), apT, w / first); }
  return c * apT + ap.rgb;
}

// Metering: a camera (and the NAIP and photo references) sets exposure from the scene, so bright ground
// (desert soil, playa, snow) comes out at its photo brightness instead of high on the tone curve's shoulder.
// The hand-set exposure stays for everything else: the gain only turns down scenes brighter than METER_REF,
// fully (a scene twice as bright gets half the exposure). Meters geometry beyond 30 m (not the sky, not the
// jet or the cockpit) after aerial perspective, on a 64 x 40 grid; the gain eases toward its target.
// METER_REF: the brightest scene of the forest/suburb/city sheets at their own exposures (2026-12-21), so
// those keep gain 1; luke_dev's desert at exposure 6 meters 2x above it (exposure 3 matches its NAIP).
const METER_REF = 0.21;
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
    if (z <= 0.0) { continue; }
    let ndc = vec2f(g.x * 2.0 - 1.0, 1.0 - g.y * 2.0);
    let pw = F.invViewProj * vec4f(ndc, z, 1.0);
    let dist = length(pw.xyz / pw.w);
    if (dist < 30.0) { continue; }
    let c = applyAP(textureLoad(hdr, px, 0).rgb, g, dist / 1000.0) * F.exposure;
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
      tgt = clamp(METER_REF / lm, 0.25, 1.0);
    }
    let g0 = meterBuf[1];
    let g = select(mix(g0, tgt, saturate(meterBuf[3])), tgt, g0 <= 0.0);
    meterBuf[0] = lm;
    meterBuf[1] = g;
    meterBuf[2] = mW[0];
  }
}

fn toSRGB(c: vec3f) -> vec3f {
  return select(1.055 * pow(c, vec3f(1.0 / 2.4)) - 0.055, c * 12.92, c <= vec3f(0.0031308));
}

@fragment fn fs(i: VO) -> @location(0) vec4f {
  let px = vec2i(i.pos.xy);
  var c = textureLoad(hdr, px, 0).rgb;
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
  if (fsky > 0.0) {
    let cs = dot(dir, F.sunDir);
    let cosR = 0.999989;           // 0.27 deg solar radius
    if (cs > cosR - 2e-5 && raySphere(vec3f(0.0, 0.0, r), dir, RG) < 0.0) {
      let edge = smoothstep(cosR - 2e-5, cosR + 2e-6, cs);
      let tr = textureSampleLevel(transLUT, smp, transUV(r, F.sunDir.z), 0.0).rgb;
      sky += tr * edge * 2.0e4;
    }
  }
  var zdist = 1.0e9;
  if (nsky == ns) {
    c = sky;
  } else {
    c = c / (1.0 - fsky);   // un-mix the black clear: average of the geometry samples only
    let pw = F.invViewProj * vec4f(ndc, z, 1.0);
    let dist = length(pw.xyz / pw.w) / 1000.0;
    c = applyAP(c, i.uv, dist);
    c = mix(c, sky, fsky);
    zdist = dist * 1000.0;
  }
  if (F.cascadeSplits.w > 0.0) {
    let q = cloudsAt(i.uv, zdist);
    c = c * q.a + q.rgb;
  }
  // emissive light (afterburner plumes): already depth-tested; dimmed by the same haze as what is behind it
  // its alpha hides what is behind (power wires; 0 for light)
  let em = textureLoad(emisTex, px, 0);
  c = c * (1.0 - saturate(em.a)) + em.rgb;
  var t = aces(c * F.exposure * max(meterBuf[1], 0.01));
  // dither against banding in the sky gradient
  let n = fract(sin(dot(i.pos.xy, vec2f(12.9898, 78.233))) * 43758.5453) - 0.5;
  t = toSRGB(t) + n / 255.0;
  return vec4f(t, 1.0);
}
