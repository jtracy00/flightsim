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
  if (nsky == ns) {
    c = sky;
  } else {
    c = c / (1.0 - fsky);   // un-mix the black clear: average of the geometry samples only
    let pw = F.invViewProj * vec4f(ndc, z, 1.0);
    let dist = length(pw.xyz / pw.w) / 1000.0;
    let w = sqrt(saturate(dist / F.apMaxKm));
    let nz = f32(textureDimensions(apLUT).z);
    var ap = textureSampleLevel(apLUT, smp, vec3f(i.uv, w), 0.0);
    var apT = textureSampleLevel(apTLUT, smp, vec3f(i.uv, w), 0.0).rgb;
    let first = 0.5 / nz;
    if (w < first) { ap = mix(vec4f(0.0, 0.0, 0.0, 1.0), ap, w / first); apT = mix(vec3f(1.0), apT, w / first); }
    c = c * apT + ap.rgb;
    c = mix(c, sky, fsky);
  }
  // emissive light (afterburner plumes): already depth-tested; dimmed by the same haze as what is behind it
  c += textureLoad(emisTex, px, 0).rgb;
  var t = aces(c * F.exposure);
  // dither against banding in the sky gradient
  let n = fract(sin(dot(i.pos.xy, vec2f(12.9898, 78.233))) * 43758.5453) - 0.5;
  t = toSRGB(t) + n / 255.0;
  return vec4f(t, 1.0);
}
