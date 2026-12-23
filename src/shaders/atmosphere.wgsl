// Atmosphere LUT passes (compute). Prepended: frame.wgsl, atmo_common.wgsl.

struct Atmo { skyAmbient: vec4f, groundAmbient: vec4f, clear: vec4f };

@group(0) @binding(0) var<uniform> F: Frame;
@group(0) @binding(1) var transOut: texture_storage_2d<rgba16float, write>;
@group(0) @binding(2) var transIn: texture_2d<f32>;
@group(0) @binding(3) var msIn: texture_2d<f32>;
@group(0) @binding(4) var smp: sampler;
@group(0) @binding(5) var msOut: texture_storage_2d<rgba16float, write>;
@group(0) @binding(6) var skyOut: texture_storage_2d<rgba16float, write>;
@group(0) @binding(7) var apOut: texture_storage_3d<rgba16float, write>;
@group(0) @binding(8) var skyIn: texture_2d<f32>;
@group(0) @binding(9) var<storage, read_write> atmoOut: Atmo;
@group(0) @binding(10) var apTOut: texture_storage_3d<rgba16float, write>;

// the night sky's own faint light, brightest low down
const AIRGLOW = vec3f(0.0008, 0.0012, 0.0021);
fn camR() -> f32 { return RG + max(F.camPos.z, 0.0) / 1000.0; }

fn trans(r: f32, mu: f32) -> vec3f {
  return textureSampleLevel(transIn, smp, transUV(r, mu), 0.0).rgb * risen(r, mu);
}
fn multiScat(r: f32, sunCos: f32) -> vec3f {
  let uv = vec2f(sunCos * 0.5 + 0.5, saturate((r - RG) / (RT - RG)));
  return textureSampleLevel(msIn, smp, uv, 0.0).rgb;
}

@compute @workgroup_size(8, 8)
fn transmittance(@builtin(global_invocation_id) id: vec3u) {
  let size = textureDimensions(transOut);
  if (any(id.xy >= size)) { return; }
  let p = transParams((vec2f(id.xy) + 0.5) / vec2f(size));
  let r = p.x;
  let mu = p.y;
  let o = vec3f(0.0, 0.0, r);
  let d = vec3f(sqrt(max(1.0 - mu * mu, 0.0)), 0.0, mu);
  var od = vec3f(0.0);
  if (raySphere(o, d, RG) > 0.0) {
    od = vec3f(1e4);   // below the horizon: the planet blocks the sun
  } else {
    let tMax = raySphere(o, d, RT);
    let n = 48;
    let dt = tMax / f32(n);
    for (var i = 0; i < n; i++) {
      let q = o + d * (f32(i) + 0.5) * dt;
      od += medium(length(q) - RG, F.haze).ext * dt;
    }
  }
  textureStore(transOut, id.xy, vec4f(exp(-od), 1.0));
}

@compute @workgroup_size(8, 8)
fn multiscatter(@builtin(global_invocation_id) id: vec3u) {
  let size = textureDimensions(msOut);
  if (any(id.xy >= size)) { return; }
  let uv = (vec2f(id.xy) + 0.5) / vec2f(size);
  let sunCos = uv.x * 2.0 - 1.0;
  let r = RG + clamp(uv.y, 0.002, 0.998) * (RT - RG);
  let sun = vec3f(sqrt(max(1.0 - sunCos * sunCos, 0.0)), 0.0, sunCos);
  let o = vec3f(0.0, 0.0, r);
  var L2 = vec3f(0.0);
  var fms = vec3f(0.0);
  for (var i = 0; i < 8; i++) {
    for (var j = 0; j < 8; j++) {
      let z = 1.0 - 2.0 * (f32(i) + 0.5) / 8.0;
      let phi = (f32(j) + 0.5) / 8.0 * 2.0 * PI;
      let s = sqrt(max(1.0 - z * z, 0.0));
      let d = vec3f(s * cos(phi), s * sin(phi), z);
      let tG = raySphere(o, d, RG);
      var tMax = raySphere(o, d, RT);
      if (tG > 0.0) { tMax = tG; }
      let n = 20;
      let dt = tMax / f32(n);
      var T = vec3f(1.0);
      var L = vec3f(0.0);
      var f = vec3f(0.0);
      for (var k = 0; k < n; k++) {
        let p = o + d * (f32(k) + 0.5) * dt;
        let pr = length(p);
        let m = medium(pr - RG, F.haze);
        let ext = max(m.ext, vec3f(1e-7));
        let sT = exp(-m.ext * dt);
        let sunT = trans(pr, dot(p / pr, sun));
        let scat = m.scatR + m.scatM;
        let S = sunT * scat / (4.0 * PI);
        L += T * (S - S * sT) / ext;
        f += T * (scat - scat * sT) / ext;
        T *= sT;
      }
      if (tG > 0.0) {
        let up = normalize(o + d * tG);
        let c = dot(up, sun);
        L += T * trans(RG, c) * max(c, 0.0) * 0.3 / PI;
      }
      L2 += L / 64.0;
      fms += f / 64.0;
    }
  }
  textureStore(msOut, id.xy, vec4f(L2 / max(vec3f(1.0) - fms, vec3f(0.05)), 1.0));
}

// Single + multiple scattering along a ray from o (km) in direction d, up to tLimit km.
var<private> scatT: vec3f;
var<private> msK: f32 = 1.0;     // light scattered many times, dimmed under a closed deck

fn scatter(o: vec3f, d: vec3f, sun: vec3f, tLimit: f32, n: i32) -> vec4f {
  let tG = raySphere(o, d, RG);
  var tMax = raySphere(o, d, RT);
  if (tG > 0.0) { tMax = tG; }
  tMax = min(max(tMax, 0.0), tLimit);
  let c = dot(d, sun);
  let pR = phaseR(c);
  let pM = phaseM(c);
  var T = vec3f(1.0);
  var L = vec3f(0.0);
  let dt = tMax / f32(n);
  for (var i = 0; i < n; i++) {
    let p = o + d * (f32(i) + 0.5) * dt;
    let pr = length(p);
    let m = medium(pr - RG, F.haze);
    let ext = max(m.ext, vec3f(1e-7));
    let sT = exp(-m.ext * dt);
    let sc = dot(p / pr, sun);
    let S = trans(pr, sc) * (m.scatR * pR + m.scatM * pM) + multiScat(pr, sc) * (m.scatR + m.scatM) * msK;
    L += T * (S - S * sT) / ext;
    T *= sT;
  }
  scatT = T;
  L *= F.wx[5].rgb;
  return vec4f(L, dot(T, vec3f(1.0 / 3.0)));
}

@compute @workgroup_size(8, 8)
fn skyview(@builtin(global_invocation_id) id: vec3u) {
  let size = textureDimensions(skyOut);
  if (any(id.xy >= size)) { return; }
  let r = camR();
  let pv = skyViewParams((vec2f(id.xy) + 0.5) / vec2f(size), r);
  let vzs = sqrt(max(1.0 - pv.x * pv.x, 0.0));
  let d = vec3f(vzs * pv.y, vzs * sqrt(max(1.0 - pv.y * pv.y, 0.0)), pv.x);
  let s = F.sunDir.z;
  let sun = vec3f(sqrt(max(1.0 - s * s, 0.0)), 0.0, s);
  let L = scatter(vec3f(0.0, 0.0, r), d, sun, 1e9, 32);
  textureStore(skyOut, id.xy, vec4f(L.rgb + AIRGLOW * F.wx[5].w * exp(-4.0 * max(pv.x, 0.0)) + AIRGLOW * 0.6 * F.wx[5].w, 1.0));
}

@compute @workgroup_size(4, 4, 4)
fn aerial(@builtin(global_invocation_id) id: vec3u) {
  let size = textureDimensions(apOut);
  if (any(id >= size)) { return; }
  let uv = (vec2f(id.xy) + 0.5) / vec2f(size.xy);
  let pw = F.invViewProj * vec4f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 0.5, 1.0);
  let d = normalize(pw.xyz / pw.w);
  let sl = (f32(id.z) + 0.5) / f32(size.z);
  let dist = F.apMaxKm * sl * sl;
  let n = clamp(i32(id.z) + 2, 2, 24);
  msK = mix(1.0, min(F.wx[3].w * 1.6, 1.0), 1.0 - smoothstep(F.wx[0].x, F.wx[0].y, F.camPos.z - F.cascadeTexel.w));
  let res = scatter(vec3f(0.0, 0.0, camR()), d, F.sunDir, dist, n);
  textureStore(apOut, id, res);
  textureStore(apTOut, id, vec4f(scatT, 1.0));
}

@compute @workgroup_size(1)
fn ambient() {
  let r = camR();
  var E = vec3f(0.0);
  let ni = 12;
  let nj = 24;
  let dth = 0.5 * PI / f32(ni);
  let dph = 2.0 * PI / f32(nj);
  for (var i = 0; i < ni; i++) {
    let th = (f32(i) + 0.5) * dth;
    for (var j = 0; j < nj; j++) {
      let ph = (f32(j) + 0.5) * dph;
      let d = vec3f(sin(th) * cos(ph), sin(th) * sin(ph), cos(th));
      let L = textureSampleLevel(skyIn, smp, skyViewUV(r, d.z, lightViewCos(d, F.sunDir)), 0.0).rgb;
      E += L * cos(th) * sin(th) * dth * dph;
    }
  }
  let sunG = trans(r, F.sunDir.z) * F.wx[5].rgb * max(F.sunDir.z, 0.0);
  atmoOut.clear = vec4f(E / PI, 1.0);
  // under cloud the blue above is hidden and the deck glows with what sun soaks through it, near grey
  let deck = saturate((F.wx[0].z - 0.2) / 0.9) * (1.0 - smoothstep(mix(F.wx[0].x, F.wx[0].y, 0.5), F.wx[0].y, F.camPos.z - F.cascadeTexel.w));
  let k = saturate((1.0 - F.wx[3].w) * 1.15) * deck;
  let soak = (sunG + 0.9 * E) * mix(0.62, 0.30, smoothstep(0.5, 0.05, F.wx[3].w)) * vec3f(0.90, 1.0, 1.10);
  let fl = vec3f(0.72, 0.80, 1.0) * F.wx[3].x * 0.35 * exp(-distance(F.camPos.xy, F.wx[3].yz) / 7000.0);
  let sky = mix(E, soak, k);
  atmoOut.skyAmbient = vec4f(sky / PI + fl, k);
  atmoOut.groundAmbient = vec4f(0.12 * (sunG * mix(1.0, F.wx[3].w, deck) + sky) / PI + fl * 0.2, 1.0);
}
