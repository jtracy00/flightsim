// Atmosphere LUT passes (compute). Prepended: frame.wgsl, atmo_common.wgsl.

const SHADE_GREY: f32 = 0.7;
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

// the high blue sky of late twilight, on the side away from the sun as well (the scattering here stops at the earth's shadow)
const DUSK = vec3f(0.0034, 0.0058, 0.0100);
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
  // after sunset (measured against dusk photos, reference/sky): the band over the sun goes orange, not rose, for dust high up
  // that this air leaves out; the sky across from it is a greener blue
  let tw = smoothstep(-0.02, -0.07, sun.z) * smoothstep(-0.18, -0.12, sun.z);
  if (tw > 0.0) {
    let ca = (c - d.z * sun.z) / max(sqrt(max(1.0 - d.z * d.z, 0.0) * (1.0 - sun.z * sun.z)), 0.02);
    let side = 0.5 + 0.5 * clamp(ca, -1.0, 1.0);
    let band = side * side * exp(-3.2 * max(d.z, 0.0));
    L *= mix(vec3f(1.0), mix(vec3f(0.95, 1.35, 1.10), mix(vec3f(1.35, 1.30, 1.20), vec3f(2.3, 1.65, 0.70), exp(-5.0 * max(d.z, 0.0))), band), tw);
  }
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
  textureStore(skyOut, id.xy, vec4f(L.rgb + AIRGLOW * 0.6 * F.wx[5].w * exp(-4.0 * max(pv.x, 0.0)) + AIRGLOW * 0.35 * F.wx[5].w + DUSK * F.lamp[5].w * exp(-1.2 * max(pv.x, 0.0)), 1.0));
}

@group(0) @binding(11) var glowT: texture_2d<f32>;      // the towns' light (night.ts): r by 2 km cell, g spread by the air

// Light of the towns scattered back by the haze along a ray: thickest over a town and low on the horizon
fn townGlow(dir: vec3f, dist: f32) -> f32 {
  let H = F.wx[6].w;
  if (H <= 0.0 || F.wx[4].w <= 0.0) { return 0.0; }
  var s = 0.0; var a = 0.0;
  for (var k = 0; k < 6; k++) {
    let b = 2500.0 * exp2(f32(k)) - 1500.0;                  // 1, 3.5, 8.5, 18.5, 38.5, 78.5 km
    let e = min(b, dist);
    if (e <= a) { break; }
    let t = 0.5 * (a + e); let p = F.camPos + dir * t;
    let h = max(p.z + t * t / 12742000.0, 0.0);
    let q = p.xy / (2.0 * H) * vec2f(1.0, -1.0) + 0.5;
    if (all(q > vec2f(0.0)) && all(q < vec2f(1.0))) { s += textureSampleLevel(glowT, smp, q, 0.0).g * exp(-h / 1100.0 - t / 45000.0) * (e - a); }
    a = e;
  }
  return s * 1.7e-7 * F.wx[4].w * F.wx[5].w * (0.5 + 0.0625 * min(F.haze, 14.0));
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
  textureStore(apTOut, id, vec4f(scatT, townGlow(d, dist * 1000.0)));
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
  let soak = (sunG + 0.9 * mix(E, vec3f(dot(E, vec3f(0.2126, 0.7152, 0.0722))), 0.6 * smoothstep(0.35, 0.1, F.sunDir.z))) * mix(0.62, 0.30, smoothstep(0.5, 0.05, F.wx[3].w)) * vec3f(0.90, 1.0, 1.10);
  let fl = vec3f(0.72, 0.80, 1.0) * F.wx[3].x * 0.35 * exp(-distance(F.camPos.xy, F.wx[3].yz) / 7000.0);
  // Phase 20: a photograph's shade is near grey (parked cars' shade 83 82 88 against sunlit 111 110 112): the camera's white
  // balance gives way to it, and haze, walls and ground round a place whiten the blue. One lever for every surface.
  let day = smoothstep(0.0, 0.12, F.sunDir.z) * (1.0 - F.wx[5].w);
  let El = dot(E, vec3f(0.2126, 0.7152, 0.0722));
  let sky = mix(mix(E, El * vec3f(1.0, 1.0, 1.06), SHADE_GREY * day), soak, k);
  let du = vec3f(0.0125, 0.0165, 0.0215) * F.lamp[5].w;      // (a camera set for the dusk still sees the ground)
  atmoOut.skyAmbient = vec4f(sky / PI + fl + du, k);
  atmoOut.groundAmbient = vec4f(0.12 * (sunG * mix(1.0, F.wx[3].w, deck) + sky) / PI + fl * 0.2, 1.0);
}
