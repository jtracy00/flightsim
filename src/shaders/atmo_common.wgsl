// Physically based atmosphere (after Hillaire 2020, "A Scalable and Production Ready Sky and
// Atmosphere Rendering Technique"). Distances in km, planet centred at the origin, z up.
// Sun illuminance is normalised to 1 at the top of the atmosphere; exposure is applied at the end.

const PI: f32 = 3.14159265;
const RG: f32 = 6360.0;   // ground radius (sea level)
const RT: f32 = 6460.0;   // top of atmosphere
const MIE_G: f32 = 0.8;

struct Medium { scatR: vec3f, scatM: vec3f, ext: vec3f };
// fine haze scatters blue more than red (Angstrom exponent ~1): low suns redden
const HAZE_C = vec3f(0.80, 1.0, 1.24);

// haze: extra boundary-layer aerosol, in multiples of the standard sea-level aerosol density.
// Humid summer air in the Southeast US carries several times the clean-air aerosol load.
fn medium(hKm: f32, haze: f32) -> Medium {
  let h = max(hKm, 0.0);
  let rd = exp(-h / 8.0);
  let md = exp(-h / 1.2) + haze * exp(-h / 0.9);
  let od = max(0.0, 1.0 - abs(h - 25.0) / 15.0);
  var m: Medium;
  m.scatR = vec3f(5.802, 13.558, 33.1) * 1e-3 * rd;
  let hc = select(HAZE_C, pow(vec3f(1.236, 1.0, 0.8), vec3f(-F.season[4].w)), F.season[4].w > 0.0);     // finer in summer (src/season.ts)
  m.scatM = 3.996e-3 * md * hc;
  m.ext = m.scatR + (3.996e-3 + 0.44e-3) * md * hc + vec3f(0.650, 1.881, 0.085) * 1e-3 * od;
  return m;
}

// Distance along d to sphere radius r from o (nearest positive), or -1.
fn raySphere(o: vec3f, d: vec3f, r: f32) -> f32 {
  let b = dot(o, d);
  let c = dot(o, o) - r * r;
  let disc = b * b - c;
  if (disc < 0.0) { return -1.0; }
  let s = sqrt(disc);
  let t0 = -b - s;
  let t1 = -b + s;
  if (t0 > 0.0) { return t0; }
  if (t1 > 0.0) { return t1; }
  return -1.0;
}

fn phaseR(c: f32) -> f32 { return 3.0 / (16.0 * PI) * (1.0 + c * c); }
fn phaseM(c: f32) -> f32 {
  let g = MIE_G;
  let k = 3.0 / (8.0 * PI) * (1.0 - g * g) / (2.0 + g * g);
  return k * (1.0 + c * c) / pow(max(1.0 + g * g - 2.0 * g * c, 1e-4), 1.5);
}

// The planet in front of the light: 0 below the horizon seen from radius r (the LUT itself holds the horizon's value there,
// which lit the whole evening air from under the ground), eased over the disc's width.
fn risen(r: f32, mu: f32) -> f32 {
  let q = RG / max(r, RG);
  let h = -sqrt(max(1.0 - q * q, 0.0));
  return smoothstep(h - 0.0060, h + 0.0060, mu);
}

// Transmittance LUT parameterisation (Bruneton): uv <-> (radius, cos zenith)
fn transUV(r: f32, mu: f32) -> vec2f {
  let H = sqrt(RT * RT - RG * RG);
  let rho = sqrt(max(r * r - RG * RG, 0.0));
  let disc = r * r * (mu * mu - 1.0) + RT * RT;
  let d = max(0.0, -r * mu + sqrt(max(disc, 0.0)));
  let dmin = RT - r;
  let dmax = rho + H;
  return vec2f((d - dmin) / max(dmax - dmin, 1e-4), rho / H);
}
fn transParams(uv: vec2f) -> vec2f {
  let H = sqrt(RT * RT - RG * RG);
  let rho = H * uv.y;
  let r = sqrt(rho * rho + RG * RG);
  let dmin = RT - r;
  let dmax = rho + H;
  let d = dmin + uv.x * (dmax - dmin);
  var mu = 1.0;
  if (d > 0.0) { mu = clamp((H * H - rho * rho - d * d) / (2.0 * r * d), -1.0, 1.0); }
  return vec2f(r, mu);
}

// Sky-view LUT: latitude packed non-linearly around the horizon, longitude relative to the sun.
fn skyViewUV(r: f32, viewZenithCos: f32, lightViewCos: f32) -> vec2f {
  let vh = sqrt(max(r * r - RG * RG, 0.0));
  let beta = acos(clamp(vh / r, -1.0, 1.0));
  let zh = PI - beta;
  let za = acos(clamp(viewZenithCos, -1.0, 1.0));
  var v: f32;
  if (za < zh) {
    var c = za / zh;
    c = 1.0 - sqrt(max(1.0 - c, 0.0));
    v = c * 0.5;
  } else {
    let c = sqrt(max((za - zh) / beta, 0.0));
    v = c * 0.5 + 0.5;
  }
  let u = sqrt(clamp(-lightViewCos * 0.5 + 0.5, 0.0, 1.0));
  return vec2f(u, v);
}
fn skyViewParams(uv: vec2f, r: f32) -> vec2f { // -> (viewZenithCos, lightViewCos)
  let vh = sqrt(max(r * r - RG * RG, 0.0));
  let beta = acos(clamp(vh / r, -1.0, 1.0));
  let zh = PI - beta;
  var za: f32;
  if (uv.y < 0.5) {
    var c = 2.0 * uv.y;
    c = 1.0 - c; c = c * c; c = 1.0 - c;
    za = zh * c;
  } else {
    var c = uv.y * 2.0 - 1.0;
    c = c * c;
    za = zh + beta * c;
  }
  let cx = uv.x * uv.x;
  return vec2f(cos(za), -(cx * 2.0 - 1.0));
}

// Cos of the azimuth between a direction and the sun, measured in the horizontal plane.
fn lightViewCos(dir: vec3f, sun: vec3f) -> f32 {
  let a = dir.xy;
  let b = sun.xy;
  let la = length(a);
  let lb = length(b);
  if (la < 1e-4 || lb < 1e-4) { return 1.0; }
  return clamp(dot(a, b) / (la * lb), -1.0, 1.0);
}
