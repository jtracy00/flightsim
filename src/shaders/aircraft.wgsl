// F/A-18 exterior. Prepended: frame.wgsl, atmo_common.wgsl, render_common.wgsl.
// Vertices are in the flight model's body frame (FRD about the CG); each part has a matrix taking body
// coordinates to camera-relative world (ENU) coordinates, already including its hinge rotation.

struct Part { m: mat4x4f, extra: vec4f };
struct Jet {
  lvp: mat4x4f,          // own shadow: camera-relative world -> light clip
  misc: vec4f,           // time, ab L, ab R, cockpit camera
  noz: vec4f,            // nozzle open L, R, rpm L, R
  sh: vec4f,             // 1/shadow size, bounds radius, nozzle part L, nozzle part R
  gnd: vec4f,            // ground height (world z), ground albedo, camera z, airspeed
  mk: vec4f,             // decal count, -, -, -
  dbg: vec4f,            // zebra: on, stripes per radian, mode (see zebra()), -
  vap: vec4f,            // condensation: LEX vortex, wing sheet, vapour cone, alpha
  vap2: vec4f,           // vortex burst station (model s), flow distance (m, mod 256), -, -
  vap3: vec4f,           // supersonic pocket upper, lower, dew-point spread, terminal-shock station
};
@group(1) @binding(0) var<storage, read> parts: array<Part>;
@group(1) @binding(1) var<uniform> J: Jet;
@group(1) @binding(2) var ownShadow: texture_depth_2d;
@group(1) @binding(3) var atlas: texture_2d<f32>;
@group(1) @binding(4) var atlasSmp: sampler;
// planar paint decals in the body frame: o (centre, depth), u/v (half extents, 1/|.|^2), n (normal, min facing), atlas rect
struct Decal { o: vec4f, u: vec4f, v: vec4f, n: vec4f, r: vec4f };
@group(1) @binding(5) var<uniform> decals: array<Decal, 48>;

struct VI { @location(0) pos: vec3f, @location(1) nrm: vec3f, @location(2) uv: vec2f, @location(3) pm: vec4f, @location(4) fx: vec2f };
struct VO {
  @builtin(position) pos: vec4f,
  @location(0) world: vec3f,
  @location(1) nrm: vec3f,
  @location(2) uv: vec2f,
  @location(3) @interpolate(flat) mat: vec3f,   // material, uv kind, part
  @location(4) ao: f32,
  @location(5) body: vec3f,
  @location(6) bnrm: vec3f,
  @location(7) rest: vec3f,   // body-frame position/normal in the rest pose: markings stay put on moving surfaces
  @location(8) rnrm: vec3f,
};

fn placed(v: VI) -> VO {
  let k = u32(v.pm.x + 0.5);
  let P = parts[k];
  var p = v.pos;
  if (v.fx.x > 0.0) {
    // nozzle petals: open/close radially about the nozzle axis (body x)
    let c = vec2f(P.extra.y, P.extra.z);
    p = vec3f(p.x, c + (p.yz - c) * (1.0 + v.fx.x * (P.extra.x - 1.0)));
  }
  var o: VO;
  let w = P.m * vec4f(p, 1.0);
  o.world = w.xyz;
  o.nrm = normalize((P.m * vec4f(v.nrm, 0.0)).xyz);
  o.pos = F.viewProj * vec4f(w.xyz, 1.0);
  o.uv = v.uv;
  o.mat = vec3f(v.pm.y, v.pm.z, v.pm.x);
  o.ao = v.pm.w;
  // body-frame position/normal *after* the part's hinge motion (for paint masks that follow the airframe)
  let M0 = parts[0].m;
  let R0 = mat3x3f(M0[0].xyz, M0[1].xyz, M0[2].xyz);
  o.body = transpose(R0) * (w.xyz - M0[3].xyz);
  o.bnrm = transpose(R0) * o.nrm;
  o.rest = p;
  o.rnrm = v.nrm;
  return o;
}

@vertex fn vs(v: VI) -> VO { return placed(v); }

@vertex fn vsOwn(v: VI) -> @builtin(position) vec4f {
  let o = placed(v);
  return J.lvp * vec4f(o.world, 1.0);
}

// ---------------------------------------------------------------- helpers
fn hash1(p: vec2f) -> f32 { return fract(sin(dot(p, vec2f(127.1, 311.7))) * 43758.5453); }
fn hash3(p: vec3f) -> f32 { return fract(sin(dot(p, vec3f(127.1, 311.7, 74.7))) * 43758.5453); }
fn vn3(p: vec3f) -> f32 {
  let i = floor(p); var f = fract(p); f = f * f * (3.0 - 2.0 * f);
  let a = mix(mix(hash3(i), hash3(i + vec3f(1, 0, 0)), f.x), mix(hash3(i + vec3f(0, 1, 0)), hash3(i + vec3f(1, 1, 0)), f.x), f.y);
  let b = mix(mix(hash3(i + vec3f(0, 0, 1)), hash3(i + vec3f(1, 0, 1)), f.x), mix(hash3(i + vec3f(0, 1, 1)), hash3(i + vec3f(1, 1, 1)), f.x), f.y);
  return mix(a, b, f.z);
}
fn fbm3(p0: vec3f) -> f32 { var p = p0; var a = 0.5; var s = 0.0; for (var k = 0; k < 4; k++) { s += a * vn3(p); p = p * 2.07 + 11.3; a *= 0.5; } return s; }
fn srgb(c: vec3f) -> vec3f { return pow(c / 255.0, vec3f(2.2)); }

// anti-aliased line: 1 on the line (half width w, in the same units as d), faded by the pixel footprint fw
fn aaLine(d: f32, w: f32, fw: f32) -> f32 {
  let f = max(fw, 1e-6);
  return saturate((w + f * 0.5 - abs(d)) / f) * saturate(w * 2.0 / f);
}

// ---------------------------------------------------------------- panel map (src/aircraft/panels.ts)
// One atlas, three orthographic projections of the rest-pose skin in the model frame (s aft of the nose tip,
// |y|, z up): top rows 0..1471 (s, |y|), bottom 1472..2943 (s, |y|), side 2944..4095 (s, z). R seam groove,
// G fastener heads, B panel tone (0.5 neutral). Sampled tri-planar by the rest normal.
@group(1) @binding(6) var panelTex: texture_2d<f32>;
const CG_S = 10.13;   // model station of the body origin (sim/f18.ts CG_STATION, CG_Z)
const CG_ZM = 0.2;
const PA_S0 = -0.1;
const PA_K = 0.004296875;   // metres per texel (17.6 m / 4096)
const PA_N = 4096.0;
const PA_ROWB = 1472.0;
const PA_ROWS = 2944.0;
const PA_ZTOP = 3.35;
const PA_ZMIN = -1.6;
const PA_VMAX = 6.3;
const RADOME_S = 1.67;   // radome bulkhead, FS 127

struct PanelS { seam: f32, fast: f32, tone: f32, dirt: f32, grad: vec3f };

// atlas uv of q = (s, v) in view k (0 top, 1 bottom, 2 side; v = |y| or z)
fn paUV(k: u32, q: vec2f) -> vec2f {
  var row = q.y / PA_K + select(0.0, PA_ROWB, k == 1u);
  if (k == 2u) { row = PA_ROWS + (PA_ZTOP - q.y) / PA_K; }
  return vec2f((q.x - PA_S0) / PA_K, row) / PA_N;
}
fn paD(k: u32, dq: vec2f) -> vec2f { return vec2f(dq.x, select(dq.y, -dq.y, k == 2u)) / (PA_K * PA_N); }
// seam channel blurred over ~`blur` metres
fn paR(k: u32, q: vec2f, blur: f32) -> f32 {
  let g = blur / (PA_K * PA_N);
  return textureSampleGrad(panelTex, atlasSmp, paUV(k, q), vec2f(g, 0.0), vec2f(0.0, g)).r;
}
fn paView(k: u32, q: vec2f, dqx: vec2f, dqy: vec2f) -> PanelS {
  var o: PanelS;
  let t = textureSampleGrad(panelTex, atlasSmp, paUV(k, q), paD(k, dqx), paD(k, dqy));
  o.seam = t.r; o.fast = t.g; o.tone = t.b;
  // groove slope from a slightly blurred seam, central differences one pixel footprint apart: the bevel fades
  // with distance on its own (wider blur, lower peak)
  let fp = max(length(dqx), length(dqy));
  let h = max(PA_K * 1.2, fp);
  let bl = h * 1.5;
  let gS = (paR(k, q + vec2f(h, 0.0), bl) - paR(k, q - vec2f(h, 0.0), bl)) / (2.0 * h);
  let gV = (paR(k, q + vec2f(0.0, h), bl) - paR(k, q - vec2f(0.0, h), bl)) / (2.0 * h);
  o.grad = vec3f(gS, gV, 0.0);
  // grime the airflow carries aft from each seam (sampled upstream, blurred): reads as a soft wash behind the joints
  o.dirt = saturate(3.0 * (0.6 * paR(k, q - vec2f(0.03, 0.0), 0.018) + 0.4 * paR(k, q - vec2f(0.09, 0.0), 0.05)));
  return o;
}
/** r, rn: rest-pose body position / normal; gx, gy: screen derivatives of r. grad comes back in the body frame. */
fn panelAt(r: vec3f, rn: vec3f, gx: vec3f, gy: vec3f) -> PanelS {
  let s = CG_S - r.x;
  let z = CG_ZM - r.z;
  let nm = vec3f(-rn.x, rn.y, -rn.z);
  var w = vec3f(pow(max(nm.z, 0.0), 4.0), pow(max(-nm.z, 0.0), 4.0), pow(abs(nm.y), 4.0));
  if (abs(r.y) > PA_VMAX) { w.x = 0.0; w.y = 0.0; }
  if (z > PA_ZTOP || z < PA_ZMIN) { w.z = 0.0; }
  w = select(vec3f(0.0), w, w > vec3f(0.02 * (w.x + w.y + w.z)));
  let ws = w.x + w.y + w.z;
  var o: PanelS;
  o.tone = 0.5;
  if (ws < 1e-5) { return o; }
  w /= ws;
  o.tone = 0.0;
  let sy = select(-1.0, 1.0, r.y >= 0.0);
  let qy = vec2f(s, abs(r.y));
  let dxy = vec2f(-gx.x, sy * gx.y);
  let dyy = vec2f(-gy.x, sy * gy.y);
  var gm = vec3f(0.0);   // model-frame gradient of the seam
  if (w.x > 0.0) {
    let v = paView(0u, qy, dxy, dyy);
    o.seam += w.x * v.seam; o.fast += w.x * v.fast; o.tone += w.x * v.tone; o.dirt += w.x * v.dirt;
    gm += w.x * vec3f(v.grad.x, sy * v.grad.y, 0.0);
  }
  if (w.y > 0.0) {
    let v = paView(1u, qy, dxy, dyy);
    o.seam += w.y * v.seam; o.fast += w.y * v.fast; o.tone += w.y * v.tone; o.dirt += w.y * v.dirt;
    gm += w.y * vec3f(v.grad.x, sy * v.grad.y, 0.0);
  }
  if (w.z > 0.0) {
    let v = paView(2u, vec2f(s, z), vec2f(-gx.x, -gx.z), vec2f(-gy.x, -gy.z));
    o.seam += w.z * v.seam; o.fast += w.z * v.fast; o.tone += w.z * v.tone; o.dirt += w.z * v.dirt;
    gm += w.z * vec3f(v.grad.x, 0.0, v.grad.y);
  }
  o.grad = vec3f(-gm.x, gm.y, -gm.z);
  return o;
}

// ---------------------------------------------------------------- own shadow (soft PCF)
const POISSON = array<vec2f, 12>(
  vec2f(-0.326, -0.406), vec2f(-0.840, -0.074), vec2f(-0.696, 0.457), vec2f(-0.203, 0.621),
  vec2f(0.962, -0.195), vec2f(0.473, -0.480), vec2f(0.519, 0.767), vec2f(0.185, -0.893),
  vec2f(0.507, 0.064), vec2f(0.896, 0.412), vec2f(-0.322, -0.933), vec2f(-0.792, -0.598));
fn ownShadowAt(world: vec3f, n: vec3f) -> f32 {
  let texel = 2.0 * J.sh.y * J.sh.x;
  let nl = select(n, -n, dot(n, F.sunDir) < 0.0);
  let p = world + nl * texel * 1.5;
  let s = J.lvp * vec4f(p, 1.0);
  let uv = s.xy * vec2f(0.5, -0.5) + 0.5;
  if (any(uv < vec2f(0.0)) || any(uv > vec2f(1.0))) { return 1.0; }
  var sum = 0.0;
  let r = 1.6 * J.sh.x;
  for (var k = 0; k < 12; k++) {
    let d = textureSampleCompareLevel(ownShadow, shadowSmp, uv + POISSON[k] * r, s.z - 0.0004);
    sum += d;
  }
  return sum / 12.0;
}

// ---------------------------------------------------------------- environment light
// radiance of the sunlit ground below the jet (Lambert, albedo J.gnd.y), dimmed a little by the jet's own shadow
fn groundRadiance(wz: f32) -> vec3f {
  let agl = max(wz - J.gnd.x, 0.0);
  let rho = mix(J.gnd.y, 0.12, smoothstep(10.0, 600.0, agl));
  let lit = jetSun(J.gnd.x) * max(F.sunDir.z, 0.0) * rho / PI * mix(0.75, 1.0, smoothstep(2.0, 40.0, agl));
  return lit + atmo.skyAmbient.rgb * rho * 0.5;
}

fn envRadiance(d: vec3f) -> vec3f {
  let up = skyRadiance(vec3f(d.xy, max(d.z, 0.02)));
  // below the horizon: lit ground seen through haze (sunlit diffuse ground ~ albedo 0.12)
  let g = groundRadiance(F.camPos.z + J.gnd.z);
  let horizon = skyRadiance(normalize(vec3f(d.xy, 0.02)));
  return select(up, mix(horizon, g, smoothstep(0.0, 0.25, -d.z)), d.z < 0.0);
}

// split-sum environment BRDF approximation (Karis, mobile)
fn envBRDF(f0: vec3f, rough: f32, ndv: f32) -> vec3f {
  let c0 = vec4f(-1.0, -0.0275, -0.572, 0.022);
  let c1 = vec4f(1.0, 0.0425, 1.04, -0.04);
  let r = rough * c0 + c1;
  let a004 = min(r.x * r.x, exp2(-9.28 * ndv)) * r.x + r.y;
  let ab = vec2f(-1.04, 1.04) * a004 + r.zw;
  return f0 * ab.x + ab.y;
}

struct Mat { albedo: vec3f, rough: f32, f0: vec3f, emis: vec3f, cavity: f32, dn: vec3f };   // dn: world-space shading-normal offset (panel grooves)

// paint markings over the base colour (sRGB atlas, straight alpha); gx/gy: screen derivatives of i.rest
fn markings(i: VO, base: vec3f, gx: vec3f, gy: vec3f) -> vec3f {
  var c = base;
  let p = i.rest;
  let nr = normalize(i.rnrm);
  let cnt = u32(J.mk.x + 0.5);
  for (var k = 0u; k < cnt; k++) {
    let d = decals[k];
    let q = p - d.o.xyz;
    let a = dot(q, d.u.xyz) * d.u.w;
    let b = dot(q, d.v.xyz) * d.v.w;
    if (abs(a) > 1.0 || abs(b) > 1.0 || abs(dot(q, d.n.xyz)) > d.o.w || dot(nr, d.n.xyz) < d.n.w) { continue; }
    let sc = d.r.zw * 0.5;
    let t = d.r.xy + sc * vec2f(1.0 + a, 1.0 - b);
    let tx = sc * vec2f(dot(gx, d.u.xyz) * d.u.w, -dot(gx, d.v.xyz) * d.v.w);
    let ty = sc * vec2f(dot(gy, d.u.xyz) * d.u.w, -dot(gy, d.v.xyz) * d.v.w);
    let s = textureSampleGrad(atlas, atlasSmp, t, tx, ty);
    c = mix(c, pow(s.rgb, vec3f(2.2)), s.a);
  }
  return c;
}

fn paint(i: VO, fwp: vec2f, gx: vec3f, gy: vec3f) -> Mat {
  var m: Mat;
  let b = i.body;
  let r = i.rest;
  let nb = normalize(i.bnrm);
  let rn = normalize(i.rnrm);
  let up = -nb.z;   // body z is down
  // model frame of the rest-pose point: s aft of the nose tip, |y|, z up
  let s = CG_S - r.x;
  let ay = abs(r.y);
  let zm = CG_ZM - r.z;
  let uvk = u32(i.mat.y + 0.5);
  let skin = uvk != 0u;
  // Navy tactical paint scheme: FS 36320 dark ghost grey on top, FS 36375 light ghost grey sides/underside
  let c36320 = srgb(vec3f(96.0, 106.0, 114.0));
  let c36375 = srgb(vec3f(134.0, 140.0, 144.0));
  // fleet photos (PD, 2004-2013) show only a faint countershade: tops a little darker than the sides
  let topness = smoothstep(0.05, 0.55, up);
  var base = mix(c36375, c36320, topness * 0.35);
  let n1 = fbm3(b * vec3f(0.6, 1.2, 1.2));
  // sun-faded paint on the upper surfaces: chalky, a shade lighter and warmer in broad patches that ignore the
  // panel joints (spine, LEX and wing tops in top_clean / top_34; strongest on the oldest panels)
  let fadeN = fbm3(r * vec3f(0.7, 1.3, 1.3) + vec3f(7.0, 3.0, 1.0));
  let fade = topness * smoothstep(0.42, 0.78, fadeN);
  base = mix(base, base * vec3f(1.13, 1.11, 1.07), fade);
  if (skin) {
    // radome (aft of FS 127, s 1.67; side_ground, top_clean): its own lighter, less blue dielectric paint and a
    // light rain-erosion tip cap ~0.45 m long (side_ground, side_clean, under_34_tanks: off-white, a little tan)
    let rad = smoothstep(RADOME_S + 0.004, RADOME_S - 0.004, s);
    base = mix(base, srgb(vec3f(163.0, 166.0, 166.0)) * (0.96 + 0.08 * fbm3(r * 3.0)), rad);
    let cap = smoothstep(0.455, 0.445, s);
    let capCol = mix(srgb(vec3f(212.0, 207.0, 192.0)), srgb(vec3f(194.0, 187.0, 170.0)), smoothstep(0.25, 0.44, s));
    base = mix(base, capCol * (0.95 + 0.1 * vn3(r * 40.0)), cap);
  }
  if (uvk == 1u) {
    // non-skid walkways on the upper LEX either side of the canopy (overhead PD Navy photos of F/A-18Cs):
    // dark gritty grey strips ~30 cm wide from abeam the windscreen to the wing root, upward-facing skin only
    let sm = 10.13 - b.x;
    let wk = smoothstep(4.55, 4.65, sm) * smoothstep(8.3, 8.2, sm) * smoothstep(0.58, 0.60, abs(b.y)) * smoothstep(0.86, 0.84, abs(b.y))
           * smoothstep(0.75, 0.85, up);
    let grit = 0.85 + 0.3 * hash1(floor(b.xy * 400.0));
    base = mix(base, srgb(vec3f(66.0, 70.0, 74.0)) * grit * (0.9 + 0.2 * n1), wk);
    // anti-glare panel ahead of the windscreen
    if (i.uv.x > 2.4 && i.uv.x < 3.24 && i.uv.y < 0.34) { base = srgb(vec3f(70.0, 76.0, 82.0)); }
  } else if (uvk == 2u || uvk == 3u || uvk == 5u) {
    // leading edges: erosion-resistant coating weathers lighter
    base = mix(base, base * 1.12, smoothstep(0.03, 0.0, i.uv.x) * 0.8);
  }
  base = markings(i, base, gx, gy);

  // ---- panel map: seams as grooves, fasteners, panel-to-panel tone steps
  var pa: PanelS;
  pa.tone = 0.5;
  if (skin) { pa = panelAt(r, rn, gx, gy); }
  // Hornet "patchwork": doors repainted at different times sit at slightly different greys (PD Navy photos:
  // neighbours differ by ~1-3%, touch-ups by more); fresh touch-up paint is lighter, bluer and glossier
  let fresh = smoothstep(0.74, 0.84, pa.tone);
  var c = base * (1.0 + (min(pa.tone, 0.74) - 0.5) * 0.42);
  c = mix(c, base * vec3f(1.08, 1.13, 1.17), fresh);
  // large-scale mottling / dirt
  c *= 0.93 + 0.14 * n1;
  // flow-wise streaking (dirt and fluid carried aft along the skin)
  let streak = vn3(vec3f(b.x * 0.35, b.y * 18.0, b.z * 18.0));
  c *= 1.0 - 0.06 * smoothstep(0.55, 0.95, streak) * (0.4 + 0.6 * (1.0 - topness));
  // exhaust and gun soot: aft fuselage lower sides
  let aft = smoothstep(-4.0, -7.0, b.x);
  c *= 1.0 - 0.35 * aft * smoothstep(-0.2, 0.6, nb.z + 0.4) * (0.6 + 0.4 * n1);
  // engine-bay heat stain (s ~13-16): warm tan over the bay doors and aft belly (tones.py: under, under_clean,
  // side_clean put the aft belly ~0.2 more red-than-blue than the forward belly). Stronger underneath.
  let bay = smoothstep(-2.6, -4.2, b.x) * (0.5 + 0.5 * smoothstep(-0.3, 0.7, nb.z)) * (0.7 + 0.6 * n1);
  c *= mix(vec3f(1.0), vec3f(1.05, 0.98, 0.85), saturate(bay));
  // aft deck and nacelle tops ahead of the nozzles: heat-weathered, a shade darker and browner, streaked aft
  let deck = smoothstep(-3.6, -5.4, b.x) * smoothstep(-0.2, 0.5, up) * smoothstep(0.25, 0.45, abs(b.y));
  c *= mix(vec3f(1.0), vec3f(0.92, 0.89, 0.84), deck * (0.6 + 0.6 * vn3(vec3f(b.x * 0.8, b.y * 10.0, b.z * 10.0))));
  if (skin) {
    // the two brown-orange streaks on the nacelle tops between the fins (top_clean fitted camera: from a small
    // vent at s 12.48, |y| 0.60, running ~1.9 m aft and widening; aft_close shows the same). Measured in
    // top_clean: ~15% more red-than-blue than the paint beside it, darker close to the vent.
    let t = (s - 12.48) / 1.9;
    // width: ~8 cm across at the vent, ~19 cm at the aft end (top_clean, 6.3 px per 10 cm)
    let wd = 0.055 + 0.075 * saturate(t);
    let dy = ay - (0.60 + 0.02 * saturate(t));
    let fib = 0.6 + 0.8 * vn3(vec3f(s * 2.2, ay * 45.0, 3.0));   // fibrous along the flow
    let st = smoothstep(-0.01, 0.03, t) * pow(saturate(1.0 - t), 0.6) * exp(-dy * dy / (wd * wd)) * smoothstep(0.1, 0.5, up);
    let stain = saturate(st * fib * 1.1);
    c *= mix(vec3f(1.0), vec3f(0.93, 0.80, 0.62), stain);
    c *= 1.0 - 0.18 * stain * smoothstep(0.4, 0.0, t);
    // the vent itself
    let dv = length(vec2f(s - 12.48, ay - 0.60));
    c *= 1.0 - 0.85 * smoothstep(0.02, 0.013, dv) * smoothstep(0.1, 0.5, up);
    // hydraulic fluid / fuel stains under the nacelles aft of the main gear (under_clean, under_34_tanks):
    // brown streaks running aft, patchy
    let dn = smoothstep(0.15, 0.6, -up);
    let lane = smoothstep(0.75, 0.95, vn3(vec3f(s * 0.5, ay * 22.0, 7.0)));
    let ust = dn * smoothstep(11.3, 12.0, s) * smoothstep(15.6, 14.8, s) * smoothstep(0.2, 0.3, ay) * smoothstep(1.05, 0.9, ay) * lane;
    c *= mix(vec3f(1.0), vec3f(0.84, 0.76, 0.62), saturate(ust * (0.5 + 0.7 * fbm3(r * vec3f(1.5, 12.0, 12.0)))));
    // grime around the gun-gas vents and aft along the nose top (top_3q, top_clean)
    let gun = exp(-pow((s - 2.0) / 0.9, 2.0)) * exp(-pow(ay / 0.22, 2.0)) * smoothstep(0.1, 0.6, up) * step(RADOME_S, s);
    c *= 1.0 - 0.28 * gun * (0.6 + 0.6 * vn3(vec3f(s * 3.0, ay * 25.0, 1.0)));
  }
  // seams: groove darkening that varies along its length (some filled with sealant, some packed with grime),
  // a dirty wash carried aft, fastener heads (mostly dark, a few chipped bright)
  let lineN = 0.5 + 0.6 * vn3(r * vec3f(6.0, 6.0, 6.0) + 11.0);
  c *= 1.0 - 0.5 * pa.seam * lineN;
  c *= 1.0 - 0.075 * pa.dirt * (0.4 + n1) * (1.0 - 0.5 * topness);
  let fh = hash3(floor(r * 280.0));
  c *= 1.0 - saturate(pa.fast * 1.4) * select(0.26, -0.14, fh > 0.86);
  m.albedo = c;
  // 2026-12-13 (user: the paint "feels more like vinyl", the photos "distinctly more metallic"). What reads as metal
  // in top_34_flight / top_clean is not the colour: it is a skin of separate fastened sheets. Each panel sits at a
  // slightly different angle and has its own gloss, so the sheen breaks at every joint and changes panel to panel;
  // the surface also has a faint oil-can waviness. One uniform roughness on a perfectly fair skin (as before) rolls
  // the highlight smoothly over the whole body, which is the vinyl look.
  let pid = floor(pa.tone * 255.0 + 0.5);                        // panel tones are unique per panel (panels.ts)
  let h1 = hash1(vec2f(pid, 3.7)) - 0.5;
  let h2 = hash1(vec2f(pid, 11.3)) - 0.5;
  let h3 = hash1(vec2f(pid, 29.1)) - 0.5;
  // semi-gloss aged polyurethane: sharper than the old 0.58 satin, varying by panel (+-0.10) and in broad patches;
  // touched-up panels glossier, sun-faded paint flatter, grime in the seams flat
  m.rough = 0.42 + 0.2 * h3 + 0.08 * (n1 - 0.5) - 0.10 * fresh + 0.10 * fade + 0.12 * pa.seam;
  m.f0 = vec3f(0.045);
  m.emis = vec3f(0.0);
  m.cavity = 1.0 - 0.55 * pa.seam;
  // groove bevel: shading normal tilts into the seam (height = -depth * seam)
  let gT = pa.grad - rn * dot(rn, pa.grad);
  // panel facets (~1.4 deg per panel) and low-frequency waviness (~0.5 deg over 0.3-1 m), both in the rest frame
  let rfv = select(vec3f(0.0, 0.0, 1.0), vec3f(1.0, 0.0, 0.0), abs(rn.z) > 0.9);
  let t1 = normalize(cross(rn, rfv));
  let t2 = cross(rn, t1);
  let facet = (t1 * h1 + t2 * h2) * 0.05 * select(0.0, 1.0, skin);
  let wave = (t1 * (vn3(r * 2.6) - 0.5) + t2 * (vn3(r * 2.6 + vec3f(17.0, 5.0, 9.0)) - 0.5)) * 0.018;
  let P = parts[u32(i.mat.z + 0.5)].m;
  m.dn = mat3x3f(P[0].xyz, P[1].xyz, P[2].xyz) * (gT * 0.0016 + facet + wave);
  return m;
}

fn material(i: VO) -> Mat {
  var m: Mat;
  m.f0 = vec3f(0.04); m.rough = 0.6; m.emis = vec3f(0.0); m.cavity = 1.0;
  let id = u32(i.mat.x + 0.5);
  let fwp = vec2f(length(vec2f(dpdx(i.uv.x), dpdy(i.uv.x))), length(vec2f(dpdx(i.uv.y), dpdy(i.uv.y))));
  let gx = dpdx(i.rest);
  let gy = dpdy(i.rest);
  switch id {
    case 0u: { m = paint(i, fwp, gx, gy); }
    case 2u: {   // intake duct depth / nozzle interior / dark holes
      m.albedo = vec3f(0.02); m.rough = 0.8;
      let k = u32(i.mat.z + 0.5);
      if (k == u32(J.sh.z + 0.5) || k == u32(J.sh.w + 0.5)) {
        let e = select(J.misc.y, J.misc.z, k == u32(J.sh.w + 0.5));
        let rpm = select(J.noz.z, J.noz.w, k == u32(J.sh.w + 0.5));
        // hot liner: dull red at MIL, bright orange-yellow in afterburner
        m.emis = vec3f(1.0, 0.35, 0.08) * (0.004 * smoothstep(0.85, 1.0, rpm)) + vec3f(1.0, 0.55, 0.2) * e * 0.6;
      }
    }
    case 3u: {   // F404 nozzle: 12 outer flaps over 12 seals (separate plates, details.ts), grey ceramic-coated, heat-darkened aft
      // uv: x = metres aft of the nozzle connect station, y = across the plate 0..1 (+2 on a seal)
      let t = i.uv.x;
      let isSeal = i.uv.y >= 1.5;
      let q = fract(i.uv.y);
      let lip = smoothstep(0.0, 0.12, q) * smoothstep(1.0, 0.88, q);   // darker toward each plate edge
      // tones from the user's reference photos (tools/photomatch/tones.py, aft_close/rear views, 2026-12-06): the
      // flaps read about as bright as the aft fuselage paint and warm bronze-grey (heat-tinted coating), the seals a
      // step darker, soot only in the last ~10% at the exit.
      var base = select(srgb(vec3f(64.0, 62.0, 60.0)), srgb(vec3f(46.0, 45.0, 44.0)), isSeal);   // 2026-12-09: was 86/66, read tan next to aft_close
      base *= 0.8 + 0.2 * lip;
      // a stiffening rib down the middle of each flap
      if (!isSeal) { base *= 1.0 - 0.12 * smoothstep(0.06, 0.0, abs(q - 0.5)); }
      // heat: warmer (bronze) toward the exit, a sooty band at the trailing edge, streaks along each plate
      base = mix(base, srgb(vec3f(70.0, 60.0, 50.0)), smoothstep(0.3, 0.8, t) * 0.45);
      base *= 1.0 - 0.5 * smoothstep(0.78, 0.86, t);
      base *= 0.9 + 0.2 * fbm3(vec3f(t * 4.0, i.uv.y * 9.0 + f32(u32(i.mat.z)) * 3.0, i.rest.y * 2.0));
      m.albedo = base; m.f0 = vec3f(0.07); m.rough = 0.48;
    }
    case 4u: {   // tyre: uv = (0..1 across the section, bead to bead; angle). Tread worn dusty grey, sidewalls darker, satin
      let x = i.uv.x;
      let tread = smoothstep(0.30, 0.36, x) * smoothstep(0.70, 0.64, x);
      let n = fbm3(i.rest * vec3f(30.0, 30.0, 30.0));
      m.albedo = mix(vec3f(0.022), vec3f(0.042, 0.041, 0.04), tread) * (0.85 + 0.3 * n);
      m.rough = mix(0.7, 0.92, tread);
      // shoulder scuffing and a faint lettering band on the sidewalls
      let band = smoothstep(0.1, 0.13, x) * smoothstep(0.2, 0.17, x) + smoothstep(0.8, 0.83, x) * smoothstep(0.9, 0.87, x);
      m.albedo *= 1.0 + 0.25 * band * step(0.5, fract(i.uv.y * 18.0));
    }
    case 18u: {   // wheel rim: gloss white paint, dark windows between the spokes, brake dust toward the centre and flange
      let r = i.uv.x;
      let inner = r >= 3.0;
      let rr = select(r, r - 4.0, inner);
      var c = srgb(vec3f(214.0, 214.0, 208.0));
      let nw = select(10.0, 6.0, i.rest.x > 2.0);   // nose wheels (ahead of the CG) have six openings
      let a = fract(i.uv.y * nw);
      let win = smoothstep(0.30, 0.26, abs(a - 0.5)) * smoothstep(0.5, 0.54, rr) * smoothstep(0.82, 0.78, rr);
      c = mix(c, vec3f(0.012), select(win, 0.0, inner) * 0.95);
      c *= 1.0 - 0.35 * smoothstep(0.9, 1.05, rr);           // flange: rubber and dust
      c *= 1.0 - 0.25 * smoothstep(0.5, 0.2, rr);            // brake dust around the boss
      c *= select(1.0, 0.75, inner);
      c *= 0.9 + 0.2 * fbm3(i.rest * 25.0);
      m.albedo = c; m.rough = 0.38;
    }
    case 19u: {   // formation strip light (electroluminescent panel): pale yellow-green when off, faint green glow
      m.albedo = srgb(vec3f(176.0, 190.0, 138.0)); m.rough = 0.3; m.f0 = vec3f(0.04);
      m.emis = vec3f(0.0012, 0.0025, 0.0008) * (1.0 + 36.0 * F.wx[4].w);
    }
    case 20u: {   // bare metal (titanium / steel): nozzle shroud ring, brakes, bolts, flameholder
      let n = fbm3(i.rest * vec3f(6.0, 20.0, 20.0));
      m.albedo = vec3f(0.06); m.f0 = srgb(vec3f(168.0, 160.0, 148.0)) * (0.85 + 0.3 * n); m.rough = 0.32 + 0.15 * n;
    }
    case 21u: {   // nozzle divergent liner: 12 flaps + 12 seals, sooty bronze, darker toward the throat
      let ang = i.uv.y * 24.0;
      let cell = fract(ang);
      let seam = smoothstep(0.08, 0.0, min(cell, 1.0 - cell));
      let isSeal = (u32(floor(ang)) & 1u) == 1u;
      var c = select(srgb(vec3f(66.0, 58.0, 50.0)), srgb(vec3f(50.0, 46.0, 42.0)), isSeal);
      c *= (1.0 - 0.5 * seam) * mix(0.35, 1.0, smoothstep(0.32, 0.8, i.uv.x));
      c *= 0.85 + 0.3 * fbm3(vec3f(i.uv.x * 6.0, ang, 0.0));
      m.albedo = c; m.rough = 0.6; m.f0 = vec3f(0.05);
      let k = u32(i.mat.z + 0.5);
      if (k == u32(J.sh.z + 0.5) || k == u32(J.sh.w + 0.5)) {
        let e = select(J.misc.y, J.misc.z, k == u32(J.sh.w + 0.5));
        m.emis = vec3f(1.0, 0.5, 0.18) * e * 0.25 * smoothstep(0.85, 0.35, i.uv.x);
      }
    }
    case 5u: {   // gear struts: gloss white, grimy (hydraulic fluid, brake dust) toward the wheels
      let g = fbm3(i.rest * 8.0);
      m.albedo = srgb(vec3f(212.0, 212.0, 206.0)) * (0.8 + 0.2 * g) * mix(1.0, 0.8, smoothstep(1.0, 1.7, i.rest.z)); m.rough = 0.35 + 0.15 * g;
    }
    case 12u: { m.albedo = vec3f(0.03); m.f0 = vec3f(0.62); m.rough = 0.14; }   // chrome (oleo pistons, jack rods)
    case 22u: {   // wheel-bay interior and door insides: gloss white, grimier and darker deeper in and toward the roof
      let g = fbm3(i.rest * 6.0);
      m.albedo = srgb(vec3f(206.0, 206.0, 200.0)) * (0.78 + 0.22 * g); m.rough = 0.4 + 0.2 * g;
    }
    case 23u: { m.albedo = srgb(vec3f(168.0, 26.0, 30.0)); m.rough = 0.4; }   // red door / panel edges (USN gear-door warning red)
    case 7u: { m.albedo = vec3f(0.035); m.rough = 0.7; }   // cockpit
    case 8u: {   // AIM-9M: light grey, yellow warhead band, brown live-motor band (nose at s 9.714)
      m.albedo = srgb(vec3f(184.0, 187.0, 187.0)); m.rough = 0.42;
      let d = (CG_S - i.body.x) - 9.714;   // metres aft of the missile nose
      let wb = step(abs(d - 0.86), 0.022);
      let mb = step(abs(d - 1.40), 0.022);
      m.albedo = mix(m.albedo, srgb(vec3f(205.0, 168.0, 38.0)), wb);
      m.albedo = mix(m.albedo, srgb(vec3f(118.0, 82.0, 48.0)), mb);
      m.albedo *= 1.0 - 0.05 * step(2.45, d);   // slightly darker aft (motor heat)
    }
    case 16u: { m.albedo = srgb(vec3f(214.0, 140.0, 22.0)); m.rough = 0.12; m.f0 = vec3f(0.05); }   // amber IR seeker dome
    case 17u: { m.albedo = vec3f(0.01); m.rough = 0.08; m.f0 = vec3f(0.42); }   // rear-view mirror: aged glass; mostly sees the dark headbox and canopy aft
    case 9u: {   // light lenses (details.ts lens()): clear coloured glass over a reflector, lit
      // red port / green starboard position lights (LEX, wing tips); aft of s 13.5: white tail light at the right
      // fin's trailing-edge tip, red anti-collision strobes on the fins' outboard faces
      let ls = CG_S - i.rest.x;
      var tint = select(vec3f(0.85, 0.04, 0.03), vec3f(0.08, 0.80, 0.30), i.rest.y > 0.0);
      if (ls > 13.5 && i.rest.z < -1.0) {
        tint = select(vec3f(0.85, 0.04, 0.03), vec3f(0.92, 0.90, 0.82), ls > 14.85 && i.rest.y > 0.0);
      }
      m.albedo = tint * 0.35; m.rough = 0.08; m.f0 = vec3f(0.045);
      m.emis = tint * 0.12;
    }
    case 10u: { m.albedo = vec3f(0.03); m.rough = 0.9; }
    case 11u: { m.albedo = vec3f(0.05); m.rough = 0.5; }   // canopy frame
    case 13u: {   // helmet: white with a dark visor on the front
      m.albedo = srgb(vec3f(200.0, 200.0, 195.0)); m.rough = 0.35;
      if (dot(normalize(i.bnrm), vec3f(1.0, 0.0, 0.0)) > 0.35 && i.body.z > -0.97) { m.albedo = vec3f(0.01); m.rough = 0.1; m.f0 = vec3f(0.05); }
    }
    case 15u: {   // intake duct: white paint fading into the dark
      m.albedo = mix(srgb(vec3f(200.0, 200.0, 195.0)), vec3f(0.01), smoothstep(0.0, 0.8, i.uv.x)); m.rough = 0.6;
    }
    case 6u: { m = paint(i, fwp, gx, gy); }
    default: { m.albedo = vec3f(0.2); }
  }
  return m;
}

fn light(i: VO, m: Mat, n: vec3f) -> vec3f {
  let v = normalize(-i.world);
  let wz = i.world.z + F.camPos.z;
  let L = F.sunDir;
  let E = jetSun(wz);
  let ndl = max(dot(n, L), 0.0);
  let ndv = max(dot(n, v), 1e-3);
  let sh = ownShadowAt(i.world, n) * smoothstep(-0.02, 0.06, dot(normalize(i.nrm), L) + 0.04);
  let ao = mix(1.0, i.ao, 0.92);
  // direct: Lambert + GGX
  let h = normalize(L + v);
  let ndh = max(dot(n, h), 0.0);
  let a = max(m.rough * m.rough, 0.003);
  let a2 = a * a;
  let dd = ndh * ndh * (a2 - 1.0) + 1.0;
  let Dg = a2 / (PI * dd * dd);
  let k = (m.rough + 1.0) * (m.rough + 1.0) / 8.0;
  let G = ndl / (ndl * (1.0 - k) + k) * ndv / (ndv * (1.0 - k) + k);
  let Fr = m.f0 + (1.0 - m.f0) * pow(1.0 - max(dot(h, v), 0.0), 5.0);
  let spec = Dg * G * Fr / (4.0 * ndv * max(ndl, 1e-3)) * E * ndl * sh;
  let diffuse = m.albedo / PI * E * ndl * sh;
  // ambient: sky dome by normal, ground bounce from below; occluded by baked AO
  let amb = m.albedo * (lampLight(i.world + F.camPos, n) / PI + atmo.skyAmbient.rgb * (0.5 + 0.5 * n.z) + groundRadiance(wz) * (0.5 - 0.5 * n.z)) * ao;
  // environment reflection (sky above, ground below), specular occlusion from AO
  let r = reflect(-v, n);
  let env = envRadiance(r) * envBRDF(m.f0, m.rough, ndv) * saturate(ao * 1.2 - 0.1) * m.cavity;
  return diffuse + spec * m.cavity + amb + env + m.emis;
}

@fragment fn fs(i: VO, @builtin(front_facing) ff: bool) -> @location(0) vec4f {
  let id = u32(i.mat.x + 0.5);
  if (J.misc.w > 0.5 && (id == 13u || id == 7u)) { discard; }   // pilot hidden in the cockpit view
  var n = normalize(i.nrm);
  if (J.dbg.x > 0.5) { return vec4f(zebra(i, select(-n, n, ff), id), 1.0); }
  let m = material(i);
  n = normalize(n + m.dn);
  if (!ff) { n = -n; }
  return vec4f(light(i, m, n), 1.0);
}

// Reflection-line ("zebra") check: stripes fixed in the environment, seen in a mirror finish. Breaks in a stripe
// = a crease (tangent break), kinks or a sudden change in stripe width = a curvature break, wobbles = ripples.
fn zebra(i: VO, n: vec3f, id: u32) -> vec3f {
  let v = normalize(-i.world);
  let r = reflect(-v, n);
  // modes: 0 reflection elevation, 1 reflection azimuth (view-dependent zebra); 2/3/4 isophotes of the body-frame
  // normal (fore-aft, lateral, vertical component): fixed to the jet, so they can be compared shot to shot
  let mode = u32(J.dbg.z + 0.5);
  var nb = normalize(i.bnrm);
  if (dot(nb, nb) < 0.5) { nb = n; }
  var a = asin(clamp(r.z, -1.0, 1.0));
  if (mode == 1u) { a = atan2(r.y, r.x); }
  if (mode == 2u) { a = asin(clamp(nb.x, -1.0, 1.0)); }
  if (mode == 3u) { a = asin(clamp(nb.y, -1.0, 1.0)); }
  if (mode == 4u) { a = asin(clamp(nb.z, -1.0, 1.0)); }
  let x = a * J.dbg.y / 3.14159265;
  let w = max(fwidth(x), 1e-4);
  let st = smoothstep(-w, w, abs(fract(x) - 0.5) - 0.25);
  // (scene radiance goes through exposure and the tonemap: these levels land near black and white)
  let base = mix(0.0, 0.12, st) * (0.5 + 0.5 * max(dot(n, v), 0.0));
  // paint and radome in black/white; everything else tinted so the eye stays on the skin
  if (id == 0u || id == 6u) { return vec3f(base); }
  return vec3f(base * 0.5, base * 0.35, base * 0.2) + vec3f(0.05, 0.02, 0.0);
}

// canopy glass: thin, faintly gold-tinted, strongly reflective at grazing angles
@fragment fn fsGlass(i: VO, @builtin(front_facing) ff: bool) -> @location(0) vec4f {
  var n = normalize(i.nrm);
  let v = normalize(-i.world);
  if (dot(n, v) < 0.0) { n = -n; }
  let ndv = max(dot(n, v), 1e-3);
  let f0 = 0.07;
  let Fr = f0 + (1.0 - f0) * pow(1.0 - ndv, 4.0);
  let r = reflect(-v, n);
  // acrylic with a gold ITO coating: slightly warm reflection
  var refl = envRadiance(r) * Fr * vec3f(1.0, 0.94, 0.80);
  // sun glint
  let hh = normalize(F.sunDir + v);
  let sh = ownShadowAt(i.world, n);
  refl += jetSun(i.world.z + F.camPos.z) * pow(max(dot(n, hh), 0.0), 900.0) * 6.0 * Fr * sh;
  // transmission: gold-tinted coating absorbs a little; alpha = 1 - transmission
  let T = (1.0 - Fr) * 0.48;
  let tint = vec3f(1.0, 0.93, 0.78);
  // premultiplied: reflection + a faint scatter from the coating; dst keeps T (tint applied via scatter loss)
  let haze = ambientFor(n) * vec3f(0.06, 0.05, 0.03) * 0.35;
  let a = 1.0 - T;
  return vec4f(refl + haze * tint, a);
}

// canopy seen from inside (additive, emissive pass): faint reflections of the pit and the sky off the inner
// acrylic surface, plus forward-scattered sun haze from the coating and fine scratches when looking sunward
@fragment fn fsGlassIn(i: VO) -> @location(0) vec4f {
  var n = normalize(i.nrm);
  let v = normalize(-i.world);
  if (dot(n, v) < 0.0) { n = -n; }
  let ndv = max(dot(n, v), 1e-3);
  let Fr = 0.039 + 0.961 * pow(1.0 - ndv, 5.0);
  let r = reflect(-v, n);
  // reflected ray: mostly back into the dim pit; up-going rays see sky through the opposite side
  let pit = atmo.skyAmbient.rgb * 0.05 + jetSun(i.world.z + F.camPos.z) * max(F.sunDir.z, 0.0) * 0.012;
  let refl = mix(pit, skyRadiance(normalize(vec3f(r.xy, max(r.z, 0.02)))) * 0.5, smoothstep(-0.1, 0.4, r.z));
  let toSun = max(dot(-v, F.sunDir), 0.0);
  let scratch = 0.6 + 0.8 * vn3(i.body * vec3f(5.0, 260.0, 260.0));
  let haze = jetSun(i.world.z + F.camPos.z) * (pow(toSun, 12.0) * 0.010 + pow(toSun, 200.0) * 0.06) * scratch;
  // rain on the glass (Phase 16): beads that sit at rest, threads that run aft with the air
  var wetA = 0.0; var wetL = vec3f(0.0);
  if (F.wx[2].x > 0.0 && F.camPos.z - F.cascadeTexel.w < F.wx[0].x + 200.0) {
    var here = F.wx[2].x;
    if (F.wx[1].x > 0.0) { here *= textureSampleLevel(cloudT, repSmp, (F.camPos.xy - F.wx[4].xy * F.time) / 49152.0, 0.0).g; }
    let run = saturate(J.gnd.w / 60.0);
    // around the hoop and along the body; streaks slide aft (-x)
    let u = atan2(i.body.y, -i.body.z - 0.5) * 0.55; let x = i.body.x;
    for (var k = 0; k < 2; k++) {
      let sc = select(vec2f(38.0, 70.0), vec2f(75.0, 120.0), k == 1) * mix(vec2f(1.6), vec2f(0.32, 1.15), run);
      let q = vec2f(x + F.time * run * select(1.3, 2.1, k == 1), u + 0.0015 * sin(x * 23.0 + floor(u * 90.0)) * run) * sc + f32(k) * 17.3;
      let c = floor(q); let h = vec2f(h21(c), h21(c + 31.7)); let life = fract(F.time * 0.35 + h21(c + 5.1) * 7.0);
      if (h.x > here * 0.6) { continue; }
      let r = (fract(q) - 0.25 - 0.5 * h) / mix(0.24, 0.13, h.y);
      let d2 = dot(r, r);
      if (d2 < 1.0) {
        let b = (1.0 - d2) * mix(1.0 - life * life, 1.0, run);
        // a bead is a small lens: bright low (the sky, upside down), dark rim
        let up = dot(normalize(F.camUp), n);
        wetA = max(wetA, b * 0.42 * (1.0 - smoothstep(-0.05, 0.20, v.z))); wetL += (1.0 - smoothstep(-0.05, 0.20, v.z)) * skyRadiance(normalize(vec3f(-v.xy, 0.35 + 0.4 * r.y))) * b * (0.55 + 0.35 * r.y);
      }
    }
  }
  return vec4f(refl * Fr + haze * vec3f(1.0, 0.95, 0.85) + wetL * 0.42, wetA * 0.5);
}

// ---------------------------------------------------------------- afterburner plume (volumetric, ray-marched)
struct FO { @builtin(position) pos: vec4f, @location(0) world: vec3f, @location(1) @interpolate(flat) e: f32 };

// 2026-12-13: sized from the nozzle: core length 1.0 m at min AB .. 4.2 m at MAX, box to 1.7x that for the tail
fn plumeAB(e: f32) -> f32 { return select(J.misc.y, J.misc.z, e > 0.5); }
fn plumeLen(e: f32) -> f32 { return 1.7 * (1.0 + 3.2 * plumeAB(e)) + 0.3; }
// nozzle exit at model s 16.566, y 0.475, z 0.195 with the CG at s 10.13, z 0.2 (body frame: x fwd, z down)
fn plumeAxis(e: f32) -> vec3f { return vec3f(-6.436, select(-0.475, 0.475, e > 0.5), 0.005); }
// exit radius: 0.27 m closed (MIL), x1.40 fully open (the shader's flap scale, aircraft.ts)
fn plumeExitR(e: f32) -> f32 { return 0.27 * (1.0 + 0.40 * select(J.noz.x, J.noz.y, e > 0.5)); }

@vertex fn vsFlame(@location(0) q: vec4f) -> FO {
  let e = q.w;
  let L = plumeLen(e);
  let a = plumeAxis(e);
  // box around the plume in body coords: x from the nozzle exit aft by L, +-0.5 m around the axis
  let p = vec3f(a.x - (q.x * 0.5 + 0.5) * L, a.y + q.y * 0.55, a.z + q.z * 0.55);
  let w = parts[0].m * vec4f(p, 1.0);
  var o: FO;
  o.pos = F.viewProj * vec4f(w.xyz, 1.0);
  o.world = w.xyz;
  o.e = e;
  return o;
}

@fragment fn fsFlame(i: FO) -> @location(0) vec4f {
  let e = i.e;
  let ab = plumeAB(e);
  if (ab < 0.01) { discard; }
  let M = parts[0].m;
  let R = mat3x3f(M[0].xyz, M[1].xyz, M[2].xyz);
  let Rt = transpose(R);
  let ro = Rt * (-M[3].xyz);                    // camera in body coords
  let rd = normalize(Rt * normalize(i.world));
  let L = plumeLen(e);
  let a = plumeAxis(e);
  let bmin = vec3f(a.x - L, a.y - 0.55, a.z - 0.55);
  let bmax = vec3f(a.x, a.y + 0.55, a.z + 0.55);
  let inv = 1.0 / rd;
  let t0 = (bmin - ro) * inv;
  let t1 = (bmax - ro) * inv;
  let tn = max(max(min(t0.x, t1.x), min(t0.y, t1.y)), min(t0.z, t1.z));
  let tf = min(min(max(t0.x, t1.x), max(t0.y, t1.y)), max(t0.z, t1.z));
  if (tf <= max(tn, 0.0)) { discard; }
  let ta = max(tn, 0.0);
  let N = 48;
  let ds = (tf - ta) / f32(N);
  var sum = vec3f(0.0);
  // F404 reheat in daylight: a translucent cone that fills the exit and tapers to a point (the core), a faint wider
  // envelope, and a train of shock diamonds. Min AB: short, blue-violet, see-through; MAX: long yellow-orange with
  // 4-5 distinct diamonds. Radius from the actual nozzle exit (it opens with the burner).
  let re = plumeExitR(e);
  let Lc = 1.0 + 3.2 * ab;                      // core length (m)
  let sp = 0.50 + 0.22 * ab;                    // diamond spacing (m), grows with pressure ratio
  let jitter = hash1(i.pos.xy + F.time);
  for (var k = 0; k < N; k++) {
    let p = ro + rd * (ta + (f32(k) + jitter) * ds);
    let t = a.x - p.x;                          // metres aft of the exit
    if (t < 0.0) { continue; }
    let r = length(p.yz - a.yz);
    let u = t / Lc;
    let rc = re * 0.92 * pow(max(1.0 - u, 0.0), 0.65);
    let core = exp(-pow(r / max(rc, 0.012), 4.0)) * smoothstep(0.0, 0.04, t) * smoothstep(1.0, 0.75, u);
    let rv = re * (1.0 + 0.12 * t);
    let env = exp(-2.5 * (r / rv) * (r / rv)) * exp(-t / (0.45 * Lc + 0.4));
    let dia = pow(0.5 + 0.5 * cos(6.2831 * (t - 0.12) / sp), 12.0) * smoothstep(0.08, 0.25, t) * exp(-t / (0.75 * Lc))
      * exp(-pow(r / (0.55 * rc + 0.015), 2.0));
    let w = clamp(u + 0.45 * ab, 0.0, 1.0);
    let cCore = mix(vec3f(0.42, 0.45, 1.0), vec3f(1.0, 0.58, 0.22), smoothstep(0.15, 0.75, w));
    let cEnv = mix(vec3f(0.5, 0.45, 1.0), vec3f(1.0, 0.6, 0.35), ab);
    let flick = 0.85 + 0.3 * vn3(vec3f(t * 3.0 - F.time * 40.0, r * 8.0, e * 7.0));
    sum += (cCore * core * flick + cEnv * env * 0.07 + vec3f(1.0, 0.9, 0.75) * dia * 2.6) * ds;
  }
  return vec4f(sum * (0.25 + 0.75 * ab) * 0.30, 0.0);
}

// ---------------------------------------------------------------- condensation (ray-marched, additive)
// Physics, not stock shapes: each effect appears where the air is cooled below its dew point by the local
// pressure drop, and its texture moves the way the air does.
//  - Structures fixed to the flow field (vortex core path, wing pressure peak, shock position) are steady in
//    the jet frame; only the condensate fluctuations stream aft, at about the local airspeed (J.vap2.y is the
//    distance the air has travelled, wrapped at FLOWP metres, with noise periodic in that wrap).
//  - At 150-200 m/s that is several metres per frame, so the along-flow scale of the fluctuations is kept long
//    (8-16 m): what a camera exposure would show as streaks rather than slow billows.
// J.vap:  LEX vortex, wing sheet, vapour-cone strength (0..1), alpha (rad)
// J.vap2: vortex burst station (model s), flow distance (m, mod FLOWP), -, -
// J.vap3: supersonic-pocket size upper / lower (0..1), dew-point spread (0..1), terminal-shock station (model s)
// Geometry in model coordinates (s aft of the nose, y right, z up), from geometry.ts: LEX edge s 3.0 / y 0.45 to
// s 9.4 / y 1.22; wing LE s = 7.99 + tan(26.7) y, chord 4.82 -> 1.69 at the tip y 5.715, upper surface z ~0.46.
const V_CGS = 10.13;
const V_CGZ = 0.2;
const FLOWP = 256.0;
struct VPO { @builtin(position) pos: vec4f, @location(0) world: vec3f };

fn toModel(b: vec3f) -> vec3f { return vec3f(V_CGS - b.x, b.y, V_CGZ - b.z); }
// march bounds in body coords (covers both sides): s 4.8..23, |y| < 6, z -1.9..2.6
const VAP_MIN = vec3f(-12.9, -6.0, -2.4);
const VAP_MAX = vec3f(5.3, 6.0, 2.1);
// vapour-cone bounds (s 6.6..16.5, radius 11 m about z 0.45) and the proxy box drawn for both
const CONE_MIN = vec3f(-6.5, -11.1, -11.4);
const CONE_MAX = vec3f(3.6, 11.1, 10.9);
const PROXY_MIN = vec3f(-13.0, -11.2, -11.5);
const PROXY_MAX = vec3f(5.4, 11.2, 11.0);
fn boxT(ro: vec3f, rd: vec3f, bmin: vec3f, bmax: vec3f) -> vec2f {
  let inv = 1.0 / rd;
  let t0 = (bmin - ro) * inv;
  let t1 = (bmax - ro) * inv;
  return vec2f(max(max(min(t0.x, t1.x), min(t0.y, t1.y)), min(t0.z, t1.z)), min(min(max(t0.x, t1.x), max(t0.y, t1.y)), max(t0.z, t1.z)));
}

// value noise periodic in x (period `per` cells), so the flow distance can wrap without a pop
fn hP(i: vec3f, per: f32) -> f32 { return hash3(vec3f(i.x - per * floor(i.x / per), i.y, i.z)); }
fn vnP(p: vec3f, per: f32) -> f32 {
  let i = floor(p);
  let f = fract(p);
  let u = f * f * (3.0 - 2.0 * f);
  let a = mix(mix(hP(i, per), hP(i + vec3f(1.0, 0.0, 0.0), per), u.x), mix(hP(i + vec3f(0.0, 1.0, 0.0), per), hP(i + vec3f(1.0, 1.0, 0.0), per), u.x), u.y);
  let b = mix(mix(hP(i + vec3f(0.0, 0.0, 1.0), per), hP(i + vec3f(1.0, 0.0, 1.0), per), u.x), mix(hP(i + vec3f(0.0, 1.0, 1.0), per), hP(i + vec3f(1.0, 1.0, 1.0), per), u.x), u.y);
  return mix(a, b, u.z);
}
fn fbmP(p0: vec3f, per0: f32) -> f32 {
  var p = p0; var per = per0; var a = 0.5; var s = 0.0;
  for (var k = 0; k < 3; k++) { s += a * vnP(p, per); p = p * 2.0 + vec3f(0.0, 11.3, 5.1); per *= 2.0; a *= 0.5; }
  return s / 0.875;
}
/** along-flow noise coordinate: (s - speed factor x flow distance) at `freq` cycles/m (FLOWP * freq integer) */
fn flowX(s: f32, k: f32, freq: f32) -> f32 { return (s - k * J.vap2.y) * freq; }

@vertex fn vsVapor(@location(0) q: vec3f) -> VPO {
  let p = mix(PROXY_MIN, PROXY_MAX, q * 0.5 + 0.5);
  let w = parts[0].m * vec4f(p, 1.0);
  var o: VPO;
  o.pos = F.viewProj * vec4f(w.xyz, 1.0);
  o.world = w.xyz;
  return o;
}
// camera inside the bounds (cockpit): one full-screen triangle instead of the box, at a view depth of 1 m so
// the cockpit interior close to the eye (seat, rails, consoles) still hides the vapour; the LEX and wing are
// further out and the march's own occlusion tests handle them
@vertex fn vsVaporFull(@builtin(vertex_index) k: u32) -> VPO {
  let uv = vec2f(f32((k << 1u) & 2u), f32(k & 2u));
  let ndc = uv * 2.0 - 1.0;
  let c = F.viewProj * vec4f(F.camFwd * 1.0, 1.0);
  var o: VPO;
  o.pos = vec4f(ndc, c.z / c.w, 1.0);
  let pw = F.invViewProj * vec4f(ndc, 0.5, 1.0);
  o.world = pw.xyz / pw.w;
  return o;
}

// LEX vortex core path (right side), lifting toward the free stream aft of the wing root at high alpha
fn vortexCore(s: f32) -> vec2f {
  var c: vec2f;
  if (s < 9.4) { c = mix(vec2f(0.62, 0.80), vec2f(1.25, 0.86), saturate((s - 5.0) / 4.4)); }
  else if (s < 14.0) { c = mix(vec2f(1.25, 0.86), vec2f(1.62, 1.05), (s - 9.4) / 4.6); }
  else { c = vec2f(1.62, 1.05) + vec2f(0.063, 0.042) * (s - 14.0); }
  c.y += max(s - 9.4, 0.0) * tan(clamp(J.vap.w, 0.0, 0.7)) * 0.3;
  return c;
}

/** surfaces between the camera and a sample: wing/LEX planform, fuselage centre plane, cockpit sills */
fn vaporHidden(c: vec3f, p: vec3f) -> bool {
  let zp = 0.48;
  if ((c.z - zp) * (p.z - zp) < 0.0) {
    let x = mix(c, p, (zp - c.z) / (p.z - c.z));
    let y = abs(x.y);
    let le = select(7.99 + 0.503 * y, 3.0 + max(y - 0.45, 0.0) / 0.77 * 6.4, y < 1.22);
    let te = select(7.99 + 0.503 * y + 4.82 - 0.548 * y, 17.0, y < 1.0);
    if (y < 5.7 && x.x > select(le, 0.5, y < 0.45) && x.x < te) { return true; }
  }
  if (c.y * p.y < 0.0) {
    let x = mix(c, p, c.y / (c.y - p.y));
    var top = 0.9;
    if (x.x < 3.0) { top = 0.8; } else if (x.x < 7.0) { top = 1.0; } else if (x.x < 12.0) { top = 1.2; }
    if (x.x > 0.5 && x.x < 17.0 && x.z < top && x.z > -0.5) { return true; }
  }
  for (var sd = -1.0; sd <= 1.0; sd += 2.0) {
    let ys = 0.42 * sd;
    if ((c.y - ys) * (p.y - ys) < 0.0) {
      let x = mix(c, p, (ys - c.y) / (p.y - c.y));
      if (x.x > 3.5 && x.x < 7.5 && x.z < 1.0 && x.z > 0.0) { return true; }
    }
  }
  return false;
}

fn vaporDensity(m: vec3f) -> f32 {
  let t = F.time;
  let s = m.x;
  let y = abs(m.y);
  let side = sign(m.y);
  var d = 0.0;
  // LEX vortex: the core (steady in the jet frame, a fixed helical twist) carries condensate aft at ~1.2x the
  // free stream (axial jet in the core). Past the burst point the core stagnates (~0.5x) and turns turbulent:
  // the tube balloons and its fluctuations decorrelate quickly.
  if (J.vap.x > 0.001 && s > 4.8) {
    let c = vortexCore(s);
    let dv = vec2f(y, m.z) - c;
    let sb = J.vap2.x;
    let burst = max(s - sb, 0.0);
    let r = 0.05 + 0.022 * (s - 5.0) + 0.16 * burst;
    let th = atan2(dv.y, dv.x * side);
    let tube = exp(-dot(dv, dv) / (r * r));
    let grow = smoothstep(4.8, 6.6, s) * exp(-burst / 1.7) * (1.0 - smoothstep(17.0, 23.0, s));
    let twist = 0.78 + 0.22 * sin(2.0 * th + s * 3.0);
    if (burst <= 0.0) {
      let n = fbmP(vec3f(flowX(s, 1.2, 0.125), dv.x * 5.0 + side * 7.0, dv.y * 5.0), FLOWP * 0.125);
      d += J.vap.x * 16.0 * tube * grow * twist * mix(0.6, 1.45, n);
    } else {
      let n = fbmP(vec3f(flowX(s, 0.5, 0.25), dv.x * 3.0 + side * 7.0, dv.y * 3.0 + t * 1.8), FLOWP * 0.25);
      d += J.vap.x * 9.0 * tube * grow * saturate(n * 1.7 - 0.25);
    }
  }
  // wing upper-surface sheet: in the suction peak behind the leading edge, where the air accelerates to
  // ~1.3x the free stream; the condensate flickers as the boundary layer and pressure fluctuate
  if (J.vap.y > 0.001 && y > 0.95 && y < 5.7) {
    let le = 7.99 + 0.503 * y;
    let ch = 4.82 - 0.548 * y;
    let f = (s - le) / ch;
    let zup = 0.455 - (y - 1.0) * 0.0524 + ch * 0.045 * sqrt(saturate(f) * saturate(1.0 - f) * 4.0);
    let h = m.z - zup;
    if (h > -0.01 && f > 0.0 && f < 0.85) {
      let H = 0.05 + 0.25 * J.vap.y;
      let n = fbmP(vec3f(flowX(s, 1.3, 0.125), y * 2.5, h * 12.0 + t * 2.5), FLOWP * 0.125);
      let span = smoothstep(0.95, 1.4, y) * (1.0 - 0.6 * smoothstep(2.5, 5.7, y));
      let chord = smoothstep(0.02, 0.10, f) * (1.0 - smoothstep(0.30 + 0.25 * J.vap.y, 0.85, f));
      d += J.vap.y * 10.0 * exp(-max(h, 0.0) / H) * span * chord * saturate(n * 1.8 - 0.25);
    }
  }
  return d;
}

// Transonic vapour cone. Above the critical Mach a pocket of locally supersonic flow forms over the airframe
// (first on the upper surface under g, which raises the local Mach there) and ends in a near-normal shock.
// The expansion cools the air below its dew point; the shock re-compresses and evaporates it at once. So:
//  - size and shock station come from the pocket (Mach + load), the cloud boundary from where the cooling
//    beats the dew-point spread (humidity): a small cloud close to the airframe at onset that swells to the
//    photo's ~11 m cone near M 1 in saturated air;
//  - the forward face is a soft, straight expansion front; the rear face is the shock: sharp and flat;
//  - above M 1 the terminal shock runs off the tail and the cloud collapses (strength from the CPU side).
const CONE_R = 11.0;
fn coneDensity(m: vec3f) -> f32 {
  let dz = m.z - 0.45;
  let rr = length(vec2f(m.y, dz));
  let pk = mix(J.vap3.y, J.vap3.x, smoothstep(-1.5, 1.5, dz));
  if (pk < 0.01) { return 0.0; }
  let Rp = CONE_R * sqrt(pk);
  let ssh = J.vap3.w;
  let s0 = ssh - 5.4 * sqrt(pk);
  let sf = s0 + (ssh - s0) * saturate(rr / Rp);
  if (m.x < sf || m.x > ssh + 0.05 || rr > Rp) { return 0.0; }
  let excess = pk * (1.0 - rr / Rp) - J.vap3.z;
  if (excess <= 0.0) { return 0.0; }
  let depth = max(ssh - sf, 0.05);
  let front = smoothstep(sf, sf + 0.28 * depth, m.x);
  let back = 1.0 - smoothstep(ssh - 0.06, ssh + 0.03, m.x);
  let n = fbmP(vec3f(flowX(m.x, 1.0, 0.0625), m.y * 0.3, m.z * 0.3 + F.time * 0.4), FLOWP * 0.0625);
  return J.vap.z * 1.3 * saturate(excess / 0.1) * front * back * smoothstep(0.35, 0.9, rr) * (0.8 + 0.25 * n);
}

fn hgPhase(c: f32, g: f32) -> f32 { let g2 = g * g; return (1.0 - g2) / (4.0 * PI * pow(1.0 + g2 - 2.0 * g * c, 1.5)); }
/** in-scattered light per unit opacity for droplets (forward-peaked) at world height wz, view direction rdW */
fn vaporLight(rdW: vec3f, wz: f32) -> vec3f {
  let ph = hgPhase(dot(rdW, F.sunDir), 0.6) * 0.75 + 0.25 / (4.0 * PI);
  return jetSun(wz) * ph * 2.2 * step(0.0, F.sunDir.z + 0.05) + atmo.skyAmbient.rgb * 0.9;
}

@fragment fn fsVapor(i: VPO) -> @location(0) vec4f { return vaporMarch(i, true); }
@fragment fn fsVaporFull(i: VPO) -> @location(0) vec4f { return vaporMarch(i, false); }

fn vaporMarch(i: VPO, box: bool) -> vec4f {
  let M = parts[0].m;
  let R = mat3x3f(M[0].xyz, M[1].xyz, M[2].xyz);
  let Rt = transpose(R);
  let ro = Rt * (-M[3].xyz);                    // camera in body coords
  let rdW = normalize(i.world);
  let rd = normalize(Rt * rdW);
  let px = boxT(ro, rd, PROXY_MIN, PROXY_MAX);
  if (px.y <= max(px.x, 0.0)) { discard; }
  // box mode draws both faces: keep only the entry face so each pixel is marched once (from inside the
  // proxy only the far faces rasterize, so keep those)
  if (box && px.x > 0.0) { let tfr = length(i.world); if (abs(tfr - px.x) > abs(tfr - px.y)) { discard; } }
  let jitter = hash1(floor(i.pos.xy));
  let cm = toModel(ro);
  let L = vaporLight(rdW, F.camPos.z + M[3].z);
  var T = 1.0;
  var sum = vec3f(0.0);
  // LEX vortices and wing sheet
  let bv = boxT(ro, rd, VAP_MIN, VAP_MAX);
  if (J.vap.x + J.vap.y > 0.001 && bv.y > max(bv.x, 0.0)) {
    let ta = max(bv.x, 0.0);
    let N = 44;
    let ds = (bv.y - ta) / f32(N);
    for (var k = 0; k < N; k++) {
      let m = toModel(ro + rd * (ta + (f32(k) + jitter) * ds));
      let dn = vaporDensity(m);
      if (dn < 1e-3) { continue; }
      if (vaporHidden(cm, m)) { continue; }
      let a = 1.0 - exp(-dn * ds);
      sum += T * a * L;
      T *= 1.0 - a;
      if (T < 0.02) { break; }
    }
  }
  // vapour cone: smooth, so fewer steps; jitter hides the banding
  let bc = boxT(ro, rd, CONE_MIN, CONE_MAX);
  if (J.vap.z > 0.001 && bc.y > max(bc.x, 0.0)) {
    let ta = max(bc.x, 0.0);
    let N = 40;
    let ds = (bc.y - ta) / f32(N);
    for (var k = 0; k < N; k++) {
      let m = toModel(ro + rd * (ta + (f32(k) + jitter) * ds));
      let dn = coneDensity(m);
      if (dn < 1e-3) { continue; }
      if (vaporHidden(cm, m)) { continue; }
      let a = 1.0 - exp(-dn * ds);
      sum += T * a * L;
      T *= 1.0 - a;
      if (T < 0.02) { break; }
    }
  }
  return vec4f(sum, 0.0);
}

// ---------------------------------------------------------------- wingtip vortex trails (air-mass history)
// Points are laid down at the tips and then live in the air (src/aircraft/trails.ts): they drift with the
// wind, sink with the vortex pair's own downwash, spread by turbulent diffusion and evaporate. Each segment is
// a camera-facing ribbon shaded as a Gaussian tube (optical depth integrated across it), depth-tested.
struct TP { a: vec4f, b: vec4f };   // a: camera-relative position, radius; b: density, along-trail metres, -, valid
@group(2) @binding(0) var<storage, read> trail: array<TP>;
const TRAIL_SEG: u32 = 128u;        // segments per side (points per side = TRAIL_SEG + 1); must match trails.ts
struct TO {
  @builtin(position) pos: vec4f, @location(0) world: vec3f, @location(1) c: f32, @location(2) dens: f32,
  @location(3) u: f32, @location(4) obl: f32, @location(5) @interpolate(flat) side: f32,
};
@vertex fn vsTrail(@builtin(vertex_index) vi: u32) -> TO {
  let seg = vi / 6u;
  let k = vi % 6u;
  let sd = seg / TRAIL_SEG;
  let base = sd * (TRAIL_SEG + 1u) + seg % TRAIL_SEG;
  let A = trail[base];
  let B = trail[base + 1u];
  var o: TO;
  if (A.b.w < 0.5 || B.b.w < 0.5) { o.pos = vec4f(2.0, 2.0, -1.0, 1.0); return o; }
  let e = select(0.0, 1.0, k == 1u || k == 2u || k == 4u);
  let sg = select(-1.0, 1.0, k == 2u || k == 4u || k == 5u);
  let P = mix(A.a.xyz, B.a.xyz, e);
  let dir = B.a.xyz - A.a.xyz;
  let td = dir / max(length(dir), 1e-4);
  let v = normalize(P);
  var sv = cross(td, v);
  let sl = length(sv);
  sv = select(normalize(cross(v, vec3f(0.0, 0.0, 1.0))), sv / sl, sl > 1e-3);
  // keep at least ~0.7 px of radius so distant trails thin out by fading, not by aliasing away
  let r = mix(A.a.w, B.a.w, e);
  let px = 2.0 * dot(P, F.camFwd) * F.tanHalfFovY / F.viewport.y;
  let re = max(r, 0.7 * px);
  o.world = P + sv * sg * 2.5 * re;
  o.pos = F.viewProj * vec4f(o.world, 1.0);
  o.c = sg * 2.5;
  o.dens = mix(A.b.x, B.b.x, e) * r / re;
  o.u = mix(A.b.y, B.b.y, e);
  o.obl = 1.0 / max(sl, 0.25);
  o.side = f32(sd);
  return o;
}
@fragment fn fsTrail(i: TO) -> @location(0) vec4f {
  // condensate is patchy along the trail (laid down in gusts of lift and moisture): a pattern fixed in the air
  let n = 0.55 + 0.75 * vn3(vec3f(i.u * 0.12, i.side * 13.0, 0.0)) * (0.8 + 0.4 * vn3(vec3f(i.u * 0.6, i.side * 5.0, 3.0)));
  let tau = i.dens * 1.6 * exp(-i.c * i.c) * min(i.obl, 3.0) * n;
  let a = 1.0 - exp(-tau);
  return vec4f(a * vaporLight(normalize(i.world), F.camPos.z + i.world.z), 0.0);
}
