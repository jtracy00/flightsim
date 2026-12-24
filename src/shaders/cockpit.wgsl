// F/A-18C cockpit. Appended after aircraft.wgsl (shares group 1: part matrices, jet uniforms, own sun
// shadow, envRadiance / groundRadiance / envBRDF / noise helpers).
// Vertices: body frame, pm = (control, material, uv kind, AO). Control 0 is fixed.

struct Ctl { m: mat4x4f, e: vec4f };           // e: lamp lit, hover highlight
struct Pit {
  disp: vec4f,      // nits: L DDI, R DDI, MPCD, UFC windows
  disp2: vec4f,     // nits: IFEI, HUD symbology; legend backlight nits: instrument panel, consoles
  misc: vec4f,      // time, flood level, light test, camera in cockpit
  eye: vec4f,       // design eye (model frame)
};
@group(2) @binding(0) var<storage, read> ctls: array<Ctl>;
@group(2) @binding(1) var<uniform> P: Pit;
@group(2) @binding(2) var artTex: texture_2d<f32>;
@group(2) @binding(3) var dispTex: texture_2d<f32>;
@group(2) @binding(4) var hudTex: texture_2d<f32>;
@group(2) @binding(5) var pitSmp: sampler;

// 1 cd/m^2 in scene radiance units (sun irradiance at the top of the atmosphere = 1; white paper in full
// sun ~ 0.29 = 30,000 cd/m^2)
const NIT = 9.6e-6;

struct PO {
  @builtin(position) pos: vec4f,
  @location(0) world: vec3f,
  @location(1) nrm: vec3f,
  @location(2) uv: vec2f,
  @location(3) @interpolate(flat) mat: vec4f,    // control, material, uv kind, -
  @location(4) ao: f32,
  @location(5) body: vec3f,
};

fn pitPlace(v: VI) -> PO {
  let k = u32(v.pm.x + 0.5);
  let C = ctls[k].m;
  let pb = (C * vec4f(v.pos, 1.0)).xyz;
  let nb = (C * vec4f(v.nrm, 0.0)).xyz;
  let M = parts[0].m;
  var o: PO;
  let w = M * vec4f(pb, 1.0);
  o.world = w.xyz;
  o.nrm = normalize((M * vec4f(nb, 0.0)).xyz);
  o.pos = F.viewProj * vec4f(w.xyz, 1.0);
  o.uv = v.uv;
  o.mat = vec4f(v.pm.x, v.pm.y, v.pm.z, 0.0);
  o.ao = v.pm.w;
  o.body = pb;
  return o;
}

@vertex fn vsPit(v: VI) -> PO { return pitPlace(v); }
@vertex fn vsPitOwn(v: VI) -> @builtin(position) vec4f {
  let o = pitPlace(v);
  return J.lvp * vec4f(o.world, 1.0);
}

struct PMat { albedo: vec3f, rough: f32, f0: f32, emis: vec3f, clear: f32 };

fn lum(c: vec3f) -> f32 { return dot(c, vec3f(0.2126, 0.7152, 0.0722)); }

fn pitMaterial(i: PO) -> PMat {
  let id = u32(i.mat.y + 0.5);
  let uvk = u32(i.mat.z + 0.5);
  let k = u32(i.mat.x + 0.5);
  var m: PMat;
  m.rough = 0.7; m.f0 = 0.04; m.emis = vec3f(0.0); m.clear = 0.0;
  // panel art (sRGB texture -> linear on sampling); legend mask from brightness
  var art = vec3f(0.0);
  var legend = 0.0;
  if (uvk == 1u) {
    art = textureSample(artTex, pitSmp, i.uv).rgb;
    legend = smoothstep(0.30, 0.55, lum(art));
  }
  // micro variation so flat paint is not CG-flat (low amplitude: lusterless paint is uniform)
  let mott = 0.96 + 0.08 * vn3(i.body * 90.0);
  switch id {
    case 20u, 21u, 49u: {   // grey / black / dark grey panel paint with legends
      let base = select(select(srgb(vec3f(114.0, 118.0, 122.0)), srgb(vec3f(84.0, 87.0, 86.0)), id == 49u), srgb(vec3f(30.0, 31.0, 34.0)), id == 21u);
      m.albedo = select(base * mott, art, uvk == 1u);
      m.rough = select(0.62, 0.72, id == 21u) - legend * 0.15;
      // legend backlighting (NVIS green-white), instrument panel vs console channels
      // console panels (|y| > 0.22 m, aft of s 4.56) are on the console channel, the rest on the panel one
      let nl = select(P.disp2.z, P.disp2.w, abs(i.body.y) > 0.22 && i.body.x < 10.13 - 4.56);
      m.emis = legend * vec3f(0.55, 1.0, 0.62) * nl * NIT;
    }
    case 22u, 39u: {   // display glass: black matrix (UFC windows: dark green filter), emissive picture
      m.albedo = select(vec3f(0.012), srgb(vec3f(12.0, 44.0, 32.0)), id == 39u); m.rough = 0.12; m.f0 = 0.012;   // contrast-enhancing filter: anti-reflection coated, so the sun leaves a glint, not a white screen
      let px = textureSample(dispTex, pitSmp, i.uv).rgb;
      // which display: by region in the display atlas
      var nits = P.disp.w;
      if (i.uv.y < 0.5) {
        if (i.uv.x < 0.25) { nits = P.disp.x; } else if (i.uv.x < 0.5) { nits = P.disp.y; } else if (i.uv.x < 0.75) { nits = P.disp.z; }
      } else if (i.uv.x > 0.74 && i.uv.y > 0.54) { nits = P.disp2.x; }
      m.emis = px * nits * NIT;
      m.clear = 0.3;
    }
    case 23u: { m.albedo = srgb(vec3f(30.0, 30.0, 32.0)) * mott; m.rough = 0.55; }   // rubber
    case 24u: {   // seat fabric: olive drab with a fine weave
      let wv = 0.85 + 0.15 * vn3(i.body * vec3f(900.0, 900.0, 300.0));
      m.albedo = srgb(vec3f(92.0, 98.0, 70.0)) * wv * mott; m.rough = 0.92;
    }
    case 25u: { m.albedo = srgb(vec3f(150.0, 152.0, 155.0)); m.f0 = 0.55; m.rough = 0.32; }   // metal
    case 26u: {   // yellow / black diagonal stripes
      let s = fract((i.body.x + i.body.y + i.body.z) * 55.0);
      m.albedo = select(srgb(vec3f(22.0, 22.0, 20.0)), srgb(vec3f(215.0, 170.0, 30.0)), s < 0.5); m.rough = 0.5;
    }
    case 27u: {   // knob: light grey knurled body, dark index bar with a white line on the cap (hd_front_2)
      let flute = 0.78 + 0.22 * smoothstep(-0.3, 0.3, sin(i.uv.x * 6.2832 * 24.0));
      m.albedo = srgb(vec3f(150.0, 153.0, 156.0)) * select(flute, 1.0, uvk == 5u) * mott; m.rough = 0.5;
      let ix = min(i.uv.x, 1.0 - i.uv.x);
      let capBar = uvk == 5u && abs(i.uv.x - 0.5) < 0.09 && i.uv.y < 0.5;
      let capLine = uvk == 5u && abs(i.uv.x - 0.5) < 0.03 && i.uv.y < 0.45;
      if (capBar || (uvk != 5u && ix < 0.03)) { m.albedo = srgb(vec3f(26.0, 26.0, 28.0)); }
      if (capLine) { m.albedo = srgb(vec3f(230.0, 230.0, 225.0)); }
    }
    case 29u: { m.albedo = art; m.rough = 0.5; m.emis = legend * vec3f(0.55, 1.0, 0.62) * P.disp2.z * NIT; }   // key cap
    case 30u: {   // indicator lamp: dim coloured legend, glows when lit
      m.albedo = art * 0.8; m.rough = 0.42; m.f0 = 0.04;
      let lit = ctls[k].e.x;
      if (uvk == 0u) {   // gear handle: translucent red plastic with a lamp inside
        m.albedo = srgb(vec3f(120.0, 30.0, 24.0)); m.rough = 0.25;
        m.emis = vec3f(1.0, 0.12, 0.06) * lit * 500.0 * NIT;
        return m;
      }
      let c = art / max(max(art.r, max(art.g, art.b)), 1e-3);
      let hot = smoothstep(0.02, 0.08, max(art.r, max(art.g, art.b)));
      m.emis = c * hot * lit * 700.0 * NIT;
      m.clear = 0.2;
    }
    case 31u: { m.albedo = srgb(vec3f(84.0, 90.0, 62.0)) * (0.85 + 0.15 * vn3(i.body * 400.0)); m.rough = 0.9; }   // webbing
    case 32u: { m.albedo = select(srgb(vec3f(126.0, 129.0, 130.0)) * mott, art, uvk == 1u); m.rough = 0.55; }   // light grey
    case 33u: { m.albedo = srgb(vec3f(42.0, 43.0, 44.0)) * (0.9 + 0.2 * vn3(i.body * 300.0)); m.rough = 0.92; }   // floor
    case 34u: {   // standby dial face under a glass cover (reflective, not emissive)
      m.albedo = textureSample(dispTex, pitSmp, i.uv).rgb * 0.85; m.rough = 0.6;
      m.emis = m.albedo * P.disp2.z * 0.6 * NIT;   // ring-lit at night: white markings ~ legend luminance
      m.clear = 1.0;
    }
    case 35u: { m.albedo = srgb(vec3f(150.0, 26.0, 22.0)); m.rough = 0.45; }
    case 36u: { m.albedo = srgb(vec3f(26.0, 26.0, 27.0)) * mott; m.rough = 0.6; }
    case 37u: {   // sage-green Nomex flight suit: soft fabric with seams / folds from low-frequency noise
      let fold = 0.8 + 0.2 * vn3(i.body * vec3f(18.0, 40.0, 18.0));
      m.albedo = srgb(vec3f(104.0, 110.0, 86.0)) * fold * (0.92 + 0.08 * vn3(i.body * 700.0)); m.rough = 0.95;
    }
    case 38u: { m.albedo = srgb(vec3f(22.0, 21.0, 20.0)); m.rough = 0.4; m.f0 = 0.05; }
    case 40u: {   // stick grip: satin black paint, fine stipple, brownish-grey polished wear where hands rub
      let st = vn3(i.body * 5200.0);
      let wear = 0.45 * smoothstep(0.62, 0.8, fbm3(i.body * vec3f(160.0, 160.0, 110.0)));
      let scr = smoothstep(0.86, 0.95, vn3(i.body * vec3f(2200.0, 2200.0, 90.0)));
      m.albedo = mix(srgb(vec3f(30.0, 31.0, 33.0)) * (0.95 + 0.1 * st), srgb(vec3f(66.0, 64.0, 60.0)), wear * 0.75 + scr * 0.3);
      m.rough = mix(0.5 + 0.18 * st, 0.28, wear); m.f0 = mix(0.045, 0.07, wear);
    }
    case 41u: {   // ejection loop: twisted yellow / black rope with a braided surface (uv: x round the rope, y along it)
      let br = 0.5 + 0.5 * sin(i.uv.x * 75.4 + i.uv.y * 700.0) * sin(i.uv.x * 75.4 - i.uv.y * 700.0);
      let far = saturate(fwidth(i.uv.y) * 220.0);
      let c = select(srgb(vec3f(214.0, 160.0, 20.0)), srgb(vec3f(24.0, 24.0, 23.0)), fract(i.uv.x - i.uv.y * 4.5) > 0.5);
      m.albedo = c * mix(0.75 + 0.35 * br, 0.92, far); m.rough = 0.75;
    }
    case 42u: { m.albedo = srgb(vec3f(214.0, 160.0, 28.0)) * mott; m.rough = 0.42; }   // solid yellow handles
    case 43u: {   // seat pads: waffle-weave spacer mesh, 6.2 mm cells, dark in the holes; smoothed out where cells go below a pixel
      let kw = 6.2832 / 0.0062;
      let ln = vec2f((i.body.x + i.body.z * 0.95) * kw, i.body.y * kw);
      let far = saturate(max(fwidth(ln.x), fwidth(ln.y)) * 0.45 - 0.3);
      let cell = mix(0.5 + 0.5 * sin(ln.x) * sin(ln.y), 0.5, far);
      m.albedo = srgb(vec3f(74.0, 92.0, 48.0)) * mix(0.55, 1.22, cell) * (0.8 + 0.4 * vn3(i.body * 9.0)); m.rough = 0.95;
    }
    case 44u: { m.albedo = srgb(vec3f(62.0, 60.0, 122.0)) * (0.85 + 0.15 * vn3(i.body * 400.0)); m.rough = 0.9; }   // blue lanyard webbing
    case 45u: { m.albedo = srgb(vec3f(70.0, 190.0, 70.0)); m.rough = 0.4; }   // green safety hook
    case 46u: { m.albedo = srgb(vec3f(58.0, 54.0, 46.0)) * mott; m.rough = 0.95; }   // brush seals
    case 47u: {   // glareshield: black leather-grain cover
      let fine = saturate(1.0 - length(fwidth(i.body)) * 700.0);
      m.albedo = srgb(vec3f(24.0, 24.0, 26.0)) * mix(1.0, 0.8 + 0.4 * vn3(i.body * 900.0), fine) * mott; m.rough = 0.72;
    }
    case 48u: { m.albedo = srgb(vec3f(60.0, 52.0, 14.0)); m.rough = 0.08; m.clear = 1.0; }   // HUD collimator lens
    default: { m.albedo = vec3f(0.1); }
  }
  // hover highlight (picking feedback): faint cool rim
  if (ctls[k].e.y > 0.5 && P.misc.w > 0.5) { m.emis += vec3f(0.3, 0.6, 1.0) * 40.0 * NIT; }
  return m;
}

@fragment fn fsPit(i: PO) -> @location(0) vec4f {
  var n = normalize(i.nrm);
  let v = normalize(-i.world);
  if (dot(n, v) < 0.0) { n = -n; }
  let m = pitMaterial(i);
  if (u32(i.mat.y + 0.5) == 40u) {   // grip stipple: perturb the normal with a fine noise gradient (body frame)
    let q = i.body * 5200.0; let e = 0.35; let n0 = vn3(q);
    let g = vec3f(vn3(q + vec3f(e, 0.0, 0.0)) - n0, vn3(q + vec3f(0.0, e, 0.0)) - n0, vn3(q + vec3f(0.0, 0.0, e)) - n0);
    let gw = (parts[0].m * vec4f(g, 0.0)).xyz;
    n = normalize(n - (gw - n * dot(gw, n)) * 0.22);
  }
  let wz = i.world.z + F.camPos.z;
  let L = F.sunDir;
  // sunlight reaches the pit through the canopy acrylic (~85% at normal-ish incidence)
  let E = jetSun(wz) * 0.85;
  let ndl = max(dot(n, L), 0.0);
  let ndv = max(dot(n, v), 1e-3);
  let sh = ownShadowAt(i.world, n);
  let ao = mix(1.0, i.ao, 0.95);
  let h = normalize(L + v);
  let ndh = max(dot(n, h), 0.0);
  let a = max(m.rough * m.rough, 0.003);
  let a2 = a * a;
  let dd = ndh * ndh * (a2 - 1.0) + 1.0;
  let Dg = a2 / (PI * dd * dd);
  let kk = (m.rough + 1.0) * (m.rough + 1.0) / 8.0;
  let G = ndl / (ndl * (1.0 - kk) + kk) * ndv / (ndv * (1.0 - kk) + kk);
  let Fr = m.f0 + (1.0 - m.f0) * pow(1.0 - max(dot(h, v), 0.0), 5.0);
  let spec = Dg * G * Fr / (4.0 * ndv * max(ndl, 1e-3)) * E * ndl * sh;
  let diffuse = m.albedo / PI * E * ndl * sh;
  // sky through the canopy from above, light bounced off the sunlit pit interior from all around
  let sky = atmo.skyAmbient.rgb * (0.55 + 0.45 * n.z) * 0.85;
  let bounce = jetSun(wz) * max(L.z, 0.0) * 0.045 * 0.85;
  let amb = m.albedo * (sky + bounce) * ao;
  let r = reflect(-v, n);
  let env = envRadiance(r) * envBRDF(vec3f(m.f0), m.rough, ndv) * saturate(ao * 1.3 - 0.15);
  // display / dial cover glass: a second, smooth specular layer
  var glass = vec3f(0.0);
  if (m.clear > 0.0) {
    let Fg = 0.04 + 0.96 * pow(1.0 - ndv, 5.0);
    glass = (envRadiance(r) * saturate(ao * 1.3 - 0.15) * Fg + jetSun(wz) * 0.85 * pow(max(dot(n, h), 0.0), 2000.0) * 40.0 * Fg * sh) * m.clear;
  }
  // flood lights (night): warm-white fill from above the consoles
  let flood = m.albedo * P.misc.y * 3.0 * NIT * ao * ao;   // ~3 nit-equivalent fill on white at full: floods are a dim wash, legends and displays dominate
  return vec4f(diffuse + spec + amb + env + glass + flood + m.emis, 1.0);
}

// HUD combiner: symbology sampled through the eye ray in angular HUD coordinates (collimated), additive,
// plus a faint reflection from the combiner's coated glass.
@fragment fn fsCombiner(i: PO) -> @location(0) vec4f {
  let M = parts[0].m;
  let R0 = mat3x3f(M[0].xyz, M[1].xyz, M[2].xyz);
  let d = normalize(transpose(R0) * normalize(i.world));   // view ray in the body frame (x fwd, y right, z down)
  let az = degrees(atan2(d.y, d.x));
  let el = degrees(atan2(-d.z, length(d.xy)));
  // HUD canvas: 28 deg across, centred at azimuth 0 / elevation -4.5 (keep in step with displays_layout.ts)
  let uv = vec2f(0.5 + az / 28.0, 0.5 - (el + 4.5) / 28.0);
  var sym = vec3f(0.0);
  if (all(uv > vec2f(0.0)) && all(uv < vec2f(1.0))) {
    let s = textureSample(hudTex, pitSmp, uv).rgb;
    sym = vec3f(0.35, 1.0, 0.45) * s.g * P.disp2.y * NIT;
  }
  var n = normalize(i.nrm);
  let v = normalize(-i.world);
  if (dot(n, v) < 0.0) { n = -n; }
  let ndv = max(dot(n, v), 1e-3);
  let Fr = 0.03 + 0.97 * pow(1.0 - ndv, 5.0);
  let refl = envRadiance(reflect(-v, n)) * Fr * vec3f(0.85, 1.0, 0.9) * 0.6;
  return vec4f(sym + refl, 0.0);
}
