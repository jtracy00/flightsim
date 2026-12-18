// Terrain: CDLOD patches displaced by the 3DEP heightmap, shaded with the NAIP drape plus the
// procedural ground detail ported from the UE material (GROUND_HLSL in build_level.py).
// Prepended: frame.wgsl, atmo_common.wgsl, render_common.wgsl.

struct Terrain {
  tile: vec4f,        // width m, height m, metres per sample, samples per side
  dec: vec4f,         // height = offset + (v - 32768) * scale ; x offset, y scale
  grade: vec4f,       // NAIP grade: gamma, saturation, gain
  roadTone: vec4f,
  lotTone: vec4f,
  concTone: vec4f,
  grassTone: vec4f,
  rw: array<vec4f, 8>,   // runways (up to 4): [2k] centre xy, axis xy | [2k+1] half length, half width, number A, number B
  morph: array<vec4f, 12>,   // per LOD level: morph start, morph end (m)
};

@group(1) @binding(0) var<uniform> T: Terrain;
@group(1) @binding(1) var heightTex: texture_2d<u32>;
@group(1) @binding(2) var normalTex: texture_2d<f32>;
@group(1) @binding(3) var orthoTex: texture_2d<f32>;
@group(1) @binding(4) var maskTex: texture_2d<f32>;
@group(1) @binding(5) var aniso: sampler;

fn hLoad(c: vec2i) -> f32 {
  let n = i32(T.tile.w) - 1;
  let v = f32(textureLoad(heightTex, clamp(c, vec2i(0), vec2i(n)), 0).r);
  return T.dec.x + (v - 32768.0) * T.dec.y;
}
fn heightAt(w: vec2f) -> f32 {
  let t = vec2f(w.x, -w.y) / T.tile.z;
  let i = vec2i(floor(t));
  let f = t - floor(t);
  return mix(mix(hLoad(i), hLoad(i + vec2i(1, 0)), f.x), mix(hLoad(i + vec2i(0, 1)), hLoad(i + vec2i(1, 1)), f.x), f.y);
}
fn clampTile(w: vec2f) -> vec2f { return clamp(w, vec2f(0.0, -T.tile.y), vec2f(T.tile.x, 0.0)); }

struct VOut {
  @builtin(position) pos: vec4f,
  @location(0) world: vec3f,
};

@vertex
fn vs(@location(0) grid: vec2f, @location(1) node: vec4f) -> VOut {
  // node: x0, y0 (south-west corner), size, level
  let lvl = u32(node.w);
  var w = clampTile(node.xy + grid / 64.0 * node.z);
  let d0 = length(vec3f(w, heightAt(w)) - F.camPos);
  let m = T.morph[lvl];
  let k = saturate((d0 - m.x) / max(m.y - m.x, 1e-3));
  let fr = fract(grid * 0.5) * 2.0;
  w = clampTile(node.xy + (grid - fr * k) / 64.0 * node.z);
  let world = vec3f(w, heightAt(w));
  var o: VOut;
  o.pos = F.viewProj * vec4f(world - F.camPos, 1.0);
  o.world = world;
  return o;
}

fn tufts(p: vec2f, fw: f32) -> f32 {
  let wp = p + (vec2f(vn(p * 7.0), vn(p * 7.0 + 9.1)) - 0.5) * 0.09;
  let a = smoothstep(0.0, 0.5, crack(wp * 16.0)) * 0.5 + 0.5 * vn(p * 40.0);
  let b = smoothstep(0.0, 0.5, crack(wp * 33.0 + 5.7)) * 0.5 + 0.5 * vn(p * 90.0 + 2.0);
  let t1 = mix(0.6, a, oct(0.25, fw));
  return mix(t1, t1 * (0.55 + 0.45 * b), oct(0.12, fw));
}

fn seg7(dg: i32, q: vec2f) -> f32 {
  const mk = array<i32, 10>(0x3F, 0x06, 0x5B, 0x4F, 0x66, 0x6D, 0x7D, 0x07, 0x7F, 0x6F);
  let b = mk[clamp(dg, 0, 9)];
  let t = 0.2;
  var c = 0.0;
  if (q.x < 0.0 || q.x > 1.0 || q.y < 0.0 || q.y > 1.0) { return 0.0; }
  if ((b & 1) != 0 && q.y > 1.0 - t) { c = 1.0; }
  if ((b & 64) != 0 && abs(q.y - 0.5) < t * 0.5) { c = 1.0; }
  if ((b & 8) != 0 && q.y < t) { c = 1.0; }
  if ((b & 2) != 0 && q.x > 1.0 - t && q.y > 0.5) { c = 1.0; }
  if ((b & 4) != 0 && q.x > 1.0 - t && q.y < 0.5) { c = 1.0; }
  if ((b & 32) != 0 && q.x < t && q.y > 0.5) { c = 1.0; }
  if ((b & 16) != 0 && q.x < t && q.y < 0.5) { c = 1.0; }
  return c;
}
fn rnumber(n: f32, xy: vec2f) -> f32 {
  let v = i32(n + 0.5);
  let W = 5.0; let Hh = 18.3; let gap = 1.5;
  if (v < 10) { return seg7(v, vec2f((xy.x + W * 0.5) / W, xy.y / Hh)); }
  let x0 = -(2.0 * W + gap) * 0.5;
  return max(seg7(v / 10, vec2f((xy.x - x0) / W, xy.y / Hh)), seg7(v % 10, vec2f((xy.x - x0 - W - gap) / W, xy.y / Hh)));
}

fn band(x: f32, c: f32, hw: f32, fw: f32) -> f32 {
  return saturate((min(x + fw * 0.5, c + hw) - max(x - fw * 0.5, c - hw)) / fw);
}

// Runway markings (FAA visual/precision): returns (colour, coverage)
fn runway(col: vec3f, p: vec2f, fw: f32, RA: vec4f, RB: vec4f, u: f32, v: f32, fwU0: f32, fwV0: f32) -> vec3f {
  if (RB.x <= 0.0) { return col; }
  let fwU = max(fwU0, 1e-4);
  let fwV = max(fwV0, 1e-4);
  let av = abs(v);
  let hl = RB.x; let hw = RB.y;
  let inR = saturate((hw - av) / fwV + 0.5) * saturate((hl - abs(u)) / fwU + 0.5);
  if (inR <= 0.0) { return col; }
  let sE = hl - abs(u);
  let atB = u > 0.0;
  let rq = vec2f(u * 0.04, v * 0.6);
  var rwc = asphalt(p, T.roadTone.rgb, fw, 9.0) * 0.92;
  rwc *= 1.0 + (h21(vec2f(floor(v / 3.8), 3.0)) - 0.5) * 0.08 * oct(2.0, fw);
  rwc *= 1.0 + (vn(vec2f(u * 0.05, v * 4.0)) - 0.5) * 0.10 * oct(0.3, fw);
  rwc *= 1.0 + (vn(vec2f(u * 0.02, v * 0.15) + 7.0) - 0.5) * 0.12;
  rwc *= 1.0 - 0.06 * (1.0 - smoothstep(0.0, 0.05 + fwV, abs(fract(v / 3.8) - 0.5) * 3.8 - 1.85)) * 0.6 * saturate((0.1 - fwV) / 0.075);
  let tdz = smoothstep(120.0, 260.0, sE) * (1.0 - smoothstep(650.0, 1000.0, sE));
  rwc *= 1.0 - 0.45 * tdz * exp(-pow(v / 5.5, 2.0)) * (0.55 + 0.45 * fbm(rq + 4.0));
  var paint = band(av, hw - 0.75, 0.45, fwV);                                   // edge stripes
  let ph = fract((u + hl) / 61.0) * 61.0;                                         // 36.6 m dash, 24.4 m gap
  let cl = band(ph, 18.3, 18.3, fwU) * smoothstep(78.0, 82.0, sE);
  paint = max(paint, band(av, 0.0, 0.45, fwV) * cl);
  if (sE > 6.0 && sE < 51.7 && av < hw - 1.8) {                                  // threshold bars
    let tb = fract(av / 3.5) * 3.5;
    paint = max(paint, band(tb, 0.875, 0.875, fwV) * step(1.75, av) * band(sE, 28.85, 22.85, fwU));
  }
  if (sE > 57.0 && sE < 75.3) {                                                   // runway number
    let xy = vec2f(select(v, -v, atB), sE - 57.0);
    paint = max(paint, rnumber(select(RB.z, RB.w, atB), xy));
  }
  let aimW = min(10.5, hw - 2.0);
  paint = max(paint, band(sE, 327.5, 22.5, fwU) * band(av, 0.5 * (4.5 + aimW), 0.5 * (aimW - 4.5), fwV));  // aiming points
  let wearR = (0.75 + 0.25 * fbm(p * 0.5)) * (1.0 - 0.4 * tdz * exp(-pow(v / 5.5, 2.0)));
  rwc = mix(rwc, vec3f(0.52, 0.52, 0.5), paint * wearR);
  return mix(col, rwc, inR);
}

@fragment
fn fs(i: VOut) -> @location(0) vec4f {
  let p = i.world.xy;
  let uv = vec2f(p.x / T.tile.x, -p.y / T.tile.y);
  let fw = footprint(p);
  // --- all derivative-dependent work first (uniform control flow)
  var ortho = textureSample(orthoTex, aniso, uv).rgb;
  let masks = textureSample(maskTex, aniso, uv);
  let nT = textureSample(normalTex, aniso, uv).xyz * 2.0 - 1.0;
  var ru: array<vec4f, 4>;   // per runway: u, v, fwidth(u), fwidth(v)
  for (var k = 0; k < 4; k++) {
    let A = T.rw[2 * k];
    let d = p - A.xy;
    let u = dot(d, A.zw);
    let v = dot(d, vec2f(A.w, -A.z));
    ru[k] = vec4f(u, v, fwidth(u), fwidth(v));
  }

  // NAIP grade: gamma, saturation, gain
  ortho = pow(max(ortho, vec3f(0.0)), vec3f(T.grade.x));
  let lumG = dot(ortho, vec3f(0.3, 0.59, 0.11));
  let o = mix(vec3f(lumG), ortho, T.grade.y) * T.grade.z;

  let m = smoothstep(vec4f(0.25), vec4f(0.75), masks);
  let other = saturate(1.0 - (m.r + m.g + m.b + m.a));
  let tot = max(m.r + m.g + m.b + m.a + other, 1e-3);
  let w = m / tot;
  let wo = other / tot;

  // lots
  var lot = asphalt(p, T.lotTone.rgb, fw, 3.0) * (1.0 + (fbm(p * 0.06) - 0.5) * 0.12);
  lot *= 1.0 + (vn(p * 0.6) - 0.5) * 0.14 * oct(1.5, fw);
  lot *= 1.0 + (vn(p * 37.0) - 0.5) * 0.16 * oct(0.05, fw) + (vn(p * 11.0) - 0.5) * 0.08 * oct(0.15, fw);
  lot *= 1.0 - 0.12 * (1.0 - smoothstep(0.0, 0.02, crack(p * 0.35))) * oct(0.06, fw) * step(0.78, vn(p * 0.12));
  // concrete
  var conc = mix(o, T.concTone.rgb, 0.4) * (1.0 + (fbm(p * 0.4) - 0.5) * 0.12 * oct(1.0, fw));
  let sj = abs(fract(p / 1.5) - 0.5);
  conc *= 1.0 - 0.18 * (1.0 - smoothstep(0.0, 0.02, 0.5 - max(sj.x, sj.y))) * oct(0.04, fw);
  // grass
  let lumO = dot(o, vec3f(0.3, 0.59, 0.11));
  var gr = mix(o, lumO * vec3f(0.74, 1.0, 0.44), 0.6) * 0.72;
  let dry = smoothstep(0.55, 0.8, fbm(p * 0.07 + 3.1));
  gr = mix(gr, lumO * vec3f(1.18, 1.0, 0.55) * 0.95, dry * 0.5 * oct(4.0, fw));
  let lush = smoothstep(0.58, 0.85, fbm(p * 0.16 + 7.7));
  gr = mix(gr, gr * vec3f(0.78, 0.94, 0.72), lush * 0.55 * oct(2.0, fw));
  gr *= 1.0 + (fbm(p * 0.5) - 0.5) * 0.25 * oct(1.5, fw);
  gr *= 1.0 + (vn(p * 6.0) - 0.5) * 0.32 * oct(0.2, fw);
  let pr = vec2f(p.x * 0.8 - p.y * 0.6, p.x * 0.6 + p.y * 0.8);
  let bl = tufts(p, fw);
  gr = mix(gr * 0.8, gr * vec3f(1.1, 1.09, 1.0), bl);
  gr *= 1.0 + (vn(pr * vec2f(14.0, 4.0)) - 0.5) * 0.18 * oct(0.15, fw);
  gr = mix(gr, lumO * vec3f(0.9, 0.75, 0.42) * 0.8, step(0.86, h21(floor(p * 9.0))) * 0.45 * oct(0.08, fw));
  // forest floor: from altitude the gaps between crowns read as lower canopy
  var shadeGr = T.grassTone.rgb * vec3f(0.62, 0.70, 0.55);
  shadeGr *= 0.85 + 0.3 * fbm(p * 0.6 + 11.0);
  shadeGr = mix(shadeGr * 0.8, shadeGr * vec3f(1.08, 1.1, 0.95), tufts(p, fw));
  var litter = mix(vec3f(0.10, 0.085, 0.06), vec3f(0.19, 0.16, 0.11), fbm(p * 1.5));
  litter *= 1.0 + (vn(p * 12.0) - 0.5) * 0.4 * oct(0.15, fw);
  let lit = smoothstep(0.5, 0.75, fbm(p * 0.22 + 3.3));
  let floorC = mix(shadeGr, litter, lit * 0.65);
  let lower = o * 0.6 * (1.0 + (fbm(p * 0.45) - 0.5) * 0.45);
  let ff = mix(floorC, lower, smoothstep(0.12, 0.45, fw));
  // other
  let ot = o * (1.0 + (fbm(p * 1.2) - 0.5) * 0.2 * oct(0.5, fw)) * (1.0 + (vn(p * 30.0) - 0.5) * 0.25 * oct(0.04, fw));

  var col = lot * w.r + conc * w.g + gr * w.b + ff * w.a + ot * wo;
  for (var k = 0; k < 4; k++) {
    let r = ru[k];
    col = runway(col, p, fw, T.rw[2 * k], T.rw[2 * k + 1], r.x, r.y, r.z, r.w);
  }

  // surface: roughness / specular
  let rough = dot(w, vec4f(0.85, 0.8, 0.95, 0.97)) + wo * 0.9;
  // detail normal: gentle relief on grass and forest floor
  let e = max(fw, 0.01);
  let gw = w.b;
  let gf = w.b + w.a;
  let h0 = vn(p * 6.0) * oct(0.15, fw) * gf + bl * oct(0.25, fw) * gw * 0.25;
  let hx = vn((p + vec2f(e, 0.0)) * 6.0) * oct(0.15, fw) * gf + tufts(p + vec2f(e, 0.0), fw) * oct(0.25, fw) * gw * 0.25;
  let hy = vn((p + vec2f(0.0, e)) * 6.0) * oct(0.15, fw) * gf + tufts(p + vec2f(0.0, e), fw) * oct(0.25, fw) * gw * 0.25;
  let n = normalize(normalize(nT) + vec3f(-(hx - h0) / e * 0.03, -(hy - h0) / e * 0.03, 0.0));

  let V = normalize(F.camPos - i.world);
  let sh = shadowAt(i.world, n);
  return vec4f(shade(col, n, V, i.world, rough, 0.04 * 0.7, sh), 1.0);
}

// @@COMPUTE@@
@group(0) @binding(0) var<uniform> TC: Terrain;
@group(0) @binding(1) var hIn: texture_2d<u32>;
@group(0) @binding(2) var nOut: texture_storage_2d<rgba8unorm, write>;
fn hC(c: vec2i) -> f32 {
  let n = i32(TC.tile.w) - 1;
  return TC.dec.x + (f32(textureLoad(hIn, clamp(c, vec2i(0), vec2i(n)), 0).r) - 32768.0) * TC.dec.y;
}
@compute @workgroup_size(8, 8)
fn normals(@builtin(global_invocation_id) id: vec3u) {
  let size = textureDimensions(nOut);
  if (any(id.xy >= size)) { return; }
  // output texel -> heightmap sample position (output may be smaller than the heightmap)
  let s = f32(TC.tile.w - 1.0) / f32(size.x - 1u);
  let c = vec2i(round(vec2f(id.xy) * s));
  let st = max(i32(round(s)), 1);
  let dx = (hC(c + vec2i(st, 0)) - hC(c - vec2i(st, 0))) / (2.0 * f32(st) * TC.tile.z);
  let dyS = (hC(c + vec2i(0, st)) - hC(c - vec2i(0, st))) / (2.0 * f32(st) * TC.tile.z);  // rows run south
  let n = normalize(vec3f(-dx, dyS, 1.0));
  textureStore(nOut, id.xy, vec4f(n * 0.5 + 0.5, 1.0));
}
