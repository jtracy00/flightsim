// Buildings (FACADE_HLSL port) and fitted road ribbons (ROAD_HLSL port) from terrapipe.
// Prepended: frame, atmo_common, render_common.

struct MeshP { tone: vec4f, lift: vec4f };
@group(1) @binding(0) var<uniform> MP: MeshP;

// roof drapes (buildings only, WORKPLAN 5B.5): per slot (draw's first instance) tile west, north, size, layer
@group(1) @binding(1) var<storage, read> TI: array<vec4f>;
@group(1) @binding(2) var drapeTex: texture_2d_array<f32>;
@group(1) @binding(3) var drapeSmp: sampler;
// surface materials (WORKPLAN 5B.4, tools/building_materials.py): per layer [tile u, tile v, mode, 0], [mean rgb, 0]
@group(1) @binding(4) var matC: texture_2d_array<f32>;
@group(1) @binding(5) var matN: texture_2d_array<f32>;
@group(1) @binding(6) var matSmp: sampler;
@group(1) @binding(7) var<storage, read> MT: array<vec4f>;

struct VI { @location(0) pos: vec3f, @location(1) nrm: vec3f, @location(2) uv: vec2f, @location(3) col: vec4f };
struct VO {
  @builtin(position) pos: vec4f,
  @location(0) world: vec3f,
  @location(1) nrm: vec3f,
  @location(2) uv: vec2f,
  @location(3) col: vec4f,
  @location(4) @interpolate(flat) slot: u32,
  // street canyon (buildings_worker Canyon): street width and the opposite eave above this wall's base, m;
  // x = 0: open
  @location(5) @interpolate(flat) cyn: vec2f,
  @location(6) @interpolate(flat) city: u32,      // floors | kind << 6 | seed << 9 (buildings_worker City), 0: not a city wall
};

@vertex fn vs(v: VI, @builtin(instance_index) inst: u32) -> VO {
  var o: VO;
  o.slot = inst; o.city = 0u;
  let world = v.pos + vec3f(0.0, 0.0, MP.lift.x);
  o.pos = F.viewProj * vec4f(world - F.camPos, 1.0);
  o.world = world;
  let nl = length(v.nrm);
  o.nrm = v.nrm / max(nl, 1e-6);
  o.cyn = vec2f(0.0);
  if (nl > 1.5) {
    let c = u32(round(nl - 1.0)) - 1u;
    o.cyn = vec2f(f32(c % 32u) * 2.0, f32(c / 32u) * 4.0);
  }
  o.uv = v.uv;
  o.col = v.col;
  return o;
}

// building tiles: 32-byte vertices (buildings_worker.ts Builder.vert)
@vertex fn vsTile(@location(0) pos: vec3f, @location(1) nrm: vec2f, @location(2) uv: vec2f, @location(3) col: vec4f, @location(4) code: u32,
  @builtin(instance_index) inst: u32) -> VO {
  var o: VO;
  o.slot = inst;
  o.pos = F.viewProj * vec4f(pos - F.camPos, 1.0);
  o.world = pos;
  var n = vec3f(nrm, 1.0 - abs(nrm.x) - abs(nrm.y));
  if (n.z < 0.0) { n = vec3f((1.0 - abs(n.yx)) * select(vec2f(-1.0), vec2f(1.0), n.xy >= vec2f(0.0)), n.z); }
  o.nrm = normalize(n);
  let c = code & 4095u;
  let ta = col.a * 255.0 / 64.0 + 0.002;
  if (floor(ta) > 2.5 && fract(ta) * 4.0 > 1.99) {
    // a draped roof: where the photo shows it, off its footprint (buildings_worker.ts leanCode), m
    o.cyn = (vec2f(f32(c & 63u), f32(c >> 6u)) - 32.0) * 1.25;
  } else {
    o.cyn = select(vec2f(0.0), vec2f(f32((c - 1u) % 32u) * 2.0, f32((c - 1u) / 32u) * 4.0), c > 0u);
  }
  o.uv = uv;
  o.col = vec4f(col.r + 2.0 * f32((code >> 12u) & 31u), col.gba);
  o.city = code >> 17u;
  return o;
}

// true in the pipeline for tiles past FAR_WALL_M (buildings.ts), where every close-up term has faded out: without their code the
// rest runs faster
const FAR = false;
// ---- city walls (Phase 20). A block of rows is lots 6.4 m wide, each its own house: its brick or paint, its windows, a shop or
// a front door below. Lofts have piers, wide windows and a band at each floor; stone towers rise in piers; glass towers are
// glass from pier to pier over an open lobby. lotCode: the same sum in buildings_worker.ts, whose stoops and awnings stand here.
fn lotCode(lot: i32, seed: i32) -> i32 { return (lot * 73 + seed * 151 + lot * lot * 31 + 17) % 251; }
struct Pane { col: vec3f, f: vec2f, w: vec2f, cell: vec2f, mpu: vec2f, box: vec4f, nm: f32, frame: vec3f, spand: f32, arch: f32, shop: bool, recess: f32 };
fn bar(x: f32, a: f32, b: f32, w: f32) -> f32 { return smoothstep(a - w, a + w, x) * (1.0 - smoothstep(b - w, b + w, x)); }
const SHOPC = array<vec3f, 8>(vec3f(0.018, 0.018, 0.02), vec3f(0.16, 0.022, 0.018), vec3f(0.018, 0.055, 0.032), vec3f(0.30, 0.28, 0.24), vec3f(0.022, 0.035, 0.10), vec3f(0.34, 0.20, 0.03), vec3f(0.06, 0.035, 0.02), vec3f(0.09, 0.09, 0.095));
// a shop front m metres up a storey H tall, x metres along a front W wide; k its number 0-250
fn shopFront(p: ptr<function, Pane>, x: f32, m: f32, W: f32, H: f32, k: i32, px: vec2f, fade: f32) {
  let c = SHOPC[k % 8]; let r = f32(k) / 251.0;
  let y0 = 0.55 / H; let y1 = 2.75 / H; let sg0 = 2.95; let sg1 = min(H - 0.12, 3.75);
  var col = (*p).col;
  col = mix(col, c * 0.8 + 0.01, bar(m, 0.0, sg1 + 0.05, px.y) * bar(x, 0.12, W - 0.12, px.x));      // the front's own woodwork
  let sign = bar(m, sg0, sg1, px.y) * bar(x, 0.2, W - 0.2, px.x);
  let sc = SHOPC[(k * 3 + 1) % 8] * 1.25;
  var s = sc;
  if (!FAR && fade > 0.35) {      // lettering: too small to read, not too small to miss
    let L = 2.0 + 2.6 * fract(r * 13.7); let u = x - 0.5 * W; let q = u / 0.24; let h = hs(vec2f(floor(q), f32(k)), vec2f(12.99, 78.2));
    let ink = step(abs(u), 0.5 * L) * step(0.10, h) * bar(fract(q), 0.10 + 0.12 * h, 0.74, px.x * 4.0) * bar(m, sg0 + 0.20, sg1 - 0.18 - 0.08 * step(0.6, h), px.y) * (1.0 - 0.75 * step(0.55, fract(h * 7.3)) * bar(fract(q), 0.34, 0.56, px.x * 4.0));
    s = mix(sc, select(vec3f(0.62, 0.60, 0.54), vec3f(0.03), dot(sc, vec3f(0.33)) > 0.2), ink * fade);
  }
  col = mix(col, s, sign);
  // three lights and the door, set back; one front in eight shut behind its shutter
  let door = bar(x, W * 0.5 - 0.55, W * 0.5 + 0.55, px.x);
  if (k % 8 == 5) {
    col = mix(col, vec3f(0.27, 0.27, 0.265) * (0.72 + 0.28 * abs(fract(m * 9.0) * 2.0 - 1.0) * fade) * (0.8 + 0.3 * vn(vec2f(x, m) * 1.7 + f32(k))), bar(m, 0.0, 2.8, px.y) * bar(x, 0.3, W - 0.3, px.x));
    (*p).box = vec4f(1.0, 1.0, 0.0, 0.0);
  } else {
    let lo = select(y0, 0.04, abs(x - W * 0.5) < 0.55);
    (*p).box = vec4f(0.35 / W, 1.0 - 0.35 / W, lo, y1); (*p).nm = 5.0;
  }
  (*p).col = col; (*p).frame = c * 1.4 + 0.012; (*p).shop = true; (*p).recess = 0.14 + 0.5 * door;
}
// brick as it stands after a century of weather: browner and duller than the scan
fn brickTone(c: vec3f) -> vec3f { return mix(vec3f(dot(c, vec3f(0.35, 0.45, 0.20))), c, 0.70) * vec3f(0.92, 0.90, 0.86); }
fn cityWall(UV: vec2f, col0: vec3f, base: vec3f, f0: vec2f, w0: vec2f, mpu0: vec2f, city: u32, street: f32, rnd: f32, fade: f32) -> Pane {
  var p: Pane;
  let kind = (city >> 6u) & 7u; let seed = i32((city >> 9u) & 63u); let floors = f32(city & 63u); let r = fract(f32(seed) * 0.6180);
  p.col = col0; p.f = f0; p.w = w0; p.cell = floor(UV); p.mpu = mpu0; p.nm = 1.0; p.frame = select(vec3f(0.34, 0.33, 0.31), vec3f(0.045, 0.042, 0.04), r < 0.55); p.box = vec4f(1.0, 1.0, 0.0, 0.0); p.recess = 0.2;
  let H = clamp(mpu0.y, 2.5, 6.0); let ground = UV.y < 1.0; let m = UV.y * H;
  if (kind < 3u && street > 0.0 && street < 5.0) { p.col = brickTone(col0); return p; }                // against the neighbour: a blank wall
  if (kind == 1u) {
    let lot = floor(UV.x * 0.5); let k = lotCode(i32(lot), seed); let k2 = lotCode(i32(lot) + 40, seed); let lx = fract(UV.x * 0.5); let W = 2.0 * mpu0.x;
    let px = vec2f(w0.x * mpu0.x, w0.y * H);
    // each house its own front: most as built, some darker or paler brick, a quarter painted over
    let q = f32(k) / 251.0;
    var c = brickTone(col0) * mix(vec3f(0.62, 0.60, 0.60), vec3f(1.22, 1.16, 1.08), fract(q * 7.7)) ;
    if (k2 % 100 < 30) {
      let PT = array<vec3f, 6>(vec3f(0.42, 0.39, 0.32), vec3f(0.30, 0.31, 0.32), vec3f(0.46, 0.45, 0.42), vec3f(0.17, 0.075, 0.055), vec3f(0.20, 0.135, 0.10), vec3f(0.24, 0.26, 0.27));
      c = PT[k % 6] * mix(1.0, dot(col0, vec3f(0.333)) / max(dot(base, vec3f(0.333)), 0.02), 0.8);
    }
    c *= 1.0 - 0.45 * (1.0 - smoothstep(0.03, 0.05 + px.x, min(lx, 1.0 - lx) * W));                 // the joint between houses
    p.col = c;
    let shopS = select(select(32, 78, street >= 24.0), 45, street <= 0.0);
    if (ground && k % 100 < shopS) {
      p.f = vec2f(lx, f0.y); p.w = vec2f(w0.x * 0.5, w0.y); p.cell = vec2f(lot, 0.0); p.mpu = vec2f(W, H);
      shopFront(&p, lx * W, m, W, H, k, px, fade);
      return p;
    }
    // three windows a floor
    let u = lx * 3.0; p.f = vec2f(fract(u), f0.y); p.w = vec2f(w0.x * 1.5, w0.y); p.cell = vec2f(lot * 3.0 + floor(u), floor(UV.y)); p.mpu = vec2f(W / 3.0, H);
    let x = select(0.25, 0.22, k2 % 2 == 0); p.box = vec4f(x, 1.0 - x, 0.24, 0.80);
    let trim = select(vec3f(0.33, 0.30, 0.25), vec3f(0.19, 0.125, 0.095), k2 % 3 == 0) * (0.85 + 0.3 * fract(q * 3.1));
    p.frame = select(vec3f(0.50, 0.49, 0.46), vec3f(0.05, 0.045, 0.04), k % 5 < 2);
    if (ground) {
      p.col = mix(p.col, trim * (0.9 + 0.1 * step(0.06, fract(m / 0.45))), 0.75 * (1.0 - smoothstep(0.95 - px.y, 0.95 + px.y, m)));      // the basement storey in stone
      p.col = mix(p.col, trim, bar(m, 0.93, 1.06, px.y));
      if (p.cell.x - lot * 3.0 > 1.5) {      // the front door, up the stoop
        let dc = array<vec3f, 5>(vec3f(0.035, 0.03, 0.028), vec3f(0.13, 0.02, 0.018), vec3f(0.02, 0.05, 0.035), vec3f(0.09, 0.045, 0.02), vec3f(0.02, 0.03, 0.06))[k2 % 5];
        let fx = p.f.x; let px3 = w0.x * 1.5; let y = m - 0.9;
        p.col = mix(p.col, trim * 1.15, bar(fx, 0.12, 0.88, px3) * bar(y, 0.0, 2.55, px.y));
        let inD = bar(fx, 0.22, 0.78, px3) * bar(y, 0.0, 2.25, px.y);
        p.col = mix(p.col, dc * (1.0 - 0.35 * bar(abs(fx - 0.5), 0.05, 0.20, px3) * step(0.45, fract(y * 0.95)) * fade), inD);
        p.col = mix(p.col, vec3f(0.05, 0.055, 0.06), inD * step(1.85, y));
        p.box = vec4f(1.0, 1.0, 0.0, 0.0);
        return p;
      }
      p.box = vec4f(x, 1.0 - x, 0.38, 0.86);
    }
    // heads: flat stone, a brick arch, a hood on brackets
    let hd = k2 % 4; let sx = bar(p.f.x, p.box.x - 0.07, p.box.y + 0.07, p.w.x);
    if (hd == 1) { p.arch = 0.055; p.col = mix(p.col, c * 0.72, sx * bar(f0.y, p.box.w - 0.05, p.box.w + 0.07, w0.y) * fade); }
    else {
      let up = select(0.075, 0.12, hd == 2);
      p.col = mix(p.col, trim, sx * bar(f0.y, p.box.w + 0.012, p.box.w + up, w0.y));
      if (hd == 2) { p.col *= 1.0 - 0.4 * sx * bar(f0.y, p.box.w - 0.01, p.box.w + 0.02, w0.y); }
    }
    p.col = mix(p.col, trim, sx * bar(f0.y, p.box.z - 0.055, p.box.z - 0.012, w0.y));
    return p;
  }
  if (kind == 2u) {
    // lofts and apartment blocks
    p.col = brickTone(col0);
    let v = seed % 4; let trim = mix(base * 1.25, vec3f(0.36, 0.33, 0.28), 0.5);
    if (ground) {
      let lot = floor(UV.x * 0.5); let k = lotCode(i32(lot), seed); let W = 2.0 * mpu0.x; let px = vec2f(w0.x * mpu0.x, w0.y * H); let lx = fract(UV.x * 0.5);
      p.col = trim * (0.85 + 0.15 * step(0.05, fract(m / 0.6)));
      if (street > 0.0 && street < 9.0) { return p; }
      p.f = vec2f(lx, f0.y); p.w = vec2f(w0.x * 0.5, w0.y); p.cell = vec2f(lot, 0.0); p.mpu = vec2f(W, H);
      if (k % 100 < 72) { shopFront(&p, lx * W, m, W, H, k, px, fade); return p; }
      p.box = vec4f(0.12, 0.88, 0.05, 0.80); p.nm = 4.0; p.frame = vec3f(0.03, 0.03, 0.03); return p;
    }
    if (v == 0) {      // cast iron and lofts: a window from pier to pier
      p.box = vec4f(0.13, 0.87, 0.17, 0.84); p.nm = 3.0; p.recess = 0.32; p.arch = select(0.0, 0.07, seed % 3 == 0);
      p.col = mix(p.col, trim, 1.0 - bar(f0.x, 0.09, 0.91, w0.x));
      p.col = mix(p.col, trim * 1.05, bar(f0.y, 0.90, 0.985, w0.y)); p.col *= 1.0 - 0.45 * max(bar(f0.y, 0.872, 0.90, w0.y), bar(f0.y, 0.0, 0.03, w0.y));
    } else if (v == 1) {      // pairs of sashes
      let u = UV.x * 2.0; p.f.x = fract(u); p.w.x = w0.x * 2.0; p.cell.x = floor(u); p.mpu.x = mpu0.x * 0.5;
      p.box = vec4f(0.17, 0.83, 0.26, 0.80);
      p.col = mix(p.col, trim, bar(p.f.x, 0.10, 0.90, p.w.x) * max(bar(f0.y, 0.205, 0.245, w0.y), bar(f0.y, 0.81, 0.86, w0.y)));
    } else if (v == 2) {      // three-part windows, plain brick between
      p.box = vec4f(0.16, 0.84, 0.30, 0.79); p.nm = 3.0;
      p.col = mix(p.col, trim, bar(f0.x, 0.12, 0.88, w0.x) * bar(f0.y, 0.25, 0.285, w0.y));
    } else {
      p.box = vec4f(0.30, 0.70, 0.26, 0.80);
      p.col = mix(p.col, trim, bar(f0.x, 0.25, 0.75, w0.x) * max(bar(f0.y, 0.205, 0.245, w0.y), bar(f0.y, 0.815, 0.88, w0.y)));
    }
    let lv = floor(UV.y);
    if (lv < 1.5 || (floors > 7.0 && lv > floors - 2.5 && lv < floors - 1.5)) { let b = bar(f0.y, 0.93, 1.0, w0.y); p.col = mix(p.col, trim * 1.05, b); p.col *= 1.0 - 0.4 * bar(f0.y, 0.90, 0.93, w0.y); }
    return p;
  }
  if (kind == 3u) {
    // stone towers: piers unbroken from base to top, windows and dark spandrels between them
    let u = UV.x * 2.0; p.f.x = fract(u); p.w.x = w0.x * 2.0; p.cell.x = floor(u); p.mpu.x = mpu0.x * 0.5; p.recess = 0.28;
    if (UV.y < 2.0) {
      let g = UV.y * 0.5; p.f = vec2f(f0.x, g); p.w = vec2f(w0.x, w0.y * 0.5); p.cell = vec2f(floor(UV.x), 0.0); p.mpu = vec2f(mpu0.x, 2.0 * H);
      p.col = col0 * (0.86 + 0.14 * step(0.04, fract(m / 0.7))); p.box = vec4f(0.16, 0.84, 0.03, 0.80); p.nm = 3.0; p.arch = select(0.0, 0.10, seed % 2 == 0); p.frame = vec3f(0.05, 0.043, 0.03);
      return p;
    }
    let strip = bar(p.f.x, 0.22, 0.78, p.w.x);
    let spC = select(col0 * 0.62, vec3f(0.10, 0.095, 0.085), seed % 3 == 0);
    p.col = mix(col0 * 1.04, spC, strip * select(1.0, 0.35, seed % 5 == 1)); p.box = vec4f(0.22, 0.78, 0.27, 0.86);
    p.col *= 1.0 - 0.14 * step(0.5, fract(floor(UV.x) * 0.25)) ;
    return p;
  }
  if (kind == 4u) {
    // glass towers: panels 1.6 m wide, floor bands only a shade off the glass, a tall clear lobby
    if (UV.y < 1.5) { p.f = vec2f(f0.x, UV.y / 1.5); p.w = vec2f(w0.x, w0.y / 1.5); p.cell = vec2f(floor(UV.x), 0.0); p.mpu = vec2f(mpu0.x, 1.5 * H); p.box = vec4f(0.03, 0.97, 0.01, 0.94); p.nm = 2.0; p.frame = vec3f(0.12); p.shop = true; return p; }
    let metal = select(vec3f(0.05, 0.052, 0.056), vec3f(0.17, 0.18, 0.19), r > 0.5);
    p.box = vec4f(0.018, 0.982, 0.02, 0.985); p.nm = 2.0; p.frame = metal; p.recess = 0.04; p.spand = bar(f0.y, 0.72, 0.97, w0.y); p.col = metal;
    return p;
  }
  if (kind == 5u) {
    if (ground) { p.box = vec4f(0.03, 0.97, 0.04, 0.80); p.nm = 2.0; p.frame = vec3f(0.05); p.shop = true; return p; }
    p.box = vec4f(0.0, 1.0, 0.36, 0.80); p.nm = 2.0;
    if (seed % 2 == 0) { p.box = vec4f(0.10, 0.90, 0.30, 0.82); p.recess = 0.35; }
    return p;
  }
  return p;
}

fn hs(q: vec2f, a: vec2f) -> f32 { return fract(sin(dot(q, a)) * 43758.5453); }

// brightest a city wall gets: the aerial photos' pale stone stands well under white, soot in it (0.5 before Phase 20)
const WALL_MAX: f32 = 0.36;
struct Surf { col: vec3f, rough: f32, spec: f32, gl: f32, em: vec3f };

// What a lit window gives after dark, by the kind of building: homes warm and scattered, offices by the floor and cooler,
// shop fronts bright. Bays too small to tell apart take the wall's mean. Later in the night more of them are dark.
fn litWindow(cell: vec2f, w: vec2f, VC: vec4f, rnd: f32, isHouse: bool, style: f32) -> vec3f {
  if (F.wx[4].w <= 0.0) { return vec3f(0.0); }
  let q = floor(VC.rgb * 255.0 + 0.5);
  let b = fract(dot(q, vec3f(0.1371, 0.2713, 0.4187)) + rnd * 3.7);         // the building's own number
  let late = smoothstep(-0.25, -0.75, F.wx[7].z);
  // (reference/night: few windows lit and scattered, most of them faint, a few very bright; the mean past where they can be told apart)
  let far = smoothstep(0.45, 1.3, max(w.x, w.y)); let near = far < 1.0;
  var share = 0.0; var on = 0.0; var c = vec3f(0.0); var mean = vec3f(0.0); var r = 0.0; var r2 = 0.0; var r3 = 0.0;
  if (near) { r = hs(cell + b * 91.7, vec2f(127.1, 311.7)); r2 = fract(r * 57.31); r3 = fract(r * 191.7); }
  let k = 0.035 + 0.17 * r3 * r3 + 0.42 * pow(r3, 9.0);             // (mean 0.134)
  if (isHouse) {
    share = mix(0.36, 0.12, late) * step(b, 0.80); mean = vec3f(1.0, 0.68, 0.36) * 0.134;
    on = step(r, share); c = mix(vec3f(1.0, 0.56, 0.22), vec3f(1.0, 0.78, 0.48), r2) * k;
  } else if ((style < 1.5 && style > 0.5 && cell.y < 0.5 && rnd > 0.25) || style > 2.5) {      // shop fronts
    share = mix(0.72, 0.38, late); mean = vec3f(0.96, 0.88, 0.70) * 0.42;
    if (near) {
      let g = floor(cell.x / 3.0); let q1 = hs(vec2f(g, b * 77.0), vec2f(12.99, 78.2));
      on = step(q1, share); c = mix(vec3f(1.0, 0.76, 0.46), vec3f(0.92, 1.0, 0.95), fract(b * 7.3 + g * 0.37)) * (0.15 + 0.54 * fract(q1 * 37.7));
    }
  } else if (style > 0.5 && style < 1.5) {                                                      // flats, hotels, lofts
    share = mix(0.32, 0.12, late) * (0.5 + 1.0 * b); mean = vec3f(1.0, 0.70, 0.42) * 0.134;
    on = step(r, share); c = mix(vec3f(1.0, 0.58, 0.25), vec3f(1.0, 0.92, 0.76), r2 * r2) * k;
  } else {                                                                                      // offices: single rooms, runs of bays, now and then a floor
    share = mix(0.32, 0.12, late) * (0.3 + 1.4 * b * b); mean = vec3f(1.0, 0.88, 0.66) * 0.17;
    if (near) {
      let fl = hs(vec2f(cell.y, b * 53.0), vec2f(39.3, 11.1)); let len = 2.0 + floor(fl * 5.0);
      let run = hs(vec2f(floor(cell.x / len + fl * 7.0), cell.y + b * 31.0), vec2f(41.3, 289.1));
      on = step(run * 0.62 + r * 0.26 + fl * 0.12, share * 0.62 + 0.10); 
      c = mix(vec3f(1.0, 0.74, 0.42), vec3f(0.92, 1.0, 0.94), smoothstep(0.35, 0.9, fract(b * 5.3 + run * 0.5))) * (0.07 + 0.20 * fract(run * 23.1) + 0.05 * r3);
    }
  }
  return mix(c * on, mean * share * 2.0, far) * 1.25 * F.wx[4].w;      // (far ones still read as points: a touch over their mean)
}

// md: the material texture's linear colour (a = 1 when the surface has a material), mm: its mean colour and mode
// vt: view direction in the wall's frame (along, up, out); mpu: metres per UV unit (bay width, floor height)
fn facade(UV: vec2f, VC: vec4f, depthCm: f32, Fres: f32, Nz: f32, wUV: vec2f, md: vec4f, mm: vec4f, vt: vec3f, mpu0: vec2f, mdet: f32, city: u32, street: f32) -> Surf {
  let t4 = VC.a * 255.0 / 64.0 + 0.002;
  let typ = floor(t4);
  let vr = fract(t4) * 4.0;
  let style = floor(vr + 0.002);
  let rnd = fract(vr);
  var base = pow(saturate(VC.rgb), vec3f(2.2));
  // weathered paint/masonry rarely exceeds ~0.5 albedo; palette whites (0.67) read as blown-out slabs
  let bl = dot(base, vec3f(0.2126, 0.7152, 0.0722));
  if (floor(VC.a * 255.0 / 64.0 + 0.002) < 2.5 && bl > WALL_MAX) { base *= WALL_MAX / bl; }
  var f = fract(UV);
  var cell = floor(UV);
  var w = max(wUV, vec2f(1e-4)) * 0.75; var mpu = mpu0;
  let fade = select(saturate(1.0 - (depthCm - 6000.0) / 25000.0), 0.0, FAR);
  var rw = hs(cell + rnd * 31.7, vec2f(127.1, 311.7));
  let np = UV * 0.7 + rnd * 13.0;
  let ni = floor(np);
  var nf = fract(np);
  nf = nf * nf * (3.0 - 2.0 * nf);
  let k = vec2f(12.9898, 78.233);
  let vnoise = mix(mix(hs(ni, k), hs(ni + vec2f(1.0, 0.0), k), nf.x), mix(hs(ni + vec2f(0.0, 1.0), k), hs(ni + vec2f(1.0, 1.0), k), nf.x), nf.y);

  var s: Surf;
  s.rough = 0.85; s.spec = 0.35; s.gl = 0.0;
  var col = base;
  // material colour: tint layers keep the texture's detail around the building's own colour; albedo layers
  // (brick, slate, clay) keep the texture's colour, leaning a little toward the building's
  let hasM = md.a > 0.5;
  var mcol = base;
  if (hasM) {
    let ratio = mix(vec3f(1.0), clamp(md.rgb / max(mm.rgb, vec3f(1e-3)), vec3f(0.0), vec3f(3.0)), mdet);
    mcol = select(base * ratio, md.rgb * clamp(mix(vec3f(1.0), base / max(mm.rgb, vec3f(1e-3)), 0.75), vec3f(0.35), vec3f(1.6)), mm.a > 0.5 && typ < 2.5);   // roofs: always the measured colour
  }
  let isRoof = typ > 2.5;
  let isPlain = typ > 1.5 && !isRoof;
  let isHouse = typ < 0.5 || (isPlain && style < 0.5);
  // warm brownish walls are brick: real Mid-Atlantic face brick is a fairly saturated red-brown
  // (sRGB ~150,75,60, Parkland MS reference), not the dull palette browns
  let brick = (VC.r > VC.g * 1.08 && VC.g > VC.b * 1.05 && typ < 2.5) || (VC.r > VC.g * 1.22 && VC.r > VC.b * 1.3);

  if (isRoof && hasM) {
    s.col = mcol; s.rough = 0.8; s.spec = 0.3;
    return s;
  }
  if (isRoof) {
    let rs = style - 2.0 * floor(style / 2.0);
    if (style > 1.5) {
      // draped: the photo already carries the roof's texture; only a whisper of courses up close on slopes
      let course = fract(UV.y * 16.0);
      let shl = (1.0 - smoothstep(0.0, 0.12 + w.y * 16.0, course)) * 0.12 * select(0.0, 1.0, Nz < 0.97);
      col *= mix(1.0, 1.0 - shl, fade * saturate(1.0 - (depthCm - 2000.0) / 6000.0));
    } else if (rs < 0.5 && Nz < 0.97) {
      let course = fract(UV.y * 16.0);
      let tab = fract(UV.x * 3.0 + floor(UV.y * 16.0) * 0.5);
      let shl = (1.0 - smoothstep(0.0, 0.12 + w.y * 16.0, course)) * 0.35
              + (1.0 - smoothstep(0.0, 0.04 + w.x * 3.0, tab)) * 0.15 * (1.0 - smoothstep(0.0, 0.5, course));
      col *= mix(1.0, (1.0 - shl) * (0.9 + 0.2 * vnoise), fade);
    } else {
      let seam = 1.0 - smoothstep(0.0, 0.03 + w.x * 1.3, fract(UV.x * 1.3));
      col *= mix(1.0, 1.0 - 0.12 * seam, fade) * (0.84 + 0.16 * vnoise);
    }
    s.col = col; s.rough = 0.8; s.spec = 0.3;
    return s;
  }
  var wallc = base;
  let textured = !(isPlain && style > 2.5);
  if (textured) {
    if (hasM) {
      wallc = mcol;
    } else if (brick) {
      let by = UV.y * 40.0;
      let row = floor(by);
      let bx = UV.x * 16.0 + 0.5 * (row - 2.0 * floor(row / 2.0));
      let hb = hs(vec2f(floor(bx), row), vec2f(41.3, 289.1));
      let mortar = max(1.0 - smoothstep(0.0, 0.14 + w.y * 40.0, fract(by)), 1.0 - smoothstep(0.0, 0.06 + w.x * 16.0, fract(bx)));
      let redBrick = vec3f(0.29, 0.075, 0.05) * (0.8 + 0.4 * fract(rnd * 5.3));
      let b = mix(base, redBrick, 0.75) * (0.86 + 0.28 * hb);
      let bc = mix(b, vec3f(0.3, 0.28, 0.26), mortar * 0.75);
      wallc = mix(mix(base, redBrick, 0.75) * 0.97, bc, fade);
    } else if (isHouse) {
      let sd = fract(UV.y * 18.0);
      let lap = 0.82 + 0.18 * smoothstep(0.0, 0.25 + w.y * 18.0, sd);
      wallc = base * mix(0.95, lap, fade);
    } else {
      // Commercial / industrial walls: concrete masonry (0.4 x 0.2 m block coursing) or precast panels
      // (joints every bay and floor), per building. UVs are in bays (3.2 m) x floors (3.1 m).
      let jx = 1.0 - smoothstep(0.0, 0.012 + w.x, min(f.x, 1.0 - f.x));
      let jy = 1.0 - smoothstep(0.0, 0.02 + w.y, f.y);
      let panel = 1.0 - 0.1 * max(jx, jy);
      let blk = vec2f(UV.x * 8.0, UV.y * 15.5);
      let brow = floor(blk.y);
      let bxx = blk.x + 0.5 * (brow - 2.0 * floor(brow / 2.0));
      let mor = max(1.0 - smoothstep(0.0, 0.07 + w.y * 15.5, fract(blk.y)),
                    1.0 - smoothstep(0.0, 0.035 + w.x * 8.0, fract(bxx)));
      let hb2 = hs(vec2f(floor(bxx), brow) + rnd * 17.0, vec2f(41.3, 289.1));
      let near = saturate(1.0 - (depthCm - 2500.0) / 7000.0);
      let cmu = mix(1.0, (0.94 + 0.09 * hb2) * (1.0 - 0.16 * mor), near);
      let isCmu = fract(rnd * 3.7) < 0.6;
      wallc = base * select(mix(1.0, panel, fade), cmu, isCmu) * (0.94 + 0.08 * vnoise);
    }
    // Weathering: rain streaks running down from the roof edge and a darker splash zone at the base.
    let streak = vn(vec2f(UV.x * 22.0 + rnd * 31.0, UV.y * 0.35));
    let streak2 = vn(vec2f(UV.x * 60.0 + rnd * 7.0, UV.y * 0.8));
    wallc *= 1.0 - select(0.13, 0.05, hasM) * smoothstep(0.5, 0.95, streak) * (0.6 + 0.4 * streak2);
    wallc *= mix(0.82, 1.0, smoothstep(0.0, 0.16, UV.y));
    if (!isHouse && !isPlain) {
      // downspouts every ~6 bays (~19 m): a 12 cm pipe, a shade darker, with a cylinder-ish shading ramp
      let dsx = abs(fract(UV.x / 6.0 + rnd * 0.37) - 0.5) * 6.0 * 3.2;   // metres from the pipe axis
      let pipe = 1.0 - smoothstep(0.06, 0.06 + w.x * 3.2 * 1.5, dsx);
      let ramp = 0.8 + 0.25 * saturate(1.0 - dsx / 0.06);
      wallc = mix(wallc, base * 0.78 * ramp, pipe * saturate(1.0 - (depthCm - 3000.0) / 12000.0));
    }
    wallc *= mix(0.86, 1.0, saturate(UV.y * 1.5)) * (0.95 + 0.07 * vnoise);
    if (UV.y < 0.12) { wallc = select(wallc * 0.72, vec3f(0.22, 0.21, 0.19), isHouse); }
  }
  col = wallc;
  if (isPlain) {
    // parapets (commercial-textured plain walls): a metal coping cap along the top
    if (style > 0.5 && style < 1.5 && Nz < 0.5) {
      let cap = smoothstep(0.86 - w.y, 0.86 + w.y, fract(UV.y)) * step(UV.y, 1.001);
      col = mix(col, select(vec3f(0.45, 0.46, 0.47), vec3f(0.08, 0.08, 0.085), rnd > 0.5), cap);
      s.col = col; s.rough = mix(0.85, 0.4, cap); s.spec = mix(0.35, 0.7, cap); return s;
    }
    s.col = col; s.rough = 0.85; s.spec = 0.35; return s;
  }

  // windows
  var x0 = 0.0; var x1 = 0.0; var y0 = 0.0; var y1 = 0.0; var nm = 1.0;
  var frameC = vec3f(0.7, 0.7, 0.67);
  var spand = 0.0;
  let ck = select((city >> 6u) & 7u, 0u, isHouse);
  var arch = 0.0; var noMull = false; var shop = false; var recess = 0.18;
  if (ck > 0u) {
    let P = cityWall(UV, col, base, f, w, mpu, city, street, rnd, fade);
    col = P.col; f = P.f; w = P.w; cell = P.cell; mpu = P.mpu; x0 = P.box.x; x1 = P.box.y; y0 = P.box.z; y1 = P.box.w;
    nm = P.nm; frameC = P.frame; spand = P.spand; arch = P.arch; shop = P.shop; recess = P.recess;
    rw = hs(cell + rnd * 31.7, vec2f(127.1, 311.7));
  } else if (isHouse) {
    x0 = 0.34; x1 = 0.66; y0 = 0.3; y1 = 0.76;
    if (rw < 0.2) { x0 = 1.0; x1 = 1.0; }
    // front doors: one bay in ~6 on the ground floor, a panel door with a frame and a step (WORKPLAN 5B.4)
    // house wall style: 0 front unknown (doors at random bays), 1 the front (door in bay 1, under the porch when
    // there is one; garage door in bay 3 on some), 2 another wall of a house whose front is known (no doors)
    let known = style > 0.5;
    let front = style > 0.5 && style < 1.5;
    let isDoor = select(rw > 0.84, front && abs(cell.x - 1.0) < 0.5, known);
    let isGarage = select(rw > 0.78 && rw <= 0.84, front && abs(cell.x - 3.0) < 0.5 && fract(rnd * 2.37) < 0.45, known);
    if (cell.y < 0.5 && isDoor) {
      let dX0 = 0.36; let dX1 = 0.64; let dY1 = 0.74;
      let dX = smoothstep(dX0 - w.x, dX0 + w.x, f.x) * (1.0 - smoothstep(dX1 - w.x, dX1 + w.x, f.x));
      let dY = smoothstep(0.08 - w.y, 0.08 + w.y, f.y) * (1.0 - smoothstep(dY1 - w.y, dY1 + w.y, f.y));
      let tX = smoothstep(dX0 - 0.03 - w.x, dX0 - 0.03 + w.x, f.x) * (1.0 - smoothstep(dX1 + 0.03 - w.x, dX1 + 0.03 + w.x, f.x));
      let tY = smoothstep(0.08 - w.y, 0.08 + w.y, f.y) * (1.0 - smoothstep(dY1 + 0.04 - w.y, dY1 + 0.04 + w.y, f.y));
      let doorC = select(select(vec3f(0.30, 0.05, 0.04), vec3f(0.02, 0.025, 0.03), fract(rw * 37.0) < 0.5), vec3f(0.62, 0.62, 0.6), fract(rw * 53.0) < 0.3);
      // raised panels: four, a shade lighter at their top edge, darker at the bottom
      let pu = fract((f.x - dX0) / (dX1 - dX0) * 2.0);
      let pv = fract((f.y - 0.08) / (dY1 - 0.08) * 2.0);
      let panel = smoothstep(0.12, 0.16, pu) * (1.0 - smoothstep(0.84, 0.88, pu)) * smoothstep(0.1, 0.14, pv) * (1.0 - smoothstep(0.86, 0.9, pv));
      var dcol = doorC * (1.0 - 0.15 * panel) * (0.92 + 0.1 * smoothstep(0.5, 0.9, pv));
      let step = smoothstep(dX0 - 0.08 - w.x, dX0 - 0.08 + w.x, f.x) * (1.0 - smoothstep(dX1 + 0.08 - w.x, dX1 + 0.08 + w.x, f.x)) * (1.0 - smoothstep(0.075 - w.y, 0.075 + w.y, f.y));
      col = mix(col, vec3f(0.62, 0.61, 0.58), saturate(tX * tY - dX * dY));
      col = mix(col, dcol, dX * dY);
      col = mix(col, vec3f(0.42, 0.41, 0.39), step);
      s.col = col; s.rough = mix(0.85, 0.5, dX * dY); s.spec = 0.35; s.gl = saturate(tX * tY + step);
      return s;
    }
    // garage doors: one ground-floor bay in ~16, a 2.4 x 2.1 m sectional door (four raised panel rows, a row of
    // lites on some) in a trim frame, set slightly back
    if (cell.y < 0.5 && isGarage) {
      let gX = smoothstep(0.1 - w.x, 0.1 + w.x, f.x) * (1.0 - smoothstep(0.9 - w.x, 0.9 + w.x, f.x));
      let gY = smoothstep(0.02 - w.y, 0.02 + w.y, f.y) * (1.0 - smoothstep(0.7 - w.y, 0.7 + w.y, f.y));
      let tX = smoothstep(0.07 - w.x, 0.07 + w.x, f.x) * (1.0 - smoothstep(0.93 - w.x, 0.93 + w.x, f.x));
      let tY = 1.0 - smoothstep(0.74 - w.y, 0.74 + w.y, f.y);
      let row = fract((f.y - 0.02) / 0.68 * 4.0);
      let seamY = 1.0 - smoothstep(0.0, 0.04 + w.y * 8.0, min(row, 1.0 - row));
      let pc = fract((f.x - 0.1) / 0.8 * 4.0);
      let pan = smoothstep(0.08, 0.14, pc) * (1.0 - smoothstep(0.86, 0.92, pc)) * smoothstep(0.15, 0.25, row) * (1.0 - smoothstep(0.75, 0.85, row));
      let gc = select(vec3f(0.78, 0.77, 0.74), vec3f(0.45, 0.42, 0.38), fract(rw * 71.0) < 0.25);
      var gcol = gc * (1.0 - 0.18 * seamY) * (1.0 - 0.06 * pan);
      let lites = step(0.75, f.y / 0.7) * step(0.5, fract(rnd * 5.1)) * gX;
      gcol = mix(gcol, vec3f(0.05, 0.055, 0.06), lites * pan);
      col = mix(col, vec3f(0.62, 0.61, 0.58), saturate(tX * tY - gX * gY));
      col = mix(col, gcol, gX * gY);
      s.col = col; s.rough = 0.6; s.spec = 0.35; s.gl = saturate(tX * tY);
      return s;
    }
    // downspouts at one end of about half the house walls: a 7 cm white pipe 25 cm in from the corner
    if (rnd > 0.4) {
      let dx = abs(UV.x * mpu.x - 0.3);
      let ds = 1.0 - smoothstep(0.04, 0.04 + w.x * mpu.x * 1.5, dx);
      col = mix(col, vec3f(0.8, 0.79, 0.76) * (0.85 + 0.15 * saturate(1.0 - dx / 0.04)), ds * fade);
    }
    // corner boards on sided houses: a 15 cm trim at each wall's start
    let cb = 1.0 - smoothstep(0.15 - w.x * mpu.x, 0.15 + w.x * mpu.x, UV.x * mpu.x);
    col = mix(col, vec3f(0.62, 0.61, 0.58) * select(1.0, 0.92, VC.r < 0.5), cb * select(0.0, 1.0, hasM && mm.a < 0.5));
  } else {
    frameC = select(vec3f(0.5, 0.51, 0.52), vec3f(0.07, 0.065, 0.06), rnd < 0.5);
    if (style < 0.5) { x0 = 0.0; x1 = 1.0; y0 = 0.4; y1 = 0.8; nm = 3.0; }
    else if (style < 1.5) {
      x0 = 0.22; x1 = 0.78; y0 = 0.32; y1 = 0.8; nm = 2.0;
      // punched masonry: most street floors are shops (wide glazing, a sign band above); upper windows get a
      // stone sill and lintel
      if (cell.y < 0.5 && rnd > 0.25) {
        x0 = 0.04; x1 = 0.96; y0 = 0.08; y1 = 0.7; nm = 3.0;
        let band = smoothstep(0.74 - w.y, 0.74 + w.y, f.y) * (1.0 - smoothstep(0.92 - w.y, 0.92 + w.y, f.y));
        let sc = fract(rw * 13.7 + rnd);
        let signC = select(select(vec3f(0.06, 0.06, 0.07), vec3f(0.35, 0.06, 0.05), sc < 0.3), vec3f(0.05, 0.16, 0.10), sc > 0.8);
        col = mix(col, signC, band);
      } else {
        let sx = smoothstep(x0 - 0.04 - w.x, x0 - 0.04 + w.x, f.x) * (1.0 - smoothstep(x1 + 0.04 - w.x, x1 + 0.04 + w.x, f.x));
        let lin_ = smoothstep(y1 + 0.02 - w.y, y1 + 0.02 + w.y, f.y) * (1.0 - smoothstep(y1 + 0.09 - w.y, y1 + 0.09 + w.y, f.y));
        let sil = smoothstep(y0 - 0.07 - w.y, y0 - 0.07 + w.y, f.y) * (1.0 - smoothstep(y0 - 0.025 - w.y, y0 - 0.025 + w.y, f.y));
        col = mix(col, vec3f(0.66, 0.63, 0.57) * (0.9 + 0.2 * rnd), sx * max(lin_, sil) * fade);
      }
    }
    else if (style < 2.5) {
      // curtain wall: thin mullions, the spandrel a band of opaque (shadow-box) glass a shade off the vision glass
      x0 = 0.025; x1 = 0.975; y0 = 0.03; y1 = 0.97; nm = 2.0;
      spand = smoothstep(0.74 - w.y, 0.74 + w.y, f.y) * (1.0 - smoothstep(0.96 - w.y, 0.96 + w.y, f.y));
    }
    else if (rnd < 0.3) {   // retail strip: storefront glazing on ground-floor bays
      if (UV.y < 1.0 && rw < 0.75) {
        x0 = 0.03; x1 = 0.97; y0 = 0.06; y1 = 0.72; nm = 3.0;
        // awning over the glazing on most fronts (one colour per building), a sign band otherwise
        let aw = smoothstep(0.76 - w.y, 0.76 + w.y, f.y) * (1.0 - smoothstep(0.95 - w.y, 0.95 + w.y, f.y));
        let ac = fract(rnd * 3.13);
        let awC = select(select(vec3f(0.05, 0.16, 0.09), vec3f(0.30, 0.05, 0.04), ac < 0.35), vec3f(0.04, 0.04, 0.045), ac > 0.75);
        let stripe = select(1.0, 0.75 + 0.25 * step(0.5, fract(f.x * 8.0)), fract(rnd * 9.7) < 0.2);
        col = mix(col, awC * stripe * (0.75 + 0.35 * (f.y - 0.76) / 0.19), aw);
      }
      else { x0 = 1.0; x1 = 1.0; y0 = 0.0; y1 = 0.0; }
    } else {                // warehouse / industrial: mostly blank, sparse doors and roll-up loading doors
      x0 = 1.0; x1 = 1.0; y0 = 0.0; y1 = 0.0;
      if (UV.y < 1.4) {
        var dx0 = 1.0; var dx1 = 1.0; var dy1 = 0.0; var dc = vec3f(0.0);
        var roll = false;
        if (rw < 0.07) { dx0 = 0.4; dx1 = 0.68; dy1 = 0.7; dc = select(vec3f(0.42, 0.42, 0.4), vec3f(0.16, 0.2, 0.26), rnd > 0.65); }
        else if (rw > 0.9) { dx0 = 0.1; dx1 = 0.9; dy1 = 1.3; dc = vec3f(0.55, 0.56, 0.55); roll = true; }
        let dX = smoothstep(dx0 - w.x, dx0 + w.x, f.x) * (1.0 - smoothstep(dx1 - w.x, dx1 + w.x, f.x));
        let dY = 1.0 - smoothstep(dy1 - w.y, dy1 + w.y, UV.y);
        var dcol = pow(dc, vec3f(2.2));
        if (roll) { dcol *= 0.85 + 0.15 * smoothstep(0.3, 0.7, fract(UV.y * 22.0)); }   // corrugated slats
        let fr2 = 0.03;
        let oX = smoothstep(dx0 - fr2 - w.x, dx0 - fr2 + w.x, f.x) * (1.0 - smoothstep(dx1 + fr2 - w.x, dx1 + fr2 + w.x, f.x));
        let oY = 1.0 - smoothstep(dy1 + fr2 * 1.5 - w.y, dy1 + fr2 * 1.5 + w.y, UV.y);
        col = mix(col, col * 0.55, saturate(oX * oY - dX * dY));
        col = mix(col, dcol, dX * dY);
      }
      s.col = col; s.rough = 0.85; s.spec = 0.35;
      return s;
    }
  }
  if (x0 >= 1.0) { s.col = col; s.rough = 0.85; s.spec = 0.35; s.gl = 0.0; return s; }   // no window in this bay
  let inX = smoothstep(x0 - w.x, x0 + w.x, f.x) * (1.0 - smoothstep(x1 - w.x, x1 + w.x, f.x));
  if (arch > 0.0) { let e = (f.x - x0) / max(x1 - x0, 1e-3) * 2.0 - 1.0; y1 -= arch * min(e * e, 1.0); }
  let inY = smoothstep(y0 - w.y, y0 + w.y, f.y) * (1.0 - smoothstep(y1 - w.y, y1 + w.y, f.y));
  let win = inX * inY;
  let fr = select(0.018, 0.045, isHouse);
  let oX = smoothstep(x0 - fr - w.x, x0 - fr + w.x, f.x) * (1.0 - smoothstep(x1 + fr - w.x, x1 + fr + w.x, f.x));
  let oY = smoothstep(y0 - fr * 1.6 - w.y, y0 - fr * 1.6 + w.y, f.y) * (1.0 - smoothstep(y1 + fr - w.y, y1 + fr + w.y, f.y));
  let frm = saturate(oX * oY - win);
  var sill = 0.0;
  if (isHouse) {
    let sx = smoothstep(x0 - 0.07 - w.x, x0 - 0.07 + w.x, f.x) * (1.0 - smoothstep(x1 + 0.07 - w.x, x1 + 0.07 + w.x, f.x));
    let sy = smoothstep(y0 - 0.085 - w.y, y0 - 0.085 + w.y, f.y) * (1.0 - smoothstep(y0 - 0.06 - w.y, y0 - 0.06 + w.y, f.y));
    sill = sx * sy;
    if (rnd > 0.55 && x1 < 1.0) {
      let shX = max(smoothstep(x0 - 0.17, x0 - 0.16, f.x) * (1.0 - smoothstep(x0 - 0.07, x0 - 0.06, f.x)),
                    smoothstep(x1 + 0.06, x1 + 0.07, f.x) * (1.0 - smoothstep(x1 + 0.16, x1 + 0.17, f.x)));
      let shc = select(vec3f(0.06, 0.07, 0.12), vec3f(0.08, 0.1, 0.07), rnd > 0.8);
      col = mix(col, shc, shX * inY * fade);
    }
  }
  let mx = fract((f.x - x0) / max(x1 - x0, 1e-3) * nm);
  var mull = (1.0 - smoothstep(0.0, 0.03 + w.x * nm * 2.0, min(mx, 1.0 - mx))) * win;
  if (ck == 1u || ck == 2u) {        // sashes meet at mid height; shop glass has a transom
    let my = abs((f.y - y0) / max(y1 - y0, 1e-3) - select(0.5, 0.74, shop || nm > 2.5));
    mull = max(mull, (1.0 - smoothstep(0.0, 0.022 + w.y * 2.0, my)) * win);
  }
  if (isHouse) {
    let my = abs((f.y - y0) / max(y1 - y0, 1e-3) - 0.5);
    mull = max(mull, (1.0 - smoothstep(0.0, 0.02 + w.y * 2.0, my)) * win);
    // colonial grilles (six over six) on ~40% of houses: thirds across, halves of each sash
    if (fract(rnd * 3.7) < 0.4) {
      let gx = fract((f.x - x0) / max(x1 - x0, 1e-3) * 3.0);
      let gy = fract(((f.y - y0) / max(y1 - y0, 1e-3)) * 4.0);
      let g = max(1.0 - smoothstep(0.0, 0.035 + w.x * 6.0, min(gx, 1.0 - gx)), 1.0 - smoothstep(0.0, 0.03 + w.y * 8.0, min(gy, 1.0 - gy)));
      mull = max(mull, g * win * fade * 0.85);
    }
  }
  // recess: the glass sits `dep` behind the wall face, so at an angle one jamb and the head show (parallax)
  let dep = select(recess, 0.09, isHouse);
  let off = -vt.xy / max(vt.z, 0.15) * dep / max(mpu, vec2f(0.5));
  let gf = f + off;
  let gX = smoothstep(x0 - w.x, x0 + w.x, gf.x) * (1.0 - smoothstep(x1 - w.x, x1 + w.x, gf.x));
  let gY = smoothstep(y0 - w.y, y0 + w.y, gf.y) * (1.0 - smoothstep(y1 - w.y, y1 + w.y, gf.y));
  let reveal = win * (1.0 - gX * gY);
  var inside = vec3f(0.03, 0.035, 0.04) * (0.7 + 0.8 * rw);
  // only up close: it is the costliest part of the facade (Manhattan at 300 m went from 54 to 32 fps with it on
  // every window), and past ~100 m the room is a few pixels
  let ifade = select(saturate(1.0 - (depthCm - 4000.0) / 8000.0), 0.0, FAR);
  if (!FAR && !isHouse && ifade > 0.01) {
    // interior mapping (WORKPLAN 5B.4): a room one bay wide, one floor high and 4-7 m deep behind the glass; the
    // view ray picks the ceiling (lit, with light panels), the floor, a side wall or the back wall
    let W = max(mpu.x, 0.5); let H = max(mpu.y, 0.5);
    let px = f.x * W; let py = f.y * H;
    let D = 4.0 + 3.0 * fract(rw * 3.3);
    let r = vec3f(-vt.x, -vt.y, max(vt.z, 0.05));
    var t = D / r.z;
    var hit = 0;                                             // 0 back, 1 ceiling, 2 floor, 3 side
    if (r.y > 1e-4) { let tc = (H * 0.92 - py) / r.y; if (tc < t) { t = tc; hit = 1; } }
    if (r.y < -1e-4) { let tf = -py / r.y; if (tf < t) { t = tf; hit = 2; } }
    if (r.x > 1e-4) { let ts = (W - px) / r.x; if (ts < t) { t = ts; hit = 3; } }
    if (r.x < -1e-4) { let ts = -px / r.x; if (ts < t) { t = ts; hit = 3; } }
    let q = vec3f(px, py, 0.0) + r * t;
    let dep = saturate(q.z / D);
    let lightsOn = step(0.35, fract(rw * 7.7));
    var ic = vec3f(0.07, 0.07, 0.065);                       // back wall
    if (hit == 1) {
      let panel = step(0.6, fract(q.x / 1.2 + 0.3)) * step(0.55, fract(q.z / 1.2));
      ic = vec3f(0.16, 0.16, 0.15) + vec3f(0.5, 0.5, 0.46) * panel * lightsOn;
    } else if (hit == 2) { ic = vec3f(0.035, 0.034, 0.033); }
    else if (hit == 3) { ic = vec3f(0.09, 0.088, 0.083); }
    ic *= mix(1.0, 0.45, dep) * (0.6 + 0.6 * lightsOn) * (0.8 + 0.4 * rw);
    inside = mix(inside, ic, ifade);
  }
  // house glass reads dark from the street (dim rooms behind, a soft sky reflection), not pale blue
  var skyR = vec3f(0.2, 0.23, 0.27);
  if (!isHouse) {
    // commercial glazing is tinted: grey, blue-green, bronze or silver-reflective, per building
    let g = fract(rnd * 7.31);
    skyR = select(select(select(vec3f(0.20, 0.23, 0.25), vec3f(0.14, 0.20, 0.21), g < 0.55), vec3f(0.22, 0.18, 0.14), g < 0.25), vec3f(0.42, 0.45, 0.48), g > 0.85);
    if (style > 1.5 && style < 2.5) { skyR *= 0.8; }
  }
  var refl = saturate(0.22 + 0.7 * Fres * Fres + 0.15 * fract(rw * 9.1));
  if (!isHouse) { refl *= select(0.45, 0.16, ck > 0u); }       // fsBuilding adds the sky reflection for commercial glass
  if (ck > 0u) { inside *= 0.55; }      // (lit as a wall is, a room in the sun would be as bright as the wall)
  var glass = mix(inside, skyR, refl);
  glass = mix(glass, skyR * select(0.55, 0.30, ck > 0u) + vec3f(0.015), spand);
  let relY = (f.y - y0) / max(y1 - y0, 1e-3);
  let blindLvl = fract(rw * 5.3);
  if (ck > 0u && !shop) {
    // blinds, shades and curtains, no two rooms alike: some down, some half, some rooms bare
    let b2 = fract(rw * 17.3); let hang = select(blindLvl * blindLvl * 1.1, 1.0, b2 < 0.05);
    if (b2 < select(0.48, 0.30, ck == 4u) && relY > 1.0 - hang) {
      var bc = select(select(vec3f(0.36, 0.34, 0.29), vec3f(0.42, 0.42, 0.40), b2 < 0.2), vec3f(0.16, 0.15, 0.14), b2 > 0.36);
      if (ifade > 0.0 && b2 < 0.2) { bc *= 1.0 - 0.25 * ifade * step(0.5, fract(f.y * 26.0)) * saturate(1.0 - w.y * 40.0); }
      glass = mix(glass, bc, select(0.62, 0.22, ck == 4u));
    } else if (ck < 3u && b2 > 0.80) { let e = abs((f.x - x0) / max(x1 - x0, 1e-3) - 0.5); glass = mix(glass, vec3f(0.42, 0.39, 0.34), 0.5 * smoothstep(0.24, 0.30, e)); }
  } else if (ck == 0u && rw > 0.6 && relY > 1.0 - blindLvl * 0.7) { glass = mix(glass, vec3f(0.55, 0.53, 0.48), 0.45); }
  col = mix(col, frameC, frm);
  col = mix(col, vec3f(0.62, 0.61, 0.58), sill * 0.8);
  // the head shades the top of the glass
  glass *= 1.0 - 0.35 * smoothstep(0.75, 1.0, relY);
  col = mix(col, glass, win);
  col = mix(col, frameC, mull);
  col = mix(col, mix(frameC, col, 0.4) * 0.62, reveal * fade);
  if (!FAR && ck == 1u && !shop && fract(rw * 29.7) < 0.13) {      // an air conditioner in the lower sash
    let ax = abs((f.x - x0) / max(x1 - x0, 1e-3) - 0.5); let ay = (f.y - y0) * mpu.y;
    let ac = (1.0 - smoothstep(0.30 - w.x, 0.30 + w.x, ax)) * step(-0.04, ay) * (1.0 - smoothstep(0.40 - w.y * 3.0, 0.40 + w.y * 3.0, ay));
    col = mix(col, vec3f(0.42, 0.41, 0.38) * (1.0 - 0.45 * step(0.5, fract(ay * 22.0)) * fade * step(0.05, ay)), ac);
  }
  if (ck > 0u && ck < 6u && ck != 4u && f.y < y0 && inX > 0.5) { col *= 1.0 - (0.16 + 0.16 * rw) * smoothstep(0.0, 1.0, f.y / max(y0, 1e-3)) * fade; }      // dirt washed off the sill
  if (!isHouse && f.y < y0 && inX > 0.5) { col *= 1.0 - 0.08 * rw * (1.0 - f.y / max(y0, 1e-3)) * fade; }
  // fire escapes (WORKPLAN 5B.4, NYC row references): black iron on two-bay runs of some brick punched-window
  // walls, from the second floor up: a slatted platform at each floor, a railing, a ladder between platforms
  // and the platform's shadow on the wall below
  var fe = 0.0;
  if (!FAR && !isHouse && style > 0.5 && style < 1.5 && hasM && mm.a > 0.5 && cell.y > 0.5 && fade > 0.01 && ck == 0u) {
    let pair = floor(UV.x / 2.0);
    if (hs(vec2f(pair, rnd * 17.0), vec2f(41.3, 289.1)) < 0.22) {
      let fx = fract(UV.x / 2.0);
      let inX = smoothstep(0.06 - w.x * 0.5, 0.06 + w.x * 0.5, fx) * (1.0 - smoothstep(0.94 - w.x * 0.5, 0.94 + w.x * 0.5, fx));
      let plat = (1.0 - smoothstep(0.035, 0.035 + w.y * 1.5, f.y)) * inX;
      let rail = (smoothstep(0.30 - w.y, 0.30 + w.y, f.y) * (1.0 - smoothstep(0.33 - w.y, 0.33 + w.y, f.y))) * inX;
      // thin balusters every ~15 cm (fx spans two bays, ~6.4 m), drawn see-through
      let bx = abs(fract(fx * 40.0) - 0.5) * 2.0;
      let bars = smoothstep(0.82 - w.x * 80.0, 0.9, bx) * step(f.y, 0.31) * inX;
      // the drop ladder: two rails running diagonally from this platform to the one above, with rungs
      let dl = fx - (0.32 + 0.3 * f.y);
      let rails = max(1.0 - smoothstep(0.0, 0.006 + w.x, abs(dl)), 1.0 - smoothstep(0.0, 0.006 + w.x, abs(dl - 0.06)));
      let rung = step(0.0, dl) * step(dl, 0.06) * (1.0 - smoothstep(0.0, 0.04 + w.y * 3.0, abs(fract(f.y * 9.0) - 0.5) * 2.0 - 0.9 + 0.9));
      fe = saturate(max(max(plat, rail), max(bars * 0.55, max(rails, rung * 0.7))));
      let shd = smoothstep(0.75, 0.97, f.y) * inX * 0.35;   // the platform above shades the wall
      col *= 1.0 - shd * fade;
      col = mix(col, vec3f(0.025, 0.025, 0.027), fe * fade);
    }
  }
  let gl = win * (1.0 - mull) * (1.0 - fe);
  s.col = col;
  s.rough = mix(0.85, 0.06, gl);
  s.spec = mix(0.35, 0.9, gl);
  s.gl = saturate(win + frm + sill + fe);
  if (F.wx[4].w > 0.0) {
    let li = dot(inside, vec3f(0.3333));
    s.em = litWindow(cell, w, VC, rnd, isHouse, style) * gl * (1.0 - spand) * (1.0 - 0.45 * reveal) * mix(1.0, select(0.45 + 5.0 * li, 1.0, isHouse), ifade) * mix(1.0, 0.7 + 0.6 * relY, ifade);
  }
  return s;
}

@fragment fn fsBuilding(i: VO, @builtin(front_facing) ff: bool) -> @location(0) vec4f {
  let wUV = fwidth(i.uv);
  var n = normalize(i.nrm);
  if (!ff) { n = -n; }
  let V = normalize(F.camPos - i.world);
  let dist = length(F.camPos - i.world);
  let fres = 1.0 - saturate(dot(n, V));
  var vc = i.col;
  // material layer + 1 rides in the red channel above 2 (buildings_worker.ts withMat)
  let mid = floor(vc.r * 0.5 + 1e-4);
  if (mid >= 1.0) { vc.r = vc.r - 2.0 * mid; }
  let li = u32(max(mid - 1.0, 0.0));
  let mA = MT[li * 2u];
  let mB = MT[li * 2u + 1u];
  var tt = cross(vec3f(0.0, 0.0, 1.0), n);
  if (length(tt) < 0.1) { tt = vec3f(1.0, 0.0, 0.0); }
  tt = normalize(tt);
  let bb = cross(n, tt);                                       // up the wall / up the slope
  let muv = vec2f(dot(i.world, tt) / mA.x, -dot(i.world, bb) / mA.y);
  var mtc = vec4f(mB.rgb, 1.0); var mtn = vec4f(0.5, 0.5, 0.82, 0.5);
  if (!FAR) { mtc = textureSampleGrad(matC, matSmp, muv, i32(li), dpdx(muv), dpdy(muv)); mtn = textureSampleGrad(matN, matSmp, muv, i32(li), dpdx(muv), dpdy(muv)); }
  let nxy = (mtn.xy * 2.0 - 1.0) * mA.w;
  let nP = normalize(tt * nxy.x + bb * nxy.y + n * sqrt(saturate(1.0 - dot(nxy, nxy))));
  let hasMat = mid >= 1.0;
  // draped roof (style 2/3): the ortho's own roof where the tile has one resident; sRGB like the vertex colour
  let ti = TI[i.slot];
  let lean = select(vec2f(0.0), i.cyn, floor(vc.a * 255.0 / 64.0 + 0.002) > 2.5);
  let duv = vec2f(i.world.x + lean.x - ti.x, ti.y - i.world.y - lean.y) / ti.z;
  let gx = dpdx(duv);
  let gy = dpdy(duv);
  let t4 = vc.a * 255.0 / 64.0 + 0.002;
  if (floor(t4) > 2.5 && fract(t4) * 4.0 > 1.99 && ti.w >= 0.0 && all(duv >= vec2f(0.0)) && all(duv <= vec2f(1.0))) {
    let ph = textureSampleGrad(drapeTex, drapeSmp, duv, i32(ti.w), gx, gy);
    let has = step(0.004, max(ph.r, max(ph.g, ph.b)));     // a missing colour tile leaves the layer black
    var pc = pow(max(ph.rgb, vec3f(0.0)), vec3f(1.0 / 2.2));
    // At 1.25 m a tree's shadow or an overhanging branch smears over a third of a small roof. The photo may vary round
    // the roof's measured median (the vertex colour); far darker or greener texels are not the roof, and take the median.
    let flatR = fract(t4) * 4.0 > 2.99;
    let lw = vec3f(0.299, 0.587, 0.114);
    let l0 = max(dot(vc.rgb, lw), 0.02);
    let rl = dot(pc, lw) / l0;
    let green = (pc.g - max(pc.r, pc.b)) - max(vc.g - max(vc.r, vc.b), 0.0);
    // A flat city roof carries its neighbours' shadows, leaning walls and treetops at any brightness: there the photo only
    // gives a soft +-12 % of brightness, never a hue (green, brown and navy blotches on Manhattan's roofs)
    let own = select(smoothstep(0.62, 0.85, rl) * (1.0 - smoothstep(0.01, 0.05, green)), 0.0, flatR);
    // brightness is only clamped, never faded back to the median: that would draw a contour round every shadow
    let kl = select(clamp(rl, 0.96, 1.15), 1.0 + 0.12 * (rl - 1.0) / (abs(rl - 1.0) + 0.3), flatR);
    pc = mix(vc.rgb, pc / max(rl, 0.02), own) * kl;
    vc = vec4f(mix(vc.rgb, pc, has), vc.a);
  }
  let vt = vec3f(dot(V, tt), dot(V, bb), dot(V, n));
  let mpu = vec2f(fwidth(dot(i.world, tt)) / max(wUV.x, 1e-6), fwidth(i.world.z) / max(wUV.y, 1e-6));
  let s0 = facade(i.uv, vc, dist * 100.0, fres, n.z, wUV, vec4f(mtc.rgb, select(0.0, 1.0, hasMat)), vec4f(mB.rgb, mA.z), vt, mpu, mA.w, i.city, i.cyn.x);
  var s = s0;
  if (hasMat) {
    s.rough = mix(mtn.z, s0.rough, s0.gl);
    n = normalize(mix(nP, n, s0.gl));
    // weathering in world metres (WORKPLAN 5B.4): u along the eave / wall, v up the slope / wall
    let wu = dot(i.world, tt);
    let wv = dot(i.world, bb);
    let rr = fract(vc.a * 255.0 / 16.0);              // per-building random (low bits of alpha)
    let fadeW = saturate(1.0 - (dist - 150.0) / 900.0);
    if (floor(t4) > 2.5 && n.z < 0.97 && n.z > 0.25 && li == 9u) {
      // asphalt shingles: dark algae streaks running down the slope (Gloeocapsa, common on Mid-Atlantic roofs,
      // worst on north faces), and the whole field patchy from uneven granule loss
      let north = saturate(0.35 + 0.65 * dot(normalize(n.xy), vec2f(0.0, 1.0)));
      let st = smoothstep(0.45, 0.75, vn(vec2f(wu * 0.9 + rr * 50.0, wv * 0.06))) * smoothstep(0.2, 0.6, vn(vec2f(wu * 0.15, rr * 9.0)));
      s.col *= 1.0 - 0.38 * st * north * step(0.35, rr) * fadeW;
      s.col *= 0.92 + 0.16 * vn(vec2f(wu, wv) * 0.35 + rr * 17.0);
    } else if (floor(t4) > 2.5 && n.z >= 0.97) {
      // flat roofs: ponding stains and patched membrane
      let pond = smoothstep(0.6, 0.8, vn(i.world.xy * 0.12 + rr * 31.0));
      s.col *= 1.0 - 0.18 * pond;
      s.col *= 0.9 + 0.2 * vn(i.world.xy * 0.5 + rr * 7.0);
    } else if (floor(t4) < 2.5 && s0.gl < 0.5 && (li == 1u || li == 2u || li == 7u || li == 5u)) {
      // masonry: soot and rain grime gathering in vertical runs and toward the base
      let run = smoothstep(0.5, 0.9, vn(vec2f(wu * 0.6 + rr * 40.0, wv * 0.04)));
      s.col *= 1.0 - (0.14 * run + 0.1 * (1.0 - smoothstep(0.0, 4.0, i.uv.y * 3.0))) * fadeW;
    }
  }
  // snow lies on roofs up to about 45 degrees
  if (F.season[2].x > 0.0 && n.z > 0.35 && s0.gl < 0.5) {
    let sn = snowOn(i.world, vec3f(n.xy, min(n.z + 0.1, 1.0)), max(fwidth(i.world.x), fwidth(i.world.y))) * 0.94;
    s.col = mix(s.col, SNOW * 0.92, sn); s.rough = mix(s.rough, 0.8, sn); n = normalize(mix(n, vec3f(n.xy * 0.8, n.z), sn));
  }
  let sh = shadowAt(i.world, n);
  // Walls see half the ground: sunlit ground (albedo ~0.18) bounces E*sin(sun)*0.18 back up, and half the
  // sky dome. Real shaded facades sit at ~25-35% of their sunlit side; without this they go near-black.
  let vert = saturate(1.0 - abs(n.z));
  let Ew = sunLight(i.world.z);
  // Street-canyon sky occlusion (WORKPLAN 5B.6): low on a wall the opposite buildings and the street hide most of
  // the sky; it opens over the first ~10 floors (UV y counts floors). Houses only get a contact band at the base.
  let typW = floor(i.col.a * 255.0 / 64.0 + 0.002);
  // Sky visibility from the real building across the street (buildings_worker Canyon): at height h on the wall
  // the opposite eave stands at elevation a, tan a = (H - h) / W, and a vertical wall facing an infinite
  // canyon wall sees the sky fraction 1 - sin a of its open-sky share. Houses also keep a contact band.
  var ao = 1.0;
  var oppVF = 0.0;   // view factor of the opposite facade (above and below this point's horizon)
  if (vert > 0.5 && i.cyn.x > 0.0) {
    let h = i.uv.y * 3.3;   // UV y counts floors (3.1-3.9 m by type)
    let W = max(i.cyn.x, 1.0);
    let tA = max(i.cyn.y - h, 0.0) / W;
    let sinA = tA / sqrt(1.0 + tA * tA);
    let tB = h / W;
    ao = 1.0 - sinA;
    oppVF = 0.5 * (sinA + tB / sqrt(1.0 + tB * tB)) * step(0.01, i.cyn.y);
  }
  if (vert > 0.5 && typW < 0.5) { ao *= 0.7 + 0.3 * smoothstep(0.0, 0.6, i.uv.y); }
  // light off the sunlit facade opposite (albedo ~0.3, about 60 % of it in sun in a street canyon)
  let oppSun = max(dot(-n, F.sunDir.xyz), 0.0);
  let bounce = (s.col / PI * Ew * (0.5 * 0.18 * max(F.sunDir.z, 0.0) * mix(0.4, 1.0, ao) + 0.3 * 0.6 * oppSun * oppVF) * vert
             // the extra fill is light from the surroundings (other walls, trees, pavement), neutral rather than
             // a second helping of blue sky: shaded walls read grey-warm in the street photos, not blue
             + s.col * vec3f(dot(atmo.skyAmbient.rgb, vec3f(0.2126, 0.7152, 0.0722))) * vec3f(1.04, 1.0, 0.92) * 0.9 * vert * mix(0.6, 1.0, ao));
  var lit = shade(s.col, n, V, i.world, s.rough, 0.08 * s.spec, sh) - s.col * ambientFor(n) * (1.0 - ao);
  // commercial glass reflects the real sky (WORKPLAN 5B.4): each pane tilted a little differently (the uneven
  // reflections of real curtain walls), the reflection fading to the facades opposite when it points low, and
  // dimmed low in street canyons
  if (typW > 0.5 && typW < 1.5 && vert > 0.5) {
    let gw = saturate((0.85 - s0.rough) / 0.79);
    if (gw > 0.01) {
      let glassT = ((i.city >> 6u) & 7u) == 4u;
      let pc = floor(i.uv * vec2f(2.0, 1.0));
      let hx = hs(pc, vec2f(12.9898, 78.233)) - 0.5;
      let hy = hs(pc + 7.0, vec2f(39.346, 11.135)) - 0.5;
      let np = normalize(n + tt * hx * 0.035 + bb * hy * 0.025);
      let Rr = reflect(-V, np);
      let cosV = saturate(dot(np, V));
      let Fg = select(0.1, 0.28, glassT) + select(0.9, 0.72, glassT) * pow(1.0 - cosV, 5.0);      // (coated glass: the towers mirror the sky)
      let skyC = skyRadiance(normalize(vec3f(Rr.xy, max(Rr.z, 0.02))));
      let opp = ambientFor(-np) * 0.25 + vec3f(dot(atmo.skyAmbient.rgb, vec3f(0.33))) * 0.3;   // facades across
      let env = mix(opp, skyC, smoothstep(-0.05, 0.35, Rr.z)) * mix(0.4, 1.0, ao);
      lit += env * Fg * gw;
    }
  }
  // A roof in a neighbour's shadow is not lit by blue sky alone: sunlit facades round it send warm light back (as for the
  // walls above). Without it every shaded roof in Manhattan was navy.
  let am = ambientFor(n);
  let up = saturate(n.z) * step(2.5, typW);
  lit += s.col * (dot(am, vec3f(0.2126, 0.7152, 0.0722)) * vec3f(1.04, 1.0, 0.92) - am) * 0.6 * up;
  return vec4f(lit + bounce + s0.em, 1.0);
}

// ---- roads: UV x = metres left of the centerline, y = metres along. VC: r paint, g half-width/12.75,
// b 1 one-way / 0 two-way / 0.5 junction, a lanes/8.
fn lnb(x: f32, c0: f32, h: f32, fu: f32) -> f32 {
  return saturate((min(x + fu * 0.5, c0 + h) - max(x - fu * 0.5, c0 - h)) / fu);
}

@fragment fn fsRoad(i: VO) -> @location(0) vec4f {
  let p = i.world.xy;
  let fw = footprint(p);
  let u = i.uv.x;
  let v = i.uv.y;
  let fu = max(fwidth(u), 1e-4);
  let fv = max(fwidth(v), 1e-4);
  let VC = i.col;
  let paint = VC.r;
  let hw = VC.g * 12.75;
  let kind = VC.b;
  let lanes = max(round(VC.a * 8.0), 1.0);
  let junction = abs(kind - 0.5) < 0.2;
  let oneWay = kind > 0.75;
  var c = asphalt(p, MP.tone.rgb, fw, 0.0);
  c *= 1.0 + (vn(p * 0.5) - 0.5) * 0.08 * oct(1.5, fw);
  var yel = 0.0;
  var wht = 0.0;
  if (!junction) {
    let lw0 = select(hw / lanes, (2.0 * hw) / lanes, oneWay);
    let x = select(abs(u), u + hw, oneWay);
    let inL = fract(x / lw0);
    let wheel = exp(-pow((abs(inL - 0.5) - 0.24) / 0.08, 2.0));
    c *= 1.0 - 0.07 * wheel * oct(1.0, fw);
    c *= 1.0 + 0.10 * smoothstep(0.9, 0.0, hw - abs(u)) * oct(0.5, fw);
    let ph = fract(v / 12.0);
    let dash = saturate((min(ph + fv / 24.0, 0.25) - max(ph - fv / 24.0, 0.0)) / max(fv / 12.0, 1e-4));
    if (oneWay) {
      yel = lnb(u, hw - 0.3, 0.06, fu);
      wht = lnb(u, -(hw - 0.3), 0.06, fu);
      let lw = (2.0 * hw - 0.6) / lanes;
      for (var k = 1.0; k < 4.0; k += 1.0) {
        if (k < lanes) { wht = max(wht, lnb(u, hw - 0.3 - k * lw, 0.06, fu) * dash); }
      }
    } else {
      if (hw >= 2.9) { yel = max(lnb(u, 0.12, 0.05, fu), lnb(u, -0.12, 0.05, fu)); }
      if (hw >= 3.6) { wht = max(lnb(u, hw - 0.3, 0.06, fu), lnb(u, -(hw - 0.3), 0.06, fu)); }
      let lw = (hw - 0.3) / lanes;
      for (var k = 1.0; k < 4.0; k += 1.0) {
        if (k < lanes) { wht = max(wht, max(lnb(u, k * lw, 0.06, fu), lnb(u, -k * lw, 0.06, fu)) * dash); }
      }
    }
  }
  let wear = (0.72 + 0.28 * fbm(p * 0.7)) * paint;
  c = mix(c, vec3f(0.42, 0.30, 0.05), yel * wear);
  c = mix(c, vec3f(0.62, 0.62, 0.60), wht * wear);
  var rough = mix(0.88, 0.6, max(yel, wht) * wear);
  let n = normalize(i.nrm);
  // ploughed: wet and streaky, a bank left along the edges
  if (F.season[2].x > 0.0) {
    let left = 0.03 + 0.30 * smoothstep(0.5, 0.72, vn(vec2f(u * 2.1, v * 0.045)) * 0.6 + fbm(p * 0.4) * 0.4);      // streaks between the wheel tracks
    let bank = smoothstep(0.9, 0.3, hw - abs(u) + 0.5 * vn(p * 0.8)) * 0.8 * select(1.0, 0.0, junction);
    let sn = snowOn(i.world, vec3f(0.0, 0.0, 1.0), fw) * max(left, bank);
    c = mix(c * mix(1.0, 0.75, F.season[2].x), SNOW * 0.95, sn); rough = mix(mix(rough, 0.5, F.season[2].x), 0.8, sn);
  }
  let V = normalize(F.camPos - i.world);
  let sh = shadowAt(i.world, n);
  return vec4f(shade(c, n, V, i.world, rough, 0.028, sh), 1.0);
}
