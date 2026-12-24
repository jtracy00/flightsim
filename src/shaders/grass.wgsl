// Grass near the camera (src/grass.ts, WORKPLAN 14.2). Two halves of one file, split at the DRAW mark.
// Every tuft stands on a world-fixed grid cell, so nothing is stored and nothing swims: a compute pass walks three rings of
// cells around the camera (denser and finer inside), reads the photo, the material weights and the ground height under each,
// and lists the tufts that grow there. Colour is the photo's, so the blades and the ground below them are one lawn.
struct GrassU {
  cam: vec4f,                  // camera; w: time
  planes: array<vec4f, 6>,     // camera-relative frustum planes
  win: vec4f,                  // SW corner of the tile window (m), tile size, tiles per side
  hs: vec4f,                   // metres per height unit, offset units, blade length left at this height above ground (0-1), reach multiplier
  ring: array<vec4f, 3>,       // cell size, inner edge, outer edge (m), cells per side
  tiles: array<vec4f, 50>,     // World.nearTiles
};
struct Tuft { p: vec4f, c: vec4f };   // camera-relative root, height; linear colour, packed turn + ring + dryness

@group(0) @binding(0) var<uniform> U: GrassU;
@group(0) @binding(1) var hPages: texture_2d_array<u32>;
@group(0) @binding(2) var cPages: texture_2d_array<f32>;
@group(0) @binding(3) var mPages: texture_2d_array<f32>;
@group(0) @binding(4) var smp: sampler;
@group(0) @binding(5) var<storage, read_write> tufts: array<Tuft>;
@group(0) @binding(6) var<storage, read_write> args: array<atomic<u32>>;
struct Rwy { a: vec4f, b: vec4f, c: vec4f, d: vec4f };
struct GroundP { tile: array<vec4f, 8>, n: vec4f, rw: array<Rwy, 16>, wi: vec4f, ln: vec4f, fi: vec4f, fl: vec4f, pv: vec4f };   // as world.wgsl
@group(0) @binding(8) var pMap: texture_2d<f32>;
@group(0) @binding(9) var wNhd: texture_2d<f32>;
@group(0) @binding(7) var<uniform> G: GroundP;
override RING: u32 = 0u;
override FIRST: u32 = 0u;
override CAP: u32 = 0u;

fn pcg(v: vec2i) -> vec4f {
  var q = vec4u(bitcast<vec2u>(v), RING + 7u, 1u) * 1664525u + 1013904223u;
  q.x += q.y * q.w; q.y += q.z * q.x; q.z += q.x * q.y; q.w += q.y * q.z;
  q ^= q >> vec4u(16u);
  q.x += q.y * q.w; q.y += q.z * q.x; q.z += q.x * q.y; q.w += q.y * q.z;
  return vec4f(q >> vec4u(8u)) / 16777216.0;
}
fn hLoad(l: i32, c: vec2i) -> f32 { return (f32(textureLoad(hPages, clamp(c, vec2i(0), vec2i(258)), l, 0).r) - U.hs.y) * U.hs.x; }
fn vnoise(p: vec2f) -> f32 {
  let i = vec2i(floor(p)); var f = p - floor(p); f = f * f * (3.0 - 2.0 * f);
  return mix(mix(pcg(i).x, pcg(i + vec2i(1, 0)).x, f.x), mix(pcg(i + vec2i(0, 1)).x, pcg(i + vec2i(1, 1)).x, f.x), f.y);
}

@compute @workgroup_size(8, 8) fn grow(@builtin(global_invocation_id) id: vec3u) {
  let R = U.ring[RING];
  let n = i32(R.w);
  if (i32(id.x) >= n || i32(id.y) >= n) { return; }
  let cell = vec2i(floor(U.cam.xy / R.x)) + vec2i(id.xy) - n / 2;
  let r = pcg(cell);
  let p = (vec2f(cell) + 0.1 + 0.8 * r.xy) * R.x;
  let d2 = p - U.cam.xy;
  if (dot(d2, d2) > R.z * R.z) { return; }
  let tf = (p - U.win.xy) / U.win.z;
  let nt = i32(U.win.w);
  let ti = vec2i(floor(tf));
  if (any(ti < vec2i(0)) || any(ti >= vec2i(nt))) { return; }
  let C = U.tiles[(ti.y * nt + ti.x) * 2];
  let H = U.tiles[(ti.y * nt + ti.x) * 2 + 1];
  if (C.x < 0.0 || H.x < 0.0 || C.w < 0.0) { return; }
  let q = (tf - floor(tf)) * U.win.z;
  let hc = vec2f(H.y + q.x * H.w, H.z - q.y * H.w);
  let hi = vec2i(floor(hc)); let hf = hc - floor(hc); let hl = i32(H.x);
  let z = mix(mix(hLoad(hl, hi), hLoad(hl, hi + vec2i(1, 0)), hf.x), mix(hLoad(hl, hi + vec2i(0, 1)), hLoad(hl, hi + vec2i(1, 1)), hf.x), hf.y);
  let rel = vec3f(d2, z - U.cam.z);
  let dist = length(rel);
  // neighbouring rings hand over tuft by tuft, in the order of each one's own random number
  let lo = R.y * (0.75 + 0.25 * r.z); let hiR = R.z * (0.75 + 0.25 * r.z);
  if (dist > hiR || (R.y > 0.0 && dist < lo)) { return; }
  for (var k = 0; k < 6; k++) { if (dot(U.planes[k].xyz, rel) + U.planes[k].w < -0.6) { return; } }
  let uv = vec2f(C.y + q.x * C.w, C.z - q.y * C.w) / 260.0;
  var m = textureSampleLevel(mPages, smp, uv, i32(C.x), 0.0);
  if (G.pv.w > 0.5) { m = vec4f(m.rg * textureSampleLevel(pMap, smp, vec2f(p.x + G.pv.x, G.pv.x - p.y) / (2.0 * G.pv.x), 0.0).r, m.ba); }   // paved.png: soil taken for asphalt
  let ph = textureSampleLevel(cPages, smp, uv, i32(C.x), 1.0);
  if (m.r + m.g > 0.3 || textureSampleLevel(cPages, smp, uv, i32(C.x), 2.0).a > 0.12) { return; }
  if (G.wi.w > 0.5 && textureSampleLevel(wNhd, smp, vec2f(p.x + G.wi.x, G.wi.x - p.y) / (2.0 * G.wi.x), 0.0).r > select(0.15, 0.48, G.wi.w > 1.5)) { return; }   // mapped water the photo misses
  for (var k = 0; k < i32(G.n.x); k++) {
    let W = G.rw[k]; let v = p - W.a.xy; let u = dot(v, W.a.zw);
    if (u > -1.0 && u < W.b.x + 1.0 && abs(v.x * W.a.w - v.y * W.a.z) < W.b.y + 0.4) { return; }
  }
  var o = max(ph.rgb, vec3f(0.002));
  let lum = dot(o, vec3f(0.3, 0.59, 0.11));
  o.b = min(o.b, o.g * 0.86); o.g = max(o.g, 0.5 * (o.r + o.b)); o *= lum / dot(o, vec3f(0.3, 0.59, 0.11));
  let green = smoothstep(0.98, 1.16, o.g / o.r);
  let wo = saturate(1.0 - m.r - m.g - m.b - m.a);
  // where it grows: everywhere on grass, thin on a forest floor, scattered bunches on open soil (none on pale bare sand)
  let patchN = vnoise(p * 0.45); let slow = vnoise(p * 0.09 + 40.0);
  let bunch = smoothstep(0.55, 0.8, patchN) * smoothstep(0.42, 0.2, lum);
  let dens = m.b * (0.72 + 0.28 * smoothstep(0.15, 0.5, patchN)) + m.a * 0.25 * bunch + wo * 0.22 * bunch;
  if (r.w > dens) { return; }
  // how tall: green even turf is kept short, straw and mixed grass is left to grow
  let wild = mix(1.0, 0.35, green * m.b);
  var h = (0.10 + 0.20 * wild * (0.4 + 0.6 * slow)) * (0.65 + 0.7 * fract(r.w * 57.0)) * (0.8 + 0.4 * patchN);
  h *= (1.0 - smoothstep(0.55, 1.0, dist / U.ring[2].z)) * U.hs.z;
  if (h < 0.02) { return; }
  let at = atomicAdd(&args[RING * 4u + 1u], 1u);
  if (at >= CAP) { atomicSub(&args[RING * 4u + 1u], 1u); return; }
  var t: Tuft;
  t.p = vec4f(rel, h);
  t.c = vec4f(o, f32(RING) + 0.98 * r.z);
  tufts[FIRST + at] = t;
}
//---DRAW
struct Tuft { p: vec4f, c: vec4f };
@group(1) @binding(0) var<storage, read> tufts: array<Tuft>;
struct VO { @builtin(position) pos: vec4f, @location(0) c: vec3f };

fn gh(a: f32, b: f32) -> f32 { return fract(sin(a * 91.7 + b * 47.3) * 4375.85); }

@vertex fn vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> VO {
  let T = tufts[ii];
  let ring = floor(T.c.w); let rnd = fract(T.c.w) / 0.98;
  // near tufts: 9 vertices a blade (a bent strip and a tip); farther: one triangle a blade
  let nv = select(3u, 9u, ring < 0.5);
  let blade = f32(vi / nv); let k = vi % nv;
  var t = 0.0; var side = 0.0;
  if (nv == 3u) { t = select(0.0, 1.0, k == 2u); side = array<f32, 3>(-1.0, 1.0, 0.0)[k]; }
  else {
    t = array<f32, 9>(0.0, 0.0, 0.55, 0.0, 0.55, 0.55, 0.55, 0.55, 1.0)[k];
    side = array<f32, 9>(-1.0, 1.0, 1.0, -1.0, 1.0, -1.0, -1.0, 1.0, 0.0)[k];
  }
  let a = (rnd * 7.0 + blade * 0.77) * 6.2832;
  let g1 = gh(rnd, blade); let g2 = gh(blade, rnd + 0.3);
  let spread = array<f32, 3>(0.07, 0.16, 0.38)[u32(ring)];
  let h = T.p.w * (0.55 + 0.6 * g1) * (1.0 - 0.97 * smoothstep(0.1, 0.55, F.season[2].x));   // under the snow
  let dist = length(T.p.xyz);
  let dir = vec2f(cos(a), sin(a));
  // a blade is at least a pixel wide, or it flickers
  let px = dist * 2.0 * F.tanHalfFovY / F.viewport.y;
  let w = max(array<f32, 3>(0.0035, 0.006, 0.012)[u32(ring)], px * 0.6) * (1.0 - 0.35 * t);
  let wind = 0.05 * sin(F.time * 1.9 + dot(T.p.xy + F.camPos.xy, vec2f(0.7, 0.5))) + 0.03 * sin(F.time * 4.3 + a);
  let lean = (0.15 + 0.55 * g2) * h;
  // the strip turns part of the way to the viewer, so no blade is seen edge on
  let toV = normalize(vec2f(-T.p.y, T.p.x) + 1e-4);
  let ac = normalize(mix(vec2f(-dir.y, dir.x), toV * select(-1.0, 1.0, dot(vec2f(-dir.y, dir.x), toV) > 0.0), 0.6));
  let root = dir * spread * sqrt(g2);
  let xy = root + ac * side * w + dir * lean * t * t + vec2f(0.8, 0.6) * wind * h * t * t * 3.0;
  let rel = T.p.xyz + vec3f(xy, h * t * (1.0 - 0.12 * t) - 0.02);
  var o: VO;
  o.pos = F.viewProj * vec4f(rel, 1.0);
  let world = F.camPos + rel;
  // lit as the ground under it (upright on average), darker at the root, a little through the blade against the sun
  let sh = shadowAt1(F.camPos + T.p.xyz + vec3f(0.0, 0.0, 0.1), vec3f(0.0, 0.0, 1.0));
  let far = smoothstep(0.12, 0.8, dist / 90.0);   // less contrast with distance, or thin blades glitter
  let tone = mix(mix(0.5, 1.32, t), 1.0, far) * mix(0.82 + 0.36 * gh(blade + 3.0, rnd), 1.0, 0.7 * far);
  let hue = mix(vec3f(0.95, 1.05, 0.85), vec3f(1.14, 1.0, 0.82), gh(blade + 9.0, rnd + 0.7));
  let gc = T.c.rgb * seasonK(world.xy, T.c.rgb);
  let green = smoothstep(0.98, 1.16, gc.g / max(gc.r, 1e-4));
  let alb = gc * tone * hue * mix(vec3f(1.0), vec3f(0.95, 1.0, 0.78), green * (1.0 - far));
  let V = -normalize(rel);
  let E = sunLight(world.z);
  let back = pow(saturate(dot(-V, F.sunDir)), 3.0) * t * 0.6;
  o.c = alb * (E * sh * (max(F.sunDir.z, 0.0) * 0.96 + back) / PI + ambientFor(vec3f(0.0, 0.0, 1.0)) + lampLight(world, vec3f(0.0, 0.0, 1.0)) / PI);
  // shaded ground also gets its surroundings' light (world.wgsl)
  o.c += alb * (1.0 - sh) * (E * F.wx[3].w * max(F.sunDir.z, 0.0) / PI * 0.09 + dot(atmo.skyAmbient.rgb, vec3f(0.2126, 0.7152, 0.0722)) * vec3f(1.04, 1.0, 0.92) * 0.5);
  return o;
}
@fragment fn fs(i: VO) -> @location(0) vec4f { return vec4f(i.c, 1.0); }
