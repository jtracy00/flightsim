// Lamps after dark (src/night.ts). Each frame a compute pass goes over every lamp and every place a car can be, works out
// how bright each looks from here and writes the ones in view to a list; the scene pass draws one triangle for each.
//CULL
struct Sprite { p: vec3f, r: f32, c: vec3f, k: f32 };       // camera-relative; radius and brightness on the screen
struct Beam { p: vec3f, s: f32, c: vec3f, a: f32 };         // start of a car's light on the road; slope, colour, heading
struct Args { n: atomic<u32>, inst: u32, v0: u32, i0: u32, nb: atomic<u32>, instb: u32, v0b: u32, i0b: u32 };
@group(0) @binding(0) var<uniform> F: Frame;
@group(0) @binding(1) var<storage, read> L: array<vec2u>;     // 40 bytes a lamp: place, intensity; facing, beam, flash; colours front, back
@group(0) @binding(2) var<storage, read> C: array<vec4f>;     // 48 a car's place: start, metres along; end, length; speed, gap, seed, slot + lane / 100
@group(0) @binding(3) var<storage, read_write> S: array<Sprite>;
@group(0) @binding(4) var<storage, read_write> B: array<Beam>;
@group(0) @binding(5) var<storage, read_write> A: Args;

fn h21(q: vec2f) -> f32 { return fract(sin(dot(q, vec2f(127.1, 311.7))) * 43758.5453); }

// A point of light on the screen. What reaches the eye falls with the square of the distance; it is spread over about a pixel,
// and one too bright for that blooms: the disc grows with its brightness, as on film and in the eye. size: of the glass, m.
fn emit(world: vec3f, I: vec3f, size: f32) {
  let rel = world - F.camPos;
  let d2 = max(dot(rel, rel), 1.0);
  let d = sqrt(d2);
  let px = 2.0 * F.tanHalfFovY / F.viewport.y;                 // radians per pixel
  let s = max(F.viewport.y / 800.0, 0.8);
  // radius of the disc a faint one covers, pixels: its own size once that is more than a pixel
  let core = max(0.85 * s, size / (d * px));
  let flux = 0.85 * I / (d2 * px * px * 3.1416 * core * core);
  let m = max(flux.x, max(flux.y, flux.z)) * F.exposure;
  if (m < 0.012) { return; }
  let r = core + min(0.09 * log2(1.0 + m * 0.5) + 0.006 * sqrt(m), 1.6) * s;
  let q = F.viewProj * vec4f(rel, 1.0);
  let e = r * 2.6 * 2.0 / F.viewport;
  if (q.w <= 0.0 || abs(q.x) > q.w * (1.0 + e.x) || abs(q.y) > q.w * (1.0 + e.y)) { return; }
  let i = atomicAdd(&A.n, 3u) / 3u;
  if (i >= arrayLength(&S)) { return; }
  // pulled a little toward the eye: the ground under a far lamp is drawn coarser than it is
  let near = max(d * 0.992 - 1.0, d * 0.5) / d;
  S[i] = Sprite(rel * near, r * mix(1.5, 2.6, min(m / 6.0, 1.0)) * px * d * near, I / max(max(I.x, max(I.y, I.z)), 1e-6) * min(m, 4.0) / F.exposure, min(m / 6.0, 1.0));
}

fn blink(kind: f32, seed: f32) -> f32 {
  if (kind <= 0.0) { return 1.0; }
  if (kind < 2.0) {            // sequenced flashers: twice a second, the farthest first
    let t = fract(F.time * 2.0 - (kind - 1.0) * 0.5 - 0.02);
    return exp(-t * 26.0);
  }
  if (kind < 4.0) { let t = fract(F.time * 0.5 + seed); return smoothstep(0.0, 0.2, t) * (1.0 - smoothstep(0.45, 0.7, t)); }
  let t = fract(F.time * 1.05);     // the jet's anti-collision strobes: two flashes close together
  return exp(-t * 34.0) + exp(-abs(t - 0.16) * 60.0) * step(0.16, t);
}

@compute @workgroup_size(64) fn lamps(@builtin(global_invocation_id) id: vec3u) {
  let o = id.x * 5u;
  if (o + 4u >= arrayLength(&L)) { return; }
  let p = vec4f(bitcast<vec2f>(L[o]), bitcast<vec2f>(L[o + 1u]));
  if (p.w <= 0.0) { return; }
  let g = vec4f(bitcast<vec2f>(L[o + 2u]), bitcast<vec2f>(L[o + 3u]));
  let front = unpack4x8unorm(L[o + 4u].x); let back = unpack4x8unorm(L[o + 4u].y).rgb;
  let to = normalize(F.camPos - p.xyz);
  var c = front.rgb; var k = 1.0;
  if (g.z == 0.0) {
    // a street light throws its light down; from above one sees the rim of the head and the glass
    k = mix(0.045, 0.5, smoothstep(0.05, 0.5, -to.z));
  } else if (g.z > 1.0) {
    let a = dot(to.xy, g.xy) / max(length(to.xy), 0.05) * smoothstep(1.0, 0.75, to.z);
    c = select(back, front.rgb, a > 0.0);
    k = 0.10 + 0.90 * pow(abs(a), g.z);
    if (g.w > 0.0) { k *= step(0.0, a); }
  } else if (g.z < 0.0) {     // PAPI: white above its angle, red below
    let a = dot(to.xy, g.xy);
    let el = degrees(atan2(to.z, max(a, 1e-3)));
    c = mix(back, front.rgb, smoothstep(-0.05, 0.05, el + g.z));
    k = step(0.0, a) * smoothstep(0.80, 0.95, a / max(length(to.xy), 1e-3)) * smoothstep(12.0, 6.0, el);
  }
  k *= blink(g.w, fract(p.x * 0.013 + p.y * 0.007));
  // some flicker of the air on far lights
  let d = distance(F.camPos, p.xyz);
  k *= 1.0 + 0.22 * smoothstep(3000.0, 15000.0, d) * sin(F.time * (4.0 + 6.0 * fract(p.x * 0.37)) + p.y);
  emit(p.xyz, c * p.w * k * F.wx[4].w, select(0.03, 0.07, front.a > 0.0));
}

// ---- traffic: cars at a road's own spacing and speed, placed from the clock alone (each stretch of road shows those that
// are on it now, so a car passes from one stretch to the next without a break)
@compute @workgroup_size(64) fn cars(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x * 3u;
  if (i + 3u >= arrayLength(&C)) { return; }
  let a = C[i]; let b = C[i + 1u]; let k = C[i + 2u];
  if (b.w == -1.0) {                       // one with a body (src/traffic.ts), where it is
    if (a.w > 0.0) { carLamps(a.xyz, b.xy, b.z, k.y, step(0.45, k.x), a.w); }
    return;
  }
  if (b.w <= 0.0 || distance(a.xyz, F.camPos) > 9000.0) { return; }
  let run = F.time * k.x + k.z * 137.0;
  let slot = floor(k.w); let lane = fract(k.w) * 100.0;
  let n = ceil((a.w - run) / k.y) + slot - 1.0;
  let u = n * k.y + run + (h21(vec2f(n, k.z)) - 0.5) * 0.9 * k.y - a.w;   // up to a gap either way: slots cover both neighbours
  if (u < 0.0 || u >= b.w || h21(vec2f(n, k.z + 7.0)) >= 0.72) { return; }
  let g = b.xyz - a.xyz;
  let dir = normalize(g.xy); let right = vec2f(dir.y, -dir.x);
  let p = a.xyz + g * (u / b.w) + vec3f(right, 0.0) * lane;
  let bodies = C[arrayLength(&C) - 1u].x;                    // nearer than this they have bodies
  if (distance(p.xy, F.camPos.xy) < bodies * (0.86 + 0.14 * h21(vec2f(n, k.z + 11.0)))) { return; }
  carLamps(p, dir, g.z / length(g.xy), 2.1, step(0.45, h21(vec2f(n, k.z + 3.0))), 1.0);
}
// headlights, tail lamps and the light on the road ahead of one car; half: from its middle to its lamps
fn carLamps(p: vec3f, dir: vec2f, slope: f32, half: f32, cool: f32, on: f32) {
  let right = vec2f(dir.y, -dir.x);
  let to = F.camPos - p;
  let d = length(to);
  let f = dot(normalize(to.xy), dir);
  let front = f > 0.0;
  let low = smoothstep(0.75, 0.15, to.z / d);                  // the beams lie flat: little of them goes up
  let white = mix(vec3f(1.0, 0.80, 0.50), vec3f(0.86, 0.95, 1.0), cool);
  var c = white * (14.0 + 420.0 * pow(max(f, 0.0), 6.0) * low);
  if (!front) { c = vec3f(1.0, 0.04, 0.015) * (7.0 + 9.0 * abs(f)); }
  c *= F.wx[4].w * on;
  let q = p + vec3f(dir * select(-half, half, front), 0.72 + select(-half, half, front) * slope);
  if (d > 1500.0) { emit(q, c * 2.0, 0.08); return; }
  emit(q + vec3f(right * 0.68, 0.0), c, 0.08);
  emit(q - vec3f(right * 0.68, 0.0), c, 0.08);
  let clip = F.viewProj * vec4f(p - F.camPos, 1.0);
  if (abs(clip.x) > clip.w + 60.0 || abs(clip.y) > clip.w + 60.0) { return; }
  let j = atomicAdd(&A.nb, 6u) / 6u;
  if (j < arrayLength(&B)) { B[j] = Beam(p - F.camPos, slope, white * 0.03 * F.wx[4].w * on * smoothstep(1500.0, 900.0, d), atan2(dir.y, dir.x)); }
}
//DRAW
struct Sprite { p: vec3f, r: f32, c: vec3f, k: f32 };
struct Beam { p: vec3f, s: f32, c: vec3f, a: f32 };
@group(1) @binding(0) var<storage, read> S: array<Sprite>;
@group(1) @binding(1) var<storage, read> B: array<Beam>;
struct LO { @builtin(position) pos: vec4f, @location(0) uv: vec2f, @location(1) @interpolate(flat) c: vec4f };
const TRI = array<vec2f, 3>(vec2f(-1.7321, -1.0), vec2f(1.7321, -1.0), vec2f(0.0, 2.0));
const QUAD = array<vec2f, 6>(vec2f(-1, -1), vec2f(1, -1), vec2f(1, 1), vec2f(-1, -1), vec2f(1, 1), vec2f(-1, 1));
@vertex fn vsLamp(@builtin(vertex_index) vi: u32) -> LO {
  let s = S[vi / 3u]; let q = TRI[vi % 3u];
  return LO(F.viewProj * vec4f(s.p + (F.camRight * q.x + F.camUp * q.y) * s.r, 1.0), q * mix(1.5, 2.6, s.k), vec4f(s.c, s.k));      // a faint one has no glow to make room for
}
@fragment fn fsLamp(i: LO) -> @location(0) vec4f {
  let q = dot(i.uv, i.uv);
  if (q > 6.76) { discard; }
  let glow = 0.03 * i.c.a * pow(1.0 - q / 6.76, 2.0) / (1.0 + q * 1.5);
  return vec4f(i.c.rgb * (exp(-q * 2.6) + glow), 0.0);
}
// the light a car throws on the road ahead of it
@vertex fn vsBeam(@builtin(vertex_index) vi: u32) -> LO {
  let b = B[vi / 6u]; let c = QUAD[vi % 6u];
  let d = vec2f(cos(b.a), sin(b.a)); let u = 2.0 + 16.0 * (c.y + 1.0);
  let p = b.p + vec3f(d * u + vec2f(d.y, -d.x) * c.x * 5.0, b.s * u + 0.25);
  return LO(F.viewProj * vec4f(p * (1.0 - min(0.4 / max(length(p), 1.0), 0.05)), 1.0), vec2f(c.x, c.y * 0.5 + 0.5), vec4f(b.c, 0.0));
}
@fragment fn fsBeam(i: LO) -> @location(0) vec4f {
  let w = mix(0.35, 1.0, i.uv.y);
  let e = exp(-pow(i.uv.x / w * 1.7, 2.0)) * smoothstep(0.0, 0.10, i.uv.y) * pow(1.0 - i.uv.y, 1.4);
  return vec4f(i.c.rgb * e, 0.0);
}

//POOLS
// The light of the lamps on level ground, added up into maps round the camera: rgb, and the height of the lamps weighted by it.
struct PoolU { w: vec4f, t: vec4f };        // centre x, y, half side, reference height; metres per texel
@group(0) @binding(0) var<uniform> W: PoolU;
struct PL { @location(0) p: vec4f, @location(1) d: vec4f, @location(2) f: vec4f, @location(3) b: vec4f };
struct PO { @builtin(position) pos: vec4f, @location(0) q: vec2f, @location(1) @interpolate(flat) c: vec3f, @location(2) @interpolate(flat) h: vec2f };
@vertex fn vsPool(@builtin(vertex_index) vi: u32, v: PL) -> PO {
  let corner = array<vec2f, 6>(vec2f(-1, -1), vec2f(1, -1), vec2f(1, 1), vec2f(-1, -1), vec2f(1, 1), vec2f(-1, 1))[vi];
  let hl = v.f.a * 32.0 * 255.0 / 256.0;
  let flood = hl > 20.0;                    // the masts of an apron throw their light outward, one into the next
  let h = max(hl * select(1.0, 1.9, flood), 0.8 * W.t.x);             // coarser than the pool: the same light spread over a texel or two
  let R = 3.6 * h;
  var o: PO;
  let p = v.p.xy + corner * R;
  o.pos = vec4f((p - W.w.xy) / W.w.z, 0.0, 1.0);
  o.q = corner * R;
  o.c = v.f.rgb * v.p.w * select(1.0, 1.9, flood);
  o.h = vec2f(h, v.p.z - W.w.w);
  return o;
}
@fragment fn fsPool(i: PO) -> @location(0) vec4f {
  let h = i.h.x;
  let r2 = dot(i.q, i.q);
  let e = h / pow(r2 + h * h, 1.5) * pow(saturate(1.0 - r2 / (12.96 * h * h)), 2.0);
  let c = i.c * e;
  return vec4f(c, dot(c, vec3f(0.3333)) * i.h.y);
}
