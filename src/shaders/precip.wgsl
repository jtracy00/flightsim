// Rain and snow around the camera and lightning strokes (WORKPLAN Phase 16), drawn in the emissive pass over the finished
// scene: depth-tested, so the cockpit, roofs and hills stand in front. Every drop is a point of a box that repeats round
// the camera; it is stretched along its path past the eye during a shutter's time. Prepended: the scene prelude.
struct Precip {
  offset: vec4f,      // camera minus the fallen distance, wrapped per box (xyz of the 1x box); w: count of drops drawn
  vel: vec4f,         // drops' velocity past the camera, m/s; w: shutter, s
  kind: vec4f,        // x: 1 snow; y: box (m); z: amount 0-1; w: share of the light under the clouds
  bolt: vec4f,        // stroke: x, y (relative to the camera), top height over the camera, glow
  bolt2: vec4f,       // seed, ground height below the camera, the mean drop's fall (m/s)
  slope: vec4f,       // of the ground at the camera; z: the ground a stroke reaches
};
@group(1) @binding(0) var<uniform> P: Precip;
struct PO { @builtin(position) pos: vec4f, @location(0) uv: vec2f, @location(1) a: f32, @location(2) c: vec3f };

fn h33(n: u32) -> vec3f {
  var v = vec3u(n, n * 7u + 13u, n * 131u + 71u) * 1664525u + 1013904223u;
  v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y;
  v = v ^ (v >> vec3u(16u));
  v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y;
  return vec3f(v & vec3u(0xffffu)) / 65536.0;
}

// Rain by the numbers: sizes spread as Marshall and Palmer measured (many small, few large, larger in heavier rain), each
// falling at its own speed (Atlas: 4 m/s at 1 mm, 9 at 5 mm). A drop shows for its width over the length it smears in one
// exposure, a few parts in a hundred: rain is seen against the dark, hardly at all against the sky, as in the photos.
@vertex fn vsDrop(@builtin(vertex_index) vi: u32, @builtin(instance_index) k: u32) -> PO {
  var o: PO;
  let q = array<vec2f, 6>(vec2f(-1, -1), vec2f(1, -1), vec2f(1, 1), vec2f(-1, -1), vec2f(1, 1), vec2f(-1, 1))[vi];
  let snow = P.kind.x > 0.5;
  // three boxes, each 2.6 times the last: near ones are few and long, far ones many and fine
  let ring = min(k % 5u, 2u); let B = P.kind.y * pow(2.6, f32(ring));
  let s = h33(k); let s2 = h33(k + 77777u);
  let R = 50.0 * pow(max(P.kind.z, 0.05), 3.2);                 // mm an hour
  let D = clamp(0.7 - log(max(s2.x, 0.001)) * pow(R, 0.21) / 4.1, 0.7, 5.0);   // mm
  let own = select(9.65 - 10.3 * exp(-0.6 * D) - P.bolt2.z, (s2.y - 0.5) * 0.7, snow);     // faster or slower than the mean one, m/s
  var p = fract(s - P.offset.xyz / B - vec3f(0.0, 0.0, own * F.time / B)) * B - 0.5 * B;
  var vel = P.vel.xyz - vec3f(0.0, 0.0, own);
  if (snow) {
    // flakes rock and spiral as they fall
    let ph = F.time * (0.8 + s2.x) + s2.y * 6.28;
    p += vec3f(sin(ph), cos(ph * 0.8 + s2.z * 6.0), 0.3 * sin(ph * 1.7)) * 0.30;
  }
  let d = length(p);
  let pxM = 2.0 * d * F.tanHalfFovY / F.viewport.y;
  // (half widths) flakes are loose clumps of 3 to 10 mm; close to the lens they blur
  let sz = select(D * 0.0005, 0.0026 + 0.0052 * s2.x * s2.x, snow);
  let blur = select(0.0, 0.0022 * smoothstep(5.0, 1.5, d), snow);
  let w = max(sz + blur, select(0.55, 0.95, snow) * pxM);
  // the streak, along the path past the eye
  var path = vel * P.vel.w;
  let pl = length(path);
  path *= min(pl, B * 0.35) / max(pl, 1e-4);
  let V = p / max(d, 1e-3);
  var ax = path * 0.5;
  var sd = cross(V, normalize(path + vec3f(1e-5, 0.0, 0.0)));
  let sl = length(sd);
  sd = select(F.camRight, sd / max(sl, 1e-4), sl > 0.05);
  let al = length(ax);
  if (al < w) { ax = select(cross(sd, V), ax / max(al, 1e-4), al > 1e-3) * w; }
  let wp = p + ax * q.y + sd * w * q.x;
  o.pos = F.viewProj * vec4f(wp, 1.0);
  o.uv = q;
  // nothing inside the cockpit; fades out toward the box's walls
  let fade = smoothstep(1.2, 2.6, d) * (1.0 - smoothstep(0.36, 0.5, d / B));
  var here = P.kind.z;
  if (F.wx[1].x > 0.0 && !snow) { here *= textureSampleLevel(cloudT, repSmp, (F.camPos.xy - F.wx[4].xy * F.time) / 49152.0, 0.0).g; }
  let under = 1.0 - smoothstep(F.wx[0].x - 60.0, F.wx[0].x + 120.0, wp.z + F.camPos.z - F.cascadeTexel.w);
  let ground = step(P.bolt2.y + dot(P.slope.xy, wp.xy) + 0.02, wp.z);
  let smear = select(1.0, clamp(sqrt(0.11 / max(2.0 * al, 0.02)), 0.10, 1.0), al > w);
  let cov = saturate(sz / w);
  let a = select(0.30 * pow(cov, 0.62) * smear, 0.95 * pow(cov, 0.7) * mix(1.0, smear, 0.4), snow);
  o.a = fade * under * ground * a * step(s2.z, here * 1.05);
  // a drop shows the sky behind and above it, upside down; a flake is white in whatever light there is
  let c = dot(V, F.sunDir);
  let E = sunLight(F.camPos.z) * P.kind.w;
  let lamp = lampLight(F.camPos + p, vec3f(0.0, 0.0, 1.0));
  o.c = select(atmo.skyAmbient.rgb * 0.95 + skyRadiance(normalize(vec3f(V.xy, abs(V.z) + 0.15))) * 0.35 + E * 0.5 * pow(saturate(c), 12.0) + lamp * 0.03,
               atmo.skyAmbient.rgb * 1.35 + E * 0.16 + lamp * 0.12, snow);
  if (o.a < 0.003) { o.pos = vec4f(0.0, 0.0, -1.0, 1.0); }
  return o;
}
@fragment fn fsDrop(i: PO) -> @location(0) vec4f {
  var a = i.a;
  if (P.kind.x > 0.5) { a *= smoothstep(1.0, 0.15, dot(i.uv, i.uv)); }        // a flake has no edge
  else { let y = i.uv.y * i.uv.y; a *= (1.0 - i.uv.x * i.uv.x) * (1.0 - y * y); }
  a = max(a, 0.0);          // samples past the quad's edge
  return vec4f(i.c * a, a);
}

// ---- splashes: where a drop strikes, a crown of droplets stands up for a tenth of a second (one square each, near the eye)
struct SO { @builtin(position) pos: vec4f, @location(0) uv: vec2f, @location(1) @interpolate(flat) h: vec4f, @location(2) @interpolate(flat) c: vec3f };
@vertex fn vsSplash(@builtin(vertex_index) vi: u32, @builtin(instance_index) k: u32) -> SO {
  var o: SO;
  let q = array<vec2f, 6>(vec2f(-1, 0), vec2f(1, 0), vec2f(1, 1), vec2f(-1, 0), vec2f(1, 1), vec2f(-1, 1))[vi];
  let s = h33(k + 5000u); let t = F.time * (5.5 + 2.0 * s.z) + s.x * 11.0; let e = floor(t); let ph = t - e;
  let g = h33(k + 5000u + u32(i32(e) & 4095) * 8191u);
  let B = 26.0;
  let xy = (fract(g.xy - F.camPos.xy / B) - 0.5) * B;
  let d = length(xy); let D = 0.6 + 0.9 * g.z * g.z;
  let H = 0.034 * D * (0.35 + 0.65 * sin(ph * 2.6)); let W = 0.026 * D * (0.5 + 0.9 * ph);
  let z = P.bolt2.y + dot(P.slope.xy, xy);
  let right = normalize(vec3f(F.camRight.xy, 0.0));
  let wp = vec3f(xy, z) + right * q.x * W + vec3f(0.0, 0.0, q.y * H + 0.004);
  o.pos = F.viewProj * vec4f(wp * 0.995, 1.0);
  o.uv = q;
  let px = 2.0 * length(wp) * F.tanHalfFovY / F.viewport.y;
  let a = 0.34 * (1.0 - ph) * smoothstep(13.0, 6.0, d) * saturate(W / (1.2 * px)) * step(s.y, P.kind.z);
  o.h = vec4f(g, a);
  o.c = atmo.skyAmbient.rgb * 1.05 + lampLight(F.camPos + wp, vec3f(0.0, 0.0, 1.0)) * 0.07;
  if (a < 0.01) { o.pos = vec4f(0.0, 0.0, -1.0, 1.0); }
  return o;
}
@fragment fn fsSplash(i: SO) -> @location(0) vec4f {
  // a soft tuft and a few droplets thrown off it
  let x = i.uv.x; let y = i.uv.y;
  var a = exp(-x * x * mix(5.0, 9.0, y)) * (1.0 - y) * (1.0 - y);
  for (var k = 0; k < 3; k++) { let f = fract(i.h.xy * (3.7 + f32(k) * 5.3)); let r = (vec2f(x, y) - vec2f(f.x * 1.5 - 0.75, 0.35 + 0.5 * f.y)) * vec2f(5.0, 7.0); a += exp(-dot(r, r)) * 0.5; }
  a = saturate(a) * i.h.w;
  return vec4f(i.c * a, a);
}

// ---- lightning: a trunk of SEG pieces broken at ever smaller scales, and forks leaving it
const SEG = 40u;
fn joint(f: f32, seed: f32, wob: f32) -> vec2f {
  var s = vec2f(0.0); var a = 1.0; var g = 3.0;
  for (var o = 0; o < 5; o++) {
    let x = f * g; let i = floor(x); let r = fract(x);
    let h0 = h33(u32(i) + u32(seed) * 97u + u32(o) * 1013u).xy; let h1 = h33(u32(i) + 1u + u32(seed) * 97u + u32(o) * 1013u).xy;
    s += (mix(h0, h1, r) - 0.5) * a; a *= 0.5; g *= 2.1;
  }
  return s * wob;
}
struct BO { @builtin(position) pos: vec4f, @location(0) x: f32, @location(1) g: f32 };
// the trunk, forks reaching down and out from it, twigs off the forks (as in the NOAA photo, reference/sky/photos/lightning.jpg)
const FORKS = 9u;
fn trunk(f: f32, H: f32) -> vec3f { return vec3f(P.bolt.xy + joint(f, P.bolt2.x, H * 0.38), P.bolt.z - f * H); }
fn limb(k: u32, f: f32, H: f32, len: f32, drop: f32) -> vec3f {
  let h = h33(k * 31u + u32(P.bolt2.x) * 7u); let ang = h.z * 6.2832; let L = len * (0.5 + h.y) * H; let sd = P.bolt2.x + f32(k) * 11.0;
  let w = joint(f, sd, L * 0.42) - joint(0.0, sd, L * 0.42);
  return vec3f(vec2f(cos(ang), sin(ang)) * f * L * 0.75 + w, -f * L * drop * (0.35 + h.x) + (w.x + w.y) * 0.15);
}
fn boltAt(br: u32, f: f32, H: f32) -> vec3f {
  if (br == 0u) { return trunk(f, H); }
  let h = h33(br * 53u + u32(P.bolt2.x) * 13u);
  if (br <= FORKS) { return trunk(0.06 + 0.78 * (f32(br) - h.x) / f32(FORKS), H) + limb(br, f, H, 0.42 * (1.15 - 0.6 * f32(br) / f32(FORKS)), 1.0); }
  let pa = 1u + (br - FORKS - 1u) % FORKS;      // the fork this twig leaves
  let q = h33(pa * 53u + u32(P.bolt2.x) * 13u);
  return trunk(0.06 + 0.78 * (f32(pa) - q.x) / f32(FORKS), H) + limb(pa, 0.15 + 0.75 * h.y, H, 0.42 * (1.15 - 0.6 * f32(pa) / f32(FORKS)), 1.0) + limb(br, f, H, 0.12, 1.2);
}
@vertex fn vsBolt(@builtin(vertex_index) vi: u32, @builtin(instance_index) k: u32) -> BO {
  var o: BO;
  let br = k / SEG; let sg = k % SEG;
  let q = array<vec2f, 6>(vec2f(-1, 0), vec2f(1, 0), vec2f(1, 1), vec2f(-1, 0), vec2f(1, 1), vec2f(-1, 1))[vi];
  let H = P.bolt.z - P.slope.z;
  let f0 = f32(sg) / f32(SEG); let f1 = f32(sg + 1u) / f32(SEG);
  let a0 = boltAt(br, f0, H); let a1 = boltAt(br, f1, H);
  let p = mix(a0, a1, q.y); let d = length(p);
  let sd = normalize(cross(p / d, a1 - a0));
  let pxM = 2.0 * d * F.tanHalfFovY / F.viewport.y;
  // thick trunk, forks and twigs running out to a hair
  let rank = select(select(0.30, 0.55, br <= FORKS), 1.0, br == 0u); let taper = select(1.0 - 0.75 * mix(f0, f1, q.y), 1.0, br == 0u);
  let wm = max(26.0 * rank * taper, pxM * mix(2.2, 6.0, rank * taper));
  o.pos = F.viewProj * vec4f(p + sd * wm * q.x, 1.0);
  o.x = q.x;
  o.g = P.bolt.w * mix(0.16, 1.0, rank * taper) * exp(-d / 30000.0);
  return o;
}
@fragment fn fsBolt(i: BO) -> @location(0) vec4f {
  let x = abs(i.x);
  // a white-hot thread in a blue-violet glow
  let c = exp(-x * x * 70.0) * 6.0 * vec3f(1.0, 0.94, 0.90) + exp(-x * x * 6.0) * 0.22 * (1.0 - x) * vec3f(0.55, 0.68, 1.0);
  return vec4f(c * i.g, 0.0);
}
