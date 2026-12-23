// Rain and snow around the camera and lightning strokes (WORKPLAN Phase 16), drawn in the emissive pass over the finished
// scene: depth-tested, so the cockpit, roofs and hills stand in front. Every drop is a point of a box that repeats round
// the camera; it is stretched along its path past the eye during a shutter's time. Prepended: the scene prelude.
struct Precip {
  offset: vec4f,      // camera minus the fallen distance, wrapped per box (xyz of the 1x box); w: count of drops drawn
  vel: vec4f,         // drops' velocity past the camera, m/s; w: shutter, s
  kind: vec4f,        // x: 1 snow; y: box (m); z: amount 0-1; w: share of the light under the clouds
  bolt: vec4f,        // stroke: x, y (relative to the camera), top height over the camera, glow
  bolt2: vec4f,       // seed, ground height below the camera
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

@vertex fn vsDrop(@builtin(vertex_index) vi: u32, @builtin(instance_index) k: u32) -> PO {
  var o: PO;
  let q = array<vec2f, 6>(vec2f(-1, -1), vec2f(1, -1), vec2f(1, 1), vec2f(-1, -1), vec2f(1, 1), vec2f(-1, 1))[vi];
  let snow = P.kind.x > 0.5;
  // three boxes, each three times the last: near ones are few and long, far ones many and fine
  let ring = k % 3u; let B = P.kind.y * pow(2.6, f32(ring));
  let s = h33(k); let s2 = h33(k + 77777u);
  var p = fract(s - P.offset.xyz / B) * B - 0.5 * B;
  var vel = P.vel.xyz;
  if (snow) {
    // flakes drift about as they fall
    let ph = F.time * (0.8 + s2.x) + s2.y * 6.28;
    p += vec3f(sin(ph), cos(ph * 0.8 + s2.z * 6.0), 0.0) * 0.35;
  }
  let d = length(p);
  let pxM = 2.0 * d * F.tanHalfFovY / F.viewport.y;
  let sz = select(0.0011, 0.007 + 0.009 * s2.x, snow);
  let w = max(sz, 0.62 * pxM);
  // the streak, along the path past the eye
  var path = vel * P.vel.w;
  let pl = length(path);
  path *= min(pl, B * 0.35) / max(pl, 1e-4);
  let V = p / max(d, 1e-3);
  var ax = path * 0.5;
  var sd = cross(V, normalize(path + vec3f(1e-5, 0.0, 0.0)));
  let sl = length(sd);
  sd = select(F.camRight, sd / max(sl, 1e-4), sl > 0.05);
  let minL = w;
  let al = length(ax);
  if (al < minL) { ax = select(cross(sd, V), ax / max(al, 1e-4), al > 1e-3) * minL; }
  let wp = p + ax * q.y + sd * w * q.x;
  o.pos = F.viewProj * vec4f(wp, 1.0);
  o.uv = q;
  // nothing inside the cockpit; fades out toward the box's walls
  let fade = smoothstep(1.6, 3.2, d) * (1.0 - smoothstep(0.36, 0.5, d / B));
  var here = P.kind.z;
  if (F.wx[1].x > 0.0 && !snow) { here *= textureSampleLevel(cloudT, repSmp, (F.camPos.xy - F.wx[4].xy * F.time) / 49152.0, 0.0).g; }
  let under = 1.0 - smoothstep(F.wx[0].x - 60.0, F.wx[0].x + 120.0, wp.z + F.camPos.z - F.cascadeTexel.w);
  // a drop thinner than a pixel covers a share of it, and a long streak spends less time on each
  let smear = select(1.0, sqrt(clamp(0.6 / max(2.0 * al, 0.05), 0.12, 1.0)), al > minL);
  let cov = pow(saturate(sz / w), select(0.55, 0.8, snow));
  o.a = fade * under * cov * smear * select(0.27, 0.95, snow) * step(s2.z, here * 1.05);
  // a drop shows the sky behind and above it, upside down; a flake is white in whatever light there is
  let c = dot(V, F.sunDir);
  let E = sunLight(F.camPos.z) * P.kind.w;
  o.c = select(atmo.skyAmbient.rgb * 1.25 + skyRadiance(normalize(vec3f(V.xy, abs(V.z) + 0.15))) * 0.35 + E * 0.5 * pow(saturate(c), 12.0),
               atmo.skyAmbient.rgb * 1.35 + E * 0.16, snow);
  if (o.a < 0.004) { o.pos = vec4f(0.0, 0.0, -1.0, 1.0); }
  return o;
}
@fragment fn fsDrop(i: PO) -> @location(0) vec4f {
  var a = i.a * (1.0 - i.uv.x * i.uv.x);
  a *= select(1.0 - i.uv.y * i.uv.y * i.uv.y * i.uv.y, 1.0 - i.uv.y * i.uv.y, P.kind.x > 0.5);
  a = max(a, 0.0);          // samples past the quad's edge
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
@vertex fn vsBolt(@builtin(vertex_index) vi: u32, @builtin(instance_index) k: u32) -> BO {
  var o: BO;
  let br = k / SEG; let sg = k % SEG;
  let q = array<vec2f, 6>(vec2f(-1, 0), vec2f(1, 0), vec2f(1, 1), vec2f(-1, 0), vec2f(1, 1), vec2f(-1, 1))[vi];
  let H = P.bolt.z - P.bolt2.y;
  var a: array<vec3f, 2>;
  for (var e = 0; e < 2; e++) {
    let f = (f32(sg) + f32(e)) / f32(SEG);
    if (br == 0u) {
      a[e] = vec3f(P.bolt.xy + joint(f, P.bolt2.x, H * 0.38), P.bolt.z - f * H);
    } else {
      let h = h33(br * 31u + u32(P.bolt2.x) * 7u);
      let f0 = 0.10 + 0.6 * h.x; let len = 0.16 + 0.22 * h.y;
      let ang = h.z * 6.2832;
      let st = vec3f(P.bolt.xy + joint(f0, P.bolt2.x, H * 0.38), P.bolt.z - f0 * H);
      a[e] = st + vec3f(vec2f(cos(ang), sin(ang)) * f * len * H * 0.8 + joint(f, P.bolt2.x + f32(br) * 11.0, H * 0.13) - joint(0.0, P.bolt2.x + f32(br) * 11.0, H * 0.13), -f * len * H * 0.75);
    }
  }
  let p = mix(a[0], a[1], q.y);
  let d = length(p);
  let sd = normalize(cross(p / d, a[1] - a[0]));
  let pxM = 2.0 * d * F.tanHalfFovY / F.viewport.y;
  let wm = max(select(7.0, 4.0, br > 0u), pxM * select(3.2, 1.7, br > 0u));
  o.pos = F.viewProj * vec4f(p + sd * wm * q.x, 1.0);
  o.x = q.x;
  o.g = P.bolt.w * select(1.0, 0.35, br > 0u) * exp(-d / 30000.0);
  return o;
}
@fragment fn fsBolt(i: BO) -> @location(0) vec4f {
  let x = abs(i.x);
  let core = exp(-x * x * 60.0) * 6.0 + exp(-x * x * 7.0) * 0.35 * (1.0 - x);
  return vec4f(vec3f(0.78, 0.84, 1.0) * core * i.g, 0.0);
}
