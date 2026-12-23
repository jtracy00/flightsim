// Towers, masts, poles (src/obstacles.ts). Prepended: frame, atmo_common, render_common.

struct VI { @location(0) pos: vec3f, @location(1) nrm: vec3f, @location(2) col: vec3f };
struct VO { @builtin(position) pos: vec4f, @location(0) world: vec3f, @location(1) nrm: vec3f, @location(2) col: vec3f };

@vertex fn vs(v: VI) -> VO {
  var o: VO;
  o.world = v.pos;
  o.pos = F.viewProj * vec4f(v.pos - F.camPos, 1.0);
  o.nrm = v.nrm;
  o.col = v.col;
  return o;
}

@fragment fn fs(i: VO) -> @location(0) vec4f {
  let V = normalize(F.camPos - i.world);
  var n = normalize(i.nrm);
  if (dot(n, V) < 0.0) { n = -n; }
  // galvanised steel and painted bands: semi-glossy
  return vec4f(shade(i.col, n, V, i.world, 0.45, 0.08, shadowAt(i.world, n)), 1.0);
}

// ---- obstruction lights: camera-facing glows, at least ~3 px so a lit tower reads from far away
struct LO { @builtin(position) pos: vec4f, @location(0) uv: vec2f, @location(1) @interpolate(flat) c: vec3f };

@vertex fn vsLight(@builtin(vertex_index) vi: u32, @location(0) l: vec4f) -> LO {
  var o: LO;
  let corner = array<vec2f, 6>(vec2f(-1, -1), vec2f(1, -1), vec2f(1, 1), vec2f(-1, -1), vec2f(1, 1), vec2f(-1, 1))[vi];
  let d = distance(l.xyz, F.camPos);
  let pxM = 2.0 * d * F.tanHalfFovY / F.viewport.y;           // metres per pixel at the light
  let kind = i32(round(l.w));
  // L-810 steady red (0), L-864 flashing red 30/min (1), L-865 medium white strobe 40/min (2); the flash phase
  // varies by position so a field of towers doesn't blink in step
  let ph = fract(F.time * select(0.5, 0.6667, kind == 2) + fract(l.x * 0.0137 + l.y * 0.0071));
  var on = 1.0;
  // radiance relative to a sunlit white surface (the scene's units), with a floor for dusk and night
  let white = max(dot(sunLight(l.z), vec3f(0.333)) / PI, 0.02 * dot(ambientFor(vec3f(0.0, 0.0, 1.0)), vec3f(0.333)) + 1e-4);
  var c = vec3f(1.0, 0.06, 0.02) * 3.0 * white;
  if (kind == 1) { on = smoothstep(0.0, 0.05, ph) * (1.0 - smoothstep(0.35, 0.45, ph)); }
  if (kind == 2) { on = select(0.0, 1.0, ph < 0.06); c = vec3f(1.0, 0.98, 0.95) * 40.0 * white; }
  let r = max(0.35, pxM * 3.0);
  // by day a red light is a small spot; the brightness keeps an apparent size from the distance
  let world = l.xyz + (F.camRight * corner.x + F.camUp * corner.y) * r;
  o.pos = F.viewProj * vec4f(world - F.camPos, 1.0);
  o.uv = corner;
  o.c = c * on * min(1.0, 0.35 / r * 4.0);
  return o;
}

@fragment fn fsLight(i: LO) -> @location(0) vec4f {
  let q = dot(i.uv, i.uv);
  if (q > 1.0) { discard; }
  let g = exp(-q * 4.0);
  return vec4f(i.c * g, 0.0);
}

// ---- conductors: camera-facing ribbons at least ~0.8 px wide; thinner than a pixel they fade by coverage
// (alpha blended), so a wire reads as a hairline at any distance instead of breaking up
struct WO { @builtin(position) pos: vec4f, @location(0) world: vec3f, @location(1) cov: f32, @location(2) side: f32 };

@vertex fn vsWire(@builtin(vertex_index) vi: u32, @location(0) a: vec4f, @location(1) b: vec4f) -> WO {
  var o: WO;
  let q = array<vec2f, 6>(vec2f(0, -1), vec2f(1, -1), vec2f(1, 1), vec2f(0, -1), vec2f(1, 1), vec2f(0, 1))[vi];
  let p = mix(a.xyz, b.xyz, q.x);
  let d = normalize(b.xyz - a.xyz);
  let toCam = normalize(F.camPos - p);
  let side = normalize(cross(d, toCam));
  let pxM = 2.0 * distance(p, F.camPos) * F.tanHalfFovY / F.viewport.y;
  let w = max(a.w, 0.8 * pxM);
  o.world = p + side * w * q.y;
  o.pos = F.viewProj * vec4f(o.world - F.camPos, 1.0);
  let D = distance(p, F.camPos);
  o.cov = max(saturate(a.w / w), mix(0.4, 0.06, smoothstep(100.0, 1200.0, D))) * smoothstep(3000.0, 1200.0, D);   // the eye finds a wire long after it is a pixel wide
  o.side = q.y;
  return o;
}

@fragment fn fsWire(i: WO) -> @location(0) vec4f {
  let V = normalize(F.camPos - i.world);
  // weathered aluminium conductor: dull grey, a little sun glint
  let c = shade(vec3f(0.3, 0.3, 0.3), normalize(vec3f(0.0, 0.0, 1.0) + V * 0.5), V, i.world, 0.5, 0.1, 1.0);
  return vec4f(c, i.cov);
}
