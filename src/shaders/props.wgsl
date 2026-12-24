// Airfield and street fixtures, parked aircraft (src/props.ts, models tools/blender/airfield). Prepended: frame, atmo_common, render_common.
struct VI {
  @location(0) pos: vec3f, @location(1) nrm: vec4f, @location(2) col: vec4f,
  @location(4) ip: vec4f, @location(5) isz: vec4f,        // place, heading; stretch upward, seed, sock (0/1), underside dark (0/1)
};
struct VO {
  @builtin(position) pos: vec4f,
  @location(0) world: vec3f,
  @location(1) nrm: vec3f,
  @location(2) col: vec4f,
  @location(3) z: f32,
  @location(4) @interpolate(flat) under: f32,
  @location(5) local: vec3f,
  @location(6) @interpolate(flat) seed: f32,
};
@vertex fn vs(v: VI) -> VO {
  var o: VO;
  var h = radians(v.ip.w); var p = v.pos; var n = v.nrm.xyz;
  if (v.isz.z > 0.5) {                     // a wind cone: its mouth to the wind, stiff in 15 kt and hanging in a calm
    let w = F.wx[4].xy; let sp = length(w);
    if (sp > 0.3) { h = atan2(w.x, w.y); }
    h += 0.10 * sin(F.time * 0.7 + v.isz.y * 9.0) + 0.05 * sin(F.time * 1.9);
    let s = v.nrm.w; let droop = mix(1.35, 0.06, smoothstep(0.5, 7.7, sp)) + 0.05 * sin(F.time * 3.1);
    if (s > 0.0) {
      let l = p.y - 0.15; let a = droop * (0.35 + 0.65 * s); let q = p.z - 4.95;
      p = vec3f(p.x + 0.10 * s * s * sin(F.time * 4.3 - s * 5.0), 0.15 + l * cos(a) + q * sin(a), 4.95 - l * sin(a) + q * cos(a));
      n = vec3f(n.x, n.y * cos(a) + n.z * sin(a), n.z * cos(a) - n.y * sin(a));
    }
  }
  p.z *= v.isz.x;
  let f = vec2f(sin(h), cos(h)); let r = vec2f(f.y, -f.x);
  let w = vec3f(v.ip.xy + r * p.x + f * p.y, v.ip.z + p.z);
  o.world = w; o.pos = F.viewProj * vec4f(w - F.camPos, 1.0);
  o.nrm = vec3f(r * n.x + f * n.y, n.z); o.col = v.col; o.z = p.z; o.under = v.isz.w; o.local = p; o.seed = v.isz.y;
  return o;
}
@fragment fn fs(i: VO) -> @location(0) vec4f {
  let rel = F.camPos - i.world; let dist = length(rel); let V = rel / dist;
  var n = normalize(i.nrm);
  if (dot(n, V) < 0.0) { n = normalize(n - V * dot(n, V) * 1.02); }
  let sh = shadowAt(i.world, n);
  var paint = i.col;
  if (i.under > 1.1 && i.under < 1.5) {       // a light aircraft: windows, and a stripe and fin in a colour of its own
    let p = i.local; let k = u32(i.seed * 5.99);
    let own = array<vec3f, 6>(vec3f(0.55, 0.10, 0.12), vec3f(0.10, 0.20, 0.45), vec3f(0.12, 0.30, 0.20), vec3f(0.80, 0.80, 0.78), vec3f(0.62, 0.42, 0.10), vec3f(0.20, 0.21, 0.24))[k];
    let hull = abs(p.x) < 0.60 && p.y < 3.02 && p.y > -4.9 && paint.r > 0.85;
    let e = max(fwidth(p.z), 0.004);
    if (paint.r > 2.0 * paint.g) { paint = vec4f(own, paint.a); }
    if (hull && p.z > 0.62 && p.z < 2.12) {
      let mid = 1.24 + 0.05 * p.y; let s = smoothstep(e, -e, abs(p.z - mid) - 0.075) + smoothstep(e, -e, abs(p.z - mid + 0.13) - 0.02);
      paint = vec4f(mix(paint.rgb, own, saturate(s) * step(0.35, abs(p.x) + 0.35 * step(p.y, -1.5))), paint.a);
      // side windows between their posts, windscreen raked back, a small one behind
      let post = min(abs(p.y - 0.62), abs(p.y + 0.42)); let sill = 1.56 + 0.06 * max(-p.y - 0.6, 0.0);
      let side = p.y < 1.45 - (p.z - 1.56) * 0.9 && p.y > -1.45 + (p.z - 1.56) * 0.7 && post > 0.04 && abs(p.x) > 0.36;
      let screen = p.y > 0.95 && p.y < 1.74 && p.z > 1.60 && abs(p.x) < 0.50;
      if ((side && p.z > sill && p.z < 2.03) || screen) { paint = vec4f(0.05, 0.06, 0.07, 1.0); }
    }
  }
  let snow = snowOn(i.world, n, 0.05 + dist * 0.001) * 0.93;
  let gloss = paint.a * (1.0 - snow);
  let alb = mix(pow(paint.rgb, vec3f(2.2)), vec3f(0.80, 0.82, 0.86), snow);
  // under an aircraft the ground lies in its own shade and gives little back
  let ao = select(1.0, mix(0.45, 1.0, smoothstep(-0.9, 0.3, n.z)), i.under > 0.5 && i.z < 3.0);
  var c = shade(alb, n, V, i.world, mix(0.75, 0.3, gloss), 0.04, sh);
  c -= alb * ambientFor(n) * (1.0 - ao);
  if (gloss > 0.2) {
    let R = reflect(-V, n);
    let fr = (0.04 + 0.96 * pow(1.0 - saturate(dot(n, V)), 5.0)) * smoothstep(0.2, 0.8, gloss);
    let hz = mix(atmo.groundAmbient.rgb * 1.1, skyRadiance(normalize(vec3f(R.xy, max(R.z, 0.03)))), smoothstep(-0.02, 0.16, R.z));
    c += hz * fr * ao;
  }
  return vec4f(max(c, vec3f(0.0)), 1.0);
}

// the dark under an aircraft or a truck, as under the cars
struct CO { @builtin(position) pos: vec4f, @location(0) q: vec2f, @location(1) @interpolate(flat) half: vec2f, @location(2) @interpolate(flat) a: f32 };
@vertex fn vsUnder(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32, @location(4) ip: vec4f, @location(5) isz: vec4f) -> CO {
  var o: CO;
  let c = array<vec2f, 6>(vec2f(-1, -1), vec2f(1, -1), vec2f(1, 1), vec2f(-1, -1), vec2f(1, 1), vec2f(-1, 1))[vi];
  let jet = isz.w < 1.5; o.half = select(select(vec2f(0.9, 1.8), vec2f(1.15, 5.0), isz.w > 2.5), vec2f(1.0, 6.0), jet);
  let p = c * (o.half + select(0.7, 1.6, jet)); o.q = p / select(1.0, 2.2, jet); o.half /= select(1.0, 2.2, jet);
  let h = radians(ip.w); let f = vec2f(sin(h), cos(h)); let r = vec2f(f.y, -f.x);
  let w = vec3f(ip.xy + r * p.x + f * (p.y + select(0.0, 0.5, jet)), ip.z + 0.03) - F.camPos;
  let d = length(w); o.a = (1.0 - smoothstep(250.0, 420.0, d)) * select(1.0, 0.62, jet);
  o.pos = F.viewProj * vec4f(w * (1.0 - 0.10 / max(d, 1.0)), 1.0);
  return o;
}
@fragment fn fsUnder(i: CO) -> @location(0) vec4f {
  let e = abs(i.q) - i.half + 0.25; let d = length(max(e, vec2f(0.0))) + min(max(e.x, e.y), 0.0);
  let s = saturate(1.0 - (d + 0.15) / 0.95);
  return vec4f(0.0, 0.0, 0.0, 0.86 * s * s * (3.0 - 2.0 * s) * i.a);
}
