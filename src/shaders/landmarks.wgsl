// Landmarks (src/landmarks.ts, model tools/blender/liberty). Prepended: frame, atmo_common, render_common.
struct Mark { at: vec4f, lo: vec4f, size: vec4f };         // place; corner of its box, sin of the heading; its size, cos
@group(1) @binding(0) var<uniform> K: Mark;
struct VI { @location(0) p: vec4u, @location(1) nrm: vec4f, @location(2) col: vec4f };
struct VO {
  @builtin(position) pos: vec4f,
  @location(0) world: vec3f,
  @location(1) nrm: vec3f,
  @location(2) col: vec4f,                                  // paint, open sky
  @location(3) local: vec3f,
  @location(4) @interpolate(flat) what: u32,                // 0 copper 1 granite 2 concrete 3 gold 4 dark 5 paving 6 the fort's walls 7 glass
  @location(5) ln: vec3f,
};
@vertex fn vs(v: VI) -> VO {
  var o: VO;
  let f = vec2f(K.lo.w, K.size.w); let r = vec2f(f.y, -f.x);
  let p = K.lo.xyz + vec3f(v.p.xyz) / 65535.0 * K.size.xyz; let n = v.nrm.xyz;
  o.local = p; o.world = K.at.xyz + vec3f(r * p.x + f * p.y, p.z); o.pos = F.viewProj * vec4f(o.world - F.camPos, 1.0);
  o.ln = n; o.nrm = vec3f(r * n.x + f * n.y, n.z); o.col = vec4f(v.col.rgb, v.nrm.w); o.what = v.p.w;
  return o;
}
// joints of a coursed wall: along it, up; stones of size s, joints of half width j
fn stones(q: vec2f, s: vec2f, j: f32, fw: f32) -> vec2f {
  let row = floor(q.y / s.y); let u = q.x / s.x + 0.5 * (row % 2.0) + 0.3 * h21(vec2f(row, 1.7)); let id = floor(u);
  let e = min(min(fract(u), 1.0 - fract(u)) * s.x, min(fract(q.y / s.y), 1.0 - fract(q.y / s.y)) * s.y);
  return vec2f(1.0 - smoothstep(j, j + fw + 0.004, e), h21(vec2f(id, row)));
}
@fragment fn fs(i: VO) -> @location(0) vec4f {
  let rel = F.camPos - i.world; let dist = length(rel); let V = rel / dist;
  var n = normalize(i.nrm); if (dot(n, V) < 0.0) { n = normalize(n - V * dot(n, V) * 1.02); }
  let sh = shadowAt(i.world, n);
  let p = i.local; let fw = max(length(fwidth(p)), 1e-4); let ln = normalize(i.ln);
  var alb = pow(i.col.rgb, vec3f(2.2)); var rough = 0.8; var f0 = 0.04;
  let along = select(p.x, p.y, abs(ln.x) > abs(ln.y));
  switch i.what {
    case 0u: {                                             // patina: washed pale where rain runs, dark in the lee of folds, faint seams of the sheets
      let run = vn(vec2f(along * 1.7, p.z * 0.16)); let run2 = vn(vec2f(along * 6.0, p.z * 0.5)) - 0.5;
      alb *= 0.80 + 0.34 * run + 0.22 * run2 * oct(0.17, fw);
      alb = mix(alb, vec3f(0.060, 0.075, 0.062), 0.45 * smoothstep(0.62, 0.25, i.col.a) + 0.25 * smoothstep(0.1, -0.7, n.z) * run);
      let q = vec2f(along / 1.9 + 0.5 * floor(p.z / 1.5), p.z / 1.5); let e = min(abs(fract(q.x) - 0.5) * 1.9, abs(fract(q.y) - 0.5) * 1.5);
      alb *= 1.0 - 0.16 * (1.0 - smoothstep(0.012, 0.012 + fw, e)) * oct(0.12, fw);
      rough = 0.72;
    }
    case 1u, 2u, 6u: {
      let fort = i.what == 6u; let conc = i.what == 2u;
      if (abs(ln.z) < 0.6) {
        // the fort's walls turn in many directions: measured along the wall itself
        let a = select(along, dot(p.xy, normalize(vec2f(-ln.y, ln.x) + vec2f(1e-5, 0.0))), fort);
        let s = stones(vec2f(a, p.z + 60.0), select(select(vec2f(1.25, 0.545), vec2f(2.4, 1.0), conc), vec2f(1.05, 0.40), fort), select(0.010, 0.016, fort), fw);
        let far = oct(0.5, fw);
        alb *= 1.0 + (select(0.14, 0.26, fort) * (s.y - 0.5)) * far; alb *= 1.0 - 0.30 * s.x * far;
        alb *= 0.90 + 0.20 * vn(vec2f(a * 0.8, p.z * 0.15));
      }
      alb *= 0.92 + 0.16 * vn(p.xy * 7.0 + p.z * 5.0) * oct(0.14, fw) + 0.03; rough = 0.88;
    }
    case 3u: { rough = 0.28; f0 = 0.0; }
    case 5u: {
      let g = abs(fract(p.xy / 1.5) - 0.5); alb *= 1.0 - 0.25 * smoothstep(0.5 - 0.008 - fw * 0.5, 0.5, max(g.x, g.y)) * oct(0.7, fw);
      alb *= 0.86 + 0.2 * vn(p.xy * 0.4) + 0.08 * h21(floor(p.xy / 1.5 + 0.5)) * oct(1.5, fw); rough = 0.9;
    }
    case 7u: { rough = 0.2; }
    default: {}
  }
  let rain = F.wx[2].z; let stone = i.what != 3u && i.what != 7u;
  if (stone) { alb *= mix(1.0, 0.66, rain * saturate(0.5 + 0.5 * n.z)); rough = mix(rough, 0.35, rain * saturate(n.z)); }
  let snow = snowOn(i.world, n, 0.05 + dist * 0.001) * 0.95 * smoothstep(0.3, 0.7, i.col.a);
  alb = mix(alb, vec3f(0.80, 0.82, 0.86), snow); rough = mix(rough, 0.8, snow);
  var c: vec3f;
  let sky = saturate(i.col.a);
  if (i.what == 3u) {                                      // gilding: a mirror more than a paint
    let R = reflect(-V, n); let tint = vec3f(1.0, 0.72, 0.30);
    let hz = mix(atmo.groundAmbient.rgb * 1.1, skyRadiance(normalize(vec3f(R.xy, max(R.z, 0.03)))), smoothstep(-0.05, 0.2, R.z));
    let glint = pow(max(dot(normalize(F.sunDir + V), n), 0.0), 60.0) * 2.2 * sh;
    c = mix(tint * (hz * 0.8 + sunLight(i.world.z) * (0.10 * max(dot(n, F.sunDir), 0.0) * sh + glint)) + tint * ambientFor(n) * 0.2, alb * ambientFor(n), snow);
  } else {
    c = shade(alb, n, V, i.world, rough, f0, sh); c -= alb * ambientFor(n) * (1.0 - sky);
  }
  let lit = F.wx[4].w;
  if (lit > 0.0) {                                         // floodlights on the fort's points throw up at her and the pedestal; the flame and the crown shine
    var e = vec3f(0.0);
    if (i.what != 5u && i.what != 6u) {
      for (var k = 0; k < 4; k++) {
        let q = vec3f(vec2f(select(-1.0, 1.0, (k & 1) == 1), select(-1.0, 1.0, k > 1)) * 31.0, -33.5) - p; let d2 = dot(q, q);
        e += vec3f(1.0, 0.95, 0.84) * max(dot(ln, q) / sqrt(d2), 0.0) * mix(4200.0, 15000.0, smoothstep(-6.0, 6.0, p.z)) / d2 * smoothstep(-36.0, -20.0, p.z);
      }
    }
    if (i.what == 3u) { e = vec3f(2.6, 1.9, 0.9); alb = vec3f(0.85, 0.55, 0.20); }
    c += alb / PI * e * lit * mix(0.45, 1.0, sky);
    if (i.what == 7u) { c += vec3f(1.0, 0.78, 0.45) * 0.45 * lit; }
  }
  return vec4f(max(c, vec3f(0.0)), 1.0);
}
