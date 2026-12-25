// Parked vehicles and boats (src/cars.ts, models tools/blender/vehicles). Prepended: frame, atmo_common, render_common.
// The map says what a place on the skin is: r car paint, g glass, b bright (rim, lamp, plate, stripe), 1 - a red lamp, the rest black trim.
@group(1) @binding(0) var skin: texture_2d_array<f32>;
@group(1) @binding(1) var skinSmp: sampler;

struct VI {
  @location(0) pos: vec3f, @location(1) nrm: vec4f, @location(2) uv: vec2f, @location(3) axle: f32,
  @location(4) ip: vec4f, @location(5) isz: vec4f, @location(6) icol: vec4f, @location(7) itl: vec4f,
};
struct VO {
  @builtin(position) pos: vec4f,
  @location(0) world: vec3f,
  @location(1) nrm: vec3f,
  @location(2) uv: vec2f,
  @location(3) local: vec3f,
  @location(4) @interpolate(flat) col: vec4f,
  @location(5) @interpolate(flat) kind: vec2u,
  @location(6) @interpolate(flat) dir: vec4f,      // its heading (sin, cos), slopes along and across
};

@vertex fn vs(v: VI) -> VO {
  var o: VO;
  let h = radians(v.ip.w);
  let f = vec2f(sin(h), cos(h));          // the vehicle's +y (front) in world x, y
  let r = vec2f(f.y, -f.x);               // its +x (right)
  // a wheel keeps its shape: only where it sits stretches with the body
  let wheel = v.nrm.w > 0.5;
  let y = select(v.pos.y * v.isz.x, v.axle * v.isz.x + (v.pos.y - v.axle) * v.isz.z, wheel);
  let lp = vec3f(v.pos.x * v.isz.y, y, v.pos.z * v.isz.z);
  var tilt = v.itl.xy;
  if (v.itl.z > 0.5) { let t = F.time + v.icol.w * 40.0; tilt = vec2f(0.007 * sin(t * 0.9), 0.018 * sin(t * 1.25 + 2.0)) * select(1.0, 0.10, v.isz.w > 11.5); }     // afloat
  let wxy = r * lp.x + f * lp.y - (f * tilt.x + r * tilt.y) * lp.z;
  let world = vec3f(v.ip.xy + wxy, v.ip.z + lp.z + dot(lp.yx, tilt));
  o.world = world;
  o.pos = F.viewProj * vec4f(world - F.camPos, 1.0);
  let n = normalize(vec3f(v.nrm.x / v.isz.y, v.nrm.y / v.isz.x, v.nrm.z / v.isz.z));
  o.nrm = vec3f(r * n.x + f * n.y - (f * tilt.x + r * tilt.y) * n.z, n.z + dot(n.yx, tilt));
  o.uv = v.uv; o.local = lp; o.col = v.icol; o.kind = vec2u(u32(v.isz.w), u32(wheel)); o.dir = vec4f(f, tilt);
  return o;
}

// the dark under a vehicle: a sheet on the ground that takes light away (the shadow maps only take the sun's)
struct CO { @builtin(position) pos: vec4f, @location(0) q: vec2f, @location(1) @interpolate(flat) half: vec2f, @location(2) @interpolate(flat) a: f32 };
const SIZE = array<vec2f, 8>(vec2f(4.85, 1.84), vec2f(4.12, 1.76), vec2f(4.75, 1.88), vec2f(5.85, 2.0), vec2f(5.15, 1.99), vec2f(7.6, 2.35), vec2f(13.6, 2.55), vec2f(11.0, 2.5));
@vertex fn vsUnder(@builtin(vertex_index) vi: u32, @location(4) ip: vec4f, @location(5) isz: vec4f, @location(7) itl: vec4f) -> CO {
  var o: CO;
  let c = array<vec2f, 6>(vec2f(-1, -1), vec2f(1, -1), vec2f(1, 1), vec2f(-1, -1), vec2f(1, 1), vec2f(-1, 1))[vi];
  let k = min(u32(isz.w), 7u);
  o.half = SIZE[k].yx * 0.5 * isz.yx; let p = c * (o.half + 0.7); o.q = p;
  let h = radians(ip.w); let f = vec2f(sin(h), cos(h)); let r = vec2f(f.y, -f.x);
  let w = vec3f(ip.xy + r * p.x + f * p.y, ip.z + dot(p.yx, itl.xy) + 0.03) - F.camPos;
  let d = length(w); o.a = 1.0 - smoothstep(120.0, 220.0, d);
  o.pos = F.viewProj * vec4f(w * (1.0 - 0.10 / max(d, 1.0)), 1.0);
  if (itl.z > 0.5 || o.a <= 0.0) { o.pos = vec4f(0.0, 0.0, -1.0, 1.0); }
  return o;
}
@fragment fn fsUnder(i: CO) -> @location(0) vec4f {
  let e = abs(i.q) - i.half + 0.25; let d = length(max(e, vec2f(0.0))) + min(max(e.x, e.y), 0.0);
  let s = saturate(1.0 - (d + 0.15) / 0.95);
  return vec4f(0.0, 0.0, 0.0, 0.86 * s * s * (3.0 - 2.0 * s) * i.a);
}

@fragment fn fs(i: VO) -> @location(0) vec4f {
  var m = textureSample(skin, skinSmp, i.uv, i.kind.x); m.a = 1.0 - m.a;
  let rel = F.camPos - i.world; let dist = length(rel); let V = rel / dist;
  var n = normalize(i.nrm);
  if (dot(n, V) < 0.0) { n = normalize(n - V * dot(n, V) * 1.02); }
  let sh = shadowAt(i.world, n);
  let car = i.kind.x < 8u;
  let col = pow(clamp(i.col.rgb, vec3f(0.0), vec3f(1.0)), vec3f(2.2));
  let snow = snowOn(i.world, n, 0.05 + dist * 0.001) * select(0.93, 0.8, i.kind.y == 1u);
  let trim = saturate(1.0 - m.r - m.g - m.b - m.a);
  // dust and road film toward the sills
  let low = select(0.0, smoothstep(0.75, 0.25, i.local.z), car);
  var alb = m.r * mix(col, vec3f(0.18, 0.165, 0.145), 0.22 * low) + m.b * vec3f(0.50, 0.49, 0.46) + m.a * select(vec3f(0.150, 0.048, 0.036), vec3f(0.36, 0.015, 0.012), car) + trim * mix(vec3f(0.018), vec3f(0.05, 0.047, 0.043), low) + m.g * vec3f(0.008);
  alb = mix(alb, vec3f(0.80, 0.82, 0.86), snow);
  // the ground close under it keeps the light of half the sky off the low parts
  let under = select(1.0, mix(0.32, 1.0, smoothstep(-0.05, 0.60, i.local.z + 0.35 * n.z)), car);
  var c = shade(alb, n, V, i.world, mix(mix(0.62, 0.34, m.r + m.b), 0.75, snow), 0.04, sh);
  c -= alb * ambientFor(n) * (1.0 - under);
  // clear coat, glass and lamp covers mirror what is round them: sky above, sunlit ground below, a dark line of trees and cars between
  let gloss = (m.r + m.g + 0.6 * m.b + select(0.1, 0.8, car) * m.a) * (1.0 - snow) + 0.10 * trim;
  if (gloss > 0.02) {
    let R = reflect(-V, n);
    let fr = (0.045 + 0.955 * pow(1.0 - saturate(dot(n, V)), 5.0)) * gloss;
    let sky = skyRadiance(normalize(vec3f(R.xy, max(R.z, 0.03))));
    let gnd = atmo.groundAmbient.rgb * 1.1;
    let hz = mix(gnd, sky, smoothstep(-0.02, 0.16, R.z)) * mix(1.0, 0.45, smoothstep(0.16, 0.03, abs(R.z)));
    c += hz * fr * mix(under, 1.0, 0.4) + sunLight(i.world.z) * sh * pow(saturate(dot(R, F.sunDir)), 900.0) * 9.0 * gloss * (fr + 0.02);
  }
  if (m.g > 0.05 && snow < 0.9) {
    // through the glass: seats and dash in the dark, and daylight where the look goes out of a window on the other side
    var ins = atmo.skyAmbient.rgb * 0.018;
    if (car && dist < 160.0) {
      let f = i.dir.xy; let d = vec3f(-V.x * f.y + V.y * f.x, -dot(V.xy, f), -V.z);        // the look, in the car's own axes
      let hw = array<f32, 8>(0.80, 0.76, 0.82, 0.88, 0.88, 1.0, 1.0, 1.15)[i.kind.x];
      let belt = array<f32, 8>(0.93, 0.93, 1.05, 1.19, 1.03, 1.5, 1.8, 1.6)[i.kind.x];
      let len = array<f32, 8>(1.3, 1.4, 1.7, 0.6, 2.0, 0.4, 0.4, 5.0)[i.kind.x];
      let p = i.local;
      let tx = select((sign(d.x) * hw - p.x) / d.x, 99.0, abs(d.x) < 1e-3); let tz = select((belt - 0.02 - p.z) / d.z, 99.0, d.z > -1e-3);
      let ty = select((select(-len, 0.9, d.y > 0.0) - p.y) / d.y, 99.0, abs(d.y) < 1e-3);
      let t = min(tx, max(ty, 0.05));
      if (t < tz) {
        let e = p + d * t;
        // pillars, and the backs of the seats
        let post = smoothstep(0.09, 0.05, abs(fract(e.y / 1.0 + 0.24) - 0.5)) * step(tx, ty); let seat = step(abs(abs(p.x + d.x * t * 0.5) - 0.37), 0.23) * step(p.z + d.z * t * 0.5, belt + 0.26) * step(abs(fract((p.y + d.y * t * 0.5) / 0.95) - 0.5), 0.16);
        let W = normalize(vec3f(-V.xy, max(-V.z, 0.03)));
        ins = mix(mix(atmo.groundAmbient.rgb * 0.8, skyRadiance(W) * 0.55, smoothstep(-0.05, 0.12, -V.z)) * 0.22, ins * 1.5, max(post, seat));
      } else {
        let e = p + d * tz;
        ins = (atmo.skyAmbient.rgb * 0.05 + sunLight(i.world.z) * sh * 0.004) * (0.6 + 0.8 * step(0.5, fract(e.y / 0.95)) * step(abs(abs(e.x) - 0.37), 0.24));
      }
    }
    c += ins * m.g * (1.0 - snow);
  }
  return vec4f(max(c, vec3f(0.0)), 1.0);
}
