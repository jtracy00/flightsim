// Parked vehicles (src/cars.ts). Prepended: frame, atmo_common, render_common.
// Instance: pos (x, y, ground z, heading deg from north), size (length, width, height scale, kind), colour (sRGB 0..1).

struct VI {
  @location(0) pos: vec3f, @location(1) nrm: vec3f, @location(2) part: f32,
  @location(3) ip: vec4f, @location(4) isz: vec4f, @location(5) icol: vec4f,
};
struct VO {
  @builtin(position) pos: vec4f,
  @location(0) world: vec3f,
  @location(1) nrm: vec3f,
  @location(2) @interpolate(flat) part: f32,
  @location(3) @interpolate(flat) col: vec3f,
  @location(4) local: vec3f,
};

@vertex fn vs(v: VI) -> VO {
  var o: VO;
  let h = radians(v.ip.w);
  let f = vec2f(sin(h), cos(h));          // the vehicle's +y (front) in world x, y
  let r = vec2f(f.y, -f.x);               // its +x (right)
  // wheels and lamps keep their size: only the body stretches with length and width
  let lp = vec3f(v.pos.x * v.isz.y, v.pos.y * v.isz.x, v.pos.z * v.isz.z);
  let wxy = r * lp.x + f * lp.y;
  let world = vec3f(v.ip.xy + wxy, v.ip.z + lp.z);
  o.world = world;
  o.pos = F.viewProj * vec4f(world - F.camPos, 1.0);
  let n = vec3f(r * v.nrm.x / v.isz.y + f * v.nrm.y / v.isz.x, v.nrm.z / v.isz.z);
  o.nrm = normalize(n);
  o.part = v.part;
  o.col = v.icol.rgb;
  o.local = lp;
  return o;
}

@fragment fn fs(i: VO) -> @location(0) vec4f {
  let V = normalize(F.camPos - i.world);
  var n = normalize(i.nrm);
  if (dot(n, V) < 0.0) { n = -n; }
  let sh = shadowAt(i.world, n);
  let p = i32(round(i.part));
  // body paint: the photo's roof colour (dehazed ortho, sRGB), a little more saturated than the averaged pixels
  var lin = pow(clamp(i.col, vec3f(0.0), vec3f(1.0)), vec3f(2.2));
  let l = dot(lin, vec3f(0.2126, 0.7152, 0.0722));
  lin = max(mix(vec3f(l), lin, 1.25), vec3f(0.004));
  var c = vec3f(0.0);
  if (p == 0) {
    // clear-coated paint: diffuse body + a sharp sky reflection
    c = shade(lin * 0.9, n, V, i.world, 0.35, 0.04, sh);
    let R = reflect(-V, n);
    let fr = 0.04 + 0.96 * pow(1.0 - saturate(dot(n, V)), 5.0);
    c += skyRadiance(normalize(vec3f(R.xy, max(R.z, 0.02)))) * fr * 0.8;
  } else if (p == 1) {
    // tinted glass: dark interior, strong reflection
    let R = reflect(-V, n);
    let fr = 0.06 + 0.94 * pow(1.0 - saturate(dot(n, V)), 5.0);
    c = shade(vec3f(0.012, 0.014, 0.016), n, V, i.world, 0.08, 0.06, sh) + skyRadiance(normalize(vec3f(R.xy, max(R.z, 0.02)))) * fr;
  } else if (p == 2) {
    c = shade(vec3f(0.025), n, V, i.world, 0.85, 0.03, sh);
  } else if (p == 3) {
    c = shade(vec3f(0.035, 0.036, 0.038), n, V, i.world, 0.6, 0.04, sh);
  } else {
    c = shade(vec3f(0.5, 0.48, 0.42), n, V, i.world, 0.2, 0.08, sh);
  }
  return vec4f(c, 1.0);
}
