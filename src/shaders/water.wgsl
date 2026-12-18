// Lake surface: a flat plane at the measured water level out to the horizon (the hydro-flattened DEM
// hides it under land). Port of WATER_HLSL: layered wind waves, calm and ruffled wind lanes, Fresnel
// reflection of the real sky (our sky-view LUT), sun glint. Prepended: frame, atmo_common, render_common.

struct Water { level: vec4f, tone: vec4f, centre: vec4f };
@group(1) @binding(0) var<uniform> W: Water;

struct VO { @builtin(position) pos: vec4f, @location(0) world: vec3f };

@vertex fn vs(@builtin(vertex_index) vi: u32) -> VO {
  const c = array<vec2f, 6>(vec2f(-1.0, -1.0), vec2f(1.0, -1.0), vec2f(1.0, 1.0), vec2f(-1.0, -1.0), vec2f(1.0, 1.0), vec2f(-1.0, 1.0));
  let world = vec3f(W.centre.xy + c[vi] * W.centre.z, W.level.x);
  var o: VO;
  o.pos = F.viewProj * vec4f(world - F.camPos, 1.0);
  o.world = world;
  return o;
}

fn waves(p: vec2f, rough: f32, fw: f32) -> f32 {
  let a = vec2f(p.x * 0.92 - p.y * 0.38, p.x * 0.38 + p.y * 0.92);
  var s = vn(a * vec2f(0.12, 0.35)) * 0.45 * saturate(1.0 - fw / 6.0);
  s += vn(a * vec2f(0.7, 2.0) + 3.1) * 0.3 * saturate(1.0 - fw / 1.2);
  s += vn(a * vec2f(2.6, 6.0) + 7.7) * 0.18 * saturate(1.0 - fw / 0.35);
  s += vn(p * 14.0 + 1.3) * 0.07 * saturate(1.0 - fw / 0.1);
  return s * rough;
}

@fragment fn fs(i: VO) -> @location(0) vec4f {
  let p = i.world.xy;
  let fw = max(length(fwidth(p)), 1e-4);
  let wa = vec2f(p.x * 0.92 - p.y * 0.38, p.x * 0.38 + p.y * 0.92);
  let lane = smoothstep(0.38, 0.68, fbm(wa * vec2f(0.004, 0.012) + 5.0));
  let rough = mix(0.35, 1.0, lane);
  let e = max(0.04, fw * 0.5);
  let h0 = waves(p, rough, fw);
  let hx = waves(p + vec2f(e, 0.0), rough, fw);
  let hy = waves(p + vec2f(0.0, e), rough, fw);
  let N = normalize(vec3f(-(hx - h0) / e * 0.22, -(hy - h0) / e * 0.22, 1.0));
  let V = normalize(F.camPos - i.world);
  var R = reflect(-V, N);
  let Rg = R;
  let cosT = saturate(dot(N, V));
  let Fr = 0.02 + 0.98 * pow(1.0 - cosT, 5.0);
  // unresolved waves still tilt the mirror: blur the reflection toward higher sky with distance
  let blur = saturate(fw / 2.0) * (0.15 + 0.25 * rough);
  R = normalize(vec3f(R.xy, max(R.z, 0.0) + blur));
  let sky = skyRadiance(R);
  let sh = shadowAt(i.world, vec3f(0.0, 0.0, 1.0));
  // Toksvig-style: wave slopes finer than a pixel widen the lobe instead of aliasing into streaks,
  // and the energy-normalised lobe dims as it widens (a soft sheen far away, not a mirror).
  let n0 = mix(900.0, 160.0, rough);
  let n = 1.0 / (1.0 / n0 + fw * 0.004 * rough + fw * 0.0015);
  let glint = pow(saturate(dot(Rg, F.sunDir)), n) * (n + 2.0) / (2.0 * PI) * 0.25;
  let E = sunLight(i.world.z);
  let body = W.tone.rgb * 0.38 * (0.9 + 0.2 * vn(p * 0.015)) * (1.0 - Fr);
  let diffuse = body / PI * E * max(F.sunDir.z, 0.0) * sh + body * atmo.skyAmbient.rgb;
  return vec4f(diffuse + (sky * W.tone.w + glint * E * sh) * Fr, 1.0);
}
