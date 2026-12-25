// The wake of a boat under way (src/boating.ts): a strip on the water behind it. Foam churned up by the propeller in the middle,
// breaking bow waves along the two arms of the V, the smooth swells between them only as light and dark. Prepended: frame, atmo_common, render_common.
struct WO { @builtin(position) pos: vec4f, @location(0) q: vec4f, @location(1) world: vec3f, @location(2) k: f32 };
@vertex fn vs(@location(0) p: vec4f, @location(1) q: vec4f) -> WO {
  let r = vec3f(p.xy, p.z + 0.12) - F.camPos; let d = length(r);
  return WO(F.viewProj * vec4f(r * (1.0 - min(0.25 / max(d, 1.0) + 0.0006, 0.05)), 1.0), q, p.xyz, p.w);
}
// (whole numbers: the sine of a place 8 km out has no digits left)
fn wh(q: vec2f) -> f32 { var h = bitcast<u32>(i32(q.x)) * 374761393u + bitcast<u32>(i32(q.y)) * 668265263u; h = (h ^ (h >> 13u)) * 1274126177u; return f32((h ^ (h >> 16u)) & 0xffffu) / 65535.0; }
fn wn(q: vec2f) -> f32 { let i = floor(q); let f = fract(q); let u = f * f * (3.0 - 2.0 * f);
  return mix(mix(wh(i), wh(i + vec2f(1, 0)), u.x), mix(wh(i + vec2f(0, 1)), wh(i + vec2f(1, 1)), u.x), u.y); }
@fragment fn fs(i: WO) -> @location(0) vec4f {
  let x = abs(i.q.x); let s = i.q.y; let W = i.q.z; let t = saturate(s / i.q.w);
  let px = max(length(fwidth(i.world.xy)), 0.02);
  let mid = W * (0.42 + 0.9 * t); let gone = exp(-max(s, 0.0) / (0.33 * i.q.w));
  let edge = W * 0.5 + max(s + W, 0.0) * 0.29;
  let arm = exp(-pow((x - edge) / (0.10 * W + 0.012 * max(s, 0.0) + px * 0.5), 2.0)) * min(1.0, 3.2 / W + 0.35) * exp(-max(s, 0.0) / (0.22 * i.q.w)) * 0.8;
  let churn = smoothstep(mid, mid * 0.35, x) * gone;
  var foam = 0.0;
  if (max(arm, churn) > 0.01) {          // (most of a strip is clear water: no noise is worked out there)
    // foam stays where it was made: its pattern hangs on the water, not on the boat
    var n = 0.5; var n2 = 0.5;
    if (px < 1.2) { n = mix(wn(i.world.xy * 1.6) * 0.6 + wn(i.world.xy * 4.7) * 0.4, 0.5, smoothstep(0.3, 1.2, px)); }
    if (px < 4.0) { n2 = mix(wn(i.world.xy * 0.45), 0.5, smoothstep(1.0, 4.0, px)); }
    foam = max(churn * smoothstep(0.30, 0.80, n * 0.8 + n2 * 0.3 + 0.55 * exp(-max(s, 0.0) / (3.0 * W)) - 0.22 * t), arm * smoothstep(0.42, 0.85, n2 * 0.55 + n * 0.6));
  }
  // swells: feathered along the arms, across between them
  let swellAt = exp(-pow((x - edge) / (1.4 * W + 0.05 * s), 2.0));
  if (foam < 0.004 && swellAt < 0.02) { discard; }
  let lam = 2.6 * W;
  let swell = sin((s * 0.8 + (x - edge) * 1.9) * 6.283 / lam) * swellAt * (1.0 - t) * smoothstep(0.0, 3.0 * W, s) * min(1.0, 5.0 / W) * smoothstep(2.0, 0.4, px / W * 2.0);      // (a ship is long and slow for its size: its swells are low)
  let light = atmo.skyAmbient.rgb + sunLight(i.world.z) * max(F.sunDir.z, 0.0) * 0.318;
  let end = smoothstep(1.0, 0.7, t) * i.k;
  let a = saturate(foam * 0.9) * end;
  let dark = max(-swell, 0.0) * 0.35 * end; let pale = max(swell, 0.0) * 0.05 * end;
  return vec4f(light * (0.72 * a + pale * (1.0 - a)), a + dark * (1.0 - a));
}
