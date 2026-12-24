// Timber piers (src/docks.ts, models tools/blender/docks). Prepended: frame, atmo_common, render_common.
// A vertex holds on to an edge of the deck and to its top or the water, so one bay fits every width and height unscaled.
struct VI {
  @location(0) pos: vec3f, @location(1) nrm: vec4f, @location(2) ext: vec4f,
  @location(3) a: vec4f, @location(4) b: vec4f, @location(5) c: vec4f,
};
struct VO {
  @builtin(position) pos: vec4f,
  @location(0) world: vec3f,
  @location(1) nrm: vec3f,
  @location(2) local: vec3f,                       // across, along (m from the bay's start), height over the water
  @location(3) ext: vec3f,                         // plank's shade, what it is (0 plank, 1 beam, 2 piling, 3 cut end), sky seen
  @location(4) @interpolate(flat) col: vec4f,
  @location(5) @interpolate(flat) dir: vec3f,
};

@vertex fn vs(v: VI) -> VO {
  var o: VO;
  let f = v.b.xy; let r = vec2f(f.y, -f.x);
  let pile = v.a.w <= 0.0;
  let kind = floor(v.b.w);                          // 0 timber, 2 concrete on piles, 3 a hull (src/docks.ts)
  let thick = select(1.0, 2.0, pile && kind > 1.5);
  let x = v.pos.x * thick + v.nrm.w * v.b.z * 0.5;
  let y = select(v.pos.y * v.a.w, v.pos.y * thick, pile);
  // a piling leans a little, each its own way
  var z = select(v.c.w, v.a.z, v.ext.x > 0.5) + v.pos.z;
  if (kind > 2.5 && v.pos.z < -0.1) { z = v.c.w - 0.4; }      // its sides go down into the water
  let up = z - v.c.w;
  let lean = select(vec2f(0.0), (fract(vec2f(v.b.w * 17.3, v.b.w * 41.9)) - 0.5) * 0.05 * up, pile && kind < 1.5);
  let world = vec3f(v.a.xy + r * x + f * y + lean, z);
  o.world = world;
  o.pos = F.viewProj * vec4f(world - F.camPos, 1.0);
  o.nrm = vec3f(r * v.nrm.x + f * v.nrm.y, v.nrm.z);
  o.local = vec3f(x, y, up);
  o.ext = vec3f(v.ext.y, v.ext.z * 3.0, v.ext.w);
  o.col = vec4f(v.c.rgb, v.b.w);
  o.dir = vec3f(f, v.a.z - v.c.w);
  return o;
}

@fragment fn fs(i: VO) -> @location(0) vec4f {
  let rel = F.camPos - i.world; let dist = length(rel); let V = rel / dist;
  var n = normalize(i.nrm);
  if (dot(n, V) < 0.0) { n = normalize(n - V * dot(n, V) * 1.02); }
  let sh = shadowAt(i.world, n);
  let fw = max(length(fwidth(i.local.xy)), 1e-4);
  let what = i32(round(i.ext.y));
  let kind = floor(i.col.w); let seed = fract(i.col.w);
  // the photo's colour of this deck, haze and all: pulled to the greys of weathered timber or new yellow pine it stands for
  let pl = dot(i.col.rgb, vec3f(0.3, 0.59, 0.11));
  var wood = mix(vec3f(pl), i.col.rgb, 0.9) * 0.80;
  var alb = wood; var rough = 0.85;
  if (kind > 1.5) {
    // concrete, poured in bays, stained; or a hull's steel, streaked with rust
    let hull = kind > 2.5;
    let base = mix(vec3f(pl), i.col.rgb, 0.8) * 0.85;
    alb = base * (0.86 + 0.20 * vn(i.world.xy * 0.33) + 0.10 * vn(i.world.xy * 1.9) * oct(0.5, fw) + 0.06 * vn(i.world.xy * 14.0) * oct(0.07, fw));
    if (n.z > 0.5 && hull) {
      let load = vn(i.world.xy * 0.22) * 0.6 + vn(i.world.xy * 0.9) * 0.4;        // what it carries: heaps, not slabs
      alb *= 0.55 + 0.8 * load;
    } else if (n.z > 0.5) {
      let g = abs(fract(i.local.y / 6.0) - 0.5);
      alb *= 1.0 - 0.35 * smoothstep(0.5 - 0.004 - fw * 0.4, 0.5, g) * oct(3.0, fw);
    } else {
      let run = vn(vec2f((i.world.x + i.world.y) * 2.6, i.local.z * 0.5));
      alb = select(base * (0.62 + 0.25 * run), mix(vec3f(0.060, 0.062, 0.066), vec3f(0.16, 0.075, 0.040), 0.55 * run), hull && what != 2);
    }
    let tide = smoothstep(0.75, 0.40, i.local.z);
    alb = mix(alb, vec3f(0.030, 0.033, 0.022), 0.85 * tide);
    rough = 0.88;
  } else if (what == 0) {
    // planks across: the near version is made of them, the next has them painted on until they are too fine to see
    let k = floor(i.local.y / 0.1465) + floor(seed * 911.0);
    let own = h21(vec2f(k, 3.7)) * 2.0 - 1.0;
    let far = oct(0.29, fw);
    let tone = select(own * far, i.ext.x, abs(i.ext.x) > 0.001);
    alb *= 1.0 + 0.20 * tone;
    alb = mix(alb, alb * vec3f(1.06, 0.97, 0.88), saturate(-tone));
    if (abs(i.ext.x) <= 0.001) { let g = abs(fract(i.local.y / 0.1465) - 0.5); alb *= 1.0 - 0.55 * smoothstep(0.5 - 0.02 - fw * 3.5, 0.5, g) * oct(0.30, fw); }
    let grain = vn(vec2f(i.local.x * 2.3 + k * 7.1, i.local.y * 90.0)) * 0.65 + vn(vec2f(i.local.x * 9.0 + k * 3.3, i.local.y * 260.0)) * 0.35;
    alb *= 1.0 + (grain - 0.5) * 0.34 * oct(0.03, fw);
    // worn pale down the middle where people walk, stained in patches
    alb *= 0.93 + 0.14 * vn(i.world.xy * 0.45) + 0.05 * vn(i.world.xy * 2.1);
  } else if (what == 1) {
    alb = wood * vec3f(0.80, 0.76, 0.70) * (0.86 + 0.28 * vn(vec2f(i.local.y * 1.3 + seed * 9.0, i.local.z * 24.0)) * oct(0.05, fw) + 0.07);
  } else {
    // pilings: grey-brown, streaked down, dark and green where the tide wets them
    let around = atan2(i.nrm.y, i.nrm.x);
    let streak = vn(vec2f(around * 9.0 + seed * 50.0, i.local.z * 0.8)) - 0.5;
    alb = mix(wood, vec3f(0.20, 0.17, 0.135), 0.55) * (0.75 + 0.5 * seed) * (1.0 + 0.5 * streak * oct(0.06, fw));
    if (what == 3) { alb = mix(wood, vec3f(0.30, 0.25, 0.19), 0.5); }
    let tide = smoothstep(0.62, 0.38, i.local.z + 0.12 * streak);
    alb = mix(alb, vec3f(0.028, 0.031, 0.020), 0.85 * tide);
    rough = mix(rough, 0.45, tide);
  }
  alb = min(alb, vec3f(0.62));
  let rain = F.wx[2].z;
  alb *= mix(1.0, 0.58, rain * saturate(0.4 + n.z)); rough = mix(rough, 0.32, rain * saturate(n.z));
  let snow = snowOn(i.world, n, 0.05 + dist * 0.001) * 0.95;
  alb = mix(alb, vec3f(0.80, 0.82, 0.86), snow);
  let sky = saturate(i.ext.z);
  var c = shade(alb, n, V, i.world, mix(rough, 0.75, snow), 0.035, sh);
  c -= alb * ambientFor(n) * (1.0 - sky);
  return vec4f(max(c, vec3f(0.0)), 1.0 + 0.5 * rain * saturate(n.z * 4.0 - 3.0) * (1.0 - snow));
}
