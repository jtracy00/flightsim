// The finished picture, drawn below the window's size, brought up to it (WORKPLAN 21). After AMD's FidelityFX Super Resolution 1
// (MIT): a kernel fitted to the local edge, long along it and short across. It works on the packed picture (composite.wgsl
// fsSmall) and never looks at earlier frames, so nothing can ghost. Sharpening follows in composite.wgsl fsFinal.
@group(0) @binding(0) var src: texture_2d<f32>;
struct VO { @builtin(position) pos: vec4f, @location(0) uv: vec2f };
@vertex fn vs(@builtin(vertex_index) k: u32) -> VO {
  let p = vec2f(f32((k << 1u) & 2u), f32(k & 2u));
  return VO(vec4f(p * 2.0 - 1.0, 0.0, 1.0), vec2f(p.x, 1.0 - p.y));
}
struct Acc { dir: vec2f, len: f32 };
fn lum(c: vec3f) -> f32 { return 0.5 * c.r + c.g + 0.5 * c.b; }
// how the brightness runs round one of the four middle texels: b above, d left, c itself, e right, f below
fn edge(a: ptr<function, Acc>, w: f32, b: f32, d: f32, c: f32, e: f32, f: f32) {
  let ec = e - c; let cd = c - d; let dx = e - d;
  var lx = saturate(abs(dx) / max(max(abs(ec), abs(cd)), 1e-5));
  let fc = f - c; let cb = c - b; let dy = f - b;
  var ly = saturate(abs(dy) / max(max(abs(fc), abs(cb)), 1e-5));
  (*a).dir += vec2f(dx, dy) * w; (*a).len += (lx * lx + ly * ly) * w;
}
struct Sum { c: vec3f, w: f32 };
fn tap(s: ptr<function, Sum>, off: vec2f, dir: vec2f, len: vec2f, lob: f32, clp: f32, c: vec3f) {
  let v = vec2f(off.x * dir.x + off.y * dir.y, off.y * dir.x - off.x * dir.y) * len;
  let d2 = min(dot(v, v), clp);
  var wb = 0.4 * d2 - 1.0; var wa = lob * d2 - 1.0;
  wb = 1.5625 * wb * wb - 0.5625; wa = wa * wa;
  let w = wb * wa;
  (*s).c += c * w; (*s).w += w;
}
@fragment fn easu(i: VO) -> @location(0) vec4f {
  let dim = vec2f(textureDimensions(src)); let hi = vec2i(dim) - 1;
  let pp = i.uv * dim - 0.5; let fp = floor(pp); let p = pp - fp; let o = vec2i(fp);
  //    b c
  //  e f g h
  //  i j k l
  //    n o
  let cb = textureLoad(src, clamp(o + vec2i(0, -1), vec2i(0), hi), 0).rgb; let cc = textureLoad(src, clamp(o + vec2i(1, -1), vec2i(0), hi), 0).rgb;
  let ce = textureLoad(src, clamp(o + vec2i(-1, 0), vec2i(0), hi), 0).rgb; let cf = textureLoad(src, clamp(o, vec2i(0), hi), 0).rgb;
  let cg = textureLoad(src, clamp(o + vec2i(1, 0), vec2i(0), hi), 0).rgb; let ch = textureLoad(src, clamp(o + vec2i(2, 0), vec2i(0), hi), 0).rgb;
  let ci = textureLoad(src, clamp(o + vec2i(-1, 1), vec2i(0), hi), 0).rgb; let cj = textureLoad(src, clamp(o + vec2i(0, 1), vec2i(0), hi), 0).rgb;
  let ck = textureLoad(src, clamp(o + vec2i(1, 1), vec2i(0), hi), 0).rgb; let cl = textureLoad(src, clamp(o + vec2i(2, 1), vec2i(0), hi), 0).rgb;
  let cn = textureLoad(src, clamp(o + vec2i(0, 2), vec2i(0), hi), 0).rgb; let co = textureLoad(src, clamp(o + vec2i(1, 2), vec2i(0), hi), 0).rgb;
  let b = lum(cb); let c = lum(cc); let e = lum(ce); let f = lum(cf); let g = lum(cg); let h = lum(ch);
  let ii = lum(ci); let j = lum(cj); let k = lum(ck); let l = lum(cl); let n = lum(cn); let oo = lum(co);
  var a = Acc(vec2f(0.0), 0.0);
  edge(&a, (1.0 - p.x) * (1.0 - p.y), b, e, f, g, j);
  edge(&a, p.x * (1.0 - p.y), c, f, g, h, k);
  edge(&a, (1.0 - p.x) * p.y, f, ii, j, k, n);
  edge(&a, p.x * p.y, g, j, k, l, oo);
  let dr = dot(a.dir, a.dir);
  let dir = select(a.dir * inverseSqrt(max(dr, 1e-12)), vec2f(1.0, 0.0), dr < 1.0 / 32768.0);
  var len = a.len * 0.5; len *= len;
  let st = dot(dir, dir) / max(abs(dir.x), abs(dir.y));
  let len2 = vec2f(1.0 + (st - 1.0) * len, 1.0 - 0.5 * len);
  let lob = 0.5 + (0.21 - 0.5) * len; let clp = 1.0 / lob;
  var s = Sum(vec3f(0.0), 0.0);
  tap(&s, vec2f(0.0, -1.0) - p, dir, len2, lob, clp, cb); tap(&s, vec2f(1.0, -1.0) - p, dir, len2, lob, clp, cc);
  tap(&s, vec2f(-1.0, 1.0) - p, dir, len2, lob, clp, ci); tap(&s, vec2f(0.0, 1.0) - p, dir, len2, lob, clp, cj);
  tap(&s, vec2f(0.0, 0.0) - p, dir, len2, lob, clp, cf); tap(&s, vec2f(-1.0, 0.0) - p, dir, len2, lob, clp, ce);
  tap(&s, vec2f(1.0, 1.0) - p, dir, len2, lob, clp, ck); tap(&s, vec2f(2.0, 1.0) - p, dir, len2, lob, clp, cl);
  tap(&s, vec2f(2.0, 0.0) - p, dir, len2, lob, clp, ch); tap(&s, vec2f(1.0, 0.0) - p, dir, len2, lob, clp, cg);
  tap(&s, vec2f(1.0, 2.0) - p, dir, len2, lob, clp, co); tap(&s, vec2f(0.0, 2.0) - p, dir, len2, lob, clp, cn);
  let mn = min(min(cf, cg), min(cj, ck)); let mx = max(max(cf, cg), max(cj, ck));
  return vec4f(clamp(s.c / s.w, mn, mx), 1.0);
}
