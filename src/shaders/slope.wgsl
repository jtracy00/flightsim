// Slope of a height page (dz/dx, dz/dy; x east, y north) from its neighbouring samples, one texel per height sample.
// Baked once when the page loads (World.slopePage) and read through mips, so the vertex shader needs one height and a
// patch can be drawn with few triangles without losing its shading (WORKPLAN 12.2).
struct U { layer: f32, k: f32, pad: vec2f };   // k: metres of height per unit over the sample spacing
@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var hPages: texture_2d_array<u32>;
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  return vec4f(vec2f(f32((i << 1u) & 2u), f32(i & 2u)) * 2.0 - 1.0, 0.0, 1.0);
}
@fragment fn fs(@builtin(position) p: vec4f) -> @location(0) vec4f {
  let c = vec2i(p.xy);
  let n = vec2i(textureDimensions(hPages)) - 1;
  let l = i32(u.layer);
  let a = max(c - 1, vec2i(0));
  let b = min(c + 1, n);
  let e = f32(textureLoad(hPages, vec2i(b.x, c.y), l, 0).r) - f32(textureLoad(hPages, vec2i(a.x, c.y), l, 0).r);
  let s = f32(textureLoad(hPages, vec2i(c.x, b.y), l, 0).r) - f32(textureLoad(hPages, vec2i(c.x, a.y), l, 0).r);
  return vec4f(e * u.k / f32(b.x - a.x), -s * u.k / f32(b.y - a.y), 0.0, 1.0);
}
