@group(0) @binding(0) var src: texture_2d_array<f32>;
@group(0) @binding(1) var dst: texture_storage_2d_array<rgba16float, write>;
@compute @workgroup_size(8, 8, 3) fn main(@builtin(global_invocation_id) g: vec3u) {
  if (any(g.xy >= textureDimensions(dst))) { return; }
  let p = g.xy * 2u;
  textureStore(dst, g.xy, g.z, 0.25 * (textureLoad(src, p, g.z, 0) + textureLoad(src, p + vec2u(1u, 0u), g.z, 0)
    + textureLoad(src, p + vec2u(0u, 1u), g.z, 0) + textureLoad(src, p + vec2u(1u, 1u), g.z, 0)));
}
