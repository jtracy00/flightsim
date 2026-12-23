// Per-pass constants. Must match writeFrame() in src/frame.ts (116 floats).
// All matrices take camera-relative positions (world - camPos).
struct Frame {
  viewProj: mat4x4f,
  invViewProj: mat4x4f,
  shadowVP: array<mat4x4f, 3>,
  camPos: vec3f, time: f32,
  sunDir: vec3f, exposure: f32,
  camFwd: vec3f, isShadow: f32,     // shadow passes: camFwd = -sunDir
  camRight: vec3f, tanHalfFovY: f32,
  camUp: vec3f, aspect: f32,
  viewport: vec2f, apMaxKm: f32, haze: f32,
  cascadeSplits: vec4f,             // view distances (m) where cascades 0,1,2 end
  cascadeTexel: vec4f,              // world size of a shadow texel per cascade (m); w: the ground the clouds stand over (m)
  treeLod: vec4f,                   // screen-size thresholds: mesh LOD0, mesh LOD1, cull; w = impostor fade
};
