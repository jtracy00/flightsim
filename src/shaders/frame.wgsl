// Per-pass constants. Must match writeFrame() in src/frame.ts (192 floats).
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
  // the weather (src/weather.ts), heights over the ground the clouds stand on, m:
  // 0: low deck base, top, cover, sheet   1: storm, mid layer, ice cloud, density   2: rain, snow, wet ground, fog at the ground (1/m)
  // 3: flash, its x, y, mean sunlight under the sky   4: wind x, y, fog height, lamps lit (0-1)   5: the light's strength (rgb), night
  // 6: to the moon, half side of the town glow map (m; 0: none)   7: to the sun (sunDir is the moon at night), sunlight through the mid and high layers
  wx: array<vec4f, 8>,
  // 0-3: the lamp maps, finest first: centre x, y, half side (< 0: not drawn yet), the height their lamps' own are from
  // 4: the landing light and its strength, 5: the way it points, late twilight (0-1)
  lamp: array<vec4f, 6>,
  // the time of year (src/season.ts): 0: on, days past the best autumn colour, days past green-up, dry west
  // 1: the season map's two layers (-1: as photographed), the way from one to the other, half side (m; 0: no map)
  // 2: lying snow (0-1), height of the lasting snow's edge (m), its softness, ice   3: forest's mean colour change, snow on trees   4: open land's
  // 4: ... w: Angstrom exponent of the haze on this date (0: 1)
  season: array<vec4f, 5>,
};
