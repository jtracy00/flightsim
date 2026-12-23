// Group 0, shared by every scene pipeline: frame constants + sun/sky/shadow resources.
import frameWGSL from "./shaders/frame.wgsl?raw";
import atmoCommon from "./shaders/atmo_common.wgsl?raw";
import renderCommon from "./shaders/render_common.wgsl?raw";

export const FRAME_FLOATS = 192;
export const HDR_FORMAT: GPUTextureFormat = "rgba16float";
export const DEPTH_FORMAT: GPUTextureFormat = "depth32float";
export const SHADOW_SIZE = 2048;
export const MSAA = 4;

/** Source prefix for scene shaders. */
export const SCENE_PRELUDE = "diagnostic(off, derivative_uniformity);\n" + frameWGSL + atmoCommon + renderCommon;

export interface FrameData {
  viewProj: Float32Array;
  invViewProj: Float32Array;
  shadowVP: Float32Array[];
  camPos: number[];
  time: number;
  sunDir: number[];
  exposure: number;
  camFwd: number[];
  isShadow: boolean;
  camRight: number[];
  tanHalfFovY: number;
  camUp: number[];
  aspect: number;
  viewport: [number, number];
  apMaxKm: number;
  haze: number;
  cascadeSplits: number[];
  cascadeTexel: number[];
  treeLod: number[];
  /** weather, light and moon: 8 vec4 (frame.wgsl wx) */
  wx: Float32Array;
  /** the lamp maps round the camera (night.ts windows) and the jet's landing light: 6 vec4 (frame.wgsl lamp) */
  lamp: Float32Array;
  /** the time of year (season.ts uniform): 5 vec4 (frame.wgsl season) */
  season: Float32Array;
}

export function packFrame(d: FrameData): Float32Array {
  const f = new Float32Array(FRAME_FLOATS);
  f.set(d.viewProj, 0);
  f.set(d.invViewProj, 16);
  for (let i = 0; i < 3; i++) f.set(d.shadowVP[i] ?? new Float32Array(16), 32 + i * 16);
  f.set(d.camPos, 80); f[83] = d.time;
  f.set(d.sunDir, 84); f[87] = d.exposure;
  f.set(d.camFwd, 88); f[91] = d.isShadow ? 1 : 0;
  f.set(d.camRight, 92); f[95] = d.tanHalfFovY;
  f.set(d.camUp, 96); f[99] = d.aspect;
  f.set(d.viewport, 100); f[102] = d.apMaxKm; f[103] = d.haze;
  f.set(d.cascadeSplits, 104);
  f.set(d.cascadeTexel, 108);
  f.set(d.treeLod, 112);
  f.set(d.wx, 116);
  f.set(d.lamp, 148);
  f.set(d.season, 172);
  return f;
}

export function frameLayout(device: GPUDevice): GPUBindGroupLayout {
  const vf = GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT;
  return device.createBindGroupLayout({
    label: "frame",
    entries: [
      { binding: 0, visibility: vf, buffer: { type: "uniform" } },
      { binding: 1, visibility: vf, texture: { sampleType: "depth", viewDimension: "2d-array" } },
      { binding: 2, visibility: vf, sampler: { type: "comparison" } },
      { binding: 3, visibility: vf, texture: { sampleType: "float" } },
      { binding: 4, visibility: vf, sampler: { type: "filtering" } },
      { binding: 5, visibility: vf, buffer: { type: "read-only-storage" } },
      { binding: 6, visibility: vf, texture: { sampleType: "float" } },
      { binding: 7, visibility: vf, texture: { sampleType: "float" } },      // cloud shadow, periodic (clouds.ts)
      { binding: 8, visibility: vf, sampler: { type: "filtering" } },
      { binding: 9, visibility: vf, texture: { sampleType: "float", viewDimension: "2d-array" } },      // the lamps' light on the ground (night.ts)
      { binding: 10, visibility: vf, texture: { sampleType: "float", viewDimension: "2d-array" } },     // the ground's colour through the year (season.ts)
    ],
  });
}
