// Atmosphere LUTs: transmittance + multiple scattering (rebuilt when haze changes), sky-view, aerial
// perspective froxels and sky ambient (every frame; all tiny).
import { shader } from "./gpu";
import frameWGSL from "./shaders/frame.wgsl?raw";
import atmoCommon from "./shaders/atmo_common.wgsl?raw";
import atmoWGSL from "./shaders/atmosphere.wgsl?raw";

export class Atmosphere {
  trans: GPUTexture;
  ms: GPUTexture;
  sky: GPUTexture;
  ap: GPUTexture;
  /** chromatic transmittance for the aerial-perspective froxels (ap.a holds only its mean); a: the towns' glow */
  apT: GPUTexture;
  atmoBuf: GPUBuffer;
  sampler: GPUSampler;
  private pipes: Record<string, GPUComputePipeline> = {};
  private groups: Record<string, GPUBindGroup> = {};
  private lastHaze = NaN;
  /** the towns' light round the region (night.ts), scattered by the haze into apT.a */
  setGlow: (t: GPUTexture) => void;

  constructor(private device: GPUDevice, frameBuf: GPUBuffer) {
    const tex = (w: number, h: number, d = 1, label = "") => device.createTexture({
      size: [w, h, d], dimension: d > 1 ? "3d" : "2d", format: "rgba16float", label,
      usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING,
    });
    this.trans = tex(256, 64, 1, "transmittance");
    this.ms = tex(32, 32, 1, "multiscatter");
    this.sky = tex(192, 108, 1, "skyview");
    this.ap = tex(32, 32, 32, "aerial");
    this.apT = tex(32, 32, 32, "aerial transmittance");
    this.atmoBuf = device.createBuffer({ size: 48, usage: GPUBufferUsage.STORAGE });
    this.sampler = device.createSampler({ minFilter: "linear", magFilter: "linear", addressModeU: "clamp-to-edge", addressModeV: "clamp-to-edge", addressModeW: "clamp-to-edge" });
    const mod = shader(device, frameWGSL + atmoCommon + atmoWGSL, "atmosphere.wgsl");
    for (const e of ["transmittance", "multiscatter", "skyview", "aerial", "ambient"]) {
      this.pipes[e] = device.createComputePipeline({ layout: "auto", compute: { module: mod, entryPoint: e } });
    }
    const g = (e: string, entries: [number, GPUBindingResource][]) =>
      device.createBindGroup({ layout: this.pipes[e].getBindGroupLayout(0), entries: entries.map(([binding, resource]) => ({ binding, resource })) });
    const fb: [number, GPUBindingResource] = [0, { buffer: frameBuf }];
    const s: [number, GPUBindingResource] = [4, this.sampler];
    this.groups.transmittance = g("transmittance", [fb, [1, this.trans.createView()]]);
    this.groups.multiscatter = g("multiscatter", [fb, [2, this.trans.createView()], s, [5, this.ms.createView()]]);
    this.groups.skyview = g("skyview", [fb, [2, this.trans.createView()], [3, this.ms.createView()], s, [6, this.sky.createView()]]);
    this.setGlow = (t) => { this.groups.aerial = g("aerial", [fb, [2, this.trans.createView()], [3, this.ms.createView()], s, [7, this.ap.createView()], [10, this.apT.createView()], [11, t.createView()]]); };
    this.setGlow(device.createTexture({ size: [1, 1], format: "rgba8unorm", usage: GPUTextureUsage.TEXTURE_BINDING }));
    this.groups.ambient = g("ambient", [fb, [2, this.trans.createView()], s, [8, this.sky.createView()], [9, { buffer: this.atmoBuf }]]);
  }

  update(enc: GPUCommandEncoder, haze: number, timestampWrites?: GPUComputePassTimestampWrites) {
    const pass = enc.beginComputePass({ label: "atmosphere", timestampWrites });
    const run = (e: string, x: number, y: number, z = 1) => {
      pass.setPipeline(this.pipes[e]);
      pass.setBindGroup(0, this.groups[e]);
      pass.dispatchWorkgroups(x, y, z);
    };
    if (haze !== this.lastHaze) {
      run("transmittance", 32, 8);
      run("multiscatter", 4, 4);
      this.lastHaze = haze;
    }
    run("skyview", 24, 14);
    run("aerial", 8, 8, 8);
    run("ambient", 1, 1);
    pass.end();
  }
}
