// Clouds, falling rain and haze beams (WORKPLAN 13.8, Phase 16; shaders/clouds.wgsl). The renderer owns one: the noise volume
// is made once, the map of where clouds stand and the shadow map when the weather or the sun changes, the clouds each frame after the scene's depth is known.
import { shader } from "./gpu";
import frameWGSL from "./shaders/frame.wgsl?raw";
import atmoCommon from "./shaders/atmo_common.wgsl?raw";
import type { Weather } from "./weather";
import cloudsWGSL from "./shaders/clouds.wgsl?raw";

const NOISE = 128, MAP = 512, SHADOW = 1024;

export class Clouds {
  /** r: sunlight at the cloud base, g: rain; one period of the pattern */
  readonly shadowTex: GPUTexture;
  private map: GPUTexture;
  private pMap: GPUComputePipeline;
  private gMap: GPUBindGroup;
  readonly rep: GPUSampler;
  /** two sets: this frame's and the last one's, swapped each march */
  colour: GPUTexture[] = [];
  dist: GPUTexture[] = [];
  now = 0;
  private frameNo = 0;
  private prev: GPUBuffer;
  private last?: { vp: Float32Array; cam: number[]  };
  private noise: GPUTexture;
  private pMarch: GPUComputePipeline;
  private pShadow: GPUComputePipeline;
  private gMarch: GPUBindGroup[] = [];
  private gShadow: GPUBindGroup;
  private key = "";

  constructor(private d: GPUDevice, private frame: GPUBuffer, private atmo: { trans: GPUTexture; ap: GPUTexture; apT: GPUTexture; sky: GPUTexture; atmoBuf: GPUBuffer; sampler: GPUSampler }) {
    const T = GPUTextureUsage;
    this.noise = d.createTexture({ size: [NOISE, NOISE, NOISE], dimension: "3d", format: "rgba16float", usage: T.STORAGE_BINDING | T.TEXTURE_BINDING, label: "cloud noise" });
    this.shadowTex = d.createTexture({ size: [SHADOW, SHADOW], format: "rgba16float", usage: T.STORAGE_BINDING | T.TEXTURE_BINDING, label: "cloud shadow" });
    this.map = d.createTexture({ size: [MAP, MAP], format: "rgba16float", usage: T.STORAGE_BINDING | T.TEXTURE_BINDING, label: "cloud map" });
    this.rep = d.createSampler({ addressModeU: "repeat", addressModeV: "repeat", addressModeW: "repeat", magFilter: "linear", minFilter: "linear" });
    this.prev = d.createBuffer({ size: 96, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, label: "cloud last view" });
    const mod = shader(d, frameWGSL + atmoCommon + cloudsWGSL, "clouds.wgsl");
    const pipe = (entryPoint: string) => d.createComputePipeline({ layout: "auto", label: `cloud ${entryPoint}`, compute: { module: mod, entryPoint } });
    this.pMarch = pipe("march");
    this.pShadow = pipe("shadow");
    this.pMap = pipe("wmap");
    const pn = pipe("noise");
    const enc = d.createCommandEncoder(), p = enc.beginComputePass({ label: "cloud noise" });
    p.setPipeline(pn);
    p.setBindGroup(0, d.createBindGroup({ layout: pn.getBindGroupLayout(0), entries: [{ binding: 12, resource: this.noise.createView() }] }));
    p.dispatchWorkgroups(NOISE / 4, NOISE / 4, NOISE / 4);
    p.end();
    d.queue.submit([enc.finish()]);
    this.gShadow = d.createBindGroup({ layout: this.pShadow.getBindGroupLayout(0), entries: [
      { binding: 0, resource: { buffer: frame } }, { binding: 4, resource: this.noise.createView() }, { binding: 5, resource: this.rep },
      { binding: 11, resource: this.shadowTex.createView() }, { binding: 16, resource: this.map.createView() }] });
    this.gMap = d.createBindGroup({ layout: this.pMap.getBindGroupLayout(0), entries: [
      { binding: 0, resource: { buffer: frame } }, { binding: 4, resource: this.noise.createView() }, { binding: 5, resource: this.rep },
      { binding: 11, resource: this.map.createView() }] });
  }

  /** (Re)make the low-resolution targets for a w x h view with this depth buffer. */
  resize(w: number, h: number, depth: GPUTexture) {
    for (const t of [...this.colour, ...this.dist]) t.destroy();
    const T = GPUTextureUsage, size = [Math.ceil(w / 3), Math.ceil(h / 3)];
    const make = (format: GPUTextureFormat, label: string) => [0, 1].map(() => this.d.createTexture({ size, format, usage: T.STORAGE_BINDING | T.TEXTURE_BINDING, label }));
    this.colour = make("rgba16float", "clouds");
    this.dist = make("rg32float", "cloud ray length");
    this.last = undefined;
    this.gMarch = [0, 1].map((k) => this.d.createBindGroup({ layout: this.pMarch.getBindGroupLayout(0), entries: [
      { binding: 0, resource: { buffer: this.frame } }, { binding: 1, resource: depth.createView() },
      { binding: 2, resource: this.atmo.trans.createView() }, { binding: 3, resource: this.atmo.sampler },
      { binding: 4, resource: this.noise.createView() }, { binding: 5, resource: this.rep },
      { binding: 6, resource: this.atmo.ap.createView() }, { binding: 7, resource: this.atmo.apT.createView() },
      { binding: 8, resource: { buffer: this.atmo.atmoBuf } },
      { binding: 9, resource: this.colour[k].createView() }, { binding: 10, resource: this.dist[k].createView() },
      { binding: 13, resource: { buffer: this.prev } },
      { binding: 14, resource: this.colour[1 - k].createView() }, { binding: 15, resource: this.dist[1 - k].createView() },
      { binding: 16, resource: this.map.createView() }, { binding: 17, resource: this.shadowTex.createView() }, { binding: 18, resource: this.atmo.sky.createView() }] }));
  }

  /** Before the scene pass: the shadow map, when the sun or the weather changed. */
  shadow(enc: GPUCommandEncoder, w: Weather, sun: number[]) {
    const key = [w.base, w.top, w.cover, w.sheet, w.dens, w.storm, w.rain, ...w.wind.map((v) => Math.atan2(v, 1)), ...sun].map((v) => v.toFixed(3)).join();
    if (key === this.key || (w.cover <= 0.01 && w.storm <= 0.01)) return;
    this.key = key;
    const p = enc.beginComputePass({ label: "cloud shadow" });
    p.setPipeline(this.pMap); p.setBindGroup(0, this.gMap); p.dispatchWorkgroups(MAP / 8, MAP / 8);
    p.setPipeline(this.pShadow); p.setBindGroup(0, this.gShadow); p.dispatchWorkgroups(SHADOW / 8, SHADOW / 8);
    p.end();
  }

  /** After the scene pass. vp, cam: this frame's camera-relative view-projection and camera position. */
  march(enc: GPUCommandEncoder, vp: Float32Array, cam: number[], timestampWrites?: GPUComputePassTimestampWrites) {
    this.now = 1 - this.now;
    const l = this.last;
    // a jump (a preset, a capture's new view) starts afresh
    const keep = l && Math.hypot(cam[0] - l.cam[0], cam[1] - l.cam[1], cam[2] - l.cam[2]) < 200 ? 0.9 : 0;
    const u = new Float32Array(24);
    u.set(l ? l.vp : vp, 0); u.set(l ? l.cam : cam, 16); u[19] = this.frameNo++ % 1024; u[20] = keep;
    this.d.queue.writeBuffer(this.prev, 0, u);
    this.last = { vp: vp.slice() as Float32Array, cam: [...cam] };
    const p = enc.beginComputePass({ label: "clouds", timestampWrites });
    p.setPipeline(this.pMarch); p.setBindGroup(0, this.gMarch[this.now]);
    p.dispatchWorkgroups(Math.ceil(this.colour[0].width / 8), Math.ceil(this.colour[0].height / 8));
    p.end();
  }
}
