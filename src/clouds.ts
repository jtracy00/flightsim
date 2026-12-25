// Clouds, falling rain and haze beams (WORKPLAN 13.8, Phase 16; shaders/clouds.wgsl). The renderer owns one: the noise volume
// is made once, the map of where clouds stand and the shadow map when the weather or the sun changes, the clouds each frame after the scene's depth is known.
import { shader } from "./gpu";
import frameWGSL from "./shaders/frame.wgsl?raw";
import atmoCommon from "./shaders/atmo_common.wgsl?raw";
import type { Weather } from "./weather";
import cloudsWGSL from "./shaders/clouds.wgsl?raw";

const NOISE = 128, MIPS = 6, MAP = 1024, SHADOW = 1024;
/** the storms' distance volume: 192 m across, 188 m up */
const STORMS = [256, 256, 64];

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
  /** screen pixels per cloud ray, each way (renderer settings.cloudScale) */
  scale = 2;
  private frameNo = 0;
  private prev: GPUBuffer;
  private last?: { vp: Float32Array; cam: number[]  };
  private noise: GPUTexture;
  private pMarch: GPUComputePipeline;
  private pCarry: GPUComputePipeline;
  private pShadow: GPUComputePipeline;
  private gMarch: GPUBindGroup[] = [];
  private gShadow: GPUBindGroup;
  private storms: GPUTexture; private pStorms: GPUComputePipeline; private gStorms: GPUBindGroup; private stormsMade = false;
  private key = ""; private mapKey = "";
  private tick = 0; private lastMade = -99; private mapLast = false;

  constructor(private d: GPUDevice, private frame: GPUBuffer, private atmo: { trans: GPUTexture; ap: GPUTexture; apT: GPUTexture; sky: GPUTexture; atmoBuf: GPUBuffer; sampler: GPUSampler }) {
    const T = GPUTextureUsage;
    this.noise = d.createTexture({ size: [NOISE, NOISE, NOISE], mipLevelCount: MIPS, dimension: "3d", format: "rgba16float", usage: T.STORAGE_BINDING | T.TEXTURE_BINDING, label: "cloud noise" });
    this.shadowTex = d.createTexture({ size: [SHADOW, SHADOW], format: "rgba16float", usage: T.STORAGE_BINDING | T.TEXTURE_BINDING, label: "cloud shadow" });
    this.map = d.createTexture({ size: [MAP, MAP], format: "rgba16float", usage: T.STORAGE_BINDING | T.TEXTURE_BINDING | T.COPY_SRC, label: "cloud map" });
    this.storms = d.createTexture({ size: STORMS, dimension: "3d", format: "rgba16float", usage: T.STORAGE_BINDING | T.TEXTURE_BINDING, label: "storm shapes" });
    this.rep = d.createSampler({ addressModeU: "repeat", addressModeV: "repeat", addressModeW: "repeat", magFilter: "linear", minFilter: "linear", mipmapFilter: "linear" });
    this.prev = d.createBuffer({ size: 96, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, label: "cloud last view" });
    const mod = shader(d, frameWGSL + atmoCommon + cloudsWGSL, "clouds.wgsl");
    const pipe = (entryPoint: string) => d.createComputePipeline({ layout: "auto", label: `cloud ${entryPoint}`, compute: { module: mod, entryPoint } });
    // the two march passes share one layout
    const V = GPUShaderStage.COMPUTE, tex = (binding: number, sampleType: GPUTextureSampleType = "float", viewDimension: GPUTextureViewDimension = "2d", multisampled = false) => ({ binding, visibility: V, texture: { sampleType, viewDimension, multisampled } });
    const lay = d.createBindGroupLayout({ entries: [
      { binding: 0, visibility: V, buffer: {} }, tex(1, "depth", "2d", true), tex(2), { binding: 3, visibility: V, sampler: {} }, tex(4, "float", "3d"), { binding: 5, visibility: V, sampler: {} },
      tex(6, "float", "3d"), tex(7, "float", "3d"), { binding: 8, visibility: V, buffer: { type: "read-only-storage" } },
      { binding: 9, visibility: V, storageTexture: { format: "rgba16float" } }, { binding: 10, visibility: V, storageTexture: { format: "rg32float" } },
      { binding: 13, visibility: V, buffer: {} }, tex(14, "unfilterable-float"), tex(15, "unfilterable-float"), tex(16), tex(17), tex(18), tex(20, "float", "3d"), tex(21)] });
    const shared = d.createPipelineLayout({ bindGroupLayouts: [lay] });
    this.pMarch = d.createComputePipeline({ layout: shared, label: "cloud march", compute: { module: mod, entryPoint: "march" } });
    this.pCarry = d.createComputePipeline({ layout: shared, label: "cloud carry", compute: { module: mod, entryPoint: "carry" } });
    this.pShadow = pipe("shadow");
    this.pMap = pipe("wmap");
    this.pStorms = pipe("storms");
    this.gStorms = d.createBindGroup({ layout: this.pStorms.getBindGroupLayout(0), entries: [
      { binding: 4, resource: this.noise.createView() }, { binding: 5, resource: this.rep }, { binding: 12, resource: this.storms.createView() }] });
    const pn = pipe("noise");
    const enc = d.createCommandEncoder(), p = enc.beginComputePass({ label: "cloud noise" });
    p.setPipeline(pn);
    p.setBindGroup(0, d.createBindGroup({ layout: pn.getBindGroupLayout(0), entries: [{ binding: 12, resource: this.noise.createView({ mipLevelCount: 1 }) }] }));
    p.dispatchWorkgroups(NOISE / 4, NOISE / 4, NOISE / 4);
    const ph = pipe("halve");
    p.setPipeline(ph);
    for (let m = 1; m < MIPS; m++) {
      const view = (baseMipLevel: number) => this.noise.createView({ baseMipLevel, mipLevelCount: 1 }), n = Math.max(1, (NOISE >> m) / 4);
      p.setBindGroup(0, d.createBindGroup({ layout: ph.getBindGroupLayout(0), entries: [{ binding: 12, resource: view(m) }, { binding: 19, resource: view(m - 1) }] }));
      p.dispatchWorkgroups(n, n, n);
    }
    p.end();
    d.queue.submit([enc.finish()]);
    this.gShadow = d.createBindGroup({ layout: this.pShadow.getBindGroupLayout(0), entries: [
      { binding: 0, resource: { buffer: frame } }, { binding: 4, resource: this.noise.createView() }, { binding: 5, resource: this.rep },
      { binding: 11, resource: this.shadowTex.createView() }, { binding: 16, resource: this.map.createView() }, { binding: 20, resource: this.storms.createView() }] });
    this.gMap = d.createBindGroup({ layout: this.pMap.getBindGroupLayout(0), entries: [
      { binding: 0, resource: { buffer: frame } }, { binding: 4, resource: this.noise.createView() }, { binding: 5, resource: this.rep },
      { binding: 11, resource: this.map.createView() }] });
  }

  /** (Re)make the low-resolution targets for a w x h view with this depth buffer. */
  glow!: GPUTexture;                 // the towns' light (night.ts), set before the first resize
  resize(w: number, h: number, depth: GPUTexture) {
    // what was seen so far carries over a change of size (the scene's own, a few times a minute): history is read by place, not pixel
    const was = this.last && this.colour.length ? [this.colour[this.now], this.dist[this.now]] : undefined;
    for (const t of [...this.colour, ...this.dist, ...(this.first?.old ?? [])]) if (!was?.includes(t)) t.destroy();
    this.first = undefined;
    const T = GPUTextureUsage, size = [Math.ceil(w / this.scale), Math.ceil(h / this.scale)];
    const make = (format: GPUTextureFormat, label: string) => [0, 1].map(() => this.d.createTexture({ size, format, usage: T.STORAGE_BINDING | T.TEXTURE_BINDING, label }));
    this.colour = make("rgba16float", "clouds");
    this.dist = make("rg32float", "cloud ray length");
    if (!was) this.last = undefined;
    const group = (k: number, histC: GPUTexture, histD: GPUTexture) => this.d.createBindGroup({ layout: this.pMarch.getBindGroupLayout(0), entries: [
      { binding: 0, resource: { buffer: this.frame } }, { binding: 1, resource: depth.createView() },
      { binding: 2, resource: this.atmo.trans.createView() }, { binding: 3, resource: this.atmo.sampler },
      { binding: 4, resource: this.noise.createView() }, { binding: 5, resource: this.rep },
      { binding: 6, resource: this.atmo.ap.createView() }, { binding: 7, resource: this.atmo.apT.createView() },
      { binding: 8, resource: { buffer: this.atmo.atmoBuf } },
      { binding: 9, resource: this.colour[k].createView() }, { binding: 10, resource: this.dist[k].createView() },
      { binding: 13, resource: { buffer: this.prev } },
      { binding: 14, resource: histC.createView() }, { binding: 15, resource: histD.createView() },
      { binding: 16, resource: this.map.createView() }, { binding: 17, resource: this.shadowTex.createView() }, { binding: 18, resource: this.atmo.sky.createView() }, { binding: 20, resource: this.storms.createView() }, { binding: 21, resource: this.glow.createView() }] });
    this.gMarch = [0, 1].map((k) => group(k, this.colour[1 - k], this.dist[1 - k]));
    if (was) this.first = { g: group(1 - this.now, was[0], was[1]), old: was };
  }

  private first?: { g: GPUBindGroup; old: GPUTexture[] };
  /** Before the scene pass: the shadow map, when the sun or the weather changed. */
  shadow(enc: GPUCommandEncoder, w: Weather, sun: number[]) {
    const key = [w.base, w.top, w.cover, w.sheet, w.dens, w.storm, w.rain, ...w.wind.map((v) => Math.atan2(v, 1)), ...sun].map((v) => v.toFixed(3)).join();
    this.tick++;
    if (key === this.key || (w.cover <= 0.01 && w.storm <= 0.01)) return;
    const mk = key.split(",").slice(0, 9).join();
    // a jump is worked out at once; while weather blends over, the map and the shadows take turns, every third frame one of them
    const blend = this.tick - this.lastMade < 8;
    if (blend && this.tick - this.lastMade < 3) return;
    const map = mk !== this.mapKey && (!blend || !this.mapLast), shade = !blend || !map;
    this.lastMade = this.tick; this.mapLast = map;
    const p = enc.beginComputePass({ label: "cloud shadow" });
    // the storms' shapes never change: made when first wanted
    if (w.storm > 0.01 && !this.stormsMade) { this.stormsMade = true; p.setPipeline(this.pStorms); p.setBindGroup(0, this.gStorms); p.dispatchWorkgroups(STORMS[0] / 4, STORMS[1] / 4, STORMS[2] / 4); }
    if (map) { this.mapKey = mk; p.setPipeline(this.pMap); p.setBindGroup(0, this.gMap); p.dispatchWorkgroups(MAP / 8, MAP / 8); }
    if (shade) { p.setPipeline(this.pShadow); p.setBindGroup(0, this.gShadow); p.dispatchWorkgroups(SHADOW / 8, SHADOW / 8); if (mk === this.mapKey) this.key = key; }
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
    p.setPipeline(this.pMarch); p.setBindGroup(0, this.first ? this.first.g : this.gMarch[this.now]);
    if (this.first) { const old = this.first.old; this.first = undefined; void this.d.queue.onSubmittedWorkDone().then(() => setTimeout(() => { for (const t of old) t.destroy(); }, 500)); }
    const W = this.colour[0].width, H = this.colour[0].height, q = keep > 0 ? 16 : 8;
    p.dispatchWorkgroups(Math.ceil(W / q), Math.ceil(H / q));
    if (keep > 0) { p.setPipeline(this.pCarry); p.dispatchWorkgroups(Math.ceil(W / 8), Math.ceil(H / 8)); }
    p.end();
  }
}
