// Grass near the camera, grown on the GPU from the photo and the material weights each frame (shaders/grass.wgsl).
import { shader } from "./gpu";
import { DEPTH_FORMAT, HDR_FORMAT, MSAA, SCENE_PRELUDE } from "./frame";
import { frustumPlanes } from "./terrain";
import type { Drawable, FrameContext } from "./renderer";
import type { World } from "./world";
import grassWGSL from "./shaders/grass.wgsl?raw";

/** ?grass=N (0-3): how far and dense the grass reaches; 0 turns it off. 1 suits the M1. */
const Q = Math.min(3, Math.max(0, Number(new URLSearchParams((globalThis as { location?: Location }).location?.search ?? "").get("grass") ?? 1)));
/** height above ground (m) over which the grass shrinks away: from higher up its blades are under a pixel, and drawing them
 *  still took 4 ms at 60 m over forest */
const GONE = [18 * Math.sqrt(Q), 35 * Math.sqrt(Q)];
const NT = 5;                                   // photo tiles (80 m) a side around the camera
/** cell size, inner and outer edge (m), blades, vertices a blade; cap: room in the list, in 8s (256-byte buffer offsets) */
const RINGS = [
  { s: 0.13, r0: 0, r1: 10, blades: 7, nv: 9 },
  { s: 0.3, r0: 10, r1: 32, blades: 8, nv: 3 },
  { s: 0.8, r0: 32, r1: 90, blades: 10, nv: 3 },
].map((r) => ({ ...r, s: r.s / Math.sqrt(Math.max(Q, 0.25)), r0: r.r0 * Math.sqrt(Q), r1: r.r1 * Math.sqrt(Q) }))
  .map((r) => { const n = 2 * Math.ceil(r.r1 / r.s) + 2; return { ...r, n, cap: 8 * Math.ceil(n * n * 0.6 / 8) }; });

export class Grass implements Drawable {
  visible = Q > 0;
  private u = new Float32Array(4 + 24 + 4 + 4 + 12 + 200);
  private uBuf: GPUBuffer;
  private args: GPUBuffer;
  private argInit = new Uint32Array(RINGS.flatMap((r, k) => [r.blades * r.nv, 0, 0, RINGS.slice(0, k).reduce((a, q) => a + q.cap, 0)]));
  private grow: GPUComputePipeline[];
  private growG: GPUBindGroup;
  private pipe: GPURenderPipeline;
  private drawG: GPUBindGroup[];
  private on = false;

  constructor(private device: GPUDevice, private world: World, frameLayout: GPUBindGroupLayout) {
    const d = device, [grow, draw] = grassWGSL.split("//---DRAW"), pages = world.pageArrays;
    const total = RINGS.reduce((a, r) => a + r.cap, 0);
    this.uBuf = d.createBuffer({ size: this.u.byteLength, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, label: "grass" });
    this.args = d.createBuffer({ size: this.argInit.byteLength, usage: GPUBufferUsage.INDIRECT | GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST, label: "grass args" });
    const tufts = d.createBuffer({ size: total * 32, usage: GPUBufferUsage.STORAGE, label: "grass tufts" });
    const cs = GPUShaderStage.COMPUTE, arr = "2d-array" as const;
    const cl = d.createBindGroupLayout({ entries: [
      { binding: 0, visibility: cs, buffer: { type: "uniform" } },
      { binding: 1, visibility: cs, texture: { sampleType: "uint", viewDimension: arr } },
      { binding: 2, visibility: cs, texture: { sampleType: "float", viewDimension: arr } },
      { binding: 3, visibility: cs, texture: { sampleType: "float", viewDimension: arr } },
      { binding: 4, visibility: cs, sampler: { type: "filtering" } },
      { binding: 5, visibility: cs, buffer: { type: "storage" } },
      { binding: 6, visibility: cs, buffer: { type: "storage" } },
      { binding: 7, visibility: cs, buffer: { type: "uniform" } },
      { binding: 8, visibility: cs, texture: { sampleType: "float" } },
      { binding: 9, visibility: cs, texture: { sampleType: "float" } },
    ] });
    const cm = shader(d, grow, "grass.wgsl (grow)"), layout = d.createPipelineLayout({ bindGroupLayouts: [cl] });
    this.grow = RINGS.map((r, k) => d.createComputePipeline({ layout, label: `grass ${k}`, compute: { module: cm, entryPoint: "grow", constants: { RING: k, FIRST: this.argInit[k * 4 + 3], CAP: r.cap } } }));
    this.growG = d.createBindGroup({ layout: cl, entries: [
      { binding: 0, resource: { buffer: this.uBuf } }, { binding: 1, resource: pages.h.createView({ dimension: arr }) },
      { binding: 2, resource: pages.c.createView({ dimension: arr }) }, { binding: 3, resource: pages.m.createView({ dimension: arr }) },
      { binding: 4, resource: d.createSampler({ minFilter: "linear", magFilter: "linear", mipmapFilter: "linear" }) },
      { binding: 5, resource: { buffer: tufts } }, { binding: 6, resource: { buffer: this.args } }, { binding: 7, resource: { buffer: pages.ground } },
      { binding: 8, resource: pages.paved.createView() }, { binding: 9, resource: pages.water.createView() },
    ] });
    // first instance 0 in the arguments, the ring's part of the list as a buffer offset: no optional feature needed
    const dl = d.createBindGroupLayout({ entries: [{ binding: 0, visibility: GPUShaderStage.VERTEX, buffer: { type: "read-only-storage" } }] });
    this.drawG = RINGS.map((r, k) => d.createBindGroup({ layout: dl, entries: [{ binding: 0, resource: { buffer: tufts, offset: this.argInit[k * 4 + 3] * 32, size: r.cap * 32 } }] }));
    for (let k = 0; k < RINGS.length; k++) this.argInit[k * 4 + 3] = 0;
    const m = shader(d, SCENE_PRELUDE + draw, "grass.wgsl (draw)");
    this.pipe = d.createRenderPipeline({
      layout: d.createPipelineLayout({ bindGroupLayouts: [frameLayout, dl] }), label: "grass",
      vertex: { module: m, entryPoint: "vs" }, fragment: { module: m, entryPoint: "fs", targets: [{ format: HDR_FORMAT }] },
      primitive: { topology: "triangle-list", cullMode: "none" },
      depthStencil: { format: DEPTH_FORMAT, depthWriteEnabled: true, depthCompare: "greater" }, multisample: { count: MSAA },
    });
  }

  /** after World.prepare, so the page table is this frame's */
  prepare(enc: GPUCommandEncoder, ctx: FrameContext) {
    const cam = ctx.cam.pos;
    const agl = cam[2] - this.world.heightAt(cam[0], cam[1]);
    this.on = this.visible && agl < GONE[1];
    if (!this.on) return;
    const u = this.u, pages = this.world.pageArrays;
    u.fill(0);
    u.set([cam[0], cam[1], cam[2], ctx.time], 0);
    frustumPlanes(ctx.viewProj).forEach((p, k) => u.set(p as Float32Array, 4 + k * 4));
    const w = this.world.nearTiles(cam[0], cam[1], NT, this.tiles);
    u.set([w.x0, w.y0, w.size, NT], 28);
    u.set([pages.scale, pages.offset, 1 - Math.max(0, (agl - GONE[0]) / (GONE[1] - GONE[0])), Q], 32);
    RINGS.forEach((r, k) => u.set([r.s, r.r0, r.r1, r.n], 36 + k * 4));
    u.set(this.tiles, 48);
    this.device.queue.writeBuffer(this.uBuf, 0, u);
    this.device.queue.writeBuffer(this.args, 0, this.argInit);
    const p = enc.beginComputePass({ label: "grass", timestampWrites: ctx.ts?.("grass") as GPUComputePassTimestampWrites | undefined });
    p.setBindGroup(0, this.growG);
    RINGS.forEach((r, k) => { p.setPipeline(this.grow[k]); p.dispatchWorkgroups(Math.ceil(r.n / 8), Math.ceil(r.n / 8)); });
    p.end();
  }
  private tiles = new Float32Array(NT * NT * 8);

  draw(pass: GPURenderPassEncoder, g: GPUBindGroup, mode: "main" | "shadow") {
    if (!this.on || mode !== "main") return;
    pass.setPipeline(this.pipe);
    pass.setBindGroup(0, g);
    RINGS.forEach((_, k) => { pass.setBindGroup(1, this.drawG[k]); pass.drawIndirect(this.args, k * 16); });
  }
}
