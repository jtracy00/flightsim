// Single buildings the lidar and the photo can't give (WORKPLAN 19.10): the Statue of Liberty on its pedestal and Fort Wood
// (tools/blender/liberty). Where each stands: regions/<r>/landmarks.json (reference/landmarks/<name>/place.json, tools/rb/landmarks.py).
import { DEPTH_FORMAT, HDR_FORMAT, MSAA, SCENE_PRELUDE } from "./frame";
import { buffer, shader } from "./gpu";
import type { Drawable, FrameContext } from "./renderer";
import type { World } from "./world";
import wgsl from "./shaders/landmarks.wgsl?raw";

interface Place { model: string; x: number; y: number; z: number; heading: number }
interface Meta { vertices: number; indices: number; stride: number; lo: number[]; hi: number[]; lods: number[][] }
interface Mark { lods: number[][]; vb: GPUBuffer; ib: GPUBuffer; bind: GPUBindGroup; mid: number[]; r: number; lod: number; seen: boolean; near: boolean }

const STEP = [170, 480, 1500];           // m to the middle: where the next version takes over
const RANGE_M = 40000, SHADOW_M = 1500;

export class Landmarks implements Drawable {
  visible = true;
  stats = { marks: 0, tris: 0 };
  private marks: Mark[] = [];
  private pipe!: GPURenderPipeline;
  private shadowPipe!: GPURenderPipeline;

  constructor(private device: GPUDevice, private world: World) {}

  async load(frameLayout: GPUBindGroupLayout) {
    const d = this.device;
    const { marks } = await fetch(`${this.world.base}/landmarks.json`).then((r) => r.json()) as { marks: Place[] };
    const own = d.createBindGroupLayout({ entries: [{ binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: "uniform" } }] });
    this.marks = await Promise.all(marks.map(async (p) => {
      const base = `/assets/landmarks/${p.model}`;
      const [m, bin] = await Promise.all([fetch(`${base}.json`).then((r) => r.json()) as Promise<Meta>, fetch(`${base}.bin`).then((r) => r.arrayBuffer())]);
      const split = m.vertices * m.stride, h = (p.heading * Math.PI) / 180, s = Math.sin(h), c = Math.cos(h);
      const mid = m.lo.map((v, i) => (v + m.hi[i]) / 2);
      const u = buffer(d, new Float32Array([p.x, p.y, p.z, 0, ...m.lo, s, ...m.hi.map((v, i) => v - m.lo[i]), c]), GPUBufferUsage.UNIFORM);
      return {
        lods: m.lods, lod: 0, seen: false, near: false, r: Math.hypot(...m.lo.map((v, i) => (m.hi[i] - v) / 2)),
        vb: buffer(d, new Uint8Array(bin, 0, split), GPUBufferUsage.VERTEX), ib: buffer(d, new Uint8Array(bin, split), GPUBufferUsage.INDEX),
        bind: d.createBindGroup({ layout: own, entries: [{ binding: 0, resource: { buffer: u } }] }),
        mid: [p.x + c * mid[0] + s * mid[1], p.y - s * mid[0] + c * mid[1], p.z + mid[2]],
      };
    }));
    const mod = shader(d, SCENE_PRELUDE + wgsl, "landmarks.wgsl");
    const layout = d.createPipelineLayout({ bindGroupLayouts: [frameLayout, own] });
    const buffers: GPUVertexBufferLayout[] = [{ arrayStride: 16, attributes: [
      { shaderLocation: 0, offset: 0, format: "uint16x4" }, { shaderLocation: 1, offset: 8, format: "snorm8x4" }, { shaderLocation: 2, offset: 12, format: "unorm8x4" }] }];
    const primitive: GPUPrimitiveState = { topology: "triangle-list", cullMode: "none" };
    this.pipe = d.createRenderPipeline({
      layout, label: "landmarks", vertex: { module: mod, entryPoint: "vs", buffers }, fragment: { module: mod, entryPoint: "fs", targets: [{ format: HDR_FORMAT }] }, primitive,
      depthStencil: { format: DEPTH_FORMAT, depthWriteEnabled: true, depthCompare: "greater" }, multisample: { count: MSAA },
    });
    this.shadowPipe = d.createRenderPipeline({
      layout, label: "landmarks shadow", vertex: { module: mod, entryPoint: "vs", buffers }, primitive,
      depthStencil: { format: DEPTH_FORMAT, depthWriteEnabled: true, depthCompare: "less", depthBias: 2, depthBiasSlopeScale: 2 },
    });
  }

  prepare(_enc: GPUCommandEncoder, ctx: FrameContext) {
    const { pos, forward: f, fovY, aspect } = ctx.cam, half = Math.min(3.1, Math.atan(Math.tan(fovY / 2) * Math.hypot(1, aspect)) + 0.03), ca = Math.cos(half), sa = Math.sin(half);
    this.stats = { marks: 0, tris: 0 };
    for (const m of this.marks) {
      const dx = m.mid[0] - pos[0], dy = m.mid[1] - pos[1], dz = m.mid[2] - pos[2], d = Math.hypot(dx, dy, dz), along = dx * f[0] + dy * f[1] + dz * f[2];
      m.seen = d < RANGE_M && (d < m.r || Math.sqrt(Math.max(0, d * d - along * along)) * ca - along * sa < m.r);
      m.near = d < SHADOW_M;
      // (a narrow view brings it as close as walking up would)
      const at = d * Math.tan(fovY / 2) / 0.5; m.lod = STEP.filter((s) => at > s).length;
      if (m.seen) { this.stats.marks++; this.stats.tris += m.lods[m.lod][1] / 3; }
    }
  }

  draw(pass: GPURenderPassEncoder, g: GPUBindGroup, mode: "main" | "shadow", _cascade = 0) {
    if (!this.visible) return;
    let set = false;
    for (const m of this.marks) {
      if (mode === "main" ? !m.seen : !m.near) continue;
      if (!set) { pass.setPipeline(mode === "main" ? this.pipe : this.shadowPipe); pass.setBindGroup(0, g); set = true; }
      pass.setBindGroup(1, m.bind); pass.setVertexBuffer(0, m.vb); pass.setIndexBuffer(m.ib, "uint32");
      const [first, count, base] = m.lods[mode === "main" ? m.lod : Math.max(m.lod, 1)];
      pass.drawIndexed(count, 1, first, base);
    }
  }
}
