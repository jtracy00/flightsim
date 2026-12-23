// Parked vehicles (WORKPLAN 6.5): every car, van and bus the features stage found in the photo (regions/<r>/f/,
// tools/rb/features.py "cars") drawn as a 3D vehicle where it stood, in its roof colour, while the photo's own
// image of it was taken out of the two finest imagery levels. Three procedural shapes (sedan, SUV/pickup,
// van/bus) chosen by the measured length, and two boats ("boats", rb/boats.py); instanced, one draw per shape for all resident tiles.
import { DEPTH_FORMAT, HDR_FORMAT, MSAA, SCENE_PRELUDE } from "./frame";
import { buffer, shader } from "./gpu";
import type { Drawable, FrameContext } from "./renderer";
import type { World } from "./world";
import carsWGSL from "./shaders/cars.wgsl?raw";

const L = 9;
const RANGE_M = 900;            // the photo's levels 13 and 12 (cars removed) are used about this far at 1280 px
const MAX_AGL = 1500;
const MAX_CARS = 40000;
const KINDS = 5;                // sedan, SUV / pickup, van / bus, open boat, cabin boat
const FLOATS = 12;              // x y z heading | length width height type | r g b 0

/** parts: 0 body, 1 glass, 2 tyre, 3 dark trim, 4 lamp */
type Part = 0 | 1 | 2 | 3 | 4;
class MeshBuilder {
  v: number[] = [];
  i: number[] = [];
  quad(a: number[], b: number[], c: number[], d: number[], part: Part) {
    const n = norm(cross(sub(b, a), sub(d, a)));
    const k = this.v.length / 7;
    for (const p of [a, b, c, d]) this.v.push(p[0], p[1], p[2], n[0], n[1], n[2], part);
    this.i.push(k, k + 1, k + 2, k, k + 2, k + 3);
  }
  /** a prism between two cross sections (x half widths at bottom and top, z bottom/top) at y0 -> y1 */
  slab(y0: number, y1: number, s0: number[], s1: number[], part: Part, top: Part = part, caps = true) {
    // s = [half width bottom, z bottom, half width top, z top]
    const P = (y: number, s: number[], side: number, up: boolean) => [side * (up ? s[2] : s[0]), y, up ? s[3] : s[1]];
    // sides
    this.quad(P(y0, s0, 1, false), P(y1, s1, 1, false), P(y1, s1, 1, true), P(y0, s0, 1, true), part);
    this.quad(P(y1, s1, -1, false), P(y0, s0, -1, false), P(y0, s0, -1, true), P(y1, s1, -1, true), part);
    // top
    this.quad(P(y0, s0, 1, true), P(y1, s1, 1, true), P(y1, s1, -1, true), P(y0, s0, -1, true), top);
    if (caps) {
      this.quad(P(y0, s0, -1, false), P(y0, s0, 1, false), P(y0, s0, 1, true), P(y0, s0, -1, true), part);
      this.quad(P(y1, s1, 1, false), P(y1, s1, -1, false), P(y1, s1, -1, true), P(y1, s1, 1, true), part);
    }
  }
  /** ly: the nominal length the unit mesh is stretched to (the wheel stays round at that length) */
  wheel(x: number, y: number, r: number, w: number, ly: number) {
    const N = 12;
    for (let k = 0; k < N; k++) {
      const a0 = (k / N) * Math.PI * 2, a1 = ((k + 1) / N) * Math.PI * 2;
      const p = (a: number, xx: number) => [xx, y + Math.cos(a) * r / ly, r + Math.sin(a) * r];
      this.quad(p(a0, x - w / 2), p(a1, x - w / 2), p(a1, x + w / 2), p(a0, x + w / 2), 2);
      const s = Math.sign(x);
      const c = [x + s * w / 2, y, r];
      const k0 = this.v.length / 7;
      for (const q of [c, p(a0, x + s * w / 2), p(a1, x + s * w / 2)]) this.v.push(q[0], q[1], q[2], s, 0, 0, 3);
      this.i.push(k0, k0 + 1, k0 + 2);
    }
  }
}
const sub = (a: number[], b: number[]) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const cross = (a: number[], b: number[]) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const norm = (a: number[]) => { const l = Math.hypot(a[0], a[1], a[2]) || 1; return [a[0] / l, a[1] / l, a[2] / l]; };

/** Unit vehicle: length 1 along +y (front), width 1 along x, heights in metres (scaled by the instance height). */
function vehicle(kind: number): MeshBuilder {
  const m = new MeshBuilder();
  const W = 0.5;
  if (kind >= 3) {
    // boats, bow at +y, z from the waterline: 3 open runabout (white hull, dark cockpit, windscreen), 4 cabin cruiser.
    // [y, half width at the waterline, half width at the deck, deck height]
    const hull = [[-0.5, 0.42, 0.46, 0.62], [-0.2, 0.44, 0.5, 0.66], [0.1, 0.4, 0.5, 0.74], [0.28, 0.28, 0.41, 0.84], [0.4, 0.15, 0.26, 0.92], [0.5, 0.0, 0.02, 1.0]];
    for (let k = 0; k + 1 < hull.length; k++) {
      const [a, b] = [hull[k], hull[k + 1]];
      m.slab(a[0], b[0], [a[1], -0.3, a[2], a[3]], [b[1], -0.3, b[2], b[3]], 0, 0, k === 0);
    }
    if (kind === 3) {
      m.quad([-0.34, -0.44, 0.66], [0.34, -0.44, 0.66], [0.36, 0.08, 0.75], [-0.36, 0.08, 0.75], 3);          // cockpit
      m.slab(0.08, 0.16, [0.36, 0.72, 0.28, 1.2], [0.3, 0.74, 0.3, 0.8], 1, 1, true);                         // windscreen
      m.slab(-0.56, -0.5, [0.1, 0.0, 0.1, 1.0], [0.1, 0.0, 0.1, 1.0], 3, 3, true);                            // outboard
      m.slab(-0.2, -0.08, [0.26, 0.66, 0.26, 1.0], [0.26, 0.66, 0.26, 1.0], 0, 0, true);                      // seats
    } else {
      m.quad([-0.38, -0.47, 0.67], [0.38, -0.47, 0.67], [0.38, -0.24, 0.69], [-0.38, -0.24, 0.69], 3);        // aft deck
      m.slab(-0.24, 0.06, [0.4, 0.66, 0.38, 1.15], [0.38, 0.7, 0.35, 1.15], 0, 0, true);                      // cabin
      m.slab(-0.23, 0.05, [0.385, 1.15, 0.34, 1.75], [0.355, 1.15, 0.3, 1.75], 1, 0, true);                   // windows + roof
      m.slab(0.05, 0.15, [0.355, 1.15, 0.3, 1.75], [0.3, 1.1, 0.3, 1.12], 1, 1, false);                       // front glass
      m.slab(0.06, 0.28, [0.34, 0.7, 0.32, 1.12], [0.16, 0.8, 0.14, 0.98], 0, 0, true);                       // foredeck trunk
      m.slab(-0.25, 0.0, [0.36, 1.75, 0.35, 1.84], [0.32, 1.75, 0.31, 1.84], 0, 0, true);
    }
    return m;
  }
  if (kind === 2) {
    // bus / large van / RV: a box with a near-flat front (body below, windscreen above), a side window band,
    // a dark skirt (school and transit buses, 2.6 m wide, ~3.2 m tall at height scale 1)
    m.slab(-0.5, 0.47, [W, 0.35, W, 0.75], [W, 0.35, W, 0.75], 3, 0, true);
    m.slab(-0.5, 0.47, [W, 0.75, W, 1.5], [W, 0.75, W, 1.5], 0, 0, true);
    m.slab(-0.5, 0.47, [W * 0.995, 1.5, W * 0.995, 2.3], [W * 0.995, 1.5, W * 0.995, 2.3], 1, 0, true);
    m.slab(-0.5, 0.47, [W, 2.3, W * 0.97, 2.95], [W, 2.3, W * 0.97, 2.95], 0, 0, true);
    m.slab(0.47, 0.5, [W, 0.35, W, 1.25], [W * 0.98, 0.35, W * 0.98, 1.25], 0, 0, true);
    m.slab(0.47, 0.5, [W, 1.25, W * 0.97, 2.3], [W * 0.98, 1.25, W * 0.95, 2.3], 1, 1, true);
    m.quad([-W * 0.85, 0.501, 0.85], [-W * 0.6, 0.501, 0.85], [-W * 0.6, 0.501, 1.0], [-W * 0.85, 0.501, 1.0], 4);
    m.quad([W * 0.6, 0.501, 0.85], [W * 0.85, 0.501, 0.85], [W * 0.85, 0.501, 1.0], [W * 0.6, 0.501, 1.0], 4);
    for (const y of [-0.3, -0.21, 0.36]) for (const x of [-0.44, 0.44]) m.wheel(x, y, 0.5, 0.12, 10);
    return m;
  }
  const H = kind === 1 ? 1.12 : 1.0;          // SUV / pickup: taller
  const z0 = 0.28 * H, zb = 0.82 * H, zr = (kind === 1 ? 1.78 : 1.44);
  // lower body: bumpers rounded in by a chamfer
  m.slab(-0.5, -0.44, [W * 0.92, z0, W * 0.92, zb * 0.95], [W, z0, W, zb], 0, 0, true);
  m.slab(-0.44, 0.44, [W, z0, W, zb], [W, z0, W, zb], 0, 0, false);
  m.slab(0.44, 0.5, [W, z0, W, zb * 0.97], [W * 0.92, z0, W * 0.9, zb * 0.88], 0, 0, true);
  m.slab(-0.5, 0.5, [W * 0.95, z0 * 0.6, W * 0.95, z0], [W * 0.95, z0 * 0.6, W * 0.95, z0], 3, 3, true);
  // cabin: windscreen, roof, rear window (sedan: long trunk, SUV: upright back)
  const yf = kind === 1 ? 0.24 : 0.2, yfr = kind === 1 ? 0.1 : 0.04, yr = kind === 1 ? -0.42 : -0.22, yb = kind === 1 ? -0.47 : -0.34;
  const g0 = [W * 0.96, zb, W * 0.8, zr];
  m.slab(yb, yr, [W * 0.96, zb, W * 0.96, zb + 0.02], g0, 1, 1, false);             // rear window
  m.slab(yr, yfr, g0, g0, 1, 0, false);                                               // side glass + roof
  m.slab(yfr, yf, g0, [W * 0.96, zb, W * 0.96, zb + 0.02], 1, 1, false);             // windscreen
  // headlamps and tail lamps
  m.quad([-W * 0.85, 0.501, zb * 0.82], [-W * 0.55, 0.501, zb * 0.82], [-W * 0.55, 0.501, zb * 0.92], [-W * 0.85, 0.501, zb * 0.92], 4);
  m.quad([W * 0.55, 0.501, zb * 0.82], [W * 0.85, 0.501, zb * 0.82], [W * 0.85, 0.501, zb * 0.92], [W * 0.55, 0.501, zb * 0.92], 4);
  for (const y of [-0.31, 0.31]) for (const x of [-0.43, 0.43]) m.wheel(x, y, 0.33, 0.11, kind === 1 ? 5.4 : 4.6);
  return m;
}

interface Tile { key: string; cars: number[][]; zs?: Float32Array; zAt: number }

export class Cars implements Drawable {
  visible = true;
  private have = new Set<string>();
  private tiles = new Map<string, Tile>();
  private pending = new Set<string>();
  private pipe!: GPURenderPipeline;
  private shadowPipe!: GPURenderPipeline;
  private meshes: { vb: GPUBuffer; ib: GPUBuffer; n: number }[] = [];
  private inst!: GPUBuffer;
  private counts = new Array(KINDS).fill(0) as number[];
  private offsets = new Array(KINDS).fill(0) as number[];
  private frame = 0;
  stats = { tiles: 0, cars: 0, pending: 0 };
  private dirty = false;

  constructor(private device: GPUDevice, private world: World) {}

  async load(frameLayout: GPUBindGroupLayout) {
    const lay = this.world.meta.layers as unknown as Record<string, { tiles?: Record<string, number> } | undefined>;
    for (const k of Object.keys(lay.features?.tiles ?? {})) this.have.add(k);
    const d = this.device;
    for (let kind = 0; kind < KINDS; kind++) {
      const m = vehicle(kind);
      this.meshes.push({ vb: buffer(d, new Float32Array(m.v), GPUBufferUsage.VERTEX), ib: buffer(d, new Uint32Array(m.i), GPUBufferUsage.INDEX), n: m.i.length });
    }
    this.inst = d.createBuffer({ size: MAX_CARS * FLOATS * 4, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST, label: "cars" });
    const mod = shader(d, SCENE_PRELUDE + carsWGSL, "cars.wgsl");
    const layout = d.createPipelineLayout({ bindGroupLayouts: [frameLayout] });
    const vbufs: GPUVertexBufferLayout[] = [
      { arrayStride: 28, attributes: [{ shaderLocation: 0, offset: 0, format: "float32x3" }, { shaderLocation: 1, offset: 12, format: "float32x3" }, { shaderLocation: 2, offset: 24, format: "float32" }] },
      { arrayStride: FLOATS * 4, stepMode: "instance", attributes: [{ shaderLocation: 3, offset: 0, format: "float32x4" }, { shaderLocation: 4, offset: 16, format: "float32x4" }, { shaderLocation: 5, offset: 32, format: "float32x4" }] },
    ];
    this.pipe = d.createRenderPipeline({
      layout, label: "cars", vertex: { module: mod, entryPoint: "vs", buffers: vbufs },
      fragment: { module: mod, entryPoint: "fs", targets: [{ format: HDR_FORMAT }] },
      primitive: { topology: "triangle-list", cullMode: "none" },
      depthStencil: { format: DEPTH_FORMAT, depthWriteEnabled: true, depthCompare: "greater" }, multisample: { count: MSAA },
    });
    this.shadowPipe = d.createRenderPipeline({
      layout, label: "cars shadow", vertex: { module: mod, entryPoint: "vs", buffers: vbufs },
      primitive: { topology: "triangle-list", cullMode: "none" },
      depthStencil: { format: DEPTH_FORMAT, depthWriteEnabled: true, depthCompare: "less", depthBias: 2, depthBiasSlopeScale: 2 },
    });
  }

  private update(cam: ArrayLike<number>) {
    const S = this.world.meta.root / 2 ** L, half = this.world.meta.root / 2;
    const agl = cam[2] - this.world.heightAt(cam[0], cam[1]);
    const want = new Set<string>();
    if (agl < MAX_AGL) {
      const r = RANGE_M + 100;
      for (let j = Math.floor((cam[1] - r + half) / S); j <= Math.floor((cam[1] + r + half) / S); j++)
        for (let i = Math.floor((cam[0] - r + half) / S); i <= Math.floor((cam[0] + r + half) / S); i++) {
          const k = `${i}_${j}`;
          if (this.have.has(k)) want.add(k);
        }
    }
    for (const k of want) if (!this.tiles.has(k) && !this.pending.has(k)) {
      this.pending.add(k);
      this.world.files.json(`f/${k}.json`).catch(() => null).then((j) => {
        this.pending.delete(k);
        this.tiles.set(k, { key: k, cars: [...((j?.cars ?? []) as number[][]), ...((j?.boats ?? []) as number[][]).map((b) => [...b, 1])], zAt: -1 });
        this.dirty = true;
      });
    }
    for (const k of [...this.tiles.keys()]) if (!want.has(k)) this.tiles.delete(k);
    // ground heights: re-read every second (finer height tiles keep arriving), instances rebuilt then
    this.stats.pending = this.pending.size + (this.dirty ? 1 : 0);
    if (this.frame % 60 !== 1 && !this.dirty) return;
    this.dirty = false;
    const per: number[][] = Array.from({ length: KINDS }, () => []);
    let n = 0;
    for (const t of this.tiles.values()) for (const c of t.cars) {
      const dx = c[0] - cam[0], dy = c[1] - cam[1];
      if (dx * dx + dy * dy > RANGE_M * RANGE_M || n >= MAX_CARS) continue;
      const len = c[3], kind = c[8] ? (len > 7.5 ? 4 : 3) : len > 6.4 ? 2 : len > 4.95 ? 1 : 0;
      const h = kind === 4 ? Math.min(2.2, 0.85 + len / 22) : kind === 3 ? 0.75 + len / 24 : kind === 2 ? Math.min(1.08, Math.max(0.8, len / 11)) : 1;   // vans and short buses lower
      const z = this.world.heightAt(c[0], c[1]);
      per[kind].push(c[0], c[1], z, c[2], len, c[4], h, kind, c[5] / 255, c[6] / 255, c[7] / 255, 0);
      n++;
    }
    const all = new Float32Array(n * FLOATS);
    let o = 0;
    for (let k = 0; k < KINDS; k++) { this.offsets[k] = o / FLOATS; this.counts[k] = per[k].length / FLOATS; all.set(per[k], o); o += per[k].length; }
    if (n) this.device.queue.writeBuffer(this.inst, 0, all);
    this.stats = { tiles: this.tiles.size, cars: n, pending: this.pending.size };
  }

  prepare(_enc: GPUCommandEncoder, ctx: FrameContext) {
    this.frame++;
    if (this.visible) this.update(ctx.cam.pos);
  }

  draw(pass: GPURenderPassEncoder, g: GPUBindGroup, mode: "main" | "shadow") {
    if (!this.visible || !this.meshes.length) return;
    pass.setPipeline(mode === "main" ? this.pipe : this.shadowPipe);
    pass.setBindGroup(0, g);
    pass.setVertexBuffer(1, this.inst);
    for (let k = 0; k < KINDS; k++) {
      if (!this.counts[k]) continue;
      const m = this.meshes[k];
      pass.setVertexBuffer(0, m.vb);
      pass.setIndexBuffer(m.ib, "uint32");
      pass.drawIndexed(m.n, this.counts[k], 0, 0, this.offsets[k]);
    }
  }
}
