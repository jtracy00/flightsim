// Piers and docks (WORKPLAN 19.8): every deck tools/rb/docks.py found in the photo and the lidar (regions/<r>/docks.json), laid out of
// Blender bays and pilings (tools/blender/docks) at its own length, width, height over the water and colour. Near ones are built bay
// by bay with their planks, middle ones of plain bays, far ones are one long bay; so are wide concrete decks and barges (19.9). Instanced, only what is in view.
import { DEPTH_FORMAT, HDR_FORMAT, MSAA, SCENE_PRELUDE } from "./frame";
import { buffer, shader } from "./gpu";
import type { Drawable, FrameContext } from "./renderer";
import type { World } from "./world";
import wgsl from "./shaders/docks.wgsl?raw";

const FLOATS = 12;              // x y z(deck top) length | sin, cos of the heading, width, seed | r g b, z of the water
const MAX = 12000;
const RANGE_M = 5000, MAX_AGL = 4000;
const NEAR = 38, MID = 260;     // m: planks; bays and round pilings; then one box a pier, its pilings to PILES
const PILES = 700;
const TOP = 0.95;               // m a pier's pilings stand over its deck, more or less
const LODS = 3;

interface Dock { x: number; y: number; s: number; c: number; len: number; w: number; deck: number; seed: number; col: number[]; lift: number; bays: number; piles: number[]; z: number; at: number; kind: number }

const hash = (x: number, y: number, k: number) => { const s = Math.sin(x * 12.9898 + y * 78.233 + k * 37.719) * 43758.5453; return s - Math.floor(s); };

export class Docks implements Drawable {
  visible = true;
  stats = { docks: 0, instances: 0, tris: 0 };
  private list: Dock[] = [];
  private lods: number[][] = [];             // deck 0-2, piling 0-2: first index, count, base vertex
  private bay = 3;
  private pipe!: GPURenderPipeline;
  private shadowPipe!: GPURenderPipeline;
  private vb!: GPUBuffer;
  private ib!: GPUBuffer;
  private inst!: GPUBuffer;
  private counts = new Array(6).fill(0) as number[];
  private seen = new Array(6).fill(0) as number[];
  private offsets = new Array(6).fill(0) as number[];
  private at = [1e9, 0, 0, 0, 0, 0];
  private frame = 0;

  constructor(private device: GPUDevice, private world: World) {}

  async load(frameLayout: GPUBindGroupLayout) {
    const base = "/assets/docks/docks", d = this.device;
    const [rec, meta, bin] = await Promise.all([
      fetch(`${this.world.base}/docks.json`).then((r) => r.json()) as Promise<{ docks: number[][] }>,
      fetch(`${base}.json`).then((r) => r.json()) as Promise<{ vertices: number; stride: number; bay: number; kinds: Record<string, { lods: number[][] }> }>,
      fetch(`${base}.bin`).then((r) => r.arrayBuffer()),
    ]);
    this.bay = meta.bay;
    this.lods = [...meta.kinds.deck.lods, ...meta.kinds.piling.lods];
    const split = meta.vertices * meta.stride;
    this.vb = buffer(d, new Uint8Array(bin, 0, split), GPUBufferUsage.VERTEX);
    this.ib = buffer(d, new Uint8Array(bin, split), GPUBufferUsage.INDEX);
    this.lay(rec.docks);
    this.inst = d.createBuffer({ size: MAX * FLOATS * 4, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST, label: "docks" });
    const mod = shader(d, SCENE_PRELUDE + wgsl, "docks.wgsl");
    const layout = d.createPipelineLayout({ bindGroupLayouts: [frameLayout] });
    const buffers: GPUVertexBufferLayout[] = [
      { arrayStride: 20, attributes: [{ shaderLocation: 0, offset: 0, format: "float32x3" }, { shaderLocation: 1, offset: 12, format: "snorm8x4" }, { shaderLocation: 2, offset: 16, format: "snorm8x4" }] },
      { arrayStride: FLOATS * 4, stepMode: "instance", attributes: [3, 4, 5].map((l, i) => ({ shaderLocation: l, offset: i * 16, format: "float32x4" as const })) },
    ];
    this.pipe = d.createRenderPipeline({
      layout, label: "docks", vertex: { module: mod, entryPoint: "vs", buffers },
      fragment: { module: mod, entryPoint: "fs", targets: [{ format: HDR_FORMAT }] },
      primitive: { topology: "triangle-list", cullMode: "none" },
      depthStencil: { format: DEPTH_FORMAT, depthWriteEnabled: true, depthCompare: "greater" }, multisample: { count: MSAA },
    });
    this.shadowPipe = d.createRenderPipeline({
      layout, label: "docks shadow", vertex: { module: mod, entryPoint: "vs", buffers },
      primitive: { topology: "triangle-list", cullMode: "none" },
      depthStencil: { format: DEPTH_FORMAT, depthWriteEnabled: true, depthCompare: "less", depthBias: 2, depthBiasSlopeScale: 2 },
    });
  }

  /** what never changes: directions, bays, and where the pilings stand (none through another deck) */
  private lay(rec: number[][]) {
    this.list = rec.map(([x0, y0, x1, y1, w, deck, kind, r, g, b], i) => {
      const len = Math.hypot(x1 - x0, y1 - y0), s = (x1 - x0) / len, c = (y1 - y0) / len, seed = hash(x0, y0, 1) * 0.999 + (kind > 1 ? kind : 0);       // (2: concrete on piles, 3: a hull; the shader reads it from the whole part)
      const lin = [r, g, b].map((v) => Math.pow(v / 255, 2.2));
      // (where decks cross, one lies a few millimetres under the other)
      return { x: x0, y: y0, s, c, len, w, deck, seed, col: lin, lift: -(i % 9) * 0.004 - (len < 14 ? 0.03 : 0), bays: Math.max(1, Math.round(len / this.bay)), piles: [], z: 0, at: -1, kind };
    });
    const grid = new Map<string, Dock[]>(), C = 40;
    for (const k of this.list) for (let t = 0; t <= k.len + C / 2; t += C / 2) {
      const key = `${Math.floor((k.x + k.s * Math.min(t, k.len)) / C)}_${Math.floor((k.y + k.c * Math.min(t, k.len)) / C)}`, l = grid.get(key) ?? [];
      if (!l.includes(k)) l.push(k);
      grid.set(key, l);
    }
    const under = (x: number, y: number, me: Dock) => {
      for (let i = -1; i <= 1; i++) for (let j = -1; j <= 1; j++) for (const k of grid.get(`${Math.floor(x / C) + i}_${Math.floor(y / C) + j}`) ?? []) {
        if (k === me) continue;
        const dx = x - k.x, dy = y - k.y, al = dx * k.s + dy * k.c, ac = Math.abs(dx * k.c - dy * k.s);
        if (al > -0.1 && al < k.len + 0.1 && ac < k.w / 2 + 0.12) return true;
      }
      return false;
    };
    for (const k of this.list) {
      if (k.kind === 3) continue;
      if (k.kind === 2) {            // rows of concrete piles under the deck
        const rows = Math.max(2, Math.round((k.w - 2) / 5) + 1), n = Math.max(1, Math.round(k.len / 7.5));
        for (let b = 0; b <= n; b++) for (let q = 0; q < rows; q++) {
          const off = (q / (rows - 1) - 0.5) * (k.w - 1.6), al = 1 + (b / n) * (k.len - 2), x = k.x + k.s * al + k.c * off, y = k.y + k.c * al - k.s * off;
          k.piles.push(x, y, -0.25, 2 + 0.999 * hash(x, y, 2));
        }
        continue;
      }
      const finger = k.w < 1.7 && k.len < 14, step = finger ? Math.max(1, Math.ceil(k.bays / 2)) : 1;
      for (let b = 0; b <= k.bays; b++) {
        if (b % step && b !== k.bays) continue;
        for (const side of [-1, 1]) {
          const off = side * (k.w / 2 + 0.13), al = (b / k.bays) * (k.len - 0.3) + 0.15, x = k.x + k.s * al + k.c * off, y = k.y + k.c * al - k.s * off;
          if (under(x, y, k)) continue;
          const h = hash(x, y, 2);
          k.piles.push(x, y, finger ? 0.45 + 0.3 * h : TOP + (h - 0.5) * 0.5, h);
        }
      }
    }
  }

  private update(cam: ArrayLike<number>, fwd: ArrayLike<number>, halfAngle: number) {
    const moved = Math.hypot(cam[0] - this.at[0], cam[1] - this.at[1], cam[2] - this.at[2]) > 3 || fwd[0] * this.at[3] + fwd[1] * this.at[4] + fwd[2] * this.at[5] < 0.9992;
    if (!moved && this.frame % 60) return;
    this.at = [cam[0], cam[1], cam[2], fwd[0], fwd[1], fwd[2]];
    const seen: number[][] = this.lods.map(() => []), out: number[][] = this.lods.map(() => []);
    let n = 0, near = 0;
    const agl = cam[2] - this.world.heightAt(cam[0], cam[1]);
    const ca = Math.cos(Math.min(3.1, halfAngle + 0.07)), sa = Math.sin(Math.min(3.1, halfAngle + 0.07));
    const inView = (x: number, y: number, z: number, r: number) => {
      const dx = x - cam[0], dy = y - cam[1], dz = z - cam[2], along = dx * fwd[0] + dy * fwd[1] + dz * fwd[2];
      return Math.sqrt(Math.max(0, dx * dx + dy * dy + dz * dz - along * along)) * ca - along * sa < r;
    };
    for (const k of agl < MAX_AGL ? this.list : []) {
      const dx = cam[0] - k.x, dy = cam[1] - k.y, al = Math.max(0, Math.min(k.len, dx * k.s + dy * k.c));
      const flat = Math.hypot(dx - k.s * al, dy - k.c * al);
      if (flat > RANGE_M) continue;
      // the water it stands in, read again now and then (finer tiles keep arriving)
      if (k.at < 0 || this.frame - k.at > 120) { k.z = this.world.heightAt(k.x + k.s * k.len * 0.9, k.y + k.c * k.len * 0.9); k.at = this.frame; }
      const z = k.z + k.deck + k.lift, d = Math.hypot(flat, cam[2] - z), whole = inView(k.x + k.s * k.len / 2, k.y + k.c * k.len / 2, z, k.len / 2 + 3);
      if (!whole && d > 260) continue;                    // (nor does its shadow reach the picture)
      near++;
      const put = (q: number, x: number, y: number, len: number, seed: number, top: number, w: number, vis: boolean) => {
        if (n >= MAX) return;
        n++; (vis ? seen : out)[q].push(x, y, top, len, k.s, k.c, w, seed, k.col[0], k.col[1], k.col[2], k.z);
      };
      if (d > MID || k.kind > 1) put(2, k.x, k.y, k.len, k.seed, z, k.w, whole);
      else {
        const bl = k.len / k.bays;
        for (let b = 0; b < k.bays; b++) {
          const x = k.x + k.s * bl * b, y = k.y + k.c * bl * b, mx = x + k.s * bl / 2, my = y + k.c * bl / 2;
          const bd = Math.hypot(mx - cam[0], my - cam[1], z - cam[2]);
          put(bd < NEAR ? 0 : 1, x, y, bl, hash(x, y, 3), z, k.w, inView(mx, my, z, bl + k.w / 2));
        }
      }
      if (d < PILES) for (let p = 0; p < k.piles.length; p += 4) {
        const x = k.piles[p], y = k.piles[p + 1], pd = Math.hypot(x - cam[0], y - cam[1], z - cam[2]);
        if (pd < PILES) put(pd < NEAR ? 3 : pd < MID ? 4 : 5, x, y, 0, k.piles[p + 3], z + k.piles[p + 2], 0, inView(x, y, z, 2));
      }
    }
    const all = new Float32Array(n * FLOATS);
    let o = 0, tris = 0;
    seen.forEach((v, q) => {
      this.offsets[q] = o; this.seen[q] = v.length / FLOATS; this.counts[q] = (v.length + out[q].length) / FLOATS;
      all.set(v, o * FLOATS); all.set(out[q], o * FLOATS + v.length); o += this.counts[q]; tris += this.seen[q] * this.lods[q][1] / 3;
    });
    if (n) this.device.queue.writeBuffer(this.inst, 0, all);
    this.stats = { docks: near, instances: n, tris };
  }

  prepare(_enc: GPUCommandEncoder, ctx: FrameContext) {
    this.frame++;
    if (this.visible) this.update(ctx.cam.pos, ctx.cam.forward, Math.atan(Math.tan(ctx.cam.fovY / 2) * Math.hypot(1, ctx.cam.aspect)));
  }

  draw(pass: GPURenderPassEncoder, g: GPUBindGroup, mode: "main" | "shadow", cascade = 0) {
    if (!this.visible || !this.stats.instances || (mode === "shadow" && cascade > 1)) return;
    pass.setPipeline(mode === "main" ? this.pipe : this.shadowPipe);
    pass.setBindGroup(0, g);
    pass.setVertexBuffer(0, this.vb); pass.setVertexBuffer(1, this.inst); pass.setIndexBuffer(this.ib, "uint16");
    for (let q = 0; q < this.lods.length; q++) {
      const n = (mode === "main" ? this.seen : this.counts)[q];
      if (!n) continue;
      const l = q % LODS, [first, count, base] = this.lods[mode === "shadow" && !l ? q + 1 : q];      // (planks cast no shadow of their own)
      pass.drawIndexed(count, n, first, base, this.offsets[q]);
    }
  }
}
