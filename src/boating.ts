// Boats under way and their wakes (WORKPLAN 20.5). Routes are found on the region's own water (water_info.png: distance to the
// shore): from one open place to another by the cheapest way, where shallow margins cost most, so boats keep to the channel's
// middle, out along its right-hand side and back along the other. Where each boat is follows from the clock alone.
import { DEPTH_FORMAT, HDR_FORMAT, MSAA, SCENE_PRELUDE } from "./frame";
import { shader } from "./gpu";
import type { Drawable, FrameContext } from "./renderer";
import type { World } from "./world";
import wakeWGSL from "./shaders/wake.wgsl?raw";

const CELL = 40, STEP = 12, RANGE = 3000, ROWS = 40, MAX = 48;
const SPEED = [9.5, 8, 3, 5.5], LENGTH = [6.4, 10.4, 10.2, 24], WIDTH = [2.45, 3.55, 3.35, 6.6];
interface Boat { p: Float32Array; n: number; len: number; v: number; u0: number; kind: number; scale: number; seed: number; z: number; zAt: number }
const rnd = (a: number, b = 0) => { const s = Math.sin(a * 12.9898 + b * 78.233) * 43758.5453; return s - Math.floor(s); };

export class Boating implements Drawable {
  visible = true;
  boats: Boat[] = [];
  private pipe!: GPURenderPipeline;
  private vb!: GPUBuffer;
  private data = new Float32Array(MAX * ROWS * 2 * 8);
  private n = 0;
  private t = 0;
  private d?: Uint8ClampedArray;
  private N = 0;
  private half = 0;

  constructor(private device: GPUDevice, private world: World) {}

  async load(frameLayout: GPUBindGroupLayout) {
    const wi = (this.world.meta as unknown as { water_info?: { file: string; half_m: number } }).water_info;
    if (!wi) return;
    const bmp = await createImageBitmap(await (await fetch(`${this.world.base}/${wi.file}`)).blob(), { premultiplyAlpha: "none", colorSpaceConversion: "none" });
    const N = this.N = Math.round((2 * wi.half_m) / CELL); this.half = wi.half_m;
    const c = new OffscreenCanvas(bmp.width, bmp.height), g = c.getContext("2d", { willReadFrequently: true })!;
    g.drawImage(bmp, 0, 0);
    const px = g.getImageData(0, 0, bmp.width, bmp.height).data, k = bmp.width / N, d = this.d = new Uint8ClampedArray(N * N);
    // metres to the shore / 4: the least in the cell; ponds, marshes and small streams are not for boats
    for (let j = 0; j < N; j++) for (let i = 0; i < N; i++) {
      let m = 255;
      for (const [a, b] of [[0.1, 0.1], [0.9, 0.1], [0.5, 0.5], [0.1, 0.9], [0.9, 0.9]]) { const o = (Math.floor((j + b) * k) * bmp.width + Math.floor((i + a) * k)) * 4, t = px[o]; m = Math.min(m, t === 2 || t === 4 || t === 5 ? (px[o + 3] / 255) ** 2 * 256 : 0); }
      d[j * N + i] = m;
    }
    const docks = await fetch(`${this.world.base}/docks.json`).then((r) => r.ok ? r.json() : null).catch(() => null) as { docks?: number[][]; d?: number[][] } | number[][] | null;
    for (const q of (Array.isArray(docks) ? docks : docks?.docks ?? docks?.d ?? [])) for (let f = 0; f <= 1; f += 0.1) {
      const i = Math.floor((q[0] + (q[2] - q[0]) * f + this.half) / CELL), j = Math.floor((this.half - q[1] - (q[3] - q[1]) * f) / CELL);
      for (let a = -1; a < 2; a++) for (let b = -1; b < 2; b++) if (i + a >= 0 && j + b >= 0 && i + a < N && j + b < N) d[(j + b) * N + i + a] = Math.min(d[(j + b) * N + i + a], 3);
    }
    const mod = shader(this.device, SCENE_PRELUDE + wakeWGSL, "wake.wgsl");
    this.pipe = this.device.createRenderPipeline({
      layout: this.device.createPipelineLayout({ bindGroupLayouts: [frameLayout] }), label: "wakes",
      vertex: { module: mod, entryPoint: "vs", buffers: [{ arrayStride: 32, attributes: [{ shaderLocation: 0, offset: 0, format: "float32x4" }, { shaderLocation: 1, offset: 16, format: "float32x4" }] }] },
      fragment: { module: mod, entryPoint: "fs", targets: [{ format: HDR_FORMAT, blend: { color: { srcFactor: "one", dstFactor: "one-minus-src-alpha", operation: "add" }, alpha: { srcFactor: "zero", dstFactor: "one", operation: "add" } } }] },
      primitive: { topology: "triangle-strip", cullMode: "none" }, depthStencil: { format: DEPTH_FORMAT, depthWriteEnabled: false, depthCompare: "greater" }, multisample: { count: MSAA } });
    this.vb = this.device.createBuffer({ size: this.data.byteLength, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST, label: "wakes" });
    void this.routes();
  }

  private async routes() {
    const N = this.N, d = this.d!, open: number[] = [];
    for (let k = 0; k < N * N; k++) if (d[k] > 14) open.push(k);
    const km2 = (open.length * CELL * CELL) / 1e6, want = Math.min(MAX - 4, Math.round(km2 * 0.35 + Math.min(6, km2 * 2)));
    for (let b = 0, tries = 0; b < want && tries < want * 3; tries++) {
      const a = open[Math.floor(rnd(tries, 1) * open.length)], z = open[Math.floor(rnd(tries, 2) * open.length)];
      const dist = Math.hypot(a % N - z % N, Math.floor(a / N) - Math.floor(z / N)) * CELL;
      if (dist < 900 || dist > 9000) continue;
      const path = this.way(a, z);
      await new Promise((r) => setTimeout(r, 30));
      if (!path) continue;
      const tight = path.reduce((m, k) => Math.min(m, d[k] * 4), 1e3), r = rnd(tries, 3);
      const kind = tight > 90 && r > 0.82 ? 3 : r < 0.45 ? 0 : r < 0.68 || tight < 60 ? 1 : 2;
      const p = this.loop(path), n = p.length / 3;
      this.boats.push({ p, n, len: p[p.length - 1], v: SPEED[kind] * (0.85 + 0.3 * rnd(tries, 4)), u0: rnd(tries, 5), kind, scale: 0.9 + 0.35 * rnd(tries, 6), seed: rnd(tries, 7), z: 0, zAt: -1e9 });
      b++;
    }
  }

  /** the cheapest way over water from cell to cell (A*, a binary heap) */
  private way(a: number, z: number): number[] | null {
    const N = this.N, d = this.d!, g = new Float32Array(N * N).fill(1e9), from = new Int32Array(N * N).fill(-1), done = new Uint8Array(N * N), heap: number[] = [], key = new Float32Array(N * N);
    const zx = z % N, zy = Math.floor(z / N), h = (k: number) => Math.hypot(k % N - zx, Math.floor(k / N) - zy);
    const push = (k: number) => { let i = heap.push(k) - 1; while (i) { const p = (i - 1) >> 1; if (key[heap[p]] <= key[k]) break; heap[i] = heap[p]; i = p; } heap[i] = k; };
    const pop = () => { const t = heap[0], l = heap.pop()!; if (heap.length) { let i = 0; for (;;) { let c = 2 * i + 1; if (c >= heap.length) break; if (c + 1 < heap.length && key[heap[c + 1]] < key[heap[c]]) c++; if (key[heap[c]] >= key[l]) break; heap[i] = heap[c]; i = c; } heap[i] = l; } return t; };
    g[a] = 0; key[a] = h(a); push(a); let seen = 0;
    while (heap.length) {
      const k = pop(); if (done[k]) continue; done[k] = 1; if (k === z) break; if (++seen > 60000) return null;
      const x = k % N, y = (k / N) | 0;
      for (let j = -1; j < 2; j++) for (let i = -1; i < 2; i++) {
        if ((!i && !j) || x + i < 0 || y + j < 0 || x + i >= N || y + j >= N) continue;
        const m = (y + j) * N + x + i; if (done[m] || d[m] < 7) continue;            // 28 m of water on every side
        const c = g[k] + (i && j ? 1.414 : 1) * (1 + (28 / d[m]) ** 2);
        if (c < g[m]) { g[m] = c; from[m] = k; key[m] = c + h(m); push(m); }
      }
    }
    if (from[z] < 0) return null;
    const out = [z]; while (out[out.length - 1] !== a) out.push(from[out[out.length - 1]]);
    return out;
  }

  /** the way there and back as one closed line: smoothed, each leg on its own side. x y metres-along, every STEP metres */
  private loop(path: number[]): Float32Array {
    const N = this.N, d = this.d!; let q = path.map((k) => [(k % N + 0.5) * CELL - this.half, this.half - (Math.floor(k / N) + 0.5) * CELL, Math.min(26, d[k] * 4 * 0.28)]);
    for (let r = 0; r < 12; r++) q = q.map((p, i) => i && i < q.length - 1 ? p.map((v, c) => v * 0.5 + (q[i - 1][c] + q[i + 1][c]) * 0.25) : p);
    const side = (s: number) => q.map((p, i) => { const a = q[Math.max(0, i - 1)], b = q[Math.min(q.length - 1, i + 1)], l = Math.hypot(b[0] - a[0], b[1] - a[1]) || 1; return [p[0] + ((b[1] - a[1]) / l) * p[2] * s, p[1] - ((b[0] - a[0]) / l) * p[2] * s]; });
    let c = [...side(1), ...side(-1).reverse()];
    for (let r = 0; r < 2; r++) c = c.flatMap((p, i) => { const b = c[(i + 1) % c.length]; return [[p[0] * 0.75 + b[0] * 0.25, p[1] * 0.75 + b[1] * 0.25], [p[0] * 0.25 + b[0] * 0.75, p[1] * 0.25 + b[1] * 0.75]]; });
    const out: number[] = []; let left = 0, u = 0;
    for (let i = 0; i < c.length; i++) { const a = c[i], b = c[(i + 1) % c.length], l = Math.hypot(b[0] - a[0], b[1] - a[1]); let s = left; for (; s < l; s += STEP) { out.push(a[0] + ((b[0] - a[0]) * s) / l, a[1] + ((b[1] - a[1]) * s) / l, u); u += STEP; } left = s - l; }
    return new Float32Array(out);
  }

  private at(b: Boat, u: number): [number, number] {
    const w = (((u % b.len) + b.len) % b.len) / STEP, i = Math.min(b.n - 1, Math.floor(w)), j = (i + 1) % b.n, f = w - i;
    return [b.p[i * 3] + (b.p[j * 3] - b.p[i * 3]) * f, b.p[i * 3 + 1] + (b.p[j * 3 + 1] - b.p[i * 3 + 1]) * f];
  }

  /** the boats near by, for the pass that draws vehicles: place, heading in radians, how much of it is there yet */
  each(time: number, cam: ArrayLike<number>, f: (x: number, y: number, z: number, h: number, fade: number, b: Boat) => void) {
    if (this.visible) for (const b of this.boats) {
      const u = b.u0 * b.len + b.v * time, [x, y] = this.at(b, u), d = Math.hypot(x - cam[0], y - cam[1]);
      if (d > RANGE) continue;
      const [ax, ay] = this.at(b, u - 9), [bx, by] = this.at(b, u + 9);
      if (time - b.zAt > 2 || time < b.zAt) { b.z = this.world.heightAt(x, y); b.zAt = time; }
      f(x, y, b.z, Math.atan2(bx - ax, by - ay), Math.min(1, (RANGE - d) / (0.15 * RANGE)), b);
    }
  }

  prepare(_e: GPUCommandEncoder, ctx: FrameContext) {
    this.t = ctx.time; this.n = 0;
    if (!this.vb) return;
    // each wake is a strip laid along where its boat has been
    this.each(this.t, ctx.cam.pos, (_x, _y, z, _h, fade, b) => {
      if (this.n >= MAX) return;
      const u = b.u0 * b.len + b.v * this.t, L = LENGTH[b.kind] * b.scale, W = WIDTH[b.kind] * b.scale, long = Math.min(260, 9 * L + b.v * 9);
      for (let r = 0; r < ROWS; r++) {
        const t = r / (ROWS - 1), s = -L * 0.42 + (long + L * 0.42) * t ** 1.5, [x, y] = this.at(b, u - s), [ax, ay] = this.at(b, u - s + 3), [bx, by] = this.at(b, u - s - 3), l = Math.hypot(ax - bx, ay - by) || 1;
        const w = W * 0.5 + Math.max(0, s + L * 0.42) * 0.42, o = (this.n * ROWS + r) * 16;
        for (const q of [0, 1]) {
          const e = q ? 1 : -1, k = o + q * 8; this.data[k] = x + ((ay - by) / l) * w * e; this.data[k + 1] = y - ((ax - bx) / l) * w * e; this.data[k + 2] = z;
          this.data[k + 3] = fade * Math.min(1, b.v / 7); this.data[k + 4] = w * e; this.data[k + 5] = s; this.data[k + 6] = W; this.data[k + 7] = long;
        }
      }
      this.n++;
    });
    if (this.n) this.device.queue.writeBuffer(this.vb, 0, this.data, 0, this.n * ROWS * 16);
  }

  draw(pass: GPURenderPassEncoder, g: GPUBindGroup, mode: "main" | "shadow") {
    if (mode !== "main" || !this.n) return;
    pass.setPipeline(this.pipe); pass.setBindGroup(0, g); pass.setVertexBuffer(0, this.vb);
    for (let k = 0; k < this.n; k++) pass.draw(ROWS * 2, 1, k * ROWS * 2);
  }
}
