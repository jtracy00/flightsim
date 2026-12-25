// Parked vehicles and moored boats (WORKPLAN 6.5, models Phase 19 B): every one the features stage found in the photo
// (regions/<r>/f/, tools/rb/features.py "cars", rb/boats.py "boats") drawn where it stood, at its size and in its roof colour,
// while the photo's own image of it was taken out of the two finest imagery levels. The models come from Blender
// (tools/blender/vehicles): twelve kinds chosen by measured size, three versions each by distance, one instanced draw per version.
import { DEPTH_FORMAT, HDR_FORMAT, MSAA, SCENE_PRELUDE } from "./frame";
import { buffer, shader } from "./gpu";
import type { Drawable, FrameContext } from "./renderer";
import type { World } from "./world";
import type { Traffic } from "./traffic";
import type { Boating } from "./boating";
import carsWGSL from "./shaders/cars.wgsl?raw";

const L = 9;
const RANGE_M = 900;            // the photo's levels 13 and 12 (cars removed) are used about this far at 1280 px
const MAX_AGL = 1500;
const MAX_CARS = 40000;
const MAX_MOVING = 3000;
const HULLS = [[0.90, 0.90, 0.88], [0.90, 0.90, 0.88], [0.86, 0.87, 0.88], [0.90, 0.90, 0.88], [0.12, 0.18, 0.32]];
const KERB_M = 480;             // cars parked by rule along city streets (Traffic.kerbs) are drawn this far
const LINERS = [[[0.83, 0.42, 0.10]], [[0.90, 0.91, 0.92], [0.88, 0.89, 0.90], [0.16, 0.30, 0.52]], [[0.13, 0.15, 0.18], [0.12, 0.20, 0.34], [0.36, 0.12, 0.10]]];      // ferry, fast ferry, ship
const FLOATS = 16;              // x y z heading | scale along, across, up, kind | r g b seed | slope along, across, boat, 0
const NAMES = ["sedan", "hatch", "suv", "pickup", "van", "boxtruck", "semi", "bus", "open", "cabin", "sail", "work", "ferry", "fast", "ship"];
const LODS = 3;

interface Kind { length: number; width: number; height: number; lods: number[][] }
interface Tile { key: string; cars: number[][]; inst?: Float32Array; at: number }

/** the same number for the same place, always: 0..1 */
const hash = (x: number, y: number, k: number) => { const s = Math.sin(x * 12.9898 + y * 78.233 + k * 37.719) * 43758.5453; return s - Math.floor(s); };

/** what a vehicle of this length, width and colour most likely is (US fleet shares by length class) */
function kindOf(len: number, wid: number, rgb: number[], x: number, y: number, boat: boolean): number {
  const h = hash(x, y, 1);
  if (boat) return len > 17 ? 11 : len / wid > 3.25 && len > 7 ? 10 : len > 8 ? 9 : 8;
  if (len < 4.3) return h < 0.75 ? 1 : 2;
  if (len < 4.95) return h < 0.50 ? 0 : h < 0.92 ? 2 : 1;
  if (len < 5.35) return h < 0.36 ? 2 : h < 0.62 ? 4 : h < 0.82 ? 3 : 0;
  if (len < 6.5) return h < 0.82 ? 3 : 4;
  const yellow = rgb[0] > 150 && rgb[1] > 105 && rgb[2] < rgb[1] * 0.72;
  if (len < 8.6) return yellow ? 7 : 5;
  if (len < 11.5) return yellow || h < 0.35 ? 7 : 5;
  return yellow ? 7 : 6;
}

/** The paint under the photo's haze and glare: averaged roof pixels are duller than paint, so greys go to the greys cars are sold in
 *  and colours get their strength back. */
function paint(r: number, g: number, b: number, seed: number): number[] {
  const l = (r * 0.3 + g * 0.59 + b * 0.11) / 255, hi = Math.max(r, g, b), lo = Math.min(r, g, b), sat = (hi - lo) / Math.max(hi, 1);
  const blue = b >= hi;                       // a roof mirrors the sky: a blue cast on grey is not paint
  if (sat < (blue ? 0.27 : 0.17)) {
    const v = l > 0.84 || (l > 0.66 && seed < 0.4) ? 0.92 : l > 0.50 ? 0.52 + 0.24 * seed : l > 0.33 ? 0.24 + 0.22 * seed : 0.08 + 0.10 * seed;
    const t = (seed - 0.5) * 0.03; return [v + t, v, v - t];
  }
  // (a red roof in the sun photographs pink)
  const top = Math.min(0.80, hi / 255 * 0.86), s = Math.min(0.92, sat * 1.9);
  return [r, g, b].map((c) => top * (1 - s * (hi - c) / Math.max(hi - lo, 1)));
}

export class Cars implements Drawable {
  visible = true;
  private have = new Set<string>();
  private tiles = new Map<string, Tile>();
  private pending = new Set<string>();
  private pipe!: GPURenderPipeline;
  private shadowPipe!: GPURenderPipeline;
  private underPipe!: GPURenderPipeline;
  private group!: GPUBindGroup;
  private vb!: GPUBuffer;
  private ib!: GPUBuffer;
  private kinds: Kind[] = [];
  private inst!: GPUBuffer;
  private counts = new Array(NAMES.length * LODS).fill(0) as number[];
  private offsets = new Array(NAMES.length * LODS).fill(0) as number[];
  private frame = 0;
  private at = [1e9, 0, 0, 0, 0, 0];
  /** how many of each version are in view: they come first */
  private seen = new Array(NAMES.length * LODS).fill(0) as number[];
  /** where the nearest and middle versions give way, m */
  lodAt = [32, 90];
  stats = { tiles: 0, cars: 0, pending: 0, tris: 0 };
  private dirty = false;
  /** the cars that drive (src/traffic.ts), sorted anew every frame */
  private mov?: { buf: GPUBuffer; data: Float32Array<ArrayBuffer>; counts: number[]; offsets: number[]; seen: number[]; bins: number[][]; out: number[][]; all: Float32Array };
  /** boats under way (src/boating.ts), drawn with them */
  boating?: Boating;
  /** places taken by something else (parked aircraft, src/props.ts) */
  taken?: (x: number, y: number) => boolean;

  constructor(private device: GPUDevice, private world: World, readonly traffic?: Traffic) {}

  async load(frameLayout: GPUBindGroupLayout) {
    const lay = this.world.meta.layers as unknown as Record<string, { tiles?: Record<string, number> } | undefined>;
    for (const k of Object.keys(lay.features?.tiles ?? {})) this.have.add(k);
    const d = this.device, base = "/assets/vehicles/vehicles";
    const [meta, bin, bmp] = await Promise.all([
      fetch(`${base}.json`).then((r) => r.json()) as Promise<{ vertices: number; indices: number; stride: number; kinds: Record<string, Kind> }>,
      fetch(`${base}.bin`).then((r) => r.arrayBuffer()),
      fetch(`${base}.png`).then((r) => r.blob()).then((b) => createImageBitmap(b, { colorSpaceConversion: "none", premultiplyAlpha: "none" })),
    ]);
    this.kinds = NAMES.map((n) => meta.kinds[n]);
    const split = meta.vertices * meta.stride;
    this.vb = buffer(d, new Uint8Array(bin, 0, split), GPUBufferUsage.VERTEX);
    this.ib = buffer(d, new Uint8Array(bin, split), GPUBufferUsage.INDEX);
    const tex = this.map(bmp);
    const bgl = d.createBindGroupLayout({ entries: [
      { binding: 0, visibility: GPUShaderStage.FRAGMENT, texture: { viewDimension: "2d-array" } },
      { binding: 1, visibility: GPUShaderStage.FRAGMENT, sampler: {} }] });
    this.group = d.createBindGroup({ layout: bgl, entries: [
      { binding: 0, resource: tex.createView({ dimension: "2d-array" }) },
      { binding: 1, resource: d.createSampler({ magFilter: "linear", minFilter: "linear", mipmapFilter: "linear", maxAnisotropy: 4 }) }] });
    this.inst = d.createBuffer({ size: MAX_CARS * FLOATS * 4, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST, label: "cars" });
    if (this.traffic) {
      const n = NAMES.length * LODS;
      this.mov = { buf: d.createBuffer({ size: MAX_MOVING * FLOATS * 4, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST, label: "moving cars" }), data: new Float32Array(MAX_MOVING * FLOATS), all: new Float32Array(MAX_MOVING * FLOATS),
        counts: new Array(n).fill(0), offsets: new Array(n).fill(0), seen: new Array(n).fill(0), bins: Array.from({ length: n }, () => []), out: Array.from({ length: n }, () => []) };
    }
    const mod = shader(d, SCENE_PRELUDE + carsWGSL, "cars.wgsl");
    const layout = d.createPipelineLayout({ bindGroupLayouts: [frameLayout, bgl] });
    const vbufs: GPUVertexBufferLayout[] = [
      { arrayStride: 24, attributes: [{ shaderLocation: 0, offset: 0, format: "float32x3" }, { shaderLocation: 1, offset: 12, format: "snorm8x4" }, { shaderLocation: 2, offset: 16, format: "unorm16x2" }, { shaderLocation: 3, offset: 20, format: "float32" }] },
      { arrayStride: FLOATS * 4, stepMode: "instance", attributes: [4, 5, 6, 7].map((l, i) => ({ shaderLocation: l, offset: i * 16, format: "float32x4" as const })) },
    ];
    this.pipe = d.createRenderPipeline({
      layout, label: "cars", vertex: { module: mod, entryPoint: "vs", buffers: vbufs },
      fragment: { module: mod, entryPoint: "fs", targets: [{ format: HDR_FORMAT }] },
      primitive: { topology: "triangle-list", cullMode: "none" },
      depthStencil: { format: DEPTH_FORMAT, depthWriteEnabled: true, depthCompare: "greater" }, multisample: { count: MSAA },
    });
    this.underPipe = d.createRenderPipeline({
      layout, label: "under cars", vertex: { module: mod, entryPoint: "vsUnder", buffers: [null, vbufs[1]] },
      fragment: { module: mod, entryPoint: "fsUnder", targets: [{ format: HDR_FORMAT, blend: {
        color: { srcFactor: "zero", dstFactor: "one-minus-src-alpha", operation: "add" }, alpha: { srcFactor: "zero", dstFactor: "one", operation: "add" } } }] },
      primitive: { topology: "triangle-list", cullMode: "none" },
      depthStencil: { format: DEPTH_FORMAT, depthWriteEnabled: false, depthCompare: "greater" }, multisample: { count: MSAA },
    });
    this.shadowPipe = d.createRenderPipeline({
      layout, label: "cars shadow", vertex: { module: mod, entryPoint: "vs", buffers: vbufs },
      primitive: { topology: "triangle-list", cullMode: "none" },
      depthStencil: { format: DEPTH_FORMAT, depthWriteEnabled: true, depthCompare: "less", depthBias: 2, depthBiasSlopeScale: 2 },
    });
  }

  /** the painted map: a strip of square pages, each a kind, into the layers of one texture with its smaller copies */
  private map(bmp: ImageBitmap): GPUTexture {
    const S = bmp.width, n = bmp.height / S, levels = Math.log2(S) - 2, d = this.device;
    const tex = d.createTexture({ label: "vehicle map", size: [S, S, n], mipLevelCount: levels, format: "rgba8unorm", usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
    // (alpha is one less the red lamps: a canvas only gives back what is opaque)
    const c = new OffscreenCanvas(S, bmp.height), g = c.getContext("2d", { willReadFrequently: true })!;
    g.drawImage(bmp, 0, 0);
    const px = g.getImageData(0, 0, S, bmp.height).data;
    for (let k = 0; k < n; k++) {
      let src = new Uint8Array(px.buffer, k * S * S * 4, S * S * 4), s = S;
      for (let l = 0; l < levels; l++) {
        d.queue.writeTexture({ texture: tex, mipLevel: l, origin: [0, 0, k] }, src as Uint8Array<ArrayBuffer>, { bytesPerRow: s * 4 }, [s, s, 1]);
        const h = s >> 1, o = new Uint8Array(h * h * 4);
        for (let y = 0; y < h; y++) for (let x = 0; x < h; x++) for (let q = 0; q < 4; q++) {
          const i = (y * 2 * s + x * 2) * 4 + q;
          o[(y * h + x) * 4 + q] = (src[i] + src[i + 4] + src[i + s * 4] + src[i + s * 4 + 4] + 2) >> 2;
        }
        src = o; s = h;
      }
    }
    return tex;
  }

  /** what never changes about each vehicle of a tile, and the ground it stands on */
  private place(t: Tile) {
    const o = t.inst ??= new Float32Array(t.cars.length * FLOATS), hgt = (x: number, y: number) => this.world.heightAt(x, y);
    const first = t.at < 0; t.at = this.frame;
    t.cars.forEach((c, i) => {
      const k = i * FLOATS, [x, y, deg, len, wid] = c, boat = !!c[8];
      if (first) {
        const kind = kindOf(len, wid, [c[5], c[6], c[7]], x, y, boat), K = this.kinds[kind], seed = hash(x, y, 2);
        const sl = Math.min(1.45, Math.max(0.72, len / K.length)), sw = boat ? Math.min(1.35, Math.max(0.72, wid / K.width)) : Math.min(1.07, Math.max(0.95, wid / K.width));
        // height goes with neither alone: a long car is not a tall one
        const sh = boat ? Math.sqrt(sl * sw) : Math.min(1.06, Math.max(0.95, 1 + (sl - 1) * 0.35));
        // (a hull is white or pale far more often than the average of its deck and seats says)
        const col = boat ? (seed < 0.8 ? [0.90, 0.90, 0.88] : paint(c[5], c[6], c[7], seed)) : paint(c[5], c[6], c[7], seed);
        const own = c[9] ? [c[5] / 255, c[6] / 255, c[7] / 255] : col;
        o.set([x, y, 0, deg, sl, sw, sh, kind, own[0], own[1], own[2], seed, 0, 0, boat ? 1 : 0, c[9] ? 1 : 0], k);
      }
      if (boat) { o[k + 2] = hgt(x, y); return; }
      const h = (deg * Math.PI) / 180, fx = Math.sin(h), fy = Math.cos(h), a = len * 0.3, b = wid * 0.42;
      const zf = hgt(x + fx * a, y + fy * a), zb = hgt(x - fx * a, y - fy * a), zr = hgt(x + fy * b, y - fx * b), zl = hgt(x - fy * b, y + fx * b);
      const lim = (v: number) => Math.min(0.22, Math.max(-0.22, v));
      o[k + 2] = (zf + zb + zr + zl) / 4; o[k + 12] = lim((zf - zb) / (2 * a)); o[k + 13] = lim((zr - zl) / (2 * b));
    });
  }

  private update(cam: ArrayLike<number>, fwd: ArrayLike<number>, halfAngle: number) {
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
      Promise.all([this.world.files.json(`f/${k}.json`).catch(() => null), this.traffic?.ready(k)]).then(([j]) => {
        this.pending.delete(k);
        const found = ((j?.cars ?? []) as number[][]), kerb = (this.traffic?.on ? this.traffic.kerbs(k) : []).filter((c) => !found.some((f) => (f[0] - c[0]) ** 2 + (f[1] - c[1]) ** 2 < 25));
        this.tiles.set(k, { key: k, cars: [...kerb, ...((j?.cars ?? []) as number[][]).filter((c) => !this.taken?.(c[0], c[1]) && !(this.traffic?.on && this.traffic.onLane(c[0], c[1]))), ...((j?.boats ?? []) as number[][]).map((b) => [...b, 1])], at: -1 });
        this.dirty = true;
      });
    }
    for (const k of [...this.tiles.keys()]) if (!want.has(k)) this.tiles.delete(k);
    this.stats.pending = this.pending.size + (this.dirty ? 1 : 0);
    // sorted anew when the camera has moved on; ground heights are read again every second (finer tiles keep arriving)
    const moved = Math.hypot(cam[0] - this.at[0], cam[1] - this.at[1], cam[2] - (this.at[2] ?? 0)) > 4 || fwd[0] * this.at[3] + fwd[1] * this.at[4] + fwd[2] * this.at[5] < 0.9992;
    let stale = false;
    for (const t of this.tiles.values()) if (t.at < 0 || this.frame - t.at >= 60) { this.place(t); stale = true; }
    if (!stale && !moved && !this.dirty) return;
    this.dirty = false; this.at = [cam[0], cam[1], cam[2], fwd[0], fwd[1], fwd[2]];
    const per: [Float32Array, number][][] = Array.from({ length: NAMES.length * LODS }, () => []);
    const out: [Float32Array, number][][] = per.map(() => []);
    // in view: inside a cone round the picture, 4 degrees wider for the turn until the next sorting
    const ca = Math.cos(Math.min(3.1, halfAngle + 0.07)), sa = Math.sin(Math.min(3.1, halfAngle + 0.07));
    let n = 0;
    for (const t of this.tiles.values()) for (let i = 0; i < t.cars.length; i++) {
      const v = t.inst!, k = i * FLOATS, dx = v[k] - cam[0], dy = v[k + 1] - cam[1], dz = v[k + 2] - cam[2], d2 = dx * dx + dy * dy;
      if (d2 > (v[k + 15] ? KERB_M * KERB_M : RANGE_M * RANGE_M) || n >= MAX_CARS) continue;
      const kind = v[k + 7], big = Math.max(1, this.kinds[kind].length / 5), d0 = Math.sqrt(d2 + dz * dz), d = d0 / big;
      const along = dx * fwd[0] + dy * fwd[1] + dz * fwd[2], off = Math.sqrt(Math.max(0, d0 * d0 - along * along)), inView = off * ca - along * sa < this.kinds[kind].length;
      if (!inView && d0 > 420) continue;          // (nor does its shadow reach the picture)
      (inView ? per : out)[kind * LODS + (d < this.lodAt[0] ? 0 : d < this.lodAt[1] ? 1 : 2)].push([v, k]);
      n++;
    }
    const all = new Float32Array(n * FLOATS);
    let o = 0, tris = 0;
    per.forEach((p, q) => {
      this.offsets[q] = o; this.seen[q] = p.length; this.counts[q] = p.length + out[q].length; tris += p.length * this.kinds[Math.floor(q / LODS)].lods[q % LODS][1] / 3;
      for (const l of [p, out[q]]) for (const [v, k] of l) {
        all.set(v.subarray(k, k + FLOATS), o * FLOATS);
        if (v[k + 15]) { const f = Math.min(1, (KERB_M - Math.hypot(v[k] - cam[0], v[k + 1] - cam[1])) / 70); if (f < 1) for (let c = 4; c < 7; c++) all[o * FLOATS + c] *= Math.max(f, 0.01); }
        o++;
      }
    });
    if (n) this.device.queue.writeBuffer(this.inst, 0, all);
    this.stats = { tiles: this.tiles.size, cars: n, pending: this.pending.size, tris };
  }

  /** the driving ones where they are now */
  private drive(cam: ArrayLike<number>, fwd: ArrayLike<number>, halfAngle: number, time: number) {
    const m = this.mov!, ca = Math.cos(Math.min(3.1, halfAngle)), sa = Math.sin(Math.min(3.1, halfAngle)); let n = 0;
    for (const b of m.bins) b.length = 0; for (const b of m.out) b.length = 0;
    const put = (x: number, y: number, z: number, h: number, slope: number, fade: number, a: { kind: number; scale: number; col: number[]; seed: number }, boat: number) => {
      if (n >= MAX_MOVING || fade <= 0.02) return;
      const dx = x - cam[0], dy = y - cam[1], dz = z - cam[2], d0 = Math.hypot(dx, dy, dz), big = Math.max(1, this.kinds[a.kind].length / 5), d = d0 / big;
      const along = dx * fwd[0] + dy * fwd[1] + dz * fwd[2], off = Math.sqrt(Math.max(0, d0 * d0 - along * along)), inView = off * ca - along * sa < this.kinds[a.kind].length;
      if (!inView && d0 > 160) return;
      const k = n * FLOATS, o = m.all, s = a.scale * fade;
      o[k] = x; o[k + 1] = y; o[k + 2] = z; o[k + 3] = (h * 180) / Math.PI; o[k + 4] = s; o[k + 5] = boat ? s : fade; o[k + 6] = boat ? s : fade; o[k + 7] = a.kind;
      o[k + 8] = a.col[0]; o[k + 9] = a.col[1]; o[k + 10] = a.col[2]; o[k + 11] = a.seed; o[k + 12] = slope; o[k + 13] = 0; o[k + 14] = boat; o[k + 15] = 0;
      (inView ? m.bins : m.out)[a.kind * LODS + (d < this.lodAt[0] ? 0 : d < this.lodAt[1] ? 1 : 2)].push(k); n++;
    };
    this.traffic!.each(cam, (x, y, z, h, slope, fade, a) => put(x, y, z, h, slope, fade, a, 0));
    this.boating?.each(time, cam, (x, y, z, h, fade, b) => put(x, y, z, h, 0, fade, { kind: 8 + b.kind, scale: b.scale, col: b.kind > 3 ? LINERS[b.kind - 4][Math.floor(b.seed * LINERS[b.kind - 4].length)] : HULLS[Math.floor(b.seed * (b.kind === 3 ? 4 : HULLS.length))], seed: b.seed }, 1));
    let o = 0;
    m.bins.forEach((b, q) => {
      m.offsets[q] = o; m.seen[q] = b.length; m.counts[q] = b.length + m.out[q].length;
      for (const l of [b, m.out[q]]) for (const k of l) { m.data.set(m.all.subarray(k, k + FLOATS), o * FLOATS); o++; }
    });
    if (n) this.device.queue.writeBuffer(m.buf, 0, m.data, 0, n * FLOATS);
  }

  prepare(_enc: GPUCommandEncoder, ctx: FrameContext) {
    this.frame++;
    if (this.mov && this.kinds.length) {
      const p = ctx.cam.pos;
      this.traffic!.step(ctx.time, p, p[2] - this.world.heightAt(p[0], p[1]));
      if (this.visible) this.drive(p, ctx.cam.forward, Math.atan(Math.tan(ctx.cam.fovY / 2) * Math.hypot(1, ctx.cam.aspect)), ctx.time);
    }
    if (this.visible) this.update(ctx.cam.pos, ctx.cam.forward, Math.atan(Math.tan(ctx.cam.fovY / 2) * Math.hypot(1, ctx.cam.aspect)));
  }

  /** the parked ones and the driving ones: the same models from two lists */
  private sets() {
    const m = this.mov, a = [{ buf: this.inst, counts: this.counts, offsets: this.offsets, seen: this.seen }];
    return m ? [...a, m] : a;
  }

  /** the dark on the ground under them: drawn once the ground is there */
  readonly under: Drawable = { draw: (pass, g, mode) => {
    if (mode !== "main" || !this.visible || !this.kinds.length) return;
    pass.setPipeline(this.underPipe); pass.setBindGroup(0, g); pass.setBindGroup(1, this.group);
    for (const s of this.sets()) {
      pass.setVertexBuffer(1, s.buf);
      for (let q = 0; q < 8 * LODS; q++) if (s.seen[q] && (q % LODS < 2 || q >= 5 * LODS)) pass.draw(6, s.seen[q], 0, s.offsets[q]);
    }
  } };

  draw(pass: GPURenderPassEncoder, g: GPUBindGroup, mode: "main" | "shadow", cascade = 0) {
    if (!this.visible || !this.kinds.length || (mode === "shadow" && cascade > 1)) return;
    pass.setPipeline(mode === "main" ? this.pipe : this.shadowPipe);
    pass.setBindGroup(0, g); pass.setBindGroup(1, this.group);
    pass.setVertexBuffer(0, this.vb); pass.setIndexBuffer(this.ib, "uint16");
    for (const s of this.sets()) {
      pass.setVertexBuffer(1, s.buf);
      for (let q = 0; q < s.counts.length; q++) {
        const count0 = (mode === "main" ? s.seen : s.counts)[q];
        if (!count0) continue;
        const lod = q % LODS;
        const [first, count, base] = this.kinds[(q - lod) / LODS].lods[mode === "shadow" ? cascade === 0 && lod === 0 ? 1 : 2 : lod];
        pass.drawIndexed(count, count0, first, base, s.offsets[q]);
      }
    }
  }
}
