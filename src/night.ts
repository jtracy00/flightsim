// Lights after dark (WORKPLAN 17): street lights, houses, parking lots, airfields, traffic, the jet's own, and the glow of the
// towns round the region. Every lamp is a point with a luminous intensity: from afar it covers a pixel or two whose brightness
// falls with the square of the distance, as in an eye or a camera, and it lights the ground through a set of maps round
// the camera (render_common.wgsl lampLight) that every surface reads.
// Where lamps stand: along the region's roads, as many as the satellite sees light there (night.png, tools/rb/night.py: country
// roads stay dark); at runways by the FAA's own list of what each has; taxiway lights from night.json.
import { giveWay } from "./slice";
import { DEPTH_FORMAT, HDR_FORMAT, MSAA, SCENE_PRELUDE } from "./frame";
import { shader } from "./gpu";
import type { Drawable, FrameContext } from "./renderer";
import type { World } from "./world";
import type { Traffic } from "./traffic";
import frameWGSL from "./shaders/frame.wgsl?raw";
import wgsl from "./shaders/night.wgsl?raw";

type C3 = [number, number, number];
/** lamp colours, linear, seen by a camera balanced between the two: high-pressure sodium, warm and neutral LED, tungsten */
const HPS: C3 = [1, 0.46, 0.11], LED: C3 = [1, 0.95, 0.76], WARM: C3 = [1, 0.70, 0.36], WHITE: C3 = [1, 0.74, 0.42];
const RED: C3 = [1, 0.03, 0.01], GREEN: C3 = [0.04, 1, 0.28], BLUE: C3 = [0.03, 0.14, 1], AMBER: C3 = [1, 0.42, 0.02], OFF: C3 = [0, 0, 0];

const STRIDE = 40;                 // bytes a lamp (night.wgsl L)
const NEAR_MAX = 3000;
const JET_MAX = 16;                // the last places in the lamp buffer are the jet's
const SPRITES = 1 << 18, BEAMS = 1 << 13;      // most lights and headlight pools drawn at once
/** maps of the light on the ground: metres per texel; each MAP texels square */
const TEXELS = [1, 4, 16, 64], MAP = 1024;
const FAR_KM = 110;                // towns beyond the region drawn from the satellite's picture
const FEET = 0.3048;

/** how a lamp shines. beam 0: downward (street light), 1: all round, > 1: along dir and back, narrower as it grows, -1: PAPI (dir z: its angle)
 *  flash 0 steady, 1..2 sequenced flasher (phase), 3..4 red beacon (phase), 5..6 double strobe */
export interface Lamp { x: number; y: number; h: number; I: number; f: C3; b?: C3; dx?: number; dy?: number; beam?: number; flash?: number }
interface Chunk { x: number; y: number; r: number; first: number; n: number; pools: number; zAt: number; near: boolean }

const rand = (a: number, b: number, c = 0) => { let h = (Math.imul(a | 0, 374761393) + Math.imul(b | 0, 668265263) + Math.imul(c | 0, 1274126177)) | 0; h = Math.imul(h ^ (h >>> 13), 1274126177); return ((h ^ (h >>> 16)) >>> 0) / 4294967296; };

export class NightLights implements Drawable {
  visible = true;
  /** 0 off (day), 1 on: set each frame from the sun's height (renderer.ts) */
  level = 0;
  private jet = new ArrayBuffer(STRIDE * JET_MAX);
  readonly map: GPUTexture;
  /** the towns' light, blurred, 2 km pixels (sky glow, cloud bases); world m of its half side */
  glow: GPUTexture;
  glowHalf = 0;
  /** per map: centre x, y, half side, the height its lamps' own are measured from (Frame.lamp) */
  readonly windows = new Float32Array(16);
  stats = { lamps: 0, cars: 0, chunks: 0, ready: false };
  private pipe: GPURenderPipeline;
  private poolPipe: GPURenderPipeline;
  private cull: GPUComputePipeline[];
  private cullLayout: GPUBindGroupLayout;
  private cullG?: GPUBindGroup;
  private drawG: GPUBindGroup;
  private out: GPUBuffer[];
  private args: GPUBuffer;
  private beamPipe: GPURenderPipeline;
  private lamps?: GPUBuffer;
  private data!: ArrayBuffer;
  private f32!: Float32Array;
  private hts!: Float32Array;
  private chunks: Chunk[] = [];
  private cars?: GPUBuffer;
  private carChunks: { x: number; y: number; r: number; first: number; n: number }[] = [];
  private poolU: GPUBuffer[];
  private poolG: GPUBindGroup[];
  private drawn = TEXELS.map(() => "");
  private views: GPUTextureView[];
  private building = false;
  private cursor = 0;
  private z0 = 0;                    // the maps' lamp heights are from here: the region's middle
  private version = 0;
  private sat?: { px: Uint8ClampedArray; n: number; half: number };

  constructor(private device: GPUDevice, private world: World, private base: string, layout: GPUBindGroupLayout, map: GPUTexture, private frame: GPUBuffer) {
    const d = device, U = GPUBufferUsage, cut = (a: string, b: string) => wgsl.slice(wgsl.indexOf(a), wgsl.indexOf(b));
    this.map = map;
    this.views = TEXELS.map((_, k) => map.createView({ dimension: "2d", baseArrayLayer: k, arrayLayerCount: 1 }));
    this.glow = d.createTexture({ size: [1, 1], format: "rgba8unorm", usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
    // the pass that finds what is in view
    const V = GPUShaderStage.COMPUTE, ty: GPUBufferBindingType[] = ["uniform", "read-only-storage", "read-only-storage", "storage", "storage", "storage"];
    this.cullLayout = d.createBindGroupLayout({ entries: ty.map((type, binding) => ({ binding, visibility: V, buffer: { type } })) });
    const cm = shader(d, frameWGSL + cut("//CULL", "//DRAW"), "night cull");
    this.cull = ["lamps", "cars"].map((entryPoint) => d.createComputePipeline({ label: `cull ${entryPoint}`, layout: d.createPipelineLayout({ bindGroupLayouts: [this.cullLayout] }), compute: { module: cm, entryPoint } }));
    this.out = [SPRITES, BEAMS].map((n) => d.createBuffer({ size: n * 32, usage: U.STORAGE, label: "lights in view" }));
    this.args = d.createBuffer({ size: 32, usage: U.STORAGE | U.INDIRECT | U.COPY_DST });
    // the scene's
    const mod = shader(d, SCENE_PRELUDE + cut("//DRAW", "//POOLS"), "night.wgsl");
    const dl = d.createBindGroupLayout({ entries: [0, 1].map((binding) => ({ binding, visibility: GPUShaderStage.VERTEX, buffer: { type: "read-only-storage" as const } })) });
    this.drawG = d.createBindGroup({ layout: dl, entries: this.out.map((buffer, binding) => ({ binding, resource: { buffer } })) });
    const add: GPUBlendState = { color: { srcFactor: "one", dstFactor: "one", operation: "add" }, alpha: { srcFactor: "zero", dstFactor: "one", operation: "add" } };
    const scene = (label: string, vs: string, fs: string) => d.createRenderPipeline({
      label, layout: d.createPipelineLayout({ bindGroupLayouts: [layout, dl] }), vertex: { module: mod, entryPoint: vs },
      fragment: { module: mod, entryPoint: fs, targets: [{ format: HDR_FORMAT, blend: add }] }, primitive: { topology: "triangle-list" },
      depthStencil: { format: DEPTH_FORMAT, depthWriteEnabled: false, depthCompare: "greater" }, multisample: { count: MSAA } });
    this.pipe = scene("lamps", "vsLamp", "fsLamp");
    this.beamPipe = scene("headlight beams", "vsBeam", "fsBeam");
    const vb: GPUVertexBufferLayout[] = [{ arrayStride: STRIDE, stepMode: "instance", attributes: [
      { shaderLocation: 0, offset: 0, format: "float32x4" }, { shaderLocation: 1, offset: 16, format: "float32x4" },
      { shaderLocation: 2, offset: 32, format: "unorm8x4" }, { shaderLocation: 3, offset: 36, format: "unorm8x4" }] }];
    const pl = d.createBindGroupLayout({ entries: [{ binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: {} }] });
    const all: GPUBlendState = { color: { srcFactor: "one", dstFactor: "one", operation: "add" }, alpha: { srcFactor: "one", dstFactor: "one", operation: "add" } };
    const pm = shader(d, wgsl.slice(wgsl.indexOf("//POOLS")), "night pools");
    this.poolPipe = d.createRenderPipeline({
      label: "lamp pools", layout: d.createPipelineLayout({ bindGroupLayouts: [pl] }), vertex: { module: pm, entryPoint: "vsPool", buffers: vb },
      fragment: { module: pm, entryPoint: "fsPool", targets: [{ format: "rgba16float", blend: all }] }, primitive: { topology: "triangle-list" } });
    this.poolU = TEXELS.map(() => d.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST }));
    this.poolG = this.poolU.map((buffer) => d.createBindGroup({ layout: pl, entries: [{ binding: 0, resource: { buffer } }] }));
    TEXELS.forEach((t, k) => { this.windows[k * 4 + 2] = -1; void t; });
  }

  /** share of light the satellite saw at a point, 0-1 (1 everywhere in a region without its picture) */
  lit(x: number, y: number): number {
    const s = this.sat;
    if (!s) return 0.5;
    const i = Math.floor((x + s.half) / (2 * s.half) * s.n), j = Math.floor((s.half - y) / (2 * s.half) * s.n);
    return i < 0 || j < 0 || i >= s.n || j >= s.n ? 0 : s.px[(j * s.n + i) * 4] / 255;
  }

  /** open water in the coarse satellite picture round the region (its alpha), 160 m pixels: no far lamps on it */
  private sea = new Map<string, Uint8ClampedArray>();
  private async loadSea() {
    const L = 4, S = this.world.meta.root / 2 ** L, H = this.world.meta.root / 2, R = FAR_KM * 1000, packed = !!this.world.meta.pack;
    for (let j = Math.floor((H - R) / S); j <= (H + R) / S; j++) for (let i = Math.floor((H - R) / S); i <= (H + R) / S; i++) {
      const b = await this.world.files.bitmap("c", L, i, j).catch(() => null);
      if (!b) continue;
      const g = new OffscreenCanvas(b.width, b.height).getContext("2d", { willReadFrequently: true })!;
      g.drawImage(b, 0, 0);
      const px = g.getImageData(1, 1, 256, 256).data, a = new Uint8ClampedArray(65536);
      for (let k = 0; k < 65536; k++) a[k] = packed ? 255 - px[k * 4 + 3] : px[k * 4 + 3];
      this.sea.set(`${i}_${j}`, a);
    }
  }
  private wet(x: number, y: number): boolean {
    const S = this.world.meta.root / 16, H = this.world.meta.root / 2, u = (x + H) / S, v = (y + H) / S, i = Math.floor(u), j = Math.floor(v);
    const a = this.sea.get(`${i}_${j}`);
    return !!a && a[Math.min(255, Math.floor((1 - v + j) * 256)) * 256 + Math.floor((u - i) * 256)] > 110;
  }

  /** on a runway or in the clear ground round it: no street lamps there */
  byRunway(x: number, y: number): boolean {
    for (const r of this.world.runways) {
      const L = Math.hypot(r.b[0] - r.a[0], r.b[1] - r.a[1]), ux = (r.b[0] - r.a[0]) / L, uy = (r.b[1] - r.a[1]) / L, dx = x - r.a[0], dy = y - r.a[1];
      const u = dx * ux + dy * uy, v = Math.abs(dx * uy - dy * ux);
      if (u > -350 && u < L + 350 && v < r.width_m / 2 + 75) return true;
    }
    return false;
  }

  private satJob?: Promise<void>;
  /** the satellite's picture, read once: what stands along the roads by day hangs on it too (src/props.ts) */
  loadSat(): Promise<void> { return this.satJob ??= this.readSat((this.world.meta as unknown as { files_extra?: string[] }).files_extra ?? []); }
  private async readSat(extra: string[]) {
    if (extra.includes("night.json")) {
      const t = ((await (await fetch(`${this.base}/night.json`)).json()) as { tunnel?: number[] }).tunnel ?? [];
      for (let i = 0; i + 1 < t.length; i += 2) this.tunnel.add(`${t[i]}_${t[i + 1]}`);
    }
    if (!extra.includes("night.png")) return;
    const bmp = await createImageBitmap(await (await fetch(`${this.base}/night.png`)).blob(), { colorSpaceConversion: "none" });
    const n = bmp.width, c = new OffscreenCanvas(n, n), g = c.getContext("2d", { willReadFrequently: true })!;
    g.drawImage(bmp, 0, 0);
    const half = (this.world.meta as unknown as { night?: { half_m: number } }).night?.half_m ?? 170000;
    this.sat = { px: g.getImageData(0, 0, n, n).data, n, half };
    // the glow: light thrown up, summed over 2 km and spread by the air
    const m = n >> 2, a = new Float32Array(m * m);
    for (let j = 0; j < m * 4; j++) for (let i = 0; i < m * 4; i++) { const v = this.sat.px[(j * n + i) * 4] / 255; a[(j >> 2) * m + (i >> 2)] += v * v / 16; }
    const blur = (src: Float32Array, r: number) => {
      const w = Array.from({ length: 2 * r + 1 }, (_, k) => Math.exp(-((k - r) ** 2) / (r * r / 2))), s = w.reduce((p, q) => p + q);
      let b = src;
      for (const [sx, sy] of [[1, 0], [0, 1]]) { const o = new Float32Array(m * m); for (let j = 0; j < m; j++) for (let i = 0; i < m; i++) { let v = 0; for (let k = -r; k <= r; k++) { const x = i + k * sx, y = j + k * sy; if (x >= 0 && y >= 0 && x < m && y < m) v += b[y * m + x] * w[k + r]; } o[j * m + i] = v / s; } b = o; }
      return b;
    };
    const near = blur(a, 1), wide = blur(a, 4), px = new Uint8Array(m * m * 4);
    for (let k = 0; k < m * m; k++) { px[k * 4] = Math.min(255, near[k] * 255); px[k * 4 + 1] = Math.min(255, wide[k] * 255); px[k * 4 + 3] = 255; }
    this.glow = this.device.createTexture({ size: [m, m], format: "rgba8unorm", usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
    this.device.queue.writeTexture({ texture: this.glow }, px, { bytesPerRow: m * 4 }, [m, m]);
    this.glowHalf = half;
  }

  /** the lamp type runs by neighbourhood: a city changes its lamps district by district */
  private lampColour(x: number, y: number, city: boolean): C3 {
    const d = rand(Math.floor(x / 700), Math.floor(y / 700), 3), own = rand(Math.round(x), Math.round(y), 4);
    return (own < 0.86 ? d : own * 7 % 1) < (city ? 0.86 : 0.52) ? LED : HPS;
  }
  private get city() { return !!(this.world.meta.layers as unknown as { buildings?: { dense_urban?: boolean } }).buildings?.dense_urban; }

  /** the street lamps of one road tile, foot and head (loadSat first), and its roads */
  async roadLamps(d: { s?: number[][]; r?: number[][] }, f?: { paint?: number[][]; cars?: number[][] } | null) {
    // the lines found in the photo say how wide a road really is: a post stands clear of the outermost
    const paint = new Map<string, number[]>(), at = (x: number, y: number) => `${Math.floor(x / 14)}_${Math.floor(y / 14)}`;
    for (const q of f?.paint ?? []) for (let i = 3; i + 3 < q.length; i += 2) {
      const n = Math.max(1, Math.ceil(Math.hypot(q[i + 2] - q[i], q[i + 3] - q[i + 1]) / 5));
      for (let k = 0; k < n; k++) { const x = q[i] + (q[i + 2] - q[i]) * k / n, y = q[i + 1] + (q[i + 3] - q[i + 1]) * k / n, c = at(x, y); let a = paint.get(c); if (!a) paint.set(c, a = []); a.push(x, y); }
    }
    const kerb = (x: number, y: number, nx: number, ny: number): number => {      // how much farther out, m
      let out = 0;
      for (let a = -1; a < 2; a++) for (let b = -1; b < 2; b++) { const l = paint.get(at(x + a * 14, y + b * 14)); if (l) for (let k = 0; k < l.length; k += 2) {
        const dx = l[k] - x, dy = l[k + 1] - y, u = dx * nx + dy * ny;
        if (Math.abs(dx * ny - dy * nx) < 6 && u > -1.5 && u < 13) out = Math.max(out, u + 1.8);
      } }
      return out;
    };
    const city = this.city, list: { cls: number; w: number; p: number[]; city: boolean }[] = [], poles: (Lamp & { px: number; py: number })[] = [];
    for (const q of d.s ?? []) list.push({ cls: 2, w: 2 * q[0], p: q.slice(2), city: true });
    const served = new Set<string>();       // 24 m cells a fitted street runs through: the map's own line of it is left out
    const g = giveWay();
    for (const s of list) { if (g.due()) await g.next(); walk(s.p, 12, (x, y) => { for (let a = -1; a < 2; a++) for (let b = -1; b < 2; b++) served.add(`${Math.floor(x / 16) + a}_${Math.floor(y / 16) + b}`); }); }
    for (const q of d.r ?? []) if (q[0] <= 6) for (const p of this.above(q.slice(2))) list.push({ cls: q[0], w: q[1], p, city: false });
    const pole = new Set<string>();         // no two lamps within a few metres where streets meet
    for (let n = 0; n < list.length; n++) {
      if (g.due()) await g.next();
      const s = list[n], dense = s.city || city;
      const step = s.city ? 30 : s.cls <= 1 ? 48 : s.cls === 3 ? 45 : s.cls === 6 ? 70 : 52;
      const side0 = rand(n, s.p.length, Math.round(s.p[0]));
      let k = 0;
      walk(s.p, step, (x, y, dx, dy) => {
        k++;
        if (!s.city && served.has(`${Math.floor(x / 16)}_${Math.floor(y / 16)}`)) return;
        const v = this.lit(x, y), major = s.cls <= 1 || s.cls === 3;
        const p = dense ? 0.97 : Math.min(0.96, Math.max(0, (v - (major ? 0.10 : 0.20)) / (major ? 0.35 : 0.5)));
        if (rand(Math.round(x), Math.round(y), 9) > p) return;
        const side = (s.city || s.w > 12 ? (k & 1 ? 1 : -1) : side0 < 0.5 ? 1 : -1), o = s.w / 2 + 0.3;
        let px = x + dy * side * o, py = y - dx * side * o;
        const more = kerb(px, py, dy * side, -dx * side);
        if (more > 9) return;                  // (another road beside it)
        px += dy * side * more; py -= dx * side * more;
        const ck = `${Math.round(px / 14)}_${Math.round(py / 14)}`;
        if (pole.has(ck) || this.byRunway(px, py)) return;
        pole.add(ck);
        const h = major ? 11 : 8.5;
        // the wide avenues carry the light; side streets have smaller lamps behind trees and house fronts, no two alike
        const wide = s.city ? Math.min(1.5, Math.max(0.35, (s.w - 6) / 9)) : 1, own = 0.35 + 1.5 * rand(Math.round(px), Math.round(py), 8) ** 2;
        // the head hangs ~1.8 m out over the road
        poles.push({ px, py, x: px - dy * side * 1.8, y: py + dx * side * 1.8, h, I: (major ? 330 : 170) * (dense ? 0.75 * wide * own : 1) * (0.8 + 0.4 * rand(k, n, 5)), f: this.lampColour(x, y, dense) });
      });
    }
    return { list, poles };
  }
  /** the parts of a road that do not run through a tunnel under water (night.json, tools/rb/night.py) */
  above(p: number[]): number[][] {
    if (!this.tunnel.size) return [p];
    const out: number[][] = [];
    let run: number[] = [];
    const cut = () => { if (run.length > 2) out.push(run); run = []; };
    for (let i = 0; i + 3 < p.length; i += 2) {
      const n = Math.max(1, Math.ceil(Math.hypot(p[i + 2] - p[i], p[i + 3] - p[i + 1]) / 10));
      let was = false;                       // the last point laid is the piece's own middle one: moved on instead of doubled
      for (let k = 0; k < n; k++) {
        const at = (f: number) => [p[i] + (p[i + 2] - p[i]) * f, p[i + 1] + (p[i + 3] - p[i + 1]) * f], [mx, my] = at((k + 0.5) / n);
        if (this.tunnel.has(`${Math.floor(mx / 20)}_${Math.floor(my / 20)}`)) { cut(); was = false; continue; }
        if (!run.length) run.push(...at(k / n));
        if (was) run.length -= 2;
        run.push(...at((k + 1) / n));
        was = true;
      }
    }
    cut();
    return out;
  }
  private tunnel = new Set<string>();
  /** the lamps of the parking lots of one feature tile: a lot is where cars stand together; the pole stands clear of them */
  lotLamps(d: { cars?: number[][] } | null): Lamp[] {
    const cell = new Map<string, [number, number, number]>(), out: Lamp[] = [], cars = d?.cars ?? [];
    if (this.city) return out;
    for (const c of cars) { const k = `${Math.floor(c[0] / 36)}_${Math.floor(c[1] / 36)}`, v = cell.get(k) ?? [0, 0, 0]; v[0] += c[0]; v[1] += c[1]; v[2]++; cell.set(k, v); }
    for (const [sx, sy, n] of cell.values()) if (n >= 3) {
      const x = sx / n, y = sy / n, near = cars.filter((c) => Math.hypot(c[0] - x, c[1] - y) < 24);
      for (let k = 0; k < 40; k++) {
        const X = x + 0.65 * k * Math.cos(k * 2.4) / 2, Y = y + 0.65 * k * Math.sin(k * 2.4) / 2;
        if (near.some((c) => Math.hypot(c[0] - X, c[1] - Y) < 3.4)) continue;
        out.push({ x: X, y: Y, h: 10, I: 420, f: this.lampColour(x, y, false) === HPS ? WHITE : LED });
        break;
      }
    }
    return out;
  }

  /** Place every lamp (once, at the first dusk). */
  private async build() {
    this.building = true;
    const t0 = performance.now(), W = this.world, meta = W.meta, extra = (meta as unknown as { files_extra?: string[] }).files_extra ?? [];
    await this.loadSat();
    await this.loadSea();
    this.onGlow?.();
    const lay = meta.layers as unknown as Record<string, { tiles?: Record<string, number> } | undefined>;
    const S = meta.root / 512, H = meta.root / 2, half = (meta as unknown as { region?: { half_m: number } }).region?.half_m ?? 12000;
    const lamps = new Map<string, Lamp[]>(), cars = new Map<string, number[]>();
    // chunks of one tile inside the region, of 8 outside
    const put = (l: Lamp) => { const s = Math.max(Math.abs(l.x), Math.abs(l.y)) < half ? S : S * 8, k = `${s}_${Math.floor((l.x + H) / s)}_${Math.floor((l.y + H) / s)}`; let a = lamps.get(k); if (!a) lamps.set(k, a = []); a.push(l); };
    const get = (p: string) => W.files.json(p).catch(() => null);
    const city = this.city;

    const roads = async (key: string) => {
      const d = await get(`r/${key}.json`);
      if (!d) return;
      const { list, poles } = await this.roadLamps(d, await get(`f/${key}.json`));
      for (const l of poles) put(l);
      list.forEach((s, n) => {
        const dense = s.city || city;
        // traffic: both ways, each on its own side; spacing and speed by the road's class
        const v0 = this.lit(s.p[0], s.p[1]);
        const gap = s.city ? Math.min(260, Math.max(28, 800 / Math.max(3, s.w - 5))) : s.cls === 0 ? 85 : s.cls === 1 ? 260 - 150 * v0 : s.cls === 3 ? 400 : s.cls === 2 ? (dense ? 110 : 1500 - 900 * v0) : 0;
        if (gap) for (const back of [false, true]) {
          const pts: number[] = [];
          if (back) for (let i = s.p.length - 2; i >= 0; i -= 2) pts.push(s.p[i], s.p[i + 1]); else pts.push(...s.p);
          let u = 0;
          const seed = rand(n, back ? 1 : 0, Math.round(s.p[0] + s.p[1])) * 1000, speed = s.city || dense ? 9 : s.cls === 0 ? 29 : s.cls === 1 ? 22 : 13;
          let a = cars.get(key); if (!a) cars.set(key, a = []);
          for (let i = 0; i + 3 < pts.length; i += 2) {
            const L = Math.hypot(pts[i + 2] - pts[i], pts[i + 3] - pts[i + 1]), parts = Math.max(1, Math.ceil(L / 60));
            for (let q = 0; q < parts; q++) {
              const f0 = q / parts, f1 = (q + 1) / parts, l = L / parts;
              for (let slot = 0; slot <= Math.ceil(l / gap); slot++)
                a.push(pts[i] + (pts[i + 2] - pts[i]) * f0, pts[i + 1] + (pts[i + 3] - pts[i + 1]) * f0, 0, u, pts[i] + (pts[i + 2] - pts[i]) * f1, pts[i + 1] + (pts[i + 3] - pts[i + 1]) * f1, 0, l, speed, gap, seed, slot + (Math.max(1.6, s.w / 4) / 100));
              u += l;
            }
          }
        }
      });
    };
    const houses = async (key: string) => {
      const d = await get(`b/${key}.json`);
      for (const b of (d?.b ?? []) as { t: number; e: number; o: number[]; s: number }[]) {
        const o = b.o, n = o.length / 2, r = (k: number) => rand(b.s, Math.round(o[0]), k);
        const e = Math.floor(r(1) * n), f = (e + 1) % n, ax = o[e * 2], ay = o[e * 2 + 1], bx = o[f * 2], by = o[f * 2 + 1], L = Math.hypot(bx - ax, by - ay) || 1;
        let area = 0, cx = 0, cy = 0;
        for (let i = 0; i < n; i++) { const j = (i + 1) % n; area += o[i * 2] * o[j * 2 + 1] - o[j * 2] * o[i * 2 + 1]; cx += o[i * 2] / n; cy += o[i * 2 + 1] / n; }
        area = Math.abs(area) / 2;
        // out from the wall, away from the middle
        let nx = (by - ay) / L, ny = -(bx - ax) / L;
        const mx = (ax + bx) / 2, my = (ay + by) / 2;
        if ((mx - cx) * nx + (my - cy) * ny < 0) { nx = -nx; ny = -ny; }
        if (b.t === 0) { if (area > 60 && r(2) < 0.42) put({ x: mx + nx * 0.6, y: my + ny * 0.6, h: 2.6, I: 5 + 7 * r(3), f: r(4) < 0.7 ? WARM : WHITE }); }
        else if (!city && area > 350) {        // wall packs over the doors and drives of shops, schools, plants
          for (let i = 0; i < n; i++) {
            const j = (i + 1) % n, l = Math.hypot(o[j * 2] - o[i * 2], o[j * 2 + 1] - o[i * 2 + 1]);
            for (let q = 0; q < Math.floor(l / 30 + r(20 + i)); q++) {
              if (r(40 + i * 7 + q) > 0.6) continue;
              const t = (q + 0.5) / Math.max(1, Math.floor(l / 30 + 1)), X = o[i * 2] + (o[j * 2] - o[i * 2]) * t, Y = o[i * 2 + 1] + (o[j * 2 + 1] - o[i * 2 + 1]) * t;
              let wx = (o[j * 2 + 1] - o[i * 2 + 1]) / (l || 1), wy = -(o[j * 2] - o[i * 2]) / (l || 1);
              if ((X - cx) * wx + (Y - cy) * wy < 0) { wx = -wx; wy = -wy; }
              put({ x: X + wx, y: Y + wy, h: Math.min(5.5, Math.max(3, b.e - 0.8)), I: 30 + 25 * r(60 + q), f: r(5) < 0.7 ? LED : HPS });
            }
          }
        }
      }
    };
    const lots = async (key: string) => { for (const l of this.lotLamps(await get(`f/${key}.json`))) put(l); };
    const jobs: (() => Promise<void>)[] = [];
    for (const k of Object.keys(lay.roads?.tiles ?? {})) jobs.push(() => roads(k));
    for (const k of Object.keys(lay.buildings?.tiles ?? {})) jobs.push(() => houses(k));
    for (const k of Object.keys(lay.features?.tiles ?? {})) jobs.push(() => lots(k));
    // a few at a time, between frames
    for (let i = 0; i < jobs.length; i += 6) { await Promise.all(jobs.slice(i, i + 6).map((j) => j())); await new Promise((r) => setTimeout(r, 0)); }

    this.z0 = Math.round(W.heightAt(0, 0));
    this.airfields(put);
    if (extra.includes("night.json")) {
      const a = await (await fetch(`${this.base}/night.json`)).json() as { taxi: number[]; mast: number[] };
      for (let i = 0; i < a.taxi.length; i += 2) put({ x: a.taxi[i], y: a.taxi[i + 1], h: 0.35, I: 16, f: BLUE, beam: 1 });
      for (let i = 0; i < a.mast.length; i += 2) put({ x: a.mast[i], y: a.mast[i + 1], h: 26, I: 3400, f: rand(i, 1) < 0.6 ? WARM : LED });
    }
    // the towns beyond the region, from the satellite's picture
    if (this.sat) {
      const R = FAR_KM * 1000, p = 500;
      const have = new Map<string, number>();      // blocks inside the region that its own roads and houses already light
      for (const a of lamps.values()) for (const l of a) if (!l.beam) { const k = `${Math.floor(l.x / p)}_${Math.floor(l.y / p)}`; have.set(k, (have.get(k) ?? 0) + 1); }
      const lines = Object.keys(lay.roads?.tiles ?? {}).length > 0;
      for (let y = -R; y < R; y += p) for (let x = -R; x < R; x += p) {
        const v = this.lit(x + p / 2, y + p / 2), d = Math.hypot(x, y);
        // inside: only where a bright district of a big city has no lamps of its own (its roads end before its buildings do)
        if (Math.max(Math.abs(x + p / 2), Math.abs(y + p / 2)) < half && lines && (!city || v < 0.45 || (have.get(`${Math.floor(x / p)}_${Math.floor(y / p)}`) ?? 0) > 12)) continue;
        if (v < 0.06 || d > R) continue;
        // farther out fewer and stronger, so the light of a town stays what it is
        const out = Math.max(Math.abs(x + p / 2), Math.abs(y + p / 2)) - half;
        // next to the region as many as it has itself, thinning out over 12 km
        const near = Math.min(1, Math.max(0, 1 - out / 12000)) ** 2, more = 1 + near * 6 * v;
        const far = d > 60000 ? 4 : d > 30000 ? 2 : 1, n = Math.floor((1 + 13 * v * v) * more / far + rand(x / p, y / p, 1));
        // streets: each quarter of a town has its own grid, and most of its lamps stand along it
        const bx = Math.floor(x / 2500), by = Math.floor(y / 2500), th = rand(bx, by, 2) * 1.57, ct = Math.cos(th), st = Math.sin(th);
        for (let k = 0; k < n; k++) {
          let X = x + p * rand(x / p, y / p, 10 + k), Y = y + p * rand(x / p, y / p, 210 + k);
          if (v > 0.25 && rand(x / p, y / p, 410 + k) < 0.75) {
            let a = X * ct + Y * st, b = Y * ct - X * st;
            if (rand(x / p, y / p, 610 + k) < 0.6) a = Math.round(a / 190) * 190; else b = Math.round(b / 95) * 95;
            X = a * ct - b * st; Y = a * st + b * ct;
          }
          if (!this.wet(X, Y)) put({ x: X, y: Y, h: 9, I: far * (170 + 420 * v * rand(x / p, y / p, 810 + k) ** 2), f: this.lampColour(x + k * 41, y, false) });
        }
      }
    }

    // pools first in every chunk: only lamps that light the ground go into the maps
    const isPool = (l: Lamp) => (l.beam ?? 0) === 0;
    let N = 0;
    for (const a of lamps.values()) N += a.length;
    this.data = new ArrayBuffer((N + JET_MAX) * STRIDE); this.f32 = new Float32Array(this.data); this.hts = new Float32Array(N);
    let o = 0;
    for (const a of lamps.values()) {
      a.sort((p, q) => Number(isPool(q)) - Number(isPool(p)));
      let x0 = 1e9, y0 = 1e9, x1 = -1e9, y1 = -1e9;
      const first = o;
      for (const l of a) {
        write(this.f32, new Uint8Array(this.data), o, l, 0); this.hts[o] = l.h; o++;
        x0 = Math.min(x0, l.x); x1 = Math.max(x1, l.x); y0 = Math.min(y0, l.y); y1 = Math.max(y1, l.y);
      }
      this.chunks.push({ x: (x0 + x1) / 2, y: (y0 + y1) / 2, r: Math.hypot(x1 - x0, y1 - y0) / 2 + 60, first, n: a.length, pools: a.filter(isPool).length, zAt: -1, near: false });
    }
    const cf: number[][] = [...cars.values()];
    const cn = cf.reduce((p, q) => p + q.length, 0) / 12, ca = new Float32Array(Math.max(1, cn) * 12);
    let co = 0;
    for (const a of cf) {
      const first = co;
      let x0 = 1e9, y0 = 1e9, x1 = -1e9, y1 = -1e9;
      for (let i = 0; i < a.length; i += 12) {
        for (let k = 0; k < 12; k++) ca[co * 12 + k] = a[i + k];
        x0 = Math.min(x0, a[i]); x1 = Math.max(x1, a[i]); y0 = Math.min(y0, a[i + 1]); y1 = Math.max(y1, a[i + 1]); co++;
      }
      if (co > first) this.carChunks.push({ x: (x0 + x1) / 2, y: (y0 + y1) / 2, r: Math.hypot(x1 - x0, y1 - y0) / 2 + 80, first, n: co - first });
    }
    this.carData = ca;
    // heights a chunk at a time, so that dusk does not stop the frame
    let t1 = performance.now();
    const rest = async () => { if (performance.now() - t1 > 6) { await new Promise((r) => setTimeout(r, 0)); t1 = performance.now(); } };
    for (const c of this.chunks) { this.setHeights(c, 0); await rest(); }
    for (const c of this.carChunks) { this.carHeights(c); await rest(); }
    const d = this.device;
    this.lamps = d.createBuffer({ size: this.data.byteLength, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST, label: "lamps" });
    d.queue.writeBuffer(this.lamps, 0, this.data);
    this.cars = d.createBuffer({ size: ca.byteLength + NEAR_MAX * 48 + 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST, label: "traffic" });
    d.queue.writeBuffer(this.cars, 0, ca);
    this.cullG = d.createBindGroup({ layout: this.cullLayout, entries: [this.frame, this.lamps, this.cars, ...this.out, this.args].map((buffer, binding) => ({ binding, resource: { buffer } })) });
    this.version++;
    this.stats = { lamps: N, cars: cn, chunks: this.chunks.length, ready: true };
    console.log(`night lights: ${N} lamps, ${cn} car places, ${Math.round(performance.now() - t0)} ms`);
  }
  private carData!: Float32Array;
  /** the cars that drive near by have bodies (src/traffic.ts): their lamps are theirs, and the ones placed by the clock begin beyond */
  traffic?: Traffic;
  private nearWas = 0;
  private near = new Float32Array(NEAR_MAX * 12);
  /** the renderer rebinds the glow picture when it arrives */
  onGlow?: () => void;

  /** Runway, threshold, centreline, touchdown and approach lights of every lighted runway near by (FAA AC 150/5340-30, JO 6850.2). */
  airfields(put: (l: Lamp) => void) {
    interface End { displaced_m: number; als: string; vgsi: string; centreline_lights: boolean; tdz_lights: boolean; reil: boolean }
    for (const r of this.world.runways as unknown as { a: number[]; b: number[]; width_m: number; edge_lights: string; end_a: End; end_b: End }[]) {
      if (!r.edge_lights || Math.hypot((r.a[0] + r.b[0]) / 2, (r.a[1] + r.b[1]) / 2) > 90000) continue;
      const L = Math.hypot(r.b[0] - r.a[0], r.b[1] - r.a[1]), ux = (r.b[0] - r.a[0]) / L, uy = (r.b[1] - r.a[1]) / L, hw = r.width_m / 2;
      const hi = r.edge_lights === "HIGH" ? 0.13 : r.edge_lights === "MED" ? 0.08 : 0.04;     // (step 3 of 5, as a tower sets them on a clear night)
      const precise = r.end_a.centreline_lights || r.end_b.centreline_lights || /ALS|MALS|SSAL/.test(r.end_a.als + r.end_b.als);
      // u along the runway from A, v to the right of A -> B; dir +1: shines toward an aircraft landing at A (back along -u)
      const at = (u: number, v: number) => ({ x: r.a[0] + ux * u + uy * v, y: r.a[1] + uy * u - ux * v });
      const two = (u: number, v: number, h: number, I: number, toA: C3, toB: C3, beam: number, flash = 0) => put({ ...at(u, v), h, I, f: toA, b: toB, dx: -ux, dy: -uy, beam, flash });
      const n = Math.max(2, Math.round(L / 60));
      for (let k = 0; k <= n; k++) {
        const u = L * k / n, lateA = precise && L - u < 610, lateB = precise && u < 610;       // the last 2000 ft shine amber to the one landing
        for (const s of [-1, 1]) two(u, s * (hw + 2), 0.4, 420 * hi, lateA ? AMBER : WHITE, lateB ? AMBER : WHITE, 1.6);
      }
      for (const [e, m] of [[r.end_a, false], [r.end_b, true]] as [End, boolean][]) {
        // s metres past this end's threshold into the runway (negative: before it), v to the lander's right; far: what the other way sees
        const end = (s: number, v: number, h: number, I: number, c: C3, back: C3, beam: number, flash = 0) => m ? two(L - s, -v, h, I, back, c, beam, flash) : two(s, v, h, I, c, back, beam, flash);
        const th = e.displaced_m, bar = Math.max(3, Math.round(hw * 2 / 3));
        for (let k = 0; k <= bar; k++) { const v = -hw + 2 * hw * k / bar; if (th < 5 || Math.abs(v) > hw - 1) end(-1, v, 0.3, 300 * hi, GREEN, RED, 1.6); }
        if (th >= 5) for (let k = 0; k < 5; k++) for (const s of [-1, 1]) end(th, s * (hw + 2 + k * 3), 0.3, 300 * hi, GREEN, OFF, 1.6);
        if (e.centreline_lights) for (let s = th + 23; s < L - 10; s += 15.24) {
          const left = L - s, i = Math.round(s / 15.24);
          end(s, 0.6, 0.02, 160 * hi, left < 305 ? RED : left < 914 && i & 1 ? RED : WHITE, OFF, 6);
        }
        if (e.tdz_lights) for (let s = th + 30; s < Math.min(th + 915, L / 2); s += 30.48) for (const q of [-1, 1]) for (let k = 0; k < 3; k++) end(s, q * (11 + k * 1.5), 0.02, 170 * hi, WHITE, OFF, 6);
        if (e.reil) for (const q of [-1, 1]) end(th, q * (hw + 13), 0.6, 2500, LED, OFF, 5, 1.0);
        this.approach(e.als, hw, (s, v, I, c, flash) => end(th - s, v, 1.2 + s * 0.004, I * (flash ? 0.25 : 0.11), c, OFF, flash ? 8 : 4, flash));
        const g = /^P(\d)([LR])/.exec(e.vgsi);
        if (g) for (let k = 0; k < Number(g[1]); k++) {
          const s = th + 300, v = (g[2] === "L" ? -1 : 1) * (hw + 15 + 9 * k), q = m ? at(L - s, -v) : at(s, v), dir = m ? 1 : -1;
          // the unit nearest the runway changes last: 3.5, 3.17, 2.83, 2.5 degrees
          put({ ...q, h: 0.7, I: 500, f: WHITE, b: RED, dx: ux * dir, dy: uy * dir, beam: -(Number(g[1]) === 2 ? 3.25 - k * 0.5 : 3.5 - k * 0.333) });
        }
      }
    }
  }
  /** One approach light system, s metres before the threshold (JO 6850.2: ALSF-1 / -2, SSALR, MALSR, MALSF, MALS, ODALS). */
  private approach(als: string, hw: number, p: (s: number, v: number, I: number, c: C3, flash?: number) => void) {
    const row = (s: number, half: number, step: number, I: number, c: C3) => { for (let v = -half; v <= half + 0.01; v += step) p(s, v, I, c); };
    if (/ALSF/.test(als)) {
      const len = 3000;
      for (let f = 100; f <= len; f += 100) row(f * FEET, 2.05, 1.025, 900, WHITE);
      for (let v = 4.6; v <= 15.2; v += 1.5) for (const q of [-1, 1]) p(1000 * FEET, q * v, 900, WHITE);
      if (/2/.test(als)) {
        for (let f = 100; f <= 900; f += 100) for (const q of [-1, 1]) for (let k = 0; k < 3; k++) p(f * FEET, q * (11 + 1.5 * k), 800, RED);
        for (let v = 3.6; v <= 10; v += 1.5) for (const q of [-1, 1]) p(500 * FEET, q * v, 900, WHITE);
      } else {     // ALSF-1: a red terminating bar at 200 ft, red wing bars at 100 ft
        row(200 * FEET, 7.6, 1.5, 800, RED);
        for (const q of [-1, 1]) for (let k = 0; k < 5; k++) p(100 * FEET, q * (hw * 0.6 + 1.5 * k), 800, RED);
      }
      row(8, hw + 13, 1.525, 700, GREEN);
      for (let f = 1000, k = 0; f <= len; f += 100, k++) p(f * FEET, 0, 15000, LED, 1 + (1 - k / 21) * 0.95);
    } else if (/SSAL|MALS/.test(als)) {
      for (let f = 200; f <= 1400; f += 200) row(f * FEET, 1.5, 0.75, 520, WHITE);
      for (let k = 0; k < 5; k++) for (const q of [-1, 1]) p(1000 * FEET, q * (4.6 + 1.0 * k), 520, WHITE);
      if (/R$/.test(als)) for (let f = 1600, k = 0; f <= 2400; f += 200, k++) p(f * FEET, 0, 12000, LED, 1 + (1 - k / 5) * 0.95);
      else if (/F$/.test(als)) for (let f = 1000, k = 0; f <= 1400; f += 200, k++) p(f * FEET, 0, 12000, LED, 1 + (1 - k / 3) * 0.95);
    } else if (/ODALS/.test(als)) for (let f = 300, k = 0; f <= 1500; f += 300, k++) p(f * FEET, 0, 6000, LED, 1 + (1 - k / 5) * 0.95);
  }

  /** a chunk's lamps on the ground as it is known now; true when any moved */
  private setHeights(c: Chunk, tol: number): boolean {
    let moved = false;
    const s = STRIDE / 4;
    for (let k = c.first; k < c.first + c.n; k++) {
      const z = this.world.heightAt(this.f32[k * s], this.f32[k * s + 1]) + this.hts[k];
      if (Math.abs(z - this.f32[k * s + 2]) > tol) { this.f32[k * s + 2] = z; moved = true; }
    }
    return moved;
  }
  private carHeights(c: { first: number; n: number }) {
    const a = this.carData;
    let moved = false;
    for (let k = c.first; k < c.first + c.n; k++) for (const q of [0, 4]) {
      const z = this.world.heightAt(a[k * 12 + q], a[k * 12 + q + 1]);
      if (Math.abs(z - a[k * 12 + q + 2]) > 0.05) { a[k * 12 + q + 2] = z; moved = true; }
    }
    return moved;
  }

  /** The jet's own lights, world positions (src/flight.ts). */
  setJet(list: (Lamp & { z: number })[]) {
    this.jet = new ArrayBuffer(STRIDE * JET_MAX);
    const f = new Float32Array(this.jet), u = new Uint8Array(this.jet);
    list.slice(0, JET_MAX).forEach((l, k) => write(f, u, k, l, l.z));
  }

  prepare(enc: GPUCommandEncoder, ctx: FrameContext) {
    if (this.level <= 0) return;
    if (!this.building) { this.build().catch((e) => console.warn("night lights", e)); }
    if (!this.lamps) return;
    const cam = ctx.cam.pos;
    // finer ground arrives as the camera comes near: look again at a few chunks a frame
    for (let k = 0; k < Math.min(6, this.chunks.length); k++) {
      const c = this.chunks[this.cursor++ % this.chunks.length];
      if (Math.hypot(c.x - cam[0], c.y - cam[1]) < 9000 + c.r && this.setHeights(c, 0.05)) {
        this.device.queue.writeBuffer(this.lamps, c.first * STRIDE, this.data, c.first * STRIDE, c.n * STRIDE);
        this.version++;
      }
      const q = this.carChunks[this.cursor % Math.max(1, this.carChunks.length)];
      if (q && Math.hypot(q.x - cam[0], q.y - cam[1]) < 6000 + q.r && this.carHeights(q)) this.device.queue.writeBuffer(this.cars!, q.first * 48, this.carData, q.first * 12, q.n * 12);
    }
    this.device.queue.writeBuffer(this.lamps, this.stats.lamps * STRIDE, this.jet);
    // record: place, how much of it is there, | its way (sin, cos), slope, -1 | seed, range of the bodies, 0, 0
    let near = 0; const nb = this.near, tr = this.traffic, R = tr?.on ? tr.range : 0;
    nb.fill(0);
    tr?.each(cam, (x, y, z, h, slope, fade, a) => { if (near >= NEAR_MAX) return; nb.set([x, y, z, fade, Math.sin(h), Math.cos(h), slope, -1, a.seed, a.len / 2, 0, 0], near++ * 12); });
    this.device.queue.writeBuffer(this.cars!, this.stats.cars * 48, nb, 0, Math.max(near, this.nearWas) * 12); this.nearWas = near;
    this.device.queue.writeBuffer(this.cars!, (this.stats.cars + NEAR_MAX) * 48, new Float32Array([R, 0, 0, 0]));
    this.device.queue.writeBuffer(this.args, 0, new Uint32Array([0, 1, 0, 0, 0, 1, 0, 0]));
    const cp = enc.beginComputePass({ label: "lamps in view", timestampWrites: ctx.ts?.("lamps") as GPUComputePassTimestampWrites | undefined });
    cp.setBindGroup(0, this.cullG!);
    [this.stats.lamps + JET_MAX, this.stats.cars + near].forEach((n, k) => { cp.setPipeline(this.cull[k]); cp.dispatchWorkgroups(Math.ceil(n / 64)); });
    cp.end();
    // the light maps follow the camera; one is redrawn a frame, the finest first
    for (let k = 0; k < TEXELS.length; k++) {
      const t = TEXELS[k], g = t * 128, cx = Math.round(cam[0] / g) * g, cy = Math.round(cam[1] / g) * g;
      const key = `${cx},${cy},${k < 2 ? this.version : this.version >> 5}`;
      if (key === this.drawn[k]) continue;
      this.drawn[k] = key;
      const h = t * MAP / 2, zr = this.z0;
      this.windows.set([cx, cy, h, zr], k * 4);
      this.device.queue.writeBuffer(this.poolU[k], 0, new Float32Array([cx, cy, h, zr, t, 0, 0, 0]));
      const p = enc.beginRenderPass({ label: `lamp map ${t} m`, colorAttachments: [{ view: this.views[k], loadOp: "clear", storeOp: "store", clearValue: [0, 0, 0, 0] }] });
      p.setPipeline(this.poolPipe); p.setBindGroup(0, this.poolG[k]); p.setVertexBuffer(0, this.lamps);
      for (const c of this.chunks) if (c.pools && Math.abs(c.x - cx) < h + c.r + 4 * t && Math.abs(c.y - cy) < h + c.r + 4 * t) p.draw(6, c.pools, 0, c.first);
      p.end();
      break;
    }
  }

  draw(pass: GPURenderPassEncoder, g: GPUBindGroup, mode: "main" | "shadow") {
    if (mode !== "main" || !this.visible || this.level <= 0 || !this.lamps) return;
    pass.setBindGroup(0, g);
    pass.setBindGroup(1, this.drawG);
    pass.setPipeline(this.beamPipe);
    pass.drawIndirect(this.args, 16);
    pass.setPipeline(this.pipe);
    pass.drawIndirect(this.args, 0);
  }
}

function write(f: Float32Array, u: Uint8Array, k: number, l: Lamp, z: number) {
  const o = k * STRIDE / 4, q = k * STRIDE + 32, b = l.b ?? l.f;
  f.set([l.x, l.y, z, l.I, l.dx ?? 0, l.dy ?? 0, l.beam ?? 0, l.flash ?? 0], o);
  for (let i = 0; i < 3; i++) { u[q + i] = Math.round(l.f[i] * 255); u[q + 4 + i] = Math.round(b[i] * 255); }
  u[q + 3] = Math.min(255, Math.round(l.h * 8));
}

/** Steps of `step` along a polyline: position and direction. */
function walk(p: number[], step: number, at: (x: number, y: number, dx: number, dy: number) => void) {
  let left = step / 2;
  for (let i = 0; i + 3 < p.length; i += 2) {
    const L = Math.hypot(p[i + 2] - p[i], p[i + 3] - p[i + 1]);
    if (L < 1e-3) continue;
    const dx = (p[i + 2] - p[i]) / L, dy = (p[i + 3] - p[i + 1]) / L;
    for (; left < L; left += step) at(p[i] + dx * left, p[i + 1] + dy * left, dx, dy);
    left -= L;
  }
}
export const NIGHT_MAP = { size: MAP, layers: TEXELS.length };
