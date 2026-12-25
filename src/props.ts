// What stands on an airfield and along the streets (WORKPLAN 19.3; models tools/blender/airfield): parked aircraft, ramp trucks, wind
// cones, distance signs and floodlight masts from night.json (tools/rb/ramps.py), runway lights and PAPI from the FAA's own list, street
// and parking-lot lamps on the very spots their light comes from after dark (src/night.ts). Nothing stands in a road, on a
// runway or in a building. Instanced, three versions by distance, only what is in view.
import { giveWay } from "./slice";
import { DEPTH_FORMAT, HDR_FORMAT, MSAA, SCENE_PRELUDE } from "./frame";
import { buffer, shader } from "./gpu";
import type { NightLights } from "./night";
import type { Drawable, FrameContext } from "./renderer";
import type { World } from "./world";
import wgsl from "./shaders/props.wgsl?raw";

const L = 9, LODS = 3, FLOATS = 8, MAX = 6000;
/** each kind: how far it is drawn, where its nearest two versions give way (m), how far it casts a shadow, its size (m) */
const KIND: Record<string, [number, number, number, number, number]> = {
  hornet: [6000, 55, 260, 900, 17], light: [2500, 40, 150, 500, 11], refueller: [3000, 40, 160, 500, 10], tractor: [1500, 25, 90, 300, 4],
  street: [800, 30, 130, 260, 9], lot: [900, 30, 140, 260, 10], mast: [3500, 60, 320, 400, 26],
  taxi: [260, 10, 45, 0, 1], edge: [320, 10, 45, 0, 1], papi: [700, 25, 90, 60, 1], sock: [1600, 30, 130, 200, 5],
};
for (let d = 1; d < 14; d++) KIND[`sign${d}`] = [900, 260, 700, 60, 2];
const NAMES = Object.keys(KIND);
const id = (n: string) => NAMES.indexOf(n);

interface Set_ { list: number[]; inst?: Float32Array; at: number; kinds: number[]; }      // list: x, y, heading, kind, z stretch
const inside = (o: number[], x: number, y: number, m: number): boolean => {
  let c = false;
  for (let i = 0, n = o.length / 2, j = n - 1; i < n; j = i++) {
    const ax = o[i * 2], ay = o[i * 2 + 1], bx = o[j * 2], by = o[j * 2 + 1];
    if (ay > y !== by > y && x < ((bx - ax) * (y - ay)) / (by - ay) + ax) c = !c;
    if (segment(ax, ay, bx, by, x, y) < m) return true;
  }
  return c;
};
const segment = (ax: number, ay: number, bx: number, by: number, x: number, y: number): number => {
  const dx = bx - ax, dy = by - ay, t = Math.max(0, Math.min(1, ((x - ax) * dx + (y - ay) * dy) / (dx * dx + dy * dy || 1)));
  return Math.hypot(x - ax - dx * t, y - ay - dy * t);
};

export class Props implements Drawable {
  visible = true;
  stats = { things: 0, tris: 0, pending: 0 };
  private sets = new Map<string, Set_>();
  private pending = new Set<string>();
  private lods: [number, number, number][][] = [];
  private pipe!: GPURenderPipeline;
  private shadowPipe!: GPURenderPipeline;
  private underPipe!: GPURenderPipeline;
  private vb!: GPUBuffer;
  private ib!: GPUBuffer;
  private inst!: GPUBuffer;
  private runs: { q: number; first: number; seen: number; all: number }[] = [];
  private frame = 0;
  private at = [1e9, 0, 0, 0, 0, 0];
  private dirty = false;
  private have = { r: new Set<string>(), f: new Set<string>(), b: new Set<string>() };

  constructor(private device: GPUDevice, private world: World, private night: NightLights | undefined) {}

  async load(frameLayout: GPUBindGroupLayout) {
    const d = this.device, base = "/assets/airfield/props", meta0 = this.world.meta;
    const lay = meta0.layers as unknown as Record<string, { tiles?: Record<string, number> } | undefined>;
    for (const [k, n] of [["r", "roads"], ["f", "features"], ["b", "buildings"]] as const) for (const t of Object.keys(lay[n]?.tiles ?? {})) this.have[k].add(t);
    const [meta, bin] = await Promise.all([fetch(`${base}.json`).then((r) => r.json()) as Promise<{ vertices: number; stride: number; kinds: Record<string, { lods: [number, number, number][] }> }>, fetch(`${base}.bin`).then((r) => r.arrayBuffer())]);
    this.lods = NAMES.map((n) => meta.kinds[n].lods);
    const split = meta.vertices * meta.stride;
    this.vb = buffer(d, new Uint8Array(bin, 0, split), GPUBufferUsage.VERTEX);
    this.ib = buffer(d, new Uint8Array(bin, split), GPUBufferUsage.INDEX);
    this.inst = d.createBuffer({ size: MAX * FLOATS * 4, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST, label: "props" });
    const mod = shader(d, SCENE_PRELUDE + wgsl, "props.wgsl"), layout = d.createPipelineLayout({ bindGroupLayouts: [frameLayout] });
    const each: GPUVertexBufferLayout = { arrayStride: FLOATS * 4, stepMode: "instance", attributes: [4, 5].map((l, i) => ({ shaderLocation: l, offset: i * 16, format: "float32x4" as const })) };
    const vb: GPUVertexBufferLayout[] = [{ arrayStride: 20, attributes: [{ shaderLocation: 0, offset: 0, format: "float32x3" }, { shaderLocation: 1, offset: 12, format: "snorm8x4" }, { shaderLocation: 2, offset: 16, format: "unorm8x4" }] }, each];
    this.pipe = d.createRenderPipeline({ layout, label: "props", vertex: { module: mod, entryPoint: "vs", buffers: vb }, fragment: { module: mod, entryPoint: "fs", targets: [{ format: HDR_FORMAT }] },
      primitive: { topology: "triangle-list", cullMode: "none" }, depthStencil: { format: DEPTH_FORMAT, depthWriteEnabled: true, depthCompare: "greater" }, multisample: { count: MSAA } });
    this.shadowPipe = d.createRenderPipeline({ layout, label: "props shadow", vertex: { module: mod, entryPoint: "vs", buffers: vb },
      primitive: { topology: "triangle-list", cullMode: "none" }, depthStencil: { format: DEPTH_FORMAT, depthWriteEnabled: true, depthCompare: "less", depthBias: 2, depthBiasSlopeScale: 2 } });
    this.underPipe = d.createRenderPipeline({ layout, label: "under props", vertex: { module: mod, entryPoint: "vsUnder", buffers: [null, each] },
      fragment: { module: mod, entryPoint: "fsUnder", targets: [{ format: HDR_FORMAT, blend: { color: { srcFactor: "zero", dstFactor: "one-minus-src-alpha", operation: "add" }, alpha: { srcFactor: "zero", dstFactor: "one", operation: "add" } } }] },
      primitive: { topology: "triangle-list", cullMode: "none" }, depthStencil: { format: DEPTH_FORMAT, depthWriteEnabled: false, depthCompare: "greater" }, multisample: { count: MSAA } });
    await this.airfield((meta0 as unknown as { files_extra?: string[] }).files_extra ?? []);
  }

  private add(key: string, list: number[]) { this.sets.set(key, { list, at: -1, kinds: [] }); this.dirty = true; }

  /** the airfields: read once, a set for each square kilometre or so */
  private async airfield(extra: string[]) {
    const S = this.world.meta.root / 2 ** L, by = new Map<string, number[]>();
    const put = (x: number, y: number, h: number, kind: number, sz = 1) => { const k = `a${Math.floor(x / S)}_${Math.floor(y / S)}`; let a = by.get(k); if (!a) by.set(k, a = []); a.push(x, y, h, kind, sz); };
    if (extra.includes("night.json")) {
      const a = await (await fetch(`${this.world.base}/night.json`)).json() as Record<"taxi" | "mast" | "stand" | "sock" | "sign", number[] | undefined>;
      const each = (l: number[] | undefined, n: number, f: (...v: number[]) => void) => { for (let i = 0; i < (l?.length ?? 0); i += n) f(...l!.slice(i, i + n)); };
      each(a.taxi, 2, (x, y) => put(x, y, 0, id("taxi")));
      each(a.mast, 2, (x, y) => put(x, y, 0, id("mast")));
      each(a.sock, 2, (x, y) => put(x, y, 0, id("sock")));
      each(a.stand, 4, (x, y, h, k) => { if (k < 2) this.aircraft.push([x, y]); put(x, y, h, id(["hornet", "light", "refueller", "tractor"][k])); });
      each(a.sign, 4, (x, y, h, n) => { if (n < 14) put(x, y, h, id(`sign${n}`)); });
    }
    // (edge and threshold lights stand up; centreline ones lie in the pavement; approach lights are on masts of their own, not modelled)
    this.night?.airfields((l) => {
      if ((l.beam ?? 0) < 0) put(l.x, l.y, (Math.atan2(l.dx!, l.dy!) * 180) / Math.PI, id("papi"));
      else if (l.h >= 0.3 && l.h < 0.7) put(l.x, l.y, 0, id("edge"));
    });
    for (const [k, l] of by) this.add(k, l);
  }

  /** an aircraft stands here: what the vehicle finder took for a car is part of it (src/cars.ts) */
  readonly taken = (x: number, y: number): boolean => this.aircraft.some((p) => Math.hypot(p[0] - x, p[1] - y) < 7);
  private aircraft: number[][] = [];

  /** the lamps of one tile, those left out that would stand in a building or in a crossing road */
  private async lamps(k: string) {
    const get = (dir: "r" | "f" | "b") => (this.have[dir].has(k) ? this.world.files.json(`${dir}/${k}.json`).catch(() => null) : Promise.resolve(null));
    const [r, f, b] = await Promise.all([get("r"), get("f"), get("b"), this.night!.loadSat()]);
    const walls = ((b?.b ?? []) as { o: number[] }[]).map((q) => {
      let x0 = 1e9, x1 = -1e9, y0 = 1e9, y1 = -1e9;
      for (let i = 0; i < q.o.length; i += 2) { x0 = Math.min(x0, q.o[i]); x1 = Math.max(x1, q.o[i]); y0 = Math.min(y0, q.o[i + 1]); y1 = Math.max(y1, q.o[i + 1]); }
      return { o: q.o, x0, x1, y0, y1 };
    });
    const free = (x: number, y: number, m: number) => !walls.some((w) => x > w.x0 - m && x < w.x1 + m && y > w.y0 - m && y < w.y1 + m && inside(w.o, x, y, m));
    const out: number[] = [];
    if (r) {
      const { list, poles } = await this.night!.roadLamps(r, f), cell = new Map<string, number[]>();      // road pieces by 40 m cell
      const g = giveWay();
      await g.next();
      for (const s of list) for (let i = 0; i + 3 < s.p.length; i += 2) {
        if (g.due()) await g.next();
        const [ax, ay, bx, by] = s.p.slice(i, i + 4), n = Math.max(1, Math.ceil(Math.hypot(bx - ax, by - ay) / 30));
        for (let q = 0; q < n; q++) {
          const x = ax + (bx - ax) * (q + 0.5) / n, y = ay + (by - ay) * (q + 0.5) / n, key = `${Math.floor(x / 40)}_${Math.floor(y / 40)}`;
          let a = cell.get(key); if (!a) cell.set(key, a = []);
          a.push(ax + (bx - ax) * q / n, ay + (by - ay) * q / n, ax + (bx - ax) * (q + 1) / n, ay + (by - ay) * (q + 1) / n, s.w / 2);
        }
      }
      const road = (x: number, y: number) => {
        const i = Math.floor(x / 40), j = Math.floor(y / 40);
        for (let a = -1; a < 2; a++) for (let c = -1; c < 2; c++) { const l = cell.get(`${i + a}_${j + c}`); if (l) for (let q = 0; q < l.length; q += 5) if (segment(l[q], l[q + 1], l[q + 2], l[q + 3], x, y) < l[q + 4]) return true; }
        return false;
      };
      const cars = (f?.cars ?? []) as number[][];
      for (const p of poles) { if (g.due()) await g.next(); if (!road(p.px, p.py) && free(p.px, p.py, 0.5) && !cars.some((c) => Math.abs(c[0] - p.px) < 2.5 && Math.abs(c[1] - p.py) < 2.5)) out.push(p.px, p.py, (Math.atan2(p.x - p.px, p.y - p.py) * 180) / Math.PI, id("street"), p.h / 9); }
    }
    for (const p of this.night!.lotLamps(f)) if (free(p.x, p.y, 1.5) && !this.night!.byRunway(p.x, p.y)) out.push(p.x, p.y, ((Math.sin(p.x * 12.9 + p.y * 7.7) * 43758.5) % 1) * 180, id("lot"), 1);
    return out;
  }

  private update(cam: ArrayLike<number>, fwd: ArrayLike<number>, halfAngle: number) {
    const S = this.world.meta.root / 2 ** L, half = this.world.meta.root / 2, agl = cam[2] - this.world.heightAt(cam[0], cam[1]);
    if (this.night) {
      const want = new Set<string>(), R = 950;
      if (agl < 900) for (let j = Math.floor((cam[1] - R + half) / S); j <= Math.floor((cam[1] + R + half) / S); j++)
        for (let i = Math.floor((cam[0] - R + half) / S); i <= Math.floor((cam[0] + R + half) / S); i++) { const k = `${i}_${j}`; if (this.have.r.has(k) || this.have.f.has(k)) want.add(k); }
      for (const k of want) if (!this.sets.has(k) && !this.pending.has(k)) {
        this.pending.add(k);
        this.lamps(k).catch(() => []).then((l) => { this.pending.delete(k); this.add(k, l); });
      }
      for (const k of [...this.sets.keys()]) if (k[0] !== "a" && !want.has(k)) { this.sets.delete(k); this.dirty = true; }
    }
    this.stats.pending = this.pending.size + (this.dirty ? 1 : 0);
    let stale = false;
    for (const [key, t] of this.sets) {
      if (t.at >= 0 && this.frame - t.at < 60) continue;
      // (an airfield far off need not be looked at)
      if (key[0] === "a" && t.at >= 0 && Math.hypot(t.list[0] - cam[0], t.list[1] - cam[1]) > 8000) continue;
      const n = t.list.length / 5; stale = true;
      const o = t.inst ??= new Float32Array(n * FLOATS); t.at = this.frame + (n % 17);
      for (let i = 0; i < n; i++) {
        const [x, y, h, k, sz] = t.list.slice(i * 5, i * 5 + 5), nm = NAMES[k];
        t.kinds[i] = k;
        o.set([x, y, this.world.heightAt(x, y), h, sz, Math.abs(Math.sin(x * 3.1 + y)), nm === "sock" ? 1 : 0, nm === "hornet" ? 1 : nm === "light" ? 1.3 : nm === "refueller" ? 3 : nm === "tractor" ? 2 : 0], i * FLOATS);
      }
    }
    const moved = Math.hypot(cam[0] - this.at[0], cam[1] - this.at[1], cam[2] - this.at[2]) > 4 || fwd[0] * this.at[3] + fwd[1] * this.at[4] + fwd[2] * this.at[5] < 0.9992;
    if (!stale && !moved && !this.dirty) return;
    this.dirty = false; this.at = [cam[0], cam[1], cam[2], fwd[0], fwd[1], fwd[2]];
    const per: [Float32Array, number][][] = Array.from({ length: NAMES.length * LODS * 2 }, () => []);
    const ca = Math.cos(Math.min(3.1, halfAngle + 0.07)), sa = Math.sin(Math.min(3.1, halfAngle + 0.07));
    let n = 0;
    for (const t of this.sets.values()) for (let i = 0; t.inst && i < t.kinds.length && n < MAX; i++) {
      const v = t.inst, k = i * FLOATS, K = KIND[NAMES[t.kinds[i]]], dx = v[k] - cam[0], dy = v[k + 1] - cam[1], dz = v[k + 2] - cam[2], d = Math.sqrt(dx * dx + dy * dy + dz * dz);
      if (d > K[0]) continue;
      const along = dx * fwd[0] + dy * fwd[1] + dz * fwd[2], off = Math.sqrt(Math.max(0, d * d - along * along)), seen = off * ca - along * sa < K[4];
      if (!seen && d > K[3]) continue;
      per[(t.kinds[i] * LODS + (d < K[1] ? 0 : d < K[2] ? 1 : 2)) * 2 + (seen ? 0 : 1)].push([v, k]); n++;
    }
    const all = new Float32Array(n * FLOATS);
    let o = 0, tris = 0;
    this.runs = [];
    for (let q = 0; q < NAMES.length * LODS; q++) {
      const a = per[q * 2], b = per[q * 2 + 1];
      if (!a.length && !b.length) continue;
      this.runs.push({ q, first: o, seen: a.length, all: a.length + b.length });
      tris += (a.length * this.lods[Math.floor(q / LODS)][q % LODS][1]) / 3;
      for (const l of [a, b]) for (const [v, k] of l) all.set(v.subarray(k, k + FLOATS), o++ * FLOATS);
    }
    if (n) this.device.queue.writeBuffer(this.inst, 0, all);
    this.stats = { things: n, tris, pending: this.pending.size };
  }

  prepare(_e: GPUCommandEncoder, ctx: FrameContext) {
    this.frame++;
    if (this.visible) this.update(ctx.cam.pos, ctx.cam.forward, Math.atan(Math.tan(ctx.cam.fovY / 2) * Math.hypot(1, ctx.cam.aspect)));
  }

  /** the dark on the ground under aircraft and trucks: drawn once the ground is there */
  readonly under: Drawable = { draw: (pass, g, mode) => {
    if (mode !== "main" || !this.visible) return;
    let set = false;
    for (const r of this.runs) if (r.q < 4 * LODS && r.seen) {
      if (!set) { pass.setPipeline(this.underPipe); pass.setBindGroup(0, g); pass.setVertexBuffer(1, this.inst); set = true; }
      pass.draw(6, r.seen, 0, r.first);
    }
  } };

  draw(pass: GPURenderPassEncoder, g: GPUBindGroup, mode: "main" | "shadow", cascade = 0) {
    if (!this.visible || !this.runs.length || (mode === "shadow" && cascade > 1)) return;
    pass.setPipeline(mode === "main" ? this.pipe : this.shadowPipe);
    pass.setBindGroup(0, g); pass.setVertexBuffer(0, this.vb); pass.setVertexBuffer(1, this.inst); pass.setIndexBuffer(this.ib, "uint16");
    for (const r of this.runs) {
      const lod = r.q % LODS, k = (r.q - lod) / LODS, n = mode === "main" ? r.seen : r.all;
      if (!n || (mode === "shadow" && !KIND[NAMES[k]][3])) continue;
      const [first, count, base] = this.lods[k][mode === "shadow" ? Math.max(lod, 1 + cascade) : lod];
      pass.drawIndexed(count, n, first, base, r.first);
    }
  }
}
