// Buildings everywhere: lidar-detected building records (tools/buildings_tiles.py) turned into facade-shader
// meshes by a worker (src/buildings_worker.ts) for every level-9 tile within RANGE_M of the camera. A tile's
// GPU buffers are dropped when it leaves range and regenerated (identically) when it comes back.
import { DEPTH_FORMAT, HDR_FORMAT, MSAA, SCENE_PRELUDE } from "./frame";
import { buffer, shader } from "./gpu";
import type { Drawable, FrameContext } from "./renderer";
import type { World } from "./world";
import type { BInit, BJob, BResult } from "./buildings_worker";
import meshWGSL from "./shaders/meshes.wgsl?raw";

const L = 9;
const RANGE_M = 7000, MAX_AGL = 9000;
const WORKERS = 2;

interface Tile { key: string; id: number; vb?: GPUBuffer; ib?: GPUBuffer; n: number; count: number; minx: number; miny: number; maxx: number; maxy: number }

export class BuildingTiles implements Drawable {
  visible = true;
  private tiles = new Map<string, Tile>();
  private have = new Map<string, number>();
  private workers: Worker[] = [];
  private busy = 0;
  private nextId = 1;
  private pipe!: GPURenderPipeline;
  private shadowPipe!: GPURenderPipeline;
  private group!: GPUBindGroup;
  stats = { tiles: 0, buildings: 0, tris: 0, pending: 0, missing: 0 };

  private base: string;
  constructor(private device: GPUDevice, private world: World) { this.base = world.base; }

  /** holes: world rects (min x, min y, max x, max y) where a hero AOI brings its own buildings */
  async load(frameLayout: GPUBindGroupLayout, tone: number[], holes: number[][] = []) {
    const idx = this.world.meta.layers.buildings;
    if (!idx) throw new Error("region has no buildings layer (run tools/lidar_tiles.py, then tools/buildings_tiles.py)");
    for (const [k, n] of Object.entries(idx.tiles as Record<string, number>)) if (n > 0) this.have.set(k, n);
    const d = this.device;
    const params = buffer(d, new Float32Array([...tone, 0, 0, 0, 0, 0]), GPUBufferUsage.UNIFORM);
    const mod = shader(d, SCENE_PRELUDE + meshWGSL, "meshes.wgsl");
    const l1 = d.createBindGroupLayout({ entries: [{ binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: "uniform" } }] });
    this.group = d.createBindGroup({ layout: l1, entries: [{ binding: 0, resource: { buffer: params } }] });
    const layout = d.createPipelineLayout({ bindGroupLayouts: [frameLayout, l1] });
    const vbufs: GPUVertexBufferLayout[] = [{
      arrayStride: 48, attributes: [
        { shaderLocation: 0, offset: 0, format: "float32x3" }, { shaderLocation: 1, offset: 12, format: "float32x3" },
        { shaderLocation: 2, offset: 24, format: "float32x2" }, { shaderLocation: 3, offset: 32, format: "float32x4" },
      ],
    }];
    this.pipe = d.createRenderPipeline({
      layout, label: "building tiles",
      vertex: { module: mod, entryPoint: "vs", buffers: vbufs },
      fragment: { module: mod, entryPoint: "fsBuilding", targets: [{ format: HDR_FORMAT }] },
      primitive: { topology: "triangle-list", cullMode: "none" },
      depthStencil: { format: DEPTH_FORMAT, depthWriteEnabled: true, depthCompare: "greater" },
      multisample: { count: MSAA },
    });
    this.shadowPipe = d.createRenderPipeline({
      layout, label: "building tiles shadow",
      vertex: { module: mod, entryPoint: "vs", buffers: vbufs },
      primitive: { topology: "triangle-list", cullMode: "none" },
      depthStencil: { format: DEPTH_FORMAT, depthWriteEnabled: true, depthCompare: "less", depthBias: 2, depthBiasSlopeScale: 2 },
    });
    const w = this.world.meta as unknown as { root: number; cells: number; height_scale: number; height_offset: number };
    const init: BInit = { type: "init", base: this.base, root: w.root, cells: w.cells, heightScale: w.height_scale, heightOffset: w.height_offset, holes };
    for (let k = 0; k < WORKERS; k++) {
      const wk = new Worker(new URL("./buildings_worker.ts", import.meta.url), { type: "module" });
      wk.postMessage(init);
      wk.onmessage = (e: MessageEvent<BResult>) => this.done(e.data);
      this.workers.push(wk);
    }
  }

  private done(r: BResult) {
    this.busy--;
    const t = [...this.tiles.values()].find((x) => x.id === r.id);
    if (!t || !r.idx.length) { if (t) t.n = -1; return; }
    t.vb = buffer(this.device, r.v, GPUBufferUsage.VERTEX);
    t.ib = buffer(this.device, r.idx, GPUBufferUsage.INDEX);
    t.n = r.idx.length;
    t.count = r.count;
  }

  private update(cam: ArrayLike<number>) {
    const S = this.world.meta.root / 2 ** L, half = this.world.meta.root / 2;
    const agl = cam[2] - this.world.heightAt(cam[0], cam[1]);
    const want = new Map<string, number>();
    if (agl < MAX_AGL) {
      const n = Math.ceil(RANGE_M / S) + 1;
      const ci = Math.floor((cam[0] + half) / S), cj = Math.floor((cam[1] + half) / S);
      for (let dj = -n; dj <= n; dj++) for (let di = -n; di <= n; di++) {
        const i = ci + di, j = cj + dj, key = `${i}_${j}`;
        if (!this.have.has(key)) continue;
        const x0 = -half + i * S, y0 = -half + j * S;
        const dx = Math.max(x0 - cam[0], 0, cam[0] - x0 - S), dy = Math.max(y0 - cam[1], 0, cam[1] - y0 - S);
        const d = Math.hypot(dx, dy, agl);
        if (d <= RANGE_M) want.set(key, d);
      }
    }
    for (const [k, t] of this.tiles) {
      if (want.has(k)) continue;
      t.vb?.destroy(); t.ib?.destroy();
      this.tiles.delete(k);
    }
    for (const [key, d] of [...want].sort((a, b) => a[1] - b[1])) {
      void d;
      if (this.busy >= WORKERS * 2) break;
      if (this.tiles.has(key)) continue;
      const [i, j] = key.split("_").map(Number);
      const x0 = -half + i * S, y0 = -half + j * S;
      const id = this.nextId++;
      this.tiles.set(key, { key, id, n: 0, count: 0, minx: x0 - 30, miny: y0 - 30, maxx: x0 + S + 30, maxy: y0 + S + 30 });
      const job: BJob = { type: "gen", key, i, j, id };
      this.workers[id % WORKERS].postMessage(job);
      this.busy++;
    }
    let b = 0, tris = 0, ready = 0;
    for (const t of this.tiles.values()) if (t.n > 0) { ready++; b += t.count; tris += t.n / 3; }
    let missing = 0;
    for (const key of want.keys()) if (!this.tiles.has(key)) missing++;
    this.stats = { tiles: ready, buildings: b, tris, pending: this.busy, missing };
  }

  prepare(_enc: GPUCommandEncoder, ctx: FrameContext) {
    if (this.visible) this.update(ctx.cam.pos);
  }

  draw(pass: GPURenderPassEncoder, g: GPUBindGroup, mode: "main" | "shadow") {
    if (!this.visible) return;
    pass.setPipeline(mode === "main" ? this.pipe : this.shadowPipe);
    pass.setBindGroup(0, g);
    pass.setBindGroup(1, this.group);
    for (const t of this.tiles.values()) {
      if (!t.vb || t.n <= 0) continue;
      pass.setVertexBuffer(0, t.vb);
      pass.setIndexBuffer(t.ib!, "uint32");
      pass.drawIndexed(t.n);
    }
  }
}
