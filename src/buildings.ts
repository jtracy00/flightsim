// Buildings everywhere: lidar-detected building records (tools/buildings_tiles.py) turned into facade-shader
// meshes by a worker (src/buildings_worker.ts) for every level-9 tile within RANGE_M of the camera. A tile's
// GPU buffers are dropped when it leaves range and regenerated (identically) when it comes back.
import { DEPTH_FORMAT, HDR_FORMAT, MSAA, SCENE_PRELUDE } from "./frame";
import { buffer, generateMips, shader } from "./gpu";
import type { Drawable, FrameContext } from "./renderer";
import type { World } from "./world";
import { VERT_BYTES, FINE_N, DRAPE_N, DRAPE_M, DRAPE_T, type BInit, type BJob, type BResult } from "./buildings_worker";
import meshWGSL from "./shaders/meshes.wgsl?raw";

const L = 9;
const RANGE_M = 7000, MAX_AGL = 9000;
const WORKERS = 2;
// small detail (parapets, cornices, eaves boards, porches: 0.2-0.9 m) is generated and drawn within DETAIL_M of the camera,
// where it is over a pixel, and dropped again beyond DETAIL_OFF_M
const DETAIL_M = 1500, DETAIL_OFF_M = 2200;
const DRAPE_LAYERS = 24, DRAPE_RANGE_M = 2500;   // roof drapes (5B.5): ~5.6 MB each with mips, nearest tiles only
const DRAPE_MIPS = Math.floor(Math.log2(DRAPE_T)) + 1;

// the near-only parts of city fronts (buildings_worker FINE_N), by 160 m cells
const FAR_WALL_M = 320;      // (meshes.wgsl: facade()'s fade ends at 310 m)
const FINE_M = 330, FINE_OFF_M = 420;
interface Fine { id: number; tile: string; q: number; vb?: GPUBuffer; ib?: GPUBuffer; n: number; box: Tile }

interface Tile { shell: number; detail: boolean; dist: number; regen: boolean; zmin?: number; zmax?: number; drapeReq?: boolean; key: string; id: number; vb?: GPUBuffer; ib?: GPUBuffer; n: number; count: number; minx: number; miny: number; maxx: number; maxy: number; slot: number }

export class BuildingTiles implements Drawable {
  visible = true;
  private tiles = new Map<string, Tile>();
  private fine = new Map<string, Fine>();
  private dense = false;
  private have = new Map<string, number>();
  private workers: Worker[] = [];
  private busy = 0;
  private nextId = 1;
  private pipe!: GPURenderPipeline;
  private farPipe!: GPURenderPipeline;
  /** a pipeline from an edited copy of the shader: what one term costs (sim.ablate) */
  variantPipe!: (edit: (s: string) => string) => GPURenderPipeline;
  private shadowPipe!: GPURenderPipeline;
  private group!: GPUBindGroup;
  private drapeTex!: GPUTexture;
  private tinfo!: GPUBuffer;
  private freeSlots: number[] = [];
  private zero?: Uint8Array<ArrayBuffer>;
  stats = { tiles: 0, buildings: 0, tris: 0, pending: 0, missing: 0 };

  private base: string;
  constructor(private device: GPUDevice, private world: World) { this.base = world.base; }

  /** holes: world rects (min x, min y, max x, max y) where a hero AOI brings its own buildings */
  async load(frameLayout: GPUBindGroupLayout, tone: number[], holes: number[][] = []) {
    const idx = this.world.meta.layers.buildings;
    this.dense = !!(idx as { dense_urban?: boolean } | undefined)?.dense_urban;
    if (!idx) throw new Error("region has no buildings layer (run tools/lidar_tiles.py, then tools/buildings_tiles.py)");
    for (const [k, n] of Object.entries(idx.tiles as Record<string, number>)) if (n > 0) this.have.set(k, n);
    const d = this.device;
    const params = buffer(d, new Float32Array([...tone, 0, 0, 0, 0, 0]), GPUBufferUsage.UNIFORM);
    const mod = shader(d, SCENE_PRELUDE + meshWGSL, "meshes.wgsl");
    const l1 = d.createBindGroupLayout({ entries: [
      { binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: "uniform" } },
      { binding: 1, visibility: GPUShaderStage.FRAGMENT, buffer: { type: "read-only-storage" } },
      { binding: 2, visibility: GPUShaderStage.FRAGMENT, texture: { viewDimension: "2d-array" } },
      { binding: 3, visibility: GPUShaderStage.FRAGMENT, sampler: {} },
      { binding: 4, visibility: GPUShaderStage.FRAGMENT, texture: { viewDimension: "2d-array" } },
      { binding: 5, visibility: GPUShaderStage.FRAGMENT, texture: { viewDimension: "2d-array" } },
      { binding: 6, visibility: GPUShaderStage.FRAGMENT, sampler: {} },
      { binding: 7, visibility: GPUShaderStage.FRAGMENT, buffer: { type: "read-only-storage" } },
    ] });
    // surface materials (WORKPLAN 5B.4, tools/building_materials.py): colour and normal/roughness/height arrays,
    // per layer [tile u m, tile v m, mode (0 tint, 1 albedo), 0] and [mean linear rgb, 0]
    const mj = await fetch("/assets/buildings/materials.json").then((r) => r.json());
    const ML = mj.layers.length, MN = mj.n as number, MM = Math.floor(Math.log2(MN)) + 1;
    const mkArr = (fmt: GPUTextureFormat, label: string) => d.createTexture({ size: [MN, MN, ML], format: fmt, mipLevelCount: MM, label,
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT });
    const matC = mkArr("rgba8unorm-srgb", "building material colour"), matN = mkArr("rgba8unorm", "building material normal");
    const mt = new Float32Array(ML * 8);
    await Promise.all(mj.layers.map(async (Lr: { tile_m: number[]; mode: string; mean_lin: number[]; detail?: number }, k: number) => {
      mt.set([Lr.tile_m[0], Lr.tile_m[1], Lr.mode === "albedo" ? 1 : 0, Lr.detail ?? 1, ...Lr.mean_lin, 0], k * 8);
      for (const [tex, suf] of [[matC, "c.jpg"], [matN, "n.png"]] as const) {
        const bmp = await createImageBitmap(await (await fetch(`/assets/buildings/${k}_${suf}`)).blob(), { colorSpaceConversion: "none", premultiplyAlpha: "none" });
        d.queue.copyExternalImageToTexture({ source: bmp }, { texture: tex, origin: [0, 0, k] }, [MN, MN]);
        bmp.close();
      }
      generateMips(d, matC, false, k);
      generateMips(d, matN, false, k);
    }));
    const mtBuf = buffer(d, mt, GPUBufferUsage.STORAGE);
    const wrap = d.createSampler({ magFilter: "linear", minFilter: "linear", mipmapFilter: "linear", maxAnisotropy: 8, addressModeU: "repeat", addressModeV: "repeat" });
    this.drapeTex = d.createTexture({ size: [DRAPE_T, DRAPE_T, DRAPE_LAYERS], format: "rgba8unorm-srgb", mipLevelCount: DRAPE_MIPS,
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT, label: "roof drapes" });
    // per slot: tile west edge, north edge, size (m), layer (-1: none); the last entry is the no-drape slot
    const ti = new Float32Array((DRAPE_LAYERS + 1) * 4);
    for (let k = 0; k <= DRAPE_LAYERS; k++) ti.set([0, 0, 1, -1], k * 4);
    this.tinfo = buffer(d, ti, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
    this.freeSlots = Array.from({ length: DRAPE_LAYERS }, (_, k) => k);
    const smp = d.createSampler({ magFilter: "linear", minFilter: "linear", mipmapFilter: "linear", maxAnisotropy: 8 });
    this.group = d.createBindGroup({ layout: l1, entries: [{ binding: 0, resource: { buffer: params } }, { binding: 1, resource: { buffer: this.tinfo } },
      { binding: 2, resource: this.drapeTex.createView({ dimension: "2d-array" }) }, { binding: 3, resource: smp },
      { binding: 4, resource: matC.createView({ dimension: "2d-array" }) }, { binding: 5, resource: matN.createView({ dimension: "2d-array" }) },
      { binding: 6, resource: wrap }, { binding: 7, resource: { buffer: mtBuf } }] });
    const layout = d.createPipelineLayout({ bindGroupLayouts: [frameLayout, l1] });
    const vbufs: GPUVertexBufferLayout[] = [{
      arrayStride: VERT_BYTES, attributes: [
        { shaderLocation: 0, offset: 0, format: "float32x3" }, { shaderLocation: 1, offset: 12, format: "snorm16x2" },
        { shaderLocation: 2, offset: 20, format: "float32x2" }, { shaderLocation: 3, offset: 28, format: "unorm8x4" },
        { shaderLocation: 4, offset: 16, format: "uint32" },
      ],
    }];
    const main = (mod: GPUShaderModule) => d.createRenderPipeline({
      layout, label: "building tiles",
      vertex: { module: mod, entryPoint: "vsTile", buffers: vbufs },
      fragment: { module: mod, entryPoint: "fsBuilding", targets: [{ format: HDR_FORMAT }] },
      primitive: { topology: "triangle-list", cullMode: "none" },
      depthStencil: { format: DEPTH_FORMAT, depthWriteEnabled: true, depthCompare: "greater" },
      multisample: { count: MSAA },
    });
    this.pipe = main(mod);
    this.variantPipe = (edit) => main(shader(d, SCENE_PRELUDE + edit(meshWGSL), "meshes.wgsl variant"));
    this.farPipe = main(shader(d, SCENE_PRELUDE + meshWGSL.replace("const FAR = false;", "const FAR = true;"), "meshes.wgsl far"));
    this.shadowPipe = d.createRenderPipeline({
      layout, label: "building tiles shadow",
      vertex: { module: mod, entryPoint: "vsTile", buffers: vbufs },
      primitive: { topology: "triangle-list", cullMode: "none" },
      depthStencil: { format: DEPTH_FORMAT, depthWriteEnabled: true, depthCompare: "less", depthBias: 2, depthBiasSlopeScale: 2 },
    });
    const w = this.world.meta as unknown as { root: number; cells: number; height_scale: number; height_offset: number };
    const ll = this.world.meta.lonlat ?? [0, 90];
    const init: BInit = { type: "init", base: this.base, root: w.root, cells: w.cells, heightScale: w.height_scale, heightOffset: w.height_offset, holes,
      cExt: (this.world.meta.layers.colour as { ext?: string }).ext ?? ".webp", packed: !!this.world.meta.pack, dense: !!(idx as { dense_urban?: boolean }).dense_urban,
      // the hot south-west builds in stucco under clay tile; everywhere else keeps siding and brick
      stucco: ll[0] > -125 && ll[0] < -103 && ll[1] < 37 };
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
    if (r.type === "drape") {
      if (t) { t.drapeReq = false; this.applyDrape(t, r); } else r.tex?.forEach((p) => p.bmp.close());
      return;
    }
    const f = t ? undefined : [...this.fine.values()].find((x) => x.id === r.id);
    if (f) {
      f.n = r.idx.length || -1;
      if (r.idx.length) { f.vb = buffer(this.device, new Uint8Array(r.v), GPUBufferUsage.VERTEX); f.ib = buffer(this.device, r.idx, GPUBufferUsage.INDEX); f.box.zmin = r.zmin; f.box.zmax = r.zmax; }
      return;
    }
    if (!t || !r.idx.length) { r.tex?.forEach((p) => p.bmp.close()); if (t && !t.regen) t.n = -1; return; }
    t.vb?.destroy(); t.ib?.destroy();
    t.vb = buffer(this.device, new Uint8Array(r.v), GPUBufferUsage.VERTEX);
    t.ib = buffer(this.device, r.idx, GPUBufferUsage.INDEX);
    t.n = r.idx.length;
    t.shell = r.shell;
    t.detail = !!r.detail;
    t.count = r.count;
    t.zmin = r.zmin; t.zmax = r.zmax;
    t.regen = false;
    this.applyDrape(t, r);
  }

  private applyDrape(t: Tile, r: BResult) {
    if (r.tex && this.freeSlots.length && t.slot >= DRAPE_LAYERS) {
      const slot = this.freeSlots.pop()!;
      const q = this.device.queue;
      this.zero ??= new Uint8Array(DRAPE_T * DRAPE_T * 4);
      q.writeTexture({ texture: this.drapeTex, origin: [0, 0, slot] }, this.zero, { bytesPerRow: DRAPE_T * 4, rowsPerImage: DRAPE_T }, [DRAPE_T, DRAPE_T, 1]);
      const f = DRAPE_N / 256;
      // inner tiles whole; the neighbour ring only its DRAPE_M px nearest the tile (+1: the source's apron)
      const span = (k: number) => k < 0 ? [256 - DRAPE_M, 0, DRAPE_M] : k >= f ? [0, DRAPE_M + DRAPE_N, DRAPE_M] : [0, DRAPE_M + k * 256, 256];
      for (const p of r.tex) {
        const [sx, dx, w] = span(p.ti), [sy, dy, h] = span(p.tj);
        q.copyExternalImageToTexture({ source: p.bmp, origin: { x: 1 + sx, y: 1 + sy } },
          { texture: this.drapeTex, origin: { x: dx, y: dy, z: slot } }, [w, h, 1]);
        p.bmp.close();
      }
      generateMips(this.device, this.drapeTex, false, slot);
      const S = this.world.meta.root / 2 ** L, half = this.world.meta.root / 2;
      const [i, j] = t.key.split("_").map(Number);
      const mm = S * DRAPE_M / DRAPE_N;
      q.writeBuffer(this.tinfo, slot * 16, new Float32Array([-half + i * S - mm, -half + (j + 1) * S + mm, S + 2 * mm, slot]));
      t.slot = slot;
    } else r.tex?.forEach((p) => p.bmp.close());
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
    // drape slots follow the camera: far tiles give theirs back, near tiles without one ask for their ortho
    for (const [k, t] of this.tiles) {
      const d = want.get(k);
      if (t.slot < DRAPE_LAYERS && (d === undefined || d > DRAPE_RANGE_M * 1.3)) { this.freeSlots.push(t.slot); t.slot = DRAPE_LAYERS; }
    }
    for (const [k, d] of [...want].sort((a, b) => a[1] - b[1])) {
      const t = this.tiles.get(k);
      if (!t || t.n <= 0 || t.slot < DRAPE_LAYERS || t.drapeReq || d > DRAPE_RANGE_M || this.busy >= WORKERS * 2) continue;
      if (!this.freeSlots.length) {
        // none free: take the farthest slot held beyond the drape range (kept there only by the hysteresis)
        let far: Tile | undefined, fd = DRAPE_RANGE_M;
        for (const [k2, t2] of this.tiles) { const d2 = want.get(k2) ?? Infinity; if (t2.slot < DRAPE_LAYERS && d2 > fd) { far = t2; fd = d2; } }
        if (!far) continue;
        this.freeSlots.push(far.slot); far.slot = DRAPE_LAYERS;
      }
      if ([...this.tiles.values()].filter((x) => x.drapeReq).length >= this.freeSlots.length) break;
      const [i, j] = k.split("_").map(Number);
      t.drapeReq = true;
      this.workers[t.id % WORKERS].postMessage({ type: "drape", key: k, i, j, id: t.id } as BJob);
      this.busy++;
    }
    // near tiles get their small detail, far ones drop it
    for (const [k, t] of this.tiles) {
      const d = want.get(k);
      t.dist = d ?? Infinity;
      if (d === undefined || t.n <= 0 || t.regen || t.drapeReq || this.busy >= WORKERS * 2) continue;
      if (t.detail ? d < DETAIL_OFF_M : d > DETAIL_M) continue;
      const [i, j] = k.split("_").map(Number);
      t.regen = true;
      this.workers[t.id % WORKERS].postMessage({ type: "gen", key: k, i, j, id: t.id, detail: !t.detail } as BJob);
      this.busy++;
    }
    for (const [k, t] of this.tiles) {
      if (want.has(k)) continue;
      t.vb?.destroy(); t.ib?.destroy();
      if (t.slot < DRAPE_LAYERS) this.freeSlots.push(t.slot);
      this.tiles.delete(k);
    }
    for (const [key, d] of [...want].sort((a, b) => a[1] - b[1])) {
      if (this.busy >= WORKERS * 2) break;
      if (this.tiles.has(key)) continue;
      const [i, j] = key.split("_").map(Number);
      const x0 = -half + i * S, y0 = -half + j * S;
      const id = this.nextId++;
      this.tiles.set(key, { key, id, shell: 0, detail: false, dist: d, regen: false, n: 0, count: 0, minx: x0 - 30, miny: y0 - 30, maxx: x0 + S + 30, maxy: y0 + S + 30, slot: DRAPE_LAYERS });
      const job: BJob = { type: "gen", key, i, j, id, drape: d <= DRAPE_RANGE_M, detail: d <= DETAIL_M };
      this.workers[id % WORKERS].postMessage(job);
      this.busy++;
    }
    let fineMissing = 0;
    if (this.dense) {
      const F = S / FINE_N, wantF = new Map<string, number>();
      const z = Math.max(0, agl - 25);
      if (z < FINE_OFF_M) for (let y = Math.floor((cam[1] + half - FINE_OFF_M) / F); y <= Math.floor((cam[1] + half + FINE_OFF_M) / F); y++)
        for (let x = Math.floor((cam[0] + half - FINE_OFF_M) / F); x <= Math.floor((cam[0] + half + FINE_OFF_M) / F); x++) {
          const tile = `${Math.floor(x / FINE_N)}_${Math.floor(y / FINE_N)}`;
          if (!this.have.has(tile)) continue;
          const wx = x * F - half, wy = y * F - half;
          const d = Math.hypot(Math.max(wx - cam[0], 0, cam[0] - wx - F), Math.max(wy - cam[1], 0, cam[1] - wy - F), z), k = `${x}_${y}`;
          if (d < (this.fine.has(k) ? FINE_OFF_M : FINE_M)) wantF.set(k, d);
        }
      for (const [k, f] of this.fine) if (!wantF.has(k)) { f.vb?.destroy(); f.ib?.destroy(); this.fine.delete(k); }
      for (const [k] of [...wantF].sort((a, b) => a[1] - b[1])) {
        if (this.fine.has(k)) continue;
        if (this.busy >= WORKERS * 2) { fineMissing++; continue; }
        const [x, y] = k.split("_").map(Number), i = Math.floor(x / FINE_N), j = Math.floor(y / FINE_N), id = this.nextId++;
        const wx = x * F - half, wy = y * F - half, q = (y - j * FINE_N) * FINE_N + x - i * FINE_N;
        // (a building belongs to the cell its first corner is in)
        this.fine.set(k, { id, tile: `${i}_${j}`, q, n: 0, box: { minx: wx - 120, miny: wy - 120, maxx: wx + F + 120, maxy: wy + F + 120 } as Tile });
        this.workers[(i + j) % WORKERS].postMessage({ type: "gen", key: `${i}_${j}`, i, j, id, detail: true, fine: q } as BJob);
        this.busy++;
      }
      for (const [k, f] of this.fine) { f.box.dist = wantF.get(k)!; if (!f.n) fineMissing++; }
    }
    let b = 0, tris = 0, ready = 0, refining = 0;
    for (const t of this.tiles.values()) if (t.n > 0) { ready++; b += t.count; tris += t.n / 3; if (t.regen) refining++; }
    let missing = 0;
    for (const key of want.keys()) if (!this.tiles.has(key)) missing++;
    this.stats = { tiles: ready, buildings: b, tris, pending: this.busy, missing: missing + refining + fineMissing };
  }

  private ctx?: FrameContext;
  private sinceUpdate = 9;
  private lastAt = [0, 0, 0];
  prepare(_enc: GPUCommandEncoder, ctx: FrameContext) {
    this.ctx = ctx;
    // which tiles are wanted: every third frame while flying, at once after a jump
    const p = ctx.cam.pos, l = this.lastAt;
    if (this.visible && (++this.sinceUpdate >= 3 || Math.hypot(p[0] - l[0], p[1] - l[1], p[2] - l[2]) > 60)) { this.sinceUpdate = 0; this.lastAt = [p[0], p[1], p[2]]; this.update(p); }
  }

  /** false when a tile's box lies wholly outside one side of a (camera-relative) view-projection's clip volume:
   * the camera frustum in the main pass, a cascade's square in the shadow passes (5B.7) */
  private inView(t: Tile, m: Float32Array, cam: ArrayLike<number>, shadow: boolean): boolean {
    if (t.zmin === undefined) return true;
    const out = [0, 0, 0, 0, 0];
    for (let c = 0; c < 8; c++) {
      const x = (c & 1 ? t.maxx : t.minx) - cam[0], y = (c & 2 ? t.maxy : t.miny) - cam[1], z = (c & 4 ? t.zmax! : t.zmin) - cam[2];
      const cx = m[0] * x + m[4] * y + m[8] * z + m[12], cy = m[1] * x + m[5] * y + m[9] * z + m[13];
      const cw = shadow ? 1 : m[3] * x + m[7] * y + m[11] * z + m[15];
      if (cx < -cw) out[0]++; if (cx > cw) out[1]++; if (cy < -cw) out[2]++; if (cy > cw) out[3]++; if (cw <= 0) out[4]++;
    }
    return !out.some((n) => n === 8);
  }

  draw(pass: GPURenderPassEncoder, g: GPUBindGroup, mode: "main" | "shadow", cascade = 0) {
    if (!this.visible) return;
    pass.setPipeline(mode === "main" ? this.pipe : this.shadowPipe);
    pass.setBindGroup(0, g);
    pass.setBindGroup(1, this.group);
    const ctx = this.ctx;
    const m = ctx ? (mode === "main" ? ctx.viewProj : ctx.shadowVP[cascade]) : undefined;
    let far = false;
    for (const t of this.tiles.values()) {
      if (!t.vb || t.n <= 0) continue;
      if (m && ctx && !this.inView(t, m, ctx.cam.pos, mode === "shadow")) continue;
      if (mode === "main" && far !== t.dist > FAR_WALL_M) { far = !far; pass.setPipeline(far ? this.farPipe : this.pipe); }
      pass.setVertexBuffer(0, t.vb);
      pass.setIndexBuffer(t.ib!, "uint32");
      // shadow maps coarser than the detail, and tiles where it is under a pixel, draw walls and roofs only
      const small = mode === "main" ? t.dist < DETAIL_M * 1.1 : ctx ? ctx.cascadeTexel[cascade] < 0.35 : true;
      pass.drawIndexed(small ? t.n : t.shell, 1, 0, 0, mode === "main" ? t.slot : 0);
    }
    if (far) pass.setPipeline(this.pipe);
    if (mode === "shadow" && cascade > 0) return;
    for (const f of this.fine.values()) {
      if (!f.vb || f.n <= 0 || (mode === "shadow" && f.box.dist > 90) || (m && ctx && !this.inView(f.box, m, ctx.cam.pos, mode === "shadow"))) continue;
      pass.setVertexBuffer(0, f.vb);
      pass.setIndexBuffer(f.ib!, "uint32");
      pass.drawIndexed(f.n, 1, 0, 0, mode === "main" ? DRAPE_LAYERS : 0);
    }
  }
}
