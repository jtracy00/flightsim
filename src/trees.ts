// Trees: lidar trees from an AOI's trees.bin, or a streamed instance pool (src/scatter.ts) that the
// caller fills slot by slot. GPU culling picks per instance: LOD1 mesh (near), LOD2 mesh (mid) or an
// octahedral impostor (far). Shadow cascades are culled separately. Meshes, atlases and impostors are
// built once and can be shared by another Trees with the same variant list (\`share\`).
import { buffer, fetchArrayBuffer, fetchBitmap, generateMips, mipCount, shader } from "./gpu";
import { DEPTH_FORMAT, HDR_FORMAT, MSAA, SCENE_PRELUDE } from "./frame";
import { bc7 } from "./bc7";
import { parseGLB, Geometry } from "./glb";
import type { Meta, TreeVariant } from "./meta";
import type { Drawable, FrameContext } from "./renderer";
import { frustumPlanes } from "./terrain";
import treesWGSL from "./shaders/trees.wgsl?raw";
import cullWGSL from "./shaders/tree_cull.wgsl?raw";

const PASSES = 4;        // main + 3 cascades
const IMP_N = 8;         // impostor frames per side
const IMP_FRAME = 128;   // px
const IMP_SIZE = IMP_N * IMP_FRAME;
const VI = 16;           // floats per VarInfo (trees.wgsl)
const SLOT = 256;        // dynamic uniform alignment
const MESH_CAP = 12000;  // streamed pools: visible mesh instances per variant and LOD (overflow drops to the impostor)

/** GPU resources that depend only on the variant list. */
interface TreeAssets {
  nv: number; vb: GPUBuffer; ib: GPUBuffer; varBuf: GPUBuffer; vinfo: Float32Array;
  meshes: { firstIndex: number; count: number; baseVertex: number }[]; quad: { firstIndex: number; count: number; baseVertex: number };
  atlas: GPUTexture; atlasN: GPUTexture; impA: GPUTexture; impN: GPUTexture;
}

/** How a species goes through the year (trees.wgsl phaseOf); 0: keeps its leaves. */
const SEASON_CLASS: Record<string, number> = { oak_white: 1, poplar_tulip: 2, maple_red: 3, sweetgum: 4, understory: 5, tree_mesquite: 6 };
/** Atlases with a winter half (tools/blender/trees/atlas.py bare). */
const BARE = new Set(["oak_white", "poplar_tulip", "maple_red", "sweetgum", "understory"]);

/** Mesh coordinates are stored over this (m); trees.wgsl posScale: the same from VarInfo. */
const posScale = (bound: number, centreZ: number) => (bound + centreZ) * 1.05;

export class Trees implements Drawable {
  total = 0;
  nv = 0;
  /** added to every instance position at load (places an AOI build in a larger world frame) */
  offset: [number, number] = [0, 0];
  lodScreen = [0.16, 0.1, 0.0015];
  /** streamed pools: trees thin out to none between these camera distances (m); [0, 0] = off */
  fade: [number, number] = [0, 0];
  /** streamed pools with a near and a far set per tile: they change over, tree by tree, between these distances (m) */
  band: [number, number] = [0, 0];
  /** shadow cascades this set casts into (the photo already carries the far trees' shadows) */
  shadowCascades = 3;
  /** crowns smaller than this (m) cast no shadow */
  minShadowR = 0;
  /** foliage brightness per LOD (mesh LOD0, mesh LOD1, impostor): the simpler LODs lack the full mesh's
   *  self-shadowing and read brighter at the same tint. setLodGain() applies a change to a loaded set. */
  lodGain: [number, number, number] = [1, 1, 1];
  private drawInfo?: Uint32Array;
  visible = true;
  private instBuf!: GPUBuffer;
  private visBuf!: GPUBuffer;
  private argsBuf!: GPUBuffer;
  private argsTemplate!: GPUBuffer;
  private cullBufs: GPUBuffer[] = [];
  private chunkBufs: GPUBuffer[] = [];
  private chunkCPU!: Uint32Array;
  /** streamed pools: the filled instance ranges and their bounds (x0, y0, z0, x1, y1, z1, crowns included);
   *  each pass culls only ranges whose box touches its frustum. Without it the whole pool is culled. */
  ranges?: () => { start: number; count: number; box: ArrayLike<number>; near?: number; far?: boolean }[];
  private cullGroups: GPUBindGroup[] = [];
  private cullPipe!: GPUComputePipeline;
  private drawBuf!: GPUBuffer;
  private drawGroup!: GPUBindGroup;
  private meshGroup!: GPUBindGroup;
  private impGroup!: GPUBindGroup;
  variantPipe!: (edit: (s: string) => string, mesh?: boolean, stage?: "coverage" | "colour") => GPURenderPipeline;
  private pipes: Record<string, GPURenderPipeline> = {};


  readStats?: () => Promise<number[]>;
  assets!: TreeAssets;
  private stride = 0;       // visible-list entries per pass
  private nDraw = 0;        // indirect draws per pass: 2 per variant (mesh LODs) + 1 (all impostors)

  /** the variant list instance indices refer to (opts.variants, else the AOI meta's own) */
  vars!: TreeVariant[];
  private counts: number[] = [];

  /** capacity: a streamed pool of that many instances (filled with setInstances) instead of trees.bin;
   * share: reuse another Trees' meshes, atlases and impostors (same variant list);
   * variants: a shared library list to remap this AOI's variant indices onto (by name). */
  constructor(private device: GPUDevice, readonly meta: Meta, private opts: { capacity?: number; share?: Trees; variants?: TreeVariant[] } = {}) {}

  /** Streamed pools: write n instances (12 floats each, world frame) at instance index `at`. */
  setInstances(at: number, data: Float32Array) {
    this.device.queue.writeBuffer(this.instBuf, at * 48, data.buffer, data.byteOffset, data.byteLength);
  }

  async load(base: string | null, frameLayout: GPUBindGroupLayout, frameGroup: GPUBindGroup) {
    const d = this.device, m = this.meta, vars = this.opts.share?.vars ?? this.opts.variants ?? m.trees.variants;
    this.vars = vars;
    this.nv = vars.length;
    this.counts = vars.map(() => 0);
    if (this.opts.capacity) {
      this.total = this.opts.capacity;
      this.instBuf = d.createBuffer({ size: this.total * 48, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST, label: "tree pool" });
    } else {
      const inst = new Float32Array(await fetchArrayBuffer(`${base}/trees.bin`));
      this.total = inst.length / m.trees.stride_floats;
      const map = m.trees.variants.map((v) => vars.findIndex((g) => g.name === v.name));
      if (map.some((g) => g < 0)) throw new Error("tree variant missing from the library");
      for (let k = 0; k < this.total; k++) {
        const o = k * m.trees.stride_floats + 6;
        inst[o] = map[inst[o]];
        this.counts[inst[o]]++;
        inst[k * m.trees.stride_floats] += this.offset[0];
        inst[k * m.trees.stride_floats + 1] += this.offset[1];
      }
      this.instBuf = buffer(d, inst, GPUBufferUsage.STORAGE, "tree instances");
    }
    this.assets = this.opts.share?.assets ?? await this.buildAssets(frameLayout, frameGroup);
    this.buildDraws(frameLayout);
  }

  private async buildAssets(frameLayout: GPUBindGroupLayout, frameGroup: GPUBindGroup): Promise<TreeAssets> {
    const d = this.device, vars = this.vars;
    const glbs = await Promise.all(vars.flatMap((v) => v.lods.slice(0, 2).map((f) => fetchArrayBuffer(`/assets/trees/${f}`).then(parseGLB))));

    // ---- merged geometry: mesh (v, l) = glbs[v*2 + l], then the impostor quad
    const geoms = glbs as Geometry[];
    let nVert = 4, nIdx = 6;
    for (const g of geoms) { nVert += g.positions.length / 3; nIdx += g.indices.length; }
    // 16 bytes a vertex: position snorm16 over the variant's posScale with u beside it, normal snorm8, v as a
    // float (bark repeats up the trunk: v runs to 150); 32 bytes as plain floats
    const V = new ArrayBuffer(nVert * 16), V16 = new Int16Array(V), V8 = new Int8Array(V), VF = new Float32Array(V), I = new Uint32Array(nIdx);
    const meshes: { firstIndex: number; count: number; baseVertex: number }[] = [];
    const bound = vars.map((v, i) => {
      const P = geoms[i * 2].positions, cz = v.height_m / 2;
      let R = 0;
      for (let k = 0; k < P.length; k += 3) R = Math.max(R, Math.hypot(P[k], P[k + 1], P[k + 2] - cz));
      return R * 1.02;
    });
    const sn = (v: number, m: number) => Math.round(Math.max(-1, Math.min(1, v)) * m);
    let vo = 0, io = 0;
    geoms.forEach((g, gi) => {
      const n = g.positions.length / 3, k = 1 / posScale(bound[gi >> 1], vars[gi >> 1].height_m / 2);
      // a loblolly carries its needles in flat tiers with sky between them: the sprays are drawn together toward every
      // second metre of height, each side of the crown at its own (WORKPLAN 20.4)
      const tiers = /^loblolly/.test(vars[gi >> 1].name);
      for (let i = 0; i < n; i++) {
        const o = vo + i;
        const [px, py, pz] = [g.positions[i * 3], g.positions[i * 3 + 1], g.positions[i * 3 + 2]];
        const lift = tiers && g.uvs[i * 2] < 0.5 ? 0.30 * Math.sin((pz * 2 * Math.PI) / 2.3 + 1.6 * Math.sin(Math.atan2(py, px) * 2) - 0.35 * Math.hypot(px, py)) : 0;
        for (let c = 0; c < 3; c++) {
          V16[o * 8 + c] = sn((g.positions[i * 3 + c] + (c === 2 ? lift : 0)) * k, 32767);
          V8[o * 16 + 8 + c] = sn(g.normals[i * 3 + c], 127);
        }
        V16[o * 8 + 3] = sn(g.uvs[i * 2], 32767);
        VF[o * 4 + 3] = g.uvs[i * 2 + 1];
      }
      I.set(g.indices, io);
      meshes.push({ firstIndex: io, count: g.indices.length, baseVertex: vo });
      vo += n; io += g.indices.length;
    });
    I.set([0, 1, 2, 2, 1, 3], io);
    const quad = { firstIndex: io, count: 6, baseVertex: 0 };
    const vb = buffer(d, new Uint8Array(V), GPUBufferUsage.VERTEX);
    const ib = buffer(d, I, GPUBufferUsage.INDEX);

    // ---- leaf atlases (one layer per atlas name), alpha-coverage-preserving mips
    const atlasNames = [...new Set(vars.map((v) => v.atlas))];
    const bareNames = atlasNames.filter((a) => BARE.has(a));
    const upload = async (suffix: string, format: GPUTextureFormat, coverage: boolean) => {
      // the glbs embed a 2x2 placeholder; the real leaf/needle/bark atlases sit beside them
      const bitmaps = await Promise.all(atlasNames.map((a) => fetchBitmap(`/assets/trees/${a}${suffix}.png`)));
      const aw = Math.max(...bitmaps.map((b) => b.width)), ah = Math.max(...bitmaps.map((b) => b.height));
      const srgb = format.endsWith("srgb"), mips = mipCount(aw, ah), bc = bc7(d);
      const tex = bc.array(aw, ah, atlasNames.length + (coverage ? bareNames.length : 0), mips, srgb, "tree atlas" + suffix), stage = bc.stage(aw, ah, mips, srgb);
      for (let i = 0; i < bitmaps.length; i++) {
        let bmp = bitmaps[i];
        if (bmp.width !== aw || bmp.height !== ah) bmp = await createImageBitmap(bmp, { resizeWidth: aw, resizeHeight: ah, premultiplyAlpha: "none", colorSpaceConversion: "none" });
        d.queue.copyExternalImageToTexture({ source: bmp }, { texture: stage }, [aw, ah]);
        generateMips(d, stage, coverage);
        bc.encode(stage, tex, i);
        bmp.close(); bitmaps[i].close();
      }
      // the winter sprays follow, one more layer each: only the leaf half is read. Twigs keep their true cover in the mips
      if (coverage) for (let i = 0; i < bareNames.length; i++) {
        const b0 = await fetchBitmap(`/assets/trees/${bareNames[i]}_bare.png`);
        const bmp = await createImageBitmap(b0, { resizeWidth: aw / 2, resizeHeight: ah, premultiplyAlpha: "none", colorSpaceConversion: "none" });
        for (const x of [0, aw / 2]) d.queue.copyExternalImageToTexture({ source: bmp }, { texture: stage, origin: [x, 0] }, [aw / 2, ah]);
        generateMips(d, stage, false);
        bc.encode(stage, tex, atlasNames.length + i);
        bmp.close(); b0.close();
      }
      void d.queue.onSubmittedWorkDone().then(() => stage.destroy());
      return tex;
    };
    const atlas = await upload("", "rgba8unorm-srgb", true);
    // leaf/bark normal maps (same layout as the atlas): per-leaf tilt inside each spray card, bark furrows
    const atlasN = await upload("_n", "rgba8unorm", false);

    // ---- per-variant info
    const vinfo = new Float32Array(this.nv * VI);
    let nBare = 0;
    vars.forEach((v, i) => {
      const cz = v.height_m / 2;
      vinfo.set([...v.crown_centre_m, bound[i], ...v.crown_radii_m, v.height_m, cz, atlasNames.indexOf(v.atlas), v.crown_transmittance ?? 0, v.canopy_scatter ?? 1,
        SEASON_CLASS[v.atlas] ?? 0, BARE.has(v.atlas) ? atlasNames.length + bareNames.indexOf(v.atlas) : atlasNames.indexOf(v.atlas), BARE.has(v.atlas) ? this.nv + nBare++ : i, 0], i * VI);
    });
    const varBuf = buffer(d, vinfo, GPUBufferUsage.STORAGE);

    const impA = bc7(d).array(IMP_SIZE, IMP_SIZE, this.nv + nBare, 5, false, "impostor albedo");
    const impN = bc7(d).array(IMP_SIZE, IMP_SIZE, this.nv + nBare, 5, false, "impostor normal");
    const assets: TreeAssets = { nv: this.nv, vb, ib, varBuf, vinfo, meshes, quad, atlas, atlasN, impA, impN };
    this.bakeImpostors(assets, frameLayout, frameGroup);
    return assets;
  }

  private layouts() {
    const d = this.device, all = GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT;
    const l1 = d.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: all, buffer: { type: "read-only-storage" } },
        { binding: 1, visibility: all, buffer: { type: "read-only-storage" } },
        { binding: 2, visibility: all, buffer: { type: "read-only-storage" } },
        { binding: 3, visibility: all, texture: { sampleType: "float", viewDimension: "2d-array" } },
        { binding: 4, visibility: all, texture: { sampleType: "float", viewDimension: "2d-array" } },
        { binding: 5, visibility: all, sampler: { type: "filtering" } },
      ],
    });
    const l2 = d.createBindGroupLayout({ entries: [{ binding: 0, visibility: all, buffer: { type: "uniform", hasDynamicOffset: true } }] });
    const l3 = d.createBindGroupLayout({ entries: [{ binding: 0, visibility: all, buffer: { type: "uniform", hasDynamicOffset: true } }] });
    const smp = d.createSampler({ minFilter: "linear", magFilter: "linear", mipmapFilter: "linear", maxAnisotropy: 4, addressModeV: "repeat" });
    const grp = (inst: GPUBuffer, vis: GPUBuffer, varBuf: GPUBuffer, a: GPUTexture, b: GPUTexture) => d.createBindGroup({
      layout: l1, entries: [
        { binding: 0, resource: { buffer: inst } }, { binding: 1, resource: { buffer: vis } },
        { binding: 2, resource: { buffer: varBuf } }, { binding: 3, resource: a.createView({ dimension: "2d-array" }) },
        { binding: 4, resource: b.createView({ dimension: "2d-array" }) }, { binding: 5, resource: smp },
      ],
    });
    const mod = shader(d, SCENE_PRELUDE + treesWGSL, "trees.wgsl");
    const meshVB: GPUVertexBufferLayout[] = [{
      arrayStride: 16, attributes: [
        { shaderLocation: 0, offset: 0, format: "snorm16x4" }, { shaderLocation: 1, offset: 8, format: "snorm8x4" },
        { shaderLocation: 2, offset: 12, format: "float32" },
      ],
    }];
    return { l1, l2, l3, grp, mod, meshVB };
  }

  /** 8x8 hemi-octahedral views of each variant's LOD1 mesh into the impostor arrays (once per variant list). */
  private bakeImpostors(A: TreeAssets, frameLayout: GPUBindGroupLayout, frameGroup: GPUBindGroup) {
    const d = this.device;
    const { l1, l2, l3, grp, mod, meshVB } = this.layouts();
    const dummyBuf = d.createBuffer({ size: 16, usage: GPUBufferUsage.STORAGE });
    const dummy = d.createTexture({ size: [1, 1, 1], format: "rgba8unorm", usage: GPUTextureUsage.TEXTURE_BINDING });
    const bakeGroup = grp(dummyBuf, dummyBuf, A.varBuf, A.atlas, dummy);
    const drawBuf = buffer(d, new Uint32Array(SLOT / 4), GPUBufferUsage.UNIFORM);
    const drawGroup = d.createBindGroup({ layout: l2, entries: [{ binding: 0, resource: { buffer: drawBuf, size: 16 } }] });
    const bakePipe = d.createRenderPipeline({
      layout: d.createPipelineLayout({ bindGroupLayouts: [frameLayout, l1, l2, l3] }), label: "impostor bake",
      vertex: { module: mod, entryPoint: "vsBake", buffers: meshVB },
      fragment: { module: mod, entryPoint: "fsBake", targets: [{ format: "rgba8unorm" }, { format: "rgba8unorm" }] },
      primitive: { topology: "triangle-list", cullMode: "none" },
      depthStencil: { format: DEPTH_FORMAT, depthWriteEnabled: true, depthCompare: "less" },
    });
    const over: GPUBlendState = { color: { srcFactor: "src-alpha", dstFactor: "one-minus-src-alpha" }, alpha: { srcFactor: "one", dstFactor: "one-minus-src-alpha" } };
    const barePipe = d.createRenderPipeline({
      layout: d.createPipelineLayout({ bindGroupLayouts: [frameLayout, l1, l2, l3] }), label: "bare impostor bake",
      vertex: { module: mod, entryPoint: "vsBake", buffers: meshVB },
      fragment: { module: mod, entryPoint: "fsBakeBare", targets: [{ format: "rgba8unorm", blend: over }, { format: "rgba8unorm", blend: over }] },
      primitive: { topology: "triangle-list", cullMode: "none" },
      depthStencil: { format: DEPTH_FORMAT, depthWriteEnabled: false, depthCompare: "always" },
    });
    const frames = IMP_N * IMP_N, vinfo = A.vinfo;
    const bk = new Float32Array((this.nv * frames * SLOT) / 4);
    const bku = new Uint32Array(bk.buffer);
    for (let v = 0; v < this.nv; v++) for (let f = 0; f < frames; f++) {
      const fx = f % IMP_N, fy = Math.floor(f / IMP_N);
      const ex = -1 + (2 * fx) / (IMP_N - 1), ey = -1 + (2 * fy) / (IMP_N - 1);
      const tx = (ex + ey) / 2, ty = (ex - ey) / 2;
      const dz = Math.max(1 - Math.abs(tx) - Math.abs(ty), 0);
      const l = Math.hypot(tx, ty, dz) || 1;
      const o = ((v * frames + f) * SLOT) / 4;
      bk.set([tx / l, ty / l, dz / l, 0, 0, 0, vinfo[v * VI + 8], vinfo[v * VI + 3]], o);
      bku.set([v, vinfo[v * VI + 9], vinfo[v * VI + 13], 0], o + 8);
    }
    const bkBuf = buffer(d, bk, GPUBufferUsage.UNIFORM);
    const bkGroup = d.createBindGroup({ layout: l3, entries: [{ binding: 0, resource: { buffer: bkBuf, size: 48 } }] });
    const depth = d.createTexture({ size: [IMP_SIZE, IMP_SIZE], format: DEPTH_FORMAT, usage: GPUTextureUsage.RENDER_ATTACHMENT });
    const bc = bc7(d), stA = bc.stage(IMP_SIZE, IMP_SIZE, 5, false), stN = bc.stage(IMP_SIZE, IMP_SIZE, 5, false);
    const jobs = [...Array(this.nv).keys()].flatMap((v) => (vinfo[v * VI + 14] >= this.nv ? [[v, v], [v, vinfo[v * VI + 14]]] : [[v, v]]));
    for (const [v, layer] of jobs) {
      const bare = layer !== v;
      const enc = d.createCommandEncoder();
      const view = (t: GPUTexture) => t.createView({ baseMipLevel: 0, mipLevelCount: 1 });
      const pass = enc.beginRenderPass({
        colorAttachments: [
          { view: view(stA), loadOp: "clear", storeOp: "store", clearValue: [0, 0, 0, 0] },
          { view: view(stN), loadOp: "clear", storeOp: "store", clearValue: bare ? [0, 0, 0, 0] : [0.5, 0.5, 1, 0] },
        ],
        depthStencilAttachment: { view: depth.createView(), depthClearValue: 1, depthLoadOp: "clear", depthStoreOp: "discard" },
      });
      pass.setPipeline(bare ? barePipe : bakePipe);
      pass.setBindGroup(0, frameGroup);
      pass.setBindGroup(1, bakeGroup);
      pass.setBindGroup(2, drawGroup, [0]);
      pass.setVertexBuffer(0, A.vb);
      pass.setIndexBuffer(A.ib, "uint32");
      const mesh = A.meshes[v * 2];
      for (let f = 0; f < frames; f++) {
        pass.setViewport((f % IMP_N) * IMP_FRAME, Math.floor(f / IMP_N) * IMP_FRAME, IMP_FRAME, IMP_FRAME, 0, 1);
        pass.setBindGroup(3, bkGroup, [(v * frames + f) * SLOT]);
        pass.drawIndexed(mesh.count, 1, mesh.firstIndex, mesh.baseVertex);
      }
      pass.end();
      d.queue.submit([enc.finish()]);
      generateMips(d, stA);
      generateMips(d, stN);
      bc.encode(stA, A.impA, layer);
      bc.encode(stN, A.impN, layer);
    }
    void d.queue.onSubmittedWorkDone().then(() => { stA.destroy(); stN.destroy(); depth.destroy(); });
  }

  setLodGain(g: [number, number, number]) {
    this.lodGain = g;
    const di = this.drawInfo;
    if (!di) return;
    const f = new Float32Array(di.buffer);
    for (let p = 0; p < PASSES; p++) for (let k = 0; k < this.nDraw; k++) {
      f[((p * this.nDraw + k) * SLOT) / 4 + 2] = g[k === this.nDraw - 1 ? 2 : k & 1];
    }
    this.device.queue.writeBuffer(this.drawBuf, 0, di);
  }

  /** Culling outputs, indirect args and pipelines for this instance set. */
  private buildDraws(frameLayout: GPUBindGroupLayout) {
    const d = this.device, A = this.assets, nv = this.nv;
    // visible list per pass: [impostors: total][mesh (v, lod) regions: cap each]
    const caps = this.counts.flatMap((c) => this.opts.capacity ? [MESH_CAP, MESH_CAP] : [c, c]);
    const meshBase = new Uint32Array(2 * nv * 2);
    let acc = this.total;
    for (let k = 0; k < 2 * nv; k++) { meshBase[k] = acc; meshBase[2 * nv + k] = caps[k]; acc += caps[k]; }
    this.stride = acc;
    this.nDraw = 2 * nv + 1;
    this.visBuf = d.createBuffer({ size: PASSES * this.stride * 4, usage: GPUBufferUsage.STORAGE });
    const args = new Uint32Array(PASSES * this.nDraw * 5);
    const drawInfo = new Uint32Array((PASSES * this.nDraw * SLOT) / 4);
    for (let p = 0; p < PASSES; p++) for (let k = 0; k < this.nDraw; k++) {
      const imp = k === 2 * nv;
      const mesh = imp ? A.quad : A.meshes[k];
      args.set([mesh.count, 0, mesh.firstIndex, mesh.baseVertex, 0], (p * this.nDraw + k) * 5);
      drawInfo.set([p * this.stride + (imp ? 0 : meshBase[k]), imp ? 0 : k >> 1], ((p * this.nDraw + k) * SLOT) / 4);
      new Float32Array(drawInfo.buffer).set([this.lodGain[imp ? 2 : k & 1]], ((p * this.nDraw + k) * SLOT) / 4 + 2);
    }
    this.argsTemplate = buffer(d, args, GPUBufferUsage.COPY_SRC);
    this.argsBuf = d.createBuffer({ size: args.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });
    this.drawBuf = buffer(d, drawInfo, GPUBufferUsage.UNIFORM);
    this.drawInfo = drawInfo;
    const baseBuf = buffer(d, meshBase, GPUBufferUsage.STORAGE);

    const cmod = shader(d, cullWGSL, "tree_cull.wgsl");
    this.cullPipe = d.createComputePipeline({ layout: "auto", compute: { module: cmod, entryPoint: "cull" } });
    const maxChunks = Math.ceil(this.total / 128) + 512;
    this.chunkCPU = new Uint32Array(maxChunks * 2);
    for (let p = 0; p < PASSES; p++) {
      const ub = d.createBuffer({ size: 8 * 16 + 80, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
      this.cullBufs.push(ub);
      const cb = d.createBuffer({ size: maxChunks * 8, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST, label: "tree cull chunks" });
      this.chunkBufs.push(cb);
      this.cullGroups.push(d.createBindGroup({
        layout: this.cullPipe.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: ub } }, { binding: 1, resource: { buffer: this.instBuf } },
          { binding: 2, resource: { buffer: A.varBuf } }, { binding: 3, resource: { buffer: this.visBuf } },
          { binding: 4, resource: { buffer: this.argsBuf } }, { binding: 5, resource: { buffer: baseBuf } },
          { binding: 6, resource: { buffer: cb } },
        ],
      }));
    }

    const { l1, l2, grp, mod, meshVB } = this.layouts();
    this.meshGroup = grp(this.instBuf, this.visBuf, A.varBuf, A.atlas, A.atlasN);
    this.impGroup = grp(this.instBuf, this.visBuf, A.varBuf, A.impA, A.impN);
    this.drawGroup = d.createBindGroup({ layout: l2, entries: [{ binding: 0, resource: { buffer: this.drawBuf, size: 16 } }] });
    const layout = d.createPipelineLayout({ bindGroupLayouts: [frameLayout, l1, l2] });
    const main = (vs: string, fs: string, buffers: GPUVertexBufferLayout[]) => d.createRenderPipeline({
      layout, label: fs,
      vertex: { module: mod, entryPoint: vs, buffers },
      fragment: { module: mod, entryPoint: fs, targets: [{ format: HDR_FORMAT }] },
      primitive: { topology: "triangle-list", cullMode: "none" },
      depthStencil: { format: DEPTH_FORMAT, depthWriteEnabled: true, depthCompare: "greater" },
      multisample: { count: MSAA, alphaToCoverageEnabled: true },
    });
    const shadowP = (vs: string, fs: string, buffers: GPUVertexBufferLayout[]) => d.createRenderPipeline({
      layout, label: fs,
      vertex: { module: mod, entryPoint: vs, buffers },
      fragment: { module: mod, entryPoint: fs, targets: [] },
      primitive: { topology: "triangle-list", cullMode: "none" },
      depthStencil: { format: DEPTH_FORMAT, depthWriteEnabled: true, depthCompare: "less", depthBias: 2, depthBiasSlopeScale: 2.5 },
    });
    /** look-dev: a main pipeline from an edited shader, to time one term (sim.ablate); stage: of the coverage-first pair */
    this.variantPipe = (edit, mesh = true, stage) => {
      const m = shader(d, edit(SCENE_PRELUDE + treesWGSL), "trees.wgsl"), z = stage === "coverage";
      return d.createRenderPipeline({ layout, vertex: { module: m, entryPoint: mesh ? "vsMesh" : "vsImp", buffers: mesh ? meshVB : [] },
        fragment: { module: m, entryPoint: (mesh ? "fsMesh" : "fsImp") + (z ? "Z" : ""), targets: [{ format: HDR_FORMAT, writeMask: z ? 0 : GPUColorWrite.ALL }] },
        primitive: { topology: "triangle-list", cullMode: "none" },
        depthStencil: { format: DEPTH_FORMAT, depthWriteEnabled: stage !== "colour", depthCompare: stage === "colour" ? "equal" : "greater" },
        multisample: { count: MSAA, alphaToCoverageEnabled: stage !== "colour" } });
    };
    this.pipes.mesh = main("vsMesh", "fsMesh", meshVB);
    this.pipes.imp = main("vsImp", "fsImp", []);
    const zp = (vs: string, fs: string, buffers: GPUVertexBufferLayout[], z: boolean) => d.createRenderPipeline({
      layout, label: `${fs} ${z ? "coverage" : "colour"}`,
      vertex: { module: mod, entryPoint: vs, buffers },
      fragment: { module: mod, entryPoint: fs, targets: [{ format: HDR_FORMAT, writeMask: z ? 0 : GPUColorWrite.ALL }] },
      primitive: { topology: "triangle-list", cullMode: "none" },
      depthStencil: { format: DEPTH_FORMAT, depthWriteEnabled: z, depthCompare: z ? "greater" : "equal" },
      multisample: { count: MSAA, alphaToCoverageEnabled: z },
    });
    this.pipes.meshZ = zp("vsMesh", "fsMeshZ", meshVB, true);
    this.pipes.meshC = zp("vsMesh", "fsMesh", meshVB, false);
    this.pipes.impZ = zp("vsImp", "fsImpZ", [], true);
    this.pipes.impC = zp("vsImp", "fsImp", [], false);
    this.pipes.meshShadow = shadowP("vsMesh", "fsMeshShadow", meshVB);
    this.pipes.impShadow = shadowP("vsImpShadow", "fsImpShadow", []);
  }

  prepare(enc: GPUCommandEncoder, ctx: FrameContext) {
    if (!this.visible || !this.total) return;
    const d = this.device;
    enc.copyBufferToBuffer(this.argsTemplate, 0, this.argsBuf, 0, this.argsTemplate.size);
    const tanY = Math.tan(ctx.cam.fovY / 2);
    const skip = (p: number) => p > 0 && (!ctx.cascadeUpdate[p - 1] || p - 1 >= this.shadowCascades);
    const ranges = this.ranges ? this.ranges() : [{ start: 0, count: this.total, box: null as ArrayLike<number> | null, near: 1, far: false }];
    const nChunks: number[] = new Array(PASSES).fill(0);
    for (let p = 0; p < PASSES; p++) {
      if (skip(p)) continue;
      const vp = p === 0 ? ctx.viewProj : ctx.shadowVP[p - 1];
      const planes = frustumPlanes(vp);
      if (p > 0) { // orthographic cascades: add the far plane (z <= w)
        const r2 = [vp[2], vp[6], vp[10], vp[14]], r3 = [vp[3], vp[7], vp[11], vp[15]];
        const q = r3.map((v, i) => v - r2[i]);
        const l = Math.hypot(q[0], q[1], q[2]);
        planes.push(new Float32Array(q.map((v) => v / l)));
        // receivers nearer than the previous split read the previous cascade: skip casters that can only
        // shade those (margin covers a tall tree's shadow length)
        if (p > 1) {
          const f = ctx.cam.forward;
          planes.push(new Float32Array([f[0], f[1], f[2], -(ctx.cascadeSplits[p - 2] - 80)]));
        }
      }
      const u = new Float32Array(8 * 4 + 20);
      planes.forEach((pl, i) => u.set(pl, i * 4));
      // w: shadow passes drop crowns smaller than this (about one shadow texel)
      u.set([...ctx.cam.pos, p > 0 ? Math.max(ctx.cascadeTexel[p - 1] * 0.8, this.minShadowR) : 0], 32);
      this.scale = ctx.scale;
      // (the smallest crowns go by the pixels drawn, not the window's)
      u.set([this.lodScreen[0], this.lodScreen[1], (p === 0 ? this.lodScreen[2] : this.lodScreen[2] * 3) / Math.max(ctx.scale, 0.7), tanY], 36);
      new Uint32Array(u.buffer).set([this.total, p, p > 0 ? 1 : 0, this.nv, this.stride, this.nDraw, Math.round((ctx.bare ?? 0) * 1000), 0], 40);
      u.set([this.fade[0], this.fade[1], this.band[0], this.band[1]], 48);
      d.queue.writeBuffer(this.cullBufs[p], 0, u);
      // chunk list: ranges whose box is inside every plane (camera-relative), 128 instances per workgroup
      const cp = ctx.cam.pos, out = this.chunkCPU, cap = out.length / 2;
      let n = 0;
      for (const r of ranges) {
        if (r.count <= 0) continue;
        const b = r.box;
        if (b) {
          let inside = true;
          for (const pl of planes) {
            if (pl[0] * pl[0] + pl[1] * pl[1] + pl[2] * pl[2] === 0) continue;
            // the box corner furthest along the plane normal
            const x = (pl[0] >= 0 ? b[3] : b[0]) - cp[0], y = (pl[1] >= 0 ? b[4] : b[1]) - cp[1], z = (pl[2] >= 0 ? b[5] : b[2]) - cp[2];
            if (pl[0] * x + pl[1] * y + pl[2] * z + pl[3] < 0) { inside = false; break; }
          }
          if (!inside) continue;
          // a set none of whose trees show at this distance: near ones all beyond the changeover, far ones all before it
          if (this.band[1] > 0) {
            const mn = Math.hypot(...[0, 1, 2].map((k) => Math.max(b[k] - cp[k], 0, cp[k] - b[k + 3])));
            const mx = Math.hypot(...[0, 1, 2].map((k) => Math.max(cp[k] - b[k], b[k + 3] - cp[k])));
            if (r.far ? mx < this.band[0] && r.near === 1 : mn > this.band[1]) continue;
          }
        }
        // packed: far set in the start's top bit, how far the tile's near set has come in (0..255) in the end's top byte
        const end = r.start + r.count, hi = r.far ? 0x80000000 : 0, up = Math.round((r.near ?? 1) * 255) * 0x1000000;
        for (let c = r.start; c < end && n < cap; c += 128) { out[2 * n] = c + hi; out[2 * n + 1] = Math.min(c + 128, end) + up; n++; }
      }
      nChunks[p] = n;
      if (n) d.queue.writeBuffer(this.chunkBufs[p], 0, out, 0, n * 2);
    }
    const pass = enc.beginComputePass({ label: "tree cull", timestampWrites: ctx.ts?.("treeCull") });
    pass.setPipeline(this.cullPipe);
    for (let p = 0; p < PASSES; p++) {
      if (skip(p) || !nChunks[p]) continue;
      pass.setBindGroup(0, this.cullGroups[p]);
      pass.dispatchWorkgroups(nChunks[p]);
    }
    pass.end();
  }

  draw(pass: GPURenderPassEncoder, g: GPUBindGroup, mode: "main" | "shadow", cascade: number) {
    if (!this.visible || !this.total) return;
    if (mode === "shadow" && cascade >= this.shadowCascades) return;
    const p = mode === "main" ? 0 : 1 + cascade;
    const shadow = mode !== "main";
    pass.setBindGroup(0, g);
    pass.setVertexBuffer(0, this.assets.vb);
    pass.setIndexBuffer(this.assets.ib, "uint32");
    const meshes = (pipe: GPURenderPipeline) => {
      pass.setPipeline(pipe);
      pass.setBindGroup(1, this.meshGroup);
      for (let k = 0; k < 2 * this.nv; k++) {
        const q = p * this.nDraw + k;
        pass.setBindGroup(2, this.drawGroup, [q * SLOT]);
        pass.drawIndexedIndirect(this.argsBuf, q * 20);
      }
    };
    // every variant's impostors in one draw (the shader reads the variant per instance)
    const imps = (pipe: GPURenderPipeline) => {
      const q = p * this.nDraw + 2 * this.nv;
      pass.setPipeline(pipe);
      pass.setBindGroup(1, this.impGroup);
      pass.setBindGroup(2, this.drawGroup, [q * SLOT]);
      pass.drawIndexedIndirect(this.argsBuf, q * 20);
    };
    if (shadow) { meshes(this.pipes.meshShadow); imps(this.pipes.impShadow); return; }
    // (drawn small, the cards' second trip through the vertex stage costs more than the shading it saves)
    const z = this.scale < 0.8 ? this.zFirst & 1 : this.zFirst;
    if (z & 1) meshes(this.pipes.meshZ);
    if (z & 2) imps(this.pipes.impZ);
    meshes(z & 1 ? this.pipes.meshC : this.pipes.mesh);
    imps(z & 2 ? this.pipes.impC : this.pipes.imp);
  }
  private scale = 1;
  /** coverage before colour: 1 meshes, 2 impostors (trees.wgsl fsMeshZ) */
  zFirst = 3;
}
