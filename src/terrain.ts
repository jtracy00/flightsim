// CDLOD terrain (Strugar 2010): a quadtree of 64x64-quad patches picked per frame by distance, with
// vertices morphing smoothly to the next coarser grid, so there is no popping and no cracks.
import { buffer, fetchArrayBuffer, generateMips, loadTexture, mipCount, shader } from "./gpu";
import { DEPTH_FORMAT, HDR_FORMAT, MSAA, SCENE_PRELUDE } from "./frame";
import terrainWGSL from "./shaders/terrain.wgsl?raw";
import frameWGSL from "./shaders/frame.wgsl?raw";
import type { Meta } from "./meta";

const GRID = 64;
const LEAF = 64;           // metres per leaf node at 1 m spacing
const MAX_NODES = 4096;

type Planes = Float32Array[];

export function frustumPlanes(vp: Float32Array): Planes {
  // Gribb/Hartmann on a column-major matrix; reversed-Z (near: w - z... far plane omitted: infinite)
  const r = (i: number) => [vp[i], vp[4 + i], vp[8 + i], vp[12 + i]];
  const [r0, r1, r2, r3] = [r(0), r(1), r(2), r(3)];
  const p = [
    r3.map((v, i) => v + r0[i]), r3.map((v, i) => v - r0[i]),
    r3.map((v, i) => v + r1[i]), r3.map((v, i) => v - r1[i]),
    r3.map((v, i) => v - r2[i]),             // near (reversed-Z: depth <= w)
  ];
  return p.map((q) => { const l = Math.hypot(q[0], q[1], q[2]); return new Float32Array(q.map((v) => v / l)); });
}

export function boxVisible(pl: Planes, mn: number[], mx: number[]): boolean {
  for (const p of pl) {
    const x = p[0] > 0 ? mx[0] : mn[0], y = p[1] > 0 ? mx[1] : mn[1], z = p[2] > 0 ? mx[2] : mn[2];
    if (p[0] * x + p[1] * y + p[2] * z + p[3] < 0) return false;
  }
  return true;
}

export class Terrain {
  private pipe!: GPURenderPipeline;
  private shadowPipe!: GPURenderPipeline;
  private group!: GPUBindGroup;
  private fullMesh!: { vb: GPUBuffer; ib: GPUBuffer; n: number };
  private quadMesh!: { vb: GPUBuffer; ib: GPUBuffer; n: number };
  private fullInst: GPUBuffer;
  private quadInst: GPUBuffer;
  private nFull = 0;
  private nQuad = 0;
  private levels = 0;
  private ranges: number[] = [];
  private minmax: Float32Array[] = [];   // per level: [min,max] per node
  private nodesPerSide: number[] = [];
  heights!: Uint16Array;
  params!: GPUBuffer;
  lodDetail = 160;   // metres: level-0 range

  constructor(private device: GPUDevice, private meta: Meta) {
    this.fullInst = device.createBuffer({ size: MAX_NODES * 16, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST });
    this.quadInst = device.createBuffer({ size: MAX_NODES * 16, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST });
  }

  heightAt(x: number, y: number): number {
    const h = this.meta.height;
    const n = h.samples;
    const tx = Math.max(0, Math.min(n - 1.001, x / h.resolution_m));
    const ty = Math.max(0, Math.min(n - 1.001, -y / h.resolution_m));
    const i = Math.floor(tx), j = Math.floor(ty), fx = tx - i, fy = ty - j;
    const g = (a: number, b: number) => h.offset_m + (this.heights[b * n + a] - 32768) * h.scale_m;
    return (g(i, j) * (1 - fx) + g(i + 1, j) * fx) * (1 - fy) + (g(i, j + 1) * (1 - fx) + g(i + 1, j + 1) * fx) * fy;
  }

  async load(base: string, frameLayout: GPUBindGroupLayout) {
    const d = this.device, m = this.meta, n = m.height.samples;
    const [hbuf, ortho, masks] = await Promise.all([
      fetchArrayBuffer(`${base}/height.r16`),
      loadTexture(d, `${base}/ortho.jpg`, { srgb: true }),
      m.has["masks.png"] ? loadTexture(d, `${base}/masks.png`, { srgb: false }) : Promise.resolve(null),
    ]);
    this.heights = new Uint16Array(hbuf);
    const hTex = d.createTexture({ size: [n, n], format: "r16uint", usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
    d.queue.writeTexture({ texture: hTex }, this.heights, { bytesPerRow: n * 2 }, [n, n]);

    // uniforms
    const u = new Float32Array(4 * (15 + 12));
    u.set([m.size_m[0], m.size_m[1], m.height.resolution_m, n], 0);
    u.set([m.height.offset_m, m.height.scale_m, 0, 0], 4);
    u.set([m.ground_grade.gamma, m.ground_grade.saturation, m.ground_grade.gain, 0], 8);
    u.set([...m.tones.road, 0], 12);
    u.set([...m.tones.lot, 0], 16);
    u.set([...m.tones.concrete, 0], 20);
    u.set([...m.tones.grass, 0], 24);
    m.runways.slice(0, 4).forEach((r, i) => {
      u.set([r.centre[0], r.centre[1], r.axis[0], r.axis[1]], 28 + i * 8);
      u.set([r.half_length, r.half_width, r.num_a, r.num_b], 32 + i * 8);
    });
    // quadtree levels and morph ranges
    this.levels = Math.ceil(Math.log2(Math.max(m.size_m[0], m.size_m[1]) / LEAF)) + 1;
    this.ranges = [];
    for (let l = 0; l < this.levels; l++) this.ranges.push(this.lodDetail * 2 ** l);
    for (let l = 0; l < this.levels && l < 12; l++) {
      const r = this.ranges[l], prev = l ? this.ranges[l - 1] : 0;
      u.set([prev + (r - prev) * 0.66, r * 0.97, 0, 0], 60 + l * 4);
    }
    this.params = buffer(d, u, GPUBufferUsage.UNIFORM, "terrain params");
    this.buildMinMax();

    // normal map (compute), half resolution is plenty against a 1 m DEM at flight distances
    const [renderSrc, computeSrc] = terrainWGSL.split("// @@COMPUTE@@");
    const structSrc = renderSrc.slice(0, renderSrc.indexOf("@group(1)"));
    const nSize = 4096;
    const nTex = d.createTexture({
      size: [nSize, nSize], format: "rgba8unorm", mipLevelCount: mipCount(nSize, nSize),
      usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.RENDER_ATTACHMENT,
    });
    const cmod = shader(d, frameWGSL + structSrc + computeSrc, "terrain normals");
    const cp = d.createComputePipeline({ layout: "auto", compute: { module: cmod, entryPoint: "normals" } });
    const enc = d.createCommandEncoder();
    const pass = enc.beginComputePass();
    pass.setPipeline(cp);
    pass.setBindGroup(0, d.createBindGroup({
      layout: cp.getBindGroupLayout(0),
      entries: [{ binding: 0, resource: { buffer: this.params } }, { binding: 1, resource: hTex.createView() },
        { binding: 2, resource: nTex.createView({ baseMipLevel: 0, mipLevelCount: 1 }) }],
    }));
    pass.dispatchWorkgroups(nSize / 8, nSize / 8);
    pass.end();
    d.queue.submit([enc.finish()]);
    generateMips(d, nTex);

    const sampler = d.createSampler({
      minFilter: "linear", magFilter: "linear", mipmapFilter: "linear", maxAnisotropy: 8,
      addressModeU: "clamp-to-edge", addressModeV: "clamp-to-edge",
    });
    const blank = masks ?? d.createTexture({ size: [1, 1], format: "rgba8unorm", usage: GPUTextureUsage.TEXTURE_BINDING });
    const mod = shader(d, SCENE_PRELUDE + renderSrc, "terrain.wgsl");
    const layout1 = d.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: "uniform" } },
        { binding: 1, visibility: GPUShaderStage.VERTEX, texture: { sampleType: "uint" } },
        { binding: 2, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: "float" } },
        { binding: 3, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: "float" } },
        { binding: 4, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: "float" } },
        { binding: 5, visibility: GPUShaderStage.FRAGMENT, sampler: { type: "filtering" } },
      ],
    });
    this.group = d.createBindGroup({
      layout: layout1,
      entries: [
        { binding: 0, resource: { buffer: this.params } }, { binding: 1, resource: hTex.createView() },
        { binding: 2, resource: nTex.createView() }, { binding: 3, resource: ortho.createView() },
        { binding: 4, resource: blank.createView() }, { binding: 5, resource: sampler },
      ],
    });
    const layout = d.createPipelineLayout({ bindGroupLayouts: [frameLayout, layout1] });
    const vbufs: GPUVertexBufferLayout[] = [
      { arrayStride: 8, attributes: [{ shaderLocation: 0, offset: 0, format: "float32x2" }] },
      { arrayStride: 16, stepMode: "instance", attributes: [{ shaderLocation: 1, offset: 0, format: "float32x4" }] },
    ];
    this.pipe = d.createRenderPipeline({
      layout, label: "terrain",
      vertex: { module: mod, entryPoint: "vs", buffers: vbufs },
      fragment: { module: mod, entryPoint: "fs", targets: [{ format: HDR_FORMAT }] },
      primitive: { topology: "triangle-list", cullMode: "back", frontFace: "ccw" },
      depthStencil: { format: DEPTH_FORMAT, depthWriteEnabled: true, depthCompare: "greater" },
      multisample: { count: MSAA },
    });
    this.shadowPipe = d.createRenderPipeline({
      layout, label: "terrain shadow",
      vertex: { module: mod, entryPoint: "vs", buffers: vbufs },
      primitive: { topology: "triangle-list", cullMode: "none" },
      depthStencil: { format: DEPTH_FORMAT, depthWriteEnabled: true, depthCompare: "less", depthBias: 2, depthBiasSlopeScale: 2 },
    });
    this.fullMesh = this.gridMesh(GRID);
    this.quadMesh = this.gridMesh(GRID / 2);
  }

  private gridMesh(n: number) {
    const v = new Float32Array((n + 1) * (n + 1) * 2);
    for (let y = 0; y <= n; y++) for (let x = 0; x <= n; x++) v.set([x, y], (y * (n + 1) + x) * 2);
    const idx = new Uint32Array(n * n * 6);
    let k = 0;
    for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) {
      const a = y * (n + 1) + x, b = a + 1, c = a + n + 1, e = c + 1;
      // grid y runs north: counter-clockwise seen from above
      idx.set([a, b, e, a, e, c], k); k += 6;
    }
    return { vb: buffer(this.device, v, GPUBufferUsage.VERTEX), ib: buffer(this.device, idx, GPUBufferUsage.INDEX), n: idx.length };
  }

  private buildMinMax() {
    const h = this.meta.height, n = h.samples, W = this.meta.size_m[0];
    const dec = (v: number) => h.offset_m + (v - 32768) * h.scale_m;
    this.minmax = [];
    this.nodesPerSide = [];
    for (let l = 0; l < this.levels; l++) {
      const size = LEAF * 2 ** l;
      const per = Math.ceil(W / size);
      this.nodesPerSide.push(per);
      const mm = new Float32Array(per * per * 2);
      if (l === 0) {
        for (let j = 0; j < per; j++) for (let i = 0; i < per; i++) {
          let lo = Infinity, hi = -Infinity;
          const x0 = Math.floor((i * size) / h.resolution_m), y0 = Math.floor((j * size) / h.resolution_m);
          const x1 = Math.min(n - 1, x0 + size / h.resolution_m), y1 = Math.min(n - 1, y0 + size / h.resolution_m);
          for (let y = y0; y <= y1; y++) for (let x = x0; x <= x1; x++) {
            const v = this.heights[y * n + x];
            if (v < lo) lo = v; if (v > hi) hi = v;
          }
          mm[(j * per + i) * 2] = dec(lo); mm[(j * per + i) * 2 + 1] = dec(hi);
        }
      } else {
        const c = this.minmax[l - 1], cp = this.nodesPerSide[l - 1];
        for (let j = 0; j < per; j++) for (let i = 0; i < per; i++) {
          let lo = Infinity, hi = -Infinity;
          for (let dj = 0; dj < 2; dj++) for (let di = 0; di < 2; di++) {
            const ci = i * 2 + di, cj = j * 2 + dj;
            if (ci >= cp || cj >= cp) continue;
            lo = Math.min(lo, c[(cj * cp + ci) * 2]); hi = Math.max(hi, c[(cj * cp + ci) * 2 + 1]);
          }
          mm[(j * per + i) * 2] = lo; mm[(j * per + i) * 2 + 1] = hi;
        }
      }
      this.minmax.push(mm);
    }
  }

  /** Pick nodes for this view. cam: world position; planes from the camera-relative view-projection. */
  select(cam: number[], planes: Planes) {
    const W = this.meta.size_m[0], H = this.meta.size_m[1];
    const full: number[] = [], quad: number[] = [];
    const box = (l: number, i: number, j: number) => {
      const s = LEAF * 2 ** l;
      // node (i, j): j counts rows southward from the north edge (y = 0)
      const x0 = i * s, x1 = Math.min(W, x0 + s), y1 = -j * s, y0 = Math.max(-H, y1 - s);
      const per = this.nodesPerSide[l];
      const mm = this.minmax[l];
      return { x0, x1, y0, y1, zmin: mm[(j * per + i) * 2], zmax: mm[(j * per + i) * 2 + 1], s };
    };
    const sphereHits = (b: ReturnType<typeof box>, r: number) => {
      const dx = Math.max(b.x0 - cam[0], 0, cam[0] - b.x1);
      const dy = Math.max(b.y0 - cam[1], 0, cam[1] - b.y1);
      const dz = Math.max(b.zmin - cam[2], 0, cam[2] - b.zmax);
      return dx * dx + dy * dy + dz * dz <= r * r;
    };
    const visible = (b: ReturnType<typeof box>) =>
      boxVisible(planes, [b.x0 - cam[0], b.y0 - cam[1], b.zmin - cam[2]], [b.x1 - cam[0], b.y1 - cam[1], b.zmax - cam[2]]);
    // node origin in the shader is the SW corner of the full (unclipped) node square
    const add = (b: ReturnType<typeof box>, l: number) => full.push(b.x0, -(Math.round(-b.y1 / b.s)) * b.s - b.s, b.s, l);
    const addQuad = (child: ReturnType<typeof box>, l: number) => quad.push(child.x0, -(Math.round(-child.y1 / child.s)) * child.s - child.s, child.s * 2, l);

    const sel = (l: number, i: number, j: number): boolean => {
      const per = this.nodesPerSide[l];
      if (i >= per || j >= per) return true;
      const b = box(l, i, j);
      if (b.x0 >= W || b.y1 <= -H) return true;
      if (!visible(b)) return true;
      if (!sphereHits(b, this.ranges[l])) return false;
      if (l === 0) { add(b, 0); return true; }
      if (!sphereHits(b, this.ranges[l - 1])) { add(b, l); return true; }
      for (let dj = 0; dj < 2; dj++) for (let di = 0; di < 2; di++) {
        const ci = i * 2 + di, cj = j * 2 + dj;
        if (ci >= this.nodesPerSide[l - 1] || cj >= this.nodesPerSide[l - 1]) continue;
        if (!sel(l - 1, ci, cj)) {
          const c = box(l - 1, ci, cj);
          if (visible(c)) addQuad(c, l);
        }
      }
      return true;
    };
    const top = this.levels - 1;
    for (let j = 0; j < this.nodesPerSide[top]; j++) for (let i = 0; i < this.nodesPerSide[top]; i++) {
      if (!sel(top, i, j)) { const b = box(top, i, j); if (visible(b)) add(b, top); }
    }
    this.nFull = Math.min(full.length / 4, MAX_NODES);
    this.nQuad = Math.min(quad.length / 4, MAX_NODES);
    if (this.nFull) this.device.queue.writeBuffer(this.fullInst, 0, new Float32Array(full.slice(0, this.nFull * 4)));
    if (this.nQuad) this.device.queue.writeBuffer(this.quadInst, 0, new Float32Array(quad.slice(0, this.nQuad * 4)));
  }

  get stats() { return { nodes: this.nFull + this.nQuad, tris: (this.nFull * GRID * GRID + this.nQuad * GRID * GRID / 4) * 2 }; }

  draw(pass: GPURenderPassEncoder, frameGroup: GPUBindGroup, shadow = false) {
    pass.setPipeline(shadow ? this.shadowPipe : this.pipe);
    pass.setBindGroup(0, frameGroup);
    pass.setBindGroup(1, this.group);
    for (const [mesh, inst, n] of [[this.fullMesh, this.fullInst, this.nFull], [this.quadMesh, this.quadInst, this.nQuad]] as const) {
      if (!n) continue;
      pass.setVertexBuffer(0, mesh.vb);
      pass.setVertexBuffer(1, inst);
      pass.setIndexBuffer(mesh.ib, "uint32");
      pass.drawIndexed(mesh.n, n);
    }
  }
}
