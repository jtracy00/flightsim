// Static terrapipe meshes: buildings (facade shader) and fitted roads (road shader).
import { buffer, fetchArrayBuffer, shader } from "./gpu";
import { DEPTH_FORMAT, HDR_FORMAT, MSAA, SCENE_PRELUDE } from "./frame";
import { parseGLB } from "./glb";
import type { Drawable } from "./renderer";
import meshWGSL from "./shaders/meshes.wgsl?raw";

export class StaticMesh implements Drawable {
  private pipe!: GPURenderPipeline;
  private shadowPipe?: GPURenderPipeline;
  private vb!: GPUBuffer;
  private ib!: GPUBuffer;
  private n = 0;
  private group!: GPUBindGroup;
  tris = 0;
  visible = true;

  /** added to every vertex at load (places an AOI build in a larger world frame) */
  offset: [number, number] = [0, 0];
  constructor(private device: GPUDevice, private kind: "building" | "road") {}

  async load(url: string, frameLayout: GPUBindGroupLayout, tone: number[]) {
    const d = this.device;
    const g = parseGLB(await fetchArrayBuffer(url));
    const nv = g.positions.length / 3;
    const v = new Float32Array(nv * 12);
    for (let i = 0; i < nv; i++) {
      v.set(g.positions.subarray(i * 3, i * 3 + 3), i * 12);
      v[i * 12] += this.offset[0];
      v[i * 12 + 1] += this.offset[1];
      v.set(g.normals.subarray(i * 3, i * 3 + 3), i * 12 + 3);
      v.set(g.uvs.subarray(i * 2, i * 2 + 2), i * 12 + 6);
      v.set(g.colors.subarray(i * 4, i * 4 + 4), i * 12 + 8);
    }
    this.vb = buffer(d, v, GPUBufferUsage.VERTEX);
    this.ib = buffer(d, g.indices, GPUBufferUsage.INDEX);
    this.n = g.indices.length;
    this.tris = this.n / 3;
    // roads sit on the smoothed road surface; the UE terrain was lowered 12 cm under them instead
    const params = buffer(d, new Float32Array([...tone, 0, this.kind === "road" ? 0.12 : 0, 0, 0, 0]), GPUBufferUsage.UNIFORM);
    const mod = shader(d, SCENE_PRELUDE + meshWGSL, "meshes.wgsl");
    // meshes.wgsl is shared with the streamed building tiles (buildings.ts), which add roof drapes and surface
    // materials at bindings 1-7. These one-off meshes have neither: bind placeholders (drape layer -1 = off,
    // material layer 0 = plain white with a flat normal and a 4 m tile) so the layout matches.
    const F = GPUShaderStage.FRAGMENT;
    const l1 = d.createBindGroupLayout({ entries: [
      { binding: 0, visibility: GPUShaderStage.VERTEX | F, buffer: { type: "uniform" } },
      { binding: 1, visibility: F, buffer: { type: "read-only-storage" } },
      { binding: 2, visibility: F, texture: { viewDimension: "2d-array" } },
      { binding: 3, visibility: F, sampler: {} },
      { binding: 4, visibility: F, texture: { viewDimension: "2d-array" } },
      { binding: 5, visibility: F, texture: { viewDimension: "2d-array" } },
      { binding: 6, visibility: F, sampler: {} },
      { binding: 7, visibility: F, buffer: { type: "read-only-storage" } },
    ] });
    const px = (rgba: number[]) => {
      const t = d.createTexture({ size: [1, 1, 1], format: "rgba8unorm", usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
      d.queue.writeTexture({ texture: t }, new Uint8Array(rgba), { bytesPerRow: 4 }, [1, 1, 1]);
      return t.createView({ dimension: "2d-array" });
    };
    const smp = d.createSampler();
    this.group = d.createBindGroup({ layout: l1, entries: [{ binding: 0, resource: { buffer: params } },
      { binding: 1, resource: { buffer: buffer(d, new Float32Array([0, 0, 1, -1]), GPUBufferUsage.STORAGE) } },
      { binding: 2, resource: px([0, 0, 0, 255]) }, { binding: 3, resource: smp },
      { binding: 4, resource: px([255, 255, 255, 255]) }, { binding: 5, resource: px([128, 128, 255, 255]) },
      { binding: 6, resource: smp },
      { binding: 7, resource: { buffer: buffer(d, new Float32Array([4, 4, 0, 0, 0.5, 0.5, 0.5, 0]), GPUBufferUsage.STORAGE) } }] });
    const layout = d.createPipelineLayout({ bindGroupLayouts: [frameLayout, l1] });
    const vbufs: GPUVertexBufferLayout[] = [{
      arrayStride: 48, attributes: [
        { shaderLocation: 0, offset: 0, format: "float32x3" }, { shaderLocation: 1, offset: 12, format: "float32x3" },
        { shaderLocation: 2, offset: 24, format: "float32x2" }, { shaderLocation: 3, offset: 32, format: "float32x4" },
      ],
    }];
    const road = this.kind === "road";
    this.pipe = d.createRenderPipeline({
      layout, label: this.kind,
      vertex: { module: mod, entryPoint: "vs", buffers: vbufs },
      fragment: { module: mod, entryPoint: road ? "fsRoad" : "fsBuilding", targets: [{ format: HDR_FORMAT }] },
      primitive: { topology: "triangle-list", cullMode: "none" },
      depthStencil: { format: DEPTH_FORMAT, depthWriteEnabled: true, depthCompare: "greater", depthBias: road ? 4 : 0, depthBiasSlopeScale: road ? 1 : 0 },
      multisample: { count: MSAA },
    });
    if (!road) {
      this.shadowPipe = d.createRenderPipeline({
        layout, label: "building shadow",
        vertex: { module: mod, entryPoint: "vs", buffers: vbufs },
        primitive: { topology: "triangle-list", cullMode: "none" },
        depthStencil: { format: DEPTH_FORMAT, depthWriteEnabled: true, depthCompare: "less", depthBias: 2, depthBiasSlopeScale: 2 },
      });
    }
  }

  draw(pass: GPURenderPassEncoder, g: GPUBindGroup, mode: "main" | "shadow") {
    if (!this.visible || !this.n) return;
    const p = mode === "main" ? this.pipe : this.shadowPipe;
    if (!p) return;
    pass.setPipeline(p);
    pass.setBindGroup(0, g);
    pass.setBindGroup(1, this.group);
    pass.setVertexBuffer(0, this.vb);
    pass.setIndexBuffer(this.ib, "uint32");
    pass.drawIndexed(this.n);
  }
}
