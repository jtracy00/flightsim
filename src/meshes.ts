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
    const l1 = d.createBindGroupLayout({ entries: [{ binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: "uniform" } }] });
    this.group = d.createBindGroup({ layout: l1, entries: [{ binding: 0, resource: { buffer: params } }] });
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
