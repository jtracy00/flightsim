import { buffer, shader } from "./gpu";
import { DEPTH_FORMAT, HDR_FORMAT, MSAA, SCENE_PRELUDE } from "./frame";
import type { Drawable } from "./renderer";
import type { Meta } from "./meta";
import waterWGSL from "./shaders/water.wgsl?raw";

export class Water implements Drawable {
  private pipe: GPURenderPipeline;
  private group: GPUBindGroup;
  skyK = 1.0;
  private params: GPUBuffer;

  constructor(private device: GPUDevice, meta: Meta, frameLayout: GPUBindGroupLayout, halfSize = 120000) {
    const level = (meta.water_level_m ?? 0) + 0.12;
    const cx = meta.size_m[0] / 2, cy = -meta.size_m[1] / 2;
    this.params = buffer(device, new Float32Array([level, 0, 0, 0, ...meta.tones.water, this.skyK, cx, cy, halfSize, 0]), GPUBufferUsage.UNIFORM);
    const mod = shader(device, SCENE_PRELUDE + waterWGSL, "water.wgsl");
    const l1 = device.createBindGroupLayout({ entries: [{ binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: "uniform" } }] });
    this.group = device.createBindGroup({ layout: l1, entries: [{ binding: 0, resource: { buffer: this.params } }] });
    this.pipe = device.createRenderPipeline({
      layout: device.createPipelineLayout({ bindGroupLayouts: [frameLayout, l1] }), label: "water",
      vertex: { module: mod, entryPoint: "vs" },
      fragment: { module: mod, entryPoint: "fs", targets: [{ format: HDR_FORMAT }] },
      primitive: { topology: "triangle-list", cullMode: "none" },
      depthStencil: { format: DEPTH_FORMAT, depthWriteEnabled: true, depthCompare: "greater" },
      multisample: { count: MSAA },
    });
  }

  draw(pass: GPURenderPassEncoder, g: GPUBindGroup, mode: "main" | "shadow") {
    if (mode !== "main") return;
    pass.setPipeline(this.pipe);
    pass.setBindGroup(0, g);
    pass.setBindGroup(1, this.group);
    pass.draw(6);
  }
}
