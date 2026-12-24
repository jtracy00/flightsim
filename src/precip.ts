// Rain, snow and lightning strokes in front of the finished scene (shaders/precip.wgsl). The renderer owns one and draws it
// at the end of the emissive pass.
import { DEPTH_FORMAT, HDR_FORMAT, MSAA, SCENE_PRELUDE } from "./frame";
import { shader } from "./gpu";
import wgsl from "./shaders/precip.wgsl?raw";
import { Flash, Weather, meanSun } from "./weather";

const BOX = 9, BRANCHES = 37, SEG = 40;

export class Precip {
  /** drops drawn in a downpour (a stronger GPU can take more) */
  drops = 20000;
  private buf: GPUBuffer;
  private group: GPUBindGroup;
  private drop: GPURenderPipeline;
  private bolt: GPURenderPipeline;
  private splash: GPURenderPipeline;
  private splashes = 0;
  private n = 0;
  private strokes = 0;
  /** how far everything has fallen and blown, m */
  private fall = [0, 0, 0];

  constructor(private d: GPUDevice, frame: GPUBindGroupLayout) {
    this.buf = d.createBuffer({ size: 96, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, label: "precipitation" });
    const bgl = d.createBindGroupLayout({ entries: [{ binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: "uniform" } }] });
    this.group = d.createBindGroup({ layout: bgl, entries: [{ binding: 0, resource: { buffer: this.buf } }] });
    const mod = shader(d, SCENE_PRELUDE + wgsl, "precip.wgsl"), layout = d.createPipelineLayout({ bindGroupLayouts: [frame, bgl] });
    const pipe = (vs: string, fs: string, dst: GPUBlendFactor) => d.createRenderPipeline({
      layout, label: vs, vertex: { module: mod, entryPoint: vs },
      fragment: { module: mod, entryPoint: fs, targets: [{ format: HDR_FORMAT, blend: {
        color: { srcFactor: "one", dstFactor: dst, operation: "add" }, alpha: { srcFactor: "one", dstFactor: dst, operation: "add" } } }] },
      primitive: { topology: "triangle-list", cullMode: "none" },
      depthStencil: { format: DEPTH_FORMAT, depthWriteEnabled: false, depthCompare: "greater" }, multisample: { count: MSAA },
    });
    this.drop = pipe("vsDrop", "fsDrop", "one-minus-src-alpha");
    this.splash = pipe("vsSplash", "fsSplash", "one-minus-src-alpha");
    this.bolt = pipe("vsBolt", "fsBolt", "one");
  }

  /** vel: the camera's velocity (m/s); dt 0 in a frozen capture. */
  update(w: Weather, fl: Flash, cam: number[], vel: number[], groundZ: number, slope: number[], cloudGround: number, dt: number, time: number, frozen: boolean) {
    const snow = w.snow > w.rain, amount = snow ? w.snow : w.rain;
    const v = [w.wind[0], w.wind[1], snow ? -1.1 : -6.5];
    for (let i = 0; i < 3; i++) this.fall[i] = frozen ? v[i] * time : this.fall[i] + v[i] * dt;
    const L = BOX * 2.6 * 2.6 * 1e4;                  // wrapped where every box repeats closely enough: a jump of all drops once in hours
    const u = new Float32Array(24);
    for (let i = 0; i < 3; i++) { const o = cam[i] - this.fall[i]; u[i] = o - Math.floor(o / L) * L; u[4 + i] = v[i] - vel[i]; }
    this.n = amount > 0.01 && cam[2] - cloudGround < w.base + 200 ? Math.round(this.drops * (snow ? 2 : 1) * Math.min(1, 0.35 + 0.65 * amount)) : 0;
    u[3] = this.n; u[7] = snow ? 1 / 250 : 1 / 60;
    u[8] = snow ? 1 : 0; u[9] = BOX; u[10] = amount; u[11] = meanSun(w);
    const top = cloudGround + w.base + 150 - cam[2];
    u.set([fl.x - cam[0], fl.y - cam[1], top, fl.bolt && fl.age < 0.5 ? fl.glow * 2.2 : 0, fl.seed, groundZ - cam[2], -v[2], 0, slope[0], slope[1], Math.min(groundZ, cloudGround) - cam[2]], 12);
    // splashes: near the ground only
    this.splashes = this.n && !snow && cam[2] - groundZ < 9 ? 3600 : 0;
    this.strokes = u[15] > 0.02 ? 1 : 0;
    this.d.queue.writeBuffer(this.buf, 0, u);
  }

  draw(pass: GPURenderPassEncoder, frame: GPUBindGroup) {
    if (!this.n && !this.strokes) return;
    pass.setBindGroup(0, frame); pass.setBindGroup(1, this.group);
    if (this.strokes) { pass.setPipeline(this.bolt); pass.draw(6, SEG * BRANCHES); }
    if (this.n) { pass.setPipeline(this.drop); pass.draw(6, this.n); }
    if (this.splashes) { pass.setPipeline(this.splash); pass.draw(6, this.splashes); }
  }
}
