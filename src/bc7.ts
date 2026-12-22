// GPU texture compression at load: RGBA8 with mips in, BC7 (1 byte a texel, a quarter of RGBA8) out, by a compute shader
// (shaders/bc7.wgsl). Used for the streamed terrain pages, the tree atlases and the impostors; nothing on disk changes.
// Without BC support (some non-Apple mobile GPUs) the same calls copy the plain RGBA8.
import { shader } from "./gpu";
import bc7WGSL from "./shaders/bc7.wgsl?raw";

const ALIGN = 256;

export class BC7 {
  readonly on: boolean;
  private pipe?: GPUComputePipeline;
  private uni?: GPUBuffer;
  private out?: GPUBuffer;
  constructor(private device: GPUDevice) {
    this.on = device.features.has("texture-compression-bc") && new URLSearchParams((globalThis as { location?: Location }).location?.search ?? "").get("bc") !== "0";
    if (!this.on) return;
    this.pipe = device.createComputePipeline({ layout: "auto", label: "bc7", compute: { module: shader(device, bc7WGSL, "bc7.wgsl"), entryPoint: "main" } });
    this.uni = device.createBuffer({ size: ALIGN * 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, label: "bc7 params" });
  }
  format(srgb: boolean): GPUTextureFormat { return this.on ? (srgb ? "bc7-rgba-unorm-srgb" : "bc7-rgba-unorm") : srgb ? "rgba8unorm-srgb" : "rgba8unorm"; }

  /** A 2D-array texture to encode into. w, h must be multiples of 4. */
  array(w: number, h: number, layers: number, mips: number, srgb: boolean, label: string): GPUTexture {
    return this.device.createTexture({ size: [w, h, layers], format: this.format(srgb), mipLevelCount: mips, label, usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
  }
  /** The matching RGBA8 source for one layer (render or copy into level 0, generateMips, then encode). */
  stage(w: number, h: number, mips: number, srgb: boolean, extra = 0): GPUTexture {
    return this.device.createTexture({ size: [w, h], format: srgb ? "rgba8unorm-srgb" : "rgba8unorm", mipLevelCount: mips, label: "bc7 stage", viewFormats: ["rgba8unorm"],
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.COPY_SRC | GPUTextureUsage.RENDER_ATTACHMENT | extra });
  }

  /** Every mip of src (one layer) into dst's `layer`. Everything is queued before this returns, so src can be reused. */
  encode(src: GPUTexture, dst: GPUTexture, layer: number) {
    const d = this.device, enc = d.createCommandEncoder({ label: "bc7" }), n = dst.mipLevelCount;
    if (!this.on) {
      for (let m = 0; m < n; m++) enc.copyTextureToTexture({ texture: src, mipLevel: m }, { texture: dst, mipLevel: m, origin: [0, 0, layer] }, [Math.max(1, src.width >> m), Math.max(1, src.height >> m)]);
      d.queue.submit([enc.finish()]);
      return;
    }
    const lv = [];
    let at = 0;
    for (let m = 0; m < n; m++) {
      const bw = Math.ceil(Math.max(1, src.width >> m) / 4), bh = Math.ceil(Math.max(1, src.height >> m) / 4), stride = Math.ceil((bw * 16) / ALIGN) * ALIGN;
      lv.push({ bw, bh, stride, at });
      at += stride * bh;
    }
    if (!this.out || this.out.size < at) { this.out?.destroy(); this.out = d.createBuffer({ size: at, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC, label: "bc7 blocks" }); }
    const u = new Uint32Array((ALIGN * n) / 4);
    lv.forEach((l, m) => u.set([l.bw, l.bh, l.stride / 16, l.at / 16], (m * ALIGN) / 4));
    d.queue.writeBuffer(this.uni!, 0, u);
    const pass = enc.beginComputePass();
    pass.setPipeline(this.pipe!);
    lv.forEach((l, m) => {
      pass.setBindGroup(0, d.createBindGroup({ layout: this.pipe!.getBindGroupLayout(0), entries: [
        { binding: 0, resource: { buffer: this.uni!, offset: m * ALIGN, size: 16 } },
        { binding: 1, resource: src.createView({ format: "rgba8unorm", baseMipLevel: m, mipLevelCount: 1 }) },
        { binding: 2, resource: { buffer: this.out! } }] }));
      pass.dispatchWorkgroups(Math.ceil(l.bw / 8), Math.ceil(l.bh / 8));
    });
    pass.end();
    lv.forEach((l, m) => enc.copyBufferToTexture({ buffer: this.out!, offset: l.at, bytesPerRow: l.stride, rowsPerImage: l.bh }, { texture: dst, mipLevel: m, origin: [0, 0, layer] }, [l.bw * 4, l.bh * 4]));
    d.queue.submit([enc.finish()]);
  }
}

let shared: BC7 | undefined;
export const bc7 = (device: GPUDevice) => (shared ??= new BC7(device));
