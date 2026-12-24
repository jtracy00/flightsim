// WebGPU device setup and small helpers shared by every renderer module.

export interface GPU {
  device: GPUDevice;
  context: GPUCanvasContext;
  canvasFormat: GPUTextureFormat;
  features: Set<string>;
}

export async function initGPU(canvas: HTMLCanvasElement): Promise<GPU> {
  if (!navigator.gpu) throw new Error("WebGPU is not available in this browser.");
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
  if (!adapter) throw new Error("No WebGPU adapter.");
  const want: GPUFeatureName[] = ["float32-filterable", "texture-compression-bc", "texture-compression-astc", "indirect-first-instance", "timestamp-query"];
  const requiredFeatures = want.filter((f) => adapter.features.has(f));
  const device = await adapter.requestDevice({
    requiredFeatures,
    requiredLimits: {
      maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize,
      maxBufferSize: adapter.limits.maxBufferSize,
      maxTextureDimension2D: Math.min(adapter.limits.maxTextureDimension2D, 16384),
      maxStorageBuffersPerShaderStage: Math.min(adapter.limits.maxStorageBuffersPerShaderStage, 10),
      maxSampledTexturesPerShaderStage: Math.min(adapter.limits.maxSampledTexturesPerShaderStage, 24),
      maxTextureArrayLayers: Math.min(adapter.limits.maxTextureArrayLayers, 2048),
    },
  });
  device.lost.then((info) => showError(`GPU device lost: ${info.message}`));
  device.addEventListener("uncapturederror", (e) => console.error("WebGPU:", (e as GPUUncapturedErrorEvent).error.message));
  const context = canvas.getContext("webgpu") as GPUCanvasContext;
  const canvasFormat = navigator.gpu.getPreferredCanvasFormat();
  context.configure({ device, format: canvasFormat, alphaMode: "opaque", usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC });
  return { device, context, canvasFormat, features: new Set(requiredFeatures) };
}

export function showError(msg: string) {
  const el = document.getElementById("err")!;
  el.style.display = "grid";
  el.textContent = msg;
  console.error(msg);
}

export function buffer(device: GPUDevice, data: ArrayBufferView | ArrayBuffer, usage: GPUBufferUsageFlags, label?: string): GPUBuffer {
  const src = data instanceof ArrayBuffer ? new Uint8Array(data) : new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
  const size = Math.ceil(src.byteLength / 4) * 4;
  const b = device.createBuffer({ size: Math.max(size, 16), usage: usage | GPUBufferUsage.COPY_DST, mappedAtCreation: true, label });
  new Uint8Array(b.getMappedRange()).set(src);
  b.unmap();
  return b;
}

export function mipCount(w: number, h: number) {
  return Math.floor(Math.log2(Math.max(w, h))) + 1;
}

// ---- mipmap generation (render-pass blits, one pipeline per format)
const mipPipelines = new Map<string, GPURenderPipeline>();
let mipSampler: GPUSampler | undefined;
const MIP_WGSL = /* wgsl */ `
struct VO { @builtin(position) pos: vec4f, @location(0) uv: vec2f };
@vertex fn vs(@builtin(vertex_index) i: u32) -> VO {
  let p = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
  var o: VO; o.pos = vec4f(p * 2.0 - 1.0, 0.0, 1.0); o.uv = vec2f(p.x, 1.0 - p.y); return o;
}
@group(0) @binding(0) var src: texture_2d<f32>;
@group(0) @binding(1) var smp: sampler;
@fragment fn fs(i: VO) -> @location(0) vec4f { return textureSampleLevel(src, smp, i.uv, 0.0); }
// Alpha-tested foliage: keep coverage from shrinking with each mip (max of the 4 texels' alpha, softened).
// 0.12, was 0.6 (19.4): plain averaging already keeps a branched spray's cover at the 0.45 cut-off to within 5 %; 0.6 closed the
// gaps between its leaves by a third every two levels, and at 30 m a spray was a solid patch.
@fragment fn fsAlpha(i: VO) -> @location(0) vec4f {
  let c = textureSampleLevel(src, smp, i.uv, 0.0);
  let d = vec2f(textureDimensions(src));
  let a = max(max(textureSampleLevel(src, smp, i.uv + vec2f(0.25, 0.25) / d, 0.0).a, textureSampleLevel(src, smp, i.uv - vec2f(0.25, 0.25) / d, 0.0).a),
              max(textureSampleLevel(src, smp, i.uv + vec2f(0.25, -0.25) / d, 0.0).a, textureSampleLevel(src, smp, i.uv - vec2f(0.25, -0.25) / d, 0.0).a));
  return vec4f(c.rgb, mix(c.a, a, 0.12));
}`;

export function generateMips(device: GPUDevice, tex: GPUTexture, alphaCoverage = false, onlyLayer?: number) {
  const key = tex.format + (alphaCoverage ? ":a" : "");
  let pipe = mipPipelines.get(key);
  if (!pipe) {
    const mod = device.createShaderModule({ code: MIP_WGSL });
    pipe = device.createRenderPipeline({
      layout: "auto",
      vertex: { module: mod, entryPoint: "vs" },
      fragment: { module: mod, entryPoint: alphaCoverage ? "fsAlpha" : "fs", targets: [{ format: tex.format }] },
      primitive: { topology: "triangle-list" },
    });
    mipPipelines.set(key, pipe);
  }
  mipSampler ??= device.createSampler({ minFilter: "linear", magFilter: "linear" });
  const enc = device.createCommandEncoder();
  for (let layer = onlyLayer ?? 0; layer < (onlyLayer != null ? onlyLayer + 1 : tex.depthOrArrayLayers); layer++) {
    for (let m = 1; m < tex.mipLevelCount; m++) {
      const bg = device.createBindGroup({
        layout: pipe.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: tex.createView({ dimension: "2d", baseMipLevel: m - 1, mipLevelCount: 1, baseArrayLayer: layer, arrayLayerCount: 1 }) },
          { binding: 1, resource: mipSampler },
        ],
      });
      const pass = enc.beginRenderPass({
        colorAttachments: [{
          view: tex.createView({ dimension: "2d", baseMipLevel: m, mipLevelCount: 1, baseArrayLayer: layer, arrayLayerCount: 1 }),
          loadOp: "clear", storeOp: "store", clearValue: [0, 0, 0, 0],
        }],
      });
      pass.setPipeline(pipe);
      pass.setBindGroup(0, bg);
      pass.draw(3);
      pass.end();
    }
  }
  device.queue.submit([enc.finish()]);
}

export async function fetchBitmap(url: string): Promise<ImageBitmap> {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${url}: ${r.status}`);
  return createImageBitmap(await r.blob(), { colorSpaceConversion: "none", premultiplyAlpha: "none" });
}

export function textureFromBitmap(device: GPUDevice, bmp: ImageBitmap, opts: { srgb?: boolean; mips?: boolean; alphaCoverage?: boolean; label?: string } = {}): GPUTexture {
  const format: GPUTextureFormat = opts.srgb ? "rgba8unorm-srgb" : "rgba8unorm";
  const mips = opts.mips === false ? 1 : mipCount(bmp.width, bmp.height);
  const tex = device.createTexture({
    size: [bmp.width, bmp.height], format, mipLevelCount: mips, label: opts.label,
    usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT,
  });
  device.queue.copyExternalImageToTexture({ source: bmp }, { texture: tex }, [bmp.width, bmp.height]);
  if (mips > 1) generateMips(device, tex, opts.alphaCoverage);
  return tex;
}

export async function loadTexture(device: GPUDevice, url: string, opts: { srgb?: boolean; mips?: boolean; alphaCoverage?: boolean } = {}) {
  const bmp = await fetchBitmap(url);
  const t = textureFromBitmap(device, bmp, { ...opts, label: url });
  bmp.close();
  return t;
}

export async function fetchArrayBuffer(url: string): Promise<ArrayBuffer> {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${url}: ${r.status}`);
  return r.arrayBuffer();
}

// Shader modules with compile errors reported loudly (WebGPU otherwise only warns in the console).
export function shader(device: GPUDevice, code: string, label: string): GPUShaderModule {
  const mod = device.createShaderModule({ code, label });
  mod.getCompilationInfo().then((info) => {
    const errs = info.messages.filter((m) => m.type === "error");
    if (errs.length) {
      const lines = code.split("\n");
      showError(`${label}:\n` + errs.map((m) => `line ${m.lineNum}: ${m.message}\n  ${lines[m.lineNum - 1] ?? ""}`).join("\n"));
    }
  });
  return mod;
}
