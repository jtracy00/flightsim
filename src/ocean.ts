// Wind waves (WORKPLAN 13.5; shaders/ocean.wgsl): a short-fetch wind sea (JONSWAP shape, k^-4 tail) in three periodic
// patches, animated on the GPU. The world shader's water reads the slope texture; nothing here knows about terrain.
import { buffer, shader } from "./gpu";
import oceanWGSL from "./shaders/ocean.wgsl?raw";
import mipWGSL from "./shaders/ocean_mip.wgsl?raw";

const N = 256, MIPS = 9;
/** patch sizes, m (shaders/world.wgsl SEA_L must match) */
export const SEA_L = [231, 53, 11.3];
/** which wave numbers each patch carries, rad/m: every wave in exactly one patch, at least 6 waves across it */
const CUT = [0, 0.71, 3.3, Infinity];
const PEAK_K = 2 * Math.PI / 11;        // dominant waves of ~11 m: ~6 m/s over a few km of open water
const ALPHA = 0.0125;                   // k^-4 level at that short fetch: mean square slope ~0.03 (Cox and Munk at 6 m/s)
const WIND = [0.80, 0.60];              // blowing toward, unit

function spectrum(): Float32Array<ArrayBuffer> {
  let seed = 12345;
  const rnd = () => { seed = (seed + 0x6d2b79f5) | 0; let t = Math.imul(seed ^ (seed >>> 15), 1 | seed); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
  const gauss = () => Math.sqrt(-2 * Math.log(1 - rnd())) * Math.cos(2 * Math.PI * rnd());
  const out = new Float32Array(3 * N * N * 4);
  for (let c = 0; c < 3; c++) {
    const dk = 2 * Math.PI / SEA_L[c];
    const h = new Float32Array(N * N * 2);
    for (let j = 0; j < N; j++) for (let i = 0; i < N; i++) {
      const a = i < N / 2 ? i : i - N, b = j < N / 2 ? j : j - N;
      if (a === -N / 2 || b === -N / 2) continue;
      const kx = a * dk, ky = b * dk, k = Math.hypot(kx, ky);
      const g0 = gauss(), g1 = gauss();
      if (k < 1e-6 || k < CUT[c] || k >= CUT[c + 1]) continue;
      const s = Math.sqrt(k / PEAK_K) - 1, gam = Math.exp(-s * s / (2 * 0.08 * 0.08));
      const cs = (kx * WIND[0] + ky * WIND[1]) / k;
      // across the wind the short waves spread out until they come from everywhere
      const iso = Math.min(0.75, 0.12 + 0.18 * Math.log(1 + k / PEAK_K));
      const D = (1 - iso) * (cs > 0 ? 2 / Math.PI * cs * cs : 0) + iso / (2 * Math.PI);
      const S = ALPHA / 2 / k ** 4 * Math.exp(-1.25 * (PEAK_K / k) ** 2) * 2.2 ** gam * D;
      const m = Math.sqrt(S * dk * dk / 4);
      h[(j * N + i) * 2] = g0 * m; h[(j * N + i) * 2 + 1] = g1 * m;
    }
    for (let j = 0; j < N; j++) for (let i = 0; i < N; i++) {
      const o = (c * N * N + j * N + i) * 4, p = (j * N + i) * 2, q = (((N - j) % N) * N + ((N - i) % N)) * 2;
      out[o] = h[p]; out[o + 1] = h[p + 1]; out[o + 2] = h[q]; out[o + 3] = -h[q + 1];
    }
  }
  return out;
}

export class Ocean {
  readonly tex: GPUTexture;
  private u: GPUBuffer;
  private rows: GPUComputePipeline;
  private cols: GPUComputePipeline;
  private mip: GPUComputePipeline;
  private rowG: GPUBindGroup;
  private colG: GPUBindGroup;
  private mipG: GPUBindGroup[] = [];
  private last = NaN;

  constructor(private d: GPUDevice) {
    this.tex = d.createTexture({ size: [N, N, 3], format: "rgba16float", mipLevelCount: MIPS, usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING, label: "sea slopes" });
    const h0 = buffer(d, spectrum(), GPUBufferUsage.STORAGE, "sea spectrum");
    const D = d.createBuffer({ size: 3 * N * N * 8, usage: GPUBufferUsage.STORAGE, label: "sea fft" });
    this.u = d.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    const mod = shader(d, oceanWGSL, "ocean.wgsl");
    this.rows = d.createComputePipeline({ layout: "auto", label: "sea rows", compute: { module: mod, entryPoint: "rows" } });
    this.cols = d.createComputePipeline({ layout: "auto", label: "sea cols", compute: { module: mod, entryPoint: "cols" } });
    this.mip = d.createComputePipeline({ layout: "auto", label: "sea mips", compute: { module: shader(d, mipWGSL, "ocean_mip.wgsl"), entryPoint: "main" } });
    this.rowG = d.createBindGroup({ layout: this.rows.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: h0 } }, { binding: 1, resource: { buffer: D } }, { binding: 2, resource: { buffer: this.u } }] });
    const view = (m: number) => this.tex.createView({ dimension: "2d-array", baseMipLevel: m, mipLevelCount: 1 });
    this.colG = d.createBindGroup({ layout: this.cols.getBindGroupLayout(0), entries: [{ binding: 1, resource: { buffer: D } }, { binding: 3, resource: view(0) }] });
    for (let m = 1; m < MIPS; m++) this.mipG.push(d.createBindGroup({ layout: this.mip.getBindGroupLayout(0), entries: [{ binding: 0, resource: view(m - 1) }, { binding: 1, resource: view(m) }] }));
  }

  /** The sea at time t (s), once per frame. */
  update(enc: GPUCommandEncoder, t: number) {
    if (t === this.last) return;
    this.last = t;
    this.d.queue.writeBuffer(this.u, 0, new Float32Array([t, ...SEA_L]));
    const p = enc.beginComputePass({ label: "sea" });
    p.setPipeline(this.rows); p.setBindGroup(0, this.rowG); p.dispatchWorkgroups(N, 3);
    p.setPipeline(this.cols); p.setBindGroup(0, this.colG); p.dispatchWorkgroups(N, 3);
    p.setPipeline(this.mip);
    for (let m = 1; m < MIPS; m++) { p.setBindGroup(0, this.mipG[m - 1]); const n = Math.ceil((N >> m) / 8); p.dispatchWorkgroups(n, n); }
    p.end();
  }
}
