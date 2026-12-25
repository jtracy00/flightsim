// Streamed world terrain over the offline tile pyramid written by tools/webtiles.py (no network at runtime:
// tiles are local files). CDLOD node selection each frame; every node draws from the finest *resident* height and
// colour tiles that cover it and requests the ones it would like, so the world is always drawable (from the
// pinned root levels) and sharpens as tiles arrive. Pages live in two texture arrays with LRU eviction.
import { Files, type HeightTile, type Piece } from "./pack.ts";
import { loadManifest, regionBase, type RegionManifest } from "./region";
import { buffer, generateMips, shader } from "./gpu";
import { DEPTH_FORMAT, HDR_FORMAT, MSAA, SCENE_PRELUDE } from "./frame";
import { bc7, type BC7 } from "./bc7";
import { boxVisible, frustumPlanes } from "./terrain";
import type { FrameContext } from "./renderer";
import worldWGSL from "./shaders/world.wgsl?raw";
import slopeWGSL from "./shaders/slope.wgsl?raw";
import maskUpWGSL from "./shaders/mask_up.wgsl?raw";
import { Ocean } from "./ocean";
import { GroundLines } from "./lines";

/** The region manifest (src/region.ts) is the world's metadata: grid, layers with tile indexes, sources. */
export type WorldMeta = RegionManifest;
/** A runway from regions/<slug>/airfield.json (tools/airfields.py, FAA NASR). */
export interface RunwayEnd { id: string; displaced_m: number; marking: string; elev_m: number }
export interface Runway { airport: string; id: string; surface: string; width_m: number; length_m: number; a: [number, number]; b: [number, number]; end_a: RunwayEnd; end_b: RunwayEnd }
type Index = { height: Record<string, Record<string, [number, number]>>; colour: Record<string, Record<string, number>>; mask?: Record<string, Record<string, number>> };

const GRID = 32;              // quads per patch side (32 with LMAX 14: same vertices on screen as 64 with 13, but each
                              // patch binds imagery of its own level one level finer: texels ~1.5 px, WORKPLAN 3.1)
const LMAX = 14;              // finest node level (40 m patches, 1.25 m vertices)
const HD = 3;                 // a level-L patch's vertex spacing is height level L - HD's (GRID 32 = 2^5, 256 = 2^8)
const CMAX = 13;              // finest colour level (0.3125 m)
const MAX_INST = 6000;
const INST_FLOATS = 24;
const FADE_S = 0.6;
const FADE_C = 1.2;           // a photo tile that arrives while its patch is on screen blends in over this long
const RING_LEAD_S = 1.6;      // tiles are fetched this far ahead of being needed, all round the camera
const RING_MARGIN = 1.12;
const UPLOADS = 2, UPLOADS_LATE = 4;   // tile uploads a frame (~2 ms of GPU each): arrivals spread out instead of hitching; more while the view waits
/** Interior vertex steps a patch may be drawn with (its edges always keep every vertex, so neighbours still meet),
 *  and the height error allowed, in pixels at the patch's nearest point. Flat ground at full density was 0.5 M
 *  triangles of 1-3 px, and the GPU shades every 2x2 quad each one touches: ~10 ms a frame (WORKPLAN 12.2). */
const STEPS = [1, 2, 4, 8, 16];
const NSHADE_MIPS = 4;
const H_LAYERS = 320;
const C_LAYERS_DEFAULT = 1280;        // colour + material pages, 0.18 MB each as BC7 with mips: 1280 = ~230 MB. The view takes 300-550; the
                                      // rest holds what lies around and ahead, so nothing sharpens on screen (World.ring)
/** ?cpages=N: another colour cache size. Past the cache the detail distance shrinks to what fits (World.fitCache). */
const C_LAYERS = Math.min(2048, Math.max(256, Number(new URLSearchParams((globalThis as { location?: Location }).location?.search ?? "").get("cpages")) || C_LAYERS_DEFAULT));
const HN = 259, CN = 258;
const C_MIPS = 7;               // the shader reads level 6 at the most
const PN = 260;                 // colour / material page side as stored: CN padded to whole 4 x 4 compression blocks
const RING_PRIO = 5e7;
const PIN_LEVELS = 2;         // levels 0..2 are loaded up front and never evicted
const EARTH_R = 6371000;
const MAX_INFLIGHT = 96, MAX_UNITS = 8;      // tiles, and the packed images they are decoded from

/** A 258 px tile into the 260 px page: the last column and row repeat. */
// a tile (258 px) onto its page; half: from a 516 px piece of the level below, averaged as the bake does (in stored
// sRGB, ~ square root of linear); inv: packed colour stores 1 - water
const PAD_WGSL = `@group(0) @binding(0) var t: texture_2d<f32>;
@group(0) @binding(1) var<uniform> u: vec4u;
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f { return vec4f(vec2f(f32((i << 1u) & 2u), f32(i & 2u)) * 2.0 - 1.0, 0.0, 1.0); }
@fragment fn fs(@builtin(position) p: vec4f) -> @location(0) vec4f {
  let q = min(vec2i(p.xy), vec2i(257));
  var c: vec4f;
  if (u.x == 1u) {
    let s = sqrt(textureLoad(t, q * 2, 0)) + sqrt(textureLoad(t, q * 2 + vec2i(1, 0), 0)) + sqrt(textureLoad(t, q * 2 + vec2i(0, 1), 0)) + sqrt(textureLoad(t, q * 2 + vec2i(1, 1), 0));
    let m = textureLoad(t, q * 2, 0) + textureLoad(t, q * 2 + vec2i(1, 0), 0) + textureLoad(t, q * 2 + vec2i(0, 1), 0) + textureLoad(t, q * 2 + vec2i(1, 1), 0);
    c = select(vec4f(s.rgb * s.rgb / 16.0, m.a * 0.25), m * 0.25, u.z == 1u);
  } else { c = textureLoad(t, q, 0); }
  if (u.y == 1u) { c.a = 1.0 - c.a; }
  return c;
}`;

interface Page { layer: number; used: number; pinned: boolean; heights?: Uint16Array; born?: number; mask?: boolean;
  /** height pages: error (m) of drawing each 32-cell block with only every 2nd, 4th, 8th, 16th sample (blockErrors) */
  err?: Float32Array }

class PageCache {
  pages = new Map<string, Page>();
  pending = new Set<string>();
  free: number[];
  constructor(n: number) { this.free = Array.from({ length: n }, (_, i) => n - 1 - i); }
  alloc(frame: number): number | undefined {
    if (this.free.length) return this.free.pop();
    let victim: string | undefined, oldest = Infinity;
    for (const [k, p] of this.pages) if (!p.pinned && p.used < frame - 1 && p.used < oldest) { oldest = p.used; victim = k; }
    if (!victim) return undefined;
    const l = this.pages.get(victim)!.layer;
    this.pages.delete(victim);
    return l;
  }
  /** pages a new tile could go into now: free, or not used by the last frame */
  room(frame: number) {
    let n = this.free.length;
    for (const p of this.pages.values()) if (!p.pinned && p.used < frame - 1) n++;
    return n - this.pending.size;
  }
}

interface RingTile { kind: "h" | "c"; k: string; u: string; pr: number }
interface Tile3 { L: number; i: number; j: number; k: string }
const key = (L: number, i: number, j: number) => `${L}/${i}_${j}`;

/** The sun the region's imagery was most likely flown under (as tools/shots.py photo_sun: the middle flight date at
 *  11:00 local solar time; NAIP flies around midday), world frame, w = 1; w = 0 when the manifest lists no dates. */
export function captureSun(meta: WorldMeta): [number, number, number, number] {
  const dates = (meta.sources ?? []).flatMap((s) => s.flown ?? []).sort();
  if (!dates.length || !meta.lonlat) return [0, 0, 1, 0];
  const d = dates[Math.floor(dates.length / 2)];
  const t = Date.UTC(+d.slice(0, 4), +d.slice(4, 6) - 1, +d.slice(6, 8));
  const day = Math.round((t - Date.UTC(+d.slice(0, 4), 0, 1)) / 864e5) + 1;
  const lat = (meta.lonlat[1] * Math.PI) / 180;
  const dec = ((-23.44 * Math.PI) / 180) * Math.cos(((2 * Math.PI) / 365) * (day + 10));
  const ha = ((15 * (11 - 12)) * Math.PI) / 180;
  const el = Math.asin(Math.sin(lat) * Math.sin(dec) + Math.cos(lat) * Math.cos(dec) * Math.cos(ha));
  const az = Math.atan2(-Math.sin(ha) * Math.cos(dec), Math.cos(lat) * Math.sin(dec) - Math.sin(lat) * Math.cos(dec) * Math.cos(ha));
  return [Math.sin(az) * Math.cos(el), Math.cos(az) * Math.cos(el), Math.sin(el), 1];
}

/** Per 32 x 32-cell block of a height page (8 x 8 blocks, row 0 north): the largest height error (m) when only every
 *  2nd / 4th / 8th / 16th sample is kept. Four floats a block. */
function blockErrors(h: Uint16Array, scale: number): Float32Array {
  const out = new Float32Array(8 * 8 * 4);
  for (let br = 0; br < 8; br++) for (let bc = 0; bc < 8; bc++) {
    const r0 = 1 + br * 32, c0 = 1 + bc * 32;
    for (let q = 1; q <= 4; q++) {
      const st = 1 << q;
      let m = 0;
      for (let r = 0; r < 32; r += st) for (let c = 0; c < 32; c += st) {
        const o = (r0 + r) * HN + c0 + c;
        const nw = h[o], ne = h[o + st], sw = h[o + st * HN], se = h[o + st * HN + st];
        for (let y = 0; y <= st; y++) {
          const fy = y / st;
          for (let x = 0; x <= st; x++) {
            const fx = x / st;
            // the two triangles of the coarse quad (gridMesh splits it from the south-west to the north-east)
            const z = fx + fy >= 1 ? se + (sw - se) * (1 - fx) + (ne - se) * (1 - fy) : nw + (ne - nw) * fx + (sw - nw) * fy;
            const e = Math.abs(h[o + y * HN + x] - z);
            if (e > m) m = e;
          }
        }
      }
      out[(br * 8 + bc) * 4 + q - 1] = m * scale;
    }
  }
  return out;
}

export class World {
  meta!: WorldMeta;
  private index!: Index;
  private hTex!: GPUTexture;
  private cTex!: GPUTexture;
  /** ground material weights (asphalt, concrete, grass, forest floor), same layers as the colour pages */
  private mTex!: GPUTexture;
  private bc!: BC7;
  private cIn!: GPUTexture;                     // the decoded tile on its way to a page
  private mIn!: GPUTexture;                     // its mask
  private mUp!: GPUTexture;                     // or the coarse (level 11) mask covering it
  private padU!: GPUBuffer;
  private cStage!: GPUTexture;                  // padded, with mips, ready to compress
  private mStage!: GPUTexture;
  private padC!: (half: boolean, inv: boolean) => void;
  private padM!: (half: boolean, inv: boolean) => void;
  private upPipe!: GPUComputePipeline;
  private upU!: GPUBuffer;
  private upGroup!: GPUBindGroup;
  private h = new PageCache(H_LAYERS);
  private c = new PageCache(C_LAYERS);
  private gate: { cost: number; k: string; go: () => void }[] = [];
  /** wait for a turn to upload: a few tiles a frame */
  private turn(cost: number, k: string) { return new Promise<void>((go) => this.gate.push({ cost, k, go })); }
  private lateNow = false;
  private viewWants = new Set<string>();     // tiles on their way that a drawn patch has asked for
  private openGate() {
    const max = this.lateNow ? UPLOADS_LATE : UPLOADS;
    for (let n = 0; this.gate.length && n < max; ) {
      // what the picture is waiting for goes first
      let at = this.lateNow || this.viewWants.size ? this.gate.findIndex((g) => this.viewWants.has(g.k)) : 0;
      if (at < 0) at = 0;
      const g = this.gate.splice(at, 1)[0]; n += g.cost; g.go();
    }
  }
  private wants = new Map<string, number>();   // "h:L/i_j" -> priority (lower first)
  private inflight = 0;
  private frame = 0;
  pipe!: GPURenderPipeline;
  private farPipe?: GPURenderPipeline;        // without lines and streets; holes and shader experiments use `pipe` alone
  private pipeHoles?: () => GPURenderPipeline;
  variantPipe!: (edit: (src: string) => string) => GPURenderPipeline;
  private shadowPipe!: GPURenderPipeline;
  private group!: GPUBindGroup;
  private instBuf!: GPUBuffer;
  /** full patches (GRID) and quarter patches (GRID / 2); one index range per interior step */
  private meshes!: { vb: GPUBuffer; ib: GPUBuffer; ranges: { first: number; n: number }[] }[];
  private batches: { mesh: number; step: number; first: number; n: number; far: boolean }[] = [];
  /** slope of the height pages (dz/dx, dz/dy), one layer each, mip-filtered: the fragment shader's normal */
  private nTex!: GPUTexture;
  private nPipe!: GPURenderPipeline;
  private nU!: GPUBuffer;
  private nGroup!: GPUBindGroup;
  /** look-dev: 1 = every patch at full density (A/B against the adaptive interiors) */
  fullDensity = false;
  stepErrPx = 1;
  private nFull = 0;
  private nQuad = 0;
  private ranges: number[] = [];
  private params!: GPUBuffer;
  private pvTex!: GPUTexture;
  private wnTex!: GPUTexture;
  /** close-range detail + runways (binding 6) */
  private gParams!: GPUBuffer;
  private gU = new Float32Array(4 * 8 + 4 + 16 * 16 + 20);
  /** WORKPLAN 6.1/6.6: road paint, stall lines and stream ribbons near the camera; water type raster */
  private sea!: Ocean;
  lines!: GroundLines;
  runways: Runway[] = [];
  private nearRunways: Runway[] = [];
  lodDetail = 170;
  /** LOD reach multiplier for a zoomed view (narrower than the 75 deg the ranges were set for): the ranges keep
   *  a texel near one pixel at that field of view, so a 40 deg nadir shot from 1500 m drew the 0.6 m imagery at
   *  1.2 m texels blended with the 2.4 m parent level, and the forest went to 3-4 m mush (6B.0, Boulder) */
  private zoom = 1;
  /** colour pages the drawn patches want at full detail this frame (their own and their parents') */
  private demand = new Set<string>();
  /** detail-distance factor (quarter-octave steps, <= 1) that keeps `demand` inside the colour cache. Without it a view
   *  that wanted more pages than there are fetched the same tiles over and over, and random patches stayed coarse */
  private fit = 1;
  private fitCache() {
    const cap = C_LAYERS - 24;                           // the pinned levels and a little slack for tiles on their way
    if (this.demand.size > cap && this.fit > 0.36) this.fit *= 2 ** -0.25;
    else if (this.fit < 1 && this.demand.size * 1.55 < cap) this.fit = Math.min(1, this.fit * 2 ** 0.25);   // a step back up costs at most x1.41
    this.demand.clear();
  }
  private setZoom(fovY: number, vh: number) {
    // the ranges keep a texel near a pixel at 800 lines; a taller window has smaller pixels
    const z = Math.min(4, Math.max(1, (Math.tan((75 * Math.PI) / 360) / Math.tan(fovY / 2)) * Math.max(1, vh / 800)));
    const zq = 2 ** (Math.round(Math.log2(z) * 4) / 4) * this.fit;   // quarter-octave steps: the morph uniforms rarely change
    if (zq === this.zoom) return;
    this.zoom = zq;
    const m = new Float32Array(16 * 4);
    for (let l = 0; l <= LMAX; l++) {
      const r = this.ranges[l] * zq, prev = l < LMAX ? this.ranges[l + 1] * zq : 0;
      m.set([prev + (r - prev) * 0.62, r * 0.96, 0, 0], l * 4);
    }
    this.device.queue.writeBuffer(this.params, 24 * 4, m);
  }
  /** detail texture strength (0 off, 1 full) and runway paint gain */
  setDetail(k: number, paint = this.gU[34]) { this.gU[33] = k; this.gU[34] = paint; }
  /** 0 shaded, 1 raw colour, 2 water mask */
  setDebug(mode: number) { this.dbg[0] = mode; this.device.queue.writeBuffer(this.params, 16, this.dbg); }
  private dbg = new Float32Array([0, 0, 1, 1]);   // mode, holes, albedo gain, canopy relief strength
  setCanopyRelief(k: number) { this.dbg[3] = k; this.device.queue.writeBuffer(this.params, 16, this.dbg); }
  setAlbedoGain(g: number) { this.dbg[2] = g; this.device.queue.writeBuffer(this.params, 16, this.dbg); }
  /** Rects (world min x, min y, max x, max y) where a detailed AOI draws the ground instead (max 4). */
  setHoles(rects: number[][]) {
    this.dbg[1] = Math.min(4, rects.length);
    this.device.queue.writeBuffer(this.params, 16, this.dbg);
    const h = new Float32Array(16);
    rects.slice(0, 4).forEach((r, i) => h.set(r, i * 4));
    this.device.queue.writeBuffer(this.params, 32, h);
    if (rects.length && this.pipeHoles) { this.pipe = this.pipeHoles(); this.farPipe = undefined; }
  }
  loaded = 0;
  bytes = 0;
  stalls = 0;
  private fallbackC!: { L: number; i: number; j: number; p: Page };      // frames where a node had to use data 2+ levels coarser than wanted

  readonly base: string;
  files!: Files;                                // the region's files, packed or single
  private hWork: Worker[] = [];
  private hWait = new Map<number, (r: { heights: Uint16Array<ArrayBuffer> | null; bytes: number; error?: string }) => void>();
  private hSeq = 0;
  constructor(private device: GPUDevice, readonly slug: string) { this.base = regionBase(slug); }

  async load(frameLayout: GPUBindGroupLayout) {
    const d = this.device;
    // everything comes from the manifest: no extra index files, no probing for tiles that aren't there
    this.meta = await loadManifest(this.slug);
    const L = this.meta.layers;
    this.index = { height: L.height.tiles as Index["height"], colour: L.colour.tiles as Index["colour"], mask: L.mask?.tiles as Index["mask"] };
    const cExt = (L.colour as { ext?: string }).ext ?? ".webp", packed = !!this.meta.pack;
    this.files = await Files.open(this.base, packed, cExt, 20);
    for (let k = 0; k < 2; k++) {
      const w = new Worker(new URL("./height_worker.ts", import.meta.url), { type: "module" });
      w.postMessage({ type: "init", base: this.base, packed, cExt });
      w.onmessage = (e) => { this.hWait.get(e.data.id)?.(e.data); this.hWait.delete(e.data.id); };
      this.hWork.push(w);
    }
    this.hTex = d.createTexture({ size: [HN, HN, H_LAYERS], format: "r16uint", usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST, label: "height pages" });
    this.nTex = d.createTexture({ size: [HN, HN, H_LAYERS], format: "rg16float", mipLevelCount: NSHADE_MIPS, label: "slope pages",
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.RENDER_ATTACHMENT });
    {
      const m = shader(d, slopeWGSL, "slope pages");
      this.nPipe = d.createRenderPipeline({ layout: "auto", vertex: { module: m, entryPoint: "vs" }, fragment: { module: m, entryPoint: "fs", targets: [{ format: "rg16float" }] } });
      this.nU = d.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
      this.nGroup = d.createBindGroup({ layout: this.nPipe.getBindGroupLayout(0), entries: [
        { binding: 0, resource: { buffer: this.nU } }, { binding: 1, resource: this.hTex.createView({ dimension: "2d-array" }) }] });
    }
    // colour and material pages are compressed on the GPU as they arrive (bc7.ts): 360 -> 90 MB for 512 pages
    this.bc = bc7(d);
    this.cTex = this.bc.array(PN, PN, C_LAYERS, C_MIPS, true, "colour pages");
    this.mTex = this.bc.array(PN, PN, C_LAYERS, C_MIPS, false, "material pages");
    const inTex = (format: GPUTextureFormat, label: string, n = 2 * CN) => d.createTexture({ size: [n, n], format, label,
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT });
    this.cIn = inTex("rgba8unorm-srgb", "colour tile in");
    // format v2 stores material weights at 1.25 m only: finer pages get them upsampled on the GPU (mask_up.wgsl)
    this.mIn = inTex("rgba8unorm", "mask tile in");
    this.mUp = inTex("rgba8unorm", "coarse mask in", CN);
    this.padU = d.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.cStage = this.bc.stage(PN, PN, C_MIPS, true);
    this.mStage = this.bc.stage(PN, PN, C_MIPS, false, GPUTextureUsage.STORAGE_BINDING);
    const pm = shader(d, PAD_WGSL, "page pad");
    const padder = (format: GPUTextureFormat, src: GPUTexture, dst: GPUTexture) => {
      const pipe = d.createRenderPipeline({ layout: "auto", vertex: { module: pm, entryPoint: "vs" }, fragment: { module: pm, entryPoint: "fs", targets: [{ format }] } });
      const group = d.createBindGroup({ layout: pipe.getBindGroupLayout(0), entries: [{ binding: 0, resource: src.createView() }, { binding: 1, resource: { buffer: this.padU } }] });
      const view = dst.createView({ baseMipLevel: 0, mipLevelCount: 1 });
      return (half: boolean, inv: boolean) => {
        d.queue.writeBuffer(this.padU, 0, new Uint32Array([half ? 1 : 0, inv ? 1 : 0, format === "rgba8unorm" ? 1 : 0, 0]));
        const enc = d.createCommandEncoder();
        const pass = enc.beginRenderPass({ colorAttachments: [{ view, loadOp: "clear", storeOp: "store" }] });
        pass.setPipeline(pipe); pass.setBindGroup(0, group); pass.draw(3); pass.end();
        d.queue.submit([enc.finish()]);
        generateMips(d, dst);
      };
    };
    this.padC = padder("rgba8unorm-srgb", this.cIn, this.cStage);
    this.padM = padder("rgba8unorm", this.mIn, this.mStage);
    this.upPipe = d.createComputePipeline({ layout: "auto", compute: { module: shader(d, maskUpWGSL, "mask_up"), entryPoint: "main" } });
    this.upU = d.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.upGroup = d.createBindGroup({ layout: this.upPipe.getBindGroupLayout(0), entries: [
      { binding: 0, resource: { buffer: this.upU } },
      { binding: 1, resource: this.mUp.createView() },
      { binding: 2, resource: this.cStage.createView() },
      { binding: 3, resource: d.createSampler({ minFilter: "linear", magFilter: "linear", mipmapFilter: "linear" }) },
      { binding: 4, resource: this.mStage.createView({ baseMipLevel: 0, mipLevelCount: 1 }) },
    ] });
    for (let l = 0; l <= LMAX; l++) this.ranges.push(this.lodDetail * 2 ** (LMAX - l));
    const u = new Float32Array(8 + 16 + 16 * 4 + 4);
    u.set([this.meta.height_scale, this.meta.height_offset, EARTH_R, GRID], 0);
    u.set(captureSun(this.meta), 88);
    u.set(this.dbg, 4);
    for (let l = 0; l <= LMAX; l++) {
      const r = this.ranges[l], prev = l < LMAX ? this.ranges[l + 1] : 0;
      u.set([prev + (r - prev) * 0.62, r * 0.96, 0, 0], 24 + l * 4);
    }
    this.params = buffer(d, u, GPUBufferUsage.UNIFORM, "world params");
    this.instBuf = d.createBuffer({ size: MAX_INST * INST_FLOATS * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });

    // close-range ground detail: CC0 photo scans flattened to detail ratios (tools/ground_textures.py)
    const gj = await fetch("/assets/ground/ground.json").then((r) => r.json());
    const NL = gj.layers.length, GN = 1024, GM = 11;
    const gCol = d.createTexture({ size: [GN, GN, NL], format: "rgba8unorm-srgb", mipLevelCount: GM, label: "ground detail colour",
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT });
    const gNrm = d.createTexture({ size: [GN, GN, NL], format: "rgba8unorm", mipLevelCount: GM, label: "ground detail normal",
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT });
    await Promise.all(gj.layers.map(async (L: { tile_m: number; mean_lin: number[] }, k: number) => {
      this.gU.set([L.tile_m, ...L.mean_lin], k * 4);
      for (const [tex, suf] of [[gCol, "c.jpg"], [gNrm, "n.png"]] as const) {
        const bmp = await createImageBitmap(await (await fetch(`/assets/ground/${k}_${suf}`)).blob(), { colorSpaceConversion: "none", premultiplyAlpha: "none" });
        d.queue.copyExternalImageToTexture({ source: bmp }, { texture: tex, origin: [0, 0, k] }, [GN, GN]);
      }
      generateMips(d, gCol, false, k);
      generateMips(d, gNrm, false, k);
    }));
    this.gU[33] = 1; this.gU[34] = 1;
    // relief between the scans and the photo: grass tussocks, clods, stones (heights, slopes)
    const gRel = d.createTexture({ size: [GN, GN, 2], format: "rgba8unorm", mipLevelCount: GM, label: "ground relief",
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT });
    await Promise.all([0, 1].map(async (k) => {
      const bmp = await createImageBitmap(await (await fetch(`/assets/ground/relief_${k}.png`)).blob(), { colorSpaceConversion: "none", premultiplyAlpha: "none" });
      d.queue.copyExternalImageToTexture({ source: bmp }, { texture: gRel, origin: [0, 0, k] }, [GN, GN]);
      generateMips(d, gRel, false, k);
    }));
    this.gParams = d.createBuffer({ size: this.gU.byteLength, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, label: "ground params" });
    // water type, flow and shore distance (tools/rb/water.py): one RGBA8 raster over the region square
    const wi = (this.meta as unknown as { water_info?: { file: string; half_m: number; px_m: number } }).water_info;
    let wiTex: GPUTexture, wnTex: GPUTexture;
    if (wi && this.meta.files_extra?.includes(wi.file)) {
      const bmp = await createImageBitmap(await (await fetch(`${this.base}/${wi.file}`)).blob(), { colorSpaceConversion: "none", premultiplyAlpha: "none" });
      wiTex = d.createTexture({ size: [bmp.width, bmp.height], format: "rgba8unorm", usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT, label: "water info" });
      d.queue.copyExternalImageToTexture({ source: bmp }, { texture: wiTex }, [bmp.width, bmp.height]);
      this.gU.set([wi.half_m, wi.px_m, bmp.width, 1], 292);      // (GroundP.wi in world.wgsl)
      bmp.close();
      const nf = (wi as { nhd_file?: string }).nhd_file;
      if (nf && this.meta.files_extra?.includes(nf)) {
        const b2 = await createImageBitmap(await (await fetch(`${this.base}/${nf}`)).blob(), { colorSpaceConversion: "none", premultiplyAlpha: "none" });
        wnTex = d.createTexture({ size: [b2.width, b2.height], format: "r8unorm", usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT, label: "water nhd" });
        d.queue.copyExternalImageToTexture({ source: b2 }, { texture: wnTex }, [b2.width, b2.height]);
        b2.close();
        if ((wi as { nhd_coding?: string }).nhd_coding === "distance") this.gU[295] = 2;      // metres to the water's edge, not coverage
      } else wnTex = d.createTexture({ size: [1, 1], format: "r8unorm", usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST, label: "water nhd (none)" });
    } else {
      wnTex = d.createTexture({ size: [1, 1], format: "r8unorm", usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST, label: "water nhd (none)" });
      wiTex = d.createTexture({ size: [1, 1], format: "rgba8unorm", usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST, label: "water info (none)" });
    }
    // crop row direction per 10 m block (tools/rb/fields.py, WORKPLAN 6.3)
    const fi = (this.meta as unknown as { fields?: { file: string; half_m: number; px_m: number } }).fields;
    let fiTex: GPUTexture;
    if (fi && this.meta.files_extra?.includes(fi.file)) {
      const bmp = await createImageBitmap(await (await fetch(`${this.base}/${fi.file}`)).blob(), { colorSpaceConversion: "none", premultiplyAlpha: "none" });
      fiTex = d.createTexture({ size: [bmp.width, bmp.height], format: "rgba8unorm", usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT, label: "fields" });
      d.queue.copyExternalImageToTexture({ source: bmp }, { texture: fiTex }, [bmp.width, bmp.height]);
      this.gU.set([fi.half_m, fi.px_m, bmp.width, 1], 300);
      bmp.close();
    } else fiTex = d.createTexture({ size: [1, 1], format: "rgba8unorm", usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST, label: "fields (none)" });
    // forest floor colour per 10 m (tools/rb/floor.py, WORKPLAN 6B.0)
    const flr = (this.meta as unknown as { floor?: { file: string; half_m: number; px_m: number } }).floor;
    let flTex: GPUTexture;
    if (flr && this.meta.files_extra?.includes(flr.file)) {
      const bmp = await createImageBitmap(await (await fetch(`${this.base}/${flr.file}`)).blob(), { colorSpaceConversion: "none", premultiplyAlpha: "none" });
      flTex = d.createTexture({ size: [bmp.width, bmp.height], format: "rgba8unorm-srgb", usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT, label: "floor" });
      d.queue.copyExternalImageToTexture({ source: bmp }, { texture: flTex }, [bmp.width, bmp.height]);
      this.gU.set([flr.half_m, flr.px_m, bmp.width, 1], 304);      // (GroundP.fl)
      bmp.close();
    } else flTex = d.createTexture({ size: [1, 1], format: "rgba8unorm-srgb", usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST, label: "floor (none)" });
    // where pavement is plausible (tools/rb/paved.py, WORKPLAN 14.3)
    const pvd = (this.meta as unknown as { paved?: { file: string; half_m: number; px_m: number } }).paved;
    let pvTex: GPUTexture;
    if (pvd && this.meta.files_extra?.includes(pvd.file)) {
      const bmp = await createImageBitmap(await (await fetch(`${this.base}/${pvd.file}`)).blob(), { colorSpaceConversion: "none", premultiplyAlpha: "none" });
      pvTex = d.createTexture({ size: [bmp.width, bmp.height], format: "r8unorm", usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT, label: "paved" });
      d.queue.copyExternalImageToTexture({ source: bmp }, { texture: pvTex }, [bmp.width, bmp.height]);
      this.gU.set([pvd.half_m, pvd.px_m, bmp.width, 1], 308);
      bmp.close();
    } else pvTex = d.createTexture({ size: [1, 1], format: "r8unorm", usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST, label: "paved (none)" });
    this.pvTex = pvTex; this.wnTex = wnTex;
    this.lines = new GroundLines(d, this.files, this.meta);
    this.runways = this.meta.files_extra?.includes("airfield.json")
      ? await fetch(`${this.base}/airfield.json`).then((r) => r.json()).then((j) => j.runways)
      : [];

    this.sea = new Ocean(d);
    const layout1 = d.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: "uniform" } },
        { binding: 1, visibility: GPUShaderStage.VERTEX, buffer: { type: "read-only-storage" } },
        { binding: 2, visibility: GPUShaderStage.VERTEX, texture: { sampleType: "uint", viewDimension: "2d-array" } },
        { binding: 3, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: "float", viewDimension: "2d-array" } },
        { binding: 4, visibility: GPUShaderStage.FRAGMENT, sampler: { type: "filtering" } },
        { binding: 5, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: "float", viewDimension: "2d-array" } },
        { binding: 6, visibility: GPUShaderStage.FRAGMENT, buffer: { type: "uniform" } },
        { binding: 7, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: "float", viewDimension: "2d-array" } },
        { binding: 8, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: "float", viewDimension: "2d-array" } },
        { binding: 9, visibility: GPUShaderStage.FRAGMENT, sampler: { type: "filtering" } },
        { binding: 10, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: "float" } },
        { binding: 11, visibility: GPUShaderStage.FRAGMENT, buffer: { type: "read-only-storage" } },
        { binding: 12, visibility: GPUShaderStage.FRAGMENT, buffer: { type: "read-only-storage" } },
        { binding: 13, visibility: GPUShaderStage.FRAGMENT, buffer: { type: "read-only-storage" } },
        { binding: 14, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: "float" } },
        { binding: 15, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: "float" } },
        { binding: 16, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: "float" } },
        { binding: 17, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: "float", viewDimension: "2d-array" } },
        { binding: 18, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: "float", viewDimension: "2d-array" } },
        { binding: 19, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: "float", viewDimension: "2d-array" } },
        { binding: 20, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: "float" } },
      ],
    });
    const wrap = d.createSampler({ minFilter: "linear", magFilter: "linear", mipmapFilter: "linear", maxAnisotropy: 8, addressModeU: "repeat", addressModeV: "repeat" });
    const smp = d.createSampler({ minFilter: "linear", magFilter: "linear", mipmapFilter: "linear", maxAnisotropy: 8, addressModeU: "clamp-to-edge", addressModeV: "clamp-to-edge" });
    this.group = d.createBindGroup({
      layout: layout1,
      entries: [
        { binding: 0, resource: { buffer: this.params } }, { binding: 1, resource: { buffer: this.instBuf } },
        { binding: 2, resource: this.hTex.createView({ dimension: "2d-array" }) },
        { binding: 3, resource: this.cTex.createView({ dimension: "2d-array" }) }, { binding: 4, resource: smp },
        { binding: 5, resource: this.mTex.createView({ dimension: "2d-array" }) },
        { binding: 6, resource: { buffer: this.gParams } },
        { binding: 7, resource: gCol.createView({ dimension: "2d-array" }) },
        { binding: 8, resource: gNrm.createView({ dimension: "2d-array" }) },
        { binding: 9, resource: wrap },
        { binding: 10, resource: wiTex.createView() },
        { binding: 11, resource: { buffer: this.lines.segBuf } },
        { binding: 12, resource: { buffer: this.lines.cellBuf } },
        { binding: 13, resource: { buffer: this.lines.idxBuf } },
        { binding: 14, resource: wnTex.createView() },
        { binding: 15, resource: fiTex.createView() },
        { binding: 16, resource: flTex.createView() },
        { binding: 17, resource: this.nTex.createView({ dimension: "2d-array" }) },
        { binding: 18, resource: this.sea.tex.createView({ dimension: "2d-array" }) },
        { binding: 19, resource: gRel.createView({ dimension: "2d-array" }) },
        { binding: 20, resource: pvTex.createView() },
      ],
    });
    const layout = d.createPipelineLayout({ bindGroupLayouts: [frameLayout, layout1] });
    const vbufs: GPUVertexBufferLayout[] = [{ arrayStride: 8, attributes: [{ shaderLocation: 0, offset: 0, format: "float32x2" }] }];
    // a pipeline from an edited copy of the shader: what one term costs (sim.ablate; WORKPLAN 12.2)
    this.variantPipe = (edit) => {
      const src = SCENE_PRELUDE + (this.lines.streets ? worldWGSL : worldWGSL.replace("const STREETS = true;", "const STREETS = false;"));
      const m = shader(d, edit(src), "world.wgsl");
      return d.createRenderPipeline({
        layout, label: "world",
        vertex: { module: m, entryPoint: "vs", buffers: vbufs },
        fragment: { module: m, entryPoint: "fs", targets: [{ format: HDR_FORMAT }] },
        primitive: { topology: "triangle-list", cullMode: "back", frontFace: "ccw" },
        depthStencil: { format: DEPTH_FORMAT, depthWriteEnabled: true, depthCompare: "greater" },
        multisample: { count: MSAA },
      });
    };
    const plain = (s: string) => s.replace("const LINES = true;", "const LINES = false;");
    this.pipe = this.variantPipe((s) => s);
    this.farPipe = this.variantPipe(plain);
    // the pipeline with holes for detailed AOIs is separate: a shader that can discard keeps the GPU from dropping hidden
    // fragments before shading them
    this.pipeHoles = () => this.variantPipe((s) => s.replace("//HOLES", `for (var h = 0u; h < u32(P.dbg.y); h++) {
      let r = P.holes[h];
      if (all(i.world.xy > r.xy) && all(i.world.xy < r.zw)) { discard; }
    }`));
    if (this.dbg[1]) { this.pipe = this.pipeHoles(); this.farPipe = undefined; }
    const mod = shader(d, SCENE_PRELUDE + worldWGSL, "world.wgsl");
    this.shadowPipe = d.createRenderPipeline({
      layout, label: "world shadow",
      vertex: { module: mod, entryPoint: "vs", buffers: vbufs },
      primitive: { topology: "triangle-list", cullMode: "none" },
      depthStencil: { format: DEPTH_FORMAT, depthWriteEnabled: true, depthCompare: "less", depthBias: 2, depthBiasSlopeScale: 2 },
    });
    this.meshes = [this.gridMesh(GRID), this.gridMesh(GRID / 2)];

    // fallback colour page (no imagery yet or none exists): neutral land
    const fl = this.c.free.pop()!;
    const px = new Uint8Array(CN * CN * 4);
    for (let k = 0; k < CN * CN; k++) px.set([88, 96, 78, 0], k * 4);
    d.queue.writeTexture({ texture: this.cIn }, px, { bytesPerRow: CN * 4, rowsPerImage: CN }, [CN, CN, 1]);
    this.padC(false, false);
    this.bc.encode(this.cStage, this.cTex, fl);
    this.fallbackC = { L: 0, i: 0, j: 0, p: { layer: fl, used: 0, pinned: true } };

    // pinned coarse levels: the whole world is drawable before anything else arrives
    const jobs: Promise<void>[] = [];
    for (let L = 0; L <= PIN_LEVELS; L++) {
      for (const k of Object.keys(this.index.height[L] ?? {})) jobs.push(this.fetchTile("h", `${L}/${k}`, true));
      for (const k of Object.keys(this.index.colour[L] ?? {})) jobs.push(this.fetchTile("c", `${L}/${k}`, true));
    }
    await Promise.all(jobs);
  }

  /** An n x n patch, indexed once per interior step: the interior keeps every step-th vertex, the four sides keep
   *  all of them, and a ring one step wide joins the two. */
  private gridMesh(n: number) {
    const v = new Float32Array((n + 1) * (n + 1) * 2);
    for (let y = 0; y <= n; y++) for (let x = 0; x <= n; x++) v.set([x, y], (y * (n + 1) + x) * 2);
    const at = (x: number, y: number) => y * (n + 1) + x;
    const idx: number[] = [], ranges: { first: number; n: number }[] = [];
    const quads = (lo: number, hi: number, st: number) => {
      for (let y = lo; y < hi; y += st) for (let x = lo; x < hi; x += st) {
        const a = at(x, y), b = at(x + st, y), c = at(x, y + st), e = at(x + st, y + st);
        idx.push(a, b, e, a, e, c);
      }
    };
    for (const st of STEPS) {
      const first = idx.length;
      if (st === 1) quads(0, n, 1);
      else if (st <= n / 2) {
        quads(st, n - st, st);
        // each side as seen from inside: along(t) runs counter-clockwise, `o` in on the edge, `i` on the inner square
        const rot = [(x: number, y: number) => [x, y], (x: number, y: number) => [n - y, x], (x: number, y: number) => [n - x, n - y], (x: number, y: number) => [y, n - x]];
        for (const r of rot) {
          const o = (t: number) => { const [x, y] = r(t, 0); return at(x, y); };
          const i = (t: number) => { const [x, y] = r(t, st); return at(x, y); };
          let to = 0, ti = st;
          while (to < n || ti < n - st) {
            // advance whichever side lags (measured from the middle, so the corners get their own fans)
            if (to < n && (ti >= n - st || to + 1 <= ti + st / 2)) { idx.push(o(to), o(to + 1), i(ti)); to++; }
            else { idx.push(o(to), i(ti + st), i(ti)); ti += st; }
          }
        }
      }
      ranges.push({ first, n: idx.length - first });
    }
    return { vb: buffer(this.device, v, GPUBufferUsage.VERTEX), ib: buffer(this.device, new Uint32Array(idx), GPUBufferUsage.INDEX), ranges };
  }

  // ---------------------------------------------------------------- tile I/O (local files only)
  private async fetchTile(kind: "h" | "c", k: string, pinned = false) {
    const cache = kind === "h" ? this.h : this.c;
    if (cache.pages.has(k) || cache.pending.has(k)) return;
    cache.pending.add(k);
    this.inflight++;
    try {
      if (kind === "h") {
        const [L, ij] = k.split("/"), [i, j] = ij.split("_").map(Number);
        const t = await this.heightTile(+L, i, j);
        this.bytes += t.bytes;
        const heights = t.heights;
        if (!pinned) await this.turn(2, `h:${k}`);
        const layer = cache.alloc(this.frame);
        if (layer == null) return;
        this.device.queue.writeTexture({ texture: this.hTex, origin: [0, 0, layer] }, heights, { bytesPerRow: HN * 2, rowsPerImage: HN }, [HN, HN, 1]);
        this.slopePage(layer, this.tileSize(+k.split("/")[0]) / this.meta.cells);
        cache.pages.set(k, { layer, used: this.frame, pinned, heights, born: performance.now(), err: blockErrors(heights, this.meta.height_scale) });
      } else {
        // material weights for the same tile, where the bake classified it: its own mask, or the level-11 one over it.
        // Everything is read and decoded first: the GPU steps below share one set of stage textures, so they must be
        // queued without a wait between them
        const [L, ij] = k.split("/");
        const lv = +L, [ti, tj] = ij.split("_").map(Number);
        const own = !!this.index.mask?.[L]?.[ij];
        const up = !own && lv > 11 && lv <= 13 && !!this.index.mask?.["11"]?.[`${ti >> (lv - 11)}_${tj >> (lv - 11)}`];
        const [col, mb] = await Promise.all([this.files.tile("c", lv, ti, tj),
          own ? this.files.tile("m", lv, ti, tj) : up ? this.files.tile("m", 11, ti >> (lv - 11), tj >> (lv - 11)) : null]);
        if (!col) throw new Error(`${k}: no colour tile`);
        this.bytes += col.bytes;
        if (!pinned) await this.turn(1, `c:${k}`);
        const layer = cache.alloc(this.frame);
        if (layer == null) return;
        const q = this.device.queue;
        const copy = (p: Piece, texture: GPUTexture) => { const n = p.half ? 2 * CN : CN; q.copyExternalImageToTexture({ source: p.bmp, origin: [p.x, p.y] }, { texture }, [n, n]); };
        copy(col, this.cIn);
        this.padC(col.half, col.inv);
        this.bc.encode(this.cStage, this.cTex, layer);
        const mask = !!mb;
        if (mb) {
          if (own) { copy(mb, this.mIn); this.padM(mb.half, false); }
          else {
            copy(mb, this.mUp);
            const n = 1 << (lv - 11);
            q.writeBuffer(this.upU, 0, new Uint32Array([0, ti & (n - 1), n - 1 - (tj & (n - 1)), lv - 11]));
            const enc = this.device.createCommandEncoder();
            const cp = enc.beginComputePass();
            cp.setPipeline(this.upPipe);
            cp.setBindGroup(0, this.upGroup);
            cp.dispatchWorkgroups(Math.ceil(PN / 8), Math.ceil(PN / 8));
            cp.end();
            q.submit([enc.finish()]);
            generateMips(this.device, this.mStage);
          }
          this.bc.encode(this.mStage, this.mTex, layer);
        }
        cache.pages.set(k, { layer, used: this.frame, pinned, mask, born: pinned ? undefined : performance.now() });
      }
      this.loaded++;
    } catch (e) {
      console.warn("tile", kind, k, e);
    } finally {
      cache.pending.delete(k);
      this.inflight--;
    }
  }

  /** Slopes of a just-written height page, and their mips. */
  private slopePage(layer: number, spacing: number) {
    const d = this.device;
    d.queue.writeBuffer(this.nU, 0, new Float32Array([layer, this.meta.height_scale / spacing, 0, 0]));
    const enc = d.createCommandEncoder();
    const pass = enc.beginRenderPass({ colorAttachments: [{ view: this.nTex.createView({ dimension: "2d", baseArrayLayer: layer, arrayLayerCount: 1, baseMipLevel: 0, mipLevelCount: 1 }), loadOp: "clear", storeOp: "store" }] });
    pass.setPipeline(this.nPipe);
    pass.setBindGroup(0, this.nGroup);
    pass.draw(3);
    pass.end();
    d.queue.submit([enc.finish()]);
    generateMips(d, this.nTex, false, layer);
  }

  private heightTile(L: number, i: number, j: number): Promise<HeightTile> {
    const id = this.hSeq++;
    // tiles of one unit go to the same worker, which keeps the decoded unit
    const w = this.hWork[((i >> 2) + (j >> 2)) & 1];
    return new Promise((ok, bad) => {
      this.hWait.set(id, (r) => (r.heights ? ok({ heights: r.heights, bytes: r.bytes }) : bad(new Error(r.error ?? `h ${L}/${i}_${j} missing`))));
      w.postMessage({ id, L, i, j });
    });
  }

  /** units being read: tiles in them */
  private units = new Map<string, number>();
  private pump() {
    if (this.inflight >= MAX_INFLIGHT || !this.wants.size) return;
    const list = [...this.wants].sort((a, b) => a[1] - b[1]);
    const room = { h: this.h.room(this.frame), c: this.c.room(this.frame) };
    for (const [w, pr] of list) {
      if (this.inflight >= MAX_INFLIGHT) break;
      const kind = w[0] as "h" | "c", k = w.slice(2), [l, ij] = k.split("/"), [i, j] = ij.split("_").map(Number);
      const u = this.files.unit(kind, +l, i, j), n = this.units.get(u) ?? 0;
      // a decode costs ~20-60 ms and serves up to 16 tiles: the limit is on decodes, with room left for what the view needs
      if (!n && this.units.size >= (pr >= RING_PRIO ? MAX_UNITS - 2 : MAX_UNITS)) continue;
      if (room[kind]-- <= 0) continue;                   // nowhere to put it: fetching would only throw it away
      this.units.set(u, n + 1);
      void this.fetchTile(kind, k).finally(() => { const m = this.units.get(u)! - 1; if (m) this.units.set(u, m); else this.units.delete(u); });
    }
  }

  // ---------------------------------------------------------------- tile geometry helpers
  private tileSize(L: number) { return this.meta.root / 2 ** L; }
  private tileOf(L: number, x: number, y: number): [number, number] {
    const S = this.tileSize(L), h = this.meta.root / 2;
    return [Math.floor((x + h) / S), Math.floor((y + h) / S)];
  }
  private available(kind: "height" | "colour", L: number, i: number, j: number) {
    return !!this.index[kind][L]?.[`${i}_${j}`];
  }
  /** Deepest resident page at level <= want covering (x, y); records a request for the wanted one. */
  private resolve(kind: "h" | "c", want: number, x: number, y: number, prio: number) {
    const cache = kind === "h" ? this.h : this.c;
    const ik = kind === "h" ? "height" : "colour";
    let L = want;
    // the finest level that actually exists here
    while (L > 0) { const [i, j] = this.tileOf(L, x, y); if (this.available(ik, L, i, j)) break; L--; }
    const target = L;
    for (; L >= 0; L--) {
      const [i, j] = this.tileOf(L, x, y);
      const p = cache.pages.get(key(L, i, j));
      if (p) {
        p.used = this.frame;
        if (L < target) {
          // ask for the next level down from what we have (coarse to fine keeps every frame drawable)
          const n = L + 1, [ni, nj] = this.tileOf(n, x, y);
          const wk = `${kind}:${key(n, ni, nj)}`;
          const pr = n * 1e6 + prio;
          if (cache.pending.has(key(n, ni, nj))) this.viewWants.add(wk);
          else if ((!this.wants.has(wk) || this.wants.get(wk)! > pr)) this.wants.set(wk, pr);
          if (target - L >= 2) {                         // 3.2: and the wanted level itself, in parallel
            const [ti, tj] = this.tileOf(target, x, y), tk = `${kind}:${key(target, ti, tj)}`, tp = n * 1e6 + 5e5 + prio;
            if (cache.pending.has(key(target, ti, tj))) this.viewWants.add(tk);
            else if (!cache.pages.has(key(target, ti, tj)) && (!this.wants.has(tk) || this.wants.get(tk)! > tp)) this.wants.set(tk, tp);
          }
          if (target - L >= 2) this.stalls++;
        }
        return { L, i, j, p };
      }
    }
    return undefined;
  }

  /** Ground height from one resident page. */
  private sample(t: { L: number; i: number; j: number; p: Page }, x: number, y: number): number {
    const H = t.p.heights;
    if (!H) return 0;
    const S = this.tileSize(t.L), s = S / this.meta.cells, h = this.meta.root / 2;
    const cx = (x - (-h + t.i * S)) / s + 1, ry = ((-h + (t.j + 1) * S) - y) / s + 1;
    const c0 = Math.min(HN - 2, Math.max(0, Math.floor(cx))), r0 = Math.min(HN - 2, Math.max(0, Math.floor(ry)));
    const fx = cx - c0, fy = ry - r0, o = r0 * HN + c0;
    return (((H[o] * (1 - fx) + H[o + 1] * fx) * (1 - fy) + (H[o + HN] * (1 - fx) + H[o + HN + 1] * fx) * fy) - this.meta.height_offset) * this.meta.height_scale;
  }
  heightAt(x: number, y: number): number {
    for (let L = 11; L >= 0; L--) {
      const [i, j] = this.tileOf(L, x, y), p = this.h.pages.get(key(L, i, j));
      if (p?.heights) return this.sample({ L, i, j, p }, x, y);
    }
    return 0;
  }

  /** What the grass reads (src/grass.ts): the page arrays, and for the n x n finest photo tiles around a point the
   *  resident pages that cover them. Per tile 8 floats: colour page layer (-1 none), texel x of the tile's SW corner,
   *  texel y, texels per metre (negative without material weights); height page layer, column, row, samples per metre. */
  get pageArrays() { return { h: this.hTex, c: this.cTex, m: this.mTex, ground: this.gParams, paved: this.pvTex, water: this.wnTex, scale: this.meta.height_scale, offset: this.meta.height_offset }; }
  nearTiles(x: number, y: number, n: number, out: Float32Array): { x0: number; y0: number; size: number } {
    const S = this.tileSize(CMAX), H = this.meta.root / 2, [ci, cj] = this.tileOf(CMAX, x, y), r = n >> 1;
    for (let b = 0; b < n; b++) for (let a = 0; a < n; a++) {
      const x0 = -H + (ci - r + a) * S, y0 = -H + (cj - r + b) * S, o = (b * n + a) * 8;
      out[o] = out[o + 4] = -1;
      for (const [cache, top, at, apron] of [[this.c, CMAX, 0, 1], [this.h, LMAX - HD, 4, 1]] as const) {
        for (let L = top; L > PIN_LEVELS; L--) {
          const [i, j] = this.tileOf(L, x0 + S / 2, y0 + S / 2), p = cache.pages.get(key(L, i, j));
          if (!p) continue;
          const T = this.tileSize(L), k = this.meta.cells / T;
          out.set([p.layer, (x0 - (-H + i * T)) * k + apron, ((-H + (j + 1) * T) - y0) * k + apron, at === 0 && !p.mask ? -k : k], o + at);
          break;
        }
      }
    }
    return { x0: -H + (ci - r) * S, y0: -H + (cj - r) * S, size: S };
  }

  // ---------------------------------------------------------------- CDLOD selection
  /** The 16 runways nearest the camera, in the layout of `Rwy` in world.wgsl. */
  private writeRunways(cam: ArrayLike<number>) {
    const dist = (r: Runway) => {
      const ax = r.b[0] - r.a[0], ay = r.b[1] - r.a[1], L2 = ax * ax + ay * ay;
      const t = Math.max(0, Math.min(1, ((cam[0] - r.a[0]) * ax + (cam[1] - r.a[1]) * ay) / L2));
      return Math.hypot(cam[0] - r.a[0] - ax * t, cam[1] - r.a[1] - ay * t);
    };
    const near = this.runways.map((r) => ({ r, d: dist(r) })).filter((q) => q.d < 40000).sort((p, q) => p.d - q.d).slice(0, 16);
    const cls = (m: string) => (m === "PIR" ? 2 : m === "NPI" ? 1 : 0);
    const des = (id: string) => { const n = parseInt(id, 10) || 0; const l = id.replace(/[0-9]/g, ""); return [n, l === "L" ? 10 : l === "C" ? 11 : l === "R" ? 12 : 0]; };
    near.forEach(({ r }, k) => {
      const ax = r.b[0] - r.a[0], ay = r.b[1] - r.a[1], L = Math.hypot(ax, ay);
      const [na, la] = des(r.end_a.id), [nb, lb] = des(r.end_b.id);
      this.gU.set([r.a[0], r.a[1], ax / L, ay / L, L, r.width_m / 2, na, nb, cls(r.end_a.marking), cls(r.end_b.marking),
        r.end_a.displaced_m, r.end_b.displaced_m, la, lb, /CONC|PEM/.test(r.surface) ? 1 : 0, 0], 36 + k * 16);
    });
    this.nearRunways = near.map((q) => q.r);
    this.gU[32] = near.length;
    this.lines.update(cam, cam[2] - this.heightAt(cam[0], cam[1]));
    this.gU.set(this.lines.window, 296);
    this.device.queue.writeBuffer(this.gParams, 0, this.gU);
  }

  /** What never changes about a quadtree node: its height range and whether finer data exists below it. Looked up for
   *  some 1500 nodes a frame; building the string keys each time was half the terrain's CPU time. */
  private nodes = new Map<number, { zmin: number; zmax: number; finer: boolean }>();
  private node(L: number, i: number, j: number) {
    const id = (L * 16384 + i) * 16384 + j;
    let n = this.nodes.get(id);
    if (n) return n;
    const s = this.tileSize(L), H = this.meta.root / 2, cx = -H + (i + 0.5) * s, cy = -H + (j + 0.5) * s;
    // conservative: min/max of the finest indexed height tile at or above the node's data level
    let mm: [number, number] = [0, 2000];
    for (let T = Math.max(0, L - HD); T >= 0; T--) {
      const [a, b] = this.tileOf(T, cx, cy), q = this.index.height[T]?.[`${a}_${b}`];
      if (q) { mm = q; break; }
    }
    // only refine where finer data exists for the children
    const T = L + 1 - HD, C = Math.min(L + 1, CMAX);
    const finer = T <= 0 || this.available("height", T, ...this.tileOf(T, cx, cy)) || (L + 1 <= CMAX && this.available("colour", C, ...this.tileOf(C, cx, cy)));
    if (this.nodes.size > 200000) this.nodes.clear();
    this.nodes.set(id, n = { zmin: mm[0], zmax: mm[1], finer });
    return n;
  }
  /** The tiles a drawn patch wants (its own level's, or the finest there is, and the parents'), also fixed. */
  private patches = new Map<number, { hw: Tile3; hp: Tile3; cw: Tile3; cp: Tile3 }>();
  private patch(L: number, cx: number, cy: number, quad: boolean) {
    const s = this.tileSize(quad ? L + 1 : L), H = this.meta.root / 2;
    const id = ((quad ? 16 : 0) + L) * 2 ** 30 + Math.floor((cx + H) / s) * 32768 + Math.floor((cy + H) / s);
    let q = this.patches.get(id);
    if (q) return q;
    const at = (ik: "height" | "colour", l: number): Tile3 => {
      for (; l > 0; l--) { const [i, j] = this.tileOf(l, cx, cy); if (this.available(ik, l, i, j)) break; }
      const [i, j] = this.tileOf(l, cx, cy);
      return { L: l, i, j, k: key(l, i, j) };
    };
    const want = Math.max(0, L - HD), cw = at("colour", Math.min(L, CMAX));
    if (this.patches.size > 100000) this.patches.clear();
    this.patches.set(id, q = { hw: at("height", want), hp: at("height", Math.max(0, want - 1)), cw, cp: at("colour", Math.max(0, cw.L - 1)) });
    return q;
  }
  /** Deepest resident page at or above a wanted tile. */
  private get(kind: "h" | "c", t: Tile3, x: number, y: number, prio: number) {
    const p = (kind === "h" ? this.h : this.c).pages.get(t.k);
    if (p) { p.used = this.frame; return { L: t.L, i: t.i, j: t.j, p }; }
    return this.resolve(kind, t.L, x, y, prio);
  }

  prepare(enc: GPUCommandEncoder, ctx: FrameContext) {
    this.frame++;
    this.sea.update(enc, ctx.time);
    this.writeRunways(ctx.cam.pos);
    this.wants.clear();
    const cam = ctx.cam.pos;
    const eye: ArrayLike<number> = cam;
    const planes = frustumPlanes(ctx.viewProj);
    const R = this.meta.root, H = R / 2;
    const full: number[] = [], quad: number[] = [];
    this.fitCache();
    const vh = (globalThis as { document?: Document }).document?.querySelector("canvas")?.height ?? 800;
    this.openGate();
    this.viewWants.clear();
    this.setZoom(ctx.cam.fovY, vh);
    const zr = this.zoom;

    const zRange = (L: number, x0: number, y0: number, s: number): [number, number] => {
      const n = this.node(L, Math.round((x0 + H) / s), Math.round((y0 + H) / s));
      return [n.zmin, n.zmax];
    };
    const nodeBox = (L: number, i: number, j: number) => {
      const s = R / 2 ** L, x0 = -H + i * s, y0 = -H + j * s;
      const nd = this.node(L, i, j);
      let zmin = nd.zmin, zmax = nd.zmax;
      // curvature: farther ground sits lower in the camera's frame
      const dx = Math.max(Math.abs(x0 - eye[0]), Math.abs(x0 + s - eye[0])), dy = Math.max(Math.abs(y0 - eye[1]), Math.abs(y0 + s - eye[1]));
      zmin -= (dx * dx + dy * dy) / (2 * EARTH_R);
      zmax += 5;
      return { x0, y0, s, zmin, zmax, finer: nd.finer };
    };
    type B = ReturnType<typeof nodeBox>;
    const sphereHits = (b: B, r: number) => {
      const dx = Math.max(b.x0 - eye[0], 0, eye[0] - b.x0 - b.s);
      const dy = Math.max(b.y0 - eye[1], 0, eye[1] - b.y0 - b.s);
      const dz = Math.max(b.zmin - eye[2], 0, eye[2] - b.zmax);
      return dx * dx + dy * dy + dz * dz <= r * r;
    };
    const visible = (b: B) => boxVisible(planes, [b.x0 - eye[0], b.y0 - eye[1], b.zmin - eye[2]], [b.x0 + b.s - eye[0], b.y0 + b.s - eye[1], b.zmax - eye[2]]);
    const sel = (L: number, i: number, j: number): boolean => {
      const b = nodeBox(L, i, j);
      if (!visible(b)) return true;
      if (!sphereHits(b, this.ranges[L] * zr)) return false;
      if (L === LMAX || !b.finer || !sphereHits(b, this.ranges[L + 1] * zr)) { full.push(L, b.x0, b.y0, b.s); return true; }
      for (let dj = 0; dj < 2; dj++) for (let di = 0; di < 2; di++) {
        const ci = i * 2 + di, cj = j * 2 + dj;
        if (!sel(L + 1, ci, cj)) {
          const c = nodeBox(L + 1, ci, cj);
          if (visible(c)) quad.push(L, c.x0, c.y0, b.s);   // child area at the parent's level
        }
      }
      return true;
    };
    const t0 = performance.now();
    if (this.prevCam && t0 > this.prevT) {
      const dt = Math.min(0.25, (t0 - this.prevT) / 1000);
      for (let k = 0; k < 3; k++) this.vel[k] = this.vel[k] * 0.85 + 0.15 * (cam[k] - this.prevCam[k]) / dt;
    }
    this.prevCam = [cam[0], cam[1], cam[2]];
    this.prevT = t0;
    if (!sel(0, 0, 0)) { const b = nodeBox(0, 0, 0); full.push(0, b.x0, b.y0, b.s); }
    // depth range of the selected ground along the view, for the shadow cascades: ground at the boxes' zmin
    // bounds the far side; the near side allows CONTENT_UP above zmax for trees and towers
    {
      const f = ctx.cam.forward, CONTENT_UP = 500;
      let dn = Infinity, df = -Infinity;
      const add = (L: number, x0: number, y0: number, s: number) => {
        const [z0, z1] = zRange(L, x0, y0, s);
        for (const x of [x0, x0 + s]) for (const y of [y0, y0 + s]) {
          const h = (x - cam[0]) * f[0] + (y - cam[1]) * f[1];
          df = Math.max(df, h + (z0 - (Math.max(Math.abs(x - cam[0]), Math.abs(y - cam[1])) ** 2) / (2 * EARTH_R) - cam[2]) * f[2]);
          df = Math.max(df, h + (z1 - cam[2]) * f[2]);
          dn = Math.min(dn, h + (z1 + CONTENT_UP - cam[2]) * f[2], h + (z0 - cam[2]) * f[2]);
        }
      };
      for (let k = 0; k < full.length; k += 4) add(full[k], full[k + 1], full[k + 2], full[k + 3]);
      for (let k = 0; k < quad.length; k += 4) add(quad[k] + 1, quad[k + 1], quad[k + 2], quad[k + 3] / 2);
      this.viewDepth = Number.isFinite(df) ? [dn, df] : undefined;
    }

    // instance data: data pages resolved per node
    const out = new Float32Array((full.length + quad.length) / 4 * INST_FLOATS);
    const now = performance.now();
    let n = 0;
    const pxK = 2 * Math.tan(ctx.cam.fovY / 2) / vh;       // metres per pixel per metre of distance
    const tpx: [number, number][] = [];
    let coarse = 0;
    const steps = new Uint8Array(MAX_INST);
    const lw = this.lines.window, lwM = lw[2] * lw[3];
    /** what the fragment shader has to look for on this patch: 1 a runway, 2 painted lines or stream ribbons */
    const flagsOf = (x0: number, y0: number, s: number) => {
      let f = 0;
      for (const r of this.nearRunways) {
        const m = r.width_m / 2 + 8;
        if (Math.min(r.a[0], r.b[0]) - m < x0 + s && Math.max(r.a[0], r.b[0]) + m > x0 && Math.min(r.a[1], r.b[1]) - m < y0 + s && Math.max(r.a[1], r.b[1]) + m > y0) { f |= 1; break; }
      }
      if (lw[2] > 0 && lw[0] < x0 + s && lw[0] + lwM > x0 && lw[1] < y0 + s && lw[1] + lwM > y0) f |= 2;
      return f;
    };
    const emit = (L: number, x0: number, y0: number, size: number, quadArea: number) => {
      if (n >= MAX_INST) return;
      const area = quadArea || size;
      const cx = x0 + area / 2, cy = y0 + area / 2;
      const dist = Math.hypot(cx - cam[0], cy - cam[1]);
      const want = Math.max(0, L - HD);
      const pt = this.patch(L, cx, cy, !!quadArea);
      const hA = this.get("h", pt.hw, cx, cy, dist);
      if (!hA) return;
      const hB = hA.L === want && want > 0 ? (this.get("h", pt.hp, cx, cy, dist) ?? hA) : hA;
      // imagery at the patch's own level (a level-L colour tile covers exactly a level-L node): with the CDLOD
      // ranges that keeps a texel near one pixel (WORKPLAN 3.1); one level coarser drew 2.5 m texels at 400 m
      const cA = this.get("c", pt.cw, cx, cy, dist) ?? this.fallbackC;
      this.demand.add(pt.cw.k);
      if (pt.cw.L === L && L > 0) this.demand.add(pt.cp.k);
      // texels per pixel at the patch's nearest point (WORKPLAN 3.1 debug stat): want and resident
      const dx = Math.max(x0 - cam[0], 0, cam[0] - x0 - area), dy = Math.max(y0 - cam[1], 0, cam[1] - y0 - area);
      const gz = this.sample(hA, cx, cy), dn = Math.max(1, Math.hypot(dx, dy, cam[2] - gz));
      const pf = dn * pxK;
      tpx.push([this.tileSize(L) / 256 / pf, this.tileSize(cA.L) / 256 / pf]);
      // a tile that has just come in while on screen blends in from its parent
      const cAge = cA.p.born ? (now - cA.p.born) / 1000 : Infinity, fresh = cAge < FADE_C && cA.L > 0;
      const late = cA.L < pt.cw.L;
      if (late) coarse++;
      if (this.watch) {
        // how much of the picture this patch fills (flat ground, solid angle), and whether its photo just changed level
        const dm = Math.max(dn, Math.hypot(cx - cam[0], cy - cam[1], cam[2] - gz));
        const w = area * area * Math.max(1, cam[2] - gz) / dm ** 3;
        const W = this.watch, id = `${L}/${x0}_${y0}_${quadArea ? 1 : 0}`, was = W.level.get(id);
        W.area += w; if (late) W.late += w;
        if (was !== undefined && cA.L > was && !fresh) W.pop += w * (cA.L - was);
        if (was !== undefined && cA.L > was && fresh) W.fade += w * (cA.L - was);
        W.now.set(id, cA.L);
      }
      const o = n * INST_FLOATS;
      out.set([x0 - cam[0], y0 - cam[1], size, L], o);
      const page = (t: { L: number; i: number; j: number; p: Page }, cells: number, apron: number, base: number) => {
        const S = this.tileSize(t.L), s = S / cells, tx0 = -H + t.i * S, ty1 = -H + (t.j + 1) * S;
        out.set([t.p.layer, (x0 - tx0) / s + apron, (ty1 - y0) / s + apron, size / GRID / s], o + base);
      };
      page(hA, this.meta.cells, 1, 4);
      page(hB, this.meta.cells, 1, 8);
      page(cA, this.meta.cells, 1, 12);
      // parent-level colour for the morph-zone blend (same page where the patch is past the finest colour level)
      const morphs = L <= CMAX && cA.L === Math.min(L, CMAX) && cA.L > 0;
      const cB = morphs || fresh ? ((cA.L === pt.cw.L ? this.get("c", pt.cp, cx, cy, dist) : this.resolve("c", cA.L - 1, cx, cy, dist)) ?? cA) : cA;
      page(cB, this.meta.cells, 1, 20);
      const age = (now - (hA.p.born ?? 0)) / 1000;
      out[o + 16] = hB !== hA && age < FADE_S ? 1 - age / FADE_S : 0;
      out[o + 17] = cA.p.mask ? 1 : 0;
      out[o + 18] = flagsOf(x0, y0, area);
      const cf = fresh ? 1 - cAge / FADE_C : 0;
      out[o + 19] = morphs ? cf : -cf;                   // negative: no ring blend on this patch, only the fade
      // the coarsest interior whose height error stays under stepErrPx (the parent page's too, for the morph)
      let st = 0;
      if (L > HD && !this.fullDensity) {
        const errOf = (t: { L: number; i: number; j: number; p: Page }, q: number) => {
          const S = this.tileSize(t.L), bx = Math.min(7, Math.max(0, Math.floor((cx + H - t.i * S) / S * 8))), by = Math.min(7, Math.max(0, Math.floor((-H + (t.j + 1) * S - cy) / S * 8)));
          return t.p.err ? t.p.err[(by * 8 + bx) * 4 + q - 1] : Infinity;
        };
        const maxQ = quadArea ? 3 : 4, tol = this.stepErrPx * pf;
        while (st < maxQ && errOf(hA, st + 1) < tol && (st === 0 || errOf(hB, st) < tol)) st++;
      }
      steps[n] = st;
      n++;
    };
    for (let k = 0; k < full.length; k += 4) emit(full[k], full[k + 1], full[k + 2], full[k + 3], 0);
    this.nFull = n;
    for (let k = 0; k < quad.length; k += 4) emit(quad[k], quad[k + 1], quad[k + 2], quad[k + 3], quad[k + 3] / 2);
    this.nQuad = n - this.nFull;
    this.frames++;
    if (this.watch) { this.watch.level = this.watch.now; this.watch.now = new Map(); }
    this.lateNow = coarse / Math.max(1, n) > 0.03;
    if (n && coarse / n > 0.1) this.coarseFrames++;       // 3.2: a frame where >10 % of patches wait on imagery
    if (tpx.length) {
      const q = (k: 0 | 1, f: number) => { const v = tpx.map((t) => t[k]).sort((a, b) => a - b); return +v[Math.min(v.length - 1, Math.floor(f * v.length))].toFixed(2); };
      this.texelsPerPx = { want_p50: q(0, 0.5), want_max: q(0, 1), got_p50: q(1, 0.5), got_p95: q(1, 0.95), got_max: q(1, 1) };
    }
    // group the instances by mesh and step: one draw each
    this.batches = [];
    this.tris = 0;
    if (n) {
      const sorted = new Float32Array(n * INST_FLOATS);
      let k = 0;
      for (const far of [false, true]) for (let mesh = 0; mesh < 2; mesh++) for (let st = 0; st < STEPS.length; st++) {
        const first = k;
        for (let q = mesh ? this.nFull : 0, e = mesh ? n : this.nFull; q < e; q++) if (steps[q] === st && far === !(out[q * INST_FLOATS + 18] & 2)) sorted.set(out.subarray(q * INST_FLOATS, (q + 1) * INST_FLOATS), k++ * INST_FLOATS);
        if (k > first) { this.batches.push({ mesh, step: st, first, n: k - first, far }); this.tris += (k - first) * this.meshes[mesh].ranges[st].n / 3; }
      }
      this.device.queue.writeBuffer(this.instBuf, 0, sorted);
    }
    this.ring(ctx);
    this.pump();
  }

  /** What the view will need next: every tile within reach of its level's ring all round the camera, a little larger
   *  than drawn and moved ahead by RING_LEAD_S. Turning or flying on then finds its tiles already there, and the ring's
   *  own blend is the only change of sharpness, out where a texel is about a pixel. Fills the cache, most urgent first. */
  private ringList: RingTile[] = [];
  private ringNext: RingTile[] = [];
  private ringLevel = 0;
  private ring(ctx: FrameContext) {
    // one level a frame, the finished list swapped in every CMAX - PIN_LEVELS + 1 frames (~0.2 s): all at once took 12-19 ms
    const cam = ctx.cam.pos, H = this.meta.root / 2, f = ctx.cam.forward, fl = Math.hypot(f[0], f[1]);
    const add = (kind: "h" | "c", l: number, r3: number, inner3: number) => {
      const sp = Math.hypot(this.vel[0], this.vel[1]), lead = Math.min(700, sp * RING_LEAD_S);
      const up = Math.max(0, cam[2] - this.heightAt(cam[0], cam[1]));
      const vx = sp > 5 ? this.vel[0] / sp : 0, vy = sp > 5 ? this.vel[1] / sp : 0;
      const ground = (r: number) => Math.sqrt(Math.max(0, r * r - up * up));
      const r = ground(r3 * RING_MARGIN), rin = ground(inner3) * 0.9;
      if (r <= 0) return;
      const S = this.tileSize(l), R = r + lead, tiles = this.index[kind === "h" ? "height" : "colour"][l];
      if (!tiles) return;
      for (let j = Math.floor((cam[1] - R + H) / S); j <= Math.floor((cam[1] + R + H) / S); j++)
        for (let i = Math.floor((cam[0] - R + H) / S); i <= Math.floor((cam[0] + R + H) / S); i++) {
          const x0 = -H + i * S - cam[0], y0 = -H + j * S - cam[1], x = x0 + S / 2, y = y0 + S / 2, d = Math.hypot(x, y);
          // tiles well behind the view are left to the cache: flown over a moment ago, they are mostly still there
          const off = fl > 0.1 && d > S * 1.5 ? Math.acos(Math.max(-1, Math.min(1, (x * f[0] + y * f[1]) / (d * fl)))) : 0;
          if (off > 1.5) continue;
          const near = Math.hypot(Math.max(x0, 0, -x0 - S), Math.max(y0, 0, -y0 - S));
          const along = Math.max(0, Math.min(lead, x * vx + y * vy));
          const then = Math.hypot(Math.max(x0 - vx * along, 0, -x0 - S + vx * along), Math.max(y0 - vy * along, 0, -y0 - S + vy * along));
          if (Math.min(near, then) > r) continue;
          if (rin > 0 && Math.hypot(Math.max(Math.abs(x0), Math.abs(x0 + S)), Math.max(Math.abs(y0), Math.abs(y0 + S))) < rin) continue;   // drawn from finer tiles
          if (!tiles[`${i}_${j}`]) continue;
          this.ringNext.push({ kind, k: key(l, i, j), u: this.files.unit(kind, l, i, j), pr: Math.max(0, near / Math.max(r, 1) - 0.9) * 2 + Math.max(0, off - 0.6) });
        }
    };
    const l = CMAX - this.ringLevel;
    add("c", l, this.ranges[l] * this.zoom, l < CMAX ? this.ranges[l + 1] * this.zoom * 0.62 : 0);
    if (l <= LMAX - HD) add("h", l, this.ranges[l + HD] * this.zoom, l < LMAX - HD ? this.ranges[l + HD + 1] * this.zoom * 0.62 : 0);
    this.ringLevel = l === PIN_LEVELS + 1 ? 0 : CMAX - l + 1;
    if (this.ringLevel === 0) {
      // the pack holds 4 x 4 tiles to an image: fetched together they cost one decode instead of up to sixteen
      const best = new Map<string, number>();
      for (const t of this.ringNext) best.set(t.u, Math.min(best.get(t.u) ?? Infinity, t.pr));
      this.ringList = this.ringNext.map((t) => ({ t, b: best.get(t.u)! })).sort((a, b) => a.b - b.b || (a.t.u < b.t.u ? -1 : a.t.u > b.t.u ? 1 : a.t.pr - b.t.pr)).map((q) => q.t);
      this.ringNext = [];
    }
    // only as much as fits beside what the view uses now
    let c = C_LAYERS - 24, h = H_LAYERS - 12;
    for (const p of this.c.pages.values()) if (p.used >= this.frame || p.pinned) c--;
    for (const p of this.h.pages.values()) if (p.used >= this.frame || p.pinned) h--;
    for (let n = 0; n < this.ringList.length; n++) {
      const t = this.ringList[n];
      const cache = t.kind === "h" ? this.h : this.c, p = cache.pages.get(t.k);
      if (p && p.used >= this.frame) continue;
      if ((t.kind === "h" ? h-- : c--) <= 0) continue;
      if (p) p.used = this.frame;
      else if (!cache.pending.has(t.k)) { const w = `${t.kind}:${t.k}`; if (!this.wants.has(w)) this.wants.set(w, RING_PRIO + n); }
    }
  }

  texelsPerPx: Record<string, number> = {};
  private tris = 0;
  frames = 0;
  coarseFrames = 0;
  /** look-dev (sim.steady): share of the picture waiting for its photo tile, and how much of it changed sharpness on screen */
  watch?: { area: number; late: number; pop: number; fade: number; level: Map<string, number>; now: Map<string, number> };
  private vel = [0, 0, 0];
  private prevCam?: number[];
  viewDepth?: [number, number];
  private prevT = 0;

  get stats() {
    return { nodes: this.nFull + this.nQuad, tris: this.tris,
      hPages: this.h.pages.size, cPages: this.c.pages.size, cDemand: this.demand.size, detailFit: +this.fit.toFixed(2), inflight: this.inflight, queued: this.wants.size, loaded: this.loaded, stalls: this.stalls, texelsPerPx: this.texelsPerPx };
  }

  draw(pass: GPURenderPassEncoder, g: GPUBindGroup, mode: "main" | "shadow") {
    if (!this.nFull && !this.nQuad) return;
    pass.setPipeline(mode === "shadow" ? this.shadowPipe : this.pipe);
    pass.setBindGroup(0, g);
    pass.setBindGroup(1, this.group);
    let cur = -1, far = false;
    for (const b of this.batches) {
      if (mode === "main" && this.farPipe && b.far !== far) { far = b.far; pass.setPipeline(far ? this.farPipe : this.pipe); }
      const m = this.meshes[b.mesh];
      if (cur !== b.mesh) { pass.setVertexBuffer(0, m.vb); pass.setIndexBuffer(m.ib, "uint32"); cur = b.mesh; }
      pass.drawIndexed(m.ranges[b.step].n, b.n, m.ranges[b.step].first, 0, b.first);
    }
  }
}
