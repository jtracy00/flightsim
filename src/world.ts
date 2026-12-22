// Streamed world terrain over the offline tile pyramid written by tools/webtiles.py (no network at runtime:
// tiles are local files). CDLOD node selection each frame; every node draws from the finest *resident* height and
// colour tiles that cover it and requests the ones it would like, so the world is always drawable (from the
// pinned root levels) and sharpens as tiles arrive. Pages live in two texture arrays with LRU eviction.
import { loadManifest, regionBase, type RegionManifest } from "./region";
import { buffer, generateMips, shader } from "./gpu";
import { DEPTH_FORMAT, HDR_FORMAT, MSAA, SCENE_PRELUDE } from "./frame";
import { boxVisible, frustumPlanes } from "./terrain";
import type { FrameContext } from "./renderer";
import worldWGSL from "./shaders/world.wgsl?raw";
import maskUpWGSL from "./shaders/mask_up.wgsl?raw";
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
const H_LAYERS = 320;
const C_LAYERS_DEFAULT = 512;         // colour + material pages (~0.7 MB each with mips): 512 = ~360 MB; 256 filled up at eye level with 3.1
/** ?cpages=N: a bigger colour cache. Views narrower than 75 deg (the snapshots' 50-55) need more than 512 pages at full
 *  detail; past the cache the detail distance shrinks to what fits (World.fitCache). The gallery is taken with 896
 *  (~630 MB). Not the default: 1600 pages drove an 8 GB Mac into swap (about 1 frame a second). */
const C_LAYERS = Math.min(2048, Math.max(256, Number(new URLSearchParams((globalThis as { location?: Location }).location?.search ?? "").get("cpages")) || C_LAYERS_DEFAULT));
const HN = 259, CN = 258;
const PIN_LEVELS = 2;         // levels 0..2 are loaded up front and never evicted
const EARTH_R = 6371000;
const MAX_INFLIGHT = 16;

interface Page { layer: number; used: number; pinned: boolean; heights?: Uint16Array; born?: number; mask?: boolean }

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

export class World {
  meta!: WorldMeta;
  private index!: Index;
  private hTex!: GPUTexture;
  private cTex!: GPUTexture;
  /** ground material weights (asphalt, concrete, grass, forest floor), same layers as the colour pages */
  private mTex!: GPUTexture;
  private cExt = ".webp";                       // colour tile format, from the manifest (format v2: .avif)
  private mStage!: GPUTexture;                  // one coarse (level 11) mask tile on its way to a finer page
  private upPipe!: GPUComputePipeline;
  private upU!: GPUBuffer;
  private upGroup!: GPUBindGroup;
  private maskBlobs = new Map<string, Promise<Blob | null>>();   // recent level-11 mask files (shared by 4-16 pages)
  private h = new PageCache(H_LAYERS);
  private c = new PageCache(C_LAYERS);
  private wants = new Map<string, number>();   // "h:L/i_j" -> priority (lower first)
  private inflight = 0;
  private frame = 0;
  private pipe!: GPURenderPipeline;
  private shadowPipe!: GPURenderPipeline;
  private group!: GPUBindGroup;
  private instBuf!: GPUBuffer;
  private meshes!: { vb: GPUBuffer; ib: GPUBuffer; n: number }[];
  private nFull = 0;
  private nQuad = 0;
  private ranges: number[] = [];
  private params!: GPUBuffer;
  /** close-range detail + runways (binding 6) */
  private gParams!: GPUBuffer;
  private gU = new Float32Array(4 * 5 + 4 + 16 * 16 + 16);
  /** WORKPLAN 6.1/6.6: road paint, stall lines and stream ribbons near the camera; water type raster */
  lines!: GroundLines;
  runways: Runway[] = [];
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
  private setZoom(fovY: number) {
    const z = Math.min(4, Math.max(1, Math.tan((75 * Math.PI) / 360) / Math.tan(fovY / 2)));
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
  setDetail(k: number, paint = this.gU[22]) { this.gU[21] = k; this.gU[22] = paint; }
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
  }
  loaded = 0;
  bytes = 0;
  stalls = 0;
  private fallbackC!: { L: number; i: number; j: number; p: Page };      // frames where a node had to use data 2+ levels coarser than wanted

  readonly base: string;
  constructor(private device: GPUDevice, readonly slug: string) { this.base = regionBase(slug); }

  async load(frameLayout: GPUBindGroupLayout) {
    const d = this.device;
    // everything comes from the manifest: no extra index files, no probing for tiles that aren't there
    this.meta = await loadManifest(this.slug);
    const L = this.meta.layers;
    this.index = { height: L.height.tiles as Index["height"], colour: L.colour.tiles as Index["colour"], mask: L.mask?.tiles as Index["mask"] };
    this.cExt = (L.colour as { ext?: string }).ext ?? ".webp";
    this.hTex = d.createTexture({ size: [HN, HN, H_LAYERS], format: "r16uint", usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST, label: "height pages" });
    this.cTex = d.createTexture({
      size: [CN, CN, C_LAYERS], format: "rgba8unorm-srgb", mipLevelCount: 9, label: "colour pages",
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT,
    });
    this.mTex = d.createTexture({
      size: [CN, CN, C_LAYERS], format: "rgba8unorm", mipLevelCount: 9, label: "material pages",
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.STORAGE_BINDING,
    });
    // format v2 stores material weights at 1.25 m only: finer pages get them upsampled on the GPU (mask_up.wgsl)
    this.mStage = d.createTexture({ size: [CN, CN], format: "rgba8unorm", label: "coarse mask stage",
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT });
    this.upPipe = d.createComputePipeline({ layout: "auto", compute: { module: shader(d, maskUpWGSL, "mask_up"), entryPoint: "main" } });
    this.upU = d.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.upGroup = d.createBindGroup({ layout: this.upPipe.getBindGroupLayout(0), entries: [
      { binding: 0, resource: { buffer: this.upU } },
      { binding: 1, resource: this.mStage.createView() },
      { binding: 2, resource: this.cTex.createView({ dimension: "2d-array" }) },
      { binding: 3, resource: d.createSampler({ minFilter: "linear", magFilter: "linear", mipmapFilter: "linear" }) },
      { binding: 4, resource: this.mTex.createView({ dimension: "2d-array", baseMipLevel: 0, mipLevelCount: 1 }) },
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
    this.gU[21] = 1; this.gU[22] = 1;
    this.gParams = d.createBuffer({ size: this.gU.byteLength, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, label: "ground params" });
    // water type, flow and shore distance (tools/rb/water.py): one RGBA8 raster over the region square
    const wi = (this.meta as unknown as { water_info?: { file: string; half_m: number; px_m: number } }).water_info;
    let wiTex: GPUTexture, wnTex: GPUTexture;
    if (wi && this.meta.files_extra?.includes(wi.file)) {
      const bmp = await createImageBitmap(await (await fetch(`${this.base}/${wi.file}`)).blob(), { colorSpaceConversion: "none", premultiplyAlpha: "none" });
      wiTex = d.createTexture({ size: [bmp.width, bmp.height], format: "rgba8unorm", usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT, label: "water info" });
      d.queue.copyExternalImageToTexture({ source: bmp }, { texture: wiTex }, [bmp.width, bmp.height]);
      this.gU.set([wi.half_m, wi.px_m, bmp.width, 1], 280);
      bmp.close();
      const nf = (wi as { nhd_file?: string }).nhd_file;
      if (nf && this.meta.files_extra?.includes(nf)) {
        const b2 = await createImageBitmap(await (await fetch(`${this.base}/${nf}`)).blob(), { colorSpaceConversion: "none", premultiplyAlpha: "none" });
        wnTex = d.createTexture({ size: [b2.width, b2.height], format: "r8unorm", usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT, label: "water nhd" });
        d.queue.copyExternalImageToTexture({ source: b2 }, { texture: wnTex }, [b2.width, b2.height]);
        b2.close();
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
      this.gU.set([fi.half_m, fi.px_m, bmp.width, 1], 288);
      bmp.close();
    } else fiTex = d.createTexture({ size: [1, 1], format: "rgba8unorm", usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST, label: "fields (none)" });
    // forest floor colour per 10 m (tools/rb/floor.py, WORKPLAN 6B.0)
    const flr = (this.meta as unknown as { floor?: { file: string; half_m: number; px_m: number } }).floor;
    let flTex: GPUTexture;
    if (flr && this.meta.files_extra?.includes(flr.file)) {
      const bmp = await createImageBitmap(await (await fetch(`${this.base}/${flr.file}`)).blob(), { colorSpaceConversion: "none", premultiplyAlpha: "none" });
      flTex = d.createTexture({ size: [bmp.width, bmp.height], format: "rgba8unorm-srgb", usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT, label: "floor" });
      d.queue.copyExternalImageToTexture({ source: bmp }, { texture: flTex }, [bmp.width, bmp.height]);
      this.gU.set([flr.half_m, flr.px_m, bmp.width, 1], 292);
      bmp.close();
    } else flTex = d.createTexture({ size: [1, 1], format: "rgba8unorm-srgb", usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST, label: "floor (none)" });
    this.lines = new GroundLines(d, this.base, this.meta);
    this.runways = this.meta.files_extra?.includes("airfield.json")
      ? await fetch(`${this.base}/airfield.json`).then((r) => r.json()).then((j) => j.runways)
      : [];

    const mod = shader(d, SCENE_PRELUDE + worldWGSL, "world.wgsl");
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
      ],
    });
    const layout = d.createPipelineLayout({ bindGroupLayouts: [frameLayout, layout1] });
    const vbufs: GPUVertexBufferLayout[] = [{ arrayStride: 8, attributes: [{ shaderLocation: 0, offset: 0, format: "float32x2" }] }];
    this.pipe = d.createRenderPipeline({
      layout, label: "world",
      vertex: { module: mod, entryPoint: "vs", buffers: vbufs },
      fragment: { module: mod, entryPoint: "fs", targets: [{ format: HDR_FORMAT }] },
      primitive: { topology: "triangle-list", cullMode: "back", frontFace: "ccw" },
      depthStencil: { format: DEPTH_FORMAT, depthWriteEnabled: true, depthCompare: "greater" },
      multisample: { count: MSAA },
    });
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
    d.queue.writeTexture({ texture: this.cTex, origin: [0, 0, fl] }, px, { bytesPerRow: CN * 4, rowsPerImage: CN }, [CN, CN, 1]);
    generateMips(d, this.cTex, false, fl);
    this.fallbackC = { L: 0, i: 0, j: 0, p: { layer: fl, used: 0, pinned: true } };

    // pinned coarse levels: the whole world is drawable before anything else arrives
    const jobs: Promise<void>[] = [];
    for (let L = 0; L <= PIN_LEVELS; L++) {
      for (const k of Object.keys(this.index.height[L] ?? {})) jobs.push(this.fetchTile("h", `${L}/${k}`, true));
      for (const k of Object.keys(this.index.colour[L] ?? {})) jobs.push(this.fetchTile("c", `${L}/${k}`, true));
    }
    await Promise.all(jobs);
  }

  private gridMesh(n: number) {
    const v = new Float32Array((n + 1) * (n + 1) * 2);
    for (let y = 0; y <= n; y++) for (let x = 0; x <= n; x++) v.set([x, y], (y * (n + 1) + x) * 2);
    const idx = new Uint32Array(n * n * 6);
    let k = 0;
    for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) {
      const a = y * (n + 1) + x, b = a + 1, c = a + n + 1, e = c + 1;
      idx.set([a, b, e, a, e, c], k); k += 6;
    }
    return { vb: buffer(this.device, v, GPUBufferUsage.VERTEX), ib: buffer(this.device, idx, GPUBufferUsage.INDEX), n: idx.length };
  }

  // ---------------------------------------------------------------- tile I/O (local files only)
  private async fetchTile(kind: "h" | "c", k: string, pinned = false) {
    const cache = kind === "h" ? this.h : this.c;
    if (cache.pages.has(k) || cache.pending.has(k)) return;
    cache.pending.add(k);
    this.inflight++;
    try {
      if (kind === "h") {
        const r = await fetch(`${this.base}/h/${k}.h16z`);
        if (!r.ok) throw new Error(`${k}: ${r.status}`);
        const raw = await new Response(r.body!.pipeThrough(new DecompressionStream("gzip"))).arrayBuffer();
        this.bytes += raw.byteLength;
        const layer = cache.alloc(this.frame);
        if (layer == null) return;
        const heights = new Uint16Array(raw);
        // undo the row-delta coding (mod 2^16)
        for (let r = 0; r < HN; r++) {
          let acc = 0;
          for (let c = r * HN, e = c + HN; c < e; c++) { acc = (acc + heights[c]) & 0xffff; heights[c] = acc; }
        }
        this.device.queue.writeTexture({ texture: this.hTex, origin: [0, 0, layer] }, heights, { bytesPerRow: HN * 2, rowsPerImage: HN }, [HN, HN, 1]);
        cache.pages.set(k, { layer, used: this.frame, pinned, heights, born: performance.now() });
      } else {
        const r = await fetch(`${this.base}/c/${k}${this.cExt}`);
        if (!r.ok) throw new Error(`${k}: ${r.status}`);
        const blob = await r.blob();
        this.bytes += blob.size;
        const bmp = await createImageBitmap(blob, { colorSpaceConversion: "none", premultiplyAlpha: "none" });
        const layer = cache.alloc(this.frame);
        if (layer == null) { bmp.close(); return; }
        this.device.queue.copyExternalImageToTexture({ source: bmp }, { texture: this.cTex, origin: [0, 0, layer] }, [CN, CN]);
        bmp.close();
        generateMips(this.device, this.cTex, false, layer);
        // material weights for the same tile, where the bake classified it (fine levels only)
        const [L, ij] = k.split("/");
        let mask = false;
        const lv = +L, [ti, tj] = ij.split("_").map(Number);
        const opts: ImageBitmapOptions = { colorSpaceConversion: "none", premultiplyAlpha: "none" };
        if (this.index.mask?.[L]?.[ij]) {
          const mr = await fetch(`${this.base}/m/${k}.webp`);
          if (mr.ok) {
            const mb = await createImageBitmap(await mr.blob(), opts);
            this.device.queue.copyExternalImageToTexture({ source: mb }, { texture: this.mTex, origin: [0, 0, layer] }, [CN, CN]);
            mb.close();
            generateMips(this.device, this.mTex, false, layer);
            mask = true;
          }
        } else if (lv > 11 && lv <= 13 && this.index.mask?.["11"]?.[`${ti >> (lv - 11)}_${tj >> (lv - 11)}`]) {
          const blob = await this.coarseMask(`11/${ti >> (lv - 11)}_${tj >> (lv - 11)}`);
          if (blob) {
            const mb = await createImageBitmap(blob, opts);
            const n = 1 << (lv - 11);
            // stage, then upsample into the page (queue order keeps the shared stage and uniforms safe)
            this.device.queue.copyExternalImageToTexture({ source: mb }, { texture: this.mStage }, [CN, CN]);
            mb.close();
            this.device.queue.writeBuffer(this.upU, 0, new Uint32Array([layer, ti & (n - 1), n - 1 - (tj & (n - 1)), lv - 11]));
            const enc = this.device.createCommandEncoder();
            const cp = enc.beginComputePass();
            cp.setPipeline(this.upPipe);
            cp.setBindGroup(0, this.upGroup);
            cp.dispatchWorkgroups(Math.ceil(CN / 8), Math.ceil(CN / 8));
            cp.end();
            this.device.queue.submit([enc.finish()]);
            generateMips(this.device, this.mTex, false, layer);
            mask = true;
          }
        }
        cache.pages.set(k, { layer, used: this.frame, pinned, mask });
      }
      this.loaded++;
    } catch (e) {
      console.warn("tile", kind, k, e);
    } finally {
      cache.pending.delete(k);
      this.inflight--;
    }
  }

  /** A level-11 mask file, kept for the next few pages that share it. */
  private coarseMask(k: string): Promise<Blob | null> {
    let p = this.maskBlobs.get(k);
    if (!p) {
      p = fetch(`${this.base}/m/${k}.webp`).then((r) => (r.ok ? r.blob() : null), () => null);
      this.maskBlobs.set(k, p);
      if (this.maskBlobs.size > 48) this.maskBlobs.delete(this.maskBlobs.keys().next().value!);
    }
    return p;
  }

  private pump() {
    if (this.inflight >= MAX_INFLIGHT || !this.wants.size) return;
    const list = [...this.wants].sort((a, b) => a[1] - b[1]);
    const room = { h: this.h.room(this.frame), c: this.c.room(this.frame) };
    for (const [w] of list) {
      if (this.inflight >= MAX_INFLIGHT) break;
      const kind = w[0] as "h" | "c";
      if (room[kind]-- <= 0) continue;                   // nowhere to put it: fetching would only throw it away
      void this.fetchTile(kind, w.slice(2));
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
          if (!cache.pending.has(key(n, ni, nj)) && (!this.wants.has(wk) || this.wants.get(wk)! > pr)) this.wants.set(wk, pr);
          if (target - L >= 2) {                         // 3.2: and the wanted level itself, in parallel
            const [ti, tj] = this.tileOf(target, x, y), tk = `${kind}:${key(target, ti, tj)}`, tp = n * 1e6 + 5e5 + prio;
            if (!cache.pending.has(key(target, ti, tj)) && !cache.pages.has(key(target, ti, tj)) && (!this.wants.has(tk) || this.wants.get(tk)! > tp)) this.wants.set(tk, tp);
          }
          if (target - L >= 2) this.stalls++;
        }
        return { L, i, j, p };
      }
    }
    return undefined;
  }

  heightAt(x: number, y: number): number {
    for (let L = 11; L >= 0; L--) {
      const [i, j] = this.tileOf(L, x, y);
      const p = this.h.pages.get(key(L, i, j));
      if (!p?.heights) continue;
      const S = this.tileSize(L), s = S / this.meta.cells, h = this.meta.root / 2;
      const cx = (x - (-h + i * S)) / s + 1, ry = ((-h + (j + 1) * S) - y) / s + 1;
      const c0 = Math.min(HN - 2, Math.max(0, Math.floor(cx))), r0 = Math.min(HN - 2, Math.max(0, Math.floor(ry)));
      const fx = cx - c0, fy = ry - r0;
      const g = (c: number, r: number) => (p.heights![r * HN + c] - this.meta.height_offset) * this.meta.height_scale;
      return (g(c0, r0) * (1 - fx) + g(c0 + 1, r0) * fx) * (1 - fy) + (g(c0, r0 + 1) * (1 - fx) + g(c0 + 1, r0 + 1) * fx) * fy;
    }
    return 0;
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
        r.end_a.displaced_m, r.end_b.displaced_m, la, lb, /CONC|PEM/.test(r.surface) ? 1 : 0, 0], 24 + k * 16);
    });
    this.gU[20] = near.length;
    this.lines.update(cam, cam[2] - this.heightAt(cam[0], cam[1]));
    this.gU.set(this.lines.window, 284);
    this.device.queue.writeBuffer(this.gParams, 0, this.gU);
  }

  prepare(_enc: GPUCommandEncoder, ctx: FrameContext) {
    this.frame++;
    this.writeRunways(ctx.cam.pos);
    this.wants.clear();
    const cam = ctx.cam.pos;
    let eye: ArrayLike<number> = cam;                    // the selection's viewpoint (moved ahead once for prefetch)
    const planes = frustumPlanes(ctx.viewProj);
    const R = this.meta.root, H = R / 2;
    let full: number[] = [], quad: number[] = [];
    this.fitCache();
    this.setZoom(ctx.cam.fovY);
    const zr = this.zoom;

    const zRange = (L: number, x0: number, y0: number, s: number): [number, number] => {
      // conservative: min/max of the finest indexed height tile at or above the node's data level
      let T = Math.max(0, L - HD);
      for (; T >= 0; T--) {
        const [i, j] = this.tileOf(T, x0 + s / 2, y0 + s / 2);
        const mm = this.index.height[T]?.[`${i}_${j}`];
        if (mm) return mm;
      }
      return [0, 2000];
    };
    const nodeBox = (L: number, i: number, j: number) => {
      const s = R / 2 ** L, x0 = -H + i * s, y0 = -H + j * s;
      let [zmin, zmax] = zRange(L, x0, y0, s);
      // curvature: farther ground sits lower in the camera's frame
      const dx = Math.max(Math.abs(x0 - eye[0]), Math.abs(x0 + s - eye[0])), dy = Math.max(Math.abs(y0 - eye[1]), Math.abs(y0 + s - eye[1]));
      zmin -= (dx * dx + dy * dy) / (2 * EARTH_R);
      zmax += 5;
      return { x0, y0, s, zmin, zmax };
    };
    type B = ReturnType<typeof nodeBox>;
    const sphereHits = (b: B, r: number) => {
      const dx = Math.max(b.x0 - eye[0], 0, eye[0] - b.x0 - b.s);
      const dy = Math.max(b.y0 - eye[1], 0, eye[1] - b.y0 - b.s);
      const dz = Math.max(b.zmin - eye[2], 0, eye[2] - b.zmax);
      return dx * dx + dy * dy + dz * dz <= r * r;
    };
    const visible = (b: B) => boxVisible(planes, [b.x0 - eye[0], b.y0 - eye[1], b.zmin - eye[2]], [b.x0 + b.s - eye[0], b.y0 + b.s - eye[1], b.zmax - eye[2]]);
    // only refine where finer data exists for the children
    const finerData = (L: number, b: B) => {
      const T = L + 1 - HD;
      if (T <= 0) return true;
      const [i, j] = this.tileOf(T, b.x0 + b.s / 2, b.y0 + b.s / 2);
      const C = Math.min(L + 1, CMAX);
      return this.available("height", T, i, j) || (L + 1 <= CMAX && this.available("colour", C, ...this.tileOf(C, b.x0 + b.s / 2, b.y0 + b.s / 2)));
    };

    const sel = (L: number, i: number, j: number): boolean => {
      const b = nodeBox(L, i, j);
      if (!visible(b)) return true;
      if (!sphereHits(b, this.ranges[L] * zr)) return false;
      if (L === LMAX || !finerData(L, b) || !sphereHits(b, this.ranges[L + 1] * zr)) { full.push(L, b.x0, b.y0, b.s); return true; }
      for (let dj = 0; dj < 2; dj++) for (let di = 0; di < 2; di++) {
        const ci = i * 2 + di, cj = j * 2 + dj;
        if (!sel(L + 1, ci, cj)) {
          const c = nodeBox(L + 1, ci, cj);
          if (visible(c)) quad.push(L, c.x0, c.y0, b.s);   // child area at the parent's level
        }
      }
      return true;
    };
    // 3.2 prefetch: select from where the camera will be in 1.5 s and queue those tiles behind the visible ones
    const t0 = performance.now();
    if (this.prevCam && t0 > this.prevT) {
      const dt = Math.min(0.25, (t0 - this.prevT) / 1000);
      for (let k = 0; k < 3; k++) this.vel[k] = this.vel[k] * 0.85 + 0.15 * (cam[k] - this.prevCam[k]) / dt;
    }
    this.prevCam = [cam[0], cam[1], cam[2]];
    this.prevT = t0;
    if (Math.hypot(this.vel[0], this.vel[1]) > 30) {
      eye = [cam[0] + this.vel[0] * 1.5, cam[1] + this.vel[1] * 1.5, cam[2] + this.vel[2] * 1.5];
      sel(0, 0, 0);
      const ahead = [...full, ...quad];
      for (let k = 0; k < ahead.length; k += 4) {
        const L = ahead[k], c = ahead[k + 3] / 2, cx = ahead[k + 1] + c, cy = ahead[k + 2] + c;
        const pr = 5e7 + Math.hypot(cx - eye[0], cy - eye[1]);
        this.resolve("h", Math.max(0, L - HD), cx, cy, pr);
        this.resolve("c", Math.min(L, CMAX), cx, cy, pr);
      }
      full = []; quad = []; eye = cam;
    }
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
    const vh = (globalThis as { document?: Document }).document?.querySelector("canvas")?.height ?? 800;
    const pxK = 2 * Math.tan(ctx.cam.fovY / 2) / vh;       // metres per pixel per metre of distance
    const tpx: [number, number][] = [];
    let coarse = 0;
    const emit = (L: number, x0: number, y0: number, size: number, quadArea: number) => {
      if (n >= MAX_INST) return;
      const area = quadArea || size;
      const cx = x0 + area / 2, cy = y0 + area / 2;
      const dist = Math.hypot(cx - cam[0], cy - cam[1]);
      const want = Math.max(0, L - HD);
      const hA = this.resolve("h", want, cx, cy, dist);
      if (!hA) return;
      const hB = hA.L === want && want > 0 ? (this.resolve("h", want - 1, cx, cy, dist) ?? hA) : hA;
      // imagery at the patch's own level (a level-L colour tile covers exactly a level-L node): with the CDLOD
      // ranges that keeps a texel near one pixel (WORKPLAN 3.1); one level coarser drew 2.5 m texels at 400 m
      const cA = this.resolve("c", Math.min(L, CMAX), cx, cy, dist) ?? this.fallbackC;
      {
        let l = Math.min(L, CMAX);
        while (l > 0 && !this.available("colour", l, ...this.tileOf(l, cx, cy))) l--;
        this.demand.add(key(l, ...this.tileOf(l, cx, cy)));
        if (l === L && l > 0) this.demand.add(key(l - 1, ...this.tileOf(l - 1, cx, cy)));
      }
      // texels per pixel at the patch's nearest point (WORKPLAN 3.1 debug stat): want and resident
      const dx = Math.max(x0 - cam[0], 0, cam[0] - x0 - area), dy = Math.max(y0 - cam[1], 0, cam[1] - y0 - area);
      const dn = Math.max(1, Math.hypot(dx, dy, cam[2] - (this.heightAt(cx, cy) || 0)));
      const pf = dn * pxK;
      tpx.push([this.tileSize(L) / 256 / pf, this.tileSize(cA.L) / 256 / pf]);
      if (cA.L < Math.min(L, CMAX) && this.available("colour", Math.min(L, CMAX), ...this.tileOf(Math.min(L, CMAX), cx, cy))) coarse++;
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
      const cB = L <= CMAX && cA.L === Math.min(L, CMAX) && cA.L > 0 ? (this.resolve("c", cA.L - 1, cx, cy, dist) ?? cA) : cA;
      page(cB, this.meta.cells, 1, 20);
      const age = (now - (hA.p.born ?? 0)) / 1000;
      out[o + 16] = hB !== hA && age < FADE_S ? 1 - age / FADE_S : 0;
      out[o + 17] = cA.p.mask ? 1 : 0;
      n++;
    };
    for (let k = 0; k < full.length; k += 4) emit(full[k], full[k + 1], full[k + 2], full[k + 3], 0);
    this.nFull = n;
    for (let k = 0; k < quad.length; k += 4) emit(quad[k], quad[k + 1], quad[k + 2], quad[k + 3], quad[k + 3] / 2);
    this.nQuad = n - this.nFull;
    this.frames++;
    if (n && coarse / n > 0.1) this.coarseFrames++;       // 3.2: a frame where >10 % of patches wait on imagery
    if (tpx.length) {
      const q = (k: 0 | 1, f: number) => { const v = tpx.map((t) => t[k]).sort((a, b) => a - b); return +v[Math.min(v.length - 1, Math.floor(f * v.length))].toFixed(2); };
      this.texelsPerPx = { want_p50: q(0, 0.5), want_max: q(0, 1), got_p50: q(1, 0.5), got_p95: q(1, 0.95), got_max: q(1, 1) };
    }
    if (n) this.device.queue.writeBuffer(this.instBuf, 0, out, 0, n * INST_FLOATS);
    this.pump();
  }

  texelsPerPx: Record<string, number> = {};
  frames = 0;
  coarseFrames = 0;
  private vel = [0, 0, 0];
  private prevCam?: number[];
  viewDepth?: [number, number];
  private prevT = 0;

  get stats() {
    return { nodes: this.nFull + this.nQuad, tris: (this.nFull * GRID * GRID + this.nQuad * GRID * GRID / 4) * 2,
      hPages: this.h.pages.size, cPages: this.c.pages.size, cDemand: this.demand.size, detailFit: +this.fit.toFixed(2), inflight: this.inflight, queued: this.wants.size, loaded: this.loaded, stalls: this.stalls, texelsPerPx: this.texelsPerPx };
  }

  draw(pass: GPURenderPassEncoder, g: GPUBindGroup, mode: "main" | "shadow") {
    if (!this.nFull && !this.nQuad) return;
    pass.setPipeline(mode === "shadow" ? this.shadowPipe : this.pipe);
    pass.setBindGroup(0, g);
    pass.setBindGroup(1, this.group);
    pass.setIndexBuffer(this.meshes[0].ib, "uint32");
    if (this.nFull) {
      pass.setVertexBuffer(0, this.meshes[0].vb);
      pass.drawIndexed(this.meshes[0].n, this.nFull, 0, 0, 0);
    }
    if (this.nQuad) {
      pass.setVertexBuffer(0, this.meshes[1].vb);
      pass.setIndexBuffer(this.meshes[1].ib, "uint32");
      pass.drawIndexed(this.meshes[1].n, this.nQuad, 0, 0, this.nFull);
    }
  }
}
