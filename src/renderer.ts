// Frame orchestration: atmosphere LUTs -> sun shadow cascades -> scene (4x MSAA HDR) -> composite.
import { Clouds } from "./clouds";
import { Precip } from "./precip";
import { SEASON_KEYS, SEASON_PX, type Season } from "./season";
import { NIGHT_MAP, type NightLights } from "./night";
import { lightFor } from "./light";
import { Flash, WEATHER, Weather, active, highSun, lightning, meanSun } from "./weather";
import { mat4 } from "wgpu-matrix";
import { Atmosphere } from "./atmosphere";
import { Camera, V3, cross, dot, norm } from "./camera";
import { DEPTH_FORMAT, FRAME_FLOATS, FrameData, HDR_FORMAT, MSAA, SHADOW_SIZE, frameLayout, packFrame } from "./frame";
import { GPU, shader } from "./gpu";
import frameWGSL from "./shaders/frame.wgsl?raw";
import atmoCommon from "./shaders/atmo_common.wgsl?raw";
import compositeWGSL from "./shaders/composite.wgsl?raw";
import upscaleWGSL from "./shaders/upscale.wgsl?raw";

export interface Drawable {
  /** compute work before any pass (culling); cascades: camera-relative shadow view-projections */
  prepare?(enc: GPUCommandEncoder, ctx: FrameContext): void;
  draw(pass: GPURenderPassEncoder, frameGroup: GPUBindGroup, mode: "main" | "shadow", cascade: number): void;
  /** drawn after the scene into the emissive target, depth-tested, no depth write: additive light (flames, lights; alpha 0) and
   *  hairlines (power wires), whose alpha hides that share of what is behind, sky and clouds included */
  drawEmissive?(pass: GPURenderPassEncoder, frameGroup: GPUBindGroup): void;
  /** the jet and its cockpit: drawn at the window's full size when the world is drawn smaller; its light that must stay sharp
   *  (canopy glass, HUD) then goes here and not into drawEmissive. `layered` says which it is this frame */
  drawNear?(pass: GPURenderPassEncoder, frameGroup: GPUBindGroup): void;
  layered?: boolean;
  /** drawNear: the eye is inside */
  inside?: boolean;
  /** view-depth range [near, far] (along the camera's forward) of everything this drawable showed last frame,
   *  conservative; lets the first shadow cascade fit what is in view rather than a fixed slice (6B.0) */
  viewDepth?: [number, number];
  /** the one big caster that moves (the jet), world m: the shadow maps it falls in are kept up with it */
  mover?: V3;
}

export interface FrameContext {
  cam: Camera;
  /** animation time, s (frozen in captures) */
  time: number;
  viewProj: Float32Array;
  shadowVP: Float32Array[];
  cascadeSplits: number[];
  groundZ: number;
  /** cascades re-rendered this frame (the far ones refresh less often) */
  cascadeUpdate: boolean[];
  cascadeTexel: number[];
  /** the scene is drawn at this share of the window's size (each way) */
  scale: number;
  /** radians a pixel of the window covers */
  pxRad: number;
  ts?: (label: string) => GPURenderPassTimestampWrites | undefined;
  sunDir: V3;
  frameGroup: GPUBindGroup;
  /** how bare the broadleaf trees stand, 0-1 (season.ts) */
  bare?: number;
}

export interface Settings {
  exposure: number;
  haze: number;
  sunDir: V3;
  shadows: boolean;
  renderScale: number;
  /** share of that size (each way) the scene is drawn at and then brought up from: "auto" holds the frame rate (WORKPLAN 21) */
  detail?: number | "auto";
  /** clouds, rain, wind (src/weather.ts); absent: a clear sky */
  weather?: Weather;
  /** screen pixels per cloud ray, each way: 2 unless set (1 on a stronger machine); storms, the costliest, take a quarter more */
  cloudScale?: number;
  /** where the moon stands (default: south-east, 38 degrees up) */
  moonDir?: V3;
  /** ground elevation the cloud layer stands over, m (cumulus forms ~1300 m over the ground, a mile up in Denver too) */
  cloudGround?: number;
  /** how the ground under the camera slopes, east and north (splashes) */
  groundSlope?: [number, number];
  /** fixed drawing-buffer size in pixels (repeatable captures); default: the canvas's CSS size x renderScale */
  size?: [number, number];
}

/** Automatic size: the scene is drawn as large as the GPU can do in time. Sizes go in steps, changed seldom: down as soon as a
 *  third of a second runs late, up only after four calm seconds with room to spare, longer each time that turned out wrong. */
class Pace {
  static readonly STEPS = [1, 0.92, 0.85, 0.77, 0.7, 0.64, 0.58];
  private at = 2; private since = 0; private lastUp = -1e9; private calm = 4000; private spans: number[] = [];
  /** GPU ms a frame may take: what a 60 Hz frame leaves beside the browser's own work */
  static readonly BUDGET = 12.5;
  busy(ms: number) { if (ms > 0 && ms < 200) this.spans.push(ms); if (this.spans.length > 20) this.spans.shift(); }
  next(now: number): number {
    const S = Pace.STEPS, n = this.spans.length;
    if (n >= 8 && now - this.since > 350) {
      const ms = [...this.spans].sort((a, b) => a - b)[n >> 1], r = S[this.at];
      // about a third of a frame does not shrink with its size
      const at = (q: number) => ms * (0.35 + 0.65 * (q * q) / (r * r));
      let k = this.at;
      if (ms > Pace.BUDGET * 1.06) { while (k < S.length - 1 && at(S[k]) > Pace.BUDGET) k++; if (now - this.lastUp < 3000) this.calm = Math.min(30000, this.calm * 2); }
      else if (k > 0 && now - this.since > this.calm && at(S[k - 1]) < Pace.BUDGET * 0.92) { k--; this.lastUp = now; }
      if (k !== this.at) { this.at = k; this.since = now; this.spans = []; }
    }
    return S[this.at];
  }
}

export class Renderer {
  device: GPUDevice;
  frameLayout: GPUBindGroupLayout;
  atmo: Atmosphere;
  drawables: Drawable[] = [];
  readonly frameBuf: GPUBuffer;
  private shadowBufs: GPUBuffer[];
  private shadowTex: GPUTexture;
  mainGroup!: GPUBindGroup;
  private shadowGroups: GPUBindGroup[] = [];
  private color?: GPUTexture;
  private resolve?: GPUTexture;
  private depth?: GPUTexture;
  private emis?: GPUTexture;
  private emisResolve?: GPUTexture;
  private clouds!: Clouds;
  readonly precip: Precip;
  /** lights after dark (night.ts); setNight */
  night?: NightLights;
  readonly lampMap: GPUTexture;
  readonly seasonMap: GPUTexture;
  season?: Season;
  /** the jet's landing light: place, strength, direction (flight.ts) */
  readonly landing = new Float32Array(8);
  /** the lightning of the last frame (sound, checks) */
  flash?: Flash;
  private lastCam?: V3;
  private camVel: V3 = [0, 0, 0];
  private compPipe: GPURenderPipeline;
  private compGroup: GPUBindGroup[] = [];
  private meterPipe: GPUComputePipeline;
  private meterGroup: GPUBindGroup[] = [];
  /** metering state (composite.wgsl meter()): metered luminance, exposure gain, pixels metered, adapt rate */
  readonly meterBuf: GPUBuffer;
  private size = [0, 0];
  /** the scene's size as a share of the canvas's, in use now */
  sceneScale = 1;
  private pace = new Pace();
  private easu: GPURenderPipeline;
  private small: GPURenderPipeline;
  private final: GPURenderPipeline;
  private mask: GPURenderPipeline;
  private sharp: GPUBuffer;                // composite.wgsl fsFinal: sharpness, eye in the cockpit
  private low?: GPUTexture;
  private full?: GPUTexture;
  private near: GPUTexture[] = [];        // light and depth at 4 samples, light resolved
  private upGroups: GPUBindGroup[] = [];
  private time = 0;
  /** when set, animation time (wind, water) stays at this value: repeatable captures */
  frozenTime: number | null = null;
  lastSplits = [0, 0, 0];
  private frameEntries!: (buf: GPUBuffer, sh: GPUTexture) => GPUBindGroupEntry[];
  private dummyShadow!: GPUTexture;
  private offsetFrames: { offset: [number, number]; bufs: GPUBuffer[]; main: GPUBindGroup; shadow: GPUBindGroup[] }[] = [];

  /** Frame bind groups for content authored in a local frame whose origin sits at `offset` in the world:
   *  identical to the main frame except camPos is shifted, so camera-relative shaders need no changes. */
  offsetFrame(offset: [number, number]) {
    const d = this.device;
    const bufs = [0, 1, 2, 3].map(() => d.createBuffer({ size: FRAME_FLOATS * 4, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST }));
    const f = {
      offset, bufs,
      main: d.createBindGroup({ layout: this.frameLayout, entries: this.frameEntries(bufs[0], this.shadowTex) }),
      shadow: bufs.slice(1).map((b) => d.createBindGroup({ layout: this.frameLayout, entries: this.frameEntries(b, this.dummyShadow) })),
    };
    this.offsetFrames.push(f);
    return f;
  }

  constructor(private gpu: GPU) {
    const d = (this.device = gpu.device);
    this.frameLayout = frameLayout(d);
    this.frameBuf = d.createBuffer({ size: FRAME_FLOATS * 4, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.shadowBufs = [0, 1, 2].map(() => d.createBuffer({ size: FRAME_FLOATS * 4, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST }));
    this.atmo = new Atmosphere(d, this.frameBuf);
    this.clouds = new Clouds(d, this.frameBuf, this.atmo);
    this.precip = new Precip(d, this.frameLayout);
    this.lampMap = d.createTexture({ size: [NIGHT_MAP.size, NIGHT_MAP.size, NIGHT_MAP.layers], format: "rgba16float", label: "lamp maps", usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING });
    this.seasonMap = d.createTexture({ size: [SEASON_PX, SEASON_PX, SEASON_KEYS.length], format: "rgba8unorm", label: "season map", usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
    this.clouds.glow = d.createTexture({ size: [1, 1], format: "rgba8unorm", usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
    this.shadowTex = d.createTexture({
      size: [SHADOW_SIZE, SHADOW_SIZE, 3], format: DEPTH_FORMAT, label: "shadow cascades",
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
    });
    const dummyShadow = d.createTexture({ size: [1, 1, 1], format: DEPTH_FORMAT, usage: GPUTextureUsage.TEXTURE_BINDING });
    const cmp = d.createSampler({ compare: "less-equal", minFilter: "linear", magFilter: "linear" });
    const lin = this.atmo.sampler;
    const entries = this.frameEntries = (buf: GPUBuffer, sh: GPUTexture): GPUBindGroupEntry[] => [
      { binding: 0, resource: { buffer: buf } },
      { binding: 1, resource: sh.createView({ dimension: "2d-array" }) },
      { binding: 2, resource: cmp },
      { binding: 3, resource: this.atmo.trans.createView() },
      { binding: 4, resource: lin },
      { binding: 5, resource: { buffer: this.atmo.atmoBuf } },
      { binding: 6, resource: this.atmo.sky.createView() },
      { binding: 7, resource: this.clouds.shadowTex.createView() },
      { binding: 8, resource: this.clouds.rep },
      { binding: 9, resource: this.lampMap.createView({ dimension: "2d-array" }) },
      { binding: 10, resource: this.seasonMap.createView({ dimension: "2d-array" }) },
    ];
    this.mainGroup = d.createBindGroup({ layout: this.frameLayout, entries: entries(this.frameBuf, this.shadowTex) });
    this.shadowGroups = this.shadowBufs.map((b) => d.createBindGroup({ layout: this.frameLayout, entries: entries(b, dummyShadow) }));
    this.dummyShadow = dummyShadow;
    const mod = shader(d, frameWGSL + atmoCommon + compositeWGSL, "composite.wgsl");
    this.compPipe = d.createRenderPipeline({
      layout: "auto", label: "composite",
      vertex: { module: mod, entryPoint: "vs" },
      fragment: { module: mod, entryPoint: "fs", targets: [{ format: gpu.canvasFormat }] },
    });
    const up = shader(d, upscaleWGSL, "upscale.wgsl");
    const upPipe = (entryPoint: string) => d.createRenderPipeline({ layout: "auto", label: entryPoint, vertex: { module: up, entryPoint: "vs" }, fragment: { module: up, entryPoint, targets: [{ format: HDR_FORMAT }] } });
    this.easu = upPipe("easu");
    const compPipe = (entryPoint: string, format: GPUTextureFormat, extra = {}) => d.createRenderPipeline({ layout: "auto", label: entryPoint, vertex: { module: mod, entryPoint: "vs" }, fragment: { module: mod, entryPoint, targets: [{ format }] }, ...extra });
    this.small = compPipe("fsSmall", HDR_FORMAT);
    this.final = compPipe("fsFinal", gpu.canvasFormat);
    this.mask = compPipe("fsMask", HDR_FORMAT, { depthStencil: { format: DEPTH_FORMAT, depthWriteEnabled: true, depthCompare: "always" }, multisample: { count: MSAA } });
    this.sharp = d.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.meterPipe = d.createComputePipeline({ layout: "auto", label: "meter", compute: { module: mod, entryPoint: "meter" } });
    this.meterBuf = d.createBuffer({ label: "meter", size: 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });
  }

  /** The metering state, for checks: { lum, gain, n }. */
  async readMeter(): Promise<{ lum: number; gain: number; n: number }> {
    const rb = this.device.createBuffer({ size: 16, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const enc = this.device.createCommandEncoder();
    enc.copyBufferToBuffer(this.meterBuf, 0, rb, 0, 16);
    this.device.queue.submit([enc.finish()]);
    await rb.mapAsync(GPUMapMode.READ);
    const a = new Float32Array(rb.getMappedRange().slice(0));
    rb.destroy();
    return { lum: a[0], gain: a[1], n: a[2] };
  }

  setNight(n: NightLights) {
    this.night = n;
    n.onGlow = () => { this.clouds.glow = n.glow; this.atmo.setGlow(n.glow); this.size = [0, 0]; };     // the next frame binds it
  }

  /** what drawing below the window's size needs: the finished small picture, the same brought up, and the jet's own layer */
  private upTargets(w: number, h: number, W: number, H: number) {
    if (w === W && h === H) { for (const t of [this.low, this.full, ...this.near]) t?.destroy(); this.low = this.full = undefined; this.near = []; return; }
    const d = this.device, usage = GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING, format = HDR_FORMAT;
    if (this.low?.width !== w || this.low.height !== h) { this.low?.destroy(); this.low = d.createTexture({ size: [w, h], format, usage, label: "small picture" }); this.upGroups = []; }
    if (this.full?.width !== W || this.full.height !== H) {
      for (const t of [this.full, ...this.near]) t?.destroy();
      this.full = d.createTexture({ size: [W, H], format, usage, label: "upscaled" });
      this.near = [
        d.createTexture({ size: [W, H], format, sampleCount: MSAA, usage: GPUTextureUsage.RENDER_ATTACHMENT, label: "jet layer" }),
        d.createTexture({ size: [W, H], format: DEPTH_FORMAT, sampleCount: MSAA, usage, label: "jet layer depth" }),
        d.createTexture({ size: [W, H], format, usage, label: "jet layer resolved" })];
      this.upGroups = [];
    }
  }
  /** (after ensureTargets: they read its textures too) */
  private bindUp() {
    if (this.upGroups.length) return;
    const d = this.device, group = (p: GPURenderPipeline, e: [number, GPUBindingResource][]) => d.createBindGroup({ layout: p.getBindGroupLayout(0), entries: e.map(([binding, resource]) => ({ binding, resource })) });
    const frame = { buffer: this.frameBuf }, layer = this.near[2].createView(), z = this.near[1].createView();
    this.upGroups = [
      group(this.easu, [[0, this.low!.createView()]]),
      group(this.final, [[0, frame], [2, this.depth!.createView()], [5, this.atmo.trans.createView()], [6, this.atmo.sampler], [8, this.emisResolve!.createView()], [9, { buffer: this.meterBuf }],
        [13, this.full!.createView()], [14, layer], [15, z], [16, { buffer: this.sharp }]]),
      group(this.mask, [[0, frame], [14, layer], [15, z]])];
  }

  private ensureTargets(w: number, h: number, cloudScale: number) {
    if (this.size[0] === w && this.size[1] === h && this.clouds.scale === cloudScale) return;
    this.clouds.scale = cloudScale;
    this.size = [w, h];
    for (const t of [this.color, this.resolve, this.depth, this.emis, this.emisResolve]) t?.destroy();
    const d = this.device;
    this.color = d.createTexture({ size: [w, h], format: HDR_FORMAT, sampleCount: MSAA, usage: GPUTextureUsage.RENDER_ATTACHMENT });
    this.resolve = d.createTexture({ size: [w, h], format: HDR_FORMAT, usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING });
    this.depth = d.createTexture({ size: [w, h], format: DEPTH_FORMAT, sampleCount: MSAA, usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING });
    this.emis = d.createTexture({ size: [w, h], format: HDR_FORMAT, sampleCount: MSAA, usage: GPUTextureUsage.RENDER_ATTACHMENT });
    this.emisResolve = d.createTexture({ size: [w, h], format: HDR_FORMAT, usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING });
    this.clouds.resize(w, h, this.depth);
    this.upGroups = [];
    this.compGroup = [0, 1].map((k) => d.createBindGroup({
      layout: (this.low ? this.small : this.compPipe).getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.frameBuf } },
        { binding: 1, resource: this.resolve!.createView() },
        { binding: 2, resource: this.depth!.createView() },
        { binding: 3, resource: this.atmo.sky.createView() },
        { binding: 4, resource: this.atmo.ap.createView() },
        { binding: 5, resource: this.atmo.trans.createView() },
        { binding: 6, resource: this.atmo.sampler },
        { binding: 7, resource: this.atmo.apT.createView() },
        { binding: 8, resource: this.emisResolve!.createView() },
        { binding: 9, resource: { buffer: this.meterBuf } },
        { binding: 10, resource: this.clouds.colour[k].createView() },
        { binding: 11, resource: this.clouds.dist[k].createView() },
        { binding: 12, resource: { buffer: this.atmo.atmoBuf } },
      ],
    }));
    this.meterGroup = [0, 1].map((k) => d.createBindGroup({
      layout: this.meterPipe.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.frameBuf } },
        { binding: 1, resource: this.resolve!.createView() },
        { binding: 2, resource: this.depth!.createView() },
        { binding: 4, resource: this.atmo.ap.createView() },
        { binding: 6, resource: this.atmo.sampler },
        { binding: 7, resource: this.atmo.apT.createView() },
        { binding: 9, resource: { buffer: this.meterBuf } },
        { binding: 10, resource: this.clouds.colour[k].createView() },
      ],
    }));
  }

  /** Sun-aligned orthographic light frames covering three slices of the view frustum. Cascade 0 refits every
   *  frame near the ground, cascade 1 every 2nd and cascade 2 every 4th (staggered); a stale frame stays valid because the
   *  matrix is rebuilt for the current camera position (input is camera-relative). */
  private lightFrames: { centre: V3; eye: V3; R: number; range: number; tx: number }[] = [];
  private cascadeKey = "";
  private frameNo = 0;
  spareShadows = true;   // A/B
  private fitFwd: V3[] = [];
  private cascades(cam: Camera, sun: V3, splits: number[], near0: number, high: boolean, busy: (near: number, far: number) => boolean): { vp: Float32Array[]; texel: number[]; update: boolean[] } {
    const fwd = norm([-sun[0], -sun[1], -sun[2]]);
    const upRef: V3 = Math.abs(fwd[2]) > 0.99 ? [0, 1, 0] : [0, 0, 1];
    const right = norm(cross(fwd, upRef));
    const up = cross(right, fwd);
    const tanY = Math.tan(cam.fovY / 2), tanX = tanY * cam.aspect;
    const f = cam.forward, r = cam.right, u = cam.up;
    const key = [...splits, near0, ...sun, cam.fovY, cam.aspect].map((v) => v.toFixed(4)).join(",");
    const all = key !== this.cascadeKey || this.lightFrames.length !== 3;
    this.cascadeKey = key;
    const n = this.frameNo++;
    // what stands still keeps its shadow in a map some frames old, so one map is drawn a frame: cascade 0 every 2nd, 1 and 2 on
    // the frames between, half as often again when the jet's shadow on the ground is not in them. With it in cascade 0 near the
    // ground, that map is drawn every frame (the jet shades itself from its own map; the refit below follows the view)
    const spare = this.spareShadows, b0 = !spare || !high && busy(near0, splits[0]), b1 = !spare || busy(splits[0], splits[1]), b2 = !spare || busy(splits[1], splits[2]);
    const update = !b0 ? [all || n % 2 === 0, all || n % (b1 ? 4 : 8) === 1, all || n % (b2 ? 4 : 8) === 3] : [true, all || n % (b1 ? 2 : 4) === 0, all || n % (b2 ? 4 : 8) === 1];
    let near = near0;
    splits.forEach((far, k) => {
      const old = this.lightFrames[k];
      // also refit when the view turned or moved far enough that the stale slice may not cover the frustum
      if (!update[k] && old) {
        const ff = this.fitFwd[k];
        const camW: V3 = [cam.pos[0] + f[0] * (near + far) / 2, cam.pos[1] + f[1] * (near + far) / 2, cam.pos[2] + f[2] * (near + far) / 2];
        const moved = Math.hypot(camW[0] - old.centre[0], camW[1] - old.centre[1], camW[2] - old.centre[2]);
        if (dot(ff, f) < 0.995 || moved > old.R * 0.08) update[k] = true;
      }
      if (update[k]) {
        // bounding sphere of the frustum slice (stable radius => no shimmer)
        const mid = (near + far) / 2;
        const cRel: V3 = [f[0] * mid, f[1] * mid, f[2] * mid];
        let R = 0;
        for (const dd of [near, far]) for (const sx of [-1, 1]) for (const sy of [-1, 1]) {
          const c = [0, 1, 2].map((i) => f[i] * dd + r[i] * sx * tanX * dd + u[i] * sy * tanY * dd);
          R = Math.max(R, Math.hypot(c[0] - cRel[0], c[1] - cRel[1], c[2] - cRel[2]));
        }
        R = Math.ceil(R);
        const tx = (2 * R) / SHADOW_SIZE;
        // snap the centre to the shadow texel grid in world space
        const cW: V3 = [cRel[0] + cam.pos[0], cRel[1] + cam.pos[1], cRel[2] + cam.pos[2]];
        const lx = dot(cW, right), ly = dot(cW, up);
        const sx = Math.round(lx / tx) * tx - lx, sy = Math.round(ly / tx) * tx - ly;
        const centre: V3 = [cW[0] + right[0] * sx + up[0] * sy, cW[1] + right[1] * sx + up[1] * sy, cW[2] + right[2] * sx + up[2] * sy];
        const L = R + 6000; // reach casters up-sun of the slice
        const eye: V3 = [centre[0] - fwd[0] * L, centre[1] - fwd[1] * L, centre[2] - fwd[2] * L];
        this.lightFrames[k] = { centre, eye, R, range: L + R, tx };
        this.fitFwd[k] = [...f] as V3;
      }
      near = far;
    });
    // light coords of p_rel: (dot(p_rel + cam - centre, right)/R, ..., dot(p_rel + cam - eye, fwd)/range)
    const cc = cam.pos;
    const vp = this.lightFrames.map(({ centre, eye, R, range }) => {
      const m = new Float32Array(16);
      const row = (axis: V3, origin: V3, sc: number, k: number) => {
        m[0 + k] = axis[0] * sc; m[4 + k] = axis[1] * sc; m[8 + k] = axis[2] * sc;
        m[12 + k] = (dot(cc, axis) - dot(origin, axis)) * sc;
      };
      row(right, centre, 1 / R, 0);
      row(up, centre, 1 / R, 1);
      row(fwd, eye, 1 / range, 2);
      m[15] = 1;
      return m;
    });
    return { vp, texel: this.lightFrames.map((l) => l.tx), update };
  }

  // ---- GPU timing (timestamp-query): begin/end writes on each pass, read back asynchronously
  gpuTimes: Record<string, number> = {};
  /** flight test: each measured frame's passes, ms */
  onGpu?: (raw: Record<string, number>) => void;
  private tsSet?: GPUQuerySet;
  private tsResolve?: GPUBuffer;
  private tsRead?: GPUBuffer;
  private tsBusy = false;
  private tsLabels: string[] = [];
  ts = (label: string): GPURenderPassTimestampWrites | undefined => {
    if (!this.gpu.features.has("timestamp-query") || this.tsLabels.length >= 16) return undefined;
    if (!this.tsSet) {
      this.tsSet = this.device.createQuerySet({ type: "timestamp", count: 32 });
      this.tsResolve = this.device.createBuffer({ size: 256, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
      this.tsRead = this.device.createBuffer({ size: 256, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    }
    const i = this.tsLabels.length * 2;
    this.tsLabels.push(label);
    return { querySet: this.tsSet, beginningOfPassWriteIndex: i, endOfPassWriteIndex: i + 1 };
  };
  private resolveTimes(enc: GPUCommandEncoder): (() => void) | undefined {
    const n = this.tsLabels.length * 2;
    if (!this.tsSet || n === 0 || this.tsBusy) return;
    enc.resolveQuerySet(this.tsSet, 0, n, this.tsResolve!, 0);
    enc.copyBufferToBuffer(this.tsResolve!, 0, this.tsRead!, 0, n * 8);
    const labels = [...this.tsLabels];
    this.tsBusy = true;
    return () => this.tsRead!.mapAsync(GPUMapMode.READ).then(() => {
      const t = new BigUint64Array(this.tsRead!.getMappedRange().slice(0, n * 8));
      this.tsRead!.unmap();
      const k = 0.1;   // exponential smoothing
      let sum = 0;
      {
        // one frame as it was: every pass, and first begin to last end (passes overlap on this GPU, their sum is not the frame)
        let b0 = t[0], e0 = t[1];
        const raw: Record<string, number> = {};
        labels.forEach((l, j) => { const b = t[2 * j], e = t[2 * j + 1]; if (b < b0) b0 = b; if (e > e0) e0 = e; raw[l] = Number(e - b) / 1e6; });
        raw.span = Number(e0 - b0) / 1e6;
        this.onGpu?.(raw); this.pace.busy(raw.span);
      }
      labels.forEach((l, j) => {
        const ms = Math.max(0, Number(t[2 * j + 1] - t[2 * j]) / 1e6);
        sum += ms;
        this.gpuTimes[l] = (this.gpuTimes[l] ?? ms) * (1 - k) + ms * k;
      });
      this.gpuTimes.total = (this.gpuTimes.total ?? sum) * (1 - k) + sum * k;
      this.tsBusy = false;
    });
  }

  render(cam: Camera, set: Settings, groundZ: number, dt: number) {
    // the sun, or at night the moon, is the one light everything below works with
    const lt = lightFor(set.sunDir, set.moonDir ?? [0.682, -0.394, 0.616]), wt = set.weather ?? WEATHER.clear;
    const air = this.season?.air(set.cloudGround ?? 0);
    const s = { ...set, sunDir: lt.dir, haze: (air ? air.haze * set.haze / 8 : set.haze) * wt.haze };
    const canvas = this.gpu.context.canvas as HTMLCanvasElement;
    const W = s.size ? s.size[0] : Math.max(1, Math.floor(canvas.clientWidth * s.renderScale));
    const H = s.size ? s.size[1] : Math.max(1, Math.floor(canvas.clientHeight * s.renderScale));
    if (canvas.width !== W || canvas.height !== H) { canvas.width = W; canvas.height = H; }
    // a capture (fixed size) is drawn whole unless it asks otherwise
    const want = s.detail ?? 1;
    this.sceneScale = want === "auto" ? (s.size ? 1 : this.pace.next(performance.now())) : want;
    const w = Math.max(1, Math.round(W * this.sceneScale)), h = Math.max(1, Math.round(H * this.sceneScale));
    this.upTargets(w, h, W, H);
    this.ensureTargets(w, h, (s.cloudScale ?? 2) * ((s.weather?.storm ?? 0) > 0.3 ? 1.25 : 1));
    this.time = this.frozenTime ?? this.time + dt;
    cam.aspect = w / h;
    const vp = cam.viewProj();
    const inv = mat4.inverse(vp) as Float32Array;

    // cascade splits scale with height above ground (powers of two, so they rarely change)
    const agl = Math.max(cam.pos[2] - groundZ, 30);
    const q = 2 ** Math.round(Math.log2(agl));
    const splits = [Math.max(120, q * 1.5), Math.max(500, q * 5), Math.min(16000, Math.max(2500, q * 18))];
    // looking down from altitude the ground in view spans a few hundred metres of depth, far short of the first
    // slice: fit cascade 0 to it (the world's depth range from last frame), on a 1.1x ladder so it rarely moves.
    // From 1500 m the slice was 0-3 km, 2 m texels, and no crown cast a shadow of its own (6B.0, Boulder)
    let near0 = cam.near;
    let vd: [number, number] | undefined;
    for (const d of this.drawables) if (d.viewDepth) vd = vd ? [Math.min(vd[0], d.viewDepth[0]), Math.max(vd[1], d.viewDepth[1])] : [...d.viewDepth];
    if (vd && vd[1] > 0) {
      const lad = (v: number, up: boolean) => 1.1 ** (up ? Math.ceil(Math.log(v) / Math.log(1.1)) : Math.floor(Math.log(v) / Math.log(1.1)));
      const far0 = lad(Math.max(vd[1], 60), true);
      if (far0 < splits[0]) {
        splits[0] = far0;
        if (vd[0] > cam.near * 4) near0 = Math.min(lad(vd[0], false), far0 * 0.5);
      }
    }
    this.lastSplits = splits;
    // does the jet's shadow on the ground fall in view between these depths?
    const mv = this.drawables.find((d) => d.mover)?.mover, sz = Math.max(0.05, s.sunDir[2]), drop = mv ? Math.max(0, mv[2] - groundZ) / sz : 0;
    const spot = mv?.map((v, k) => v - s.sunDir[k] * drop - cam.pos[k]);
    const inSlice = (near: number, far: number) => {
      if (!spot) return false;
      const z = dot(spot as V3, cam.forward), t = Math.tan(cam.fovY / 2) * 1.1;
      return z > near * 0.85 - 15 && z < far * 1.1 && Math.abs(dot(spot as V3, cam.right)) < z * t * cam.aspect + 20 && Math.abs(dot(spot as V3, cam.up)) < z * t + 20;
    };
    const { vp: svp, texel, update } = this.cascades(cam, s.sunDir, splits, near0, agl > (wt && wt.storm > 0.5 ? 60 : 300) || set.sunDir[2] < 0 || (!!wt && wt.sheet > 0.9 && wt.cover > 1.1), inSlice);   // (nor does a shadow show under a closed deck)

    const fl = this.flash = lightning(wt, this.time, cam.pos);
    if (this.lastCam && dt > 1e-4) {
      const v = cam.pos.map((p, i) => (p - this.lastCam![i]) / dt) as V3;
      const jump = Math.hypot(...v) > 700;                 // a preset or a capture's next view, not flight
      for (let i = 0; i < 3; i++) this.camVel[i] = jump ? 0 : this.camVel[i] + (v[i] - this.camVel[i]) * 0.5;
    }
    this.lastCam = [...cam.pos] as V3;
    this.precip.update(wt, fl, cam.pos, this.camVel, groundZ, s.groundSlope ?? [0, 0], s.cloudGround ?? 0, dt, this.time, this.frozenTime != null);
    // lamps come on around sunset
    const lamps = this.night?.visible ? Math.min(1, Math.max(0, (0.01 - lt.sun[2]) / 0.05)) : 0;
    if (this.night) this.night.level = lamps;
    const lamp = new Float32Array(24);
    if (this.night) lamp.set(this.night.windows);
    lamp.set(this.landing, 16);
    { const el = Math.asin(lt.sun[2]) * 57.2958, r = (a: number, b: number) => Math.min(1, Math.max(0, (el - a) / (b - a))); lamp[23] = r(-2.5, -5) * r(-12.5, -9); }
    const base: FrameData = {
      viewProj: vp, invViewProj: inv, shadowVP: svp, camPos: cam.pos, time: this.time,
      sunDir: s.sunDir, exposure: s.exposure, camFwd: cam.forward, isShadow: false, camRight: cam.right,
      tanHalfFovY: Math.tan(cam.fovY / 2), camUp: cam.up, aspect: cam.aspect, viewport: [w, h],
      apMaxKm: 150, haze: s.haze, cascadeSplits: [...splits, 0],
      cascadeTexel: [...texel, s.cloudGround ?? 0], treeLod: [0.05, 0.012, 0.0006, 0],
      wx: new Float32Array([wt.base, wt.top, wt.cover, wt.sheet, wt.storm, wt.alto, wt.cirrus, wt.dens, wt.rain, wt.snow, wt.wet, wt.fog,
        fl.glow, fl.x, fl.y, meanSun(wt), wt.wind[0], wt.wind[1], wt.fogH, lamps, ...lt.E, lt.night, ...lt.moon, this.night?.glowHalf ?? 0, ...lt.sun, highSun(wt)]),
      lamp, season: this.season?.uniform() ?? new Float32Array(20),
    };
    if (!s.shadows) base.cascadeSplits = [-2, -1, -0.5, 0];
    const cover = base.cascadeSplits[3] = active(wt) ? 1 : 0;
    this.device.queue.writeBuffer(this.frameBuf, 0, packFrame(base));
    const fwd = norm([-s.sunDir[0], -s.sunDir[1], -s.sunDir[2]]);
    const upRef: V3 = Math.abs(fwd[2]) > 0.99 ? [0, 1, 0] : [0, 0, 1];
    const sr = norm(cross(fwd, upRef));
    for (let k = 0; k < 3; k++) {
      this.device.queue.writeBuffer(this.shadowBufs[k], 0, packFrame({
        ...base, viewProj: svp[k], isShadow: true, camFwd: fwd, camRight: sr, camUp: cross(sr, fwd),
      }));
    }
    for (const o of this.offsetFrames) {
      const cp: V3 = [cam.pos[0] - o.offset[0], cam.pos[1] - o.offset[1], cam.pos[2]];
      this.device.queue.writeBuffer(o.bufs[0], 0, packFrame({ ...base, camPos: cp }));
      for (let k = 0; k < 3; k++) {
        this.device.queue.writeBuffer(o.bufs[k + 1], 0, packFrame({
          ...base, camPos: cp, viewProj: svp[k], isShadow: true, camFwd: fwd, camRight: sr, camUp: cross(sr, fwd),
        }));
      }
    }

    const enc = this.device.createCommandEncoder();
    this.tsLabels = [];
    this.atmo.update(enc, s.haze + 1000 * (air?.fine ?? 0), this.ts("atmosphere"));
    const ctx: FrameContext = { cam, time: this.time, viewProj: vp, shadowVP: svp, cascadeSplits: splits, groundZ, ts: this.ts,
      cascadeUpdate: s.shadows ? update : [false, false, false], cascadeTexel: texel, scale: this.sceneScale, pxRad: 2 * Math.tan(cam.fovY / 2) / H, sunDir: s.sunDir, frameGroup: this.mainGroup, bare: this.season?.bare };
    for (const dr of this.drawables) dr.prepare?.(enc, ctx);
    this.clouds.shadow(enc, wt, s.sunDir);

    if (s.shadows) {
      for (let k = 0; k < 3; k++) {
        if (!update[k]) continue;
        const pass = enc.beginRenderPass({
          label: `shadow ${k}`, colorAttachments: [], timestampWrites: this.ts(`shadow${k}`),
          depthStencilAttachment: {
            view: this.shadowTex.createView({ dimension: "2d", baseArrayLayer: k, arrayLayerCount: 1 }),
            depthClearValue: 1, depthLoadOp: "clear", depthStoreOp: "store",
          },
        });
        for (const dr of this.drawables) dr.draw(pass, this.shadowGroups[k], "shadow", k);
        pass.end();
      }
    }
    if (this.low) {
      this.bindUp();
      let inside = 0;
      const p = enc.beginRenderPass({ label: "jet layer", timestampWrites: this.ts("near"),
        colorAttachments: [{ view: this.near[0].createView(), resolveTarget: this.near[2].createView(), loadOp: "clear", storeOp: "discard", clearValue: [0, 0, 0, 0] }],
        depthStencilAttachment: { view: this.near[1].createView(), depthClearValue: 0, depthLoadOp: "clear", depthStoreOp: "store" } });
      for (const dr of this.drawables) if (dr.drawNear) { dr.draw(p, this.mainGroup, "main", 0); if (dr.inside) inside = 1; }
      for (const dr of this.drawables) dr.drawNear?.(p, this.mainGroup);
      p.end();
      this.device.queue.writeBuffer(this.sharp, 0, new Float32Array([0.5, inside, 0, 0]));
    }
    for (const dr of this.drawables) if (dr.drawNear) dr.layered = !!this.low;
    const pass = enc.beginRenderPass({
      label: "scene", timestampWrites: this.ts("scene"),
      colorAttachments: [{ view: this.color!.createView(), resolveTarget: this.resolve!.createView(), loadOp: "clear", storeOp: "discard", clearValue: [0, 0, 0, 1] }],
      depthStencilAttachment: { view: this.depth!.createView(), depthClearValue: 0, depthLoadOp: "clear", depthStoreOp: "store" },
    });
    if (this.low) { pass.setPipeline(this.mask); pass.setBindGroup(0, this.upGroups[2]); pass.draw(3); }
    for (const dr of this.drawables) if (!this.low || !dr.drawNear) dr.draw(pass, this.mainGroup, "main", 0);
    pass.end();
    // emissive: additive light over the finished scene depth (cleared to black when nothing draws)
    const ep = enc.beginRenderPass({
      label: "emissive",
      colorAttachments: [{ view: this.emis!.createView(), resolveTarget: this.emisResolve!.createView(), loadOp: "clear", storeOp: "discard", clearValue: [0, 0, 0, 0] }],
      depthStencilAttachment: { view: this.depth!.createView(), depthReadOnly: true },
    });
    for (const dr of this.drawables) dr.drawEmissive?.(ep, this.mainGroup);
    this.precip.draw(ep, this.mainGroup);
    ep.end();

    if (cover > 0) this.clouds.march(enc, vp as Float32Array, cam.pos, this.ts("clouds") as GPUComputePassTimestampWrites | undefined);

    // metering: eases over ~0.5 s in flight; a frozen clock (sheets, captures) takes the target at once
    this.device.queue.writeBuffer(this.meterBuf, 12, new Float32Array([this.frozenTime != null ? 1 : 1 - Math.exp(-dt / 0.5)]));
    const mp = enc.beginComputePass({ label: "meter" });
    mp.setPipeline(this.meterPipe);
    mp.setBindGroup(0, this.meterGroup[this.clouds.now]);
    mp.dispatchWorkgroups(1);
    mp.end();
    const cp = enc.beginRenderPass({
      label: "composite", timestampWrites: this.ts("composite"),
      colorAttachments: [{ view: (this.low ?? this.gpu.context.getCurrentTexture()).createView(), loadOp: "clear", storeOp: "store", clearValue: [0, 0, 0, 1] }],
    });
    cp.setPipeline(this.low ? this.small : this.compPipe);
    cp.setBindGroup(0, this.compGroup[this.clouds.now]);
    cp.draw(3);
    cp.end();
    if (this.low) for (const k of [0, 1]) {
      const p = enc.beginRenderPass({ label: k ? "final" : "upscale", timestampWrites: k ? this.ts("upscale") : undefined,
        colorAttachments: [{ view: (k ? this.gpu.context.getCurrentTexture() : this.full!).createView(), loadOp: "clear", storeOp: "store", clearValue: [0, 0, 0, 1] }] });
      p.setPipeline(k ? this.final : this.easu); p.setBindGroup(0, this.upGroups[k]); p.draw(3); p.end();
    }
    const readTimes = this.resolveTimes(enc);
    let readback: GPUBuffer | undefined;
    const pitch = Math.ceil(W * 4 / 256) * 256;
    if (this.captureRequest) {
      const tex = this.gpu.context.getCurrentTexture();
      readback = this.device.createBuffer({ size: pitch * H, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
      enc.copyTextureToBuffer({ texture: tex }, { buffer: readback, bytesPerRow: pitch }, [W, H]);
    }
    this.device.queue.submit([enc.finish()]);
    readTimes?.();
    if (readback && this.captureRequest) {
      const done = this.captureRequest;
      this.captureRequest = undefined;
      const bgra = this.gpu.canvasFormat === "bgra8unorm";
      readback.mapAsync(GPUMapMode.READ).then(() => {
        const src = new Uint8Array(readback!.getMappedRange());
        const px = new Uint8ClampedArray(W * H * 4);
        for (let y = 0; y < H; y++) px.set(src.subarray(y * pitch, y * pitch + W * 4), y * W * 4);
        readback!.destroy();
        if (bgra) for (let i = 0; i < px.length; i += 4) { const t = px[i]; px[i] = px[i + 2]; px[i + 2] = t; }
        done(new ImageData(px, W, H));
      });
    }
  }

  private captureRequest?: (img: ImageData) => void;
  /** Resolves with the next rendered frame. */
  capture(): Promise<ImageData> { return new Promise((r) => (this.captureRequest = r)); }
}
