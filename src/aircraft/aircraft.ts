// The jet as a renderer Drawable: procedural mesh (geometry.ts), per-part transforms driven by the flight
// model each frame, its own tight sun shadow map (centimetre texels, for self-shadowing), the canopy glass in
// a blended pass, and afterburner plumes in the emissive pass.
import { buffer, shader } from "../gpu";
import { DEPTH_FORMAT, HDR_FORMAT, MSAA, SCENE_PRELUDE } from "../frame";
import type { Drawable, FrameContext } from "../renderer";
import { STRIDE, bakeAO, buildF18, type JetMesh } from "./geometry";
import { loadJet } from "./jetfile";
import { ATLAS_H, ATLAS_W, atlasLevels, decalData } from "./markings";
import { PANEL, panelLevels } from "./panels";
import type { F18 } from "../sim/f18";
import jetWGSL from "../shaders/aircraft.wgsl?raw";
import { type Coarse, coarse, drawCoarse } from "./lod";
import { TRAIL_SEG, TipTrails } from "./trails";

const OWN_SHADOW = 2048;
const MAX_PARTS = 64;
import { ident, mmul, partMatrices, type M4 } from "./pose";

export interface JetPose {
  /** ENU world position of the CG (float64) */
  pos: [number, number, number];
  /** body -> NED quaternion (w, x, y, z) */
  quat: [number, number, number, number];
  surf: F18["surf"];
  /** condensation: [LEX vortex, wing sheet, shock collar] 0..1, alpha (rad), vortex burst station (model s) */
  vapor?: Vapor;
}

/** condensation state for the shader (see the condensation section of aircraft.wgsl) */
export interface Vapor {
  /** LEX vortex, wing sheet and vapour-cone strength 0..1 */
  lex: number; wing: number; cone: number;
  /** alpha (rad) and the LEX vortex burst station (model s) */
  alpha: number; burst: number;
  /** supersonic pocket size over the upper / lower airframe 0..1, dew-point spread 0..1, terminal-shock station (model s) */
  pocketU: number; pocketL: number; spread: number; shock: number;
  /** distance the air has travelled past the jet (m), for advecting the condensate texture */
  flow: number;
}

export class Aircraft implements Drawable {
  mesh!: JetMesh;
  pose?: JetPose;
  /** world height of the ground under the jet, and its albedo (concrete ~0.3) */
  groundZ = -1e4;
  /** m/s, for rain running back over the canopy */
  airspeed = 0;
  groundAlbedo = 0.28;
  visible = true;
  /** hide the canopy glass and pilot head when the camera is inside the cockpit */
  cockpitCam = false;
  private vb!: GPUBuffer;
  private ib!: GPUBuffer;
  private partBuf!: GPUBuffer;
  private jetBuf!: GPUBuffer;
  private group!: GPUBindGroup;
  private shadowGroup!: GPUBindGroup;
  /** group-1 layout and bind group (part matrices, jet uniforms, own shadow): shared with the cockpit */
  layout1!: GPUBindGroupLayout;
  get group1() { return this.group; }
  /** extra geometry drawn into the jet's own sun shadow map (the cockpit) */
  ownShadowExtra?: (pass: GPURenderPassEncoder) => void;
  private pipe!: GPURenderPipeline;
  private glassPipe!: GPURenderPipeline;
  private shadowPipe!: GPURenderPipeline;
  private ownPipe!: GPURenderPipeline;
  private flamePipe!: GPURenderPipeline;
  private glassInPipe!: GPURenderPipeline;
  private flameVB!: GPUBuffer;
  private flameN = 0;
  private ownTex!: GPUTexture;
  private ids: Record<string, number> = {};
  private partData = new Float32Array(MAX_PARTS * 20);
  private jetData = new Float32Array(52);
  /** wingtip vortex trails (air-mass simulation; flight.ts advances them) */
  trails = new TipTrails();
  private trailBuf!: GPUBuffer;
  private trailGroup!: GPUBindGroup;
  private trailPipe!: GPURenderPipeline;
  private vaporPipe!: GPURenderPipeline;
  private vaporFullPipe!: GPURenderPipeline;
  private vaporVB!: GPUBuffer;
  private vaporInside = false;
  private decalCount = 0;
  private lods: Coarse[] = [];
  /** the finest detail worth drawing of jet and cockpit, m: a good half pixel at the jet's nearest point from outside, nothing given up from inside */
  detail = 0;
  mover?: [number, number, number];
  /** the same for each shadow cascade: half a texel */
  shadowDetail = [0, 0, 0];
  time = 0;
  /** paint markings (VX-23 scheme); false gives an unbranded jet */
  markings = true;
  /** reflection-line check: [on, stripes per radian, mode 0..4 (see zebra() in aircraft.wgsl)] */
  zebra: [number, number, number] = [0, 12, 0];

  constructor(private device: GPUDevice) {}

  /** mesh source: the Blender master's export (public/aircraft/f18.jet, the default), or the procedural
   *  buildF18 with `procedural: true` (also the fallback if the file is missing or unreadable) */
  async load(frameLayout: GPUBindGroupLayout, opts: { aim9?: boolean; tank?: boolean; procedural?: boolean } = {}) {
    const d = this.device;
    const t0 = performance.now();
    let src = "procedural";
    if (!opts.procedural) {
      try { this.mesh = await loadJet(`${import.meta.env.BASE_URL}aircraft/f18.jet`); src = "aircraft/f18.jet"; }
      catch (e) { console.warn("f18.jet not loaded, building the procedural jet:", e); }
    }
    if (src === "procedural") this.mesh = buildF18(opts);
    const t1 = performance.now();
    bakeAO(this.mesh);
    const t2 = performance.now();
    console.log(`F/A-18 mesh (${src}): ${this.mesh.vertices.length / STRIDE} verts, ${this.mesh.indices.length / 3} tris, ${this.mesh.parts.length} parts; load ${(t1 - t0).toFixed(0)} ms, AO ${(t2 - t1).toFixed(0)} ms`);
    this.mesh.parts.forEach((p, k) => (this.ids[p.name] = k));
    this.vb = buffer(d, this.mesh.vertices, GPUBufferUsage.VERTEX);
    this.ib = buffer(d, this.mesh.indices, GPUBufferUsage.INDEX);
    this.lods = coarse(d, this.mesh.vertices, this.mesh.indices, this.mesh.glassStart, [0.01, 0.02, 0.06]);
    this.partBuf = d.createBuffer({ size: this.partData.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    this.jetBuf = d.createBuffer({ size: this.jetData.byteLength, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.ownTex = d.createTexture({ size: [OWN_SHADOW, OWN_SHADOW], format: DEPTH_FORMAT, usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING, label: "jet shadow" });
    const dummy = d.createTexture({ size: [1, 1], format: DEPTH_FORMAT, usage: GPUTextureUsage.TEXTURE_BINDING });

    // paint markings: atlas with mips, drawn on a canvas at load, plus the decal list
    const levels = atlasLevels();
    const atlas = d.createTexture({ size: [ATLAS_W, ATLAS_H], format: "rgba8unorm", mipLevelCount: levels.length, label: "markings",
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT });
    levels.forEach((c, k) => d.queue.copyExternalImageToTexture({ source: c }, { texture: atlas, mipLevel: k }, [c.width, c.height]));
    // panel map (seams, fasteners, panel tones; src/aircraft/panels.ts): tri-planar in the shader
    const plev = panelLevels();
    const panelTex = d.createTexture({ size: [PANEL.N, PANEL.N], format: "rgba8unorm", mipLevelCount: plev.length, label: "panels",
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT });
    plev.forEach((c, k) => d.queue.copyExternalImageToTexture({ source: c }, { texture: panelTex, mipLevel: k }, [c.width, c.height]));
    const dec = decalData();
    this.decalCount = dec.count;
    const decalBuf = buffer(d, dec.data, GPUBufferUsage.UNIFORM);
    const smp = d.createSampler({ magFilter: "linear", minFilter: "linear", mipmapFilter: "linear", maxAnisotropy: 8 });

    const mod = shader(d, SCENE_PRELUDE + jetWGSL, "aircraft.wgsl");
    const l1 = d.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: "read-only-storage" } },
        { binding: 1, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: "uniform" } },
        { binding: 2, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: "depth" } },
        { binding: 3, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: "float" } },
        { binding: 4, visibility: GPUShaderStage.FRAGMENT, sampler: { type: "filtering" } },
        { binding: 5, visibility: GPUShaderStage.FRAGMENT, buffer: { type: "uniform" } },
        { binding: 6, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: "float" } },
      ],
    });
    const mk = (tex: GPUTexture) => d.createBindGroup({ layout: l1, entries: [
      { binding: 0, resource: { buffer: this.partBuf } }, { binding: 1, resource: { buffer: this.jetBuf } }, { binding: 2, resource: tex.createView() },
      { binding: 3, resource: atlas.createView() }, { binding: 4, resource: smp }, { binding: 5, resource: { buffer: decalBuf } },
      { binding: 6, resource: panelTex.createView() },
    ] });
    this.layout1 = l1;
    this.group = mk(this.ownTex);
    this.shadowGroup = mk(dummy);
    const layout = d.createPipelineLayout({ bindGroupLayouts: [frameLayout, l1] });
    const vbufs: GPUVertexBufferLayout[] = [{
      arrayStride: STRIDE * 4, attributes: [
        { shaderLocation: 0, offset: 0, format: "float32x3" }, { shaderLocation: 1, offset: 12, format: "float32x3" },
        { shaderLocation: 2, offset: 24, format: "float32x2" }, { shaderLocation: 3, offset: 32, format: "float32x4" },
        { shaderLocation: 4, offset: 48, format: "float32x2" },
      ],
    }];
    this.pipe = d.createRenderPipeline({
      layout, label: "jet",
      vertex: { module: mod, entryPoint: "vs", buffers: vbufs },
      fragment: { module: mod, entryPoint: "fs", targets: [{ format: HDR_FORMAT }] },
      primitive: { topology: "triangle-list", cullMode: "back", frontFace: "ccw" },
      depthStencil: { format: DEPTH_FORMAT, depthWriteEnabled: true, depthCompare: "greater" },
      multisample: { count: MSAA },
    });
    this.glassPipe = d.createRenderPipeline({
      layout, label: "jet glass",
      vertex: { module: mod, entryPoint: "vs", buffers: vbufs },
      fragment: { module: mod, entryPoint: "fsGlass", targets: [{ format: HDR_FORMAT, blend: {
        color: { srcFactor: "one", dstFactor: "one-minus-src-alpha", operation: "add" },
        alpha: { srcFactor: "one", dstFactor: "one-minus-src-alpha", operation: "add" },
      } }] },
      primitive: { topology: "triangle-list", cullMode: "none" },
      depthStencil: { format: DEPTH_FORMAT, depthWriteEnabled: true, depthCompare: "greater" },
      multisample: { count: MSAA },
    });
    // canopy from inside: additive layer in the emissive pass (no depth write, so the sky still composites)
    this.glassInPipe = d.createRenderPipeline({
      layout, label: "jet glass inside",
      vertex: { module: mod, entryPoint: "vs", buffers: vbufs },
      fragment: { module: mod, entryPoint: "fsGlassIn", targets: [{ format: HDR_FORMAT, blend: {
        color: { srcFactor: "one", dstFactor: "one", operation: "add" }, alpha: { srcFactor: "one", dstFactor: "one", operation: "add" },
      } }] },
      primitive: { topology: "triangle-list", cullMode: "none" },
      depthStencil: { format: DEPTH_FORMAT, depthWriteEnabled: false, depthCompare: "greater" },
      multisample: { count: MSAA },
    });
    // terrain cascades (the jet's shadow on the ground)
    this.shadowPipe = d.createRenderPipeline({
      layout, label: "jet cascade shadow",
      vertex: { module: mod, entryPoint: "vs", buffers: vbufs },
      primitive: { topology: "triangle-list", cullMode: "none" },
      depthStencil: { format: DEPTH_FORMAT, depthWriteEnabled: true, depthCompare: "less", depthBias: 2, depthBiasSlopeScale: 2 },
    });
    // own tight shadow map
    this.ownPipe = d.createRenderPipeline({
      layout, label: "jet own shadow",
      vertex: { module: mod, entryPoint: "vsOwn", buffers: vbufs },
      primitive: { topology: "triangle-list", cullMode: "none" },
      depthStencil: { format: DEPTH_FORMAT, depthWriteEnabled: true, depthCompare: "less", depthBias: 1, depthBiasSlopeScale: 1.5 },
    });
    // afterburner plume proxies: a box per engine, ray-marched in the fragment shader
    const fv: number[] = [];
    for (const e of [0, 1]) {
      const c = [[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1], [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]];
      const f = [[0, 1, 2, 0, 2, 3], [4, 6, 5, 4, 7, 6], [0, 4, 5, 0, 5, 1], [1, 5, 6, 1, 6, 2], [2, 6, 7, 2, 7, 3], [3, 7, 4, 3, 4, 0]];
      for (const q of f) for (const k of q) fv.push(...c[k], e);
    }
    this.flameVB = buffer(d, new Float32Array(fv), GPUBufferUsage.VERTEX);
    this.flameN = fv.length / 4;
    // condensation: ray-marched inside a body-frame box (front faces only, so each pixel marches once); from
    // inside the box (cockpit) a full-screen triangle instead
    {
      const c = [[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1], [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]];
      const f = [[0, 2, 1, 0, 3, 2], [4, 5, 6, 4, 6, 7], [0, 1, 5, 0, 5, 4], [1, 2, 6, 1, 6, 5], [2, 3, 7, 2, 7, 6], [3, 0, 4, 3, 4, 7]];
      const vv: number[] = [];
      for (const q of f) for (const k of q) vv.push(...c[k]);
      this.vaporVB = buffer(d, new Float32Array(vv), GPUBufferUsage.VERTEX);
    }
    const addBlend: GPUBlendState = {
      color: { srcFactor: "one", dstFactor: "one", operation: "add" }, alpha: { srcFactor: "one", dstFactor: "one", operation: "add" },
    };
    this.vaporPipe = d.createRenderPipeline({
      layout, label: "vapor",
      vertex: { module: mod, entryPoint: "vsVapor", buffers: [{ arrayStride: 12, attributes: [{ shaderLocation: 0, offset: 0, format: "float32x3" }] }] },
      fragment: { module: mod, entryPoint: "fsVapor", targets: [{ format: HDR_FORMAT, blend: addBlend }] },
      // both faces rasterize; the fragment shader keeps only the entry face
      primitive: { topology: "triangle-list", cullMode: "none" },
      depthStencil: { format: DEPTH_FORMAT, depthWriteEnabled: false, depthCompare: "greater" },
      multisample: { count: MSAA },
    });
    {
      this.trailBuf = d.createBuffer({ size: this.trails.data.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST, label: "tip trails" });
      const tl = d.createBindGroupLayout({ entries: [{ binding: 0, visibility: GPUShaderStage.VERTEX, buffer: { type: "read-only-storage" } }] });
      this.trailGroup = d.createBindGroup({ layout: tl, entries: [{ binding: 0, resource: { buffer: this.trailBuf } }] });
      this.trailPipe = d.createRenderPipeline({
        layout: d.createPipelineLayout({ bindGroupLayouts: [frameLayout, l1, tl] }), label: "tip trails",
        vertex: { module: mod, entryPoint: "vsTrail" },
        fragment: { module: mod, entryPoint: "fsTrail", targets: [{ format: HDR_FORMAT, blend: addBlend }] },
        primitive: { topology: "triangle-list", cullMode: "none" },
        depthStencil: { format: DEPTH_FORMAT, depthWriteEnabled: false, depthCompare: "greater" },
        multisample: { count: MSAA },
      });
    }
    this.vaporFullPipe = d.createRenderPipeline({
      layout, label: "vapor (inside)",
      vertex: { module: mod, entryPoint: "vsVaporFull" },
      fragment: { module: mod, entryPoint: "fsVaporFull", targets: [{ format: HDR_FORMAT, blend: addBlend }] },
      primitive: { topology: "triangle-list", cullMode: "none" },
      depthStencil: { format: DEPTH_FORMAT, depthWriteEnabled: false, depthCompare: "greater" },
      multisample: { count: MSAA },
    });
    this.flamePipe = d.createRenderPipeline({
      layout, label: "afterburner",
      vertex: { module: mod, entryPoint: "vsFlame", buffers: [{ arrayStride: 16, attributes: [{ shaderLocation: 0, offset: 0, format: "float32x4" }] }] },
      fragment: { module: mod, entryPoint: "fsFlame", targets: [{ format: HDR_FORMAT, blend: {
        color: { srcFactor: "one", dstFactor: "one", operation: "add" }, alpha: { srcFactor: "one", dstFactor: "one", operation: "add" },
      } }] },
      primitive: { topology: "triangle-list", cullMode: "none" },
      depthStencil: { format: DEPTH_FORMAT, depthWriteEnabled: false, depthCompare: "greater" },
      multisample: { count: MSAA },
    });
  }

  viewDepth?: [number, number];
  /** where the outside lights shine from (details.ts lenses; the nose leg's landing light): body frame, part, kind */
  private static LAMPS: [string, number, number, number, "red" | "green" | "white" | "strobe" | "landing"][] = [
    ["airframe", 3.9, -1.15, -0.36, "red"], ["airframe", 3.9, 1.15, -0.36, "green"], ["foldL", -0.86, -5.7, -0.01, "red"], ["foldR", -0.86, 5.7, -0.01, "green"],
    ["airframe", -5.0, 1.78, -2.66, "white"], ["airframe", -3.85, -1.68, -2.12, "strobe"], ["airframe", -3.85, 1.68, -2.12, "strobe"], ["noseLeg", 4.82, 0, 0.88, "landing"]];
  /** this frame's lights, world positions, and the way the nose points */
  lamps: { p: [number, number, number]; kind: string }[] = [];
  nose: [number, number, number] = [1, 0, 0];
  onLamps?: () => void;
  prepare(enc: GPUCommandEncoder, ctx: FrameContext) {
    const pose = this.pose;
    this.viewDepth = undefined;
    if (!pose || !this.visible) return;
    {
      // the jet's bounding sphere (17 m long, 12 m span; vapour and the cockpit inside it) along the view
      const c = ctx.cam.pos, f = ctx.cam.forward;
      const d = (pose.pos[0] - c[0]) * f[0] + (pose.pos[1] - c[1]) * f[1] + (pose.pos[2] - c[2]) * f[2];
      this.viewDepth = [d - 12, d + 12];
    }
    this.time += 1 / 60;
    // body -> ENU (camera-relative)
    const [w, x, y, z] = pose.quat;
    const R = [   // body -> NED rows
      [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
      [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
      [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ];
    const E = [R[1], R[0], R[2].map((v) => -v)];   // ENU = (east, north, up) rows
    const cam = ctx.cam.pos;
    const obj = ident();
    for (let c = 0; c < 3; c++) for (let r = 0; r < 3; r++) obj[c * 4 + r] = E[r][c];
    obj[12] = pose.pos[0] - cam[0]; obj[13] = pose.pos[1] - cam[1]; obj[14] = pose.pos[2] - cam[2];
    const parts = partMatrices(this.mesh, this.ids, pose.surf);
    const pd = this.partData;
    parts.forEach((m, k) => {
      const f = mmul(obj, m);
      for (let i = 0; i < 16; i++) pd[k * 20 + i] = f[i];
      pd[k * 20 + 16] = 1;
    });
    this.lamps = Aircraft.LAMPS.filter((l) => this.ids[l[0]] != null).map(([part, bx, by, bz, kind]) => {
      const o = this.ids[part] * 20, w = (r: number) => pd[o + r] * bx + pd[o + 4 + r] * by + pd[o + 8 + r] * bz + pd[o + 12 + r] + cam[r];
      return { p: [w(0), w(1), w(2)], kind };
    });
    this.nose = [obj[0], obj[1], obj[2]];
    this.onLamps?.();
    // nozzle flaps: radial scale at the exit (closed at MIL, open at idle and in afterburner)
    for (const [name, e] of [["nozzleL", 0], ["nozzleR", 1]] as const) {
      const k = this.ids[name];
      if (k == null) continue;
      const p = this.mesh.parts[k].pivot;
      // built at the dry-power (MIL) setting, exit d 0.512 m; TP-1638 afterburner exit d 0.715 m = x1.40
      pd.set([1.0 + 0.40 * pose.surf.nozzle[e], p[1], p[2], 1], k * 20 + 16);
    }
    this.device.queue.writeBuffer(this.partBuf, 0, pd);

    // own shadow: orthographic from the sun around the jet (camera-relative)
    const sun = ctx.sunDir;
    const fwd = [-sun[0], -sun[1], -sun[2]];
    const upRef = Math.abs(fwd[2]) > 0.99 ? [0, 1, 0] : [0, 0, 1];
    const rx = [fwd[1] * upRef[2] - fwd[2] * upRef[1], fwd[2] * upRef[0] - fwd[0] * upRef[2], fwd[0] * upRef[1] - fwd[1] * upRef[0]];
    const rl = Math.hypot(rx[0], rx[1], rx[2]);
    const right = rx.map((v) => v / rl);
    const upv = [right[1] * fwd[2] - right[2] * fwd[1], right[2] * fwd[0] - right[0] * fwd[2], right[0] * fwd[1] - right[1] * fwd[0]];
    const Rb = this.mesh.bounds;
    const c = [obj[12], obj[13], obj[14]];
    const lvp = new Float32Array(16);
    const row = (ax: number[], sc: number, k: number, off: number) => {
      lvp[k] = ax[0] * sc; lvp[4 + k] = ax[1] * sc; lvp[8 + k] = ax[2] * sc;
      lvp[12 + k] = -(ax[0] * c[0] + ax[1] * c[1] + ax[2] * c[2]) * sc + off;
    };
    row(right, 1 / Rb, 0, 0); row(upv, 1 / Rb, 1, 0); row(fwd, 0.5 / Rb, 2, 0.5);
    lvp[15] = 1;
    const jd = this.jetData;
    jd.set(lvp, 0);
    jd.set([this.time, pose.surf.ab[0], pose.surf.ab[1], this.cockpitCam ? 1 : 0], 16);
    jd.set([pose.surf.nozzle[0], pose.surf.nozzle[1], pose.surf.rpm[0], pose.surf.rpm[1]], 20);
    jd.set([1 / OWN_SHADOW, Rb, this.ids.nozzleL ?? -1, this.ids.nozzleR ?? -1], 24);
    jd.set([this.groundZ, this.groundAlbedo, c[2], this.airspeed], 28);
    jd.set([this.markings ? this.decalCount : 0, 0, 0, 0], 32);
    jd.set([...this.zebra, 0], 36);
    const vp = pose.vapor;
    jd.set(vp ? [vp.lex, vp.wing, this.cone(vp), vp.alpha] : [0, 0, 0, 0], 40);
    jd.set([vp ? vp.burst : 20, vp ? vp.flow : 0, 0, 0], 44);
    jd.set(vp ? [vp.pocketU, vp.pocketL, vp.spread, vp.shock] : [0, 0, 1, 15], 48);
    if (this.trails.active) this.device.queue.writeBuffer(this.trailBuf, 0, this.trails.pack(cam as [number, number, number]));
    // camera inside the vapor bounds? (body coords of the camera: E^T * (-t); bounds as VAP_MIN/MAX in the shader)
    {
      const t = [-c[0], -c[1], -c[2]];
      const b = [0, 1, 2].map((k) => E[0][k] * t[0] + E[1][k] * t[1] + E[2][k] * t[2]);
      this.vaporInside = b[0] > -13.4 && b[0] < 5.8 && Math.abs(b[1]) < 6.5 && b[2] > -2.9 && b[2] < 2.6;
    }
    this.device.queue.writeBuffer(this.jetBuf, 0, jd);

    this.detail = this.cockpitCam ? 0 : 0.7 * ctx.pxRad * Math.max(0, Math.hypot(...c) - 9);
    this.mover = [c[0] + cam[0], c[1] + cam[1], c[2] + cam[2]];
    this.shadowDetail = ctx.cascadeTexel.map((t) => t / 2);
    const pass = enc.beginRenderPass({
      label: "jet own shadow", colorAttachments: [],
      depthStencilAttachment: { view: this.ownTex.createView(), depthClearValue: 1, depthLoadOp: "clear", depthStoreOp: "store" },
    });
    pass.setPipeline(this.ownPipe);
    pass.setBindGroup(0, ctx.frameGroup);
    pass.setBindGroup(1, this.shadowGroup);
    // (its texel is 11 mm)
    if (!drawCoarse(pass, this.lods, 0.01)) { pass.setVertexBuffer(0, this.vb); pass.setIndexBuffer(this.ib, "uint32"); pass.drawIndexed(this.mesh.glassStart); }
    this.ownShadowExtra?.(pass);
    pass.end();
  }

  draw(pass: GPURenderPassEncoder, g: GPUBindGroup, mode: "main" | "shadow", cascade = 0) {
    if (!this.pose || !this.visible) return;
    pass.setVertexBuffer(0, this.vb);
    pass.setIndexBuffer(this.ib, "uint32");
    if (mode === "shadow") {
      pass.setPipeline(this.shadowPipe);
      pass.setBindGroup(0, g);
      pass.setBindGroup(1, this.shadowGroup);
      if (!drawCoarse(pass, this.lods, this.shadowDetail[cascade])) pass.drawIndexed(this.mesh.glassStart);
      return;
    }
    pass.setPipeline(this.pipe);
    pass.setBindGroup(0, g);
    pass.setBindGroup(1, this.group);
    if (drawCoarse(pass, this.lods, this.detail)) { pass.setVertexBuffer(0, this.vb); pass.setIndexBuffer(this.ib, "uint32"); }
    else pass.drawIndexed(this.mesh.glassStart);
    // from inside, the glass would write depth over the sky and hide it (the sky is composited where no
    // geometry is), so it is drawn as an additive layer in drawEmissive instead
    if (!this.cockpitCam) {
      pass.setPipeline(this.glassPipe);
      pass.drawIndexed(this.mesh.indices.length - this.mesh.glassStart, 1, this.mesh.glassStart);
    }
  }

  /** the vapour cone's strength, or none where its supersonic pocket is too small to cloud over (coneDensity is 0 all through):
   *  in humid air it is 1 at any speed, and marching the empty box took 3 ms a frame */
  private cone(v: Vapor) { const p = Math.max(v.pocketU, v.pocketL); return p >= 0.01 && p > v.spread ? v.cone : 0; }

  /** drawn as a layer at full size this frame (renderer.ts) */
  layered = false;
  get inside() { return this.cockpitCam; }
  /** the canopy seen from inside */
  drawNear(pass: GPURenderPassEncoder, g: GPUBindGroup) {
    if (!this.pose || !this.visible) return;
    if (this.cockpitCam) {
      pass.setPipeline(this.glassInPipe);
      pass.setBindGroup(0, g);
      pass.setBindGroup(1, this.group);
      pass.setVertexBuffer(0, this.vb);
      pass.setIndexBuffer(this.ib, "uint32");
      pass.drawIndexed(this.mesh.indices.length - this.mesh.glassStart, 1, this.mesh.glassStart);
    }
  }

  /** afterburner plumes: additive, depth-tested against the scene */
  drawEmissive(pass: GPURenderPassEncoder, g: GPUBindGroup) {
    if (!this.pose || !this.visible) return;
    if (!this.layered) this.drawNear(pass, g);
    const vp = this.pose.vapor;
    if (this.trails.active) {
      pass.setPipeline(this.trailPipe);
      pass.setBindGroup(0, g);
      pass.setBindGroup(1, this.group);
      pass.setBindGroup(2, this.trailGroup);
      pass.draw(2 * TRAIL_SEG * 6);
    }
    if (vp && vp.lex + vp.wing + this.cone(vp) > 0.003) {
      pass.setBindGroup(0, g);
      pass.setBindGroup(1, this.group);
      if (this.vaporInside) { pass.setPipeline(this.vaporFullPipe); pass.draw(3); }
      else { pass.setPipeline(this.vaporPipe); pass.setVertexBuffer(0, this.vaporVB); pass.draw(36); }
    }
    const s = this.pose.surf;
    if (s.ab[0] < 0.01 && s.ab[1] < 0.01) return;        // (fsFlame shows nothing below that)
    pass.setPipeline(this.flamePipe);
    pass.setBindGroup(0, g);
    pass.setBindGroup(1, this.group);
    pass.setVertexBuffer(0, this.flameVB);
    pass.draw(this.flameN);
  }
}
