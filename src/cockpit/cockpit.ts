// The cockpit as a renderer Drawable. Shares the jet's group-1 resources (part matrices, own sun shadow map,
// env/BRDF helpers in aircraft.wgsl), adds group 2: control transforms, cockpit uniforms, the panel-art
// atlas, the live display texture and the HUD texture. Draws before the jet so the canopy glass (drawn by
// the jet, depth-writing) composites over it from outside.
import { type Coarse, coarse, drawCoarse } from "../aircraft/lod";
import { buffer, shader } from "../gpu";
import { DEPTH_FORMAT, HDR_FORMAT, MSAA, SCENE_PRELUDE } from "../frame";
import type { Drawable, FrameContext } from "../renderer";
import type { Aircraft } from "../aircraft/aircraft";
import { bakeAO } from "../aircraft/geometry";
import type { Camera } from "../camera";
import { CG_STATION, CG_Z, type F18 } from "../sim/f18";
import { ATLAS, packAtlas } from "./art";
import { Displays } from "./displays";
import { DISP_H, DISP_W, HUD_PX } from "./displays_layout";
import { type ControlDef, EYE, buildCockpit } from "./geometry";
import { STRIDE, type V3 } from "./mesh";
import { type PitState, newState, press, syncFromJet } from "./state";
import jetWGSL from "../shaders/aircraft.wgsl?raw";
import pitWGSL from "../shaders/cockpit.wgsl?raw";

type M4 = Float64Array;
const ident = (): M4 => { const m = new Float64Array(16); m[0] = m[5] = m[10] = m[15] = 1; return m; };
function mmul(a: M4, b: M4): M4 {
  const o = new Float64Array(16);
  for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++) { let s = 0; for (let k = 0; k < 4; k++) s += a[k * 4 + r] * b[c * 4 + k]; o[c * 4 + r] = s; }
  return o;
}
const trans = (v: V3): M4 => { const m = ident(); m[12] = v[0]; m[13] = v[1]; m[14] = v[2]; return m; };
function rotAxis(a: V3, t: number): M4 {
  const [x, y, z] = a, c = Math.cos(t), s = Math.sin(t), C = 1 - c, m = ident();
  m[0] = c + x * x * C; m[1] = y * x * C + z * s; m[2] = z * x * C - y * s;
  m[4] = x * y * C - z * s; m[5] = c + y * y * C; m[6] = z * y * C + x * s;
  m[8] = x * z * C + y * s; m[9] = y * z * C - x * s; m[10] = c + z * z * C;
  return m;
}
const about = (p: V3, a: V3, t: number) => mmul(trans(p), mmul(rotAxis(a, t), trans([-p[0], -p[1], -p[2]])));
// model frame <-> body frame: body = A model + b, A = diag(-1, 1, -1), b = (CG_STATION, 0, CG_Z)
const T = (() => { const m = ident(); m[0] = -1; m[10] = -1; m[12] = CG_STATION; m[14] = CG_Z; return m; })();
const Ti = (() => { const m = ident(); m[0] = -1; m[10] = -1; m[12] = CG_STATION; m[14] = CG_Z; return m; })();   // its own inverse
const D = Math.PI / 180;
const smooth = (x: number) => { const t = Math.min(1, Math.max(0, x)); return t * t * (3 - 2 * t); };

const CTL_FLOATS = 20;   // mat4 + vec4

export class Cockpit implements Drawable {
  state: PitState = newState();
  displays = new Displays();
  controls: ControlDef[] = [];
  visible = true;
  /** true while the camera is in the cockpit (picking and hover enabled) */
  /** how far the outside lights are on (0 day, 1 night; flight.ts) */
  night = 0;
  active = false;
  hover = -1;
  private lampIdx: { ctl: number; id: string }[] = [];
  private nIdx = 0;
  private at: number[] = [];
  private glassStart = 0;
  private lods: Coarse[] = [];
  private vb!: GPUBuffer;
  private ib!: GPUBuffer;
  private ctlBuf!: GPUBuffer;
  private pitBuf!: GPUBuffer;
  private ctlData!: Float32Array;
  private pitData = new Float32Array(16);
  private group2!: GPUBindGroup;
  private pipe!: GPURenderPipeline;
  private ownPipe!: GPURenderPipeline;
  private combPipe!: GPURenderPipeline;
  private dispTex!: GPUTexture;
  private hudTex!: GPUTexture;
  private lastPanel = -1;
  /** animated control values (smoothed toward the commanded ones) */
  private anim: Record<string, number> = {};
  private tip?: HTMLDivElement;

  constructor(private device: GPUDevice, private ac: Aircraft, private jet: F18) {}

  async load(frameLayout: GPUBindGroupLayout) {
    const d = this.device;
    const t0 = performance.now();
    const b = buildCockpit();
    this.controls = b.controls;
    this.lampIdx = b.lamps;
    this.glassStart = b.glassStart;
    const V = new Float32Array(b.mesh.v), I = new Uint32Array(b.mesh.i);
    // art atlas: pack, draw, remap uvs of art-mapped vertices
    const { canvas, rects } = packAtlas(b.mesh.art);
    for (let k = 0; k < V.length / STRIDE; k++) {
      const o = k * STRIDE, h = V[o + 12];
      if (h > 0) {
        const [rx, ry, rw, rh] = rects[h - 1];
        V[o + 6] = (rx + 0.5 + V[o + 6] * (rw - 1)) / ATLAS;
        V[o + 7] = (ry + 0.5 + V[o + 7] * (rh - 1)) / ATLAS;
        V[o + 12] = 0;
      }
    }
    const t1 = performance.now();
    bakeAO({ vertices: V, indices: I, parts: [], glassStart: this.glassStart, bounds: 2, links: [] }, 20);
    const t2 = performance.now();
    console.log(`cockpit: ${V.length / STRIDE} verts, ${I.length / 3} tris, ${this.controls.length} controls, ${b.mesh.art.length} art regions; build+art ${(t1 - t0).toFixed(0)} ms, AO ${(t2 - t1).toFixed(0)} ms`);
    this.nIdx = I.length;
    this.vb = buffer(d, V, GPUBufferUsage.VERTEX);
    this.ib = buffer(d, I, GPUBufferUsage.INDEX);
    this.lods = coarse(d, V, I, this.glassStart, [0.01, 0.03]);
    this.ctlData = new Float32Array((this.controls.length + 1) * CTL_FLOATS);
    this.ctlBuf = d.createBuffer({ size: this.ctlData.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    this.pitBuf = d.createBuffer({ size: this.pitData.byteLength, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });

    // textures: art (mipmapped, sRGB), displays and HUD (sRGB, updated live)
    const levels: HTMLCanvasElement[] = [canvas];
    while (levels[levels.length - 1].width > 1) {
      const p = levels[levels.length - 1], c = document.createElement("canvas");
      c.width = c.height = Math.max(1, p.width >> 1);
      const g = c.getContext("2d")!;
      g.imageSmoothingQuality = "high";
      g.drawImage(p, 0, 0, c.width, c.height);
      levels.push(c);
    }
    const art = d.createTexture({ size: [ATLAS, ATLAS], format: "rgba8unorm-srgb", mipLevelCount: levels.length, label: "cockpit art",
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT });
    levels.forEach((c, k) => d.queue.copyExternalImageToTexture({ source: c }, { texture: art, mipLevel: k }, [c.width, c.height]));
    this.dispTex = d.createTexture({ size: [DISP_W, DISP_H], format: "rgba8unorm-srgb", label: "cockpit displays",
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT });
    this.hudTex = d.createTexture({ size: [HUD_PX, HUD_PX], format: "rgba8unorm-srgb", label: "HUD",
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT });
    const smp = d.createSampler({ magFilter: "linear", minFilter: "linear", mipmapFilter: "linear", maxAnisotropy: 8 });

    const l2 = d.createBindGroupLayout({ entries: [
      { binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: "read-only-storage" } },
      { binding: 1, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: "uniform" } },
      { binding: 2, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: "float" } },
      { binding: 3, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: "float" } },
      { binding: 4, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: "float" } },
      { binding: 5, visibility: GPUShaderStage.FRAGMENT, sampler: { type: "filtering" } },
    ] });
    this.group2 = d.createBindGroup({ layout: l2, entries: [
      { binding: 0, resource: { buffer: this.ctlBuf } }, { binding: 1, resource: { buffer: this.pitBuf } },
      { binding: 2, resource: art.createView() }, { binding: 3, resource: this.dispTex.createView() },
      { binding: 4, resource: this.hudTex.createView() }, { binding: 5, resource: smp },
    ] });
    const mod = shader(d, SCENE_PRELUDE + jetWGSL + pitWGSL, "cockpit.wgsl");
    const layout = d.createPipelineLayout({ bindGroupLayouts: [frameLayout, this.ac.layout1, l2] });
    const vbufs: GPUVertexBufferLayout[] = [{
      arrayStride: STRIDE * 4, attributes: [
        { shaderLocation: 0, offset: 0, format: "float32x3" }, { shaderLocation: 1, offset: 12, format: "float32x3" },
        { shaderLocation: 2, offset: 24, format: "float32x2" }, { shaderLocation: 3, offset: 32, format: "float32x4" },
        { shaderLocation: 4, offset: 48, format: "float32x2" },
      ],
    }];
    this.pipe = d.createRenderPipeline({
      layout, label: "cockpit",
      vertex: { module: mod, entryPoint: "vsPit", buffers: vbufs },
      fragment: { module: mod, entryPoint: "fsPit", targets: [{ format: HDR_FORMAT }] },
      primitive: { topology: "triangle-list", cullMode: "none" },
      depthStencil: { format: DEPTH_FORMAT, depthWriteEnabled: true, depthCompare: "greater" },
      multisample: { count: MSAA },
    });
    this.ownPipe = d.createRenderPipeline({
      layout, label: "cockpit own shadow",
      vertex: { module: mod, entryPoint: "vsPitOwn", buffers: vbufs },
      primitive: { topology: "triangle-list", cullMode: "none" },
      depthStencil: { format: DEPTH_FORMAT, depthWriteEnabled: true, depthCompare: "less", depthBias: 1, depthBiasSlopeScale: 1.5 },
    });
    this.combPipe = d.createRenderPipeline({
      layout, label: "HUD combiner",
      vertex: { module: mod, entryPoint: "vsPit", buffers: vbufs },
      fragment: { module: mod, entryPoint: "fsCombiner", targets: [{ format: HDR_FORMAT, blend: {
        color: { srcFactor: "one", dstFactor: "one", operation: "add" }, alpha: { srcFactor: "one", dstFactor: "one", operation: "add" },
      } }] },
      primitive: { topology: "triangle-list", cullMode: "none" },
      depthStencil: { format: DEPTH_FORMAT, depthWriteEnabled: false, depthCompare: "greater" },
      multisample: { count: MSAA },
    });
    // the cockpit casts into the jet's own sun shadow map (glareshield shadow on the panel, sill shadows)
    this.ac.ownShadowExtra = (pass) => {
      if (!this.visible) return;
      pass.setPipeline(this.ownPipe);
      pass.setBindGroup(2, this.group2);
      if (drawCoarse(pass, this.lods, 0.01)) return;
      pass.setVertexBuffer(0, this.vb);
      pass.setIndexBuffer(this.ib, "uint32");
      pass.drawIndexed(this.glassStart);
    };
  }

  // ---------------------------------------------------------------- per frame
  update(dt: number) {
    const st = this.state, jet = this.jet, c = jet.ctl;
    st.time += dt;
    st.ufc.spErr = Math.max(0, st.ufc.spErr - dt);
    syncFromJet(st, jet);
    // smoothed hand-moved levers
    const follow = (k: string, target: number, rate: number) => { const a = this.anim[k] ?? target; this.anim[k] = a + (target - a) * (1 - Math.exp(-dt * rate)); return this.anim[k]; };
    const gearH = follow("gear", c.gearDown ? 0 : 1, 14);
    const hookH = follow("hook", c.hook ? 1 : 0, 14);
    const thr = follow("thr", c.throttle, 20);
    const sx = follow("sx", c.stickX, 25), sy = follow("sy", c.stickY, 25), ped = follow("ped", c.pedals, 20);

    const cd = this.ctlData;
    const put = (k: number, mModel: M4, lit = 0, hl = 0) => {
      const mb = mmul(T, mmul(mModel, Ti));
      for (let i = 0; i < 16; i++) cd[k * CTL_FLOATS + i] = mb[i];
      cd.set([lit, hl, 0, 0], k * CTL_FLOATS + 16);
    };
    // a control's matrix is worked out again only when it has moved
    const moved = (k: number, a: number, b = 0) => { if (this.at[2 * k] === a && this.at[2 * k + 1] === b) return false; this.at[2 * k] = a; this.at[2 * k + 1] = b; return true; };
    const turn = (k: number, p: V3, ax: V3, a: number) => { if (moved(k, a)) put(k, about(p, ax, a)); };
    if (moved(0, 0)) put(0, ident());
    const lampOn = new Map<string, boolean>();
    const gearDownLocked = jet.surf.gear > 0.995, transit = jet.surf.gear > 0.005 && jet.surf.gear < 0.995;
    const test = st.lights.test;
    const set = (id: string, on: boolean) => lampOn.set(id, on || test);
    set("MC", st.masterCaution && (Math.floor(st.time * 2) % 2 === 0 || true));
    set("MA.AA", st.masterMode === "AA"); set("MA.AG", st.masterMode === "AG");
    set("FIRE.L", false); set("FIRE.R", false); set("FIRE.APU", false); set("EJETT", false);
    set("L.GNOSE", gearDownLocked); set("L.GLEFT", gearDownLocked); set("L.GRIGHT", gearDownLocked);
    set("L.GEARHANDLE", transit || (!c.gearDown && jet.air.agl < 3000 * 0.3048 && jet.air.kcas < 160 * 0.5144 && jet.air.vs < -1 && !jet.air.wow));
    set("L.FHALF", c.flaps === 1); set("L.FFULL", c.flaps === 2); set("L.FLAPS", false);
    set("L.HOOK", Math.abs(jet.surf.hook - (c.hook ? 1 : 0)) > 0.03);
    set("L.LOCK", false); set("L.SHOOT", false);

    this.controls.forEach((def, i) => {
      const k = i + 1;
      const id = def.id;
      if (def.kind === "push") {
        const t = st.time - (st.pushT[id] ?? -9);
        const depth = t < 0.16 ? 0.0028 * Math.sin(Math.min(1, t / 0.16) * Math.PI) : 0;
        if (moved(k, depth)) put(k, trans([-def.axis[0] * depth, -def.axis[1] * depth, -def.axis[2] * depth]));
      } else if (def.kind === "toggle") {
        const n = def.positions?.length ?? 2, p = st.sw[id] ?? n - 1;
        const spring = id === "MPCD.CRS" || id === "MPCD.HDG";   // centred until flicked
        const tt = spring ? (st.time - (st.pushT[id] ?? -9) < 0.15 ? st.pushDir[id] ?? 1 : 0) : n > 1 ? (p / (n - 1)) * 2 - 1 : 0;
        turn(k, def.pivot, def.axis, follow(`t.${id}`, (tt * (def.throwDeg ?? 24) - (def.restDeg ?? 0)) * D, 40));
      } else if (def.kind === "knob") {
        const n = def.positions?.length ?? 0;
        const v = st.knob[id] ?? (n ? 0 : 0.5);
        const a = n >= 2 ? (v / (n - 1) - 0.5) * 0.9 * Math.PI : -0.75 * Math.PI + 1.5 * Math.PI * (v >= 0 && v <= 1 ? v : ((v % 1) + 1) % 1);
        turn(k, def.pivot, def.axis, -follow(`k.${id}`, a, 30));
      } else if (id === "GEAR") turn(k, def.pivot, def.axis, -42 * D * smooth(gearH));
      else if (id === "HOOK") turn(k, def.pivot, def.axis, 28 * D * hookH);
      else if (id === "THROTTLE") {
        const a = thr <= 0.75 ? 22 - 36 * (thr / 0.75) : -14 - 10 * ((thr - 0.75) / 0.25);
        turn(k, def.pivot, def.axis, a * D);
      } else if (id === "STICK") {
        const a = -sx * 14 * D, b = sy * 13 * D;
        if (moved(k, a, b)) put(k, mmul(about(def.pivot, def.axis2!, a), about(def.pivot, def.axis, b)));
      } else if (id === "WINGFOLD") turn(k, def.pivot, def.axis, follow("wfold", (2 - (st.sw[id] ?? 2)) * 40 * D, 20));
      else if (id === "PEDAL.L") { if (moved(k, ped)) put(k, trans([ped * 0.04, 0, 0])); }
      else if (id === "PEDAL.R") { if (moved(k, ped)) put(k, trans([-ped * 0.04, 0, 0])); }
      else moved(k, 0) && put(k, ident());
      cd[k * CTL_FLOATS + 16] = lampOn.get(id) ? 1 : 0; cd[k * CTL_FLOATS + 17] = k - 1 === this.hover ? 1 : 0;
    });
    for (const l of this.lampIdx) cd[l.ctl * CTL_FLOATS + 16] = lampOn.get(l.id) ? 1 : 0;
    this.device.queue.writeBuffer(this.ctlBuf, 0, cd);

    // uniforms: display luminance (nits at full brightness x knob), legend backlight, flood, time
    const nits = (ds: { mode: number; bright: number }) => ds.mode === 0 ? 0 : (ds.mode === 1 ? 20 : 2600) * (0.15 + 0.85 * ds.bright);
    const pd = this.pitData;
    const hudN = (st.hud.mode === 1 ? 30 : 6000) * st.hud.sym;
    pd.set([nits(st.disp.LDDI), nits(st.disp.RDDI), nits(st.disp.MPCD), st.ufc.on ? 1200 * st.ufc.bright * st.ufc.bright : 0], 0);
    // after dark: panel lights and floods come up with the dusk unless their knobs say more; the scene is exposed for the
    // dark (one nit there is worth far more than by day), so legends and floods are scaled to it
    const nt = this.night, inst = Math.max(st.lights.inst, 0.6 * nt), con = Math.max(st.lights.console, 0.6 * nt), fl = Math.max(st.lights.flood, 0.35 * nt);
    if (nt > 0) pd.set([2200 * inst * nt, hudN * (1 - 0.45 * nt), 4200 * inst * nt, 4200 * con * nt], 4);
    else pd.set([st.lights.inst > 0 ? 8 + 20 * st.lights.inst : 900, hudN, 12 * st.lights.inst, 12 * st.lights.console], 4);
    pd.set([st.time, nt > 0 ? fl * (1 + 170 * nt) : st.lights.flood, test ? 1 : 0, this.active ? 1 : 0], 8);
    pd.set([EYE[0], EYE[1], EYE[2], 0], 12);
    this.device.queue.writeBuffer(this.pitBuf, 0, pd);

    // displays: panel at ~30 Hz, HUD every frame (only when someone can see it)
    if (this.active || this.ac.cockpitCam) {
      this.displays.drawHud(st, jet);
      this.device.queue.copyExternalImageToTexture({ source: this.displays.hudCanvas }, { texture: this.hudTex }, [HUD_PX, HUD_PX]);
      if (st.time - this.lastPanel > 1 / 30) {
        this.lastPanel = st.time;
        this.displays.drawPanel(st, jet);
        this.device.queue.copyExternalImageToTexture({ source: this.displays.canvas }, { texture: this.dispTex }, [DISP_W, DISP_H]);
      }
    } else if (st.time - this.lastPanel > 0.5) {
      this.lastPanel = st.time;
      this.displays.drawPanel(st, jet);
      this.device.queue.copyExternalImageToTexture({ source: this.displays.canvas }, { texture: this.dispTex }, [DISP_W, DISP_H]);
    }
  }

  prepare(_enc: GPUCommandEncoder, _ctx: FrameContext) { /* uploads happen in update() */ }

  draw(pass: GPURenderPassEncoder, g: GPUBindGroup, mode: "main" | "shadow") {
    if (!this.visible || mode === "shadow" || !this.ac.pose) return;
    pass.setPipeline(this.pipe);
    pass.setBindGroup(0, g);
    pass.setBindGroup(1, this.ac.group1);
    pass.setBindGroup(2, this.group2);
    if (drawCoarse(pass, this.lods, this.ac.detail)) return;
    pass.setVertexBuffer(0, this.vb);
    pass.setIndexBuffer(this.ib, "uint32");
    pass.drawIndexed(this.glassStart);
  }

  /** HUD combiner: additive symbology + faint reflection, depth-tested, after the scene */
  layered = false;
  drawEmissive(pass: GPURenderPassEncoder, g: GPUBindGroup) { if (!this.layered) this.drawNear(pass, g); }
  drawNear(pass: GPURenderPassEncoder, g: GPUBindGroup) {
    if (!this.visible || !this.ac.pose) return;
    pass.setPipeline(this.combPipe);
    pass.setBindGroup(0, g);
    pass.setBindGroup(1, this.ac.group1);
    pass.setBindGroup(2, this.group2);
    pass.setVertexBuffer(0, this.vb);
    pass.setIndexBuffer(this.ib, "uint32");
    pass.drawIndexed(this.nIdx - this.glassStart, 1, this.glassStart);
  }

  // ---------------------------------------------------------------- picking
  /** ray from the camera through normalised screen point (x, y in -1..1, y up) -> control index or -1 */
  pick(cam: Camera, x: number, y: number): number {
    const b = cam.basis;
    if (!b) return -1;
    const th = Math.tan(cam.fovY / 2), asp = cam.aspect;
    const dW: V3 = [0, 1, 2].map((i) => b.f[i] + b.r[i] * x * th * asp + b.u[i] * y * th) as V3;
    // world ENU -> NED -> body (inverse of the jet attitude) -> model
    const [w, qx, qy, qz] = this.jet.quat();
    const R = [
      [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - w * qz), 2 * (qx * qz + w * qy)],
      [2 * (qx * qy + w * qz), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - w * qx)],
      [2 * (qx * qz - w * qy), 2 * (qy * qz + w * qx), 1 - 2 * (qx * qx + qy * qy)],
    ];
    const n = [dW[1], dW[0], -dW[2]];
    const bd = [0, 1, 2].map((c) => R[0][c] * n[0] + R[1][c] * n[1] + R[2][c] * n[2]);
    const dir: V3 = [-bd[0], bd[1], -bd[2]];
    const l = Math.hypot(...dir);
    const dm: V3 = [dir[0] / l, dir[1] / l, dir[2] / l];
    // camera position in the model frame (the camera sits at the design eye, so use it directly)
    const o = EYE;
    let best = -1, bt = 1e9;
    this.controls.forEach((c, k) => {
      const h = c.hit;
      if (h.h[0] <= 0) return;
      // ray vs oriented box
      const rel: V3 = [o[0] - h.c[0], o[1] - h.c[1], o[2] - h.c[2]];
      let tmin = -1e9, tmax = 1e9;
      for (const [ax, he] of [[h.u, h.h[0]], [h.v, h.h[1]], [h.n, h.h[2]]] as [V3, number][]) {
        const e = ax[0] * rel[0] + ax[1] * rel[1] + ax[2] * rel[2], f = ax[0] * dm[0] + ax[1] * dm[1] + ax[2] * dm[2];
        if (Math.abs(f) < 1e-9) { if (Math.abs(e) > he) return; continue; }
        let t1 = (-he - e) / f, t2 = (he - e) / f;
        if (t1 > t2) [t1, t2] = [t2, t1];
        tmin = Math.max(tmin, t1); tmax = Math.min(tmax, t2);
        if (tmin > tmax) return;
      }
      if (tmax > 0 && tmin < bt) { bt = tmin; best = k; }
    });
    return best;
  }

  /** mouse handling: hover tooltip, click = press (shift / right click = reverse), wheel turns knobs */
  attachInput(canvas: HTMLCanvasElement, cam: Camera) {
    const tip = this.tip = document.createElement("div");
    Object.assign(tip.style, { position: "fixed", pointerEvents: "none", font: "12px ui-monospace, Menlo, monospace", color: "#e8f0e8",
      background: "rgba(10,12,14,0.75)", padding: "3px 6px", borderRadius: "3px", display: "none", zIndex: "20" });
    document.body.appendChild(tip);
    const ndc = (e: MouseEvent): [number, number] => {
      const r = canvas.getBoundingClientRect();
      return [((e.clientX - r.left) / r.width) * 2 - 1, 1 - ((e.clientY - r.top) / r.height) * 2];
    };
    let down: [number, number] | null = null;
    canvas.addEventListener("mousedown", (e) => { down = [e.clientX, e.clientY]; });
    canvas.addEventListener("contextmenu", (e) => { if (this.active) e.preventDefault(); });
    canvas.addEventListener("mouseup", (e) => {
      if (!this.active || !down) return;
      const moved = Math.hypot(e.clientX - down[0], e.clientY - down[1]);
      down = null;
      if (moved > 5) return;
      const k = this.pick(cam, ...ndc(e));
      if (k < 0) return;
      const c = this.controls[k];
      press(this.state, this.jet, c.id, c.positions, e.shiftKey || e.button === 2 ? -1 : 1);
    });
    canvas.addEventListener("mousemove", (e) => {
      if (!this.active) { tip.style.display = "none"; this.hover = -1; return; }
      const k = this.pick(cam, ...ndc(e));
      this.hover = k;
      if (k < 0) { tip.style.display = "none"; return; }
      const c = this.controls[k];
      const pos = c.kind === "toggle" && c.positions ? ` [${c.positions[this.state.sw[c.id] ?? c.positions.length - 1]}]` : "";
      tip.textContent = c.name + pos;
      tip.style.left = `${e.clientX + 14}px`; tip.style.top = `${e.clientY + 12}px`;
      tip.style.display = "";
    });
    canvas.addEventListener("wheel", (e) => {
      if (!this.active || this.hover < 0) return;
      const c = this.controls[this.hover];
      if (c.kind !== "knob") return;
      press(this.state, this.jet, c.id, c.positions, e.deltaY < 0 ? 1 : -1);
    }, { passive: true });
  }
}
