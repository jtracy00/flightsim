// World mode (?world=knhk): the streamed Phase 1 world around NAS Patuxent River. Everything loads from
// local files under /regions/<slug>/ (baked offline by the tools, described by its manifest.json; tools/region.py);
// nothing is fetched from the internet.
import { WEATHER, Weather, mixWeather } from "./weather";
import { Grass } from "./grass";
import { NightLights } from "./night";
import { Season, SEASONS, dateOf, dayOf } from "./season";
import { Camera, V3, norm } from "./camera";
import { GPU } from "./gpu";
import { Renderer, Settings } from "./renderer";
import { World } from "./world";
import { StaticMesh } from "./meshes";
import { Terrain, frustumPlanes } from "./terrain";
import { Water } from "./water";
import { Trees } from "./trees";
import { Scatter, regionVariants, treeVariants } from "./scatter";
import { Cars } from "./cars";
import { Traffic } from "./traffic";
import { Boating } from "./boating";
import { Docks } from "./docks";
import { Landmarks } from "./landmarks";
import { Props } from "./props";
import { Obstacles } from "./obstacles";
import { BuildingTiles } from "./buildings";
import type { Meta } from "./meta";
import { setupFlight } from "./flight";

// world frame: metres from the KNHK reference point, x east, y north
const PRESETS: Record<string, { pos: V3; target: V3; fov: number }> = {
  overhead: { pos: [-2500, -9000, 2200], target: [0, 0, 0], fov: 70 },
  lexpark: { pos: [-3000, -4200, 450], target: [-3400, -2000, 20], fov: 70 },
  bay_low: { pos: [9000, -4000, 120], target: [16000, 6000, 40], fov: 75 },
  river_mouth: { pos: [-6000, -2000, 700], target: [-16000, -9000, 0], fov: 75 },
  cruise: { pos: [0, -25000, 6000], target: [0, 20000, 0], fov: 75 },
  high: { pos: [0, -40000, 12000], target: [0, 60000, 0], fov: 75 },
};

/** One camera of a look-dev shot list. x, y in world metres; z is height above ground (at and look). */
/** sun: this shot's own sun (degrees), e.g. a nadir shot lit like its ortho (tools/shots.py photo_sun, WORKPLAN 4.7) */
export interface Shot { at: V3; look: V3; fov?: number; kind?: string; exposure?: number; note?: string; weather?: string; sun?: { az: number; el: number }; date?: string; time_h?: number; snow?: number }
/** A shot list written by tools/shots.py (reference/regions/shots/<region>/<set>.json), or the built-in legacy list. */
export interface ShotSet {
  version: number; world?: string; set: string; centre?: [number, number];
  /** fixed conditions for repeatable sheets: sun (degrees), exposure by height, buffer size, animation time */
  sun?: { az: number; el: number }; exposure?: { ground: number; air: number; split_m: number };
  size?: [number, number]; time?: number;
  /** share of the sky under fair-weather cumulus, or a named sky (src/weather.ts); neither: a clear sky */
  clouds?: number; weather?: string;
  /** the time of year: "MM-DD", standard-time hour (instead of a sun), lying snow 0-1; a shot may have its own */
  date?: string; time_h?: number; snow?: number;
  shots: Record<string, Shot>;
}

/** Rough GPU memory in use: wraps the device's texture/buffer creation and counts bytes until destroy. */
function trackGpuBytes(device: GPUDevice) {
  const BPP: Record<string, number> = {
    r8unorm: 1, rg8unorm: 2, r16uint: 2, r16float: 2, rg16float: 4, r32float: 4, r32uint: 4, rgba8unorm: 4, "rgba8unorm-srgb": 4,
    bgra8unorm: 4, "bgra8unorm-srgb": 4, rgb10a2unorm: 4, rg11b10ufloat: 4, rgba16float: 8, rg32float: 8, rgba32float: 16,
    depth16unorm: 2, depth24plus: 4, "depth24plus-stencil8": 4, depth32float: 4, "depth32float-stencil8": 5,
  };
  const t = { textures: 0, buffers: 0 };
  const ct = device.createTexture.bind(device), cb = device.createBuffer.bind(device);
  device.createTexture = (d: GPUTextureDescriptor) => {
    const tex = ct(d);
    const sz = d.size as number[] | GPUExtent3DDict;
    const [w, h, l] = Array.isArray(sz) ? [sz[0], sz[1] ?? 1, sz[2] ?? 1] : [sz.width, sz.height ?? 1, sz.depthOrArrayLayers ?? 1];
    let b = 0;
    for (let m = 0; m < (d.mipLevelCount ?? 1); m++) b += Math.max(1, w >> m) * Math.max(1, h >> m) * (d.dimension === "3d" ? Math.max(1, l >> m) : l);
    b *= (BPP[d.format] ?? 1) * (d.sampleCount ?? 1);
    t.textures += b;
    const destroy = tex.destroy.bind(tex);
    let gone = false;
    tex.destroy = () => { if (!gone) { gone = true; t.textures -= b; } destroy(); };
    return tex;
  };
  device.createBuffer = (d: GPUBufferDescriptor) => {
    const buf = cb(d);
    t.buffers += d.size;
    const destroy = buf.destroy.bind(buf);
    let gone = false;
    buf.destroy = () => { if (!gone) { gone = true; t.buffers -= d.size; } destroy(); };
    return buf;
  };
  return t;
}

/** A named sky, or fair weather with this share of cloud. */
function weatherOf(name: string | undefined, cover = 0): Weather {
  if (name && WEATHER[name]) return { ...WEATHER[name] };
  return cover > 0 ? { ...WEATHER.fair, cover } : { ...WEATHER.clear };
}

/** Hero AOIs loaded when ?aois= isn't given. */
const AOIS_DEFAULT = "knhk_hero";

export async function worldMain(gpu: GPU, name: string, params: URLSearchParams) {
  const canvas = document.getElementById("c") as HTMLCanvasElement;
  const status = document.getElementById("status")!;
  const gpuBytes = trackGpuBytes(gpu.device);
  const renderer = new Renderer(gpu);
  const cam = new Camera();
  cam.attach(canvas);
  cam.speed = 250;
  // sun: ?sunaz= (deg from north, clockwise) and ?sunel= (deg above the horizon); the sun panel moves it live
  const sunAz = Number(params.get("sunaz") ?? 205) * Math.PI / 180, sunEl = Number(params.get("sunel") ?? 34) * Math.PI / 180;
  const settings: Settings = {
    // base exposure: 6 suits altitude, the ground-level look checks used 10; bright scenes are metered down (composite.wgsl meter)
    exposure: Number(params.get("exposure") ?? 6),
    // the sky: ?weather=fair, storm ... (src/weather.ts) or just the share under cumulus (?clouds=0-1); shot sheets compared with photos and earlier renders have a clear sky unless their set asks
    ...(params.get("cloudres") ? { cloudScale: Math.max(1, Number(params.get("cloudres"))) } : {}),
    weather: weatherOf(params.get("weather") ?? undefined, params.get("clouds") == null ? WEATHER.fair.cover : Number(params.get("clouds"))),
    haze: Number(params.get("haze") ?? 8),
    sunDir: norm([Math.sin(sunAz) * Math.cos(sunEl), Math.cos(sunAz) * Math.cos(sunEl), Math.sin(sunEl)]),
    shadows: params.get("shadows") !== "0",
    renderScale: Number(params.get("scale") ?? 1),
    // the share of the window's size the scene is drawn at: as much as holds the frame rate (smooth, the default), or
    // full (?detail=1, or key O, which is remembered); ?detail=0.5-1 fixes it
    detail: Number(params.get("detail")) || (params.get("detail") == null && localStorage.getItem("sceneSize") === "full" ? 1 : "auto"),
  };
  status.textContent = "loading world…";
  const world = new World(gpu.device, name);
  await world.load(renderer.frameLayout);
  renderer.drawables.push(world);

  // hero content: AOI builds from the retired UE pipeline (?aois=knhk_hero), placed by their UTM corner. Off by
  // default since 2026-12-15 (WORKPLAN 1.2): the region carries its own buildings and forest everywhere.
  const trees: Trees[] = [], buildings: StaticMesh[] = [], terrains: Terrain[] = [];
  // one tree library for every AOI and the scatter (src/scatter.ts): meshes and impostors built once
  const species = await treeVariants();
  // AOI builds look trees up by name in the whole library; a plain region loads only what it can draw
  const library = params.get("aois") || name === "knhk" || params.get("ftype") === "0" ? species
    : regionVariants(species, (world.meta as unknown as { forest_type?: Parameters<typeof regionVariants>[1] }).forest_type, params.get("conif"));
  const holes: number[][] = [];
  const heroRects: number[][] = [];
  // the default applies to the knhk region only (its AOI retires in Phase 4); built regions carry their own content
  for (const aoi of (params.get("aois") ?? (name === "knhk" ? AOIS_DEFAULT : "")).split(",").filter(Boolean)) {
    const base = `/data/${aoi}`;
    const meta: Meta = await (await fetch(`${base}/meta.json`)).json();
    const off: [number, number] = [meta.bounds.minx - world.meta.centre_utm[0], meta.bounds.maxy - world.meta.centre_utm[1]];
    status.textContent = `loading ${aoi}…`;
    heroRects.push([off[0], off[1] - meta.size_m[1], off[0] + meta.size_m[0], off[1]]);
    if (params.get("aoiterrain") === "1") {   // off by default: the world now carries 0.3 m imagery and materials itself
      // the AOI's own terrain (0.3 m ortho, material masks, runways) replaces the world surface inside its rect
      const frame = renderer.offsetFrame(off);
      const t = new Terrain(gpu.device, meta);
      await t.load(base, renderer.frameLayout);
      renderer.drawables.push({
        prepare: (_enc, ctx) => t.select([ctx.cam.pos[0] - off[0], ctx.cam.pos[1] - off[1], ctx.cam.pos[2]], frustumPlanes(ctx.viewProj)),
        draw: (pass, _g, mode, k) => t.draw(pass, mode === "shadow" ? frame.shadow[k] : frame.main, mode === "shadow"),
      });
      if (meta.water_level_m != null) {
        const wtr = new Water(gpu.device, meta, renderer.frameLayout, Math.max(...meta.size_m) / 2);
        renderer.drawables.push({ draw: (pass, _g, mode) => wtr.draw(pass, frame.main, mode) });
      }
      terrains.push(t);
      const inset = 1.0;
      holes.push([off[0] + inset, off[1] - meta.size_m[1] + inset, off[0] + meta.size_m[0] - inset, off[1] - inset]);
      world.setHoles(holes);
    }
    if (meta.has["buildings.glb"]) {
      const b = new StaticMesh(gpu.device, "building");
      b.offset = off;
      await b.load(`${base}/buildings.glb`, renderer.frameLayout, meta.tones.road);
      renderer.drawables.push(b);
      buildings.push(b);
    }
    if (meta.has["roads.glb"]) {
      const r = new StaticMesh(gpu.device, "road");
      r.offset = off;
      await r.load(`${base}/roads.glb`, renderer.frameLayout, meta.tones.road);
      renderer.drawables.push(r);
    }
    if (params.get("trees") !== "0") {
      const t = new Trees(gpu.device, meta, { variants: library, share: trees[0] });
      t.offset = off;
      await t.load(base, renderer.frameLayout, renderer.mainGroup);
      renderer.drawables.push(t);
      trees.push(t);
    }
  }

  // buildings everywhere else: lidar-detected records (tools/buildings_tiles.py) built in a worker
  let bldgTiles: BuildingTiles | undefined;
  if (params.get("bldg") !== "0") {
    try {
      const bt = new BuildingTiles(gpu.device, world);
      await bt.load(renderer.frameLayout, [0.123, 0.138, 0.119], heroRects);
      renderer.drawables.push(bt);
      bldgTiles = bt;
    } catch (e) { console.warn("building tiles", e); }
  }

  // lamps after dark (made here: the traffic and the lamp posts ask it about the roads)
  const night = params.get("night") === "0" ? undefined : new NightLights(gpu.device, world, world.base, renderer.frameLayout, renderer.lampMap, renderer.frameBuf);
  if (night) renderer.setNight(night);

  // parked vehicles found in the photo (tools/rb/features.py, WORKPLAN 6.5), and the ones that drive (20.5)
  let cars: Cars | undefined;
  if (params.get("cars") !== "0") {
    try {
      const t = params.get("traffic") === "0" ? undefined : new Traffic(world, night);
      await t?.load();
      const c = new Cars(gpu.device, world, t);
      await c.load(renderer.frameLayout);
      renderer.drawables.push(c);
      cars = c;
      if (night) night.traffic = t;
    } catch (e) { console.warn("cars", e); }
  }

  // towers, masts, poles from the FAA obstacle file (tools/rb/obstacles.py, WORKPLAN 6.4)
  let obstacles: Obstacles | undefined;
  const extra = (world.meta as unknown as { files_extra?: string[] }).files_extra ?? [];
  if (params.get("obst") !== "0" && (extra.includes("obstacles.json") || extra.includes("bridges.json"))) {
    try {
      const o = new Obstacles(gpu.device, world);
      await o.load(renderer.frameLayout, extra.includes("bridges.json"));
      renderer.drawables.push(o);
      obstacles = o;
    } catch (e) { console.warn("obstacles", e); }
  }

  // piers and docks found in the photo (tools/rb/docks.py, WORKPLAN 19.8)
  let docks: Docks | undefined;
  if (params.get("docks") !== "0" && extra.includes("docks.json")) {
    try {
      const k = new Docks(gpu.device, world);
      await k.load(renderer.frameLayout);
      renderer.drawables.push(k);
      docks = k;
    } catch (e) { console.warn("docks", e); }
  }

  // what is modelled by hand: the Statue of Liberty (tools/blender/liberty, WORKPLAN 19.10)
  let landmarks: Landmarks | undefined;
  if (params.get("landmarks") !== "0" && extra.includes("landmarks.json")) {
    try {
      const k = new Landmarks(gpu.device, world);
      await k.load(renderer.frameLayout);
      renderer.drawables.push(k);
      landmarks = k;
    } catch (e) { console.warn("landmarks", e); }
  }

  // forest everywhere else: grown around the camera from the world's vegetation tiles (tools/veg_tiles.py)
  let scatter: Scatter | undefined;
  if (params.get("scatter") !== "0" && params.get("trees") !== "0") {
    status.textContent = "loading forest…";
    try {
      const sc = new Scatter(gpu.device, world);
      const share = trees[0];
      await sc.load(library, heroRects, renderer.frameLayout, renderer.mainGroup, share, species);
      renderer.drawables.push(sc);
      scatter = sc;
    } catch (e) { console.warn("scatter", e); }
  }
  // Terrain last among the opaque world: its fragment shader is the costliest in the frame, and drawn after the
  // trees and buildings the depth test rejects the ground under crowns and roofs before it is shaded (pax forest
  // at 150 m: 36 -> 28 ms, 2026-12-18). Everything here is opaque or alpha-to-coverage, so order doesn't change
  // the image; the jet and cockpit (setupFlight, below) still come after.
  renderer.drawables.splice(renderer.drawables.indexOf(world), 1);
  renderer.drawables.push(world);
  if (cars) renderer.drawables.push(cars.under);
  if (cars?.traffic) {
    try {
      const b = new Boating(gpu.device, world, cars.traffic.city);
      await b.load(renderer.frameLayout);
      renderer.drawables.push(b);
      cars.boating = b;
    } catch (e) { console.warn("boats", e); }
  }
  // grass at the camera's feet, after the terrain (it reads the terrain's tiles of this frame)
  const grass = new Grass(gpu.device, world, renderer.frameLayout);
  renderer.drawables.push(grass);

  // lights after dark (WORKPLAN 17); they blend over everything, the jet's own among them, so setupFlight's jet goes in before
  // the time of year: ?date=11-05 (sun, trees, ground), ?time=15.5 (standard time, noon if not given), ?snow=0.8 lying; the panel moves them live
  const season = renderer.season = new Season(world.meta.lonlat[1], world.meta.lonlat[0], (world.meta as unknown as { season?: ConstructorParameters<typeof Season>[2] }).season);
  await season.load(gpu.device, renderer.seasonMap, world.base);
  // ?season=winter (bare trees, nothing lying), snow, spring, autumn: the same by name
  const byName = params.get("season") && season.named(params.get("season") === "snow" ? "winter, snow" : params.get("season")!);
  if (byName) {
    season.state = byName;
    if (params.get("sunel") == null) settings.sunDir = season.sun(Number(params.get("time") ?? 12));
  } else if (params.get("date")) {
    season.state = { on: true, doy: dayOf(params.get("date")!), snow: Number(params.get("snow") ?? 0) };
    if (params.get("sunel") == null) settings.sunDir = season.sun(Number(params.get("time") ?? 12));
  }

  // parked aircraft, lamps, signs and lights on their posts (WORKPLAN 19.3): with the other solid things, before the ground
  let props: Props | undefined;
  if (params.get("props") !== "0") {
    try {
      const p = new Props(gpu.device, world, night);
      await p.load(renderer.frameLayout);
      renderer.drawables.splice(renderer.drawables.indexOf(world), 0, p);
      renderer.drawables.splice(renderer.drawables.indexOf(world) + 1, 0, p.under);
      props = p;
      if (cars) cars.taken = p.taken;
    } catch (e) { console.warn("props", e); }
  }

  let hfov = 75;
  const setPreset = (p: string) => {
    const q = PRESETS[p];
    if (!q) return false;
    cam.lookAt(q.pos, q.target);
    hfov = q.fov;
    return true;
  };
  const presetsEl = document.getElementById("presets")!;
  for (const n of Object.keys(PRESETS)) {
    const b = document.createElement("button");
    b.textContent = n;
    b.onclick = () => setPreset(n);
    presetsEl.appendChild(b);
  }
  setPreset(params.get("preset") ?? "overhead");

  // flight mode: ?fly=runway | air | approach
  const flyStart = params.get("fly");
  const flight = flyStart != null ? await setupFlight(renderer, cam, canvas, { start: flyStart || "runway", groundAt: (x, y) => groundAt(x, y), pit: params.get("pit") !== "0" }) : undefined;
  if (night) renderer.drawables.push(night);
  if (flight) { cam.lockPointer = false; hfov = 75; document.getElementById("hud")!.style.display = params.get("panel") === "1" ? "" : "none"; }
  // jet surface check: ?zebra=1 (stripe density ?zebra=1&zn=16, mode ?zm=0..4: reflection elev/azimuth, isophotes fore-aft/lateral/vertical); Z toggles it in flight
  if (flight) {
    const z = flight.ac.zebra;
    z[0] = params.get("zebra") === "1" ? 1 : 0; z[1] = Number(params.get("zn") ?? 12); z[2] = Number(params.get("zm") ?? 0);
    window.addEventListener("keydown", (e) => { if (e.code === "KeyZ" && !e.repeat) z[0] = z[0] ? 0 : 1; });
  }

  window.addEventListener("keydown", (e) => {
    if (e.code !== "KeyO" || e.repeat) return;
    settings.detail = settings.detail === "auto" ? 1 : "auto";
    localStorage.setItem("sceneSize", settings.detail === "auto" ? "smooth" : "full");
    flight?.hud.toast(settings.detail === "auto" ? "scene: smooth (size follows the frame rate)" : "scene: full size");
  });

  // frame-time log for hitch checks
  const frameMs: number[] = [];
  let benchPause = false;   // perf's busy-time loop renders on its own
  let path: ((t: number) => void) | undefined, pathT = 0;
  /** Fly a straight line at `speed` m/s (default 250 m/s, ~485 kt) for `seconds`; returns hitch stats. */
  const flythrough = async (from: V3, to: V3, speed = 250, alt?: number) => {
    const d = Math.hypot(to[0] - from[0], to[1] - from[1]);
    const secs = d / speed;
    const stalls0 = world.stalls, f0 = world.frames, c0 = world.coarseFrames;
    frameMs.length = 0;
    pathT = 0;
    await new Promise<void>((done) => {
      path = (t) => {
        const f = Math.min(1, t / secs);
        const x = from[0] + (to[0] - from[0]) * f, y = from[1] + (to[1] - from[1]) * f;
        const z = alt != null ? world.heightAt(x, y) + alt : from[2] + (to[2] - from[2]) * f;
        cam.lookAt([x, y, z], [x + (to[0] - from[0]) / d * 1000, y + (to[1] - from[1]) / d * 1000, z - 60]);
        if (f >= 1) { path = undefined; done(); }
      };
    });
    const s = [...frameMs].sort((a, b) => a - b);
    const q = (p: number) => s[Math.min(s.length - 1, Math.floor(p * s.length))];
    return { seconds: secs.toFixed(1), frames: s.length, p50: q(0.5).toFixed(1), p95: q(0.95).toFixed(1), p99: q(0.99).toFixed(1),
      max: s[s.length - 1].toFixed(1), over50ms: s.filter((v) => v > 50).length, coarseFallbacks: world.stalls - stalls0,
      coarseFramePct: +((100 * (world.coarseFrames - c0)) / Math.max(1, world.frames - f0)).toFixed(2), ...world.stats };
  };

  /** Does the ground hold its sharpness in flight? Flies a leg at `alt` m, then a hard 180 deg turn, and reports for each the
   *  share of the picture drawn from a photo coarser than wanted (late %) and how much of it visibly jumped a level a
   *  second (pop %/s: 100 = the whole picture, one level). 0 and 0 is a picture that never sharpens in flight. */
  const steady = async (from: V3, heading: number, alt = 300, speed = 250, secs = 14) => {
    const out: Record<string, unknown> = {};
    const h = heading * Math.PI / 180;
    const start = (t: number) => [from[0] + Math.sin(h) * speed * t, from[1] + Math.cos(h) * speed * t];
    const look = (x: number, y: number, a: number) => { const z = world.heightAt(from[0], from[1]) + alt; cam.lookAt([x, y, z], [x + Math.sin(a) * 1000, y + Math.cos(a) * 1000, z - 120]); };
    path = () => { const [x, y] = start(0); look(x, y, h); };
    await settle(30000);
    const leg = async (name: string, T: number, at: (t: number) => void) => {
      frameMs.length = 0; pathT = 0;
      const w = world.watch = { area: 0, late: 0, pop: 0, fade: 0, level: new Map(), now: new Map() };
      const f0 = world.frames;
      await new Promise<void>((done) => { path = (t) => { at(Math.min(t, T)); if (t >= T) done(); }; });
      const s = [...frameMs].sort((a, b) => a - b), n = world.frames - f0;
      out[name] = { late_pct: +(100 * w.late / w.area).toFixed(2), pop_pct_s: +(100 * w.pop / (w.area / n) / T).toFixed(1), faded_pct_s: +(100 * w.fade / (w.area / n) / T).toFixed(1), ms_p50: +s[s.length >> 1].toFixed(1), ms_p95: +s[Math.floor(s.length * 0.95)].toFixed(1),
        over33: s.filter((v) => v > 34).length, frames: n, pages: world.stats.cPages, demand: world.stats.cDemand, fit: world.stats.detailFit };
    };
    await leg("straight", secs, (t) => { const [x, y] = start(t); look(x, y, h); });
    const [ex, ey] = start(secs), R = 1500;
    await leg("turn", Math.PI * R / speed, (t) => { const a = speed * t / R; look(ex + R * (Math.cos(h) - Math.cos(h + a)), ey - R * (Math.sin(h) - Math.sin(h + a)), h + a); });
    path = undefined; world.watch = undefined;
    return out;
  };

  // save a frame to renders/<name>.png through the dev server (reference comparisons)
  const save = async (name: string) => {
    const img = await renderer.capture();
    const c = new OffscreenCanvas(img.width, img.height);
    c.getContext("2d")!.putImageData(img, 0, 0);
    const blob = await c.convertToBlob({ type: "image/png" });
    await fetch(`/__save?name=${encodeURIComponent(name)}.png`, { method: "POST", body: blob });
    return `${name}.png ${img.width}x${img.height}`;
  };
  /** Mean sRGB colour of a 9x9 patch at fractional screen positions. */
  const probe = async (pts: Record<string, [number, number]>) => {
    const img = await renderer.capture();
    const out: Record<string, number[]> = {};
    for (const [k, [fx, fy]] of Object.entries(pts)) {
      const x = Math.floor(fx * img.width), y = Math.floor(fy * img.height);
      const a = [0, 0, 0];
      for (let j = -4; j <= 4; j++) for (let i = -4; i <= 4; i++) {
        const o = ((y + j) * img.width + x + i) * 4;
        for (let c = 0; c < 3; c++) a[c] += img.data[o + c] / 81;
      }
      out[k] = a.map(Math.round);
    }
    return out;
  };
  /** 4.4 measure: for each edge (point p, outward normal n; tools/edge_shots.py), the share of the 0-5 m band
   *  over +-halfLen m along the edge that crown envelopes of instances within `depth` m behind the edge line (and
   *  up to 8 m in front of it) cover, seen face-on. Envelopes are the variants' crown ellipsoids, scaled. */
  const edgeCover = (edges: { p: number[]; n: number[] }[], depth = 15, halfLen = 50, cell = 0.25) => {
    if (!scatter) return null;
    const vars = scatter.variantList, inst = scatter.instances();
    return edges.map(({ p, n }) => {
      const tx = -n[1], ty = n[0], W = Math.round((2 * halfLen) / cell), H = Math.round(5 / cell);
      const cov = new Uint8Array(W * H);
      for (const a of inst) for (let k = 0; k < a.length; k += 12) {
        const dx = a[k] - p[0], dy = a[k + 1] - p[1];
        const d = dx * n[0] + dy * n[1], u = dx * tx + dy * ty;
        if (d < -depth || d > 8 || Math.abs(u) > halfLen + 20) continue;
        const v = vars[a[k + 6]], sxy = a[k + 4], sz = a[k + 5];
        const rh = v.crown_radii_m[0] * sxy, rv = v.crown_radii_m[2] * sz, hc = 0.3 + v.crown_centre_m[2] * sz;
        if (hc - rv > 5) continue;
        for (let r = 0; r < H; r++) {
          const h = (r + 0.5) * cell, q = 1 - ((h - hc) / rv) ** 2;
          if (q <= 0) continue;
          const w = rh * Math.sqrt(q);
          const c0 = Math.max(0, Math.floor((u - w + halfLen) / cell)), c1 = Math.min(W - 1, Math.ceil((u + w + halfLen) / cell));
          for (let c = c0; c <= c1; c++) cov[r * W + c] = 1;
        }
      }
      let s = 0;
      for (const x of cov) s += x;
      return Math.round((1000 * s) / cov.length) / 10;
    });
  };
  // look-dev shot list (world metres from KNHK; z is height above ground): one call -> one contact sheet.
  // Hand-placed for KNHK; region-relative sets come from tools/shots.py (see useShots below).
  const LEGACY: Record<string, Shot> = {
    apron_45m: { at: [-1450, 150, 45], look: [-1330, 410, 0] },
    base_130m: { at: [-1700, -300, 130], look: [-1200, 400, 0] },
    forest_edge_25m: { at: [-1500, -80, 25], look: [-1250, -30, 5] },
    shore_30m: { at: [-1000, 1700, 30], look: [-1000, 2200, 0] },
    street_3m: { at: [-1520, 330, 3], look: [-1480, 420, 2], fov: 70 },
    overhead_400m: { at: [-1200, -600, 400], look: [-1200, -300, 0] },
    tree_20m: { at: [-1045, 421, 1.7], look: [-1045, 441, 5], fov: 60 },
    tree_8m: { at: [-1052, 435, 1.7], look: [-1045, 441, 4], fov: 60 },
    tree_40m: { at: [-1045, 400, 1.7], look: [-1045, 441, 6], fov: 40 },
    bldg_60m: { at: [-1278, -125, 1.7], look: [-1278, -58, 5], fov: 60 },
    bldg_25m: { at: [-1305, -88, 1.7], look: [-1278, -58, 4], fov: 70 },
    brick_40m: { at: [-1300, 40, 1.7], look: [-1278, -25, 5], fov: 60 },
    bldg_apron: { at: [-1380, 250, 6], look: [-1330, 410, 6], fov: 60 },
    canopy_300m: { at: [-1300, -200, 300], look: [-1300, -100, 0], fov: 40 },
    // runway 06 at KNHK (FAA end A at -877, -996; heading 049 true)
    rwy06_eye: { at: [-900, -1015, 2.5], look: [-571, -739, 1.5], fov: 70 },
    rwy06_final: { at: [-2409, -2280, 110], look: [-647, -803, 0], fov: 60 },
    rwy_tdz_20m: { at: [-648, -725, 20], look: [-509, -688, 0], fov: 70 },
    rwy_x_300m: { at: [-1500, 300, 300], look: [0, 0, 0], fov: 60 },
  };
  let shots: ShotSet = { version: 1, set: "legacy", shots: LEGACY };
  const SHOTS = () => shots.shots;
  /** Switch the shot list: a set written by tools/shots.py (reference/regions/shots/<region>/<set>.json), or "legacy". */
  const useShots = async (set: string) => {
    if (set === "legacy") { shots = { version: 1, set: "legacy", shots: LEGACY }; return Object.keys(LEGACY); }
    const r = await fetch(`/__shots/${encodeURIComponent(name)}/${encodeURIComponent(set)}.json`);
    if (!r.ok) throw new Error(`no shot set ${set} (run tools/shots.py ${name} --set ${set})`);
    const s = await r.json() as ShotSet;
    if (s.version !== 1) throw new Error(`shot set ${set}: version ${s.version}, expected 1`);
    shots = s;
    return Object.keys(s.shots);
  };
  if (params.get("shots")) await useShots(params.get("shots")!).catch((e) => console.warn(e));
  else await useShots("region").catch(() => {});

  /** Everything streamed for the current camera is resident: world tiles, forest and building tiles.
   *  Returns false if it timed out (the capture still happens, but is flagged). Calm means nothing loading over
   *  `calmFrames` drawn frames: the counters are only refreshed by a frame, so on a slow or throttled page elapsed
   *  time alone can read an old zero. */
  let drawn = 0;
  const settle = async (maxMs = 20000, calmFrames = 5, calmMs = 500) => {
    const t0 = performance.now();
    let calm0 = drawn, calmT = t0;
    while (performance.now() - t0 < maxMs) {
      await new Promise((r) => setTimeout(r, 100));
      const busy = world.stats.inflight + world.stats.queued + (world.lines.laying ? 1 : 0) + (scatter ? scatter.stats.pending + scatter.stats.missing : 0) +
        (bldgTiles ? bldgTiles.stats.pending + bldgTiles.stats.missing : 0) + (cars ? cars.stats.pending : 0) + (props ? props.stats.pending : 0);
      if (busy !== 0) { calm0 = drawn; calmT = performance.now(); }
      if (drawn - calm0 >= calmFrames && performance.now() - calmT >= calmMs) { await new Promise((r) => setTimeout(r, 300)); return true; }
    }
    return false;
  };
  /** Fixed conditions from the shot set (sun, size, frozen time); returns a function that restores the live ones. */
  const sunDirOf = (sun: { az: number; el: number }): V3 => {
    const a = sun.az * Math.PI / 180, e = sun.el * Math.PI / 180;
    return [Math.sin(a) * Math.cos(e), Math.cos(a) * Math.cos(e), Math.sin(e)];
  };
  /** a shot's own time of year: date "MM-DD", time (standard hours; instead of its sun), lying snow */
  const seasonShot = (q: { date?: string; time_h?: number; snow?: number }) => {
    if (!q.date) return;
    season.state = { on: true, doy: dayOf(q.date), snow: q.snow ?? 0 };
    if (q.time_h != null) settings.sunDir = season.sun(q.time_h);
  };
  /** the sky and time of year a set starts each shot from, so one shot's own don't stay for the next */
  let shotBase = { weather: settings.weather, season: season.state };
  const fixConditions = () => {
    const keepS = season.state;
    const keep = { sunDir: settings.sunDir, exposure: settings.exposure, size: settings.size, hfov, time: renderer.frozenTime, weather: settings.weather };
    settings.weather = weatherOf(shots.weather, shots.clouds);
    seasonShot(shots);
    if (shots.sun) settings.sunDir = sunDirOf(shots.sun);
    if (shots.size) settings.size = shots.size;
    renderer.frozenTime = shots.time ?? 0;
    shotBase = { weather: settings.weather, season: season.state };
    return () => { settings.sunDir = keep.sunDir; settings.exposure = keep.exposure; settings.size = keep.size; settings.weather = keep.weather; hfov = keep.hfov; renderer.frozenTime = keep.time; season.state = keepS; };
  };
  /** Put the camera on a shot (z above the finest resident ground) and wait until everything has streamed in. */
  const placeShot = async (q: Shot, wait = settle) => {
    const gz = (x: number, y: number) => groundAt(x, y);
    const place = () => cam.lookAt([q.at[0], q.at[1], gz(q.at[0], q.at[1]) + q.at[2]], [q.look[0], q.look[1], gz(q.look[0], q.look[1]) + q.look[2]]);
    hfov = q.fov ?? 75;
    if (q.sun) settings.sunDir = sunDirOf(q.sun);
    else if (shots.sun) settings.sunDir = sunDirOf(shots.sun);
    season.state = shotBase.season; seasonShot(shots); seasonShot(q);
    settings.weather = q.weather || shots.weather ? weatherOf(q.weather ?? shots.weather, shots.clouds) : shotBase.weather;
    if (shots.exposure) settings.exposure = q.exposure ?? (q.at[2] <= shots.exposure.split_m ? shots.exposure.ground : shots.exposure.air);
    else if (q.exposure != null) settings.exposure = q.exposure;
    // ground height comes from the finest resident tile: re-place until it stops changing (finer tiles arrive)
    let complete = false;
    for (let k = 0, z0 = NaN; k < 6; k++) {
      place(); complete = await wait();
      const z = gz(q.at[0], q.at[1]);
      if (Math.abs(z - z0) < 0.05) break;
      z0 = z;
    }
    // Forest tiles take slots in arrival order while the camera is still moving onto finer ground, and tree
    // instance order (hence draw order between overlapping leaves) follows the slots. Regrow from the final
    // camera so slots fill in pure distance order: the capture no longer depends on timing or earlier shots.
    if (scatter) { scatter.reset(); complete = await wait(); }
    const meter = await renderer.readMeter();
    return { complete, pos: [...cam.pos] as V3, yaw: cam.yaw, pitch: cam.pitch, hfov, exposure: settings.exposure,
      meter_lum: +meter.lum.toFixed(4), meter_gain: +meter.gain.toFixed(3), groundAt: gz(q.at[0], q.at[1]), lookGround: gz(q.look[0], q.look[1]) };
  };
  /** Capture until two frames 0.5 s apart agree (< 0.2% of pixels differ by more than 8/255). Streaming stats can
   *  read "done" a few frames before everything is drawn (seen 2026-12-15: forest shadows without their trees),
   *  so one frame isn't proof. Gives up after 8 tries and returns the last frame with a warning. */
  const stableCapture = async () => {
    let a = await renderer.capture();
    for (let k = 0; k < 8; k++) {
      await new Promise((r) => setTimeout(r, 500));
      const b = await renderer.capture();
      let n = 0, m = 0;
      for (let p = 0; p < a.data.length; p += 16) {
        m++;
        if (Math.abs(a.data[p] - b.data[p]) > 8 || Math.abs(a.data[p + 1] - b.data[p + 1]) > 8 || Math.abs(a.data[p + 2] - b.data[p + 2]) > 8) n++;
      }
      if (n / m < 0.002) return b;
      a = b;
    }
    console.warn("stableCapture: frames still changing after 8 tries");
    return a;
  };
  const pngBlob = async (img: ImageData) => {
    const c = new OffscreenCanvas(img.width, img.height);
    c.getContext("2d")!.putImageData(img, 0, 0);
    return c.convertToBlob({ type: "image/png" });
  };
  const post = (path: string, body: Blob | string) => fetch(`/__save?name=${encodeURIComponent(path)}`, { method: "POST", body });
  /** Capture every shot of the current set: renders/<tag>/<shot>.png each, renders/<tag>/shots.json (cameras and
   *  conditions, for tools/metrics.py) and one labelled grid, renders/sheet_<tag>.png. */
  const sheet = async (tag = "dev", names = Object.keys(SHOTS())) => {
    const cols = 3, rows = Math.ceil(names.length / cols);
    let out: OffscreenCanvas | undefined, g: OffscreenCanvasRenderingContext2D | undefined;
    const restore = fixConditions();
    const record: Record<string, unknown> = {};
    try {
      for (let n = 0; n < names.length; n++) {
        const q = SHOTS()[names[n]];
        if (!q) throw new Error(`no shot ${names[n]} in set ${shots.set}`);
        const cam0 = await placeShot(q);
        const img = await stableCapture();
        record[names[n]] = { ...q, ...cam0, size: [img.width, img.height], texelsPerPx: { ...world.texelsPerPx }, colourPages: world.stats.cPages };
        if (!cam0.complete) console.warn(`sheet ${tag}: ${names[n]} captured before streaming finished`);
        await post(`${tag}/${names[n]}.png`, await pngBlob(img));
        // the grid is a half-size overview (full-size shots are saved above): a full-size 3x8 grid of 1280x800
        // frames is ~100 MB of canvas and ran the GPU process out of memory on the 8 GB machine
        const tw = img.width >> 1, th = img.height >> 1;
        if (!out) { out = new OffscreenCanvas(tw * cols, th * rows); g = out.getContext("2d")!; }
        const bmp = await createImageBitmap(img);
        const x = (n % cols) * tw, y = Math.floor(n / cols) * th;
        g!.drawImage(bmp, x, y, tw, th);
        bmp.close();
        g!.font = "14px monospace"; g!.fillStyle = "#000a"; g!.fillRect(x, y, 170, 20); g!.fillStyle = "#fff"; g!.fillText(names[n], x + 4, y + 15);
      }
    } finally { restore(); }
    const meta = { world: name, set: shots.set, sun: shots.sun, size: shots.size, time: shots.time ?? 0, centre: shots.centre,
      captured: new Date().toISOString(), shots: record };
    await post(`${tag}/shots.json`, JSON.stringify(meta, null, 1));
    await post(`sheet_${tag}.png`, await out!.convertToBlob({ type: "image/png" }));
    return `renders/sheet_${tag}.png`;
  };
  /** Per-shot performance: frame interval, CPU time, GPU ms per pass, streamed content and memory, averaged over
   *  `frames` frames after streaming settles. Saved to renders/<tag>/perf.json. Only meaningful with the window in
   *  front (a hidden page throttles requestAnimationFrame). */
  const perf = async (tag = "perf", names = Object.keys(SHOTS()), frames = 300) => {
    const restore = fixConditions();
    const outp: Record<string, unknown> = {};
    try {
      for (const n of names) {
        const q = SHOTS()[n];
        if (!q) throw new Error(`no shot ${n} in set ${shots.set}`);
        const cam0 = await placeShot(q);
        frameMs.length = 0; cpuMs.length = 0;
        const gpuSum: Record<string, number> = {};
        let gpuN = 0;
        let hiddenFrames = 0;
        while (frameMs.length < frames) {
          // a hidden page throttles animation frames: the numbers would be meaningless, so stop and say so
          if (document.visibilityState !== "visible") throw new Error(`perf ${tag}: page hidden during ${n}; keep the window in front`);
          if (!document.hasFocus()) hiddenFrames++;
          await new Promise((r) => requestAnimationFrame(() => r(0)));
          for (const [k, v] of Object.entries(renderer.gpuTimes)) gpuSum[k] = (gpuSum[k] ?? 0) + v;
          gpuN++;
        }
        const pct = (a: number[], p: number) => { const s = [...a].sort((x, y) => x - y); return s[Math.min(s.length - 1, Math.floor(p * s.length))]; };
        const r1 = (v: number) => Math.round(v * 100) / 100;
        // busy time: GPU throughput with the animation loop paused. Not rounded to whole vsync intervals the way
        // the frame interval is (a frame just over 16.7 ms shows as 33 there).
        const busy: number[] = [];
        benchPause = true;
        try {
          const gz = groundAt(cam.pos[0], cam.pos[1]);
          // 5 batches of 12 frames queued back to back, one wait each: GPU throughput per frame, no idle gaps
          renderer.render(cam, settings, gz, 1 / 60);
          await gpu.device.queue.onSubmittedWorkDone();
          for (let b = 0; b < 5; b++) {
            const t0 = performance.now();
            for (let k = 0; k < 12; k++) renderer.render(cam, settings, gz, 1 / 60);
            await gpu.device.queue.onSubmittedWorkDone();
            busy.push((performance.now() - t0) / 12);
          }
        } finally { benchPause = false; }
        const mem = (performance as any).memory;
        outp[n] = {
          complete: cam0.complete, agl: r1(cam0.pos[2] - cam0.groundAt), unfocused_frames: hiddenFrames,
          frame_ms: { p50: r1(pct(frameMs.slice(1), 0.5)), p95: r1(pct(frameMs.slice(1), 0.95)), max: r1(Math.max(...frameMs.slice(1))) },
          fps: r1(1000 / pct(frameMs.slice(1), 0.5)),
          busy_ms: { p50: r1(pct(busy, 0.5)), p90: r1(pct(busy, 0.9)) },
          cpu_ms: { mean: r1(cpuMs.reduce((a, b) => a + b, 0) / cpuMs.length), p95: r1(pct(cpuMs, 0.95)) },
          gpu_ms: Object.fromEntries(Object.entries(gpuSum).map(([k, v]) => [k, r1(v / gpuN)])),
          world: { ...world.stats }, scatter: scatter && { ...scatter.stats }, buildings: bldgTiles && { ...bldgTiles.stats },
          gpu_mb: { textures: r1(gpuBytes.textures / 2 ** 20), buffers: r1(gpuBytes.buffers / 2 ** 20) },
          js_heap_mb: mem ? r1(mem.usedJSHeapSize / 2 ** 20) : null,
        };
      }
    } finally { restore(); }
    const meta = { world: name, set: shots.set, size: [canvas.width, canvas.height], visible: document.visibilityState,
      focused: document.hasFocus(), ua: navigator.userAgent, captured: new Date().toISOString(), frames, shots: outp };
    await post(`${tag}/perf.json`, JSON.stringify(meta, null, 1));
    return meta;
  };
  /** What does a feature cost? Interleaved A/B on one shot: each variant is applied, timed as GPU throughput over
   *  `n` frames, undone, round after round, so heat and background load hit every variant alike (the fanless M1
   *  drifts by 30 % and more over a perf run). Returns the median ms per frame of each, base first (WORKPLAN 12.2). */
  const ablate = async (shot: string | null, variants: Record<string, [() => void, () => void]>, rounds = 7, n = 8) => {
    const restore = fixConditions();
    const t: Record<string, number[]> = {};
    try {
      if (shot) await placeShot(SHOTS()[shot]);
      const all: [string, () => void, () => void][] = [["base", () => {}, () => {}], ...Object.entries(variants).map(([k, v]) => [k, ...v] as [string, () => void, () => void])];
      benchPause = true;
      const gz = groundAt(cam.pos[0], cam.pos[1]);
      const run = async (k: number) => {
        const t0 = performance.now();
        for (let i = 0; i < k; i++) renderer.render(cam, settings, gz, 1 / 60);
        await gpu.device.queue.onSubmittedWorkDone();
        return (performance.now() - t0) / k;
      };
      for (let r = 0; r < rounds; r++) for (const [name, on, off] of all) {
        on();
        await run(2);
        (t[name] ??= []).push(await run(n));
        off();
      }
    } finally { benchPause = false; restore(); }
    return Object.fromEntries(Object.entries(t).map(([k, v]) => [k, +v.sort((a, b) => a - b)[v.length >> 1].toFixed(2)]));
  };
  /** Snapshot gallery (renders/snapshots/<region>/, wiped and rebuilt by tools/snapshots.py): a small curated set per
   *  region. Terrain names come from the current shot set; in flight mode (?fly=approach) the names are jet views
   *  (outside orbits, wingtip vapour, cockpit). A "@sunset" suffix puts the sun 5 deg up in the west-southwest, with
   *  the exposure raised (there is no auto-exposure yet); "@night" (jet views) puts it 20 deg down. With &shots=night the
   *  terrain names are that set's, saved as night_<name>; &shots=season likewise. */
  const SUNSET = { az: 255, el: 5 }, SUNSET_EXPOSURE = 3, NIGHT = { az: 280, el: -20 };
  const SNAP_NIGHT: Record<string, string[]> = { pax: ["field_dusk", "town_400m", "short_final_06"], nyc: ["skyline_1500m", "manhattan_300m", "suburb_150m"] };
  const SNAP_DEFAULT: Record<string, { terrain: string[]; jet: string[] }> = {
    pax: { terrain: ["region_5000m", "forest_150m", "shore_30m", "region_1500m@sunset"], jet: ["jet_quarter_front", "jet_vapor_rear", "jet_side@sunset", "jet_cockpit@night"] },
    boulder: { terrain: ["region_1500m", "forest_150m", "rwy_final"], jet: ["jet_side", "jet_vapor_side", "jet_quarter_front@sunset"] },
    nyc: { terrain: ["skyline_1500m", "canyon_30m", "row_street_15m", "skyline_1500m@sunset"], jet: ["jet_chase", "jet_rear_low@sunset", "jet_cockpit"] },
  };
  const snapshots = async (names?: string[]) => {
    const dir = `snapshots/${name}`;
    const done: { file: string; loaded: boolean; wait_s: number }[] = [];
    // gallery pictures are worth waiting for: up to 3 min for nothing to load over 2 s, then until frames agree
    const settleFull = () => settle(180000, 20, 2000);
    const shoot = async (file: string, loaded: boolean, t0: number) => {
      await post(`${dir}/${file}.png`, await pngBlob(await stableCapture()));
      const rec = { file, loaded, wait_s: Math.round((performance.now() - t0) / 1000) };
      if (!loaded) console.warn(`snapshots: ${file} captured before streaming finished`);
      console.log("snapshot", JSON.stringify(rec));
      done.push(rec);
    };
    const wait = (ms: number) => new Promise((r) => setTimeout(r, ms));
    const split = (n: string) => { const [base, tag] = n.split("@"); return { base, sunset: tag === "sunset", night: tag === "night", file: tag ? `${base}_${tag}` : base }; };
    if (flight) {
      const views: Record<string, { yaw: number; pitch: number; dist: number; fov: number }> = {
        jet_chase: { yaw: 0.0, pitch: 0.2, dist: 32, fov: 60 },
        jet_quarter_front: { yaw: 2.5, pitch: 0.28, dist: 30, fov: 55 },
        jet_side: { yaw: -1.57, pitch: 0.08, dist: 34, fov: 50 },
        jet_front_low: { yaw: 3.0, pitch: -0.12, dist: 28, fov: 50 },
        jet_rear_low: { yaw: 0.45, pitch: -0.1, dist: 26, fov: 55 },
        jet_quarter_rear: { yaw: -0.8, pitch: 0.14, dist: 38, fov: 55 },
        jet_high: { yaw: -1.2, pitch: 0.4, dist: 90, fov: 60 },
        // wingtip vapour: a humid day on the flapped approach makes the tip vortices condense (simulated, not forced)
        jet_vapor_rear: { yaw: 0.55, pitch: 0.12, dist: 30, fov: 55 },
        jet_vapor_side: { yaw: -1.25, pitch: 0.18, dist: 45, fov: 50 },
        jet_vapor_quarter: { yaw: 2.6, pitch: 0.12, dist: 40, fov: 55 },
      };
      const list = names ?? SNAP_DEFAULT[name]?.jet ?? ["jet_chase", "jet_side", "jet_vapor_rear", "jet_cockpit"];
      const keep = { sun: settings.sunDir, hum: flight.humidity, hfov, exp: settings.exposure, paused: flight.paused, time: renderer.frozenTime, size: settings.size };
      settings.size = shots.size ?? [1280, 800];
      try {
        for (const n of list) {
          const t0 = performance.now();
          const { base, sunset, night, file } = split(n);
          if (base !== "jet_cockpit" && !views[base]) continue;
          const vapor = base.startsWith("jet_vapor");
          settings.sunDir = sunset ? sunDirOf(SUNSET) : night ? sunDirOf(NIGHT) : keep.sun;
          settings.exposure = keep.exp * (sunset ? SUNSET_EXPOSURE : 1);
          flight.humidity = vapor ? 1 : keep.hum;
          // the approach flies open-loop: restart from 3 nm out for every frame; vapour trails need a few seconds to stream out
          // load the start of the approach with the jet held, fly the few seconds, then hold it again and load the rest
          renderer.frozenTime = keep.time;
          flight.restart();
          flight.paused = true;
          await settleFull();
          flight.paused = false;
          await wait(vapor ? 5000 : 1000);
          flight.paused = true;
          if (base === "jet_cockpit") { flight.setCamera("cockpit"); flight.setLook(0, -0.12); flight.setHead(0, 0, 0); hfov = 75; }
          else {
            const v = views[base];
            flight.setCamera("orbit", { yaw: v.yaw, pitch: v.pitch, dist: v.dist, fwd: 0, up: 0, right: 0 });
            hfov = v.fov;
          }
          renderer.frozenTime = 0;                      // still water, so frames can be compared
          await shoot(file, await settleFull(), t0);
        }
      } finally { settings.sunDir = keep.sun; settings.exposure = keep.exp; flight.humidity = keep.hum; hfov = keep.hfov; flight.paused = keep.paused; renderer.frozenTime = keep.time; settings.size = keep.size; flight.setCamera("chase"); }
      return done;
    }
    const own = shots.set === "night" || shots.set === "season";      // sets saved under their own name
    const list = names ?? (shots.set === "night" ? SNAP_NIGHT[name] : own ? Object.keys(shots.shots).filter((k) => !k.startsWith("sat_")) : undefined) ?? SNAP_DEFAULT[name]?.terrain ?? ["region_5000m", "region_1500m", "forest_150m"];
    const sky = settings.weather, restore = fixConditions();
    settings.weather = shotBase.weather = sky;       // the gallery shows the sky as flown
    try {
      for (const n of list) {
        const { base, sunset, file } = split(n);
        const q = SHOTS()[base];
        if (!q) continue;
        const exp = q.exposure ?? (shots.exposure ? (q.at[2] <= shots.exposure.split_m ? shots.exposure.ground : shots.exposure.air) : settings.exposure);
        const t0 = performance.now();
        const c = await placeShot(sunset ? { ...q, sun: SUNSET, exposure: exp * SUNSET_EXPOSURE } : q, settleFull);
        await shoot(own ? `${shots.set}_${file}` : file, c.complete, t0);
      }
    } finally { restore(); }
    return done;
  };
  // jet look-dev: orbit views matching the reference photos, one labelled sheet
  const JET_VIEWS: Record<string, { yaw: number; pitch: number; dist: number; fov: number; fwd?: number; up?: number; right?: number }> = {
    side_r: { yaw: -1.62, pitch: 0.03, dist: 26, fov: 45 },
    front: { yaw: Math.PI, pitch: 0.04, dist: 20, fov: 45 },
    q_front_l: { yaw: 2.3, pitch: 0.32, dist: 24, fov: 45 },
    q_rear_r: { yaw: -0.65, pitch: 0.42, dist: 24, fov: 45 },
    top: { yaw: 0.0, pitch: 1.45, dist: 30, fov: 45 },
    rear: { yaw: 0.0, pitch: 0.05, dist: 20, fov: 45 },
    // close-ups (fwd shifts the orbit centre along the body, m)
    nose_close: { yaw: 2.6, pitch: 0.15, dist: 9, fov: 40, fwd: 5 },
    wing_close: { yaw: -1.2, pitch: 0.5, dist: 10, fov: 40, fwd: -1 },
    tail_close: { yaw: -0.5, pitch: 0.25, dist: 10, fov: 40, fwd: -5 },
    // matches PD Navy photo r6 (high front-right 3/4) and r1 (overhead from the nose)
    ref_r6: { yaw: 2.45, pitch: 0.42, dist: 26, fov: 40 },
    ref_r3: { yaw: 0.35, pitch: 0.06, dist: 22, fov: 35 },
    rear_low: { yaw: 0.0, pitch: 0.12, dist: 14, fov: 45 },
    rear_q: { yaw: -0.6, pitch: 0.3, dist: 12, fov: 45, fwd: -4 },
    ref_r1: { yaw: 3.14, pitch: 1.05, dist: 20, fov: 45, fwd: 3 },
    // landing gear (long lens; up shifts the orbit centre down to the gear)
    g_main_side: { yaw: -1.5708, pitch: -0.02, dist: 25, fov: 9, fwd: -0.85, up: -2.0 },
    g_nose_side: { yaw: -1.5708, pitch: -0.02, dist: 25, fov: 9, fwd: 4.55, up: -1.9 },
    g_front: { yaw: Math.PI, pitch: -0.02, dist: 40, fov: 8, up: -1.6 },
    g_main_q: { yaw: -2.4, pitch: -0.04, dist: 25, fov: 9, fwd: -0.85, up: -2.0 },
    g_nose_q: { yaw: -2.4, pitch: -0.04, dist: 25, fov: 8, fwd: 4.55, up: -1.9 },
    g_main_rq: { yaw: -0.8, pitch: -0.04, dist: 25, fov: 9, fwd: -0.85, up: -2.0 },
    // radome close-ups and the chase-cam angle the nose complaints came from
    user_q: { yaw: Math.PI - 0.55, pitch: 0.12, dist: 9, fov: 40, fwd: 4 },
    n_side: { yaw: -1.5708, pitch: 0.02, dist: 6, fov: 40, fwd: 9.5 },
    n_q: { yaw: 2.5, pitch: 0.35, dist: 6, fov: 40, fwd: 9.5 },
    n_low: { yaw: 2.2, pitch: -0.05, dist: 6, fov: 40, fwd: 9.5 },
    // paint / panel-map / detail close-ups (2026-12-10)
    d_aft_top: { yaw: -0.25, pitch: 0.75, dist: 7, fov: 40, fwd: -3.6 },
    d_nose_side: { yaw: -1.95, pitch: 0.12, dist: 7, fov: 40, fwd: 6.8 },
    d_radome: { yaw: -2.05, pitch: 0.12, dist: 5.5, fov: 40, fwd: 8.9, up: -0.15 },
    d_fin: { yaw: -1.25, pitch: 0.25, dist: 6.5, fov: 40, fwd: -3.8, up: 1.0 },
    d_wing_top: { yaw: -1.0, pitch: 0.9, dist: 9, fov: 40, fwd: -1.2 },
    d_nacelle_side: { yaw: -1.35, pitch: 0.05, dist: 6.5, fov: 40, fwd: -3.0 },
  };
  const cpuMs: number[] = [];
  const jetSheet = async (tag = "jet", names = Object.keys(JET_VIEWS)) => {
    if (!flight) return "no flight";
    const cols = 3;
    let out: OffscreenCanvas | undefined, g: OffscreenCanvasRenderingContext2D | undefined;
    for (let n = 0; n < names.length; n++) {
      const v = JET_VIEWS[names[n]];
      flight.setCamera("orbit", { yaw: v.yaw, pitch: v.pitch, dist: v.dist, fwd: v.fwd ?? 0, up: v.up ?? 0, right: v.right ?? 0 });
      hfov = v.fov;
      await new Promise((r) => setTimeout(r, 600));
      const img = await renderer.capture();
      if (!out) { out = new OffscreenCanvas(img.width * cols, img.height * Math.ceil(names.length / cols)); g = out.getContext("2d")!; }
      const c = new OffscreenCanvas(img.width, img.height);
      c.getContext("2d")!.putImageData(img, 0, 0);
      const x = (n % cols) * img.width, y = Math.floor(n / cols) * img.height;
      g!.drawImage(c, x, y);
      g!.font = "14px monospace"; g!.fillStyle = "#000a"; g!.fillRect(x, y, 120, 20); g!.fillStyle = "#fff"; g!.fillText(names[n], x + 4, y + 15);
    }
    const blob = await out!.convertToBlob({ type: "image/png" });
    await fetch(`/__save?name=jet_${encodeURIComponent(tag)}.png`, { method: "POST", body: blob });
    return `renders/jet_${tag}.png`;
  };
  /** one orbit view of the jet as a single full-resolution PNG (renders/<name>.png), for display stills */
  const still = async (name: string, v: { yaw: number; pitch: number; dist: number; fov: number; fwd?: number; up?: number; right?: number }, wait = 900) => {
    if (!flight) return "no flight";
    flight.setCamera("orbit", { yaw: v.yaw, pitch: v.pitch, dist: v.dist, fwd: v.fwd ?? 0, up: v.up ?? 0, right: v.right ?? 0 });
    hfov = v.fov;
    await new Promise((r) => setTimeout(r, wait));
    const img = await renderer.capture();
    const c = new OffscreenCanvas(img.width, img.height);
    c.getContext("2d")!.putImageData(img, 0, 0);
    const blob = await c.convertToBlob({ type: "image/png" });
    await fetch(`/__save?name=${encodeURIComponent(name)}.png`, { method: "POST", body: blob });
    return `renders/${name}.png`;
  };
  // cockpit look-dev: fixed head poses from the design eye (yaw + right, pitch + up, radians), one sheet
  const PIT_VIEWS: Record<string, { yaw: number; pitch: number; fov: number; head?: [number, number, number] }> = {
    eye: { yaw: 0, pitch: -0.16, fov: 75 },
    panel: { yaw: 0, pitch: -0.62, fov: 62 },
    ufc_ddi: { yaw: -0.15, pitch: -0.42, fov: 34 },
    lower: { yaw: 0.08, pitch: -0.78, fov: 34 },
    left: { yaw: -1.0, pitch: -0.85, fov: 70 },
    right: { yaw: 1.0, pitch: -0.85, fov: 70 },
  };
  const pitSheet = async (tag = "dev", names = Object.keys(PIT_VIEWS)) => {
    if (!flight) return "no flight";
    flight.setCamera("cockpit");
    const cols = 3;
    let out: OffscreenCanvas | undefined, g: OffscreenCanvasRenderingContext2D | undefined;
    for (let n = 0; n < names.length; n++) {
      const v = PIT_VIEWS[names[n]];
      flight.setLook(v.yaw, v.pitch);
      flight.setHead(...(v.head ?? [0, 0, 0]));
      hfov = v.fov;
      await new Promise((r) => setTimeout(r, 500));
      const img = await renderer.capture();
      if (!out) { out = new OffscreenCanvas(img.width * cols, img.height * Math.ceil(names.length / cols)); g = out.getContext("2d")!; }
      const c = new OffscreenCanvas(img.width, img.height);
      c.getContext("2d")!.putImageData(img, 0, 0);
      const x = (n % cols) * img.width, y = Math.floor(n / cols) * img.height;
      g!.drawImage(c, x, y);
      g!.font = "14px monospace"; g!.fillStyle = "#000a"; g!.fillRect(x, y, 120, 20); g!.fillStyle = "#fff"; g!.fillText(names[n], x + 4, y + 15);
    }
    const blob = await out!.convertToBlob({ type: "image/png" });
    await fetch(`/__save?name=pit_${encodeURIComponent(tag)}.png`, { method: "POST", body: blob });
    flight.setLook(0, -0.16); flight.setHead(0, 0, 0); hfov = 75;
    return `renders/pit_${tag}.png`;
  };
  // the weather moves from what it is to a named sky over some seconds, in steps (each remakes the cloud and shadow maps)
  let weatherTo: { from: Weather; to: Weather; t: number; secs: number } | undefined;
  let snowDate = false;
  const setWeather = (name: string, secs = 0) => {
    const to = weatherOf(name);
    // falling snow belongs to midwinter: with no date chosen the ground lies white under it, and is summer again after it
    if (name === "snow" && !season.state.on) { season.state = { on: true, doy: 20, snow: 0.7 }; snowDate = true; }
    else if (name !== "snow" && snowDate) { season.state = { on: false, doy: season.state.doy, snow: 0 }; snowDate = false; }
    if (secs <= 0) { settings.weather = to; weatherTo = undefined; } else weatherTo = { from: settings.weather ?? to, to, t: 0, secs };
  };
  // sun panel (always shown, also in flight where the HUD panel is hidden; ` hides it): azimuth, elevation, exposure
  {
    const box = document.createElement("div");
    box.style.cssText = "position:fixed;right:10px;bottom:10px;background:rgba(12,14,18,0.72);padding:8px 10px;border-radius:6px;width:260px;z-index:10";
    const toDeg = 180 / Math.PI;
    let az = Math.atan2(settings.sunDir[0], settings.sunDir[1]) * toDeg, el = Math.asin(settings.sunDir[2]) * toDeg;
    const upd = () => {
      const a = az / toDeg, e = el / toDeg;
      settings.sunDir = [Math.sin(a) * Math.cos(e), Math.cos(a) * Math.cos(e), Math.sin(e)];
    };
    const sync: (() => void)[] = [];      // the sliders after something else has moved what they show
    const row = (label: string, min: number, max: number, step: number, get: () => number, set: (v: number) => void, show = (v: number) => v.toFixed(step < 1 ? 1 : 0)) => {
      const l = document.createElement("label");
      l.style.cssText = "display:flex;align-items:center;gap:6px;margin:2px 0";
      const name = document.createElement("span"); name.textContent = label; name.style.width = "62px";
      const i = document.createElement("input");
      Object.assign(i, { type: "range", min, max, step, value: String(get()) });
      i.style.flex = "1";
      const v = document.createElement("span"); v.style.width = "46px"; v.style.whiteSpace = "nowrap"; v.style.textAlign = "right";
      v.textContent = show(get());
      i.oninput = () => { set(Number(i.value)); for (const f of sync) f(); };
      sync.push(() => { i.value = String(get()); v.textContent = show(get()); });
      // keep the arrow keys for flying: let go of the slider once it is set
      i.onchange = () => i.blur();
      l.append(name, i, v);
      box.appendChild(l);
    };
    row("sun az", 0, 360, 1, () => (az + 360) % 360, (v) => { az = v; upd(); });
    row("sun el", -5, 90, 0.5, () => el, (v) => { el = v; upd(); });
    row("exposure", 1, 40, 0.5, () => settings.exposure, (v) => (settings.exposure = v));
    // the date moves the sun, the trees and the ground; the hour only the sun
    let hour = Number(params.get("time") ?? 12);
    const bySun = () => { settings.sunDir = season.sun(hour); az = Math.atan2(settings.sunDir[0], settings.sunDir[1]) * toDeg; el = Math.asin(settings.sunDir[2]) * toDeg; };
    const pick = (label: string, names: string[], value: string, on: (v: string) => void) => {
      const l = document.createElement("label");
      l.style.cssText = "display:flex;align-items:center;gap:6px;margin:2px 0";
      const t = document.createElement("span"); t.textContent = label; t.style.width = "62px";
      const e = document.createElement("select");
      e.style.cssText = "flex:1;background:#20242c;color:#fff;border:1px solid #555;border-radius:3px";
      for (const k of names) e.add(new Option(k, k));
      e.value = value;
      e.onchange = () => { on(e.value); e.blur(); };
      l.append(t, e); box.appendChild(l);
      return e;
    };
    // a season by name; "winter" is bare trees and brown grass with no snow lying below the mountains' own
    const asked = params.get("season") === "snow" ? "winter, snow" : params.get("season") ?? "";
    const seasonSel = pick("season", SEASONS, season.state.on ? SEASONS.includes(asked) ? asked : "" : "summer", (v) => {
      season.state = season.named(v)!; snowDate = false;
      bySun(); for (const f of sync) f();
    });
    // the menu names whatever is set, or nothing when the sliders are between seasons; with no date it is summer
    sync.push(() => {
      const s = season.state;
      seasonSel.value = !s.on ? "summer" : SEASONS.find((k) => { const n = season.named(k)!; return n.on && n.doy === s.doy && n.snow === s.snow; }) ?? "";
    });
    row("date", 1, 365, 1, () => season.state.doy, (v) => { season.state = { ...season.state, on: true, doy: v }; bySun(); }, (v) => dateOf(v));
    row("hour", 0, 24, 0.25, () => hour, (v) => { hour = v; bySun(); }, (v) => `${Math.floor(v)}:${String(Math.round((v % 1) * 60)).padStart(2, "0")}`);
    row("snow", 0, 1, 0.05, () => season.state.snow, (v) => { season.state = { ...season.state, on: true, doy: season.state.on ? season.state.doy : 20, snow: v }; });
    // named skies: picking one lets the weather change over half a minute; shift-pick at once
    pick("weather", Object.keys(WEATHER), params.get("weather") ?? "fair", (v) => { setWeather(v, 12); for (const f of sync) f(); });
    row("clouds", 0, 1.4, 0.1, () => settings.weather?.cover ?? 0, (v) => { weatherTo = undefined; settings.weather = { ...(settings.weather ?? WEATHER.fair), cover: v }; });
    document.body.appendChild(box);
    window.addEventListener("keydown", (e) => { if (e.code === "Backquote" && !e.repeat) box.style.display = box.style.display === "none" ? "" : "none"; });
  }
  (window as any).sim = { season, setFov: (v: number) => { hfov = v; }, setWeather, WEATHER, cars, docks, landmarks, props, obstacles, snapshots, edgeCover, pitSheet, PIT_VIEWS, jetSheet, JET_VIEWS, still, sheet, perf, ablate, useShots, get SHOTS() { return SHOTS(); }, get shotSet() { return shots; }, gpuBytes, cam, settings, renderer, world, trees, scatter, bldgTiles, buildings, terrains, setPreset, flythrough, steady, frameMs, save, probe, flight };

  // the repeatable flight (flighttest.ts, WORKPLAN 21.1): ?ft=all, or sim.ft from the console with &ft=0
  if (flight && params.get("ft") != null) { const { flightTest } = await import("./flighttest"); const sim = (window as any).sim; if (params.get("ft") === "0") params.delete("ft"); sim.ft = flightTest(sim, name, params); }

  /** Ground height: the AOI terrain where it covers the point, else the streamed world. */
  function groundAt(x: number, y: number) {
    for (let k = 0; k < terrains.length; k++) {
      const h = holes[k];
      if (x > h[0] && x < h[2] && y > h[1] && y < h[3]) return terrains[k].heightAt(x - h[0] + 1, y - h[3] - 1);
    }
    return world.heightAt(x, y);
  }
  let last = performance.now(), fpsT = 0, frames = 0, fps = 0;
  const frame = (now: number) => {
    if (benchPause) { last = now; requestAnimationFrame(frame); return; }
    const dtMs = now - last;
    const dt = Math.min(0.1, dtMs / 1000);
    last = now;
    frameMs.push(dtMs);
    if (flight) flight.update(dt);
    else if (path) { pathT += dt; path(pathT); } else cam.update(dt);
    cam.aspect = settings.size ? settings.size[0] / settings.size[1] : canvas.clientWidth / canvas.clientHeight;
    cam.setHorizontalFov(hfov);
    const gz = groundAt(cam.pos[0], cam.pos[1]);
    const c0 = performance.now();
    if (flight) {
      const w = settings.weather, f = renderer.flash, under = w && cam.pos[2] - (settings.cloudGround ?? 0) < w.base;
      flight.audio.sky.rain = w && under ? w.rain * (1 - 0.5 * w.storm) : 0;
      if (f && f.glow > 0) { flight.audio.sky.stroke = f.seed; flight.audio.sky.dist = Math.hypot(f.x - cam.pos[0], f.y - cam.pos[1]); }
    }
    if (weatherTo) {
      const w = weatherTo, k0 = Math.floor(w.t * 8); w.t += dt;
      const f = Math.min(1, w.t / w.secs);
      if (Math.floor(w.t * 8) !== k0 || f >= 1) settings.weather = mixWeather(w.from, w.to, f * f * (3 - 2 * f));
      if (f >= 1) weatherTo = undefined;
    }
    settings.cloudGround = Math.max(0, Math.round(world.heightAt(0, 0) / 50) * 50);
    if ((settings.weather?.rain ?? 0) > 0 && cam.pos[2] - gz < 12) {
      const [x, y] = cam.pos;
      settings.groundSlope = [(groundAt(x + 4, y) - groundAt(x - 4, y)) / 8, (groundAt(x, y + 4) - groundAt(x, y - 4)) / 8];
    }
    renderer.render(cam, settings, gz, dt);
    drawn++;
    cpuMs.push(performance.now() - c0);
    if (cpuMs.length > 4000) cpuMs.splice(0, 2000);
    frames++; fpsT += dt;
    if (fpsT > 0.5) { fps = frames / fpsT; frames = 0; fpsT = 0; }
    const st = world.stats;
    status.textContent = `${fps.toFixed(0)} fps  ${canvas.width}x${canvas.height}\n` +
      `pos ${cam.pos.map((v) => v.toFixed(0)).join(", ")}  agl ${(cam.pos[2] - gz).toFixed(0)} m\n` +
      `speed ${cam.speed.toFixed(0)} m/s  ${st.nodes} nodes ${(st.tris / 1e6).toFixed(2)}M tris\n` +
      `pages h ${st.hPages} c ${st.cPages}  loading ${st.inflight}+${st.queued}`;
    requestAnimationFrame(frame);
  };
  requestAnimationFrame(frame);
}
