// A repeatable flight (WORKPLAN 21.1): fixed jet paths flown in real time through the live loop, at the window's own size and
// the page's own settings, so what is timed is what a player gets. Timing only; nothing here changes the picture.
//   ?region=pax&fly=air&ft=low,cross,approach,turn   which paths (ft=all)
//   &fttag=old     name of the result, saved as ft_<tag>_<region>.json through /__save
//   &ftsoak=600    fly that many seconds round the same paths first (a hot machine)
//   &ftrep=2       each path that many times
//   &ftoff=trees,shadows,clouds,bldg,terrain   leave these out of the picture: what they cost in flight
/* eslint-disable @typescript-eslint/no-explicit-any */
type V3 = [number, number, number];
interface Path { cam: "chase" | "cockpit"; secs: number; speed: number; agl: number; from: [number, number]; hdg: number; /** turn radius, m (right turn) */ R?: number; bank?: number; /** glide path, degrees */ gs?: number; gear?: boolean }
const D = Math.PI / 180;
export const PATHS: Record<string, Record<string, Path>> = {
  pax: {
    low: { cam: "chase", secs: 15, speed: 200, agl: 80, from: [2000, -2500], hdg: 225 },
    cross: { cam: "cockpit", secs: 15, speed: 200, agl: 300, from: [-8200, -600], hdg: 95 },
    approach: { cam: "cockpit", secs: 15, speed: 72, agl: 108, from: [-994.7, -2100], hdg: 9.03, gs: 3, gear: true },
    turn: { cam: "chase", secs: 15, speed: 230, agl: 300, from: [-1500, -4500], hdg: 0, R: 1000, bank: 78 },
  },
  nyc: {
    low: { cam: "chase", secs: 15, speed: 150, agl: 130, from: [2100, -4200], hdg: 20 },
    cross: { cam: "chase", secs: 15, speed: 180, agl: 300, from: [600, -1800], hdg: 29 },
    approach: { cam: "cockpit", secs: 15, speed: 100, agl: 330, from: [-1564, -1811], hdg: 42, gs: 3, gear: true },
    turn: { cam: "chase", secs: 15, speed: 230, agl: 300, from: [1500, 500], hdg: 0, R: 1000, bank: 78 },
  },
  boulder: {
    low: { cam: "chase", secs: 15, speed: 170, agl: 120, from: [1200, -2600], hdg: 310 },
    cross: { cam: "cockpit", secs: 15, speed: 200, agl: 300, from: [-1500, -3500], hdg: 40 },
    approach: { cam: "cockpit", secs: 15, speed: 72, agl: 108, from: [2163, 4888.5], hdg: 90, gs: 3, gear: true },
    turn: { cam: "chase", secs: 15, speed: 230, agl: 300, from: [500, -1000], hdg: 0, R: 1000, bank: 78 },
  },
};

const quat = (yaw: number, pitch: number, roll: number): [number, number, number, number] => {
  const cy = Math.cos(yaw / 2), sy = Math.sin(yaw / 2), cp = Math.cos(pitch / 2), sp = Math.sin(pitch / 2), cr = Math.cos(roll / 2), sr = Math.sin(roll / 2);
  return [cr * cp * cy + sr * sp * sy, sr * cp * cy - cr * sp * sy, cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy];
};
const pct = (a: number[], p: number) => { const s = [...a].sort((x, y) => x - y); return s.length ? s[Math.min(s.length - 1, Math.floor(p * s.length))] : 0; };
const r2 = (v: number) => Math.round(v * 100) / 100;

export function flightTest(sim: any, region: string, params: URLSearchParams) {
  const F = sim.flight, R = sim.renderer, W = sim.world, jet = F.jet, paths = PATHS[region];
  const wait = (ms: number) => new Promise((r) => setTimeout(r, ms));
  let active: { p: Path; t: number; z: number; hold: boolean } | undefined;
  const at = (p: Path, t: number): { x: number; y: number; h: number } => {
    const h = p.hdg * D, s = p.speed * t;
    if (!p.R) return { x: p.from[0] + Math.sin(h) * s, y: p.from[1] + Math.cos(h) * s, h };
    const a = s / p.R;
    return { x: p.from[0] + p.R * (Math.cos(h) - Math.cos(h + a)), y: p.from[1] - p.R * (Math.sin(h) - Math.sin(h + a)), h: h + a };
  };
  // ---- the jet is put on its path before each update; its own physics still run, so their cost is in
  const rec = { on: false, frames: [] as number[][], events: [] as any[], loaf: [] as any[], gpu: [] as any[], scale: [] as number[] };
  const cur = { up: 0, wb: 0, wt: 0, ci: 0, sub: 0, inst: 0, q: 0 };
  const update = F.update.bind(F);
  F.update = (dt: number) => {
    // a frame runs from its flight update to the next one's: a long one is logged against the work done in it
    const t0 = performance.now(), was = rec.frames[rec.frames.length - 1];
    if (rec.on && was && last) was[1] = r2(t0 - last);
    last = t0;
    if (active) {
      const { p } = active;
      if (!active.hold) active.t = Math.min(p.secs, active.t + dt);
      const q = at(p, active.t), g = Math.max(0, W.heightAt(q.x, q.y));
      const drop = p.gs ? Math.tan(p.gs * D) * p.speed * active.t : 0;
      if (p.gs) { if (active.hold || Number.isNaN(active.z)) active.z = g; }
      else active.z = active.hold || Number.isNaN(active.z) ? g : Math.max(g - p.agl * 0.5, active.z + (g - active.z) * (1 - Math.exp(-dt / 1.2)));
      const alpha = p.gear ? 0.12 : 0.04, pitch = alpha - (p.gs ?? 0) * D;
      jet.pos = [q.y, q.x, -(active.z + p.agl - drop)];
      jet.att = quat(q.h, pitch, p.R ? p.bank! * D : 0);
      jet.vel = [p.speed * Math.cos(alpha), 0, p.speed * Math.sin(alpha)];
      jet.rate = [0, 0, 0]; jet.crashed = "";
      jet.ctl.gearDown = !!p.gear; jet.ctl.flaps = p.gear ? 2 : 0; jet.ctl.throttle = 0.7;
    }
    update(dt);
    cur.up = performance.now() - t0;
  };
  // ---- what each frame uploads
  const Q = sim.gpuDevice?.queue ?? R.device.queue;
  const hook = (name: string, count: (a: any[]) => void) => { const f = Q[name].bind(Q); Q[name] = (...a: any[]) => { const t0 = performance.now(); count(a); const o = f(...a); cur.q += performance.now() - t0; return o; }; };
  hook("writeBuffer", (a) => { const d = a[2], el = d.BYTES_PER_ELEMENT ?? 1; cur.wb += a[4] != null ? a[4] * el : d.byteLength - (a[3] ?? 0) * el; });
  hook("writeTexture", (a) => { cur.wt += a[1].byteLength; });
  hook("copyExternalImageToTexture", () => { cur.ci++; });
  hook("submit", () => { cur.sub++; });
  let last = 0, lastLoaded = 0, lastTiles = 0, lastB = 0;
  const render = R.render.bind(R);
  R.render = (...a: any[]) => {
    const t0 = performance.now();
    render(...a);
    const t1 = performance.now();
    if (rec.on) {
      const S = sim.scatter?.stats, B = sim.bldgTiles?.stats, mem = (performance as any).memory?.usedJSHeapSize ?? 0;
      // t, interval, flight ms, render ms, queue ms, MB buffers, MB textures, images, submits, ground tiles in, tree tiles changed, building tiles changed, heap MB
      rec.frames.push([t0, 0, cur.up, t1 - t0, cur.q, cur.wb / 1e6, cur.wt / 1e6, cur.ci, cur.sub, W.loaded - lastLoaded, (S?.tiles ?? 0) - lastTiles, (B?.tiles ?? 0) - lastB, mem / 1e6, active?.t ?? 0].map(r2));
      lastTiles = S?.tiles ?? 0; lastB = B?.tiles ?? 0;
    }
    lastLoaded = W.loaded;
    Object.assign(cur, { up: 0, wb: 0, wt: 0, ci: 0, sub: 0, q: 0 });
  };
  R.onGpu = (g: any) => { if (rec.on) rec.gpu.push(g); };
  try {
    new PerformanceObserver((l) => { if (rec.on) for (const e of l.getEntries() as any[]) rec.loaf.push({ t: r2(e.startTime), d: r2(e.duration), block: r2(e.blockingDuration ?? 0), s: (e.scripts ?? []).filter((s: any) => s.duration > 4).map((s: any) => [s.invoker, s.sourceFunctionName, r2(s.duration)]) }); })
      .observe({ type: "long-animation-frame", buffered: false } as any);
  } catch { /* not in this browser */ }

  const settle = async (maxMs: number) => {
    const t0 = performance.now(); let calm = t0;
    while (performance.now() - t0 < maxMs) {
      await wait(100);
      const busy = W.stats.inflight + W.stats.queued + (sim.scatter ? sim.scatter.stats.pending + sim.scatter.stats.missing : 0) + (sim.bldgTiles ? sim.bldgTiles.stats.pending + sim.bldgTiles.stats.missing : 0);
      if (busy) calm = performance.now();
      if (performance.now() - calm > 700) return true;
    }
    return false;
  };
  const summary = (p: Path) => {
    const f = rec.frames.slice(2, -1), dt = f.map((q) => q[1]), cpu = f.map((q) => q[2] + q[3]);
    const gp: Record<string, number[]> = {}; for (const g of rec.gpu) for (const [k, v] of Object.entries(g)) (gp[k] ??= []).push(v as number);
    const secs = dt.reduce((a, b) => a + b, 0) / 1000;
    const long = f.filter((q) => q[1] > 33.4);
    return { cam: p.cam, secs: r2(secs), frames: f.length, fps: r2(f.length / secs), p50: r2(pct(dt, 0.5)), p95: r2(pct(dt, 0.95)), p99: r2(pct(dt, 0.99)), max: r2(Math.max(...dt)),
      over20: dt.filter((v) => v > 20).length, over33: long.length, over50: dt.filter((v) => v > 50).length,
      cpu: { p50: r2(pct(cpu, 0.5)), p95: r2(pct(cpu, 0.95)), max: r2(Math.max(...cpu)) },
      gpu: Object.fromEntries(Object.entries(gp).map(([k, a]) => [k, [r2(pct(a, 0.5)), r2(pct(a, 0.95)), a.length]])),
      detail: rec.scale?.length ? { min: r2(Math.min(...rec.scale)), p50: r2(pct(rec.scale, 0.5)) } : undefined,
      gpu_mb: { textures: Math.round(sim.gpuBytes.textures / 2 ** 20), buffers: Math.round(sim.gpuBytes.buffers / 2 ** 20) }, heap_mb: f.length ? f[f.length - 1][12] : 0,
      long: long.map((q) => q.slice(1)), loaf: rec.loaf.filter((l) => l.d > 33) };
  };
  const place = async (n: string, maxMs = 45000) => {
    const p = paths[n];
    F.setCamera(p.cam, p.cam === "chase" ? { yaw: 0, pitch: 0.12, dist: 24 } : undefined);
    active = { p, t: 0, z: NaN, hold: true };
    return settle(maxMs);
  };
  const fly = async (n: string, keep = false) => {
    const loaded = await place(n);
    rec.frames = []; rec.loaf = []; rec.gpu = []; rec.scale = [];
    lastTiles = sim.scatter?.stats.tiles ?? 0; lastB = sim.bldgTiles?.stats.tiles ?? 0;
    rec.on = true; active!.hold = false;
    const seen = { hidden: false };
    while (active!.t < active!.p.secs) { await wait(50); if (document.visibilityState !== "visible") seen.hidden = true; if (sim.renderer.sceneScale) rec.scale.push(sim.renderer.sceneScale); }
    rec.on = false; active!.hold = true;
    await wait(150);
    return { loaded, hidden: seen.hidden, ...summary(paths[n]), ...(keep ? { raw: rec.frames } : {}) };
  };
  const names = (s: string) => (s === "all" ? Object.keys(paths) : s.split(",").filter((n) => paths[n]));
  const post = (name: string, body: string) => fetch(`/__save?name=${encodeURIComponent(name)}`, { method: "POST", body });
  const run = async (which = "all", o: { tag?: string; soak?: number; rep?: number; raw?: boolean } = {}) => {
    const out: any = { region, tag: o.tag ?? "ft", url: location.search, ua: navigator.userAgent, dpr: devicePixelRatio, css: [innerWidth, innerHeight], started: new Date().toISOString(), soak: o.soak ?? 0, paths: {} };
    const list = names(which), t0 = performance.now();
    while (o.soak && performance.now() - t0 < o.soak * 1000) for (const n of list) { await place(n, 6000); active!.hold = false; while (active!.t < active!.p.secs) await wait(100); active!.hold = true; if (performance.now() - t0 >= o.soak * 1000) break; }
    for (let k = 0; k < (o.rep ?? 1); k++) for (const n of list) {
      const key = k ? `${n}#${k + 1}` : n;
      out.paths[key] = await fly(n, o.raw);
      out.canvas = [(document.getElementById("c") as HTMLCanvasElement).width, (document.getElementById("c") as HTMLCanvasElement).height];
      out.at = new Date().toISOString();
      await post(`ft_${out.tag}_${region}.json`, JSON.stringify(out));
    }
    out.done = true;
    await post(`ft_${out.tag}_${region}.json`, JSON.stringify(out));
    return out;
  };
  /** hold the jet at a moment of a path (pictures, still timings) */
  const hold = async (n: string, t: number) => { await place(n, 3000); active!.t = t; return settle(45000); };
  /** go on from a hold, or stop there */
  const go = (on = true) => { if (active) active.hold = !on; };
  const release = () => { active = undefined; };
  const off = (params.get("ftoff") ?? "").split(",").filter(Boolean);
  const drop = (o: any) => { if (o) { o.draw = () => {}; o.drawEmissive = undefined; } };
  if (off.includes("trees")) sim.scatter.visible = false;
  if (off.includes("bldg")) drop(sim.bldgTiles);
  if (off.includes("terrain")) drop(W);
  if (off.includes("cars")) drop(sim.cars);
  if (off.includes("shadows")) sim.settings.shadows = false;
  if (off.includes("clouds")) sim.settings.weather = { ...sim.WEATHER.clear };
  if (off.includes("jet")) drop(F.ac);
  if (off.includes("pit")) drop(F.pit);
  const api = { run, fly, hold, go, release, rec, settle, PATHS: paths };
  if (params.get("ft")) void wait(3000).then(() => run(params.get("ft")!, { tag: params.get("fttag") ?? "ft", soak: Number(params.get("ftsoak") ?? 0), rep: Number(params.get("ftrep") ?? 1), raw: params.get("ftraw") === "1" })).then(() => { document.title = "DONE flight test"; });
  return api;
}
