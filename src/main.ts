import { Camera, V3, norm } from "./camera";
import { initGPU, showError } from "./gpu";
import type { Meta } from "./meta";
import { Renderer, Settings } from "./renderer";
import { Terrain, frustumPlanes } from "./terrain";
import { Water } from "./water";
import { StaticMesh } from "./meshes";
import { Trees } from "./trees";
import { worldMain } from "./world_main";

const params = new URLSearchParams(location.search);

// Offline guard (WORKPLAN 1.4): the CSP in index.html blocks anything but this server; log any attempt so a
// regression shows up in the console and in window.__offline (checked by the offline test).
const offline = { blocked: [] as string[], foreign: [] as string[] };
(window as any).__offline = offline;
document.addEventListener("securitypolicyviolation", (e) => {
  offline.blocked.push(`${e.violatedDirective} ${e.blockedURI}`);
  console.error(`offline guard: blocked ${e.blockedURI} (${e.violatedDirective})`);
});
new PerformanceObserver((list) => {
  for (const r of list.getEntries()) {
    const u = new URL(r.name, location.href);
    if (u.host !== location.host && !u.protocol.startsWith("blob") && !u.protocol.startsWith("data")) {
      offline.foreign.push(r.name);
      console.error(`offline guard: request to ${u.host}`);
    }
  }
}).observe({ type: "resource", buffered: true });
const AOI = params.get("aoi") ?? "guntersville_island";
const BASE = `/data/${AOI}`;

async function main() {
  const canvas = document.getElementById("c") as HTMLCanvasElement;
  const status = document.getElementById("status")!;
  const gpu = await initGPU(canvas);
  // ?region=<slug> loads regions/<slug>/ (tools/region.py); ?world= is the old name for the same thing
  // (no parameter: the KNHK region; ?aoi=<name> opens the retired UE-pipeline AOI viewer below)
  const region = params.get("region") ?? params.get("world") ?? (params.get("aoi") ? null : "knhk");
  if (region) return worldMain(gpu, region, params);
  const meta: Meta = await (await fetch(`${BASE}/meta.json`)).json();
  const renderer = new Renderer(gpu);
  const cam = new Camera();
  cam.attach(canvas);

  const settings: Settings = {
    exposure: Number(params.get("exposure") ?? 10),
    haze: Number(params.get("haze") ?? 14),
    sunDir: norm(meta.sun as V3),
    shadows: params.get("shadows") !== "0",
    renderScale: Number(params.get("scale") ?? 1),
  };

  status.textContent = "loading terrain…";
  const terrain = new Terrain(gpu.device, meta);
  await terrain.load(BASE, renderer.frameLayout);
  renderer.drawables.push({
    prepare: (_enc, ctx) => terrain.select(ctx.cam.pos, frustumPlanes(ctx.viewProj)),
    draw: (pass, g, mode) => terrain.draw(pass, g, mode === "shadow"),
  });
  status.textContent = "loading buildings and roads…";
  const roads = new StaticMesh(gpu.device, "road");
  const buildings = new StaticMesh(gpu.device, "building");
  await Promise.all([
    meta.has["roads.glb"] ? roads.load(`${BASE}/roads.glb`, renderer.frameLayout, meta.tones.road) : null,
    meta.has["buildings.glb"] ? buildings.load(`${BASE}/buildings.glb`, renderer.frameLayout, meta.tones.road) : null,
  ]);
  renderer.drawables.push(roads, buildings);
  status.textContent = "loading trees and baking impostors…";
  const trees = new Trees(gpu.device, meta);
  if (params.get("trees") !== "0") {
    await trees.load(BASE, renderer.frameLayout, renderer.mainGroup);
    renderer.drawables.push(trees);
  }
  if (meta.water_level_m != null) renderer.drawables.push(new Water(gpu.device, meta, renderer.frameLayout));

  // ---- presets (UE capture.py camera positions) and controls
  const setPreset = (name: string) => {
    const p = meta.presets[name];
    if (!p) return false;
    cam.lookAt(p.pos, p.target);
    cam.setHorizontalFov(p.fov);
    hfov = p.fov;
    return true;
  };
  let hfov = 60;
  const presetsEl = document.getElementById("presets")!;
  for (const name of Object.keys(meta.presets)) {
    const b = document.createElement("button");
    b.textContent = name;
    b.onclick = () => setPreset(name);
    presetsEl.appendChild(b);
  }
  const controls = document.getElementById("controls")!;
  const slider = (label: string, min: number, max: number, step: number, get: () => number, set: (v: number) => void) => {
    const l = document.createElement("label");
    const i = document.createElement("input");
    Object.assign(i, { type: "range", min, max, step, value: String(get()) });
    const v = document.createElement("span");
    v.textContent = get().toFixed(2);
    i.oninput = () => { set(Number(i.value)); v.textContent = Number(i.value).toFixed(2); };
    l.append(label, i, v);
    controls.appendChild(l);
  };
  let sunAz = Math.atan2(settings.sunDir[0], settings.sunDir[1]) * 180 / Math.PI;
  let sunEl = Math.asin(settings.sunDir[2]) * 180 / Math.PI;
  const updSun = () => {
    const a = sunAz * Math.PI / 180, e = sunEl * Math.PI / 180;
    settings.sunDir = [Math.sin(a) * Math.cos(e), Math.cos(a) * Math.cos(e), Math.sin(e)];
  };
  slider("sun az", -180, 180, 1, () => sunAz, (v) => { sunAz = v; updSun(); });
  slider("sun el", -5, 90, 0.5, () => sunEl, (v) => { sunEl = v; updSun(); });
  slider("exposure", 1, 40, 0.5, () => settings.exposure, (v) => (settings.exposure = v));
  slider("haze", 0, 40, 0.5, () => settings.haze, (v) => (settings.haze = v));

  setPreset(params.get("preset") ?? "approach");
  window.addEventListener("keydown", (e) => {
    if (e.code === "KeyH") { const h = document.getElementById("hud")!; h.style.display = h.style.display === "none" ? "" : "none"; }
  });
  // Save a frame to renders/<name>.png through the dev server (look checks against the UE renders).
  const save = async (name: string) => {
    const img = await renderer.capture();
    const c = new OffscreenCanvas(img.width, img.height);
    c.getContext("2d")!.putImageData(img, 0, 0);
    const blob = await c.convertToBlob({ type: "image/png" });
    await fetch(`/__save?name=${encodeURIComponent(name)}.png`, { method: "POST", body: blob });
    return `${name}.png ${img.width}x${img.height}`;
  };
  /** Fly to each preset, let it settle, save. */
  const shots = async (names: string[], tag = "web") => {
    const out = [];
    for (const n of names) { setPreset(n); await new Promise((r) => setTimeout(r, 700)); out.push(await save(`${tag}_${n}`)); }
    return out;
  };
  // debugging / automation hook
  (window as any).sim = { save, shots, cam, settings, setPreset, renderer, terrain, meta, roads, buildings, trees };

  let last = performance.now(), fpsT = 0, frames = 0, fps = 0;
  const frame = (now: number) => {
    const dt = Math.min(0.1, (now - last) / 1000);
    last = now;
    cam.update(dt);
    cam.aspect = canvas.clientWidth / canvas.clientHeight;
    cam.setHorizontalFov(hfov);
    const gz = terrain.heightAt(cam.pos[0], cam.pos[1]);
    renderer.render(cam, settings, gz, dt);
    frames++; fpsT += dt;
    if (fpsT > 0.5) { fps = frames / fpsT; frames = 0; fpsT = 0; }
    const st = terrain.stats;
    status.textContent = `${fps.toFixed(0)} fps  ${canvas.width}x${canvas.height}\n` +
      `pos ${cam.pos.map((v) => v.toFixed(0)).join(", ")}  agl ${(cam.pos[2] - gz).toFixed(0)} m\n` +
      `speed ${cam.speed.toFixed(0)} m/s  terrain ${st.nodes} nodes ${(st.tris / 1e6).toFixed(2)}M tris`;
    requestAnimationFrame(frame);
  };
  requestAnimationFrame(frame);
}

main().catch((e) => showError(String(e?.stack ?? e)));
