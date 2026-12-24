// Flying the F/A-18 in the streamed world: keyboard input -> flight model -> jet pose, cameras, HUD.
//
// Keys:  W/S stick forward/aft (pitch)   A/D stick left/right (roll)
//        Up/Down throttle (stops at the MIL detent; press Up again at MIL for afterburner)
//        Left/Right rudder pedals (nose-wheel steering on the ground)
//        G gear  F flaps (AUTO/HALF/FULL)  V speed brake  B or Space wheel brakes  H hook
//        K canopy  J wing fold  L probe  N launch bar
//        C camera (chase / cockpit / fly-by / orbit)  R restart  P pause  Shift fine control  T help
//        Y wind preset  U turbulence  X humidity (vapor)  M sound on/off
// URL:   ?wind=240/12 (from deg / kt at 10 m)  &turb=0..3 (none, light, moderate, severe)  &hum=0..1
import type { Camera, V3 } from "./camera";
import { cross, norm } from "./camera";
import { Aircraft } from "./aircraft/aircraft";
import { F18, modelToBody } from "./sim/f18";
import { D2R, KT } from "./sim/f18_data";
import { Hud } from "./hud";
import { JetAudio } from "./audio";
import { TURB_NAMES, type TurbLevel } from "./sim/weather";
import { Cockpit } from "./cockpit/cockpit";
import { EYE } from "./cockpit/geometry";
import type { Renderer } from "./renderer";

// KNHK runway 02/20 (from the hero AOI runway fit), world frame metres from the KNHK reference point
const RWY = { centre: [-706.17, -278.52], axis: [0.15692, 0.98761], half: 765 };
type CamMode = "chase" | "cockpit" | "flyby" | "orbit";
const MODES: CamMode[] = ["chase", "cockpit", "flyby", "orbit"];
/** default head pitch in the cockpit: HUD and the upper panel both in view */
const PIT_PITCH = -0.16;

export interface FlightOpts { start: string; groundAt: (x: number, y: number) => number; /** 3D cockpit (default on) */ pit?: boolean }

export async function setupFlight(renderer: Renderer, cam: Camera, canvas: HTMLCanvasElement, opts: FlightOpts) {
  const jet = new F18();
  jet.groundAt = (east, north) => Math.max(opts.groundAt(east, north), -0.26);
  const ac = new Aircraft(renderer.device);
  await ac.load(renderer.frameLayout, { aim9: true, procedural: new URLSearchParams(location.search).has("procedural") });
  renderer.drawables.push(ac);
  // the jet's lights after dark: position lights, strobes, and the landing light with the gear down
  ac.onLamps = () => {
    const n = renderer.night;
    renderer.landing[3] = 0;
    if (pit) pit.night = n?.level ?? 0;
    if (!n || n.level <= 0) return;
    const down = jet.surf.gear > 0.9, d = ac.nose, h = Math.hypot(d[0], d[1]) || 1;
    n.setJet(ac.lamps.filter((l) => l.kind !== "landing" || down).map((l) => {
      const at = { x: l.p[0], y: l.p[1], z: l.p[2], h: 0 };
      if (l.kind === "landing") return { ...at, I: 5000, f: [1, 0.9, 0.72] as [number, number, number], b: [0, 0, 0] as [number, number, number], dx: d[0] / h, dy: d[1] / h, beam: 30 };
      if (l.kind === "strobe") return { ...at, I: 60, f: [1, 0.05, 0.02] as [number, number, number], beam: 1, flash: 5 };
      return { ...at, I: l.kind === "white" ? 3 : 2.2, f: (l.kind === "red" ? [1, 0.05, 0.02] : l.kind === "green" ? [0.04, 1, 0.32] : [1, 0.88, 0.7]) as [number, number, number], beam: 1 };
    }));
    const l = ac.lamps.find((q) => q.kind === "landing");
    if (l && down) renderer.landing.set([...l.p, 9000 * n.level, d[0], d[1], d[2] - 0.045]);
  };
  const hud = new Hud(canvas);
  const audio = new JetAudio();
  // weather: wind presets relative to the runway (calm, light crosswind, gusty crosswind, strong headwind)
  const q = new URLSearchParams(location.search);
  const rwyHdg = Math.atan2(RWY.axis[0], RWY.axis[1]);
  const WINDS: { name: string; from: number; kt: number }[] = [
    { name: "calm", from: 0, kt: 0 },
    { name: "light crosswind", from: rwyHdg + 50 * D2R, kt: 8 },
    { name: "gusty crosswind", from: rwyHdg + 70 * D2R, kt: 16 },
    { name: "strong headwind", from: rwyHdg + 10 * D2R, kt: 25 },
  ];
  let windIdx = 1;
  /** relative humidity-like knob for condensation effects (Pax River summer: high) */
  let humidity = Math.min(1, Math.max(0, Number(q.get("hum") ?? 0.75)));
  const applyWind = (from: number, kt: number) => { jet.weather.windFrom = from; jet.weather.windSpeed = kt * KT; };
  {
    const w = q.get("wind")?.split("/").map(Number);
    if (w && w.length === 2 && w.every(Number.isFinite)) { applyWind(w[0] * D2R, w[1]); windIdx = -1; }
    else applyWind(WINDS[windIdx].from, WINDS[windIdx].kt);
    const t = Number(q.get("turb") ?? 1);
    jet.weather.turb = (Number.isFinite(t) ? Math.min(3, Math.max(0, Math.round(t))) : 1) as TurbLevel;
  }
  const deg = (r: number) => ((Math.round(r / D2R) % 360) + 360) % 360;
  const weatherStatus = () => {
    const w = jet.weather;
    hud.status = `wind ${w.windSpeed > 0 ? `${String(deg(w.windFrom)).padStart(3, "0")}/${Math.round(w.windSpeed / KT)} kt` : "calm"}  turb ${TURB_NAMES[w.turb]}  hum ${Math.round(humidity * 100)}%  sound ${audio.muted ? "off" : "on"}`;
  };
  weatherStatus();
  // 3D cockpit: drawn before the jet so the canopy glass composites over it from outside
  let pit: Cockpit | undefined;
  if (opts.pit !== false) {
    pit = new Cockpit(renderer.device, ac, jet);
    await pit.load(renderer.frameLayout);
    renderer.drawables.splice(renderer.drawables.indexOf(ac), 0, pit);
    pit.attachInput(canvas, cam);
    const thr: [number, number] = [RWY.centre[0] - RWY.axis[0] * RWY.half, RWY.centre[1] - RWY.axis[1] * RWY.half];
    Object.assign(pit.state.nav, { thr, axis: RWY.axis as [number, number], len: 2 * RWY.half, elev: opts.groundAt(thr[0], thr[1]) });
    pit.displays.heightAt = opts.groundAt;
  }

  const heading = Math.atan2(RWY.axis[0], RWY.axis[1]);
  const start = (kind = opts.start) => {
    const thr = [RWY.centre[0] - RWY.axis[0] * (RWY.half - 90), RWY.centre[1] - RWY.axis[1] * (RWY.half - 90)];
    if (kind === "air") {
      jet.reset({ north: thr[1] - RWY.axis[1] * 6000, east: thr[0] - RWY.axis[0] * 6000, alt: 1500, heading, speed: 300 * KT });
    } else if (kind === "approach") {
      // 3 deg glide path, 3 nm out, on-speed
      const d = 3 * 1852;
      jet.reset({ north: thr[1] - RWY.axis[1] * d, east: thr[0] - RWY.axis[0] * d, alt: opts.groundAt(thr[0], thr[1]) + d * Math.tan(3 * D2R) + 15, heading, speed: 0, approach: true });
    } else {
      jet.reset({ north: thr[1], east: thr[0], alt: 0, heading, speed: 0, onGround: true });
    }
    throttleDetent = false;
    groundRef = jet.groundAt(jet.pos[1], jet.pos[0]);
  };
  // terrain streams in after the jet is parked: keep a stationary jet on the (refined) ground
  let groundRef = 0;
  const followGround = () => {
    const gnow = jet.groundAt(jet.pos[1], jet.pos[0]);
    if (jet.air.wow && jet.groundSpeed() < 0.5 && Math.abs(gnow - groundRef) > 0.01) { jet.pos[2] -= gnow - groundRef; jet.crashed = ""; }
    groundRef = gnow;
  };

  // ---------------------------------------------------------------- input
  const keys = new Set<string>();
  let throttleDetent = false;   // true once Up was released at MIL (next press goes into AB)
  let camMode: CamMode = "chase";
  let paused = false;
  const orbit = { yaw: 0, pitch: 0.12, dist: 24, fwd: 0, up: 0, right: 0, dragging: false };
  let look = { yaw: 0, pitch: 0 };
  let headPos: [number, number, number] = [0, 0, 0];
  window.addEventListener("keydown", (e) => {
    if (e.target instanceof HTMLInputElement) return;
    if (e.code.startsWith("Arrow") || e.code === "Space") e.preventDefault();
    audio.unlock();
    if (e.repeat) return;
    keys.add(e.code);
    const c = jet.ctl;
    switch (e.code) {
      case "KeyG": c.gearDown = !c.gearDown; break;
      case "KeyF": c.flaps = ((c.flaps + 1) % 3) as 0 | 1 | 2; break;
      case "KeyV": c.speedbrake = !c.speedbrake; break;
      case "KeyH": c.hook = !c.hook; break;
      case "KeyK": c.canopy = !c.canopy; break;
      case "KeyJ": c.wingFold = !c.wingFold; break;
      case "KeyL": c.probe = !c.probe; break;
      case "KeyN": c.launchBar = !c.launchBar; break;
      case "KeyC": camMode = MODES[(MODES.indexOf(camMode) + 1) % MODES.length]; look = { yaw: 0, pitch: camMode === "cockpit" ? PIT_PITCH : 0 }; flyby = undefined; break;
      case "KeyR": start(); break;
      case "KeyP": paused = !paused; break;
      case "KeyT": hud.help = !hud.help; break;
      case "KeyM": hud.toast(audio.toggleMute() ? "sound off" : "sound on"); break;
      case "KeyY": {
        windIdx = (windIdx + 1) % WINDS.length;
        const w = WINDS[windIdx];
        applyWind(w.from, w.kt);
        hud.toast(`wind: ${w.name}${w.kt ? ` ${String(deg(w.from)).padStart(3, "0")}/${w.kt} kt` : ""}`);
        break;
      }
      case "KeyU": jet.weather.turb = ((jet.weather.turb + 1) % 4) as TurbLevel; hud.toast(`turbulence: ${TURB_NAMES[jet.weather.turb]}`); break;
      case "KeyX": humidity = humidity >= 0.99 ? 0 : Math.min(1, Math.round(humidity * 4 + 1) / 4); hud.toast(`humidity ${Math.round(humidity * 100)}% (vapor)`); break;
      case "ArrowUp": if (c.throttle >= 0.749 && throttleDetent) c.throttle = 0.76; break;
    }
  });
  window.addEventListener("keyup", (e) => {
    keys.delete(e.code);
    if (e.code === "ArrowUp") throttleDetent = jet.ctl.throttle >= 0.749;
  });
  window.addEventListener("blur", () => keys.clear());
  canvas.addEventListener("mousedown", () => { orbit.dragging = true; audio.unlock(); });
  window.addEventListener("mouseup", () => { orbit.dragging = false; });
  window.addEventListener("mousemove", (e) => {
    if (!orbit.dragging) return;
    if (camMode === "cockpit") { look.yaw += e.movementX * 0.004; look.pitch = Math.max(-1.2, Math.min(1.2, look.pitch - e.movementY * 0.004)); }
    else { orbit.yaw -= e.movementX * 0.005; orbit.pitch = Math.max(-1.4, Math.min(1.4, orbit.pitch + e.movementY * 0.004)); }
  });
  canvas.addEventListener("wheel", (e) => { e.preventDefault(); orbit.dist = Math.max(9, Math.min(400, orbit.dist * (e.deltaY > 0 ? 1.12 : 0.89))); }, { passive: false });

  const ramp = (x: number, target: number, rateOut: number, rateBack: number, dt: number) => {
    const r = Math.abs(target) > Math.abs(x) || Math.sign(target) !== Math.sign(x) ? (target === 0 ? rateBack : rateOut) : rateBack;
    return x + Math.max(-r * dt, Math.min(r * dt, target - x));
  };
  const input = (dt: number) => {
    const c = jet.ctl, k = keys;
    const fine = k.has("ShiftLeft") || k.has("ShiftRight") ? 0.4 : 1;
    const py = (k.has("KeyS") ? 1 : 0) - (k.has("KeyW") ? 1 : 0);
    const px = (k.has("KeyD") ? 1 : 0) - (k.has("KeyA") ? 1 : 0);
    const pr = (k.has("ArrowRight") ? 1 : 0) - (k.has("ArrowLeft") ? 1 : 0);
    c.stickY = ramp(c.stickY, py * fine, 2.0, 4.0, dt);
    c.stickX = ramp(c.stickX, px * fine, 3.0, 5.0, dt);
    c.pedals = ramp(c.pedals, pr * fine, 2.5, 4.0, dt);
    // throttle: smooth travel; Up stops at the MIL detent until pressed again
    if (k.has("ArrowUp")) c.throttle = c.throttle < 0.75 ? Math.min(0.75, c.throttle + 0.32 * dt) : Math.min(1, c.throttle + (c.throttle > 0.75 ? 0.4 * dt : 0));
    if (k.has("ArrowDown")) c.throttle = Math.max(0, c.throttle - 0.32 * dt);
    c.brakes = k.has("KeyB") || k.has("Space") ? 1 : 0;
  };

  // ---------------------------------------------------------------- cameras
  const smooth = { pos: [0, 0, 0] as V3, fwd: [0, 1, 0] as V3, up: [0, 0, 1] as V3, init: false };
  let flyby: V3 | undefined;
  const bodyToENU = (v: V3): V3 => { const n = jet.bodyToNED(v); return [n[1], n[0], -n[2]]; };
  const placeCamera = (dt: number) => {
    const p = jet.enu();
    const fB = bodyToENU([1, 0, 0]), uB = bodyToENU([0, 0, -1]), rB = bodyToENU([0, 1, 0]);
    if (camMode === "cockpit") {
      const eye = modelToBody(EYE[0] + headPos[0], EYE[1] + headPos[1], EYE[2] + headPos[2]);   // headPos: look-dev offset (model s, y, z)
      const e = bodyToENU(eye);
      cam.pos = [p[0] + e[0], p[1] + e[1], p[2] + e[2]];
      // head look: yaw about the body up axis, then pitch
      const cy = Math.cos(look.yaw), sy = Math.sin(look.yaw), cp = Math.cos(look.pitch), sp = Math.sin(look.pitch);
      const f0: V3 = [fB[0] * cy + rB[0] * sy, fB[1] * cy + rB[1] * sy, fB[2] * cy + rB[2] * sy];
      const r0: V3 = [rB[0] * cy - fB[0] * sy, rB[1] * cy - fB[1] * sy, rB[2] * cy - fB[2] * sy];
      const f: V3 = [f0[0] * cp + uB[0] * sp, f0[1] * cp + uB[1] * sp, f0[2] * cp + uB[2] * sp];
      const u = cross(r0, f);
      cam.basis = { f: norm(f), r: norm(r0), u: norm(u) };
      cam.near = 0.05;
      ac.cockpitCam = true;
      return;
    }
    ac.cockpitCam = false;
    cam.near = 0.3;
    if (camMode === "flyby") {
      const vN = jet.velNED();
      const v: V3 = [vN[1], vN[0], -vN[2]];
      const sp = Math.hypot(...v);
      if (!flyby || Math.hypot(flyby[0] - p[0], flyby[1] - p[1], flyby[2] - p[2]) > Math.max(300, sp * 6)) {
        const side = norm(cross(v, [0, 0, 1]));
        const ahead = Math.max(60, sp * 2.5);
        const fx = p[0] + v[0] / (sp || 1) * ahead + side[0] * 18, fy = p[1] + v[1] / (sp || 1) * ahead + side[1] * 18;
        flyby = [fx, fy, Math.max(opts.groundAt(fx, fy) + 2, p[2] + v[2] / (sp || 1) * ahead - 4)];
      }
      cam.pos = [...flyby] as V3;
      const d = norm([p[0] - flyby[0], p[1] - flyby[1], p[2] - flyby[2]]);
      const r = norm(cross(d, [0, 0, 1]));
      cam.basis = { f: d, r, u: cross(r, d) };
      return;
    }
    // chase: behind and above along the flight path, smoothed; orbit: free around the jet, world-up
    const dist = orbit.dist;
    let dir: V3;
    let up: V3;
    if (camMode === "chase") {
      // follow the body axes with lag so manoeuvres read on screen
      const k = 1 - Math.exp(-dt * 4);
      if (!smooth.init) { smooth.fwd = fB; smooth.up = uB; smooth.init = true; }
      smooth.fwd = norm(smooth.fwd.map((x, i) => x + (fB[i] - x) * k) as V3);
      smooth.up = norm(smooth.up.map((x, i) => x + (uB[i] - x) * k) as V3);
      const r = norm(cross(smooth.fwd, smooth.up));
      const cy = Math.cos(orbit.yaw), sy = Math.sin(orbit.yaw), cp = Math.cos(orbit.pitch), sp = Math.sin(orbit.pitch);
      // offset: behind (-fwd), raised by orbit pitch, swung by orbit yaw
      dir = norm([0, 1, 2].map((i) => -smooth.fwd[i] * cy * cp + r[i] * sy * cp + smooth.up[i] * sp) as V3);
      up = smooth.up;
    } else {
      const cy = Math.cos(orbit.yaw + Math.atan2(fB[0], fB[1])), sy = Math.sin(orbit.yaw + Math.atan2(fB[0], fB[1]));
      const cp = Math.cos(orbit.pitch), sp = Math.sin(orbit.pitch);
      dir = [-sy * cp, -cy * cp, sp];
      up = [0, 0, 1];
    }
    
    const target: V3 = [0, 1, 2].map((i) => p[i] + uB[i] * (1.0 + orbit.up) + fB[i] * orbit.fwd + rB[i] * orbit.right) as V3;
    let cp: V3 = [target[0] + dir[0] * dist, target[1] + dir[1] * dist, target[2] + dir[2] * dist];
    const gz = opts.groundAt(cp[0], cp[1]) + 1.5;
    if (cp[2] < gz) cp = [cp[0], cp[1], gz];
    cam.pos = cp;
    const f = norm([target[0] - cp[0], target[1] - cp[1], target[2] - cp[2]]);
    const r = norm(cross(f, up));
    cam.basis = { f, r, u: cross(r, f) };
  };

  // ---------------------------------------------------------------- condensation (vapor)
  // Everything here is a pressure (temperature) drop compared with how close the air is to saturation, so it
  // switches on and off with the flow state at once: condensation and evaporation take milliseconds, so the
  // only smoothing is a 40 ms time constant (frame-rate independent) against single-frame flicker.
  //  - LEX vortex: core pressure drop ~ qbar sin(alpha) (350 kt at 15 deg: ~5 kPa; humid airshow passes show
  //    it from ~2 kPa).
  //  - Wing sheet: suction peak ~ wing loading x g, helped by local supersonic flow.
  //  - Vapour cone: the supersonic pocket. Critical Mach ~0.88 at 1 g; load raises the local Mach over the
  //    upper surface (+0.025 per g) and lowers it underneath (-0.01 per g), so in a pull the cloud starts on
  //    top. The pocket grows to the full cone by M 1.0 while the terminal shock runs from mid-wing (s 12) to
  //    the nozzles (s 16.3); past M 1.0 the shock leaves the tail and the cloud collapses by M 1.05. The
  //    dew-point spread sets how much of the pocket actually clouds over.
  //  - Wingtip trails: tip-vortex core pressure drop ~ (circulation / core)^2 with circulation ~ lift /
  //    (rho V b): nz^2 (W/S)^2 / qbar. Hard turns, and slow flapped flight (flaps tighten the tip vortex) on
  //    humid days.
  //  - All of it fades with height (colder, drier air).
  const sm = (a: number, b: number, x: number) => { const t = Math.min(1, Math.max(0, (x - a) / (b - a))); return t * t * (3 - 2 * t); };
  const vaporI = { lex: 0, wing: 0, cone: 0 };
  let flow = 0;
  const vapor = (dt: number) => {
    const a = jet.air, h = humidity;
    const dead = !!jet.crashed || h <= 0 || a.V < 30;
    const alt = 1 - 0.85 * sm(2500, 9000, a.h);
    const k = a.qbar / 1000 * Math.sin(Math.max(a.alpha, 0));
    const lex = dead ? 0 : sm(3.5 - 2.5 * h, 6.5 - 3.5 * h, k) * sm(7 * D2R, 12 * D2R, a.alpha) * alt;
    const lo = 9.5 - 5 * h;
    const wing = dead ? 0 : sm(lo, lo + 3, a.nz * (0.4 + a.mach)) * sm(0.45, 0.7, a.mach) * alt;
    const M = a.mach, g = a.nz;
    const pocketU = sm(0.88, 1.0, M + 0.025 * (g - 1)), pocketL = sm(0.90, 1.0, M - 0.01 * (g - 1));
    const cone = dead ? 0 : (1 - sm(1.0, 1.05, M)) * alt;
    const shock = 12.0 + 4.3 * sm(0.88, 1.0, M);
    const spread = 0.55 * (1 - h);
    const f = dt > 0 ? 1 - Math.exp(-dt / 0.04) : 0;
    vaporI.lex += (lex - vaporI.lex) * f; vaporI.wing += (wing - vaporI.wing) * f; vaporI.cone += (cone - vaporI.cone) * f;
    flow = (flow + a.V * dt) % 256;
    // wingtip trails
    const ws = jet.mass * 9.80665 / 37.16 / 1000;               // wing loading per g, kPa
    const kTip = a.nz * a.nz * ws * ws / Math.max(a.qbar / 1000, 0.5) * (jet.surf.tef > 20 * D2R ? 2.5 : 1);
    const loT = 40 - 32 * h;
    const tip = dead || a.wow ? 0 : sm(loT, 2 * loT, kTip) * alt;
    ac.trails.update(jet, dt, tip, h);
    return { ...vaporI, alpha: a.alpha, burst: 17 - 7 * sm(18 * D2R, 35 * D2R, a.alpha), pocketU, pocketL, spread, shock, flow };
  };

  start();
  const api = {
    /** look-dev: condensation fields forced over the simulated ones, e.g. { cone: 1, pocketU: 1, pocketL: 1 } */
    vaporOverride: undefined as Partial<ReturnType<typeof vapor>> | undefined,
    jet, ac, hud, pit, audio,
    /** condensation knob 0..1 (vapor effects) */
    get humidity() { return humidity; }, set humidity(v: number) { humidity = v; },
    /** hold the jet where it is (P key); captures pause it while the scenery streams in */
    get paused() { return paused; }, set paused(v: boolean) { paused = v; },
    /** look-dev: surface positions forced over the simulated ones (e.g. { gear: 0.5, hook: 1 }) */
    override: undefined as Partial<typeof jet.surf> | undefined,
    /** cockpit head look (radians), e.g. setLook(0, -0.5) to look down at the panel */
    setLook: (yaw: number, pitch: number) => { look = { yaw, pitch }; },
    /** restart from the start position (R key); kind "runway" | "air" | "approach", default the page's */
    restart: (kind?: string) => start(kind as typeof opts.start),
    /** look-dev: move the cockpit eye by (aft, right, up) metres from the design eye */
    setHead: (ds: number, dy: number, dz: number) => { headPos = [ds, dy, dz]; },
    setCamera: (m: CamMode, o?: Partial<typeof orbit>) => { camMode = m; if (m === "cockpit") look = { yaw: 0, pitch: PIT_PITCH }; Object.assign(orbit, { fwd: 0, up: 0, right: 0 }, o ?? {}); smooth.init = false; flyby = undefined; },
    start,
    update(dt: number) {
      input(dt);
      followGround();
      if (!paused) jet.advance(Math.min(dt, 0.05));
      ac.pose = { pos: jet.enu(), quat: jet.quat(), surf: api.override ? { ...jet.surf, ...api.override } : jet.surf, vapor: { ...vapor(paused ? 0 : Math.min(dt, 0.05)), ...api.vaporOverride } };
      { const e = ac.pose.pos; ac.groundZ = opts.groundAt(e[0], e[1]); ac.airspeed = jet.air.V; }
      placeCamera(dt);
      if (pit) { pit.active = camMode === "cockpit"; pit.update(dt); }
      weatherStatus();
      hud.draw(jet, cam, pit && camMode === "cockpit" ? "pit" : camMode, paused);
      audio.update(jet, { camPos: cam.pos as [number, number, number], camRight: cam.right as [number, number, number], inside: camMode === "cockpit", paused });
    },
  };
  return api;
}
