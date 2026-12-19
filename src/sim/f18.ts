// Legacy F/A-18 Hornet 6-DOF flight model. Pure TypeScript (no DOM, no GPU): runs in the page, a Worker, or
// headless in Node for the flight-test cards (tools/testcards.ts).
//
// Frames: inertial NED (x north, y east, z down; flat earth), body FRD (x forward, y right, z down), origin at
// the centre of gravity. The world/renderer frame is ENU (x east, y north, z up): see toENU().
// Integration: RK4 on the rigid-body state at a fixed step (default 1/240 s); actuators, engines and the
// flight control computer advance once per step.
import { ACT, D2R, ENGINE, GEOM, KT, MASS, aero, clBasic, EFF, engineThrust, isa } from "./f18_data.ts";
import { Weather } from "./weather.ts";

export type V3 = [number, number, number];
type Q4 = [number, number, number, number];   // w, x, y, z  (body -> NED)

const G = 9.80665;

// ---------------------------------------------------------------- small vector / quaternion helpers
const qRot = (q: Q4, v: V3): V3 => {            // body -> NED
  const [w, x, y, z] = q;
  const tx = 2 * (y * v[2] - z * v[1]), ty = 2 * (z * v[0] - x * v[2]), tz = 2 * (x * v[1] - y * v[0]);
  return [v[0] + w * tx + y * tz - z * ty, v[1] + w * ty + z * tx - x * tz, v[2] + w * tz + x * ty - y * tx];
};
const qInv = (q: Q4): Q4 => [q[0], -q[1], -q[2], -q[3]];
const qNorm = (q: Q4): Q4 => { const l = Math.hypot(...q); return [q[0] / l, q[1] / l, q[2] / l, q[3] / l]; };
export const qFromEuler = (phi: number, theta: number, psi: number): Q4 => {
  const cr = Math.cos(phi / 2), sr = Math.sin(phi / 2), cp = Math.cos(theta / 2), sp = Math.sin(theta / 2), cy = Math.cos(psi / 2), sy = Math.sin(psi / 2);
  return [cr * cp * cy + sr * sp * sy, sr * cp * cy - cr * sp * sy, cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy];
};
export const qToEuler = (q: Q4) => {
  const [w, x, y, z] = q;
  return {
    phi: Math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)),
    theta: Math.asin(Math.max(-1, Math.min(1, 2 * (w * y - z * x)))),
    psi: Math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)),
  };
};
const cross = (a: V3, b: V3): V3 => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const clamp = (x: number, a: number, b: number) => Math.min(b, Math.max(a, x));
const approach = (x: number, target: number, rate: number, dt: number) => x + clamp(target - x, -rate * dt, rate * dt);

// ---------------------------------------------------------------- geometry tied to the 3D model
/** Model stations: metres aft of the nose tip; model z up from the nose-tip waterline. CG at 25% MAC. */
const smooth01 = (x: number) => { const u = Math.min(1, Math.max(0, x)); return u * u * (3 - 2 * u); };
export const CG_STATION = 10.13;
export const CG_Z = 0.2;
/** model (station, y right, z up) -> body FRD about the CG */
export const modelToBody = (s: number, y: number, z: number): V3 => [CG_STATION - s, y, -(z - CG_Z)];

interface Strut { name: string; at: V3; k: number; c: number; stroke: number; rWheel: number; steer: boolean; brake: boolean }
// wheel contact points at full extension (body FRD): tyre bottoms with the oleos out by GEAR_EXT (geometry.ts),
// from the LS 74-0171 gear layout. Static compression brings them up to the sheet's ground line, model z -1.61.
// (Until 2026-12-05 the axles were 0.3 m too far forward: nose s 5.27, mains s 10.67.)
const STRUTS: Strut[] = [
  { name: "nose", at: modelToBody(5.569, 0, -1.755), k: 1.9e5, c: 2.6e4, stroke: 0.36, rWheel: 0.29, steer: true, brake: false },
  { name: "left", at: modelToBody(11.033, -1.586, -1.721), k: 5.6e5, c: 5.0e4, stroke: 0.40, rWheel: 0.39, steer: false, brake: true },
  { name: "right", at: modelToBody(11.033, 1.586, -1.721), k: 5.6e5, c: 5.0e4, stroke: 0.40, rWheel: 0.39, steer: false, brake: true },
];
/** Hard points that must not touch the ground (crash): nose, tails, nozzles, wingtips, belly. */
const HARD: V3[] = [
  modelToBody(0.1, 0, 0), modelToBody(16.9, -0.475, -0.075), modelToBody(16.9, 0.475, -0.075),
  modelToBody(11.3, -6.0, 0.15), modelToBody(11.3, 6.0, 0.15), modelToBody(9.0, 0, -0.72),
  modelToBody(16.7, -3.2, 0.25), modelToBody(16.7, 3.2, 0.25),
];

// ---------------------------------------------------------------- pilot inputs and public state
export interface Controls {
  /** stick: x roll (+ right), y pitch (+ aft / nose up), each -1..1 */
  stickX: number; stickY: number;
  /** rudder pedals, + right */
  pedals: number;
  /** throttle lever 0 idle .. 0.75 MIL .. 1 MAX afterburner */
  throttle: number;
  gearDown: boolean;
  flaps: 0 | 1 | 2;          // AUTO, HALF, FULL
  speedbrake: boolean;
  brakes: number;            // 0..1
  hook: boolean;
  canopy: boolean;           // open (ground, below 40 kt)
  wingFold: boolean;         // folded (ground, below 20 kt)
  probe: boolean;            // refuelling probe extended
  launchBar: boolean;        // nose-gear launch bar down (ground)
}

export interface Surfaces {
  stabL: number; stabR: number; ailL: number; ailR: number; rudL: number; rudR: number;
  lef: number; tef: number; speedbrake: number; gear: number; hook: number;
  canopy: number; fold: number; probe: number; launchBar: number;
  strut: number[]; wheelSpin: number[]; steer: number;
  nozzle: number[]; ab: number[]; rpm: number[];
}

export class F18 {
  // rigid-body state
  pos: V3 = [0, 0, -1000];         // NED, m
  vel: V3 = [150, 0, 0];           // body u v w, m/s
  att: Q4 = [1, 0, 0, 0];
  rate: V3 = [0, 0, 0];            // body p q r, rad/s
  // mass
  fuel = MASS.fuelInternal;
  stores = { aim9: true, tank: false };
  // engines (per side): spool 0 idle .. 1 mil, afterburner 0..1
  n: number[] = [0.0, 0.0];
  ab: number[] = [0, 0];
  abLight: number[] = [0, 0];
  // actuators (rad)
  act = { stab: 0, ail: 0, rud: 0, dstab: 0 };
  surf: Surfaces = {
    stabL: 0, stabR: 0, ailL: 0, ailR: 0, rudL: 0, rudR: 0, lef: 0, tef: 0, speedbrake: 0, gear: 1, hook: 0,
    canopy: 0, fold: 0, probe: 0, launchBar: 0,
    strut: [0, 0, 0], wheelSpin: [0, 0, 0], steer: 0, nozzle: [0.6, 0.6], ab: [0, 0], rpm: [0.62, 0.62],
  };
  ctl: Controls = { stickX: 0, stickY: 0, pedals: 0, throttle: 0, gearDown: true, flaps: 1, speedbrake: false, brakes: 0, hook: false, canopy: false, wingFold: false, probe: false, launchBar: false };
  // flight control computer state
  private iq = 0;
  private stickF = 0;
  private ip = 0;
  private wow = false;
  crashed = "";
  time = 0;
  /** wind and Dryden turbulence (calm by default, so the test cards run in still air) */
  weather = new Weather(GEOM.b);
  /** ground height (m, up) under world ENU (east, north) */
  groundAt: (east: number, north: number) => number = () => 0;

  // derived each step (air data, for HUD and FCS)
  air = { V: 150, alpha: 0, beta: 0, mach: 0.4, qbar: 0, rho: 1.2, nz: 1, ny: 0, kcas: 0, h: 1000, vs: 0, agl: 0, thrust: 0, ff: 0, wow: false, mode: "UA" as "UA" | "PA" | "WOW" };
  private lastSpecific: V3 = [0, 0, -G];

  get mass() {
    return MASS.empty + MASS.pilotGunAmmo + (this.stores.aim9 ? MASS.aim9 : 0) + (this.stores.tank ? MASS.tank330 : 0) + this.fuel;
  }
  private inertia() {
    // scale the published inertias with mass (crude: fuel sits close to the CG, so use the square root)
    const k = Math.sqrt(this.mass / GEOM.m0);
    return { Ixx: GEOM.Ixx * k, Iyy: GEOM.Iyy * k, Izz: GEOM.Izz * k, Ixz: GEOM.Ixz * k };
  }

  /** Place the jet: NED position, heading (rad true), speed m/s, flight-path level. */
  reset(opts: { north: number; east: number; alt: number; heading: number; speed: number; onGround?: boolean; approach?: boolean; gamma?: number }) {
    this.crashed = "";
    this.pos = [opts.north, opts.east, -opts.alt];
    this.rate = [0, 0, 0];
    this.iq = 0; this.ip = 0;
    this.act = { stab: 0, ail: 0, rud: 0, dstab: 0 };
    if (opts.onGround) {
      this.vel = [0, 0, 0];
      this.pos[2] = -(this.groundAt(opts.east, opts.north) + 1.61 + CG_Z + 0.05);
      // attitude from the gear geometry on flat ground (nose slightly up on its longer strut)
      this.att = qFromEuler(0, 0.0, opts.heading);
      this.ctl = { ...this.ctl, gearDown: true, flaps: 1, throttle: 0, brakes: 1, speedbrake: false };
      this.surf.gear = 1;
      this.n = [0, 0]; this.ab = [0, 0];
      // settle on the struts
      for (let k = 0; k < 2400; k++) this.step(1 / 240);
      this.time = 0;
    } else if (opts.approach) {
      // on-speed (8.1 deg AoA), full flaps, gear down, on a glide path of `gamma` (default -3 deg)
      const cfg = { tef: 45 * D2R, gear: 1 };
      const gam = opts.gamma ?? -3 * D2R;
      // solved at the on-speed AoA directly: iterating speed on the plain trim diverged above ~1000 m (thin air
      // needs a CL the trim's Newton overshot from its fixed start, and the failure read as "too fast")
      const on = this.trimAtAlpha(8.1 * D2R, opts.alt, cfg, gam);
      const V = on.V;
      const t = this.trim(V, opts.alt, cfg, gam, { alpha: 8.1 * D2R, stab: on.stab });
      this.att = qFromEuler(0, t.alpha + gam, opts.heading);
      this.vel = [V * Math.cos(t.alpha), 0, V * Math.sin(t.alpha)];
      this.act.stab = t.stab;
      this.ctl = { ...this.ctl, gearDown: true, flaps: 2, throttle: t.throttle, brakes: 0 };
      Object.assign(this.surf, { gear: 1, tef: cfg.tef, lef: 12 * D2R });
      const spool = Math.min(1, t.throttle / 0.75);
      this.n = [spool, spool];
      this.ab = [0, 0];
      this.approachV = V;
    } else {
      const t = this.trim(opts.speed, opts.alt);
      this.att = qFromEuler(0, t.alpha, opts.heading);
      this.vel = [opts.speed * Math.cos(t.alpha), 0, opts.speed * Math.sin(t.alpha)];
      this.act.stab = t.stab;
      this.ctl = { ...this.ctl, gearDown: false, flaps: 0, throttle: t.throttle, brakes: 0 };
      Object.assign(this.surf, { gear: 0, tef: 0, lef: 0 });
      const spool = Math.min(1, t.throttle / 0.75);
      this.n = [spool, spool];
      this.ab = [0, 0];
    }
    // the trims above are air-relative: add the mean wind so the jet starts flying through the air mass
    this.weather.reset();
    this.air.agl = opts.alt - this.groundAt(opts.east, opts.north);
    if (!opts.onGround) {
      this.weather.update(0, Math.hypot(...this.vel), opts.alt - this.groundAt(opts.east, opts.north));
      const wB = qRot(qInv(this.att), this.weather.windNED);
      this.vel = [this.vel[0] + wB[0], this.vel[1] + wB[1], this.vel[2] + wB[2]];
    }
    this.deriv(this.pos, this.vel, this.att, this.rate, 0, { gearF: [0, 0, 0] });
    this.air.nz = -this.lastSpecific[2] / G || 1;
  }

  approachV = 0;
  /** Steady straight flight trim on flight-path angle gamma: alpha, stabilator and throttle. */
  /** Speed and stabilator for steady flight at a given angle of attack (the approach is flown on AoA): Newton on
   *  the stabilator for zero pitching moment, speed from the lift balance, repeated until the speed settles. */
  trimAtAlpha(alpha: number, h: number, cfg = { tef: 0, gear: 0 }, gamma = 0) {
    const at = isa(h), W = this.mass * G;
    let V = 70, stab = 0;
    for (let k = 0; k < 40; k++) {
      const mach = V / at.a;
      const f = (s: number) => aero({ alpha, beta: 0, mach, p: 0, q: 0, r: 0, V, stab: s, ail: 0, rud: 0, tef: cfg.tef, gear: cfg.gear, speedbrake: 0, hOverB: 50, stores: this.storeDrag() });
      for (let i = 0; i < 8; i++) {
        const c = f(stab), d = (f(stab + 1e-4).Cm - c.Cm) / 1e-4;
        stab = clamp(stab - c.Cm / (Math.abs(d) > 1e-9 ? d : 1e-9), ACT.stab.min, ACT.stab.max);
      }
      const CL = Math.max(f(stab).CL, 0.05);
      V = Math.sqrt(2 * W * Math.cos(gamma) / (at.rho * GEOM.S * CL));
    }
    return { V, stab };
  }
  trim(V: number, h: number, cfg = { tef: 0, gear: 0 }, gamma = 0, start?: { alpha: number; stab: number }) {
    const at = isa(h), qbar = 0.5 * at.rho * V * V, mach = V / at.a, W = this.mass * G;
    let alpha = start?.alpha ?? 0.05, stab = start?.stab ?? 0;
    for (let k = 0; k < 60; k++) {
      const f = (a: number, s: number) => aero({ alpha: a, beta: 0, mach, p: 0, q: 0, r: 0, V, stab: s, ail: 0, rud: 0, tef: cfg.tef, gear: cfg.gear, speedbrake: 0, hOverB: 50, stores: this.storeDrag() });
      const c = f(alpha, stab);
      // lift balance (thrust neglected in the vertical) and zero pitching moment
      const rL = c.CL * qbar * GEOM.S - W * Math.cos(gamma);
      const rM = c.Cm;
      const da = 1e-4, ds = 1e-4;
      const ca = f(alpha + da, stab), cs = f(alpha, stab + ds);
      const J = [[(ca.CL - c.CL) / da * qbar * GEOM.S, (cs.CL - c.CL) / ds * qbar * GEOM.S], [(ca.Cm - c.Cm) / da, (cs.Cm - c.Cm) / ds]];
      const det = J[0][0] * J[1][1] - J[0][1] * J[1][0];
      alpha -= (J[1][1] * rL - J[0][1] * rM) / det;
      stab -= (-J[1][0] * rL + J[0][0] * rM) / det;
      alpha = clamp(alpha, -0.2, 0.6); stab = clamp(stab, ACT.stab.min, ACT.stab.max);
    }
    const c = aero({ alpha, beta: 0, mach, p: 0, q: 0, r: 0, V, stab, ail: 0, rud: 0, tef: cfg.tef, gear: cfg.gear, speedbrake: 0, hOverB: 50, stores: this.storeDrag() });
    const drag = c.CD * qbar * GEOM.S + W * Math.sin(gamma);
    // find throttle giving thrust = drag
    let thr = 0.5;
    for (let k = 0; k < 40; k++) {
      const T = 2 * this.thrustAt(thr, mach, h);
      thr = clamp(thr + (drag - T) / 2e5, 0, 1);
    }
    return { alpha, stab, throttle: thr, drag, CL: c.CL };
  }
  /** steady-state thrust (both spooled) for a lever position */
  thrustAt(thr: number, mach: number, h: number) {
    const { n, ab } = this.leverToEngine(thr);
    return engineThrust(n, ab, mach, h).thrust;
  }
  private leverToEngine(t: number) {
    if (t <= 0.75) return { n: t / 0.75, ab: 0 };
    return { n: 1, ab: 0.12 + 0.88 * (t - 0.75) / 0.25 };
  }
  private storeDrag() { return (this.stores.aim9 ? 0.0 : -0.0015) + (this.stores.tank ? 0.0045 : 0); }

  // ---------------------------------------------------------------- the flight control computer
  private fcs(dt: number) {
    const c = this.ctl, a = this.air, inr = this.inertia();
    const [p, q, r] = this.rate;
    const { phi, theta } = qToEuler(this.att);
    const qbarF = Math.max(a.qbar, 1500);
    const V = Math.max(a.V, 40);
    const alpha = a.alpha, beta = a.beta;
    let stabCmd: number, ailCmd: number, rudCmd: number;
    // command prefilter (stick shaping): ~0.12 s lag on pitch so steps don't overshoot the g limit
    this.stickF += (c.stickY - this.stickF) * Math.min(1, dt / 0.12);

    // flaps: HALF/FULL are honoured below 240 KCAS (PA); above that the flaps run the AUTO schedule
    const pa = c.flaps > 0 && a.kcas < 240;
    a.mode = this.wow ? "WOW" : pa ? "PA" : "UA";

    if (this.wow && a.V < 75) {
      // weight on wheels: direct (mechanical-like) stick to surfaces, takeoff trim 4 deg nose up
      stabCmd = -c.stickY * 20 * D2R - 4 * D2R;
      ailCmd = c.stickX * 25 * D2R;
      rudCmd = -c.pedals * 30 * D2R;
      this.iq = 0; this.ip = 0;
    } else {
      // ---------------- pitch: g command (UA) / AoA command (PA), PI on pitch rate, dynamic inversion
      let qCmd: number;
      const cg = Math.cos(theta) * Math.cos(phi);
      if (!pa) {
        // neutral stick holds 1 g, compensated for bank up to 60 deg so hands-off turns hold altitude
        const comp = Math.min(1 / Math.max(Math.cos(phi), 0.5), 2) * Math.cos(theta);
        const nzCmd = (this.stickF >= 0 ? comp + this.stickF * (7.5 - comp) : comp + this.stickF * (comp + 3.0));
        // feed-forward path rate plus normal-load error (true g command: holds the flight path as speed changes)
        qCmd = (nzCmd - cg) * G / V + 1.5 * (nzCmd - a.nz) * G / V;
        // AoA limiter: full aft stick tops out near 35 deg; forward limit -10 deg
        qCmd = Math.min(qCmd, 1.6 * (35 * D2R - alpha) + 0.02);
        qCmd = Math.max(qCmd, 1.6 * (-10 * D2R - alpha) - 0.02);
        qCmd = clamp(qCmd, -0.45, 0.6);
        // hard g limiter: pull back toward 7.5 g / -3 g with the measured load factor
        if (a.nz > 7.0) qCmd = Math.min(qCmd, q - 2.5 * (a.nz - 7.5) * G / V);
        if (a.nz < -2.6) qCmd = Math.max(qCmd, q + 2.5 * (-3 - a.nz) * G / V);
      } else {
        // PA: hands-off holds on-speed AoA (8.1 deg); stick adds +-10 deg; throttle flies the glide path
        const aCmd = 8.1 * D2R + c.stickY * (c.stickY > 0 ? 14 : 10) * D2R;
        const path = (a.nz - cg) * G / V;
        qCmd = clamp(1.4 * (aCmd - alpha) + path, -0.4, 0.5);
      }
      const eq = qCmd - q;
      const qdotDes = 5.0 * eq + 9.0 * this.iq;
      // inversion: moment coefficient needed, minus what the airframe already makes
      const ks = EFF.ks(a.mach);
      const clNow = clBasic(alpha, a.mach);
      const cmAir = EFF.cmBasic(alpha) + EFF.cmQ(alpha) * GEOM.c / (2 * V) * q + EFF.ac(a.mach) * (clNow + 0.0204)
        - 0.06 * this.surf.tef / (45 * D2R) + 0.02 * this.surf.speedbrake;
      const cmNeed = (inr.Iyy * qdotDes + (inr.Ixx - inr.Izz) * p * r + inr.Ixz * (p * p - r * r)) / (qbarF * GEOM.S * GEOM.c) - cmAir;
      stabCmd = cmNeed / (EFF.cmStab(alpha) * ks);
      // integrator with anti-windup (stop integrating into a saturated stabilator)
      const sat = (stabCmd > ACT.stab.max && eq < 0) || (stabCmd < ACT.stab.min && eq > 0);
      if (!sat) this.iq = clamp(this.iq + eq * dt, -0.6, 0.6);

      // ---------------- roll: rate command, max 225 deg/s UA (less at high AoA, low q, PA)
      const pMax = (pa ? 110 : 225) * D2R * clamp(1 - (alpha - 15 * D2R) / (30 * D2R), 0.25, 1) * clamp(a.qbar / 6000, 0.35, 1);
      const pCmd = c.stickX * pMax;
      const ep = pCmd - p;
      const pdotDes = 4.0 * ep + 2.0 * this.ip;
      this.ip = clamp(this.ip + ep * dt, -0.5, 0.5);
      const qsb = qbarF * GEOM.S * GEOM.b, b2V = GEOM.b / (2 * V);
      const clAir = EFF.clBeta(alpha) * beta + b2V * (EFF.clP(alpha) * p + EFF.clR(alpha) * r) + EFF.clRud(alpha) * this.act.rud;
      const clAil = EFF.clAil(alpha);
      ailCmd = (inr.Ixx * pdotDes / qsb - clAir) / (Math.abs(clAil) > 0.02 ? clAil : 0.02);

      // ---------------- yaw: sideslip suppression, roll about the velocity vector, turn coordination, pedals
      const rCmd = p * Math.tan(clamp(alpha, -0.3, 0.9)) + G * Math.sin(phi) * Math.cos(theta) / V;
      const betaCmd = -c.pedals * (pa ? 12 : 8) * D2R;
      const rdotDes = 3.0 * (rCmd - r) + 7.0 * (beta - betaCmd);
      const cnAir = EFF.cnBeta(alpha) * beta + b2V * (EFF.cnP(alpha) * p + EFF.cnR(alpha) * r) + EFF.cnAil(alpha) * this.act.ail;
      const cnRud = EFF.cnRud(alpha);
      rudCmd = (inr.Izz * rdotDes / qsb - cnAir) / (Math.abs(cnRud) > 0.015 ? cnRud : -0.015);
    }

    // ---------------- actuators: first order with rate and position limits (Table 2)
    const actuate = (x: number, cmd: number, s: { min: number; max: number; rate: number; bw: number }) =>
      clamp(approach(x, clamp(cmd, s.min, s.max), Math.min(s.rate, Math.abs(clamp(cmd, s.min, s.max) - x) * s.bw), dt), s.min, s.max);
    this.act.stab = actuate(this.act.stab, stabCmd, ACT.stab);
    // roll uses +-25 deg of aileron; the extra droop range (to 45) belongs to the flaps
    this.act.ail = actuate(this.act.ail, ailCmd, { ...ACT.ail, min: -25 * D2R, max: 25 * D2R });
    this.act.rud = actuate(this.act.rud, rudCmd, ACT.rud);
    // differential stabilator follows the roll command (visual + it is how the real jet rolls fast)
    this.act.dstab = approach(this.act.dstab, clamp(this.act.ail * 0.4, -10 * D2R, 10 * D2R), 40 * D2R, dt);

    // ---------------- secondary surfaces (schedules)
    const at = isa(-this.pos[2]);
    // NASA HARV leading-edge flap schedule: dLEF = 1.38 alpha - 9.05 qbar/ps + 1.45 (deg), 0..33
    let lef = clamp(1.38 * alpha / D2R - 9.05 * a.qbar / at.p + 1.45, 0, 33);
    let tef = 0;
    if (pa) { tef = c.flaps === 2 ? 45 : 30; lef = Math.max(lef, c.flaps === 2 ? 12 : 9); }
    else if (a.mach < 1.05) tef = clamp((alpha / D2R - 4) * 0.9, 0, 8);   // UA: small TEF with AoA
    if (this.wow && !pa) lef = 0;
    this.surf.lef = approach(this.surf.lef, lef * D2R, 15 * D2R, dt);
    this.surf.tef = approach(this.surf.tef, tef * D2R, 18 * D2R, dt);
    // aileron droop with flaps (to 45 deg full) on top of the roll deflection
    const droop = pa ? (c.flaps === 2 ? 42 : 25) * D2R : 0;
    // +ail rolls right (Cl_da > 0): left aileron trailing edge down, right one up
    this.surf.ailL = clamp(droop + this.act.ail, -25 * D2R, 45 * D2R);
    this.surf.ailR = clamp(droop - this.act.ail, -25 * D2R, 45 * D2R);
    this.surf.stabL = clamp(this.act.stab + this.act.dstab, ACT.stab.min, ACT.stab.max);
    this.surf.stabR = clamp(this.act.stab - this.act.dstab, ACT.stab.min, ACT.stab.max);
    // rudders: both deflect together; toe-in 10 deg each on the ground with flaps down for rotation
    const toe = this.wow && pa ? 10 * D2R : 0;
    this.surf.rudL = clamp(this.act.rud + toe, ACT.rud.min, ACT.rud.max);
    this.surf.rudR = clamp(this.act.rud - toe, ACT.rud.min, ACT.rud.max);
    this.surf.speedbrake = approach(this.surf.speedbrake, c.speedbrake && a.kcas > 0 && !(pa && false) ? 1 : 0, 0.5, dt);
    this.surf.gear = approach(this.surf.gear, c.gearDown ? 1 : 0, 1 / 6, dt);   // ~6 s cycle
    this.surf.hook = approach(this.surf.hook, c.hook ? 1 : 0, 0.8, dt);
    // ground-only items: the canopy closes itself and the wings spread above taxi speeds
    if (!this.wow || a.kcas > 40) c.canopy = false;
    if (!this.wow || a.kcas > 20) c.wingFold = false;
    if (!this.wow) c.launchBar = false;
    this.surf.canopy = approach(this.surf.canopy, c.canopy ? 1 : 0, 1 / 5, dt);
    this.surf.fold = approach(this.surf.fold, c.wingFold ? 1 : 0, 1 / 12, dt);
    this.surf.probe = approach(this.surf.probe, c.probe ? 1 : 0, 1 / 4, dt);
    this.surf.launchBar = approach(this.surf.launchBar, c.launchBar ? 1 : 0, 1 / 1.5, dt);
  }

  // ---------------------------------------------------------------- engines (two F404s)
  private engines(dt: number) {
    const { n, ab } = this.leverToEngine(this.ctl.throttle);
    let ff = 0, thrust = 0;
    for (let e = 0; e < 2; e++) {
      // spool: idle -> mil in about 4 s (slower at low rpm), down a little quicker
      const up = n > this.n[e];
      const tau = up ? 1.9 - 1.3 * this.n[e] : 1.1;
      this.n[e] += (n - this.n[e]) * Math.min(1, dt / tau);
      if (this.fuel <= 0) this.n[e] = Math.max(0, this.n[e] - dt * 0.2);
      // afterburner: needs the core at mil; light-off delay then ~0.5 s rise
      if (ab > 0 && this.n[e] > 0.97 && this.fuel > 0) this.abLight[e] = Math.min(1, this.abLight[e] + dt / 0.5);
      else this.abLight[e] = 0;
      const abTarget = this.abLight[e] >= 1 ? ab : 0;
      this.ab[e] += (abTarget - this.ab[e]) * Math.min(1, dt / 0.45);
      const t = engineThrust(this.n[e], this.ab[e], this.air.mach, -this.pos[2]);
      thrust += t.thrust;
      ff += t.mil * ENGINE.tsfcMil + t.abPart * ENGINE.tsfcAB;
      // nozzle (0 closed .. 1 fully open, the exit 0.512 -> 0.715 m): F404 schedule (NATOPS-style NOZ position): ~78%
      // open at idle, closing as N2 rises to ~5% at MIL; with afterburner it opens with the burner (lead on light-off
      // so the fan does not stall), fully open at MAX. Hydraulic actuators: rate-limited, about 1.2 s full travel.
      const dry = 0.78 * (1 - smooth01((this.n[e] - 0.25) / 0.67)) + 0.05;
      const lit = this.abLight[e] > 0 ? 0.25 + 0.75 * Math.max(this.ab[e], 0.12 * this.abLight[e]) : 0;
      const cmd = clamp(Math.max(dry, lit), 0, 1);
      const rate = 0.85 * dt, dn = cmd - this.surf.nozzle[e];
      this.surf.nozzle[e] += clamp(dn * Math.min(1, dt / 0.12), -rate, rate);
      this.surf.ab[e] = this.ab[e] * (this.abLight[e] >= 1 ? 1 : 0);
      this.surf.rpm[e] = 0.62 + 0.38 * this.n[e];
    }
    this.fuel = Math.max(0, this.fuel - ff * dt);
    this.air.thrust = thrust;
    this.air.ff = ff;
    return thrust;
  }

  // ---------------------------------------------------------------- equations of motion
  private deriv(pos: V3, vel: V3, att: Q4, rate: V3, thrust: number, out: { gearF: number[] } | null) {
    const m = this.mass, inr = this.inertia();
    const [u, v, w] = vel;
    // air-relative velocity: inertial minus (mean wind rotated into the body + gusts)
    const wx = this.weather, wB = qRot(qInv(att), wx.windNED);
    const ua = u - wB[0] - wx.gustBody[0], va = v - wB[1] - wx.gustBody[1], wa = w - wB[2] - wx.gustBody[2];
    const V = Math.max(Math.hypot(ua, va, wa), 0.1);
    const h = -pos[2];
    const at = isa(h);
    const qbar = 0.5 * at.rho * V * V;
    const alpha = Math.atan2(wa, Math.max(Math.abs(ua), 0.1) * Math.sign(ua || 1));
    const beta = Math.asin(clamp(va / V, -1, 1));
    const mach = V / at.a;
    const ground = this.groundAt(pos[1], pos[0]);
    const s = this.surf;
    const co = aero({
      alpha: V > 5 ? alpha : 0, beta: V > 5 ? beta : 0, mach, p: rate[0] - wx.gustP, q: rate[1], r: rate[2], V,
      stab: this.act.stab, ail: this.act.ail, rud: this.act.rud, tef: s.tef, gear: s.gear, speedbrake: s.speedbrake,
      hOverB: (h - ground - 1.2) / GEOM.b, stores: this.storeDrag(),
    });
    const ca = Math.cos(alpha), sa = Math.sin(alpha);
    const qS = qbar * GEOM.S;
    let F: V3 = [qS * (-co.CD * ca + co.CL * sa) + thrust, qS * co.CY, qS * (-co.CD * sa - co.CL * ca)];
    let M: V3 = [qS * GEOM.b * co.Cl, qS * GEOM.c * co.Cm, qS * GEOM.b * co.Cn];
    const aeroF = F;

    // gravity
    const gB = qRot(qInv(att), [0, 0, m * G]);
    F = [F[0] + gB[0], F[1] + gB[1], F[2] + gB[2]];

    // landing gear: spring-damper struts along body z, tyre friction in the ground plane
    const gearOut = this.surf.gear > 0.98;
    let wow = false;
    for (let k = 0; k < STRUTS.length; k++) {
      const st = STRUTS[k];
      if (!gearOut) { if (out) out.gearF[k] = 0; continue; }
      const pN = qRot(att, st.at);
      const down = pos[2] + pN[2];                 // NED down of the wheel bottom at full extension
      const pen = down - (-ground);
      if (pen <= 0) { if (out) out.gearF[k] = 0; continue; }
      wow = true;
      const vP = qRot(att, [u + rate[1] * st.at[2] - rate[2] * st.at[1], v + rate[2] * st.at[0] - rate[0] * st.at[2], w + rate[0] * st.at[1] - rate[1] * st.at[0]]);
      const comp = Math.min(pen, st.stroke);
      let Nf = st.k * comp + st.c * vP[2] + (pen > st.stroke ? (pen - st.stroke) * 5e6 : 0);
      Nf = Math.max(0, Nf);
      if (out) out.gearF[k] = comp;
      // wheel heading in the ground plane (body x rotated by nose-wheel steering)
      const steer = st.steer ? this.surf.steer : 0;
      const xb = qRot(att, [Math.cos(steer), Math.sin(steer), 0]);
      const hx = Math.hypot(xb[0], xb[1]) || 1;
      const fwd: V3 = [xb[0] / hx, xb[1] / hx, 0], side: V3 = [-fwd[1], fwd[0], 0];
      const vl = vP[0] * fwd[0] + vP[1] * fwd[1], vs = vP[0] * side[0] + vP[1] * side[1];
      const brake = st.brake ? this.ctl.brakes : 0;
      const muRoll = 0.02 + 0.55 * brake;               // anti-skid keeps braking near the friction peak
      const fl = -muRoll * Nf * clamp(vl / 0.3, -1, 1);
      const fs = -0.75 * Nf * clamp(vs / 0.25, -1, 1);
      const fN: V3 = [fwd[0] * fl + side[0] * fs, fwd[1] * fl + side[1] * fs, -Nf];
      const fB = qRot(qInv(att), fN);
      F = [F[0] + fB[0], F[1] + fB[1], F[2] + fB[2]];
      const mB = cross(st.at, fB);
      M = [M[0] + mB[0], M[1] + mB[1], M[2] + mB[2]];
    }
    if (out) this.wow = wow;

    // rigid body
    const [p, q, r] = rate;
    const du: V3 = [F[0] / m - (q * w - r * v), F[1] / m - (r * u - p * w), F[2] / m - (p * v - q * u)];
    const { Ixx, Iyy, Izz, Ixz } = inr;
    const L = M[0] - (Izz - Iyy) * q * r + Ixz * p * q;
    const Mm = M[1] - (Ixx - Izz) * p * r - Ixz * (p * p - r * r);
    const N = M[2] - (Iyy - Ixx) * p * q - Ixz * q * r;
    const det = Ixx * Izz - Ixz * Ixz;
    const dRate: V3 = [(Izz * L + Ixz * N) / det, Mm / Iyy, (Ixz * L + Ixx * N) / det];
    const dPos = qRot(att, vel);
    const [qw, qx, qy, qz] = att;
    const dAtt: Q4 = [0.5 * (-qx * p - qy * q - qz * r), 0.5 * (qw * p + qy * r - qz * q), 0.5 * (qw * q + qz * p - qx * r), 0.5 * (qw * r + qx * q - qy * p)];
    if (out) {
      // load factors (pilot reads specific force; nz positive pulling up)
      const sf: V3 = [F[0] - gB[0], F[1] - gB[1], F[2] - gB[2]];
      this.lastSpecific = [sf[0] / m, sf[1] / m, sf[2] / m];
      Object.assign(this.air, { V, alpha, beta, mach, qbar, rho: at.rho, h });
      void aeroF;
    }
    return { dPos, du, dAtt, dRate };
  }

  /** Advance one fixed step. */
  step(dt: number) {
    if (this.crashed) return;
    this.time += dt;
    const a = this.air;
    this.weather.update(dt, a.V, a.agl);
    // air data first (from the current state) so the FCS sees fresh values
    const gearF = [0, 0, 0];
    this.deriv(this.pos, this.vel, this.att, this.rate, a.thrust, { gearF });
    a.nz = -this.lastSpecific[2] / G;
    a.ny = this.lastSpecific[1] / G;
    a.kcas = Math.sqrt(2 * a.qbar / 1.225) / KT;   // calibrated ~ equivalent airspeed at these speeds
    a.wow = this.wow;
    // nose-wheel steering: high gain (+-75 deg) below 10 kt, low gain (+-16 deg) to 60 kt, off above
    const gs = Math.hypot(this.vel[0], this.vel[1]);
    const nws = this.wow ? (gs < 5 ? 75 : gs < 31 ? 16 : 0) : 0;
    this.surf.steer = approach(this.surf.steer, this.ctl.pedals * nws * D2R, 60 * D2R, dt);
    this.fcs(dt);
    const thrust = this.engines(dt);

    // RK4
    const s0 = { pos: this.pos, vel: this.vel, att: this.att, rate: this.rate };
    const addS = (s: typeof s0, d: ReturnType<F18["deriv"]>, h: number) => ({
      pos: [s.pos[0] + d.dPos[0] * h, s.pos[1] + d.dPos[1] * h, s.pos[2] + d.dPos[2] * h] as V3,
      vel: [s.vel[0] + d.du[0] * h, s.vel[1] + d.du[1] * h, s.vel[2] + d.du[2] * h] as V3,
      att: qNorm([s.att[0] + d.dAtt[0] * h, s.att[1] + d.dAtt[1] * h, s.att[2] + d.dAtt[2] * h, s.att[3] + d.dAtt[3] * h]),
      rate: [s.rate[0] + d.dRate[0] * h, s.rate[1] + d.dRate[1] * h, s.rate[2] + d.dRate[2] * h] as V3,
    });
    const k1 = this.deriv(s0.pos, s0.vel, s0.att, s0.rate, thrust, null);
    const s1 = addS(s0, k1, dt / 2);
    const k2 = this.deriv(s1.pos, s1.vel, s1.att, s1.rate, thrust, null);
    const s2 = addS(s0, k2, dt / 2);
    const k3 = this.deriv(s2.pos, s2.vel, s2.att, s2.rate, thrust, null);
    const s3 = addS(s0, k3, dt);
    const k4 = this.deriv(s3.pos, s3.vel, s3.att, s3.rate, thrust, null);
    const comb = (f: (d: ReturnType<F18["deriv"]>) => number[], i: number) => (f(k1)[i] + 2 * f(k2)[i] + 2 * f(k3)[i] + f(k4)[i]) / 6;
    this.pos = [0, 1, 2].map((i) => s0.pos[i] + dt * comb((d) => d.dPos, i)) as V3;
    this.vel = [0, 1, 2].map((i) => s0.vel[i] + dt * comb((d) => d.du, i)) as V3;
    this.att = qNorm([0, 1, 2, 3].map((i) => s0.att[i] + dt * comb((d) => d.dAtt, i)) as Q4);
    this.rate = [0, 1, 2].map((i) => s0.rate[i] + dt * comb((d) => d.dRate, i)) as V3;

    // gear visuals
    for (let k = 0; k < 3; k++) {
      this.surf.strut[k] = gearF[k];
      if (this.wow && gearF[k] > 0) this.surf.wheelSpin[k] += this.vel[0] / STRUTS[k].rWheel * dt;
      else this.surf.wheelSpin[k] += this.vel[0] / STRUTS[k].rWheel * dt * 0;   // wheels spin down (braked) in flight
    }
    const ground = this.groundAt(this.pos[1], this.pos[0]);
    a.agl = -this.pos[2] - ground;
    a.vs = -qRot(this.att, this.vel)[2];

    // crash check: hard points below ground, or touchdown far too hard / gear up
    for (const hp of HARD) {
      const pN = qRot(this.att, hp);
      if (this.pos[2] + pN[2] > -ground + 0.02) { this.crashed = `airframe struck the ground at ${(a.V / KT).toFixed(0)} kt`; return; }
    }
    if (this.wow && a.vs < -7.5) this.crashed = `gear collapsed: ${(-a.vs).toFixed(1)} m/s sink at touchdown`;
    if (!this.wow && (a.mach > 2.0 || a.nz > 12)) this.crashed = a.mach > 2.0 ? "overspeed (structure)" : "overstress (structure)";
  }

  /** Advance real time `dt` with fixed substeps. */
  advance(dt: number, h = 1 / 240) {
    this.acc += dt;
    while (this.acc >= h) { this.step(h); this.acc -= h; }
    return this.acc / h;   // interpolation fraction (unused for now)
  }
  private acc = 0;

  // ---------------------------------------------------------------- outputs
  /** World ENU position (east, north, up). */
  enu(): V3 { return [this.pos[1], this.pos[0], -this.pos[2]]; }
  euler() { return qToEuler(this.att); }
  /** body -> NED rotation as a quaternion (w, x, y, z) */
  quat(): Q4 { return this.att; }
  /** ground speed (m/s) */
  groundSpeed() { const v = this.velNED(); return Math.hypot(v[0], v[1]); }
  /** velocity in NED */
  velNED(): V3 { return qRot(this.att, this.vel); }
  bodyToNED(v: V3): V3 { return qRot(this.att, v); }
}
