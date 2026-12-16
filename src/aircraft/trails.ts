// Wingtip vortex condensation trails, simulated in the air mass.
//
// Each tip lays down points as it moves (every ~3 m or 1/20 s). Once laid down a point belongs to the air,
// not the jet:
//  - it drifts with the wind;
//  - it sinks with the vortex pair's mutual downwash, w = Gamma / (2 pi b0), Gamma = n W / (rho V b0),
//    b0 = (pi / 4) b (elliptic loading), along the lift direction it had when laid down (about 10 m/s at 7.5 g,
//    so a hard turn leaves a corkscrew that falls away from the flight path);
//  - its core spreads by turbulent diffusion, r = r0 + k sqrt(age), conserving condensate (optical depth
//    across the tube goes as 1/r);
//  - its vapour evaporates as the core pressure relaxes and dry air mixes in: e-folding life from humidity.
// A live head point sits on the tip itself, so the trail starts at the wingtip with no gap.
import type { F18 } from "../sim/f18.ts";
import { modelToBody } from "../sim/f18.ts";

type V3 = [number, number, number];
/** segments per side; must match TRAIL_SEG in aircraft.wgsl */
export const TRAIL_SEG = 128;
const FLOATS = 8;

interface Pt { p: V3; sink: V3; age: number; i0: number; u: number }

const TIP: V3[] = [modelToBody(12.6, -5.9, 0.25), modelToBody(12.6, 5.9, 0.25)];

export class TipTrails {
  private pts: Pt[][] = [[], []];
  private head: { p: V3; i: number; u: number }[] = [{ p: [0, 0, 0], i: 0, u: 0 }, { p: [0, 0, 0], i: 0, u: 0 }];
  private sinceEmit = [0, 0];
  private lastTime = -1;
  /** vapour e-folding life (s) */
  life = 1.5;
  readonly data = new Float32Array(2 * (TRAIL_SEG + 1) * FLOATS);

  clear() { this.pts = [[], []]; this.sinceEmit = [0, 0]; }
  get active() { return this.pts[0].length + this.pts[1].length > 0 || this.head[0].i > 0.003; }

  /** advance by the simulated dt: `intensity` 0..1 at the tips now, humidity 0..1 */
  update(jet: F18, dt: number, intensity: number, humidity: number) {
    // restart / crash / teleport (an airborne reset keeps the sim clock): drop the old air-mass trails
    const pNow = jet.enu(), hp = this.head[0].p;
    if (jet.time < this.lastTime || jet.crashed || Math.hypot(pNow[0] - hp[0], pNow[1] - hp[1], pNow[2] - hp[2]) > 200) this.clear();
    this.lastTime = jet.time;
    if (dt <= 0) return;
    this.life = 0.3 + 2.2 * humidity * humidity;
    const toENU = (v: V3): V3 => { const n = jet.bodyToNED(v); return [n[1], n[0], -n[2]]; };
    const pos = jet.enu();
    const wN = jet.weather.windNED;
    const wind: V3 = [wN[1], wN[0], -wN[2]];
    // vortex-pair descent along the (current) lift direction
    const a = jet.air, b0 = Math.PI / 4 * 11.43;
    const gamma = a.nz * jet.mass * 9.80665 / (Math.max(a.rho, 0.05) * Math.max(a.V, 30) * b0);
    const wSink = Math.max(-15, Math.min(15, gamma / (2 * Math.PI * b0)));
    const down = toENU([0, 0, 1]);                 // body z (down): opposite to lift for positive g
    const sink: V3 = [down[0] * wSink, down[1] * wSink, down[2] * wSink];
    for (let s = 0; s < 2; s++) {
      const list = this.pts[s];
      for (const q of list) {
        q.age += dt;
        // the pair's descent slows as the vortices decay (roughly a few seconds)
        const k = Math.exp(-q.age / 6);
        q.p = [q.p[0] + (wind[0] + q.sink[0] * k) * dt, q.p[1] + (wind[1] + q.sink[1] * k) * dt, q.p[2] + (wind[2] + q.sink[2] * k) * dt];
      }
      while (list.length && list[0].i0 * Math.exp(-list[0].age / this.life) < 0.004) list.shift();
      const t = toENU(TIP[s]);
      const tip: V3 = [pos[0] + t[0], pos[1] + t[1], pos[2] + t[2]];
      const last = list[list.length - 1];
      const step = last ? Math.hypot(tip[0] - last.p[0], tip[1] - last.p[1], tip[2] - last.p[2]) : 0;
      const u = (last?.u ?? this.head[s].u) + step;
      this.head[s] = { p: tip, i: intensity, u };
      this.sinceEmit[s] += dt;
      // lay a point down (also one zero-intensity point to close a trail when the condensation stops)
      const wants = intensity > 0.003 || (last && last.i0 > 0.003);
      if (wants && (step > 3 || this.sinceEmit[s] > 0.05 || !last)) {
        list.push({ p: tip, sink, age: 0, i0: intensity, u });
        this.sinceEmit[s] = 0;
        if (list.length > TRAIL_SEG) list.shift();
      }
    }
  }

  /** camera-relative points for the GPU, oldest first, the live head last */
  pack(cam: V3) {
    const d = this.data;
    d.fill(0);
    for (let s = 0; s < 2; s++) {
      const list = this.pts[s];
      const all = [...list.map((q) => ({ p: q.p, age: q.age, i0: q.i0, u: q.u })), { p: this.head[s].p, age: 0, i0: this.head[s].i, u: this.head[s].u }];
      const n = Math.min(all.length, TRAIL_SEG + 1);
      // only draw the head when there is a trail to attach it to
      if (n < 2) continue;
      const start = all.length - n;
      for (let k = 0; k < n; k++) {
        const q = all[start + k];
        const r = 0.05 + 0.18 * Math.sqrt(q.age);
        const dens = q.i0 * Math.exp(-q.age / this.life) * (0.05 / r) * 2.5;
        const o = (s * (TRAIL_SEG + 1) + k) * FLOATS;
        d[o] = q.p[0] - cam[0]; d[o + 1] = q.p[1] - cam[1]; d[o + 2] = q.p[2] - cam[2]; d[o + 3] = r;
        d[o + 4] = dens; d[o + 5] = q.u % 4096; d[o + 6] = 0; d[o + 7] = 1;
      }
    }
    return d;
  }
}
