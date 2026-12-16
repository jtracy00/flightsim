// Wind and atmospheric turbulence for the flight model. Pure TypeScript, deterministic (seeded noise), so the
// headless flight-test cards and replays stay reproducible.
//
// Mean wind: a surface wind (reported at 10 m) with a power-law boundary layer (exponent 1/7) that reaches 1.6x
// the surface value near 270 m and holds it above.
// Turbulence: the Dryden model of MIL-F-8785C (public). Low altitude (< 1000 ft AGL): scales and intensities
// from height and the wind at 20 ft (W20 = 15 / 30 / 45 kt for light / moderate / severe); medium/high
// altitude (> 2000 ft): L = 1750 ft and sigma 5 / 10 / 20 ft/s; linear blend in between. Linear gusts u, v, w
// in body axes (the usual simplification of the mean-wind frame) plus the roll gust p, which is what rocks
// the wings in chop.
const FT = 0.3048, KT = 0.514444;

export type TurbLevel = 0 | 1 | 2 | 3;
export const TURB_NAMES = ["none", "light", "moderate", "severe"] as const;
const W20_KT = [0, 15, 30, 45];
const SIGMA_HI_FTS = [0, 5, 10, 20];

/** small seeded PRNG (mulberry32) with a Gaussian draw */
function rng(seed: number) {
  let a = seed >>> 0;
  const u = () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  return () => Math.sqrt(-2 * Math.log(u() + 1e-12)) * Math.cos(2 * Math.PI * u());
}

export class Weather {
  /** surface wind: direction it blows FROM (rad true) and speed at 10 m (m/s) */
  windFrom = 0;
  windSpeed = 0;
  turb: TurbLevel = 0;
  /** outputs, refreshed by update(): mean wind (NED, m/s), linear gusts (body, m/s), roll gust (rad/s) */
  windNED: [number, number, number] = [0, 0, 0];
  gustBody: [number, number, number] = [0, 0, 0];
  gustP = 0;
  private gauss = rng(0x5eed);
  // unit-variance shaping filter states: u and p first order, v and w second order (2 states each)
  private xu = 0; private xp = 0;
  private v1 = 0; private v2 = 0; private w1 = 0; private w2 = 0;

  private span: number;
  constructor(span = 11.43) { this.span = span; }

  reset(seed = 0x5eed) {
    this.gauss = rng(seed);
    this.xu = this.xp = this.v1 = this.v2 = this.w1 = this.w2 = 0;
    this.gustBody = [0, 0, 0];
    this.gustP = 0;
  }

  /** mean wind speed (m/s) at a height above ground */
  windAt(agl: number) {
    return this.windSpeed * Math.min(1.6, Math.pow(Math.max(agl, 1) / 10, 1 / 7));
  }

  /** Dryden scales (m) and intensities (m/s) at a height above ground */
  scales(agl: number) {
    const hf = Math.max(agl / FT, 10);
    const lo = () => {
      const k = 0.177 + 0.000823 * Math.min(hf, 1000);
      const sw = 0.1 * W20_KT[this.turb] * KT;                // m/s
      return { Lu: Math.min(hf, 1000) / Math.pow(k, 1.2) * FT, Lw: Math.min(hf, 1000) * FT, su: sw / Math.pow(k, 0.4), sw };
    };
    // high-altitude intensity eases off above ~35,000 ft
    const hi = () => {
      const s = SIGMA_HI_FTS[this.turb] * FT * (hf > 35000 ? Math.max(0.3, 1 - (hf - 35000) / 25000) : 1);
      return { Lu: 1750 * FT, Lw: 1750 * FT, su: s, sw: s };
    };
    if (hf <= 1000) return lo();
    if (hf >= 2000) return hi();
    const a = lo(), b = hi(), t = (hf - 1000) / 1000;
    return { Lu: a.Lu + (b.Lu - a.Lu) * t, Lw: a.Lw + (b.Lw - a.Lw) * t, su: a.su + (b.su - a.su) * t, sw: a.sw + (b.sw - a.sw) * t };
  }

  /** advance the gust filters by dt at airspeed V (m/s) and height above ground agl (m) */
  update(dt: number, V: number, agl: number) {
    const w = this.windAt(agl);
    this.windNED = [-w * Math.cos(this.windFrom), -w * Math.sin(this.windFrom), 0];
    if (this.turb === 0) { this.gustBody = [0, 0, 0]; this.gustP = 0; return; }
    if (!(dt > 0)) return;
    const Va = Math.max(V, 20);
    const { Lu, Lw, su, sw } = this.scales(agl);
    const tu = Lu / Va, tw = Lw / Va, tp = 4 * this.span / (Math.PI * Va);
    // sub-step so the filters stay accurate when the time constants get short (low and fast)
    const n = Math.min(12, Math.max(1, Math.ceil(dt / (0.1 * Math.min(tu, tw, tp)))));
    const h = dt / n;
    const g = this.gauss;
    for (let k = 0; k < n; k++) {
      // first order 1/(1 + tau s): white noise of PSD 2 tau gives unit variance
      this.xu += (Math.sqrt(2 * tu / h) * g() - this.xu) * (h / tu);
      this.xp += (Math.sqrt(2 * tp / h) * g() - this.xp) * (h / tp);
      // second order (1 + sqrt3 tau s)/(1 + tau s)^2: white noise of PSD tau gives unit variance
      // (state z2 = tau * dz1/dt, so the state stays bounded when tau jumps with height or speed)
      const so = (z1: number, z2: number, tau: number) => {
        const nIn = Math.sqrt(tau / h) * g();
        const z2n = z2 + h * (nIn - z1 - 2 * z2) / tau;
        return [z1 + h * z2n / tau, z2n];
      };
      [this.v1, this.v2] = so(this.v1, this.v2, tu);
      [this.w1, this.w2] = so(this.w1, this.w2, tw);
    }
    const yv = this.v1 + Math.sqrt(3) * this.v2;
    const yw = this.w1 + Math.sqrt(3) * this.w2;
    this.gustBody = [su * this.xu, su * yv, sw * yw];
    // roll gust (MIL-F-8785C): sigma_p = sigma_w sqrt(0.8 / V) (pi / 4b)^(1/6) / Lw^(1/3), in feet units
    const sp = (sw / FT) * Math.sqrt(0.8 / (Va / FT)) * Math.pow(Math.PI / (4 * this.span / FT), 1 / 6) / Math.pow(Lw / FT, 1 / 3);
    this.gustP = sp * this.xp;
  }
}
