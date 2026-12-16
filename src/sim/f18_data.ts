// Legacy F/A-18 Hornet aircraft data. Pure data + coefficient functions, no rendering.
//
// Aerodynamics: closed-form least-squares fits of the NASA F/A-18 High Alpha Research Vehicle (HARV)
// flight-test database, from Chakraborty, Seiler & Balas, "Susceptibility of F/A-18 Flight Controllers to
// the Falling-Leaf Mode" (AIAA GNC / JGCD 2010-11), Appendix A, Tables 8-9. Angles and deflections in radians,
// rates in rad/s. Valid for 0 <= alpha <= 60 deg, subsonic, LEF/TEF on their normal schedules.
//
// What is ours (extrapolation outside the HARV data, flagged with EXT): negative alpha, Mach effects
// (compressibility lift slope, transonic drag rise, aft shift of the aerodynamic centre), the clean
// zero-lift drag floor, flap/gear/speedbrake increments and ground effect. These are tuned so the test
// cards (tools/testcards.ts) hit published Hornet numbers.

export const FT = 0.3048;
export const SLUGFT2 = 1.35581795;   // slug ft^2 -> kg m^2
export const LBF = 4.448222;
export const KT = 0.514444;
export const D2R = Math.PI / 180;

/** Table 1 of the paper (HARV test configuration), SI. */
export const GEOM = {
  S: 400 * FT * FT,        // wing area, m^2 (37.16)
  b: 37.42 * FT,           // span without tip missiles, m (11.41)
  c: 11.52 * FT,           // mean aerodynamic chord, m (3.51)
  // inertias at the paper's 1034.5 slug (15,097 kg) test weight; scaled with mass at run time
  m0: 1034.5 * 14.5939,
  Ixx: 23000 * SLUGFT2,
  Iyy: 151293 * SLUGFT2,
  Izz: 169945 * SLUGFT2,
  Ixz: -2971 * SLUGFT2,
};

/** Table 2: actuators. limits in rad, rate rad/s, first-order bandwidth rad/s. */
export const ACT = {
  stab: { min: -24 * D2R, max: 10.5 * D2R, rate: 40 * D2R, bw: 30 },
  ail: { min: -25 * D2R, max: 45 * D2R, rate: 100 * D2R, bw: 48 },
  rud: { min: -30 * D2R, max: 30 * D2R, rate: 61 * D2R, bw: 40 },
};

/** Mass breakdown (public figures), kg. */
export const MASS = {
  empty: 10455,            // 23,050 lb operating empty
  pilotGunAmmo: 420,       // pilot + 578 rounds 20 mm
  aim9: 2 * 86,            // wingtip AIM-9 + rails
  fuelInternal: 4926,      // 10,860 lb JP-5
  tank330: 1000 + 120,     // centreline 330 gal tank full + empty weight (optional)
};

/** F404-GE-402 per engine, sea-level static. */
export const ENGINE = {
  idle: 0.06 * 48930,      // ground idle thrust, N (approx)
  mil: 11000 * LBF,        // 48.9 kN
  max: 17750 * LBF,        // 79.0 kN
  // specific fuel consumption, kg/(N s) (0.81 and 1.74 lb/(lbf h); 1 lb/(lbf h) = 0.10197/3600 kg/(N s))
  tsfcMil: 0.81 * 0.10197 / 3600,
  tsfcAB: 1.74 * 0.10197 / 3600,
};

// ---------------------------------------------------------------- HARV polynomial fits (Tables 8-9)
const poly = (a: number, c: number[]) => { let s = 0; for (let i = c.length - 1; i >= 0; i--) s = s * a + c[i]; return s; };
// coefficient arrays are lowest order first

// lift: (CLa3 a^3 + CLa2 a^2 + CLa1 a + CLa0) cos(2 beta / 3) + (CLds3 a^3 + ... ) dstab
const CL_A = [-0.0204, 5.6770, -5.4246, 1.1645];
const CL_DS = [0.5725, 0.4055, -2.6975, 2.1852];
// drag: (CDa4 a^4 + ... + CDa0) cos(beta) + CD0 + (CDds3 a^3 + ...) dstab
const CD_A = [-1.4994, -0.1995, 6.3971, -5.7341, 1.4610];
const CD_0 = 1.5036;
const CD_DS = [0.0366, -0.2739, 4.2360, -3.8578];
// side force
const CY_B = [-0.7344, 0.2654, -0.1926];
const CY_DA = [-0.1656, -0.2403, 1.5317, -0.8500];
const CY_DR = [0.2054, 0.4082, -1.6921, 0.9351];
// pitching moment
const CM_A = [-0.0866, 0.5110, -1.2897];
const CM_DS = [-0.9051, -0.3245, 0.9338];
const CM_Q = [-4.1186, 10.9921, -68.5641, 64.7190];
// rolling moment
const CLL_B = [-0.0556, -0.4153, -0.3620, 2.3843, -1.6196];
const CLL_DA = [0.1424, -0.0516, -0.2646, 0.1989];
const CLL_DR = [0.0129, 0.0014, 0.0083, -0.0274];
const CLL_P = [-0.3540, 0.2377];
const CLL_R = [0.1983, 0.7804, -1.0871];
// yawing moment
const CN_B = [0.0885, 0.0329, -0.3816];
const CN_DA = [0.0104, 0.0584, -0.3413, 0.2694];
const CN_DR = [-0.0780, -0.0176, 0.5564, -0.8980, 0.3899];
const CN_P = [0.0792, -0.0881];
const CN_R = [-0.4326, -0.1307];

const A_MAX = 60 * D2R;
const clampA = (a: number) => Math.min(A_MAX, Math.max(0, a));
const lerpTab = (x: number, xs: number[], ys: number[]) => {
  if (x <= xs[0]) return ys[0];
  for (let i = 1; i < xs.length; i++) if (x < xs[i]) { const f = (x - xs[i - 1]) / (xs[i] - xs[i - 1]); return ys[i - 1] + (ys[i] - ys[i - 1]) * f; }
  return ys[ys.length - 1];
};

// EXT: compressibility. Lift-slope factor (Prandtl-Glauert below M 0.85, supersonic decline above), applied to
// the attached-flow part of the lift curve and faded out by 25 deg AoA.
const KL_M = [0, 0.4, 0.6, 0.8, 0.9, 0.95, 1.05, 1.2, 1.5, 2.0];
const KL_V = [1, 1.04, 1.10, 1.20, 1.26, 1.25, 1.12, 0.98, 0.80, 0.62];
// EXT: zero-lift drag. The HARV fit's alpha=0 value (0.0042) is a high-alpha fit artefact; the clean
// Hornet with tip missiles is near 0.021 subsonic, with the transonic rise to ~0.045.
const CD0_M = [0, 0.7, 0.85, 0.95, 1.05, 1.2, 1.5, 2.0];
const CD0_V = [0.0205, 0.0205, 0.0215, 0.033, 0.046, 0.047, 0.043, 0.038];
// EXT: induced-drag growth past M 0.9 (loss of leading-edge suction), and aft movement of the aerodynamic
// centre (dCm/dCL) plus stabilator effectiveness loss supersonic.
const KD_M = [0, 0.85, 1.0, 1.3, 2.0];
const KD_V = [1, 1, 1.25, 1.55, 1.8];
const AC_M = [0, 0.8, 0.95, 1.1, 1.4, 2.0];
const AC_V = [0, 0, -0.04, -0.12, -0.15, -0.16];
const KS_M = [0, 0.85, 1.0, 1.3, 2.0];
const KS_V = [1, 1, 0.85, 0.65, 0.5];

export interface AeroIn {
  alpha: number; beta: number; mach: number;
  p: number; q: number; r: number; V: number;
  stab: number; ail: number; rud: number;
  /** trailing-edge flap deflection, rad (0 up/auto, 30 deg half, 45 deg full) */
  tef: number;
  gear: number;        // 0 up .. 1 down
  speedbrake: number;  // 0 .. 1
  /** height of the wing above ground / span (ground effect); large when airborne */
  hOverB: number;
  stores: number;      // extra zero-lift drag of stores
}
export interface AeroOut { CL: number; CD: number; CY: number; Cl: number; Cm: number; Cn: number }

/** Lift coefficient of the basic airframe (no controls), with EXT extensions. Exported for the FCS model. */
export function clBasic(alpha: number, mach: number) {
  const kl = lerpTab(mach, KL_M, KL_V);
  let cl: number;
  if (alpha >= 0) cl = poly(clampA(alpha), CL_A);
  else {
    // EXT: negative alpha mirrors the lift slope at zero and stalls around -22 deg
    const a = Math.max(alpha, -0.6);
    cl = CL_A[0] + CL_A[1] * a * (1 - 0.5 * Math.max(0, (-a - 0.25) / 0.35));
  }
  const fade = Math.min(1, Math.max(0, (25 * D2R - Math.abs(alpha)) / (10 * D2R)));
  return (cl - CL_A[0]) * (1 + (kl - 1) * fade) + CL_A[0];
}

export function aero(i: AeroIn): AeroOut {
  const a = i.alpha, aa = clampA(Math.abs(a)), ac = clampA(a);
  const V = Math.max(i.V, 1);
  const cb = Math.cos(i.beta);
  const ks = lerpTab(i.mach, KS_M, KS_V);
  const stab = i.stab * ks;

  // ---- lift
  let CL = clBasic(a, i.mach) * Math.cos(2 * i.beta / 3) + poly(ac, CL_DS) * stab;
  // EXT: flaps (TEF + drooped ailerons) in PA; HARV data assume flaps on the UA schedule
  const flapF = i.tef / (45 * D2R);
  CL += 0.6 * flapF * Math.max(0, 1 - Math.max(0, a - 0.35) / 0.35);
  // EXT: ground effect (lift up, induced drag down) within one span of the ground
  const ge = Math.exp(-2.4 * Math.max(0, i.hOverB));
  CL *= 1 + 0.12 * ge;

  // ---- drag: HARV fit for the alpha-dependent part, our zero-lift floor (EXT) for M and configuration
  const cdFit = (poly(aa, CD_A) * cb + CD_0) - (CD_A[0] + CD_0);
  const kd = lerpTab(i.mach, KD_M, KD_V);
  let CD = lerpTab(i.mach, CD0_M, CD0_V) + cdFit * kd * (1 - 0.35 * ge) + poly(ac, CD_DS) * stab;
  CD += 0.07 * flapF + 0.022 * i.gear + 0.065 * i.speedbrake + i.stores;
  CD = Math.max(CD, 0.012);

  // ---- side force
  const CY = poly(ac, CY_B) * i.beta + poly(ac, CY_DA) * i.ail + poly(ac, CY_DR) * i.rud;

  // ---- pitch
  let cmA: number;
  if (a >= 0) cmA = poly(ac, CM_A);
  else cmA = CM_A[0] + CM_A[1] * a;   // EXT: linear below zero
  const cmQ = poly(ac, CM_Q) * (GEOM.c / (2 * V)) * i.q;
  let Cm = cmA + poly(ac, CM_DS) * stab + cmQ;
  Cm += lerpTab(i.mach, AC_M, AC_V) * (CL - CL_A[0]);
  Cm += -0.06 * flapF + 0.02 * i.speedbrake;   // EXT: flap / speedbrake trim changes

  // ---- roll and yaw
  const b2V = GEOM.b / (2 * V);
  const Cl = poly(ac, CLL_B) * i.beta + poly(ac, CLL_DA) * i.ail + poly(ac, CLL_DR) * i.rud
    + b2V * (poly(ac, CLL_P) * i.p + poly(ac, CLL_R) * i.r);
  const Cn = poly(ac, CN_B) * i.beta + poly(ac, CN_DA) * i.ail + poly(ac, CN_DR) * i.rud
    + b2V * (poly(ac, CN_P) * i.p + poly(ac, CN_R) * i.r);
  return { CL, CD, CY, Cl, Cm, Cn };
}

/** Control effectiveness for the FCS (dynamic inversion uses the same published derivatives). */
export const EFF = {
  cmBasic: (a: number) => (a >= 0 ? poly(clampA(a), CM_A) : CM_A[0] + CM_A[1] * a),
  cmStab: (a: number) => poly(clampA(a), CM_DS),
  cmQ: (a: number) => poly(clampA(a), CM_Q),
  clAil: (a: number) => poly(clampA(a), CLL_DA),
  clBeta: (a: number) => poly(clampA(a), CLL_B),
  clP: (a: number) => poly(clampA(a), CLL_P),
  clR: (a: number) => poly(clampA(a), CLL_R),
  clRud: (a: number) => poly(clampA(a), CLL_DR),
  cnRud: (a: number) => poly(clampA(a), CN_DR),
  cnAil: (a: number) => poly(clampA(a), CN_DA),
  cnBeta: (a: number) => poly(clampA(a), CN_B),
  cnP: (a: number) => poly(clampA(a), CN_P),
  cnR: (a: number) => poly(clampA(a), CN_R),
  ks: (m: number) => lerpTab(m, KS_M, KS_V),
  ac: (m: number) => lerpTab(m, AC_M, AC_V),
};

// ---------------------------------------------------------------- ISA atmosphere
export function isa(h: number) {
  const g0 = 9.80665, R = 287.053;
  let T: number, p: number;
  if (h < 11000) { T = 288.15 - 0.0065 * h; p = 101325 * Math.pow(T / 288.15, 5.25588); }
  else { T = 216.65; p = 22632.1 * Math.exp(-g0 * (h - 11000) / (R * T)); }
  const rho = p / (R * T);
  return { T, p, rho, a: Math.sqrt(1.4 * R * T), sigma: rho / 1.225 };
}

// ---------------------------------------------------------------- engine (one F404)
/** Installed thrust per engine at power lever `pla` (0 idle .. 1 mil .. 2 max AB), EXT lapse model fitted to
 *  public F404 figures: thrust falls with density^0.7 and rises with ram (stronger in afterburner). */
export function engineThrust(n: number, ab: number, mach: number, h: number) {
  const { sigma } = isa(h);
  const dens = h < 11000 ? Math.pow(sigma, 0.72) : Math.pow(isa(11000).sigma, 0.72) * (sigma / isa(11000).sigma);
  const ramMil = 1 - 0.18 * mach + 0.42 * mach * mach - 0.17 * mach * mach * mach;   // peaks ~M1.2, falls off above
  const ramAB = 1 + 0.12 * mach + 0.36 * mach * mach - 0.1 * mach * mach * mach;
  // EXT: installation losses grow with dynamic pressure (inlet recovery, nozzle/boattail), which is what holds
  // the clean jet to ~M1.05 at sea level while it still reaches ~M1.7+ at 36,000 ft
  const st = isa(h);
  const qbar = 0.7 * st.p * mach * mach;
  const sup = Math.min(1, Math.max(0, (mach - 0.85) / 0.3));
  const inst = 1 - 0.27 * Math.min(1.2, qbar / 80000) * sup * sup * (3 - 2 * sup);
  const core = ENGINE.idle + (ENGINE.mil - ENGINE.idle) * Math.pow(n, 1.6);   // n: 0 idle .. 1 mil spool
  const tMil = core * Math.max(0.2, ramMil) * dens * inst;
  const tAB = (ENGINE.max - ENGINE.mil) * ab * Math.max(0.3, ramAB) * dens * inst;
  return { thrust: tMil + tAB, mil: tMil, abPart: tAB };
}
