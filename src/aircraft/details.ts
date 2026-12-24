// Fine detail for the F/A-18C exterior (2026-12-09): the small things that stand off the airframe in the
// reference photos (blender/refs/photos: antennas, probes, vents, scoops, drain masts, formation lights,
// actuator fairings, static dischargers), the segmented F404 nozzles with real wall thickness, and the
// landing-gear hardware (wheels with rims and brakes, torque links, collars, hydraulic lines).
//
// Positions are model frame (s aft of the nose tip, y right, z up). Skin-mounted parts are placed on the
// procedural loft/nacelle sections here; the Blender master re-seats every small airframe component onto the
// rebuilt skin (tools/blender/skin/master.py, "details"), so they sit on the skin the sim actually draws.
import { Builder, revolve, surfacePatch, naca, spline2, secPoints, MAT, UVK, type V3, type V2, type Planform } from "./geometry.ts";

const lerp = (a: number, b: number, t: number) => a + (b - a) * t;
const clamp = (x: number, a: number, b: number) => Math.min(b, Math.max(a, x));
const sub = (a: V3, b: V3): V3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const add = (a: V3, b: V3): V3 => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
const mul = (a: V3, k: number): V3 => [a[0] * k, a[1] * k, a[2] * k];
const cross = (a: V3, b: V3): V3 => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const dot = (a: V3, b: V3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const norm = (a: V3): V3 => { const l = Math.hypot(a[0], a[1], a[2]) || 1; return [a[0] / l, a[1] / l, a[2] / l]; };
const D = Math.PI / 180;

type O = { part: number; mat: number; uvk?: number };

// ---------------------------------------------------------------- local frames
/** t along the flow, b across, n out of the surface */
export interface Frame { p: V3; t: V3; b: V3; n: V3 }
export const at = (F: Frame, a: number, b: number, c: number): V3 => add(F.p, add(mul(F.t, a), add(mul(F.b, b), mul(F.n, c))));
export function frame(p: V3, n: V3, along: V3 = [1, 0, 0]): Frame {
  const nn = norm(n);
  let t = sub(along, mul(nn, dot(along, nn)));
  if (Math.hypot(...t) < 1e-6) t = Math.abs(nn[2]) < 0.9 ? [0, 0, 1] : [0, 1, 0];
  t = norm(t);
  return { p, t, b: cross(nn, t), n: nn };
}
/** frame with an explicit along-axis (the strut, a rod): n is made perpendicular to it */
export function frameAlong(p: V3, along: V3, nHint: V3): Frame {
  const t = norm(along);
  let n = sub(nHint, mul(t, dot(nHint, t)));
  if (Math.hypot(...n) < 1e-6) n = Math.abs(t[2]) < 0.9 ? [0, 0, 1] : [1, 0, 0];
  n = norm(n);
  return { p, t, b: cross(n, t), n };
}

// ---------------------------------------------------------------- skin lookup (procedural sections)
let nacSectFn: (s: number) => V3[] = () => [];
export function setNacelle(f: (s: number) => V3[]) { nacSectFn = f; }
const secCache = new Map<number, V2[]>();
function loftPoly(s: number): V2[] {
  const k = Math.round(s * 1000);
  let p = secCache.get(k);
  if (!p) {
    const half = spline2(secPoints(s), 260);
    p = [...half, ...half.slice().reverse().map(([y, z]) => [-y, z] as V2)];
    secCache.set(k, p);
  }
  return p;
}
/** outermost crossing of the ray o + t d (t > 0) with the skin section at s: point and outward normal */
export function skinHit(s: number, o: V2, d: V2): { p: V3; n: V3 } {
  const dl = Math.hypot(d[0], d[1]); const u: V2 = [d[0] / dl, d[1] / dl];
  const polys: V2[][] = [loftPoly(s)];
  if (s > 8.9 && s < 15.7) {
    const q = nacSectFn(s).map((p) => [p[1], p[2]] as V2); q.push(q[0]);
    polys.push(q, q.map(([y, z]) => [-y, z] as V2));
  }
  let best = -1, bn: V2 = [u[0], u[1]];
  for (const P of polys) for (let k = 0; k + 1 < P.length; k++) {
    const ex = P[k + 1][0] - P[k][0], ez = P[k + 1][1] - P[k][1];
    const den = u[0] * ez - u[1] * ex;
    if (Math.abs(den) < 1e-12) continue;
    const wx = P[k][0] - o[0], wz = P[k][1] - o[1];
    const tt = (wx * ez - wz * ex) / den, v = (wx * u[1] - wz * u[0]) / den;
    if (tt > 0 && v >= 0 && v <= 1 && tt > best) {
      best = tt;
      let n: V2 = [ez, -ex]; const l = Math.hypot(n[0], n[1]) || 1; n = [n[0] / l, n[1] / l];
      if (n[0] * u[0] + n[1] * u[1] < 0) n = [-n[0], -n[1]];
      bn = n;
    }
  }
  if (best < 0) throw new Error(`skinHit: no skin at s ${s} from ${o} along ${d}`);
  return { p: [s, o[0] + u[0] * best, o[1] + u[1] * best], n: [0, bn[0], bn[1]] };
}
/** frame on the skin at s, reached from (y0, z0) along direction (dy, dz) in the section plane */
export function onSkin(s: number, o: V2, d: V2): Frame { const h = skinHit(s, o, d); return frame(h.p, h.n); }
/** frame on the skin at the given s, from the section centre-ish toward angle `deg` (0 = up, 90 = right side) */
export function onSkinAngle(s: number, deg: number, centre: V2 = [0, 0.2]): Frame {
  return onSkin(s, centre, [Math.sin(deg * D), Math.cos(deg * D)]);
}

// ---------------------------------------------------------------- shapes
/** grid whose facing is chosen from one sample quad (j, i) and the outward direction there */
function gridOut(B: Builder, rows: V3[][], o: O & { closeI?: boolean; uv?: (j: number, i: number, p: V3) => V2; flex?: (j: number, i: number) => number }, j: number, i: number, out: V3) {
  const ni = rows[0].length;
  const i1 = o.closeI ? (i + 1) % ni : Math.min(i + 1, ni - 1);
  const a = rows[j][i], b = rows[j][i1], d = rows[j + 1][i1];
  const n = cross(sub(d, a), sub(b, a));
  B.grid(rows, { part: o.part, mat: o.mat, uvk: o.uvk ?? 0, closeI: o.closeI, uv: o.uv, flex: o.flex, flip: dot(n, out) < 0 });
}

/** flat quad with a given normal */
function quad(B: Builder, p00: V3, p01: V3, p10: V3, p11: V3, n: V3, o: O, uv?: (j: number, i: number, p: V3) => V2) {
  const tn = cross(sub(p11, p00), sub(p01, p00));
  B.grid([[p00, p01], [p10, p11]], { part: o.part, mat: o.mat, uvk: o.uvk ?? 0, normal: () => n, flip: dot(tn, n) < 0, uv });
}

/** box in a local frame: a along t, b along b, c along n */
export function obox(B: Builder, F: Frame, a0: number, a1: number, b0: number, b1: number, c0: number, c1: number, o: O) {
  const P = (a: number, b: number, c: number) => at(F, a, b, c);
  const uv = (_j: number, _i: number, p: V3): V2 => [p[0], p[1]];
  quad(B, P(a0, b0, c1), P(a0, b1, c1), P(a1, b0, c1), P(a1, b1, c1), F.n, o, uv);
  quad(B, P(a0, b0, c0), P(a0, b1, c0), P(a1, b0, c0), P(a1, b1, c0), mul(F.n, -1), o, uv);
  quad(B, P(a0, b0, c0), P(a0, b1, c0), P(a0, b0, c1), P(a0, b1, c1), mul(F.t, -1), o, uv);
  quad(B, P(a1, b0, c0), P(a1, b1, c0), P(a1, b0, c1), P(a1, b1, c1), F.t, o, uv);
  quad(B, P(a0, b0, c0), P(a1, b0, c0), P(a0, b0, c1), P(a1, b0, c1), mul(F.b, -1), o, uv);
  quad(B, P(a0, b1, c0), P(a1, b1, c0), P(a0, b1, c1), P(a1, b1, c1), F.b, o, uv);
}

/** round rod from a to b (closed ends); r1 = radius at b (tapers) */
export function rod(B: Builder, a: V3, b: V3, r: number, o: O, seg = 8, r1 = r) {
  const L = Math.hypot(...sub(b, a));
  revolve(B, a, sub(b, a), [[0, 0], [0, r], [L, r1], [L, 0]], { part: o.part, mat: o.mat, seg });
}

/** ring / collar around an axis: from d0 to d1 along it, radius r (rounded edges) */
export function collar(B: Builder, c: V3, ax: V3, d0: number, d1: number, r0: number, r: number, o: O, seg = 14) {
  const e = Math.min(0.006, (d1 - d0) / 4);
  revolve(B, c, ax, [[d0, r0], [d0, r - e], [d0 + e, r], [d1 - e, r], [d1, r - e], [d1, r0]], { part: o.part, mat: o.mat, seg });
}

/** streamlined pod / fairing / bump sitting on a surface: length len along t, width w, height h; nose = position
 *  of the widest section as a fraction of the length. Its base is sunk `sink` into the surface. */
export function pod(B: Builder, F: Frame, len: number, w: number, h: number, o: O & { nose?: number; sink?: number; nj?: number; ni?: number; blunt?: number; flat?: number }) {
  const NJ = o.nj ?? 10, NI = o.ni ?? 12, fr = o.nose ?? 0.35, sink = o.sink ?? 0.012, fl = o.flat ?? 0;
  const rows: V3[][] = [];
  for (let j = 0; j <= NJ; j++) {
    const u = j / NJ;
    const e0 = u < fr ? (fr - u) / fr : (u - fr) / (1 - fr);
    const e = Math.max(0, (e0 - fl) / (1 - fl));   // flat: full-width middle (capsule)
    let f = Math.sqrt(Math.max(0, 1 - e * e));
    if (o.blunt && u > fr) f = Math.max(f, o.blunt * (1 - 0.0 * e));
    if (j === 0 || (j === NJ && !o.blunt)) f = 0;
    const a = -len / 2 + u * len;
    const row: V3[] = [];
    for (let i = 0; i < NI; i++) {
      const th = i / NI * Math.PI * 2, s = Math.sin(th);
      const c = s >= 0 ? -sink + (h * f + sink) * Math.pow(s, 0.8) : -sink * (1 - 0.3 * s);
      row.push(at(F, a, (w / 2) * f * Math.cos(th), c));
    }
    rows.push(row);
  }
  gridOut(B, rows, { ...o, closeI: true }, Math.floor(NJ * fr), Math.floor(NI / 4), F.n);
}

/** thin blade (antenna, mast, fence) standing on a surface along t; sweep = how far aft the tip LE sits */
export function blade(B: Builder, F: Frame, h: number, cr: number, ct: number, sweep: number, th: number, o: O, lean: V3 = [0, 0, 0]) {
  const pf: Planform = {
    le: (u) => add(at(F, -cr / 2 + u * sweep, 0, -0.012 + u * (h + 0.012)), mul(lean, u * h)),
    chord: (u) => lerp(cr, ct, u), cdir: F.t, tdir: F.b, t: (u) => Math.min(0.3, th / lerp(cr, ct, u)),
  };
  surfacePatch(B, pf, 0, 1, 0, 1, { part: o.part, mat: o.mat, uvk: UVK.none, nu: 2, nx: 6 });
}

/** louvred vent: dark recess with slats across it */
export function vent(B: Builder, F: Frame, len: number, wid: number, nslat: number, o: { part: number }, slatMat: number = MAT.paint) {
  obox(B, F, -len / 2, len / 2, -wid / 2, wid / 2, -0.012, -0.004, { part: o.part, mat: MAT.dark });   // recessed: the photos show grey slats with thin dark gaps, not a black patch
  // frame lip
  const lip = 0.008;
  obox(B, F, -len / 2 - lip, -len / 2, -wid / 2 - lip, wid / 2 + lip, -0.01, 0.003, { part: o.part, mat: MAT.paint });
  obox(B, F, len / 2, len / 2 + lip, -wid / 2 - lip, wid / 2 + lip, -0.01, 0.003, { part: o.part, mat: MAT.paint });
  obox(B, F, -len / 2, len / 2, -wid / 2 - lip, -wid / 2, -0.01, 0.003, { part: o.part, mat: MAT.paint });
  obox(B, F, -len / 2, len / 2, wid / 2, wid / 2 + lip, -0.01, 0.003, { part: o.part, mat: MAT.paint });
  for (let k = 0; k < nslat; k++) {
    const a = -len / 2 + (k + 0.5) * len / nslat;
    const hw = 0.34 * len / nslat;
    obox(B, F, a - hw, a + hw, -wid / 2, wid / 2, -0.008, 0.0025, { part: o.part, mat: slatMat });
  }
}

/** grille (heat-exchanger exhaust): a dark box set in a raised frame, split into cells */
export function grille(B: Builder, F: Frame, len: number, wid: number, nx: number, ny: number, o: { part: number }) {
  obox(B, F, -len / 2, len / 2, -wid / 2, wid / 2, -0.015, 0.002, { part: o.part, mat: MAT.dark });
  const t = 0.008, hgt = 0.006;
  for (let k = 0; k <= nx; k++) { const a = -len / 2 + k * len / nx; obox(B, F, a - t / 2, a + t / 2, -wid / 2 - t / 2, wid / 2 + t / 2, -0.012, hgt, { part: o.part, mat: MAT.paint }); }
  for (let k = 0; k <= ny; k++) { const b = -wid / 2 + k * wid / ny; obox(B, F, -len / 2, len / 2, b - t / 2, b + t / 2, -0.012, hgt, { part: o.part, mat: MAT.paint }); }
}

/** flush NACA-type scoop seen from outside: a low ramp with a dark mouth at its aft end */
export function scoop(B: Builder, F: Frame, len: number, wid: number, h: number, o: { part: number }) {
  pod(B, F, len, wid, h, { part: o.part, mat: MAT.paint, nose: 0.92, blunt: 0.0 });
  obox(B, { ...F, p: at(F, len * 0.42, 0, 0) }, -0.004, 0.002, -wid * 0.32, wid * 0.32, 0.0, h * 0.8, { part: o.part, mat: MAT.dark });
}

/** formation (strip) light: a thin flat panel proud of the skin */
export function stripLight(B: Builder, F0: Frame | ((d: number) => Frame), len: number, wid: number, o: { part: number }) {
  // 2026-12-12 night: was a bare tile. Real strips: a flat electroluminescent panel with rounded ends, set in a thin
  // dark bezel flush with the skin. Bezel 6 mm all round, panel 1.5 mm proud of it.
  // 2026-12-23: square ends and three segments with dark joints (fin_tops_side, side_ground); the pods it was made of
  // came to a point once the strips got their real length.
  const bz = 0.006, gap = 0.004, L = (len - 2 * gap) / 3;
  // F0 as a function (metres along the strip -> frame on the skin): each segment sits on the skin at its own place
  for (let k = 0; k < 3; k++) {
    const d = (k - 1) * (L + gap), F = typeof F0 === "function" ? F0(d) : { ...F0, p: at(F0, d, 0, 0) };
    obox(B, F, -L / 2 - bz, L / 2 + bz, -wid / 2 - bz, wid / 2 + bz, -0.008, 0.0022, { part: o.part, mat: MAT.frame });
    obox(B, F, -L / 2, L / 2, -wid / 2, wid / 2, -0.004, 0.0038, { part: o.part, mat: MAT.formation });
  }
}

/** position / anti-collision light: a clear coloured dome lens (teardrop in plan) on a thin metal bezel. Colour is
 *  chosen in the shader (aircraft.wgsl, material 9) from the position: red left, green right, white tail, red strobe. */
export function lens(B: Builder, F: Frame, len: number, wid: number, h: number, o: { part: number }) {
  pod(B, F, len + 0.012, wid + 0.012, 0.004, { part: o.part, mat: MAT.metal, nose: 0.45, sink: 0.006, nj: 16, ni: 16 });
  pod(B, { ...F, p: at(F, 0.002, 0, 0.002) }, len, wid, h, { part: o.part, mat: MAT.light, nose: 0.45, sink: 0.004, nj: 16, ni: 16 });
}

/** antenna fairing straddling a thin lifting surface at span station u: one closed body along the chord, its
 *  elliptical sections centred on the mid-plane, across-axis = local half-thickness + h * profile, vertical axis =
 *  wid/2 * profile. Profile: rises from 0 at the forward end, widest at 80 % of the length, round aft end. */
export function finFairing(B: Builder, pf: Planform, u: number, len: number, wid: number, h: number, over: number, o: { part: number }) {
  const NJ = 36, NI = 20, pk = 0.8;
  const c = pf.chord(u), x1 = 1 + over / c, x0 = x1 - len / c;
  const ax = norm(pf.cdir), e1 = norm(pf.tdir);
  const e2 = norm(cross(e1, ax));
  const rows: V3[][] = [];
  for (let j = 0; j <= NJ; j++) {
    const p = j / NJ, x = lerp(x0, x1, p);
    let f: number;
    if (p < pk) { const q = p / pk; f = Math.sin(q * Math.PI / 2) ** 0.9; }
    else { const q = (p - pk) / (1 - pk); f = Math.sqrt(Math.max(0, 1 - q * q)); }
    const th = x <= 1 ? Math.max(naca(clamp(x, 0, 1), pf.t(u)) * c, 0.0015) : 0.0015;
    const ctr = x <= 1 ? pfPt(pf, u, x, 0) : add(pfPt(pf, u, 1, 0), mul(ax, (x - 1) * c));
    const A = (j === NJ ? 0 : th + h * f), Bv = (j === 0 || j === NJ) ? 0 : (wid / 2) * f;
    const row: V3[] = [];
    for (let i = 0; i < NI; i++) {
      const a = i / NI * Math.PI * 2;
      row.push(add(ctr, add(mul(e1, Math.cos(a) * A), mul(e2, Math.sin(a) * Bv))));
    }
    rows.push(row);
  }
  B.grid(rows, { part: o.part, mat: MAT.paint, uvk: UVK.none, closeI: true, uv: (jj, ii) => [jj / NJ, ii / NI] });
}

/** static discharger: a thin rod trailing aft of a trailing edge or tip */
export function discharger(B: Builder, root: V3, dir: V3, o: { part: number }, len = 0.12) {
  const d = norm(dir);
  rod(B, sub(root, mul(d, 0.03)), add(root, mul(d, len)), 0.0035, { part: o.part, mat: MAT.dark }, 5, 0.0025);
}

/** point on a lifting surface (planform), chord fraction x, side +1 upper / -1 lower */
export function pfPt(pf: Planform, u: number, x: number, side: number): V3 {
  const le = pf.le(u), c = pf.chord(u);
  const th = Math.max(naca(clamp(x, 0, 1), pf.t(u)) * c, 0.0015);
  return add(add(le, mul(pf.cdir, x * c)), mul(pf.tdir, side * th));
}

// ---------------------------------------------------------------- nozzles
/** F404 nozzle: 12 outer flaps over 12 seals (flat plates with real thickness, sawtooth trailing edge), the
 *  divergent liner and lip, the tailpipe, a flameholder ring with spray bars and the tail cone, deep inside.
 *  c = nozzle connect station on the nozzle axis; prof = outer flap profile [(d aft of c, r)]. */
export function nozzle(B: Builder, c: V3, part: number, prof: V2[], hinge: number, exit: number, K: number) {
  const flex = (d: number) => clamp((d - hinge) / (exit - hinge), 0, 1);
  const rAt = (d: number) => {
    if (d <= prof[0][0]) return prof[0][1];
    for (let k = 1; k < prof.length; k++) if (d <= prof[k][0]) return lerp(prof[k - 1][1], prof[k][1], (d - prof[k - 1][0]) / (prof[k][0] - prof[k - 1][0]));
    const n = prof.length, sl = (prof[n - 1][1] - prof[n - 2][1]) / (prof[n - 1][0] - prof[n - 2][0]);
    return prof[n - 1][1] + sl * (d - prof[n - 1][0]);
  };
  const e = (a: number): V3 => [0, Math.cos(a), Math.sin(a)];
  const ep = (a: number): V3 => [0, -Math.sin(a), Math.cos(a)];
  const N = 12, NQ = 5;
  const ds = prof.map((p) => p[0]);
  // plates: flaps (outer, wide, longer) and seals (between them, slightly lower and shorter)
  for (const seal of [false, true]) for (let k = 0; k < N; k++) {
    const a0 = (k + (seal ? 0.5 : 0)) * 2 * Math.PI / N + Math.PI / 2;
    const W = (seal ? 8.5 : 11.5) * D;
    const oOut = seal ? -0.003 : 0.0035, oIn = seal ? -0.011 : -0.0085;
    const dEnd = (q: number) => seal ? exit - 0.028 : exit + 0.024 * (1 - Math.abs(q)) - 0.004;
    const rows: V3[][] = [], uvs: V2[][] = [], fl: number[][] = [];
    const dsx = [...ds.slice(0, -1), NaN];
    for (let j = 0; j < dsx.length; j++) {
      const row: V3[] = [], uv: V2[] = [], f: number[] = [];
      const pts = (q: number, off: number) => {
        const d = Number.isNaN(dsx[j]) ? dEnd(q) : Math.min(dsx[j], dEnd(q) - 0.01);
        const r = rAt(d) + off, a = q * W;
        return { p: add(add(c, [d, 0, 0]), add(mul(e(a0), r), mul(ep(a0), Math.tan(a) * r))), d };
      };
      for (let i = 0; i < NQ; i++) { const q = -1 + 2 * i / (NQ - 1); const { p, d } = pts(q, oOut); row.push(p); uv.push([d, (q + 1) / 2 + (seal ? 2 : 0)]); f.push(flex(d)); }
      for (let i = NQ - 1; i >= 0; i--) { const q = -1 + 2 * i / (NQ - 1); const { p, d } = pts(q, oIn); row.push(p); uv.push([d, (q + 1) / 2 + (seal ? 2 : 0)]); f.push(flex(d)); }
      rows.push(row); uvs.push(uv); fl.push(f);
    }
    gridOut(B, rows, { part, mat: MAT.nozzle, closeI: true, uv: (j, i) => uvs[j][i], flex: (j, i) => fl[j][i] }, 2, Math.floor(NQ / 2), e(a0));
    // trailing-edge face: the lip you see from astern
    const L = rows.length - 1, te = rows[L];
    const outer = te.slice(0, NQ), inner = te.slice(NQ).reverse();
    gridOut(B, [outer, inner], { part, mat: MAT.nozzle, uv: (jj, i) => [exit + 0.01, (i / (NQ - 1)) + (seal ? 2 : 0)], flex: () => 1 }, 0, 1, [1, 0, 0]);
  }
  // divergent liner (segmented in the shader), from just inside the lip to the throat, then the convergent
  // section and tailpipe (dark: glows in reheat), then a back wall far inside
  const re = rAt(exit);
  // inner flaps open more than a straight radial scale from the outer-flap hinge would give: the shader scales by
  // 1 + flex (S - 1) with S 1.40 at the exit (TP-1638: exit d 0.512 -> 0.715), and the throat goes 0.453 -> 0.573
  // (x1.265, flex 0.66). Convergent flaps hinge at d 0.06 and run to the throat (d 0.24), divergent ones throat -> exit.
  const flexIn = (d: number) => d <= 0.06 ? 0 : d <= 0.24 ? 0.66 * (d - 0.06) / 0.18 : 0.66 + 0.34 * clamp((d - 0.24) / (exit - 0.24), 0, 1);
  const div: V2[] = [[exit - 0.004, re - 0.007], [exit - 0.012, re - 0.016], [0.321, 0.2265], [0.24, 0.245]];
  revolve(B, c, [1, 0, 0], div, { part, mat: MAT.nozzleIn, seg: 48, flex: (k) => flexIn(div[k][0]), uv: (j, i) => [div[j][0], i / 48] });
  const conv: V2[] = [[0.24, 0.245], [0.06, 0.315 * K], [-0.4, 0.32 * K], [-1.1, 0.33 * K]];
  revolve(B, c, [1, 0, 0], conv, { part, mat: MAT.dark, seg: 36, flex: (k) => flexIn(conv[k][0]) });
  // flameholder: V-gutter ring and spray bars, tail cone behind them, back wall
  revolve(B, add(c, [-0.55, 0, 0]), [1, 0, 0], [[0.0, 0.17], [0.04, 0.155], [0.0, 0.14], [-0.02, 0.155], [0.0, 0.17]], { part: 0, mat: MAT.metal, seg: 28 });
  for (let k = 0; k < 10; k++) {
    const a = k / 10 * Math.PI * 2;
    rod(B, add(c, add([-0.58, 0, 0], mul(e(a), 0.05))), add(c, add([-0.58, 0, 0], mul(e(a), 0.336 * K))), 0.009, { part: 0, mat: MAT.metal }, 5);
  }
  revolve(B, add(c, [-1.11, 0, 0]), [1, 0, 0], [[0, 0.20], [0.26, 0.15], [0.48, 0.06], [0.53, 0.0]], { part: 0, mat: MAT.dark, seg: 24 });
  revolve(B, add(c, [-1.1, 0, 0]), [1, 0, 0], [[0, 0.34 * K], [0.001, 0.0]], { part: 0, mat: MAT.dark, seg: 24 });
}

// ---------------------------------------------------------------- wheels
/** tyre (grooved tread, bulged sidewalls), rim faces with a raised flange and dished centre, hub cap and
 *  bolt circle; brake side (main gear) gets a brake housing on `brakePart` (non-rotating).
 *  c = axle centre, axis along y; out = +1/-1 which y side faces outboard. */
export function wheel(B: Builder, c: V3, r: number, w: number, rimR: number, part: number, o: { out: number; grooves: number[]; brakePart?: number }) {
  const hw = w / 2, S = r - rimR;
  // tyre section from the inner bead (-y) round the tread to the outer bead (+y)
  const side: V2[] = [[-0.80, 0.0], [-0.93, 0.12], [-1.0, 0.36], [-0.985, 0.58], [-0.93, 0.76], [-0.84, 0.89], [-0.72, 0.965], [-0.6, 0.995]];
  const prof: V2[] = side.map(([a, h]) => [a * hw, rimR + h * S]);
  const tread: V2[] = [];
  const gs = [...o.grooves.map((g) => -g), ...o.grooves].sort((a, b) => a - b);
  for (const g of gs) {
    tread.push([(g - 0.06) * hw, r], [(g - 0.035) * hw, r - 0.008], [(g + 0.035) * hw, r - 0.008], [(g + 0.06) * hw, r]);
  }
  prof.push(...tread.filter(([a]) => a > -0.6 * hw && a < 0.6 * hw));
  for (let k = side.length - 1; k >= 0; k--) prof.push([-side[k][0] * hw, rimR + side[k][1] * S]);
  const SEG = 40;
  revolve(B, c, [0, 1, 0], prof, { part, mat: MAT.tyre, seg: SEG, uv: (j, i) => [j / (prof.length - 1), i / SEG] });
  // rim faces (both sides): bead seat, flange, dished face, hub boss, cap. uv = (radius / rimR, angle)
  const face: V2[] = [[0.80, 1.0], [0.86, 1.06], [0.92, 1.05], [0.93, 0.98], [0.78, 0.93], [0.62, 0.86], [0.55, 0.62], [0.52, 0.42], [0.62, 0.38], [0.74, 0.33], [0.78, 0.24], [0.86, 0.2], [0.88, 0.08], [0.88, 0.0]];
  for (const sg of [1, -1]) {
    const isOut = sg === o.out;
    const pr: V2[] = face.map(([a, rr]) => [a * hw, rr * rimR]);
    if (!isOut && o.brakePart != null) { pr.length = 8; pr.push([0.52 * hw, 0.0]); }   // inboard: brake fills the centre
    revolve(B, c, [0, sg, 0], pr, { part, mat: MAT.rim, seg: SEG, uv: (j, i) => [pr[j][1] / rimR + (isOut ? 0 : 4), i / SEG] });
  }
  // wheel bolts on the outer face, between the boss and the dish
  const nb = rimR > 0.16 ? 12 : 8;
  for (let k = 0; k < nb; k++) {
    const a = (k + 0.5) / nb * Math.PI * 2;
    const p: V3 = add(c, [Math.cos(a) * rimR * 0.43, o.out * 0.6 * hw, Math.sin(a) * rimR * 0.43]);
    revolve(B, p, [0, o.out, 0], [[0, 0], [0, 0.0085], [0.02, 0.0085], [0.022, 0.006], [0.022, 0]], { part, mat: MAT.metal, seg: 6 });
  }
  // brake: carbon heat-stack housing on the inboard side with piston caps and the torque tube
  if (o.brakePart != null) {
    const bi = -o.out;
    const bc: V3 = add(c, [0, bi * 0.5 * hw, 0]);
    revolve(B, bc, [0, bi, 0], [[0, 0], [0, rimR * 0.92], [0.04, rimR * 0.92], [0.06, rimR * 0.82], [0.075, rimR * 0.5], [0.075, 0]], { part: o.brakePart, mat: MAT.metal, seg: 24 });
    for (let k = 0; k < 7; k++) {
      const a = k / 7 * Math.PI * 2 + 0.3;
      const p: V3 = add(bc, [Math.cos(a) * rimR * 0.68, bi * 0.05, Math.sin(a) * rimR * 0.68]);
      revolve(B, p, [0, bi, 0], [[0, 0], [0, 0.024], [0.045, 0.024], [0.05, 0.018], [0.05, 0]], { part: o.brakePart, mat: MAT.metal, seg: 8 });
    }
  }
}

// ---------------------------------------------------------------- gear hardware
/** hydraulic line along a polyline of points (thin black-ish tube) */
export function line(B: Builder, pts: V3[], r: number, part: number, mat: number = MAT.dark) {
  for (let k = 0; k + 1 < pts.length; k++) rod(B, pts[k], pts[k + 1], r, { part, mat }, 5);
  for (let k = 1; k + 1 < pts.length; k++) revolve(B, pts[k], [0, 0, 1], [[-r, 0], [-r * 0.7, r * 0.7], [0, r], [r * 0.7, r * 0.7], [r, 0]], { part, mat, seg: 6 });
}

/** a flat link plate (torque link, brace arm) from a to b, width w, thickness t, normal roughly nHint; with
 *  round bosses at the ends */
export function linkPlate(B: Builder, a: V3, b: V3, w: number, t: number, nHint: V3, o: O) {
  const F = frameAlong(a, sub(b, a), nHint), L = Math.hypot(...sub(b, a));
  obox(B, F, 0, L, -t / 2, t / 2, -w / 2, w / 2, o);
  for (const p of [a, b]) revolve(B, add(p, mul(F.b, -t / 2 - 0.004)), F.b, [[0, 0], [0, w * 0.62], [t + 0.008, w * 0.62], [t + 0.008, 0]], { part: o.part, mat: o.mat, seg: 10 });
}

/** I-section brace arm between a and b (two flanges and a web), ends with lugs */
export function ibeam(B: Builder, a: V3, b: V3, h: number, wd: number, nHint: V3, o: O) {
  const F = frameAlong(a, sub(b, a), nHint), L = Math.hypot(...sub(b, a));
  const tf = 0.012, tw = 0.01;
  obox(B, F, 0.03, L - 0.03, -wd / 2, wd / 2, h / 2 - tf, h / 2, o);
  obox(B, F, 0.03, L - 0.03, -wd / 2, wd / 2, -h / 2, -h / 2 + tf, o);
  obox(B, F, 0.0, L, -tw / 2, tw / 2, -h / 2, h / 2, o);
  for (const p of [a, b]) revolve(B, add(p, mul(F.b, -wd / 2 - 0.006)), F.b, [[0, 0], [0, h * 0.55], [wd + 0.012, h * 0.55], [wd + 0.012, 0]], { part: o.part, mat: o.mat, seg: 10 });
}

// ---------------------------------------------------------------- airframe details
export interface DetailCtx {
  id: Record<string, number>;
  wing: Planform; wingU: (y: number) => number; fold: number;
  fin: Planform; rud: { u0: number; u1: number; x: number };
  stab: Planform;
}

/** everything small that stands off the skin, from the reference photos (right side mirrored, then centreline) */
export function airframeDetails(B: Builder, c: DetailCtx) {
  const P0 = { part: 0 };
  const paint = { part: 0, mat: MAT.paint };
  const [v0, i0] = B.mark();
  // ---- forebody
  // ALR-67 forward RWR fairings low on the nose sides (under_clean, under_34 photos: the small cheek bumps)
  pod(B, onSkinAngle(1.95, 122, [0, 0.15]), 0.22, 0.075, 0.032, paint);
  // total-temperature probe under the forward fuselage
  {
    const F = onSkinAngle(2.45, 150, [0, 0.15]);
    rod(B, at(F, 0, 0, -0.01), at(F, 0, 0, 0.05), 0.008, { part: 0, mat: MAT.strut }, 6);
    rod(B, at(F, 0.01, 0, 0.05), at(F, -0.05, 0, 0.05), 0.006, { part: 0, mat: MAT.strut }, 6, 0.004);
  }
  // formation (strip) light on the nose side below the windscreen
  stripLight(B, (d) => onSkinAngle(3.55 + d, 72, [0, 0.35]), 0.42, 0.055, P0);
  // M61 gun-gas louvres on the upper nose sides just aft of the radome bulkhead (top_clean: a curved stack of
  // slots right behind the joint, then four horizontal purge slots further aft)
  {
    const h = skinHit(1.84, [0, 0.15], [Math.sin(42 * D), Math.cos(42 * D)]);
    vent(B, frame(h.p, h.n, [0, 0, 1]), 0.17, 0.075, 3, P0);
    const h2 = skinHit(2.32, [0, 0.15], [Math.sin(52 * D), Math.cos(52 * D)]);
    vent(B, frame(h2.p, h2.n, [0, 0, 1]), 0.16, 0.28, 4, P0);
  }
  // ---- centre body
  // boundary-layer bleed exhaust louvres on the upper fuselage beside the spine, ahead of the wing root
  // (top_clean, top_34: the dark slots at the LEX root)
  vent(B, onSkin(8.15, [0.56, -0.2], [0, 1]), 0.28, 0.11, 5, P0);
  // heat-exchanger exhaust grilles under the nacelles just aft of the intakes (under_clean photo: 2 x 2 grids)
  grille(B, onSkin(9.75, [0.98, -0.3], [0.15, -1]), 0.24, 0.18, 2, 2, P0);
  // ---- aft body (between and beside the tails; aft_close, fin_tops_side, top_clean)
  // louvred engine-bay vents on the nacelle tops at the fin roots
  vent(B, onSkin(12.05, [0.70, -0.2], [0, 1]), 0.32, 0.09, 6, P0);
  // flush scoops on the nacelle tops and sides (engine-bay cooling air)
  scoop(B, onSkin(13.15, [0.58, -0.2], [0, 1]), 0.2, 0.07, 0.03, P0);
  scoop(B, onSkin(12.7, [0.7, -0.05], [1, 0.15]), 0.22, 0.08, 0.035, P0);
  // vertical vent slots on the upper outboard nacelle sides ahead of the nozzles
  vent(B, onSkin(15.15, [0.475, 0.195], [Math.sin(55 * D), Math.cos(55 * D)]), 0.055, 0.17, 1, P0);
  // aft formation light on the nacelle side under the stab
  // (fin_tops_side: s 12.5-13.5, half a metre below the fin root; was 0.42 m long at s 14.3)
  stripLight(B, (d) => onSkin(13.0 + d, [0.55, 0.24], [1, 0.05]), 0.95, 0.060, P0);
  // fuel drain masts and the round vent under the aft nacelles (under_clean photo)
  blade(B, onSkin(13.7, [0.62, 0], [0.1, -1]), 0.075, 0.065, 0.03, 0.05, 0.008, paint);
  pod(B, onSkin(12.45, [0.72, 0], [0.35, -1]), 0.09, 0.06, 0.012, { part: 0, mat: MAT.dark, nose: 0.5 });
  // engine-bay cooling louvres under the nacelles (under_clean: small dark square grids aft of the gear doors;
  // they sit in the two small doors of the panel map, src/aircraft/panels.ts)
  grille(B, onSkin(13.3, [0.65, 0], [0.05, -1]), 0.16, 0.16, 2, 2, P0);
  grille(B, onSkin(14.33, [0.48, 0], [0.05, -1]), 0.13, 0.12, 2, 1, P0);
  // vent the nacelle-top stain runs from (top_clean: a small dark round hole at s 12.48, |y| 0.60)
  pod(B, onSkin(12.48, [0.6, -0.2], [0, 1]), 0.045, 0.04, 0.008, { part: 0, mat: MAT.dark, nose: 0.5, sink: 0.004 });
  // ---- wing
  const W = c.wing;
  // trailing-edge flap hinge / actuator fairings (canoes) under the wing, and the aileron actuator fairing
  for (const [y, part] of [[1.95, 0], [3.05, 0], [4.45, c.id.foldR]] as [number, number][]) {
    const u = c.wingU(y), p = pfPt(W, u, 0.74, -1);
    pod(B, frame(p, mul(W.tdir, -1), W.cdir), 0.62, 0.075, 0.07, { part, mat: MAT.paint, nose: 0.3, sink: 0.02 });
  }
  // wing-fold hinge fairings on the upper surface along the fold line
  for (const x of [0.28, 0.42, 0.56]) {
    const p = pfPt(W, c.wingU(c.fold), x, 1);
    pod(B, frame(p, W.tdir, W.cdir), 0.13, 0.055, 0.022, { part: 0, mat: MAT.paint, nose: 0.4 });
  }
  // static dischargers: aileron trailing edge and the wingtip
  for (const y of [4.2, 4.75, 5.3]) discharger(B, pfPt(W, c.wingU(y), 1, 0), [1, 0.08, 0], { part: c.id.ailR });
  discharger(B, pfPt(W, 1, 0.97, 0), [1, 0.15, 0], { part: c.id.foldR });
  // ---- vertical tail: formation light on the outer face, tail position light, dischargers
  {
    const F = c.fin;
    // strip from 0.27 to 0.61 of the span at 0.54 chord (fin_tops_side .27-.61 at .52; side_ground .27-.62 at .56;
    // side_clean agrees). Was a 0.42 m strip at 0.74 span, 0.34 chord.
    const a0 = pfPt(F, 0.27, 0.54, 1), a1 = pfPt(F, 0.61, 0.54, 1), spanDir = norm(sub(a1, a0));
    const Ls = Math.hypot(...sub(a1, a0));
    stripLight(B, (d) => frame(pfPt(F, 0.44 + 0.34 * d / Ls, 0.54, 1), F.tdir, spanDir), Ls, 0.055, P0);
    discharger(B, pfPt(F, 0.97, 1, 0), [1, 0, 0.05], P0);
    discharger(B, pfPt(F, 0.5, 1, 0), [1, 0, 0], { part: c.id.rudR });
    // red anti-collision strobe on the outboard face near the top, forward (DCS/NATOPS-derived layout: strobes on the
    // outboard vertical tails); the white tail position light is on the right fin only (centreline section below)
    // (fin_tops_side, side_ground: 0.765 of the span, 0.40 chord, level with the third antenna fairing)
    const ps = pfPt(F, 0.765, 0.40, 1);
    lens(B, frame(ps, F.tdir, [1, 0, 0]), 0.09, 0.05, 0.02, P0);
    // ECM / RWR antenna fairings on the upper trailing-edge corner (fin_tops_side close-up, side_clean). 2026-12-11
    // rework (user: "too harsh, jutting out too far"): bullet-shaped bodies, widest near the aft end, a long taper
    // forward into the skin and a full rounded aft end 2-8 cm past the trailing edge (they were flat-sided capsules
    // overhanging 10 cm, with a 12 cm probe). Measured on fin_tops_side (tip chord 1.30 m = 82 px): centres
    // 0.24 / 0.47 / 0.63 / 0.78 m below the tip, lengths ~0.8 / 0.6 / 0.95 / 0.9 m, about 0.08-0.10 m across.
    // Same set on both faces (smaller inboard), so the part past the TE is a whole round body.
    // 2026-12-12 night (user: "weirdly blocky coming out of the back of the stab"): each fairing was two pods, one per
    // face, whose sunk undersides met past the TE as a stepped slab. Now one smooth body per fairing straddles the fin
    // plane: elliptical sections whose across-axis is the local fin half-thickness plus the fairing height, so it
    // grows out of the skin at its forward end and closes in a full round tail past the TE.
    // [u, length, width (vertical), height proud of each face, aft end past the TE]
    // 2026-12-13 (user: they "come down too far" and keep the rudder low): re-measured on fin_tops_side as fractions of
    // the visible fin height (tip -> root, no metric scale needed) and checked on side_clean: centres 0.91 / 0.82 /
    // 0.76 / 0.705 of the span, the lowest one's lower edge just above the rudder top (0.67). Lengths and overhangs at
    // 307 px/m (the fin's visible height): 0.75 (rod + probe) / 0.42 / 0.78 / 0.69 m, past the TE 0.12 / 0.065 /
    // 0.09 / ~0 m. (Were centred 0.895 / 0.785 / 0.71 / 0.64, the lowest reaching down to 0.62.)
    const caps: [number, number, number, number, number][] = [
      [0.91, 0.75, 0.045, 0.022, 0.03], [0.82, 0.42, 0.085, 0.040, 0.065], [0.762, 0.78, 0.10, 0.046, 0.09],
      [0.705, 0.69, 0.09, 0.032, 0.01],
    ];
    for (const [u, len, wid, h, over] of caps) finFairing(B, F, u, len, wid, h, over, P0);
    {   // the round probe at the aft end of the top strake, centred on the fin plane (ends 0.12 m past the TE)
      const te = pfPt(F, 0.91, 1, 0);
      revolve(B, add(te, [-0.13, 0, 0]), [1, 0, 0], [[0, 0], [0.05, 0.02], [0.12, 0.03], [0.21, 0.032], [0.24, 0.024], [0.25, 0]], { part: 0, mat: MAT.paint, seg: 16 });
    }
    // (no box at the rudder root: that actuator fairing is the Super Hornet's, rear_34. fin_tops_side, a legacy
    // jet, shows a flush root with a few small round doors.)
  }
  // ---- exterior lights on the wing tips and LEX (2026-12-12 night). Layout from the DCS F/A-18C manual (NATOPS-
  // derived): position lights three a side (LEX side, wing tip upper and lower), formation lights on each wing tip
  // above and below the launcher rail, forward fuselage, aft fuselage below the tails and the outboard fin faces.
  {
    const Wt = c.wing;
    for (const side of [1, -1]) {
      const n: V3 = mul(Wt.tdir, side);
      lens(B, frame(pfPt(Wt, 0.975, 0.1, side), n, Wt.cdir), 0.11, 0.045, 0.018, { part: c.id.foldR });
      stripLight(B, frame(pfPt(Wt, 0.985, 0.42, side), n, Wt.cdir), 0.40, 0.045, { part: c.id.foldR });
    }
    // LEX side position light (was a 5 x 1.2 cm box on the LEX edge): a teardrop lens on the LEX's outer lip
    const lx = skinHit(6.25, [0.4, 0.541], [1, 0]);
    lens(B, frame(lx.p, lx.n, [1, 0, 0]), 0.12, 0.04, 0.02, P0);
  }
  // ---- stabilator: dischargers on the trailing edge and tip
  {
    const S = c.stab;
    for (const u of [0.8, 0.95]) discharger(B, pfPt(S, u, 1, 0), [1, 0.05, 0], { part: c.id.stabR });
  }
  // mirror to the left (parts R -> L)
  const map = new Map<number, number>();
  for (const k of Object.keys(c.id)) if (k.endsWith("R") && c.id[k.slice(0, -1) + "L"] != null) map.set(c.id[k], c.id[k.slice(0, -1) + "L"]);
  B.mirror(v0, i0, (p) => map.get(p) ?? p);

  // ---- centreline
  // IFF interrogator "bird slicer" blades across the nose ahead of the windscreen (front_ground photo, measured
  // through its fitted camera, 183 px/m there, 2026-12-11 pm: outer blades 0.43 m apart, 6.5 cm tall, swept, on a
  // small base each; they were 3.5 cm on 8 cm spacing, hairlines in the head-on view). Station from the same camera:
  // their bases project at v 400, the nose top at s 2.50 (the windscreen base checks to 2 px), not s 2.98.
  for (const y of [-0.21, -0.105, 0, 0.105, 0.21]) {
    const F = onSkin(2.50, [y, -0.3], [0, 1]);
    blade(B, F, 0.065, 0.10, 0.035, 0.06, 0.012, paint);
    pod(B, F, 0.13, 0.03, 0.006, { part: 0, mat: MAT.paint, nose: 0.4, sink: 0.004 });
  }
  // M61 muzzle on the nose top just aft of the radome joint: a round port between two gun-gas slots (front_ground:
  // ~5.5 cm port, 7.5 x 2 cm slots at |y| 0.13; was one dark 16 x 10 cm box)
  pod(B, onSkin(1.55, [0, 0], [0, 1]), 0.056, 0.056, 0.004, { part: 0, mat: MAT.dark, nose: 0.5, sink: 0.004, ni: 16 });
  for (const y of [-0.13, 0.13]) {
    const h = skinHit(1.55, [y, 0], [0, 1]);
    pod(B, frame(h.p, h.n, [0, 1, 0]), 0.075, 0.02, 0.003, { part: 0, mat: MAT.dark, nose: 0.5, sink: 0.004, flat: 0.6 });
  }
  // white tail position light just below the tip of the RIGHT fin, at its trailing edge (the left fin tip keeps a
  // painted cap of the same shape)
  {
    const F = c.fin, tip = F.le(1);
    for (const sy of [1, -1]) {
      const p0: V3 = add(tip, [1.30, 0, 0.02]);
      revolve(B, [p0[0], p0[1] * sy, p0[2]], [1, 0, 0], [[-0.07, 0.0], [-0.07, 0.022], [-0.01, 0.024], [0.03, 0.016], [0.045, 0]],
        { part: 0, mat: sy > 0 ? MAT.light : MAT.paint, seg: 14 });
    }
  }
  // flat GPS / SATCOM dome on the spine and an aft UHF blade
  pod(B, onSkin(9.05, [0, 0], [0, 1]), 0.2, 0.15, 0.022, { part: 0, mat: MAT.paint, nose: 0.45 });
  blade(B, onSkin(10.35, [0, 0], [0, 1]), 0.13, 0.2, 0.09, 0.1, 0.012, paint);
  // forward belly UHF blade behind the nose-gear bay
  blade(B, onSkin(7.15, [0, 0], [0, -1]), 0.15, 0.22, 0.1, 0.1, 0.012, paint);
}

// ---------------------------------------------------------------- canopy
type CanPt = (s: number, t: number, grow?: number) => V3;
/** canopy bow / windscreen arch: a closed frame from s0 to s1 standing h proud of the glass, sill (t 0) to the
 *  top (t 1). (Until 2026-12-09 a single sheet facing inward: culled, so invisible from outside.) */
export function canopyBow(B: Builder, canPt: CanPt, s0: number, s1: number, part: number, h = 0.014, mat: number = MAT.paint) {
  const rows: V3[][] = [];
  const NK = 20, e = Math.min(0.008, (s1 - s0) / 4);
  for (let k = 0; k <= NK; k++) {
    const t = k / NK;
    rows.push([canPt(s0, t, -0.008), canPt(s0 + e, t, h), canPt(s1 - e, t, h), canPt(s1, t, -0.008)]);
  }
  const p = canPt((s0 + s1) / 2, 0.5, 0), q = canPt((s0 + s1) / 2, 0.5, 0.1);
  gridOut(B, rows, { part, mat, closeI: true, uv: (_j, _i, pp) => [pp[0], pp[2]] }, NK / 2, 1, sub(q, p));
}
/** rear-view mirror hung under the canopy bow at arch position t: housing below the glass, mirror face aft */
export function canopyMirror(B: Builder, canPt: CanPt, s: number, t: number, part: number) {
  const p0 = canPt(s, t, 0);
  const n = norm(sub(canPt(s, t, 0.1), p0));
  let b = sub([1, 0, 0], mul(n, n[0])); b = norm(b);
  const F: Frame = { p: canPt(s, t, -0.045), t: cross(b, n), b, n };
  obox(B, F, -0.05, 0.05, -0.01, 0.01, -0.025, 0.025, { part, mat: MAT.frame });
  obox(B, F, -0.045, 0.045, 0.01, 0.0125, -0.02, 0.02, { part, mat: MAT.mirror });
  rod(B, at(F, 0, 0, 0.02), at(F, 0, -0.02, 0.04), 0.006, { part, mat: MAT.frame }, 6);
}
