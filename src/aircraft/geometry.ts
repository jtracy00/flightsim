// Procedural legacy F/A-18C Hornet exterior. Built at load time in code (no model files) from published
// dimensions and public-domain reference photos (US Navy / NASA, viewed for proportions only).
//
// Authoring frame ("model"): s = metres aft of the nose tip, y = metres right of the centreline, z = metres
// up from the nose-tip waterline. Output vertices are in the flight model's body frame (FRD about the CG).
//
// Key dimensions: length 17.07 m, span 11.43 m (12.31 m over tip missiles), height 4.66 m, wing area 37.16 m^2
// (LE sweep 26.7 deg, taper 0.35, 3 deg anhedral), twin tails canted 20 deg out, stabilator span 6.58 m.
import { CG_STATION, CG_Z } from "../sim/f18.ts";
import { LOFT_AFT, LOFT_NA } from "./loft_aft.ts";
import { nozzle as nozzleDetail, wheel as wheelDetail, setNacelle, airframeDetails, canopyBow, canopyMirror, collar, rod, line, linkPlate, ibeam, obox, frameAlong, at } from "./details.ts";

export type V3 = [number, number, number];
export type V2 = [number, number];

/** materials (fragment shader switches on these) */
export const MAT = {
  paint: 0, glass: 1, dark: 2, nozzle: 3, tyre: 4, strut: 5, radome: 6, pit: 7, missile: 8, light: 9,
  walkway: 10, frame: 11, hub: 12, helmet: 13, flame: 14, intake: 15, seeker: 16, mirror: 17,
  rim: 18, formation: 19, metal: 20, nozzleIn: 21, bay: 22, doorEdge: 23,
} as const;

/** UV layouts (how the shader draws panel lines) */
export const UVK = { none: 0, fuse: 1, wing: 2, fin: 3, nacelle: 4, stab: 5, ctrl: 6 } as const;

export interface PartDef {
  name: string;
  parent: number;          // -1 = airframe
  pivot: V3;               // body frame
  axis: V3;                // body frame unit hinge axis
}

export interface JetMesh {
  vertices: Float32Array;  // 14 floats: pos3 nrm3 uv2 part mat uvk ao flex pad
  indices: Uint32Array;
  parts: PartDef[];
  glassStart: number;      // indices >= glassStart are the canopy glass (blended)
  links: LinkDef[];
  bounds: number;          // radius about the CG
}
export const STRIDE = 14;

// ---------------------------------------------------------------- small math
const lerp = (a: number, b: number, t: number) => a + (b - a) * t;
const clamp = (x: number, a: number, b: number) => Math.min(b, Math.max(a, x));
const sub2 = (a: V2, b: V2): V2 => [a[0] - b[0], a[1] - b[1]];
const sub = (a: V3, b: V3): V3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const add = (a: V3, b: V3): V3 => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
const mul = (a: V3, k: number): V3 => [a[0] * k, a[1] * k, a[2] * k];
const cross = (a: V3, b: V3): V3 => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const dot = (a: V3, b: V3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const norm = (a: V3): V3 => { const l = Math.hypot(a[0], a[1], a[2]) || 1; return [a[0] / l, a[1] / l, a[2] / l]; };
const D = Math.PI / 180;
const toBody = (p: V3): V3 => [CG_STATION - p[0], p[1], -(p[2] - CG_Z)];
const dirToBody = (d: V3): V3 => [-d[0], d[1], -d[2]];

/** centripetal Catmull-Rom through points, resampled to n points evenly by arc length */
/** dense centripetal Catmull-Rom through pts: 24 samples per span (span k starts at index 24k) */
/** section point list; `tail` (optional) replaces the duplicated end point as the last spline neighbour */
type SecPts = V2[] & { head?: V2; tail?: V2 };

function splineDense(pts: SecPts): V2[] {
  const dense: V2[] = [];
  const P = [pts.head ?? pts[0], ...pts, pts.tail ?? pts[pts.length - 1]];
  for (let i = 1; i < P.length - 2; i++) {
    const [p0, p1, p2, p3] = [P[i - 1], P[i], P[i + 1], P[i + 2]];
    const t = (a: V2, b: V2) => Math.max(1e-4, Math.sqrt(Math.hypot(b[0] - a[0], b[1] - a[1])));
    const t0 = 0, t1 = t0 + t(p0, p1), t2 = t1 + t(p1, p2), t3 = t2 + t(p2, p3);
    const steps = 24;
    for (let k = 0; k < steps; k++) {
      const tt = t1 + (t2 - t1) * k / steps;
      const L = (a: V2, b: V2, ta: number, tb: number): V2 => {
        const f = (tt - ta) / (tb - ta || 1e-6);
        return [a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f];
      };
      const A1 = L(p0, p1, t0, t1), A2 = L(p1, p2, t1, t2), A3 = L(p2, p3, t2, t3);
      const B1 = L(A1, A2, t0, t2), B2 = L(A2, A3, t1, t3);
      dense.push(L(B1, B2, t1, t2));
    }
  }
  dense.push(pts[pts.length - 1]);
  return dense;
}

/** resample a polyline evenly by arc length into n points */
function resampleArc(dense: V2[], n: number): V2[] {
  const acc = [0];
  for (let i = 1; i < dense.length; i++) acc.push(acc[i - 1] + Math.hypot(dense[i][0] - dense[i - 1][0], dense[i][1] - dense[i - 1][1]));
  const total = acc[acc.length - 1];
  const out: V2[] = [];
  let j = 0;
  for (let k = 0; k < n; k++) {
    const d = total * k / (n - 1);
    while (j < acc.length - 2 && acc[j + 1] < d) j++;
    const f = (d - acc[j]) / (acc[j + 1] - acc[j] || 1);
    out.push([lerp(dense[j][0], dense[j + 1][0], f), lerp(dense[j][1], dense[j + 1][1], f)]);
  }
  return out;
}

export function spline2(pts: V2[], n: number): V2[] { return resampleArc(splineDense(pts), n); }

/** spline through pts with a fixed number of segments per span: every control point lands on the same
 *  vertex column in every section, so creases (the LEX edge) run straight down the loft instead of zig-zagging */
function splineSpans(pts: V2[], counts: number[]): V2[] {
  const dense = splineDense(pts), out: V2[] = [];
  for (let k = 0; k < counts.length; k++) {
    const seg = resampleArc(dense.slice(k * 24, k * 24 + 25), counts[k] + 1);
    out.push(...(k ? seg.slice(1) : seg));
  }
  return out;
}

/** smooth interpolation of keyed values along s (Catmull-Rom, clamped ends) */
function hermite(p1: number, p2: number, m1: number, m2: number, t: number) {
  const t2 = t * t, t3 = t2 * t;
  return (2 * t3 - 3 * t2 + 1) * p1 + (t3 - 2 * t2 + t) * m1 + (-2 * t3 + 3 * t2) * p2 + (t3 - t2) * m2;
}
function keyed(keys: number[], vals: number[], s: number) {
  if (s <= keys[0]) return vals[0];
  if (s >= keys[keys.length - 1]) return vals[vals.length - 1];
  let i = 0;
  while (s > keys[i + 1]) i++;
  const t = (s - keys[i]) / (keys[i + 1] - keys[i]);
  const p0 = vals[Math.max(0, i - 1)], p1 = vals[i], p2 = vals[i + 1], p3 = vals[Math.min(vals.length - 1, i + 2)];
  // monotone-ish: Catmull-Rom tangents scaled to the interval
  const h = keys[i + 1] - keys[i];
  const m1 = i > 0 ? (p2 - p0) / (keys[i + 1] - keys[i - 1]) * h : p2 - p1;
  let m2 = i + 2 < keys.length ? (p3 - p1) / (keys[i + 2] - keys[i]) * h : p2 - p1;
  // aft of the deck end the sections collapse fast (nozzle wrap -> centre fairing): monotone tangents there,
  // or Catmull-Rom swings the skin through the nozzles. The fitted forebody keeps plain Catmull-Rom.
  if (keys[i] >= 14.2) {
    const d = p2 - p1;
    const lim = (m: number) => (m * d <= 0 ? 0 : Math.sign(m) * Math.min(Math.abs(m), 3 * Math.abs(d)));
    return hermite(p1, p2, lim(m1), lim(m2), t);
  }
  const t2 = t * t, t3 = t2 * t;
  return (2 * t3 - 3 * t2 + 1) * p1 + (t3 - 2 * t2 + t) * m1 + (-2 * t3 + 3 * t2) * p2 + (t3 - t2) * m2;
}

// ---------------------------------------------------------------- mesh builder
export class Builder {
  v: number[] = [];
  i: number[] = [];
  parts: PartDef[] = [{ name: "airframe", parent: -1, pivot: [0, 0, 0], axis: [1, 0, 0] }];
  part(name: string, pivotModel: V3, axisModel: V3, parent = 0) {
    this.parts.push({ name, parent: parent === 0 ? -1 : parent, pivot: toBody(pivotModel), axis: norm(dirToBody(axisModel)) });
    return this.parts.length - 1;
  }
  get nv() { return this.v.length / STRIDE; }
  vert(p: V3, n: V3, uv: V2, part: number, mat: number, uvk: number, flex = 0) {
    const b = toBody(p), nb = norm(dirToBody(n));
    this.v.push(b[0], b[1], b[2], nb[0], nb[1], nb[2], uv[0], uv[1], part, mat, uvk, 1, flex, 0);
    return this.nv - 1;
  }
  /** grid of model-space points rows[j][i]; smooth normals from the grid; flip reverses facing */
  grid(rows: V3[][], o: { part?: number; mat: number; uvk?: number; uv?: (j: number, i: number, p: V3) => V2; flip?: boolean; closeI?: boolean; flex?: (j: number, i: number) => number; normal?: (j: number, i: number, p: V3, n: V3) => V3 }) {
    const nj = rows.length, ni = rows[0].length;
    const base = this.nv;
    const at = (j: number, i: number) => rows[clamp(j, 0, nj - 1)][o.closeI ? (i + ni) % ni : clamp(i, 0, ni - 1)];
    for (let j = 0; j < nj; j++) for (let i = 0; i < ni; i++) {
      const p = rows[j][i];
      let du = sub(at(j, i + 1), at(j, i - 1)), dv = sub(at(j + 1, i), at(j - 1, i));
      if (Math.hypot(...du) < 1e-7) du = sub(at(j + (j < nj - 1 ? 1 : -1), i + 1), at(j + (j < nj - 1 ? 1 : -1), i - 1));
      if (Math.hypot(...dv) < 1e-7) dv = sub(at(j + 1, i + (i < ni - 1 ? 1 : -1)), at(j - 1, i + (i < ni - 1 ? 1 : -1)));
      let n = norm(cross(dv, du));
      if (o.flip) n = mul(n, -1);
      if (o.normal) n = o.normal(j, i, p, n);
      this.vert(p, n, o.uv ? o.uv(j, i, p) : [p[0], 0], o.part ?? 0, o.mat, o.uvk ?? 0, o.flex ? o.flex(j, i) : 0);
    }
    const ie = o.closeI ? ni : ni - 1;
    for (let j = 0; j < nj - 1; j++) for (let i = 0; i < ie; i++) {
      const i1 = (i + 1) % ni;
      const a = base + j * ni + i, b = base + j * ni + i1, c = base + (j + 1) * ni + i, d = base + (j + 1) * ni + i1;
      if (o.flip) this.i.push(a, b, d, a, d, c); else this.i.push(a, d, b, a, c, d);
    }
  }
  /** mirror everything added since `from` across y = 0 (new vertices, reversed winding), remapping parts */
  mirror(fromV: number, fromI: number, partMap: (p: number) => number = (p) => p) {
    const nv0 = this.nv;
    for (let k = fromV; k < nv0; k++) {
      const o = k * STRIDE;
      const r = this.v.slice(o, o + STRIDE);
      r[1] = -r[1]; r[4] = -r[4];
      r[8] = partMap(r[8]);
      this.v.push(...r);
    }
    const n1 = this.i.length;
    for (let k = fromI; k < n1; k += 3) this.i.push(this.i[k] - fromV + nv0, this.i[k + 2] - fromV + nv0, this.i[k + 1] - fromV + nv0);
  }
  mark() { return [this.nv, this.i.length] as const; }
  /** move every vertex added since `fromV` onto `part` */
  reassign(fromV: number, part: number) { for (let k = fromV; k < this.nv; k++) this.v[k * STRIDE + 8] = part; }
}

// ---------------------------------------------------------------- airfoil / lifting surfaces
/** half-thickness of a NACA 4-digit symmetric section at chord fraction x (unit chord, t = thickness ratio) */
export const naca = (x: number, t: number) => 5 * t * (0.2969 * Math.sqrt(Math.max(x, 0)) - 0.126 * x - 0.3516 * x * x + 0.2843 * x ** 3 - 0.1036 * x ** 4);

export interface Planform {
  /** leading edge and chord as a function of span parameter u (0 root .. 1 tip) */
  le: (u: number) => V3;      // model point of the leading edge
  chord: (u: number) => number;
  /** chordwise direction (unit, model) and thickness direction (unit, model) at u */
  cdir: V3; tdir: V3;
  t: (u: number) => number;   // thickness ratio
}

/** A strip of a lifting surface: span u0..u1, chord fraction x0..x1. Closed (upper + lower + edges). */
export function surfacePatch(B: Builder, pf: Planform, u0: number, u1: number, x0: number, x1: number, o: { part: number; mat: number; uvk: number; nu?: number; nx?: number; gap?: number; capRoot?: boolean; capTip?: boolean; xsList?: number[] }) {
  const nu = o.nu ?? 10, nx = o.xsList ? o.xsList.length - 1 : (o.nx ?? 12);
  const g = o.gap ?? 0.006;                              // physical gap at control-surface cuts (m)
  const pt = (u: number, x: number, side: number): V3 => {
    const le = pf.le(u), c = pf.chord(u);
    const th = naca(clamp(x, 0, 1), pf.t(u)) * c;
    // blunt trailing edge (real ones are ~ 3 mm thick)
    const tt = Math.max(th, 0.0015);
    return add(add(le, mul(pf.cdir, x * c)), mul(pf.tdir, side * tt));
  };
  const xs = (k: number) => {
    if (o.xsList) return o.xsList[k];                    // explicit chord stations (no gaps)
    // cosine spacing toward the leading edge where curvature is
    const f = k / nx;
    const lo = x0 + (x0 > 0 ? g / pf.chord(0.5) : 0), hi = x1 - (x1 < 1 ? g / pf.chord(0.5) : 0);
    const c = x0 === 0 ? 1 - Math.cos(f * Math.PI / 2) : f;
    return lerp(lo, hi, c);
  };
  const us = (k: number) => lerp(u0, u1, k / nu);
  // one closed ring per span station: upper surface LE->TE then lower TE->LE
  const rows: V3[][] = [];
  const uvs: V2[][] = [];
  for (let a = 0; a <= nu; a++) {
    const u = us(a), row: V3[] = [], uvr: V2[] = [];
    for (let k = 0; k <= nx; k++) { const x = xs(k); row.push(pt(u, x, 1)); uvr.push([x, u]); }
    for (let k = nx; k >= 0; k--) { const x = xs(k); row.push(pt(u, x, -1)); uvr.push([x, u]); }
    rows.push(row); uvs.push(uvr);
  }
  B.grid(rows, { part: o.part, mat: o.mat, uvk: o.uvk, uv: (j, i) => uvs[j][i], flip: dot(cross(pf.cdir, pf.tdir), sub(pf.le(1), pf.le(0))) < 0 });
  // end caps (flat) so cut edges show a face
  const cap = (u: number, flip: boolean) => {
    const ring: V3[] = [];
    for (let k = 0; k <= nx; k++) ring.push(pt(u, xs(k), 1));
    const lower: V3[] = [];
    for (let k = 0; k <= nx; k++) lower.push(pt(u, xs(k), -1));
    const n = norm(sub(pf.le(u1), pf.le(u0)));
    B.grid([ring, lower], { part: o.part, mat: o.mat, uvk: o.uvk, uv: (_j, i) => [xs(i), u], flip: !flip, normal: () => (flip ? mul(n, -1) : n) });
  };
  if (o.capRoot !== false) cap(u0, true);
  if (o.capTip !== false) cap(u1, false);
}

// ---------------------------------------------------------------- revolve helper (round parts)
/** surface of revolution about an axis; profile = [(distance along axis, radius)] */
/** surface of revolution; normals face away from the axis for a profile running along +axis (flip reverses) */
export function revolve(B: Builder, origin: V3, axis: V3, profile: V2[], o: { part: number; mat: number; seg?: number; uvk?: number; flip?: boolean; flex?: (k: number) => number; scaleY?: number; up?: V3; uv?: (j: number, i: number) => V2 }) {
  const seg = o.seg ?? 24;
  const ax = norm(axis);
  const ref: V3 = o.up ?? (Math.abs(ax[2]) < 0.9 ? [0, 0, 1] : [1, 0, 0]);
  const e1 = norm(cross(ax, ref)), e2 = cross(e1, ax);
  const rows: V3[][] = profile.map(([d, r]) => {
    const row: V3[] = [];
    for (let k = 0; k < seg; k++) {
      const a = k / seg * Math.PI * 2;
      row.push(add(add(origin, mul(ax, d)), add(mul(e1, Math.cos(a) * r * (o.scaleY ?? 1)), mul(e2, Math.sin(a) * r))));
    }
    return row;
  });
  const v0 = B.nv;
  B.grid(rows, { part: o.part, mat: o.mat, uvk: o.uvk ?? 0, closeI: true, flip: !!o.flip, uv: o.uv ?? ((j, i) => [profile[j][0], i / seg]), flex: o.flex ? (j) => o.flex!(j) : undefined });
  if (REVOLVE_AUDIT) {
    // normals vs the radial direction (both in the body frame)
    const ob = toBody(origin), ab = norm(dirToBody(ax));
    let out = 0, inn = 0;
    for (let k = v0; k < B.nv; k++) {
      const q = k * STRIDE, r = sub([B.v[q], B.v[q + 1], B.v[q + 2]] as V3, ob);
      const rad = sub(r, mul(ab, dot(r, ab)));
      if (Math.hypot(...rad) < 1e-4) continue;
      const d = dot(rad, [B.v[q + 3], B.v[q + 4], B.v[q + 5]] as V3);
      if (d > 0) out++; else if (d < 0) inn++;
    }
    REVOLVE_AUDIT.push({ origin, mat: o.mat, flip: !!o.flip, out, inn });
  }
}
export let REVOLVE_AUDIT: { origin: V3; mat: number; flip: boolean; out: number; inn: number }[] | null = null;
export const auditRevolves = (on: boolean) => { REVOLVE_AUDIT = on ? [] : null; };

/** lowest z where a section polyline (y, z pairs) crosses lateral position y */
function lowerZ(pts: V2[], y: number): number {
  let best = Infinity;
  for (let k = 0; k + 1 < pts.length; k++) {
    const [y0, z0] = pts[k], [y1, z1] = pts[k + 1];
    if (y0 === y1 || (y - y0) * (y - y1) > 0) continue;
    const z = z0 + (z1 - z0) * (y - y0) / (y1 - y0);
    if (z < best) best = z;
  }
  return best;
}

/** a panel hugging an underside (door, wheel-well liner): rows along s, columns across y, `off` below the skin */
function underPanel(B: Builder, zAt: (s: number, y: number) => number, s0: number, s1: number, y0: number, y1: number | ((s: number) => number),
  off: number, o: { part: number; mat: number; uvk?: number; inner?: number; edge?: number }, thick = 0, ns = 10, ny = 6) {
  const rows = (d: number) => {
    const R: V3[][] = [];
    for (let j = 0; j <= ns; j++) {
      const s = lerp(s0, s1, j / ns), row: V3[] = [];
      const ye = typeof y1 === "number" ? y1 : y1(s);
      for (let i = 0; i <= ny; i++) { const y = lerp(y0, ye, i / ny); row.push([s, y, zAt(s, y) - d]); }
      R.push(row);
    }
    return R;
  };
  const uv = (_j: number, _i: number, p: V3): V2 => [p[0], p[1]];
  const outer = rows(off);
  B.grid(outer, { ...o, flip: true, uv });
  if (thick > 0) {
    const inner = rows(off - thick);
    B.grid(inner, { ...o, mat: o.inner ?? o.mat, flip: false, uv });
    // edge band all round: without it the two skins were separate sheets with a see-through slot between them
    const ring = (R: V3[][]) => [...R[0], ...R.slice(1, -1).map((r) => r[ny]), ...R[ns].slice().reverse(), ...R.slice(1, -1).reverse().map((r) => r[0])];
    B.grid([ring(outer), ring(inner)], { ...o, mat: o.edge ?? o.mat, closeI: true, uv });
  }
}

/** store pylon: streamlined slab hung below a surface; `le` = top of the leading edge, length L, depth D, width W */
function pylon(B: Builder, le: V3, L: number, D: number, W: number, mat: number) {
  const rows: V3[][] = [];
  const NJ = 22, NI = 18;
  for (let j = 0; j <= NJ; j++) {
    const u = j / NJ;
    // rounded nose and a tapered tail in plan; the nose rakes up and back in side view
    const wf = Math.sqrt(Math.min(1, u / 0.14)) * Math.min(1, (1 - u) / 0.22 + 0.15);
    const df = Math.min(1, Math.sqrt(Math.max(0.02, u / 0.2))) * Math.min(1, (1 - u) / 0.12 + 0.35);
    const w = Math.max(0.004, W / 2 * wf), d = D * df;
    const row: V3[] = [];
    for (let i = 0; i < NI; i++) {
      const a = i / NI * Math.PI * 2, ca = Math.cos(a), sa = Math.sin(a);
      const y = Math.sign(sa) * Math.pow(Math.abs(sa), 0.45) * w;
      // top buried 4 cm in the parent surface, bottom `d` below the leading-edge point
      const zt = le[2] + 0.04, zb = le[2] - d;
      const z = (zt + zb) / 2 + (zt - zb) / 2 * Math.sign(ca) * Math.pow(Math.abs(ca), 0.45);
      row.push([le[0] + u * L, le[1] + y, z]);
    }
    rows.push(row);
  }
  B.grid(rows, { part: 0, mat, uvk: UVK.none, closeI: true, uv: (j, i) => [j / NJ, i / NI] });
}

export function box(B: Builder, c: V3, half: V3, o: { part: number; mat: number; uvk?: number }) {
  const [x, y, z] = c, [a, b, h] = half;
  const faces: [V3, V3, V3][] = [
    [[1, 0, 0], [0, 1, 0], [0, 0, 1]], [[-1, 0, 0], [0, 0, 1], [0, 1, 0]], [[0, 1, 0], [0, 0, 1], [1, 0, 0]],
    [[0, -1, 0], [1, 0, 0], [0, 0, 1]], [[0, 0, 1], [1, 0, 0], [0, 1, 0]], [[0, 0, -1], [0, 1, 0], [1, 0, 0]],
  ];
  for (const [n, u, v] of faces) {
    const ctr: V3 = [x + n[0] * a, y + n[1] * b, z + n[2] * h];
    const su = mul(u, Math.abs(u[0]) * a + Math.abs(u[1]) * b + Math.abs(u[2]) * h);
    const sv = mul(v, Math.abs(v[0]) * a + Math.abs(v[1]) * b + Math.abs(v[2]) * h);
    const p = (i: number, j: number) => add(ctr, add(mul(su, i), mul(sv, j)));
    B.grid([[p(-1, -1), p(1, -1)], [p(-1, 1), p(1, 1)]], { part: o.part, mat: o.mat, uvk: o.uvk ?? 0, normal: () => n, flip: dot(cross(su, sv), n) > 0 });
  }
}

// ---------------------------------------------------------------- the airframe
// Centre-fuselage section keys: 10 control points per station (half section, top -> bottom), model (y, z).
// 0 top, 1 spine shoulder, 2 spine base, 3 sill / upper side, 4 upper LEX near edge, 5 LEX edge,
// 6 lower LEX near edge, 7 under-LEX side, 8 lower side, 9 bottom. Stations without a dorsal spine leave
// `base` out: it is then the midpoint of their own shoulder-to-sill curve.
type Sec = { s: number; top: number; sh: V2; base?: V2; sill: V2; edge: V2; lex: number; side: V2; low: V2; bot: number;
  ui?: number; ut?: number; di?: number; dt?: number };

/** Canopy (windscreen + bubble) from LS 74-0171: top line and glazing lower edge (rail) from the side view,
 *  width at the rail from the sections. Meets the nose top at s 3.30 and the spine at s 6.80 (z 1.33). */
export const CAN_TOP = (s: number) => keyed([3.30, 3.63, 3.99, 4.38, 4.71, 4.90, 5.20, 5.53, 5.71, 5.96, 6.22, 6.47, 6.80],
  [0.97, 1.15, 1.31, 1.48, 1.565, 1.575, 1.572, 1.549, 1.532, 1.497, 1.462, 1.395, 1.33], s);
export const CAN_SILL = (s: number) => keyed([3.30, 3.50, 3.75, 4.00, 4.25, 4.50, 5.00, 5.25, 5.50, 5.75, 6.00, 6.25, 6.50, 6.80],
  [0.97, 0.955, 0.92, 0.91, 0.93, 0.97, 1.02, 1.07, 1.13, 1.19, 1.24, 1.28, 1.31, 1.33], s);
export const CAN_W = (s: number) => keyed([3.30, 3.63, 3.99, 4.38, 4.87, 5.29, 5.71, 5.96, 6.22, 6.47, 6.65, 6.80],
  [0.02, 0.33, 0.38, 0.405, 0.41, 0.43, 0.44, 0.42, 0.37, 0.31, 0.20, 0.03], s);

// lower half (side, chin corner, keel) from LS 74-0171: sections FS 204-383 and the side-view keel line, which runs
// from z -0.30 at FS 190 to -0.34 at FS 405 where the intake lips start (the TP-3478 keys had it at -0.40).
const LOW_K = [3.2, 4.0, 5.0, 6.0, 7.0, 8.5, 9.4];
const LOW_V: [number, number, number, number, number][] = [
  [0.44, 0.08, 0.37, -0.15, -0.30], [0.515, 0.10, 0.395, -0.15, -0.312], [0.545, 0.10, 0.40, -0.15, -0.32], [0.575, 0.10, 0.405, -0.15, -0.33],
  [0.58, 0.18, 0.42, -0.15, -0.335], [0.60, 0.18, 0.44, -0.17, -0.345], [0.62, 0.30, 0.45, -0.42, -0.39]];
const lowAt = (s: number, k: number) => keyed(LOW_K, LOW_V.map((v) => v[k]), s);
/** [s, lid/crown z, sh, base, sill(LEX root), edge, ui, ut, di, dt, side z or NaN (= old)] */
// LEX edge z (6th column, 2nd value), 2026-12-06: straight in side view from s 3.63 (0.655) to 8.79 (0.43), as the
// photos show it (side_ground, front_ground in blender/refs/photos). The sheet's readings sagged 2-7 cm below that
// line over s 5.7-8.2 (deepest at FS 383, s 8.17): a LEX curving down in side view, ~6 cm low head-on.
// LEX upper surface (ut), 2026-12-06: the near-edge upper point sits on the straight line from the root (sill) to
// the edge, so the top is one flat plane sloping 17-23 deg down outboard, as head-on photos show it (front_ground).
// The sheet's flat-then-drooping top (ut 0.17-0.19 over the last 0.22 m, a 40 deg curl) rendered as a thick,
// gull-winged shoulder. dt keeps the plate 0.5 x the inset thick
// there (11 cm at 0.22 m in: a ~30 deg edge wedge, about what it was).
// 2026-12-11: ut at 8.17/8.79 raised toward the sheet's crowned LEX top (8.48-9.09 sat 2-4 cm under it, a dip
// before the crowned 9.4 key); 10.39-11.8 carry the nacelle-top plateau out to y ~1.0 with a tight corner onto
// the outer wall, as the sheet draws it (was rounded off from y 0.95: a hump at 9.4 along y ~1.05).
// 2026-12-11 (pm): 10.39-12.06 shoulder rounded back to the sheet's crowned top (FS 470-534: 0.71 at y 0.97, 0.65-0.68
// at y 1.04-1.08, then the wall), and the edge point pulled in to the sheet's wall (y 1.05-1.095): at y 1.10 it hung
// 2-3 cm outboard of the nacelle wall and left a notch where the wall met the wing. The plateau's hard corner plus
// that notch drew a wavy diagonal contour from the LEX root aft along the wing root in top views.
// 2026-12-11 (late): side z (last column) raised to 4-6 cm under the LEX edge from s 3.63 to 8.79: the LEX is a flat,
// near-horizontal plate with the fuselage wall straight below it and a hard shadow line under it (side_ground,
// c_deck_launch, top_34_flight). The old 0.45-0.50 (0.10-0.18 aft of the canopy) drew its underside as a deep
// curved fairing sweeping down the side. Over the intakes it comes down onto them (8.17 0.33, 8.79 0.25: the
// intake lip's top is z ~0.22): front_ground and c_deck_launch show the D lip right under the LEX with only a narrow
// recess, the nacelle running aft directly beneath it. Left at 0.37-0.41 it hung 20 cm over the lip (an open gap,
// and a lumpy nacelle wall where the sheet body climbed up to it).
const FWD_ROWS: [number, number, V2, V2, V2, V2, number, number, number, number, number][] = [
  [3.63, NaN, [0, 0], [0.40, 0.83], [0.47, 0.69], [0.585, 0.655], 0.05, 0.015, 0.05, -0.01, 0.615],
  [3.99, NaN, [0, 0], [0.425, 0.82], [0.48, 0.71], [0.75, 0.645], 0.08, 0.019, 0.08, -0.021, 0.600],
  [4.38, NaN, [0, 0], [0.435, 0.85], [0.49, 0.73], [0.815, 0.62], 0.10, 0.034, 0.10, -0.016, 0.575],
  [4.87, NaN, [0, 0], [0.45, 0.86], [0.51, 0.74], [0.865, 0.60], 0.10, 0.039, 0.10, -0.011, 0.555],
  [5.29, NaN, [0, 0], [0.48, 0.89], [0.52, 0.745], [0.905, 0.58], 0.12, 0.051, 0.12, -0.009, 0.535],
  [5.71, NaN, [0, 0], [0.52, 0.92], [0.55, 0.745], [0.985, 0.564], 0.15, 0.062, 0.15, -0.013, 0.520],
  [6.22, NaN, [0, 0], [0.53, 1.00], [0.57, 0.745], [1.08, 0.542], 0.18, 0.072, 0.18, -0.018, 0.500],
  [6.47, NaN, [0, 0], [0.54, 1.00], [0.57, 0.74], [1.13, 0.531], 0.20, 0.075, 0.20, -0.025, 0.490],
  // aft of the canopy: the dorsal hump (crown, shoulder) on steep walls
  [6.85, 1.335, [0.42, 1.25], [0.555, 0.95], [0.60, 0.735], [1.235, 0.515], 0.22, 0.076, 0.22, -0.034, 0.470],
  [7.50, 1.32, [0.45, 1.22], [0.575, 0.90], [0.62, 0.73], [1.33, 0.486], 0.22, 0.076, 0.22, -0.034, 0.420],
  [8.17, 1.31, [0.47, 1.20], [0.59, 0.86], [0.64, 0.725], [1.37, 0.457], 0.20, 0.085, 0.20, -0.027, 0.330],
  [8.79, 1.27, [0.46, 1.12], [0.555, 0.80], [0.67, 0.715], [1.35, 0.43], 0.20, 0.125, 0.20, -0.016, 0.250],
];
const FWD_KEYS: Sec[] = FWD_ROWS.map(([s, crown, sh, base, sill, edge, ui, ut, di, dt, sideZ]) => {
  // under the glazing: the lid sits at the rail, the shoulder point is the rail's outer corner
  const under = Number.isNaN(crown);
  const top = under ? CAN_SILL(s) + 0.005 : crown;
  const shp: V2 = under ? [CAN_W(s) + 0.012, CAN_SILL(s) - 0.012] : sh;
  const side: V2 = [lowAt(s, 0), Number.isNaN(sideZ) ? lowAt(s, 1) : sideZ];
  return { s, top, sh: shp, base, sill, edge, lex: 1, ui, ut, di, dt, side, low: [lowAt(s, 2), lowAt(s, 3)], bot: lowAt(s, 4) };
});

const SECS: Sec[] = [
  // radome + gun bay, s 0-3.2: MDC LS 74-0171 forebody cells FS 127-186 (top-left block of the sheet) plus its
  // side and plan outlines ahead of FS 127 (2026-12-05; scratch fit nosefit2.py). Until then these followed
  // NASA TP-3478, which has the radome ~5 cm fatter and the chin 7-10 cm deeper.
  { s: 0.02, top: 0.030, sh: [0.020, 0.022], sill: [0.028, 0.008], edge: [0.030, 0.000], lex: 0, side: [0.028, -0.008], low: [0.020, -0.022], bot: -0.030 },
  { s: 0.25, top: 0.190, sh: [0.091, 0.164], sill: [0.143, 0.096], edge: [0.154, 0.034], lex: 0, side: [0.133, -0.041], low: [0.070, -0.102], bot: -0.119 },
  { s: 0.50, top: 0.276, sh: [0.130, 0.238], sill: [0.209, 0.135], edge: [0.225, 0.039], lex: 0, side: [0.194, -0.066], low: [0.101, -0.149], bot: -0.171 },
  { s: 0.80, top: 0.385, sh: [0.176, 0.333], sill: [0.281, 0.192], edge: [0.303, 0.063], lex: 0, side: [0.261, -0.080], low: [0.136, -0.193], bot: -0.223 },
  { s: 1.15, top: 0.489, sh: [0.216, 0.426], sill: [0.345, 0.253], edge: [0.372, 0.094], lex: 0, side: [0.321, -0.082], low: [0.167, -0.221], bot: -0.257 },
  { s: 1.50, top: 0.572, sh: [0.244, 0.500], sill: [0.390, 0.303], edge: [0.420, 0.124], lex: 0, side: [0.362, -0.076], low: [0.189, -0.233], bot: -0.275 },
  { s: 1.67, top: 0.623, sh: [0.252, 0.545], sill: [0.399, 0.336], edge: [0.428, 0.148], lex: 0, side: [0.371, -0.061], low: [0.262, -0.200], bot: -0.276 },
  { s: 2.06, top: 0.706, sh: [0.257, 0.632], sill: [0.405, 0.423], edge: [0.437, 0.221], lex: 0, side: [0.401, -0.014], low: [0.293, -0.180], bot: -0.281 },
  { s: 2.32, top: 0.766, sh: [0.256, 0.699], sill: [0.405, 0.493], edge: [0.441, 0.299], lex: 0, side: [0.420, 0.031], low: [0.322, -0.165], bot: -0.289 },
  { s: 2.55, top: 0.822, sh: [0.261, 0.752], sill: [0.412, 0.534], edge: [0.446, 0.329], lex: 0, side: [0.424, 0.052], low: [0.337, -0.150], bot: -0.285 },
  { s: 2.77, top: 0.866, sh: [0.267, 0.793], sill: [0.415, 0.565], edge: [0.450, 0.355], lex: 0, side: [0.433, 0.076], low: [0.340, -0.150], bot: -0.294 },
  // windscreen base, LEX apex just aft: sill/edge/side ride up the near-vertical gun-bay wall toward their LEX roles
  // (2026-12-11: edge held on the straight side-view LEX line, z 0.672 = the s 3.63-8.79 line extended; at 0.48 the
  // crease hooked down the gun-bay wall under the windscreen, where side_ground shows the LEX line running straight in)
  // at s 3.63 (keeps the vertex lines from folding diagonally across the side under the apex)
  { s: 3.17, top: 0.956, sh: [0.288, 0.859], sill: [0.425, 0.715], edge: [0.458, 0.672], lex: 0.0, side: [0.457, 0.420], low: [0.352, -0.150], bot: -0.298 },
  // s 3.6-8.8: MDC LS 74-0171 sections FS 204-407 (tools/refs/loft_sections.json, tools/topcontour.py). Up to
  // 2026-12-05 these were hand keys from TP-3478, and they had the LEX drooping 30-40 deg like a chine and the
  // canopy glass running down to the LEX. The sheet has: canopy rail at z 0.91-1.03 over the pilot (side view),
  // fuselage sides near vertical from the rail down to the LEX root at z 0.72-0.745, the LEX top flat out to
  // ~0.7 of its span then drooping to the edge (z 0.64 at s 3.6 falling to 0.39 at s 8.2), and behind the canopy
  // a flat-topped dorsal hump (z 1.31, shoulders at y 0.47) whose walls drop steeply onto the LEX.
  // Point roles here: top = lid (under the glass) or spine crown, sh = canopy rail / spine shoulder, base = lower
  // wall, sill = LEX root. ui/ut, di/dt place the near-edge LEX points (inset from the edge, rise above it).
  // The sheet is an early F-18A with an open LEX slot along the root; the C's slot is closed, so the LEX
  // underside is faired into the side (side z ~0.5).
  ...FWD_KEYS,
  { s: 9.4, top: 1.25, sh: [0.37, 1.13], base: [0.49, 0.75], sill: [0.80, 0.70], edge: [1.22, 0.55], lex: 1, ui: 0.20, ut: 0.11, di: 0.20, dt: 0.0, side: [0.62, 0.30], low: [0.45, -0.42], bot: -0.39 },   // keel between the intakes: LS 74-0171 FS 431 (-0.38)
  { s: 10.39, top: 1.18, sh: [0.24, 1.11], base: [0.40, 0.765], sill: [0.98, 0.705], edge: [1.095, 0.60], lex: 0.05, side: [0.80, 0.38], low: [0.32, -0.44], bot: -0.48 },
  { s: 11.07, top: 1.13, sh: [0.20, 1.07], base: [0.36, 0.80], sill: [0.975, 0.72], edge: [1.065, 0.60], lex: 0, side: [0.88, 0.39], low: [0.31, -0.42], bot: -0.46 },
  { s: 11.80, top: 1.04, sh: [0.16, 0.995], base: [0.30, 0.83], sill: [0.965, 0.745], edge: [1.05, 0.61], lex: 0, side: [0.92, 0.40], low: [0.30, -0.40], bot: -0.44 },
  { s: 12.00, top: 1.02, sh: [0.145, 0.975], base: [0.28, 0.842], sill: [0.90, 0.786], edge: [1.05, 0.58], lex: 0, side: [0.90, 0.35], low: [0.30, -0.40], bot: -0.44 },
  // holds the deck so the spline does not start the tuck below (and drag the deck into a dip) before s 12.06
  // (2026-12-06: deck at s 11.8-12.06 raised 1-2 cm to the sheet's FS 526-534 tops, 0.80-0.816: the loft sat under
  // the measured body it hands over to at s 12.06 and left a 1.5-2 cm transverse ledge there in the review renders)
  { s: 12.06, top: 1.008, sh: [0.14, 0.968], base: [0.28, 0.844], sill: [0.90, 0.788], edge: [1.05, 0.58], lex: 0, side: [0.88, 0.33], low: [0.30, -0.40], bot: -0.44 },
  // by s 12.2 the measured nacelle tops carry the deck (z 0.80-0.81, the sheet's FS 534-557); the loft tucks under
  { s: 12.20, top: 0.985, sh: [0.13, 0.96], base: [0.27, 0.812], sill: [0.50, 0.70], edge: [0.70, 0.52], lex: 0, side: [0.74, 0.10], low: [0.30, -0.38], bot: -0.44 },
  // from here the deck, sides and underside are the measured nacelle tables (LOFT_AFT): the loft keeps the
  // spine standing on that deck and tucks everything outboard of the spine base inside
  { s: 12.60, top: 0.94, sh: [0.11, 0.925], base: [0.24, 0.795], sill: [0.45, 0.62], edge: [0.60, 0.45], lex: 0, side: [0.60, 0.0], low: [0.30, -0.35], bot: -0.45 },
  { s: 13.19, top: 0.86, sh: [0.07, 0.85], base: [0.16, 0.775], sill: [0.35, 0.60], edge: [0.50, 0.40], lex: 0, side: [0.50, 0.0], low: [0.25, -0.30], bot: -0.40 },
  { s: 13.63, top: 0.80, sh: [0.04, 0.795], base: [0.11, 0.752], sill: [0.30, 0.60], edge: [0.45, 0.40], lex: 0, side: [0.45, 0.0], low: [0.20, -0.30], bot: -0.38 },
  // spine gone: the valley between the engine humps is in the nacelle tables; the loft stays just inside
  // (2026-12-05: the sheet's FS 607-633 show no centreline valley: the spine tapers into a low crown ~2 cm
  // proud of a flat deck and is gone into it by FS 625; these used to drop it 3-4 cm early, leaving a
  // teardrop tip standing in a dip)
  { s: 13.86, top: 0.772, sh: [0.045, 0.758], base: [0.10, 0.712], sill: [0.30, 0.55], edge: [0.40, 0.35], lex: 0, side: [0.40, 0.0], low: [0.20, -0.30], bot: -0.36 },
  { s: 14.06, top: 0.738, sh: [0.04, 0.727], base: [0.09, 0.692], sill: [0.29, 0.52], edge: [0.39, 0.33], lex: 0, side: [0.40, 0.0], low: [0.20, -0.30], bot: -0.35 },
  { s: 14.27, top: 0.69, sh: [0.045, 0.684], base: [0.11, 0.648], sill: [0.285, 0.51], edge: [0.385, 0.325], lex: 0, side: [0.40, 0.0], low: [0.20, -0.30], bot: -0.345 },
  { s: 14.53, top: 0.632, sh: [0.05, 0.626], base: [0.12, 0.595], sill: [0.28, 0.50], edge: [0.38, 0.32], lex: 0, side: [0.40, 0.0], low: [0.20, -0.30], bot: -0.34 },
  { s: 14.85, top: 0.565, sh: [0.05, 0.56], base: [0.11, 0.535], sill: [0.25, 0.45], edge: [0.35, 0.30], lex: 0, side: [0.36, 0.0], low: [0.18, -0.28], bot: -0.33 },
  { s: 15.14, top: 0.518, sh: [0.05, 0.51], base: [0.10, 0.48], sill: [0.18, 0.40], edge: [0.25, 0.25], lex: 0, side: [0.25, 0.0], low: [0.15, -0.20], bot: -0.27 },
  // (FS 633-657: the nacelle tables carry the trough, which matches the sheet; the fairing keys sit 1-1.5 cm
  // under it, as coincident skins there crinkled)
  // aft of FS 657 the two nacelles separate (round, touching at the plane of symmetry); between them the
  // centre fairing the sheet draws as a wedge on top and a keel line below
  // (2026-12-05: these used to stand 5-25 cm above the nacelle trough as a thin blade between the stabs; the
  // PD Navy rear-high photo 130613-N-LP801-152 shows a smooth U trough there, so they now sit just inside it)
  { s: 15.32, top: 0.475, sh: [0.03, 0.47], base: [0.06, 0.45], sill: [0.10, 0.38], edge: [0.12, 0.25], lex: 0, side: [0.11, 0.0], low: [0.10, -0.18], bot: -0.24 },
  { s: 15.51, top: 0.37, sh: [0.03, 0.365], base: [0.05, 0.35], sill: [0.08, 0.30], edge: [0.10, 0.20], lex: 0, side: [0.10, 0.02], low: [0.08, -0.12], bot: -0.18 },
  { s: 15.735, top: 0.29, sh: [0.025, 0.285], base: [0.04, 0.275], sill: [0.06, 0.25], edge: [0.07, 0.18], lex: 0, side: [0.07, 0.06], low: [0.06, -0.05], bot: -0.10 },
  // aft of the nozzle joint the fairing tapers to a point between the nozzles (gone by s 16.3)
  { s: 16.0, top: 0.23, sh: [0.02, 0.225], base: [0.03, 0.22], sill: [0.04, 0.20], edge: [0.045, 0.16], lex: 0, side: [0.04, 0.10], low: [0.03, 0.04], bot: 0.02 },
  { s: 16.2, top: 0.17, sh: [0.006, 0.168], base: [0.008, 0.165], sill: [0.01, 0.16], edge: [0.012, 0.15], lex: 0, side: [0.01, 0.14], low: [0.006, 0.13], bot: 0.12 },
];
// Fair the radome / gun-bay keys (s < 2.9): each coordinate track is replaced by its least-squares fit to
// a*sqrt(s) + b*s + c*s^2 + d*s^3 (zero at the tip, round-nosed). The measured keys scatter +-0.5-1 cm station to
// station (sheet reading noise); interpolated exactly, that scatter showed as ripples ("contour lines") on the
// radome and put an inflection in the top line that made the tip look drooped. Fit residuals are < 1.2 cm except
// the chin corner at s 1.5-1.7 (2-3 cm). The s 0.02 key becomes the fit too.
{
  const nose = SECS.filter((q) => q.s < 2.9);
  const fitSet = nose.filter((q) => q.s > 0.1);
  const basis = (s: number) => [Math.sqrt(s), s, s * s, s * s * s];
  const fit = (get: (q: Sec) => number) => {
    const A = [0, 1, 2, 3].map(() => [0, 0, 0, 0]), b = [0, 0, 0, 0];
    for (const q of fitSet) { const f = basis(q.s), v = get(q); for (let i = 0; i < 4; i++) { b[i] += f[i] * v; for (let j = 0; j < 4; j++) A[i][j] += f[i] * f[j]; } }
    for (let i = 0; i < 4; i++) for (let r = i + 1; r < 4; r++) { const f = A[r][i] / A[i][i]; for (let c = i; c < 4; c++) A[r][c] -= f * A[i][c]; b[r] -= f * b[i]; }
    const x = [0, 0, 0, 0];
    for (let i = 3; i >= 0; i--) { let t = b[i]; for (let c = i + 1; c < 4; c++) t -= A[i][c] * x[c]; x[i] = t / A[i][i]; }
    return (s: number) => basis(s).reduce((a, v, i) => a + v * x[i], 0);
  };
  const tracks: [(q: Sec) => number, (q: Sec, v: number) => void][] = [
    [(q) => q.top, (q, v) => (q.top = v)], [(q) => q.bot, (q, v) => (q.bot = v)],
    ...(["sh", "sill", "edge", "side", "low"] as const).flatMap((k) => [0, 1].map((c) =>
      [(q: Sec) => q[k][c], (q: Sec, v: number) => { q[k] = [...q[k]] as V2; q[k][c] = v; }] as [(q: Sec) => number, (q: Sec, v: number) => void])),
  ];
  for (const [get, set] of tracks) { const f = fit(get); for (const q of nose) set(q, f(q.s)); }
}
// stations without a spine: base on their own shoulder-to-sill curve
for (const q of SECS) if (!q.base) {
  const d = splineDense([[0, q.top], q.sh, q.sill, q.edge, q.side, q.low, [0, q.bot]]);
  q.base = resampleArc(d.slice(24, 49), 3)[1];
}

/** Aft nacelles (right; mirrored): the measured LS 74-0171 sections FS 557.5..671.9 (LOFT_AFT, polar about a
 *  centre inside each half section, LOFT_NA rays from the top turning outboard; rays through the plane of
 *  symmetry run 1.5 cm past it), closing on the round nozzle connect ring. Smooth (Hermite) along s. */
const NOZ_K = 1.026;                                         // TP-1638 Fig. 6 radial scale (nozzle profile below)
const NOZ_YC = 0.475, NOZ_ZC = 0.195, NOZ_R = 0.463 * NOZ_K; // LS 74-0171 plan + side views: axis y 0.475, z 0.195
const smooth01 = (x: number) => { const u = clamp(x, 0, 1); return u * u * (3 - 2 * u); };
// fuselage loft span resolution: top>sh>base>sill>LEX up>edge>LEX under>side>low>keel (56)
const SPAN_SEGS = [5, 5, 6, 8, 5, 5, 6, 8, 8];
const NACELLE_END = 15.735;
// how far the deck crest ahead of FS 557.5 lies below that station's top (LS 74-0171 FS 497-557, y 0.45-0.65)
const DECK_K = [11.0, 11.35, 11.6, 11.8, 12.0, 12.2, 12.4, 12.6];
const DECK_D = [0.046, 0.032, 0.022, 0.014, 0.006, 0.0015, 0.0, 0.0];                                  // nozzle connect station
const AFT_KEYS = [...LOFT_AFT.map((r) => r[0]), NACELLE_END];
/** The measured aft-body rings, faired: each ring's radii smoothed around it (Gaussian, sigma 1.5 rays = 5.6 deg)
 *  and every ray, and the ring centres, low-passed along s like the loft keys (whittaker, FAIR_LAM). The traced
 *  radii scatter 0.5-1.5 cm ray to ray and station to station (sheet line weight); meshed raw (until 2026-12-06)
 *  that was the marbling over the engine humps and the trough in the zebra view. The round nozzle connect ring at
 *  NACELLE_END is held exactly (smoothing fades out over its last 0.15 m). */
let NAC: { s0: number; h: number; yc: Float64Array; zc: Float64Array; r: Float64Array[] } | null = null;
function nacTables() {
  const rings = AFT_KEYS.map((_, j) => {
    if (j === LOFT_AFT.length) return { yc: NOZ_YC, zc: NOZ_ZC, r: new Array(LOFT_NA).fill(NOZ_R) as number[] };
    const [s0, yc, zc, R] = LOFT_AFT[j];
    // FS 607 (s 13.86): the extractor's centreline ray caught the end of the dorsal spine (z 0.80 at y 0)
    // where the stations either side have the valley at 0.72-0.75; interpolated along s that one ray made a
    // 7 cm knot in the trough. Rays landing on the plane of symmetry aft of the spine stop at the valley.
    const fixed = R.map((ri, i) => {
      const a0 = i / LOFT_NA * Math.PI * 2, y = yc + Math.sin(a0) * ri, z = zc + Math.cos(a0) * ri;
      return s0 > 13.7 && y < 0.03 && z > 0.725 ? (0.725 - zc) / Math.cos(a0) : ri;
    });
    const sig = 1.5, r = fixed.map((_, i) => {
      let a = 0, w = 0;
      for (let d = -4; d <= 4; d++) { const g = Math.exp(-0.5 * (d / sig) ** 2); a += g * fixed[(i + d + LOFT_NA) % LOFT_NA]; w += g; }
      return a / w;
    });
    return { yc, zc, r };
  });
  const h = 0.01, s0 = AFT_KEYS[0], n = Math.round((NACELLE_END - s0) / h) + 1;
  const lam = (i: number) => FAIR_LAM * (1 - smooth01((s0 + i * h - (NACELLE_END - 0.2)) / 0.15));
  const along = (vals: number[]) => Float64Array.from(whittaker(Array.from({ length: n }, (_, i) => keyed(AFT_KEYS, vals, Math.min(NACELLE_END, s0 + i * h))), lam));
  return {
    s0, h, yc: along(rings.map((q) => q.yc)), zc: along(rings.map((q) => q.zc)),
    r: Array.from({ length: LOFT_NA }, (_, i) => along(rings.map((q) => q.r[i]))),
  };
}
function loftNacelle(s: number, k: number, n: number, inset = 0): V2 {
  if (!NAC) NAC = nacTables();
  const u = k / n * LOFT_NA, i0 = Math.floor(u) % LOFT_NA, i1 = (i0 + 1) % LOFT_NA, f = u - Math.floor(u);
  const a = k / n * Math.PI * 2;
  const t = (clamp(s, NAC.s0, NACELLE_END) - NAC.s0) / NAC.h, j = Math.min(NAC.yc.length - 2, Math.floor(t)), g = t - j;
  const at = (A: Float64Array) => A[j] + (A[j + 1] - A[j]) * g;
  const yc = at(NAC.yc), zc = at(NAC.zc), r = lerp(at(NAC.r[i0]), at(NAC.r[i1]), f);
  // inset: pulls the upper half in (used while the fuselage loft's deck still covers it)
  const ri = r - inset * clamp((Math.cos(a) + 0.2) / 0.6, 0, 1);
  return [yc + Math.sin(a) * ri, zc + Math.cos(a) * ri];
}

/** Vertical tail (one side; mirrored). Canted 20 deg out (LS 74-0171 front view: 19.6-20.5 deg). Root on the
 *  outboard edge of the deck at y 0.98, z 0.645 (the deck there is z 0.67-0.73 along the root chord, so the
 *  root sits just inside it); LE and TE lines and the tip (z 2.84, y 1.78) as before. Shared with the markings. */
export const FIN = { root: [11.827, 0.98, 0.645] as V3, H: 2.3359, leTip: 13.78, cRoot: 2.781, cTip: 1.30, cant: 20 };

// ---------------------------------------------------------------- loft fairing
/** Whittaker smoother on a uniform grid: minimise sum (z - y)^2 + sum lam_i (second difference of z)_i^2.
 *  (I + D' L D) z = y is pentadiagonal SPD: banded Cholesky. Response ~ 1 / (1 + lam (w h)^4). */
export function whittaker(y: number[], lam: (i: number) => number): number[] {
  const n = y.length;
  // A stored as bands A[i][0..2] = A(i, i), A(i, i+1), A(i, i+2)
  const A = y.map(() => [1, 0, 0]);
  for (let r = 0; r + 2 < n; r++) {   // D row r: z[r] - 2 z[r+1] + z[r+2]
    const l = lam(r + 1), c = [1, -2, 1];
    for (let a = 0; a < 3; a++) for (let b = a; b < 3; b++) A[r + a][b - a] += l * c[a] * c[b];
  }
  // Cholesky A = L L' (bandwidth 2), L stored as L[i][k] = L(i, i-k)
  const L = y.map(() => [0, 0, 0]);
  for (let i = 0; i < n; i++) {
    for (let k = 2; k >= 1; k--) {
      const j = i - k; if (j < 0) continue;
      let v = A[j][k];
      for (let m = 1; m <= 2; m++) { const t = j - m; if (t >= 0 && i - t <= 2) v -= L[i][i - t] * L[j][m]; }
      L[i][k] = v / L[j][0];
    }
    let d = A[i][0];
    for (let k = 1; k <= 2; k++) if (i - k >= 0) d -= L[i][k] * L[i][k];
    L[i][0] = Math.sqrt(d);
  }
  const z = y.slice();
  for (let i = 0; i < n; i++) { let v = z[i]; for (let k = 1; k <= 2; k++) if (i - k >= 0) v -= L[i][k] * z[i - k]; z[i] = v / L[i][0]; }
  for (let i = n - 1; i >= 0; i--) { let v = z[i]; for (let k = 1; k <= 2; k++) if (i + k < n) v -= L[i + k][k] * z[i + k]; z[i] = v / L[i][0]; }
  return z;
}

// The key tracks are interpolated (Catmull-Rom across unevenly spaced, hand-read stations), then low-passed
// along s: waviness ~1 m and shorter goes (1 m keeps ~1/3, 0.7 m ~1/10), shapes of 2 m and longer stay (>= 88%).
// Until 2026-12-06 the raw interpolation was meshed directly: station-to-station reading noise and spline
// overshoot between keys showed as the marbled islands in the zebra view over the LEX, spine and canopy sides.
// Left alone: the faired nose tip (s < 0.4), the lex on/off value, and the deck tuck aft of s 11.9 for the
// tracks that dive under the nacelles (all but the spine's top/shoulder/base, which stay visible to s 15.2).
const FAIR_H = 0.01, FAIR_S0 = 0.02, FAIR_S1 = 16.2;
export let FAIR_LAM = Number((globalThis as any).process?.env?.FAIR_LAM ?? 1.4e5);
const TRACK_GET: Record<string, (q: Sec) => number> = {
  top: (q) => q.top, bot: (q) => q.bot,
  shy: (q) => q.sh[0], shz: (q) => q.sh[1], basey: (q) => q.base![0], basez: (q) => q.base![1],
  silly: (q) => q.sill[0], sillz: (q) => q.sill[1], edgey: (q) => q.edge[0], edgez: (q) => q.edge[1],
  sidey: (q) => q.side[0], sidez: (q) => q.side[1], lowy: (q) => q.low[0], lowz: (q) => q.low[1],
  lex: (q) => q.lex, ui: (q) => q.ui ?? 0.28 * q.lex, ut: (q) => q.ut ?? 0.035 * q.lex, di: (q) => q.di ?? 0.28 * q.lex, dt: (q) => q.dt ?? -0.0315 * q.lex,
};
const SPINE_TRACKS = new Set(["top", "shy", "shz", "basey", "basez"]);
const CANOPY_TRACKS = new Set(["top", "shy", "shz"]);
let TRACKS: Record<string, Float64Array> | null = null;
/** max |faired - raw| per track over the visible range (cm), for the record */
export const FAIR_DEV: Record<string, number> = {};
function fairTracks() {
  const k = SECS.map((q) => q.s), n = Math.round((FAIR_S1 - FAIR_S0) / FAIR_H) + 1;
  const out: Record<string, Float64Array> = {};
  for (const [name, g] of Object.entries(TRACK_GET)) {
    const vals = SECS.map(g);
    const raw = Array.from({ length: n }, (_, i) => keyed(k, vals, FAIR_S0 + i * FAIR_H));
    if (name === "lex") { out[name] = Float64Array.from(raw); continue; }
    const end = SPINE_TRACKS.has(name) ? 15.2 : 11.9;
    const lam = (i: number) => {
      const s = FAIR_S0 + i * FAIR_H;
      // under the glazing the lid and rail are the canopy's own (smooth) curves: the glass sits on them exactly
      const pit = CANOPY_TRACKS.has(name) ? 1 - smooth01((s - 3.1) / 0.1) * (1 - smooth01((s - 6.9) / 0.1)) : 1;
      return FAIR_LAM * pit * smooth01((s - 0.4) / 0.4) * (1 - smooth01((s - end) / 0.15));
    };
    const z = whittaker(raw, lam);
    let dev = 0;
    for (let i = 0; i < n; i++) dev = Math.max(dev, Math.abs(z[i] - raw[i]));
    FAIR_DEV[name] = Math.round(dev * 1000) / 10;
    out[name] = Float64Array.from(z);
  }
  return out;
}
function track(name: string, s: number) {
  if (!TRACKS) TRACKS = fairTracks();
  const t = TRACKS[name], u = (clamp(s, FAIR_S0, FAIR_S1) - FAIR_S0) / FAIR_H, i = Math.min(t.length - 2, Math.floor(u)), f = u - i;
  return t[i] + (t[i + 1] - t[i]) * f;
}

/** polyline with corner k rounded to radius r[k] (0: kept sharp): tangent arcs, 12 points each */
function roundPoly(P: V2[], r: number[]): V2[] {
  const out: V2[] = [];
  for (let k = 0; k < P.length; k++) {
    if (!r[k] || k === 0 || k === P.length - 1) { out.push(P[k]); continue; }
    const V = P[k];
    const walk = (dir: number, dist: number) => { let j = k, acc = 0; while (j + dir >= 0 && j + dir < P.length && acc < dist) { acc += Math.hypot(P[j + dir][0] - P[j][0], P[j + dir][1] - P[j][1]); j += dir; } return j; };
    // directions: to the immediate neighbours for a sparse corner, to the points ~3 cm out along a dense polyline
    const ka0 = walk(-1, 0.03), kb0 = walk(1, 0.03);
    const a = [P[ka0][0] - V[0], P[ka0][1] - V[1]], b = [P[kb0][0] - V[0], P[kb0][1] - V[1]];
    const la = Math.hypot(a[0], a[1]), lb = Math.hypot(b[0], b[1]);
    if (la < 1e-6 || lb < 1e-6) { out.push(V); continue; }
    const u = [a[0] / la, a[1] / la], v = [b[0] / lb, b[1] / lb];
    const th = Math.acos(clamp(u[0] * v[0] + u[1] * v[1], -1, 1)) / 2;
    if (th > 1.52 || th < 0.02) { out.push(V); continue; }
    let d = r[k] / Math.tan(th);
    if (k - ka0 <= 1) d = Math.min(d, 0.45 * la);
    if (kb0 - k <= 1) d = Math.min(d, 0.45 * lb);
    const A: V2 = [V[0] + u[0] * d, V[1] + u[1] * d], Bp: V2 = [V[0] + v[0] * d, V[1] + v[1] * d];
    const bl = Math.hypot(u[0] + v[0], u[1] + v[1]) || 1, rr = d * Math.tan(th);
    const C: V2 = [V[0] + (u[0] + v[0]) / bl * rr / Math.sin(th), V[1] + (u[1] + v[1]) / bl * rr / Math.sin(th)];
    const a0 = Math.atan2(A[1] - C[1], A[0] - C[0]), a1 = Math.atan2(Bp[1] - C[1], Bp[0] - C[0]);
    const da = Math.atan2(Math.sin(a1 - a0), Math.cos(a1 - a0));
    // drop the points the arc replaces (dense input), then the arc
    while (out.length > 1 && Math.hypot(out[out.length - 1][0] - V[0], out[out.length - 1][1] - V[1]) < d) out.pop();
    for (let j = 0; j <= 12; j++) { const an = a0 + da * j / 12; out.push([C[0] + rr * Math.cos(an), C[1] + rr * Math.sin(an)]); }
    // skip ahead past the tangent point on the far side
    const rest = P.slice(k + 1).filter((p) => Math.hypot(p[0] - V[0], p[1] - V[1]) >= d * 0.999);
    const skip = P.length - (k + 1) - rest.length;
    for (let j = 0; j < skip; j++) r = r.slice(), r.splice(k + 1, 1);
    P = [...P.slice(0, k + 1), ...rest];
  }
  return out;
}

/** LEX nose blade (s BLADE_S0-BLADE_S1): a separate solid. Ahead of BLADE_JOIN the fuselage loft carries no LEX at all
 *  (a plain wall from the sill down to the side point); the blade, built from the full LEX section, comes to a point
 *  at the apex and is fused into the body by the skin composite (smooth union). Aft of BLADE_JOIN the loft's own LEX
 *  grows back inside the blade, and from BLADE_S1 - 0.1 the two are the same surface. 2026-12-11: with the blade part
 *  of the loft sections, its first 0.4 m was a blend of body and LEX shapes (a rounded knob at s 3.4, a dimple over
 *  it, the crease hooking down into the nose). */
export const BLADE_S0 = 3.10, BLADE_S1 = 5.0, BLADE_JOIN = 4.45;
export function secPoints(s: number, full = false): SecPts {
  const f = (name: string) => track(name, s);
  const top = f("top"), bot = f("bot");
  const sh: V2 = [f("shy"), f("shz")];
  const base: V2 = [f("basey"), f("basez")];
  const sill: V2 = [f("silly"), f("sillz")];
  const edge: V2 = [f("edgey"), f("edgez")];
  const side: V2 = [f("sidey"), f("sidez")];
  const low: V2 = [f("lowy"), f("lowz")];
  const lex = clamp(f("lex"), 0, 1);
  // LEX: thin plate near the edge (8 cm thick at 0.25 m in), blending to a round side when lex -> 0
  // the point count never changes (fixed vertex columns in the loft): with no LEX, up/dn sit just either
  // side of the edge point on the round side
  const ui = f("ui"), ut = f("ut"), di = f("di"), dt = f("dt");
  // the near-edge points move from the round side onto the LEX plate as the LEX grows (apex, s 3.2-3.6) and back
  // as it runs out into the wing root (s 9.4-11.1). Until 2026-12-06 that happened in the first/last 10% of lex
  // (about 2 cm of s at the apex): every vertex column there jumped at once, a crease ring in zebra.
  // Apex (s 3.17-4.4), 2026-12-11: the blade starts as a sharp crease straight off the side wall and grows. With the
  // plate switching on over the whole 3.17-3.63 lex ramp, the edge point already stood 3-6 cm proud while up/dn
  // still sat on the round side: a rounded knob at s ~3.4 with a dimple above it. Here the plate is on within
  // 12 cm of the apex and its near-edge points are held inside the blade's own span (half of it), so a short
  // blade is a thin one.
  const apex = s > 3.0 && s < 4.4;  // (edge line / tangential outset below)
  // The faired edge/sill z tracks also sagged toward the low nose keys ahead of s 3.6 (edge 0.622 at the apex key's
  // 0.672, 0.648 at 3.25 with the blade already 2 cm proud): the crease hooked down into the point in side views.
  // From just ahead of the apex the edge rides the straight s 3.63-8.79 LEX line, the sill at least 3 cm above it.
  if (apex) {
    const line = 0.655 + (s - 3.63) * ((0.43 - 0.655) / (8.79 - 3.63));
    const k2 = smooth01((s - 2.95) / 0.3) * (1 - smooth01((s - 3.9) / 0.4));
    edge[1] = lerp(edge[1], Math.max(edge[1], line), k2);
    sill[1] = lerp(sill[1], Math.max(sill[1], edge[1] + 0.03), k2);
    // in plan the blade leaves the wall tangentially: its outset over the wall (the sill-side chord at the edge's
    // height) eases in from zero over s 3.10-3.45 instead of standing 1 cm proud at the apex key
    const tz = clamp((edge[1] - side[1]) / Math.max(sill[1] - side[1], 1e-6), 0, 1);
    const wallY = lerp(side[0], sill[0], tz);
    const p = smooth01((s - 3.10) / 0.35);
    edge[0] = wallY + Math.max(0, edge[0] - wallY) * p;
  }
  // the loft's own LEX is retracted (edge on the wall, no plate) ahead of BLADE_JOIN, back to full by BLADE_S1 - 0.1
  const ret = full ? 0 : 1 - smooth01((s - BLADE_JOIN) / (BLADE_S1 - 0.1 - BLADE_JOIN));
  if (ret > 0) {
    const tz = clamp((edge[1] - side[1]) / Math.max(sill[1] - side[1], 1e-6), 0, 1);
    const wallY = lerp(side[0], sill[0], tz);
    edge[0] = wallY + Math.max(0, edge[0] - wallY) * (1 - ret);
  }
  const wl = apex || s < BLADE_S1 ? Math.max(smooth01(lex), smooth01((s - 3.17) / 0.12)) : smooth01(lex);
  const w = wl * (1 - ret);
  let uiE = ui, utE = ut, diE = di, dtE = dt;
  if (s > 3.0 && s < BLADE_S1) {
    const span = Math.max(0, edge[0] - side[0]);
    const ku = Math.min(1, (0.5 * span) / Math.max(ui, 1e-6)), kd = Math.min(1, (0.5 * span) / Math.max(di, 1e-6));
    uiE = ui * ku; utE = ut * ku; diE = di * kd; dtE = dt * kd;
  }
  const mix2 = (a: V2, b: V2, t: number): V2 => [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t];
  const up = mix2(mix2(edge, sill, 0.15), [edge[0] - uiE, edge[1] + utE], w);
  const dn = mix2(mix2(edge, side, 0.15), [edge[0] - diE, edge[1] + dtE], w);
  const out: SecPts = [[0, top], sh, base, sill, up, edge, dn, side, low, [0, bot]];
  // radome (s < 2): the sheet has side and plan outlines here but no section cells (those start at FS 127,
  // s 1.67), so the section shape was whatever the ten control points made of it: a shoulder ridge and flat
  // flanks that showed as lines along the nose side. Ahead of s 1.4 the points sit on a smooth egg through the
  // measured top, keel and widest point (elliptical above and below it), blending to the keyed shape by s 2.0.
  const eggW = 1 - smooth01((s - 1.4) / 0.6);
  if (eggW > 0) {
    const W = Math.max(...out.map((q) => q[0])), zw = edge[1];
    const Hu = top - zw, Hl = zw - bot;
    for (let k = 1; k <= 8; k++) {
      const [y, z] = out[k], dz = z - zw, phi = Math.atan2(dz, Math.max(y, 1e-6));
      const H = dz >= 0 ? Hu : Hl, c = Math.cos(phi), sn = Math.sin(phi);
      const r = 1 / Math.sqrt((c / W) ** 2 + (sn / H) ** 2);
      out[k] = [lerp(y, r * c, eggW), lerp(z, zw + r * sn, eggW)];
    }
  }
  // crown: the mirrored shoulder is the spline's neighbour across the centreline, so the section crosses y = 0
  // level. With the end point doubled (as until 2026-12-06) every section met the centreline 15-18 deg down:
  // a 30+ deg ridge along the whole top, which lit as a hard line from the radome to the tails.
  out.head = [-out[1][0], out[1][1]];
  // forebody keel: mirror the chin point across the centreline so the keel is round (level tangent) rather than a
  // shallow V; lets `low` sit at the foot of the near-vertical wall (LS 74-0171 FS 127-383). Fades out before the
  // intakes so the aft body keeps the shape it was fitted with.
  const wk = clamp((9.0 - s) / 0.4, 0, 1);
  if (wk > 0) out.tail = [-low[0] * wk, low[1] * wk + bot * (1 - wk)];
  return out;
}

/** height of the fuselage loft's upper surface at (s, y) (LEX top outboard of the root) */
function lexTopZ(s: number, y: number) {
  const pts = spline2(secPoints(s), 400);
  let best = -1;
  for (let k = 1; k < pts.length; k++) {
    const [a, b] = [pts[k - 1], pts[k]];
    if ((a[0] - y) * (b[0] - y) <= 0 && a[0] !== b[0]) best = Math.max(best, a[1] + (b[1] - a[1]) * (y - a[0]) / (b[0] - a[0]));
  }
  return best;
}

/** Landing-gear retraction (radians about each part's axis; L twist is the mirror, -mainTwist). */
// main: tools/gearfit/solve_bay.ts (2026-12-11) - stowed inside the wheel bay (the earlier whole-nacelle fit put the
// wheel up in the duct space, inboard of the bay, so the gear did not go into its doors)
export const GEAR_KIN = { noseRetract: -97 * Math.PI / 180, mainRetract: 94.25 * Math.PI / 180, mainTwist: -136.38 * Math.PI / 180 };
/** Landing-gear layout, model frame, static stance on the LS 74-0171 ground line (z -1.61); see the gear block.
 *  main.axis/mainRetract/mainTwist come from tools/gearfit/solve_main.ts (right side; the left is the mirror). */
export const GEAR_GEOM = {
  nose: { piv: [5.44, 0, 0.02] as V3, axle: [5.556, 0, -1.32] as V3, r: 0.29, w: 0.17, wheelY: 0.125,
    brace: [6.75, 0, -0.22] as V3, bay: [3.62, 5.30, 6.85, 0.25] },
  main: { top: [10.74, 0.90, -0.58] as V3, foot: [10.983, 1.05, -1.14] as V3, axle: [10.983, 1.555, -1.215] as V3,
    r: 0.39, w: 0.29, axis: [-0.8357, -0.5112, 0.2006] as V3, brace: [10.80, 0.82, -0.50] as V3, jack: [10.62, 1.0, -0.30] as V3,
    well: [10.55, 11.17, 12.30, 0.32, 1.21, 0.92, 10.95] },   // s0, door split, s1, y0, y1, |y| inboard/outboard split, s of the outboard split
};
/** oleo extension below the static stance (m along the strut) when the wheels are unloaded */
export const GEAR_EXT = { nose: 0.145, main: 0.13 };   // = static compression at 16 t (sim settle)
/** Wheel bays cut into the master skin (tools/blender/skin/master.py, 2026-12-11). Opening = skin inside
 *  s0..s1, y0..y1 and below zGate (model frame; main bays mirrored to the left). The cut-out skin becomes the doors
 *  (split at each door's s range and, for the nose bay, at y 0), the rim is walled up to the roof and the interior
 *  structure comes from the procedural build (bayStructure). Doors hinge on hingeY at the skin.
 *  Main: the solved retraction crosses the skin at y 0.74..1.25 and the lower corner of the nacelle wall (zGate
 *  -0.32); the intake duct sits above until s 10.75 (bottom z -0.17), so the roof is at -0.22.
 *  Nose: under the cockpit, between the belly chines; roof 0.08 under the cockpit tub. */
export const BAYS = [
  // main (2026-12-11): widened inboard to 0.32 so the 0.78 m tyre fits, aft to 12.30 over the stowed wheel; deep aft
  // of s 10.85 (roof +0.20, inside the empty nacelle) because the 0.5 m axle beam puts the leg foot above the wheel
  // when it lies near flat; forward of that the roof stays under the intake duct (roofFwd)
  { name: "main", mirror: true, s0: 10.55, s1: 12.30, y0: 0.32, y1: 1.25, zGate: -0.32, roof: 0.20, roofFwd: -0.22, roofStep: 10.85,
    // doors (2026-12-11 pm): the sheet's front view and front_ground draw the inboard doors hanging ~0.6 m under the
    // nacelle (curved panels beside the nose gear); the full-width 0.93 m doors reached almost to the ground. The
    // opening is split at |y| 0.92: inboard doors 0.6 m wide, hinged inboard, open with the gear down (fore and aft,
    // as the sheet's side view draws them); outboard strip hinged on the side wall - a small door at the leg, brace
    // and jack (open with the gear down) and the aft one, clear of the leg, which closes once the gear is down.
    // Faces take the first door whose s range and |y| range (y0/y1, optional) hold them.
    doors: [{ part: "mainDoorS", s0: 10.55, s1: 10.95, hingeY: 1.25, y0: 0.92 }, { part: "mainDoorO", s0: 10.95, s1: 12.30, hingeY: 1.25, y0: 0.92 },
      { part: "mainDoor", s0: 10.55, s1: 11.17, hingeY: 0.32, y1: 0.92 }, { part: "mainDoorA", s0: 11.17, s1: 12.30, hingeY: 0.32, y1: 0.92 }] },
  { name: "nose", mirror: false, s0: 3.62, s1: 6.85, y0: -0.25, y1: 0.25, zGate: -0.12, roof: 0.08,
    doors: [{ part: "noseDoor", s0: 3.62, s1: 5.30, hingeY: 0.25 }, { part: "noseDoorA", s0: 5.30, s1: 6.85, hingeY: 0.25 }] },
];
/** Gear linkages solved at run time (body frame): "fold" = two-link brace Q-K-P that folds toward hint as the
 *  leg point P moves; "jack" = telescoping cylinder at Q and rod at P aimed at each other. */
export interface LinkDef { kind: "fold" | "jack"; a: number; b: number; leg: number; Q: V3; P0: V3; K0?: V3; hint?: V3; qPart?: number }   // qPart: Q rides on that part (torque links), else fixed to the airframe
/** frames, longerons, plumbing and boxes inside the wheel bays (part 0), from the BAYS table */
function bayStructure(B: Builder) {
  const W = { part: 0, mat: MAT.bay }, MET = { part: 0, mat: MAT.metal }, HYD = MAT.dark;
  const [v0, i0] = B.mark();
  {   // main bay, right side (mirrored): shallow forward of roofStep (under the intake duct), deep aft of it
    const b = BAYS[0] as typeof BAYS[0] & { roofFwd: number; roofStep: number }, r = b.roof, yi = b.y0 + 0.05, yo = 1.06;
    const s0 = b.roofStep;
    for (let s = s0 + 0.12; s < b.s1 - 0.08; s += 0.24) {        // frames: a web hanging 6 cm with a flange
      box(B, [s, (yi + yo) / 2, r - 0.03], [0.006, (yo - yi) / 2, 0.03], W);
      box(B, [s, (yi + yo) / 2, r - 0.062], [0.022, (yo - yi) / 2, 0.004], W);
    }
    box(B, [(s0 + b.s1) / 2, 0.87, r - 0.02], [(b.s1 - s0) / 2 - 0.06, 0.02, 0.02], W);   // keel longeron
    // hydraulic and brake runs along the roof between the frames (steel, a dark one, a white one)
    for (const [y, z, rr, m] of [[0.40, 0.075, 0.009, MAT.metal], [0.425, 0.08, 0.007, HYD], [1.0, 0.07, 0.008, MAT.metal], [1.025, 0.09, 0.011, MAT.strut]] as [number, number, number, number][])
      line(B, [[s0 + 0.04, y, r - 0.02], [s0 + 0.1, y, r - z], [b.s1 - 0.14, y, r - z], [b.s1 - 0.08, y + 0.02, r - 0.02]], rr, 0, m);
    // forward (shallow) section: accumulator bottle and a valve block under the duct, ahead of the trunnion
    const rf = b.roofFwd;
    rod(B, [b.s0 + 0.03, 0.50, rf - 0.07], [s0 - 0.03, 0.50, rf - 0.07], 0.045, W, 14);
    box(B, [b.s0 + 0.15, 1.0, rf - 0.06], [0.06, 0.04, 0.05], MET);
    box(B, [b.s0 + 0.15, 1.0, rf - 0.115], [0.035, 0.025, 0.01], { part: 0, mat: MAT.dark });
    // uplock hook on the roof over the stowed wheel, kept shallow so the tilted tyre clears it
    // (box top 5 mm into the roof: it floated 1 cm under it, audit 2026-12-11)
    box(B, [b.s1 - 0.12, 0.85, r - 0.035], [0.05, 0.035, 0.04], W);
    linkPlate(B, [b.s1 - 0.12, 0.85, r - 0.07], [b.s1 - 0.08, 0.85, r - 0.11], 0.025, 0.01, [0, 1, 0], W);
  }
  B.mirror(v0, i0);
  {   // nose bay (centreline)
    const b = BAYS[1], r = b.roof, h = 0.21;
    for (let s = b.s0 + 0.2; s < b.s1 - 0.1; s += 0.32) {
      box(B, [s, 0, r - 0.035], [0.006, h, 0.035], W);
      box(B, [s, 0, r - 0.072], [0.022, h, 0.004], W);
    }
    for (const y of [-0.12, 0.12]) box(B, [(b.s0 + b.s1) / 2, y, r - 0.02], [(b.s1 - b.s0) / 2 - 0.08, 0.015, 0.02], W);
    for (const [y, rr, m] of [[0.17, 0.008, MAT.metal], [0.19, 0.007, HYD], [-0.17, 0.009, MAT.metal], [-0.19, 0.011, MAT.strut]] as [number, number, number][])
      line(B, [[b.s0 + 0.15, y, r - 0.02], [b.s0 + 0.22, y, r - 0.08], [b.s1 - 0.2, y, r - 0.08], [b.s1 - 0.12, y, r - 0.02]], rr, 0, m);
    // steering / hydraulic module and uplock forward, over the stowed wheels
    box(B, [b.s0 + 0.35, 0.12, r - 0.08], [0.08, 0.05, 0.06], MET);
    box(B, [b.s0 + 0.35, -0.12, r - 0.08], [0.06, 0.05, 0.06], W);
    linkPlate(B, [b.s0 + 0.12, 0, r - 0.05], [b.s0 + 0.18, 0, r - 0.16], 0.035, 0.014, [0, 1, 0], W);
  }
}

// refuelling probe: stowed lengthwise inside the right forebody, swings out forward/up/outboard about its root
const PROBE_PIV: V3 = [4.05, 0.30, 0.60];
const PROBE_STOW: V3 = norm([-1, 0, -0.05]);
const PROBE_EXT: V3 = norm([-2.15, 0.42, 0.68]);
/** other moving parts (radians at full travel) */
export const MOVE_KIN = {
  canopy: 42 * Math.PI / 180, fold: 100 * Math.PI / 180, launchBar: -52 * Math.PI / 180,
  probe: Math.acos(PROBE_STOW[0] * PROBE_EXT[0] + PROBE_STOW[1] * PROBE_EXT[1] + PROBE_STOW[2] * PROBE_EXT[2]),
};

/** the main skin grids of the last build (model frame), for tools/fairness.ts */
export const GRIDS: Record<string, V3[][]> = {};

export function buildF18(opts: { aim9?: boolean; tank?: boolean; pylons?: boolean } = {}): JetMesh {
  const B = new Builder();
  const P = B.parts;
  void P;
  const links: LinkDef[] = [];

  // ---------- part hierarchy (pivots and hinge axes in model space)
  const id = {
    // stabilator pivots on the nacelle sides near the engine-centre height (LS 74-0171 side view: the stab root
    // is drawn edge-on at z 0.13..0.25, the nozzle axis at 0.195)
    stabL: B.part("stabL", [14.95, -1.0, 0.18], [0, 1, 0]), stabR: B.part("stabR", [14.95, 1.0, 0.18], [0, 1, 0]),
  } as Record<string, number>;

  // ======================= centre fuselage loft (right half, mirrored)
  {
    const [v0, i0] = B.mark();
    const rows: V3[][] = [];
    const uvs: V2[][] = [];
    const stations: number[] = [];
    // dense at the nose, regular aft
    for (let k = 0; k <= 150; k++) {
      const t = k / 150;
      stations.push(0.02 + (16.2 - 0.02) * (t < 0.25 ? (t / 0.25) ** 1.6 * 0.25 : t) );
    }
    // exact rows at measured loft-sheet sections
    for (const x of [12.6, 13.63, 14.85, 15.14, 15.32, 15.51, 15.735]) stations.push(x);
    stations.sort((a, b) => a - b);
    for (let k = stations.length - 1; k > 0; k--) if (stations[k] - stations[k - 1] < 0.015) stations.splice(k, 1);
    for (const s of stations) {
      const pts = splineSpans(secPoints(s), SPAN_SEGS);
      const row: V3[] = [], uvr: V2[] = [];
      let arc = 0;
      for (let k = 0; k < pts.length; k++) {
        if (k) arc += Math.hypot(pts[k][0] - pts[k - 1][0], pts[k][1] - pts[k - 1][1]);
        row.push([s, pts[k][0], pts[k][1]]);
        uvr.push([s, arc]);
      }
      rows.push(row); uvs.push(uvr);
    }
    // nose tip cap
    const tip: V3[] = rows[0].map(() => [0.0, 0, 0] as V3);
    rows.unshift(tip); uvs.unshift(uvs[0]);
    // deck handover (s 11.8-12.3): the loft's deck dives under the nacelle tops just aft of s 12.0, and its last
    // visible row would average that dive into its normals (a lit/dark strip along the crossing); there the
    // deck normals take the along-s slope of the crest the sheet draws instead
    GRIDS.loft = rows;
    const crest = (s: number) => (keyed(DECK_K, DECK_D, s - 0.01) - keyed(DECK_K, DECK_D, s + 0.01)) / 0.02;
    B.grid(rows, { mat: MAT.paint, uvk: UVK.fuse, uv: (j, i) => uvs[j][i],
      normal: (_j, _i, p, n) => {
        // nose tip pole: straight forward (the grid's one-sided difference there gave a cone normal: a dark pinch)
        if (p[0] < 1e-3) return [-1, 0, 0];
        // crown and keel vertices lie on the plane of symmetry: their normals must too, or the two mirrored
        // halves shade differently along the centreline
        if (Math.abs(p[1]) < 1e-6) n = norm([n[0], 0, n[2]]);
        const f = smooth01((p[0] - 11.75) / 0.1) * (1 - smooth01((p[0] - 12.25) / 0.1)) * smooth01((p[1] - 0.30) / 0.08) * smooth01((n[2] - 0.3) / 0.2);
        return f > 0 ? norm([lerp(n[0], -crest(p[0]) * n[2], f), n[1], n[2]]) : n;
      } });
    B.mirror(v0, i0);
  }
  // ======================= LEX nose blade (right, mirrored): its own closed solid, see BLADE_S0. Each ring is the full
  // section's outer contour from the LEX root (sill) round the edge to the side point, closed 5 cm inside the body.
  {
    const [v0, i0] = B.mark();
    const rows: V3[][] = [];
    for (let s = BLADE_S0; s <= BLADE_S1 + 1e-9; s += s < 3.6 ? 0.01 : 0.025) {
      // Section: a flat plate (2026-12-11 late). Ahead of s 4.0 it is drawn directly, as the photos show it: a straight
      // top from the root down to the edge, a rounded edge (r 1.0-1.3 cm), a flat underside back to the wall, small
      // fillets at both roots, the wall above/below running on along the body. The full loft section, which has the
      // same plate from s ~4, misdrew the first few cm of a tiny blade (its underside dented in under the edge).
      // From s 4.0 to 4.6 it blends into that section, which the loft's own LEX matches from 4.9. As a knife edge,
      // thinner than the skin's 7 mm voxels, the blade's edge came out of the composite ragged: rounded here instead.
      const q = secPoints(s, true), sill = q[3], E = q[5];
      const side: V2 = [q[7][0], Math.max(q[7][1], E[1] - 0.05)];   // underside flat to the point, not a wedge
      const span = Math.max(0, E[0] - Math.max(sill[0], side[0]));
      const rE = clamp(0.35 * span, 0.010, 0.013), rR = clamp(0.4 * span, 0.012, 0.03);   // at least ~1.5 skin voxels
      const unit = (v: V2): V2 => { const l = Math.hypot(v[0], v[1]) || 1; return [v[0] / l, v[1] / l]; };
      const uT = unit(sub2(q[2], sill)), uB = unit(sub2(q[8], side));
      const wTop: V2 = [sill[0] + uT[0] * 0.06, sill[1] + uT[1] * 0.06], wBot: V2 = [side[0] + uB[0] * 0.06, side[1] + uB[1] * 0.06];
      const plate = roundPoly([wTop, sill, E, side, wBot], [0, rR, rE, rR, 0]);
      let pts = resampleArc(plate, 72);
      const qb = smooth01((s - 4.0) / 0.6);
      if (qb > 0) {
        const dense = splineDense(q).slice(3 * 24, 7 * 24 + 1);
        const ie = 2 * 24;
        const loftC = [wTop, ...roundPoly(dense, dense.map((_, k) => (k === ie ? rE : 0))), wBot];
        const lp = resampleArc(loftC, 72);
        pts = pts.map((p, k) => [lerp(p[0], lp[k][0], qb), lerp(p[1], lp[k][1], qb)] as V2);
      }
      const p0 = pts[0], p1 = pts[pts.length - 1];
      // the first 30 cm shrink onto a point 1 cm inside the wall at the edge's height, so the blade's front end is
      // buried in the body (its cap there showed as a scar across the side)
      const g = smooth01((s - BLADE_S0) / 0.30);
      const P: V2 = [lerp(sill[0], side[0], 0.5) - 0.01, E[1]];
      rows.push([...pts, [p1[0] - 0.05, p1[1]], [p0[0] - 0.05, p0[1]]].map((q) => [s, lerp(P[0], q[0], g), lerp(P[1], q[1], g)] as V3));
    }
    const cap = (r: V3[]): V3[] => { const c = r.reduce((m, p) => add(m, p), [0, 0, 0] as V3); return r.map(() => mul(c, 1 / r.length)); };
    rows.unshift(cap(rows[0])); rows.push(cap(rows[rows.length - 1]));
    GRIDS.lexBlade = rows;
    B.grid(rows, { mat: MAT.paint, uvk: UVK.fuse, closeI: true, uv: (_j, _i, p) => [p[0], p[2]] });
    B.mirror(v0, i0);
  }

  // the nacelle section at s (right side, as built below), for parts that sit on the deck it carries
  let nacSect: (s: number) => V3[] = () => [];
  // ======================= nacelles + intakes (right, mirrored)
  {
    const [v0, i0] = B.mark();
    const keys = [8.75, 9.4, 10.3, 12.0, 14.0, 15.1, 15.75];
    const yc = [0.985, 0.985, 0.975, 0.86, 0.70, 0.57, 0.53];
    const zc = [-0.16, -0.16, -0.16, -0.13, -0.06, 0.04, 0.15];
    const ha = [0.315, 0.315, 0.315, 0.33, 0.35, 0.40, 0.41];
    const hb = [0.54, 0.54, 0.54, 0.49, 0.45, 0.43, 0.41];
    const ex = [3.2, 3.0, 2.8, 2.6, 2.4, 2.1, 2.0];
    const N = 96;
    // the fuselage loft's section (right half), for the tube top to follow where the loft carries the deck
    let deckPoly: { s: number; p: V2[] } | null = null;
    const DECK_C: V2 = [LOFT_AFT[0][1], LOFT_AFT[0][2]];
    /** first crossing of the ray C + t*u (t > 0) with the polyline: [t, y of the hit] */
    const rayHit = (P: V2[], C: V2, u: V2): [number, number] | null => {
      let best: [number, number] | null = null;
      for (let q = 0; q + 1 < P.length; q++) {
        const ex = P[q + 1][0] - P[q][0], ez = P[q + 1][1] - P[q][1];
        const den = u[0] * ez - u[1] * ex;
        if (Math.abs(den) < 1e-12) continue;
        const wx = P[q][0] - C[0], wz = P[q][1] - C[1];
        const tt = (wx * ez - wz * ex) / den, v = (wx * u[1] - wz * u[0]) / den;
        if (tt > 0 && v >= 0 && v <= 1 && (!best || tt < best[0])) best = [tt, C[0] + u[0] * tt];
      }
      return best;
    };
    const sect = (s: number, grow = 0): V3[] => {
      const c = [yc, zc, ha, hb, ex].map((t) => keyed(keys, t, s));
      const out: V3[] = [];
      for (let k = 0; k < N; k++) {
        // start at the top, go outboard (clockwise seen from the front for the right nacelle)
        const a = k / N * Math.PI * 2;
        const ca = Math.sin(a), sa = Math.cos(a);
        const e = 2 / c[4];
        // the intake face is flat on the inboard side (splitter side): squarer there
        const y = c[0] + Math.sign(ca) * Math.pow(Math.abs(ca), e) * (c[2] + grow);
        const z = c[1] + Math.sign(sa) * Math.pow(Math.abs(sa), e) * (c[3] + grow);
        // intake rake: the lower lip sits aft of the upper lip
        // (fades out over the first 0.6 m: applied to the lip row alone, as until 2026-12-06, the lower lip sat
        // 0.29 m aft of the next row and the tube's first band folded back on itself under the intake)
        const ss = s + (c[1] + c[3] - z) * 0.27 * (1 - smooth01((s - keys[0]) / 0.6));
        // aft: the tube becomes the measured LS 74-0171 aft body (FS 557.5 on) over s 11.25 .. 11.75 (aft of the
        // main wheel well). Ahead of FS 557.5 its upper half is lowered along the deck crest the sheet draws
        // (FS 518-557: z 0.792, 0.800, 0.808, 0.814 at y 0.5). Where the fuselage loft still carries the deck
        // (to s ~12.0) the tube's top takes the loft's own section 2 mm inside it, then blends to the measured
        // shape over s 11.97 .. 12.10: the two surfaces cross with the same cross-slope, so no shading line.
        // (Until 2026-12-05 it was held 8 cm in and let out over 0.4 m, then repeated FS 557.5 flat to s 12.6:
        // a 12% step and a transverse ridge across the deck at the fin leading edges.)
        const sm = (e0: number, e1: number) => { const t = clamp((s - e0) / (e1 - e0), 0, 1); return t * t * (3 - 2 * t); };
        const W = sm(10.8, 11.95);
        if (W > 0) {
          const drop = s >= AFT_KEYS[0] ? 0 : keyed(DECK_K, DECK_D, s);
          let m = loftNacelle(Math.max(s, AFT_KEYS[0]), k, N, drop);
          const Bf = 1 - sm(11.97, 12.10), wa = clamp((Math.cos(a) + 0.2) / 0.6, 0, 1);
          if (Bf > 0 && wa > 0) {
            if (!deckPoly || deckPoly.s !== s) deckPoly = { s, p: splineSpans(secPoints(s), SPAN_SEGS) };
            const C = DECK_C, d = [m[0] - C[0], m[1] - C[1]], rm = Math.hypot(d[0], d[1]);
            const hit = rayHit(deckPoly.p, C, [d[0] / rm, d[1] / rm]);
            if (hit) {
              const t0 = hit[0] - 0.002, L: V2 = [C[0] + d[0] / rm * t0, C[1] + d[1] / rm * t0];
              const f = Bf * wa * smooth01((hit[1] - 0.12) / 0.08) * (1 - smooth01((Math.abs(hit[0] - rm) - 0.03) / 0.03));
              m = [lerp(m[0], L[0], f), lerp(m[1], L[1], f)];
            }
          }
          // never past the plane of symmetry: the mirrored tubes then share their centreline vertices exactly
          // (crossing it by 1.5 cm left a jagged intersection crease down the trough between the engines)
          out.push([ss, Math.max(0, lerp(y, m[0], W)), lerp(z, m[1], W)]);
        } else out.push([ss, y, z]);
      }
      return out;
    };
    nacSect = (s) => sect(s);
    setNacelle(nacSect);
    const rows: V3[][] = [];
    for (let k = 0; k <= 84; k++) rows.push(sect(lerp(8.75, NACELLE_END, k / 84)));
    GRIDS.nacelle = rows;
    // centreline seam vertices: drop the sideways normal component so the trough shades as one smooth U
    B.grid(rows, { mat: MAT.paint, uvk: UVK.nacelle, closeI: true, uv: (_j, i, p) => [p[0], i / N * 2.6],
      normal: (_j, _i, p, n) => (p[1] < 0.002 && p[0] > 12.0 ? norm([n[0], 0, Math.sign(n[2] || 1) * Math.hypot(n[1], n[2])]) : n) });
    // intake lip: rounded roll from outside to inside
    const lip: V3[][] = [];
    for (let k = 0; k <= 6; k++) {
      const a = k / 6 * Math.PI;
      const grow = -0.035 * (1 - Math.cos(a)) / 2;
      const r = sect(8.75, grow).map((p) => [p[0] - Math.sin(a) * 0.035, p[1], p[2]] as V3);
      lip.push(r);
    }
    B.grid(lip, { mat: MAT.paint, uvk: UVK.nacelle, closeI: true, flip: true, uv: (_j, i, p) => [p[0], i / N * 2.6] });
    // duct: inside surface curving inboard and up toward the engine face (dark grey, then black)
    const duct: V3[][] = [];
    for (let k = 0; k <= 10; k++) {
      const t = k / 10;
      const r = sect(8.75, -0.035 - 0.05 * t).map((p) => [p[0] + t * 2.2, p[1] - t * t * 0.25, p[2] + t * 0.12] as V3);
      duct.push(r);
    }
    B.grid(duct, { mat: MAT.intake, uvk: UVK.none, closeI: true, flip: true, uv: (j) => [j / 10, 0] });
    // engine face: dark disc at the end of the duct
    const end = duct[duct.length - 1];
    const ctr = end.reduce((a, p) => add(a, mul(p, 1 / end.length)), [0, 0, 0] as V3);
    B.grid([end, end.map(() => ctr)], { mat: MAT.dark, closeI: true, flip: true, normal: () => [-1, 0, 0] });
    // splitter plate / boundary-layer diverter between the intake and the fuselage
    box(B, [8.45, 0.665, -0.12], [0.37, 0.012, 0.40], { part: 0, mat: MAT.paint });
    // main wheel well (dark liner just under the skin) and its door, hinged at the inboard edge so it hangs clear
    // of the strut, which slants outboard to the wheel.
    // Doors are authored closed and flush; the well only shows once they swing open.
    const nz = (s: number, y: number) => {
      const q = sect(s).map((p) => [p[1], p[2]] as V2); q.push(q[0]);
      // the tube narrows into the measured aft body behind the well: hold the outer edge on its side
      return lowerZ(q, Math.min(y, Math.max(...q.map((p) => p[0])) - 0.003));
    };
    // well sized to where the solved retraction sweep crosses the skin (tools/gearfit/); forward door over the
    // leg, aft door over the stowed wheel (the sheet draws it hanging at s 11.17-12.01)
    const [MW0, MW1, MW2, MY0, MY1w, MYS, MWS] = GEAR_GEOM.main.well;
    // outer edge tapers in aft of s 11.1, where the belly turns up into the narrowing aft body (held at 1.21 it
    // climbed the nacelle wall to z -0.18 and showed as a dark wedge on the side)
    const MY1 = (s: number) => MY1w - 0.13 * smooth01((s - 11.1) / 0.5);
    // hinge z on the procedural belly (its sections can miss y 0.32 ahead of the well: fall back to the nacelle
    // floor; the master re-seats every door hinge onto the skin anyway)
    const nzh = (s: number, y: number) => { const z = nz(s, y); if (Number.isFinite(z)) return z; const z2 = nz(s + 0.03, y); return Number.isFinite(z2) ? z2 : -0.59; };
    const mdR = B.part("mainDoorR", [(MW0 + MW1) / 2, MY0, nzh((MW0 + MW1) / 2, MY0)], [-1, 0, 0]);
    // (the dark liner that stood for the well is gone: since 2026-12-11 the master cuts the bays into the skin and
    // builds them from BAYS, and replaces these doors with the cut-out skin; these stay for the procedural jet)
    const doorM = { mat: MAT.paint, uvk: UVK.ctrl, inner: MAT.bay, edge: MAT.doorEdge };
    underPanel(B, nzh, MW0 + 0.01, MW1 - 0.005, MY0, MYS - 0.003, 0.004, { part: mdR, ...doorM }, 0.0035);
    // outboard strip, hinged on the outer edge (opens the other way: axis +s on the right): at the leg, and aft of it
    const hgo = (s0: number, s1: number): V3 => { const s = (s0 + s1) / 2, y = MY1(s) - 0.005; return [s, y, nzh(s, y)]; };
    const msR = B.part("mainDoorSR", hgo(MW0, MWS), [1, 0, 0]);
    underPanel(B, nzh, MW0 + 0.01, MWS - 0.003, MYS + 0.003, (s) => MY1(s) - 0.005, 0.004, { part: msR, ...doorM }, 0.0035, 4, 3);
    const moR = B.part("mainDoorOR", hgo(MWS, MW2), [1, 0, 0]);
    underPanel(B, nzh, MWS + 0.003, MW2 - 0.01, MYS + 0.003, (s) => MY1(s) - 0.005, 0.004, { part: moR, ...doorM }, 0.0035, 10, 3);
    const maR = B.part("mainDoorAR", [(MW1 + MW2) / 2, MY0, nzh((MW1 + MW2) / 2, MY0)], [-1, 0, 0]);
    underPanel(B, nzh, MW1 + 0.005, MW2 - 0.01, MY0, MYS - 0.003, 0.004, { part: maR, ...doorM }, 0.0035);
    const mdL = B.part("mainDoorL", [(MW0 + MW1) / 2, -MY0, nzh((MW0 + MW1) / 2, MY0)], [1, 0, 0]);
    const maL = B.part("mainDoorAL", [(MW1 + MW2) / 2, -MY0, nzh((MW1 + MW2) / 2, MY0)], [1, 0, 0]);
    const mir = (p: V3): V3 => [p[0], -p[1], p[2]];
    const msL = B.part("mainDoorSL", mir(hgo(MW0, MWS)), [-1, 0, 0]), moL = B.part("mainDoorOL", mir(hgo(MWS, MW2)), [-1, 0, 0]);
    Object.assign(id, { mainDoorR: mdR, mainDoorL: mdL, mainDoorAR: maR, mainDoorAL: maL, mainDoorSR: msR, mainDoorSL: msL, mainDoorOR: moR, mainDoorOL: moL });
    B.mirror(v0, i0, (p) => (p === mdR ? mdL : p === maR ? maL : p === msR ? msL : p === moR ? moL : p));
  }

  // ======================= canopy, windscreen, cockpit
  const glass: { start: number } = { start: 0 };
  {
    const [v0, i0] = B.mark();
    // tub, panel, glareshield, HUD and seat are the separate cockpit model (src/cockpit/)
    // no pilot figure (removed 2026-12-10 at the user's request: the parked/display jet is shown empty)
    B.mirror(v0, i0, (p) => p);
    // canopy frame (arch at the windscreen / canopy split and the sill rails)
    const canTop = CAN_TOP, canW = CAN_W, canSill = CAN_SILL;
    const canPt = (s: number, t: number, grow = 0): V3 => {
      // t: 0 sill right -> 1 top centre; superellipse quarter
      const a = t * Math.PI / 2;
      const w = canW(s) + grow, h = canTop(s) - canSill(s) + grow;
      const e = 2 / 2.4;
      return [s, Math.pow(Math.cos(a), e) * w, canSill(s) + Math.pow(Math.sin(a), e) * h];
    };
    // windscreen / canopy split (bow): s 4.30 from TP-3478 Fig. 2 (side and plan views agree)
    const BOW = 4.30;
    // canopy: hinged at the aft end, front lifts (windscreen and its arch stay fixed)
    const can = B.part("canopy", [6.80, 0, 1.30], [0, 1, 0]);
    id.canopy = can;
    const [fv, fi] = B.mark();
    // windscreen arch (fixed) and canopy front bow (moves with the canopy): closed frames standing proud of the
    // glass, painted like the fuselage (front_ground / side_ground photos: a ~9 cm grey arch at the joint)
    canopyBow(B, canPt, BOW - 0.04, BOW - 0.002, 0);
    canopyBow(B, canPt, BOW, BOW + 0.05, can);
    // rear-view mirrors inside the canopy under the bow, either side (the top one is added after the mirror below).
    // They were axis-aligned boxes 1.8 cm under the curved glass whose corners poked through it.
    canopyMirror(B, canPt, BOW + 0.075, 0.66, can);
    // sill rails
    for (const [s0, s1, part] of [[3.35, BOW, 0], [BOW + 0.01, 6.75, can]]) {
      const rail: V3[][] = [];
      for (let k = 0; k <= 20; k++) { const s = lerp(s0, s1, k / 20); const p = canPt(s, 0, 0.0); rail.push([[s, p[1] + 0.02, p[2] - 0.02], [s, p[1] + 0.02, p[2] + 0.035], [s, p[1] - 0.03, p[2] + 0.035]]); }
      B.grid(rail, { part, mat: MAT.frame, uvk: UVK.none });
    }
    // windscreen side frames: none on the Hornet (one-piece windscreen; pilot-eye photo F-18 IMG 6184 shows
    // only the bow arch), so the list is empty
    for (const t of [] as number[]) {
      const fr: V3[][] = [];
      for (let k = 0; k <= 8; k++) { const s = lerp(3.27, 4.0, k / 8); fr.push([canPt(s, t - 0.02, 0.008), canPt(s, t + 0.02, 0.008)]); }
      B.grid(fr, { mat: MAT.frame, uvk: UVK.none });
    }
    B.mirror(fv, fi);
    canopyMirror(B, canPt, BOW + 0.075, 1.0, can);
    // aft canopy fairing (painted)
    // glass last: windscreen + canopy bubble, blended in a separate pipeline
    glass.start = B.i.length;
    const [gv, gi] = B.mark();
    for (const [s0, s1, n, part] of [[3.30, BOW, 11, 0], [BOW, 6.80, 30, can]]) {
      const bubble: V3[][] = [];
      for (let k = 0; k <= n; k++) {
        const s = lerp(s0, s1, k / n);
        const row: V3[] = [];
        for (let j = 0; j <= 20; j++) row.push(canPt(s, j / 20));
        bubble.push(row);
      }
      B.grid(bubble, { part, mat: MAT.glass, uvk: UVK.none, uv: (j, i) => [j / 40, i / 20], flip: true });
    }
    B.mirror(gv, gi);
  }
  const glassEnd = B.i.length;

  // ======================= wings (right, mirrored with part remap)
  // planform: theoretical root chord 4.82 at the centreline, tip chord 1.69 at y 5.715, LE sweep 26.7 deg
  const wingLE = (y: number): V3 => [7.99 + Math.tan(26.7 * D) * y, y, 0.455 - (y - 1.0) * Math.tan(3 * D)];
  const wingC = (y: number) => 4.82 - (4.82 - 1.69) * (y / 5.715);
  const wingY0 = 0.95, wingY1 = 5.715;
  const yOf = (u: number) => lerp(wingY0, wingY1, u);
  const uOf = (y: number) => (y - wingY0) / (wingY1 - wingY0);
  const anh = 3 * D;
  const pfs: Record<string, Planform> = {};
  const wingPF: Planform = {
    le: (u) => wingLE(yOf(u)), chord: (u) => wingC(yOf(u)),
    cdir: [1, 0, 0], tdir: [0, Math.sin(anh), Math.cos(anh)],
    t: (u) => lerp(0.05, 0.035, u),
  };
  // control-surface breaks
  const FOLD = 3.58, LEF_X = 0.155, TEF_X = 0.70, AIL_X = 0.76;
  const hingeAt = (y: number, x: number) => { const le = wingLE(y); return add(le, [x * wingC(y), 0, 0]) as V3; };
  {
    const [v0, i0] = B.mark();
    const pidStart = B.parts.length;
    // outer wing folds up about a chordwise hinge at the fold line (upper surface)
    const fold = B.part("foldR", add(hingeAt(FOLD, 0.45), [0, 0, 0.06]), [1, 0, 0]);
    const lefIn = B.part("lefInR", hingeAt(2.05, LEF_X), sub(hingeAt(FOLD, LEF_X), hingeAt(2.05, LEF_X)));
    const lefOut = B.part("lefOutR", hingeAt(FOLD, LEF_X), sub(hingeAt(5.6, LEF_X), hingeAt(FOLD, LEF_X)), fold);
    const tef = B.part("tefR", hingeAt(1.15, TEF_X), sub(hingeAt(FOLD - 0.1, TEF_X), hingeAt(1.15, TEF_X)));
    const ail = B.part("ailR", hingeAt(FOLD + 0.08, AIL_X), sub(hingeAt(5.45, AIL_X), hingeAt(FOLD + 0.08, AIL_X)), fold);
    // fixed wing box: inboard (root..fold) and outboard (fold..tip)
    surfacePatch(B, wingPF, 0, uOf(FOLD - 0.002), LEF_X, TEF_X, { part: 0, mat: MAT.paint, uvk: UVK.wing, nu: 14, nx: 14, capRoot: false });
    surfacePatch(B, wingPF, uOf(FOLD + 0.002), 1, LEF_X, AIL_X, { part: fold, mat: MAT.paint, uvk: UVK.wing, nu: 12, nx: 14 });
    // inboard trailing edge strip root..tef start and between tef and fold
    surfacePatch(B, wingPF, 0, uOf(1.15), TEF_X, 1, { part: 0, mat: MAT.paint, uvk: UVK.wing, nu: 2, nx: 8, capRoot: false });
    surfacePatch(B, wingPF, uOf(FOLD - 0.1), uOf(FOLD - 0.002), TEF_X, 1, { part: 0, mat: MAT.paint, uvk: UVK.wing, nu: 2, nx: 8 });
    surfacePatch(B, wingPF, uOf(5.45), 1, AIL_X, 1, { part: fold, mat: MAT.paint, uvk: UVK.wing, nu: 2, nx: 8 });
    surfacePatch(B, wingPF, uOf(FOLD + 0.002), uOf(FOLD + 0.08), AIL_X, 1, { part: fold, mat: MAT.paint, uvk: UVK.wing, nu: 1, nx: 8 });
    // inboard LE under the LEX (fixed)
    surfacePatch(B, wingPF, 0, uOf(2.05), 0, LEF_X, { part: 0, mat: MAT.paint, uvk: UVK.wing, nu: 4, nx: 10, capRoot: false });
    // moving surfaces
    surfacePatch(B, wingPF, uOf(2.05), uOf(FOLD - 0.002), 0, LEF_X, { part: lefIn, mat: MAT.paint, uvk: UVK.ctrl, nu: 10, nx: 10 });
    surfacePatch(B, wingPF, uOf(FOLD + 0.002), uOf(5.6), 0, LEF_X, { part: lefOut, mat: MAT.paint, uvk: UVK.ctrl, nu: 10, nx: 10 });
    surfacePatch(B, wingPF, uOf(1.15), uOf(FOLD - 0.1), TEF_X, 1, { part: tef, mat: MAT.paint, uvk: UVK.ctrl, nu: 10, nx: 8 });
    surfacePatch(B, wingPF, uOf(FOLD + 0.08), uOf(5.45), AIL_X, 1, { part: ail, mat: MAT.paint, uvk: UVK.ctrl, nu: 10, nx: 8 });
    // tip: LE of the last bit
    surfacePatch(B, wingPF, uOf(5.6), 1, 0, LEF_X, { part: fold, mat: MAT.paint, uvk: UVK.wing, nu: 1, nx: 8 });
    // wingtip launcher: LAU-7, 2.79 m, nose 1.15 m ahead of the tip leading edge, tail level with the trailing edge
    // (top_clean, bare rails on a Finnish C: 1.69 / 1.73 tip chords long on the two wings). Until 2026-12-23 it was
    // 2.05 m, read off aim9_tips_deck, which is a Super Hornet (VFA-14) with a different launcher.
    const tipLE = wingLE(5.715), rz = tipLE[2] - 0.035;
    revolve(B, [tipLE[0] - 1.15, 5.800, rz], [1, 0, 0],
      [[0, 0], [0.03, 0.017], [0.10, 0.035], [0.20, 0.049], [0.32, 0.058], [0.42, 0.060], [2.42, 0.060], [2.62, 0.050], [2.74, 0.034], [2.785, 0.018], [2.79, 0]],
      { part: fold, mat: MAT.paint, seg: 20, scaleY: 0.80 });
    box(B, [tipLE[0] + 0.12, 5.850, rz], [0.95, 0.010, 0.022], { part: fold, mat: MAT.strut });   // guide rail the hangers ride in
    // adapter fairing between the rail and the wing tip: pointed nose 0.4 m ahead of the leading edge (top_clean,
    // top_34_flight)
    revolve(B, [tipLE[0] - 0.40, 5.742, rz + 0.012], [1, 0, 0],
      [[0, 0], [0.03, 0.014], [0.12, 0.030], [0.26, 0.042], [0.44, 0.046], [1.50, 0.046], [1.80, 0.030], [1.98, 0.0]], { part: fold, mat: MAT.paint, seg: 16, scaleY: 0.8 });
    // LEX fence (small vertical plate on the LEX top, C-model fix for tail buffet)
    box(B, [7.45, 1.15, lexTopZ(7.45, 1.15) + 0.05], [0.32, 0.008, 0.07], { part: 0, mat: MAT.paint });
    const pidEnd = B.parts.length;
    // left side: duplicate part defs with mirrored pivots/axes
    const remap = new Map<number, number>();
    for (let p = pidStart; p < pidEnd; p++) {
      const d = B.parts[p];
      B.parts.push({ name: d.name.replace(/R$/, "L"), parent: remap.get(d.parent) ?? d.parent, pivot: [d.pivot[0], -d.pivot[1], d.pivot[2]], axis: [-d.axis[0], d.axis[1], -d.axis[2]] });
      remap.set(p, B.parts.length - 1);
    }
    B.mirror(v0, i0, (p) => remap.get(p) ?? p);
    id.foldR = fold; id.foldL = remap.get(fold)!;
    id.lefInR = lefIn; id.lefOutR = lefOut; id.tefR = tef; id.ailR = ail;
    id.lefInL = remap.get(lefIn)!; id.lefOutL = remap.get(lefOut)!; id.tefL = remap.get(tef)!; id.ailL = remap.get(ail)!;
  }

  // ======================= vertical tails (canted 20 deg out)
  {
    const cant = FIN.cant * D;
    const root = FIN.root;
    const up: V3 = [0, Math.sin(cant), Math.cos(cant)];
    const H = FIN.H;
    const finPF: Planform = {
      // below the root (u < 0) the fin runs straight down at the root chord: the root itself sits at deck height
      // on the outboard side of the leading edge, and its open edge showed as a notch at the foot (2026-12-11)
      le: (u) => add(root, add(mul(up, u * H), [Math.max(u, 0) * (FIN.leTip - root[0]), 0, 0])),
      chord: (u) => lerp(FIN.cRoot, FIN.cTip, Math.max(u, 0)),
      cdir: [1, 0, 0], tdir: [0, Math.cos(cant), -Math.sin(cant)],
      t: (u) => lerp(0.05, 0.035, u),
    };
    pfs.fin = finPF;
    const [v0, i0] = B.mark();
    const pid0 = B.parts.length;
    // Rudder (2026-12-13, user: the fin-tip fairings "come down too far, making the rudder not come up high enough").
    // Measured on fin_tops_side and side_clean (the Spanish cross is painted on the rudder): the rudder runs from the
    // root to 0.67 of the span, the antenna fairings sit above it (0.69-0.92); hinge 24% of the chord from the TE
    // (side_clean 26% at the root, 23% at the top; published rudder area 1.45 m^2 for both -> 0.77 m^2 here). It was
    // 0.56 of the span at 28%, with the lowest fairing reaching down to 0.62.
    const RUD_U0 = 0.06, RUD_U1 = 0.67, RUD_X = 0.76;
    const hp = (u: number) => add(finPF.le(u), mul(finPF.cdir, RUD_X * finPF.chord(u)));
    const rud = B.part("rudR", hp(RUD_U0), sub(hp(RUD_U1), hp(RUD_U0)));
    const FIN_SINK = -0.04;                              // 9 cm of fin buried below the root line
    surfacePatch(B, finPF, FIN_SINK, 0, 0, 1, { part: 0, mat: MAT.paint, uvk: UVK.fin, nu: 1, nx: 14, capRoot: false });
    // fixed fin: below the rudder top the box ahead of the hinge line; above it ONE patch over the whole chord.
    // (Until 2026-12-12 the part above the rudder was split at RUD_X like the rudder itself, with the 6 mm control-
    // surface gap on both sides: a false hinge slit ran to the tip, so the rudder read as full height and the antenna
    // fairings seemed to cross it. User: "they should not be crossing the border of the rudder".) The upper patch
    // reuses the lower patch's chord stations up to the hinge line, so the two meet without cracks.
    const NXF = 14, cMid = finPF.chord(0.5), gHi = RUD_X - 0.006 / cMid;
    const xsUp: number[] = [];
    for (let k = 0; k < NXF; k++) xsUp.push(gHi * (1 - Math.cos(k / NXF * Math.PI / 2)));
    for (let k = 0; k <= 6; k++) xsUp.push(lerp(gHi, 1, k / 6));
    surfacePatch(B, finPF, 0, RUD_U1, 0, RUD_X, { part: 0, mat: MAT.paint, uvk: UVK.fin, nu: 8, nx: NXF, capRoot: false, capTip: false });
    surfacePatch(B, finPF, RUD_U1, 1, 0, 1, { part: 0, mat: MAT.paint, uvk: UVK.fin, nu: 6, capRoot: false, xsList: xsUp });
    surfacePatch(B, finPF, 0, RUD_U0, RUD_X, 1, { part: 0, mat: MAT.paint, uvk: UVK.fin, nu: 1, nx: 6, capRoot: false });
    // rudder-top rib: the upper patch's root cap would also cover the forward box, so close the slot over the
    // rudder with its own cap face only (the cap at u RUD_U1, x RUD_X..1, facing down onto the rudder)
    surfacePatch(B, finPF, RUD_U1, RUD_U1 + 1e-4, RUD_X, 1, { part: 0, mat: MAT.paint, uvk: UVK.fin, nu: 1, nx: 6, capTip: false });
    surfacePatch(B, finPF, RUD_U0, RUD_U1, RUD_X, 1, { part: rud, mat: MAT.paint, uvk: UVK.ctrl, nu: 8, nx: 6 });
    // fin-tip antenna fairing and the formation/position light
    const tipLE = finPF.le(1);
    // (2026-12-11: slimmed from a 7 cm round capsule to a thin cap: fin_tops_side shows a plain squared tip)
    revolve(B, add(tipLE, [0.1, 0, 0.012]), [1, 0, 0], [[0, 0], [0.08, 0.016], [1.14, 0.016], [1.24, 0.0]], { part: 0, mat: MAT.paint, seg: 10 });
    // root fillet: blends the fin into the fuselage top
    const pid1 = B.parts.length;
    const remap = new Map<number, number>();
    for (let p = pid0; p < pid1; p++) {
      const d = B.parts[p];
      B.parts.push({ name: d.name.replace(/R$/, "L"), parent: d.parent, pivot: [d.pivot[0], -d.pivot[1], d.pivot[2]], axis: [-d.axis[0], d.axis[1], -d.axis[2]] });
      remap.set(p, B.parts.length - 1);
    }
    B.mirror(v0, i0, (p) => remap.get(p) ?? p);
    id.rudR = rud; id.rudL = remap.get(rud)!;
  }

  // ======================= stabilators (all-moving)
  {
    const anh2 = 2 * D;
    const stabPF: Planform = {
      // LE as fitted (the underside photo, back-projected onto the stab plane, agrees within 3-6 cm). TE from that
      // same photo (blender/refs/photos/under.png via tools/photomatch/planform.py, both sides within 4 cm; the
      // top 3/4 reference agrees at the tip): swept ~25 deg from s 16.09 at the root to 16.97 by |y| 2.9, square
      // to |y| 3.05, then cropped to 16.86 at the tip. (It used to be a straight 10.5 deg TE 16.33 -> 16.76, which
      // overhung the root by 24 cm and fell 21-28 cm short at the outer TE.)
      le: (u) => [lerp(13.54, 15.92, u), lerp(0.98, 3.29, u), 0.18 - u * (3.29 - 0.98) * Math.tan(anh2)],
      chord: (u) => {
        const y = lerp(0.98, 3.29, u);
        const te = y <= 3.05 ? Math.min(16.09 + 0.47 * (y - 0.98), 16.97) : lerp(16.97, 16.86, (y - 3.05) / 0.24);
        return te - lerp(13.54, 15.92, u);
      },
      cdir: [1, 0, 0], tdir: [0, Math.sin(anh2), Math.cos(anh2)],
      t: (u) => lerp(0.05, 0.034, u),
    };
    pfs.stab = stabPF;
    const [v0, i0] = B.mark();
    surfacePatch(B, stabPF, 0, 1, 0, 1, { part: id.stabR, mat: MAT.paint, uvk: UVK.stab, nu: 24, nx: 16 });
    // pivot fairing
    revolve(B, [14.75, 1.0, 0.18], [0, 1, 0], [[-0.06, 0], [-0.05, 0.12], [0.03, 0.12], [0.04, 0]], { part: id.stabR, mat: MAT.paint, seg: 12 });
    B.mirror(v0, i0, (p) => (p === id.stabR ? id.stabL : p));
  }

  // ======================= speed brake (between the tails, hinged at its front edge)
  {
    const sb = B.part("speedbrake", [11.95, 0, 1.0], [0, -1, 0]);
    id.speedbrake = sb;
    const rows: V3[][] = [];
    // closed it lies flush on whichever skin is on top (spine loft or the nacelle tops that carry the deck from
    // s ~12): until 2026-12-05 it copied the loft section 1.2 cm proud, and where that loft tucks under the
    // nacelles its leading edge stood as a step across the deck at the fin leading edges
    const topZ = (P: V2[], y: number) => {
      let best = -Infinity;
      for (let q = 0; q + 1 < P.length; q++) {
        const [y0, z0] = P[q], [y1, z1] = P[q + 1];
        if (y0 === y1 || (y - y0) * (y - y1) > 0) continue;
        best = Math.max(best, z0 + (z1 - z0) * (y - y0) / (y1 - y0));
      }
      return best;
    };
    for (let k = 0; k <= 8; k++) {
      const s = lerp(11.95, 13.55, k / 8);
      const loft = splineSpans(secPoints(s), SPAN_SEGS), nac = nacSect(s).map((p) => [p[1], p[2]] as V2);
      const pts = spline2(secPoints(s), 40).slice(0, 9);   // top part of the section (sets the panel width)
      rows.push(pts.map(([y]) => { const yy = y * 0.95; return [s, yy, Math.max(topZ(loft, yy), topZ(nac, yy)) + 0.003] as V3; }));
    }
    const [v0, i0] = B.mark();
    B.grid(rows, { part: sb, mat: MAT.paint, uvk: UVK.ctrl, uv: (_j, _i, p) => [p[0], p[1]], normal: (_j, _i, p, n) => (Math.abs(p[1]) < 1e-6 ? norm([n[0], 0, n[2]]) : n) });
    B.mirror(v0, i0);
  }

  // ======================= nozzles (variable, "turkey feather" external flaps)
  // TP-1638 Fig. 6 (axisymmetric baseline nozzle, 0.10 scale), measured at full scale; its closed-flap profile
  // matches the LS 74-0171 plan view within 1 cm (r 0.377 / 0.338 / 0.286 at s 16.2 / 16.35 / 16.5). Axis
  // y 0.475, z 0.195 (LS 74-0171), from the nozzle connect station s 15.735 where the nacelle is round.
  // Dry power (MIL, as built): outer flaps from r 0.464 at the hinge joint (s 15.83) boat-tailing on a 3.56 m
  // radius arc to r 0.27 at the exit (s 16.566); throat d 0.453 at s 16.056, exit d 0.512 (Ae/At 1.28).
  // Afterburner: exit d 0.715 (x1.40), throat d 0.573.
  for (const side of [1, -1]) {
    const c: V3 = [NACELLE_END, NOZ_YC * side, NOZ_ZC];
    const noz = B.part(side > 0 ? "nozzleR" : "nozzleL", c, [1, 0, 0]);
    id[side > 0 ? "nozzleR" : "nozzleL"] = noz;
    // fixed shroud ring (nacelle end to the flap joint)
    // (bare titanium ring between the painted nacelle and the flaps, the light band in the aft close-up photo)
    revolve(B, c, [1, 0, 0], ([[-0.06, 0.4675], [-0.04, 0.466], [0.0, 0.463], [0.048, 0.458], [0.096, 0.452], [0.10, 0.44]] as V2[]).map(([d, r]): V2 => [d, r * NOZ_K]), { part: 0, mat: MAT.metal, seg: 48 });
    // outer flaps (12 flaps over 12 seals, details.ts): flex (0 at the hinge .. 1 at the exit) lets the shader
    // open them radially. Until 2026-12-09 this was one zero-thickness cone with a faked sawtooth edge.
    const HINGE = 0.096, EXIT = 0.831;
    const prof = ([[HINGE, 0.452], [0.178, 0.439], [0.278, 0.419], [0.378, 0.396], [0.478, 0.371], [0.578, 0.343], [0.678, 0.314], [0.758, 0.290], [EXIT, 0.263]] as V2[]).map(([d, r]): V2 => [d, r * NOZ_K]);
    nozzleDetail(B, c, noz, prof, HINGE, EXIT, NOZ_K);
  }

  // ======================= wheel-bay structure (2026-12-11): frames across the roof, a keel longeron, hydraulic
  // runs, valve/accumulator boxes and the uplock, gloss-white like the gear (from the 1/48 and 1/72 kit and
  // Super Hornet bay photos in blender/refs/gear: generic structure, NOT checked against a C's bay). Hangs from the BAYS roof; the master cuts the openings and walls the rims up to it.
  bayStructure(B);

  // ======================= landing gear
  // Geometry from the LS 74-0171 side and front views, which draw the gear down (static ground line z -1.61):
  //   nose axle s 5.556 z -1.30 (FS 280), main axles s 10.983 y +-1.555 z -1.215 (FS 494): wheelbase 5.43
  //   (published 5.42), track 3.11. The main oleo rakes forward 23 deg and leans in 15 deg at the top
  //   (top s 10.74 y 0.90 z -0.58, foot s 10.98 y 1.05 z -1.14), with a 0.5 m axle beam out to the wheel and a
  //   side brace inboard. Photos (Iwakuni 164270, ILA HN-441, Navy head-on) add the nose twin wheels nearly
  //   touching, the launch bar stowed angled up, the holdback, the aft drag brace and the hanging doors.
  // The mesh is authored at full oleo extension (the wheels hang GEAR_EXT below the static stance); the flight
  // model's strut compression pushes them back up, so on the ground the stance is the sheet's.
  {
    const strutRod = (a: V3, b: V3, r: number, part: number, mat: number = MAT.strut, seg = 10) => {
      const L = Math.hypot(...sub(b, a));
      revolve(B, a, sub(b, a), [[0, 0], [0, r], [L, r], [L, 0]], { part, mat, seg });
    };
    // ---- nose gear: retracts forward about a lateral trunnion at the top of the leg, wheels ahead of it
    const N = GEAR_GEOM.nose;
    const un = norm(sub(N.piv, N.axle));
    const axF = sub(N.axle, mul(un, GEAR_EXT.nose));                       // axle at full extension
    const nLeg = B.part("noseLeg", N.piv, [0, -1, 0]);
    const nOleo = B.part("noseOleo", axF, un, nLeg);
    const nWheel = B.part("noseWheel", axF, [0, 1, 0], nOleo);
    Object.assign(id, { noseLeg: nLeg, noseOleo: nOleo, noseWheel: nWheel });
    // trunnion cross tube, outer cylinder (ends 0.42 above the static axle), taxi/approach light box on its front
    strutRod([N.piv[0], -0.13, N.piv[2]], [N.piv[0], 0.13, N.piv[2]], 0.05, nLeg);
    for (const sy of [1, -1]) collar(B, [N.piv[0], 0.13 * sy, N.piv[2]], [0, sy, 0], -0.01, 0.025, 0.0, 0.062, { part: nLeg, mat: MAT.strut }, 12);
    const nBot = add(N.axle, mul(un, 0.42));
    const nLc = Math.hypot(...sub(nBot, N.piv));
    revolve(B, N.piv, sub(nBot, N.piv), [[0, 0], [0, 0.08], [nLc - 0.05, 0.08], [nLc, 0.07], [nLc, 0]], { part: nLeg, mat: MAT.strut, seg: 14 });
    // collars: below the trunnion, the steering collar, the gland nut at the foot of the cylinder
    const dn = norm(sub(nBot, N.piv));
    collar(B, N.piv, dn, 0.06, 0.11, 0.0, 0.092, { part: nLeg, mat: MAT.strut });
    collar(B, N.piv, dn, nLc - 0.36, nLc - 0.27, 0.0, 0.11, { part: nLeg, mat: MAT.strut });
    collar(B, N.piv, dn, nLc - 0.045, nLc + 0.012, 0.0, 0.088, { part: nLeg, mat: MAT.metal });
    const nfw = norm(cross(un, [0, 1, 0]));          // forward, square to the strut
    // 2026-12-11: clamp band, data placard on the aft face and the tie-down lug (c_deck_launch, kit photos)
    collar(B, N.piv, dn, nLc * 0.5, nLc * 0.5 + 0.016, 0.0, 0.086, { part: nLeg, mat: MAT.metal });
    obox(B, frameAlong(add(add(N.piv, mul(dn, nLc * 0.36)), mul(nfw, -0.079)), dn, mul(nfw, -1)), -0.06, 0.06, -0.04, 0.04, -0.004, 0.003, { part: nLeg, mat: MAT.dark });
    {
      const tc = add(add(N.piv, mul(dn, nLc * 0.22)), mul(nfw, 0.095));
      linkPlate(B, sub(tc, mul(nfw, 0.03)), add(tc, mul(nfw, 0.02)), 0.045, 0.014, [0, 1, 0], { part: nLeg, mat: MAT.strut });
      revolve(B, add(add(tc, mul(nfw, 0.035)), [0, -0.011, 0]), [0, 1, 0], [[0, 0.016], [0, 0.03], [0.022, 0.03], [0.022, 0.016], [0, 0.016]], { part: nLeg, mat: MAT.strut, seg: 14 });
    }
    // nose-wheel steering actuators either side of the steering collar
    for (const sy of [1, -1]) {
      const p0 = add(add(N.piv, mul(dn, nLc - 0.315)), [0, 0.115 * sy, 0]);
      rod(B, add(p0, mul(nfw, -0.09)), add(p0, mul(nfw, 0.07)), 0.028, { part: nLeg, mat: MAT.strut }, 10);
      rod(B, add(p0, mul(nfw, 0.07)), add(p0, mul(nfw, 0.12)), 0.013, { part: nLeg, mat: MAT.hub }, 8);
    }
    // hydraulic lines down the right side of the cylinder
    for (const [dy, df] of [[0.095, -0.03], [0.09, 0.02]] as V2[]) {
      const a = add(N.piv, add(mul(dn, 0.13), add([0, dy, 0], mul(nfw, df))));
      const b = add(N.piv, add(mul(dn, nLc - 0.38), add([0, dy, 0], mul(nfw, df))));
      line(B, [add(a, [0, -0.03, 0.03]), a, b, add(b, [0, 0.03, -0.02])], 0.008, nLeg);
    }
    // taxi light (round housing and lens, facing forward) and the approach indexer lights under it
    const lamp = add(N.axle, mul(un, 0.80));
    revolve(B, add(lamp, [-0.06, 0, 0]), [-1, 0, 0], [[0, 0], [0, 0.065], [0.07, 0.065], [0.085, 0.058], [0.085, 0]], { part: nLeg, mat: MAT.strut, seg: 16 });
    revolve(B, add(lamp, [-0.146, 0, 0]), [-1, 0, 0], [[0, 0.056], [0.012, 0.035], [0.016, 0]], { part: nLeg, mat: MAT.glass, seg: 16 });
    box(B, add(lamp, [-0.045, 0, -0.15]), [0.035, 0.05, 0.045], { part: nLeg, mat: MAT.strut });
    for (const [dz, dy] of [[-0.125, 0.025], [-0.125, -0.025], [-0.17, 0]] as V2[]) box(B, add(lamp, [-0.082, dy, dz]), [0.004, 0.012, 0.012], { part: nLeg, mat: MAT.light });
    // drag-brace lug on the aft side of the outer cylinder (twin ears with a pin)
    const nLug: V3 = add(N.axle, add(mul(un, 0.55), [0.075, 0, 0]));
    for (const sy of [1, -1]) linkPlate(B, add(nLug, [-0.06, 0.03 * sy, 0.0]), nLug, 0.06, 0.014, [0, 0, 1], { part: nLeg, mat: MAT.strut });
    rod(B, add(nLug, [0, -0.05, 0]), add(nLug, [0, 0.05, 0]), 0.014, { part: nLeg, mat: MAT.metal }, 8);
    // chrome piston, axle fork between the tyres, axle
    revolve(B, axF, un, [[0.06, 0], [0.06, 0.052], [0.62 + GEAR_EXT.nose, 0.052], [0.62 + GEAR_EXT.nose, 0]], { part: nOleo, mat: MAT.hub, seg: 16 });
    revolve(B, axF, un, [[-0.06, 0], [-0.06, 0.06], [0.02, 0.07], [0.09, 0.062], [0.11, 0.05], [0.11, 0]], { part: nOleo, mat: MAT.strut, seg: 14, scaleY: 0.55 });
    strutRod([axF[0], -0.075, axF[2]], [axF[0], 0.075, axF[2]], 0.038, nOleo);
    // holdback fitting (aft, a lug with the bar groove) and the tow lug
    {
      const F = frameAlong(add(axF, [0.05, 0, 0.12]), [1, 0, 0.12], [0, 0, 1]);
      obox(B, F, 0, 0.2, -0.022, 0.022, -0.02, 0.02, { part: nOleo, mat: MAT.strut });
      obox(B, F, 0.17, 0.215, -0.035, 0.035, -0.03, 0.03, { part: nOleo, mat: MAT.strut });
    }
    // torque links (scissors) on the front of the strut: upper on the cylinder, lower on the piston fork; they
    // fold as the oleo strokes (link "fold" with qPart)
    {
      const Q = add(add(nBot, mul(nfw, 0.07)), mul(un, 0.01)), P0 = add(add(axF, mul(nfw, 0.065)), mul(un, 0.1));
      const K0 = add(mul(add(Q, P0), 0.5), mul(nfw, 0.11));
      const up = B.part("noseTorqueUp", Q, sub(K0, Q)), lo = B.part("noseTorqueLo", K0, sub(P0, K0));
      for (const sy of [1, -1]) {
        linkPlate(B, add(Q, [0, 0.028 * sy, 0]), add(K0, [0, 0.028 * sy, 0]), 0.045, 0.012, [0, 0, 1], { part: up, mat: MAT.strut });
        linkPlate(B, add(K0, [0, 0.014 * sy, 0]), add(P0, [0, 0.03 * sy, 0]), 0.04, 0.012, [0, 0, 1], { part: lo, mat: MAT.strut });
      }
      links.push({ kind: "fold", a: up, b: lo, leg: nOleo, qPart: nLeg, Q: toBody(Q), P0: toBody(P0), K0: toBody(K0), hint: norm(dirToBody(nfw)) });
      Object.assign(id, { noseTorqueUp: up, noseTorqueLo: lo });
    }
    // launch bar: stowed angled up ahead of the axle, lowers to the deck about its root
    // root on the piston's front face (it was 23 cm ahead of it, a rod floating in front of the strut)
    const lbRoot = add(axF, [-0.05, 0, 0.30]), lbTip = add(axF, [-0.66, 0, 0.55]);
    const lbar = B.part("launchBar", lbRoot, [0, 1, 0], nOleo);
    id.launchBar = lbar;
    {
      // flat bar (wide, thin) with side rails, the shuttle shoe at the tip and its hold-down spring strut
      const F = frameAlong(lbRoot, sub(lbTip, lbRoot), [0, 0, 1]), L = Math.hypot(...sub(lbTip, lbRoot));
      obox(B, F, 0, L, -0.05, 0.05, -0.016, 0.016, { part: lbar, mat: MAT.strut });
      for (const sy of [1, -1]) obox(B, F, 0.04, L - 0.06, 0.04 * sy - 0.01, 0.04 * sy + 0.01, 0.016, 0.03, { part: lbar, mat: MAT.strut });
      obox(B, F, L - 0.09, L + 0.02, -0.06, 0.06, -0.045, 0.02, { part: lbar, mat: MAT.metal });
      collar(B, lbRoot, [0, 1, 0], -0.07, 0.07, 0.0, 0.035, { part: lbar, mat: MAT.strut }, 10);
      rod(B, at(F, L * 0.45, 0, 0.03), add(lbRoot, mul(un, 0.22)), 0.012, { part: lbar, mat: MAT.hub }, 6);
    }
    for (const y of [N.wheelY, -N.wheelY]) wheelDetail(B, [axF[0], y, axF[2]], N.r, N.w, 0.127, nWheel, { out: Math.sign(y), grooves: [0.28] });
    // drag brace: telescopes between the bay roof aft of the leg and the lug (it lengthens as the leg swings forward)
    {
      const Q = N.brace, L0 = Math.hypot(...sub(nLug, Q));
      const cyl = B.part("noseBraceCyl", Q, sub(nLug, Q)), rod = B.part("noseBraceRod", nLug, sub(Q, nLug));
      strutRod(Q, add(Q, mul(norm(sub(nLug, Q)), L0 * 0.86)), 0.055, cyl);
      strutRod(nLug, add(nLug, mul(norm(sub(Q, nLug)), L0 * 0.86)), 0.035, rod, MAT.hub);
      box(B, Q, [0.05, 0.07, 0.04], { part: 0, mat: MAT.strut });
      links.push({ kind: "jack", a: cyl, b: rod, leg: nLeg, Q: toBody(Q), P0: toBody(nLug) });
      Object.assign(id, { noseBraceCyl: cyl, noseBraceRod: rod });
    }
    // nose bay: forward doors (hang open with the gear down) and aft doors (the strut and brace pass between them)
    {
      const fz = (s: number, y: number) => lowerZ(spline2(secPoints(s), 54), y);
      const [S0, S1, S2, NY] = N.bay;
      const [v0, i0] = B.mark();
      const doorM = { mat: MAT.paint, uvk: UVK.ctrl, inner: MAT.bay, edge: MAT.doorEdge };
      const nd = B.part("noseDoorR", [(S0 + S1) / 2, NY, fz((S0 + S1) / 2, NY)], [1, 0, 0]);
      underPanel(B, fz, S0 + 0.01, S1 - 0.005, 0.004, NY, 0.004, { part: nd, ...doorM }, 0.0035, 10, 4);
      const na = B.part("noseDoorAR", [(S1 + S2) / 2, NY, fz((S1 + S2) / 2, NY)], [1, 0, 0]);
      underPanel(B, fz, S1 + 0.005, S2 - 0.01, 0.004, NY, 0.004, { part: na, ...doorM }, 0.0035, 10, 4);
      const nd2 = B.part("noseDoorL", [(S0 + S1) / 2, -NY, fz((S0 + S1) / 2, NY)], [-1, 0, 0]);
      const na2 = B.part("noseDoorAL", [(S1 + S2) / 2, -NY, fz((S1 + S2) / 2, NY)], [-1, 0, 0]);
      B.mirror(v0, i0, (p) => (p === nd ? nd2 : p === na ? na2 : p));
      Object.assign(id, { noseDoorR: nd, noseDoorL: nd2, noseDoorAR: na, noseDoorAL: na2 });
    }
    // ---- main gear: legs swing aft and up about an inclined trunnion while the oleo twists, so the wheels stow
    // nearly flat inside the nacelles (axis/angle/twist solved against the nacelle skin: tools/gearfit/)
    const M = GEAR_GEOM.main;
    for (const side of [1, -1]) {
      const m = (p: V3): V3 => [p[0], p[1] * side, p[2]];
      const R = side > 0 ? "R" : "L";
      const Ot = m(M.top), ObS = m(M.foot), AS = m(M.axle);
      const u = norm(sub(Ot, ObS));
      const T = add(Ot, mul(u, 0.15));
      const Ob = sub(ObS, mul(u, GEAR_EXT.main)), A = sub(AS, mul(u, GEAR_EXT.main));
      const legAt = (z: number, off: V3 = [0, 0, 0]) => add(add(ObS, mul(u, (z - ObS[2]) / u[2])), m(off));
      const leg = B.part("mainLeg" + R, T, [M.axis[0] * side, M.axis[1], M.axis[2] * side]);
      const oleo = B.part("mainOleo" + R, Ob, u, leg);
      const wh = B.part("mainWheel" + R, A, [0, 1, 0], oleo);
      Object.assign(id, { ["mainLeg" + R]: leg, ["mainOleo" + R]: oleo, ["mainWheel" + R]: wh });
      // trunnion yoke along the retraction axis, outer cylinder to 0.16 above the static foot
      const ta: V3 = [M.axis[0] * side, M.axis[1], M.axis[2] * side];
      strutRod(sub(T, mul(ta, 0.075)), add(T, mul(ta, 0.075)), 0.055, leg);   // (0.16 poked 4 cm through the belly stowed)
      for (const sg of [1, -1]) collar(B, T, mul(ta, sg), 0.06, 0.085, 0.0, 0.066, { part: leg, mat: MAT.strut }, 12);
      const cBot = add(ObS, mul(u, 0.16)), cl = Math.hypot(...sub(cBot, T));
      revolve(B, T, sub(cBot, T), [[0, 0], [0, 0.09], [cl - 0.06, 0.09], [cl, 0.08], [cl, 0]], { part: leg, mat: MAT.strut, seg: 16 });
      // collars on the cylinder (upper bearing, mid band) and the gland nut at its foot
      const dc = norm(sub(cBot, T));
      collar(B, T, dc, 0.09, 0.13, 0.0, 0.1, { part: leg, mat: MAT.strut });
      collar(B, T, dc, cl * 0.55, cl * 0.55 + 0.03, 0.0, 0.097, { part: leg, mat: MAT.strut });
      collar(B, T, dc, cl - 0.05, cl + 0.01, 0.0, 0.094, { part: leg, mat: MAT.metal });
      const aft: V3 = norm(sub([1, 0, 0], mul(u, u[0])));            // aft, square to the strut
      const inb: V3 = norm(cross(u, aft));
      const inw: V3 = dot(inb, [0, -side, 0]) > 0 ? inb : mul(inb, -1);   // inboard, square to the strut
      // hydraulic lines down the aft face of the cylinder, looping onto the brake line at the knuckle
      for (const k of [0, 1]) {
        const off = add(mul(aft, 0.1), mul(inw, -0.025 + 0.05 * k));
        line(B, [add(add(T, mul(dc, 0.14)), add(off, mul(inw, 0.05))), add(add(T, mul(dc, 0.2)), off), add(add(T, mul(dc, cl - 0.08)), off)], 0.009, leg);
      }
      // 2026-12-11, from c_main_gear_close: two clamp bands with a dark data placard between them on the forward
      // face, and the tie-down ring (a round lug with a hole) high on the cylinder
      {
        const fwd = mul(aft, -1);
        for (const d of [cl * 0.42, cl * 0.74]) collar(B, T, dc, d, d + 0.018, 0.0, 0.096, { part: leg, mat: MAT.metal });
        const pc = add(add(T, mul(dc, cl * 0.58)), mul(fwd, 0.089));
        obox(B, frameAlong(pc, dc, fwd), -0.075, 0.075, -0.05, 0.05, -0.004, 0.003, { part: leg, mat: MAT.dark });
        const tc = add(add(T, mul(dc, cl * 0.30)), mul(fwd, 0.1));
        linkPlate(B, sub(tc, mul(fwd, 0.03)), add(tc, mul(fwd, 0.02)), 0.05, 0.016, inw, { part: leg, mat: MAT.strut });
        revolve(B, add(add(tc, mul(fwd, 0.04)), mul(inw, -0.012)), inw, [[0, 0.018], [0, 0.034], [0.024, 0.034], [0.024, 0.018], [0, 0.018]], { part: leg, mat: MAT.strut, seg: 14 });
      }
      // chrome piston, knuckle, axle beam out to the wheel
      revolve(B, Ob, u, [[0.04, 0], [0.04, 0.062], [0.62, 0.062], [0.62, 0]], { part: oleo, mat: MAT.hub, seg: 16 });
      const beamEnd = add(A, m([0, -0.16, 0]));
      const bd = norm(sub(beamEnd, Ob));
      revolve(B, sub(Ob, mul(bd, 0.075)), bd, [[0, 0], [0, 0.05], [0.03, 0.08], [0.13, 0.085], [0.17, 0.07], [0.19, 0]], { part: oleo, mat: MAT.strut, seg: 14 });
      strutRod(Ob, beamEnd, 0.06, oleo);
      collar(B, beamEnd, mul(bd, -1), -0.02, 0.02, 0.0, 0.085, { part: oleo, mat: MAT.strut });
      // spring-loaded rod (coil spring over a rod) from the knuckle along the beam to the axle housing, as in
      // c_main_gear_close, with its clevis ends
      {
        const a = add(add(Ob, mul(aft, -0.085)), [0, 0, 0.05]), b2 = add(add(beamEnd, mul(aft, -0.09)), [0, 0, 0.06]);
        rod(B, a, b2, 0.011, { part: oleo, mat: MAT.metal }, 8);
        const dl = norm(sub(b2, a)), L = Math.hypot(...sub(b2, a));
        const e1 = norm(cross(dl, [0, 0, 1])), e2 = cross(dl, e1);
        const coil: V3[] = [];
        for (let k = 0; k <= 72; k++) {
          const t = k / 72, th = t * Math.PI * 2 * 9;
          coil.push(add(add(a, mul(dl, L * (0.25 + 0.45 * t))), add(mul(e1, Math.cos(th) * 0.022), mul(e2, Math.sin(th) * 0.022))));
        }
        line(B, coil, 0.004, oleo, MAT.metal);
        for (const p of [a, b2]) collar(B, p, dl, -0.02, 0.02, 0.0, 0.02, { part: oleo, mat: MAT.strut }, 10);
      }
      // brake line from the piston foot along the beam to the brake housing
      line(B, [add(add(Ob, mul(u, 0.12)), mul(aft, 0.075)), add(Ob, mul(aft, 0.09)), add(add(mul(add(Ob, beamEnd), 0.5), mul(aft, 0.08)), [0, 0, 0.02]), add(beamEnd, add(mul(aft, 0.11), [0, 0, 0.03]))], 0.008, oleo);
      // torque links on the aft face: upper on the cylinder, lower on the knuckle; they fold as the oleo strokes
      // (kept close in: stowed flat they cleared the nacelle skin by 1-4 cm too little)
      {
        const tl0 = add(cBot, [0.05, 0, -0.02]), tl1 = add(Ob, [0.075, 0, 0.12]), tl2 = add(Ob, [0.04, 0, 0.02]);
        const up = B.part("mainTorqueUp" + R, tl0, sub(tl1, tl0)), lo = B.part("mainTorqueLo" + R, tl1, sub(tl2, tl1));
        linkPlate(B, tl0, tl1, 0.045, 0.02, inw, { part: up, mat: MAT.strut });
        linkPlate(B, tl1, tl2, 0.04, 0.02, inw, { part: lo, mat: MAT.strut });
        links.push({ kind: "fold", a: up, b: lo, leg: oleo, qPart: leg, Q: toBody(tl0), P0: toBody(tl2), K0: toBody(tl1), hint: norm(dirToBody(aft)) });
        Object.assign(id, { ["mainTorqueUp" + R]: up, ["mainTorqueLo" + R]: lo });
      }
      wheelDetail(B, A, M.r, M.w, 0.184, wh, { out: side, grooves: [0.16, 0.48], brakePart: oleo });
      // side brace: folds as the leg rises (it shortens over the whole stroke), knee bends up and aft
      {
        const Q = m(M.brace), P0 = legAt(-0.93, [0, -0.07, 0]);
        rod(B, add(P0, mul(aft, -0.05)), add(P0, mul(aft, 0.05)), 0.03, { part: leg, mat: MAT.strut }, 10);
        rod(B, add(Q, [-0.06, 0, 0]), add(Q, [0.06, 0, 0]), 0.035, { part: 0, mat: MAT.strut }, 10);
        const K0 = mul(add(Q, P0), 0.5);
        const up = B.part("mainBraceUp" + R, Q, sub(K0, Q)), lo = B.part("mainBraceLo" + R, K0, sub(P0, K0));
        ibeam(B, Q, K0, 0.075, 0.05, [0, 0, 1], { part: up, mat: MAT.strut });
        ibeam(B, K0, P0, 0.065, 0.045, [0, 0, 1], { part: lo, mat: MAT.strut });
        // lock link and its spring beside the knee
        rod(B, add(K0, [0.04, 0, 0.02]), add(mul(add(K0, P0), 0.5), [0.04, 0, 0.02]), 0.01, { part: lo, mat: MAT.metal }, 6);
        links.push({ kind: "fold", a: up, b: lo, leg, Q: toBody(Q), P0: toBody(P0), K0: toBody(K0), hint: norm(dirToBody([0.4, 0, 1])) });
        Object.assign(id, { ["mainBraceUp" + R]: up, ["mainBraceLo" + R]: lo });
      }
      // retraction actuator: outboard of the leg, extends to lift it
      {
        const Q = m(M.jack), P0 = legAt(-0.95, [0, 0.11, 0]);
        strutRod(legAt(-0.95), P0, 0.035, leg);
        rod(B, add(Q, [-0.05, 0, 0]), add(Q, [0.05, 0, 0]), 0.032, { part: 0, mat: MAT.strut }, 10);
        const L0 = Math.hypot(...sub(P0, Q));
        const cyl = B.part("mainJackCyl" + R, Q, sub(P0, Q)), rod2 = B.part("mainJackRod" + R, P0, sub(Q, P0));
        const dj = norm(sub(P0, Q));
        strutRod(Q, add(Q, mul(dj, L0 * 0.85)), 0.05, cyl);
        collar(B, Q, dj, L0 * 0.85 - 0.04, L0 * 0.85, 0.0, 0.056, { part: cyl, mat: MAT.metal });
        collar(B, Q, dj, 0.02, 0.06, 0.0, 0.056, { part: cyl, mat: MAT.strut });
        collar(B, Q, dj, 0.09, L0 * 0.75, 0.0, 0.058, { part: cyl, mat: MAT.metal }, 16);   // grey body with a data plate
        obox(B, frameAlong(add(Q, mul(dj, L0 * 0.45)), dj, [1, 0, 0]), -0.05, 0.05, -0.03, 0.03, 0.055, 0.061, { part: cyl, mat: MAT.dark });
        strutRod(P0, add(P0, mul(dj, -L0 * 0.8)), 0.03, rod2, MAT.hub);
        links.push({ kind: "jack", a: cyl, b: rod2, leg, Q: toBody(Q), P0: toBody(P0) });
        Object.assign(id, { ["mainJackCyl" + R]: cyl, ["mainJackRod" + R]: rod2 });
      }
    }
  }

  // ======================= store pylons (stations 2/3/5/7/8; the NASA 3-view jet is clean, so optional)
  if (opts.pylons ?? true) {
    const [v0, i0] = B.mark();
    for (const [y, L, Dp, W, ahead] of [[2.05, 2.45, 0.34, 0.12, 0.18], [3.35, 2.05, 0.28, 0.11, 0.14]]) {
      const le = wingLE(y);
      pylon(B, [le[0] - ahead, y, le[2] - 0.03], L, Dp, W, MAT.paint);
    }
    B.mirror(v0, i0);
    pylon(B, [9.75, 0, -0.45], 1.8, 0.2, 0.14, MAT.paint);
  }

  // ======================= arresting hook (under the tail, between the nozzles)
  {
    // LS 74-0171 side view: pivot under the aft fuselage at s 14.83, z -0.52 (in a small keel fairing), shank
    // stowed 15 deg nose-up to the point under the nozzles' lower lips (s 16.52, z -0.07)
    const piv: V3 = [14.83, 0, -0.52], tipP: V3 = [16.52, 0, -0.08];
    const hk = B.part("hook", piv, [0, -1, 0]);
    id.hook = hk;
    const L = Math.hypot(tipP[0] - piv[0], tipP[2] - piv[2]);
    revolve(B, piv, norm(sub(tipP, piv)), [[-0.05, 0.0], [-0.04, 0.045], [L - 0.12, 0.035], [L - 0.07, 0.05], [L, 0.0]], { part: hk, mat: MAT.strut, seg: 8 });
    box(B, [14.83, 0, -0.45], [0.22, 0.06, 0.08], { part: 0, mat: MAT.paint });
  }

  // ======================= stores: wingtip AIM-9s, optional 330 gal centreline tank
  if (opts.aim9 !== false) for (const side of [1, -1]) {
    const tipLE = wingLE(5.715);
    // nose 0.25 m ahead of the rail's, tails about level, beside the rail (top_34_flight, a C with AIM-9Ms)
    const o: V3 = [tipLE[0] - 1.40, 5.928 * side, tipLE[2] - 0.035];
    const fp = side > 0 ? id.foldR : id.foldL;
    const [mv0] = B.mark();
    // AIM-9M: 2.87 m, 127 mm body. Amber IR dome, guidance section with the double-delta canards, section joints,
    // warhead / fuze / motor bands (shader), the umbilical raceway on the launcher side, tail fins with rollerons,
    // motor nozzle (aim9_tips_deck: a Super Hornet, but the same missile)
    const R = 0.0635;
    revolve(B, o, [1, 0, 0], [[0.05, 0.048], [0.075, 0.058], [0.11, R], [2.83, R], [2.85, 0.056], [2.86, 0.045], [2.86, 0]], { part: fp, mat: MAT.missile, seg: 20 });
    revolve(B, o, [1, 0, 0], [[-0.002, 0], [0.012, 0.026], [0.03, 0.04], [0.052, 0.049]], { part: fp, mat: MAT.seeker, seg: 20 });
    for (const d of [0.58, 0.66, 1.03, 1.33]) {   // section joints: a thin raised ring with a groove either side
      revolve(B, add(o, [d, 0, 0]), [1, 0, 0], [[-0.006, R - 0.001], [-0.004, R + 0.0018], [0.004, R + 0.0018], [0.006, R - 0.001]], { part: fp, mat: MAT.missile, seg: 20 });
    }
    revolve(B, add(o, [2.86, 0, 0]), [1, 0, 0], [[0, 0.045], [-0.05, 0.03], [-0.05, 0]], { part: fp, mat: MAT.dark, seg: 14 });   // nozzle
    // raceway (umbilical cover) along the top-inboard side, facing the launcher
    const rw: V3 = [0, 0, 1];
    box(B, add(add(o, mul(rw, R)), [1.5, 0, 0]), [1.1, 0.008, 0.008], { part: fp, mat: MAT.missile });
    // hangers between the missile and the rail
    for (const d of [0.95, 1.85]) box(B, add(o, [d, -0.066 * side, 0]), [0.05, 0.012, 0.012], { part: fp, mat: MAT.strut });
    // canards: double delta (steep forward strake, then a less swept main panel, clipped tip), and the
    // tail fins: swept LE, square trailing edge, rolleron wheel in the outer aft corner
    for (let k = 0; k < 4; k++) {
      const a = (k * 90 + 45) * D;
      const d: V3 = [0, Math.cos(a), Math.sin(a)];
      const t3 = norm(cross(d, [1, 0, 0]));
      fin(B, add(o, add([0.30, 0, 0], mul(d, R - 0.003))), d, 0.26, 0.15, 0.07, 0.005);
      fin(B, add(o, add([0.45, 0, 0], mul(d, R + 0.064))), d, 0.09, 0.05, 0.125, 0.005);
      fin(B, add(o, add([2.42, 0, 0], mul(d, R - 0.003))), d, 0.40, 0.27, 0.24, 0.006);
      const rc = add(o, add([2.765, 0, 0], mul(d, R + 0.20)));
      revolve(B, add(rc, mul(t3, -0.007)), t3, [[0, 0], [0, 0.036], [0.003, 0.04], [0.011, 0.04], [0.014, 0.036], [0.014, 0]], { part: fp, mat: MAT.strut, seg: 16 });
    }
    B.reassign(mv0, fp);   // fins were built on part 0
  }
  if (opts.tank) {
    revolve(B, [7.6, 0, -0.98], [1, 0, 0], [[0, 0], [0.25, 0.18], [0.9, 0.31], [2.6, 0.32], [3.5, 0.24], [4.1, 0.05], [4.15, 0]], { part: 0, mat: MAT.paint, seg: 24 });
    box(B, [9.5, 0, -0.7], [0.7, 0.03, 0.12], { part: 0, mat: MAT.paint });
  }

  // ======================= in-flight refuelling probe (right side, ahead of the windscreen)
  {
    const pr = B.part("probe", PROBE_PIV, cross(PROBE_STOW, PROBE_EXT));
    id.probe = pr;
    revolve(B, PROBE_PIV, PROBE_STOW, [[0, 0.0], [0.01, 0.05], [1.55, 0.045], [1.62, 0.03]], { part: pr, mat: MAT.paint, seg: 12 });
    revolve(B, PROBE_PIV, PROBE_STOW, [[1.62, 0.03], [1.76, 0.03], [1.80, 0.052], [1.86, 0.04], [1.90, 0.02], [1.91, 0.0]], { part: pr, mat: MAT.strut, seg: 12 });
  }

  // ======================= fine detail from the reference photos (details.ts)
  airframeDetails(B, { id, wing: wingPF, wingU: uOf, fold: FOLD, fin: pfs.fin, rud: { u0: 0.06, u1: 0.56, x: 0.72 }, stab: pfs.stab });

  // ======================= small details
  // pitot probes (both sides of the nose), AoA probes, gun muzzle blast plate, UHF blade antennas
  for (const side of [1, -1]) {
    revolve(B, [2.62, 0.43 * side, 0.18], [-1, 0.25 * side, 0], [[0, 0.012], [0.32, 0.01], [0.34, 0.0]], { part: 0, mat: MAT.strut, seg: 6 });
    fin(B, [3.05, 0.444 * side, 0.36], [0, side, 0.3], 0.07, 0.03, 0.05, 0.004);
  }
  // (gun muzzle: details.ts, round port + gas slots since 2026-12-11)
  fin(B, [7.6, 0, 1.255], [0, 0, 1], 0.24, 0.12, 0.17, 0.008);       // dorsal UHF/IFF blade
  fin(B, [9.2, 0, -0.372], [0, 0, -1], 0.22, 0.10, 0.14, 0.008);      // belly blade
  // nav lights: LEX sides (red left / green right are chosen in the shader by y sign), tail
  // (on the LEX edge itself: until 2026-12-06 they sat at y 1.27, 15 cm outboard of the edge, in mid-air)
  // (2026-12-12 night: now teardrop lenses in details.ts, with the wing-tip position lights, strobes and tail light)

  // ---------- package
  const vertices = new Float32Array(B.v);
  const all = B.i;
  // move the glass range to the end of the index buffer
  const g = all.slice(glass.start, glassEnd);
  let rest = all.slice(0, glass.start).concat(all.slice(glassEnd));
  // cut the cockpit opening: the fuselage loft closes over the pit at the canopy rail (a "lid" at z 0.91-1.13);
  // the interior is the separate cockpit model (src/cockpit), so drop airframe skin triangles inside it
  {
    const inPit = (k: number) => {
      const o = k * STRIDE, s = CG_STATION - B.v[o], y = B.v[o + 1], z = CG_Z - B.v[o + 2];
      return B.v[o + 8] === 0 && B.v[o + 9] === MAT.paint && s > 4.0 && s < 5.74 && Math.abs(y) < CAN_W(s) + 0.005 && z > CAN_SILL(s) - 0.04;
    };
    const keep: number[] = [];
    for (let t = 0; t < rest.length; t += 3) if (!(inPit(rest[t]) && inPit(rest[t + 1]) && inPit(rest[t + 2]))) keep.push(rest[t], rest[t + 1], rest[t + 2]);
    rest = keep;
  }
  const indices = new Uint32Array(rest.concat(g));
  const names = Object.fromEntries(B.parts.map((p, k) => [p.name, k]));
  void names;
  return { vertices, indices, parts: B.parts, glassStart: rest.length, bounds: 11, links };
}

/** thin trapezoidal fin: root at p (model), extends along d by span; chord root/tip; sweep */
function fin(B: Builder, p: V3, d: V3, cr: number, sweep: number, span: number, t: number) {
  const dd = norm(d);
  const tdir = norm(cross(dd, [1, 0, 0]));
  const pf: Planform = {
    le: (u) => add(p, add(mul(dd, u * span), [u * sweep, 0, 0])),
    chord: (u) => lerp(cr, Math.max(cr - sweep - 0.02, cr * 0.25), u),
    cdir: [1, 0, 0], tdir, t: () => t / cr * 1.5,
  };
  surfacePatch(B, pf, 0, 1, 0, 1, { part: 0, mat: MAT.missile, uvk: UVK.none, nu: 1, nx: 4 });
}

// ---------------------------------------------------------------- ambient occlusion bake (voxel ray march)
/** Per-vertex sky visibility (cosine-weighted) from a voxelisation of the mesh, written into the ao slot. */
export function bakeAO(m: JetMesh, rays = 40) {
  const V = m.vertices, I = m.indices, n = V.length / STRIDE;
  const vox = 0.06;
  let mn = [1e9, 1e9, 1e9], mx = [-1e9, -1e9, -1e9];
  for (let k = 0; k < n; k++) for (let c = 0; c < 3; c++) { mn[c] = Math.min(mn[c], V[k * STRIDE + c]); mx[c] = Math.max(mx[c], V[k * STRIDE + c]); }
  mn = mn.map((x) => x - 0.5); mx = mx.map((x) => x + 0.5);
  const dim = [0, 1, 2].map((c) => Math.ceil((mx[c] - mn[c]) / vox));
  const grid = new Uint8Array(dim[0] * dim[1] * dim[2]);
  const idx = (x: number, y: number, z: number) => (z * dim[1] + y) * dim[0] + x;
  // rasterise triangles by surface sampling (glass excluded: light passes through it)
  for (let t = 0; t < m.glassStart; t += 3) {
    const a = I[t] * STRIDE, b = I[t + 1] * STRIDE, c = I[t + 2] * STRIDE;
    const mat = V[a + 9];
    if (mat === MAT.glass) continue;
    const P = (o: number) => [V[o], V[o + 1], V[o + 2]];
    const pa = P(a), pb = P(b), pc = P(c);
    const e = Math.max(Math.hypot(pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]), Math.hypot(pc[0] - pa[0], pc[1] - pa[1], pc[2] - pa[2]), Math.hypot(pc[0] - pb[0], pc[1] - pb[1], pc[2] - pb[2]));
    const st = Math.max(1, Math.ceil(e / (vox * 0.5)));
    for (let i = 0; i <= st; i++) for (let j = 0; j <= st - i; j++) {
      const u = i / st, v = j / st, w = 1 - u - v;
      const x = Math.floor((pa[0] * w + pb[0] * u + pc[0] * v - mn[0]) / vox);
      const y = Math.floor((pa[1] * w + pb[1] * u + pc[1] * v - mn[1]) / vox);
      const z = Math.floor((pa[2] * w + pb[2] * u + pc[2] * v - mn[2]) / vox);
      grid[idx(x, y, z)] = 1;
    }
  }
  // fixed ray set (cosine-weighted hemisphere around +z, rotated per vertex)
  const dirs: V3[] = [];
  for (let k = 0; k < rays; k++) {
    const u = (k + 0.5) / rays, phi = k * 2.399963;
    const r = Math.sqrt(u);
    dirs.push([r * Math.cos(phi), r * Math.sin(phi), Math.sqrt(1 - u)]);
  }
  const maxD = 2.5, step = vox * 0.9;
  for (let k = 0; k < n; k++) {
    const o = k * STRIDE;
    if (V[o + 9] === MAT.glass) { V[o + 11] = 1; continue; }
    const p: V3 = [V[o], V[o + 1], V[o + 2]];
    const nn: V3 = [V[o + 3], V[o + 4], V[o + 5]];
    const t1 = norm(Math.abs(nn[0]) < 0.9 ? cross(nn, [1, 0, 0]) : cross(nn, [0, 1, 0]));
    const t2 = cross(nn, t1);
    let vis = 0;
    for (const d of dirs) {
      const dir: V3 = add(add(mul(t1, d[0]), mul(t2, d[1])), mul(nn, d[2]));
      let hit = false;
      for (let s = vox * 2.2; s < maxD; s += step) {
        const x = Math.floor((p[0] + dir[0] * s - mn[0]) / vox), y = Math.floor((p[1] + dir[1] * s - mn[1]) / vox), z = Math.floor((p[2] + dir[2] * s - mn[2]) / vox);
        if (x < 0 || y < 0 || z < 0 || x >= dim[0] || y >= dim[1] || z >= dim[2]) break;
        if (grid[idx(x, y, z)]) { hit = true; break; }
      }
      if (!hit) vis++;
    }
    V[o + 11] = vis / rays;
  }
}
