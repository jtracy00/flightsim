// Towers, masts, poles, stacks, tanks and transmission pylons from the FAA Digital Obstacle File (WORKPLAN 6.4,
// tools/rb/obstacles.py): built here as real lattice geometry at the surveyed height, standing on the finest
// resident ground, with obstruction lights (FAA AC 70/7460-1: red L-864 flashing at night, medium white strobes by
// day on dual systems) in the emissive pass.
import { DEPTH_FORMAT, HDR_FORMAT, MSAA, SCENE_PRELUDE } from "./frame";
import { buffer, shader } from "./gpu";
import type { Drawable, FrameContext } from "./renderer";
import type { World } from "./world";
import wgsl from "./shaders/obstacles.wgsl?raw";

export interface PowerLine { kind: "transmission" | "distribution"; pts: number[][]; wire_m: number; spacing_m?: number; pylons: number[][] }
export interface Bridge { cls: number; width_m: number; pts: number[][]; clear_m: number; len_m: number; long?: number; towers?: number[][] }
export interface Obstacle { type: string; kind: string; x: number; y: number; agl_m: number; light: string; mark?: string }

type V3 = [number, number, number];
const STEEL: V3 = [0.36, 0.37, 0.38];
const ORANGE: V3 = [0.78, 0.18, 0.03];
const WHITE: V3 = [0.72, 0.72, 0.7];
const CONCRETE: V3 = [0.42, 0.4, 0.37];

class Builder {
  v: number[] = [];
  i: number[] = [];
  lights: number[] = [];
  wires: number[] = [];
  /** a square beam from a to b, t thick */
  beam(a: V3, b: V3, t: number, c: V3) {
    const d: V3 = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    const l = Math.hypot(...d) || 1;
    const f: V3 = [d[0] / l, d[1] / l, d[2] / l];
    const up: V3 = Math.abs(f[2]) > 0.9 ? [1, 0, 0] : [0, 0, 1];
    const u = norm(cross(f, up)), w = cross(u, f);
    const h = t / 2;
    const corner = (p: V3, su: number, sw: number): V3 => [p[0] + (u[0] * su + w[0] * sw) * h, p[1] + (u[1] * su + w[1] * sw) * h, p[2] + (u[2] * su + w[2] * sw) * h];
    const sides: [number, number, number, number, V3][] = [[1, -1, 1, 1, u], [1, 1, -1, 1, w], [-1, 1, -1, -1, [-u[0], -u[1], -u[2]]], [-1, -1, 1, -1, [-w[0], -w[1], -w[2]]]];
    for (const [s0, t0, s1, t1, n] of sides) this.quad(corner(a, s0, t0), corner(b, s0, t0), corner(b, s1, t1), corner(a, s1, t1), n, c);
  }
  quad(a: V3, b: V3, c: V3, d: V3, n: V3, col: V3) {
    const k = this.v.length / 9;
    for (const p of [a, b, c, d]) this.v.push(p[0], p[1], p[2], n[0], n[1], n[2], col[0], col[1], col[2]);
    this.i.push(k, k + 1, k + 2, k, k + 2, k + 3);
  }
  /** a tapered round shaft (n sides) from z0 to z1 at (x, y) */
  shaft(x: number, y: number, z0: number, z1: number, r0: number, r1: number, col: (z: number) => V3, n = 12, bands = 1) {
    for (let b = 0; b < bands; b++) {
      const za = z0 + (z1 - z0) * b / bands, zb = z0 + (z1 - z0) * (b + 1) / bands;
      const ra = r0 + (r1 - r0) * b / bands, rb = r0 + (r1 - r0) * (b + 1) / bands;
      const c = col((za + zb) / 2);
      for (let k = 0; k < n; k++) {
        const a0 = k / n * Math.PI * 2, a1 = (k + 1) / n * Math.PI * 2, am = (a0 + a1) / 2;
        this.quad([x + Math.cos(a0) * ra, y + Math.sin(a0) * ra, za], [x + Math.cos(a1) * ra, y + Math.sin(a1) * ra, za],
          [x + Math.cos(a1) * rb, y + Math.sin(a1) * rb, zb], [x + Math.cos(a0) * rb, y + Math.sin(a0) * rb, zb], [Math.cos(am), Math.sin(am), 0], c);
      }
      if (b === bands - 1) for (let k = 0; k < n; k++) {
        const a0 = k / n * Math.PI * 2, a1 = (k + 1) / n * Math.PI * 2;
        this.quad([x, y, zb], [x + Math.cos(a0) * rb, y + Math.sin(a0) * rb, zb], [x + Math.cos(a1) * rb, y + Math.sin(a1) * rb, zb], [x, y, zb], [0, 0, 1], c);
      }
    }
  }
  light(p: V3, kind: number) { this.lights.push(p[0], p[1], p[2], kind); }
}
const cross = (a: V3, b: V3): V3 => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const norm = (a: V3): V3 => { const l = Math.hypot(...a) || 1; return [a[0] / l, a[1] / l, a[2] / l]; };

/** FAA paint: alternate aviation orange and white bands, each 1/7 of the height, orange at both ends */
const bandsOf = (h: number, painted: boolean) => (z: number): V3 => {
  if (!painted) return STEEL;
  return Math.floor(Math.max(0, Math.min(6.999, z / h * 7))) % 2 === 0 ? ORANGE : WHITE;
};

/** Lattice: n legs (3 or 4) on a circle of radius rb at the base tapering to rt, panels about as tall as wide,
 *  horizontals and one X of diagonals per face. */
function lattice(B: Builder, x: number, y: number, z: number, h: number, legs: number, rb: number, rt: number, tLeg: number, col: (z: number) => V3, rot = 0) {
  const at = (k: number, zz: number): V3 => {
    const r = rb + (rt - rb) * (zz / h), a = rot + (k / legs) * Math.PI * 2;
    return [x + Math.cos(a) * r, y + Math.sin(a) * r, z + zz];
  };
  let zz = 0;
  const panels: number[] = [0];
  while (zz < h - 0.5) {
    const r = rb + (rt - rb) * (zz / h);
    zz = Math.min(h, zz + Math.max(1.2, 2 * r * Math.sin(Math.PI / legs) * 1.1));
    panels.push(zz);
  }
  for (let p = 0; p + 1 < panels.length; p++) {
    const z0 = panels[p], z1 = panels[p + 1], c = col((z0 + z1) / 2);
    for (let k = 0; k < legs; k++) {
      const a0 = at(k, z0), a1 = at(k, z1), b0 = at((k + 1) % legs, z0), b1 = at((k + 1) % legs, z1);
      B.beam(a0, a1, tLeg, c);
      B.beam(a1, b1, tLeg * 0.6, c);
      B.beam(a0, b1, tLeg * 0.45, c);
      B.beam(b0, a1, tLeg * 0.45, c);
    }
  }
}

function build(B: Builder, o: Obstacle, z: number) {
  const h = o.agl_m, x = o.x, y = o.y;
  const painted = o.mark === "P" || ((o.mark == null || o.mark === "U") && h >= 61 && (o.light === "R" || o.light === "U"));
  const col = bandsOf(h, painted);
  const lit = o.light !== "N" && o.light !== "U";
  const day = o.light === "D" || o.light === "W" || o.light === "H" || o.light === "M";
  const topLight = () => { if (lit) B.light([x, y, z + h + 0.4], day ? 2 : 1); };
  // intermediate side lights at about half height on structures over 45 m (AC 70/7460-1 L-810 levels)
  const sideLights = (r: number) => {
    if (!lit || h < 45) return;
    for (let k = 0; k < 3; k++) { const a = k / 3 * Math.PI * 2; B.light([x + Math.cos(a) * r, y + Math.sin(a) * r, z + h * 0.5], 0); }
  };
  if (o.kind === "mast") {
    // guyed mast: constant triangular section ~1.8 m, guys at 1/3, 2/3 and the top to anchors 0.6 h out
    lattice(B, x, y, z, h, 3, 1.05, 1.05, 0.14, col);
    for (const f of [0.33, 0.66, 0.95]) for (let k = 0; k < 3; k++) {
      const a = (k / 3) * Math.PI * 2 + 0.3, R = h * (0.35 + 0.25 * f);
      B.beam([x + Math.cos(a) * R, y + Math.sin(a) * R, z], [x + Math.cos(a) * 1.05, y + Math.sin(a) * 1.05, z + h * f], 0.035, [0.3, 0.3, 0.3]);
    }
    B.shaft(x, y, z + h, z + h + 2, 0.12, 0.06, () => STEEL, 6);
    topLight(); sideLights(1.2);
  } else if (o.kind === "lattice") {
    // self-supporting (cell / two-way radio) tower: three legs, base ~h/7 across tapering to ~1.5 m, sector
    // antenna frame near the top
    const rb = Math.max(1.2, h * 0.075), rt = 0.85;
    lattice(B, x, y, z, h, 3, rb, rt, Math.max(0.1, h * 0.004), col);
    if (h > 15) for (let k = 0; k < 3; k++) {
      const a = (k / 3) * Math.PI * 2 + Math.PI / 3, r = 1.6;
      const cx = x + Math.cos(a) * r, cy = y + Math.sin(a) * r;
      for (const s of [-0.6, 0, 0.6]) {
        const px = cx - Math.sin(a) * s, py = cy + Math.cos(a) * s;
        B.beam([px, py, z + h - 3.4], [px, py, z + h - 1.0], 0.3, WHITE);
      }
      B.beam([x, y, z + h - 2.2], [cx, cy, z + h - 2.2], 0.1, STEEL);
    }
    topLight(); sideLights(rb * 0.5 + 0.5);
  } else if (o.kind === "pylon") {
    // transmission tower: four legs, square, waist and crossarms (double circuit)
    const rb = Math.max(2.2, h * 0.16), rt = Math.max(0.6, h * 0.04);
    lattice(B, x, y, z, h, 4, rb, rt, Math.max(0.12, h * 0.006), () => STEEL, Math.PI / 4);
    for (const f of [0.62, 0.78, 0.94]) {
      const span = h * (f > 0.9 ? 0.2 : 0.28);
      B.beam([x - span, y, z + h * f], [x + span, y, z + h * f], 0.25, STEEL);
      for (const s of [-1, 1]) B.beam([x + s * span, y, z + h * f], [x + s * span, y, z + h * f - 1.8], 0.12, [0.55, 0.5, 0.45]);
    }
    topLight();
  } else if (o.kind === "stack") {
    const r = Math.max(1.2, h * 0.035);
    B.shaft(x, y, z, z + h, r * 1.3, r, painted || h >= 61 ? bandsOf(h, true) : () => CONCRETE, 16, painted || h >= 61 ? 7 : 1);
    topLight(); sideLights(r + 0.2);
  } else if (o.kind === "tank") {
    if (h > 15) {
      // elevated water tower: column and bowl
      // a flared foot, a slim column and a flattened ball: the common municipal shape
      const R = Math.min(11, Math.max(4.5, h * 0.17)), zc = z + h - R * 0.82, c = Math.max(1.2, R * 0.2), V = (zz: number) => () => (zz > 0.2 ? WHITE : [0.62, 0.64, 0.66] as V3);
      B.shaft(x, y, z, z + h * 0.06, c * 2.1, c * 1.3, V(1), 24); B.shaft(x, y, z + h * 0.06, z + h * 0.16, c * 1.3, c, V(1), 24);
      B.shaft(x, y, z + h * 0.16, zc - R * 0.62, c, c, V(1), 24); B.shaft(x, y, zc - R * 1.0, zc - R * 0.74, c, c * 1.9, V(1), 24);
      const N = 12;
      for (let k = 0; k < N; k++) { const a = -1.2 + (2.75 * k) / N, b = -1.2 + (2.75 * (k + 1)) / N; B.shaft(x, y, zc + Math.sin(a) * R * 0.82, zc + Math.sin(b) * R * 0.82, Math.max(0.05, Math.cos(a) * R), Math.max(0.05, Math.cos(b) * R), V(1), 28); }
      B.shaft(x, y, z + h - 0.1, z + h + 1.1, 0.35, 0.35, V(0), 8);
    } else B.shaft(x, y, z, z + h, Math.max(3, h * 0.9), Math.max(3, h * 0.9), () => WHITE, 24);
    topLight();
  } else if (o.kind === "turbine") {
    B.shaft(x, y, z, z + h * 0.66, 2.2, 1.3, () => WHITE, 16);
    const hub: V3 = [x, y, z + h * 0.66];
    B.beam([x, y - 1.5, hub[2]], [x, y + 6, hub[2]], 2.6, WHITE);
    for (let k = 0; k < 3; k++) {
      const a = (k / 3) * Math.PI * 2 + 0.4, R = h * 0.34;
      B.beam([x, y - 1.8, hub[2]], [x + Math.cos(a) * R, y - 1.8, hub[2] + Math.sin(a) * R], 1.2, WHITE);
    }
    if (lit) B.light([x, y, hub[2] + 1.6], day ? 2 : 1);
  } else {
    // pole / monopole / antenna
    const r = Math.max(0.3, h * 0.012);
    B.shaft(x, y, z, z + h, r * 1.6, r, col, 12, painted ? 7 : 1);
    if (o.type.includes("TOWER") || o.type === "POLE") for (let k = 0; k < 3; k++) {
      const a = (k / 3) * Math.PI * 2, px = x + Math.cos(a) * (r + 0.5), py = y + Math.sin(a) * (r + 0.5);
      B.beam([px, py, z + h - 2.6], [px, py, z + h - 0.3], 0.28, WHITE);
    }
    topLight();
  }
}

const WOOD: V3 = [0.2, 0.15, 0.1];

/** One support of a power line, facing across the line (d: unit direction along it); returns the conductor
 *  attachment points in a fixed order so consecutive supports string the same wires. */
function support(B: Builder, l: PowerLine, x: number, y: number, z: number, h: number, d: [number, number]): V3[] {
  const n: [number, number] = [-d[1], d[0]];
  const P = (s: number, zz: number): V3 => [x + n[0] * s, y + n[1] * s, z + zz];
  if (l.kind === "distribution") {
    // wood pole, one crossarm, three phases (two on the arm, one on the pole top) and a neutral lower down
    const ph = h;
    B.shaft(x, y, z, z + ph + 0.4, 0.16, 0.12, () => WOOD, 8);
    B.beam(P(-1.2, ph - 0.3), P(1.2, ph - 0.3), 0.1, WOOD);
    return [P(-1.1, ph - 0.1), P(1.1, ph - 0.1), P(0, ph + 0.5), P(0.2, ph - 2.2)];
  }
  if (h < 30 && (l.spacing_m ?? 300) < 220) {
    // steel monopole (sub-transmission along roads): alternating davit arms, three phases and a shield wire
    B.shaft(x, y, z, z + h, 0.45, 0.22, () => STEEL, 12);
    const arms: [number, number][] = [[1.8, h - 1.5], [-1.8, h - 3.5], [1.8, h - 5.5]];
    for (const [s, zz] of arms) B.beam(P(0, zz), P(s, zz), 0.14, STEEL);
    return [...arms.map(([s, zz]) => P(s, zz - 1.2)), P(0, h + 0.2)];
  }
  // lattice pylon, square, double circuit: three crossarms, insulator strings, a shield-wire peak
  const rb = Math.max(2.2, h * 0.16), rt = Math.max(0.6, h * 0.04);
  lattice(B, x, y, z, h, 4, rb, rt, Math.max(0.12, h * 0.006), () => STEEL, Math.atan2(d[1], d[0]) + Math.PI / 4);
  const out: V3[] = [];
  for (const f of [0.62, 0.78, 0.94]) {
    const span = h * (f > 0.9 ? 0.2 : 0.28);
    B.beam(P(-span, h * f), P(span, h * f), 0.25, STEEL);
    for (const s of [-1, 1]) {
      B.beam(P(s * span, h * f), P(s * span, h * f - 2.2), 0.14, [0.6, 0.55, 0.5]);
      out.push(P(s * span, h * f - 2.2));
    }
  }
  B.beam(P(0, h), P(0, h + 3), 0.2, STEEL);
  out.push(P(0, h + 3));
  return out;
}

/** a hanging conductor between two attachment points: a parabola with the given sag at mid-span */
function wire(B: Builder, a: V3, b: V3, sag: number, r: number) {
  const N = 10;
  let p0 = a;
  for (let k = 1; k <= N; k++) {
    const t = k / N;
    const p1: V3 = [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t - 4 * sag * t * (1 - t)];
    B.wires.push(p0[0], p0[1], p0[2], r, p1[0], p1[1], p1[2], 0);
    p0 = p1;
  }
}

function buildLine(B: Builder, l: PowerLine, zAt: (x: number, y: number) => number) {
  const P = l.pylons;
  const dirAt = (k: number): [number, number] => {
    const a = P[Math.max(0, k - 1)], b = P[Math.min(P.length - 1, k + 1)];
    const dx = b[0] - a[0], dy = b[1] - a[1], L = Math.hypot(dx, dy) || 1;
    return [dx / L, dy / L];
  };
  let prev: V3[] | undefined;
  P.forEach((p, k) => {
    const att = support(B, l, p[0], p[1], zAt(p[0], p[1]), p[2], dirAt(k));
    if (prev) {
      const span = Math.hypot(p[0] - P[k - 1][0], p[1] - P[k - 1][1]);
      const sag = span * (l.kind === "distribution" ? 0.012 : 0.03);
      for (let i = 0; i < Math.min(att.length, prev.length); i++) wire(B, prev[i], att[i], sag, l.kind === "distribution" ? 0.01 : 0.015);
    }
    prev = att;
  });
}

const DECK: V3 = [0.09, 0.09, 0.09];
const CONC: V3 = [0.5, 0.48, 0.44];

/** A road bridge: deck slab (asphalt top, concrete edges and soffit), parapets, and piers every ~20 m down to the
 *  ground on spans over 24 m (the abutments are the embankment ends). */
function buildBridge(B: Builder, br: Bridge, zAt: (x: number, y: number) => number) {
  if (br.long) { buildLong(B, br, zAt); return; }
  const P = br.pts;
  const hw = br.width_m / 2 + 0.6, th = 0.9;
  let acc = 0, nextPier = 20;
  for (let k = 0; k + 1 < P.length; k++) {
    const a = P[k], b = P[k + 1];
    const dx = b[0] - a[0], dy = b[1] - a[1], L = Math.hypot(dx, dy) || 1;
    const nx = -dy / L, ny = dx / L;
    const A = (s: number, dz: number): V3 => [a[0] + nx * s, a[1] + ny * s, a[2] + dz];
    const Bp = (s: number, dz: number): V3 => [b[0] + nx * s, b[1] + ny * s, b[2] + dz];
    const up: V3 = [0, 0, 1], dn: V3 = [0, 0, -1];
    B.quad(A(-hw, 0.02), Bp(-hw, 0.02), Bp(hw, 0.02), A(hw, 0.02), up, DECK);              // running surface
    B.quad(A(hw, -th), Bp(hw, -th), Bp(-hw, -th), A(-hw, -th), dn, CONC);                  // soffit
    B.quad(A(hw, 0.02), Bp(hw, 0.02), Bp(hw, -th), A(hw, -th), [nx, ny, 0], CONC);
    B.quad(A(-hw, -th), Bp(-hw, -th), Bp(-hw, 0.02), A(-hw, 0.02), [-nx, -ny, 0], CONC);
    for (const s of [-1, 1]) B.beam(A(s * (hw - 0.2), 0.45), Bp(s * (hw - 0.2), 0.45), 0.4, CONC);   // jersey parapets
    if (br.len_m > 24) {
      while (acc + L >= nextPier && nextPier < br.len_m - 6) {
        const t = (nextPier - acc) / L;
        const x = a[0] + dx * t, y = a[1] + dy * t, z = a[2] + (b[2] - a[2]) * t;
        const g = zAt(x, y);
        if (z - th - g > 1) for (const s of [-hw * 0.55, hw * 0.55]) B.shaft(x + nx * s, y + ny * s, g - 0.5, z - th, 0.45, 0.45, () => CONC, 10);
        nextPier += 20;
      }
    }
    acc += L;
  }
}

const IRON: V3 = [0.17, 0.19, 0.21];

/** A long bridge traced through the lidar (tools/rb/bridges.py find_long): the deck at its measured heights on piers;
 *  with two towers, a suspension bridge: cables from tower top to tower top, down to the deck at mid-span and behind. */
function buildLong(B: Builder, br: Bridge, zAt: (x: number, y: number) => number) {
  const P = br.pts as V3[], n = P.length, hw = br.width_m / 2;
  const s = [0];
  for (let k = 1; k < n; k++) s.push(s[k - 1] + Math.hypot(P[k][0] - P[k - 1][0], P[k][1] - P[k - 1][1]));
  const side = P.map((_, k): [number, number] => {
    const a = P[Math.max(0, k - 1)], b = P[Math.min(n - 1, k + 1)], L = Math.hypot(b[0] - a[0], b[1] - a[1]) || 1;
    return [-(b[1] - a[1]) / L, (b[0] - a[0]) / L];
  });
  /** the deck at distance d along it, q metres to the left, dz up */
  const at = (d: number, q: number, dz: number): V3 => {
    let k = 1;
    while (k < n - 1 && s[k] < d) k++;
    const t = Math.min(1, Math.max(0, (d - s[k - 1]) / ((s[k] - s[k - 1]) || 1))), a = P[k - 1], b = P[k];
    const nx = side[k - 1][0] * (1 - t) + side[k][0] * t, ny = side[k - 1][1] * (1 - t) + side[k][1] * t;
    return [a[0] + (b[0] - a[0]) * t + nx * q, a[1] + (b[1] - a[1]) * t + ny * q, a[2] + (b[2] - a[2]) * t + dz];
  };
  const T = (br.towers ?? []).map((t) => {
    let k = 0;
    for (let i = 1; i < n; i++) if (Math.hypot(P[i][0] - t[0], P[i][1] - t[1]) < Math.hypot(P[k][0] - t[0], P[k][1] - t[1])) k = i;
    return { d: s[k], z: t[2] };
  }).sort((a, b) => a.d - b.d);
  const hung = T.length === 2, main = hung ? T[1].d - T[0].d : 0, back = 0.5 * main;
  const th = hung ? 4.5 : 2.2, body = hung ? IRON : CONC;
  const up: V3 = [0, 0, 1], dn: V3 = [0, 0, -1];
  for (let k = 0; k + 1 < n; k++) {
    const A = (q: number, dz: number): V3 => [P[k][0] + side[k][0] * q, P[k][1] + side[k][1] * q, P[k][2] + dz];
    const C = (q: number, dz: number): V3 => [P[k + 1][0] + side[k + 1][0] * q, P[k + 1][1] + side[k + 1][1] * q, P[k + 1][2] + dz];
    const nl: V3 = [side[k][0], side[k][1], 0], nr: V3 = [-side[k][0], -side[k][1], 0];
    B.quad(A(-hw, 0), C(-hw, 0), C(hw, 0), A(hw, 0), up, DECK);
    B.quad(A(hw, -th), C(hw, -th), C(-hw, -th), A(-hw, -th), dn, body);
    B.quad(A(hw, 0), C(hw, 0), C(hw, -th), A(hw, -th), nl, body);
    B.quad(A(-hw, -th), C(-hw, -th), C(-hw, 0), A(-hw, 0), nr, body);
    for (const q of br.width_m > 16 ? [-hw + 0.3, 0, hw - 0.3] : [-hw + 0.3, hw - 0.3]) B.beam(A(q, 0.5), C(q, 0.5), 0.5, body);
  }
  // piers, none where the cables carry the deck
  for (let d = 25; d < s[n - 1] - 10; d += 45) {
    if (hung && d > T[0].d - back && d < T[1].d + back) continue;
    for (const q of [-hw * 0.6, hw * 0.6]) {
      const p = at(d, q, -th), g = zAt(p[0], p[1]);
      if (p[2] - g > 1) B.shaft(p[0], p[1], g - 2, p[2], 1.2, 1.2, () => CONC, 10);
    }
    if (hw > 6) B.beam(at(d, -hw * 0.85, -th - 0.8), at(d, hw * 0.85, -th - 0.8), 1.6, CONC);
  }
  // abutments close the ends down to the ground
  for (const d of [0, s[n - 1]]) {
    const l = at(d, hw, 0), r = at(d, -hw, 0), gl = zAt(l[0], l[1]) - 1, gr = zAt(r[0], r[1]) - 1;
    const e = d ? n - 1 : 0, f = d ? 1 : -1;
    if (l[2] - gl > 1.5) B.quad(l, r, [r[0], r[1], gr], [l[0], l[1], gl], [side[e][1] * f, -side[e][0] * f, 0], CONC);
  }
  if (!hung) return;
  for (const t of T) {
    const z0 = at(t.d, 0, 0)[2], g = zAt(at(t.d, 0, 0)[0], at(t.d, 0, 0)[1]);
    for (const q of [-hw, hw]) {
      const a = at(t.d, q, 0);
      B.beam([a[0], a[1], g - 3], [a[0], a[1], t.z], 5, IRON);
      B.beam([a[0], a[1], g - 3], [a[0], a[1], g + 4], 11, CONC);
    }
    for (const z of [t.z - 3, (t.z + z0) / 2 + 6, z0 - th - 2]) B.beam(at(t.d, -hw, z - z0), at(t.d, hw, z - z0), 4, IRON);
  }
  const top = (T[0].z + T[1].z) / 2, N = 40;
  for (const q of [-hw * 0.96, hw * 0.96]) {
    const h = (d: number): V3 => {                               // the cable over the deck's edge at d
      const p = at(d, q, 0), mid = at((T[0].d + T[1].d) / 2, 0, 0)[2] + 2.5;
      if (d >= T[0].d && d <= T[1].d) { const u = (2 * (d - T[0].d)) / main - 1; return [p[0], p[1], mid + (top - mid) * u * u]; }
      const u = d < T[0].d ? (T[0].d - d) / back : (d - T[1].d) / back, end = at(d < T[0].d ? T[0].d - back : T[1].d + back, 0, 1)[2];
      return [p[0], p[1], end + (top - end) * (1 - u) * (1 - 0.35 * u)];
    };
    const from = Math.max(0, T[0].d - back), to = Math.min(s[n - 1], T[1].d + back);
    for (let k = 0; k < 2 * N; k++) B.beam(h(from + (to - from) * k / (2 * N)), h(from + (to - from) * (k + 1) / (2 * N)), 0.6, IRON);
    for (let d = from + 8; d < to; d += 12) { const c = h(d), p = at(d, q, 0.4); if (c[2] - p[2] > 1.5) wire(B, c, p, 0, 0.04); }
  }
}

/** where one thing stands in the four buffers (vertices, indices, lights, wires): first, room, used; the ground it was built on, x y z */
interface Spot { from: number[]; cap: number[]; n: number[]; at: number[] }
const SIZES = [9, 1, 4, 8];
const arr = (B: Builder, q: number) => [B.v, B.i, B.lights, B.wires][q];

export class Obstacles implements Drawable {
  visible = true;
  list: Obstacle[] = [];
  lines: PowerLine[] = [];
  bridges: Bridge[] = [];
  private wirePipe!: GPURenderPipeline;
  private wb?: GPUBuffer;
  private nw = 0;
  private pipe!: GPURenderPipeline;
  private shadowPipe!: GPURenderPipeline;
  private lightPipe!: GPURenderPipeline;
  private vb?: GPUBuffer;
  private ib?: GPUBuffer;
  private lb?: GPUBuffer;
  private n = 0;
  private nl = 0;

  constructor(private device: GPUDevice, private world: World) {}

  async load(frameLayout: GPUBindGroupLayout, hasBridges = false) {
    if (hasBridges) {
      const rb = await fetch(`${this.world.base}/bridges.json`);
      if (rb.ok) this.bridges = ((await rb.json()).bridges ?? []) as Bridge[];
    }
    const r = await fetch(`${this.world.base}/obstacles.json`);
    const j = r.ok ? await r.json() : {};
    this.list = (j.obstacles ?? []) as Obstacle[];
    this.lines = (j.lines ?? []) as PowerLine[];
    const d = this.device;
    const mod = shader(d, SCENE_PRELUDE + wgsl, "obstacles.wgsl");
    const layout = d.createPipelineLayout({ bindGroupLayouts: [frameLayout] });
    const vbuf: GPUVertexBufferLayout = { arrayStride: 36, attributes: [
      { shaderLocation: 0, offset: 0, format: "float32x3" }, { shaderLocation: 1, offset: 12, format: "float32x3" }, { shaderLocation: 2, offset: 24, format: "float32x3" }] };
    this.pipe = d.createRenderPipeline({
      layout, label: "obstacles", vertex: { module: mod, entryPoint: "vs", buffers: [vbuf] },
      fragment: { module: mod, entryPoint: "fs", targets: [{ format: HDR_FORMAT }] },
      primitive: { topology: "triangle-list", cullMode: "none" },
      depthStencil: { format: DEPTH_FORMAT, depthWriteEnabled: true, depthCompare: "greater" }, multisample: { count: MSAA },
    });
    this.shadowPipe = d.createRenderPipeline({
      layout, label: "obstacles shadow", vertex: { module: mod, entryPoint: "vs", buffers: [vbuf] },
      primitive: { topology: "triangle-list", cullMode: "none" },
      depthStencil: { format: DEPTH_FORMAT, depthWriteEnabled: true, depthCompare: "less", depthBias: 2, depthBiasSlopeScale: 2 },
    });
    const add: GPUBlendState = { color: { srcFactor: "one", dstFactor: "one", operation: "add" }, alpha: { srcFactor: "one", dstFactor: "one", operation: "add" } };
    this.lightPipe = d.createRenderPipeline({
      layout, label: "obstruction lights",
      vertex: { module: mod, entryPoint: "vsLight", buffers: [{ arrayStride: 16, stepMode: "instance", attributes: [{ shaderLocation: 0, offset: 0, format: "float32x4" }] }] },
      fragment: { module: mod, entryPoint: "fsLight", targets: [{ format: HDR_FORMAT, blend: add }] },
      primitive: { topology: "triangle-list" },
      depthStencil: { format: DEPTH_FORMAT, depthWriteEnabled: false, depthCompare: "greater" }, multisample: { count: MSAA },
    });
    const over: GPUBlendState = { color: { srcFactor: "src-alpha", dstFactor: "one-minus-src-alpha", operation: "add" }, alpha: { srcFactor: "one", dstFactor: "one-minus-src-alpha", operation: "add" } };
    this.wirePipe = d.createRenderPipeline({
      layout, label: "power wires",
      vertex: { module: mod, entryPoint: "vsWire", buffers: [{ arrayStride: 32, stepMode: "instance", attributes: [
        { shaderLocation: 0, offset: 0, format: "float32x4" }, { shaderLocation: 1, offset: 16, format: "float32x4" }] }] },
      fragment: { module: mod, entryPoint: "fsWire", targets: [{ format: HDR_FORMAT, blend: over }] },
      primitive: { topology: "triangle-list", cullMode: "none" },
      depthStencil: { format: DEPTH_FORMAT, depthWriteEnabled: false, depthCompare: "greater" }, multisample: { count: MSAA },
    });
    this.rebuild();
  }

  /** One merged mesh of everything, each thing in a place of its own in it. When finer height tiles move the ground under one,
   *  only that one is built again, in its place or, grown, in the room left at the end (all of it at once took 100-300 ms) */
  private things: ((B: Builder, zAt: (x: number, y: number) => number) => void)[] = [];
  private spots: Spot[] = [];
  private free = [0, 0, 0, 0];
  private room = [0, 0, 0, 0];
  private turn = 0;
  private make(k: number): { B: Builder; at: number[] } {
    const B = new Builder(), at: number[] = [];
    this.things[k](B, (x, y) => { const z = this.world.heightAt(x, y); at.push(x, y, z); return z; });
    return { B, at };
  }
  private rebuild() {
    this.things = [
      ...this.list.map((o) => (B: Builder, zAt: (x: number, y: number) => number) => build(B, o, zAt(o.x, o.y))),
      ...this.lines.map((l) => (B: Builder, zAt: (x: number, y: number) => number) => buildLine(B, l, zAt)),
      ...this.bridges.map((b) => (B: Builder, zAt: (x: number, y: number) => number) => buildBridge(B, b, zAt))];
    const all = this.things.map((_, k) => this.make(k)), sum = [0, 0, 0, 0];
    this.spots = all.map(({ B, at }) => { const n = SIZES.map((s, q) => arr(B, q).length / s), s: Spot = { from: [...sum], cap: n, n, at }; n.forEach((v, q) => { sum[q] += v; }); return s; });
    this.room = sum.map((n) => n && Math.ceil(n * 1.15 + 2000)); this.free = sum;
    this.vb?.destroy(); this.ib?.destroy(); this.lb?.destroy(); this.wb?.destroy();
    const mk = (q: number, usage: number) => this.room[q] ? this.device.createBuffer({ size: this.room[q] * SIZES[q] * 4, usage: usage | GPUBufferUsage.COPY_DST, label: "obstacles" }) : undefined;
    this.vb = mk(0, GPUBufferUsage.VERTEX); this.ib = mk(1, GPUBufferUsage.INDEX); this.lb = mk(2, GPUBufferUsage.VERTEX); this.wb = mk(3, GPUBufferUsage.VERTEX);
    const data = SIZES.map((s, q) => q === 1 ? new Uint32Array(sum[q] * s) : new Float32Array(sum[q] * s));
    all.forEach(({ B }, k) => { for (let q = 0; q < 4; q++) { const a = arr(B, q), o = this.spots[k].from[q] * SIZES[q], add = q === 1 ? this.spots[k].from[0] : 0, d = data[q]; for (let i = 0; i < a.length; i++) d[o + i] = a[i] + add; } });
    [this.vb, this.ib, this.lb, this.wb].forEach((b, q) => { if (b && data[q].length) this.device.queue.writeBuffer(b, 0, data[q]); });
    this.n = sum[1]; this.nl = sum[2]; this.nw = sum[3];
  }
  /** one thing on its ground as it is now */
  private renew(k: number): boolean {
    const { B, at } = this.make(k), s = this.spots[k], bufs = [this.vb, this.ib, this.lb, this.wb];
    const n = SIZES.map((z, q) => arr(B, q).length / z), grown = n.map((v, q) => v > s.cap[q]);
    if (n.some((v, q) => grown[q] && this.free[q] + v > this.room[q])) return false;
    s.at = at;
    for (let q = 0; q < 4; q++) {
      const z = SIZES[q], old = s.from[q], oldN = s.n[q];
      if (grown[q]) { s.from[q] = this.free[q]; s.cap[q] = n[q]; this.free[q] += n[q]; }
      const a = arr(B, q), add = q === 1 ? s.from[0] : 0, len = grown[q] ? n[q] : Math.max(n[q], oldN);
      // what is left over of the old one draws nothing: indices all alike, lights and wires far underground
      const none = (d: Uint32Array | Float32Array, from: number) => { for (let i = from; i < d.length; i++) d[i] = q === 1 ? 0 : q === 2 ? -1e6 : q === 3 ? (i % 8 === 3 || i % 8 === 7 ? 0 : -1e6) : 0; };
      const d = q === 1 ? new Uint32Array(len * z) : new Float32Array(len * z);
      for (let i = 0; i < a.length; i++) d[i] = a[i] + add;
      none(d, a.length);
      if (d.length) this.device.queue.writeBuffer(bufs[q]!, s.from[q] * z * 4, d);
      if (grown[q] && oldN && q) { const e = q === 1 ? new Uint32Array(oldN * z) : new Float32Array(oldN * z); none(e, 0); this.device.queue.writeBuffer(bufs[q]!, old * z * 4, e); }
      s.n[q] = n[q];
    }
    this.n = this.free[1]; this.nl = this.free[2]; this.nw = this.free[3];
    return true;
  }

  prepare(_e: GPUCommandEncoder, ctx: FrameContext) {
    const N = this.spots.length;
    if (!N) return;
    // all looked at once in 30 frames, and no more than a couple of milliseconds of building in one
    const t0 = performance.now(), cam = ctx.cam.pos;
    for (let c = Math.ceil(N / 30); c > 0 && performance.now() - t0 < 2; c--) {
      const k = this.turn++ % N, a = this.spots[k].at;
      if (!a.length) continue;
      const tol = Math.max(0.05, 4e-4 * (Math.hypot(a[0] - cam[0], a[1] - cam[1]) - 3000));      // (a third of a pixel, for the nearest end of a long line)
      for (let i = 0; i < a.length; i += 3) if (Math.abs(this.world.heightAt(a[i], a[i + 1]) - a[i + 2]) > tol) { if (!this.renew(k)) { this.rebuild(); return; } break; }
    }
  }

  draw(pass: GPURenderPassEncoder, g: GPUBindGroup, mode: "main" | "shadow") {
    if (!this.visible || !this.n) return;
    pass.setPipeline(mode === "main" ? this.pipe : this.shadowPipe);
    pass.setBindGroup(0, g);
    pass.setVertexBuffer(0, this.vb!);
    pass.setIndexBuffer(this.ib!, "uint32");
    pass.drawIndexed(this.n);
  }

  drawEmissive(pass: GPURenderPassEncoder, g: GPUBindGroup) {
    if (!this.visible) return;
    if (this.nw) {   // thinner than a pixel: blended over the finished picture (coverage bits made a dot screen from afar)
      pass.setPipeline(this.wirePipe);
      pass.setBindGroup(0, g);
      pass.setVertexBuffer(0, this.wb!);
      pass.draw(6, this.nw);
    }
    if (!this.nl) return;
    pass.setPipeline(this.lightPipe);
    pass.setBindGroup(0, g);
    pass.setVertexBuffer(0, this.lb!);
    pass.draw(6, this.nl);
  }
}
