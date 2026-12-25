// Moving traffic (WORKPLAN 20.5): cars that drive the traced roads round the camera, by day and night, on their own side.
// The roads of the near tiles (regions/<r>/r/, the city streets fitted to the photo first) become a graph: every lane between
// two junctions is a piece, every way through a junction another. Cars keep their distance (IDM), slow for bends, stop at
// signals and give way; at a road's end they turn round, or fade out where the map simply stops. Drawn by src/cars.ts, lit
// after dark by src/night.ts. Nothing here is flown against: it is scenery and the simulation never reads it.
import type { World } from "./world";
import type { NightLights } from "./night";
import { giveWay } from "./slice";

const L = 9, STEP = 4;
interface Node { id: number; x: number; y: number; edges: Edge[]; axis: number; signal: number; held: Map<Piece, number>; links: Map<string, Piece> }
interface Edge { id: string; a: Node; b: Node; p: number[]; cls: number; w: number; city: boolean; way: number; tiles: Set<string>; lanes: Piece[]; len: number; cars: number }
/** x y z heading, every STEP metres along */
interface Piece { s: Float32Array; n: number; len: number; v: number; q: Agent[]; edge?: Edge; dir: number; lane: number; to?: Node; from?: Piece; out?: Piece; turn: number; zAt: number; dead: boolean }
interface Agent { at: Piece; s: number; v: number; next?: Piece; len: number; kind: number; scale: number; col: number[]; seed: number; pace: number; wait: number; grant: boolean; fade: number; gone: boolean; born: boolean }
export interface Moving { x: number; y: number; z: number; h: number; tilt: number; a: Agent }

const rnd = (a: number, b = 0, c = 0) => { const s = Math.sin(a * 12.9898 + b * 78.233 + c * 37.719) * 43758.5453; return s - Math.floor(s); };
// what is sold in the US: white, black, greys, silver, blue, red, brown and green
const PAINT: [number, number[]][] = [[0.25, [0.90, 0.90, 0.89]], [0.46, [0.07, 0.07, 0.075]], [0.64, [0.34, 0.35, 0.36]], [0.76, [0.66, 0.67, 0.68]],
  [0.86, [0.13, 0.22, 0.42]], [0.94, [0.55, 0.07, 0.07]], [0.97, [0.42, 0.36, 0.28]], [1, [0.16, 0.27, 0.20]]];
const LEN = [4.85, 4.12, 4.75, 5.85, 5.15, 7.6, 13.6, 11.0];

export class Traffic {
  /** m from the camera to where the last cars fade out */
  range: number;
  on = true;
  stats = { cars: 0, pieces: 0, edges: 0, ms: 0 };
  private nodes = new Map<string, Node[]>();
  private edges = new Map<string, Edge>();
  private tiles = new Map<string, string[]>();
  private jobs = new Map<string, Promise<void>>();
  private lanes: Piece[] = [];
  private links: Piece[] = [];
  private have: Set<string>;
  readonly city: boolean;
  private nid = 0;
  private count = 0;
  private turnZ = 0;
  private t = -1;
  private now = 0;
  private decks = new Map<string, number[][]>();
  /** 8 m cells with a driving lane in them, and how far a lane's middle may be */
  private lane = new Map<number, number[]>();
  /** the cells a lane's point is listed in (within 2.3 m of it), and the point in or out of them */
  private cell(x: number, y: number) { return (Math.floor(x / 8) + 1048576) * 2097152 + Math.floor(y / 8) + 1048576; }
  private mark(p: Piece, on: boolean) {
    const c = [0, 0, 0, 0];
    for (let i = 0; i < p.n; i++) {
      const x = p.s[i * 4], y = p.s[i * 4 + 1];
      for (let k = 0; k < 4; k++) {
        const m = c[k] = this.cell(x + (k & 1 ? 2.3 : -2.3), y + (k & 2 ? 2.3 : -2.3));
        if (c.indexOf(m) < k) continue;
        const l = this.lane.get(m);
        if (on) { if (l) l.push(x, y); else this.lane.set(m, [x, y]); continue; }
        if (l) for (let q = 0; q < l.length; q += 2) if (l[q] === x && l[q + 1] === y) { if (l.length === 2) this.lane.delete(m); else l.splice(q, 2); break; }
      }
    }
  }
  private S: number;
  private H: number;

  constructor(private world: World, private night: NightLights | undefined) {
    const lay = world.meta.layers as unknown as Record<string, { tiles?: Record<string, number>; dense_urban?: boolean } | undefined>;
    this.have = new Set(Object.keys(lay.roads?.tiles ?? {}));
    this.city = !!lay.buildings?.dense_urban;
    this.range = this.city ? 1000 : 1500;
    this.S = world.meta.root / 2 ** L; this.H = world.meta.root / 2;
  }

  /** the decks of the road bridges: their cars drive on them, not on the ground below */
  async load() {
    const b = await fetch(`${this.world.base}/bridges.json`).then((r) => r.ok ? r.json() : null).catch(() => null) as Record<string, { width_m?: number; w?: number; pts: number[][] }[]> | null;
    for (const l of Object.values(b ?? {})) if (Array.isArray(l)) for (const d of l) for (let i = 0; i + 1 < (d.pts?.length ?? 0); i++) {
      const p = d.pts[i], q = d.pts[i + 1], n = Math.max(1, Math.ceil(Math.hypot(q[0] - p[0], q[1] - p[1]) / 10)), r = [...p.slice(0, 3), ...q.slice(0, 3), (d.width_m ?? d.w ?? 10) / 2 + 3];
      for (let k = 0; k <= n; k++) {
        const c = `${Math.floor((p[0] + (q[0] - p[0]) * k / n) / 20)}_${Math.floor((p[1] + (q[1] - p[1]) * k / n) / 20)}`;
        const a = this.decks.get(c); if (!a) this.decks.set(c, [r]); else if (a[a.length - 1] !== r) a.push(r);
      }
    }
  }

  private height(x: number, y: number, h: number): number {
    let z = this.world.heightAt(x, y);
    if (this.decks.size) {
      const cx = Math.floor(x / 20), cy = Math.floor(y / 20), fx = Math.sin(h), fy = Math.cos(h);
      for (let a = -1; a < 2; a++) for (let b = -1; b < 2; b++) for (const d of this.decks.get(`${cx + a}_${cy + b}`) ?? []) {
        const dx = d[3] - d[0], dy = d[4] - d[1], l = Math.hypot(dx, dy); if (l < 0.1 || Math.abs(dx * fx + dy * fy) < 0.85 * l) continue;
        const u = ((x - d[0]) * dx + (y - d[1]) * dy) / (l * l), v = Math.abs((x - d[0]) * dy - (y - d[1]) * dx) / l;
        if (u > -0.3 && u < 1.3 && v < d[6]) z = Math.max(z, d[2] + (d[5] - d[2]) * Math.min(1, Math.max(0, u)));
      }
    }
    return z;
  }

  /** the roads of one tile are in (parked cars ask before they stand: src/cars.ts) */
  ready(key: string): Promise<void> {
    let j = this.jobs.get(key);
    if (!j) this.jobs.set(key, j = this.read(key));
    return j;
  }
  /** the middle of a driving lane is within 1.5 m: what the photo shows here was driving */
  onLane(x: number, y: number): boolean {
    const l = this.lane.get(this.cell(x, y));
    if (l) for (let i = 0; i < l.length; i += 2) if ((l[i] - x) ** 2 + (l[i + 1] - y) ** 2 < 5) return true;
    return false;
  }

  /** Cars at the kerbs of the fitted city streets, by rule: a space every 6.2 m clear of the corners, three in four taken (the
   *  photo search finds few of them between trees and shadows). x y heading length width r g b, as the records of the photo's cars */
  kerbs(key: string): number[][] { return this.kerb.get(key) ?? []; }
  private kerb = new Map<string, number[][]>();
  private park(p: number[], w: number, len: number, out: number[][]) {
    for (const side of w < 8.4 ? [1] : [1, -1]) {
      let u = 0, next = 11 + 3 * rnd(p[0], side);
      for (let i = 0; i + 3 < p.length; i += 2) {
        const dx = p[i + 2] - p[i], dy = p[i + 3] - p[i + 1], l = Math.hypot(dx, dy) || 1;
        for (; next < u + l && next < len - 11; next += 6.2) {
          const s = next - u, x = p[i] + (dx * s) / l + ((dy * side) / l) * (w / 2 - 1.12), y = p[i + 1] + (dy * s) / l - ((dx * side) / l) * (w / 2 - 1.12), r = rnd(Math.round(x), Math.round(y), 4);
          if (r > 0.76) continue;
          const c = rnd(x, y, 5), col = PAINT.find((q) => c <= q[0])![1], k = rnd(x, y, 6);
          out.push([x + 0.25 * (k - 0.5), y, (Math.atan2(dx * side, dy * side) * 180) / Math.PI + 3 * (k - 0.5), k < 0.2 ? 4.15 : k < 0.86 ? 4.75 : 5.2, 1.84, ...col.map((v) => 255 * v), 0, 1]);
        }
        u += l;
      }
    }
  }

  private async read(key: string) {
    if (!this.have.has(key)) return;
    const [d] = await Promise.all([this.world.files.json(`r/${key}.json`).catch(() => null) as Promise<{ s?: number[][]; r?: number[][] } | null>, this.night?.loadSat()]);
    if (!d) return;
    const g = giveWay();
    await g.next();
    // (it may be dropped again between two slices: `ids` is then no longer this tile's)
    const ids: string[] = [], gone = () => this.tiles.get(key) !== ids;
    this.tiles.set(key, ids);
    const [i, j] = key.split("_").map(Number), x0 = i * this.S - this.H, y0 = j * this.S - this.H;
    const add = (id: string, p: number[], cls: number, w: number, city: boolean, way: number, tol: number) => {
      let len = 0;
      for (let k = 0; k + 3 < p.length; k += 2) len += Math.hypot(p[k + 2] - p[k], p[k + 3] - p[k + 1]);
      if (len < 3) return;
      const old = this.edges.get(id);
      if (old) { old.tiles.add(key); ids.push(id); return; }
      const a = this.node(p[0], p[1], tol), b = this.node(p[p.length - 2], p[p.length - 1], tol);
      if (a === b && len < 40) return;
      const e: Edge = { id, a, b, p, cls, w, city, way, tiles: new Set([key]), lanes: [], len, cars: 0 };
      if (way === 2) e.way = this.along(e);
      a.edges.push(e); b.edges.push(e); this.edges.set(id, e); ids.push(id);
    };
    const served = new Set<string>();
    for (const q of d.s ?? []) {
      if (g.due()) { await g.next(); if (gone()) return; }
      const p = q.slice(2), w = 2 * q[0];
      for (let k = 0; k + 3 < p.length; k += 2) { const n = Math.ceil(Math.hypot(p[k + 2] - p[k], p[k + 3] - p[k + 1]) / 12) || 1;
        for (let m = 0; m <= n; m++) { const X = p[k] + (p[k + 2] - p[k]) * m / n, Y = p[k + 1] + (p[k + 3] - p[k + 1]) * m / n; for (let a = -1; a < 2; a++) for (let b = -1; b < 2; b++) served.add(`${Math.floor(X / 16) + a}_${Math.floor(Y / 16) + b}`); } }
      if (w < 6) continue;
      const mid = 2 * Math.floor(p.length / 4), mx = p.length === 4 ? (p[0] + p[2]) / 2 : p[mid], my = p.length === 4 ? (p[1] + p[3]) / 2 : p[mid + 1];
      if (mx >= x0 && mx < x0 + this.S && my >= y0 && my < y0 + this.S) { let l = 0; for (let k = 0; k + 3 < p.length; k += 2) l += Math.hypot(p[k + 2] - p[k], p[k + 3] - p[k + 1]); const o = this.kerb.get(key) ?? []; this.park(p, w, l, o); this.kerb.set(key, o); }
      // narrow city streets between two rows of parked cars run one way
      add(`s${p[0].toFixed(1)},${p[1].toFixed(1)},${p[p.length - 2].toFixed(1)},${p[p.length - 1].toFixed(1)}`, p, 2, w, true, w < 13 ? 2 : 0, 7);
    }
    // the map's roads reach a little into the next tile: cut at the border, where the next tile's piece begins
    const rs: { cls: number; w: number; p: number[] }[] = [];
    for (const q of d.r ?? []) if (q[0] <= 3 || q[0] === 5) for (const c of this.clip(q.slice(2), x0, y0)) for (const p of this.night ? this.night.above(c) : [c]) rs.push({ cls: q[0], w: q[1], p });
    const at = (x: number, y: number) => `${Math.round(x)}_${Math.round(y)}`, use = new Map<string, number>();
    for (const r of rs) { const own = new Set<string>(); for (let k = 0; k < r.p.length; k += 2) own.add(at(r.p[k], r.p[k + 1])); for (const k of own) use.set(k, (use.get(k) ?? 0) + 1); }
    for (const r of rs) {
      if (g.due()) { await g.next(); if (gone()) return; }
      const p = r.p;
      if (this.city && (d.s?.length ?? 0)) { let c = 0, n = 0; for (let k = 0; k < p.length; k += 2) { n++; if (served.has(`${Math.floor(p[k] / 16)}_${Math.floor(p[k + 1] / 16)}`)) c++; } if (c > n * 0.5) continue; }
      const way = r.cls <= 1 || r.cls === 3 ? this.half(r, rs) : 0;
      let run = [p[0], p[1]];
      for (let k = 2; k < p.length; k += 2) {
        run.push(p[k], p[k + 1]);
        if (k + 2 >= p.length || (use.get(at(p[k], p[k + 1])) ?? 0) > 1) {
          add(`r${run[0].toFixed(1)},${run[1].toFixed(1)},${run[2].toFixed(1)},${run[3].toFixed(1)},${p[k].toFixed(1)},${p[k + 1].toFixed(1)}`, run, r.cls, r.w, false, way, 2);
          run = [p[k], p[k + 1]];
        }
      }
    }
    for (const id of ids) { if (g.due()) { await g.next(); if (gone()) return; } const e = this.edges.get(id)!; if (!e.lanes.length) this.pave(e); }
    for (const id of ids) { if (g.due()) { await g.next(); if (gone()) return; } this.fill(this.edges.get(id)!); }
  }

  private clip(p: number[], x0: number, y0: number): number[][] {
    const out: number[][] = [], x1 = x0 + this.S, y1 = y0 + this.S; let run: number[] = [];
    for (let i = 0; i + 3 < p.length; i += 2) {
      const [ax, ay, bx, by] = [p[i], p[i + 1], p[i + 2], p[i + 3]], dx = bx - ax, dy = by - ay; let a = 0, b = 1;
      for (const [q, r] of [[-dx, ax - x0], [dx, x1 - ax], [-dy, ay - y0], [dy, y1 - ay]]) { if (q === 0) { if (r < 0) b = -1; } else if (q < 0) a = Math.max(a, r / q); else b = Math.min(b, r / q); }
      if (a >= b) { if (run.length > 2) out.push(run); run = []; continue; }
      if (!run.length) run.push(ax + dx * a, ay + dy * a);
      run.push(ax + dx * b, ay + dy * b);
      if (b < 1) { out.push(run); run = []; }
    }
    if (run.length > 2) out.push(run);
    return out;
  }

  /** a divided road is two lines: the one with its partner on the left runs forward along it. 0 where it has none */
  private half(r: { cls: number; p: number[] }, rs: { cls: number; w: number; p: number[] }[]): number {
    if (r.cls === 3) return 1;                              // ramps run one way
    let v = 0; const p = r.p;
    for (let t = 1; t < 6; t++) {
      const i = Math.min(p.length - 4, 2 * Math.floor((p.length / 2 - 1) * t / 6)), x = (p[i] + p[i + 2]) / 2, y = (p[i + 1] + p[i + 3]) / 2;
      const l = Math.hypot(p[i + 2] - p[i], p[i + 3] - p[i + 1]) || 1, dx = (p[i + 2] - p[i]) / l, dy = (p[i + 3] - p[i + 1]) / l;
      let best = 42, side = 0;
      for (const o of rs) if (o !== r && o.cls <= 1) for (let k = 0; k + 3 < o.p.length; k += 2) {
        const ex = o.p[k + 2] - o.p[k], ey = o.p[k + 3] - o.p[k + 1], m = Math.hypot(ex, ey) || 1;
        if (Math.abs(ex * dx + ey * dy) < 0.94 * m) continue;
        const u = Math.min(1, Math.max(0, ((x - o.p[k]) * ex + (y - o.p[k + 1]) * ey) / (m * m))), qx = o.p[k] + ex * u - x, qy = o.p[k + 1] + ey * u - y, c = dx * qy - dy * qx;
        if (Math.abs(qx * dx + qy * dy) < 8 && Math.abs(c) > 5 && Math.abs(c) < best) { best = Math.abs(c); side = Math.sign(c); }
      }
      v += side;
    }
    return Math.abs(v) >= 2 ? Math.sign(v) : 0;
  }

  /** a one-way street goes on the way its last block went; a new one by which side of the grid it lies on */
  private along(e: Edge): number {
    const dir = (o: Edge, n: Node) => { const p = o.p, m = p.length, q = o.a === n ? [p[2] - p[0], p[3] - p[1]] : [p[m - 4] - p[m - 2], p[m - 3] - p[m - 1]], l = Math.hypot(q[0], q[1]) || 1; return [q[0] / l, q[1] / l]; };
    for (const n of [e.a, e.b]) for (const o of n.edges) if (o !== e && Math.abs(o.way) === 1) {
      const a = dir(e, n), b = dir(o, n);
      if (a[0] * b[0] + a[1] * b[1] < -0.94) { const toward = (o.way === 1) === (o.b === n); return toward === (e.a === n) ? 1 : -1; }
    }
    const p = e.p, m = p.length, l = Math.hypot(p[m - 2] - p[0], p[m - 1] - p[1]) || 1; let dx = (p[m - 2] - p[0]) / l, dy = (p[m - 1] - p[1]) / l, f = 1;
    if (dx < 0 || (dx < 1e-3 && dy < 0)) { dx = -dx; dy = -dy; f = -1; }
    return Math.floor((p[0] * dy - p[1] * dx) / 81) & 1 ? f : -f;
  }

  private node(x: number, y: number, tol: number): Node {
    const G = 16, cx = Math.floor(x / G), cy = Math.floor(y / G); let best: Node | undefined, bd = tol;
    for (let a = -1; a < 2; a++) for (let b = -1; b < 2; b++) for (const n of this.nodes.get(`${cx + a}_${cy + b}`) ?? []) { const d = Math.hypot(n.x - x, n.y - y); if (d <= bd) { bd = d; best = n; } }
    if (best) return best;
    const n: Node = { id: this.nid++, x, y, edges: [], axis: 0, signal: 0, held: new Map(), links: new Map() }, k = `${cx}_${cy}`, l = this.nodes.get(k);
    if (l) l.push(n); else this.nodes.set(k, [n]);
    return n;
  }

  private piece(pts: number[], v: number, turn = 0): Piece {
    const cum = [0]; for (let i = 2; i < pts.length; i += 2) cum.push(cum[cum.length - 1] + Math.hypot(pts[i] - pts[i - 2], pts[i + 1] - pts[i - 1]));
    const len = Math.max(0.5, cum[cum.length - 1]), n = Math.max(2, Math.ceil(len / STEP) + 1), s = new Float32Array(n * 4); let k = 0;
    for (let i = 0; i < n; i++) {
      const u = len * i / (n - 1); while (k < cum.length - 2 && cum[k + 1] < u) k++;
      const f = Math.min(1, Math.max(0, (u - cum[k]) / Math.max(1e-6, cum[k + 1] - cum[k])));
      s[i * 4] = pts[k * 2] + (pts[k * 2 + 2] - pts[k * 2]) * f; s[i * 4 + 1] = pts[k * 2 + 1] + (pts[k * 2 + 3] - pts[k * 2 + 1]) * f;
    }
    let was = 0;
    for (let i = 0; i < n; i++) {        // headings, from the point before to the one after; never a jump over the turn
      const a = Math.max(0, i - 1), b = Math.min(n - 1, i + 1); let h = Math.atan2(s[b * 4] - s[a * 4], s[b * 4 + 1] - s[a * 4 + 1]);
      if (i) { while (h - was > Math.PI) h -= 2 * Math.PI; while (h - was < -Math.PI) h += 2 * Math.PI; } s[i * 4 + 3] = was = h;
    }
    const p: Piece = { s, n, len, v, q: [], dir: 1, lane: 0, turn, zAt: -1, dead: false };
    this.ground(p);
    return p;
  }
  private ground(p: Piece) { for (let i = 0; i < p.n; i++) p.s[i * 4 + 2] = this.height(p.s[i * 4], p.s[i * 4 + 1], p.s[i * 4 + 3]); }

  /** how far the junction at a node reaches into a road */
  private reach(n: Node, e: Edge): number {
    let r = 0; for (const o of n.edges) if (o !== e) r = Math.max(r, o.w / 2);
    return n.edges.length < 2 ? 1 : n.edges.length === 2 ? 1.5 : Math.min(r + 3 + (e.city ? 4.5 : 0), e.len * 0.42);
  }

  /** the lanes of a road, a little to the right of each other, from junction to junction */
  private pave(e: Edge) {
    const both = !e.way, park = e.city ? Math.min(2.4, Math.max(0, (e.w - 3.4) / 2)) : 0, use = e.w - 2 * park, per = both ? use / 2 : use;
    const cnt = Math.max(1, Math.min(4, Math.floor(per / 3.1))), wid = Math.min(3.7, per / cnt);
    const v = e.city ? 10 : e.cls === 0 ? 29 : e.cls === 1 ? 21 : e.cls === 3 ? 15 : 12;
    for (const dir of e.way ? [e.way] : [1, -1]) {
      const p: number[] = []; if (dir > 0) p.push(...e.p); else for (let i = e.p.length - 2; i >= 0; i -= 2) p.push(e.p[i], e.p[i + 1]);
      const A = dir > 0 ? e.a : e.b, B = dir > 0 ? e.b : e.a, cut = this.trim(p, this.reach(A, e), this.reach(B, e));
      for (let k = 0; k < cnt; k++) {
        const off = both ? wid * (k + 0.5) : wid * (k + 0.5) - (wid * cnt) / 2, o: number[] = [];
        for (let i = 0; i < cut.length; i += 2) {
          const a = Math.max(0, i - 2), b = Math.min(cut.length - 2, i + 2), dx = cut[b] - cut[a], dy = cut[b + 1] - cut[a + 1], l = Math.hypot(dx, dy) || 1;
          o.push(cut[i] + dy / l * off, cut[i + 1] - dx / l * off);
        }
        const q = this.piece(o, v); q.edge = e; q.dir = dir; q.lane = k; q.to = B; e.lanes.push(q); this.lanes.push(q);
        this.mark(q, true);
      }
    }
  }
  private trim(p: number[], a: number, b: number): number[] {
    const go = (q: number[], d: number) => { while (q.length > 4) { const l = Math.hypot(q[2] - q[0], q[3] - q[1]); if (l > d) break; d -= l; q.splice(0, 2); }
      const l = Math.hypot(q[2] - q[0], q[3] - q[1]) || 1, f = Math.min(0.9, Math.max(0, d) / l); q[0] += (q[2] - q[0]) * f; q[1] += (q[3] - q[1]) * f; return q; };
    const flip = (q: number[]) => { const o: number[] = []; for (let i = q.length - 2; i >= 0; i -= 2) o.push(q[i], q[i + 1]); return o; };
    return flip(go(flip(go(p.slice(), a)), b));
  }

  /** the way through a junction from one lane into another */
  private link(a: Piece, b: Piece): Piece {
    const N = a.to!, id = `${this.tag(a)}>${this.tag(b)}`; let l = N.links.get(id);
    if (l && !l.dead) return l;
    const i = (a.n - 1) * 4, x0 = a.s[i], y0 = a.s[i + 1], h0 = a.s[i + 3], x1 = b.s[0], y1 = b.s[1], h1 = b.s[3], d = Math.hypot(x1 - x0, y1 - y0);
    let turn = (h1 - h0) % (2 * Math.PI); if (turn > Math.PI) turn -= 2 * Math.PI; if (turn < -Math.PI) turn += 2 * Math.PI;
    const back = Math.abs(turn) > 2.6, m = back ? Math.max(6, d * 1.4) : d * 0.42, pts: number[] = [];
    for (let k = 0; k <= 14; k++) {
      const t = k / 14, u = 1 - t, c0 = u * u * u, c1 = 3 * u * u * t, c2 = 3 * u * t * t, c3 = t * t * t;
      pts.push(c0 * x0 + c1 * (x0 + Math.sin(h0) * m) + c2 * (x1 - Math.sin(h1) * m) + c3 * x1, c0 * y0 + c1 * (y0 + Math.cos(h0) * m) + c2 * (y1 - Math.cos(h1) * m) + c3 * y1);
    }
    l = this.piece(pts, 9); const R = l.len / Math.max(0.02, Math.abs(turn));
    l.v = Math.min(Math.max(a.v, b.v), Math.max(back ? 2.2 : 3.6, Math.sqrt(2.4 * R))); l.turn = turn; l.from = a; l.out = b; l.to = N;
    N.links.set(id, l); this.links.push(l);
    return l;
  }
  private tag(p: Piece) { return `${p.edge!.id}/${p.dir}/${p.lane}`; }

  /** where a car at the end of this lane goes next: mostly straight on and to the bigger road */
  private choose(p: Piece, seed: number): Piece | undefined {
    const N = p.to!, opts: [Piece, number][] = [], h0 = p.s[(p.n - 1) * 4 + 3];
    for (const e of N.edges) if (e !== p.edge) for (const q of e.lanes) {
      if ((q.dir > 0 ? e.a : e.b) !== N || q.dead) continue;
      const turn = Math.atan2(Math.sin(q.s[3] - h0), Math.cos(q.s[3] - h0)), t = Math.abs(turn), per = e.lanes.filter((o) => o.dir === q.dir).length, mine = p.edge!.lanes.filter((o) => o.dir === p.dir).length;
      if (t > 2.5) continue;
      if (t < 0.6 ? Math.min(p.lane, per - 1) !== q.lane && per > 1 : turn > 0 ? q.lane !== per - 1 || p.lane !== mine - 1 : q.lane !== 0 || p.lane !== 0) continue;     // turns from and into the kerb lane or the middle one
      opts.push([q, (t < 0.6 ? 5 : 1) * (e.cls <= 1 ? 4 : e.cls === 3 ? 0.6 : 1) * (e.w > 13 && e.city ? 2.5 : 1)]);
    }
    if (!opts.length) for (const e of N.edges) for (const q of e.lanes) if ((q.dir > 0 ? e.a : e.b) === N && e !== p.edge) opts.push([q, 1]);
    if (!opts.length) for (const q of p.edge!.lanes) if (q.dir !== p.dir && q.lane === 0) opts.push([q, 1]);
    let w = opts.reduce((a, b) => a + b[1], 0) * rnd(seed, N.id, this.now * 0.37);
    for (const [q, k] of opts) if ((w -= k) <= 0) return q;
    return opts[0]?.[0];
  }

  /** m between cars on a road like this one, one way */
  private gap(e: Edge, x: number, y: number): number {
    const v = this.night ? this.night.lit(x, y) : 0.5;
    return e.city ? Math.min(200, Math.max(34, 700 / Math.max(3, e.w - 5))) : e.cls === 0 ? 90 : e.cls === 1 ? 270 - 170 * v : e.cls === 3 ? 300 : 1300 - 1050 * v;
  }
  private fill(e: Edge) {
    for (const p of e.lanes) {
      if (p.q.length) continue;
      const g = this.gap(e, e.p[0], e.p[1]) * e.lanes.filter((o) => o.dir === p.dir).length, base = p.s[0] * 0.13 + p.s[1] * 0.71 + p.lane * 3.3; let k = 0;
      for (let s = p.len - g * rnd(base, 1); s > 2; s -= Math.max(11, g * (0.35 + 1.3 * rnd(base, 2 + k)))) { if (this.count < 3500) { this.spawn(p, s, base + k * 1.7); e.cars++; } k++; }
    }
  }
  private spawn(p: Piece, s: number, seed: number) {
    const e = p.edge!, r = rnd(seed, 5), c = rnd(seed, 6), big = e.cls <= 1 || e.w > 14;
    let kind = r < 0.33 ? 0 : r < 0.41 ? 1 : r < 0.72 ? 2 : r < 0.88 ? 3 : 4, col = PAINT.find((q) => c <= q[0])![1];
    if (e.city && c > 0.62 && r < 0.72) { kind = r < 0.36 ? 0 : 2; col = [0.86, 0.60, 0.05]; }                 // cabs
    if (big && r > 0.95) { kind = e.city ? (r > 0.975 ? 7 : 5) : r > 0.97 ? 6 : 5; col = c < 0.6 ? [0.88, 0.88, 0.87] : col; }
    const a: Agent = { at: p, s, v: p.v * 0.8, len: LEN[kind], kind, scale: 0.96 + 0.08 * rnd(seed, 7), col, seed: rnd(seed, 8), pace: 0.88 + 0.24 * rnd(seed, 9), wait: 0, grant: false, fade: 1, gone: false, born: false };
    a.next = this.choose(p, seed); p.q.push(a); this.count++;
  }

  private phase(N: Node) {
    // the bigger road's direction and the other one take turns; signals where big roads or city streets meet
    if (N.axis === 0 || N.signal < 0 || (N as unknown as { deg?: number }).deg !== N.edges.length) {
      const e = [...N.edges].sort((a, b) => a.cls - b.cls || b.w - a.w)[0], p = e.p, m = p.length, q = e.a === N ? [p[2] - p[0], p[3] - p[1]] : [p[m - 4] - p[m - 2], p[m - 3] - p[m - 1]];
      N.axis = Math.atan2(q[0], q[1]) || 1e-3; (N as unknown as { deg?: number }).deg = N.edges.length;
      const major = N.edges.filter((o) => o.cls <= 1 || (o.city && o.w > 9)).length;
      N.signal = N.edges.length >= 3 && (N.edges.some((o) => o.city) ? major >= 2 : major >= 3) && N.edges.length - major >= 0 && N.edges.length > 2 ? 1 : 0;
    }
  }
  private green(N: Node, h: number): boolean {
    const t = (this.now + 60 * rnd(Math.round(N.x / 40), Math.round(N.y / 40), 3)) % 60, main = Math.abs(Math.cos(h - N.axis)) > 0.7;
    return main ? t < 30 : t > 34 && t < 56;
  }

  /** may this car go into the junction now? */
  private pass(a: Agent, l: Piece, left: number): boolean {
    const N = l.to!; this.phase(N);
    if (l.out!.q.length) { const z = l.out!.q[l.out!.q.length - 1]; if (z.s < z.len + 3 && z.v < 2) return false; }        // no room on the other side
    if (N.edges.length < 3) return true;
    const h = a.at.s[(a.at.n - 1) * 4 + 3];
    if (N.signal && !this.green(N, h)) return false;
    for (const [o] of N.held) if (o !== l && o.from !== a.at && this.cross(l, o)) return false;
    if (a.wait < 14) for (const e of N.edges) for (const q of e.lanes) if (q.to === N && q !== a.at && e !== a.at.edge && q.q.length) {
      const f = q.q[0], d = q.len - f.s; if (f.v < 1 || d > 4.5 * f.v || !f.next || (N.signal && !this.green(N, q.s[(q.n - 1) * 4 + 3]))) continue;
      const fl = this.link(q, f.next); if (!this.cross(l, fl)) continue;
      const mine = a.at.edge!.cls, his = e.cls, yieldTo = his < mine || (his === mine && (l.turn < -0.6 && fl.turn > -0.6 || (Math.abs(l.turn) > 0.6 && Math.abs(fl.turn) < 0.6) || (Math.abs(l.turn) < 0.6 === Math.abs(fl.turn) < 0.6 && d < left)));
      if (yieldTo) return false;
    }
    return true;
  }
  private crossed = new WeakMap<Piece, WeakMap<Piece, boolean>>();
  private cross(a: Piece, b: Piece): boolean {
    let m = this.crossed.get(a); if (!m) this.crossed.set(a, m = new WeakMap());
    let v = m.get(b);
    if (v === undefined) {
      v = a.out === b.out;
      for (let i = 0; i < a.n && !v; i++) for (let j = 0; j < b.n; j++) if ((a.s[i * 4] - b.s[j * 4]) ** 2 + (a.s[i * 4 + 1] - b.s[j * 4 + 1]) ** 2 < 7.5) { v = true; break; }
      m.set(b, v);
    }
    return v;
  }

  private move(p: Piece, dt: number) {
    const q = p.q;
    for (let i = 0; i < q.length; i++) {
      const a = q[i]; let gap = 1e3, dv = 0, v0 = p.v * a.pace;
      if (i) { const f = q[i - 1]; gap = f.s - f.len - a.s; dv = a.v - f.v; }
      const left = p.len - a.s;
      if (p.edge) {
        if (!a.next || a.next.dead) a.next = this.choose(p, a.seed * 100 + a.s);
        if (!a.next) { if (left < 1.5 * a.v + 2) a.fade -= dt * 1.2; if (a.fade <= 0) a.gone = true; }
        else if (left < 90) {
          const l = this.link(p, a.next);
          v0 = Math.min(v0, Math.sqrt(l.v * l.v + 2 * 1.7 * left));
          if (!a.grant && left < a.v * 2.4 + 9) { a.grant = i === 0 && this.pass(a, l, left); if (a.grant) l.to!.held.set(l, (l.to!.held.get(l) ?? 0) + 1); }
          if (!a.grant && left < a.v * a.v / 4 + 14 && left < gap) { gap = Math.max(0.1, left - 0.3 + 2); dv = a.v; }
          else if (i === 0) { const f = l.q[l.q.length - 1] ?? l.out!.q[l.out!.q.length - 1]; if (f) { const g = left + (l.q.length ? 0 : l.len) + f.s - f.len; if (g < gap) { gap = g; dv = a.v - f.v; } } }
        }
      } else if (i === 0) { const f = p.out!.q[p.out!.q.length - 1]; if (f) { gap = left + f.s - f.len; dv = a.v - f.v; } }
      const want = 2 + Math.max(0, a.v * 1.3 + a.v * dv / 4.4), acc = 1.9 * (1 - (a.v / Math.max(0.5, v0)) ** 4 - (gap < 200 ? (want / Math.max(0.3, gap)) ** 2 : 0));
      a.v = Math.max(0, a.v + Math.max(-7, acc) * dt); a.s += Math.min(a.v * dt, Math.max(0, gap - 0.4));
      a.wait = a.v < 0.4 ? a.wait + dt : 0;
      if (a.born && (a.fade += dt) >= 1) { a.fade = 1; a.born = false; }
    }
    while (q.length && (q[0].gone || q[0].s >= p.len)) {
      const a = q[0];
      if (a.gone) { q.shift(); this.count--; continue; }
      if (p.edge) {
        if (!a.next || (!a.grant && p.to!.edges.length > 2)) { a.s = p.len - 0.01; if (!a.next) a.fade = Math.min(a.fade, 0.5); break; }
        const l = this.link(p, a.next); if (!a.grant) l.to!.held.set(l, (l.to!.held.get(l) ?? 0) + 1);
        q.shift(); a.s -= p.len; a.at = l; a.grant = false; l.q.push(a);
      } else {
        const N = p.to!, h = (N.held.get(p) ?? 1) - 1; if (h > 0) N.held.set(p, h); else N.held.delete(p);
        q.shift(); a.s -= p.len; a.at = p.out!; a.next = this.choose(a.at, a.seed * 100 + this.now); p.out!.q.push(a);
      }
    }
  }

  private drop(key: string) {
    for (const id of this.tiles.get(key) ?? []) {
      const e = this.edges.get(id); if (!e) continue;
      e.tiles.delete(key); if (e.tiles.size) continue;
      this.edges.delete(id);
      for (const n of [e.a, e.b]) {
        n.edges = n.edges.filter((o) => o !== e);
        for (const [k, l] of n.links) if (l.from!.edge === e || l.out!.edge === e) { l.dead = true; this.count -= l.q.length; l.q = []; n.links.delete(k); n.held.delete(l); }
        if (!n.edges.length) { const k = `${Math.floor(n.x / 16)}_${Math.floor(n.y / 16)}`; const l = this.nodes.get(k)?.filter((o) => o !== n); if (l?.length) this.nodes.set(k, l); else this.nodes.delete(k); }
      }
      for (const p of e.lanes) { this.mark(p, false); p.dead = true; this.count -= p.q.length; p.q = []; }
    }
    this.tiles.delete(key); this.jobs.delete(key); this.kerb.delete(key);
    this.lanes = this.lanes.filter((p) => !p.dead); this.links = this.links.filter((p) => !p.dead);
  }

  /** drive on to this moment; time stands still in captures */
  step(time: number, cam: ArrayLike<number>, agl: number) {
    const t0 = performance.now(), dt = this.t < 0 ? 0 : Math.min(0.1, Math.max(0, time - this.t)); this.t = time; this.now += dt;
    const want = new Set<string>(), r = this.range + 250;
    if (this.on && agl < this.range) for (let j = Math.floor((cam[1] - r + this.H) / this.S); j <= Math.floor((cam[1] + r + this.H) / this.S); j++)
      for (let i = Math.floor((cam[0] - r + this.H) / this.S); i <= Math.floor((cam[0] + r + this.H) / this.S); i++) if (this.have.has(`${i}_${j}`)) want.add(`${i}_${j}`);
    for (const k of want) if (!this.jobs.has(k)) void this.ready(k);
    for (const k of [...this.tiles.keys()]) if (!want.has(k)) {
      // a tile's own margin, so that turning back does not build it again
      const [i, j] = k.split("_").map(Number), dx = Math.max(0, Math.abs((i + 0.5) * this.S - this.H - cam[0]) - this.S / 2), dy = Math.max(0, Math.abs((j + 0.5) * this.S - this.H - cam[1]) - this.S / 2);
      if (Math.hypot(dx, dy) > r + 500 || agl > this.range + 300) { this.drop(k); break; }
    }
    if (dt > 0) {
      // (links last: a car that leaves its lane this frame moves on in its link from the next)
      for (const p of this.links) if (p.q.length) this.move(p, dt);
      for (const p of this.lanes) if (p.q.length) this.move(p, dt);
    }
    // where a road just ends its cars are lost: as many set out again, far off
    if (dt > 0 && this.lanes.length) {
      let want = 0; for (const e of this.edges.values()) want += e.cars;
      if (this.count < want * 0.97) for (let k = 0; k < 6; k++) {
        const p = this.lanes[Math.floor(rnd(this.now * 7.1, k) * this.lanes.length)], d = Math.hypot(p.s[0] - cam[0], p.s[1] - cam[1]);
        if (p.q.length || p.len < 25 || !p.edge!.cars || d < this.range * 0.6) continue;
        this.spawn(p, p.len * 0.3 + 6, this.now * 3.3 + k); const a = p.q[0]; a.born = true; a.fade = 0; break;
      }
    }
    // finer ground arrives as the camera comes near: a few pieces a frame are laid on it again
    for (const l of [this.lanes, this.links]) for (let k = 0; k < 24 && l.length; k++) { const p = l[(this.turnZ++ >> 1) % l.length]; if (l === this.lanes || p.q.length) if (Math.abs(p.s[0] - cam[0]) + Math.abs(p.s[1] - cam[1]) < 700) this.ground(p); }
    this.stats = { cars: this.count, pieces: this.lanes.length + this.links.length, edges: this.edges.size, ms: this.stats.ms * 0.95 + 0.05 * (performance.now() - t0) };
  }

  /** every car within range: where, which way, how steep, and how much of it is there yet */
  each(cam: ArrayLike<number>, f: (x: number, y: number, z: number, h: number, slope: number, fade: number, a: Readonly<Agent>) => void) {
    const R = this.range, s = this;
    if (!s.on) return;
    for (const l of [this.lanes, this.links]) for (const p of l) if (p.q.length && Math.abs(p.s[0] - cam[0]) - p.len < R && Math.abs(p.s[1] - cam[1]) - p.len < R) for (const a of p.q) {
      // the middle of the car: half its length behind its nose
      const u = Math.min(0.99999, Math.max(0, (a.s - a.len / 2) / p.len)) * (p.n - 1), i = Math.floor(u), k = u - i, o = i * 4, q = p.s;
      let x = q[o] + (q[o + 4] - q[o]) * k, y = q[o + 1] + (q[o + 5] - q[o + 1]) * k; const h = q[o + 3] + (q[o + 7] - q[o + 3]) * k;
      const back = a.s - a.len / 2; if (back < 0) { x += Math.sin(q[3]) * back; y += Math.cos(q[3]) * back; }
      const d = Math.hypot(x - cam[0], y - cam[1]); if (d > R) continue;
      const run = p.len / (p.n - 1), z = q[o + 2] + (q[o + 6] - q[o + 2]) * k;
      f(x, y, z, h, Math.min(0.22, Math.max(-0.22, (q[o + 6] - q[o + 2]) / run)), Math.min(1, a.fade, (R - d) / (0.15 * R)), a);
    }
  }
}
