// Building generator worker: turns one level-9 tile of building records (tools/buildings_tiles.py: lidar
// footprints, eave/ridge heights, roof form, roof colour) into facade-shader geometry, a port of the UE
// pipeline's _Builder (terrapipe/buildings.py): walls with UVs in (window bays x floors), gable roofs with
// overhangs, flat roofs with parapets and clustered rooftop units. Vertex colour alpha packs the surface type
// for src/shaders/meshes.wgsl: alpha*255 = type*64 + style*16 + rnd (type 0 house wall, 1 commercial wall,
// 2 plain, 3 roof).
export interface BInit { type: "init"; base: string; root: number; cells: number; heightScale: number; heightOffset: number; holes?: number[][]; cExt?: string; packed?: boolean; dense?: boolean; stucco?: boolean }
export interface BJob { type: "gen" | "drape"; key: string; i: number; j: number; id: number; drape?: boolean; detail?: boolean }
/** v: VERT_BYTES a vertex: position f32x3, octahedral normal snorm16x2, u32 (street canyon code | material << 12), uv f32x2,
 *  colour unorm8x4 (meshes.wgsl vsTile). idx: the first `shell` indices are walls and roofs, the rest the detail that is
 *  under a pixel beyond DETAIL_M (parapets, cornices, eaves boards, porches, chimneys, small roof units)
 *  tex: the roof drape (WORKPLAN 5B.5), the tile's ortho at 1.25 m (DRAPE_N square) in pieces */
export interface DrapePiece { ti: number; tj: number; bmp: ImageBitmap }
export interface BResult { type: "done" | "drape"; id: number; v: ArrayBuffer; idx: Uint32Array; shell: number; detail?: boolean; zmin: number; zmax: number; count: number; tex?: DrapePiece[] }
export const VERT_BYTES = 32;
export const DRAPE_N = 1024, DRAPE_L = 11;
/** the drape reaches DRAPE_M px (80 m) past the tile on every side, for roofs that cross its edge */
export const DRAPE_M = 64, DRAPE_T = DRAPE_N + 2 * DRAPE_M;
import { Files } from "./pack.ts";

const L = 9, HN = 259;
const FLOOR_M = 3.1, BAY_M = 3.2;
const T_HOUSE = 0, T_COMMERCIAL = 1, T_PLAIN = 2, T_ROOF = 3;
const HOUSE_SIDING = [[0.80, 0.75, 0.62], [0.88, 0.87, 0.83], [0.66, 0.68, 0.68], [0.62, 0.69, 0.75],
  [0.74, 0.66, 0.52], [0.62, 0.67, 0.58], [0.56, 0.32, 0.25], [0.83, 0.80, 0.72]];
// Sonoran stucco: sand, tan, cream, clay and grey-beige
const DESERT_STUCCO = [[0.76, 0.66, 0.53], [0.82, 0.74, 0.62], [0.70, 0.60, 0.49], [0.86, 0.80, 0.70], [0.73, 0.61, 0.51], [0.66, 0.60, 0.53], [0.79, 0.69, 0.58]];
const COMMERCIAL_WALLS = [[0.78, 0.71, 0.58], [0.62, 0.63, 0.62], [0.52, 0.31, 0.25], [0.84, 0.84, 0.81],
  [0.42, 0.35, 0.29], [0.70, 0.68, 0.62]];
const SHINGLES = [[0.20, 0.20, 0.21], [0.30, 0.28, 0.26], [0.24, 0.22, 0.20], [0.36, 0.33, 0.30], [0.28, 0.30, 0.32]];

let files: Promise<Files>;
let cfg: BInit;
type P = [number, number];

function rng(seed: number) {
  let s = (seed * 2654435761 + 1013904223) >>> 0;
  return () => { s = (Math.imul(s ^ (s >>> 15), 0x2c1b3c6d) + 0x9e3779b9) >>> 0; s ^= s >>> 13; return (s >>> 0) / 4294967296; };
}
const surf = (t: number, style = 0, rnd = 0) => (t * 64 + style * 16 + rnd) / 255;

/** Street canyons (WORKPLAN 5B.6): every building's walls hashed on an 8 m grid, so a wall can find the building
 *  across the street (one ray from its middle along its normal, up to 60 m) and that building's eave height.
 *  The answer rides in the wall normal's length (meshes.wgsl decodes it): 1 + qW + 32 qH, W = 2 qW m street width,
 *  H = 4 qH m of the opposite eave above this wall's base; a plain unit normal means open sky. Buildings in the
 *  next tile are not seen (those walls read as open). */
class Canyon {
  private seg: number[] = [];   // ax, ay, bx, by, owner, top z
  private grid = new Map<number, number[]>();
  private static C = 8;
  private key(i: number, j: number) { return (i + 32768) * 65536 + (j + 32768); }
  add(owner: number, ring: P[], top: number) {
    const C = Canyon.C;
    for (let k = 0; k < ring.length; k++) {
      const a = ring[k], b = ring[(k + 1) % ring.length], id = this.seg.length / 6;
      this.seg.push(a[0], a[1], b[0], b[1], owner, top);
      const i0 = Math.floor(Math.min(a[0], b[0]) / C), i1 = Math.floor(Math.max(a[0], b[0]) / C);
      const j0 = Math.floor(Math.min(a[1], b[1]) / C), j1 = Math.floor(Math.max(a[1], b[1]) / C);
      if ((i1 - i0 + 1) * (j1 - j0 + 1) > 400) continue;   // absurdly long edge: skip rather than flood the grid
      for (let i = i0; i <= i1; i++) for (let j = j0; j <= j1; j++) {
        const kk = this.key(i, j); let l = this.grid.get(kk); if (!l) this.grid.set(kk, (l = [])); l.push(id);
      }
    }
  }
  query(owner: number, a: P, b: P, n: number[], z0: number): number {
    const C = Canyon.C, S = this.seg;
    const mx = (a[0] + b[0]) / 2 + n[0] * 0.2, my = (a[1] + b[1]) / 2 + n[1] * 0.2;
    let best = 60, top = 0;
    const seen = new Set<number>();
    for (let t = 0; t <= best + C; t += C / 2) {
      const kk = this.key(Math.floor((mx + n[0] * t) / C), Math.floor((my + n[1] * t) / C));
      for (const id of this.grid.get(kk) ?? []) {
        if (seen.has(id)) continue; seen.add(id);
        const o = id * 6;
        if (S[o + 4] === owner) continue;
        // m + n t = A + (B - A) u
        const ex = S[o + 2] - S[o], ey = S[o + 3] - S[o + 1];
        const den = n[0] * ey - n[1] * ex;
        if (Math.abs(den) < 1e-6) continue;
        const qx = S[o] - mx, qy = S[o + 1] - my;
        const tt = (qx * ey - qy * ex) / den, u = (qx * n[1] - qy * n[0]) / den;
        if (u < 0 || u > 1 || tt < 0.5 || tt >= best) continue;
        best = tt; top = S[o + 5];
      }
      if (top && t > best) break;
    }
    if (!top) return 1;
    const qW = Math.min(31, Math.max(1, Math.round(best / 2))), qH = Math.min(127, Math.max(0, Math.round((top - z0) / 4)));
    return 2 + qW + 32 * qH;
  }
}

const LEAN_STEP = 1.25;
const leanCode = (l?: number[]) => { const q = (v: number) => Math.min(63, Math.max(1, Math.round(v / LEAN_STEP) + 32)); return l ? q(l[0]) | (q(l[1]) << 6) : 32 | (32 << 6); };
class Builder {
  private buf = new ArrayBuffer(1 << 20);
  private f = new Float32Array(this.buf);
  private i16 = new Int16Array(this.buf);
  private u32 = new Uint32Array(this.buf);
  private u8 = new Uint8Array(this.buf);
  shell: number[] = [];
  extra: number[] = [];
  zmin = Infinity;
  zmax = -Infinity;
  private n = 0;
  /** true while small detail is made: kept apart in the index list, and left out altogether for far tiles */
  det = false;
  constructor(private withDetail: boolean) {}
  /** where the photo shows this roof, off its footprint (tools/lean.py): draped roof vertices carry it in place of a
   * wall's canyon code, 6 bits each way in steps of a drape texel (meshes.wgsl vsTile) */
  lean = leanCode();
  /** set while a building's walls are made: the street-canyon code for a wall (Canyon.query) */
  cyn: ((a: P, b: P, n: number[], z0: number) => number) | null = null;
  vert(x: number, y: number, z: number, nx: number, ny: number, nz: number, u: number, w: number, c: number[]) {
    if (this.det && !this.withDetail) return 0;
    if ((this.n + 1) * VERT_BYTES > this.buf.byteLength) {
      const old = this.u8;
      this.buf = new ArrayBuffer(old.length * 2);
      this.f = new Float32Array(this.buf); this.i16 = new Int16Array(this.buf); this.u32 = new Uint32Array(this.buf); this.u8 = new Uint8Array(this.buf);
      this.u8.set(old);
    }
    const o = this.n * 8, len = Math.hypot(nx, ny, nz) || 1, code = len > 1.5 ? Math.round(len - 1) : 0;
    const l1 = Math.abs(nx) + Math.abs(ny) + Math.abs(nz) || 1;
    let ox = nx / l1, oy = ny / l1;
    if (nz < 0) [ox, oy] = [(1 - Math.abs(oy)) * (ox < 0 ? -1 : 1), (1 - Math.abs(ox)) * (oy < 0 ? -1 : 1)];
    const a64 = c[3] * 255 / 64 + 0.002, isDraped = a64 >= T_ROOF && a64 < T_ROOF + 1 && a64 % 1 >= 0.498;
    const mat = Math.max(0, Math.floor(c[0] / 2)), by = (v: number) => Math.round(Math.min(1, Math.max(0, v)) * 255);
    this.f[o] = x; this.f[o + 1] = y; this.f[o + 2] = z;
    this.i16[o * 2 + 6] = Math.round(ox * 32767); this.i16[o * 2 + 7] = Math.round(oy * 32767);
    this.u32[o + 4] = (isDraped ? this.lean : Math.min(4095, code)) | (mat << 12);
    this.f[o + 5] = u; this.f[o + 6] = w;
    const q = o * 4 + 28;
    this.u8[q] = by(c[0] - 2 * mat); this.u8[q + 1] = by(c[1]); this.u8[q + 2] = by(c[2]); this.u8[q + 3] = by(c[3]);
    if (z < this.zmin) this.zmin = z;
    if (z > this.zmax) this.zmax = z;
    return this.n++;
  }
  index(...k: number[]) { if (!this.det) this.shell.push(...k); else if (this.withDetail) this.extra.push(...k); }
  vertices() { return this.buf.slice(0, this.n * VERT_BYTES); }
  /** quad a b c d (counter-clockwise seen from outside), normal n */
  quad(p: number[][], n: number[], uv: number[][], c: number[]) {
    const k = p.map((q, i) => this.vert(q[0], q[1], q[2], n[0], n[1], n[2], uv[i][0], uv[i][1], c));
    this.index(k[0], k[1], k[2], k[0], k[2], k[3]);
  }
  tri(p: number[][], n: number[], uv: number[][], c: number[]) {
    const k = p.map((q, i) => this.vert(q[0], q[1], q[2], n[0], n[1], n[2], uv[i][0], uv[i][1], c));
    this.index(k[0], k[1], k[2]);
  }
  /** walls along a counter-clockwise ring (outward normals); inward flips them (parapet inner faces) */
  walls(ring: P[], z0: number, z1: number, rgb: number[], s: number, floors = 0, inward = false, frontK = -1, frontS = 0, frontRgb?: number[]) {
    const fl = floors || Math.max(1, Math.round((z1 - z0) / FLOOR_M));
    for (let k = 0; k < ring.length; k++) {
      const a = ring[k], b = ring[(k + 1) % ring.length];
      const dx = b[0] - a[0], dy = b[1] - a[1], len = Math.hypot(dx, dy);
      if (len < 0.05) continue;
      const bays = Math.max(1, Math.round(len / BAY_M));
      let n = [dy / len, -dx / len, 0];
      let pa = a, pb = b;
      if (inward) { n = [-n[0], -n[1], 0]; pa = b; pb = a; }
      else if (this.cyn) { const sc = this.cyn(a, b, n, z0); n = [n[0] * sc, n[1] * sc, 0]; }
      this.quad([[pa[0], pa[1], z0], [pb[0], pb[1], z0], [pb[0], pb[1], z1], [pa[0], pa[1], z1]], n,
        [[0, 0], [bays, 0], [bays, fl], [0, fl]], [...(k === frontK && frontRgb ? frontRgb : rgb), k === frontK ? frontS : s]);
    }
  }
  /** flat polygon at height z (counter-clockwise ring), ear-clipped */
  flat(ring: P[], z: number, c: number[]) {
    const ox = Math.min(...ring.map((p) => p[0])), oy = Math.min(...ring.map((p) => p[1]));
    const base = ring.map((p) => this.vert(p[0], p[1], z, 0, 0, 1, (p[0] - ox) / 2, (p[1] - oy) / 2, c));
    for (const [a, b, d] of earclip(ring)) this.index(base[a], base[b], base[d]);
  }
}

function area2(r: P[]) { let s = 0; for (let k = 0; k < r.length; k++) { const a = r[k], b = r[(k + 1) % r.length]; s += a[0] * b[1] - b[0] * a[1]; } return s; }
function earclip(r: P[]): number[][] {
  const idx = r.map((_, i) => i), out: number[][] = [];
  const cross = (o: P, a: P, b: P) => (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
  const inside = (p: P, a: P, b: P, c: P) => cross(a, b, p) >= 0 && cross(b, c, p) >= 0 && cross(c, a, p) >= 0;
  let guard = 0;
  while (idx.length > 3 && guard++ < 4000) {
    let cut = false;
    for (let k = 0; k < idx.length; k++) {
      const i0 = idx[(k + idx.length - 1) % idx.length], i1 = idx[k], i2 = idx[(k + 1) % idx.length];
      const a = r[i0], b = r[i1], c = r[i2];
      if (cross(a, b, c) <= 1e-9) continue;   // reflex
      let ok = true;
      for (const q of idx) {
        if (q === i0 || q === i1 || q === i2) continue;
        const pq = r[q];
        // a hole's bridge duplicates vertices: a copy sitting on a corner doesn't block the ear
        if ((pq[0] === a[0] && pq[1] === a[1]) || (pq[0] === b[0] && pq[1] === b[1]) || (pq[0] === c[0] && pq[1] === c[1])) continue;
        if (inside(pq, a, b, c)) { ok = false; break; }
      }
      if (!ok) continue;
      out.push([i0, i1, i2]); idx.splice(k, 1); cut = true; break;
    }
    if (!cut) break;   // degenerate ring: fan the rest
  }
  for (let k = 1; k + 1 < idx.length; k++) out.push([idx[0], idx[k], idx[k + 1]]);
  return out;
}
/** inset a counter-clockwise ring by d metres (mitred; fine for the simple footprints the detector makes) */
function inset(r: P[], d: number): P[] {
  return r.map((p, k) => {
    const a = r[(k + r.length - 1) % r.length], b = r[(k + 1) % r.length];
    const n1 = norm2([-(p[1] - a[1]), p[0] - a[0]]), n2 = norm2([-(b[1] - p[1]), b[0] - p[0]]);   // inward (left) normals
    const m = norm2([n1[0] + n2[0], n1[1] + n2[1]]);
    const s = d / Math.max(0.3, m[0] * n1[0] + m[1] * n1[1]);
    return [p[0] + m[0] * s, p[1] + m[1] * s] as P;
  });
}
function norm2(v: number[]) { const l = Math.hypot(v[0], v[1]) || 1; return [v[0] / l, v[1] / l]; }

async function heights(i: number, j: number): Promise<Uint16Array | null> {
  return (await (await files).heights(L, i, j))?.heights ?? null;
}

/** The level-9 tile's ortho: its level-11 colour tiles (4 x 4, 258 px with a 1 px apron) as bitmaps, tj counting
 * rows from the north, plus the ring of neighbours (ti/tj -1 and 4) whose inner DRAPE_M px border the tile. Decoded here, copied to the GPU on the main thread (a 2D canvas would premultiply the
 * water-mask alpha away). */
async function drape(i9: number, j9: number): Promise<DrapePiece[] | undefined> {
  const f = 2 ** (DRAPE_L - L);
  if (256 * f !== DRAPE_N) return undefined;
  const n = f + 2;
  const got = await Promise.all(Array.from({ length: n * n }, async (_, k) => {
    const ti = (k % n) - 1, tj = Math.floor(k / n) - 1;
    const i = i9 * f + ti, j = j9 * f + (f - 1 - tj);
    try {
      const bmp = await (await files).bitmap("c", DRAPE_L, i, j);
      return bmp && { ti, tj, bmp };
    } catch { return null; }
  }));
  const ok = got.filter((x): x is DrapePiece => !!x);
  return ok.length ? ok : undefined;
}

async function gen(job: BJob): Promise<BResult> {
  const S = cfg.root / 2 ** L, half = cfg.root / 2;
  const x0 = -half + job.i * S, y1 = -half + (job.j + 1) * S, hs = S / cfg.cells;
  const [recs, hts] = await Promise.all([
    files.then((f) => f.json(`b/${job.key}.json`)).then((d) => d.b as (number[] | V2)[]),
    heights(job.i, job.j),
  ]);
  const ground = (x: number, y: number) => {
    if (!hts) return 0;
    const cx = (x - x0) / hs + 1, ry = (y1 - y) / hs + 1;
    const c0 = Math.min(HN - 2, Math.max(0, Math.floor(cx))), r0 = Math.min(HN - 2, Math.max(0, Math.floor(ry)));
    const fx = cx - c0, fy = ry - r0;
    const g = (c: number, r: number) => (hts[r * HN + c] - cfg.heightOffset) * cfg.heightScale;
    return (g(c0, r0) * (1 - fx) + g(c0 + 1, r0) * fx) * (1 - fy) + (g(c0, r0 + 1) * (1 - fx) + g(c0 + 1, r0 + 1) * fx) * fy;
  };
  const B = new Builder(!!job.detail);
  const canyon = new Canyon();
  recs.forEach((r0, k) => {
    if (Array.isArray(r0)) return;
    const ring = ringOf(r0.o);
    if (ring.length < 3) return;
    if (area2(ring) < 0) ring.reverse();
    const base = Math.min(...ring.map((p) => ground(p[0], p[1]))) - 0.3;
    canyon.add(k, ring, base + 0.3 + r0.e);
  });
  for (let k = 0; k < recs.length; k++) {
    const r0 = recs[k];
    if (!Array.isArray(r0)) {
      B.cyn = (a, b, n, z0) => canyon.query(k, a, b, n, z0);
      genV2(B, r0, ground);
      B.cyn = null;
      continue;
    }
    const r = r0;
    const [kind, eaveH, ridgeH, pitched, rr, rg, rb, seed] = r;
    const R = rng(seed);
    let ring: P[];
    let rect: { c: P; u: P; v: P; hl: number; hw: number } | null = null;
    if (r[8] === 0) {
      const [, cx, cy, hl, hw, a] = r.slice(8);
      const u: P = [Math.cos(a), Math.sin(a)], v: P = [-u[1], u[0]];
      rect = { c: [cx, cy], u, v, hl, hw };
      ring = [[-1, -1], [1, -1], [1, 1], [-1, 1]].map(([s, t]) => [cx + s * hl * u[0] + t * hw * v[0], cy + s * hl * u[1] + t * hw * v[1]] as P);
    } else {
      const q = r.slice(9);
      ring = [];
      for (let k = 0; k + 1 < q.length; k += 2) ring.push([q[k], q[k + 1]]);
      if (ring.length < 3) continue;
    }
    // under a hero AOI that brings its own buildings: skip (centre of the footprint's bounding box)
    if (cfg.holes?.length) {
      const xs = ring.map((p) => p[0]), ys = ring.map((p) => p[1]);
      const mx = (Math.min(...xs) + Math.max(...xs)) / 2, my = (Math.min(...ys) + Math.max(...ys)) / 2;
      if (cfg.holes.some((h) => mx >= h[0] && mx <= h[2] && my >= h[1] && my <= h[3])) continue;
    }
    if (area2(ring) < 0) ring.reverse();
    const area = Math.abs(area2(ring)) / 2;
    const base = Math.min(...ring.map((p) => ground(p[0], p[1]))) - 0.3;
    const eave = base + 0.3 + eaveH, ridge = base + 0.3 + ridgeH;
    const house = kind === 0;
    const rnd = Math.floor(R() * 16);
    const style = eaveH < 6.5 && area > 600 ? 3 : (() => { const x = R(); return x < 0.45 ? 0 : x < 0.85 ? 1 : 2; })();
    const pal = house ? HOUSE_SIDING : COMMERCIAL_WALLS;
    const wb = pal[Math.floor(R() * pal.length)], jit = 0.93 + 0.12 * R();
    const wall = wb.map((c) => Math.min(0.95, Math.max(0.1, c * jit)));
    const sw = house ? surf(T_HOUSE, 0, rnd) : surf(T_COMMERCIAL, style, rnd);
    const plain = surf(T_PLAIN, house ? 0 : 1, rnd);
    const meas = [rr / 255, rg / 255, rb / 255];
    let roof: number[];
    if (pitched) {
      // NAIP colour pulled into a shingle range (NAIP is hazy and trees overhang roofs)
      const sh = SHINGLES[Math.floor(R() * SHINGLES.length)], lum = 0.3 * meas[0] + 0.59 * meas[1] + 0.11 * meas[2];
      roof = sh.map((c) => Math.min(0.6, Math.max(0.08, c * (0.8 + 0.8 * lum))));
    } else roof = meas.map((c) => Math.min(0.9, Math.max(0.15, c * 1.05)));

    if (pitched && rect) {
      const { c, u, v, hl, hw } = rect;
      const P2 = (s: number, t: number): P => [c[0] + s * hl * u[0] + t * hw * v[0], c[1] + s * hl * u[1] + t * hw * v[1]];
      B.walls(ring, base, eave, wall, sw);
      // gable ends (short sides, along u), real-scale UVs continuing the wall's floors
      const wB = (2 * hw) / BAY_M, v0 = (eave - base) / FLOOR_M, v1 = (ridge - base) / FLOOR_M;
      for (const s of [-1, 1]) {
        const a = P2(s, -s), d = P2(s, s), m = P2(s, 0);
        const n = [u[0] * s, u[1] * s, 0];
        B.tri([[a[0], a[1], eave], [d[0], d[1], eave], [m[0], m[1], ridge]], n, [[0, v0], [wB, v0], [wB / 2, v1]], [...wall, plain]);
      }
      // roof planes with a 0.4 m overhang
      const ov = 0.4, drop = ov * (ridge - eave) / Math.max(hw, 1);
      for (const t of [-1, 1]) {
        const e0 = P2(-1 - ov / hl, t * (1 + ov / hw)), e1 = P2(1 + ov / hl, t * (1 + ov / hw));
        const r0 = P2(-1 - ov / hl, 0), r1 = P2(1 + ov / hl, 0);
        const slope = (ridge - eave) / hw;
        const nn = [v[0] * t * slope, v[1] * t * slope, 1], nl = Math.hypot(nn[0], nn[1], nn[2]);
        const n = nn.map((x) => x / nl);
        const Lr = 2 * hl / 2;
        const quad = t > 0 ? [[e1[0], e1[1], eave - drop], [e0[0], e0[1], eave - drop], [r0[0], r0[1], ridge], [r1[0], r1[1], ridge]]
          : [[e0[0], e0[1], eave - drop], [e1[0], e1[1], eave - drop], [r1[0], r1[1], ridge], [r0[0], r0[1], ridge]];
        B.quad(quad, n, [[0, 0], [Lr, 0], [Lr, 2], [0, 2]], [...roof, surf(T_ROOF, 0, rnd)]);
      }
    } else {
      B.walls(ring, base, eave, wall, sw);
      B.flat(ring, eave, [...roof, surf(T_ROOF, 0, rnd)]);
      if (!house || area > 300) {
        // parapet with coping, then a few rooftop units grouped over one or two plant rooms
        const inner = inset(ring, 0.35), h = 0.9;
        B.walls(ring, eave, eave + h, wall, plain, 1);
        B.walls(inner, eave, eave + h, wall, plain, 1, true);
        for (let k = 0; k < ring.length; k++) {
          const a = ring[k], b = ring[(k + 1) % ring.length], bi = inner[(k + 1) % ring.length], ai = inner[k];
          B.quad([[a[0], a[1], eave + h], [b[0], b[1], eave + h], [bi[0], bi[1], eave + h], [ai[0], ai[1], eave + h]], [0, 0, 1],
            [[0, 0], [1, 0], [1, 1], [0, 1]], [...wall, surf(T_PLAIN, 3)]);
        }
        if (rect && area > 600 && rect.hl > 6 && rect.hw > 6) {
          const n = Math.min(8, 1 + Math.floor(area / 2500));
          const cl: P[] = [];
          for (let k = 0; k < (n <= 3 ? 1 : 2); k++) cl.push([(R() * 2 - 1) * (rect.hl - 5), (R() * 2 - 1) * (rect.hw - 5)]);
          for (let k = 0; k < n; k++) {
            const q = cl[k % cl.length];
            const s = Math.max(-(rect.hl - 4), Math.min(rect.hl - 4, q[0] + (R() - 0.5) * 8));
            const t = Math.max(-(rect.hw - 4), Math.min(rect.hw - 4, q[1] + (R() - 0.5) * 8));
            const w = 0.9 + 0.85 * R(), d = 0.7 + 0.55 * R(), hh = 1.0 + 0.7 * R();
            const grey = 0.6 + 0.15 * R(), g = [grey, grey, grey * 1.02];
            const box = [[-w, -d], [w, -d], [w, d], [-w, d]].map(([a, b]) =>
              [rect!.c[0] + (s + a) * rect!.u[0] + (t + b) * rect!.v[0], rect!.c[1] + (s + a) * rect!.u[1] + (t + b) * rect!.v[1]] as P);
            B.walls(box, eave, eave + hh, g, surf(T_PLAIN, 3), 1);
            B.flat(box, eave + hh, [...g, surf(T_ROOF, 1)]);
          }
        }
      }
    }
  }
  const idx = new Uint32Array(B.shell.length + B.extra.length);
  idx.set(B.shell); idx.set(B.extra, B.shell.length);
  return { type: "done", id: job.id, v: B.vertices(), idx, shell: B.shell.length, detail: !!job.detail, zmin: B.zmin, zmax: B.zmax, count: recs.length };
}


// ------------------------------------------------------------------------------------------------------
// Record format v2 (tools/buildings_tiles.py, WORKPLAN 5B.2/5B.3): one building part per record.
//   t type, f roof form, e eave and r ridge (m above ground), p pitch (rise/run), a frame angle (u = (cos a,
//   sin a), v = (u.y, -u.x)), c NAIP roof colour, s seed, n wall-sharing neighbours, o outer ring, h holes,
//   q rectangles [cx, cy, half along u, half along v, form, ridge axis 0 = along u], x rooftop objects
//   [kind 0 box / 1 water tower, cx, cy, half u, half v, height].
export interface V2 { t: number; f: number; e: number; r: number; p: number; a: number; c: number[]; s: number; n: number;
  o: number[]; h?: number[][]; q?: number[][]; x?: number[][]; d?: number; l?: number[] }
const FLAT = 0, SHED = 1, GABLE = 2, HIP = 3, HALF_HIP = 4, GAMBREL = 5, MANSARD = 6, PYRAMID = 7, ARCHED = 8, DOME = 9;
const HOUSE = 0, ROWHOUSE = 1, SHOP = 2, OFFICE = 3, TOWER = 4, WAREHOUSE = 5, HANGAR = 6, MIDRISE = 7, CHURCH = 8;
const FLOOR_BY_TYPE = [2.8, 3.1, 4.2, 3.8, 3.9, 6.0, 8.0, 3.2, 5.0];
// Surface materials (WORKPLAN 5B.4): layers of public/assets/buildings (tools/building_materials.py), carried in
// the vertex colour's red channel as r + 2 * (layer + 1) so the vertex format stays as it is (meshes.wgsl decodes).
const M = { VINYL: 0, BRICK_RED: 1, BRICK_BUFF: 2, STUCCO: 3, CMU: 4, PRECAST: 5, METAL_PANEL: 6, ASHLAR: 7, WOOD_SHINGLE: 8,
  ASPHALT: 9, SEAM: 10, MEMBRANE: 11, GRAVEL: 12, SLATE: 13, CLAY: 14, CORRUGATED: 15 } as const;
const withMat = (c: number[], m: number) => [c[0] + 2 * (m + 1), c[1], c[2], ...c.slice(3)];
type Pick = [number, number][];
const pick = (R: () => number, p: Pick) => {
  let s = 0; for (const [, w] of p) s += w;
  let x = R() * s; for (const [m, w] of p) { x -= w; if (x <= 0) return m; }
  return p[p.length - 1][0];
};
/** wall material from type, size, height and region. The shares are priors to be calibrated against the
 * reference census (reference/regions/buildings_census.json); see WORKPLAN 5B.4. */
function wallMaterial(R: () => number, t: number, floors: number, area: number, dense: boolean): number {
  if (t === HANGAR) return pick(R, [[M.METAL_PANEL, 6], [M.CORRUGATED, 3], [M.PRECAST, 1]]);
  if (t === WAREHOUSE) return pick(R, [[M.METAL_PANEL, 5], [M.CMU, 4], [M.PRECAST, 2]]);
  if (!dense && cfg.stucco) {
    if (t === HOUSE || t === ROWHOUSE) return pick(R, [[M.STUCCO, 93], [M.CMU, 7]]);
    if (t === SHOP || t === MIDRISE || t === CHURCH) return pick(R, [[M.STUCCO, 75], [M.CMU, 15], [M.ASHLAR, 10]]);
    if (t === OFFICE) return pick(R, [[M.STUCCO, 50], [M.PRECAST, 40], [M.CMU, 10]]);
  }
  if (!dense) {
    // houses: the 18 suburb references give ~31% brick (they skew Californian, so stucco is left low here)
    if (t === HOUSE) return pick(R, [[M.VINYL, 64], [M.BRICK_RED, 20], [M.BRICK_BUFF, 5], [M.STUCCO, 4], [M.WOOD_SHINGLE, 6], [M.CMU, 1]]);
    if (t === ROWHOUSE) return pick(R, [[M.VINYL, 60], [M.BRICK_RED, 32], [M.BRICK_BUFF, 8]]);
    // strip retail: beige stucco/EIFS fronts first, then brick and painted block (3 strip-mall references)
    if (t === SHOP) return pick(R, [[M.STUCCO, 42], [M.BRICK_RED, 22], [M.CMU, 20], [M.BRICK_BUFF, 10], [M.METAL_PANEL, 6]]);
    if (t === OFFICE) return pick(R, [[M.PRECAST, 30], [M.BRICK_RED, 28], [M.STUCCO, 24], [M.BRICK_BUFF, 10], [M.CMU, 8]]);
    if (t === CHURCH) return pick(R, [[M.BRICK_RED, 55], [M.ASHLAR, 25], [M.VINYL, 20]]);
    return pick(R, [[M.BRICK_RED, 35], [M.PRECAST, 25], [M.STUCCO, 20], [M.BRICK_BUFF, 20]]);
  }
  // dense urban, the types denseFacade leaves here (shops, offices, warehouses): low-rise commercial in NYC is
  // mostly brick, then stucco or painted block, precast on offices
  if (t === SHOP) return pick(R, [[M.BRICK_RED, 40], [M.BRICK_BUFF, 18], [M.STUCCO, 24], [M.CMU, 10], [M.ASHLAR, 8]]);
  if (t === OFFICE) return pick(R, [[M.PRECAST, 30], [M.BRICK_RED, 26], [M.ASHLAR, 18], [M.BRICK_BUFF, 14], [M.STUCCO, 12]]);
  return pick(R, [[M.BRICK_RED, 40], [M.PRECAST, 25], [M.STUCCO, 20], [M.BRICK_BUFF, 15]]);
}
/** Dense-urban facades as a whole: material, window style (meshes.wgsl: 0 ribbon, 1 punched, 2 curtain wall)
 * and colour together, since a glass tower and a limestone one differ in all three. Lower Manhattan towers are
 * mostly glass curtain walls and pale stone, the pre-war midrises brick and stone, Brooklyn's rows brick and
 * brownstone (WORKPLAN 5B.4; shares to be calibrated against the reference census). */
const CURTAIN = [[0.16, 0.18, 0.20], [0.30, 0.32, 0.34], [0.22, 0.20, 0.17], [0.48, 0.50, 0.52], [0.10, 0.10, 0.11]];
// weathered stone and precast are mid-greys and beiges in the aerial references, not near-white
const LIMESTONE = [[0.70, 0.66, 0.58], [0.64, 0.61, 0.55], [0.55, 0.53, 0.50], [0.74, 0.71, 0.64]];
const PRECAST_C = [[0.62, 0.60, 0.56], [0.52, 0.51, 0.49], [0.68, 0.64, 0.57], [0.45, 0.44, 0.43]];
// NYC brick reads dark red-brown to purple-brown in the references, rarely orange
const RED_BRICK = [[0.42, 0.24, 0.19], [0.36, 0.21, 0.18], [0.48, 0.28, 0.21], [0.33, 0.22, 0.20], [0.52, 0.33, 0.25]];
// Mid-Atlantic house brick: muted red to red-brown, some with a darker blend
const MD_BRICK = [[0.42, 0.20, 0.17], [0.38, 0.19, 0.17], [0.46, 0.24, 0.20], [0.36, 0.20, 0.18], [0.50, 0.28, 0.24]];
// Greenwich Village / federal-style rows: brighter orange-red brick in the references
const ROW_BRICK = [[0.56, 0.28, 0.20], [0.60, 0.31, 0.22], [0.52, 0.26, 0.20]];
const BUFF_BRICK = [[0.68, 0.60, 0.48], [0.72, 0.68, 0.60], [0.58, 0.48, 0.38]];
const BROWNSTONE = [[0.42, 0.31, 0.25], [0.48, 0.36, 0.29]];
const PAINT = [[0.80, 0.78, 0.72], [0.70, 0.62, 0.50], [0.60, 0.64, 0.66], [0.74, 0.52, 0.40]];
interface Facade { m: number; style: number; col: number[] }
function denseFacade(R: () => number, t: number, floors: number): Facade {
  const of = (m: number, style: number, pal: number[][]) => ({ m, style, col: pal[Math.floor(R() * pal.length)] });
  const k = R() * 100;
  if (t === TOWER || floors >= 20) {
    // towers: prior 52/28 glass/stone, census of 3 Lower Manhattan tower photos 35/48: split the difference
    if (k < 44) return of(M.METAL_PANEL, 2, CURTAIN);
    if (k < 80) return of(M.ASHLAR, 1, LIMESTONE);
    if (k < 92) return of(M.PRECAST, 0, PRECAST_C);
    return of(M.BRICK_BUFF, 1, BUFF_BRICK);
  }
  if (t === MIDRISE || floors >= 6) {
    // mid-rises: the Midtown aerial reads mostly dark red-brown brick, then buff brick and stone
    if (k < 36) return of(M.BRICK_RED, 1, RED_BRICK);
    if (k < 52) return of(M.BRICK_BUFF, 1, BUFF_BRICK);
    if (k < 68) return of(M.ASHLAR, 1, LIMESTONE);
    if (k < 80) return of(M.PRECAST, 0, PRECAST_C);
    // curtain walls only on the taller (post-war) mid-rises: 6-9 floors is the pre-war walk-up and loft
    // stock, masonry in every street reference (the row_street_15m walk-ups went glass on part-id luck)
    if (k < 92 && floors >= 10) return of(M.METAL_PANEL, 2, CURTAIN);
    if (k < 92) return of(M.BRICK_RED, 1, RED_BRICK);
    return of(M.STUCCO, 1, PAINT);
  }
  if (t === CHURCH) return k < 60 ? of(M.ASHLAR, 1, LIMESTONE) : of(M.BRICK_RED, 1, RED_BRICK);
  // rows and small walk-ups: census of 11 Manhattan street photos gives ~56% red brick, ~40% brownstone or
  // limestone, a few painted fronts (reference/regions/buildings_census.json)
  if (k < 54) return of(M.BRICK_RED, 1, k < 20 ? ROW_BRICK : RED_BRICK);
  if (k < 74) return of(M.ASHLAR, 1, BROWNSTONE);
  if (k < 88) return of(M.ASHLAR, 1, LIMESTONE);
  if (k < 95) return of(M.STUCCO, 1, PAINT);
  return of(M.VINYL, 1, PAINT);
}
/** roof material: pitched houses are asphalt shingle (Mid-Atlantic), flat roofs membrane or gravel ballast */
/** Colour of a flat (or metal) roof from the photo's median. Roofing is white or grey membrane, gravel or black bitumen,
 *  sometimes red or tan; it is not blue or green. A blue median is a roof photographed in a neighbour's shadow (lit by
 *  the sky alone), a green one has a tree or moss over it: both keep their brightness and lose the hue. Warm hues stay,
 *  up to a brick red. */
function flatRoof(c: number[]): number[] {
  const L = Math.max(0.05, 0.3 * c[0] + 0.59 * c[1] + 0.11 * c[2]), l = Math.min(0.88, Math.max(0.24, L * 1.05));
  const warm = c[0] >= c[1] && c[1] >= c[2] * 0.98;
  if (!warm) return [l, l, l * 0.985];
  const k = Math.min(1, 0.45 / Math.max(1e-3, (c[0] - c[2]) / L));      // (r - b) at most 0.45 of the brightness
  return c.map((v) => Math.min(0.9, l * (1 + k * (v / L - 1))));
}
function roofMaterial(R: () => number, t: number, f: number, area: number): number {
  if (f === ARCHED || f === DOME) return pick(R, [[M.SEAM, 5], [M.CORRUGATED, 5]]);
  if (f === FLAT) return area > 3000 ? pick(R, [[M.MEMBRANE, 7], [M.GRAVEL, 3]]) : pick(R, [[M.MEMBRANE, 6], [M.GRAVEL, 4]]);
  if (t === HANGAR || t === WAREHOUSE) return pick(R, [[M.SEAM, 6], [M.CORRUGATED, 4]]);
  if (t === CHURCH) return pick(R, [[M.SLATE, 5], [M.ASPHALT, 5]]);
  if (cfg.stucco && t !== WAREHOUSE) return pick(R, t === HOUSE || t === ROWHOUSE ? [[M.CLAY, 80], [M.ASPHALT, 20]] : [[M.CLAY, 60], [M.SEAM, 40]]);
  if (t === HOUSE || t === ROWHOUSE) return pick(R, [[M.ASPHALT, 94], [M.SEAM, 4], [M.SLATE, 1], [M.WOOD_SHINGLE, 1]]);
  return pick(R, [[M.ASPHALT, 55], [M.SEAM, 35], [M.SLATE, 10]]);
}
const MIDRISE_WALLS = [[0.55, 0.30, 0.22], [0.48, 0.27, 0.20], [0.62, 0.42, 0.30], [0.74, 0.68, 0.58], [0.80, 0.76, 0.66],
  [0.66, 0.56, 0.44], [0.42, 0.24, 0.18], [0.70, 0.66, 0.60]];
const TOWER_WALLS = [[0.42, 0.47, 0.52], [0.30, 0.34, 0.38], [0.55, 0.58, 0.60], [0.72, 0.70, 0.64], [0.36, 0.40, 0.44], [0.62, 0.60, 0.55]];
const METAL = [[0.62, 0.63, 0.62], [0.70, 0.71, 0.70], [0.55, 0.57, 0.58]];
const ROOF_UV = 2.24;
const DRAPE_MAX_M = 25;   // ridge height above which the photo's roof has leaned off the footprint     // metres per roof UV unit (16 shingle courses of 0.14 m)

function ringOf(f: number[]): P[] { const r: P[] = []; for (let k = 0; k + 1 < f.length; k += 2) r.push([f[k], f[k + 1]]); return r; }

/** one simple ring from an outer ring and holes (bridges cut in from each hole to the outer ring) */
function bridged(outer: P[], holes: P[][]): P[] {
  let ring = outer.slice();
  const segX = (a: P, b: P, c: P, d: P) => {
    const o = (p: P, q: P, r: P) => Math.sign((q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0]));
    return o(a, b, c) * o(a, b, d) < 0 && o(c, d, a) * o(c, d, b) < 0;
  };
  const hs = holes.map((h) => h.slice()).sort((a, b) => Math.max(...b.map((p) => p[0])) - Math.max(...a.map((p) => p[0])));
  for (let hi = 0; hi < hs.length; hi++) {
    const h = hs[hi];
    let m = 0;
    for (let k = 1; k < h.length; k++) if (h[k][0] > h[m][0]) m = k;
    const M = h[m];
    const others = hs.slice(hi + 1);
    let best = -1, bd = Infinity;
    for (let k = 0; k < ring.length; k++) {
      const Pk = ring[k], d = Math.hypot(Pk[0] - M[0], Pk[1] - M[1]);
      if (d >= bd) continue;
      let ok = true;
      for (let e = 0; e < ring.length && ok; e++) {
        const a = ring[e], b = ring[(e + 1) % ring.length];
        if (a === Pk || b === Pk) continue;
        if (segX(M, Pk, a, b)) ok = false;
      }
      for (const o of [h, ...others]) for (let e = 0; e < o.length && ok; e++) {
        const a = o[e], b = o[(e + 1) % o.length];
        if (a === M || b === M) continue;
        if (segX(M, Pk, a, b)) ok = false;
      }
      if (ok) { best = k; bd = d; }
    }
    if (best < 0) continue;
    const hr = [...h.slice(m), ...h.slice(0, m), M];
    ring = [...ring.slice(0, best + 1), ...hr, ring[best], ...ring.slice(best + 1)];
  }
  return ring;
}

type V3 = number[];
const sub3 = (a: V3, b: V3) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const cross3 = (a: V3, b: V3) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const dot3 = (a: V3, b: V3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const nrm3 = (a: V3) => { const l = Math.hypot(a[0], a[1], a[2]) || 1; return [a[0] / l, a[1] / l, a[2] / l]; };

/** convex planar polygon, wound so its normal points away from `inside`; roof-style UVs (metres / ROOF_UV) */
function face(B: Builder, pts: V3[], inside: V3, c: number[], wallUV = false, z0 = 0, floorM = 3.1) {
  if (pts.length < 3) return;
  let n = [0, 0, 0];
  for (let k = 0; k < pts.length; k++) {
    const a = pts[k], b = pts[(k + 1) % pts.length];
    n[0] += (a[1] - b[1]) * (a[2] + b[2]); n[1] += (a[2] - b[2]) * (a[0] + b[0]); n[2] += (a[0] - b[0]) * (a[1] + b[1]);
  }
  n = nrm3(n);
  const cen = pts.reduce((s, p) => [s[0] + p[0] / pts.length, s[1] + p[1] / pts.length, s[2] + p[2] / pts.length], [0, 0, 0]);
  if (dot3(n, sub3(cen, inside)) < 0) { pts = pts.slice().reverse(); n = [-n[0], -n[1], -n[2]]; }
  const e1 = Math.abs(n[2]) > 0.999 ? [1, 0, 0] : nrm3(cross3([0, 0, 1], n));
  const e2 = cross3(n, e1);
  const k0 = pts.map((p) => {
    const uv = wallUV ? [dot3(p, e1) / BAY_M, (p[2] - z0) / floorM] : [dot3(p, e1) / ROOF_UV, dot3(p, e2) / ROOF_UV];
    return B.vert(p[0], p[1], p[2], n[0], n[1], n[2], uv[0], uv[1], c);
  });
  for (let k = 1; k + 1 < k0.length; k++) B.index(k0[0], k0[k], k0[k + 1]);
}

function genV2(B: Builder, r: V2, ground: (x: number, y: number) => number) {
  const R = rng(r.s);
  let outer = ringOf(r.o);
  if (outer.length < 3) return;
  if (cfg.holes?.length) {
    const xs = outer.map((p) => p[0]), ys = outer.map((p) => p[1]);
    const mx = (Math.min(...xs) + Math.max(...xs)) / 2, my = (Math.min(...ys) + Math.max(...ys)) / 2;
    if (cfg.holes.some((h) => mx >= h[0] && mx <= h[2] && my >= h[1] && my <= h[3])) return;
  }
  if (area2(outer) < 0) outer.reverse();
  const holes = (r.h ?? []).map(ringOf).filter((h) => h.length >= 3).map((h) => (area2(h) > 0 ? h.reverse() : h));
  const area = Math.abs(area2(outer)) / 2;
  const base = Math.min(...outer.map((p) => ground(p[0], p[1]))) - 0.3;
  const eave = base + 0.3 + r.e;
  const t = r.t, rnd = Math.floor(R() * 16);
  const house = t === HOUSE;
  // walls: palette and facade style per type (shader: type*64 + style*16 + rnd)
  let pal = COMMERCIAL_WALLS, sw = surf(T_COMMERCIAL, 1, rnd);
  if (house) { pal = HOUSE_SIDING; sw = surf(T_HOUSE, 0, rnd); }
  else if (t === ROWHOUSE || t === MIDRISE || t === CHURCH) { pal = MIDRISE_WALLS; sw = surf(T_COMMERCIAL, 1, rnd); }
  else if (t === TOWER) { pal = TOWER_WALLS; sw = surf(T_COMMERCIAL, R() < 0.6 ? 2 : 0, rnd); }
  else if (t === OFFICE) { sw = surf(T_COMMERCIAL, R() < 0.5 ? 0 : 2, rnd); }
  else if (t === SHOP || t === WAREHOUSE) { sw = surf(T_COMMERCIAL, 3, rnd); }
  else if (t === HANGAR) { pal = METAL; sw = surf(T_PLAIN, 3, rnd); }
  let wb = pal[Math.floor(R() * pal.length)];
  const jit = 0.93 + 0.12 * R();
  const floorM = FLOOR_BY_TYPE[t] ?? 3.1;
  let wm: number;
  // in a dense city an office or shop part of <= 6 floors is the walk-up over a storefront or the pre-war loft:
  // masonry, not the suburban office's ribbon or curtain glass. Any footprint size: the 5B.2 outline fix merges
  // whole rows into one part (row_street_15m: 4,051 and 10,545 m2 "offices", 5 floors; WORKPLAN 6.2)
  const walkup = cfg.dense && (t === SHOP || t === OFFICE) && Math.round(r.e / floorM) <= 6;
  if (cfg.dense && t !== HANGAR && t !== WAREHOUSE && ((t !== SHOP && t !== OFFICE) || walkup)) {
    // seeded by where the building stands (4 m grid), not by its part id: a rebuild that re-segments the
    // footprints (the 5B.2 outline fix did) keeps each street's facades (WORKPLAN 6.2)
    const cx = outer.reduce((s, p) => s + p[0], 0) / outer.length, cy = outer.reduce((s, p) => s + p[1], 0) / outer.length;
    const Rf = rng(((Math.round(cx / 4) * 73856093) ^ (Math.round(cy / 4) * 19349663)) >>> 0);
    const fa = denseFacade(Rf, walkup ? ROWHOUSE : t, Math.round(r.e / floorM));
    wm = fa.m; wb = fa.col;
    if (t !== HOUSE) sw = surf(T_COMMERCIAL, fa.style, rnd);
  } else {
    wm = wallMaterial(R, t, Math.round(r.e / floorM), area, !!cfg.dense);
    // masonry carries its own colour (the shader steers the scan's albedo toward it): a painted-siding palette
    // pick on a brick wall gave orange-cream brick
    const mp = wm === M.BRICK_RED ? (cfg.dense ? RED_BRICK : MD_BRICK) : wm === M.BRICK_BUFF ? BUFF_BRICK
      : wm === M.ASHLAR ? LIMESTONE : wm === M.PRECAST ? PRECAST_C : cfg.stucco && (wm === M.STUCCO || wm === M.CMU) ? DESERT_STUCCO : null;
    if (mp) wb = mp[Math.floor(R() * mp.length)];
  }
  const wall = withMat(wb.map((c) => Math.min(0.95, Math.max(0.1, c * jit))), wm);
  const plain = surf(T_PLAIN, house ? 0 : 1, rnd);
  const meas = [r.c[0] / 255, r.c[1] / 255, r.c[2] / 255];
  let roof: number[];
  if (r.f !== FLAT && r.f !== ARCHED && r.f !== DOME && (t === HOUSE || t === ROWHOUSE)) {
    R();   // (was a shingle pick; kept so each building's later random choices stay as they were)
    // the measured colour (the drape is held near it, meshes.wgsl); greenish is a crown's tint: keep its brightness only
    const green = meas[1] > 1.04 * Math.max(meas[0], meas[2]), lum = 0.3 * meas[0] + 0.59 * meas[1] + 0.11 * meas[2];
    roof = (green ? [lum, lum, lum * 0.97] : meas).map((c) => Math.min(0.9, Math.max(0.12, c)));
  } else roof = flatRoof(meas);
  // roofs low enough that the ortho's lean (relief displacement) stays within ~2-4 m take their colour from
  // the photo itself (style + 2, meshes.wgsl), the rest keep the measured median colour
  // broad roofs also drape when taller: a lean of up to ~0.4 x height is a small slip on a roof 4+ heights wide
  let per = 0;
  for (let i = 0; i < outer.length; i++) { const a = outer[i], b = outer[(i + 1) % outer.length]; per += Math.hypot(b[0] - a[0], b[1] - a[1]); }
  const width = per > 0 ? 2 * Math.abs(area2(outer)) / per : 0;   // 4A/P: a square's side, ~2x a strip's width
  const draped = r.r <= DRAPE_MAX_M || !!r.l || (r.r <= 60 && width >= 4 * r.r);
  B.lean = leanCode(r.l);
  const dr = draped ? 2 : 0;
  const rm = roofMaterial(R, t, r.f, area);
  const roofC = withMat([...roof, surf(T_ROOF, (r.f === FLAT ? 1 : 0) + dr, rnd)], rm);
  const metalRoof = withMat([...roof, surf(T_ROOF, 1 + dr, rnd)], rm === M.CORRUGATED ? M.CORRUGATED : M.SEAM);

  // the front (WORKPLAN 5B.4): the wall facing the nearest road (r.d, buildings_tiles.py front_dirs), best
  // aligned and long enough for a door; the shader puts the front door and garage door on it (house style 1)
  let frontK = -1;
  if (r.d !== undefined && house) {
    const fx = Math.cos(r.d), fy = Math.sin(r.d);
    let best = 0;
    for (let k = 0; k < outer.length; k++) {
      const a = outer[k], b = outer[(k + 1) % outer.length];
      const dx = b[0] - a[0], dy = b[1] - a[1], len = Math.hypot(dx, dy);
      if (len < 5) continue;
      const dot = (dy * fx - dx * fy) / len;
      const sc = dot * Math.min(len, 12);
      if (dot > 0.6 && sc > best) { best = sc; frontK = k; }
    }
  }
  const swFront = surf(T_HOUSE, 1, rnd);
  // brick-front colonials: a sided house with its street wall in brick (common around Pax; suburb references)
  const brickFront = frontK >= 0 && wm === M.VINYL && R() < 0.18
    ? withMat(MD_BRICK[Math.floor(R() * MD_BRICK.length)].map((c) => c * jit), M.BRICK_RED) : undefined;
  const wallsOf = (z1: number) => {
    const fl = Math.max(1, Math.round((z1 - base) / floorM));
    // with a front known, the other walls are style 2 (no doors on them)
    B.walls(outer, base, z1, wall, frontK >= 0 ? surf(T_HOUSE, 2, rnd) : sw, fl, false, frontK, swFront, brickFront);
    if (frontK >= 0 && R() < 0.35) { B.det = true; porch(B, outer[frontK], outer[(frontK + 1) % outer.length], base + 0.3, wall, roofC, rnd); B.det = false; }
    for (const h of holes) B.walls(h, base, z1, wall, sw, fl);
  };
  const cap = (z: number, c: number[]) => B.flat(holes.length ? bridged(outer, holes) : outer, z, c);

  if (r.f === FLAT || !r.q?.length) {
    wallsOf(eave);
    cap(eave, roofC);
    if (!house && area > 60) {
      const h = t === TOWER ? 1.2 : 0.9;
      B.det = true;
      for (const ring of [outer, ...holes]) {
        const inner = inset(ring, 0.35);
        B.walls(ring, eave, eave + h, wall, plain, 1);
        B.walls(inner, eave, eave + h, wall, plain, 1, true);
        for (let k = 0; k < ring.length; k++) {
          const a = ring[k], b = ring[(k + 1) % ring.length], bi = inner[(k + 1) % ring.length], ai = inner[k];
          B.quad([[a[0], a[1], eave + h], [b[0], b[1], eave + h], [bi[0], bi[1], eave + h], [ai[0], ai[1], eave + h]], [0, 0, 1],
            [[0, 0], [1, 0], [1, 1], [0, 1]], [...wall, surf(T_PLAIN, 3)]);
        }
      }
    }
    // cornices on masonry midrises, rows, churches and stone towers: a stepped band projecting 0.45 m at the top
    // of the parapet, stone-coloured or painted sheet metal (WORKPLAN 5B.4 depth; NYC street references)
    const masonry = wm !== M.METAL_PANEL && wm !== M.VINYL && wm !== M.CMU && wm !== M.CORRUGATED;
    if (!house && area > 60 && masonry && (t === MIDRISE || t === ROWHOUSE || t === CHURCH || (t === TOWER && wm === M.ASHLAR)) && R() < 0.8) {
      const top = eave + (t === TOWER ? 1.2 : 0.9);
      const k = R();
      // towers and stone fronts: stone cornices; brick rows and mid-rises: also dark painted sheet metal
      const dark = t !== TOWER && wm !== M.ASHLAR && k >= 0.45 && k < 0.75;
      const cc = dark ? [0.16, 0.17, 0.16] : k < 0.6 ? [0.70, 0.66, 0.58] : wb.map((x) => Math.min(0.9, x * 1.1));
      const cs = [...cc, surf(T_PLAIN, 3)];
      const band = (d: number, z0: number, z1: number) => {
        const off = inset(outer, -d);
        B.walls(off, z0, z1, cc, surf(T_PLAIN, 3), 1);
        for (let q = 0; q < outer.length; q++) {
          const a = outer[q], b = outer[(q + 1) % outer.length], bo = off[(q + 1) % outer.length], ao = off[q];
          B.quad([[a[0], a[1], z0], [b[0], b[1], z0], [bo[0], bo[1], z0], [ao[0], ao[1], z0]], [0, 0, -1], [[0, 0], [1, 0], [1, 1], [0, 1]], cs);
          B.quad([[a[0], a[1], z1], [b[0], b[1], z1], [bo[0], bo[1], z1], [ao[0], ao[1], z1]], [0, 0, 1], [[0, 0], [1, 0], [1, 1], [0, 1]], cs);
        }
      };
      B.det = true;
      band(0.45, top - 0.55, top + 0.05);
      band(0.2, top - 0.85, top - 0.55);
    }
    B.det = false;
    rooftop(B, r, eave, R, draped);
    return;
  }
  // pitched: walls to the eave, a hidden cap, then a roof per rectangle
  wallsOf(eave);
  cap(eave - 0.03, roofC);
  const u: P = [Math.cos(r.a), Math.sin(r.a)], v: P = [u[1], -u[0]];
  const ov = house ? 0.4 : t === ROWHOUSE ? 0.2 : r.f === ARCHED ? 0.0 : 0.12;
  const riseCap = Math.max(0.6, (r.r - r.e) * 1.25);
  for (const q of r.q) {
    const [cx, cy, hu, hv, form, ax] = q;
    const U = ax === 0 ? u : v, V = ax === 0 ? v : u;
    const L = ax === 0 ? hu : hv, W = ax === 0 ? hv : hu;
    const rise = Math.min(riseCap, Math.max(0.5, r.p * W));
    roofRect(B, [cx, cy], U, V, L, W, eave, rise, form, ov, form === ARCHED ? metalRoof : roofC, [...wall, plain]);
  }
  // a brick chimney on ~45 % of pitched houses, through the main wing's ridge near one end (WORKPLAN 5B.4 depth)
  const q0 = r.q[0];
  if (house && R() < (cfg.stucco ? 0.08 : 0.45) && q0 && (q0[4] === GABLE || q0[4] === HIP || q0[4] === HALF_HIP)) {
    const [cx, cy, hu, hv, , ax] = q0;
    const U = ax === 0 ? u : v, V = ax === 0 ? v : u;
    const L = ax === 0 ? hu : hv, W = ax === 0 ? hv : hu;
    const rise = Math.min(riseCap, Math.max(0.5, r.p * W));
    const sg = R() < 0.5 ? -1 : 1, s0 = sg * Math.max(0, L - (q0[4] === GABLE ? 1.0 : W + 0.4)), a = 0.45, b = 0.32;
    const ring: P[] = [[-a, -b], [a, -b], [a, b], [-a, b]].map(([ds, dt]) => [cx + (s0 + ds) * U[0] + dt * V[0], cy + (s0 + ds) * U[1] + dt * V[1]] as P);
    if (area2(ring) < 0) ring.reverse();
    const top = eave + rise + 0.9;
    const brick = cfg.stucco ? wall : withMat([0.5 + 0.08 * R(), 0.27, 0.2], M.BRICK_RED);
    B.det = true;
    B.walls(ring, eave, top, brick, surf(T_PLAIN, 0, rnd), 1);
    B.flat(ring, top, [0.18, 0.17, 0.16, surf(T_PLAIN, 3)]);
    B.det = false;
  }
}

/** fascia board and soffit under one straight eave from s0 to s1 at t (sign of t = outward), roof edge at z */
/** A front porch along wall a->b (counter-clockwise ring, so the outside is to the right): a deck on a skirt,
 * four square columns, a shallow shed roof in the house's roofing, and a white ceiling. Covers the first three
 * bays from a, where the shader puts the front door (WORKPLAN 5B.4; the house references are full of them). */
function porch(B: Builder, a: P, b: P, g: number, wall: number[], roofC: number[], rnd: number) {
  const dx = b[0] - a[0], dy = b[1] - a[1], len = Math.hypot(dx, dy);
  const ux = dx / len, uy = dy / len, nx = uy, ny = -ux;
  const s0 = 0.3, s1 = Math.min(len - 0.3, s0 + 3 * BAY_M), D = 2.2;
  if (s1 - s0 < 3) return;
  const P = (s: number, d: number, z: number): V3 => [a[0] + ux * s + nx * d, a[1] + uy * s + ny * d, z];
  const white = [0.86, 0.85, 0.82, surf(T_PLAIN, 0, rnd)];
  const deckZ = g + 0.45, ceilZ = g + 2.7, roofLo = g + 2.85, roofHi = g + 3.25, ov = 0.25;
  // deck skirt and top
  const ring: P[] = [[P(s0, 0, 0)[0], P(s0, 0, 0)[1]], [P(s1, 0, 0)[0], P(s1, 0, 0)[1]], [P(s1, D, 0)[0], P(s1, D, 0)[1]], [P(s0, D, 0)[0], P(s0, D, 0)[1]]];
  if (area2(ring) < 0) ring.reverse();
  B.walls(ring, g - 0.2, deckZ, [0.62, 0.61, 0.58], surf(T_PLAIN, 0, rnd), 1);
  B.flat(ring, deckZ, [0.42, 0.40, 0.37, surf(T_PLAIN, 0, rnd)]);
  // columns
  for (const s of [s0 + 0.15, s0 + (s1 - s0) / 3, s0 + 2 * (s1 - s0) / 3, s1 - 0.15]) {
    const c: P[] = [];
    for (const [ds, dd] of [[-0.1, D - 0.3], [0.1, D - 0.3], [0.1, D - 0.1], [-0.1, D - 0.1]]) { const q = P(s + ds, dd, 0); c.push([q[0], q[1]]); }
    if (area2(c) < 0) c.reverse();
    B.walls(c, deckZ, ceilZ, white.slice(0, 3), white[3], 1);
  }
  // ceiling, roof and fascia
  const c0 = P(s0 - ov, 0, ceilZ), c1 = P(s1 + ov, 0, ceilZ), c2 = P(s1 + ov, D + ov, ceilZ), c3 = P(s0 - ov, D + ov, ceilZ);
  B.quad([c0, c3, c2, c1], [0, 0, -1], [[0, 0], [0, 1], [1, 1], [1, 0]], white);
  const r0 = P(s0 - ov, 0, roofHi), r1 = P(s1 + ov, 0, roofHi), r2 = P(s1 + ov, D + ov, roofLo), r3 = P(s0 - ov, D + ov, roofLo);
  const sl = (roofHi - roofLo) / (D + ov), nl = Math.hypot(1, sl);
  const rn = [nx * sl / nl, ny * sl / nl, 1 / nl];
  B.quad([r0, r3, r2, r1].reverse(), rn, [[0, 0], [1, 0], [1, 1], [0, 1]], roofC);
  B.quad([r3, c3, c2, r2].reverse(), [nx, ny, 0], [[0, 0], [0, 1], [1, 1], [1, 0]], white);
  B.quad([c0, r0, r3, c3], [-ux, -uy, 0], [[0, 0], [0, 1], [1, 1], [1, 0]], white);
  B.quad([c1, c2, r2, r1], [ux, uy, 0], [[0, 0], [0, 1], [1, 1], [1, 0]], white);
}
function eaveTrim(B: Builder, p: (s: number, t: number, z: number) => V3, s0: number, s1: number, t: number, tWall: number, z: number, inside: V3, c: number[], alongT = false) {
  const F = 0.2;
  const q = (s: number, tt: number, zz: number) => alongT ? p(tt, s, zz) : p(s, tt, zz);
  face(B, [q(s0, t, z + 0.02), q(s1, t, z + 0.02), q(s1, t, z - F), q(s0, t, z - F)], inside, c);
  face(B, [q(s0, t, z - F), q(s1, t, z - F), q(s1, tWall, z - F), q(s0, tWall, z - F)], [inside[0], inside[1], inside[2] + 50], c);
}

function roofRect(B: Builder, c: P, U: P, V: P, L: number, W: number, z0: number, rise: number, form: number, ov: number,
  roofC: number[], wallC: number[]) {
  const p = (s: number, t: number, z: number): V3 => [c[0] + s * U[0] + t * V[0], c[1] + s * U[1] + t * V[1], z0 + z];
  const inside: V3 = [c[0], c[1], z0 + rise * 0.3];
  const drop = ov * rise / Math.max(W, 0.5);
  const Lo = L + ov, Wo = W + ov;
  // eaves with depth: a fascia board and a soffit back to the wall where the roof overhangs (houses)
  if (ov >= 0.2) {
    B.det = true;
    const trim = [0.86, 0.85, 0.82, surf(T_PLAIN, 3)];
    const long = form === GABLE || form === HIP || form === HALF_HIP || form === GAMBREL || form === PYRAMID;
    if (long) for (const sg of [-1, 1]) eaveTrim(B, p, -Lo, Lo, sg * Wo, sg * W, -drop, inside, trim);
    if (form === HIP || form === PYRAMID) for (const sg of [-1, 1]) eaveTrim(B, p, -Wo, Wo, sg * Lo, sg * L, -drop, inside, trim, true);
    B.det = false;
  }
  if (form === GABLE) {
    for (const sg of [-1, 1]) face(B, [p(-Lo, sg * Wo, -drop), p(Lo, sg * Wo, -drop), p(Lo, 0, rise), p(-Lo, 0, rise)], inside, roofC);
    for (const sg of [-1, 1]) face(B, [p(sg * L, -W, 0), p(sg * L, W, 0), p(sg * L, 0, rise)], inside, wallC, true, z0 - 0.0);
  } else if (form === SHED) {
    const k = rise / (2 * W);
    face(B, [p(-Lo, -Wo, rise + ov * k), p(Lo, -Wo, rise + ov * k), p(Lo, Wo, -ov * k), p(-Lo, Wo, -ov * k)], inside, roofC);
    for (const sg of [-1, 1]) face(B, [p(sg * L, -W, 0), p(sg * L, W, 0), p(sg * L, -W, rise)], inside, wallC, true, z0);
    face(B, [p(-L, -W, 0), p(L, -W, 0), p(L, -W, rise), p(-L, -W, rise)], inside, wallC, true, z0);
  } else if (form === GAMBREL || form === ARCHED) {
    let prof: number[][];
    if (form === GAMBREL) {
      const Rg = rise * 1.15;
      prof = [[-Wo, -drop], [-0.5 * W, 0.7 * Rg], [0, Rg], [0.5 * W, 0.7 * Rg], [Wo, -drop]];
    } else {
      prof = [];
      const n = 14;
      if (rise <= W) {
        const rho = (W * W + rise * rise) / (2 * rise), th = Math.asin(Math.min(1, W / rho));
        for (let k = 0; k <= n; k++) { const a = -th + (2 * th * k) / n; prof.push([rho * Math.sin(a), rise - rho + rho * Math.cos(a)]); }
      } else {
        for (let k = 0; k <= n; k++) { const a = -Math.PI / 2 + (Math.PI * k) / n; prof.push([W * Math.sin(a), rise * Math.cos(a)]); }
      }
    }
    for (let k = 0; k + 1 < prof.length; k++) {
      const [t0, h0] = prof[k], [t1, h1] = prof[k + 1];
      face(B, [p(-Lo, t0, h0), p(Lo, t0, h0), p(Lo, t1, h1), p(-Lo, t1, h1)], inside, roofC);
    }
    for (const sg of [-1, 1]) {
      const pts = prof.map(([tt, hh]) => p(sg * L, Math.max(-W, Math.min(W, tt)), Math.max(0, hh)));
      face(B, pts, inside, wallC, true, z0);
    }
  } else if (form === HIP && L - W > 0.3) {
    const rl = L - W;
    for (const sg of [-1, 1]) {
      face(B, [p(-Lo, sg * Wo, -drop), p(Lo, sg * Wo, -drop), p(rl, 0, rise), p(-rl, 0, rise)], inside, roofC);
      face(B, [p(sg * Lo, -Wo, -drop), p(sg * Lo, Wo, -drop), p(sg * rl, 0, rise)], inside, roofC);
    }
  } else if (form === HALF_HIP) {
    const f = 0.6, h1 = f * rise, d = (1 - f) * W, w1 = (1 - f) * W;
    for (const sg of [-1, 1]) {
      face(B, [p(-Lo, sg * Wo, -drop), p(Lo, sg * Wo, -drop), p(L, sg * w1, h1), p(L - d, 0, rise), p(-L + d, 0, rise), p(-L, sg * w1, h1)], inside, roofC);
      face(B, [p(sg * L, -w1, h1), p(sg * L, w1, h1), p(sg * (L - d), 0, rise)], inside, roofC);
      face(B, [p(sg * L, -W, 0), p(sg * L, W, 0), p(sg * L, w1, h1), p(sg * L, -w1, h1)], inside, wallC, true, z0);
    }
  } else if (form === MANSARD) {
    const m = Math.min(L, W) * 0.22, hm = Math.min(rise, Math.max(1.5, m * 2.2));
    const co = [[-1, -1], [1, -1], [1, 1], [-1, 1]];
    for (let k = 0; k < 4; k++) {
      const a = co[k], b = co[(k + 1) % 4];
      face(B, [p(a[0] * L, a[1] * W, 0), p(b[0] * L, b[1] * W, 0), p(b[0] * (L - m), b[1] * (W - m), hm), p(a[0] * (L - m), a[1] * (W - m), hm)], inside, roofC);
    }
    face(B, co.map(([a, b]) => p(a * (L - m), b * (W - m), hm)), [c[0], c[1], z0], roofC);
  } else if (form === DOME) {
    const rho = Math.min(L, W), n = 20, bands = 6;
    face(B, [p(-L, -W, 0), p(L, -W, 0), p(L, W, 0), p(-L, W, 0)], [c[0], c[1], z0 - 1], roofC);
    for (let b = 0; b < bands; b++) {
      const a0 = (b / bands) * Math.PI / 2, a1 = ((b + 1) / bands) * Math.PI / 2;
      for (let k = 0; k < n; k++) {
        const g0 = (k / n) * 2 * Math.PI, g1 = ((k + 1) / n) * 2 * Math.PI;
        const q = (a: number, g: number) => p(rho * Math.cos(a) * Math.cos(g), rho * Math.cos(a) * Math.sin(g), rise * Math.sin(a));
        face(B, b === bands - 1 ? [q(a0, g0), q(a0, g1), q(a1, 0)] : [q(a0, g0), q(a0, g1), q(a1, g1), q(a1, g0)], [c[0], c[1], z0], roofC);
      }
    }
  } else {   // PYRAMID (and a hip on a square)
    const apex = p(0, 0, rise);
    const co = [[-1, -1], [1, -1], [1, 1], [-1, 1]];
    for (let k = 0; k < 4; k++) {
      const a = co[k], b = co[(k + 1) % 4];
      face(B, [p(a[0] * Lo, a[1] * Wo, -drop), p(b[0] * Lo, b[1] * Wo, -drop), apex], inside, roofC);
    }
  }
}

function rooftop(B: Builder, r: V2, z0: number, R: () => number, draped: boolean) {
  if (!r.x?.length) return;
  const u: P = [Math.cos(r.a), Math.sin(r.a)], v: P = [u[1], -u[0]];
  for (const [kind, cx, cy, hu, hv, h] of r.x) {
    if (kind === 1) {
      // NYC water tower: a wooden tank on a steel frame, conical roof
      const rad = Math.max(1.2, Math.min(4.5, Math.max(hu, hv) * 0.95));
      const cone = rad * 0.45, tank = Math.min(Math.max(2.5, h * 0.55), rad * 2.6), legs = Math.max(1.0, h - tank - cone * 0.6);
      const wood = [0.36 + 0.06 * R(), 0.31 + 0.05 * R(), 0.27, surf(T_PLAIN, 3)];      // style 3: untextured (style 0 took the brown for brick and drew it orange)
      const steel = [0.12, 0.12, 0.12, surf(T_PLAIN, 3)];
      const n = 12, zt = z0 + legs, zc = zt + tank;
      for (let k = 0; k < n; k++) {
        const g0 = (k / n) * 2 * Math.PI, g1 = ((k + 1) / n) * 2 * Math.PI;
        const a: V3 = [cx + rad * Math.cos(g0), cy + rad * Math.sin(g0), 0], b: V3 = [cx + rad * Math.cos(g1), cy + rad * Math.sin(g1), 0];
        face(B, [[a[0], a[1], zt], [b[0], b[1], zt], [b[0], b[1], zc], [a[0], a[1], zc]], [cx, cy, zt + tank / 2], wood, true, zt, 0.6);
        face(B, [[a[0], a[1], zc], [b[0], b[1], zc], [cx, cy, zc + cone]], [cx, cy, zt], [0.18, 0.17, 0.16, surf(T_ROOF, 1)]);
      }
      B.det = true;
      face(B, Array.from({ length: n }, (_, k) => [cx + rad * Math.cos((k / n) * 2 * Math.PI), cy + rad * Math.sin((k / n) * 2 * Math.PI), zt]),
        [cx, cy, zt + 1], wood);
      for (const [sa, sb] of [[-1, -1], [1, -1], [1, 1], [-1, 1]]) {
        const lx = cx + sa * rad * 0.7, ly = cy + sb * rad * 0.7, w = 0.15;
        const box: P[] = [[lx - w, ly - w], [lx + w, ly - w], [lx + w, ly + w], [lx - w, ly + w]];
        B.walls(box, z0, zt, steel.slice(0, 3), steel[3], 1);
      }
      B.det = false;
    } else {
      // sides in weathered concrete/metal; the top takes the photo (style 3) where the roof is draped
      const g = 0.42 + 0.14 * R(), col = [g, g, g * 1.02];
      const box: P[] = [[-hu, -hv], [hu, -hv], [hu, hv], [-hu, hv]].map(([a, b]) => [cx + a * u[0] + b * v[0], cy + a * u[1] + b * v[1]] as P);
      if (area2(box) < 0) box.reverse();
      const hh = Math.max(0.8, Math.min(h, 12));
      B.det = Math.max(hu, hv) < 1.6 && hh < 2.6;
      B.walls(box, z0, z0 + hh, col, surf(T_PLAIN, 3), Math.max(1, Math.round(hh / 3.5)));
      B.flat(box, z0 + hh, [...col, surf(T_ROOF, draped ? 3 : 1)]);
      B.det = false;
    }
  }
}

const EMPTY = { v: new ArrayBuffer(0), idx: new Uint32Array(0), shell: 0, zmin: 0, zmax: 0, count: 0 };
self.onmessage = async (e: MessageEvent<BInit | BJob>) => {
  const m = e.data;
  if (m.type === "init") { cfg = m; files = Files.open(m.base, !!m.packed, m.cExt); return; }
  if (m.type === "drape") {
    const tex = await drape(m.i, m.j).catch(() => undefined);
    const r: BResult = { type: "drape", id: m.id, ...EMPTY, tex };
    (self as unknown as Worker).postMessage(r, (tex ?? []).map((t) => t.bmp));
    return;
  }
  try {
    const [r, tex] = await Promise.all([gen(m), m.drape ? drape(m.i, m.j) : Promise.resolve(undefined)]);
    r.tex = tex;
    (self as unknown as Worker).postMessage(r, [r.v, r.idx.buffer, ...(tex ?? []).map((t) => t.bmp)]);
  } catch (err) {
    console.warn("buildings", m.key, err);
    (self as unknown as Worker).postMessage({ type: "done", id: m.id, ...EMPTY });
  }
};
