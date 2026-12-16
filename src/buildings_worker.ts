// Building generator worker: turns one level-9 tile of building records (tools/buildings_tiles.py: lidar
// footprints, eave/ridge heights, roof form, roof colour) into facade-shader geometry, a port of the UE
// pipeline's _Builder (terrapipe/buildings.py): walls with UVs in (window bays x floors), gable roofs with
// overhangs, flat roofs with parapets and clustered rooftop units. Vertex colour alpha packs the surface type
// for src/shaders/meshes.wgsl: alpha*255 = type*64 + style*16 + rnd (type 0 house wall, 1 commercial wall,
// 2 plain, 3 roof).
export interface BInit { type: "init"; base: string; root: number; cells: number; heightScale: number; heightOffset: number; holes?: number[][] }
export interface BJob { type: "gen"; key: string; i: number; j: number; id: number }
export interface BResult { type: "done"; id: number; v: Float32Array; idx: Uint32Array; count: number }

const L = 9, HN = 259;
const FLOOR_M = 3.1, BAY_M = 3.2;
const T_HOUSE = 0, T_COMMERCIAL = 1, T_PLAIN = 2, T_ROOF = 3;
const HOUSE_SIDING = [[0.80, 0.75, 0.62], [0.88, 0.87, 0.83], [0.66, 0.68, 0.68], [0.62, 0.69, 0.75],
  [0.74, 0.66, 0.52], [0.62, 0.67, 0.58], [0.56, 0.32, 0.25], [0.83, 0.80, 0.72]];
const COMMERCIAL_WALLS = [[0.78, 0.71, 0.58], [0.62, 0.63, 0.62], [0.52, 0.31, 0.25], [0.84, 0.84, 0.81],
  [0.42, 0.35, 0.29], [0.70, 0.68, 0.62]];
const SHINGLES = [[0.20, 0.20, 0.21], [0.30, 0.28, 0.26], [0.24, 0.22, 0.20], [0.36, 0.33, 0.30], [0.28, 0.30, 0.32]];

let cfg: BInit;
type P = [number, number];

function rng(seed: number) {
  let s = (seed * 2654435761 + 1013904223) >>> 0;
  return () => { s = (Math.imul(s ^ (s >>> 15), 0x2c1b3c6d) + 0x9e3779b9) >>> 0; s ^= s >>> 13; return (s >>> 0) / 4294967296; };
}
const surf = (t: number, style = 0, rnd = 0) => (t * 64 + style * 16 + rnd) / 255;

class Builder {
  v: number[] = [];
  idx: number[] = [];
  private n = 0;
  vert(x: number, y: number, z: number, nx: number, ny: number, nz: number, u: number, w: number, c: number[]) {
    this.v.push(x, y, z, nx, ny, nz, u, w, c[0], c[1], c[2], c[3]);
    return this.n++;
  }
  /** quad a b c d (counter-clockwise seen from outside), normal n */
  quad(p: number[][], n: number[], uv: number[][], c: number[]) {
    const k = p.map((q, i) => this.vert(q[0], q[1], q[2], n[0], n[1], n[2], uv[i][0], uv[i][1], c));
    this.idx.push(k[0], k[1], k[2], k[0], k[2], k[3]);
  }
  tri(p: number[][], n: number[], uv: number[][], c: number[]) {
    const k = p.map((q, i) => this.vert(q[0], q[1], q[2], n[0], n[1], n[2], uv[i][0], uv[i][1], c));
    this.idx.push(k[0], k[1], k[2]);
  }
  /** walls along a counter-clockwise ring (outward normals); inward flips them (parapet inner faces) */
  walls(ring: P[], z0: number, z1: number, rgb: number[], s: number, floors = 0, inward = false) {
    const fl = floors || Math.max(1, Math.round((z1 - z0) / FLOOR_M));
    for (let k = 0; k < ring.length; k++) {
      const a = ring[k], b = ring[(k + 1) % ring.length];
      const dx = b[0] - a[0], dy = b[1] - a[1], len = Math.hypot(dx, dy);
      if (len < 0.05) continue;
      const bays = Math.max(1, Math.round(len / BAY_M));
      let n = [dy / len, -dx / len, 0];
      let pa = a, pb = b;
      if (inward) { n = [-n[0], -n[1], 0]; pa = b; pb = a; }
      this.quad([[pa[0], pa[1], z0], [pb[0], pb[1], z0], [pb[0], pb[1], z1], [pa[0], pa[1], z1]], n,
        [[0, 0], [bays, 0], [bays, fl], [0, fl]], [...rgb, s]);
    }
  }
  /** flat polygon at height z (counter-clockwise ring), ear-clipped */
  flat(ring: P[], z: number, c: number[]) {
    const ox = Math.min(...ring.map((p) => p[0])), oy = Math.min(...ring.map((p) => p[1]));
    const base = ring.map((p) => this.vert(p[0], p[1], z, 0, 0, 1, (p[0] - ox) / 2, (p[1] - oy) / 2, c));
    for (const [a, b, d] of earclip(ring)) this.idx.push(base[a], base[b], base[d]);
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
      for (const q of idx) if (q !== i0 && q !== i1 && q !== i2 && inside(r[q], a, b, c)) { ok = false; break; }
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
  const r = await fetch(`${cfg.base}/h/${L}/${i}_${j}.h16z`);
  if (!r.ok) return null;
  const h = new Uint16Array(await new Response(r.body!.pipeThrough(new DecompressionStream("gzip"))).arrayBuffer());
  for (let row = 0; row < HN; row++) {
    let acc = 0;
    for (let c = row * HN, e = c + HN; c < e; c++) { acc = (acc + h[c]) & 0xffff; h[c] = acc; }
  }
  return h;
}

async function gen(job: BJob): Promise<BResult> {
  const S = cfg.root / 2 ** L, half = cfg.root / 2;
  const x0 = -half + job.i * S, y1 = -half + (job.j + 1) * S, hs = S / cfg.cells;
  const [recs, hts] = await Promise.all([
    fetch(`${cfg.base}/b/${job.key}.json`).then((r) => r.json()).then((d) => d.b as number[][]),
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
  const B = new Builder();
  for (const r of recs) {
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
  return { type: "done", id: job.id, v: new Float32Array(B.v), idx: new Uint32Array(B.idx), count: recs.length };
}

self.onmessage = async (e: MessageEvent<BInit | BJob>) => {
  const m = e.data;
  if (m.type === "init") { cfg = m; return; }
  try {
    const r = await gen(m);
    (self as unknown as Worker).postMessage(r, [r.v.buffer, r.idx.buffer]);
  } catch (err) {
    console.warn("buildings", m.key, err);
    (self as unknown as Worker).postMessage({ type: "done", id: m.id, v: new Float32Array(0), idx: new Uint32Array(0), count: 0 });
  }
};
