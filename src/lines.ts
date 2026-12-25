// Ground lines near the camera (WORKPLAN 6.1, 6.6): thin features the terrain shader draws itself instead of
// relying on the photo: painted road lines and parking stalls fitted to the photo (regions/<r>/f/, tools/rb/
// features.py) and streams narrower than the photo resolves (regions/<r>/hydro/, tools/rb/water.py).
// Segments within WINDOW_M of the camera are binned into a CELLS x CELLS grid; the fragment shader looks up its
// cell and tests only the segments listed there. Layout must match `Seg` / `groundLines` in world.wgsl.
import { giveWay } from "./slice";
import type { Files } from "./pack.ts";
import type { RegionManifest } from "./region";

export const LINE_CELLS = 128, LINE_CELL_M = 8;          // 1024 m window
const WINDOW_M = LINE_CELLS * LINE_CELL_M;
const MAX_SEGS = 65536, MAX_IDX = 1 << 19;
const L = 9;

/** kinds (Seg.k.x): 1 stream ribbon, 2 canal/ditch ribbon, 11 paint line (style in k.w: bit 0 yellow, bits 1-2
 *  pattern 0 solid / 1 dashed 3 m on 9 m off / 2 dashed 0.6 on 0.6, bit 3 double line 0.3 m apart),
 *  20 city street (Phase 20; tools/rb/streets.py's fitted blocks: hw = half the roadway, k.w = sidewalk width), 21 crosswalk
 *  (the segment runs along the street, hw = half the roadway), 25, 30, 35: 20 with its first, last or both ends cut square */
interface Rec { k: number; hw: number; style: number; u0: number; pts: number[]; open?: number }

export class GroundLines {
  readonly segBuf: GPUBuffer;
  readonly cellBuf: GPUBuffer;
  readonly idxBuf: GPUBuffer;
  /** window SW corner x, y (world m), cell size, cells per side; z = 0 means no lines */
  window = new Float32Array([0, 0, 0, LINE_CELLS]);
  private tiles = new Map<string, Promise<Rec[]>>();
  private loaded = new Map<string, Rec[]>();
  private haveHydro = new Set<string>();
  private haveFeat = new Set<string>();
  private haveRoads = new Set<string>();
  /** the region has fitted city streets */
  get streets() { return this.haveRoads.size > 0; }
  private centre: [number, number] | null = null;
  private dirty = false;
  count = 0;

  constructor(private device: GPUDevice, private files: Files, private meta: RegionManifest) {
    const u = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST;
    this.segBuf = device.createBuffer({ size: MAX_SEGS * 32, usage: u, label: "ground line segments" });
    this.cellBuf = device.createBuffer({ size: LINE_CELLS * LINE_CELLS * 8, usage: u, label: "ground line cells" });
    this.idxBuf = device.createBuffer({ size: MAX_IDX * 4, usage: u, label: "ground line index" });
    const lay = meta.layers as unknown as Record<string, { tiles?: Record<string, number> } | undefined>;
    for (const [k, n] of Object.entries(lay.hydro?.tiles ?? {})) if (n > 0) this.haveHydro.add(k);
    for (const [k, n] of Object.entries(lay.features?.tiles ?? {})) if (n > 0) this.haveFeat.add(k);
    const b = (meta.layers as unknown as { buildings?: { dense_urban?: boolean } }).buildings;
    if (b?.dense_urban) for (const [k, n] of Object.entries(lay.roads?.tiles ?? {})) if (n > 0) this.haveRoads.add(k);
  }

  get any() { return this.haveHydro.size + this.haveFeat.size + this.haveRoads.size > 0; }

  private fetchTile(key: string): Promise<Rec[]> {
    const out: Rec[] = [];
    const jobs: Promise<void>[] = [];
    const get = (path: string) => this.files.json(path).catch(() => null);
    if (this.haveHydro.has(key)) jobs.push(get(`hydro/${key}.json`).then((j) => {
      for (const r of (j?.h ?? []) as number[][]) out.push({ k: r[0], hw: r[1] / 2, style: 0, u0: 0, pts: r.slice(2) });
    }));
    if (this.haveFeat.has(key)) jobs.push(get(`f/${key}.json`).then((j) => {
      // paint: [style, width_m, u0 (dash phase), x0, y0, x1, y1, ...]
      for (const r of (j?.paint ?? []) as number[][]) out.push({ k: 11, hw: r[1] / 2, style: r[0], u0: r[2], pts: r.slice(3) });
    }));
    if (this.haveRoads.has(key)) jobs.push(get(`r/${key}.json`).then((j) => {
      for (const r of (j?.s ?? []) as number[][]) out.push({ k: 20, hw: r[0], style: r[1], u0: 0, pts: r.slice(2) });
    }));
    return Promise.all(jobs).then(() => out);
  }

  /** Keep the tiles around the camera loaded and the window centred on it (rebuilt after 1/8 window of travel). */
  update(cam: ArrayLike<number>, agl: number) {
    if (!this.any) return;
    if (agl > 1500) { if (this.window[2] !== 0) { this.window[2] = 0; } return; }
    const S = this.meta.root / 2 ** L, half = this.meta.root / 2;
    const r = WINDOW_M / 2 + S * 0.25;
    const want = new Set<string>();
    for (let j = Math.floor((cam[1] - r + half) / S); j <= Math.floor((cam[1] + r + half) / S); j++)
      for (let i = Math.floor((cam[0] - r + half) / S); i <= Math.floor((cam[0] + r + half) / S); i++) {
        const k = `${i}_${j}`;
        if (!this.haveHydro.has(k) && !this.haveFeat.has(k) && !this.haveRoads.has(k)) continue;
        want.add(k);
        if (!this.tiles.has(k)) {
          const p = this.fetchTile(k);
          this.tiles.set(k, p);
          p.then((recs) => { if (this.tiles.get(k) === p) { this.loaded.set(k, recs); this.dirty = true; } });
        }
      }
    for (const k of [...this.tiles.keys()]) if (!want.has(k)) { this.tiles.delete(k); this.loaded.delete(k); }
    const moved = !this.centre || Math.max(Math.abs(cam[0] - this.centre[0]), Math.abs(cam[1] - this.centre[1])) > WINDOW_M / 8;
    if (!this.laying && (moved || this.dirty || this.window[2] === 0)) { this.laying = true; void this.rebuild(cam[0], cam[1]).finally(() => { this.laying = false; }); }
  }

  /** Crosswalks and stop lines of the fitted blocks near the camera, by the rule tools/rb/streets.py paints them into the photo
   *  with: at a junction of three or more blocks, a metre outside the widest roadway crossing. A block is listed by every tile
   *  it touches: `seen` keeps one of each. */
  private junctions(recs: Rec[], cx: number, cy: number): Rec[] {
    for (const r of recs) if (r.k === 20) r.open = 0;
    const blocks = recs.filter((r) => r.k === 20), out: Rec[] = [];
    const ends: { z: number; b: Rec; x: number; y: number; dx: number; dy: number }[] = [], grid = new Map<string, number[]>();
    const G = 9, key = (x: number, y: number) => `${Math.floor(x / G)}_${Math.floor(y / G)}`;
    for (const b of blocks) for (const z of [0, 1]) {
      const p = b.pts, n = p.length, i = z ? n - 2 : 0, o = z ? n - 4 : 2;
      const dx = p[o] - p[i], dy = p[o + 1] - p[i + 1], l = Math.hypot(dx, dy) || 1;
      if (Math.abs(p[i] - cx) > WINDOW_M * 0.6 || Math.abs(p[i + 1] - cy) > WINDOW_M * 0.6) continue;
      const k = key(p[i], p[i + 1]); let g = grid.get(k); if (!g) grid.set(k, (g = [])); g.push(ends.length);
      ends.push({ z, b, x: p[i], y: p[i + 1], dx: dx / l, dy: dy / l });
    }
    for (const e of ends) {
      let legs = 0, xw = 0;
      const gx = Math.floor(e.x / G), gy = Math.floor(e.y / G);
      for (let j = -1; j <= 1; j++) for (let i = -1; i <= 1; i++) for (const q of grid.get(`${gx + i}_${gy + j}`) ?? []) {
        const f = ends[q];
        if (Math.hypot(f.x - e.x, f.y - e.y) > 7) continue;
        legs++;
        if (f.b !== e.b && Math.abs(e.dx * f.dy - e.dy * f.dx) > 0.6) xw = Math.max(xw, f.b.hw);
      }
      if (legs < 2) e.b.open = (e.b.open ?? 0) | (e.z ? 2 : 1);       // nothing fitted meets it here: it ends square
      const p = e.b.pts, L = Math.hypot(p[p.length - 2] - p[0], p[p.length - 1] - p[1]), s0 = xw + 1.0;
      if (legs < 3 || xw <= 0 || e.b.hw < 3.2 || L < 2 * (s0 + 3.2) + 6) continue;
      out.push({ k: 21, hw: e.b.hw, style: 0, u0: 0, pts: [e.x + e.dx * s0, e.y + e.dy * s0, e.x + e.dx * (s0 + 3.2), e.y + e.dy * (s0 + 3.2)] });
      const t = s0 + 3.2 + 1.3, h = e.b.hw - 0.5;
      out.push({ k: 11, hw: 0.2, style: 0, u0: 0, pts: [e.x + e.dx * t - e.dy * h, e.y + e.dy * t + e.dx * h, e.x + e.dx * t + e.dy * h, e.y + e.dy * t - e.dx * h] });
    }
    return out;
  }

  /** a new window is being laid out (captures wait for it) */
  laying = false;
  private async rebuild(cx: number, cy: number) {
    const g = giveWay();
    this.dirty = false;
    this.centre = [cx, cy];
    const x0 = Math.round((cx - WINDOW_M / 2) / LINE_CELL_M) * LINE_CELL_M, y0 = Math.round((cy - WINDOW_M / 2) / LINE_CELL_M) * LINE_CELL_M;
    const seg = new Float32Array(MAX_SEGS * 8);
    const lists: number[][] = Array.from({ length: LINE_CELLS * LINE_CELLS }, () => []);
    let n = 0, nIdx = 0;
    const all: Rec[] = [], seen = new Set<string>();
    for (const recs of this.loaded.values()) for (const r of recs) {
      if (r.k === 20) { const id = r.pts.slice(0, 2).join() + r.pts.slice(-2).join(); if (seen.has(id)) continue; seen.add(id); }
      all.push(r);
    }
    all.push(...this.junctions(all, cx, cy));
    outer: for (const r of all) {
      if (g.due()) await g.next();
      let u = r.u0;
      for (let p = 0; p + 3 < r.pts.length; p += 2) {
        const ax = r.pts[p], ay = r.pts[p + 1], bx = r.pts[p + 2], by = r.pts[p + 3];
        const len = Math.hypot(bx - ax, by - ay);
        const m = r.hw + (r.k === 20 ? r.style + 5 : 1.0);
        const c0 = Math.floor((Math.min(ax, bx) - m - x0) / LINE_CELL_M), c1 = Math.floor((Math.max(ax, bx) + m - x0) / LINE_CELL_M);
        const r0 = Math.floor((Math.min(ay, by) - m - y0) / LINE_CELL_M), r1 = Math.floor((Math.max(ay, by) + m - y0) / LINE_CELL_M);
        if (c1 >= 0 && r1 >= 0 && c0 < LINE_CELLS && r0 < LINE_CELLS && len > 1e-3) {
          if (n >= MAX_SEGS) break outer;
          seg.set([ax, ay, bx, by, r.k === 20 ? 20 + (r.open && ((r.open & 1 && p === 0 ? 1 : 0) + (r.open & 2 && p + 4 >= r.pts.length ? 2 : 0)) || 0) * 5 : r.k, r.hw, u, r.style], n * 8);
          // cells within hw + 1 m of the segment (distance from the cell centre against half the cell diagonal)
          const dx = (bx - ax) / len, dy = (by - ay) / len, reach = m + LINE_CELL_M * 0.7072;
          for (let rr = Math.max(0, r0); rr <= Math.min(LINE_CELLS - 1, r1); rr++)
            for (let cc = Math.max(0, c0); cc <= Math.min(LINE_CELLS - 1, c1); cc++) {
              const qx = x0 + (cc + 0.5) * LINE_CELL_M - ax, qy = y0 + (rr + 0.5) * LINE_CELL_M - ay;
              const t = Math.max(0, Math.min(len, qx * dx + qy * dy));
              if (Math.hypot(qx - dx * t, qy - dy * t) > reach) continue;
              lists[rr * LINE_CELLS + cc].push(n); nIdx++;
            }
          n++;
        }
        u += len;
      }
    }
    const cells = new Uint32Array(LINE_CELLS * LINE_CELLS * 2);
    const idx = new Uint32Array(Math.min(nIdx, MAX_IDX));
    let o = 0;
    for (let c = 0; c < lists.length; c++) {
      const l = lists[c];
      const take = Math.min(l.length, MAX_IDX - o, 48);
      cells[c * 2] = o; cells[c * 2 + 1] = take;
      for (let k = 0; k < take; k++) idx[o + k] = l[k];
      o += take;
    }
    const q = this.device.queue;
    if (n) q.writeBuffer(this.segBuf, 0, seg, 0, n * 8);
    q.writeBuffer(this.cellBuf, 0, cells);
    if (o) q.writeBuffer(this.idxBuf, 0, idx, 0, o);
    this.window.set([x0, y0, n ? LINE_CELL_M : 0, LINE_CELLS]);
    this.count = n;
  }
}
