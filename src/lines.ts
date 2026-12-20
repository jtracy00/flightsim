// Ground lines near the camera (WORKPLAN 6.1, 6.6): thin features the terrain shader draws itself instead of
// relying on the photo: painted road lines and parking stalls fitted to the photo (regions/<r>/f/, tools/rb/
// features.py) and streams narrower than the photo resolves (regions/<r>/hydro/, tools/rb/water.py).
// Segments within WINDOW_M of the camera are binned into a CELLS x CELLS grid; the fragment shader looks up its
// cell and tests only the segments listed there. Layout must match `Seg` / `groundLines` in world.wgsl.
import type { RegionManifest } from "./region";

export const LINE_CELLS = 128, LINE_CELL_M = 8;          // 1024 m window
const WINDOW_M = LINE_CELLS * LINE_CELL_M;
const MAX_SEGS = 65536, MAX_IDX = 1 << 19;
const L = 9;

/** kinds (Seg.k.x): 1 stream ribbon, 2 canal/ditch ribbon, 11 paint line (style in k.w: bit 0 yellow, bits 1-2
 *  pattern 0 solid / 1 dashed 3 m on 9 m off / 2 dashed 0.6 on 0.6, bit 3 double line 0.3 m apart) */
interface Rec { k: number; hw: number; style: number; u0: number; pts: number[] }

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
  private centre: [number, number] | null = null;
  private dirty = false;
  count = 0;

  constructor(private device: GPUDevice, private base: string, private meta: RegionManifest) {
    const u = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST;
    this.segBuf = device.createBuffer({ size: MAX_SEGS * 32, usage: u, label: "ground line segments" });
    this.cellBuf = device.createBuffer({ size: LINE_CELLS * LINE_CELLS * 8, usage: u, label: "ground line cells" });
    this.idxBuf = device.createBuffer({ size: MAX_IDX * 4, usage: u, label: "ground line index" });
    const lay = meta.layers as unknown as Record<string, { tiles?: Record<string, number> } | undefined>;
    for (const [k, n] of Object.entries(lay.hydro?.tiles ?? {})) if (n > 0) this.haveHydro.add(k);
    for (const [k, n] of Object.entries(lay.features?.tiles ?? {})) if (n > 0) this.haveFeat.add(k);
  }

  get any() { return this.haveHydro.size + this.haveFeat.size > 0; }

  private fetchTile(key: string): Promise<Rec[]> {
    const out: Rec[] = [];
    const jobs: Promise<void>[] = [];
    const get = (url: string) => fetch(url).then((r) => (r.ok ? r.json() : null)).catch(() => null);
    if (this.haveHydro.has(key)) jobs.push(get(`${this.base}/hydro/${key}.json`).then((j) => {
      for (const r of (j?.h ?? []) as number[][]) out.push({ k: r[0], hw: r[1] / 2, style: 0, u0: 0, pts: r.slice(2) });
    }));
    if (this.haveFeat.has(key)) jobs.push(get(`${this.base}/f/${key}.json`).then((j) => {
      // paint: [style, width_m, u0 (dash phase), x0, y0, x1, y1, ...]
      for (const r of (j?.paint ?? []) as number[][]) out.push({ k: 11, hw: r[1] / 2, style: r[0], u0: r[2], pts: r.slice(3) });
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
        if (!this.haveHydro.has(k) && !this.haveFeat.has(k)) continue;
        want.add(k);
        if (!this.tiles.has(k)) {
          const p = this.fetchTile(k);
          this.tiles.set(k, p);
          p.then((recs) => { if (this.tiles.get(k) === p) { this.loaded.set(k, recs); this.dirty = true; } });
        }
      }
    for (const k of [...this.tiles.keys()]) if (!want.has(k)) { this.tiles.delete(k); this.loaded.delete(k); }
    const moved = !this.centre || Math.max(Math.abs(cam[0] - this.centre[0]), Math.abs(cam[1] - this.centre[1])) > WINDOW_M / 8;
    if (moved || this.dirty || this.window[2] === 0) this.rebuild(cam[0], cam[1]);
  }

  private rebuild(cx: number, cy: number) {
    this.dirty = false;
    this.centre = [cx, cy];
    const x0 = Math.round((cx - WINDOW_M / 2) / LINE_CELL_M) * LINE_CELL_M, y0 = Math.round((cy - WINDOW_M / 2) / LINE_CELL_M) * LINE_CELL_M;
    const seg = new Float32Array(MAX_SEGS * 8);
    const lists: number[][] = Array.from({ length: LINE_CELLS * LINE_CELLS }, () => []);
    let n = 0, nIdx = 0;
    outer: for (const recs of this.loaded.values()) for (const r of recs) {
      let u = r.u0;
      for (let p = 0; p + 3 < r.pts.length; p += 2) {
        const ax = r.pts[p], ay = r.pts[p + 1], bx = r.pts[p + 2], by = r.pts[p + 3];
        const len = Math.hypot(bx - ax, by - ay);
        const m = r.hw + 1.0;
        const c0 = Math.floor((Math.min(ax, bx) - m - x0) / LINE_CELL_M), c1 = Math.floor((Math.max(ax, bx) + m - x0) / LINE_CELL_M);
        const r0 = Math.floor((Math.min(ay, by) - m - y0) / LINE_CELL_M), r1 = Math.floor((Math.max(ay, by) + m - y0) / LINE_CELL_M);
        if (c1 >= 0 && r1 >= 0 && c0 < LINE_CELLS && r0 < LINE_CELLS && len > 1e-3) {
          if (n >= MAX_SEGS) break outer;
          seg.set([ax, ay, bx, by, r.k, r.hw, u, r.style], n * 8);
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
