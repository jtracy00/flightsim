// A region's files, packed or not (WORKPLAN 12.1). A finished region ships as pack.bin + pack.json (tools/pack.py);
// one still being built has its working tiles as single files. Everything that reads tiles asks here, on the main
// thread and in the workers, and gets the same answer either way.
import { decodeHeights, decodeTrees } from "./codec.ts";

type Entry = [number, number, number?];          // offset, bytes, coding (0 raw, 1 gzip, 2 tree list)
interface Index { version: number; apron: number; files: Record<string, Entry> }
export const HN = 259;
const T = 258;                                    // colour and mask tiles: 256 px and a one-pixel apron
export interface HeightTile { heights: Uint16Array<ArrayBuffer>; bytes: number }
/** a tile inside an image: `half` = average 2 x 2 pixels (the image is one level finer); `inv` = alpha is inverted */
export interface Piece { bmp: ImageBitmap; x: number; y: number; half: boolean; inv: boolean; bytes: number }

class Lru<V> {
  private m = new Map<string, V>();
  constructor(private n: number, private drop?: (v: V) => void) {}
  get(k: string) { const v = this.m.get(k); if (v !== undefined) { this.m.delete(k); this.m.set(k, v); } return v; }
  set(k: string, v: V) { this.m.set(k, v); if (this.m.size > this.n) { const o = this.m.keys().next().value!; this.drop?.(this.m.get(o)!); this.m.delete(o); } }
  delete(k: string) { this.m.delete(k); }
}

export class Files {
  private idx: Index | null = null;
  private images: Lru<Promise<ImageBitmap | null>>;
  private masks: Lru<Promise<ImageBitmap | null>>;     // on their own: one mask image serves 256 fine photo tiles
  private hu: Lru<Promise<{ h: Uint16Array; N: number; bytes: number } | null>>;
  private constructor(readonly base: string, readonly packed: boolean, private cExt: string, keep: number) {
    // a decoded unit is ~4 MB; closing one still being copied would fail, so evicted ones are left to the collector
    this.images = new Lru(keep);
    this.masks = new Lru(Math.ceil(keep * 0.6));
    this.hu = new Lru(keep);
  }
  static async open(base: string, packed: boolean, cExt = ".avif", keep = 8): Promise<Files> {
    const f = new Files(base, packed, cExt, keep);
    if (packed) {
      const r = await fetch(`${base}/pack.json`);
      if (!r.ok) throw new Error(`${base}/pack.json: HTTP ${r.status}`);
      f.idx = (await r.json()) as Index;
    }
    return f;
  }

  private async range(e: Entry): Promise<ArrayBuffer> {
    const r = await fetch(`${this.base}/pack.bin`, { headers: { Range: `bytes=${e[0]}-${e[0] + e[1] - 1}` } });
    if (r.status !== 206) throw new Error(`pack.bin: HTTP ${r.status} for a range request`);
    return r.arrayBuffer();
  }
  /** A file by its path in the region ("b/3_4.json"), or null when there is none. */
  async bytes(path: string): Promise<ArrayBuffer | null> {
    if (!this.idx) { const r = await fetch(`${this.base}/${path}`); return r.ok ? r.arrayBuffer() : null; }
    const e = this.idx.files[path];
    if (!e) return null;
    const b = await this.range(e);
    if (e[2] === 1) return new Response(new Response(b).body!.pipeThrough(new DecompressionStream("gzip"))).arrayBuffer();
    if (e[2] === 2) return decodeTrees(new Uint8Array(b)).buffer as ArrayBuffer;
    return b;
  }
  async json(path: string): Promise<any | null> {
    const b = await this.bytes(path);
    return b ? JSON.parse(new TextDecoder().decode(b)) : null;
  }

  private image(key: string, load: () => Promise<ArrayBuffer | null>): Promise<ImageBitmap | null> {
    const lru = key[0] === "m" ? this.masks : this.images;
    let p = lru.get(key);
    if (!p) {
      p = load().then((b) => (b ? createImageBitmap(new Blob([b]), { colorSpaceConversion: "none", premultiplyAlpha: "none" }) : null));
      p.catch(() => lru.delete(key));
      lru.set(key, p);
    }
    return p;
  }
  /** Where level L tile (i, j) of the colour ("c") or mask ("m") layer is found: its unit, or the finer level's. */
  private place(layer: "c" | "m", L: number, i: number, j: number): { key: string; x: number; y: number; half: boolean } | null {
    const f = this.idx!.files, a = this.idx!.apron;
    const own = `${layer}${L}/${i >> 2}_${j >> 2}`, fine = `${layer}${L + 1}/${i >> 1}_${j >> 1}`;
    if (f[own]) return { key: own, x: (i & 3) * 256 + a - 1, y: (3 - (j & 3)) * 256 + a - 1, half: false };
    if (f[fine]) return { key: fine, x: (i & 1) * 512 + a - 2, y: (1 - (j & 1)) * 512 + a - 2, half: true };
    return null;
  }
  /** What is read and decoded for a tile: tiles with the same answer cost one decode together. */
  unit(layer: "c" | "m" | "h", L: number, i: number, j: number): string {
    if (this.idx && layer === "h") { const k = `h${L}/${i >> 2}_${j >> 2}`; if (this.idx.files[k]) return k; }
    return (this.idx && layer !== "h" && this.place(layer, L, i, j)?.key) || `${layer}/${L}/${i}_${j}`;
  }
  async tile(layer: "c" | "m", L: number, i: number, j: number): Promise<Piece | null> {
    if (this.idx) {
      const p = this.place(layer, L, i, j);
      if (p) {
        const e = this.idx.files[p.key], bmp = await this.image(p.key, () => this.range(e));
        return bmp && { bmp, x: p.x, y: p.y, half: p.half, inv: layer === "c", bytes: e[1] / 16 };
      }
    }
    const path = `${layer}/${L}/${i}_${j}${layer === "c" ? this.cExt : ".webp"}`;
    if (this.idx && !this.idx.files[path]) return null;
    let bytes = 0;
    const bmp = await this.image(path, () => this.bytes(path).then((b) => { bytes = b?.byteLength ?? 0; return b; }));
    return bmp && { bmp, x: 0, y: 0, half: false, inv: false, bytes };
  }
  /** The tile as its own bitmap (workers: roof drapes, plant colours). */
  async bitmap(layer: "c" | "m", L: number, i: number, j: number): Promise<ImageBitmap | null> {
    const p = await this.tile(layer, L, i, j);
    if (!p) return null;
    const o: ImageBitmapOptions = { colorSpaceConversion: "none", premultiplyAlpha: "none" };
    return p.half ? createImageBitmap(p.bmp, p.x, p.y, T * 2, T * 2, { ...o, resizeWidth: T, resizeHeight: T, resizeQuality: "medium" })
      : createImageBitmap(p.bmp, p.x, p.y, T, T, o);
  }

  /** Height tile (259 x 259 nodes, stored units). */
  async heights(L: number, i: number, j: number): Promise<HeightTile | null> {
    const e = this.idx?.files[`h${L}/${i >> 2}_${j >> 2}`];
    if (e) {
      const key = `${L}/${i >> 2}_${j >> 2}`;
      let p = this.hu.get(key);
      if (!p) {
        p = this.range(e).then((b) => ({ ...decodeHeights(new Uint8Array(b)), bytes: e[1] }));
        p.catch(() => this.hu.delete(key));
        this.hu.set(key, p);
      }
      const u = (await p)!, out = new Uint16Array(HN * HN), r0 = (3 - (j & 3)) * 256, c0 = (i & 3) * 256;
      for (let r = 0; r < HN; r++) out.set(u.h.subarray((r0 + r) * u.N + c0, (r0 + r) * u.N + c0 + HN), r * HN);
      return { heights: out, bytes: u.bytes / 16 };
    }
    const b = await this.bytes(`h/${L}/${i}_${j}.h16z`);
    if (!b) return null;
    const h = new Uint16Array(await new Response(new Response(b).body!.pipeThrough(new DecompressionStream("gzip"))).arrayBuffer());
    for (let r = 0; r < HN; r++) {                 // undo the row-delta coding (mod 2^16)
      let acc = 0;
      for (let c = r * HN, z = c + HN; c < z; c++) { acc = (acc + h[c]) & 0xffff; h[c] = acc; }
    }
    return { heights: h, bytes: b.byteLength };
  }
}
