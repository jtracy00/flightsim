// Compact coding of heights and tree lists in packed regions (WORKPLAN 12.1). Plain arithmetic only, so the packer
// (tools/pack_codec.ts, run by node) and the sim's workers give bit-identical results.
//
// Heights: a 9/7 wavelet over a unit of 4 x 4 tiles (1027 x 1027 nodes with the one-node apron), uniform quantiser,
// context-modelled binary range coder. The three rows and columns along each side that neighbouring units share are
// then corrected to the exact source value, so units meet without a crack or a kink.

// ---------------------------------------------------------------- binary range coder (LZMA style, 15-bit adaptive)
const PB = 15, HALF = 1 << (PB - 1);
/** adaptive probability set: two rates averaged (fast start, precise later) */
export class Probs {
  a: Uint16Array; b: Uint16Array;
  constructor(n: number) { this.a = new Uint16Array(n).fill(HALF); this.b = new Uint16Array(n).fill(HALF); }
}
export class Enc {
  private low = 0; private range = 0xffffffff; private cache = 0; private pend = 1; private out: number[] = [];
  bit(p: Probs, c: number, v: number) {
    const q = (p.a[c] + p.b[c]) >>> 1, bound = (this.range >>> PB) * q;
    if (v === 0) { this.range = bound; p.a[c] += (32768 - p.a[c]) >> 4; p.b[c] += (32768 - p.b[c]) >> 7; }
    else { this.low += bound; this.range = (this.range - bound) >>> 0; p.a[c] -= p.a[c] >> 4; p.b[c] -= p.b[c] >> 7; }
    while (this.range < 0x1000000) { this.range = (this.range * 256) >>> 0; this.shift(); }
  }
  raw(v: number, bits: number) {
    for (let k = bits - 1; k >= 0; k--) {
      this.range >>>= 1;
      if ((v >>> k) & 1) this.low += this.range;
      while (this.range < 0x1000000) { this.range = (this.range * 256) >>> 0; this.shift(); }
    }
  }
  private shift() {
    if (this.low < 0xff000000 || this.low > 0xffffffff) {
      const carry = this.low > 0xffffffff ? 1 : 0;
      let c = this.cache;
      do { this.out.push((c + carry) & 255); c = 255; } while (--this.pend);
      this.cache = Math.floor(this.low / 0x1000000) & 255;
    }
    this.pend++;
    this.low = (this.low % 0x1000000) * 256;
  }
  end(): Uint8Array { for (let k = 0; k < 5; k++) this.shift(); return new Uint8Array(this.out); }
}
export class Dec {
  private range = 0xffffffff; private code = 0; private p = 1; private d: Uint8Array;
  constructor(d: Uint8Array) { this.d = d; for (let k = 0; k < 4; k++) this.code = ((this.code << 8) | d[this.p++]) >>> 0; }
  bit(p: Probs, c: number): number {
    const a = p.a[c], b = p.b[c], bound = (this.range >>> PB) * ((a + b) >>> 1);
    let v: number;
    if (this.code < bound) { this.range = bound; p.a[c] = a + ((32768 - a) >> 4); p.b[c] = b + ((32768 - b) >> 7); v = 0; }
    else { this.code -= bound; this.range = (this.range - bound) >>> 0; p.a[c] = a - (a >> 4); p.b[c] = b - (b >> 7); v = 1; }
    while (this.range < 0x1000000) { this.range = (this.range << 8) >>> 0; this.code = ((this.code << 8) | (this.d[this.p++] ?? 0)) >>> 0; }
    return v;
  }
  raw(bits: number): number {
    let v = 0;
    for (let k = 0; k < bits; k++) {
      this.range >>>= 1;
      if (this.code >= this.range) { this.code -= this.range; v = (v << 1) | 1; } else v <<= 1;
      while (this.range < 0x1000000) { this.range = (this.range << 8) >>> 0; this.code = ((this.code << 8) | (this.d[this.p++] ?? 0)) >>> 0; }
    }
    return v;
  }
}

/** Signed integers with a context: zero flag, magnitude in unary up to NU, then Exp-Golomb; sign uncoded. */
const NU = 14;
class IntModel {
  z: Probs; m: Probs; g: Probs;
  constructor(ctx: number) { this.z = new Probs(ctx); this.m = new Probs(ctx * NU); this.g = new Probs(32); }
  enc(e: Enc, c: number, v: number) {
    const a = Math.abs(v);
    if (!a) { e.bit(this.z, c, 0); return; }
    e.bit(this.z, c, 1);
    let k = 1;
    for (; k < NU; k++) { const more = a > k ? 1 : 0; e.bit(this.m, c * NU + k, more); if (!more) break; }
    if (k === NU) { const r = a - NU + 1, n = 31 - Math.clz32(r); for (let q = 0; q < n; q++) e.bit(this.g, q, 1); e.bit(this.g, n, 0); if (n) e.raw(r - (1 << n), n); }
    e.raw(v < 0 ? 1 : 0, 1);
  }
  dec(d: Dec, c: number): number {
    if (!d.bit(this.z, c)) return 0;
    let a = 1;
    while (a < NU && d.bit(this.m, c * NU + a)) a++;
    if (a === NU) { let n = 0; while (d.bit(this.g, n)) n++; a = NU - 1 + (1 << n) + (n ? d.raw(n) : 0); }
    return d.raw(1) ? -a : a;
  }
}

// ---------------------------------------------------------------- 9/7 wavelet, lifting, in place, mirrored ends
const A1 = -1.586134342, A2 = -0.05298011854, A3 = 0.8829110762, A4 = 0.4435068522, KK = 1.149604398;
type Lift = (dst: number, s0: number, s1: number, c: number) => void;
/** one 1D transform of `n` items (items addressed through `op` / `scale`, so rows and columns share it) */
function steps(n: number, inverse: boolean, op: Lift, scale: (i: number, k: number) => void) {
  const odd = (c: number) => { for (let i = 1; i < n; i += 2) op(i, i - 1, i + 1 < n ? i + 1 : i - 1, c); };
  const even = (c: number) => { for (let i = 0; i < n; i += 2) op(i, i > 0 ? i - 1 : 1, i + 1 < n ? i + 1 : i - 1, c); };
  if (!inverse) { odd(A1); even(A2); odd(A3); even(A4); for (let i = 0; i < n; i++) scale(i, i & 1 ? 1 / KK : KK); }
  else { for (let i = 0; i < n; i++) scale(i, i & 1 ? KK : 1 / KK); even(-A4); odd(-A3); even(-A2); odd(-A1); }
}
const LEVELS = 6;
function wavelet(x: Float32Array, N: number, inverse: boolean) {
  const sizes: number[] = [N];
  for (let l = 1; l <= LEVELS; l++) sizes.push((sizes[l - 1] + 1) >> 1);
  const tmp = new Float32Array(N);
  const cols = (n: number) => {        // transform down the columns, a row at a time
    steps(n, inverse,
      (d, a, b, c) => { const D = d * N, A = a * N, B = b * N; for (let k = 0; k < n; k++) x[D + k] += c * (x[A + k] + x[B + k]); },
      (i, s) => { const I = i * N; for (let k = 0; k < n; k++) x[I + k] *= s; });
  };
  const rows = (n: number) => {
    for (let r = 0; r < n; r++) {
      const o = r * N;
      if (inverse) unsplit(o, 1, n);
      lift1(x, o, n, inverse);
      if (!inverse) split(o, 1, n);
    }
  };
  const split = (o: number, st: number, n: number) => {
    const h = (n + 1) >> 1;
    for (let i = 0; i < n; i++) tmp[i & 1 ? h + (i >> 1) : i >> 1] = x[o + i * st];
    for (let i = 0; i < n; i++) x[o + i * st] = tmp[i];
  };
  const unsplit = (o: number, st: number, n: number) => {
    const h = (n + 1) >> 1;
    for (let i = 0; i < n; i++) tmp[i] = x[o + (i & 1 ? h + (i >> 1) : i >> 1) * st];
    for (let i = 0; i < n; i++) x[o + i * st] = tmp[i];
  };
  // reorder rows (even first) through a copy of the square
  const big = new Float32Array(N * N);
  const splitRows = (n: number, back: boolean) => {
    const h = (n + 1) >> 1;
    for (let i = 0; i < n; i++) {
      const packed = i & 1 ? h + (i >> 1) : i >> 1, from = back ? packed : i, to = back ? i : packed;
      big.set(x.subarray(from * N, from * N + n), to * N);
    }
    for (let i = 0; i < n; i++) x.set(big.subarray(i * N, i * N + n), i * N);
  };
  if (!inverse) for (let l = 0; l < LEVELS; l++) { const n = sizes[l]; cols(n); splitRows(n, false); rows(n); }
  else for (let l = LEVELS - 1; l >= 0; l--) { const n = sizes[l]; rows(n); splitRows(n, true); cols(n); }
}
function lift1(x: Float32Array, o: number, n: number, inverse: boolean) {
  const odd = (c: number) => { let i = 1; for (; i + 1 < n; i += 2) x[o + i] += c * (x[o + i - 1] + x[o + i + 1]); if (i < n) x[o + i] += c * 2 * x[o + i - 1]; };
  const even = (c: number) => { x[o] += c * 2 * x[o + 1]; let i = 2; for (; i + 1 < n; i += 2) x[o + i] += c * (x[o + i - 1] + x[o + i + 1]); if (i < n) x[o + i] += c * 2 * x[o + i - 1]; };
  if (!inverse) { odd(A1); even(A2); odd(A3); even(A4); for (let i = 0; i < n; i++) x[o + i] *= i & 1 ? 1 / KK : KK; }
  else { for (let i = 0; i < n; i++) x[o + i] *= i & 1 ? KK : 1 / KK; even(-A4); odd(-A3); even(-A2); odd(-A1); }
}

// ---------------------------------------------------------------- height units
const DZ = 0.4;                       // rounding offset of the quantiser (a slightly wide zero)
const CTX = 12, ORI = 3, LV = 4;      // neighbourhood size classes, band orientations, level classes
const SIZE_CLASS = Uint8Array.from({ length: 64 }, (_, k) => (k < 5 ? k : k < 7 ? 5 : k < 10 ? 6 : k < 15 ? 7 : k < 22 ? 8 : k < 34 ? 9 : k < 50 ? 10 : 11));

/** Visit every wavelet band, coarse to fine: `code` gets (index, context) in the order both sides follow. */
function bands(q: Int32Array, N: number, code: (i: number, ctx: number) => void) {
  const sizes: number[] = [N];
  for (let l = 1; l <= LEVELS; l++) sizes.push((sizes[l - 1] + 1) >> 1);
  for (let l = LEVELS - 1; l >= 0; l--) {
    const n = sizes[l], h = sizes[l + 1];
    for (let o = 0; o < 3; o++) {
      const r0 = o === 0 ? 0 : h, c0 = o === 1 ? 0 : h, r1 = o === 0 ? h : n, c1 = o === 1 ? h : n;
      const base = (Math.min(l, LV - 1) * ORI + o) * CTX;
      // the band one level coarser holds the same place at half the resolution
      const hh = l + 1 < LEVELS ? sizes[l + 2] : 0, pr = o === 0 ? 0 : hh, pc = o === 1 ? 0 : hh;
      const prM = o === 0 ? hh : h, pcM = o === 1 ? hh : h;
      for (let r = r0; r < r1; r++) for (let c = c0; c < c1; c++) {
        const i = r * N + c;
        let s = 0;
        if (c > c0) { const v = q[i - 1]; s += 2 * (v < 0 ? -v : v); if (c > c0 + 1) { const w = q[i - 2]; s += w < 0 ? -w : w; } }
        if (r > r0) {
          const v = q[i - N]; s += 2 * (v < 0 ? -v : v);
          if (c > c0) { const w = q[i - N - 1]; s += w < 0 ? -w : w; }
          if (c + 1 < c1) { const w = q[i - N + 1]; s += w < 0 ? -w : w; }
        }
        if (hh) {
          const a = pr + ((r - r0) >> 1), b = pc + ((c - c0) >> 1);
          if (a < prM && b < pcM) { const w = q[a * N + b]; s += w < 0 ? -w : w; }
        }
        code(i, base + SIZE_CLASS[s > 63 ? 63 : s]);
      }
    }
  }
}
/** the lines neighbouring units share: rows and columns 0-2 and N-3..N-1 */
function shared(N: number, f: (i: number) => void) {
  for (let r = 0; r < N; r++) {
    const all = r < 3 || r >= N - 3;
    for (let c = 0; c < N; c++) if (all || c < 3 || c >= N - 3) f(r * N + c);
  }
}
function rebuild(q: Int32Array, N: number, step: number, mean: number): Float32Array {
  const x = new Float32Array(N * N);
  for (let i = 0; i < x.length; i++) x[i] = q[i] * step;
  wavelet(x, N, true);
  for (let i = 0; i < x.length; i++) x[i] += mean;
  return x;
}
const u16 = (v: number) => (v < 0 ? 0 : v > 65535 ? 65535 : Math.floor(v + 0.5));

/** h: N x N heights in stored units (1/32 m); step: quantiser step in the same units. */
export function encodeHeights(h: Uint16Array, N: number, step: number): Uint8Array {
  let mean = 0;
  for (let i = 0; i < h.length; i++) mean += h[i];
  mean = Math.round(mean / h.length);
  const x = new Float32Array(N * N);
  for (let i = 0; i < x.length; i++) x[i] = h[i] - mean;
  wavelet(x, N, false);
  const q = new Int32Array(N * N), L = llSize(N);
  for (let r = 0; r < N; r++) for (let c = 0; c < N; c++) {
    const i = r * N + c, a = Math.abs(x[i]) / step, k = Math.floor(a + (r < L && c < L ? 0.5 : DZ));
    q[i] = x[i] < 0 ? -k : k;
  }
  const e = new Enc(), ll = new IntModel(3), m = new IntModel(LV * ORI * CTX), s = new IntModel(3);
  llCode(q, N, (i, ctx, pred) => ll.enc(e, ctx, q[i] - pred));
  bands(q, N, (i, ctx) => m.enc(e, ctx, q[i]));
  const y = rebuild(q, N, step, mean);
  let last = 0;
  shared(N, (i) => { const d = h[i] - u16(y[i]); s.enc(e, Math.min(2, Math.abs(last)), d); last = d; });
  const body = e.end(), out = new Uint8Array(body.length + 8);
  new DataView(out.buffer).setUint16(0, N, true); new DataView(out.buffer).setUint16(2, mean, true); new DataView(out.buffer).setFloat32(4, step, true);
  out.set(body, 8);
  return out;
}
export function decodeHeights(b: Uint8Array): { h: Uint16Array; N: number } {
  const v = new DataView(b.buffer, b.byteOffset, b.byteLength), N = v.getUint16(0, true), mean = v.getUint16(2, true), step = v.getFloat32(4, true);
  const d = new Dec(b.subarray(8)), ll = new IntModel(3), m = new IntModel(LV * ORI * CTX), s = new IntModel(3), q = new Int32Array(N * N);
  llCode(q, N, (i, ctx, pred) => { q[i] = pred + ll.dec(d, ctx); });
  bands(q, N, (i, ctx) => { q[i] = m.dec(d, ctx); });
  const y = rebuild(q, N, step, mean), h = new Uint16Array(N * N);
  for (let i = 0; i < h.length; i++) h[i] = u16(y[i]);
  let last = 0;
  shared(N, (i) => { last = s.dec(d, Math.min(2, Math.abs(last))); h[i] += last; });
  return { h, N };
}
function llSize(N: number) { let n = N; for (let l = 0; l < LEVELS; l++) n = (n + 1) >> 1; return n; }
function llCode(q: Int32Array, N: number, f: (i: number, ctx: number, pred: number) => void) {
  const n = llSize(N);
  for (let r = 0; r < n; r++) for (let c = 0; c < n; c++) {
    const i = r * N + c;
    const w = c ? q[i - 1] : 0, u = r ? q[i - N] : 0, uw = r && c ? q[i - N - 1] : 0;
    f(i, r && c ? 0 : r || c ? 1 : 2, r && c ? w + u - uw : r ? u : w);
  }
}

// ---------------------------------------------------------------- tree lists (t/, u/: uint32 count, 10-byte records)
// Exact, except that the records come back ordered by 10 m cell.
const CELL = 9;                       // position bits inside a cell (512 x 2 cm = 10.24 m)
class ByteModel {                     // a byte as an 8-deep binary tree, by context
  p: Probs;
  constructor(ctx: number) { this.p = new Probs(ctx * 256); }
  enc(e: Enc, c: number, v: number) { let n = 1; for (let k = 7; k >= 0; k--) { const b = (v >> k) & 1; e.bit(this.p, c * 256 + n, b); n = n * 2 + b; } }
  dec(d: Dec, c: number): number { let n = 1; while (n < 256) n = n * 2 + d.bit(this.p, c * 256 + n); return n - 256; }
}
const treeModels = () => ({ n: new ByteModel(6), h: new ByteModel(17), r: new ByteModel(33), s: new ByteModel(33) });
const ctxN = (a: number, b: number) => Math.min(5, a + b);
export function encodeTrees(b: Uint8Array): Uint8Array {
  const v = new DataView(b.buffer, b.byteOffset, b.byteLength), n = v.getUint32(0, true);
  const W = 65536 >> CELL, cells: number[][] = Array.from({ length: W * W }, () => []);
  for (let k = 0; k < n; k++) { const o = 4 + k * 10; cells[(v.getUint16(o + 2, true) >> CELL) * W + (v.getUint16(o, true) >> CELL)].push(o); }
  const e = new Enc(), m = treeModels(), low = (1 << CELL) - 1;
  let ph = 0;
  for (let y = 0; y < W; y++) for (let x = 0; x < W; x++) {
    const c = cells[y * W + x], a = x ? cells[y * W + x - 1].length : 0, u = y ? cells[(y - 1) * W + x].length : 0;
    if (c.length > 255) throw new Error("more than 255 trees in one 10 m cell");
    m.n.enc(e, ctxN(a, u), c.length);
    for (const o of c) {
      e.raw(v.getUint16(o, true) & low, CELL); e.raw(v.getUint16(o + 2, true) & low, CELL);
      const h = b[o + 4], r = b[o + 5];
      m.h.enc(e, ph >> 4, h); m.r.enc(e, h >> 3, r);
      for (let k = 6; k < 10; k++) m.s.enc(e, r >> 3, b[o + k]);
      ph = h;
    }
  }
  const body = e.end(), out = new Uint8Array(4 + body.length);
  new DataView(out.buffer).setUint32(0, n, true); out.set(body, 4);
  return out;
}
export function decodeTrees(b: Uint8Array): Uint8Array {
  const n = new DataView(b.buffer, b.byteOffset, b.byteLength).getUint32(0, true), out = new Uint8Array(4 + n * 10), v = new DataView(out.buffer);
  v.setUint32(0, n, true);
  const W = 65536 >> CELL, d = new Dec(b.subarray(4)), m = treeModels(), cnt = new Uint8Array(W * W);
  let o = 4, ph = 0;
  for (let y = 0; y < W; y++) for (let x = 0; x < W; x++) {
    const c = cnt[y * W + x] = m.n.dec(d, ctxN(x ? cnt[y * W + x - 1] : 0, y ? cnt[(y - 1) * W + x] : 0));
    for (let t = 0; t < c; t++, o += 10) {
      v.setUint16(o, (x << CELL) | d.raw(CELL), true); v.setUint16(o + 2, (y << CELL) | d.raw(CELL), true);
      const h = out[o + 4] = m.h.dec(d, ph >> 4), r = out[o + 5] = m.r.dec(d, h >> 3);
      for (let k = 6; k < 10; k++) out[o + k] = m.s.dec(d, r >> 3);
      ph = h;
    }
  }
  return out;
}
