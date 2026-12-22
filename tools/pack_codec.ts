// Heights and tree lists of a baked region -> the packed forms (src/codec.ts). Run by tools/pack.py:
//   node tools/pack_codec.ts < jobs.json      {"h": [{out, tiles: [[path, ti, tj]], step}], "t": [{in, out}]}
// Height job: up to 4 x 4 tiles (ti from the west, tj from the north) of 259 x 259 nodes; places without a tile are
// filled from the nearest one. Prints one JSON line per job with its size and worst error.
import fs from "node:fs";
import zlib from "node:zlib";
import { encodeHeights, decodeHeights, encodeTrees, decodeTrees } from "../src/codec.ts";

const HN = 259, C = 256, N = 4 * C + 3;
const jobs = JSON.parse(fs.readFileSync(0, "utf8"));
for (const j of jobs.h ?? []) {
  const H = new Uint16Array(N * N), have = new Uint8Array(16), got: Uint16Array[] = [];
  for (const [p, ti, tj] of j.tiles as [string, number, number][]) {
    const raw = zlib.gunzipSync(fs.readFileSync(p)), h = new Uint16Array(raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.byteLength));
    for (let r = 0; r < HN; r++) { let a = 0; for (let c = r * HN, e = c + HN; c < e; c++) { a = (a + h[c]) & 0xffff; h[c] = a; } }
    have[tj * 4 + ti] = 1; got[tj * 4 + ti] = h;
  }
  const put = (k: number, src: Uint16Array, clampTo?: number[]) => {
    const ti = k % 4, tj = k >> 2;
    for (let r = 0; r < HN; r++) for (let c = 0; c < HN; c++) {
      let v: number;
      if (clampTo) { const dc = clampTo[0], dr = clampTo[1]; v = src[(dr < 0 ? 1 : dr > 0 ? HN - 2 : r) * HN + (dc < 0 ? 1 : dc > 0 ? HN - 2 : c)]; } else v = src[r * HN + c];
      H[(tj * C + r) * N + ti * C + c] = v;
    }
  };
  for (let k = 0; k < 16; k++) if (!have[k]) {
    let best = -1, bd = 99;
    for (let m = 0; m < 16; m++) if (have[m]) { const d = Math.hypot((m % 4) - (k % 4), (m >> 2) - (k >> 2)); if (d < bd) { bd = d; best = m; } }
    put(k, got[best], [Math.sign((k % 4) - (best % 4)), Math.sign((k >> 2) - (best >> 2))]);
  }
  for (let k = 0; k < 16; k++) if (have[k]) put(k, got[k]);
  const e = encodeHeights(H, N, j.step), t0 = performance.now(), d = decodeHeights(e).h, ms = performance.now() - t0;
  let mx = 0, s2 = 0;
  for (let i = 0; i < H.length; i++) { const q = d[i] - H[i]; mx = Math.max(mx, Math.abs(q)); s2 += q * q; }
  fs.writeFileSync(j.out, e);
  console.log(JSON.stringify({ out: j.out, bytes: e.length, max: mx, rms: +Math.sqrt(s2 / H.length).toFixed(3), ms: Math.round(ms) }));
}
for (const j of jobs.t ?? []) {
  const b = new Uint8Array(fs.readFileSync(j.in)), e = encodeTrees(b), d = decodeTrees(e);
  const rec = (x: Uint8Array) => { const o: string[] = []; for (let k = 4; k + 10 <= x.length; k += 10) o.push(String.fromCharCode(...x.subarray(k, k + 10))); return o.sort().join(""); };
  if (d.length !== b.length || rec(b) !== rec(d)) throw new Error(`${j.in}: tree list does not survive packing`);
  fs.writeFileSync(j.out, e);
  console.log(JSON.stringify({ out: j.out, bytes: e.length, was: b.length }));
}
