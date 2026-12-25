// Height tiles for the terrain, decoded off the main thread (a unit takes ~40-70 ms).
import { Files, HN } from "./pack.ts";

/** Per 32 x 32-cell block of a height page (8 x 8 blocks, row 0 north): the largest height error (m) when only every
 *  2nd / 4th / 8th / 16th sample is kept. Four floats a block. */
function blockErrors(h: Uint16Array, scale: number): Float32Array {
  const out = new Float32Array(8 * 8 * 4);
  for (let br = 0; br < 8; br++) for (let bc = 0; bc < 8; bc++) {
    const r0 = 1 + br * 32, c0 = 1 + bc * 32;
    for (let q = 1; q <= 4; q++) {
      const st = 1 << q;
      let m = 0;
      for (let r = 0; r < 32; r += st) for (let c = 0; c < 32; c += st) {
        const o = (r0 + r) * HN + c0 + c;
        const nw = h[o], ne = h[o + st], sw = h[o + st * HN], se = h[o + st * HN + st];
        for (let y = 0; y <= st; y++) {
          const fy = y / st;
          for (let x = 0; x <= st; x++) {
            const fx = x / st;
            // the two triangles of the coarse quad (gridMesh splits it from the south-west to the north-east)
            const z = fx + fy >= 1 ? se + (sw - se) * (1 - fx) + (ne - se) * (1 - fy) : nw + (ne - nw) * fx + (sw - nw) * fy;
            const e = Math.abs(h[o + y * HN + x] - z);
            if (e > m) m = e;
          }
        }
      }
      out[(br * 8 + bc) * 4 + q - 1] = m * scale;
    }
  }
  return out;
}


let scale = 1;
let files: Promise<Files>;
self.onmessage = async (e: MessageEvent) => {
  const m = e.data;
  if (m.type === "init") { scale = m.scale; files = Files.open(m.base, m.packed, m.cExt, 24); return; }
  try {
    const t = await (await files).heights(m.L, m.i, m.j);
    const err = t ? blockErrors(t.heights, scale) : undefined;
    (self as unknown as Worker).postMessage({ id: m.id, heights: t?.heights ?? null, err, bytes: t?.bytes ?? 0 }, t ? [t.heights.buffer] : []);
  } catch (err) { (self as unknown as Worker).postMessage({ id: m.id, error: String(err) }); }
};
