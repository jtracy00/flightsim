// Coarser copies of the jet's and the cockpit's meshes, made at load, for wherever their detail is finer than a pixel (seen from
// outside) or a shadow-map texel (WORKPLAN 21). Vertices of one part that share a small cell become one point; a triangle that
// loses a corner that way is gone. Points are shared across materials and creases, so no cracks open; their normals are not, so
// creases stay. The model itself is untouched.
import { buffer } from "../gpu";
import { STRIDE } from "./geometry";

export interface Coarse { cell: number; vb: GPUBuffer; ib: GPUBuffer; n: number }

/** triangles [0, end) of a mesh (pos3 nrm3 uv2 part mat uvk ao ..) with every detail under `cell` metres merged */
export function coarsen(V: Float32Array, I: Uint32Array, end: number, cell: number): { v: Float32Array<ArrayBuffer>; i: Uint32Array<ArrayBuffer> } {
  const nv = V.length / STRIDE, point = new Int32Array(nv).fill(-1), vert = new Int32Array(nv);
  const points = new Map<number, number>(), verts = new Map<number, number>(), P: number[] = [], out: number[] = [], own: number[] = [];
  for (let t = 0; t < end; t++) {
    const k = I[t];
    if (point[k] >= 0) continue;
    const o = k * STRIDE, a = Math.abs(V[o + 3]), b = Math.abs(V[o + 4]), c = Math.abs(V[o + 5]);
    const pk = (((Math.round(V[o] / cell) + 8192) * 8192 + Math.round(V[o + 1] / cell) + 4096) * 4096 + Math.round(V[o + 2] / cell) + 2048) * 256 + Math.round(V[o + 8]);
    let p = points.get(pk);
    if (p === undefined) { points.set(pk, p = P.length / 4); P.push(0, 0, 0, 0); }
    P[p * 4] += V[o]; P[p * 4 + 1] += V[o + 1]; P[p * 4 + 2] += V[o + 2]; P[p * 4 + 3]++;
    point[k] = p;
    const face = a > b && a > c ? (V[o + 3] > 0 ? 0 : 1) : b > c ? (V[o + 4] > 0 ? 2 : 3) : V[o + 5] > 0 ? 4 : 5;
    const vk = (p * 64 + Math.round(V[o + 9])) * 64 + Math.round(V[o + 10]) * 8 + face;
    let q = verts.get(vk);
    if (q === undefined) { verts.set(vk, q = own.length); own.push(p); for (let j = 0; j < STRIDE; j++) out.push(V[o + j]); }
    else for (let j = 3; j < 6; j++) out[q * STRIDE + j] += V[o + j];
    vert[k] = q;
  }
  const v = new Float32Array(out);
  for (let q = 0; q < own.length; q++) {
    const p = own[q] * 4, o = q * STRIDE, l = Math.hypot(v[o + 3], v[o + 4], v[o + 5]) || 1;
    for (let j = 0; j < 3; j++) { v[o + j] = P[p + j] / P[p + 3]; v[o + 3 + j] /= l; }
  }
  const i: number[] = [];
  for (let t = 0; t + 2 < end; t += 3) {
    const a = I[t], b = I[t + 1], c = I[t + 2];
    if (point[a] !== point[b] && point[b] !== point[c] && point[a] !== point[c]) i.push(vert[a], vert[b], vert[c]);
  }
  return { v, i: new Uint32Array(i) };
}

export function coarse(d: GPUDevice, V: Float32Array, I: Uint32Array, end: number, cells: number[]): Coarse[] {
  return cells.map((cell) => {
    const { v, i } = coarsen(V, I, end, cell);
    return { cell, vb: buffer(d, v, GPUBufferUsage.VERTEX), ib: buffer(d, i, GPUBufferUsage.INDEX), n: i.length };
  });
}

/** draw the coarsest copy with nothing merged above `size` metres; false if there is none (draw the whole mesh then) */
export function drawCoarse(pass: GPURenderPassEncoder, l: Coarse[], size: number): boolean {
  let best: Coarse | undefined;
  for (const c of l) if (c.cell <= size && (!best || c.cell > best.cell)) best = c;
  if (!best) return false;
  pass.setVertexBuffer(0, best.vb); pass.setIndexBuffer(best.ib, "uint32"); pass.drawIndexed(best.n);
  return true;
}
