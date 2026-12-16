// Minimal glTF 2.0 binary (.glb) reader for terrapipe's meshes: triangles with POSITION, NORMAL,
// TEXCOORD_0, optional COLOR_0, node transforms, one embedded image. Everything is merged into one
// geometry and converted from glTF axes (x east, y up, z south) to the app's ENU (x east, y north, z up).

export interface Geometry {
  positions: Float32Array; // xyz
  normals: Float32Array;   // xyz
  uvs: Float32Array;       // uv
  colors: Float32Array;    // rgba (1,1,1,1 when absent)
  indices: Uint32Array;
  images: Blob[];
  min: [number, number, number];
  max: [number, number, number];
}

const COMPONENTS: Record<string, number> = { SCALAR: 1, VEC2: 2, VEC3: 3, VEC4: 4, MAT4: 16 };

function readAccessor(json: any, bin: DataView, idx: number): { data: Float32Array | Uint32Array; n: number; comps: number } {
  const acc = json.accessors[idx];
  const view = json.bufferViews[acc.bufferView];
  const comps = COMPONENTS[acc.type];
  const n = acc.count;
  const base = (view.byteOffset ?? 0) + (acc.byteOffset ?? 0);
  const ct = acc.componentType;
  const size = { 5120: 1, 5121: 1, 5122: 2, 5123: 2, 5125: 4, 5126: 4 }[ct as 5126]!;
  const stride = view.byteStride ?? comps * size;
  const isIndex = ct === 5125 || ((ct === 5123 || ct === 5121) && comps === 1 && !acc.normalized);
  const out = isIndex ? new Uint32Array(n * comps) : new Float32Array(n * comps);
  for (let i = 0; i < n; i++) {
    for (let c = 0; c < comps; c++) {
      const o = base + i * stride + c * size;
      let v: number;
      switch (ct) {
        case 5126: v = bin.getFloat32(o, true); break;
        case 5125: v = bin.getUint32(o, true); break;
        case 5123: v = bin.getUint16(o, true); if (acc.normalized) v /= 65535; break;
        case 5121: v = bin.getUint8(o); if (acc.normalized) v /= 255; break;
        case 5122: v = bin.getInt16(o, true); if (acc.normalized) v = Math.max(v / 32767, -1); break;
        default: v = bin.getInt8(o); if (acc.normalized) v = Math.max(v / 127, -1);
      }
      out[i * comps + c] = v;
    }
  }
  return { data: out, n, comps };
}

type M4 = number[];
const ident = (): M4 => [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];
function mul(a: M4, b: M4): M4 { // column-major a*b
  const r = new Array(16).fill(0);
  for (let c = 0; c < 4; c++) for (let rr = 0; rr < 4; rr++) for (let k = 0; k < 4; k++) r[c * 4 + rr] += a[k * 4 + rr] * b[c * 4 + k];
  return r;
}
function nodeMatrix(n: any): M4 {
  if (n.matrix) return n.matrix.slice();
  const [tx, ty, tz] = n.translation ?? [0, 0, 0];
  const [qx, qy, qz, qw] = n.rotation ?? [0, 0, 0, 1];
  const [sx, sy, sz] = n.scale ?? [1, 1, 1];
  return [
    (1 - 2 * (qy * qy + qz * qz)) * sx, 2 * (qx * qy + qz * qw) * sx, 2 * (qx * qz - qy * qw) * sx, 0,
    2 * (qx * qy - qz * qw) * sy, (1 - 2 * (qx * qx + qz * qz)) * sy, 2 * (qy * qz + qx * qw) * sy, 0,
    2 * (qx * qz + qy * qw) * sz, 2 * (qy * qz - qx * qw) * sz, (1 - 2 * (qx * qx + qy * qy)) * sz, 0,
    tx, ty, tz, 1,
  ];
}

export function parseGLB(buf: ArrayBuffer): Geometry {
  const dv = new DataView(buf);
  if (dv.getUint32(0, true) !== 0x46546c67) throw new Error("not a glb");
  const jsonLen = dv.getUint32(12, true);
  const json = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 20, jsonLen)));
  const binOff = 20 + jsonLen + 8;
  const bin = new DataView(buf, binOff, dv.getUint32(20 + jsonLen, true));

  const P: number[] = [], N: number[] = [], UV: number[] = [], C: number[] = [], I: number[] = [];
  const min: [number, number, number] = [Infinity, Infinity, Infinity];
  const max: [number, number, number] = [-Infinity, -Infinity, -Infinity];

  const visit = (ni: number, parent: M4) => {
    const node = json.nodes[ni];
    const m = mul(parent, nodeMatrix(node));
    if (node.mesh !== undefined) {
      for (const prim of json.meshes[node.mesh].primitives) {
        if ((prim.mode ?? 4) !== 4) continue;
        const a = prim.attributes;
        const pos = readAccessor(json, bin, a.POSITION);
        const nrm = a.NORMAL !== undefined ? readAccessor(json, bin, a.NORMAL) : null;
        const uv = a.TEXCOORD_0 !== undefined ? readAccessor(json, bin, a.TEXCOORD_0) : null;
        const col = a.COLOR_0 !== undefined ? readAccessor(json, bin, a.COLOR_0) : null;
        const base = P.length / 3;
        for (let i = 0; i < pos.n; i++) {
          const x = pos.data[i * 3], y = pos.data[i * 3 + 1], z = pos.data[i * 3 + 2];
          const wx = m[0] * x + m[4] * y + m[8] * z + m[12];
          const wy = m[1] * x + m[5] * y + m[9] * z + m[13];
          const wz = m[2] * x + m[6] * y + m[10] * z + m[14];
          const e = [wx, -wz, wy]; // glTF -> ENU
          P.push(e[0], e[1], e[2]);
          for (let k = 0; k < 3; k++) { min[k] = Math.min(min[k], e[k]); max[k] = Math.max(max[k], e[k]); }
          if (nrm) {
            const nx = nrm.data[i * 3], ny = nrm.data[i * 3 + 1], nz = nrm.data[i * 3 + 2];
            const tx = m[0] * nx + m[4] * ny + m[8] * nz, ty = m[1] * nx + m[5] * ny + m[9] * nz, tz = m[2] * nx + m[6] * ny + m[10] * nz;
            const l = Math.hypot(tx, ty, tz) || 1;
            N.push(tx / l, -tz / l, ty / l);
          } else N.push(0, 0, 1);
          if (uv) UV.push(uv.data[i * 2], uv.data[i * 2 + 1]); else UV.push(0, 0);
          if (col) {
            C.push(col.data[i * col.comps], col.data[i * col.comps + 1], col.data[i * col.comps + 2], col.comps === 4 ? col.data[i * 4 + 3] : 1);
          } else C.push(1, 1, 1, 1);
        }
        if (prim.indices !== undefined) {
          const idx = readAccessor(json, bin, prim.indices);
          for (let i = 0; i < idx.n; i++) I.push(base + idx.data[i]);
        } else for (let i = 0; i < pos.n; i++) I.push(base + i);
      }
    }
    for (const c of node.children ?? []) visit(c, m);
  };
  const scene = json.scenes?.[json.scene ?? 0];
  const roots: number[] = scene?.nodes ?? json.nodes.map((_: any, i: number) => i);
  for (const r of roots) visit(r, ident());

  const images: Blob[] = [];
  for (const img of json.images ?? []) {
    if (img.bufferView === undefined) continue;
    const v = json.bufferViews[img.bufferView];
    images.push(new Blob([new Uint8Array(buf, binOff + (v.byteOffset ?? 0), v.byteLength)], { type: img.mimeType }));
  }
  return {
    positions: new Float32Array(P), normals: new Float32Array(N), uvs: new Float32Array(UV),
    colors: new Float32Array(C), indices: new Uint32Array(I), images, min, max,
  };
}
