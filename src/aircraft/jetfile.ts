// The .jet mesh file: the jet as the sim draws it (geometry.ts JetMesh), written by the Blender master
// (tools/blender/export_jet.py) and read here at load. Little-endian:
//   "JET1"  u32 headerBytes  header JSON (utf-8, space-padded to 4 bytes)
//   f32 vertices[nv * STRIDE]   pos3 nrm3 uv2 part mat uvk ao flex pad, body frame (x fwd, y right, z down)
//   u32 indices[ni]             triangles; indices >= glassStart are the canopy glass (blended pass)
// header: { nv, ni, glassStart, bounds, parts: PartDef[], links: LinkDef[], source?, built? }
import { STRIDE, type JetMesh } from "./geometry.ts";

const MAGIC = 0x3154454a; // "JET1"

export function encodeJet(m: JetMesh, extra: Record<string, unknown> = {}): Uint8Array {
  const nv = m.vertices.length / STRIDE, ni = m.indices.length;
  const head = new TextEncoder().encode(JSON.stringify({ nv, ni, glassStart: m.glassStart, bounds: m.bounds, parts: m.parts, links: m.links, ...extra }));
  const hl = Math.ceil(head.length / 4) * 4;
  const out = new Uint8Array(8 + hl + m.vertices.byteLength + m.indices.byteLength);
  const dv = new DataView(out.buffer);
  dv.setUint32(0, MAGIC, true); dv.setUint32(4, hl, true);
  out.fill(0x20, 8, 8 + hl); out.set(head, 8);
  out.set(new Uint8Array(m.vertices.buffer, m.vertices.byteOffset, m.vertices.byteLength), 8 + hl);
  out.set(new Uint8Array(m.indices.buffer, m.indices.byteOffset, m.indices.byteLength), 8 + hl + m.vertices.byteLength);
  return out;
}

export function decodeJet(buf: ArrayBuffer): JetMesh & { header: Record<string, unknown> } {
  const dv = new DataView(buf);
  if (dv.getUint32(0, true) !== MAGIC) throw new Error("not a .jet file");
  const hl = dv.getUint32(4, true);
  const h = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 8, hl)));
  const o = 8 + hl;
  const vertices = new Float32Array(buf.slice(o, o + h.nv * STRIDE * 4));
  const indices = new Uint32Array(buf.slice(o + h.nv * STRIDE * 4, o + h.nv * STRIDE * 4 + h.ni * 4));
  return { vertices, indices, parts: h.parts, links: h.links, glassStart: h.glassStart, bounds: h.bounds, header: h };
}

/** fetch and decode a .jet (served from public/) */
export async function loadJet(url: string) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${url}: ${r.status}`);
  return decodeJet(await r.arrayBuffer());
}
