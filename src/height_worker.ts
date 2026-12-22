// Height tiles for the terrain, decoded off the main thread (a unit takes ~40-70 ms).
import { Files } from "./pack.ts";
let files: Promise<Files>;
self.onmessage = async (e: MessageEvent) => {
  const m = e.data;
  if (m.type === "init") { files = Files.open(m.base, m.packed, m.cExt, 24); return; }
  try {
    const t = await (await files).heights(m.L, m.i, m.j);
    (self as unknown as Worker).postMessage({ id: m.id, heights: t?.heights ?? null, bytes: t?.bytes ?? 0 }, t ? [t.heights.buffer] : []);
  } catch (err) { (self as unknown as Worker).postMessage({ id: m.id, error: String(err) }); }
};
