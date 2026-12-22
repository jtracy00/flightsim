// Region manifest (WORKPLAN.md 1.3): regions/<slug>/manifest.json, written by tools/region.py.
// The runtime loads a region purely from its manifest; tools/region.py verify checks the files against it.

/** The manifest format this runtime reads. tools/region.py verify compares against this line. */
export const REGION_FORMAT = 1;

export interface LayerSpec {
  dir: string;
  ext: string;
  levels?: number[];
  level?: number;
  /** per level ("L" -> "i_j" -> value) for pyramid layers, or "i_j" -> value / a list for one-level layers */
  tiles: Record<string, any> | string[];
  [k: string]: unknown;
}

export interface RegionManifest {
  format: number;
  slug: string;
  name: string;
  title: string;
  epsg: number;
  centre_utm: [number, number];
  lonlat: [number, number];
  root: number;
  cells: number;
  height_coding: string;
  colour_calibration: string;
  height_scale: number;
  height_offset: number;
  layers: { height: LayerSpec; colour: LayerSpec; mask?: LayerSpec; veg?: LayerSpec; buildings?: LayerSpec; roads?: LayerSpec };
  files_extra?: string[];
  sources: { name: string; url?: string; licence?: string; flown?: string[] }[];
  sealed?: boolean;
  /** set once the region is packed (tools/pack.py): tiles are read from pack.bin instead of single files */
  pack?: { version: number };
}

export const regionBase = (slug: string) => `/regions/${slug}`;

/** Fetch and check a region manifest; throws a readable error instead of failing later as black tiles. */
export async function loadManifest(slug: string): Promise<RegionManifest> {
  const url = `${regionBase(slug)}/manifest.json`;
  const r = await fetch(url);
  if (!r.ok) throw new Error(`region "${slug}": ${url} → HTTP ${r.status}. Build it (tools/webtiles.py …) or check the name.`);
  const m = (await r.json()) as RegionManifest;
  if (m.format !== REGION_FORMAT) throw new Error(`region "${slug}": manifest format ${m.format}, this sim reads format ${REGION_FORMAT}. Rebuild the region or update the sim.`);
  if (m.sealed === false) console.warn(`region "${slug}": manifest not sealed since its last build step (run tools/region.py seal ${slug})`);
  return m;
}
