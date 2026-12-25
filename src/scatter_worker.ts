// Forest scatter worker: turns one 640 m vegetation tile (tools/veg_tiles.py: canopy colour + forest density)
// and its height tile into tree instances (the trees.bin layout, 12 floats). Deterministic per tile, so a
// tile that leaves and comes back regrows the same trees; the thinned "far" set is a subset of the "near" one.
import { Files } from "./pack.ts";

export interface ScatterVariant { kind: string; form: string; height_m: number; crown_radius_m: number; cover_radius_m?: number; leaf_lum?: number; leaf_rgb?: number[]; open?: boolean }
export interface ScatterInit {
  type: "init"; base: string; packed: boolean; root: number; cells: number; heightScale: number; heightOffset: number;
  vegPx: number; ref: number[]; species?: ScatterVariant[];   // the whole library (variants may be only what this region draws): the species mean
  variants: ScatterVariant[]; tints: Record<string, number[]>; holes: number[][];
  treeTiles?: string[];   // level-9 tiles with lidar trees (tools/tree_detect.py, WORKPLAN 4.1)
  treeDir?: string;       // "t", or a detector variant's folder (t_a, t_c) for look-dev
  shrubTiles?: string[];  // level-9 tiles with an understory layer (u/, WORKPLAN 4.4)
  edges?: boolean;        // forest-edge treatment on (default)
  // forest_type.png (tools/rb/forest_type.py, LANDFIRE EVT): R 1 conifer 2 hardwood 3 mixed; G the national palette
  // index (tools/rb/veg_palettes.json): which needle-leaf forms the cell's conifers are drawn as
  ftype?: { half: number; px: number; conif?: string; palettes?: { conifer?: Record<string, number>; shrub?: Record<string, number>; tree?: Record<string, number> }[]; fallback?: Record<string, string[]> };
}
export interface ScatterJob { type: "gen"; key: string; i: number; j: number; far: boolean; cap: number; id: number }
export interface ScatterResult { type: "done"; id: number; data: Float32Array; count: number; box: Float32Array; ms?: number; cpu?: number }

const L = 10;
const HN = 259;
const GRID = 92;   // near grid per tile side: 640 / 92 = 6.96 m, about one canopy tree per crown in closed forest

let files: Promise<Files>;
let cfg: ScatterInit;
let kindLum: Record<string, number[]> | null = null;
/** per-channel gain that pulls a variant's leaf atlas colour 80 % of the way to the trees' mean colour (over
 *  distinct atlases; deciduous and evergreen share one mean, shrubs have their own). Brightness: the tulip poplar
 *  atlas is 40 % brighter than the rest; hue: from straight above the photo's crowns differ in R/G by 0.02 (SD at
 *  3 m), the species atlases by several times that. */
// trees.wgsl leafColour keeps 30 % of an atlas's own hue and takes the rest from LEAF_HUE x its luma: the gain must
// even out the colour that reaches the screen, not the atlas's (it pulled the olive ponderosa's red down for a hue
// the shader mostly drops, so its crowns drew greener than the eastern trees; 6B.0)
const LEAF_HUE = [0.72, 1.125, 0.56];
const shown = (c: number[]) => { const y = 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]; return c.map((v, k) => 0.7 * y * LEAF_HUE[k] + 0.3 * v); };
/** the dry-land plants, by form (tools/blender/trees desert species): never drawn outside a palette that names them */
const DRY_FORMS = ["creosote", "sagebrush", "greasewood", "paloverde", "mesquite"];
const dryForms = () => new Set([...DRY_FORMS, ...(cfg.ftype?.palettes ?? []).flatMap((p) => [...Object.keys(p?.shrub ?? {}), ...Object.keys(p?.tree ?? {})])]);
function speciesGain(V: ScatterVariant): number[] {
  const kindOf = (v: ScatterVariant) => (v.kind === "shrub" ? "shrub" : "tree");
  if (!kindLum) {
    const by: Record<string, Map<string, number[]>> = {};
    // dry-land forms (palette shrub / tree mixes) take their colour from the photo (dryTint): they stay out of the mean,
    // so adding desert species doesn't move the forest trees' colour elsewhere
    for (const v of cfg.species ?? cfg.variants) if (v.leaf_rgb && !v.form.startsWith("replaced_") && !dryForms().has(v.form)) (by[kindOf(v)] ??= new Map()).set(v.leaf_rgb.join(), shown(v.leaf_rgb));
    kindLum = Object.fromEntries(Object.entries(by).map(([k, s]) => {
      const l = [...s.values()];
      return [k, [0, 1, 2].map((c) => l.reduce((a, b) => a + b[c], 0) / l.length)];
    }));
  }
  const ref = kindLum[kindOf(V)];
  const own = V.leaf_rgb ? shown(V.leaf_rgb) : null;
  return [0, 1, 2].map((c) => (own && ref ? Math.min(1.25, Math.max(0.6, Math.pow(ref[c] / own[c], 0.8))) : 1));
}
const byForm: Record<string, number[]> = {};
// open-grown variants (crowns to the ground, tools/blender/trees "open" forms) for trees on a forest edge (4.4)
const openVars: Record<string, number[]> = { deciduous: [], evergreen: [] };
// open-grown variants by form: a western conifer on an edge stays its own species (the eastern lists are mixed)
const openByForm: Record<string, number[]> = {};
// western conifer segments split into SPLIT_COVER x (segment / crown area) trees: the segment radius carries the
// 1.15 interlock factor, and the drawn crowns overlap; calibrated on Boulder's 4.7 gap fraction at 400 m (6B.0)
const SPLIT_COVER = 1.6;
// hue of the western needle-leaf models relative to the eastern trees the tints were matched with (pax): their
// sunlit needles drew yellow-green where the Front Range photo's ponderosa crowns are grey-olive (lit crowns from
// straight above, linear: render R/G 0.71 B/G 0.29 against the photo's 0.78 / 0.54, Boulder 400 m; 6B.0). Region
// hue (regionTints) still comes on top, so a wetter region's fir stays greener.
const FORM_HUE: Record<string, number[]> = { ponderosa: [1.08, 1, 1.6], fir: [1.04, 1, 1.5],
  cedar: [0.86, 0.7, 1.15] };   // red cedar / juniper: dark, dull grey-green (it has no measured atlas; by eye against the pines)
// crown cover radius / height of the forest-grown models of each form (the species' own allometry, 6B.0)
const coverRatio: Record<string, number> = {};
// 8 directions for the edge test
const DIRS = Array.from({ length: 8 }, (_, k) => [Math.cos((k * Math.PI) / 4), Math.sin((k * Math.PI) / 4)]);

function hash(a: number, b: number, c: number) {
  let h = Math.imul(a ^ 0x9e3779b9, 0x85ebca6b) ^ Math.imul(b + 0x7f4a7c15, 0xc2b2ae35) ^ Math.imul(c + 0x165667b1, 0x27d4eb2f);
  h ^= h >>> 15; h = Math.imul(h, 0x2c1b3c6d); h ^= h >>> 12; h = Math.imul(h, 0x297a2d39); h ^= h >>> 15;
  return (h >>> 0) / 4294967296;
}
// smooth value noise over world metres (stands of pine, tall and short patches)
function vnoise(x: number, y: number, scale: number, seed: number) {
  const gx = x / scale, gy = y / scale, ix = Math.floor(gx), iy = Math.floor(gy);
  const fx = gx - ix, fy = gy - iy, sx = fx * fx * (3 - 2 * fx), sy = fy * fy * (3 - 2 * fy);
  const h = (a: number, b: number) => hash(a, b, seed);
  return (h(ix, iy) * (1 - sx) + h(ix + 1, iy) * sx) * (1 - sy) + (h(ix, iy + 1) * (1 - sx) + h(ix + 1, iy + 1) * sx) * sy;
}
const sstep = (a: number, b: number, x: number) => { const t = Math.min(1, Math.max(0, (x - a) / (b - a))); return t * t * (3 - 2 * t); };
const lin = (c: number) => { c /= 255; return c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4; };

async function pixels(path: string): Promise<Uint8ClampedArray> {
  const b = await (await files).bytes(path);
  if (!b) throw new Error(`no ${path}`);
  const bmp = await createImageBitmap(new Blob([b]), { colorSpaceConversion: "none", premultiplyAlpha: "none" });
  const c = new OffscreenCanvas(bmp.width, bmp.height);
  const g = c.getContext("2d", { willReadFrequently: true })!;
  g.drawImage(bmp, 0, 0);
  bmp.close();
  return g.getImageData(0, 0, c.width, c.height).data;
}
/** RGBA of an image as stored, not premultiplied: the colour tiles' alpha is water (0 on land), which a 2D canvas
 *  multiplies into RGB (black land). WebGL with premultiplication off returns the bytes. Row 0 = top. */
let rawGL: WebGL2RenderingContext | null = null;
async function pixelsRaw(L: number, i: number, j: number, layer: "c" | "m" = "c"): Promise<Uint8Array> {
  const bm = await (await files).bitmap(layer, L, i, j);
  if (!bm) throw new Error(`no ${layer} tile ${L}/${i}_${j}`);
  const gl = rawGL ??= new OffscreenCanvas(1, 1).getContext("webgl2", { premultipliedAlpha: false })!;
  const t = gl.createTexture(), fb = gl.createFramebuffer();
  gl.bindTexture(gl.TEXTURE_2D, t);
  gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, false);
  gl.pixelStorei(gl.UNPACK_COLORSPACE_CONVERSION_WEBGL, gl.NONE);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE, bm);
  gl.bindFramebuffer(gl.FRAMEBUFFER, fb);
  gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, t, 0);
  const d = new Uint8Array(bm.width * bm.height * 4);
  gl.readPixels(0, 0, bm.width, bm.height, gl.RGBA, gl.UNSIGNED_BYTE, d);
  gl.deleteFramebuffer(fb); gl.deleteTexture(t); bm.close();
  return d;
}
async function heights(i: number, j: number): Promise<Uint16Array | null> {
  return (await (await files).heights(L, i, j))?.heights ?? null;
}

interface Foot { minx: number; miny: number; maxx: number; maxy: number; rect?: number[]; ring?: number[] }
const footCache = new Map<string, Promise<Foot[]>>();
/** building footprints of a level-9 tile (tools/buildings_tiles.py), if that tile has any */
function footprints(i: number, j: number): Promise<Foot[]> {
  const k = `${i}_${j}`;
  if (!footCache.has(k)) {
    if (footCache.size > 64) footCache.delete(footCache.keys().next().value!);
    footCache.set(k, files.then((f) => f.json(`b/${k}.json`)).catch(() => null).then((d) => d ?? { b: [] }).then((d) =>
      (d.b as (number[] | { o: number[] })[]).map((r) => {
        if (!Array.isArray(r)) {     // record format v2 (tools/buildings_tiles.py): outer ring in "o"
          const q = r.o, xs = q.filter((_, n) => n % 2 === 0), ys = q.filter((_, n) => n % 2 === 1);
          return { minx: Math.min(...xs) - 2, miny: Math.min(...ys) - 2, maxx: Math.max(...xs) + 2, maxy: Math.max(...ys) + 2, ring: q };
        }
        const s = r.slice(8);
        if (s[0] === 0) {
          const [, cx, cy, hl, hw, a] = s, e = hl + hw + 2;
          return { minx: cx - e, miny: cy - e, maxx: cx + e, maxy: cy + e, rect: [cx, cy, hl, hw, Math.cos(a), Math.sin(a)] };
        }
        const q = s.slice(1), xs = q.filter((_, n) => n % 2 === 0), ys = q.filter((_, n) => n % 2 === 1);
        return { minx: Math.min(...xs) - 2, miny: Math.min(...ys) - 2, maxx: Math.max(...xs) + 2, maxy: Math.max(...ys) + 2, ring: q };
      })));
  }
  return footCache.get(k)!;
}

/** TIGER roads of a level-9 tile (r/, tools/rb roads stage): segments (ax, ay, bx, by, half width) on a 16 m grid */
/** fitted: segments below this index are fitted city streets (their width is measured, not nominal) */
interface Roads { seg: number[]; grid: Map<number, number[]>; fitted: number }
const roadCache = new Map<string, Promise<Roads>>();
function roads(i: number, j: number): Promise<Roads> {
  const k = `${i}_${j}`;
  if (!roadCache.has(k)) {
    if (roadCache.size > 64) roadCache.delete(roadCache.keys().next().value!);
    roadCache.set(k, files.then((f) => f.json(`r/${k}.json`)).catch(() => null).then((d) => d ?? { r: [] }).then((d) => {
      const out: Roads = { seg: [], grid: new Map(), fitted: Infinity };
      // city blocks fitted between the building lines (tools/rb/streets.py) come first; TIGER's own line of the same
      // street, a few metres off and of a nominal width, is left out where a fitted one covers it
      const street = (d.s ?? []) as number[][];
      const nStreet = street.reduce((a, q) => a + Math.max(0, q.length / 2 - 2), 0);
      const onStreet = (x: number, y: number) => (out.grid.get(Math.floor(x / 16) * 100003 + Math.floor(y / 16)) ?? []).some((id) => {
        if (id >= out.fitted) return false;
        const o = id * 5, ex = out.seg[o + 2] - out.seg[o], ey = out.seg[o + 3] - out.seg[o + 1];
        const t = Math.max(0, Math.min(1, ((x - out.seg[o]) * ex + (y - out.seg[o + 1]) * ey) / Math.max(ex * ex + ey * ey, 1e-6)));
        return Math.hypot(x - out.seg[o] - ex * t, y - out.seg[o + 1] - ey * t) < out.seg[o + 4] + 3;
      });
      let n = 0;
      for (const rr of [...street.map((q) => [0, 2 * q[0], ...q.slice(2)]), ...(d.r as number[][])]) {
        const hw = rr[1] / 2;
        for (let q = 2; q + 3 < rr.length; q += 2) {
          const id = out.seg.length / 5, ax = rr[q], ay = rr[q + 1], bx = rr[q + 2], by = rr[q + 3];
          if (n++ >= nStreet) { out.fitted = Math.min(out.fitted, id); if (onStreet((ax + bx) / 2, (ay + by) / 2)) continue; }
          out.seg.push(ax, ay, bx, by, hw);
          const e = hw + 1;
          for (let gi = Math.floor((Math.min(ax, bx) - e) / 16); gi <= Math.floor((Math.max(ax, bx) + e) / 16); gi++)
            for (let gj = Math.floor((Math.min(ay, by) - e) / 16); gj <= Math.floor((Math.max(ay, by) + e) / 16); gj++) {
              const key = gi * 100003 + gj; let l = out.grid.get(key); if (!l) out.grid.set(key, (l = [])); l.push(id);
            }
        }
      }
      return out;
    }));
  }
  return roadCache.get(k)!;
}
/** A lidar tree is placed under its crown's middle, which for a street tree is often over the roadway: move a
 *  trunk that lands on a road to 1.2 m past the nearest edge (the curb strip). Farther than 8 m is left alone
 *  (a tree on a median the road width includes). WORKPLAN 5B.6 loose ends. */
function curb(R: Roads, x: number, y: number): [number, number] {
  const l = R.grid.get(Math.floor(x / 16) * 100003 + Math.floor(y / 16));
  if (!l) return [x, y];
  let bx = x, by = y, best = Infinity;
  for (const id of l) {
    const o = id * 5, ax = R.seg[o], ay = R.seg[o + 1], ex = R.seg[o + 2] - ax, ey = R.seg[o + 3] - ay, hw = R.seg[o + 4];
    const L2 = ex * ex + ey * ey;
    if (L2 < 1e-6) continue;
    const t = Math.max(0, Math.min(1, ((x - ax) * ex + (y - ay) * ey) / L2));
    const px = ax + ex * t, py = ay + ey * t, dx = x - px, dy = y - py, d = Math.hypot(dx, dy);
    if (d >= hw) continue;
    const move = hw + 1.2 - d;
    if ((move > 8 && id >= R.fitted) || move >= best) continue;
    // away from the centreline (perpendicular; a trunk right on it goes to the left side)
    let nx = dx, ny = dy;
    if (d < 1e-3) { const L = Math.sqrt(L2); nx = -ey / L; ny = ex / L; } else { nx /= d; ny /= d; }
    best = move; bx = px + nx * (hw + 1.2); by = py + ny * (hw + 1.2);
  }
  return [bx, by];
}

/** On a roadway, or on the sidewalk of a fitted city street: what the lidar found there knee-high is cars and stalls, and no
 *  hedge or sapling grows there (Phase 20). TIGER's lines lie a few metres off, so only their middle counts. */
function paved(R: Roads, x: number, y: number): boolean {
  for (const id of R.grid.get(Math.floor(x / 16) * 100003 + Math.floor(y / 16)) ?? []) {
    const o = id * 5, ax = R.seg[o], ay = R.seg[o + 1], ex = R.seg[o + 2] - ax, ey = R.seg[o + 3] - ay, hw = R.seg[o + 4];
    const t = Math.max(0, Math.min(1, ((x - ax) * ex + (y - ay) * ey) / Math.max(ex * ex + ey * ey, 1e-6)));
    if (Math.hypot(x - ax - ex * t, y - ay - ey * t) < (id < R.fitted ? hw + 0.9 : hw * 0.7)) return true;
  }
  return false;
}

/** ax: crown aspect E-W over N-S as a horizontal stretch (sqrt(rx / ry), clamped), 1 for a round crown */
interface LidarTree { x: number; y: number; h: number; r: number; ax: number; split?: boolean }
const treeCache = new Map<string, Promise<LidarTree[]>>();
let treeSet: Set<string> | null = null;
let shrubSet: Set<string> | null = null;
/** detected trees of a level-9 tile, world metres (record layout in tools/tree_detect.py) */
function lidarTrees(i9: number, j9: number, dir = cfg.treeDir ?? "t"): Promise<LidarTree[]> {
  const k = `${dir}/${i9}_${j9}`;
  if (!treeCache.has(k)) {
    if (treeCache.size > 24) treeCache.delete(treeCache.keys().next().value!);
    const S9 = cfg.root / 512, ox = -cfg.root / 2 + i9 * S9, oy = -cfg.root / 2 + j9 * S9;
    treeCache.set(k, files.then((f) => f.bytes(`${dir}/${i9}_${j9}.bin`)).then((b) => b ?? new ArrayBuffer(4)).then((b) => {
      const v = new DataView(b), n = v.getUint32(0, true), out: LidarTree[] = new Array(n);
      // crown radius: the mean of the segment's N/E/S/W extents x 1.15, not its equal-area radius. Discs of equal
      // area centred on the tops left a third of the lidar's canopy open (4.2, tools/canopy_check.py); real crowns
      // are ragged and interlock. Understory records (u/) keep their own radius.
      // 4.8: the crown is drawn as the ellipse of its extents, centred on the segment rather than on the top
      // (crowns lean into gaps; tops sit off-centre), so neighbours interlock instead of standing as round discs.
      // The shift is at most half the radius: the trunk moves with it.
      const ext = dir !== "u";
      for (let t = 0, o = 4; t < n; t++, o += 10) {
        let x = ox + v.getUint16(o, true) / 50, y = oy + v.getUint16(o + 2, true) / 50, r: number, ax = 1;
        if (ext) {
          const nN = v.getUint8(o + 6) / 10, nE = v.getUint8(o + 7) / 10, nS = v.getUint8(o + 8) / 10, nW = v.getUint8(o + 9) / 10;
          r = 1.15 * (nN + nE + nS + nW) / 4;
          const rx = (nE + nW) / 2, ry = (nN + nS) / 2;
          if (rx > 0.2 && ry > 0.2) ax = Math.min(1.35, Math.max(1 / 1.35, Math.sqrt(rx / ry)));
          const dx = (nE - nW) / 2, dy = (nN - nS) / 2, dl = Math.hypot(dx, dy), lim = 0.5 * r / 1.15;
          const k = dl > lim ? lim / dl : 1;
          x += dx * k; y += dy * k;
        } else r = v.getUint8(o + 5) / 10;
        out[t] = { x, y, h: v.getUint8(o + 4) / 4, r, ax };
      }
      return out;
    }).catch(() => []));
  }
  return treeCache.get(k)!;
}

/** Bounds of a slot's instances (x, y, z base), padded by the widest crown (20 m) and the tallest tree (55 m). */
function boxOf(a: Float32Array): Float32Array {
  const b = new Float32Array([Infinity, Infinity, Infinity, -Infinity, -Infinity, -Infinity]);
  for (let k = 0; k < a.length; k += 12) {
    const x = a[k], y = a[k + 1], z = a[k + 2];
    if (x < b[0]) b[0] = x; if (y < b[1]) b[1] = y; if (z < b[2]) b[2] = z;
    if (x > b[3]) b[3] = x; if (y > b[4]) b[4] = y; if (z > b[5]) b[5] = z;
  }
  b[0] -= 20; b[1] -= 20; b[2] -= 5; b[3] += 20; b[4] += 20; b[5] += 55;
  return b;
}

let cpuMs = 0;
async function gen(job: ScatterJob): Promise<ScatterResult> {
  const S = cfg.root / 2 ** L, half = cfg.root / 2;
  const x0 = -half + job.i * S, y1 = -half + (job.j + 1) * S;
  treeSet ??= new Set(cfg.treeTiles ?? []);
  const lidar = treeSet.has(`${job.i >> 1}_${job.j >> 1}`);
  const [veg, hts, blds, found, rds] = await Promise.all([pixels(`v/${L}/${job.key}.webp`).catch(() => new Uint8ClampedArray(cfg.vegPx * cfg.vegPx * 4)), heights(job.i, job.j),
    footprints(job.i >> 1, job.j >> 1), lidar ? lidarTrees(job.i >> 1, job.j >> 1) : Promise.resolve([]), roads(job.i >> 1, job.j >> 1)]);
  // canopy occupancy (crown discs at 2 m) over this tile plus a 30 m margin, from this and the neighbouring
  // lidar tiles: a tree with open ground beside it stands on a forest edge (4.4)
  const OG = 2, OM = 30, ON = Math.ceil((S + 2 * OM) / OG);
  let occ: Uint8Array | null = null;
  if (lidar) {
    occ = new Uint8Array(ON * ON);
    const i9 = job.i >> 1, j9 = job.j >> 1, near: Promise<LidarTree[]>[] = [];
    // this tile is a quarter of its level-9 tile: the margin only reaches the neighbours on its own side (3, not 8)
    const si = (job.i & 1) * 2 - 1, sj = (job.j & 1) * 2 - 1;
    for (const dj of [0, sj]) for (const di of [0, si]) {
      if (di === 0 && dj === 0) near.push(Promise.resolve(found));
      else if (treeSet.has(`${i9 + di}_${j9 + dj}`)) near.push(lidarTrees(i9 + di, j9 + dj));
    }
    for (const ts of await Promise.all(near)) for (const t of ts) {
      const cx = (t.x - (x0 - OM)) / OG, cy = (y1 + OM - t.y) / OG, rr = Math.max(1, t.r / OG);
      if (cx < -rr || cy < -rr || cx > ON + rr || cy > ON + rr) continue;
      for (let r = Math.max(0, Math.floor(cy - rr)); r <= Math.min(ON - 1, Math.ceil(cy + rr)); r++)
        for (let c = Math.max(0, Math.floor(cx - rr)); c <= Math.min(ON - 1, Math.ceil(cx + rr)); c++)
          if ((c - cx) ** 2 + (r - cy) ** 2 <= rr * rr) occ[r * ON + c] = 1;
    }
  }
  const tc = performance.now();
  const canopyAt = (x: number, y: number) => {
    const c = Math.floor((x - (x0 - OM)) / OG), r = Math.floor((y1 + OM - y) / OG);
    return c < 0 || r < 0 || c >= ON || r >= ON ? 1 : occ![r * ON + c];
  };
  /** outward unit vector if open ground lies beside this crown (two neighbouring directions open at r + 4 and
   *  r + 10 m), else null */
  const edgeOut = (t: LidarTree): number[] | null => {
    let ox = 0, oy = 0, nOpen = 0, run = 0, best = 0, open = 0;
    const r4 = t.r + 4, r10 = t.r + 10;
    for (let k = 0; k < 8; k++) {
      const dx = DIRS[k][0], dy = DIRS[k][1];
      if (canopyAt(t.x + dx * r4, t.y + dy * r4) || canopyAt(t.x + dx * r10, t.y + dy * r10)) continue;
      open |= 1 << k; ox += dx; oy += dy; nOpen++;
    }
    if (nOpen < 2) return null;
    for (let k = 0; k < 16; k++) { run = (open >> (k & 7)) & 1 ? run + 1 : 0; best = Math.max(best, Math.min(run, 8)); }
    if (best < 2) return null;
    const L = Math.hypot(ox, oy);
    return L < 1e-3 ? null : [ox / L, oy / L, nOpen];
  };
  // no tree grows through a roof (lidar building footprints, 1.5 m clearance)
  // (footprints on a 32 m grid: a town tile tested every tree against every building of the level-9 tile)
  const bins = new Map<number, Foot[]>();
  for (const b of blds) {
    if (b.maxx < x0 - 40 || b.minx > x0 + S + 40 || b.maxy < y1 - S - 40 || b.miny > y1 + 40) continue;
    for (let gi = Math.floor(b.minx / 32); gi <= Math.floor(b.maxx / 32); gi++) for (let gj = Math.floor(b.miny / 32); gj <= Math.floor(b.maxy / 32); gj++) {
      const k = gi * 100003 + gj, l = bins.get(k);
      if (l) l.push(b); else bins.set(k, [b]);
    }
  }
  const onRoof = (x: number, y: number) => {
    for (const b of bins.get(Math.floor(x / 32) * 100003 + Math.floor(y / 32)) ?? []) {
      if (x < b.minx || x > b.maxx || y < b.miny || y > b.maxy) continue;
      if (b.rect) {
        const dx = x - b.rect[0], dy = y - b.rect[1];
        const s = dx * b.rect[4] + dy * b.rect[5], t = -dx * b.rect[5] + dy * b.rect[4];
        if (Math.abs(s) < b.rect[2] + 1.5 && Math.abs(t) < b.rect[3] + 1.5) return true;
      } else if (b.ring) {
        let inside = false;
        const r = b.ring;
        for (let k = 0, m = r.length - 2; k < r.length; m = k, k += 2) {
          if ((r[k + 1] > y) !== (r[m + 1] > y) && x < ((r[m] - r[k]) * (y - r[k + 1])) / (r[m + 1] - r[k + 1]) + r[k]) inside = !inside;
        }
        if (inside) return true;
      }
    }
    return false;
  };
  const N = cfg.vegPx, px = S / N, hs = S / cfg.cells;
  let photo: ((x: number, y: number) => number[]) | null | undefined;   // dry-land plants' photo colour, loaded on first use
  const out_ = new Float32Array(job.cap * 12);
  let n = 0;
  const dens = (x: number, y: number) => {   // bilinear forest density
    const cx = Math.min(N - 1.001, Math.max(0, (x - x0) / px - 0.5)), cy = Math.min(N - 1.001, Math.max(0, (y1 - y) / px - 0.5));
    const c0 = Math.floor(cx), r0 = Math.floor(cy), fx = cx - c0, fy = cy - r0;
    const a = (c: number, r: number) => veg[(r * N + c) * 4 + 3] / 255;
    return (a(c0, r0) * (1 - fx) + a(c0 + 1, r0) * fx) * (1 - fy) + (a(c0, r0 + 1) * (1 - fx) + a(c0 + 1, r0 + 1) * fx) * fy;
  };
  const ground = (x: number, y: number) => {
    if (!hts) return 0;
    const cx = (x - x0) / hs + 1, ry = (y1 - y) / hs + 1;
    const c0 = Math.min(HN - 2, Math.max(0, Math.floor(cx))), r0 = Math.min(HN - 2, Math.max(0, Math.floor(ry)));
    const fx = cx - c0, fy = ry - r0;
    const g = (c: number, r: number) => (hts[r * HN + c] - cfg.heightOffset) * cfg.heightScale;
    return (g(c0, r0) * (1 - fx) + g(c0 + 1, r0) * fx) * (1 - fy) + (g(c0, r0 + 1) * (1 - fx) + g(c0 + 1, r0 + 1) * fx) * fy;
  };
  const ref = cfg.ref, refLum = 0.2126 * ref[0] + 0.7152 * ref[1] + 0.0722 * ref[2];
  const cell = S / GRID;
  const step = job.far ? 2 : 1;
  // lidar trees (4.1): every tree stands on a crown found in the lidar, with its measured height and crown;
  // otherwise (no lidar, 4.6) a jittered grid thinned by the forest mask
  let found2 = found.filter((t) => t.x >= x0 && t.x < x0 + S && t.y > y1 - S && t.y <= y1);
  // a wood in the lidar where the photo shows no tree at all: felled and built on since (pax's shopping centre stood
  // in its own cleared forest). Closed canopy over 40 m and next to no forest in the photo there; lone street and
  // car park trees are no wood and stay. Conifer stands stay too: the photo's mask loses them in their own shade.
  // (and only within 100 m of a road or a building: on Boulder's slopes a wood the photo mask misses is still a wood)
  // And the photo must show what stands there now: asphalt and concrete over more than 60 % of it. The mask also misses
  // sunlit park trees (Ellis and Liberty Island lost theirs); under those it says grass.
  const builtNear = (x: number, y: number) => {
    for (let b = -100; b <= 100; b += 7) for (let a = -100; a <= 100; a += 7) if (paved(rds, x + a, y + b) || onRoof(x + a, y + b)) return true;
    return false;
  };
  if (occ) {
    const c40 = 20, M = Math.ceil(S / 10), cut = new Uint8Array(M * M);
    let any = false;
    const maybe: [number, number, number][] = [];
    for (let r = 0; r < M; r++) for (let c = 0; c < M; c++) {
      const x = x0 + c * 10 + 5, y = y1 - r * 10 - 5;
      let o = 0, f = 0;
      for (let b = -c40 + 4; b < c40; b += 8) for (let a = -c40 + 4; a < c40; a += 8) {
        o += canopyAt(x + a, y + b) ? 1 : 0;
        f += dens(Math.min(x0 + S - 1, Math.max(x0 + 1, x + a)), Math.min(y1 - 1, Math.max(y1 - S + 1, y + b)));
      }
      if (o > 12 && f < 0.08 * 25 && forestType(x, y) !== 1 && builtNear(x, y)) maybe.push([r * M + c, x, y]);
    }
    const mat = maybe.length ? await pixelsRaw(L, job.i, job.j, "m").catch(() => null) : null;
    if (mat) {
      const MN = Math.sqrt(mat.length / 4), mpx = S / MN, at = (v: number) => Math.min(MN - 1, Math.max(0, Math.floor(v / mpx)));
      for (const [k, x, y] of maybe) {
        let hard = 0;
        for (let b = -c40 + 4; b < c40; b += 8) for (let a = -c40 + 4; a < c40; a += 8) {
          const o = (at(y1 - y - b) * MN + at(x + a - x0)) * 4;
          hard += mat[o] + mat[o + 1];
        }
        if (hard > 0.6 * 255 * 25) { cut[k] = 1; any = true; }
      }
    }
    if (any) found2 = found2.filter((t) => {
      const c = Math.floor((t.x - x0) / 10), r = Math.floor((y1 - t.y) / 10);
      for (let b = -1; b <= 1; b++) for (let a = -1; a <= 1; a++) if (cut[Math.min(M - 1, Math.max(0, r + b)) * M + Math.min(M - 1, Math.max(0, c + a))]) return false;
      return true;
    });
  }
  // western conifer stands (6B.0): a watershed segment of the CHM covers the whole flank region between tops, and in
  // a dense stand of narrow cones one segment often holds several trees whose tops the detector merged (Boulder:
  // segment radius median 3.0 m, a quarter over 5.8 m, for 14 m ponderosa with ~2.3 m crowns; the photo's crowns
  // measure 1.8 m from above). In the closed stand each crown takes its species' crown-to-height ratio (the models'
  // own), and a segment wider than 1.4 crowns becomes as many trees as keep its cover. A lone wide crown (thin
  // forest, an edge, a meadow) stays as measured: it is open-grown.
  // (far tiles keep the segments whole: a quarter of the trees at 2-4 km, where crowns are a few pixels)
  if (lidar && ftGrid && !job.far) {
    const outT: LidarTree[] = [];
    for (const t of found2) {
      const gx = Math.round(t.x * 50), gy = Math.round(t.y * 50);
      const wf = forestType(t.x, t.y) === 1 && t.h >= 7 ? westForm(t.x, t.y, hash(gx, gy, 31)) : null;
      // lone: open ground on six or more of eight sides in the lidar's own canopy (the photo's forest mask calls a
      // shadowed conifer stand thin, so it can't tell)
      const eo = occ ? edgeOut(t) : null;
      if (!wf || (eo && eo[2] >= 6)) { outT.push(t); continue; }
      // drawn at 0.75 of the model's crown-to-height ratio: a dense Front Range stand is a mosaic of narrow crowns
      // (photo: 1.8 m from above; the lidar found 156 trees/ha where such stands hold several hundred)
      const nat = 0.75 * t.h * (coverRatio[wf] ?? 0.16) * (0.85 + 0.3 * hash(gx, gy, 33));
      if (t.r <= nat) { outT.push(t); continue; }
      const k = Math.min(16, Math.max(1, Math.round(SPLIT_COVER * (t.r / nat) ** 2)));
      outT.push({ ...t, r: nat, ax: 1, split: true });
      for (let m = 1; m < k; m++) {
        // sunflower layout over the segment: crowns tile it evenly instead of piling up and leaving holes that
        // read as gaps from above (random spots left the photo's closed canopy 17 points darker, b3)
        const a = 2.39996 * m + 2 * Math.PI * hash(gx, gy, 34), d = t.r * 0.92 * Math.sqrt((m + 0.25 * hash(gx, gy, 44 + m)) / k);
        const x = t.x + Math.cos(a) * d, y = t.y + Math.sin(a) * d;
        if (x < x0 || x >= x0 + S || y <= y1 - S || y > y1) continue;
        const h = t.h * (0.7 + 0.28 * hash(gx, gy, 54 + m));
        outT.push({ x, y, h, r: 0.75 * h * (coverRatio[wf] ?? 0.16) * (0.85 + 0.3 * hash(gx, gy, 64 + m)), ax: 1, split: true });
      }
    }
    found2 = outT;
    // crowns in a stand space themselves out (competition): split crowns placed segment by segment overlapped their
    // neighbours at random, and 1,200 trees/ha with crowns summing to 1.1x the ground covered only 64 % of it from
    // above where the photo's stand covers 81 % (6B.0). A few passes push overlapping crowns apart, each move kept
    // inside the lidar's canopy and the tile
    // (typed arrays and a counting sort into 4 m cells: a dense tile holds 20,000 trees)
    const CG = 4, cn = Math.ceil(S / CG) + 1, m = found2.length;
    const X = new Float64Array(m), Y = new Float64Array(m), Rr = new Float64Array(m), Sp = new Uint8Array(m);
    found2.forEach((t, k) => { X[k] = t.x; Y[k] = t.y; Rr[k] = t.r; Sp[k] = t.split ? 1 : 0; });
    const cellOf = new Int32Array(m), at = new Int32Array(cn * cn + 1), ids = new Int32Array(m), MX = new Float64Array(m), MY = new Float64Array(m);
    for (let it = 0; it < 4; it++) {
      at.fill(0);
      for (let k = 0; k < m; k++) at[(cellOf[k] = Math.floor((X[k] - x0) / CG) + Math.floor((y1 - Y[k]) / CG) * cn) + 1]++;
      for (let c = 0; c < cn * cn; c++) at[c + 1] += at[c];
      const fill = at.slice();
      for (let k = 0; k < m; k++) ids[fill[cellOf[k]]++] = k;
      for (let k = 0; k < m; k++) {
        MX[k] = MY[k] = 0;
        if (!Sp[k]) continue;
        const c0 = cellOf[k] % cn, r0 = Math.floor(cellOf[k] / cn);
        for (let rr = Math.max(0, r0 - 1); rr <= Math.min(cn - 1, r0 + 1); rr++) for (let cc = Math.max(0, c0 - 1); cc <= Math.min(cn - 1, c0 + 1); cc++) {
          for (let q = at[cc + rr * cn], z = at[cc + rr * cn + 1]; q < z; q++) {
            const j = ids[q];
            if (j === k) continue;
            const dx = X[k] - X[j], dy = Y[k] - Y[j], want = Rr[k] + Rr[j], d2 = dx * dx + dy * dy;
            if (d2 >= want * want) continue;
            const dd = Math.sqrt(d2), push = (want - dd) * (Sp[j] ? 0.5 : 1) * 0.5;
            MX[k] += (dd > 1e-3 ? dx / dd : Math.cos(k)) * push; MY[k] += (dd > 1e-3 ? dy / dd : Math.sin(k)) * push;
          }
        }
      }
      for (let k = 0; k < m; k++) {
        if (!Sp[k]) continue;
        const l = Math.sqrt(MX[k] * MX[k] + MY[k] * MY[k]), cap = Math.min(1, (0.5 * Rr[k]) / Math.max(l, 1e-6));
        const nx = X[k] + MX[k] * cap, ny = Y[k] + MY[k] * cap;
        if (nx < x0 || nx >= x0 + S || ny <= y1 - S || ny > y1 || (occ && !canopyAt(nx, ny))) continue;
        X[k] = nx; Y[k] = ny;
      }
    }
    found2.forEach((t, k) => { if (t.split) { t.x = X[k]; t.y = Y[k]; } });
  }
  // a tile over its cap loses the trees drawn last: in hash order that thins it evenly, in the lidar's file order
  // it cut a 60 m bare patch out of one corner of a dense Boulder stand (34,436 trees against 33,856)
  if (lidar && found2.length > job.cap * 0.5) {
    const key = (t: LidarTree) => hash(Math.round(t.x * 50), Math.round(t.y * 50), 5);
    found2 = found2.map((t) => [key(t), t] as const).sort((a, b) => a[0] - b[0]).map((e) => e[1]);
  }
  // lidar voids under forest (6B.0): on steep slopes under a closed canopy the lidar's ground classification can
  // follow the crowns, and its height-above-ground comes out ~0 there (Boulder -1170,-460: nDSM median 0.2 m on a
  // 50-degree slope the 2023 photo shows as dense pine). Where the photo is dense forest and the lidar canopy is
  // empty for 6 m around, the grid trees of the no-lidar path (4.6) fill in
  const fill: number[] = [];
  if (lidar && occ) {
    const G = GRID / step;
    for (let gq = 0; gq < G * G; gq++) {
      const gi = (gq % G) * step, gj = Math.floor(gq / G) * step;
      const cx = x0 + (gi + 0.5) * cell, cy = y1 - (gj + 0.5) * cell;
      if (dens(cx, cy) < 0.6) continue;
      // (such a void needs a slope: dark green water passes for forest in the photo, 19.9)
      const zz = [ground(cx + 8, cy), ground(cx - 8, cy), ground(cx, cy + 8), ground(cx, cy - 8)];
      if (Math.max(...zz) - Math.min(...zz) < 0.8) continue;
      if (canopyAt(cx, cy) || canopyAt(cx + 6, cy) || canopyAt(cx - 6, cy) || canopyAt(cx, cy + 6) || canopyAt(cx, cy - 6)) continue;
      fill.push(gq);
    }
  }
  const count = lidar ? found2.length + fill.length : (GRID / step) * (GRID / step);
  grid: for (let q = 0; q < count; q++) {
    let x: number, y: number, gx: number, gy: number, lt: LidarTree | null = null;
    // fill trees first: a tile over its cap thins the (hash-ordered) lidar trees evenly instead
    if (lidar && q >= fill.length) {
      lt = found2[q - fill.length];
      x = lt.x; y = lt.y; gx = Math.round(x * 50); gy = Math.round(y * 50);   // per-tree hashes, stable across tiles
      const m = curb(rds, x, y);
      const near = [m[0] + (x - m[0]) * 0.18, m[1] + (y - m[1]) * 0.18];
      if (!onRoof(m[0], m[1])) { x = m[0]; y = m[1]; } else if (!onRoof(near[0], near[1])) [x, y] = near;   // not into a building beside a narrow street
      if (job.far && hash(gx, gy, 3) > 0.3 && lt.h < 22) continue;          // far: tall trees and a third of the rest
    } else {
      const gq = lidar ? fill[q] : q;
      const gi = (gq % (GRID / step)) * step, gj = Math.floor(gq / (GRID / step)) * step;
      gx = job.i * GRID + gi; gy = job.j * GRID + gj;   // global grid index: hashes match across tiles
      x = x0 + (gi + 0.1 + 0.8 * hash(gx, gy, 1)) * cell;
      y = y1 - (gj + 0.1 + 0.8 * hash(gx, gy, 2)) * cell;
    }
    let hole = onRoof(x, y);
    for (const r of cfg.holes) if (x > r[0] && x < r[2] && y > r[1] && y < r[3]) { hole = true; break; }
    if (hole) continue;
    const d = dens(x, y);
    if (!lt && hash(gx, gy, 3) > sstep(0.22, 0.7, d)) continue;
    // canopy colour under the tree (dehazed, linear)
    const c = Math.min(N - 1, Math.max(0, Math.floor((x - x0) / px))), r = Math.min(N - 1, Math.max(0, Math.floor((y1 - y) / px)));
    const o = (r * N + c) * 4;
    const t = [lin(veg[o]), lin(veg[o + 1]), lin(veg[o + 2])];
    const lum = 0.2126 * t[0] + 0.7152 * t[1] + 0.0722 * t[2];
    const dark = lum / refLum;
    // open ground within ~12 m: this tree stands at a forest edge (road, field, yard)
    const rim = 1 - sstep(0.15, 0.5, Math.min(dens(x + 12, y), dens(x - 12, y), dens(x, y + 12), dens(x, y - 12)));
    // species: dark, blue-green canopy in pine-leaning stands reads as loblolly/Virginia pine
    const stand = vnoise(x, y, 180, 11);
    // LANDFIRE says conifer here (Boulder's ponderosa / Douglas fir): needle-leaf whatever the colour; elsewhere the
    // colour rule, which compares with the region's own forest and so only finds the minority type (pax pines)
    const ft = forestType(x, y);
    const pPine = ft === 1 ? 0.95 : sstep(1.0, 0.62, dark) * sstep(0.25, 0.65, stand) * 0.9 + 0.04;
    const edge = 1 - sstep(0.45, 0.85, d);       // 0 deep in the forest, 1 at a thin edge or a lone tree
    const u = hash(gx, gy, 4);
    let form: string;
    const out = lt && occ && cfg.edges !== false ? edgeOut(lt) : null;
    if (lt) {
      // from the measured tree: low ones are saplings, isolated wide crowns open-grown, narrow ones tall
      const slender = lt.h / Math.max(lt.r, 0.5);
      if (lt.h < 7) form = "sapling";
      else if (u < pPine) form = "pine";
      else if (edge > 0.5 && d < 0.5) form = hash(gx, gy, 23) < 0.3 && byForm.cedar ? "cedar" : "open";
      else if (slender > 5.5) form = "tall";
      else form = hash(gx, gy, 7) < 0.45 ? "broad" : "round";
    } else if (u < pPine) form = "pine";
    else if (edge > 0.5 && d < 0.5 && hash(gx, gy, 5) < 0.55) form = hash(gx, gy, 23) < 0.3 && byForm.cedar ? "cedar" : "open";
    else if (rim > 0.4 && hash(gx, gy, 24) < 0.12 && byForm.cedar) form = "cedar";
    else if (edge > 0.25 && hash(gx, gy, 6) < 0.3 * edge) form = "sapling";
    else { const w = hash(gx, gy, 7); form = w < 0.3 ? "broad" : w < 0.45 ? "tall" : "round"; }
    // conifer stands of the West are cones (ponderosa, Douglas fir), not the flat-topped loblolly the pine models are
    if (cfg.ftype?.conif && ft === 1 && form === "pine" && byForm[cfg.ftype.conif]) form = cfg.ftype.conif;
    else if (form === "pine" && (ft === 1 || ft === 3)) form = conifForm(paletteAt(x, y), hash(gx, gy, 31)) ?? form;
    // a western conifer stand (LANDFIRE conifer, palette ponderosa / Douglas fir): every canopy tree is the palette's
    // conifer; the eastern edge rules (open-grown hardwoods, cedars, tall poplars) don't apply there
    // outside the stand (grassland, shrub or town cells) a lone tree is that conifer as often as the treed cells around
    // are conifer; there the eastern rules put red cedars and maples on the Front Range's ponderosa slopes
    const west = ft === 1 ? westForm(x, y, hash(gx, gy, 31)) : ft !== 2 ? westNear(x, y, hash(gx, gy, 33), hash(gx, gy, 31)) : null;
    if (west && form !== "sapling") form = west;
    // dry land (desert scrub, chaparral): the lidar's trees are the palette's (palo verde, mesquite), open-grown as built
    const dry = lt && ft !== 1 ? dryForm(paletteAt(x, y), "tree", hash(gx, gy, 32)) : null;
    if (dry) form = dry;
    // shrubland whose palette has no trees (salt desert): a tall lidar blob is a pole, a sign or a rig, not a red maple
    else if (lt && ft === 0 && dryForm(paletteAt(x, y), "shrub", 0)) continue;
    const needle = form === "pine" || form === "ponderosa" || form === "fir";
    let list = byForm[form] ?? byForm.round;
    // a forest-edge tree gets the open-grown form of its kind: branches low on the lit side, no bare bole
    if (out && lt!.h >= 7 && !west && !dry) {
      const ol = openByForm[form]?.length ? openByForm[form] : openVars[needle ? "evergreen" : "deciduous"];
      if (ol.length) list = ol;
    }
    // height: stand-scale variation, shorter at edges; crown radius sized to close the canopy at this spacing
    const tallness = vnoise(x, y, 260, 21);
    const nz = hash(gx, gy, 9) - 0.5;
    let H: number, R: number;
    if (needle) { H = 15 + 10 * tallness + 4 * nz; R = (form === "pine" ? 3.4 : 2.8) + 0.8 * nz; }
    else if (form === "cedar") { H = 6 + 6 * hash(gx, gy, 10); R = 1.6 + 0.8 * hash(gx, gy, 11); }
    else if (form === "sapling") { H = 5 + 3 * hash(gx, gy, 10); R = 2.2 + 0.6 * nz; }
    else if (form === "open") { H = 9 + 6 * tallness + 3 * nz; R = 4.5 + 2.0 * hash(gx, gy, 10); }
    else { H = 13 + 11 * tallness + 4 * nz; R = 4.8 + 1.0 * nz; }
    if (lt) { H = lt.h; R = lt.r; }
    else H *= 0.7 + 0.3 * sstep(0.3, 0.8, d);
    const R0 = R;                       // (the near and the far copy of a tree must be the same model)
    if (job.far) R *= lt ? 1.4 : 1.7;   // a quarter of the trees: wider crowns keep the canopy closed from afar
    // a crown wide for its height (yards, field trees, gaps) is open-grown: forest models (crown radius ~0.19 x height)
    // squeezed to 2.2 x would draw it a third too narrow (4.2 canopy check), the open forms are 0.35-0.6 x
    if (lt && R > 0.32 * H && form !== "sapling" && form !== "cedar" && !dry) {
      const ol = openByForm[form]?.length ? openByForm[form] : openVars[needle ? "evergreen" : "deciduous"];
      if (ol.length) list = ol;
    }
    // species of a form differ in size (Virginia pine 15 m, loblolly 28 m): pick among the variants modelled near this
    // height so none is stretched far past its build; the nearest if none is within 0.75-1.35x
    let fit = list.filter((i) => { const q = H / cfg.variants[i].height_m; return q > 0.75 && q < 1.35; });
    if (!fit.length) {
      const dq = (i: number) => Math.abs(Math.log(H / cfg.variants[i].height_m));
      const best = Math.min(...list.map(dq));
      fit = list.filter((i) => dq(i) < best + 0.1);
    }
    // of those, the ones built about as wide for their height as this crown is (19.4): stretching stretches the leaves
    const aspect = (i: number) => { const v = cfg.variants[i]; return Math.abs(Math.log((R0 / (lt ? v.cover_radius_m ?? v.crown_radius_m : v.crown_radius_m)) / (H / v.height_m))); };
    const ba = Math.min(...fit.map(aspect));
    fit = fit.filter((i) => aspect(i) < ba + 0.2);
    const vi = fit[Math.floor(hash(gx, gy, 8) * fit.length) % fit.length];
    const V = cfg.variants[vi];
    const sz = Math.max(0.2, H / V.height_m);
    // a lidar crown is matched by the area the mesh covers seen from above, not its widest leaf (4.2: sized by the
    // widest leaf, the meshes covered 10 points less of the ground than the lidar's canopy)
    const sxy = Math.max((lt ? 0.5 : 0.6) * sz, Math.min((lt ? 2.2 : 1.8) * sz, R / (lt ? V.cover_radius_m ?? V.crown_radius_m : V.crown_radius_m)));
    // tint: the calibrated species tint, scaled by this canopy's colour relative to the region's dense forest
    const kind = V.kind === "deciduous_open" || V.kind === "shrub" ? "deciduous" : V.kind;
    const base = cfg.tints[kind] ?? cfg.tints.deciduous;
    // dry land: the plant takes the photo's colour under it, not the region's forest +-40 % (6B.3: from above, desert
    // shrubs in NAIP are pale grey-olive, R/G 1.17, close to the soil; the forest-relative clamp drew them dark green)
    const pc = dry ? (photo === undefined ? (photo = await photoTile(job.i, job.j)) : photo)?.(x, y) ?? t : t;
    const mixc = dry ? (k: number) => Math.min(DRY_MAX, Math.max(0.6, DRY_GAIN * pc[k] / ref[k]))
      : (k: number) => Math.min(1.5, Math.max(0.6, (0.6 * t[k] + 0.4 * ref[k]) / ref[k]));
    const g = mixc(1);
    // the photo sets the tree's brightness, but its hue moves R/G and B/G by at most 6 %: under an edge tree the
    // photo is often field or marsh, and a free hue put yellow-orange crowns in a July canopy (4.8; from above the
    // photo's crowns differ in R/G by only 0.02)
    const hue = (k: number) => Math.min(dry ? DRY_HUE : 1.06, Math.max(dry ? 1 / DRY_HUE : 0.94, mixc(k) / g));
    // species evened out (4.8): each variant's leaves pulled most of the way to the trees' mean brightness, so a
    // bright atlas (tulip poplar, +40 %) doesn't put pale discs on the canopy the photo doesn't show; a fifth of the
    // difference is kept
    const sg = speciesGain(V);
    const fh = FORM_HUE[V.form] ?? FORM_HUE[form] ?? [1, 1, 1];
    const tint = dry && pc !== t ? dryTint(V, pc) : [base[0] * g * hue(0) * sg[0] * fh[0], base[1] * g * sg[1], base[2] * g * hue(2) * sg[2] * fh[2]];
    const k = n * 12;
    out_[k] = x; out_[k + 1] = y; out_[k + 2] = ground(x, y) - 0.3; out_[k + 3] = hash(gx, gy, 12) * Math.PI * 2;
    out_[k + 4] = sxy; out_[k + 5] = sz; out_[k + 6] = vi; out_[k + 7] = hash(gx, gy, 13);
    out_[k + 8] = tint[0]; out_[k + 9] = tint[1]; out_[k + 10] = tint[2]; out_[k + 11] = lt ? lt.ax : 1;
    if (++n >= job.cap) break grid;
    // lidar forest edge (4.4): saplings and shrubs under the crown's outer half and beyond it, along the edge
    // (not in a western conifer stand: grass runs up to the trunks in the Front Range photos, no hedge-like edge)
    if (out && !west && byForm.shrub && byForm.sapling) {
      const [nx, ny] = out, tx = -ny, ty = nx;
      // enough to tile the crown's width along the edge (about one per 1.5 m of crown diameter)
      // one per ~1.8 m of crown width, so a wide edge crown (radius to 12 m since 4.2) still gets a continuous wall
      const m = job.far ? 1 : Math.min(18, 3 + Math.ceil(lt!.r * 1.1 + hash(gx, gy, 30)));
      for (let s = 0; s < m; s++) {
        const sap = hash(gx, gy, 31 + s) < 0.4;
        const sl = sap ? byForm.sapling : byForm.shrub;
        const si = sl[Math.floor(hash(gx, gy, 41 + s) * sl.length) % sl.length];
        const SV = cfg.variants[si];
        const along = (hash(gx, gy, 51 + s) - 0.5) * 2.2 * Math.max(lt!.r, 3);
        const off = lt!.r * (0.6 + 0.45 * hash(gx, gy, 61 + s));   // a band at the drip line, where the light is
        const ex = x + nx * off + tx * along, ey = y + ny * off + ty * along;
        if (paved(rds, ex, ey)) continue;
        const sh = sap ? 3 + 3.5 * hash(gx, gy, 71 + s) : 1.3 + 2.4 * hash(gx, gy, 71 + s);
        const ssz = sh / SV.height_m;
        const q = n * 12;
        out_[q] = ex; out_[q + 1] = ey; out_[q + 2] = ground(ex, ey) - 0.2; out_[q + 3] = hash(gx, gy, 81 + s) * Math.PI * 2;
        out_[q + 4] = ssz * (1.0 + 0.5 * hash(gx, gy, 91 + s)); out_[q + 5] = ssz; out_[q + 6] = si; out_[q + 7] = hash(gx, gy, 101 + s);
        const sb = cfg.tints.deciduous;
        out_[q + 8] = sb[0] * tint[0] / base[0]; out_[q + 9] = sb[1] * tint[1] / base[1]; out_[q + 10] = sb[2] * tint[2] / base[2];
        if (++n >= job.cap) break grid;
      }
    }
    // photo forest edge (no lidar): a wall of saplings and shrubs in the edge light, leafy to the ground (near tiles only)
    if ((!lt || cfg.edges === false) && !west && !job.far && rim > 0.3 && hash(gx, gy, 14) < 0.9 * rim && byForm.shrub) {
      const sap = hash(gx, gy, 15) < 0.45;
      const sl = sap ? byForm.sapling : byForm.shrub;
      const si = sl[Math.floor(hash(gx, gy, 16) * sl.length) % sl.length];
      const SV = cfg.variants[si];
      const ex = x + (hash(gx, gy, 17) - 0.5) * cell * 0.9, ey = y + (hash(gx, gy, 18) - 0.5) * cell * 0.9;
      const sh = sap ? 4 + 3.5 * hash(gx, gy, 19) : 2 + 2.5 * hash(gx, gy, 19);
      const ssz = sh / SV.height_m;
      const q = n * 12;
      out_[q] = ex; out_[q + 1] = ey; out_[q + 2] = ground(ex, ey) - 0.2; out_[q + 3] = hash(gx, gy, 20) * Math.PI * 2;
      out_[q + 4] = ssz * (0.9 + 0.4 * hash(gx, gy, 21)); out_[q + 5] = ssz; out_[q + 6] = si; out_[q + 7] = hash(gx, gy, 22);
      const sb = cfg.tints.deciduous;
      out_[q + 8] = sb[0] * tint[0] / base[0]; out_[q + 9] = sb[1] * tint[1] / base[1]; out_[q + 10] = sb[2] * tint[2] / base[2];
      if (++n >= job.cap) break grid;
    }
  }
  // understory (4.4): low growth from the lidar (0.5-4 m), near tiles only
  shrubSet ??= new Set(cfg.shrubTiles ?? []);
  if (!job.far && byForm.shrub && byForm.sapling && shrubSet.has(`${job.i >> 1}_${job.j >> 1}`)) {
    const us = (await lidarTrees(job.i >> 1, job.j >> 1, "u")).filter((t) => t.x >= x0 && t.x < x0 + S && t.y > y1 - S && t.y <= y1);
    const sb = cfg.tints.deciduous;
    for (const t of us) {
      if (n >= job.cap) break;
      if (paved(rds, t.x, t.y)) continue;
      const gx = Math.round(t.x * 50), gy = Math.round(t.y * 50);
      const dsh = dryForm(paletteAt(t.x, t.y), "shrub", hash(gx, gy, 121));   // desert: every low plant is the palette's shrub
      const sap = !dsh && t.h > 2.6;
      // under ponderosa / Douglas fir (Front Range, photos): young conifers, grass and a few low shrubs, not the
      // eastern red-maple saplings; two in three low lidar returns are grass and down wood there
      const wu = forestType(t.x, t.y) === 1 ? westForm(t.x, t.y, hash(gx, gy, 119)) : null;
      if (wu && !sap && hash(gx, gy, 120) < 0.67) continue;
      const sl = dsh ? byForm[dsh] : wu && sap && openByForm[wu]?.length ? openByForm[wu] : sap ? byForm.sapling : byForm.shrub;
      const si = sl[Math.floor(hash(gx, gy, 116) * sl.length) % sl.length];
      const SV = cfg.variants[si];
      const ssz = Math.max(0.3, t.h) / SV.height_m;
      // canopy colour under the shrub, as for the trees
      const c = Math.min(N - 1, Math.max(0, Math.floor((t.x - x0) / px))), r = Math.min(N - 1, Math.max(0, Math.floor((y1 - t.y) / px)));
      const o = (r * N + c) * 4;
      const pc = dsh ? (photo === undefined ? (photo = await photoTile(job.i, job.j)) : photo)?.(t.x, t.y) : null;
      const mixc = pc ? (k: number) => Math.min(DRY_MAX, Math.max(0.6, DRY_GAIN * pc[k] / ref[k]))
        : (k: number) => Math.min(1.4, Math.max(0.7, (0.6 * lin(veg[o + k]) + 0.4 * ref[k]) / ref[k]));
      const g = mixc(1);
      const q = n * 12;
      out_[q] = t.x; out_[q + 1] = t.y; out_[q + 2] = ground(t.x, t.y) - 0.15; out_[q + 3] = hash(gx, gy, 117) * Math.PI * 2;
      out_[q + 4] = Math.max(0.6 * ssz, Math.min(1.8 * ssz, t.r / (SV.cover_radius_m ?? SV.crown_radius_m))); out_[q + 5] = ssz; out_[q + 6] = si;
      out_[q + 7] = hash(gx, gy, 118);
      // hue within +-6 % of the green channel, as for the trees (it took the photo's hue up to +10 %)
      const hue = (k: number) => Math.min(pc ? DRY_HUE : 1.06, Math.max(pc ? 1 / DRY_HUE : 0.94, mixc(k) / g));
      const tb = wu && sap ? cfg.tints.evergreen : sb;
      if (pc) { const dt = dryTint(SV, pc); out_[q + 8] = dt[0]; out_[q + 9] = dt[1]; out_[q + 10] = dt[2]; }
      else { out_[q + 8] = tb[0] * g * hue(0); out_[q + 9] = tb[1] * g; out_[q + 10] = tb[2] * g * hue(2); }
      n++;
    }
  }
  const data = out_.slice(0, n * 12), box = boxOf(data);
  cpuMs = performance.now() - tc;
  return { type: "done", id: job.id, data, count: n, box };
}

// forest type grid (region square, north up); null until loaded or when the region has none
let ftGrid: { a: Uint8Array; p: Uint8Array; n: number; half: number; px: number } | null = null;
let ftReady: Promise<void> = Promise.resolve();
const loadForestType = async (c: ScatterInit) => {
  ftGrid = null;
  if (!c.ftype) return;
  try {
    const bm = await createImageBitmap(await (await fetch(`${c.base}/forest_type.png`)).blob(), { colorSpaceConversion: "none", premultiplyAlpha: "none" });
    const cv = new OffscreenCanvas(bm.width, bm.height), g = cv.getContext("2d")!;
    g.drawImage(bm, 0, 0);
    const d = g.getImageData(0, 0, bm.width, bm.height).data, a = new Uint8Array(bm.width * bm.height), p = new Uint8Array(a.length);
    for (let k = 0; k < a.length; k++) { a[k] = d[k * 4]; p[k] = d[k * 4 + 1]; }
    ftGrid = { a, p, n: bm.width, ...c.ftype };
  } catch (err) { console.warn("scatter: forest type", err); }
};
/** national palette index at world (x, y), -1 outside or none */
const paletteAt = (x: number, y: number) => {
  const f = ftGrid;
  if (!f) return -1;
  const c = Math.floor((x + f.half) / f.px), r = Math.floor((f.half - y) / f.px);
  return c < 0 || r < 0 || c >= f.n || r >= f.n ? -1 : f.p[r * f.n + c];
};
/** the cell's needle-leaf form: the palette's weights, each form resolved to the first one the library has */
const conifCache = new Map<number, [string, number][]>();
function conifForm(pi: number, u: number): string | null {
  const defs = cfg.ftype?.palettes;
  if (!defs || pi < 0 || !defs[pi]?.conifer) return null;
  let list = conifCache.get(pi);
  if (!list) {
    const acc = new Map<string, number>();
    for (const [f, w] of Object.entries(defs[pi].conifer!)) {
      const r = [f, ...(cfg.ftype!.fallback?.[f] ?? [])].find((g) => byForm[g]?.length);
      if (r) acc.set(r, (acc.get(r) ?? 0) + w);
    }
    const tot = [...acc.values()].reduce((a, b) => a + b, 0);
    let c = 0;
    list = [...acc.entries()].map(([f, w]) => [f, (c += w / tot)] as [string, number]);
    conifCache.set(pi, list);
  }
  for (const [f, c] of list) if (u < c) return f;
  return list.length ? list[list.length - 1][0] : null;
}
// dry-land plant colour (6B.3): the photo under the plant sets both brightness and hue (desert scrub in NAIP is
// grey-olive to brown, nothing like a forest's green): tint = DRY_K x photo / the colour the shader makes of the
// variant's leaf atlas (shown()). DRY_K covers the crown's self-shading; fitted so luke_dev's shrubs from 400 m match
// NAIP at the lidar's shrub positions. DRY_GAIN / DRY_MAX / DRY_HUE only pick the form's fallback colour path.
const DRY_GAIN = 2.5, DRY_MAX = 40.0, DRY_HUE = 3.0, DRY_K = 1.5, DRY_K_SHRUB = 1.9, DRY_ALB_MAX = 0.15, DRY_ALB_TREE = 0.10;
function dryTint(V: ScatterVariant, pc: number[]): number[] {
  const sh = V.leaf_rgb ? shown(V.leaf_rgb) : [0.05, 0.08, 0.03];
  const kk = V.kind === "shrub" ? DRY_K_SHRUB : DRY_K;          // shrubs: the measured centre pixel includes more soil and shadow
  const t = [0, 1, 2].map((k) => Math.min(30, kk * pc[k] / Math.max(sh[k], 1e-3)));
  // a NAIP pixel at a desert shrub is crown and bright soil mixed: leaves that colour are as bright as the soil
  // (albedo ~0.5, cream-white from the side). Dry-season olive leaves reflect ~0.1-0.2 in the visible (USGS spectral
  // library, Larrea / Ambrosia): cap the leaf albedo's luma, keep the photo's hue; the open crown shows the soil
  // a tree's leaves are olive whatever soil shines through them (palo verde, mesquite: R/G ~0.95, B/G ~0.5)
  const tree = V.kind !== "shrub";
  if (tree) {
    const g = Math.max(t[1] * sh[1], 1e-3);
    t[0] = (0.4 * t[0] * sh[0] + 0.6 * 0.95 * g) / Math.max(sh[0], 1e-3); t[2] = (0.4 * t[2] * sh[2] + 0.6 * 0.5 * g) / Math.max(sh[2], 1e-3);
  }
  const top = tree ? DRY_ALB_TREE : DRY_ALB_MAX;
  const a = t.map((v, k) => v * sh[k]), y = 0.2126 * a[0] + 0.7152 * a[1] + 0.0722 * a[2];
  return y > top ? t.map((v) => v * top / y) : t;
}
/** The photo (dehazed colour imagery, level 11: 1.25 m) over a level-10 job tile, for dry-land plants, whose colour
 *  is the photo's under them (the canopy-colour tiles are forest-weighted and empty in the desert). Linear RGB. */
async function photoTile(i: number, j: number): Promise<((x: number, y: number) => number[]) | null> {
  const S = cfg.root / 2 ** (L + 1), half = cfg.root / 2;
  const parts = await Promise.all([0, 1, 2, 3].map((d) => pixelsRaw(L + 1, 2 * i + (d & 1), 2 * j + (d >> 1)).catch(() => null)));
  if (parts.every((p) => !p)) return null;
  const W = Math.round(Math.sqrt(parts.find((p) => p)!.length / 4)), I = W - 2;      // tiles carry a 1 px apron
  return (x: number, y: number) => {
    const ci = Math.floor((x + half) / S), cj = Math.floor((y + half) / S);
    const p = parts[(ci - 2 * i) + 2 * (cj - 2 * j)];
    if (!p || ci < 2 * i || ci > 2 * i + 1 || cj < 2 * j || cj > 2 * j + 1) return [0, 0, 0];
    const c = 1 + Math.min(I - 1, Math.floor(((x + half) - ci * S) / S * I)), r = 1 + Math.min(I - 1, Math.floor(((cj + 1) * S - (y + half)) / S * I));
    const o = (r * W + c) * 4;
    return [lin(p[o]), lin(p[o + 1]), lin(p[o + 2])];
  };
}
/** a dry-land palette's form for the lidar's trees ("tree") or low growth ("shrub"), by the palette's weights; null
 *  when the palette has none or the library lacks all of them (6B.3: palo verde, mesquite, creosote) */
const dryCache = new Map<string, [string, number][]>();
function dryForm(pi: number, key: "shrub" | "tree", u: number): string | null {
  const defs = cfg.ftype?.palettes;
  if (!defs || pi < 0 || !defs[pi]?.[key]) return null;
  let list = dryCache.get(`${pi}${key}`);
  if (!list) {
    const acc = Object.entries(defs[pi][key]!).filter(([f]) => byForm[f]?.length);
    const tot = acc.reduce((a, [, w]) => a + w, 0);
    let c = 0;
    list = acc.map(([f, w]) => [f, (c += w / tot)] as [string, number]);
    dryCache.set(`${pi}${key}`, list);
  }
  for (const [f, c] of list) if (u < c) return f;
  return list.length ? list[list.length - 1][0] : null;
}
/** the western conifer (ponderosa / fir) the palette gives this conifer cell, or null (eastern palettes, no grid) */
function westForm(x: number, y: number, u: number): string | null {
  const f = conifForm(paletteAt(x, y), u);
  return f === "ponderosa" || f === "fir" ? f : null;
}
/** a tree outside the conifer stands of the West: the conifer of the stands within 300 m, with probability their share
 *  of the treed cells there; null in the East, and where hardwoods win the draw */
function westNear(x: number, y: number, u: number, pick: number): string | null {
  let con = 0, treed = 0, form: string | null = null;
  for (const d of [60, 150, 300]) for (const [cx, sy] of DIRS) {
    const t = forestType(x + cx * d, y + sy * d);
    if (!t) continue;
    treed++;
    if (t === 1) { const f = westForm(x + cx * d, y + sy * d, pick); if (f) { con++; form ??= f; } }
  }
  return form && u < con / treed ? form : null;
}
/** LANDFIRE class at world (x, y): 0 none / outside, 1 conifer, 2 hardwood, 3 mixed */
const forestType = (x: number, y: number) => {
  const f = ftGrid;
  if (!f) return 0;
  const c = Math.floor((x + f.half) / f.px), r = Math.floor((f.half - y) / f.px);
  return c < 0 || r < 0 || c >= f.n || r >= f.n ? 0 : f.a[r * f.n + c];
};

self.onmessage = async (e: MessageEvent<ScatterInit | ScatterJob>) => {
  const m = e.data;
  if (m.type === "init") {
    cfg = m; kindLum = null;
    files = Files.open(m.base, m.packed);
    ftReady = loadForestType(m);
    m.variants.forEach((v, i) => {
      // western conifers: the stand list holds the forest-grown models only; open-grown ones come in by the edge rules
      if (!(v.open && (v.form === "ponderosa" || v.form === "fir"))) (byForm[v.form] ??= []).push(i);
      if (!v.open && !v.form.startsWith("replaced")) {
        const f = byForm[v.form].filter((j) => !m.variants[j].open);
        coverRatio[v.form] = f.reduce((a, j) => a + (m.variants[j].cover_radius_m ?? m.variants[j].crown_radius_m) / m.variants[j].height_m, 0) / f.length;
      }
      if (v.open && !v.form.startsWith("replaced")) {
        // the western conifers stay out of the shared eastern list (a pax edge pine must not turn into a Douglas fir)
        // and so do the dry-land forms (every one is modelled open-grown): with them in the list a third of the lone trees
        // of Boulder, pax and New York were mesquite and palo verde in a forest's green
        if (v.form === "ponderosa" || v.form === "fir" || dryForms().has(v.form)) (openByForm[v.form] ??= []).push(i);
        else openVars[v.kind === "evergreen" ? "evergreen" : "deciduous"]?.push(i);
      }
    });
    return;
  }
  try {
    await ftReady;
    const t0 = performance.now();
    const r = await gen(m);
    r.ms = performance.now() - t0; r.cpu = cpuMs;
    (self as unknown as Worker).postMessage(r, [r.data.buffer]);
  } catch (err) {
    console.warn("scatter", m.key, err);
    (self as unknown as Worker).postMessage({ type: "done", id: m.id, data: new Float32Array(0), count: 0, box: boxOf(new Float32Array(0)) });
  }
};
