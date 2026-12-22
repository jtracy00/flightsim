// Forest everywhere: a streamed pool of trees grown from the world's vegetation tiles (tools/veg_tiles.py) in
// a worker, around the camera. Tiles within NEAR_M get every tree; out to FAR_M a quarter of them with wider
// crowns. Nothing is stored per tree: a tile regrows the same trees whenever it comes back into range.
// Drawn by a Trees pool that shares the hero trees' meshes and impostors (same variant list).
import type { Meta, TreeVariant } from "./meta";
import type { Drawable, FrameContext } from "./renderer";
import { Trees } from "./trees";
import type { World } from "./world";
import type { ScatterInit, ScatterJob, ScatterResult } from "./scatter_worker";

const L = 10;
const NEAR_M = 2000, FAR_M = 4200, MAX_AGL = 6000;
const NEAR_SLOTS = 44, FAR_SLOTS = 120;
// near: trees, edge shrubs and the understory layer (4.4); 4.0 x the grid since dense western conifer stands split into
// several hundred narrow crowns a hectare (6B.0: at 2.2 x, 25 of Boulder's 152 near tiles ran out and left bare patches)
const NEAR_CAP = Math.ceil(92 * 92 * 4.0), FAR_CAP = 46 * 46;
const WORKERS = 3;
// Species tints (linear albedo multipliers) as calibrated for the hero lidar trees against the same imagery
// (tools/prep_web.py medians for knhk_hero); the scatter scales them by each tree's own canopy colour.
const HERO_TINTS: Record<string, number[]> = { deciduous: [0.336, 0.486, 0.332], evergreen: [0.16, 0.268, 0.215] };
// Closed canopy renders darker and greener than those mostly open-grown lidar trees (crowns shade each other):
// per-channel gain measured overhead at 400 m, scatter on vs off over the same forest (match the photo).
// Blue x 1.22 (was 1.45 alone, 2026-12-18): from straight above, pax's canopy rendered B/G 0.64 against the photo's
// 0.705 (sRGB, forest only, photo-matched sun) and more saturated (0.43 vs 0.35); raising blue fixes both (4.8).
export const CANOPY_GAIN = [1.7, 1.05, 1.45 * 1.22];
// Evergreens take the deciduous tint, a little less red (4.8, 2026-12-18): from straight above, the pax photo's
// pine stand is as bright as its hardwoods (linear luma 0.038 vs 0.035) and only slightly bluer (R/G 0.67 vs
// 0.71). The hero tint made pines 2.5x darker; since the scatter also puts pines where the photo is darkest, that
// doubled the canopy's crown-to-crown contrast (lum CV 0.21 vs the photo's 0.085). Local differences now come
// from the photo under each tree.
const TINTS = Object.fromEntries(Object.keys(HERO_TINTS).map((k) => [k, HERO_TINTS.deciduous.map((c, i) => c * CANOPY_GAIN[i] * (k === "evergreen" && i === 0 ? 0.94 : 1))]));

// The tints were matched on pax (forest R/G 0.765, B/G 0.76 linear); a region whose forest is another hue (Boulder's
// olive ponderosa, R/G 0.85, B/G 0.58) moves the tints by its forest's hue relative to pax, within 25 %. Weighted by
// how much of the region is treed (LANDFIRE): a city's "forest" colour comes from a few park trees.
const PAX_FOREST_HUE = [0.765, 0.76];
function regionTints(ref: number[], treed?: number): Record<string, number[]> {
  const w = treed == null ? 1 : Math.min(1, treed * 5);
  const f = (v: number, p: number) => Math.pow(Math.min(1.25, Math.max(0.75, v / p)), w);
  const fr = f(ref[0] / ref[1], PAX_FOREST_HUE[0]), fb = f(ref[2] / ref[1], PAX_FOREST_HUE[1]);
  return Object.fromEntries(Object.entries(TINTS).map(([k, t]) => [k, [t[0] * fr, t[1], t[2] * fb]]));
}

interface Veg { level: number; px: number; tiles: string[]; forest_ref_lin: number[] }
interface Slot { key: string; far: boolean; ready: boolean; job: number }

/** Variant list in the order prep_web assigns indices (sorted names), from the generator's trees.json. */
export async function treeVariants(): Promise<TreeVariant[]> {
  const a = await (await fetch("/assets/trees/trees.json")).json();
  // The Blender-built species (tools/blender/trees, default since 2026-12-17) take over the forms they cover; the
  // old variants of those forms stay in the list (AOIs look trees up by name) but the scatter no longer picks them.
  // ?trees=old: the old library only.
  if (new URLSearchParams(location.search).get("trees") !== "old") {
    const b = await (await fetch("/assets/trees/trees_blender.json")).json();
    const forms = new Set(Object.values(b).map((v) => (v as { form: string }).form));
    for (const n of Object.keys(a)) if (forms.has(a[n].form)) a[n] = { ...a[n], form: `replaced_${a[n].form}` };
    Object.assign(a, b);
    // the cedar is still the old library's model, without the species shading the Blender trees carry: lit through like
    // a broadleaf, its dense cone drew lime green. Scale-leaf foliage: Douglas fir's dense-needle values
    if (a.tree_cedar_a) Object.assign(a.tree_cedar_a, { crown_transmittance: b.douglas_fir_forest_0?.crown_transmittance ?? 0.15, canopy_scatter: b.douglas_fir_forest_0?.canopy_scatter ?? 0.3 });
  }
  return Object.keys(a).sort().map((n) => ({
    name: n, kind: a[n].kind, form: a[n].form, height_m: a[n].height_m, crown_radius_m: a[n].crown_radius_m,
    crown_cover_radius_m: a[n].crown_cover_radius_m, leaf_lum_lin: a[n].leaf_lum_lin, leaf_rgb_lin: a[n].leaf_rgb_lin,
    crown_centre_m: a[n].crown_centre_cm.map((c: number) => c / 100), crown_radii_m: a[n].crown_radii_cm.map((c: number) => c / 100),
    lods: a[n].lods, atlas: a[n].atlas, count: 0, crown_transmittance: a[n].crown_transmittance ?? 0, canopy_scatter: a[n].canopy_scatter ?? 1,
  }));
}

/** The variants this region can draw: the forms the scatter names itself, and those its LANDFIRE palettes resolve to (as
 *  scatter_worker conifForm / dryForm do). 60 variants with their atlases and impostors were 1.3 GB of GPU memory; a
 *  region uses about half, and the replaced models none at all. */
export function regionVariants(all: TreeVariant[], ft?: { palettes?: string[]; palette_defs?: Record<string, Record<string, unknown>>; palette_share?: Record<string, number>; fallback?: Record<string, string[]> }, extra?: string | null): TreeVariant[] {
  const have = new Set(all.map((v) => v.form));
  const use = new Set(["broad", "round", "tall", "open", "pine", "cedar", "sapling", "shrub"]);
  if (extra) use.add(extra);
  for (const p of Object.keys(ft?.palette_share ?? ft?.palette_defs ?? {})) for (const k of ["conifer", "shrub", "tree"]) {
    for (const f of Object.keys((ft!.palette_defs?.[p]?.[k] as Record<string, number>) ?? {})) {
      const r = [f, ...(ft!.fallback?.[f] ?? [])].find((g) => have.has(g));
      if (r) use.add(r);
    }
  }
  return all.filter((v) => use.has(v.form));
}

export class Scatter implements Drawable {
  trees!: Trees;
  visible = true;
  private veg!: Veg;
  private have = new Set<string>();
  private slots: (Slot | null)[] = [];
  private workers: Worker[] = [];
  private busy = 0;
  private jobs = new Map<number, number>();   // job id -> slot
  private nextJob = 1;
  private zeros = new Float32Array(NEAR_CAP * 12);
  stats = { tiles: 0, trees: 0, pending: 0, missing: 0, starved: 0 };
  private cpu: (Float32Array | null)[] = [];
  /** every placed instance (12 floats each: x, y, z, rot, sxy, sz, variant, ...) of the ready slots */
  instances(): Float32Array[] { return this.slots.map((sl, k) => (sl && sl.ready ? this.cpu[k] : null)).filter((a): a is Float32Array => !!a); }
  get variantList() { return this.trees.vars; }
  private counts: number[] = [];
  private boxes: Float32Array[] = [];

  private base: string;
  constructor(private device: GPUDevice, private world: World) { this.base = world.base; }

  async load(variants: TreeVariant[], holes: number[][], frameLayout: GPUBindGroupLayout, frameGroup: GPUBindGroup, share?: Trees, all: TreeVariant[] = variants) {
    const v = this.world.meta.layers.veg;
    if (!v) throw new Error("region has no vegetation layer (run tools/veg_tiles.py)");
    this.veg = v as unknown as Veg;
    this.have = new Set(this.veg.tiles);
    // dry land has lidar shrubs and trees but no forest in the photo's material mask (6B.3): their tiles count too
    for (const lay of ["trees", "understory"]) {
      const t = (this.world.meta.layers as Record<string, { tiles?: Record<string, number> }>)[lay]?.tiles ?? {};
      for (const k of Object.keys(t)) { const [i, j] = k.split("_").map(Number); for (let d = 0; d < 4; d++) this.have.add(`${2 * i + (d & 1)}_${2 * j + (d >> 1)}`); }
    }
    const meta = { trees: { count: 0, stride_floats: 12, fields: [], variants } } as unknown as Meta;
    if (share && share.vars.map((v) => v.name).join() !== variants.map((v) => v.name).join()) throw new Error("scatter: variant lists differ");
    this.trees = new Trees(this.device, meta, { capacity: NEAR_SLOTS * NEAR_CAP + FAR_SLOTS * FAR_CAP, share });
    // simpler LODs read brighter than the full mesh at the same tint (fewer cards, less self-shadow): LOD1 1.33-1.66x
    // and impostors 1.0-1.2x LOD0 over pax forest from 150 m oblique to 400 m straight down (4.8, 2026-12-18)
    this.trees.lodGain = [1, 0.7, 0.88];
    await this.trees.load(null, frameLayout, frameGroup);
    this.trees.fade = [FAR_M - 1500, FAR_M - 150];
    // cheaper than the hero set: meshes only when big on screen, sub-2-px crowns dropped, near shadows only
    // LOD0 only above 0.45 of half the screen height (was 0.3): forest_canopy_60m 31 -> 26 ms, crowns a little
    // softer between 0.3 and 0.45 (WORKPLAN 3.5, chosen 2026-12-18)
    // crowns under ~1 px dropped (was 2 px): a dense stand of narrow western conifers is all 1.5-2 m crowns, and
    // from 1500 m the whole young stand vanished into a dark hole in the canopy (6B.0, Boulder forest_top_1500m)
    this.trees.lodScreen = [0.45, 0.15, 0.0015];
    this.trees.shadowCascades = 2;
    // cull only filled slots in each pass's frustum (was the whole 1.07 M capacity, four times a frame)
    this.trees.ranges = () => {
      const out: { start: number; count: number; box: ArrayLike<number> }[] = [];
      for (let k = 0; k < this.slots.length; k++) {
        if (!this.counts[k] || !this.boxes[k]) continue;
        out.push({ start: this.slotRange(k)[0], count: this.counts[k], box: this.boxes[k] });
      }
      return out;
    };
    this.slots = new Array(NEAR_SLOTS + FAR_SLOTS).fill(null);
    this.counts = new Array(this.slots.length).fill(0);
    const w = this.world.meta as unknown as { root: number; cells: number; height_scale: number; height_offset: number };
    // LANDFIRE forest type (conifer stands get needle-leaf models picked from the cell's national palette, tints follow
    // the region's forest hue): on by default since the western conifers (6B.0); ?ftype=0 turns it off for A/B
    const ftMeta = (this.world.meta as unknown as { forest_type?: { half_m: number; px_m: number; treed?: number; palettes?: string[];
      palette_defs?: Record<string, { conifer?: Record<string, number> }>; fallback?: Record<string, string[]> } }).forest_type;
    const ftypeOn = !!ftMeta && new URLSearchParams(location.search).get("ftype") !== "0";
    const rec = (v: TreeVariant) => ({ kind: v.kind, form: v.form, height_m: v.height_m, crown_radius_m: v.crown_radius_m, cover_radius_m: v.crown_cover_radius_m ?? v.crown_radius_m, leaf_lum: v.leaf_lum_lin, leaf_rgb: v.leaf_rgb_lin, open: /_open(_|$)/.test(v.name) });
    const init: ScatterInit = {
      type: "init", base: this.base, packed: !!this.world.meta.pack, root: w.root, cells: w.cells, heightScale: w.height_scale, heightOffset: w.height_offset,
      vegPx: this.veg.px, ref: this.veg.forest_ref_lin, tints: ftypeOn ? regionTints(this.veg.forest_ref_lin, (this.world.meta as unknown as { forest_type?: { treed?: number } }).forest_type?.treed) : TINTS, holes,
      // ?treeset=t_a draws a detector variant (tools/tree_detect.py --variant a)
      treeDir: new URLSearchParams(location.search).get("treeset") ?? "t",
      // ?lidartrees=0 falls back to the scatter (A/B against the lidar trees)
      treeTiles: new URLSearchParams(location.search).get("lidartrees") === "0" ? [] :
        Object.keys((this.world.meta.layers as Record<string, { tiles?: Record<string, number> }>).trees?.tiles ?? {}),
      // ?edges=0 turns off the forest-edge treatment (open-grown edge trees, edge shrubs; 4.4) for A/B
      edges: new URLSearchParams(location.search).get("edges") !== "0",
      // &conif=cedar: every conifer stand drawn with one form (look-dev), instead of the palette's
      ftype: !ftypeOn ? undefined :
        { half: ftMeta!.half_m, px: ftMeta!.px_m, conif: new URLSearchParams(location.search).get("conif") ?? undefined,
          palettes: ftMeta!.palettes?.map((n) => ftMeta!.palette_defs?.[n] ?? {}), fallback: ftMeta!.fallback },
      // ?understory=0 hides the low-growth layer (tools/tree_detect.py u/)
      shrubTiles: new URLSearchParams(location.search).get("understory") === "0" ? [] :
        Object.keys((this.world.meta.layers as Record<string, { tiles?: Record<string, number> }>).understory?.tiles ?? {}),
      species: all.map(rec),
      variants: variants.map(rec),
    };
    for (let k = 0; k < WORKERS; k++) {
      const wk = new Worker(new URL("./scatter_worker.ts", import.meta.url), { type: "module" });
      wk.postMessage(init);
      wk.onmessage = (e: MessageEvent<ScatterResult>) => this.done(e.data);
      this.workers.push(wk);
    }
  }

  // (boxOf below: instance bounds padded by the largest crown and tree height)
  private slotRange(s: number): [number, number] {
    return s < NEAR_SLOTS ? [s * NEAR_CAP, NEAR_CAP] : [NEAR_SLOTS * NEAR_CAP + (s - NEAR_SLOTS) * FAR_CAP, FAR_CAP];
  }
  private clear(s: number) {
    const [at, cap] = this.slotRange(s);
    this.trees.setInstances(at, this.zeros.subarray(0, cap * 12));
    this.slots[s] = null;
    this.counts[s] = 0;
  }
  /** Drop every tile (in-flight jobs are ignored when they return), so what is drawn next depends only on the
   *  camera, not on where it has been: repeatable captures. */
  reset() {
    for (let s = 0; s < this.slots.length; s++) if (this.slots[s]) this.clear(s);
    this.jobs.clear();
    this.busy = 0;
  }
  private done(r: ScatterResult) {
    this.busy = Math.max(0, this.busy - 1);
    const s = this.jobs.get(r.id);
    this.jobs.delete(r.id);
    if (s == null) return;
    const slot = this.slots[s];
    if (!slot || slot.job !== r.id) return;   // released or reassigned while the worker was busy
    const [at] = this.slotRange(s);
    if (r.data.length) this.trees.setInstances(at, r.data);
    this.cpu[s] = r.data.subarray(0, r.count * 12);   // for sim.edgeCover and other checks
    this.boxes[s] = boxOf(this.cpu[s]);
    slot.ready = true;
    this.counts[s] = r.count;
    // the other density of the same tile can go now that this one is drawn
    for (let k = 0; k < this.slots.length; k++) {
      const o = this.slots[k];
      if (k !== s && o && o.key === slot.key && o.far !== slot.far) this.clear(k);
    }
  }

  private update(cam: ArrayLike<number>, view?: { fovY: number; aspect: number; forward: ArrayLike<number> }) {
    const S = this.world.meta.root / 2 ** L, half = this.world.meta.root / 2;
    const agl = cam[2] - this.world.heightAt(cam[0], cam[1]);
    const want = new Map<string, { far: boolean; d: number; i: number; j: number }>();
    // zoomed in (narrower than the 75 deg default): trees reach farther inside the view, so a long lens doesn't
    // show them thinning out at a fixed distance; the extra tiles are only those in the view cone, so the slots
    // still suffice (WORKPLAN 4.8 loose end). Fade moves out with the reach.
    let zoom = 1, fx = 0, fy = 0, cosC = 1;
    if (view) {
      const tH = Math.tan(view.fovY / 2) * view.aspect;
      zoom = Math.min(2, Math.max(1, Math.tan((75 * Math.PI) / 360) / tH));
      const fl = Math.hypot(view.forward[0], view.forward[1]);
      if (fl > 0.2) { fx = view.forward[0] / fl; fy = view.forward[1] / fl; cosC = Math.cos(Math.atan(tH) + 0.15); }
      else zoom = 1;   // looking straight down: no cone to extend along
    }
    const farM = FAR_M * zoom;
    this.trees.fade = [farM - 1500, farM - 150];
    if (agl < MAX_AGL) {
      const n = Math.ceil(farM / S) + 1;
      const ci = Math.floor((cam[0] + half) / S), cj = Math.floor((cam[1] + half) / S);
      for (let dj = -n; dj <= n; dj++) for (let di = -n; di <= n; di++) {
        const i = ci + di, j = cj + dj, key = `${i}_${j}`;
        if (!this.have.has(key)) continue;
        // distance from the camera to the nearest point of the tile
        const x0 = -half + i * S, y0 = -half + j * S;
        const dx = Math.max(x0 - cam[0], 0, cam[0] - x0 - S), dy = Math.max(y0 - cam[1], 0, cam[1] - y0 - S);
        const d = Math.hypot(dx, dy, Math.max(0, agl - 300));
        if (d > farM) continue;
        if (d > FAR_M) {   // beyond the usual reach: only tiles whose centre is inside the view cone
          const cx = x0 + S / 2 - cam[0], cy = y0 + S / 2 - cam[1], cl = Math.hypot(cx, cy);
          if ((cx * fx + cy * fy) / cl < cosC) continue;
        }
        want.set(key, { far: d > NEAR_M, d, i, j });
      }
    }
    // release what is no longer wanted at that density (keep a ready tile until its replacement is ready)
    for (let s = 0; s < this.slots.length; s++) {
      const o = this.slots[s];
      if (!o) continue;
      const w = want.get(o.key);
      if (!w) { this.clear(s); continue; }
      if (w.far !== o.far && !o.ready) this.clear(s);
    }
    // request missing tiles, nearest first
    const order = [...want].sort((a, b) => a[1].d - b[1].d);
    for (const [key, w] of order) {
      if (this.busy >= WORKERS * 2) break;
      if (this.slots.some((o) => o && o.key === key && o.far === w.far)) continue;
      const lo = w.far ? NEAR_SLOTS : 0, hi = w.far ? this.slots.length : NEAR_SLOTS;
      let s = -1;
      for (let k = lo; k < hi; k++) if (!this.slots[k]) { s = k; break; }
      if (s < 0) continue;
      const id = this.nextJob++;
      this.slots[s] = { key, far: w.far, ready: false, job: id };
      this.jobs.set(id, s);
      const [, cap] = this.slotRange(s);
      const job: ScatterJob = { type: "gen", key, i: w.i, j: w.j, far: w.far, cap, id };
      this.workers[id % WORKERS].postMessage(job);
      this.busy++;
    }
    this.stats.tiles = this.slots.filter((o) => o?.ready).length;
    this.stats.trees = this.counts.reduce((a, b) => a + b, 0);
    this.stats.pending = this.busy;
    // wanted tiles not yet drawn at the wanted density (capture code waits for 0)
    // ("starved": wanted but every slot of that density is taken, so it will not load; drawn coarser or not at all)
    let missing = 0, starved = 0;
    const free = (far: boolean) => { const lo = far ? NEAR_SLOTS : 0, hi = far ? this.slots.length : NEAR_SLOTS; for (let k = lo; k < hi; k++) if (!this.slots[k]) return true; return false; };
    const freeNear = free(false), freeFar = free(true);
    for (const [key, w] of want) {
      if (this.slots.some((o) => o && o.ready && o.key === key && o.far === w.far)) continue;
      if (this.slots.some((o) => o && o.key === key && o.far === w.far) || (w.far ? freeFar : freeNear)) missing++;
      else starved++;
    }
    this.stats.missing = missing;
    this.stats.starved = starved;
  }

  prepare(enc: GPUCommandEncoder, ctx: FrameContext) {
    if (!this.visible) return;
    this.update(ctx.cam.pos, ctx.cam);
    this.trees.prepare(enc, ctx);
  }
  draw(pass: GPURenderPassEncoder, g: GPUBindGroup, mode: "main" | "shadow", cascade: number) {
    if (this.visible) this.trees.draw(pass, g, mode, cascade);
  }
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
