// The time of year (WORKPLAN Phase 18): where the sun stands on a date and hour, how far the broadleaf trees are, what colour the
// ground has taken, and where snow and ice lie. One region, recoloured while flying: the ground's change comes from
// satellite photos of the place through the year (tools/rb/season.py, season.webp), laid over the summer photo. The
// renderer puts the numbers into the frame (frame.wgsl season). Off (on: false) everything looks as it was photographed.
type V3 = [number, number, number];
const cl = (v: number, a = 0, b = 1) => Math.min(b, Math.max(a, v));
const sm = (a: number, b: number, x: number) => { const t = cl((x - a) / (b - a)); return t * t * (3 - 2 * t); };

export interface SeasonState {
  /** false: the season the photos were flown in, no lying snow */
  on: boolean;
  /** day of the year, 1-365 */
  doy: number;
  /** snow lying at the airfield, 0 none .. 0.3 patches .. 1 deep; high ground has its own by the date */
  snow: number;
}
/** the panel's list; ?season= takes the same names, and "snow" for the last */
export const SEASONS = ["summer", "spring", "autumn", "winter", "winter, snow"];
export const SUMMER: SeasonState = { on: false, doy: 196, snow: 0 };

const MD = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31];
/** "MM-DD" -> day of the year */
export function dayOf(s: string): number {
  const [m, d] = s.split("-").map(Number);
  let n = d || 15;
  for (let k = 0; k < (m || 7) - 1; k++) n += MD[k];
  return cl(Math.round(n), 1, 365);
}
export function dateOf(doy: number): string {
  let d = Math.round(doy), m = 0;
  while (m < 11 && d > MD[m]) d -= MD[m++];
  return `${["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"][m]} ${d}`;
}

/** Direction to the sun (east, north, up) on a day at a standard-time clock hour. */
export function sunAt(lat: number, lon: number, doy: number, hour: number): V3 {
  const r = Math.PI / 180, g = (2 * Math.PI / 365) * (doy - 1 + (hour - 12) / 24);
  const dec = 0.006918 - 0.399912 * Math.cos(g) + 0.070257 * Math.sin(g) - 0.006758 * Math.cos(2 * g) + 0.000907 * Math.sin(2 * g);
  const eq = 229.18 * (0.000075 + 0.001868 * Math.cos(g) - 0.032077 * Math.sin(g) - 0.014615 * Math.cos(2 * g) - 0.040849 * Math.sin(2 * g));
  const h = ((hour - 12) * 15 + eq / 4 + lon - Math.round(lon / 15) * 15) * r, p = lat * r;
  return [-Math.cos(dec) * Math.sin(h), Math.sin(dec) * Math.cos(p) - Math.cos(dec) * Math.sin(p) * Math.cos(h),
    Math.sin(p) * Math.sin(dec) + Math.cos(p) * Math.cos(dec) * Math.cos(h)];
}

/** Lower edge of the lasting snow at 40 degrees north, m, by day; a degree of latitude is worth 100 m. */
const LINE: [number, number][] = [[1, 2700], [60, 2600], [105, 2900], [135, 3250], [166, 3700], [190, 4600], [262, 4600], [288, 3600], [319, 3000], [349, 2750], [366, 2700]];
const along = (T: [number, number][], x: number) => {
  let k = 1;
  while (k < T.length - 1 && x > T[k][0]) k++;
  return T[k - 1][1] + (T[k][1] - T[k - 1][1]) * cl((x - T[k - 1][0]) / (T[k][0] - T[k - 1][0]));
};

/** The air through the year on fair days: aerosol optical depth at 500 nm over the ground and its Angstrom exponent (how much
 *  more it takes from blue than from red), by month. NOAA SURFRAD daily means 2015-2023, between the clearest quarter's
 *  edge and the median: Penn State for the humid east, Table Mountain at Boulder for the dry west. Public domain. */
const AIR = {
  east: { aod: [0.060, 0.057, 0.066, 0.092, 0.116, 0.122, 0.132, 0.131, 0.101, 0.072, 0.065, 0.066], fine: [1.22, 1.11, 1.03, 1.04, 1.23, 1.44, 1.58, 1.65, 1.52, 1.28, 1.24, 1.30] },
  west: { aod: [0.020, 0.028, 0.041, 0.054, 0.068, 0.082, 0.089, 0.084, 0.063, 0.040, 0.026, 0.020], fine: [1.26, 1.28, 1.16, 0.97, 1.00, 1.25, 1.47, 1.56, 1.47, 1.34, 1.28, 1.24] },
};
const monthly = (v: number[], d: number) => {
  const x = (((d - 15) / 365) * 12 + 12) % 12, k = Math.floor(x);
  return v[k] + (v[(k + 1) % 12] - v[k]) * (x - k);
};

interface Meta { file: string; half_m: number; keys: string[]; elev_m: number; up: number; peak: number; ratio: Record<string, { forest: V3; open: V3 }> }
/** where a region has no map of its own: southern Maryland's mean ratios */
const RATIO: Meta["ratio"] = {          // measured at pax (its manifest), for a region without a season map
  winter: { forest: [1.97, 1.15, 1.5], open: [1.33, 1.1, 1.21] }, bud: { forest: [2.12, 1.56, 1.75], open: [1.2, 1.17, 1.2] },
  fresh: { forest: [1.18, 1.27, 1.16], open: [1.13, 1.13, 1.1] }, turn: { forest: [1.04, 0.91, 0.88], open: [0.97, 0.93, 0.93] }, peak: { forest: [1.54, 1.03, 1.08], open: [1.04, 0.97, 1.01] },
};
export const SEASON_KEYS = ["winter", "bud", "fresh", "turn", "peak"], SEASON_PX = 1024;

export class Season {
  state: SeasonState = { ...SUMMER };
  meta: Meta;
  half = 0;
  /** share of dry western country: its broadleaf trees (cottonwood, aspen) all turn yellow */
  west: number;
  constructor(readonly lat: number, readonly lon: number, m?: Partial<Meta>) {
    const k = Math.max(0, m?.elev_m ?? 0) / 100;
    this.meta = { file: "", half_m: 0, keys: SEASON_KEYS, elev_m: 0, up: 110 + 3 * (lat - 38.3) + k, peak: 307 - 2.2 * (lat - 38.3) - 1.1 * k, ratio: RATIO, ...m };
    this.west = sm(-97, -101, lon);
  }
  /** the ratio maps into the renderer's texture, one layer a key */
  async load(d: GPUDevice, tex: GPUTexture, base: string) {
    if (!this.meta.file) return;
    const bmp = await createImageBitmap(await (await fetch(`${base}/${this.meta.file}`)).blob(), { premultiplyAlpha: "none", colorSpaceConversion: "none" });
    for (let k = 0; k < SEASON_KEYS.length; k++) d.queue.copyExternalImageToTexture({ source: bmp, origin: [0, k * SEASON_PX] }, { texture: tex, origin: [0, 0, k] }, [SEASON_PX, SEASON_PX]);
    bmp.close();
    this.half = this.meta.half_m;
  }
  sun(hour: number, doy = this.state.doy): V3 { return sunAt(this.lat, this.lon, doy, hour); }

  /** The air on this date: haze in the atmosphere's units (atmo_common.wgsl medium; its layer starts at the site's own
   *  ground) and the exponent. At the same height the summer sun is the more orange and the winter sun the whiter one. */
  air(ground = 0): { haze: number; fine: number } | undefined {
    if (!this.state.on) return undefined;
    const d = this.state.doy, w = this.west, m = (k: "aod" | "fine") => monthly(AIR.east[k], d) * (1 - w) + monthly(AIR.west[k], d) * w;
    const fine = m("fine"), z = Math.max(0, ground || this.meta.elev_m) / 1000, aod = m("aod") * 1.1 ** -fine;      // at 550 nm
    return { haze: Math.max(0, aod / 4.436e-3 - 1.2 * Math.exp(-z / 1.2)) / (0.9 * Math.exp(-z / 0.9)), fine };
  }
  /** A season by name: its best day here, and the snow lying. "summer" is the region as photographed. */
  named(name: string): SeasonState | undefined {
    const day = (d: number) => Math.round(cl(d, 1, 365)), { up, peak } = this.meta;
    switch (name) {
      case "summer": return { ...SUMMER };
      case "spring": return { on: true, doy: day(up + 6), snow: 0 };
      case "autumn": return { on: true, doy: day(peak - 2), snow: 0 };
      case "winter": return { on: true, doy: 20, snow: 0 };
      case "winter, snow": return { on: true, doy: 20, snow: 0.8 };
    }
    return undefined;
  }
  /** how bare the broadleaf trees stand as a whole, 0 in leaf .. 1 (tree_cull.wgsl) */
  get bare(): number {
    if (!this.state.on) return 0;
    const d = this.state.doy, { up, peak } = this.meta;
    return d < 183 ? 1 - sm(up - 12, up + 4, d) : sm(peak + 8, peak + 24, d);
  }

  /** frame.wgsl season: 5 vec4 */
  uniform(): Float32Array {
    const f = new Float32Array(20), S = this.state, { up, peak, ratio } = this.meta, d = S.doy;
    f.set([0, -200, 200, this.west, -1, -1, 0, this.half, 0, 1e6, 100, 0, 1, 1, 1, 0, 1, 1, 1, 0]);
    if (!S.on) return f;
    // the keys through the year; -1: as photographed
    const T: [number, number][] = [[peak + 40 - 365, 0], [up - 25, 0], [up - 2, 1], [up + 26, 2], [up + 52, -1], [peak - 42, -1], [peak - 18, 3], [peak + 4, 4], [peak + 40, 0], [up - 25 + 365, 0]];
    let k = 1;
    while (k < T.length - 1 && d > T[k][0]) k++;
    const a = T[k - 1][1], b = T[k][1], t = cl((d - T[k - 1][0]) / (T[k][0] - T[k - 1][0]));
    const mean = (c: "forest" | "open", i: number) => {
      const q = (n: number) => (n < 0 ? 1 : (ratio[SEASON_KEYS[n]] ?? RATIO[SEASON_KEYS[n]])[c][i]);
      return q(a) ** (1 - t) * q(b) ** t;
    };
    const first = d < 183;
    // frost: how cold the place is in midwinter, and how far into winter the day is
    const cold = cl((3 - (2.5 - 0.9 * (this.lat - 38.3) - 0.0015 * this.meta.elev_m)) / 4), depth = first ? 1 - sm(50, 80, d) : sm(335, 362, d);
    const ice = Math.max(cold, 0.75 * sm(0.25, 0.7, S.snow)) * depth;
    f.set([1, first ? -200 : d - peak, first ? d - up : 200, this.west, a, b, t, this.half,
      S.snow, along(LINE, d) - 100 * (this.lat - 40), 320, ice,
      mean("forest", 0), mean("forest", 1), mean("forest", 2), sm(0.5, 1, S.snow),
      mean("open", 0), mean("open", 1), mean("open", 2), this.air()!.fine]);
    return f;
  }
}
