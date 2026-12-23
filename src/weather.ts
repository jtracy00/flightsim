// The weather as numbers (WORKPLAN Phase 16): what stands in the sky, what falls out of it and how far one sees. The
// renderer turns a Weather into the frame's wx vectors (frame.wgsl); clouds.wgsl, precip.wgsl, the haze and every lit
// surface read those. Nothing here touches the flight model.
export interface Weather {
  /** the low deck: base and top (m over the region's ground), share of the sky, 0 heaps .. 1 a sheet, how thick its water is */
  base: number; top: number; cover: number; sheet: number; dens: number;
  /** thunderstorm cells, 0-1 */
  storm: number;
  /** rippled mid-level layer (altocumulus) and ice cloud (cirrus), 0-1 */
  alto: number; cirrus: number;
  /** 0-1 each: rain, snow falling, water on the ground */
  rain: number; snow: number; wet: number;
  /** ground fog: extinction at the ground (1/m) and the height it thins over (m) */
  fog: number; fogH: number;
  /** aerosol, in the atmosphere's haze units, as a factor on the page's own */
  haze: number;
  /** m/s, east and north */
  wind: [number, number];
}

const FAIR: Weather = { base: 1300, top: 2500, cover: 0.52, sheet: 0, dens: 1, storm: 0, alto: 0, cirrus: 0.25, rain: 0, snow: 0, wet: 0, fog: 0, fogH: 80, haze: 1, wind: [6.4, 4.8] };
export const WEATHER: Record<string, Weather> = {
  clear: { ...FAIR, cover: 0, cirrus: 0 },
  fair: FAIR,
  highs: { ...FAIR, cover: 0.12, top: 1900, alto: 0.55, cirrus: 0.85 },
  towering: { ...FAIR, base: 1100, top: 5200, cover: 0.48, cirrus: 0.35, haze: 1.15 },
  broken: { ...FAIR, base: 1100, top: 1750, cover: 0.80, sheet: 0.7, cirrus: 0.1 },
  overcast: { ...FAIR, base: 750, top: 1700, cover: 1.25, sheet: 1, dens: 0.8, cirrus: 0, haze: 1.2 },
  rain: { ...FAIR, base: 550, top: 3400, cover: 1.35, sheet: 1, dens: 0.9, cirrus: 0, rain: 0.6, wet: 1, haze: 1.4, wind: [9, 5] },
  storm: { ...FAIR, base: 950, top: 11500, cover: 0.78, dens: 1.7, storm: 1, alto: 0.35, cirrus: 0.2, rain: 1, wet: 0.8, haze: 1.3, wind: [9, 6] },
  snow: { ...FAIR, base: 450, top: 2600, cover: 1.4, sheet: 1, dens: 0.55, cirrus: 0, snow: 0.7, haze: 1.1, wind: [4, 2] },
  fog: { ...FAIR, cover: 0.0, cirrus: 0.5, fog: 0.0042, fogH: 40, haze: 1.2, wind: [1.5, 1] },
};

export function mixWeather(a: Weather, b: Weather, t: number): Weather {
  const o = { ...a } as Record<string, unknown>;
  for (const k of Object.keys(a) as (keyof Weather)[]) {
    if (k === "wind") o.wind = [0, 1].map((i) => a.wind[i] + (b.wind[i] - a.wind[i]) * t);
    else o[k] = (a[k] as number) + ((b[k] as number) - (a[k] as number)) * t;
  }
  return o as unknown as Weather;
}

/** Sunlight the low deck and the layers over it let through, averaged over the sky (atmosphere.wgsl, render_common.wgsl). */
export function meanSun(w: Weather): number {
  const c = Math.min(1, Math.max(0, w.cover)), body = Math.min(1, (w.top - w.base) * w.dens / 900);
  const low = 1 - Math.pow(c, w.sheet > 0.5 ? 1 : 1.7) * (0.55 + 0.42 * body * Math.max(w.sheet, 0.5));
  return Math.max(0.03, low) * highSun(w);
}
export const highSun = (w: Weather) => (1 - 0.28 * w.alto) * (1 - 0.14 * w.cirrus);

export const active = (w: Weather) => w.cover > 0.01 || w.alto > 0.01 || w.cirrus > 0.01 || w.rain > 0.01 || w.snow > 0.01 || w.fog > 1e-5 || w.storm > 0.01;

/** Lightning: when and where from the clock alone, so a frozen capture shows the same flash twice. Returns the glow
 *  (0-1), where it stands (m, region coordinates near the camera) and a seed for the bolt; bolt = it reaches the ground. */
const PER = 49152;
const hash = (x: number, y: number, z: number, f: number): [number, number, number] => {
  // hash3 of clouds.wgsl
  const m = (v: number) => (((v % f) + f) % f) >>> 0;
  let a = (Math.imul(m(x), 1664525) + 1013904223) >>> 0, b = (Math.imul(m(y), 1664525) + 1013904223) >>> 0, c = (Math.imul(m(z), 1664525) + 1013904223) >>> 0;
  const step = () => { a = (a + Math.imul(b, c)) >>> 0; b = (b + Math.imul(c, a)) >>> 0; c = (c + Math.imul(a, b)) >>> 0; };
  step(); a = (a ^ (a >>> 16)) >>> 0; b = (b ^ (b >>> 16)) >>> 0; c = (c ^ (c >>> 16)) >>> 0; step();
  return [(a & 0xffff) / 65535, (b & 0xffff) / 65535, (c & 0xffff) / 65535];
};
const CELLS = 3;
/** Centre and radius of storm cell (i, j) at time 0; must match stormCell() in clouds.wgsl. */
export function stormCell(i: number, j: number): { x: number; y: number; r: number } {
  const h = hash(i, j, 5, CELLS), S = PER / CELLS;
  return { x: (i + 0.25 + 0.5 * h[0]) * S, y: (j + 0.25 + 0.5 * h[1]) * S, r: 3000 + 2600 * h[2] };
}
export interface Flash { glow: number; x: number; y: number; seed: number; bolt: boolean; age: number }
export function lightning(w: Weather, time: number, cam: number[]): Flash {
  const none = { glow: 0, x: 0, y: 0, seed: 0, bolt: false, age: 9 };
  if (w.storm < 0.3) return none;
  const T = 3.7, k = Math.floor(time / T), h = hash(k & 1023, 3, 9, 1024), q = hash(k & 1023, 7, 1, 1024);
  const age = time - (k + 0.6 * h[2]) * T;
  if (age < 0 || age > 0.9) return none;
  // the storm cell nearest the camera three times in four, else one of its neighbours
  const S = PER / CELLS, px = cam[0] - w.wind[0] * time, py = cam[1] - w.wind[1] * time;
  const all: { x: number; y: number; r: number; d: number }[] = [];
  for (let i = -2; i <= 2; i++) for (let j = -2; j <= 2; j++) {
    const ci = Math.floor(px / S) + i, cj = Math.floor(py / S) + j, c = stormCell(((ci % CELLS) + CELLS) % CELLS, ((cj % CELLS) + CELLS) % CELLS);
    const x = c.x + Math.floor(ci / CELLS) * PER, y = c.y + Math.floor(cj / CELLS) * PER;
    all.push({ x, y, r: c.r, d: Math.hypot(x - px, y - py) });
  }
  all.sort((a, b) => a.d - b.d);
  const c = all[h[0] < 0.75 ? 0 : 1 + Math.floor(q[2] * 2.99)];
  const a = q[0] * 6.2832, r = Math.sqrt(q[1]) * c.r * 0.55;
  // a stroke and its return strokes
  const pulse = (t0: number, s: number) => (age < t0 ? 0 : Math.exp(-(age - t0) / s));
  const glow = Math.min(1, pulse(0, 0.07) + 0.8 * pulse(0.11, 0.05) + 0.6 * pulse(0.24 + 0.1 * h[1], 0.12));
  return { glow, x: c.x + Math.cos(a) * r + w.wind[0] * time, y: c.y + Math.sin(a) * r + w.wind[1] * time, seed: k & 1023, bolt: h[1] > 0.45, age };
}
