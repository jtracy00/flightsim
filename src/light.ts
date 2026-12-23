// What lights the scene: the sun, and once the last of its twilight has gone the moon (WORKPLAN Phase 16). Every shader
// takes one light, F.sunDir, whose strength and colour are F.wx[5]. A camera or an eye opens up as the light goes, so the
// strength rises while the sun sinks: twilight stays readable and its colours show, and lamps (whose brightness
// does not rise with it) take over from the daylight by themselves.
type V3 = [number, number, number];
const smooth = (a: number, b: number, x: number) => { const t = Math.min(1, Math.max(0, (x - a) / (b - a))); return t * t * (3 - 2 * t); };
/** strength of the sun by its height, degrees: log2 steps between the keys */
const LIFT: [number, number][] = [[8, 0], [4, 0.35], [2, 0.8], [0, 1.6], [-2, 2.9], [-4, 4.5], [-6, 5.8], [-8, 6.3], [-10, 6.0]];
const MOON = 0.11;

export interface Light { dir: V3; E: V3; night: number; sun: V3; moon: V3 }
export function lightFor(sun: V3, moon: V3): Light {
  const el = Math.asin(Math.max(-1, Math.min(1, sun[2]))) * 180 / Math.PI, night = smooth(-4, -11, el);
  if (el > -9.5) {
    let k = 1;
    while (k < LIFT.length - 1 && el < LIFT[k][0]) k++;
    const [a, va] = LIFT[k - 1], [b, vb] = LIFT[k], l = 2 ** (va + (vb - va) * Math.min(1, Math.max(0, (el - a) / (b - a))));
    const E = l * smooth(-9.6, -7.5, el);
    return { dir: sun, E: [E, E, E], night, sun, moon };
  }
  // share of the moon's face in sunlight, and its height
  const face = 0.5 - 0.5 * (sun[0] * moon[0] + sun[1] * moon[1] + sun[2] * moon[2]);
  const m = MOON * (0.12 + 0.88 * face * face) * smooth(-0.02, 0.15, moon[2]) * smooth(-9.4, -12, el) + 0.0006;
  // with the moon down starlight falls from overhead
  const dir: V3 = moon[2] > 0.03 ? moon : [0.1, 0.1, 0.99];
  return { dir, E: [m * 0.92, m, m * 1.1], night, sun, moon };
}
