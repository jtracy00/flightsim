// Per-part rigid transforms for the jet (body frame, float64): pure maths shared by the renderer and the
// headless mesh audit (tools/audit.ts).
import { GEAR_KIN, MOVE_KIN, type JetMesh } from "./geometry.ts";
import type { F18 } from "../sim/f18.ts";

export type M4 = Float64Array;

// ---------------------------------------------------------------- column-major 4x4 helpers (float64)
export const ident = (): M4 => { const m = new Float64Array(16); m[0] = m[5] = m[10] = m[15] = 1; return m; };
export function mmul(a: M4, b: M4): M4 {
  const o = new Float64Array(16);
  for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++) {
    let s = 0;
    for (let k = 0; k < 4; k++) s += a[k * 4 + r] * b[c * 4 + k];
    o[c * 4 + r] = s;
  }
  return o;
}
const trans = (x: number, y: number, z: number): M4 => { const m = ident(); m[12] = x; m[13] = y; m[14] = z; return m; };
function rotAxis(a: number[], t: number): M4 {
  const [x, y, z] = a, c = Math.cos(t), s = Math.sin(t), C = 1 - c;
  const m = ident();
  m[0] = c + x * x * C; m[1] = y * x * C + z * s; m[2] = z * x * C - y * s;
  m[4] = x * y * C - z * s; m[5] = c + y * y * C; m[6] = z * y * C + x * s;
  m[8] = x * z * C + y * s; m[9] = y * z * C - x * s; m[10] = c + z * z * C;
  return m;
}
const about = (p: number[], a: number[], t: number) => mmul(trans(p[0], p[1], p[2]), mmul(rotAxis(a, t), trans(-p[0], -p[1], -p[2])));
type V3n = [number, number, number] | number[];
const sub3 = (a: V3n, b: V3n) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const add3 = (a: V3n, b: V3n) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
const scl3 = (a: V3n, k: number) => [a[0] * k, a[1] * k, a[2] * k];
const dot3 = (a: V3n, b: V3n) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const len3 = (a: V3n) => Math.hypot(a[0], a[1], a[2]);
export const xform = (m: M4, p: V3n) => [0, 1, 2].map((r) => m[r] * p[0] + m[4 + r] * p[1] + m[8 + r] * p[2] + m[12 + r]);
/** rigid transform taking a link authored at pivot p0 along d0 to pivot p1 along d1 (shortest-arc rotation) */
function aim(p0: V3n, p1: V3n, d0: V3n, d1: V3n): M4 {
  const u = scl3(d0, 1 / len3(d0)), v = scl3(d1, 1 / len3(d1));
  const c = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]], sn = len3(c);
  const R = sn < 1e-9 ? ident() : rotAxis(scl3(c, 1 / sn), Math.atan2(sn, dot3(u, v)));
  return mmul(trans(p1[0], p1[1], p1[2]), mmul(R, trans(-p0[0], -p0[1], -p0[2])));
}

/** landing-gear parts (legs, oleos, wheels, braces, jacks, doors), hidden while the gear is fully up */
const GEAR_PART = /^((nose|main)(Leg|Oleo|Wheel|Brace|Jack|Door|Torque)|launchBar)/;

/** Per-part transforms from the flight-model state; id maps part names to indices. */
export function partMatrices(mesh: JetMesh, id: Record<string, number>, s: F18["surf"]): M4[] {
    const P = mesh.parts, D = Math.PI / 180;
    const local: M4[] = P.map(() => ident());
    const rot = (name: string, t: number) => { const k = id[name]; if (k != null) local[k] = about(P[k].pivot, P[k].axis, t); };
    rot("stabR", s.stabR); rot("stabL", s.stabL);
    rot("ailR", s.ailR); rot("ailL", s.ailL);
    rot("tefR", s.tef); rot("tefL", s.tef);
    rot("lefInR", -s.lef); rot("lefInL", -s.lef); rot("lefOutR", -s.lef); rot("lefOutL", -s.lef);
    rot("rudR", -s.rudR); rot("rudL", s.rudL);
    rot("speedbrake", 55 * D * s.speedbrake);
    rot("hook", -38 * D * s.hook);
    rot("canopy", MOVE_KIN.canopy * s.canopy);
    rot("foldR", MOVE_KIN.fold * s.fold); rot("foldL", MOVE_KIN.fold * s.fold);
    rot("probe", MOVE_KIN.probe * s.probe);
    rot("launchBar", MOVE_KIN.launchBar * s.launchBar);
    // gear sequence (s.gear 1 = down): on retraction the legs move first and the doors close over the
    // last 15%; on extension the doors open first, then the legs drop. Main legs swing aft and up while the
    // oleo twists so the wheel lies flat in the nacelle; the nose leg folds forward under the cockpit.
    const g = s.gear;
    const sm = (x: number) => { const t = Math.min(1, Math.max(0, x)); return t * t * (3 - 2 * t); };
    const legUp = 1 - sm((g - 0.12) / 0.88);
    const door = sm(g / 0.15);
    rot("noseLeg", GEAR_KIN.noseRetract * legUp);
    rot("mainLegR", GEAR_KIN.mainRetract * legUp); rot("mainLegL", GEAR_KIN.mainRetract * legUp);
    // forward nose doors and both main doors hang open with the gear down (as on the jet); the aft nose doors
    // swing wide for the leg's travel and close part way once it is down, either side of the strut
    const aftNose = door * (1 - 0.7 * sm((g - 0.9) / 0.1));
    // main bay outboard strip (2026-12-11 pm): the small door at the leg stays open; the aft one, clear of the leg,
    // closes once the gear is down (front_ground / side_ground: nothing hangs outboard aft of the leg)
    const aftOut = door * (1 - sm((g - 0.9) / 0.1));
    rot("noseDoorR", 85 * D * door); rot("noseDoorL", 85 * D * door);
    rot("noseDoorAR", 85 * D * aftNose); rot("noseDoorAL", 85 * D * aftNose);
    rot("mainDoorR", 88 * D * door); rot("mainDoorL", 88 * D * door);
    rot("mainDoorAR", 88 * D * door); rot("mainDoorAL", 88 * D * door);
    // the outboard strip starts ~37 deg up the side wall from its hinge, so 55 deg brings it to hanging plumb
    // (88 swung it out sideways past vertical)
    rot("mainDoorSR", 55 * D * door); rot("mainDoorSL", 55 * D * door);
    rot("mainDoorOR", 55 * D * aftOut); rot("mainDoorOL", 55 * D * aftOut);
    // oleo compression along the (raked) strut, scaled so the wheel rises by the sim's vertical compression;
    // nose-wheel steering / main-wheel retraction twist about it
    const oleo = (name: string, comp: number, steer = 0) => {
      const k = id[name]; if (k == null) return;
      const a = P[k].axis, c = comp / Math.max(0.5, Math.abs(a[2]));
      local[k] = mmul(trans(a[0] * c, a[1] * c, a[2] * c), about(P[k].pivot, a, steer));
    };
    oleo("noseOleo", s.strut[0], -s.steer * (1 - legUp));
    oleo("mainOleoL", s.strut[1], -GEAR_KIN.mainTwist * legUp);
    oleo("mainOleoR", s.strut[2], GEAR_KIN.mainTwist * legUp);
    rot("noseWheel", -s.wheelSpin[0]); rot("mainWheelL", -s.wheelSpin[1]); rot("mainWheelR", -s.wheelSpin[2]);
    // compose the hierarchy (parents precede children)
    const world: M4[] = [];
    P.forEach((p, k) => { world[k] = p.parent >= 0 ? mmul(world[p.parent], local[k]) : local[k]; });
    // gear linkages follow their leg (braces/jacks have no children, so they can be set after composing)
    for (const L of mesh.links) {
      const Pt = xform(world[L.leg], L.P0);
      if (L.kind === "jack") {
        world[L.a] = aim(L.Q, L.Q, sub3(L.P0, L.Q), sub3(Pt, L.Q));
        world[L.b] = aim(L.P0, Pt, sub3(L.Q, L.P0), sub3(L.Q, Pt));
      } else {
        // torque links: the upper pivot rides on the leg (qPart), the hint turns with it
        const Q = L.qPart != null ? xform(world[L.qPart], L.Q) : L.Q;
        const K0 = L.K0!, a = len3(sub3(K0, L.Q)), b = len3(sub3(L.P0, K0));
        const d = sub3(Pt, Q), Ld = Math.min(len3(d), a + b - 1e-6), ud = scl3(d, 1 / len3(d));
        const x = (a * a - b * b + Ld * Ld) / (2 * Ld), e = Math.sqrt(Math.max(0, a * a - x * x));
        const h = L.qPart != null ? sub3(xform(world[L.qPart], L.hint!), xform(world[L.qPart], [0, 0, 0])) : L.hint!, hp = sub3(h, scl3(ud, dot3(h, ud))), hl = len3(hp) || 1;
        const K = add3(add3(Q, scl3(ud, x)), scl3(hp, e / hl));
        world[L.a] = aim(L.Q, Q, sub3(K0, L.Q), sub3(K, Q));
        world[L.b] = aim(K0, K, sub3(L.P0, K0), sub3(Pt, K));
      }
    }
    // gear fully up: the skin is closed over the bays (no wells are cut), so the closed doors would lie on it and
    // z-fight (the blotchy patches under the nacelles and nose in the shaded review renders) and the stowed legs,
    // jacks and braces poke out through it. Collapse them all; they come back as soon as the gear moves.
    // Since 2026-12-11 the master cuts the bays and its doors are the cut-out skin (header bays_cut): they close
    // flush over the openings and stay; only the stowed legs are collapsed.
    if (g <= 0) {
      const zero = new Float64Array(16); zero[15] = 1;
      const keepDoors = !!(mesh as any).header?.bays_cut;
      P.forEach((p, k) => { if (GEAR_PART.test(p.name) && !(keepDoors && /Door/.test(p.name))) world[k] = zero; });
    }
    return world;
  }
