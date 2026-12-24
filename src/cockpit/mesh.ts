// Procedural mesh builder for the cockpit. Authored in the model frame (s = metres aft of the nose, y right,
// z up, like aircraft/geometry.ts); emitted in the flight model's body frame (FRD about the CG) in the jet's
// vertex layout (STRIDE 14) so aircraft/geometry.ts bakeAO works unchanged:
//   pos3 nrm3 uv2 | ctl mat uvk ao | art pad
// ctl: index into the control transform table (0 = fixed), mat: CMAT id, uvk: 0 none / 1 panel-art atlas /
// 2 display texture (emissive screens) / 3 display texture (reflective dials) / 4 HUD symbology,
// art: art-handle index (+1) until the atlas is packed, then uv is remapped into the atlas.
import { CG_STATION, CG_Z } from "../sim/f18.ts";

export type V3 = [number, number, number];
export const STRIDE = 14;

/** cockpit materials (>= 20 so they never collide with the exterior MAT ids bakeAO looks at) */
export const CMAT = {
  grey: 20,      // dark gull grey paint (FS 36231-ish), with atlas legends
  black: 21,     // lusterless black (display bezels, UFC, glareshield), with atlas legends
  screen: 22,    // emissive display glass (DDI / MPCD / UFC windows / IFEI)
  rubber: 23,    // grips, boots, button caps without legends
  olive: 24,     // seat cushion / back fabric
  metal: 25,     // bare / anodised metal (seat rails, pedals, hinges)
  stripe: 26,    // yellow/black ejection handle stripes
  knob: 27,      // black plastic knob with white index (index drawn by uv.x == 0 line)
  combiner: 28,  // HUD combiner glass (blended pass)
  cap: 29,       // button cap with a legend from the atlas
  lamp: 30,      // indicator legend: lit by control state
  webbing: 31,   // harness straps
  light: 32,     // light grey paint (sills, side walls)
  floor: 33,     // floor / non-skid
  dial: 34,      // round dial face (albedo from the display texture) under a glass cover
  red: 35,       // red handle / guard
  helmetish: 36, // headbox (black with yellow markings)
  suit: 37,      // flight suit / G-suit (sage green Nomex)
  boot: 38,      // flight boots (black leather)
  ufcglass: 39,  // UFC scratchpad / option windows: display glass with the dark green tint seen unlit (hd_front_2)
  grip: 40,      // stick and throttle grips: worn black paint over cast metal, fine stipple, polished wear
  rope: 41,      // ejection loop: twisted yellow / black rope (uv: x round the rope, y along it)
  yellow: 42,    // solid yellow handles
  mesh: 43,      // seat pads: green waffle-weave spacer mesh
  blue: 44,      // blue-violet lanyard webbing
  green: 45,     // bright green safety hook
  brush: 46,     // throttle-slot brush seals
  hood: 47,      // glareshield: black leather-grain cover
  dgrey: 49,     // dark grey boxes (HUD control box, camera, arch feet)
  lens: 48,      // HUD collimator lens (amber-green coating)
} as const;

export const UVK = { none: 0, art: 1, screen: 2, dial: 3, hud: 4 } as const;

/** model frame -> body frame (same as sim/f18 modelToBody) */
const toBody = (p: V3): V3 => [CG_STATION - p[0], p[1], -(p[2] - CG_Z)];
const nToBody = (n: V3): V3 => [-n[0], n[1], -n[2]];

export const add = (a: V3, b: V3): V3 => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
export const sub = (a: V3, b: V3): V3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
export const mul = (a: V3, k: number): V3 => [a[0] * k, a[1] * k, a[2] * k];
export const dot = (a: V3, b: V3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
export const cross = (a: V3, b: V3): V3 => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
export const norm = (a: V3): V3 => { const l = Math.hypot(a[0], a[1], a[2]) || 1; return [a[0] / l, a[1] / l, a[2] / l]; };
export const lerp = (a: number, b: number, t: number) => a + (b - a) * t;

/** An oriented frame on a surface: origin o, u (right as the pilot sees it), v (up), n (out, toward the pilot). */
export interface Frame { o: V3; u: V3; v: V3; n: V3 }

/** Panel frame from yaw (normal swings toward +y) and tilt-back (normal gains +z), degrees. */
export function panelFrame(o: V3, yawDeg = 0, tiltDeg = 0): Frame {
  const y = yawDeg * Math.PI / 180, t = tiltDeg * Math.PI / 180;
  const n: V3 = [Math.cos(t) * Math.cos(y), Math.cos(t) * Math.sin(y), Math.sin(t)];
  const u: V3 = [-Math.sin(y), Math.cos(y), 0];
  return { o, u, v: cross(n, u), n };
}
/** point in a frame: a along u, b along v, c along n */
export const at = (f: Frame, a: number, b: number, c = 0): V3 => add(add(add(f.o, mul(f.u, a)), mul(f.v, b)), mul(f.n, c));
/** sub-frame offset within a frame (same orientation) */
export const offset = (f: Frame, a: number, b: number, c = 0): Frame => ({ ...f, o: at(f, a, b, c) });

export interface ArtReq { w: number; h: number; draw: (g: CanvasRenderingContext2D, w: number, h: number) => void }

export interface Style { mat: number; ctl?: number; uvk?: number; art?: number }

export class MeshBuilder {
  v: number[] = [];
  i: number[] = [];
  /** art requests; a vertex's art slot holds (index + 1) */
  art: ArtReq[] = [];
  /** named groups (Blender objects): the group index goes in each vertex's last slot */
  groups: string[] = ["Tub"];
  private cur = 0;
  /** following geometry belongs to this group (a group can be re-opened) */
  group(name: string) {
    const k = this.groups.indexOf(name);
    this.cur = k >= 0 ? k : this.groups.push(name) - 1;
  }
  get nv() { return this.v.length / STRIDE; }

  /** request an atlas region drawn at load; returns the handle for Style.art */
  addArt(wM: number, hM: number, draw: ArtReq["draw"], pxPerM = 2600): number {
    this.art.push({ w: Math.max(4, Math.ceil(wM * pxPerM)), h: Math.max(4, Math.ceil(hM * pxPerM)), draw });
    return this.art.length - 1;
  }

  vert(p: V3, n: V3, uv: [number, number], s: Style) {
    const b = toBody(p), nb = nToBody(n);
    this.v.push(b[0], b[1], b[2], nb[0], nb[1], nb[2], uv[0], uv[1], s.ctl ?? 0, s.mat, s.uvk ?? (s.art != null ? UVK.art : 0), 1, s.art != null ? s.art + 1 : 0, this.cur);
    return this.nv - 1;
  }

  /** quad p0 (u0 v0) p1 (u1 v0) p2 (u1 v1) p3 (u0 v1); normal from the winding unless given */
  quad(p0: V3, p1: V3, p2: V3, p3: V3, s: Style, uv: [number, number, number, number] = [0, 0, 1, 1], n?: V3) {
    const nn = n ?? norm(cross(sub(p1, p0), sub(p3, p0)));
    const a = this.vert(p0, nn, [uv[0], uv[3]], s), b = this.vert(p1, nn, [uv[2], uv[3]], s);
    const c = this.vert(p2, nn, [uv[2], uv[1]], s), d = this.vert(p3, nn, [uv[0], uv[1]], s);
    this.i.push(a, b, c, a, c, d);
  }

  /** flat rectangle on a frame, centred at (a, b), size w x h, lifted c along n; uv 0..1 top-left origin */
  rect(f: Frame, a: number, b: number, w: number, h: number, s: Style, c = 0, uv: [number, number, number, number] = [0, 0, 1, 1]) {
    this.quad(at(f, a - w / 2, b - h / 2, c), at(f, a + w / 2, b - h / 2, c), at(f, a + w / 2, b + h / 2, c), at(f, a - w / 2, b + h / 2, c), s, uv, f.n);
  }

  /** grid of rows of points (each row same length); smooth normals; flip reverses winding */
  grid(rows: V3[][], s: Style, flip = false, uvOf?: (i: number, j: number) => [number, number]) {
    const R = rows.length, C = rows[0].length, base = this.nv;
    for (let i = 0; i < R; i++) for (let j = 0; j < C; j++) {
      const pa = rows[Math.max(0, i - 1)][j], pb = rows[Math.min(R - 1, i + 1)][j];
      const pc = rows[i][Math.max(0, j - 1)], pd = rows[i][Math.min(C - 1, j + 1)];
      let n = norm(cross(sub(pd, pc), sub(pb, pa)));
      if (flip) n = mul(n, -1);
      this.vert(rows[i][j], n, uvOf ? uvOf(i, j) : [j / (C - 1), i / (R - 1)], s);
    }
    for (let i = 0; i < R - 1; i++) for (let j = 0; j < C - 1; j++) {
      const a = base + i * C + j, b = a + 1, c = a + C + 1, d = a + C;
      if (flip) this.i.push(a, c, b, a, d, c); else this.i.push(a, b, c, a, c, d);
    }
  }

  /**
   * Rounded box in frame f: half extents (hu, hv, hn) along u/v/n, edge radius r, centred at (a, b, c).
   * frontArt: atlas region mapped onto the +n face (and its rounded rim, clamped).
   */
  rbox(f: Frame, a: number, b: number, c: number, hu: number, hv: number, hn: number, r: number, s: Style, frontStyle?: Style) {
    r = Math.min(r, hu, hv, hn);
    const L = (h: number) => [-h, -(h - 0.29 * r), -(h - 0.71 * r), -(h - r), h - r, h - 0.71 * r, h - 0.29 * r, h];
    const LU = L(hu), LV = L(hv), LN = L(hn);
    const ctr = at(f, a, b, c);
    const place = (x: number, y: number, z: number): [V3, V3] => {
      const cx = Math.max(-(hu - r), Math.min(hu - r, x)), cy = Math.max(-(hv - r), Math.min(hv - r, y)), cz = Math.max(-(hn - r), Math.min(hn - r, z));
      let d: V3 = [x - cx, y - cy, z - cz];
      const dl = Math.hypot(...d);
      let px = x, py = y, pz = z;
      let n: V3;
      if (dl > 1e-9) { d = mul(d, 1 / dl); px = cx + d[0] * r; py = cy + d[1] * r; pz = cz + d[2] * r; n = d; }
      else n = [0, 0, 1];
      const P = add(add(add(ctr, mul(f.u, px)), mul(f.v, py)), mul(f.n, pz));
      const N = norm(add(add(mul(f.u, n[0]), mul(f.v, n[1])), mul(f.n, n[2])));
      return [P, N];
    };
    // six faces, each an 8x8 grid over the two free axes
    const faces: [number, number, number, number][] = [   // axis fixed, sign, axis a, axis b
      [2, 1, 0, 1], [2, -1, 1, 0], [0, 1, 1, 2], [0, -1, 2, 1], [1, 1, 2, 0], [1, -1, 0, 2],
    ];
    const lists = [LU, LV, LN], halves = [hu, hv, hn];
    for (const [ax, sg, ia, ib] of faces) {
      const st = ax === 2 && sg > 0 && frontStyle ? frontStyle : s;
      const base = this.nv;
      const A = lists[ia], B = lists[ib];
      for (let j = 0; j < B.length; j++) for (let k = 0; k < A.length; k++) {
        const q = [0, 0, 0];
        q[ax] = sg * halves[ax]; q[ia] = A[k]; q[ib] = B[j];
        const [P, N] = place(q[0], q[1], q[2]);
        // front-face uv: u across, v down (top-left origin), clamped onto the flat part
        const uu = Math.max(0, Math.min(1, (q[0] + hu) / (2 * hu))), vv = Math.max(0, Math.min(1, 1 - (q[1] + hv) / (2 * hv)));
        this.vert(P, N, [uu, vv], st);
      }
      const C = A.length;
      for (let j = 0; j < B.length - 1; j++) for (let k = 0; k < C - 1; k++) {
        const p0 = base + j * C + k, p1 = p0 + 1, p2 = p0 + C + 1, p3 = p0 + C;
        this.i.push(p0, p1, p2, p0, p2, p3);
      }
    }
  }

  /** cylinder along frame n from c0 to c1 (n offsets), radius r0 -> r1, at (a, b); caps optional; uv.x = angle/2pi */
  cyl(f: Frame, a: number, b: number, c0: number, c1: number, r0: number, r1: number, s: Style, seg = 20, capTop?: Style | false, capBot = false) {
    const base = this.nv;
    const ring = (c: number, r: number, k: number): [V3, V3] => {
      const t = k / seg * Math.PI * 2;
      const dir = add(mul(f.u, Math.sin(t)), mul(f.v, Math.cos(t)));
      const slope = (r0 - r1) / Math.max(1e-6, c1 - c0);
      return [add(at(f, a, b, c), mul(dir, r)), norm(add(dir, mul(f.n, slope)))];
    };
    for (let k = 0; k <= seg; k++) {
      const [p0, n0] = ring(c0, r0, k), [p1, n1] = ring(c1, r1, k);
      this.vert(p0, n0, [k / seg, 1], s);
      this.vert(p1, n1, [k / seg, 0], s);
    }
    for (let k = 0; k < seg; k++) { const q = base + k * 2; this.i.push(q, q + 2, q + 3, q, q + 3, q + 1); }
    const cap = (c: number, r: number, n: V3, st: Style, flip: boolean) => {
      const cb = this.nv;
      this.vert(at(f, a, b, c), n, [0.5, 0.5], st);
      for (let k = 0; k <= seg; k++) {
        const t = k / seg * Math.PI * 2;
        this.vert(add(at(f, a, b, c), add(mul(f.u, Math.sin(t) * r), mul(f.v, Math.cos(t) * r))), n, [0.5 + 0.5 * Math.sin(t), 0.5 - 0.5 * Math.cos(t)], st);
      }
      for (let k = 0; k < seg; k++) flip ? this.i.push(cb, cb + 2 + k, cb + 1 + k) : this.i.push(cb, cb + 1 + k, cb + 2 + k);
    };
    if (capTop !== false && capTop !== undefined) cap(c1, r1, f.n, capTop, false);
    else if (capTop === undefined) cap(c1, r1, f.n, s, false);
    if (capBot) cap(c0, r0, mul(f.n, -1), s, true);
  }

  /** tube through a polyline of centres with radii (for grips, handles, hoses) */
  tube(pts: V3[], radii: number[], s: Style, seg = 14, up: V3 = [0, 0, 1]) {
    const rows: V3[][] = [];
    for (let k = 0; k < pts.length; k++) {
      const t = norm(sub(pts[Math.min(pts.length - 1, k + 1)], pts[Math.max(0, k - 1)]));
      let ax = cross(t, up);
      if (Math.hypot(...ax) < 1e-3) ax = cross(t, [1, 0, 0]);
      ax = norm(ax);
      const ay = cross(ax, t);
      const row: V3[] = [];
      for (let j = 0; j <= seg; j++) { const a = j / seg * Math.PI * 2; row.push(add(pts[k], add(mul(ax, Math.cos(a) * radii[k]), mul(ay, Math.sin(a) * radii[k])))); }
      rows.push(row);
    }
    this.grid(rows, s, true);
  }
}
