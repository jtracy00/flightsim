// Panel map for the F/A-18C skin (2026-12-10): real panel divisions instead of a regular grid.
//
// One 4096 x 4096 atlas drawn on a canvas at load (offline), sampled tri-planar in the shader from the rest-pose
// model position: three orthographic projections share it,
//   TOP    rows 0..1471     (s, |y|)  upward-facing skin (fuselage top, LEX, wing / stab tops)
//   BOTTOM rows 1472..2943  (s, |y|)  downward-facing skin
//   SIDE   rows 2944..4095  (s, z)    sideways-facing skin (fuselage sides, intakes, nacelles, fins)
// Left and right share the map (|y|, and the side view is the same from both sides). Channels:
//   R  seam: the groove between two panels (door gaps wider and darker than structural butt joints)
//   G  fastener heads (rows along the seams, the spars and the ribs)
//   B  panel tone: 0.5 neutral; doors repainted at different times sit a little lighter or darker,
//      fresh touch-up patches lighter and bluer (> 0.75)
// The shader turns R into a groove (normal bevel + darkening + dirt carried aft of it), so seams read as cuts in
// the skin rather than lines drawn on it. Mips fade them with distance.
//
// Layout from the reference photos (blender/refs/photos, fitted cameras in blender/build/photo): radome bulkhead at
// FS 127 (s 1.67, side_ground; the loft sheet's first section), engine-bay doors and the touch-up panel on the
// nacelle tops (top_clean), avionics doors on the nose sides (side_ground), underside access doors
// (under, under_clean), wing spar / rib fastener rows (top_clean, top_34_flight). Registered against orthographic
// renders of the exported jet: tools/panels/ortho.py + grid.py, overlay check tools/panels/overlay.py.
// (top_3q is a video-game screenshot, not a photo: it is not evidence for anything here. rear_34 is a Super Hornet.)
import { FIN } from "./geometry.ts";

export const PANEL = {
  N: 4096, S0: -0.1, K: 17.6 / 4096,
  TOP_H: 1472, ROW_BOT: 1472, ROW_SIDE: 2944, SIDE_H: 1152, Z_TOP: 3.35,
} as const;

type View = "top" | "bot" | "side";
type P2 = [number, number];   // (s, v): v = |y| (top, bottom) or z (side)

const D = Math.PI / 180;
const lerp = (a: number, b: number, t: number) => a + (b - a) * t;

// deterministic pseudo-random (panel tones must not change between loads)
let seed = 12345;
const rnd = () => { seed = (seed * 1103515245 + 12345) & 0x7fffffff; return seed / 0x7fffffff; };

// ---------------------------------------------------------------- planform helpers (model frame)
// wing: LE s = 7.99 + tan(26.7) y, chord 4.82 - 0.5477 y (geometry.ts wingLE / wingC)
const wingLE = (y: number) => 7.99 + Math.tan(26.7 * D) * y;
const wingC = (y: number) => 4.82 - (4.82 - 1.69) * (y / 5.715);
const wing = (y: number, x: number): P2 => [wingLE(y) + x * wingC(y), y];
// stabilator: LE 13.54 -> 15.92 over |y| 0.98 -> 3.29, TE as geometry.ts
const stabLE = (y: number) => lerp(13.54, 15.92, (y - 0.98) / (3.29 - 0.98));
const stabTE = (y: number) => (y <= 3.05 ? Math.min(16.09 + 0.47 * (y - 0.98), 16.97) : lerp(16.97, 16.86, (y - 3.05) / 0.24));
const stab = (y: number, x: number): P2 => [lerp(stabLE(y), stabTE(y), x), y];
// fin in the side projection (canted 20 deg: z = root z + u H cos 20)
const fin = (u: number, x: number): P2 => {
  const le = lerp(FIN.root[0], FIN.leTip, u), c = lerp(FIN.cRoot, FIN.cTip, u);
  return [le + x * c, FIN.root[2] + u * FIN.H * Math.cos(FIN.cant * D)];
};

// ---------------------------------------------------------------- drawing
class Painter {
  g!: OffscreenCanvasRenderingContext2D;
  view: View = "top";
  px(p: P2): P2 {
    const x = (p[0] - PANEL.S0) / PANEL.K;
    if (this.view === "side") return [x, PANEL.ROW_SIDE + (PANEL.Z_TOP - p[1]) / PANEL.K];
    return [x, (this.view === "bot" ? PANEL.ROW_BOT : 0) + p[1] / PANEL.K];
  }
  region(v: View) {
    this.view = v;
    const g = this.g;
    g.restore(); g.save();
    const y0 = v === "top" ? 0 : v === "bot" ? PANEL.ROW_BOT : PANEL.ROW_SIDE;
    const h = v === "side" ? PANEL.SIDE_H : PANEL.TOP_H;
    g.beginPath(); g.rect(0, y0, PANEL.N, h); g.clip();
  }
  path(pts: P2[], closed: boolean) {
    const g = this.g;
    g.beginPath();
    pts.forEach((p, k) => { const [x, y] = this.px(p); if (k === 0) g.moveTo(x, y); else g.lineTo(x, y); });
    if (closed) g.closePath();
  }
}
const P = new Painter();

/** seam stroke: w = gap width in mm, k = depth 0..1 */
function stroke(pts: P2[], closed: boolean, w: number, k: number) {
  const g = P.g;
  g.globalCompositeOperation = "lighter";
  g.strokeStyle = `rgb(${Math.round(255 * k)},0,0)`;
  g.lineWidth = Math.max(0.85, w / 1000 / PANEL.K);
  g.lineJoin = "round"; g.lineCap = "round";
  P.path(pts, closed); g.stroke();
}

/** points every `pitch` metres along a polyline (closed or open), offset `off` metres to its left */
function along(pts: P2[], closed: boolean, pitch: number, off = 0, skipEnds = 0): P2[] {
  const q = closed ? [...pts, pts[0]] : pts;
  const out: P2[] = [];
  let carry = pitch * 0.5 + skipEnds;
  let total = 0;
  for (let k = 0; k + 1 < q.length; k++) total += Math.hypot(q[k + 1][0] - q[k][0], q[k + 1][1] - q[k][1]);
  let walked = 0;
  for (let k = 0; k + 1 < q.length; k++) {
    const a = q[k], b = q[k + 1];
    const L = Math.hypot(b[0] - a[0], b[1] - a[1]);
    if (L < 1e-9) continue;
    const tx = (b[0] - a[0]) / L, ty = (b[1] - a[1]) / L;
    let d = carry;
    while (d <= L) {
      if (closed || (walked + d <= total - skipEnds)) out.push([a[0] + tx * d - ty * off, a[1] + ty * d + tx * off]);
      d += pitch;
    }
    carry = d - L; walked += L;
  }
  return out;
}

/** fastener heads along a polyline, at `off` (one row) or at +-off (two rows) */
function rivets(pts: P2[], closed: boolean, opts: { pitch?: number; off?: number; both?: boolean; r?: number; k?: number } = {}) {
  const pitch = opts.pitch ?? 0.035, off = opts.off ?? 0, r = Math.max(0.6, (opts.r ?? 0.0026) / PANEL.K);
  const g = P.g;
  g.globalCompositeOperation = "lighter";
  g.fillStyle = `rgb(0,${Math.round(255 * (opts.k ?? 0.9))},0)`;
  const rows = opts.both ? [off, -off] : [off];
  for (const o of rows) for (const p of along(pts, closed, pitch, o)) {
    const [x, y] = P.px(p);
    g.beginPath(); g.arc(x, y, r, 0, Math.PI * 2); g.fill();
  }
}

/** panel tone fill (source-over into B) */
function tone(pts: P2[], b: number) {
  const g = P.g;
  g.globalCompositeOperation = "source-over";
  g.fillStyle = `rgb(0,0,${Math.round(255 * Math.min(1, Math.max(0, b)))})`;
  P.path(pts, true); g.fill();
}

/** convex polygon with rounded corners (r metres), sampled */
function roundPoly(pts: P2[], r: number, n = 5): P2[] {
  if (r <= 0) return pts;
  const out: P2[] = [];
  const N = pts.length;
  for (let k = 0; k < N; k++) {
    const a = pts[(k + N - 1) % N], b = pts[k], c = pts[(k + 1) % N];
    const la = Math.hypot(a[0] - b[0], a[1] - b[1]), lc = Math.hypot(c[0] - b[0], c[1] - b[1]);
    const rr = Math.min(r, la * 0.45, lc * 0.45);
    const p0: P2 = [b[0] + (a[0] - b[0]) / la * rr, b[1] + (a[1] - b[1]) / la * rr];
    const p1: P2 = [b[0] + (c[0] - b[0]) / lc * rr, b[1] + (c[1] - b[1]) / lc * rr];
    for (let j = 0; j <= n; j++) {
      const t = j / n;
      // quadratic Bezier through the corner: close to a circular fillet for the small radii used here
      out.push([(1 - t) * (1 - t) * p0[0] + 2 * t * (1 - t) * b[0] + t * t * p1[0], (1 - t) * (1 - t) * p0[1] + 2 * t * (1 - t) * b[1] + t * t * p1[1]]);
    }
  }
  return out;
}
/** inset a convex polygon by d (metres) toward its centroid along the edge normals */
function inset(pts: P2[], d: number): P2[] {
  const N = pts.length;
  let area = 0;
  for (let k = 0; k < N; k++) { const a = pts[k], b = pts[(k + 1) % N]; area += a[0] * b[1] - b[0] * a[1]; }
  const sg = area > 0 ? 1 : -1;
  const lines = pts.map((a, k) => {
    const b = pts[(k + 1) % N];
    const L = Math.hypot(b[0] - a[0], b[1] - a[1]);
    const nx = -(b[1] - a[1]) / L * sg, ny = (b[0] - a[0]) / L * sg;   // inward normal
    return { a: [a[0] + nx * d, a[1] + ny * d] as P2, t: [(b[0] - a[0]) / L, (b[1] - a[1]) / L] as P2 };
  });
  return lines.map((l, k) => {
    const m = lines[(k + N - 1) % N];
    // intersect m (previous edge) with l
    const den = m.t[0] * l.t[1] - m.t[1] * l.t[0];
    if (Math.abs(den) < 1e-9) return l.a;
    const wx = l.a[0] - m.a[0], wy = l.a[1] - m.a[1];
    const u = (wx * l.t[1] - wy * l.t[0]) / den;
    return [m.a[0] + m.t[0] * u, m.a[1] + m.t[1] * u] as P2;
  });
}

const rect = (s0: number, v0: number, s1: number, v1: number): P2[] => [[s0, v0], [s1, v0], [s1, v1], [s0, v1]];

interface DoorOpts { r?: number; w?: number; k?: number; tone?: number; pitch?: number; inset?: number; rivets?: boolean }
/** removable access door: rounded outline, gap groove, a fastener row just inside the edge, its own paint tone */
function door(corners: P2[], o: DoorOpts = {}) {
  const r = o.r ?? 0.03;
  const out = roundPoly(corners, r);
  tone(out, o.tone ?? 0.5 + (rnd() - 0.5) * 0.16);
  stroke(out, true, o.w ?? 2.2, o.k ?? 0.95);
  if (o.rivets !== false) {
    const ins = o.inset ?? 0.014;
    rivets(roundPoly(inset(corners, ins), Math.max(0.004, r - ins)), true, { pitch: o.pitch ?? 0.032 });
  }
}
/** structural butt joint: fine groove with a fastener row each side */
function seam(pts: P2[], o: { w?: number; k?: number; rivets?: boolean; off?: number; pitch?: number; closed?: boolean } = {}) {
  stroke(pts, o.closed ?? false, o.w ?? 1.3, o.k ?? 0.7);
  if (o.rivets !== false) rivets(pts, o.closed ?? false, { both: true, off: o.off ?? 0.013, pitch: o.pitch ?? 0.03 });
}
/** fastener row only (spars, ribs, stringers under a one-piece skin) */
function row(pts: P2[], o: { pitch?: number; both?: boolean; off?: number; k?: number } = {}) {
  rivets(pts, false, { pitch: o.pitch ?? 0.038, both: o.both, off: o.off ?? 0.011, k: o.k ?? 0.75 });
}
/** touch-up patch: fresh paint, no seam of its own */
function patch(pts: P2[], b = 0.85) { tone(roundPoly(pts, 0.02), b); }

/** line in a planform's (span, chord) parameters, sampled so it follows curved mappings */
function pf(f: (a: number, b: number) => P2, a0: number, b0: number, a1: number, b1: number, n = 12): P2[] {
  const out: P2[] = [];
  for (let k = 0; k <= n; k++) out.push(f(lerp(a0, a1, k / n), lerp(b0, b1, k / n)));
  return out;
}
const pfQuad = (f: (a: number, b: number) => P2, a0: number, a1: number, b0: number, b1: number): P2[] => [f(a0, b0), f(a0, b1), f(a1, b1), f(a1, b0)];

// ---------------------------------------------------------------- layout
// half-width of the upper body in plan (LEX edge forward of the wing, nacelle side aft), for limiting frames
const bodyHalf = (s: number) => {
  const k: P2[] = [[0, 0], [1, 0.3], [2, 0.42], [3, 0.5], [3.5, 0.55], [4, 0.62], [5, 0.75], [6, 0.85], [7, 0.95], [8, 1.04], [9, 1.1], [12.8, 1.05], [14, 0.98], [15, 0.88], [15.5, 0.8], [16.6, 0.6]];
  for (let i = 0; i + 1 < k.length; i++) if (s <= k[i + 1][0]) return lerp(k[i][1], k[i + 1][1], (s - k[i][0]) / (k[i + 1][0] - k[i][0]));
  return 0.6;
};
const RADOME = 1.67;

/** big skins between seams get their own slight tone (no outline of their own) */
function skinTones(view: View) {
  P.region(view);
  const fus = [1.67, 2.95, 4.55, 6.05, 7.55, 8.8, 9.95, 11.0, 11.9, 12.4, 13.4, 14.3, 15.18];
  for (let k = 0; k + 1 < fus.length; k++) tone(rect(fus[k], -0.1, fus[k + 1], view === "side" ? 3.0 : 1.12), 0.5 + (rnd() - 0.5) * 0.1);
  if (view === "side") { for (let k = 0; k + 1 < fus.length; k++) tone(rect(fus[k], -1.6, fus[k + 1], 0.12), 0.5 + (rnd() - 0.5) * 0.1); return; }
  tone(pfQuad(wing, 1.06, 3.58, 0.155, 1.0), 0.5 + (rnd() - 0.5) * 0.08);
  tone(pfQuad(wing, 3.58, 5.7, 0.155, 1.0), 0.5 + (rnd() - 0.5) * 0.08);
  tone(pfQuad(wing, 1.06, 5.7, 0.0, 0.155), 0.5 + (rnd() - 0.5) * 0.08);
}

function drawTop() {
  P.region("top");
  // ---- forebody
  seam([[RADOME, 0], [RADOME, 0.5]], { w: 2.4, k: 1.0, rivets: false });
  rivets([[RADOME + 0.018, 0], [RADOME + 0.018, 0.5]], false, { pitch: 0.03 });
  // gun-bay door over the M61 (top_clean: the louvred gas vents sit on it just aft of the radome)
  door(rect(RADOME + 0.05, -0.1, 2.88, 0.24), { r: 0.04, w: 2.6 });
  seam([[2.95, 0], [2.95, 0.5]]);
  door(rect(3.0, 0.08, 3.32, 0.3), { r: 0.03 });
  // LEX tops: chordwise joints, the LEX edge strip, and the slot-door area ahead of the wing root
  for (const s of [4.55, 6.05, 7.55]) seam([[s, bodyHalf(s) - 0.42], [s, bodyHalf(s) - 0.02]]);
  seam(pf((s) => [s, bodyHalf(s) - 0.05], 3.6, 0, 8.8, 0, 24), { w: 1.0, k: 0.55, off: 0.012 });
  door(rect(7.05, 0.66, 7.95, 0.9), { r: 0.025 });
  door(rect(5.0, 0.58, 5.55, 0.68), { r: 0.015, rivets: false });
  // canopy rail to the spine: sill joint aft of the canopy, spine doors (top_3q: fastener-outlined rectangles)
  seam([[6.62, 0], [6.62, 0.42]], { w: 1.6, k: 0.8 });
  door(rect(6.7, -0.1, 7.55, 0.2), { r: 0.04 });
  door(rect(7.65, 0.04, 8.75, 0.32), { r: 0.04 });
  door(rect(8.85, -0.1, 9.85, 0.16), { r: 0.05 });
  door(rect(10.0, 0.05, 11.0, 0.3), { r: 0.04 });
  door(rect(11.05, -0.1, 11.85, 0.2), { r: 0.03 });
  for (const s of [8.8, 9.95, 11.0]) seam([[s, 0.3], [s, 0.62]], { k: 0.6 });
  seam(pf((s) => [s, 0.36 + 0.02 * Math.sin(s)], 6.7, 0, 11.85, 0, 20), { w: 1.1, k: 0.5 });
  // upper fuselage beside the spine over the wing root: one-piece skins with frame rows
  for (const s of [8.15, 9.3, 10.45, 11.55]) row([[s, 0.38], [s, Math.min(1.0, bodyHalf(s) - 0.05)]]);
  // ---- aft body: engine-bay doors on the nacelle tops between and outboard of the fins (top_clean, aft_close)
  seam([[11.9, 0.3], [11.9, 1.0]], { w: 1.8, k: 0.85 });
  door(rect(11.95, 0.36, 12.36, 0.82), { r: 0.025, tone: 0.86 });   // the fresh-paint panel (top_clean)
  door(rect(12.42, 0.32, 13.36, 0.9), { r: 0.03, w: 2.6 });
  door(rect(13.42, 0.32, 14.24, 0.88), { r: 0.03, w: 2.6 });
  door(rect(14.3, 0.32, 14.86, 0.82), { r: 0.025, w: 2.4 });
  seam([[14.92, 0.2], [14.92, 0.8]], { w: 1.6, k: 0.8 });
  seam(pf((s) => [s, 0.27], 12.0, 0, 15.2, 0, 10), { w: 1.2, k: 0.6 });
  seam([[15.18, 0], [15.18, 0.8]], { w: 2.4, k: 1.0, rivets: false });   // ahead of the metal ring
  // deck between the engines aft of the speed brake
  door(rect(13.35, -0.1, 14.2, 0.18), { r: 0.03 });
  door(rect(14.3, -0.1, 15.1, 0.16), { r: 0.03 });

  // ---- wing (upper): one-piece machined skins: spar and rib fastener rows, a few access panels
  const Y0 = 1.06, FOLD = 3.58, YT = 5.7;
  seam(pf(wing, Y0, 0.0, Y0, 1.0, 6), { w: 1.6, k: 0.8 });                         // root fairing joint
  for (const [a, b] of [[Y0, FOLD - 0.01], [FOLD + 0.01, YT]] as P2[]) {
    for (const x of [0.17, 0.34, 0.5, 0.66]) row(pf(wing, a, x, b, x), { both: x === 0.17 || x === 0.66, off: 0.012 });
    seam(pf(wing, a, 0.155, b, 0.155, 12), { w: 1.0, k: 0.5, rivets: false });       // LEF hinge line
  }
  seam(pf(wing, FOLD, 0, FOLD, 1, 8), { w: 2.0, k: 0.9 });                            // fold joint
  for (const y of [1.65, 2.25, 2.95, 4.2, 4.85, 5.35]) row(pf(wing, y, 0.17, y, 0.66, 8));
  door(pfQuad(wing, 1.3, 1.62, 0.24, 0.42), { r: 0.03 });
  door(pfQuad(wing, 2.0, 2.3, 0.54, 0.64), { r: 0.025 });
  door(pfQuad(wing, 2.65, 2.95, 0.36, 0.48), { r: 0.025 });
  door(pfQuad(wing, 3.1, 3.42, 0.55, 0.65), { r: 0.02 });
  door(pfQuad(wing, 4.35, 4.62, 0.3, 0.44), { r: 0.02 });
  door(pfQuad(wing, 5.0, 5.3, 0.5, 0.62), { r: 0.02 });
  // flap / aileron / LEF skins: rib rows
  for (const y of [1.6, 2.1, 2.6, 3.1]) row(pf(wing, y, 0.74, y, 0.97, 4), { pitch: 0.045 });
  for (const y of [4.1, 4.6, 5.05]) row(pf(wing, y, 0.8, y, 0.97, 4), { pitch: 0.045 });
  for (const y of [2.8, 4.6]) seam(pf(wing, y, 0.01, y, 0.15, 3), { w: 1.0, k: 0.5 });
  // ---- stabilator (upper)
  seam(pf(stab, 1.12, 0, 1.12, 1, 6), { w: 1.2, k: 0.6 });
  for (const x of [0.12, 0.32, 0.58]) row(pf(stab, 1.12, x, 3.2, x, 12), { pitch: 0.04 });
  for (const y of [1.7, 2.4]) row(pf(stab, y, 0.12, y, 0.9, 6), { pitch: 0.045 });
  door(pfQuad(stab, 1.4, 1.65, 0.4, 0.55), { r: 0.02 });
}

function drawBottom() {
  P.region("bot");
  seam([[RADOME, 0], [RADOME, 0.5]], { w: 2.4, k: 1.0, rivets: false });
  rivets([[RADOME + 0.018, 0], [RADOME + 0.018, 0.5]], false, { pitch: 0.03 });
  // forward avionics / gun ammunition doors under the nose (under_clean, under_34_tanks)
  door(rect(1.75, -0.1, 2.6, 0.2), { r: 0.04 });
  door(rect(2.68, -0.1, 3.55, 0.17), { r: 0.04 });
  door(rect(2.7, 0.24, 3.6, 0.42), { r: 0.03 });
  seam([[3.65, 0], [3.65, 0.55]]);
  // nose-gear bay doors
  door(rect(3.75, 0.0, 5.05, 0.21), { r: 0.02, w: 2.8, k: 1.0 });
  seam([[3.75, 0], [5.05, 0]], { w: 2.4, k: 0.9, rivets: false });
  door(rect(5.15, -0.1, 6.3, 0.19), { r: 0.04 });
  door(rect(5.2, 0.26, 6.2, 0.5), { r: 0.03 });
  // belly between the intakes
  for (const s of [6.4, 7.5, 8.6, 9.7, 10.8]) seam([[s, 0], [s, 0.48]], { k: 0.65 });
  door(rect(6.5, 0.05, 7.4, 0.34), { r: 0.04 });
  door(rect(7.6, -0.1, 8.5, 0.22), { r: 0.04 });
  door(rect(8.7, 0.08, 9.6, 0.4), { r: 0.04 });
  door(rect(9.8, -0.1, 10.7, 0.16), { r: 0.05 });
  // intake ducts underneath (s 8.2-10.6) and the main-gear doors on the nacelles (under_clean)
  for (const s of [8.75, 9.55]) seam([[s, 0.5], [s, 1.12]]);
  seam(pf((s) => [s, 0.78], 8.4, 0, 10.6, 0, 8), { w: 1.1, k: 0.55 });
  door(rect(10.0, 0.52, 11.55, 1.0), { r: 0.03, w: 3.0, k: 1.0 });
  // engine-bay access doors under the nacelles (under_clean: a grid of large doors, small louvred vents)
  for (const s of [11.7, 12.75, 13.85, 14.85]) seam([[s, 0.2], [s, 0.98]], { w: 1.8, k: 0.85 });
  seam(pf((s) => [s, 0.25], 10.9, 0, 15.2, 0, 10), { w: 1.4, k: 0.7 });
  seam(pf((s) => [s, 0.92], 11.6, 0, 15.0, 0, 10), { w: 1.2, k: 0.6 });
  door(rect(11.78, 0.3, 12.68, 0.6), { r: 0.03 });
  door(rect(11.78, 0.64, 12.68, 0.88), { r: 0.025 });
  door(rect(12.82, 0.3, 13.78, 0.86), { r: 0.03, w: 2.6 });
  door(rect(13.92, 0.3, 14.78, 0.84), { r: 0.03, w: 2.6 });
  door(rect(13.2, 0.55, 13.4, 0.75), { r: 0.01, tone: 0.42 });
  door(rect(14.25, 0.4, 14.42, 0.55), { r: 0.01, tone: 0.42 });
  seam([[15.18, 0], [15.18, 0.8]], { w: 2.4, k: 1.0, rivets: false });
  door(rect(11.9, -0.1, 12.6, 0.16), { r: 0.03 });
  door(rect(12.75, -0.1, 13.9, 0.14), { r: 0.03 });
  // ---- wing (lower): more access panels than the top (pylon attachments, fuel, actuators)
  const Y0 = 1.06, FOLD = 3.58, YT = 5.7;
  seam(pf(wing, Y0, 0, Y0, 1, 6), { w: 1.6, k: 0.8 });
  for (const [a, b] of [[Y0, FOLD - 0.01], [FOLD + 0.01, YT]] as P2[]) {
    for (const x of [0.17, 0.34, 0.5, 0.66]) row(pf(wing, a, x, b, x), { both: x === 0.17 || x === 0.66, off: 0.012 });
    seam(pf(wing, a, 0.155, b, 0.155, 12), { w: 1.0, k: 0.5, rivets: false });
  }
  seam(pf(wing, FOLD, 0, FOLD, 1, 8), { w: 2.0, k: 0.9 });
  for (const y of [1.65, 2.25, 2.95, 4.2, 4.85, 5.35]) row(pf(wing, y, 0.17, y, 0.66, 8));
  door(pfQuad(wing, 1.25, 1.6, 0.22, 0.4), { r: 0.03 });
  door(pfQuad(wing, 1.95, 2.45, 0.3, 0.46), { r: 0.03 });     // inboard pylon
  door(pfQuad(wing, 2.0, 2.4, 0.52, 0.63), { r: 0.025 });
  door(pfQuad(wing, 2.7, 3.05, 0.22, 0.34), { r: 0.025 });
  door(pfQuad(wing, 3.2, 3.5, 0.3, 0.46), { r: 0.025 });      // outboard pylon
  door(pfQuad(wing, 4.3, 4.65, 0.24, 0.4), { r: 0.02 });
  door(pfQuad(wing, 4.9, 5.25, 0.45, 0.6), { r: 0.02 });
  for (const y of [1.6, 2.1, 2.6, 3.1]) row(pf(wing, y, 0.74, y, 0.97, 4), { pitch: 0.045 });
  for (const y of [4.1, 4.6, 5.05]) row(pf(wing, y, 0.8, y, 0.97, 4), { pitch: 0.045 });
  // ---- stabilator (lower)
  seam(pf(stab, 1.12, 0, 1.12, 1, 6), { w: 1.2, k: 0.6 });
  for (const x of [0.12, 0.32, 0.58]) row(pf(stab, 1.12, x, 3.2, x, 12), { pitch: 0.04 });
  for (const y of [1.7, 2.4]) row(pf(stab, y, 0.12, y, 0.9, 6), { pitch: 0.045 });
}

function drawSide() {
  P.region("side");
  // ---- forebody
  seam([[RADOME, -0.45], [RADOME, 0.75]], { w: 2.4, k: 1.0, rivets: false });
  rivets([[RADOME + 0.018, -0.45], [RADOME + 0.018, 0.75]], false, { pitch: 0.03 });
  // avionics bay doors on the nose sides (side_ground: big fastener-outlined doors under the chine)
  // one long upward-hinged avionics door under the chine, a hinge line along its top edge, two lower bays
  door(rect(1.95, 0.0, 3.46, 0.47), { r: 0.055, w: 2.6 });
  row([[1.98, 0.505], [3.43, 0.505]], { pitch: 0.06, k: 0.9 });
  door([[1.82, -0.06], [2.6, -0.06], [2.6, -0.3], [1.9, -0.26]], { r: 0.03 });
  door([[2.72, -0.08], [3.52, -0.08], [3.52, -0.38], [2.72, -0.34]], { r: 0.03 });
  seam([[3.62, -0.5], [3.62, 0.62]]);
  // chine / LEX lower edge line along the forebody
  seam(pf((s) => [s, 0.56 + (s - 1.7) * 0.012], 1.75, 0, 8.4, 0, 20), { w: 1.2, k: 0.6 });
  // under the cockpit: console bays and the ammo-drum door
  door(rect(3.85, 0.14, 4.6, 0.46), { r: 0.035 });
  door(rect(4.72, -0.04, 5.88, 0.5), { r: 0.05, w: 2.6 });
  door(rect(3.75, -0.43, 5.5, -0.1), { r: 0.04 });
  row([[4.62, -0.41], [4.62, -0.12]], { pitch: 0.03 });
  door(rect(5.6, -0.4, 6.1, -0.12), { r: 0.03 });
  door(rect(3.9, -0.04, 4.35, 0.08), { r: 0.015, rivets: false });
  for (const s of [6.2, 7.2]) seam([[s, -0.5], [s, 0.55]]);
  door(rect(6.3, 0.0, 7.1, 0.46), { r: 0.04 });
  // canopy sill and the cockpit side above the LEX
  seam(pf((s) => [s, 0.9 + 0.03 * Math.sin((s - 3.6) * 0.8)], 3.6, 0, 6.6, 0, 12), { w: 1.6, k: 0.75 });
  door(rect(6.75, 0.82, 7.5, 1.08), { r: 0.03 });
  // spine side over the wing
  for (const s of [7.65, 8.8, 9.95, 11.0]) seam([[s, 0.68], [s, 1.25]], { k: 0.6 });
  door(rect(8.0, 0.78, 8.7, 1.02), { r: 0.03 });
  door(rect(9.1, 0.8, 9.85, 1.05), { r: 0.03 });
  door(rect(10.1, 0.76, 10.9, 0.98), { r: 0.03 });
  // intakes: lip joint, duct-side panels, the splitter-plate bolt row
  seam([[8.55, -0.4], [8.55, 0.5]], { w: 1.8, k: 0.8 });
  for (const s of [9.3, 10.1]) seam([[s, -0.45], [s, 0.5]], { k: 0.65 });
  seam(pf((s) => [s, 0.05], 8.6, 0, 10.6, 0, 8), { w: 1.1, k: 0.55 });
  door(rect(9.4, 0.12, 10.0, 0.42), { r: 0.03 });
  // ---- nacelle sides: engine-bay doors (aft_close, fin_tops_side)
  for (const s of [10.75, 11.9, 12.9, 13.9, 14.9]) seam([[s, -0.55], [s, 0.62]], { w: 1.7, k: 0.8 });
  seam(pf((s) => [s, 0.12], 10.75, 0, 15.15, 0, 10), { w: 1.3, k: 0.65 });
  door(rect(11.0, 0.18, 11.82, 0.5), { r: 0.03 });
  door(rect(11.98, -0.4, 12.82, 0.05), { r: 0.03, w: 2.6 });
  door(rect(12.98, -0.42, 13.82, 0.06), { r: 0.03, w: 2.6 });
  door(rect(13.98, 0.18, 14.82, 0.5), { r: 0.03, w: 2.6 });
  door(rect(13.98, -0.4, 14.82, 0.05), { r: 0.03 });
  seam([[15.18, -0.6], [15.18, 0.7]], { w: 2.4, k: 1.0, rivets: false });
  // ---- vertical tail (side projection of the canted fin): LE cap, spar and rib rows, tip cap, root door
  seam(pf(fin, 0.02, 0.1, 0.93, 0.1, 10), { w: 1.4, k: 0.7 });
  for (const x of [0.3, 0.52]) row(pf(fin, 0.03, x, 0.93, x, 14), { both: true, off: 0.011 });
  for (const u of [0.2, 0.4, 0.62, 0.8]) row(pf(fin, u, 0.1, u, 0.7, 8));
  seam(pf(fin, 0.93, 0, 0.93, 1, 6), { w: 1.8, k: 0.85 });
  seam(pf(fin, 0.03, 0, 0.03, 1, 6), { w: 1.6, k: 0.8 });
  door(pfQuad(fin, 0.06, 0.18, 0.36, 0.56), { r: 0.025 });
  door(pfQuad(fin, 0.66, 0.74, 0.34, 0.5), { r: 0.02 });
  for (const u of [0.2, 0.38, 0.56]) row(pf(fin, u, 0.79, u, 0.97, 4), { pitch: 0.045 });   // rivet rows on the rudder (hinge 0.76)
}

/** the atlas (level 0) and its mips */
export function panelLevels(): OffscreenCanvas[] {
  seed = 12345;
  const c0 = new OffscreenCanvas(PANEL.N, PANEL.N);
  const g = c0.getContext("2d")!;
  g.fillStyle = "rgb(0,0,128)"; g.fillRect(0, 0, PANEL.N, PANEL.N);
  P.g = g;
  g.save();
  skinTones("top"); skinTones("bot"); skinTones("side");
  drawTop(); drawBottom(); drawSide();
  g.restore();
  const out = [c0];
  let w = PANEL.N;
  while (w > 1) {
    w >>= 1;
    const c = new OffscreenCanvas(w, w), gg = c.getContext("2d")!;
    gg.imageSmoothingEnabled = true; gg.imageSmoothingQuality = "high";
    gg.drawImage(out[out.length - 1], 0, 0, w, w);
    out.push(c);
  }
  return out;
}
