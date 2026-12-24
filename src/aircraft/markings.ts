// Paint markings: a Canvas2D atlas drawn at load (fully offline: system fonts only) and a list of planar
// decals projected onto the airframe in the shader. Scheme after public-domain US Navy photos of VX-23
// "Salty Dogs" legacy F/A-18C Hornets (NAS Patuxent River): low-visibility TPS markings, modex 400.
// Set `markings: false` on the aircraft for an unbranded jet (no national/unit markings).
import { CG_STATION, CG_Z } from "../sim/f18.ts";
import { FIN } from "./geometry.ts";

type V3 = [number, number, number];
export const ATLAS_W = 2048, ATLAS_H = 1024;

/** atlas cells in pixels [x, y, w, h] */
const CELL = {
  modex: [0, 0, 512, 256],
  star: [512, 0, 512, 256],
  sd: [1024, 0, 256, 128],
  s: [1280, 0, 128, 128],
  badge: [1536, 0, 256, 384],
  stripes: [1792, 0, 64, 448],
  twa: [0, 256, 1536, 128],
  strip: [0, 384, 256, 32],
  warn: [256, 384, 64, 64],
  modexSmall: [1024, 128, 256, 128],
} as const;
type CellName = keyof typeof CELL;

const BLACK = "#1a1b1e";
const LOVIS = "#4b5157";   // FS 36118-ish gunship grey for low-vis insignia

function drawAtlas(g: OffscreenCanvasRenderingContext2D) {
  g.clearRect(0, 0, ATLAS_W, ATLAS_H);
  const font = (px: number) => `bold ${px}px "Helvetica Neue", Helvetica, Arial, sans-serif`;
  const text = (cell: CellName, s: string, px: number, color: string, spacing = 0) => {
    const [x, y, w, h] = CELL[cell];
    g.save();
    g.beginPath(); g.rect(x, y, w, h); g.clip();
    g.fillStyle = color; g.font = font(px); g.textAlign = "center"; g.textBaseline = "middle";
    (g as unknown as { letterSpacing: string }).letterSpacing = `${spacing}px`;
    // block numerals are taller and narrower than the font: squeeze horizontally
    g.translate(x + w / 2, y + h / 2 + px * 0.04); g.scale(0.82, 1);
    g.fillText(s, 0, 0);
    g.restore();
  };
  text("modex", "400", 236, BLACK, 6);
  text("modexSmall", "400", 118, BLACK, 3);
  text("s", "S", 120, BLACK);
  text("sd", "SD", 118, BLACK, 18);
  text("twa", "TEST WING ATLANTIC", 112, BLACK, 10);

  // low-visibility national insignia: dark grey roundel and bars, star and bar stripes knocked out to the paint
  {
    const [x, y, w, h] = CELL.star;
    const cx = x + w / 2, cy = y + h / 2, R = h / 2 - 6;
    g.save();
    g.fillStyle = LOVIS;
    g.beginPath(); g.arc(cx, cy, R, 0, Math.PI * 2); g.fill();
    const bt = cy - 0.309 * R, bh = 0.5 * R;
    g.fillRect(cx - 2 * R + 6, bt, 4 * R - 12, bh);
    g.globalCompositeOperation = "destination-out";
    g.beginPath();
    const rs = 0.93 * R, ri = rs * 0.382;
    for (let k = 0; k < 10; k++) {
      const r = k % 2 ? ri : rs, a = -Math.PI / 2 + (k * Math.PI) / 5;
      k ? g.lineTo(cx + r * Math.cos(a), cy + r * Math.sin(a)) : g.moveTo(cx + r * Math.cos(a), cy + r * Math.sin(a));
    }
    g.closePath(); g.fill();
    for (const sgn of [-1, 1]) {
      const x0 = cx + sgn * 1.08 * R, x1 = cx + sgn * (2 * R - 18);
      g.fillRect(Math.min(x0, x1), bt + bh * 0.36, Math.abs(x1 - x0), bh * 0.28);
    }
    g.restore();
  }

  // fin badge: blue diamond, yellow border, yellow fouled anchor (the squadron's dog is left out)
  {
    const [x, y, w, h] = CELL.badge;
    const cx = x + w / 2, cy = y + h / 2;
    const kite = (inset: number) => {
      g.beginPath();
      g.moveTo(cx, y + 8 + inset); g.lineTo(x + w - 8 - inset, cy - h * 0.06);
      g.lineTo(cx, y + h - 8 - inset); g.lineTo(x + 8 + inset, cy - h * 0.06); g.closePath();
    };
    g.fillStyle = "#e7b92e"; kite(0); g.fill();
    g.fillStyle = "#1f3e86"; kite(14); g.fill();
    g.strokeStyle = "#e7b92e"; g.fillStyle = "#e7b92e"; g.lineCap = "round"; g.lineWidth = 13;
    const top = cy - 92, bot = cy + 86;
    g.beginPath(); g.moveTo(cx, top + 22); g.lineTo(cx, bot); g.stroke();                  // shank
    g.beginPath(); g.moveTo(cx - 40, top + 46); g.lineTo(cx + 40, top + 46); g.stroke();   // stock
    g.lineWidth = 10; g.beginPath(); g.arc(cx, top + 10, 13, 0, Math.PI * 2); g.stroke();  // ring
    g.lineWidth = 13; g.beginPath(); g.arc(cx, bot - 52, 56, 0.15 * Math.PI, 0.85 * Math.PI); g.stroke();   // arms
    for (const sgn of [-1, 1]) {   // flukes
      const fx = cx + sgn * 56 * Math.cos(0.15 * Math.PI), fy = bot - 52 + 56 * Math.sin(0.15 * Math.PI);
      g.beginPath(); g.moveTo(fx, fy - 4); g.lineTo(fx + sgn * 14, fy - 26); g.lineTo(fx - sgn * 10, fy - 10); g.closePath(); g.fill();
    }
  }

  // red/white block column along the fin trailing edge (top block red)
  {
    const [x, y, w, h] = CELL.stripes;
    const n = 7, bh = (h - 8) / n;
    for (let k = 0; k < n; k++) { g.fillStyle = k % 2 ? "#e9e9e6" : "#b3262a"; g.fillRect(x + 4, y + 4 + k * bh, w - 8, bh); }
  }
  // electroluminescent formation-light strip: three pale yellow-green segments
  {
    const [x, y, w, h] = CELL.strip;
    g.fillStyle = "#c9cc9c";
    for (let k = 0; k < 3; k++) g.fillRect(x + 4 + k * (w - 8) / 3 + 3, y + 8, (w - 8) / 3 - 6, h - 16);
  }
  // ejection-seat warning triangle
  {
    const [x, y, w, h] = CELL.warn;
    g.fillStyle = "#c8392b";
    g.beginPath(); g.moveTo(x + w / 2, y + 6); g.lineTo(x + w - 6, y + h - 8); g.lineTo(x + 6, y + h - 8); g.closePath(); g.fill();
    g.fillStyle = "#e9e9e6"; g.fillRect(x + w / 2 - 3, y + 22, 6, 20); g.fillRect(x + w / 2 - 3, y + 46, 6, 6);
  }
}

/** The atlas with its mip chain, one canvas per level (level 0 first). */
export function atlasLevels(): OffscreenCanvas[] {
  const c0 = new OffscreenCanvas(ATLAS_W, ATLAS_H);
  drawAtlas(c0.getContext("2d")!);
  const out = [c0];
  let w = ATLAS_W, h = ATLAS_H;
  while (w > 1 || h > 1) {
    w = Math.max(1, w >> 1); h = Math.max(1, h >> 1);
    const c = new OffscreenCanvas(w, h), g = c.getContext("2d")!;
    g.imageSmoothingEnabled = true; g.imageSmoothingQuality = "high";
    g.drawImage(out[out.length - 1], 0, 0, w, h);
    out.push(c);
  }
  return out;
}

// ---------------------------------------------------------------- decal placement (model coordinates)
// model: s aft of the nose tip, y right, z up. Each decal is a box centred on c, projected along the outward
// normal n; u is the text's reading direction (left-to-right), v = n x u its "up". w/h are full sizes in metres.
interface Spec { cell: CellName; c: V3; n: V3; u: V3; w: number; h: number; depth?: number; face?: number; mirror?: "u" | "v" | false }

const D = Math.PI / 180;
const norm = (a: V3): V3 => { const l = Math.hypot(...a); return [a[0] / l, a[1] / l, a[2] / l]; };
const cross = (a: V3, b: V3): V3 => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];

function specs(): Spec[] {
  const out: Spec[] = [];
  const side: V3 = [0, 1, 0], fwd: V3 = [-1, 0, 0];
  // forebody (right side; mirrored to the left so the text still reads toward the nose)
  // decal audit 2026-12-12 night (renders/d1_*): modex 2.66 -> 2.85 (its front ran into the gun-gas louvre at s 2.24-
  // 2.40); the painted formation strip at s 2.05 is gone (the real strip is the 3D panel at s 3.55, details.ts); the
  // ejection-seat warning triangle sat across the LEX edge crease (z 0.63): now on the cockpit side wall under the sill
  out.push({ cell: "modex", c: [2.85, 0.40, 0.50], n: side, u: fwd, w: 0.78, h: 0.39, mirror: "u" });
  out.push({ cell: "warn", c: [3.90, 0.43, 0.83], n: norm([0, 1, 0.45]), u: fwd, w: 0.12, h: 0.12, mirror: "u" });
  out.push({ cell: "star", c: [4.75, 0.48, 0.12], n: side, u: fwd, w: 0.70, h: 0.35, mirror: "u" });
  // TEST WING ATLANTIC ran across the boundary-layer bleed louvre (s 8.01-8.29, the dark bar after "TEST"); it now
  // ends 8 cm ahead of it, on the side wall between the spine and the LEX top (normal measured: ~14 deg up), and the
  // S moves forward clear of its end
  out.push({ cell: "s", c: [6.22, 0.565, 0.86], n: norm([0, 1, 0.25]), u: fwd, w: 0.18, h: 0.18, mirror: "u" });
  out.push({ cell: "twa", c: [7.18, 0.565, 0.93], n: norm([0, 1, 0.25]), u: fwd, w: 1.50, h: 0.125, mirror: "u" });
  // wings: insignia upper left / lower right; modex on both trailing-edge flaps (reads nose-up from above)
  out.push({ cell: "star", c: [10.76, -2.75, 0.40], n: [0, 0, 1], u: [0, 1, 0], w: 1.30, h: 0.65, depth: 0.2, mirror: false });
  out.push({ cell: "star", c: [10.76, 2.75, 0.30], n: [0, 0, -1], u: [0, -1, 0], w: 1.30, h: 0.65, depth: 0.2, mirror: false });
  // flap modex centred on the flap (hinge s 11.6-11.7, TE s 12.7 over y 1.9-2.7); at s 12.62 it hung 11 cm off the TE
  out.push({ cell: "modex", c: [12.18, 2.3, 0.40], n: [0, 0, 1], u: [0, 1, 0], w: 0.80, h: 0.40, depth: 0.2, mirror: "u" });
  // vertical tails (canted 20 deg out): positions in the fin plane, h up the span from the root
  const cant = FIN.cant * D, H = FIN.H, R = FIN.root;
  // heights below were laid out from the earlier fin root (z 0.84); h0 keeps them at the same height on the fin
  const h0 = (0.84 - R[2]) / Math.cos(cant);
  const up: V3 = [0, Math.sin(cant), Math.cos(cant)], fn: V3 = [0, Math.cos(cant), -Math.sin(cant)];
  const finAt = (hh: number, fromTE: number): V3 => {
    const h = hh + h0, u = h / H;
    const sTE = R[0] + (FIN.leTip - R[0]) * u + FIN.cRoot + (FIN.cTip - FIN.cRoot) * u;
    return [sTE - fromTE, R[1] + up[1] * h + fn[1] * 0.03, R[2] + up[2] * h + fn[2] * 0.03];
  };
  // fin audit 2026-12-12 night (rudder raised 2026-12-13: now hh -0.07..1.36, hinge 0.24 chord from the TE). Stripes stay on
  // the rudder (were 0.25-1.40, past its top); SD (0.47-0.78 from the TE, across the hinge line) moves forward of the
  // badge; the small modex moves forward, clear of the top antenna fairing (ends 0.77 m ahead of the TE)
  // 2026-12-23: the formation strip now runs where the photos have it (0.54 chord), so the badge sits ahead of it, as
  // VFA-15's lion does (side_ground), and SD between it and the rudder hinge
  out.push({ cell: "stripes", c: finAt(0.60, 0.17), n: fn, u: fwd, w: 0.22, h: 0.90, depth: 0.12, mirror: "u" });
  out.push({ cell: "sd", c: finAt(0.62, 0.80), n: fn, u: up, w: 0.56, h: 0.28, depth: 0.12, mirror: "v" });
  out.push({ cell: "badge", c: finAt(0.66, 1.44), n: fn, u: fwd, w: 0.64, h: 0.95, depth: 0.12, mirror: "u" });
  out.push({ cell: "modexSmall", c: finAt(1.84, 1.00), n: fn, u: fwd, w: 0.30, h: 0.15, depth: 0.12, mirror: "u" });
  // mirror to the left side
  const mir = (a: V3): V3 => [a[0], -a[1], a[2]];
  for (const sp of [...out]) {
    if (sp.mirror === false || sp.mirror === undefined) continue;
    const u = mir(sp.u);
    // "u": the copy keeps reading toward the nose (u reverses); "v": it keeps reading up the span
    out.push({ ...sp, c: mir(sp.c), n: mir(sp.n), u: sp.mirror === "u" ? [-u[0], -u[1], -u[2]] : u, mirror: false });
  }
  return out;
}

export const DECAL_MAX = 48;
export const DECAL_FLOATS = 20;   // o (xyz, depth), u (xyz, 1/|u|^2), v (xyz, 1/|v|^2), n (xyz, min facing), rect

/** Decal records in the flight model's body frame (FRD about the CG), ready for the shader. */
export function decalData(): { data: Float32Array; count: number } {
  const list = specs();
  const data = new Float32Array(DECAL_MAX * DECAL_FLOATS);
  const pos = (p: V3): V3 => [CG_STATION - p[0], p[1], -(p[2] - CG_Z)];
  const vec = (p: V3): V3 => [-p[0], p[1], -p[2]];
  list.slice(0, DECAL_MAX).forEach((sp, k) => {
    const n = norm(sp.n), u0 = norm(sp.u);
    const v0 = norm(cross(n, u0));   // u x v = n: the decal is never mirrored on the skin
    const u = u0.map((x) => x * sp.w / 2) as V3, v = v0.map((x) => x * sp.h / 2) as V3;
    const [x, y, w, h] = CELL[sp.cell];
    const o = k * DECAL_FLOATS;
    data.set([...pos(sp.c), sp.depth ?? 0.3], o);
    data.set([...vec(u), 4 / (sp.w * sp.w)], o + 4);
    data.set([...vec(v), 4 / (sp.h * sp.h)], o + 8);
    data.set([...vec(n), sp.face ?? 0.3], o + 12);
    data.set([x / ATLAS_W, y / ATLAS_H, w / ATLAS_W, h / ATLAS_H], o + 16);
  });
  return { data, count: Math.min(list.length, DECAL_MAX) };
}
