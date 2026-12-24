// F/A-18C front cockpit, built in code. Layout measured from the reference photos (tools/blender/cockpit/README.md).
// Model frame: s metres aft of the nose, y right, z up. Design eye: EYE below.
// Every panel is a Frame (u right, v up, n toward the pilot); items on it are placed in panel metres, and the
// same numbers draw the legends into the art atlas, so a legend can never drift from its switch.
import { PAINT, dzus, legend, panelBase, screw, weather } from "./art.ts";
import { CAN_SILL, CAN_TOP, CAN_W } from "../aircraft/geometry.ts";
import { skinWidth } from "./skin_width.ts";
import { STRIDE } from "../aircraft/geometry.ts";
import { CG_STATION, CG_Z } from "../sim/f18.ts";
import { DISP, dispUV } from "./displays_layout.ts";
import { CMAT, type Frame, MeshBuilder, type Style, UVK, type V3, add, at, sub, cross, dot, lerp, mul, norm, offset, panelFrame } from "./mesh.ts";

/** usn_hud_on_cat: the pitch ladder scales the photo (27 px per degree), the glass corners then put that camera at s 4.75,
 *  z 1.31; the headrest pad (s 5.17) less a helmet and head puts a seated eye near s 4.90. Between the two. Height from the
 *  sill alignment (tools/blender/cockpit/align.py), which also clears the HUD camera for the on-speed velocity vector (8.1 deg down). */
export const EYE: V3 = [4.84, 0, 1.355];
export type ControlKind = "push" | "toggle" | "knob" | "lever";
export interface ControlDef {
  id: string;              // logical id, e.g. "LDDI.PB3", "UFC.KEY5", "GEAR"
  name: string;            // shown on hover
  kind: ControlKind;
  /** pick box: centre + axes (model frame) and half extents */
  hit: { c: V3; u: V3; v: V3; n: V3; h: V3 };
  /** animation: rotation about axis through pivot (toggle/knob/lever) or translation along -axis (push) */
  pivot: V3; axis: V3;
  /** second rotation axis (stick roll) */
  axis2?: V3;
  /** toggle: positions top..bottom (e.g. ["ARM","SAFE"]); knob: detents */
  positions?: string[];
  throwDeg?: number;
  /** toggle: how far the bat is modelled off centre, toward the last position (deg) */
  restDeg?: number;
}

interface Item {
  kind: "pb" | "key" | "lampbtn" | "toggle" | "knob" | "lamp" | "screen" | "dial" | "label" | "grille" | "gauge";
  u: number; v: number;
  w?: number; h?: number;        // size (m)
  id?: string; name?: string;
  text?: string;                  // legend on the cap / lamp / label
  labels?: string[];              // toggle positions (top..bottom) or knob detent labels
  disp?: string;                  // display region
  colour?: "red" | "amber" | "green" | "white";
  legendBelow?: string;           // legend under a control
  legendAbove?: string;
  guard?: boolean;                // yellow/black striped guard plate painted around the control
  style?: "scope" | "dial" | "clock";   // gauge: unlit instrument face drawn into the panel art
  bar?: "h" | "v";                // pb: dark embossed bar on the light grey cap
  lightCap?: boolean;             // key: light grey cap with dark legend (IFEI keys)
  red?: boolean;                  // knob: red body (HDG / CRS set knobs); toggle: red ring round the nut (VIDEO RECORD)
  round?: boolean;                // key: round black cap in a light ring (UFC option select buttons)
  box?: [number, number];        // label: dark rectangle painted into the panel art (w, h), drawn first
  cased?: boolean;
  noArc?: boolean;                // knob: no detent arc / labels painted (legends placed by hand)
  corner?: number;                // screen: corner radius (m)
  chamferTop?: number;            // screen: 45-deg chamfer on the top corners (m)
  rocker?: number;                // knob drawn as a light grey rocker cap at this in-plane angle (deg), static                // dial / gauge: black square instrument case painted behind it
}

export interface CockpitBuild { mesh: MeshBuilder; controls: ControlDef[]; glassStart: number; lamps: { ctl: number; id: string }[]; marks: Record<string, V3> }

export function buildCockpit(): CockpitBuild {
  const B = new MeshBuilder();
  const controls: ControlDef[] = [];
  const lamps: { ctl: number; id: string }[] = [];
  const marks: Record<string, V3> = {};   // dial / gauge / screen centres (photo camera fitting)
  const addControl = (d: ControlDef) => { controls.push(d); return controls.length; };   // ctl index (0 = fixed)
  let seed = 1;

  // ---------------------------------------------------------------- shaped slabs
  /** flat polygon (u, v CCW) on a frame at lift c, as a fan; uv maps the w x h box centred on the frame origin */
  const polyFace = (f: Frame, poly: [number, number][], c: number, s: Style, uvOf: (u: number, v: number) => [number, number]) => {
    let cu = 0, cv = 0;
    for (const [u, v] of poly) { cu += u / poly.length; cv += v / poly.length; }
    const c0 = B.vert(at(f, cu, cv, c), f.n, uvOf(cu, cv), s);
    for (const [u, v] of poly) B.vert(at(f, u, v, c), f.n, uvOf(u, v), s);
    for (let k = 0; k < poly.length; k++) B.i.push(c0, c0 + 1 + k, c0 + 1 + (k + 1) % poly.length);
  };
  /** extruded polygon slab: front face at c = 0 with art over the w x h box, sides back to c = -depth */
  const slab = (f: Frame, poly: [number, number][], w: number, h: number, depth: number, side: Style, front: Style) => {
    polyFace(f, poly, 0, front, (u, v) => [(u + w / 2) / w, (h / 2 - v) / h]);
    for (let k = 0; k < poly.length; k++) {
      const [a, b] = [poly[k], poly[(k + 1) % poly.length]];
      B.quad(at(f, b[0], b[1], 0), at(f, a[0], a[1], 0), at(f, a[0], a[1], -depth), at(f, b[0], b[1], -depth), side);
    }
  };
  /** rounded rectangle half-size hw x hh, corner radius r, optional 45-deg top chamfer ch (CCW from bottom-left) */
  const roundRect = (hw: number, hh: number, r: number, ch = 0): [number, number][] => {
    const pts: [number, number][] = [];
    const arc = (cx: number, cy: number, a0: number) => { for (let i = 0; i <= 4; i++) { const a = (a0 + i * 22.5) * Math.PI / 180; pts.push([cx + Math.cos(a) * r, cy + Math.sin(a) * r]); } };
    arc(-hw + r, -hh + r, 180); arc(hw - r, -hh + r, 270);
    if (ch > 0) { pts.push([hw, hh - ch], [hw - ch, hh], [-hw + ch, hh], [-hw, hh - ch]); }
    else { arc(hw - r, hh - r, 0); arc(-hw + r, hh - r, 90); }
    return pts;
  };

  // ---------------------------------------------------------------- generic panel with items
  /** a panel face (rounded slab) with art and items; returns the face frame (front surface) */
  const panel = (f: Frame, w: number, h: number, opts: { colour?: "grey" | "black" | "dgrey"; depth?: number; dz?: boolean; items?: Item[]; title?: string; radius?: number; border?: boolean; outline?: [number, number][] }) => {
    const col = opts.colour ?? "grey";
    const depth = opts.depth ?? 0.01;
    const items = opts.items ?? [];
    const base = PAINT[col];
    const sd = seed++;
    const art = B.addArt(w, h, (g, W, H) => {
      const k = W / w;
      panelBase(g, W, H, base, sd, { dzus: opts.dz, border: opts.border });
      g.fillStyle = `rgb(${PAINT.legend.join(",")})`;
      g.strokeStyle = `rgb(${PAINT.legend.join(",")})`;
      const X = (u: number) => (u + w / 2) * k, Y = (v: number) => (h / 2 - v) * k;
      if (opts.title) legend(g, opts.title, W / 2, Y(h / 2 - 0.009), 0.0042 * k);
      for (const it of items) drawItemArt(g, it, X, Y, k);
    });
    const mat = CMAT[col];
    if (opts.outline) slab(f, opts.outline, w, h, depth, { mat }, { mat, art });
    else B.rbox(f, 0, 0, -depth / 2, w / 2, h / 2, depth / 2, Math.min(0.004, depth / 2), { mat }, { mat, art });
    for (const it of items) buildItem(f, it);
    return f;
  };

  // legend sizes: photo legends measure ~3.5-4.5 mm cap height (hd_front_2, UFC width as the scale), ours were ~20% small
const lab = (g: CanvasRenderingContext2D, t: string, x: number, y: number, k: number, size = 0.0032) => legend(g, t, x, y, size * 1.2 * k);
  function drawItemArt(g: CanvasRenderingContext2D, it: Item, X: (u: number) => number, Y: (v: number) => number, k: number) {
    const x = X(it.u), y = Y(it.v);
    if (it.guard) {
      // striped guard plate (kept below the legend-luminance threshold so it does not back-light)
      const gw = ((it.w ?? 0.016) / 2 + 0.006) * k, gh = ((it.h ?? 0.024) / 2 + 0.006) * k;
      g.save(); g.beginPath(); g.rect(x - gw, y - gh, 2 * gw, 2 * gh); g.clip();
      g.fillStyle = "rgb(20,20,18)"; g.fillRect(x - gw, y - gh, 2 * gw, 2 * gh);
      g.strokeStyle = "rgb(168,132,24)"; g.lineWidth = 0.0022 * k;
      for (let d = -2 * gh; d < 2 * gw + 2 * gh; d += 0.006 * k) { g.beginPath(); g.moveTo(x - gw + d, y - gh); g.lineTo(x - gw + d - 2 * gh, y + gh); g.stroke(); }
      g.restore();
      g.fillStyle = `rgb(${PAINT.legend.join(",")})`; g.strokeStyle = `rgb(${PAINT.legend.join(",")})`;
    }
    if (it.box) {
      const bw = it.box[0] / 2 * k, bh = it.box[1] / 2 * k;
      g.fillStyle = `rgb(${PAINT.black.join(",")})`; g.fillRect(x - bw, y - bh, 2 * bw, 2 * bh);
      g.fillStyle = `rgb(${PAINT.legend.join(",")})`;
    }
    if (it.cased) {
      const c = ((it.w ?? 0.05) / 2 + 0.008) * k;
      g.fillStyle = "rgb(24,24,26)"; g.fillRect(x - c, y - c, 2 * c, 2 * c);
      g.fillStyle = `rgb(${PAINT.legend.join(",")})`;
    }
    switch (it.kind) {
      case "gauge": {
        const r = (it.w ?? 0.04) / 2 * k;
        g.fillStyle = "rgb(12,12,13)"; g.beginPath(); g.arc(x, y, r, 0, Math.PI * 2); g.fill();
        g.strokeStyle = "rgb(150,152,150)"; g.lineWidth = Math.max(1, 0.0006 * k);
        if (it.style === "scope") {
          // RWR azimuth indicator: range rings and a cross, dark green-grey on black
          g.strokeStyle = "rgb(60,84,66)";
          for (const f of [0.3, 0.6, 0.9]) { g.beginPath(); g.arc(x, y, r * f, 0, Math.PI * 2); g.stroke(); }
          g.beginPath(); g.moveTo(x - r * 0.9, y); g.lineTo(x + r * 0.9, y); g.moveTo(x, y - r * 0.9); g.lineTo(x, y + r * 0.9); g.stroke();
          for (let a = 0; a < 12; a++) { const t = a / 12 * Math.PI * 2; g.beginPath(); g.moveTo(x + Math.cos(t) * r * 0.9, y + Math.sin(t) * r * 0.9); g.lineTo(x + Math.cos(t) * r * 0.97, y + Math.sin(t) * r * 0.97); g.stroke(); }
        } else {
          const n = it.style === "clock" ? 12 : 10;
          for (let a = 0; a < n * 5; a++) {
            const t = (it.style === "clock" ? a / (n * 5) * Math.PI * 2 : -Math.PI * 1.25 + a / (n * 5) * Math.PI * 1.5) - Math.PI / 2 + Math.PI / 2;
            const l = a % 5 === 0 ? 0.18 : 0.08;
            g.beginPath(); g.moveTo(x + Math.cos(t) * r * 0.9, y + Math.sin(t) * r * 0.9); g.lineTo(x + Math.cos(t) * r * (0.9 - l), y + Math.sin(t) * r * (0.9 - l)); g.stroke();
          }
          g.lineWidth = Math.max(1, 0.0012 * k);
          g.beginPath(); g.moveTo(x, y); g.lineTo(x + r * 0.6, y - r * 0.35); g.stroke();
          if (it.style === "clock") { g.beginPath(); g.moveTo(x, y); g.lineTo(x - r * 0.2, y - r * 0.45); g.stroke(); }
        }
        g.fillStyle = `rgb(${PAINT.legend.join(",")})`; g.strokeStyle = `rgb(${PAINT.legend.join(",")})`;
        if (it.text) lab(g, it.text, x, y + r * 0.45, k, 0.0018);
        if (it.legendBelow) lab(g, it.legendBelow, x + r * 0.95, y + r * 1.05, k, 0.0024);
        break;
      }
      case "toggle": {
        // positions: legends above / below the bat; a guard outline
        const L = it.labels ?? [];
        if (!it.guard) { g.lineWidth = Math.max(1, 0.0008 * k); g.beginPath(); g.arc(x, y, 0.0088 * k, -Math.PI * 0.42, Math.PI * 1.42); g.stroke(); }
        if (L[0]) lab(g, L[0], x, y - 0.013 * k, k);
        if (L.length === 3) { lab(g, L[1], x + 0.013 * k, y, k, 0.0028); }
        if (L[L.length - 1] && L.length > 1) lab(g, L[L.length - 1], x, y + 0.013 * k, k);
        if (it.text) lab(g, it.text, x, y + (L.length ? 0.022 : 0.012) * k, k);
        break;
      }
      case "knob": {
        // detent ticks and labels around an arc above the knob
        const L = it.noArc || it.rocker != null ? [] : it.labels ?? [];
        const r = (it.w ?? 0.012) * 0.5 + 0.004;
        const n = it.noArc || it.rocker != null ? 0 : Math.max(L.length, 2);
        for (let i = 0; i < n; i++) {
          const a = -Math.PI / 2 + (i / (n - 1) - 0.5) * Math.PI * 0.9;
          g.lineWidth = Math.max(1, 0.0006 * k);
          g.beginPath(); g.moveTo(x + Math.cos(a) * r * k, y + Math.sin(a) * r * k); g.lineTo(x + Math.cos(a) * (r + 0.0025) * k, y + Math.sin(a) * (r + 0.0025) * k); g.stroke();
          if (L[i]) lab(g, L[i], x + Math.cos(a) * (r + 0.0065) * k, y + Math.sin(a) * (r + 0.0062) * k, k, 0.0024);
        }
        if (it.text) lab(g, it.text, x, y + (r + 0.005) * k, k);
        break;
      }
      case "label": if (it.text) lab(g, it.text, x, y, k, it.h ?? 0.0032); break;
      case "pb": case "key": case "lampbtn": {
        if (it.legendBelow) lab(g, it.legendBelow, x, y + ((it.h ?? it.w ?? 0.012) / 2 + 0.004) * k, k, 0.0026);
        if (it.legendAbove) lab(g, it.legendAbove, x, y - ((it.h ?? it.w ?? 0.012) / 2 + 0.004) * k, k, 0.0026);
        break;
      }
      case "dial": case "screen": {
        // engraved surround
        g.strokeStyle = "rgba(0,0,0,0.6)"; g.lineWidth = 0.0015 * k;
        const w = (it.w ?? 0.05) * k, h = (it.h ?? it.w ?? 0.05) * k;
        if (it.kind === "dial") { g.beginPath(); g.arc(x, y, w / 2 + 0.003 * k, 0, Math.PI * 2); g.stroke(); }
        else g.strokeRect(x - w / 2 - 0.002 * k, y - h / 2 - 0.002 * k, w + 0.004 * k, h + 0.004 * k);
        g.strokeStyle = `rgb(${PAINT.legend.join(",")})`;
        if (it.legendBelow) lab(g, it.legendBelow, x, y + (h / k / 2 + 0.006) * k, k, 0.0028);
        if (it.legendAbove) lab(g, it.legendAbove, x, y - (h / k / 2 + 0.006) * k, k, 0.0028);
        break;
      }
      case "grille": {
        const r = (it.w ?? 0.05) / 2 * k;
        g.fillStyle = "rgb(14,14,15)";
        g.beginPath(); g.arc(x, y, r, 0, Math.PI * 2); g.fill();
        g.fillStyle = "rgb(58,60,63)";
        for (let yy = -r; yy <= r; yy += 0.0028 * k) for (let xx = -r; xx <= r; xx += 0.0028 * k) {
          if (xx * xx + yy * yy > r * r * 0.9) continue;
          g.beginPath(); g.arc(x + xx + ((Math.round(yy / (0.0028 * k)) & 1) ? 0.0014 * k : 0), y + yy, 0.0007 * k, 0, Math.PI * 2); g.fill();
        }
        g.fillStyle = `rgb(${PAINT.legend.join(",")})`;
        break;
      }
      default: break;
    }
    g.fillStyle = `rgb(${PAINT.legend.join(",")})`;
  }

  function buildItem(f: Frame, it: Item) {
    const p = offset(f, it.u, it.v);
    if (it.kind === "dial" || it.kind === "gauge" || it.kind === "screen") marks[`${it.disp ?? it.text ?? it.style ?? it.kind}`] = p.o;
    switch (it.kind) {
      case "pb": {   // DDI / MPCD pushbutton: light grey cap with a dark embossed bar (hd_front_2, rama_6180)
        const s = it.w ?? 0.0125;
        const ctl = addControl({ id: it.id!, name: it.name ?? it.id!, kind: "push", hit: hitBox(p, s / 2 + 0.001, s / 2 + 0.001, 0.008), pivot: p.o, axis: p.n });
        B.rbox(p, 0, 0, 0.0035, s / 2, s / 2, 0.0035, 0.0016, { mat: CMAT.light, ctl });
        if (it.bar) B.rect(p, 0, 0, it.bar === "v" ? 0.0015 : s * 0.55, it.bar === "v" ? s * 0.55 : 0.0015, { mat: CMAT.rubber, ctl }, 0.0072);
        break;
      }
      case "key": case "lampbtn": {   // cap with a legend (UFC keys, A/A A/G, MASTER CAUTION)
        const w = it.w ?? 0.016, h = it.h ?? w;
        const lit = it.kind === "lampbtn";
        const ctl = addControl({ id: it.id!, name: it.name ?? it.text ?? it.id!, kind: "push", hit: hitBox(p, w / 2 + 0.001, h / 2 + 0.001, 0.009), pivot: p.o, axis: p.n });
        if (lit) lamps.push({ ctl, id: it.id! });
        const col = it.colour ?? "white";
        const art = B.addArt(w, h, (g, W, H) => {
          g.fillStyle = lit ? "rgb(22,20,18)" : it.lightCap ? "rgb(136,140,142)" : "rgb(34,35,38)";
          g.fillRect(0, 0, W, H);
          weather(g, W, H, ctl, 0.6);
          g.fillStyle = lit ? (col === "red" ? "rgb(92,32,26)" : col === "green" ? "rgb(46,80,46)" : col === "white" ? "rgb(110,110,104)" : "rgb(100,76,32)") : it.lightCap ? "rgb(28,28,30)" : `rgb(${PAINT.legend.join(",")})`;
          const lines = (it.text ?? "").split("\n");
          const hh = Math.min(H * 0.3, W * 0.55 / Math.max(...lines.map((l) => l.length), 1) * 1.4);
          lines.forEach((ln, i) => legend(g, ln, W / 2, H / 2 + (i - (lines.length - 1) / 2) * hh * 1.35, hh));
        }, 9000);
        if (it.round) {
          B.cyl(p, 0, 0, 0, 0.003, w / 2, w / 2, { mat: CMAT.light, ctl }, 18);
          B.cyl(p, 0, 0, 0.003, 0.0035, w * 0.38, w * 0.38, { mat: CMAT.rubber, ctl }, 18);
        } else B.rbox(p, 0, 0, 0.005, w / 2, h / 2, 0.005, 0.0015, { mat: CMAT.rubber, ctl }, { mat: lit ? CMAT.lamp : CMAT.cap, ctl, art });
        break;
      }
      case "toggle": {   // bat-handle toggle: hex nut + lever with a ball end; throws about u
        const n = it.labels?.length ?? 2;
        const ctl = addControl({ id: it.id!, name: it.name ?? it.text ?? it.id!, kind: "toggle", hit: hitBox(offset(p, 0, 0, 0.012), 0.007, 0.012, 0.012),
          pivot: p.o, axis: p.u, positions: it.labels ?? ["ON", "OFF"], throwDeg: n === 3 ? 22 : 24, restDeg: n === 3 ? 0 : 14 });
        if (it.red) B.cyl(p, 0, 0, 0, 0.0012, 0.0076, 0.0076, { mat: CMAT.red }, 20);
        B.cyl(p, 0, 0, 0, 0.0012, 0.0066, 0.0064, { mat: CMAT.metal }, 20); B.cyl(p, 0, 0, 0.0012, 0.0034, 0.0056, 0.0056, { mat: CMAT.metal }, 6);
        B.cyl(p, 0, 0, 0.0034, 0.0065, 0.0040, 0.0038, { mat: CMAT.metal }, 18);
        const tl = (n === 2 ? 14 : n === 3 ? 0 : 14) * Math.PI / 180, tf: Frame = { ...p, n: norm(add(mul(p.n, Math.cos(tl)), mul(p.v, -Math.sin(tl)))), v: norm(add(mul(p.v, Math.cos(tl)), mul(p.n, Math.sin(tl)))) };
        const bat: [number, number][] = [[0.004, 0.0015], [0.009, 0.0017], [0.0145, 0.0023], [0.0185, 0.0030], [0.0205, 0.0030], [0.0218, 0.0024], [0.0224, 0.0012]];
        for (let k = 0; k + 1 < bat.length; k++) B.cyl(tf, 0, 0, bat[k][0], bat[k + 1][0], bat[k][1], bat[k + 1][1], { mat: CMAT.metal, ctl }, 16, k + 2 === bat.length ? undefined : false);
        break;
      }
      case "knob": {   // rotary: skirt + fluted body + white index line (uv.x == 0 seam carries the index)
        const r = (it.w ?? 0.012) / 2;
        const ctl = addControl({ id: it.id!, name: it.name ?? it.text ?? it.id!, kind: "knob", hit: hitBox(offset(p, 0, 0, 0.006), r + 0.002, r + 0.002, 0.008),
          pivot: p.o, axis: p.n, positions: it.labels });
        if (it.rocker != null) {
          // static rocker cap (MPCD mode / BRT): light grey bar in a black well, turned in-plane
          const a = it.rocker * Math.PI / 180;
          const ru = add(mul(p.u, Math.cos(a)), mul(p.v, Math.sin(a))), rv = add(mul(p.u, -Math.sin(a)), mul(p.v, Math.cos(a)));
          const rf = { o: p.o, u: ru, v: rv, n: p.n };
          B.rbox(rf, 0, 0, 0.0015, 0.011, 0.0055, 0.0015, 0.001, sty(CMAT.black));
          B.rbox(rf, 0, 0, 0.004, 0.0095, 0.0042, 0.0025, 0.0012, sty(CMAT.light));
          break;
        }
        const km = it.red ? CMAT.red : CMAT.knob, kh = Math.min(0.016, 0.006 + r * 1.0);
        B.cyl(p, 0, 0, 0, 0.0022, r * 1.04, r * 1.0, { mat: km, ctl }, 32);
        const nf = r > 0.0072 ? 18 : 12, fl: V3[][] = [];
        for (const [c, q] of [[0.0022, 0.97], [kh * 0.55, 0.92], [kh - 0.0008, 0.88], [kh, 0.80]]) { const row: V3[] = []; for (let j = 0; j <= nf * 6; j++) { const t = -j / (nf * 6) * Math.PI * 2, rr = r * q * (1 - 0.075 * Math.pow(0.5 + 0.5 * Math.cos(t * nf), 2)); row.push(at(p, Math.sin(t) * rr, Math.cos(t) * rr, c)); } fl.push(row); }
        B.grid(fl, { mat: km, ctl }, false);
        B.cyl(p, 0, 0, kh - 0.0002, kh, r * 0.80, r * 0.80, { mat: km, ctl }, 32, { mat: km, ctl, uvk: 5 });
        break;
      }
      case "lamp": {   // indicator legend window (not clickable)
        const w = it.w ?? 0.02, h = it.h ?? 0.012;
        const ctl = addControl({ id: it.id!, name: it.name ?? it.text ?? it.id!, kind: "push", hit: hitBox(p, 0, 0, 0), pivot: p.o, axis: p.n });
        lamps.push({ ctl, id: it.id! });
        const col = it.colour ?? "green";
        const art = B.addArt(w, h, (g, W, H) => {
          g.fillStyle = "rgb(16,16,15)"; g.fillRect(0, 0, W, H);
          g.fillStyle = col === "red" ? "rgb(84,30,26)" : col === "amber" ? "rgb(96,72,30)" : "rgb(44,72,44)";
          const lines = (it.text ?? "").split("\n");
          const hh = Math.min(H * 0.32, W * 0.6 / Math.max(...lines.map((l) => l.length), 1) * 1.4);
          lines.forEach((ln, i) => legend(g, ln, W / 2, H / 2 + (i - (lines.length - 1) / 2) * hh * 1.35, hh));
        }, 9000);
        B.rbox(p, 0, 0, 0.002, w / 2, h / 2, 0.002, 0.001, { mat: CMAT.black }, { mat: CMAT.lamp, ctl, art });
        break;
      }
      case "gauge": {
        const r = (it.w ?? 0.04) / 2;
        B.cyl(p, 0, 0, 0, 0.006, r + 0.005, r + 0.004, { mat: CMAT.black }, 32, false);
        B.cyl(p, 0, 0, 0.0, 0.006, r, r + 0.0008, { mat: CMAT.black }, 32, false);
        break;
      }
      case "screen": {
        const w = it.w!, h = it.h!;
        const st = { mat: it.disp!.startsWith("UFC_") ? CMAT.ufcglass : CMAT.screen, uvk: UVK.screen };
        if (it.corner || it.chamferTop) {
          const [x0, y0, x1, y1] = dispUV(it.disp!);
          polyFace(p, roundRect(w / 2, h / 2, it.corner ?? 0.002, it.chamferTop ?? 0), 0.0006, st, (u, v) => [x0 + (u / w + 0.5) * (x1 - x0), y0 + (0.5 - v / h) * (y1 - y0)]);
        } else B.rect(p, 0, 0, w, h, st, 0.0006, dispUV(it.disp!));
        break;
      }
      case "dial": {   // round instrument: bezel ring, face from the display texture
        const r = it.w! / 2;
        B.cyl(p, 0, 0, 0, 0.008, r + 0.006, r + 0.005, { mat: CMAT.black }, 32, false);
        const [x0, y0, x1, y1] = dispUV(it.disp!);
        const cb = B.nv;
        B.vert(at(p, 0, 0, 0.002), p.n, [(x0 + x1) / 2, (y0 + y1) / 2], { mat: CMAT.dial, uvk: UVK.dial });
        const seg = 40;
        for (let k = 0; k <= seg; k++) {
          const t = k / seg * Math.PI * 2;
          B.vert(at(p, Math.sin(t) * r, Math.cos(t) * r, 0.002), p.n, [(x0 + x1) / 2 + Math.sin(t) * (x1 - x0) / 2, (y0 + y1) / 2 - Math.cos(t) * (y1 - y0) / 2], { mat: CMAT.dial, uvk: UVK.dial });
        }
        for (let k = 0; k < seg; k++) B.i.push(cb, cb + 1 + k, cb + 2 + k);
        // inner rim between bezel and face
        B.cyl(p, 0, 0, 0.002, 0.008, r, r + 0.001, { mat: CMAT.black }, 32, false);
        break;
      }
      default: break;
    }
  }

  /** pick box in a frame: centred at the frame origin lifted hn along n */
  function hitBox(f: Frame, hu: number, hv: number, hn: number) {
    return { c: at(f, 0, 0, hn), u: f.u, v: f.v, n: f.n, h: [hu, hv, hn] as V3 };
  }

  const sty = (mat: number): Style => ({ mat });
  // ================================================================ shared shapes
  /** closed-ring loft; the winding is chosen so the normals face out */
  const loft = (rows: V3[][], st: Style) => {
    const k = Math.min(1, rows.length - 2), n0 = rows[k].length - 1;
    const c1 = rows[k].slice(0, n0).reduce((q, p) => add(q, mul(p, 1 / n0)), [0, 0, 0] as V3);
    let s = 0;
    for (let j = 0; j < n0; j += 3) s += dot(cross(sub(rows[k][j + 1], rows[k][j]), sub(rows[k + 1][j], rows[Math.max(0, k - 1)][j])), sub(rows[k][j], c1));
    B.grid(rows, st, s < 0);
  };
  const se = (c: number, ex: number) => Math.sign(c) * Math.pow(Math.abs(c), 2 / ex);
  /** flat strap / bar along a path: width w along `side`, thickness th */
  const strap = (pts: V3[], side: V3 | V3[], w: number, th: number, st: Style, ex = 6) => {
    const rows: V3[][] = [];
    const ring = (p: V3, t: V3, sd: V3, k: number): V3[] => {
      const b = norm(sub(sd, mul(t, dot(sd, t)))), n = cross(t, b), r: V3[] = [];
      for (let j = 0; j <= 20; j++) { const a = j / 20 * Math.PI * 2; r.push(add(p, add(mul(b, se(Math.cos(a), ex) * w / 2 * k), mul(n, se(Math.sin(a), ex) * th / 2 * k)))); }
      return r;
    };
    for (let k = 0; k < pts.length; k++) {
      const t = norm(sub(pts[Math.min(pts.length - 1, k + 1)], pts[Math.max(0, k - 1)]));
      const sd = Array.isArray(side[0]) ? (side as V3[])[k] : side as V3;
      if (k === 0) rows.push(ring(pts[0], t, sd, 0.001));
      rows.push(ring(pts[k], t, sd, 1));
      if (k === pts.length - 1) rows.push(ring(pts[k], t, sd, 0.001));
    }
    loft(rows, st);
  };
  /** Catmull-Rom resample */
  const smooth = (p: V3[], n = 5): V3[] => {
    const o: V3[] = [];
    for (let k = 0; k + 1 < p.length; k++) for (let j = 0; j < n; j++) {
      const t = j / n, a = p[Math.max(0, k - 1)], b = p[k], c = p[k + 1], d = p[Math.min(p.length - 1, k + 2)];
      o.push([0, 1, 2].map((i) => 0.5 * (2 * b[i] + (c[i] - a[i]) * t + (2 * a[i] - 5 * b[i] + 4 * c[i] - d[i]) * t * t + (3 * b[i] - a[i] - 3 * c[i] + d[i]) * t * t * t)) as V3);
    }
    o.push(p[p.length - 1]); return o;
  };
  /** small plate with printed lines */
  const placard = (f: Frame, w: number, h: number, lines: string[], o: { bg?: string; fg?: string; size?: number; mat?: number; th?: number } = {}) => {
    const art = B.addArt(w, h, (g, W, H) => {
      g.fillStyle = o.bg ?? "rgb(26,27,29)"; g.fillRect(0, 0, W, H);
      g.fillStyle = o.fg ?? `rgb(${PAINT.legend.join(",")})`;
      const hh = (o.size ?? 0.0028) * W / w;
      lines.forEach((t, k) => legend(g, t, W / 2, H * (k + 0.5) / lines.length, hh));
    }, 6000);
    // coloured tags are plain painted metal: "light" art is not backlit in the sim
    const mat = o.bg ? CMAT.light : o.mat ?? CMAT.black;
    B.rbox(f, 0, 0, (o.th ?? 0.0012) / 2, w / 2, h / 2, (o.th ?? 0.0012) / 2, 0.0004, sty(mat), { mat, art });
  };
  /** yellow / black striped face */
  const hazard = (f: Frame, w: number, h: number) => {
    const art = B.addArt(w, h, (g, W, H) => {
      const k = W / w; g.fillStyle = "rgb(20,20,19)"; g.fillRect(0, 0, W, H); g.strokeStyle = "rgb(165,128,24)"; g.lineWidth = 0.0042 * k;
      for (let d = -H; d < W + H; d += 0.0105 * k) { g.beginPath(); g.moveTo(d, 0); g.lineTo(d - H, H); g.stroke(); }
      weather(g, W, H, 7, 1);
    }, 5000);
    B.rbox(f, 0, 0, 0.0008, w / 2, h / 2, 0.0008, 0.0004, sty(CMAT.black), { mat: CMAT.black, art });
  };
  const bolt = (f: Frame, a: number, b: number, r = 0.004) => { B.cyl(f, a, b, 0, r * 0.55, r, r * 0.9, sty(CMAT.metal), 12); B.cyl(f, a, b, r * 0.5, r * 0.56, r * 0.45, r * 0.45, sty(CMAT.black), 6); };

  // ================================================================ tub, floor, side walls, consoles
  // All positions below are photo measurements: five photos solved together (tools/blender/cockpit/solve_layout.py),
  // seated in the airframe by the canopy sill, arch and floor (align.py) and triangulated from two or more views
  // (ray.py), usually to 1-4 mm. SILL: inner canopy rail; the tub is wider below it (the walls run out to y 0.445).
  const FLOOR = 0.40, CONSOLE = 0.65, SILL = 0.93, WALL = 0.445, RAIL = 0.392;
  const S0 = 4.06, S1 = 5.72, CS0 = 4.36;   // tub fore / aft, console front
  const YC = 0.355, YI = 0.272;             // console panel centre line and inner rail
  B.quad([S0, -WALL, FLOOR], [S1, -WALL, FLOOR], [S1, WALL, FLOOR], [S0, WALL, FLOOR], sty(CMAT.floor), [0, 0, 1, 1], [0, 0, 1]);
  for (const side of [-1, 1]) {
    const y = side * WALL, n: V3 = [0, -side, 0], yi = side * YI;
    // (split at console height like the wall aft of it, or the skin clamp below opens a slit between the two)
    for (const [z0, z1] of [[FLOOR, CONSOLE], [CONSOLE, 0.87]]) B.quad([S0, y, z0], [CS0, y, z0], [CS0, y, z1], [S0, y, z1], sty(CMAT.grey), undefined, n);
    B.quad([CS0, y, CONSOLE], [S1, y, CONSOLE], [S1, y, 0.87], [CS0, y, 0.87], sty(CMAT.black), undefined, n);
    // wall top leaning in to the rail (black), then the wide sill longeron: it follows the canopy rail and laps over
    // the edge of the cockpit cut-out in the fuselage skin
    const lean: V3[][] = [], cap: V3[][] = [];
    for (let k = 0; k <= 34; k++) {
      const s = lerp(3.90, S1, k / 34), z = CAN_SILL(s) - 0.004, r = side * (RAIL + 0.35 * (CAN_W(s) - 0.402)), o = side * Math.min(CAN_W(s) + 0.030, skinWidth(s, z - 0.012) - 0.002);
      lean.push([[s, y, 0.85], [s, y - side * 0.006, 0.88], [s, r + side * 0.012, z - 0.040], [s, r + side * 0.001, z - 0.022]]);
      cap.push([[s, r + side * 0.001, z - 0.024], [s, r, z - 0.018], [s, r, z - 0.004], [s, r + side * 0.004, z], [s, lerp(r, o, 0.5), z + 0.002], [s, o, z - 0.006], [s, o + side * 0.004, z - 0.030]]);
    }
    B.grid(lean, sty(CMAT.black), side > 0); B.grid(cap, sty(CMAT.light), side > 0);
    // canopy seal: black strip closing the hairline between the sill cap and the canopy frame
    const seal: V3[][] = [];
    for (let k = 0; k <= 34; k++) { const s = lerp(4.32, S1, k / 34), z = CAN_SILL(s), w = side * Math.min(CAN_W(s) + 0.030, skinWidth(s, z - 0.016) - 0.002); seal.push([[s, w - side * 0.003, z - 0.010], [s, w - side * 0.002, z + 0.004], [s, w - side * 0.004, z + 0.022]]); }
    B.grid(seal, sty(CMAT.black), side > 0);
    // front closure outboard of the footwell, so nothing outside shows past the knee panels
    const shut: V3[][] = [];
    for (let k = 0; k <= 12; k++) { const z = lerp(FLOOR, CAN_SILL(4.05) - 0.02, k / 12); shut.push([0.235, 0.33, 0.47].map((q) => [4.05, side * Math.min(q, skinWidth(4.05, z) - 0.004), z] as V3)); }
    B.grid(shut, sty(CMAT.black), side > 0);
    // console body and its inner rail
    B.quad([CS0, yi, FLOOR], [S1, yi, FLOOR], [S1, yi, CONSOLE], [CS0, yi, CONSOLE], sty(CMAT.black), undefined, n);
    B.quad([CS0, yi, FLOOR], [CS0, y, FLOOR], [CS0, y, CONSOLE], [CS0, yi, CONSOLE], sty(CMAT.grey), undefined, [-1, 0, 0]);
    B.quad([CS0, yi, CONSOLE], [S1, yi, CONSOLE], [S1, y, CONSOLE], [CS0, y, CONSOLE], sty(CMAT.black), undefined, [0, 0, 1]);
    B.rbox(panelFrame([(CS0 + S1) / 2, yi + side * 0.002, CONSOLE + 0.002], 0, 90), 0, 0, 0, 0.0025, (S1 - CS0) / 2, 0.008, 0.001, sty(CMAT.grey));
    // side-wall equipment: map / data case, cable run and clamps along the wall above the console
    const wf = panelFrame([4.9, y - side * 0.004, 0.77], -side * 90, 0);
    B.rbox(wf, side * 0.10, -0.01, 0.012, 0.13, 0.055, 0.014, 0.006, sty(CMAT.black));
    B.rbox(wf, -side * 0.20, 0.0, 0.010, 0.11, 0.045, 0.012, 0.005, sty(CMAT.black));
    B.tube([[4.45, y - side * 0.012, 0.845], [5.0, y - side * 0.014, 0.850], [5.6, y - side * 0.012, 0.870]], [0.006, 0.006, 0.006], sty(CMAT.rubber), 10);
    for (let k = 0; k < 6; k++) B.rbox(panelFrame([4.52 + k * 0.19, y - side * 0.013, 0.850 + k * 0.003], -side * 90, 0), 0, 0, 0, 0.006, 0.010, 0.009, 0.002, sty(CMAT.metal));
    // forward sill: shroud with rivets and connectors under the windscreen, and the arch's bolted foot
    for (let k = 0; k < 7; k++) B.cyl(panelFrame([4.245 + k * 0.026, side * (RAIL - 0.002), SILL - 0.022 - (k % 2) * 0.018], -side * 90, 10), 0, 0, -0.004, 0.008, 0.0065, 0.0055, sty(CMAT.black), 12);
    const af = panelFrame([4.428, side * (RAIL - 0.004), 0.945], -side * 90, 0);
    B.rbox(af, 0, 0.004, 0, 0.024, 0.034, 0.008, 0.004, sty(CMAT.dgrey)); B.cyl(af, 0, 0.002, 0.008, 0.012, 0.010, 0.0095, sty(CMAT.black), 20); B.cyl(af, 0, 0.002, 0.010, 0.013, 0.0065, 0.006, sty(CMAT.metal), 6);
  }
  // windscreen arch, inside: a dark channel from the bolted feet (s 4.43) raking forward to the crown (s 4.31)
  { const rows: V3[][] = [];
    for (let k = 0; k <= 56; k++) { const a = Math.PI * k / 56, c = Math.cos(a), q = Math.sin(a), s = 4.315 + 0.100 * Math.pow(1 - q, 1.4), row: V3[] = [], e = 2 / 2.4;
      const pt = (ds: number, g: number): V3 => [s + ds, se(c, 2.4) * (CAN_W(s + ds) - 0.006 - g), CAN_SILL(4.34) + Math.pow(q, e) * (CAN_TOP(s + ds) - CAN_SILL(4.34) - 0.008 - g)];
      for (const [ds, g] of [[-0.030, 0.008], [-0.030, 0.030], [-0.022, 0.034], [0.006, 0.036], [0.010, 0.046], [0.026, 0.048], [0.030, 0.044], [0.030, 0.008]]) row.push(pt(ds, g)); rows.push(row); }
    B.grid(rows, sty(CMAT.hood), true);
    for (let k = 3; k < 54; k += 3) { const m = rows[k], c = mul(add(m[2], m[3]), 0.5), n = norm(cross(sub(rows[k + 1][2], rows[k - 1][2]), sub(m[3], m[2]))), nn = n[2] > 0 ? mul(n, -1) : n; B.cyl({ o: c, n: nn, u: [1, 0, 0], v: norm(cross(nn, [1, 0, 0])) }, 0, 0, -0.001, 0.002, 0.0035, 0.003, sty(CMAT.metal), 10); } }
  // aft bulkhead, then the deck behind the seat with the canopy actuator, an avionics box and a pierced frame
  B.quad([S1, -WALL, FLOOR], [S1, WALL, FLOOR], [S1, WALL, 1.05], [S1, -WALL, 1.05], sty(CMAT.black));
  B.quad([5.52, -0.40, 1.00], [6.35, -0.36, 1.06], [6.35, 0.36, 1.06], [5.52, 0.40, 1.00], sty(CMAT.black), undefined, [0, 0, 1]);
  B.rbox(panelFrame([5.98, 0.10, 1.10], 0, 90), 0, 0, 0, 0.11, 0.16, 0.05, 0.006, sty(CMAT.black));
  B.tube([[5.62, -0.10, 1.05], [6.25, -0.06, 1.20]], [0.024, 0.024], sty(CMAT.metal), 16);
  B.tube([[5.62, -0.10, 1.05], [5.95, -0.08, 1.128]], [0.032, 0.032], sty(CMAT.black), 16);
  // forward footwell bulkhead
  B.quad([S0, -WALL, FLOOR], [S0, WALL, FLOOR], [S0, WALL, 0.80], [S0, -WALL, 0.80], sty(CMAT.grey), undefined, [1, 0, 0]);
  // leg-well tunnel sides beside the pedestal, dark with a few stiffeners (hd_front_1 right of the stick)
  for (const side of [-1, 1]) for (let k = 0; k < 3; k++) B.rbox(panelFrame([4.12 + k * 0.08, side * (WALL - 0.004), 0.58], -side * 90, 0), 0, 0, 0, 0.006, 0.17, 0.005, 0.002, sty(CMAT.grey));

  B.group("Panel_Main");
  // ================================================================ main instrument panel
  // DDIs: flat across (no toe-in), centres y +-0.189, faces tilted back 26 deg, square to the pilot's eye.
  const TILT = 26, HALF = 0.0935, EDGE = 0.077, STEP = 0.0208, GLASS = 0.133, TOP = 0.103;
  // black backing filling the panel behind the displays, inside the hood
  B.rbox(panelFrame([4.205, 0, 1.045], 0, TILT), 0, 0.0, -0.05, 0.285, 0.100, 0.045, 0.006, sty(CMAT.black));

  /** display bezel extras: ribs between the pushbuttons and corner screws */
  const ribs = (f: Frame, e: number, st: number, skipCh = 0) => {
    for (let k = 0; k < 6; k++) { const t = (k - 2.5) * st;
      for (const s of [-1, 1]) { if (!(skipCh && k === 0)) B.rbox(f, s * e, t, 0.003, 0.0062, 0.0011, 0.0032, 0.0005, sty(CMAT.black)); B.rbox(f, t, s * e, 0.003, 0.0011, 0.0062, 0.0032, 0.0005, sty(CMAT.black)); } }
  };
  const ddi = (name: string, f: Frame, disp: string) => {
    const items: Item[] = [{ kind: "screen", u: 0, v: 0, w: GLASS, h: GLASS, disp, corner: 0.011 }];
    for (let k = 0; k < 5; k++) {
      const t = (k - 2) * STEP;
      items.push({ kind: "pb", u: -EDGE, v: -t, w: 0.0112, id: `${name}.PB${k + 1}`, bar: "h" });
      items.push({ kind: "pb", u: t, v: EDGE, w: 0.0112, id: `${name}.PB${k + 6}`, bar: "v" });
      items.push({ kind: "pb", u: EDGE, v: -t, w: 0.0112, id: `${name}.PB${k + 11}`, bar: "h" });
      items.push({ kind: "pb", u: -t, v: -EDGE, w: 0.0112, id: `${name}.PB${k + 16}`, bar: "v" });
    }
    items.push({ kind: "knob", u: 0.002, v: 0.0945, w: 0.0095, id: `${name}.MODE`, name: `${name} mode (NIGHT / OFF / DAY)`, labels: ["NIGHT", "OFF", "DAY"], noArc: true });
    items.push({ kind: "label", u: -0.017, v: 0.0985, text: "NIGHT", h: 0.0021 }, { kind: "label", u: -0.015, v: 0.0925, text: "OFF", h: 0.0021 }, { kind: "label", u: 0.017, v: 0.0985, text: "AUTO", h: 0.0021 }, { kind: "label", u: 0.017, v: 0.0925, text: "DAY", h: 0.0021 });
    items.push({ kind: "knob", u: -EDGE, v: -EDGE, w: 0.0125, id: `${name}.BRT`, name: `${name} brightness`, noArc: true });
    items.push({ kind: "knob", u: EDGE, v: -EDGE, w: 0.0125, id: `${name}.CONT`, name: `${name} contrast`, noArc: true });
    items.push({ kind: "label", u: -EDGE + 0.0145, v: -EDGE, text: "BRT", h: 0.0022 }, { kind: "label", u: EDGE - 0.0155, v: -EDGE, text: "CONT", h: 0.0022 });
    for (const it of items) if (it.kind === "pb") it.name = `${name} pushbutton ${it.id!.split("PB")[1]}`;
    const outline: [number, number][] = [[-HALF, -HALF], [HALF, -HALF], [HALF, 0.060], [0.056, TOP], [-0.056, TOP], [-HALF, 0.060]];
    panel(f, HALF * 2, TOP * 2, { colour: "black", depth: 0.035, items, outline, border: false });
    ribs(f, EDGE, STEP);
    // raised lip round the glass; screws; jackscrew placard under the display
    for (const s of [-1, 1]) { B.rbox(f, s * (GLASS / 2 + 0.0012), 0, 0.001, 0.0012, GLASS / 2 - 0.008, 0.0016, 0.0006, sty(CMAT.black)); B.rbox(f, 0, s * (GLASS / 2 + 0.0012), 0.001, GLASS / 2 - 0.008, 0.0012, 0.0016, 0.0006, sty(CMAT.black)); }
    for (const [a, b] of [[-0.066, 0.082], [0.066, 0.082], [-0.047, 0.0975], [0.047, 0.0975]] as const) bolt(f, a, b, 0.0024);
    for (const s of [-1, 1]) placard(offset(f, s * 0.060, -0.101, -0.006), 0.034, 0.007, ["JACKSCREW"], { size: 0.0016 });
  };
  const LF = panelFrame([4.239, -0.189, 1.053], 0, TILT), RF = panelFrame([4.239, 0.189, 1.053], 0, TILT);
  ddi("LDDI", LF, "LDDI"); ddi("RDDI", RF, "RDDI");

  // ---- UFC: face at s 4.289, nearly upright (its option buttons solve to one station top to bottom), standing proud of the DDIs; key columns 19.2 mm, rows 19.3 mm
  const F0 = panelFrame([4.289, 0, 1.100], 0, 4);
  {
    const items: Item[] = [{ kind: "screen", u: -0.034, v: 0.0615, w: 0.062, h: 0.0145, disp: "UFC_SP" }];
    const keys = [["1", "2\nN", "3"], ["4\nW", "5", "6\nE"], ["7", "8\nS", "9"], ["CLR", "0", "ENT"]];
    keys.forEach((row, r) => row.forEach((t, c) => items.push({ kind: "key", u: -0.0533 + c * 0.0192, v: 0.0367 - r * 0.0193, w: 0.0150, h: 0.0150, text: t, id: `UFC.${t.split("\n")[0]}`, name: `UFC key ${t.split("\n")[0]}` })));
    for (let k = 0; k < 5; k++) {
      items.push({ kind: "key", u: 0.0075, v: 0.0615 - k * 0.0216, w: 0.0082, h: 0.0082, text: "", id: `UFC.OSB${k + 1}`, name: `UFC option select ${k + 1}`, round: true });
      items.push({ kind: "screen", u: 0.0385, v: 0.0615 - k * 0.0216, w: 0.044, h: 0.0145, disp: `UFC_O${k + 1}` });
    }
    items.push({ kind: "key", u: -0.077, v: 0.058, w: 0.0082, h: 0.0082, text: "", id: "UFC.IP", name: "UFC I/P (ident)", legendAbove: "I/P", round: true });
    items.push({ kind: "toggle", u: -0.077, v: 0.033, labels: ["1", "OFF", "2"], text: "", id: "ADF", name: "ADF select (1 / OFF / 2)" });
    items.push({ kind: "label", u: -0.077, v: 0.0475, text: "ADF", h: 0.0022 });
    items.push({ kind: "knob", u: -0.077, v: 0.006, w: 0.011, id: "UFC.VOL1", name: "COMM 1 volume", labels: [], noArc: true });
    items.push({ kind: "label", u: -0.077, v: 0.0165, text: "VOL", h: 0.0022 }, { kind: "label", u: -0.076, v: -0.0065, text: "COMM 1", h: 0.0022 });
    items.push({ kind: "screen", u: -0.077, v: -0.023, w: 0.011, h: 0.013, disp: "UFC_C1" });
    items.push({ kind: "knob", u: 0.076, v: 0.052, w: 0.011, id: "UFC.BRT", name: "UFC brightness", labels: [], noArc: true });
    items.push({ kind: "label", u: 0.075, v: 0.0645, text: "BRT", h: 0.0022 }, { kind: "label", u: 0.067, v: 0.0435, text: "DIM", h: 0.0018 });
    items.push({ kind: "key", u: 0.076, v: 0.030, w: 0.013, h: 0.012, text: "EM\nCON", id: "UFC.EMCON", name: "UFC EMCON" });
    items.push({ kind: "knob", u: 0.076, v: 0.006, w: 0.011, id: "UFC.VOL2", name: "COMM 2 volume", labels: [], noArc: true });
    items.push({ kind: "label", u: 0.076, v: 0.0165, text: "VOL", h: 0.0022 }, { kind: "label", u: 0.075, v: -0.0065, text: "COMM 2", h: 0.0022 });
    items.push({ kind: "screen", u: 0.077, v: -0.023, w: 0.011, h: 0.013, disp: "UFC_C2" });
    ["A/P", "IFF", "TCN", "ILS", "D/L", "BCN", "ON\nOFF"].forEach((t, k) => items.push({ kind: "key", u: -0.053 + k * 0.01767, v: -0.0565, w: 0.0160, h: 0.0115, text: t, id: `UFC.${t.replace("\n", "")}`, name: `UFC ${t.replace("\n", " ")}` }));
    B.rbox(F0, 0, 0.0025, -0.055, 0.0885, 0.0700, 0.045, 0.004, sty(CMAT.black));
    panel(offset(F0, 0, 0, 0.0005), 0.177, 0.137, { colour: "black", depth: 0.02, items, border: false });
    // framed option windows: a bar with screws between each (hd_front_1)
    for (let k = 0; k <= 5; k++) { const v = 0.0615 + 0.0108 - k * 0.0216;
      B.rbox(F0, 0.0385, v, 0.0016, 0.0235, 0.0028, 0.0018, 0.0007, sty(CMAT.black)); for (const s of [-1, 1]) B.cyl(F0, 0.0385 + s * 0.019, v, 0.003, 0.0042, 0.0014, 0.0012, sty(CMAT.metal), 8); }
    for (const v of [0.0725, 0.0505]) B.rbox(F0, -0.034, v, 0.0016, 0.033, 0.0024, 0.0018, 0.0007, sty(CMAT.black));
    for (const [a, b] of [[-0.082, 0.0685], [0.082, 0.0685], [-0.0835, -0.040], [0.0835, -0.040]] as const) bolt(F0, a, b, 0.003);
    // COMM channel selectors: long light grey pulls with a flared head
    for (const s of [-1, 1] as const) {
      const p = offset(F0, s * 0.0775, -0.0565);
      const ctl = addControl({ id: s < 0 ? "UFC.COMM1" : "UFC.COMM2", name: `COMM ${s < 0 ? 1 : 2} channel (pull for guard)`, kind: "knob", hit: hitBox(offset(p, 0, 0, 0.012), 0.009, 0.009, 0.013), pivot: p.o, axis: p.n });
      B.cyl(p, 0, 0, 0, 0.003, 0.0088, 0.0085, sty(CMAT.black), 24);
      B.cyl(p, 0, 0, 0.003, 0.016, 0.0058, 0.0052, { mat: CMAT.knob, ctl }, 24, false);
      B.cyl(p, 0, 0, 0.016, 0.0175, 0.0052, 0.0082, { mat: CMAT.knob, ctl }, 24, false); B.cyl(p, 0, 0, 0.0175, 0.0225, 0.0082, 0.0076, { mat: CMAT.knob, ctl }, 24, { mat: CMAT.knob, ctl, uvk: 5 });
    }
  }

  // ---- HUD control panel under the UFC
  {
    const f = panelFrame([4.240, 0, 0.971], 0, 14);
    B.rbox(f, 0, 0, -0.045, 0.089, 0.0355, 0.035, 0.003, sty(CMAT.black));
    panel(f, 0.178, 0.071, { colour: "black", depth: 0.012, border: false, items: [
      { kind: "toggle", u: -0.075, v: 0.016, labels: ["NORM", "REJ 1", "REJ 2"], id: "HUD.REJ", name: "HUD symbology reject (NORM / REJ 1 / REJ 2)" },
      { kind: "knob", u: -0.045, v: 0.014, w: 0.017, id: "HUD.SYM", name: "HUD symbology brightness", labels: [], noArc: true },
      { kind: "label", u: -0.047, v: 0.0295, text: "BRT", h: 0.0022 }, { kind: "label", u: -0.057, v: 0.001, text: "OFF", h: 0.0019 },
      { kind: "toggle", u: -0.017, v: 0.016, labels: ["DAY", "NIGHT"], id: "HUD.MODE", name: "HUD DAY / NIGHT" },
      { kind: "knob", u: 0.014, v: 0.014, w: 0.013, id: "HUD.BLKLVL", name: "HUD black level", labels: [], noArc: true },
      { kind: "label", u: 0.014, v: 0.0295, text: "BLK LVL", h: 0.0022 },
      { kind: "toggle", u: 0.044, v: 0.016, labels: ["W/B", "VID", "OFF"], id: "HUD.VID", name: "HUD video (W/B / VID / OFF)" },
      { kind: "knob", u: 0.074, v: 0.014, w: 0.017, id: "HUD.BAL", name: "HUD video balance", labels: [], noArc: true },
      { kind: "label", u: 0.073, v: 0.0295, text: "BAL", h: 0.0022 }, { kind: "label", u: 0.060, v: 0.003, text: "VID", h: 0.0019 },
      { kind: "knob", u: -0.036, v: -0.018, w: 0.012, id: "HUD.AOA", name: "AOA indexer brightness", labels: [], noArc: true },
      { kind: "label", u: -0.040, v: -0.0065, text: "AOA", h: 0.0022 }, { kind: "label", u: -0.049, v: -0.028, text: "OFF", h: 0.0018 }, { kind: "label", u: -0.031, v: -0.030, text: "BRT", h: 0.0018 },
      { kind: "toggle", u: -0.004, v: -0.018, labels: ["BARO", "RDR"], id: "HUD.ALT", name: "HUD altitude source (BARO / RDR)" },
      { kind: "label", u: -0.016, v: -0.0125, text: "ALT", h: 0.0022 },
      { kind: "toggle", u: 0.026, v: -0.018, labels: ["INS", "AUTO", "STBY"], id: "HUD.ATT", name: "HUD attitude source (INS / AUTO / STBY)" },
      { kind: "label", u: 0.014, v: -0.0125, text: "ATT", h: 0.0022 },
    ] });
  }

  // ---- columns outboard of the DDIs: FIRE EXTGH, A/A A/G, MASTER ARM (left); IR COOL, HMD, SPIN (right)
  for (const sd of [-1, 1] as const) {
    const f = panelFrame([4.244, sd * 0.3115, 1.045], -sd * 6, TILT);
    const co: [number, number][] = [[-0.025, -0.086], [0.022, -0.086], [0.0225, 0.020], [0.010, 0.052], [-0.006, 0.076], [-0.025, 0.076]];
    panel(f, 0.050, 0.172, { colour: "black", depth: 0.02, border: false, outline: sd > 0 ? co : co.map(([a, b]) => [-a, b] as [number, number]).reverse(), items: sd < 0 ? [
      { kind: "lampbtn", u: 0.010, v: 0.058, w: 0.020, h: 0.014, text: "FIRE\nEXTGH", colour: "amber", id: "FIRE.EXT", name: "FIRE EXTGH (discharge)", guard: true },
      { kind: "lamp", u: 0.012, v: 0.041, w: 0.017, h: 0.007, text: "READY", colour: "amber", id: "L.EXTRDY" },
      { kind: "lamp", u: 0.012, v: 0.033, w: 0.017, h: 0.007, text: "DISCH", colour: "green", id: "L.EXTDIS" },
      { kind: "lampbtn", u: 0.010, v: 0.017, w: 0.018, h: 0.017, text: "A/A", colour: "green", id: "MA.AA", name: "Master mode A/A" },
      { kind: "lampbtn", u: 0.010, v: -0.004, w: 0.018, h: 0.017, text: "A/G", colour: "green", id: "MA.AG", name: "Master mode A/G" },
      { kind: "label", u: 0.002, v: -0.020, text: "MASTER", h: 0.0026 }, { kind: "label", u: 0.004, v: -0.0255, text: "ARM", h: 0.0026 },
      { kind: "toggle", u: 0.004, v: -0.046, labels: ["", "SAFE"], text: "", id: "MASTER_ARM", name: "MASTER ARM switch" },
      { kind: "label", u: 0.002, v: -0.071, text: "EMERG JETT", h: 0.0024 },
    ] : [
      { kind: "label", u: -0.007, v: 0.058, text: "IR COOL", h: 0.0026 },
      { kind: "toggle", u: -0.002, v: 0.040, labels: ["ORIDE", "NORM", "OFF"], text: "", id: "IRCOOL", name: "IR COOL (ORIDE / NORM / OFF)" },
      { kind: "label", u: 0, v: 0.020, text: "HMD", h: 0.0026 },
      { kind: "knob", u: 0.002, v: 0.004, w: 0.013, id: "HMD.BRT", name: "HMD brightness", labels: [], noArc: true },
      { kind: "label", u: -0.012, v: -0.010, text: "OFF", h: 0.002 }, { kind: "label", u: 0.014, v: -0.010, text: "BRT", h: 0.002 },
      { kind: "label", u: 0, v: -0.022, text: "SPIN", h: 0.0026 },
      { kind: "toggle", u: -0.006, v: -0.048, labels: ["RCVY", "NORM"], text: "", id: "SPIN", name: "SPIN recovery switch (guarded)", guard: true, w: 0.022, h: 0.040 },
    ] });
    bolt(f, -sd * 0.017, 0.069, 0.0026); bolt(f, sd * 0.016, -0.080, 0.0026);
    if (sd > 0) { const g = panelFrame(at(f, 0.017, -0.048, 0.016), -62, TILT); hazard(g, 0.026, 0.044); }   // raised guard, swung outboard
  }
  {
    // EMERG JETT: striped push button standing in a yellow ring at the lower outer corner of the LDDI
    const f = panelFrame([4.246, -0.318, 0.944], 8, 30);
    const ctl = addControl({ id: "EJETT", name: "Emergency jettison", kind: "push", hit: hitBox(f, 0.017, 0.017, 0.012), pivot: f.o, axis: f.n });
    lamps.push({ ctl, id: "EJETT" });
    B.cyl(f, 0, 0, -0.02, 0.006, 0.0175, 0.0175, sty(CMAT.black), 28);
    B.cyl(f, 0, 0, 0.002, 0.009, 0.0135, 0.013, { mat: CMAT.stripe, ctl }, 28);
    const r: V3[] = []; for (let k = 0; k <= 28; k++) { const a = k / 28 * Math.PI * 2; r.push(at(f, Math.sin(a) * 0.0195, Math.cos(a) * 0.0195, 0.010)); }
    B.tube(r, r.map(() => 0.0022), sty(CMAT.yellow), 8, f.n);
  }
  {
    // CANOPY JETT: flat yellow lever with black bands standing outboard, rounded foot (hub) at the bottom
    const lo: V3 = [4.372, -0.312, 0.890], hi: V3 = [4.268, -0.338, 1.032], d = sub(hi, lo);
    strap([lo, hi], [0, 1, 0.1], 0.0165, 0.008, sty(CMAT.yellow), 5);
    for (let k = 0; k < 11; k++) { const p = add(lo, mul(d, 0.20 + k * 0.071)); strap([p, add(p, mul(d, 0.020))], [0, 1, 0.1], 0.0172, 0.0087, sty(CMAT.black), 5); }
    B.cyl({ o: lo, u: norm(d), v: norm(cross([0, 1, 0], d)), n: [0, 1, 0] }, 0, 0, -0.012, 0.012, 0.013, 0.013, sty(CMAT.yellow), 24, sty(CMAT.yellow), true);
    B.tube([lo, [4.352, -0.36, 0.875], [4.345, -0.42, 0.872]], [0.006, 0.006, 0.006], sty(CMAT.metal), 10);
  }

  // ---- lamp panels beside the UFC under the hood: small cells inboard, two large fire lights outboard
  //      (nasa_e95-43155-7; legends other than the ones the sim drives are unreadable, so those cells stay blank)
  for (const sd of [-1, 1] as const) {
    const f = panelFrame([4.196, sd * 0.150, 1.158], 0, TILT);
    const o: [number, number][] = [[0.054, -0.065], [0.054, 0.040], [-0.022, 0.040], [-0.070, 0.024], [-0.070, 0.000], [0.006, -0.002], [0.028, -0.028], [0.028, -0.065]];
    const outline = (sd < 0 ? o : o.map(([u, v]) => [-u, v] as [number, number]).reverse());
    const X = (u: number) => sd < 0 ? u : -u;
    const it: Item[] = [
      { kind: "lampbtn", u: X(-0.029), v: 0.011, w: 0.024, h: 0.016, text: sd < 0 ? "FIRE" : "APU\nFIRE", colour: "red", id: sd < 0 ? "FIRE.L" : "FIRE.APU", name: sd < 0 ? "LEFT FIRE (warning / extinguisher arm)" : "APU FIRE" },
      { kind: "lampbtn", u: X(-0.054), v: 0.011, w: 0.024, h: 0.016, text: sd < 0 ? "MASTER\nCAUTION" : "FIRE", colour: sd < 0 ? "amber" : "red", id: sd < 0 ? "MC" : "FIRE.R", name: sd < 0 ? "MASTER CAUTION (press to reset)" : "RIGHT FIRE (warning / extinguisher arm)" },
    ];
    for (let r = 0; r < 7; r++) for (let c = 0; c < 3; c++) {
      const u = 0.044 - c * 0.018, v = 0.032 - r * 0.0115;
      if ((r > 3 && c > 0) || (r === 3 && c > 1)) continue;
      const nm = sd < 0 && c === 0 && r === 0 ? "LOCK" : sd < 0 && c === 0 && r === 1 ? "SHOOT" : "";
      it.push({ kind: "lamp", u: X(u), v, w: 0.0160, h: 0.0095, text: nm, colour: nm ? "green" : "amber", id: nm ? `L.${nm}` : `L.ADV${sd < 0 ? "L" : "R"}${r}${c}` });
    }
    panel(f, 0.142, 0.135, { colour: "black", depth: 0.02, items: it, outline, border: false });
  }

  // ---- instrument face under the displays: one grey plate, tilted 16 deg, 10 cm ahead of the MPCD bezel.
  const IP = panelFrame([4.134, 0, 0.806], 0, 16);
  {
    panel(offset(IP, 0, 0.012, -0.004), 0.66, 0.205, { colour: "grey", depth: 0.012, border: false });
    // left: black sub-panel with the JETT STATION SELECT column, IFEI and VIDEO RECORD
    const w0 = 0.212, h0 = 0.166, lf = offset(IP, -0.213, -0.004, 0.010);
    const L = (u: number) => u + 0.213;
    panel(lf, w0, h0, { colour: "black", depth: 0.018, border: false, items: [
      { kind: "label", u: L(-0.302), v: 0.072, text: "JETT", h: 0.0024 }, { kind: "label", u: L(-0.302), v: 0.0665, text: "STATION", h: 0.0022 }, { kind: "label", u: L(-0.302), v: 0.061, text: "SELECT", h: 0.0022 },
      ...([["CTR", 0.047, -0.302], ["LI", 0.030, -0.3105], ["RI", 0.030, -0.2935], ["LO", 0.013, -0.3105], ["RO", 0.013, -0.2935]] as const).map(([t, v, u]) => ({ kind: "lampbtn", u: L(u), v, w: 0.0155, h: 0.0135, text: t, colour: "green", id: `JS.${t}`, name: `Jettison station ${t}` } as Item)),
      { kind: "lamp", u: L(-0.302), v: -0.012, w: 0.0135, h: 0.009, text: "NOSE", colour: "green", id: "L.GNOSE" },
      { kind: "lamp", u: L(-0.3105), v: -0.023, w: 0.0135, h: 0.009, text: "LEFT", colour: "green", id: "L.GLEFT" },
      { kind: "lamp", u: L(-0.2935), v: -0.023, w: 0.0135, h: 0.009, text: "RIGHT", colour: "green", id: "L.GRIGHT" },
      { kind: "lamp", u: L(-0.3105), v: -0.037, w: 0.0135, h: 0.009, text: "HALF", colour: "green", id: "L.FHALF" },
      { kind: "lamp", u: L(-0.2935), v: -0.037, w: 0.0135, h: 0.009, text: "FULL", colour: "green", id: "L.FFULL" },
      { kind: "lamp", u: L(-0.302), v: -0.050, w: 0.0135, h: 0.009, text: "FLAPS", colour: "amber", id: "L.FLAPS" },
      { kind: "screen", u: L(-0.183), v: 0.014, w: 0.090, h: 0.098, disp: "IFEI", legendAbove: "L  ENGINE  R           FUEL" },
      ...["MODE", "QTY", "UP", "DN", "ZONE", "ET"].map((t, k) => ({ kind: "key", u: L(-0.241), v: 0.055 - k * 0.0155, w: 0.0115, h: 0.010, text: t, id: `IFEI.${t}`, name: `IFEI ${t}`, lightCap: true } as Item)),
      { kind: "knob", u: L(-0.241), v: -0.058, w: 0.009, id: "IFEI.BRT", name: "IFEI brightness", labels: [], noArc: true }, { kind: "label", u: L(-0.241), v: -0.047, text: "IFEI", h: 0.0022 }, { kind: "label", u: L(-0.228), v: -0.066, text: "BRT", h: 0.0018 },
      { kind: "label", u: L(-0.176), v: -0.045, text: "VIDEO RECORD", h: 0.0026 },
      { kind: "toggle", u: L(-0.206), v: -0.062, labels: ["HUD", "LDDI", "RDDI"], text: "", id: "VREC.SRC", name: "Video record source", red: true },
      { kind: "toggle", u: L(-0.152), v: -0.062, labels: ["MAN", "OFF", "AUTO"], text: "", id: "VREC.MODE", name: "Video record mode", red: true },
    ] });
    for (const [v, txt] of [[0.0015, "FUEL"], [-0.0195, "TIME"]] as const) {
      const sw = 0.090, sh = 0.0055;
      const art = B.addArt(sw, sh, (g, W, H) => { g.fillStyle = `rgb(${PAINT.black.join(",")})`; g.fillRect(0, 0, W, H); g.fillStyle = `rgb(${PAINT.legend.join(",")})`; legend(g, txt, W * 0.72, H / 2, H * 0.62); }, 9000);
      B.rbox(offset(lf, L(-0.183), v, 0.0), 0, 0, 0.0016, sw / 2, sh / 2, 0.0008, 0.0003, sty(CMAT.black), { mat: CMAT.black, art });
    }
    // bezel frame round the IFEI glass and dividing bars
    for (const [a, b, c, d] of [[-0.183, 0.0645, 0.048, 0.002], [-0.183, -0.0365, 0.048, 0.002], [-0.1365, 0.014, 0.002, 0.050], [-0.2295, 0.014, 0.002, 0.050]] as const) B.rbox(lf, L(a), b, 0.0015, c, d, 0.002, 0.0008, sty(CMAT.black));

    // right: standby instruments, each in its own square case with chamfered corners and four screws
    const cased = (u: number, v: number, half: number, it: Item) => {
      const f = offset(IP, u, v, 0.012), c = half * 0.80;
      const o: [number, number][] = [[-c, -half], [c, -half], [half, -c], [half, c], [c, half], [-c, half], [-half, c], [-half, -c]];
      panel(f, half * 2, half * 2, { colour: "black", depth: 0.016, border: false, outline: o, items: [{ ...it, u: 0, v: 0 }] });
      for (const [a, b] of [[-1, -1], [1, -1], [1, 1], [-1, 1]]) bolt(f, a * half * 0.80, b * half * 0.80, 0.0022);
      return f;
    };
    const att = cased(0.158, 0.043, 0.0405, { kind: "dial", u: 0, v: 0, w: 0.062, disp: "ATT" });
    cased(0.259, 0.043, 0.0480, { kind: "gauge", u: 0, v: 0, w: 0.076, style: "scope" });
    const asi = cased(0.143, -0.043, 0.0355, { kind: "dial", u: 0, v: 0, w: 0.056, disp: "ASI" });
    const alt = cased(0.216, -0.043, 0.0355, { kind: "dial", u: 0, v: 0, w: 0.056, disp: "ALT" });
    cased(0.289, -0.043, 0.0355, { kind: "dial", u: 0, v: 0, w: 0.056, disp: "VSI" });
    void asi;
    buildItem(IP, { kind: "knob", u: 0.300, v: 0.004, w: 0.009, id: "RWR.INT", name: "RWR azimuth indicator intensity", labels: [], noArc: true });
    buildItem(offset(alt, 0, 0, 0), { kind: "knob", u: -0.027, v: -0.027, w: 0.008, id: "ALT.SET", name: "Standby altimeter setting", labels: [], noArc: true });
    buildItem(att, { kind: "knob", u: 0.031, v: -0.029, w: 0.009, id: "ATT.CAGE", name: "Standby attitude cage", labels: [], noArc: true });
    B.rbox(att, 0.036, 0.008, 0.006, 0.0022, 0.012, 0.0008, 0.0006, sty(CMAT.red));   // OFF flag / cage arm
    placard(offset(IP, 0.262, -0.007, 0.0045), 0.030, 0.006, ["INT"], { size: 0.0022 });
    // rolled lower lip of the plate, either side of the pedestal
    for (const sd of [-1, 1]) { const a = at(IP, sd * 0.108, -0.094, 0.018), b = at(IP, sd * 0.325, -0.094, 0.018); B.tube([a, b], [0.0075, 0.0075], sty(CMAT.grey), 14); B.rbox(IP, sd * 0.2165, -0.092, 0.006, 0.1085, 0.003, 0.012, 0.001, sty(CMAT.grey)); }
  }
  // ---- MPCD: a deep box standing 10 cm proud of the instrument face; grey pedestal below and beside it
  {
    const f = panelFrame([4.222, 0, 0.814], 0, 25), e = 0.0803, eV = 0.0826, st = 0.0201;
    const it: Item[] = [{ kind: "screen", u: 0, v: 0, w: 0.139, h: 0.139, disp: "MPCD", corner: 0.006, chamferTop: 0.022 }];
    for (let k = 0; k < 5; k++) {
      const t = (k - 2) * st, w = 0.0098;
      it.push({ kind: "pb", u: -e, v: -t, w, id: `MPCD.PB${k + 1}`, name: `MPCD pushbutton ${k + 1}`, bar: "h" }, { kind: "pb", u: t, v: eV, w, id: `MPCD.PB${k + 6}`, name: `MPCD pushbutton ${k + 6}`, bar: "v" });
      it.push({ kind: "pb", u: e, v: -t, w, id: `MPCD.PB${k + 11}`, name: `MPCD pushbutton ${k + 11}`, bar: "h" }, { kind: "pb", u: -t, v: -eV, w, id: `MPCD.PB${k + 16}`, name: `MPCD pushbutton ${k + 16}`, bar: "v" });
    }
    it.push({ kind: "knob", u: -0.0705, v: 0.0715, w: 0.016, id: "MPCD.MODE", name: "MPCD mode (OFF / NGT / DAY)", labels: ["OFF", "NGT", "DAY"], rocker: 45 }, { kind: "knob", u: 0.0705, v: 0.0715, w: 0.016, id: "MPCD.AUT", name: "MPCD DAY / AUT", labels: [], rocker: -45 });
    it.push({ kind: "knob", u: -e, v: -eV + 0.004, w: 0.016, id: "MPCD.BRT", name: "MPCD brightness", rocker: 90 }, { kind: "knob", u: e, v: -eV + 0.004, w: 0.016, id: "MPCD.CONT", name: "MPCD contrast", rocker: 90 });
    it.push({ kind: "label", u: -0.0835, v: 0.0555, text: "OFF", h: 0.0021 }, { kind: "label", u: -0.054, v: 0.086, text: "NGT", h: 0.0021 }, { kind: "label", u: 0.054, v: 0.086, text: "DAY", h: 0.0021 }, { kind: "label", u: 0.0835, v: 0.0555, text: "AUT", h: 0.0021 },
      { kind: "label", u: -e + 0.0115, v: -eV + 0.004, text: "BRT", h: 0.0020 }, { kind: "label", u: e - 0.0125, v: -eV + 0.004, text: "CONT", h: 0.0020 });
    const h = 0.0925, o: [number, number][] = [[-h, -h], [h, -h], [h, 0.055], [0.055, h], [-0.055, h], [-h, 0.055]];
    panel(offset(f, 0, 0, 0.004), h * 2, h * 2, { colour: "black", depth: 0.02, items: it, outline: o, border: false });
    ribs(offset(f, 0, 0, 0.004), e, st, 1);
    for (const s of [-1, 1]) B.cyl(offset(f, 0, 0, 0.004), s * 0.0605, -eV, 0, 0.003, 0.0042, 0.004, sty(CMAT.light), 14);
    // housing: square-cornered box behind the chamfered bezel, HDG / CRS set switches on its upper corners
    panel(offset(f, 0, 0.0065, -0.004), 0.204, 0.202, { colour: "black", depth: 0.115, border: false, items: [
      { kind: "toggle", u: -0.088, v: 0.0785, labels: ["", ""], id: "MPCD.HDG", name: "HDG set", red: true }, { kind: "label", u: -0.087, v: 0.0935, text: "HDG", h: 0.0026 },
      { kind: "toggle", u: 0.088, v: 0.0785, labels: ["", ""], id: "MPCD.CRS", name: "CRS set", red: true }, { kind: "label", u: 0.087, v: 0.0935, text: "CRS", h: 0.0026 } ] });
    for (const s of [-1, 1]) { bolt(offset(f, 0, 0, -0.004), s * 0.066, 0.0965, 0.0026); bolt(offset(f, 0, 0, -0.004), s * 0.096, 0.063, 0.0026); }
    // latch lugs under the box
    for (const s of [-1, 1]) B.rbox(f, s * 0.060, -0.099, -0.012, 0.012, 0.006, 0.010, 0.003, sty(CMAT.black));

    // pedestal: grey plate from the MPCD to the floor, black panels let into it
    const ped = panelFrame([4.219, 0, 0.560], 0, 12);
    B.rbox(ped, 0, 0, -0.056, 0.109, 0.160, 0.055, 0.004, sty(CMAT.grey));
    const jf = offset(ped, -0.070, 0.046, 0.001);
    hazard(jf, 0.058, 0.056); placard(offset(jf, 0, 0.0165, 0.0016), 0.034, 0.009, ["ECM JETT"], { size: 0.0036, th: 0.0008 });
    buildItem(offset(jf, 0, 0, 0.0016), { kind: "lampbtn", u: 0.001, v: -0.008, w: 0.022, h: 0.022, text: "JETT", colour: "white", id: "ECM.JETT", name: "ECM JETT (guarded)" });
    panel(offset(ped, 0.033, 0.050, 0.004), 0.140, 0.052, { colour: "black", depth: 0.006, border: false, items: [
      { kind: "label", u: 0.052, v: 0.021, text: "AUDIO", h: 0.0020 }, { kind: "knob", u: 0.052, v: 0.008, w: 0.010, id: "ECM.AUDIO", name: "ECM audio", labels: [], noArc: true },
      { kind: "label", u: -0.052, v: 0.000, text: "DISTYPE", h: 0.0018 }, { kind: "knob", u: -0.050, v: -0.013, w: 0.010, id: "ECM.TYPE", name: "Dispenser type", labels: [], noArc: true } ] });
    for (let k = 0; k < 4; k++) B.rbox(offset(ped, 0.0, 0.0615, 0.0045), k * 0.0155 - 0.001, 0, 0.0015, 0.0072, 0.0095, 0.002, 0.0008, sty(CMAT.black));   // four counter windows
    B.rbox(offset(ped, 0.028, 0.040, 0.0045), 0, 0, 0.001, 0.036, 0.0055, 0.0012, 0.0005, sty(CMAT.black));
    panel(offset(ped, -0.002, -0.008, 0.004), 0.072, 0.056, { colour: "black", depth: 0.006, border: false, items: [
      { kind: "label", u: 0.0, v: 0.023, text: "ECM", h: 0.0026 }, { kind: "label", u: 0.004, v: 0.0175, text: "XMIT", h: 0.0022 }, { kind: "label", u: -0.017, v: 0.013, text: "REC", h: 0.0022 }, { kind: "label", u: -0.022, v: 0.005, text: "BIT", h: 0.0022 }, { kind: "label", u: -0.022, v: -0.008, text: "STBY", h: 0.0022 }, { kind: "label", u: -0.016, v: -0.0185, text: "OFF", h: 0.0022 },
      { kind: "knob", u: 0.003, v: -0.002, w: 0.017, id: "ECM.XMIT", name: "ECM XMIT mode", labels: ["OFF", "STBY", "BIT", "REC", "XMIT"], noArc: true } ] });
    panel(offset(ped, -0.070, -0.040, 0.003), 0.056, 0.112, { colour: "black", depth: 0.006, border: false, items: [
      { kind: "label", u: -0.002, v: 0.045, text: "DISPENSER", h: 0.0026 }, { kind: "label", u: 0, v: 0.039, text: "BYPASS", h: 0.0020 }, { kind: "toggle", u: 0.002, v: 0.024, labels: ["", ""], text: "", id: "ECM.DISP", name: "Dispenser" }, { kind: "label", u: -0.013, v: 0.024, text: "ON", h: 0.0022 } ] });
    for (const [u, v, hu, hv] of [[0.068, -0.012, 0.030, 0.030], [0.0, -0.066, 0.034, 0.027]] as const) { panel(offset(ped, u, v, 0.004), hu * 2, hv * 2, { colour: "black", depth: 0.006, border: false }); for (const [a, b] of [[-1, -1], [1, -1], [1, 1], [-1, 1]]) bolt(offset(ped, u, v, 0.004), a * (hu - 0.005), b * (hv - 0.005), 0.0022); }
    const ca = offset(ped, 0.066, -0.078, 0.004);
    panel(ca, 0.064, 0.064, { colour: "black", depth: 0.008, border: false, items: [{ kind: "gauge", u: 0, v: 0, w: 0.050, style: "dial", text: "CABIN ALT" }] });
    for (const [a, b] of [[-1, -1], [1, -1], [1, 1], [-1, 1]]) bolt(ca, a * 0.027, b * 0.027, 0.0022);
    // ribbed heel plates and floor fairing at the foot of the pedestal
    for (const s of [-1, 1]) { const hf = panelFrame([4.30, s * 0.085, 0.425], 0, 50); B.rbox(hf, 0, 0, 0, 0.033, 0.035, 0.008, 0.003, sty(CMAT.light)); for (let k = -4; k <= 4; k++) B.rbox(hf, k * 0.0068, 0, 0.009, 0.0016, 0.033, 0.003, 0.001, sty(CMAT.light)); }
  }

  B.group("Panel_Knee");
  // ================================================================ knee panels and the bulkhead around them
  // grey bulkhead from the instrument plate down to the consoles, turned a little toward the pilot
  for (const sd of [-1, 1]) {
    const bk: V3[][] = [];
    for (const [z, s] of (sd < 0 ? [[0.93, 4.255], [0.80, 4.288], [0.745, 4.262], [0.625, 4.350], [0.60, 4.356], [0.40, 4.356]] : [[0.93, 4.245], [0.86, 4.260], [0.68, 4.325], [0.60, 4.350], [0.40, 4.356]])) bk.push([[s - 0.004, sd * 0.245, z], [s, sd * 0.30, z], [s + 0.012, sd * 0.40, z], [s + 0.020, sd * WALL, z]]);
    B.grid(bk, sty(CMAT.black), sd > 0);
    B.quad([4.10, sd * 0.245, 0.40], [4.368, sd * 0.245, 0.40], [4.296, sd * 0.245, 0.80], [4.12, sd * 0.245, 0.90], sty(CMAT.black), undefined, [0, -sd, 0]);
    // cooling louvre beside the instrument plate
    const vf = panelFrame([4.300, sd * 0.262, 0.835], -sd * 6, 12);
    B.rbox(vf, 0, 0, 0.004, 0.021, 0.060, 0.005, 0.002, sty(CMAT.light));
    for (let k = 0; k < 3; k++) B.rbox(vf, -0.0115 + k * 0.0115, 0.002, 0.009, 0.0035, 0.053, 0.0025, 0.001, sty(CMAT.black));
    for (let k = 0; k < 2; k++) B.rbox(vf, -0.006 + k * 0.0115, 0.002, 0.010, 0.0010, 0.054, 0.003, 0.0006, sty(CMAT.light));
    // diagonal cover from the sill to the panel (hd_front_1, nasa_e95-43155-7)
    strap([[4.262, sd * 0.310, 0.925], [4.330, sd * 0.375, 0.885], [4.42, sd * 0.425, 0.850]], [0, 0.3, 1], 0.030, 0.012, sty(CMAT.grey));
  }
  // left, upper: landing gear panel with the gear lever
  const GV = panelFrame([4.312, -0.358, 0.822], 10, 14);
  panel(GV, 0.106, 0.112, { colour: "black", depth: 0.008, border: false, items: [
    { kind: "label", u: -0.006, v: 0.048, text: "LDG GEAR", h: 0.003 }, { kind: "label", u: 0.030, v: 0.034, text: "UP", h: 0.0026 }, { kind: "label", u: 0.030, v: -0.030, text: "DN", h: 0.0026 },
    { kind: "label", u: -0.026, v: 0.006, text: "DOWN", h: 0.0022 }, { kind: "label", u: -0.026, v: 0.0005, text: "LOCK", h: 0.0022 }, { kind: "label", u: -0.026, v: -0.005, text: "ORIDE", h: 0.0022 } ] });
  { const r: V3[] = []; for (let k = 0; k <= 20; k++) { const a = k / 20 * Math.PI * 2; r.push(at(GV, -0.026 + Math.sin(a) * 0.0105, -0.022 + Math.cos(a) * 0.0105, 0.001)); } B.tube(r, r.map(() => 0.0018), sty(CMAT.stripe), 8, GV.n); B.cyl(GV, -0.026, -0.022, 0, 0.004, 0.0078, 0.0074, sty(CMAT.black), 16); }
  {
    const piv = offset(GV, 0.008, 0.026, 0);
    const ctl = addControl({ id: "GEAR", name: "Landing gear handle", kind: "lever", hit: hitBox(offset(piv, 0, -0.03, 0.04), 0.022, 0.05, 0.04), pivot: piv.o, axis: piv.u });
    B.rbox(piv, 0, -0.022, 0.001, 0.0055, 0.042, 0.002, 0.001, sty(CMAT.rubber));
    B.tube([at(piv, 0, 0, 0), at(piv, 0, -0.012, 0.028), at(piv, 0, -0.040, 0.050)], [0.0046, 0.0044, 0.0044], { mat: CMAT.metal, ctl }, 12);
    const hub = at(piv, 0, -0.046, 0.054);
    B.cyl({ o: hub, n: piv.u, u: piv.n, v: piv.v }, 0, 0, -0.0085, 0.0085, 0.0165, 0.0165, { mat: CMAT.lamp, ctl }, 28, undefined, true);
    for (const s of [-1, 1]) B.cyl({ o: at({ ...piv, o: hub }, s * 0.0085, 0, 0), n: mul(piv.u, s), u: piv.n, v: piv.v }, 0, 0, 0, 0.0015, 0.0185, 0.0165, { mat: CMAT.rubber, ctl }, 28);
    lamps.push({ ctl, id: "L.GEARHANDLE" });
  }
  // left, lower: LAUNCH BAR, FLAP, SELECT JETT / LDG-TAXI, ANTI SKID, EMERG-PARK BRK / HOOK BYPASS, brake gauge
  const LV = panelFrame([4.316, -0.350, 0.688], 8, 38);
  {
    const o: [number, number][] = [[-0.086, -0.082], [-0.036, -0.082], [-0.020, -0.052], [0.030, -0.052], [0.030, -0.070], [0.083, -0.070], [0.083, 0.055], [-0.076, 0.055], [-0.076, -0.030], [-0.086, -0.045]];
    panel(offset(LV, 0, -0.012, 0), 0.178, 0.144, { colour: "grey", depth: 0.010, border: false });
    panel(offset(LV, 0, 0, 0.004), 0.176, 0.166, { colour: "black", depth: 0.006, border: false, outline: o, items: [
      { kind: "label", u: -0.052, v: 0.046, text: "LAUNCH BAR", h: 0.0025 }, { kind: "toggle", u: -0.050, v: 0.026, labels: ["RETRACT", "EXTEND"], text: "", id: "LBAR", name: "LAUNCH BAR switch" },
      { kind: "label", u: -0.004, v: 0.046, text: "FLAP", h: 0.0025 }, { kind: "toggle", u: -0.004, v: 0.026, labels: ["AUTO", "HALF", "FULL"], text: "", id: "FLAPS", name: "FLAP switch (AUTO / HALF / FULL)" },
      { kind: "label", u: 0.046, v: 0.047, text: "SELECT JETT", h: 0.0025 }, { kind: "label", u: 0.046, v: 0.0415, text: "SAFE", h: 0.0020 }, { kind: "label", u: 0.021, v: 0.032, text: "L FUS", h: 0.0020 }, { kind: "label", u: 0.071, v: 0.032, text: "R FUS", h: 0.0020 }, { kind: "label", u: 0.075, v: 0.014, text: "RACK", h: 0.0020 }, { kind: "label", u: 0.066, v: -0.002, text: "STORES", h: 0.0020 },
      { kind: "label", u: -0.046, v: 0.001, text: "LDG/TAXI", h: 0.0022 }, { kind: "label", u: -0.046, v: -0.004, text: "LIGHT", h: 0.0022 }, { kind: "toggle", u: -0.046, v: -0.022, labels: ["ON", "OFF"], text: "", id: "LT.LDG", name: "LDG/TAXI LIGHT" },
      { kind: "label", u: -0.003, v: 0.002, text: "ANTI SKID", h: 0.0022 }, { kind: "toggle", u: -0.003, v: -0.016, labels: ["ON", "OFF"], text: "", id: "ANTISKID", name: "ANTI SKID" },
      { kind: "label", u: -0.062, v: -0.040, text: "HOOK", h: 0.0022 }, { kind: "label", u: -0.062, v: -0.045, text: "BYPASS", h: 0.0022 }, { kind: "toggle", u: -0.062, v: -0.064, labels: ["FIELD", "CARRIER"], text: "", id: "HOOKBYP", name: "HOOK BYPASS" },
      { kind: "label", u: 0.066, v: -0.043, text: "PARK", h: 0.0020 }, { kind: "label", u: 0.066, v: -0.048, text: "BRK", h: 0.0020 }, { kind: "label", u: 0.066, v: -0.053, text: "TURN", h: 0.0020 }, { kind: "label", u: 0.066, v: -0.058, text: "PULL", h: 0.0020 },
    ] });
    // SELECT JETT: grey rotary dial with the red JETT button in its middle
    const p = offset(LV, 0.046, 0.018, 0.004);
    const sc = addControl({ id: "SJ.SEL", name: "SELECT JETT", kind: "knob", hit: hitBox(offset(p, 0, 0, 0.004), 0.017, 0.017, 0.005), pivot: p.o, axis: p.n, positions: ["L FUS", "SAFE", "R FUS", "RACK", "STORES"] });
    B.cyl(p, 0, 0, 0, 0.007, 0.0165, 0.0158, { mat: CMAT.knob, ctl: sc }, 36);
    B.rbox(p, 0, 0.0135, 0.0072, 0.0007, 0.0022, 0.0004, 0.0002, { mat: CMAT.light, ctl: sc });
    B.cyl(p, 0, 0, 0.007, 0.0078, 0.0105, 0.0103, { mat: CMAT.rubber, ctl: sc }, 32);
    const q = offset(p, 0, 0, 0.0078), jc = addControl({ id: "SJ.JETT", name: "Selective jettison", kind: "push", hit: hitBox(q, 0.0095, 0.0095, 0.006), pivot: q.o, axis: q.n });
    lamps.push({ ctl: jc, id: "SJ.JETT" });
    const ja = B.addArt(0.018, 0.018, (g, W, H) => { g.fillStyle = "rgb(150,34,28)"; g.fillRect(0, 0, W, H); g.fillStyle = "rgb(225,215,205)"; legend(g, "JETT", W / 2, H / 2, H * 0.24); }, 9000);
    B.cyl(q, 0, 0, 0, 0.004, 0.0085, 0.0082, { mat: CMAT.red, ctl: jc }, 28, { mat: CMAT.cap, ctl: jc, art: ja });
    // striped border round the EMERG BRK legend
    for (const [u, v, w, h] of [[0.046, -0.0215, 0.070, 0.0065], [0.0775, -0.036, 0.0065, 0.028]] as const) hazard(offset(LV, u, v, 0.004), w, h);
    placard(offset(LV, 0.060, -0.033, 0.004), 0.024, 0.013, ["EMERG", "BRK"], { size: 0.0024, th: 0.0006 });
    // EMERG / PARK BRK: yellow T handle, and the brake accumulator gauge beside it
    const h = offset(LV, 0.027, -0.044, 0.0);
    const pc = addControl({ id: "PBRAKE", name: "EMERG / PARK BRK handle", kind: "lever", hit: hitBox(offset(h, 0, 0, 0.03), 0.027, 0.010, 0.03), pivot: h.o, axis: h.u });
    B.cyl(h, 0, 0, 0, 0.012, 0.0135, 0.011, sty(CMAT.black), 24);
    B.cyl(h, 0, 0, 0.010, 0.030, 0.0050, 0.0045, { mat: CMAT.metal, ctl: pc }, 14);
    strap([at(h, -0.030, -0.001, 0.033), at(h, -0.012, 0, 0.035), at(h, 0.012, 0, 0.035), at(h, 0.030, -0.001, 0.033)], h.v, 0.013, 0.010, { mat: CMAT.yellow, ctl: pc }, 2.6);
    const bg = offset(LV, -0.014, -0.062, 0.002);
    panel(bg, 0.042, 0.042, { colour: "black", depth: 0.006, border: false, items: [{ kind: "gauge", u: 0, v: 0, w: 0.034, style: "dial", text: "BRAKE" }] });
  }
  // right: cabin altimeter, BUNO plate, HOOK handle, checklist placard, WING FOLD, caution light panel
  const RV = panelFrame([4.312, 0.348, 0.760], -10, 20);
  panel(RV, 0.176, 0.200, { colour: "grey", depth: 0.010, border: false, items: [] });
  {
    const c = offset(RV, -0.052, -0.026, 0.006);
    panel(c, 0.066, 0.066, { colour: "black", depth: 0.012, border: false, items: [{ kind: "gauge", u: 0, v: 0, w: 0.052, style: "dial", text: "ALT" }] });
    for (const [a, b] of [[-1, -1], [1, -1], [1, 1], [-1, 1]]) bolt(c, a * 0.028, b * 0.028, 0.0024);
    placard(offset(RV, 0.002, -0.030, 0.001), 0.034, 0.044, ["BUNO"], { size: 0.0042 });
    placard(offset(RV, 0.048, 0.040, 0.001), 0.060, 0.090, ["LANDING", "WHEELS", "FLAPS", "HOOK", "ANTISKID", "HARNESS", "DISPENSER", "EJECT SEL"], { size: 0.0040 });
    placard(offset(RV, 0.046, -0.022, 0.001), 0.062, 0.030, ["WING FOLD", "PULL TO REL", "PUSH TO LOCK"], { size: 0.0032 });
    // WING FOLD: grey lever on a round boss
    const w = offset(RV, 0.054, -0.056, 0), wc = addControl({ id: "WINGFOLD", name: "WING FOLD switch", kind: "lever", hit: hitBox(offset(w, 0, 0, 0.012), 0.02, 0.012, 0.012), pivot: w.o, axis: w.n, positions: ["FOLD", "HOLD", "SPREAD"] });
    B.cyl(w, 0, 0, 0, 0.012, 0.014, 0.0125, { mat: CMAT.light, ctl: wc }, 28);
    strap([at(w, -0.004, 0.002, 0.013), at(w, 0.014, -0.004, 0.017), at(w, 0.030, -0.008, 0.017)], w.v, 0.012, 0.009, { mat: CMAT.light, ctl: wc }, 3);
    // HOOK: light grey handle on a shaft in a slot
    const piv = offset(RV, -0.024, 0.058, 0), hc = addControl({ id: "HOOK", name: "Arresting HOOK handle", kind: "lever", hit: hitBox(offset(piv, 0, -0.03, 0.04), 0.03, 0.05, 0.04), pivot: piv.o, axis: piv.u });
    B.rbox(piv, 0, -0.018, 0.001, 0.009, 0.050, 0.002, 0.001, sty(CMAT.black));
    B.tube([at(piv, 0, 0, 0), at(piv, 0, -0.004, 0.040)], [0.0055, 0.0055], { mat: CMAT.metal, ctl: hc }, 12);
    strap([at(piv, 0, 0.012, 0.044), at(piv, 0, -0.012, 0.050), at(piv, 0, -0.040, 0.044)], piv.u, 0.026, 0.019, { mat: CMAT.light, ctl: hc }, 3.4);
    const ha = B.addArt(0.012, 0.034, (g, W, H) => { g.fillStyle = "rgb(150,153,150)"; g.fillRect(0, 0, W, H); g.fillStyle = "rgb(40,40,42)"; g.translate(W / 2, H / 2); g.rotate(Math.PI / 2); legend(g, "HOOK", 0, 0, W * 0.62); }, 6000);
    B.rect({ ...piv, o: at(piv, 0, -0.014, 0.0598) }, 0, 0, 0.012, 0.034, { mat: CMAT.cap, ctl: hc, art: ha });
    // caution light panel: 12 windows (sim-driven HOOK first; the photo's legends are too small to read)
    const f = panelFrame([4.372, 0.362, 0.655], -8, 50);
    const it: Item[] = [];
    for (let r = 0; r < 6; r++) for (let k = 0; k < 4; k++) it.push({ kind: "lamp", u: -0.054 + k * 0.036, v: 0.0275 - r * 0.011, w: 0.034, h: 0.0095, text: r === 0 && k === 0 ? "HOOK" : "", colour: "amber", id: r === 0 && k === 0 ? "L.HOOK" : `L.CLP${r}${k}` });
    panel(f, 0.158, 0.076, { colour: "black", depth: 0.010, border: false, items: it });
  }

  B.group("Glareshield_HUD");
  // ================================================================ glareshield: outline of the lip from two photos
  // (nasa_e95-43155-7 and rama_6186 agree within 1 cm at s 4.27): flat crown, round shoulders over the DDIs, sides
  // dropping past the outboard columns and tucking in at the bottom
  const LIP: [number, number][] = [[0, 1.226], [0.10, 1.226], [0.150, 1.221], [0.195, 1.206], [0.235, 1.183], [0.270, 1.153], [0.300, 1.116], [0.322, 1.075], [0.334, 1.030], [0.337, 0.990], [0.332, 0.955]];
  {
    const half = smooth(LIP.map(([y, z]) => [0, y, z] as V3), 4);
    const full = [...half.slice(1).reverse().map((p) => [0, -p[1], p[2]] as V3), ...half];
    const row = (s: number, k: number, dz: number, lean = 0.10): V3[] => full.map((p) => [s - lean * Math.max(0, 1.10 - p[2]), p[1] * k, 0.955 + (p[2] - 0.955) * k + dz]);
    const R = [row(3.93, 0.80, -0.035), row(3.98, 0.90, -0.022), row(4.06, 0.96, -0.010), row(4.15, 0.99, -0.003), row(4.24, 1.0, 0), row(4.276, 1.001, 0), row(4.2825, 0.999, 0), row(4.284, 0.994, 0), row(4.281, 0.989, 0), row(4.20, 0.982, 0), row(4.10, 0.962, -0.004)];
    B.grid(R, sty(CMAT.hood), false);
    // seams, tie-down clips and a front closure
    for (const sd of [-1, 1]) for (const [s, y, z] of [[4.21, 0.205, 1.2025], [4.10, 0.195, 1.193], [4.23, 0.292, 1.129], [4.13, 0.285, 1.128]] as const) B.rbox(panelFrame([s, sd * y, z + 0.003], sd * 90, 60), 0, 0, 0, 0.0045, 0.0022, 0.0022, 0.0008, sty(CMAT.black));
    B.rbox(panelFrame([3.97, 0, 1.065], 0, 0), 0, 0, 0, 0.20, 0.09, 0.03, 0.03, sty(CMAT.hood));
  }
  {
    // grey HUD control box overhanging the UFC: plain face, GO / NO-GO lamps and BIT button at its right end
    const f = panelFrame([4.346, 0, 1.223], 0, 42);
    panel(f, 0.158, 0.030, { colour: "dgrey", depth: 0.012, border: false, items: [
      { kind: "lamp", u: 0.052, v: 0.008, w: 0.008, h: 0.008, text: "", colour: "green", id: "L.GO", legendBelow: "GO" }, { kind: "lamp", u: 0.052, v: -0.007, w: 0.008, h: 0.008, text: "", colour: "amber", id: "L.NOGO" },
      { kind: "key", u: 0.067, v: 0.004, w: 0.009, h: 0.009, text: "", id: "HUD.BIT", name: "HUD BIT", legendBelow: "BIT", round: true },
      { kind: "label", u: 0.052, v: -0.0145, text: "NOGO", h: 0.0016 } ] });
    B.rbox(panelFrame([4.300, 0, 1.223], 0, 90), 0, 0, 0, 0.078, 0.036, 0.007, 0.003, sty(CMAT.dgrey));     // top plate back to the hood
    for (const s of [-1, 1]) for (const v of [0.010, -0.010]) bolt(f, s * 0.074, v, 0.0020);
    // video camera: block with a cylinder across it, on the centreline
    B.rbox(panelFrame([4.262, -0.012, 1.238], 0, 90), 0, 0, 0, 0.034, 0.024, 0.011, 0.004, sty(CMAT.dgrey));
    B.rbox(panelFrame([4.262, -0.020, 1.254], 0, 90), 0, 0, 0, 0.018, 0.017, 0.013, 0.004, sty(CMAT.dgrey));
    B.cyl({ o: [4.258, 0.0, 1.258], u: [1, 0, 0], v: [0, 0, 1], n: [0, -1, 0] }, 0, 0, -0.040, 0.012, 0.0165, 0.0165, sty(CMAT.metal), 28, undefined, true);
    B.cyl({ o: [4.258, 0.0, 1.258], u: [1, 0, 0], v: [0, 0, 1], n: [0, -1, 0] }, 0, 0, -0.0415, -0.036, 0.0175, 0.0175, sty(CMAT.black), 28, undefined, true);
    // HUD collimator lens in its round well ahead of the camera
    const lw = panelFrame([4.150, 0, 1.226], 0, 90);
    B.cyl(lw, 0, 0, -0.01, 0.012, 0.078, 0.076, sty(CMAT.black), 48, false); B.cyl(lw, 0, 0, -0.012, -0.004, 0.074, 0.074, sty(CMAT.black), 48, sty(CMAT.lens));
  }
  // combiner frames: open machined triangles leaning aft 40 deg; the glass edge sits in their aft rails and its
  // pointed top stands above them (rama_6184 / 6186; post tops solved at s 4.237, y +-0.076, z 1.353)
  const cf = (() => { const lo: V3 = [4.125, 0, 1.222], hi: V3 = [4.237, 0, 1.353], v = norm(sub(hi, lo)); return { o: lo, u: [0, 1, 0] as V3, v, n: norm(cross([0, 1, 0], v)) } as Frame; })();
  const CLEN = Math.hypot(4.237 - 4.125, 1.353 - 1.222);
  for (const sx of [-1, 1]) {
    const u = sx * 0.079, P = (v: number, n: number) => at(cf, u, v, n);
    const bar = (a: V3, b: V3, w: number, t: number) => strap([a, b], [0, 1, 0], t, w, sty(CMAT.black), 8);
    bar(P(-0.012, 0), P(CLEN, 0), 0.012, 0.007);                                  // aft rail, holds the glass
    bar(P(CLEN - 0.004, 0), P(CLEN - 0.030, -0.052), 0.008, 0.006);               // top link going forward
    bar(P(CLEN - 0.030, -0.052), P(0.045, -0.075), 0.008, 0.006);                 // fore rail
    bar(P(0.045, -0.075), P(-0.02, -0.050), 0.009, 0.006);
    bar(P(0.030, -0.004), P(0.082, -0.066), 0.006, 0.005); bar(P(0.095, -0.004), P(0.045, -0.072), 0.006, 0.005);   // web
    B.rbox({ ...cf, o: P(CLEN - 0.002, 0.003) }, 0, 0, 0, 0.005, 0.007, 0.006, 0.0015, sty(CMAT.black));          // clip
    B.rbox(panelFrame([4.115, u, 1.226], 0, 90), 0, 0, 0, 0.012, 0.048, 0.010, 0.003, sty(CMAT.black));             // foot
  }
  // magnetic compass on the right of the arch
  {
    const f = panelFrame([4.305, 0.348, 1.035], -28, 0);
    B.rbox(f, 0, 0, -0.022, 0.034, 0.030, 0.024, 0.008, sty(CMAT.black)); B.rbox(f, 0, 0.0325, -0.018, 0.036, 0.003, 0.030, 0.002, sty(CMAT.black));
    const a = B.addArt(0.044, 0.026, (g, W, H) => { g.fillStyle = "rgb(10,10,11)"; g.fillRect(0, 0, W, H); g.fillStyle = `rgb(${PAINT.legend.join(",")})`; g.strokeStyle = g.fillStyle; ["21", "S", "15"].forEach((t, k) => legend(g, t, W * (0.2 + 0.3 * k), H * 0.36, H * 0.26)); for (let k = 0; k < 19; k++) { g.beginPath(); g.moveTo(W * (0.05 + k * 0.05), H * 0.68); g.lineTo(W * (0.05 + k * 0.05), H * (k % 3 ? 0.80 : 0.90)); g.stroke(); } g.fillStyle = "rgb(150,60,30)"; g.fillRect(W * 0.495, 0, W * 0.012, H); }, 7000);
    B.rbox(f, 0, 0, 0.002, 0.026, 0.017, 0.002, 0.003, sty(CMAT.black), { mat: CMAT.cap, art: a });
    strap([[4.300, 0.350, 1.068], [4.312, 0.374, 1.070]], [1, 0, 0], 0.030, 0.006, sty(CMAT.metal));
  }

  // ================================================================ consoles: stations read off rama_6183
  const consolePanels = (side: -1 | 1, specs: { s0: number; s1: number; title: string; strip?: string; items: Item[] }[]) => {
    for (const p of specs) {
      const f = panelFrame([(p.s0 + p.s1) / 2, side * YC, CONSOLE + 0.007], 0, 90), len = p.s1 - p.s0;
      panel(f, 0.150, len - 0.003, { colour: "black", depth: 0.007, border: false, items: p.items });
      const n = Math.max(2, Math.round(len / 0.045));
      for (const sx of [-1, 1]) for (let k = 0; k < n; k++) bolt(f, sx * 0.0705, (k / (n - 1) - 0.5) * (len - 0.016), 0.0036);
      // section name on the inner margin, reading fore to aft
      if (p.strip) {
        const w = 0.0062, h = Math.min(len - 0.02, 0.05), art = B.addArt(w, h, (g, W, H) => { g.fillStyle = `rgb(${PAINT.black.join(",")})`; g.fillRect(0, 0, W, H); g.fillStyle = `rgb(${PAINT.legend.join(",")})`; const t = p.strip!; [...t].forEach((c, k) => legend(g, c, W / 2, H * (k + 0.5) / t.length, Math.min(W * 0.62, H / t.length * 0.72))); }, 6000);
        B.rect(f, -side * 0.0615, 0, w, h, { mat: CMAT.black, art }, 0.0004);
      }
    }
  };
  B.group("Console_Left");
  consolePanels(-1, [
    { s0: 4.385, s1: 4.545, title: "GND PWR", items: [
      { kind: "toggle", u: -0.050, v: 0.050, labels: ["A ON", "AUTO", "B ON"], id: "GPWR.1", name: "Ground power switch 1" }, { kind: "toggle", u: -0.020, v: 0.050, labels: ["A ON", "AUTO", "B ON"], id: "GPWR.2", name: "Ground power switch 2" },
      { kind: "toggle", u: -0.050, v: 0.008, labels: ["A ON", "AUTO", "B ON"], id: "GPWR.3", name: "Ground power switch 3" }, { kind: "toggle", u: -0.020, v: 0.008, labels: ["A ON", "AUTO", "B ON"], id: "GPWR.4", name: "Ground power switch 4" },
      { kind: "toggle", u: -0.035, v: -0.034, labels: ["RESET", "NORM", "OFF"], text: "EXT PWR", id: "GPWR.EXT", name: "External power" },
      { kind: "knob", u: 0.040, v: 0.040, w: 0.014, labels: ["TEST B", "", "TEST A"], text: "FIRE TEST", id: "FIRE.TEST", name: "FIRE TEST" } ] },
    { s0: 4.690, s1: 4.815, title: "APU / FUEL", items: [
      { kind: "label", u: -0.055, v: 0.052, text: "APU", h: 0.0026 }, { kind: "toggle", u: -0.055, v: 0.032, labels: ["ON", "OFF"], id: "APU", name: "APU switch" }, { kind: "lamp", u: -0.055, v: 0.004, w: 0.013, h: 0.009, text: "READY", colour: "green", id: "L.APURDY" },
      { kind: "toggle", u: -0.055, v: -0.026, labels: ["LEFT", "OFF", "RIGHT"], text: "ENG CRANK", id: "CRANK", name: "Engine crank switch" },
      { kind: "label", u: -0.018, v: 0.052, text: "PROBE", h: 0.0026 }, { kind: "toggle", u: -0.018, v: 0.030, labels: ["EXTEND", "RETRACT", "EMERG EXTD"], id: "PROBE", name: "Refuelling PROBE switch", guard: true, w: 0.018, h: 0.030 },
      { kind: "label", u: 0.036, v: 0.056, text: "EXT TANKS", h: 0.0026 }, { kind: "toggle", u: 0.020, v: 0.036, labels: ["ORIDE", "NORM", "STOP"], id: "FUEL.EXT", name: "External tanks" }, { kind: "toggle", u: 0.050, v: 0.036, labels: ["ORIDE", "NORM", "STOP"], id: "FUEL.EXT2", name: "External tanks, centreline" },
      { kind: "toggle", u: 0.020, v: -0.024, labels: ["ON", "OFF"], text: "DUMP", id: "FUEL.DUMP", name: "Fuel dump" }, { kind: "toggle", u: 0.050, v: -0.024, labels: ["INHIBIT", "NORM"], text: "INTR WING", id: "FUEL.INTR", name: "Internal wing fuel" } ] },
    { s0: 4.815, s1: 4.900, title: "EXT LT", items: [
      { kind: "knob", u: -0.045, v: 0.0, w: 0.014, labels: ["OFF", "DIM", "BRT"], text: "POSITION", id: "EXT.POS", name: "Position lights" }, { kind: "knob", u: 0.0, v: 0.0, w: 0.014, labels: ["OFF", "", "BRT"], text: "FORMATION", id: "EXT.FORM", name: "Formation lights" },
      { kind: "toggle", u: 0.045, v: 0.004, labels: ["BRT", "OFF", "DIM"], text: "STROBE", id: "EXT.STROBE", name: "Strobe" } ] },
    { s0: 4.900, s1: 4.985, title: "FCS", items: [
      { kind: "toggle", u: -0.03, v: 0.004, labels: ["ORIDE", "NORM"], text: "GAIN", id: "FCS.GAIN", name: "FCS GAIN switch", guard: true }, { kind: "toggle", u: 0.03, v: 0.004, labels: ["ON", "OFF"], text: "FCS RESET", id: "FCS.RESET" } ] },
    { s0: 4.985, s1: 5.145, title: "COMM", items: [
      { kind: "knob", u: -0.050, v: 0.050, w: 0.012, text: "VOX", id: "COMM.VOX", labels: [] }, { kind: "knob", u: -0.017, v: 0.050, w: 0.012, text: "ICS", id: "COMM.ICS", labels: [] }, { kind: "knob", u: 0.017, v: 0.050, w: 0.012, text: "RWR", id: "COMM.RWR", labels: [] }, { kind: "knob", u: 0.050, v: 0.050, w: 0.012, text: "WPN", id: "COMM.WPN", labels: [] },
      { kind: "toggle", u: -0.03, v: -0.030, labels: ["ON", "OFF"], text: "IFF MASTER", id: "COMM.IFF" }, { kind: "toggle", u: 0.03, v: -0.030, labels: ["CIPHER", "OFF", "PLAIN"], text: "CRYPTO", id: "COMM.CRYPTO" } ] },
    { s0: 5.145, s1: 5.230, title: "", items: [] }, { s0: 5.230, s1: 5.330, title: "", items: [] },
  ]);
  // DISP button and a light grey knob on the sill, oxygen / comm lead
  { const f = panelFrame([4.566, -RAIL + 0.004, 0.926], 90, 18); const a = B.addArt(0.028, 0.028, (g, W, H) => { g.fillStyle = "rgb(158,36,26)"; g.fillRect(0, 0, W, H); g.fillStyle = "rgb(228,222,214)"; legend(g, "DISP", W / 2, H / 2, H * 0.24); }, 7000);
    B.cyl(f, 0, 0, 0, 0.016, 0.010, 0.010, sty(CMAT.metal), 20); B.cyl(f, 0, 0, 0.014, 0.024, 0.0165, 0.0160, sty(CMAT.red), 32, { mat: CMAT.cap, art: a }, true);
    B.cyl(panelFrame([4.450, -RAIL - 0.012, 0.880], 90, 10), 0, 0, 0, 0.032, 0.0085, 0.0085, sty(CMAT.light), 20);
    placard(panelFrame([4.500, -RAIL + 0.004, 0.925], 90, 14), 0.032, 0.014, ["CANOPY", "EMERG"], { size: 0.003 }); }
  B.tube(smooth([[5.30, -0.33, CONSOLE + 0.01], [5.20, -0.31, CONSOLE + 0.055], [5.06, -0.25, CONSOLE + 0.06], [4.98, -0.215, CONSOLE + 0.03]]), Array(16).fill(0.0125), sty(CMAT.olive), 14);

  B.group("Console_Right");
  consolePanels(1, [
    { s0: 4.375, s1: 4.458, title: "ELEC", strip: "ELEC", items: [
      { kind: "gauge", u: -0.036, v: 0.022, w: 0.034, style: "dial", text: "BATT" }, { kind: "toggle", u: -0.036, v: -0.018, labels: ["ON", "OFF", "ORIDE"], text: "BATT", id: "ELEC.BATT" },
      { kind: "toggle", u: 0.004, v: -0.006, labels: ["NORM", "OFF"], text: "L GEN", id: "ELEC.LGEN" }, { kind: "toggle", u: 0.042, v: -0.006, labels: ["NORM", "OFF"], text: "R GEN", id: "ELEC.RGEN" } ] },
    { s0: 4.458, s1: 4.545, title: "ECS", strip: "ECS", items: [
      { kind: "toggle", u: -0.040, v: 0.024, labels: ["AUTO", "MAN", "OFF/RAM"], id: "ECS.MODE2", name: "ECS mode" }, { kind: "label", u: -0.040, v: -0.0015, text: "PITOT ANTI ICE", h: 0.0022 }, { kind: "toggle", u: -0.040, v: -0.022, labels: ["ON", "AUTO"], id: "ECS.PITOT", name: "Pitot anti-ice" },
      { kind: "knob", u: 0.002, v: 0.016, w: 0.015, labels: ["COLD", "", "HOT"], text: "CABIN TEMP", id: "ECS.TEMP" }, { kind: "knob", u: 0.044, v: 0.016, w: 0.015, labels: ["LOW", "", "HIGH"], text: "SUIT TEMP", id: "ECS.DEFOG" }, { kind: "toggle", u: 0.024, v: -0.024, labels: ["NORM", "DUMP"], text: "", id: "ECS.PRESS" } ] },
    { s0: 4.545, s1: 4.632, title: "INTR LT", strip: "INTR LT", items: [
      { kind: "label", u: -0.040, v: 0.036, text: "CONSOLES", h: 0.0024 }, { kind: "knob", u: -0.040, v: 0.020, w: 0.017, id: "LT.CONSOLE", labels: ["OFF", "", "BRT"], name: "Console lights", noArc: true }, { kind: "knob", u: 0.000, v: 0.020, w: 0.017, text: "INST PNL", id: "LT.INST", labels: [], name: "Instrument panel lights" }, { kind: "knob", u: 0.040, v: 0.020, w: 0.017, text: "FLOOD", id: "LT.FLOOD", labels: [], name: "Flood lights" },
      { kind: "label", u: -0.040, v: -0.008, text: "LT TEST", h: 0.0022 }, { kind: "toggle", u: -0.040, v: -0.026, labels: ["TEST", "OFF"], id: "LT.TEST", name: "Light test" }, { kind: "knob", u: 0.040, v: -0.022, w: 0.017, text: "CHART", id: "LT.CHART", labels: [], name: "Chart light" }, { kind: "toggle", u: 0.002, v: -0.024, labels: ["NVG", "NITE", "DAY"], id: "LT.MODE", name: "Lighting mode" } ] },
    { s0: 4.632, s1: 4.722, title: "SNSR", strip: "SNSR", items: [
      { kind: "label", u: -0.040, v: 0.038, text: "FLIR", h: 0.0026 }, { kind: "toggle", u: -0.040, v: 0.020, labels: ["ON", "STBY", "OFF"], id: "SNSR.FLIR" }, { kind: "label", u: -0.030, v: -0.002, text: "RADAR", h: 0.0026 }, { kind: "knob", u: -0.034, v: -0.020, w: 0.022, labels: ["OFF", "STBY", "OPR"], id: "SNSR.RADAR", name: "Radar" }, { kind: "knob", u: 0.034, v: 0.0, w: 0.022, labels: ["OFF", "GND", "NAV", "IFA"], text: "INS", id: "SNSR.INS", name: "INS mode" } ] },
    { s0: 4.722, s1: 4.840, title: "KY-58", items: [
      { kind: "knob", u: -0.035, v: 0.015, w: 0.017, labels: ["P", "C", "LD", "RV"], text: "MODE", id: "KY.MODE" }, { kind: "knob", u: 0.035, v: 0.015, w: 0.017, labels: ["1", "2", "3", "4", "5", "6"], text: "FILL", id: "KY.FILL" } ] },
    { s0: 4.840, s1: 4.930, title: "", items: [] }, { s0: 4.930, s1: 5.070, title: "", items: [] }, { s0: 5.070, s1: 5.230, title: "", items: [] }, { s0: 5.230, s1: 5.330, title: "", items: [] },
  ]);
  // canopy switch on the right wall under the sill, breaker panel beside it
  { const w = panelFrame([4.70, WALL - 0.006, 0.80], -90, 0);
    buildItem(offset(w, -0.05, 0.02, 0.0), { kind: "toggle", u: 0, v: 0, labels: ["OPEN", "HOLD", "CLOSE"], id: "CANOPY", name: "CANOPY switch" }); placard(offset(w, -0.05, 0.045, 0), 0.036, 0.010, ["CANOPY"], { size: 0.004 });
    panel(offset(w, 0.06, 0, 0.004), 0.13, 0.10, { colour: "black", depth: 0.01, border: false });
    for (let r = 0; r < 3; r++) for (let k = 0; k < 5; k++) { B.cyl(offset(w, 0.06, 0, 0.004), -0.048 + k * 0.024, 0.030 - r * 0.028, 0, 0.004, 0.0062, 0.0060, sty(CMAT.metal), 14); B.cyl(offset(w, 0.06, 0, 0.004), -0.048 + k * 0.024, 0.030 - r * 0.028, 0.004, 0.012, 0.0040, 0.0036, sty(CMAT.rubber), 14); } }
  B.group("Throttles");
  // ================================================================ throttles: two big rounded grips side by side, the
  // right one's inboard face carrying the finger switches (rama_6183 / 6184 / 6186; face at y -0.272, crown z 0.829)
  {
    const TS = 4.655, TZ = 0.768;
    const qf = panelFrame([4.6175, -YC, CONSOLE + 0.007], 0, 90);
    panel(qf, 0.150, 0.142, { colour: "black", depth: 0.007, border: false, items: [{ kind: "label", u: 0.066, v: 0.055, text: "MAX", h: 0.003 }, { kind: "label", u: 0.066, v: 0.020, text: "MIL", h: 0.003 }, { kind: "label", u: 0.066, v: -0.050, text: "IDLE", h: 0.003 }] });
    for (const u of [0.036, -0.016]) {   // slots under brush seals
      B.rbox(qf, u, 0, 0.0004, 0.0125, 0.068, 0.0014, 0.0008, sty(CMAT.rubber));
      for (let k = 0; k < 44; k++) for (const s of [-1, 1]) { const v = -0.066 + k * 0.003; B.tube([at(qf, u + s * 0.013, v, 0.002), at(qf, u + s * 0.0045, v + ((k * 7) % 5 - 2) * 0.0006, 0.0065)], [0.0013, 0.0007], sty(CMAT.brush), 5); }
    }
    const pivot: V3 = [4.640, -0.33, CONSOLE - 0.10];
    const ctl = addControl({ id: "THROTTLE", name: "Throttles", kind: "lever", hit: { c: [TS, -0.33, TZ], u: [0, 1, 0], v: [1, 0, 0], n: [0, 0, 1], h: [0.07, 0.05, 0.065] }, pivot, axis: [0, 1, 0] });
    const G: Style = { mat: CMAT.rubber, ctl }, K: Style = { mat: CMAT.black, ctl };
    // grip section in the side plane: a rounded, forward-leaning kidney
    const prof = (y: number, k: number, ds = 0, dz = 0, ks = 1): V3[] => { const r: V3[] = []; for (let j = 0; j <= 48; j++) { const a = j / 48 * Math.PI * 2, cs = Math.cos(a), sn = Math.sin(a);
      const x = se(cs, 2.5) * 0.043 * k * ks, z = se(sn, 2.3) * 0.060 * k, bulge = 0.006 * Math.cos(2 * a) * k; r.push([TS + ds + x * 0.95 + z * -0.22 + bulge * 0.5, y, TZ + dz + z + x * 0.10]); } return r; };
    // left (outboard) grip, then a 3 mm gap, then the right grip
    loft([prof(-0.4080, 0.001), prof(-0.4080, 0.55), prof(-0.4050, 0.72), prof(-0.3960, 0.84), prof(-0.3820, 0.91), prof(-0.3620, 0.95), prof(-0.3420, 0.96), prof(-0.3385, 0.93), prof(-0.3375, 0.80), prof(-0.3375, 0.001)], G);
    loft([prof(-0.3345, 0.001), prof(-0.3345, 0.80), prof(-0.3335, 0.94), prof(-0.3300, 0.98), prof(-0.3100, 1.0), prof(-0.2880, 1.0), prof(-0.2790, 0.985), prof(-0.2740, 0.94), prof(-0.2725, 0.88), prof(-0.2735, 0.80), prof(-0.2740, 0.001)], G);
    for (const y of [-0.318, -0.370]) strap([[4.630, y, CONSOLE - 0.02], [4.640, y, 0.700], [4.652, y, 0.735]], [1, 0, 0], 0.030, 0.012, { mat: CMAT.metal, ctl }, 5);
    // switches on the inboard face (frame: u forward, v up, n inboard)
    const sf: Frame = { o: [TS, -0.2730, TZ], u: [-1, 0, 0], v: [0, 0, 1], n: [0, 1, 0] };
    const hat = (u: number, v: number, r: number, h: number) => { B.cyl(sf, u, v, -0.001, 0.003, r * 1.5, r * 1.4, K, 24); B.cyl(sf, u, v, 0.003, h, r * 0.75, r * 0.8, G, 18, false); B.cyl(sf, u, v, h - 0.002, h + 0.002, r, r * 0.92, G, 18); for (let k = 0; k < 8; k++) { const a = k * Math.PI / 4; B.rbox({ ...sf, o: at(sf, u + Math.cos(a) * r * 0.95, v + Math.sin(a) * r * 0.95, h) }, 0, 0, 0, 0.0009, 0.0009, 0.0022, 0.0004, G); } };
    hat(0.017, 0.032, 0.0072, 0.013);                                  // upper knurled hat
    B.rbox(sf, 0.010, 0.002, 0.002, 0.0125, 0.0100, 0.0040, 0.002, K);  // ridged slide
    for (let k = -2; k <= 2; k++) B.rbox(sf, 0.010 + k * 0.0046, 0.002, 0.0065, 0.0010, 0.0088, 0.0022, 0.0006, G);
    hat(-0.013, -0.008, 0.0082, 0.011);                                 // designator (sculpted disc)
    hat(-0.004, -0.035, 0.0062, 0.012);
    B.cyl(sf, -0.022, 0.018, 0, 0.006, 0.0052, 0.0046, G, 16);
    // crown knob and a guarded button on the aft shoulder
    const tf = panelFrame([TS - 0.014, -0.302, TZ + 0.059], 0, 82); B.cyl(tf, 0, 0, -0.004, 0.006, 0.0125, 0.0120, K, 26); B.cyl(tf, 0, 0, 0.006, 0.0075, 0.0120, 0.0090, G, 26);
    B.cyl(panelFrame([TS + 0.036, -0.312, TZ + 0.020], 0, 20), 0, 0, -0.002, 0.006, 0.0065, 0.0058, K, 18);
  }

  B.group("Tub");
  // dark closure behind the instrument plate, so gaps between the panels never show the outside
  B.rbox(panelFrame([4.015, 0, 0.83], 0, 0), 0, 0, 0, 0.33, 0.17, 0.055, 0.004, sty(CMAT.black));
  B.rbox(panelFrame([4.10, 0, 0.93], 0, 0), 0, 0, 0, 0.30, 0.055, 0.06, 0.004, sty(CMAT.black));

  B.group("Stick_Pedals");
  // ================================================================ stick, pedals
  // Rebuilt 2026-12-23. Every number is a measurement: head face traced from nasa_e95-43155-7 (almost square-on, 0.159
  // mm per pixel of the crop), positions triangulated from rama_6180 / 6183 (same jet) and checked in the NASA photo
  // (another jet): trim hat, castle switch and red button fall within 10 px there.
  {
    const pivot: V3 = [4.434, 0, 0.462];
    const ctl = addControl({ id: "STICK", name: "Control stick", kind: "lever", hit: { c: [4.41, 0, 0.84], u: [0, 1, 0], v: [0, 0, 1], n: [1, 0, 0], h: [0.055, 0.09, 0.04] }, pivot, axis: [0, 1, 0], axis2: [1, 0, 0] });
    const G: Style = { mat: CMAT.grip, ctl }, K: Style = { mat: CMAT.black, ctl }, M: Style = { mat: CMAT.metal, ctl };
    const SEG = 72;
    const ring = (c: V3, w: number, d: number, ex = 2.3, yaw = 0): V3[] => { const r: V3[] = [], cy = Math.cos(yaw), sy = Math.sin(yaw);
      for (let j = 0; j <= SEG; j++) { const a = j / SEG * Math.PI * 2, x = se(Math.cos(a), ex) * w / 2, f = se(Math.sin(a), ex) * d / 2; r.push([c[0] - f * cy - x * sy, c[1] + x * cy - f * sy, c[2]]); } return r; };
    // ---- base: grey dished plate on the floor, pivot housing, boot tube, main housing with its lettering, collar
    const fl = panelFrame([4.434, -0.002, FLOOR], 0, 90);
    B.cyl(fl, 0, 0, 0, 0.040, 0.066, 0.060, sty(CMAT.black), 40, false); B.cyl(fl, 0, 0, 0.040, 0.052, 0.060, 0.055, sty(CMAT.light), 40, sty(CMAT.light)); B.cyl(fl, 0, 0, 0.052, 0.060, 0.040, 0.037, sty(CMAT.metal), 40);
    const ax = (z: number): V3 => [lerp(4.434, 4.421, (z - 0.45) / 0.30), lerp(-0.002, 0.004, (z - 0.45) / 0.30), z];
    const cy = (z0: number, z1: number, r0: number, r1: number, st: Style) => { const p = ax(z0), q = ax(z1), n = norm(sub(q, p)); B.cyl({ o: p, n, u: [0, 1, 0], v: norm(cross(n, [0, 1, 0])) }, 0, 0, 0, Math.hypot(...sub(q, p)), r0, r1, st, 40, st, true); };
    cy(0.455, 0.500, 0.0330, 0.0320, { mat: CMAT.rubber, ctl }); cy(0.500, 0.506, 0.0338, 0.0338, K);
    cy(0.506, 0.672, 0.0285, 0.0275, K);                                            // housing
    for (const z of [0.512, 0.590, 0.664]) cy(z, z + 0.006, 0.0298, 0.0298, K);
    cy(0.670, 0.700, 0.0300, 0.0290, G); cy(0.700, 0.704, 0.0312, 0.0312, M); cy(0.704, 0.724, 0.0300, 0.0296, G); cy(0.724, 0.730, 0.0262, 0.0262, { mat: CMAT.rubber, ctl }); cy(0.730, 0.752, 0.0286, 0.0282, G);
    // housing lettering running up the tube (rama_6180: "... ASSY ..."; the number itself is not legible)
    { const o = ax(0.590), f: Frame = { o: [o[0] + 0.0286, o[1] - 0.004, o[2]], u: [0, 1, 0], v: [0, 0, 1], n: [1, 0, 0] };
      const a = B.addArt(0.010, 0.120, (g, W, H) => { g.fillStyle = `rgb(${PAINT.black.join(",")})`; g.fillRect(0, 0, W, H); g.fillStyle = `rgb(${PAINT.legend.join(",")})`; g.translate(W / 2, H / 2); g.rotate(-Math.PI / 2); legend(g, "GRIP ASSY", 0, 0, W * 0.42); }, 5000);
      B.rect(f, 0, 0, 0.010, 0.120, { mat: CMAT.black, art: a, ctl }, 0.0004); }
    // cable bundle in a black sleeve on the forward right side, with its clamps
    B.tube(smooth([[4.402, 0.024, 0.726], [4.390, 0.029, 0.690], [4.390, 0.031, 0.620], [4.398, 0.031, 0.540], [4.408, 0.028, 0.470]]), Array(21).fill(0).map((_, k) => 0.0185 + 0.0012 * Math.sin(k * 1.9)), { mat: CMAT.rubber, ctl }, 20);
    B.tube(smooth([[4.398, -0.020, 0.715], [4.386, -0.018, 0.650], [4.396, -0.014, 0.520]]), Array(11).fill(0.009), { mat: CMAT.rubber, ctl }, 14);

    // ---- handle: straight and stout from the collar, narrowing and curving forward and left into the head
    const HO: V3 = [4.392, -0.0306, 0.896];                      // face point under the castle switch
    const H = { ...panelFrame(HO, 5, 32), o: HO };
    const hand: [V3, number, number, number][] = [[[4.4205, 0.004, 0.744], 0.0560, 0.0560, 2.05], [[4.4205, 0.004, 0.752], 0.0572, 0.0572, 2.1], [[4.420, 0.004, 0.766], 0.0550, 0.0575, 2.2], [[4.4195, 0.004, 0.782], 0.0510, 0.0560, 2.3],
      [[4.418, 0.003, 0.798], 0.0470, 0.0530, 2.35], [[4.415, 0.001, 0.814], 0.0430, 0.0495, 2.35], [[4.410, -0.003, 0.830], 0.0395, 0.0455, 2.35], [[4.404, -0.008, 0.845], 0.0365, 0.0420, 2.3], [[4.397, -0.013, 0.858], 0.0345, 0.0390, 2.3]];
    // head outline (photo pixels about the castle switch, converted to metres on the face)
    const PXH: [number, number][] = [[1152, 455], [1180, 474], [1230, 482], [1290, 474], [1345, 462], [1400, 470], [1470, 500], [1560, 505], [1625, 470], [1665, 428], [1720, 402], [1775, 368], [1812, 325], [1829, 275], [1822, 225], [1795, 175], [1752, 137], [1695, 109], [1620, 96], [1540, 99], [1450, 115], [1370, 144], [1300, 186], [1240, 238], [1194, 295], [1163, 355], [1148, 410]];
    const OUT = PXH.map(([x, y]) => [(x - 1465) * 0.1587e-3, (340 - y) * 0.1635e-3] as [number, number]);
    const C0: [number, number] = [0.004, 0.006];
    const rayOut = (a: number): [number, number] => { const d = [Math.cos(a), Math.sin(a)]; let best = 0;
      for (let k = 0; k < OUT.length; k++) { const p0 = [OUT[k][0] - C0[0], OUT[k][1] - C0[1]], q = OUT[(k + 1) % OUT.length], ex = q[0] - C0[0] - p0[0], ey = q[1] - C0[1] - p0[1], den = d[0] * ey - d[1] * ex; if (Math.abs(den) < 1e-12) continue;
        const t = (p0[0] * ey - p0[1] * ex) / den, s = (p0[0] * d[1] - p0[1] * d[0]) / den; if (t > 0 && s >= -1e-9 && s <= 1 + 1e-9) best = Math.max(best, t); }
      return [d[0] * best, d[1] * best]; };
    let RAY = Array.from({ length: SEG }, (_, j) => rayOut(j / SEG * Math.PI * 2));
    for (let it = 0; it < 2; it++) RAY = RAY.map((p, j) => { const a = RAY[(j + SEG - 1) % SEG], b = RAY[(j + 1) % SEG]; return [p[0] * 0.5 + (a[0] + b[0]) * 0.25, p[1] * 0.5 + (a[1] + b[1]) * 0.25] as [number, number]; });
    // the raised rim runs from the red button round the top to the right lobe; none along the underside
    const rimW = (j: number) => { let d = (j % SEG) / SEG * 360; if (d > 180) d -= 360; const s = (x: number) => { x = Math.max(0, Math.min(1, x)); return x * x * (3 - 2 * x); }; return d >= 0 ? 1 : d > -90 ? s((d + 28) / 24) : s((-d - 142) / 20); };
    const hr = (k: number, c: number, rim = 0, inset = 0): V3[] => Array.from({ length: SEG + 1 }, (_, j) => { const [u, v] = RAY[j % SEG], l = Math.hypot(u, v), q = Math.max(0, l * k - inset) / l; return at(H, C0[0] + u * q, C0[1] + v * q, c + rim * rimW(j)); });
    const RIM = 0.0085;
    const hb = hr(0.70, -0.030), nk = ring(...hand[8]);
    const ease = (k: number) => k * k * (3 - 2 * k), mix = (a: V3[], b: V3[], k: number) => a.map((p, j) => add(mul(p, 1 - k), mul(b[j], k)));
    loft([...hand.map((h) => ring(...h)), ...[0.25, 0.5, 0.75].map((k) => mix(nk, hb, ease(k))), hb, hr(0.86, -0.0245), hr(0.955, -0.0165), hr(0.995, -0.008), hr(1.0, 0.0, RIM * 0.5), hr(0.998, 0.0, RIM), hr(1, 0.0006, RIM + 0.0010, 0.0010), hr(1, 0.0006, RIM + 0.0012, 0.0021),
      hr(1, 0.0004, RIM + 0.0006, 0.0031), hr(1, 0.0002, RIM * 0.75, 0.0036), hr(1, 0.0001, RIM * 0.25, 0.0040), hr(1, 0, 0, 0.0052), hr(0.80, 0.0002), hr(0.55, 0.0004), hr(0.28, 0.0005), hr(0.001, 0.0005)], G);
    const P = (x: number, y: number): [number, number] => [(x - 1465) * 0.1587e-3, (340 - y) * 0.1635e-3];
    // the two cast webs across the face, from the rim down (one walls off the red button, one the trim pad)
    const web = (a: [number, number][], h0: number, h1: number) => { const p = a.map(([x, y], k) => { const [u, v] = P(x, y); return at(H, u, v, lerp(h0, h1, k / (a.length - 1)) / 2); }); strap(p, H.n, 0.0075, 0.0017, G, 4); };
    web([[1232, 262], [1290, 335], [1352, 415]], 0.0075, 0.0015); web([[1541, 112], [1556, 230], [1580, 350], [1602, 455]], 0.0085, 0.0010);
    // trim: raised pad, white-lettered ring, stepped knurled hat
    const [tu, tv] = P(1695, 292), sw = (u: number, v: number, c = 0) => offset(H, u, v, c);
    B.cyl(sw(tu, tv), 0, 0, -0.001, 0.0052, 0.0188, 0.0180, G, 48);
    const ta = B.addArt(0.036, 0.036, (g, W, H2) => { g.fillStyle = "rgb(96,97,98)"; g.fillRect(0, 0, W, H2); weather(g, W, H2, 91, 2); g.fillStyle = `rgb(${PAINT.legend.join(",")})`; g.translate(W / 2, H2 / 2);
      ["NOSE DN", "RWD", "NOSE UP", "LWD"].forEach((t, k) => { [...t].forEach((c, i) => { g.save(); g.rotate(k * Math.PI / 2 + (i - (t.length - 1) / 2) * 0.17); legend(g, c, 0, -W * 0.425, W * 0.075); g.restore(); }); }); }, 9000);
    B.cyl(sw(tu, tv), 0, 0, 0.0050, 0.0072, 0.0172, 0.0168, { mat: CMAT.metal, ctl }, 48, { mat: CMAT.grey, ctl, art: ta });
    for (const [c0, c1, r0, r1] of [[0.0072, 0.0100, 0.0130, 0.0128], [0.0100, 0.0106, 0.0128, 0.0108], [0.0106, 0.0112, 0.0104, 0.0088], [0.0112, 0.0118, 0.0084, 0.0066], [0.0118, 0.0124, 0.0062, 0.0042], [0.0124, 0.0131, 0.0036, 0.0016]]) B.cyl(sw(tu, tv), 0, 0, c0, c1, r0, r1, G, 40);
    // castle switch: boss, slotted crown ring, domed centre
    B.cyl(sw(0, 0), 0, 0, -0.001, 0.0040, 0.0172, 0.0162, G, 40); B.cyl(sw(0, 0), 0, 0, 0.0040, 0.0062, 0.0142, 0.0138, K, 40);
    for (let k = 0; k < 4; k++) { const r: V3[] = []; for (let j = 0; j <= 10; j++) { const a = (k + 0.13 + 0.74 * j / 10) * Math.PI / 2 + 0.35; r.push(at(H, Math.cos(a) * 0.0113, Math.sin(a) * 0.0113, 0.0082)); } strap(r, H.n, 0.0062, 0.0042, G, 4); }
    B.cyl(sw(0, 0), 0, 0, 0.0060, 0.0098, 0.0072, 0.0068, K, 28); B.cyl(sw(0, 0), 0, 0, 0.0098, 0.0112, 0.0068, 0.0044, G, 28);
    // red weapon release; the small stalk above the castle; undesignate button at the neck
    const [ru, rv] = P(1258, 418); B.cyl(sw(ru, rv), 0, 0, -0.001, 0.0026, 0.0086, 0.0082, G, 28); B.cyl(sw(ru, rv), 0, 0, 0.0026, 0.0068, 0.0062, 0.0059, { mat: CMAT.red, ctl }, 28, false); B.cyl(sw(ru, rv), 0, 0, 0.0068, 0.0080, 0.0059, 0.0038, { mat: CMAT.red, ctl }, 28);
    const [su, sv] = P(1475, 222); B.cyl(sw(su, sv), 0, 0, -0.001, 0.0045, 0.0044, 0.0040, G, 18); B.cyl(sw(su, sv), 0, 0, 0.0045, 0.0062, 0.0036, 0.0018, M, 18);
    const uf = sw(0.0165, -0.0205, -0.0005); B.cyl(uf, 0, 0, -0.004, 0.0030, 0.0066, 0.0062, G, 24); B.cyl(uf, 0, 0, 0.0030, 0.0050, 0.0044, 0.0040, { mat: CMAT.rubber, ctl }, 20); B.cyl(uf, 0, 0, 0.0050, 0.0056, 0.0022, 0.0018, K, 12);

    // ---- thumb block on the left of the handle: a flat-topped shoulder with a rounded lower corner, blended in
    const blk = (z: number, y0: number, y1: number, d: number, tip = 0): V3[] => { const r: V3[] = []; for (let j = 0; j <= SEG; j++) { const a = j / SEG * Math.PI * 2, x = se(Math.cos(a), 3.6), f = se(Math.sin(a), 3.2); r.push([4.426 - f * d / 2, (y0 + y1) / 2 + x * (y1 - y0) / 2, z - tip * x]); } return r; };
    loft([blk(0.756, -0.020, 0.004, 0.022), blk(0.757, -0.031, 0.006, 0.030), blk(0.761, -0.038, 0.008, 0.036), blk(0.768, -0.0425, 0.010, 0.040), blk(0.785, -0.0465, 0.010, 0.041), blk(0.806, -0.0495, 0.010, 0.040, -0.002), blk(0.8115, -0.0500, 0.008, 0.039, -0.003), blk(0.8130, -0.0488, 0.006, 0.037, -0.003), blk(0.8135, -0.030, -0.028, 0.002, 0)], G);
    // ridged thumb switch in a dark boot on the shoulder, and the thin guard behind it
    const tn = norm([0.42, -0.25, 0.88]), tS: Frame = (() => { const u = norm(cross([1, 0, 0], tn)); return { o: [4.430, -0.0375, 0.812] as V3, n: tn, u: mul(u, -1), v: norm(cross(tn, mul(u, -1))) }; })();
    B.rbox(tS, 0, 0, 0.004, 0.0112, 0.0130, 0.0060, 0.003, { mat: CMAT.rubber, ctl }); B.rbox(tS, 0, 0, 0.015, 0.0082, 0.0100, 0.0080, 0.002, K);
    for (let k = -2; k <= 2; k++) B.rbox(tS, k * 0.0036, 0, 0.0236, 0.0009, 0.0098, 0.0020, 0.0005, M);
    strap([at(tS, -0.012, -0.013, 0.002), at(tS, -0.010, -0.0165, 0.020), at(tS, 0.004, -0.0165, 0.027), at(tS, 0.015, -0.0145, 0.026)], tS.v, 0.0012, 0.009, G, 6);
    // assembly screw on the aft face; seam line round the neck
    B.cyl(panelFrame([4.4475, 0.002, 0.777], 0, 4), 0, 0, -0.002, 0.0008, 0.0058, 0.0055, G, 24); B.cyl(panelFrame([4.4475, 0.002, 0.777], 0, 4), 0, 0, 0.0008, 0.0010, 0.0032, 0.0032, { mat: CMAT.rubber, ctl }, 6);
    // trigger on the forward face under the head, in its guard; paddle lever below it
    B.tube(smooth([[4.386, -0.010, 0.848], [4.372, -0.008, 0.842], [4.366, -0.006, 0.828], [4.372, -0.004, 0.812]]), Array(16).fill(0.0046), K, 14);
    B.tube(smooth([[4.380, -0.012, 0.858], [4.360, -0.009, 0.850], [4.353, -0.006, 0.828], [4.362, -0.003, 0.802], [4.392, 0.000, 0.796]]), Array(21).fill(0.0026), G, 10);
    strap(smooth([[4.391, 0.004, 0.786], [4.378, 0.002, 0.768], [4.376, 0.000, 0.744], [4.384, -0.002, 0.722]]), [0, 1, 0], 0.024, 0.0035, M, 4);

    // ---- rudder pedals: ribbed treads with side flanges on hanging arms
    for (const sd of [-1, 1]) {
      const c = addControl({ id: sd < 0 ? "PEDAL.L" : "PEDAL.R", name: "Rudder pedal", kind: "lever", hit: hitBox(panelFrame([4.13, sd * 0.172, 0.52]), 0, 0, 0), pivot: [4.10, sd * 0.172, 0.68], axis: [0, 1, 0] });
      const T: Style = { mat: CMAT.metal, ctl: c }, pf = panelFrame([4.150, sd * 0.172, 0.500], 0, 24);
      B.rbox(pf, 0, 0, 0, 0.050, 0.062, 0.005, 0.003, T);
      for (let k = -4; k <= 4; k++) B.rbox(pf, 0, k * 0.013, 0.006, 0.047, 0.0022, 0.0028, 0.001, { mat: CMAT.black, ctl: c });
      for (const e of [-1, 1]) { B.rbox(pf, e * 0.050, 0, 0.012, 0.0025, 0.058, 0.014, 0.002, T); strap([at(pf, e * 0.046, 0.050, -0.004), [4.10, sd * 0.172 + e * 0.034, 0.68]], [1, 0, 0], 0.018, 0.006, T, 4); }
    }
  }

  B.group("Seat");
  // ================================================================ SJU-17 NACES seat (the seat's own placard in
  // usmc_ejection_seat_inspect reads "NACES ejection seat"). Cushion front, loop, handles and straps triangulated;
  // headbox shape from the usmc photo, its height from the canopy clearance.
  {
    const K = sty(CMAT.black), H = sty(CMAT.helmetish), O = sty(CMAT.mesh), W = sty(CMAT.webbing), M = sty(CMAT.metal);
    // bucket: floor, front apron and side plates that step up behind the thighs
    B.rbox(panelFrame([4.78, 0, 0.515], 0, 0), 0, 0, 0, 0.226, 0.055, 0.225, 0.012, K);
    for (const sd of [-1, 1]) {
      const y = sd * 0.236, F: Frame = { o: [4.78, y, 0.60], u: [-1, 0, 0], v: [0, 0, 1], n: [0, 1, 0] };
      const o: [number, number][] = [[-0.300, -0.13], [0.245, -0.13], [0.265, 0.02], [0.240, 0.070], [0.060, 0.095], [-0.060, 0.120], [-0.180, 0.200], [-0.300, 0.300]];
      slab({ ...F, o: [F.o[0], y + 0.006, F.o[2]] }, o, 0.6, 0.6, 0.012, K, K); slab({ o: [F.o[0], y - 0.006, F.o[2]], u: [1, 0, 0], v: [0, 0, 1], n: [0, -1, 0] }, o.map(([a, b]) => [-a, b] as [number, number]).reverse(), 0.6, 0.6, 0.012, K, K);
      for (const [a, b] of [[0.22, 0.03], [0.08, 0.06], [-0.05, 0.08], [-0.16, 0.14], [-0.25, 0.20], [0.18, -0.09], [-0.1, -0.09]] as const) B.cyl({ o: [F.o[0] - a, y - sd * 0.006, F.o[2] + b], u: [1, 0, 0], v: [0, 0, 1], n: [0, -sd, 0] }, 0, 0, 0, 0.003, 0.0065, 0.006, M, 12);
    }
    // seat cushion: thin quilted pad with two raised thigh supports either side of the stick, one smooth surface
    {
      const NS = 90, NY = 110, HWID = 0.222, rows: V3[][] = [];
      const ss = (a: number, b: number, x: number) => { const t = Math.max(0, Math.min(1, (x - a) / (b - a))); return t * t * (3 - 2 * t); };
      for (let i = 0; i <= NS; i++) { const s = 4.405 + 0.605 * i / NS, r: V3[] = [];
        for (let j = 0; j <= NY; j++) { const y = (j / NY * 2 - 1) * HWID, a = Math.abs(y);
          const thigh = ss(0.062, 0.100, a) * (1 - ss(4.60, 4.74, s)), front = ss(4.405, 4.455, s), notch = 1 - (1 - ss(0.064, 0.080, a)) * (1 - ss(4.548, 4.572, s));
          const edge = 1 - Math.pow(Math.max(0, (a - (HWID - 0.028)) / 0.028), 2.2);
          let z = 0.606 + 0.034 * thigh * (0.4 + 0.6 * ss(4.44, 4.52, s)) + 0.018 * ss(4.86, 5.0, s) - 0.006 * Math.cos(y * 15) * ss(4.60, 4.75, s);
          z -= 0.075 * (1 - front * (0.35 + 0.65 * front)); z = 0.545 + (z - 0.545) * Math.max(0, edge); z = 0.430 + (z - 0.430) * notch;
          r.push([s, y, z]); } rows.push(r); }
      B.grid(rows, O, false, (i, j) => [j / NY, i / NS]);
      // piping round the edge of the pad
      for (const sd of [-1, 1]) B.tube(smooth([[4.47, sd * 0.219, 0.566], [4.62, sd * 0.221, 0.575], [4.80, sd * 0.221, 0.566], [5.00, sd * 0.219, 0.580]]), Array(16).fill(0.0045), sty(CMAT.olive), 10);
    }
    // survival-kit front, leg-restraint snubbers and the red / orange safety items between the thighs
    B.rbox(panelFrame([4.525, 0, 0.515], 0, 10), 0, 0, 0, 0.056, 0.050, 0.030, 0.008, K);
    for (const sd of [-1, 1]) { B.cyl(panelFrame([4.548, sd * 0.052, 0.545], 0, 30), 0, 0, 0, 0.018, 0.008, 0.007, M, 16); B.rbox(panelFrame([4.553, sd * 0.032, 0.525], 0, 20), 0, 0, 0.004, 0.007, 0.009, 0.006, 0.002, sty(CMAT.red)); }
    // ejection loop: twisted yellow / black rope standing between the thighs, steel ferrules at the seat
    {
      const p = smooth([[4.548, -0.040, 0.610], [4.530, -0.047, 0.650], [4.512, -0.047, 0.695], [4.500, -0.034, 0.732], [4.494, -0.008, 0.750], [4.494, 0.018, 0.746], [4.500, 0.040, 0.722], [4.512, 0.049, 0.685], [4.530, 0.047, 0.645], [4.548, 0.038, 0.610]], 8);
      B.tube(p, p.map(() => 0.0088), sty(CMAT.rope), 20, [1, 0, 0.2]);
      for (const sd of [-1, 1]) B.tube([[4.545, sd * 0.040, 0.616], [4.566, sd * 0.036, 0.572], [4.580, sd * 0.030, 0.540]], [0.0098, 0.0092, 0.0080], M, 18);
    }
    // straps: leg garter over the left thigh, lap belts with Koch fittings, shoulder harness, blue lanyard on the right
    strap(smooth([[4.500, -0.232, 0.612], [4.495, -0.190, 0.652], [4.492, -0.120, 0.655], [4.500, -0.066, 0.620], [4.520, -0.040, 0.575]]), [1, 0, 0], 0.046, 0.003, W);
    strap(smooth([[4.655, 0.243, 0.600], [4.640, 0.236, 0.668], [4.612, 0.190, 0.672], [4.615, 0.130, 0.650], [4.625, 0.070, 0.634]]), [0.95, 0.2, 0], 0.046, 0.0032, W);
    placard((() => { const a: V3 = [4.626, 0.215, 0.6755], b: V3 = [4.6115, 0.152, 0.6605], u = norm(sub(a, b)), v = norm(sub([-1, 0, 0], mul(u, -u[0]))); return { o: add(mul(add(a, b), 0.5), mul(cross(u, v), 0.0045)), u, v, n: cross(u, v) } as Frame; })(), 0.068, 0.030, ["UPPER"], { bg: "rgb(166,166,158)", fg: "rgb(24,24,24)", size: 0.0175, mat: CMAT.grey, th: 0.0035 });
    strap(smooth([[4.90, -0.244, 0.590], [4.87, -0.236, 0.632], [4.80, -0.180, 0.632], [4.745, -0.120, 0.622], [4.700, -0.060, 0.619]]), [0.8, 0.4, 0], 0.044, 0.0032, W);
    for (const [s, y, z, a] of [[4.640, 0.052, 0.632, 12], [4.690, -0.044, 0.624, -40]] as const) {   // buckles
      const f0 = panelFrame([s, y, z], 0, 84), c = Math.cos(a * Math.PI / 180), d = Math.sin(a * Math.PI / 180), f: Frame = { ...f0, u: add(mul(f0.u, c), mul(f0.v, d)), v: add(mul(f0.v, c), mul(f0.u, -d)) };
      for (const e of [-1, 1]) { B.rbox(f, 0, e * 0.022, 0.004, 0.017, 0.003, 0.003, 0.0012, M); B.rbox(f, e * 0.015, 0, 0.004, 0.003, 0.023, 0.003, 0.0012, M); }
      B.rbox(f, 0, 0, 0.006, 0.014, 0.008, 0.003, 0.0015, K);
    }
    strap(smooth([[4.405, 0.262, 0.690], [4.440, 0.264, 0.640], [4.50, 0.262, 0.585], [4.56, 0.258, 0.540]]), [0, 0.35, 1], 0.030, 0.006, sty(CMAT.blue), 3);
    // right side: SAFE / ARM handle and the long yellow MANUAL OVERRIDE handle; left side: buckle block and green hook
    strap([[4.436, 0.250, 0.690], [4.412, 0.250, 0.745], [4.398, 0.250, 0.800]], [0, 1, 0], 0.022, 0.012, K, 5);
    placard(panelFrame([4.4215, 0.250, 0.760], 0, 24), 0.020, 0.062, ["S", "A", "F", "E"], { bg: "rgb(166,166,158)", fg: "rgb(24,24,24)", size: 0.0080, mat: CMAT.grey, th: 0.001 });
    B.rbox(panelFrame([4.400, 0.250, 0.806], 0, 30), 0, 0, 0, 0.0115, 0.008, 0.009, 0.003, sty(CMAT.yellow));
    { const a: V3 = [4.545, 0.246, 0.786], b: V3 = [4.745, 0.246, 0.742], v = norm(sub(a, b)), u: V3 = [0, 1, 0], n = norm(cross(u, v)), f: Frame = { o: mul(add(a, b), 0.5), u, v, n }, L = Math.hypot(...sub(b, a));
      B.rbox(f, 0, 0, 0, 0.0115, L / 2 + 0.012, 0.009, 0.003, M);
      const art = B.addArt(0.021, L, (g, w, h) => { g.fillStyle = "rgb(166,150,60)"; g.fillRect(0, 0, w, h); weather(g, w, h, 5, 2); g.fillStyle = "rgb(24,24,22)"; g.translate(w / 2, h / 2); g.rotate(Math.PI / 2); legend(g, "MANUAL OVERRIDE HANDLE", 0, 0, w * 0.42); }, 4500);
      B.rect(f, 0, 0, 0.021, L, { mat: CMAT.grey, art }, 0.0095);
      strap([b, [4.80, 0.246, 0.690]], [0, 1, 0], 0.018, 0.010, K, 5); }
    B.rbox(panelFrame([4.700, -0.240, 0.715], 0, 82), 0, 0, 0, 0.011, 0.045, 0.010, 0.003, M); for (let k = 0; k < 4; k++) B.rbox(panelFrame([4.672 + k * 0.012, -0.240, 0.728], 0, 82), 0, 0, 0, 0.010, 0.0035, 0.004, 0.001, M);
    { const c: V3 = [4.715, -0.222, 0.745], r: V3[] = []; for (let k = 0; k <= 20; k++) { const a = (-0.35 + 1.5 * k / 20) * Math.PI; r.push([c[0] + Math.cos(a) * 0.026, c[1] + 0.010 * Math.sin(a * 0.5), c[2] + Math.sin(a) * 0.030]); } B.tube(r, r.map(() => 0.0055), sty(CMAT.green), 14, [0, 1, 0]); }

    // back: reclined 18 deg. Main beams (catapult tubes) behind, black frame, green mesh pad with a quilted channel
    const RC = 18, bk = panelFrame([5.115, 0, 0.930], 0, -RC);       // n points aft and down; the pilot side is -n
    const bf: Frame = { o: bk.o, u: [0, -1, 0], v: bk.v, n: mul(bk.n, -1) };
    B.rbox(bf, 0, 0.010, -0.036, 0.205, 0.335, 0.026, 0.012, K);
    { const NV = 44, NU = 40, rows: V3[][] = [];
      for (let i = 0; i <= NV; i++) { const v = -0.290 + 0.560 * i / NV, r: V3[] = []; for (let j = 0; j <= NU; j++) { const u = (j / NU * 2 - 1) * 0.168, e = Math.min(1, (0.168 - Math.abs(u)) / 0.03, (v + 0.290) / 0.03, (0.270 - v) / 0.03);
        const c = -0.010 + 0.024 * Math.sqrt(Math.max(0, 1 - Math.pow(1 - Math.max(0, e), 2))) - 0.0055 * Math.exp(-Math.pow(u / 0.018, 2)) - 0.0025 * Math.pow(Math.max(0, Math.cos(v * Math.PI / 0.093)), 24) + 0.010 * Math.exp(-Math.pow((v + 0.13) / 0.10, 2)); r.push(at(bf, u, v, c)); } rows.push(r); }
      B.grid(rows, O, false); }
    for (const sd of [-1, 1]) {
      B.tube([at(bf, sd * 0.150, -0.36, -0.085), at(bf, sd * 0.150, 0.56, -0.085)], [0.030, 0.030], K, 28);
      B.tube([at(bf, sd * 0.150, 0.18, -0.085), at(bf, sd * 0.150, 0.21, -0.085)], [0.0325, 0.0325], M, 28);
      B.tube([at(bf, sd * 0.212, -0.20, -0.055), at(bf, sd * 0.212, 0.14, -0.055)], [0.020, 0.020], K, 22);   // bottles beside the back
      for (const v of [-0.17, 0.0, 0.12]) B.tube([at(bf, sd * 0.212, v, -0.055), at(bf, sd * 0.212, v + 0.012, -0.055)], [0.0215, 0.0215], M, 22);
      B.tube(smooth([at(bf, sd * 0.212, 0.14, -0.055), at(bf, sd * 0.205, 0.20, -0.050), at(bf, sd * 0.175, 0.27, -0.045)]), Array(11).fill(0.006), sty(CMAT.metal), 12);
      // shoulder harness: from the inertia reel under the headbox down the pad to the release fittings
      const hs = smooth([at(bf, sd * 0.060, 0.300, 0.006), at(bf, sd * 0.066, 0.200, 0.022), at(bf, sd * 0.074, 0.060, 0.022), at(bf, sd * 0.090, -0.080, 0.027), at(bf, sd * 0.120, -0.210, 0.026), at(bf, sd * 0.165, -0.300, 0.026)]);
      strap(hs, bf.u, 0.044, 0.0035, W);
      const kf = offset(bf, sd * 0.077, 0.030, 0.027);
      B.rbox(kf, 0, 0, 0, 0.022, 0.026, 0.005, 0.003, M); B.rbox(kf, 0, 0.004, 0.006, 0.013, 0.010, 0.003, 0.002, K); for (const e of [-1, 1]) B.cyl(kf, e * 0.014, -0.016, 0.004, 0.008, 0.0045, 0.004, M, 14);
    }
    // headbox: tall angular parachute container, front sculpted with a centre recess, two straps running down it
    { const hx = offset(bf, 0, 0.445, 0.0), sec = (v: number, w: number, d0: number, d1: number, c = 0.026): V3[] => [[-w, d0 + c], [-w + c, d0], [w - c, d0], [w, d0 + c], [w, d1 - c], [w - c, d1], [-w + c, d1], [-w, d1 - c], [-w, d0 + c]].map(([u, n]) => at(hx, u, v, n));
      const S: [number, number, number, number][] = [[-0.150, 0.110, -0.090, 0.020], [-0.138, 0.128, -0.105, 0.036], [-0.060, 0.150, -0.112, 0.046], [0.060, 0.152, -0.112, 0.046], [0.110, 0.140, -0.108, 0.020], [0.132, 0.118, -0.098, -0.020]];
      const hard = (a: V3[], b: V3[]) => { const ca = a.slice(0, 8).reduce((q, p) => add(q, mul(p, 1 / 8)), [0, 0, 0] as V3); for (let j = 0; j < 8; j++) { const n = norm(cross(sub(a[j + 1], a[j]), sub(b[j], a[j]))), f = dot(n, sub(a[j], ca)) < 0; f ? B.quad(a[j + 1], a[j], b[j], b[j + 1], H) : B.quad(a[j], a[j + 1], b[j + 1], b[j], H); } };
      const R = S.map((q) => sec(...q)); for (let k = 0; k + 1 < R.length; k++) hard(R[k], R[k + 1]);
      for (const [r, up] of [[R[0], -1], [R[R.length - 1], 1]] as const) { const c = r.slice(0, 8).reduce((q, p) => add(q, mul(p, 1 / 8)), [0, 0, 0] as V3), n = mul(hx.v, up), b0 = B.vert(c, n, [0.5, 0.5], H); for (const p of r) B.vert(p, n, [0.5, 0.5], H); for (let j = 0; j < 8; j++) up > 0 === dot(cross(sub(r[j], c), sub(r[j + 1], c)), n) > 0 ? B.i.push(b0, b0 + 1 + j, b0 + 2 + j) : B.i.push(b0, b0 + 2 + j, b0 + 1 + j); }
      for (const sd of [-1, 1]) { B.rbox(hx, sd * 0.070, -0.010, 0.050, 0.030, 0.085, 0.010, 0.006, H); strap(smooth([at(hx, sd * 0.070, 0.118, 0.016), at(hx, sd * 0.070, 0.080, 0.062), at(hx, sd * 0.070, -0.090, 0.063), at(hx, sd * 0.062, -0.150, 0.030)]), hx.u, 0.028, 0.0025, W); }
      B.rbox(hx, 0, -0.030, 0.050, 0.034, 0.055, 0.006, 0.005, sty(CMAT.olive));   // head pad in the recess
      for (const sd of [-1, 1]) {   // side placards, drogue arm and brackets
        const f: Frame = { o: at(hx, sd * 0.1525, 0.0, -0.030), u: mul(hx.n, -sd), v: hx.v, n: mul(hx.u, sd) };
        placard(offset(f, 0, 0.036, 0), 0.086, 0.018, ["DANGER"], { bg: "rgb(140,34,28)", size: 0.009, mat: CMAT.grey }); placard(offset(f, 0, -0.012, 0), 0.092, 0.056, ["NACES EJECTION SEAT", "PREFLIGHT CHECKLIST"], { size: 0.0046 });
        for (const [a, b] of [[-0.052, 0.050], [0.052, 0.050], [-0.052, -0.048], [0.052, -0.048], [0, -0.050]] as const) bolt(f, a, b, 0.0034);
        strap([at(hx, sd * 0.150, 0.125, -0.080), at(hx, sd * 0.120, 0.137, -0.020)], hx.u, 0.030, 0.012, M, 5);
      } }
  }

  B.group("HUD_Combiner");
  // ================================================================ HUD combiner glass (blended pass, last): between the
  // aft rails of the frames, corners cut in above the post tops
  const glassStart = B.i.length;
  {
    const hw = 0.074, top = CLEN + 0.062, th = 0.036;
    const poly: [number, number][] = [[-hw, 0.010], [hw, 0.010], [hw, CLEN + 0.006], [th, top], [-th, top], [-hw, CLEN + 0.006]];
    const st = { mat: CMAT.combiner, uvk: UVK.hud }, f = offset(cf, 0, 0, 0.004), n = f.n;
    const c0 = B.vert(at(f, 0, top / 2, 0), n, [0.5, 0.5], st);
    for (const [u, v] of poly) B.vert(at(f, u, v, 0), n, [0.5 + u / (2 * hw), 1 - v / top], st);
    for (let k = 0; k < poly.length; k++) B.i.push(c0, c0 + 1 + k, c0 + 1 + (k + 1) % poly.length);
    for (let k = 2; k < 5; k++) strap([at(f, ...poly[k], 0), at(f, ...poly[(k + 1) % 6], 0)], n, 0.003, 0.0012, sty(CMAT.metal));
  }
  // the fuselage narrows toward the windscreen: whatever would reach through the skin below the sill stops 4 mm inside it
  for (let k = 0; k < B.v.length; k += STRIDE) {
    const s = CG_STATION - B.v[k], z = CG_Z - B.v[k + 2], y = B.v[k + 1];
    if (s < 3.85 || s > 5.85 || Math.abs(y) < 0.3 || z > CAN_SILL(s) + 0.004) continue;
    const w = skinWidth(s, z) - 0.004; if (Math.abs(y) > w) B.v[k + 1] = Math.sign(y) * w;
  }
  return { mesh: B, controls, glassStart, lamps, marks };
}

export { dzus, screw };
