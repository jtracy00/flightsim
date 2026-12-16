// F/A-18C front cockpit, built in code. Layout from the reference photos listed in COCKPIT.md.
// Model frame: s metres aft of the nose, y right, z up. Design eye at s 4.98, z 1.27 (flight.ts).
// Every panel is a Frame (u right, v up, n toward the pilot); items on it are placed in panel metres, and the
// same numbers draw the legends into the art atlas, so a legend can never drift from its switch.
import { PAINT, dzus, legend, panelBase, screw, weather } from "./art";
import { DISP, dispUV } from "./displays_layout";
import { CMAT, type Frame, MeshBuilder, type Style, UVK, type V3, add, at, sub, cross, dot, lerp, mul, norm, offset, panelFrame } from "./mesh";

export const EYE: V3 = [4.98, 0, 1.27];
/** knee panel yaw (deg, turned in toward the seat) and tilt back from vertical */
const KNEE = { yawL: 30, yawR: 38, tilt: 8 };
/** combiner outline in its frame (u across, v up, metres about [4.335, 0, 1.24]) */
const COMBINER = { postU: 0.090, bottom: -0.104, postTop: 0.064, top: 0.122, topHalf: 0.032 };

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

export interface CockpitBuild { mesh: MeshBuilder; controls: ControlDef[]; glassStart: number; lamps: { ctl: number; id: string }[] }

export function buildCockpit(): CockpitBuild {
  const B = new MeshBuilder();
  const controls: ControlDef[] = [];
  const lamps: { ctl: number; id: string }[] = [];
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
  const panel = (f: Frame, w: number, h: number, opts: { colour?: "grey" | "black"; depth?: number; dz?: boolean; items?: Item[]; title?: string; radius?: number; border?: boolean; outline?: [number, number][] }) => {
    const col = opts.colour ?? "grey";
    const depth = opts.depth ?? 0.01;
    const items = opts.items ?? [];
    const base = col === "grey" ? PAINT.grey : PAINT.black;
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
    const mat = col === "grey" ? CMAT.grey : CMAT.black;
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
          pivot: p.o, axis: p.u, positions: it.labels ?? ["ON", "OFF"], throwDeg: n === 3 ? 22 : 24 });
        if (it.red) B.cyl(p, 0, 0, 0, 0.0015, 0.0095, 0.0095, { mat: CMAT.red }, 20);
        B.cyl(p, 0, 0, 0, 0.004, 0.0055, 0.0055, { mat: CMAT.metal }, 6);
        B.cyl(p, 0, 0, 0.004, 0.019, 0.0018, 0.0014, { mat: CMAT.metal, ctl }, 10, false);
        B.cyl(p, 0, 0, 0.018, 0.022, 0.0026, 0.0018, { mat: CMAT.metal, ctl }, 10);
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
        B.cyl(p, 0, 0, 0, 0.003, r * 1.25, r * 1.2, { mat: CMAT.black, ctl }, 24);
        const km = it.red ? CMAT.red : CMAT.knob;
        B.cyl(p, 0, 0, 0.003, 0.011, r, r * 0.92, { mat: km, ctl }, 24, { mat: km, ctl, uvk: 5 });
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

  // ================================================================ tub, floor, side walls, consoles
  // SILL: inner canopy rail. The outer rail (LS 74-0171 side view) is z 0.91-1.03 over the tub, so the walls rise to it
  const FLOOR = 0.40, CONSOLE = 0.64, SILL = 0.93, WALL = 0.405;
  const S0 = 4.12, S1 = 5.72;   // tub fore / aft
  const sty = (mat: number): Style => ({ mat });
  // floor (non-skid, dark)
  B.quad([S0, -WALL, FLOOR], [S1, -WALL, FLOOR], [S1, WALL, FLOOR], [S0, WALL, FLOOR], sty(CMAT.floor), [0, 0, 1, 1], [0, 0, 1]);
  for (const side of [-1, 1]) {
    const y = side * WALL;
    // side wall below the console (in the knee / leg well forward of the console)
    B.quad([S0, y, FLOOR], [4.58, y, FLOOR], [4.58, y, SILL], [S0, y, SILL - 0.02], sty(CMAT.grey));
    // wall above the console up to the sill: dark (black with placards in rama_6183 / 6186; only the sill cap is light)
    B.quad([4.58, y, CONSOLE], [S1, y, CONSOLE], [S1, y, SILL], [4.58, y, SILL], sty(CMAT.black));
    // sill rail cap (light grey, rounded)
    const rail: V3[][] = [];
    for (const s of [S0, 4.6, 5.2, S1]) rail.push([[s, y - side * 0.0, SILL - 0.03], [s, y - side * 0.012, SILL], [s, y + side * 0.01, SILL + 0.012], [s, y + side * 0.04, SILL + 0.012]]);
    B.grid(rail, sty(CMAT.light), side > 0);
    // console body: top at CONSOLE from y 0.235 to the wall; inner face down to the floor; front face
    const yi = side * 0.235;
    B.quad([4.58, yi, FLOOR], [S1, yi, FLOOR], [S1, yi, CONSOLE], [4.58, yi, CONSOLE], sty(CMAT.grey));
    B.quad([4.58, yi, FLOOR], [4.58, y, FLOOR], [4.58, y, CONSOLE], [4.58, yi, CONSOLE], sty(CMAT.grey));
  }
  // aft bulkhead behind the seat
  B.quad([S1, -WALL, FLOOR], [S1, WALL, FLOOR], [S1, WALL, 0.98], [S1, -WALL, 0.98], sty(CMAT.black));
  // forward footwell bulkhead
  B.quad([S0 - 0.05, -WALL, FLOOR], [S0 - 0.05, WALL, FLOOR], [S0 - 0.05, WALL, 0.62], [S0 - 0.05, -WALL, 0.62], sty(CMAT.grey));

  // ================================================================ main instrument panel
  // Layout from the Swiss F/A-18C/D front-cockpit photos (reference/cockpit_images: hd_front_*, rama_*) and the
  // NASA straight-on view (nasa_e95-43155-7). See reference/cockpit_coverage.md for what each area rests on.
  // upper housing (black), face tilted back 12 deg, s 4.30 at z 0.955
  // face set 3.5 cm forward of the DDI centres: the DDIs are toed in 18 deg, so their outer edges reach 3 cm
  // forward; with the face further aft they were half buried in it
  const UP = panelFrame([4.27, 0, 0.955], 0, 12);
  B.rbox(UP, 0, 0.0, -0.10, 0.335, 0.112, 0.10, 0.006, sty(CMAT.black));

  // ---- DDIs: 20 pushbuttons each (PB1-5 left side top-down, 6-10 top left-right, 11-15 right top-down,
  //      16-20 bottom right-left); NIGHT/OFF/DAY mode knob on the top bezel left of PB6, BRT knob bottom-left,
  //      CONT knob bottom-right (hd_front_1, rama_6186)
  const ddi = (name: string, f: Frame, disp: string) => {
    // bezel outline (hd_front_2, rama_6180): square, the top corners cut at 45 deg up to a raised top edge that
    // carries the NIGHT / OFF / DAY knob over the middle top button; rounded-square glass; button pitch ~22.5 mm
    const half = 0.098, edge = 0.0835, step = 0.0225, top = 0.105;
    const items: Item[] = [{ kind: "screen", u: 0, v: 0, w: 0.138, h: 0.138, disp, corner: 0.011 }];
    for (let k = 0; k < 5; k++) {
      const t = (k - 2) * step;
      items.push({ kind: "pb", u: -edge, v: -t, id: `${name}.PB${k + 1}`, bar: "h" });
      items.push({ kind: "pb", u: t, v: edge, id: `${name}.PB${k + 6}`, bar: "v" });
      items.push({ kind: "pb", u: edge, v: -t, id: `${name}.PB${k + 11}`, bar: "h" });
      items.push({ kind: "pb", u: -t, v: -edge, id: `${name}.PB${k + 16}`, bar: "v" });
    }
    items.push({ kind: "knob", u: 0.004, v: 0.0965, w: 0.009, id: `${name}.MODE`, name: `${name} mode (NIGHT / OFF / DAY)`, labels: ["NIGHT", "OFF", "DAY"], noArc: true });
    items.push({ kind: "label", u: -0.014, v: 0.1, text: "NIGHT", h: 0.0021 }, { kind: "label", u: -0.017, v: 0.0945, text: "OFF", h: 0.0021 }, { kind: "label", u: 0.019, v: 0.1, text: "DAY", h: 0.0021 });
    items.push({ kind: "knob", u: -edge, v: -edge, w: 0.011, id: `${name}.BRT`, name: `${name} brightness` });
    items.push({ kind: "knob", u: edge, v: -edge, w: 0.011, id: `${name}.CONT`, name: `${name} contrast` });
    items.push({ kind: "label", u: -edge + 0.016, v: -edge, text: "BRT", h: 0.0024 });
    items.push({ kind: "label", u: edge - 0.017, v: -edge, text: "CONT", h: 0.0024 });
    for (const it of items) if (it.kind === "pb") it.name = `${name} pushbutton ${it.id!.split("PB")[1]}`;
    const outline: [number, number][] = [[-half, -half], [half, -half], [half, 0.074], [0.070, top], [-0.070, top], [-half, 0.074]];
    panel(f, half * 2, top * 2, { colour: "black", depth: 0.022, items, outline });
  };
  ddi("LDDI", panelFrame([4.31, -0.2, 0.955], 18, 12), "LDDI");
  ddi("RDDI", panelFrame([4.31, 0.2, 0.955], -18, 12), "RDDI");

  // ---- UFC (up-front control), hd_front_1/2: left column I/P, ADF 1/OFF/2, COMM 1 VOL, C1 window; 3x4 keypad;
  //      option-select buttons + five option windows; right column BRT, EMCON, COMM 2 VOL, C2 window;
  //      function row A/P IFF TCN ILS D/L BCN ON/OFF flanked by the COMM 1 / COMM 2 channel knobs
  const F0 = panelFrame([4.335, 0, 0.955], 0, 12);
  {
    const f = offset(F0, 0, 0.022);
    const items: Item[] = [
      { kind: "screen", u: -0.026, v: 0.058, w: 0.072, h: 0.015, disp: "UFC_SP" },
    ];
    const keys = [["1", "2\nN", "3"], ["4\nW", "5", "6\nE"], ["7", "8\nS", "9"], ["CLR", "0", "ENT"]];
    keys.forEach((row, r) => row.forEach((t, c) => items.push({ kind: "key", u: -0.048 + c * 0.0205, v: 0.034 - r * 0.0195, w: 0.0155, h: 0.0155, text: t, id: `UFC.${t.split("\n")[0]}`, name: `UFC key ${t.split("\n")[0]}` })));
    for (let k = 0; k < 5; k++) {
      items.push({ kind: "key", u: 0.0125, v: 0.058 - k * 0.0215, w: 0.009, h: 0.009, text: "", id: `UFC.OSB${k + 1}`, name: `UFC option select ${k + 1}`, round: true });
      items.push({ kind: "screen", u: 0.047, v: 0.058 - k * 0.0215, w: 0.050, h: 0.0155, disp: `UFC_O${k + 1}` });
    }
    // left column
    items.push({ kind: "key", u: -0.080, v: 0.057, w: 0.009, h: 0.009, text: "", id: "UFC.IP", name: "UFC I/P (ident)", legendAbove: "I/P" });
    items.push({ kind: "toggle", u: -0.080, v: 0.030, labels: ["1", "OFF", "2"], text: "", id: "ADF", name: "ADF select (1 / OFF / 2)" });
    items.push({ kind: "label", u: -0.080, v: 0.047, text: "ADF", h: 0.0022 });
    items.push({ kind: "knob", u: -0.080, v: 0.003, w: 0.010, id: "UFC.VOL1", name: "COMM 1 volume", labels: [] });
    items.push({ kind: "label", u: -0.080, v: 0.014, text: "VOL", h: 0.0022 });
    items.push({ kind: "label", u: -0.080, v: -0.009, text: "COMM 1", h: 0.0022 });
    items.push({ kind: "screen", u: -0.080, v: -0.024, w: 0.011, h: 0.012, disp: "UFC_C1" });
    // right column
    items.push({ kind: "knob", u: 0.082, v: 0.056, w: 0.010, id: "UFC.BRT", name: "UFC brightness", labels: [] });
    items.push({ kind: "label", u: 0.082, v: 0.068, text: "BRT", h: 0.0022 });
    items.push({ kind: "label", u: 0.082, v: 0.045, text: "DIM", h: 0.0018 });
    items.push({ kind: "key", u: 0.082, v: 0.030, w: 0.013, h: 0.012, text: "EM\nCON", id: "UFC.EMCON", name: "UFC EMCON" });
    items.push({ kind: "knob", u: 0.082, v: 0.003, w: 0.010, id: "UFC.VOL2", name: "COMM 2 volume", labels: [] });
    items.push({ kind: "label", u: 0.082, v: 0.014, text: "VOL", h: 0.0022 });
    items.push({ kind: "label", u: 0.082, v: -0.009, text: "COMM 2", h: 0.0022 });
    items.push({ kind: "screen", u: 0.082, v: -0.024, w: 0.011, h: 0.012, disp: "UFC_C2" });
    // function row and channel knobs
    ["A/P", "IFF", "TCN", "ILS", "D/L", "BCN", "ON\nOFF"].forEach((t, k) => items.push({ kind: "key", u: -0.061 + k * 0.0205, v: -0.054, w: 0.0165, h: 0.012, text: t, id: `UFC.${t.replace("\n", "")}`, name: `UFC ${t.replace("\n", " ")}` }));
    items.push({ kind: "knob", u: -0.082, v: -0.054, w: 0.013, id: "UFC.COMM1", name: "COMM 1 channel (pull for guard)", text: "" });
    items.push({ kind: "knob", u: 0.082, v: -0.054, w: 0.013, id: "UFC.COMM2", name: "COMM 2 channel (pull for guard)", text: "" });
    // slab behind the face so the UFC stands proud of the housing
    B.rbox(f, 0, -0.003, -0.05, 0.092, 0.076, 0.03, 0.004, sty(CMAT.black));
    panel(f, 0.184, 0.150, { colour: "black", depth: 0.02, items });
  }

  // ---- HUD control panel, directly under the UFC (hd_front_2): REJ / BRT / DAY-NIGHT / BLK LVL / W/B-VID-OFF /
  //      BAL on the top row; AOA indexer, ALT BARO-RDR, ATT INS-AUTO-STBY on the bottom row
  {
    const f = offset(F0, 0.0, -0.092, 0.006);
    B.rbox(f, 0, 0, -0.04, 0.074, 0.034, 0.03, 0.003, sty(CMAT.black));
    panel(f, 0.148, 0.068, { colour: "black", depth: 0.012, items: [
      { kind: "toggle", u: -0.060, v: 0.017, labels: ["NORM", "REJ 1", "REJ 2"], id: "HUD.REJ", name: "HUD symbology reject (NORM / REJ 1 / REJ 2)" },
      { kind: "knob", u: -0.034, v: 0.015, w: 0.011, id: "HUD.SYM", name: "HUD symbology brightness", labels: [] },
      { kind: "label", u: -0.034, v: 0.029, text: "BRT", h: 0.0022 },
      { kind: "toggle", u: -0.010, v: 0.017, labels: ["DAY", "NIGHT"], id: "HUD.MODE", name: "HUD DAY / NIGHT" },
      { kind: "knob", u: 0.016, v: 0.015, w: 0.010, id: "HUD.BLKLVL", name: "HUD black level", labels: [] },
      { kind: "label", u: 0.016, v: 0.029, text: "BLK LVL", h: 0.0022 },
      { kind: "toggle", u: 0.040, v: 0.017, labels: ["W/B", "VID", "OFF"], id: "HUD.VID", name: "HUD video (W/B / VID / OFF)" },
      { kind: "knob", u: 0.063, v: 0.015, w: 0.011, id: "HUD.BAL", name: "HUD video balance", labels: [] },
      { kind: "label", u: 0.063, v: 0.029, text: "BAL", h: 0.0022 },
      { kind: "knob", u: -0.034, v: -0.019, w: 0.009, id: "HUD.AOA", name: "AOA indexer brightness", labels: [] },
      { kind: "label", u: -0.034, v: -0.009, text: "AOA", h: 0.0022 },
      { kind: "toggle", u: -0.005, v: -0.019, labels: ["BARO", "RDR"], id: "HUD.ALT", name: "HUD altitude source (BARO / RDR)" },
      { kind: "toggle", u: 0.026, v: -0.019, labels: ["INS", "AUTO", "STBY"], id: "HUD.ATT", name: "HUD attitude source (INS / AUTO / STBY)" },
    ] });
  }

  // ---- outboard columns beside the DDIs. Upper: warning / caution lamp grid under the hood corner (NASA
  //      e95-43155-7 shows the grids; individual lamp legends are unreadable there, so only the lamps the sim
  //      drives carry legends). Lower left: FIRE EXTGH, A/A A/G, MASTER ARM, EMERG JETT. Lower right: IR COOL,
  //      SPIN RCVY (yellow/black guard), hd_front_1 and rama_6186.
  for (const sd of [-1, 1] as const) {
    const f = panelFrame([4.325, sd * 0.355, 0.955], -sd * 32, 12);
    const top = offset(f, 0, 0.062);
    const lampItems: Item[] = sd < 0
      ? [
        { kind: "lampbtn", u: -0.015, v: 0.026, w: 0.026, h: 0.020, text: "LEFT\nFIRE", colour: "red", id: "FIRE.L", name: "LEFT FIRE (warning / extinguisher arm)" },
        { kind: "lampbtn", u: 0.015, v: 0.026, w: 0.026, h: 0.020, text: "MASTER\nCAUTION", colour: "amber", id: "MC", name: "MASTER CAUTION (press to reset)" },
        { kind: "lamp", u: -0.015, v: 0.002, w: 0.026, h: 0.014, text: "LOCK", colour: "green", id: "L.LOCK" },
        { kind: "lamp", u: 0.015, v: 0.002, w: 0.026, h: 0.014, text: "SHOOT", colour: "green", id: "L.SHOOT" },
      ]
      : [
        { kind: "lampbtn", u: 0.015, v: 0.026, w: 0.026, h: 0.020, text: "RIGHT\nFIRE", colour: "red", id: "FIRE.R", name: "RIGHT FIRE (warning / extinguisher arm)" },
        { kind: "lampbtn", u: -0.015, v: 0.026, w: 0.026, h: 0.020, text: "APU\nFIRE", colour: "red", id: "FIRE.APU", name: "APU FIRE" },
      ];
    // remaining grid cells: unlabelled caution lamps ([UNREADABLE] in every reference)
    for (let r = 0; r < 3; r++) for (let c = 0; c < 2; c++) {
      if (sd < 0 && r === 0) continue;
      lampItems.push({ kind: "lamp", u: (c - 0.5) * 0.030, v: 0.002 - r * 0.017, w: 0.026, h: 0.013, text: "", colour: "amber", id: `L.ADV${sd < 0 ? "L" : "R"}${r}${c}` });
    }
    panel(top, 0.068, 0.085, { colour: "black", depth: 0.015, items: lampItems });
    const low = offset(f, 0, -0.045);
    panel(low, 0.068, 0.12, { colour: "black", depth: 0.015, items: sd < 0 ? [
      { kind: "lampbtn", u: 0, v: 0.044, w: 0.034, h: 0.016, text: "FIRE\nEXTGH", colour: "amber", id: "FIRE.EXT", name: "FIRE EXTGH (discharge)", guard: true },
      { kind: "lamp", u: -0.014, v: 0.026, w: 0.022, h: 0.010, text: "READY", colour: "amber", id: "L.EXTRDY" },
      { kind: "lamp", u: 0.014, v: 0.026, w: 0.022, h: 0.010, text: "DISCH", colour: "green", id: "L.EXTDIS" },
      { kind: "lampbtn", u: -0.013, v: 0.006, w: 0.020, h: 0.016, text: "A/A", colour: "green", id: "MA.AA", name: "Master mode A/A" },
      { kind: "lampbtn", u: 0.013, v: 0.006, w: 0.020, h: 0.016, text: "A/G", colour: "green", id: "MA.AG", name: "Master mode A/G" },
      { kind: "toggle", u: 0, v: -0.030, labels: ["ARM", "SAFE"], text: "", id: "MASTER_ARM", name: "MASTER ARM switch" },
      { kind: "label", u: 0, v: -0.010, text: "MASTER ARM", h: 0.0026 },
      { kind: "label", u: 0, v: -0.054, text: "EMERG JETT", h: 0.0026 },
    ] : [
      { kind: "toggle", u: 0, v: 0.030, labels: ["ORIDE", "NORM", "OFF"], text: "", id: "IRCOOL", name: "IR COOL (ORIDE / NORM / OFF)" },
      { kind: "label", u: 0, v: 0.052, text: "IR COOL", h: 0.0026 },
      { kind: "toggle", u: 0, v: -0.026, labels: ["RCVY", "NORM"], text: "", id: "SPIN", name: "SPIN recovery switch (guarded)", guard: true },
      { kind: "label", u: 0, v: -0.003, text: "SPIN", h: 0.0026 },
    ] });
  }
  {
    // EMERG JETT: round yellow-rimmed push button below the master arm panel, at the LDDI's lower outer corner
    const f = panelFrame([4.335, -0.335, 0.835], 32, 12);
    const ctl = addControl({ id: "EJETT", name: "Emergency jettison", kind: "push", hit: hitBox(f, 0.016, 0.016, 0.012), pivot: f.o, axis: f.n });
    lamps.push({ ctl, id: "EJETT" });
    B.cyl(f, 0, 0, 0, 0.006, 0.019, 0.019, { mat: CMAT.stripe }, 28);
    B.cyl(f, 0, 0, 0.004, 0.010, 0.0145, 0.014, { mat: CMAT.lamp, ctl }, 28);
  }
  {
    // canopy jettison handle: tall yellow/black striped handle standing against the left forward sill (rama_6186)
    B.tube([[4.43, -0.388, 0.76], [4.40, -0.386, 0.86], [4.375, -0.384, 0.95]], [0.0085, 0.0085, 0.0085], sty(CMAT.stripe), 10);
    B.cyl(panelFrame([4.375, -0.384, 0.95], 0, 90), 0, 0, 0, 0.014, 0.010, 0.009, sty(CMAT.stripe), 10);
  }

  // ---- lower panel (grey): JETT STATION SELECT, IFEI + VIDEO RECORD (left), MPCD (centre),
  //      SAI + RWR azimuth indicator over ASI / ALT / VSI (right). hd_front_1/2, rama_6182, nasa_e95-43155-7
  {
    const f = panelFrame([4.375, 0, 0.73], 0, 20);
    const items: Item[] = [
      { kind: "label", u: -0.215, v: 0.028, box: [0.156, 0.160] },   // black sub-panel behind the JETT column and IFEI
      { kind: "label", u: -0.012, v: 0.0, box: [0.252, 0.25] },     // black surround behind the MPCD and HDG / CRS knobs (hd_front_2)
      { kind: "label", u: -0.272, v: 0.098, text: "JETT", h: 0.0026 },
      { kind: "label", u: -0.272, v: 0.090, text: "STATION", h: 0.0022 },
      { kind: "label", u: -0.272, v: 0.083, text: "SELECT", h: 0.0022 },
      { kind: "lampbtn", u: -0.272, v: 0.064, w: 0.017, h: 0.012, text: "CTR", colour: "green", id: "JS.CTR", name: "Jettison station CTR" },
      { kind: "lampbtn", u: -0.272, v: 0.047, w: 0.017, h: 0.012, text: "LI", colour: "green", id: "JS.LI", name: "Jettison station LI" },
      { kind: "lampbtn", u: -0.272, v: 0.030, w: 0.017, h: 0.012, text: "RI", colour: "green", id: "JS.RI", name: "Jettison station RI" },
      { kind: "lampbtn", u: -0.272, v: 0.013, w: 0.017, h: 0.012, text: "LO", colour: "green", id: "JS.LO", name: "Jettison station LO" },
      { kind: "lampbtn", u: -0.272, v: -0.004, w: 0.017, h: 0.012, text: "RO", colour: "green", id: "JS.RO", name: "Jettison station RO" },
      // IFEI: button column on its left, L ENGINE R / FUEL / TIME window
      { kind: "screen", u: -0.183, v: 0.030, w: 0.096, h: 0.118, disp: "IFEI", legendAbove: "L  ENGINE  R" },
      { kind: "key", u: -0.245, v: 0.078, w: 0.012, h: 0.010, text: "MODE", id: "IFEI.MODE", name: "IFEI mode", lightCap: true },
      { kind: "key", u: -0.245, v: 0.062, w: 0.012, h: 0.010, text: "QTY", id: "IFEI.QTY", name: "IFEI quantity", lightCap: true },
      { kind: "key", u: -0.245, v: 0.046, w: 0.012, h: 0.010, text: "UP", id: "IFEI.UP", name: "IFEI up", lightCap: true },
      { kind: "key", u: -0.245, v: 0.030, w: 0.012, h: 0.010, text: "DN", id: "IFEI.DN", name: "IFEI down", lightCap: true },
      { kind: "key", u: -0.245, v: 0.014, w: 0.012, h: 0.010, text: "ZONE", id: "IFEI.ZONE", name: "IFEI zone", lightCap: true },
      { kind: "key", u: -0.245, v: -0.002, w: 0.012, h: 0.010, text: "ET", id: "IFEI.ET", name: "IFEI elapsed time", lightCap: true },
      { kind: "knob", u: -0.245, v: -0.024, w: 0.008, id: "IFEI.BRT", name: "IFEI brightness", labels: [] },
      { kind: "label", u: -0.226, v: -0.024, text: "IFEI", h: 0.0024 },
      // VIDEO RECORD
      { kind: "label", u: -0.205, v: -0.058, text: "VIDEO RECORD", h: 0.003 },
      { kind: "toggle", u: -0.225, v: -0.085, labels: ["HUD", "LDDI", "RDDI"], text: "", id: "VREC.SRC", name: "Video record source", red: true },
      { kind: "toggle", u: -0.180, v: -0.085, labels: ["MAN", "OFF", "AUTO"], text: "", id: "VREC.MODE", name: "Video record mode", red: true },
      // right-hand standby group
      { kind: "dial", u: 0.130, v: 0.062, w: 0.066, disp: "ATT", cased: true },
      { kind: "gauge", u: 0.222, v: 0.062, w: 0.068, style: "scope", legendBelow: "INT", cased: true },
      { kind: "knob", u: 0.255, v: 0.030, w: 0.008, id: "RWR.INT", name: "RWR azimuth indicator intensity", labels: [] },
      { kind: "dial", u: 0.100, v: -0.052, w: 0.050, disp: "ASI", cased: true },
      { kind: "dial", u: 0.165, v: -0.052, w: 0.050, disp: "ALT", cased: true },
      { kind: "dial", u: 0.230, v: -0.052, w: 0.050, disp: "VSI", cased: true },
      { kind: "knob", u: 0.165 + 0.030, v: -0.052 - 0.026, w: 0.008, id: "ALT.SET", name: "Standby altimeter setting", labels: [] },
      { kind: "knob", u: 0.130 + 0.040, v: 0.062 - 0.033, w: 0.008, id: "ATT.CAGE", name: "Standby attitude cage", labels: [] },
      // HDG / CRS set knobs just outside the MPCD's chamfered top corners, level with the HUD panel's lower row
      { kind: "knob", u: -0.012 - 0.104, v: 0.104, w: 0.011, id: "MPCD.HDG", name: "HDG set", labels: [], red: true },
      { kind: "label", u: -0.012 - 0.104, v: 0.118, text: "HDG", h: 0.0026 },
      { kind: "knob", u: -0.012 + 0.104, v: 0.104, w: 0.011, id: "MPCD.CRS", name: "CRS set", labels: [], red: true },
      { kind: "label", u: -0.012 + 0.104, v: 0.118, text: "CRS", h: 0.0026 },
    ];
    panel(f, 0.62, 0.25, { colour: "grey", depth: 0.012, items, dz: true });
    // IFEI window frames: printed FUEL and TIME legends on black strips across the glass (rama_6182, hd_front_2)
    for (const [v, txt] of [[0.012, "FUEL"], [-0.0136, "TIME"]] as const) {
      const sw = 0.096, sh = 0.006;
      const art = B.addArt(sw, sh, (g, W, H) => { g.fillStyle = `rgb(${PAINT.black.join(",")})`; g.fillRect(0, 0, W, H); g.fillStyle = `rgb(${PAINT.legend.join(",")})`; legend(g, txt, W * 0.72, H / 2, H * 0.62); }, 9000);
      B.rbox(offset(f, -0.183, v, 0.0), 0, 0, 0.0016, sw / 2, sh / 2, 0.0008, 0.0003, sty(CMAT.black), { mat: CMAT.black, art });
    }
    // black instrument insets (the IFEI, JETT column and standby instruments sit in black sub-panels)
    // MPCD (colour) sits proud of the grey panel. HDG knob top-left, CRS knob top-right, NGT/DAY/OFF mode knob,
    // BRT bottom-left (hd_front_1)
    const m = offset(f, -0.012, 0.0, 0.0);
    // MPCD bezel (hd_front_2): top corners cut at 45 deg with the mode rockers on the cuts (OFF / NGT left,
    // DAY / AUT right), BRT rocker bottom-left; the glass follows the cut corners
    const half = 0.098, edge = 0.0835, step = 0.0225;
    const mi: Item[] = [{ kind: "screen", u: 0, v: 0, w: 0.138, h: 0.138, disp: "MPCD", corner: 0.006, chamferTop: 0.020 }];
    for (let k = 0; k < 5; k++) {
      const t = (k - 2) * step;
      mi.push({ kind: "pb", u: -edge, v: -t, id: `MPCD.PB${k + 1}`, name: `MPCD pushbutton ${k + 1}`, bar: "h" });
      mi.push({ kind: "pb", u: t, v: edge, id: `MPCD.PB${k + 6}`, name: `MPCD pushbutton ${k + 6}`, bar: "v" });
      mi.push({ kind: "pb", u: edge, v: -t, id: `MPCD.PB${k + 11}`, name: `MPCD pushbutton ${k + 11}`, bar: "h" });
      mi.push({ kind: "pb", u: -t, v: -edge, id: `MPCD.PB${k + 16}`, name: `MPCD pushbutton ${k + 16}`, bar: "v" });
    }
    mi.push({ kind: "knob", u: -0.074, v: 0.074, w: 0.016, id: "MPCD.MODE", name: "MPCD mode (OFF / NGT / DAY)", labels: ["OFF", "NGT", "DAY"], rocker: 45 });
    mi.push({ kind: "knob", u: 0.074, v: 0.074, w: 0.016, id: "MPCD.AUT", name: "MPCD DAY / AUT", labels: [], rocker: -45 });
    mi.push({ kind: "knob", u: -edge, v: -edge + 0.004, w: 0.016, id: "MPCD.BRT", name: "MPCD brightness", rocker: 90 });
    mi.push({ kind: "label", u: -0.088, v: 0.058, text: "OFF", h: 0.0021 }, { kind: "label", u: -0.060, v: 0.089, text: "NGT", h: 0.0021 },
      { kind: "label", u: 0.060, v: 0.089, text: "DAY", h: 0.0021 }, { kind: "label", u: 0.088, v: 0.058, text: "AUT", h: 0.0021 },
      { kind: "label", u: -edge + 0.013, v: -edge + 0.004, text: "BRT", h: 0.0022 });
    const mo: [number, number][] = [[-half, -half], [half, -half], [half, 0.062], [0.062, half], [-0.062, half], [-half, 0.062]];
    panel(offset(m, 0, 0, 0.012), half * 2, half * 2, { colour: "black", depth: 0.02, items: mi, outline: mo });
    // centre pedestal below the MPCD down to the floor, with the ECM / dispenser panels (hd_front_1, rama_6182)
    const ped = panelFrame([4.43, 0, 0.51], 0, 8);
    B.rbox(ped, 0, 0, -0.05, 0.10, 0.11, 0.05, 0.004, sty(CMAT.grey));
    panel(offset(ped, 0, 0.045, 0.001), 0.19, 0.11, { colour: "black", depth: 0.006, items: [
      { kind: "lampbtn", u: -0.062, v: 0.026, w: 0.022, h: 0.018, text: "JETT", colour: "white", id: "ECM.JETT", name: "ECM JETT (guarded)", guard: true },
      { kind: "label", u: -0.062, v: 0.046, text: "ECM JETT", h: 0.0026 },
      { kind: "toggle", u: -0.010, v: 0.024, labels: ["ON", "OFF"], text: "DISP", id: "ECM.DISP", name: "Dispenser" },
      { kind: "label", u: 0.040, v: 0.046, text: "AUDIO", h: 0.0022 },
      { kind: "knob", u: 0.062, v: 0.030, w: 0.009, id: "ECM.AUDIO", name: "ECM audio", labels: [] },
      { kind: "knob", u: 0.000, v: -0.026, w: 0.012, id: "ECM.XMIT", name: "ECM XMIT mode", labels: ["OFF", "STBY", "BIT", "REC", "XMIT"] },
      { kind: "label", u: -0.040, v: -0.040, text: "DISPENSER", h: 0.0022 },
      { kind: "gauge", u: 0.058, v: -0.026, w: 0.040, style: "dial", text: "CABIN ALT" },
    ] });
  }

  // ---- left knee panel (rama_6182 / rama_6186): landing gear lamps + handle on top; LAUNCH BAR, FLAP,
  //      SELECT JETT knob + JETT button; LDG/TAXI LIGHT, ANTI SKID; HOOK BYPASS, EMERG / PARK BRK handle
  // angles from nasa_e95-43155-7 (camera above the seat) and rama_6182: both knee panels face mostly aft, turned
  // in toward the pilot (left about 30 deg, right a little more) and close to upright
  const LV = panelFrame([4.43, -0.355, 0.715], KNEE.yawL, KNEE.tilt);
  panel(LV, 0.11, 0.21, { colour: "black", depth: 0.01, dz: true, items: [
    { kind: "label", u: -0.026, v: 0.094, text: "LDG GEAR", h: 0.0026 },
    { kind: "lamp", u: -0.038, v: 0.078, w: 0.020, h: 0.012, text: "NOSE", colour: "green", id: "L.GNOSE" },
    { kind: "lamp", u: -0.038, v: 0.063, w: 0.020, h: 0.012, text: "LEFT", colour: "green", id: "L.GLEFT" },
    { kind: "lamp", u: -0.038, v: 0.048, w: 0.020, h: 0.012, text: "RIGHT", colour: "green", id: "L.GRIGHT" },
    { kind: "lamp", u: -0.014, v: 0.078, w: 0.020, h: 0.012, text: "HALF", colour: "green", id: "L.FHALF" },
    { kind: "lamp", u: -0.014, v: 0.063, w: 0.020, h: 0.012, text: "FULL", colour: "green", id: "L.FFULL" },
    { kind: "lamp", u: -0.014, v: 0.048, w: 0.020, h: 0.012, text: "FLAPS", colour: "amber", id: "L.FLAPS" },
    { kind: "toggle", u: -0.036, v: 0.006, labels: ["RETRACT", "EXTEND"], text: "LAUNCH BAR", id: "LBAR", name: "LAUNCH BAR switch" },
    { kind: "toggle", u: -0.002, v: 0.006, labels: ["AUTO", "HALF", "FULL"], text: "FLAP", id: "FLAPS", name: "FLAP switch (AUTO / HALF / FULL)" },
    { kind: "knob", u: 0.034, v: 0.012, w: 0.012, id: "SJ.SEL", name: "SELECT JETT", labels: ["L FUS", "SAFE", "R FUS", "RACK", "STORES"], text: "SELECT JETT" },
    { kind: "lampbtn", u: 0.034, v: -0.016, w: 0.016, h: 0.016, text: "JETT", colour: "white", id: "SJ.JETT", name: "Selective jettison" },
    { kind: "toggle", u: -0.036, v: -0.040, labels: ["ON", "OFF"], text: "LDG/TAXI LIGHT", id: "LT.LDG", name: "LDG/TAXI LIGHT" },
    { kind: "toggle", u: -0.002, v: -0.040, labels: ["ON", "OFF"], text: "ANTI SKID", id: "ANTISKID", name: "ANTI SKID" },
    { kind: "toggle", u: -0.036, v: -0.082, labels: ["FIELD", "CARRIER"], text: "HOOK BYPASS", id: "HOOKBYP", name: "HOOK BYPASS" },
    { kind: "label", u: 0.020, v: -0.094, text: "EMERG / PARK BRK", h: 0.0024 },
  ] });
  // backing structure: the vertical side panels sit in a grey bulkhead that meets the main panel and the wall
  for (const sd of [-1, 1]) {
    const back = panelFrame([4.45, sd * 0.36, 0.615], -sd * (sd < 0 ? KNEE.yawL : KNEE.yawR), KNEE.tilt - 4);
    B.rbox(back, 0, 0.0, -0.035, 0.075, 0.2, 0.025, 0.004, sty(CMAT.grey));
    // leg-well wall: runs just behind the knee panel's plane, from the inboard edge out to the side wall
    const kf = panelFrame([4.43, sd * 0.355, 0.715], -sd * (sd < 0 ? KNEE.yawL : KNEE.yawR), 0);
    const pin = at(kf, -sd * 0.062, 0, -0.014), pout = at(kf, sd * 0.2, 0, -0.014);
    const k = (sd * WALL - pin[1]) / (pout[1] - pin[1]);
    const sOut = pin[0] + k * (pout[0] - pin[0]);
    const q = [[pin[0], pin[1]], [sOut, sd * WALL]];   // inboard -> outboard, as before
    B.quad([q[0][0], q[0][1], 0.40], [q[1][0], q[1][1], 0.40], [q[1][0], q[1][1], 0.84], [q[0][0], q[0][1], 0.84], sty(CMAT.grey));
  }
  {
    // landing gear handle: lever pivoting about the panel u axis, wheel-shaped knob with a red light, at the top
    // outboard corner of the knee panel
    const piv = offset(LV, 0.030, 0.062, 0.0);
    const ctl = addControl({ id: "GEAR", name: "Landing gear handle", kind: "lever", hit: hitBox(offset(piv, 0, -0.03, 0.05), 0.022, 0.05, 0.05), pivot: piv.o, axis: piv.u });
    B.rbox(piv, 0, -0.02, 0.0, 0.008, 0.045, 0.004, 0.002, sty(CMAT.black));   // slot
    const arm0 = at(piv, 0, 0, 0.0), arm1 = at(piv, 0, -0.025, 0.075);
    B.tube([arm0, arm1], [0.005, 0.005], { mat: CMAT.metal, ctl }, 10);
    B.cyl({ o: arm1, n: piv.u, u: piv.n, v: piv.v }, 0, 0, -0.008, 0.008, 0.020, 0.020, { mat: CMAT.lamp, ctl }, 24);
    lamps.push({ ctl, id: "L.GEARHANDLE" });
  }
  {
    // EMERG / PARK BRK: yellow T-handle at the bottom of the knee panel
    const p = offset(LV, 0.024, -0.074, 0.0);
    const ctl = addControl({ id: "PBRAKE", name: "EMERG / PARK BRK handle", kind: "lever", hit: hitBox(offset(p, 0, 0, 0.03), 0.025, 0.012, 0.03), pivot: p.o, axis: p.u });
    B.tube([at(p, 0, 0, 0), at(p, 0, 0, 0.028)], [0.0035, 0.0035], { mat: CMAT.metal, ctl }, 8);
    B.tube([at(p, -0.022, 0, 0.03), at(p, 0.022, 0, 0.03)], [0.0065, 0.0065], { mat: CMAT.stripe, ctl }, 12);
  }

  // right knee panel: HOOK handle, WING FOLD, brake pressure gauge, clock (nasa_e95-43155-7, hd_cockpit_3q)
  const RV = panelFrame([4.43, 0.355, 0.715], -KNEE.yawR, KNEE.tilt);
  panel(RV, 0.11, 0.21, { colour: "grey", depth: 0.01, dz: true, items: [
    { kind: "lamp", u: 0.032, v: 0.090, w: 0.020, h: 0.012, text: "HOOK", colour: "amber", id: "L.HOOK" },
    { kind: "label", u: -0.026, v: 0.094, text: "HOOK", h: 0.003 },
    { kind: "toggle", u: 0.030, v: 0.040, labels: ["FOLD", "HOLD", "SPREAD"], text: "WING FOLD", id: "WINGFOLD", name: "WING FOLD switch" },
    { kind: "gauge", u: -0.026, v: -0.020, w: 0.040, style: "dial", text: "BRAKE" },
    { kind: "gauge", u: 0.026, v: -0.020, w: 0.040, style: "clock" },
    { kind: "gauge", u: 0.0, v: -0.070, w: 0.042, style: "dial", text: "HYD PRESS" },
  ] });
  {
    // arresting hook handle: grey T-handle that pulls out and down (hd_cockpit_3q shows it light grey)
    const piv = offset(RV, -0.028, 0.05, 0.0);
    const ctl = addControl({ id: "HOOK", name: "Arresting HOOK handle", kind: "lever", hit: hitBox(offset(piv, 0, -0.03, 0.04), 0.03, 0.05, 0.04), pivot: piv.o, axis: piv.u });
    const a0 = at(piv, 0, 0, 0), a1 = at(piv, 0, -0.025, 0.055);
    B.tube([a0, a1], [0.004, 0.004], { mat: CMAT.metal, ctl }, 8);
    B.rbox({ o: a1, u: piv.u, v: piv.v, n: piv.n }, 0, 0, 0, 0.012, 0.026, 0.010, 0.004, { mat: CMAT.light, ctl });
  }
  // ================================================================ glareshield, HUD
  {
    // lofted hood: rows fore -> aft lip, each across y with the ends rolling down to the panel sides
    // the aft lip arches out over each DDI (a brow per display, F18 Cockpit.JPG) and sits back over the UFC
    const brow = (y: number) => 0.012 * Math.exp(-Math.pow((Math.abs(y) - 0.2) / 0.085, 2));
    const sec = (s: number, top: number, half: number, drop: number, aft = 0): V3[] => {
      const row: V3[] = [];
      for (let k = 0; k <= 32; k++) {
        const t = k / 32 * 2 - 1;               // -1..1 across
        const y = t * half;
        const e = Math.max(0, (Math.abs(t) - 0.80) / 0.20);
        const z = top - drop * (1 - Math.cos(e * Math.PI / 2)) - 0.012 * t * t;
        row.push([s + aft * brow(y), y + Math.sign(t) * e * 0.012, z]);
      }
      return row;
    };
    // the lip must clear the DDI tops (z 1.051 at s 4.29, tilted 12 deg) and their corner knobs: it ends 1 cm
    // above them, flush with the bezel face, so the whole display and its top pushbutton row stay visible
    const rows = [sec(4.02, 1.068, 0.34, 0.16), sec(4.12, 1.078, 0.37, 0.18), sec(4.22, 1.078, 0.385, 0.19, 0.4), sec(4.262, 1.075, 0.39, 0.19, 0.6),
      sec(4.276, 1.070, 0.392, 0.19, 0.6), sec(4.282, 1.064, 0.392, 0.18, 0.6), sec(4.282, 1.060, 0.392, 0.17, 0.6)];
    B.grid(rows, { mat: CMAT.black }, false);
    // HUD body on the glareshield
    const hb = panelFrame([4.20, 0, 1.105], 0, 0);
    B.rbox(hb, 0, 0, 0, 0.082, 0.032, 0.09, 0.008, sty(CMAT.black));
    // aft face of the HUD body above the UFC (usmc_flying_leatherneck, hd_front_2): L DDI / HUD / R DDI video
    // selector, MAN / AUTO / OFF switch, GO / NO-GO BIT lamps and the BIT button; the HUD's own brightness and
    // mode controls are on the panel under the UFC
    panel(panelFrame([4.292, 0, 1.098], 0, 8), 0.15, 0.040, { colour: "black", depth: 0.004, items: [
      { kind: "knob", u: -0.058, v: 0.004, w: 0.009, id: "HUD.VSEL", name: "Video select (L DDI / HUD / R DDI)", labels: [] },
      { kind: "label", u: -0.050, v: -0.013, text: "L DDI   HUD   R DDI", h: 0.0020 },
      { kind: "toggle", u: 0.012, v: 0.002, labels: ["MAN", "AUTO", "OFF"], text: "", id: "HUD.VMODE", name: "MAN / AUTO / OFF" },
      { kind: "lamp", u: 0.034, v: 0.008, w: 0.009, h: 0.008, text: "GO", colour: "green", id: "L.GO" },
      { kind: "lamp", u: 0.034, v: -0.006, w: 0.009, h: 0.008, text: "NO-GO", colour: "amber", id: "L.NOGO" },
      { kind: "key", u: 0.055, v: 0.004, w: 0.009, h: 0.009, text: "", id: "HUD.BIT", name: "HUD BIT", legendBelow: "BIT" },
    ] });
    // finned block on top of the HUD body, centred just forward of the control face
    {
      const fb = panelFrame([4.262, 0, 1.152], 0, 0);
      B.rbox(fb, 0, -0.004, 0, 0.018, 0.010, 0.012, 0.002, sty(CMAT.black));
      for (let k = -3; k <= 3; k++) B.rbox(fb, k * 0.0045, 0.012, 0, 0.0012, 0.012, 0.010, 0.0005, sty(CMAT.black));
    }
    // combiner: two side frames seen edge-on from the seat (thin posts), each a plate in the fore/aft plane with
    // a fore rail, an aft post and cross bars (hd_front_2 shows them from the side); no top bar. The glass is a
    // tall pane with chamfered top corners standing above the posts (usmc_flying_leatherneck)
    const cf = panelFrame([4.335, 0, 1.24], 0, -6);
    const C = COMBINER;
    const strut = (a: V3, b: V3, side: V3, hw: number, ht: number) => {
      const v = norm(sub(b, a)), u = side, n = norm(cross(u, v));
      const len = Math.hypot(b[0] - a[0], b[1] - a[1], b[2] - a[2]);
      B.rbox({ o: mul(add(a, b), 0.5), u, v, n }, 0, 0, 0, ht, len / 2 + hw * 0.5, hw, Math.min(hw, ht) * 0.6, sty(CMAT.black));
    };
    for (const sx of [-1, 1]) {
      const u = sx * C.postU;
      const P = (v: number, n: number) => at(cf, u, v, n);
      const bot = C.bottom, top = C.postTop;
      strut(P(bot, 0), P(top, 0), cf.u, 0.005, 0.0035);                 // aft post (edge-on from the seat)
      strut(P(bot, -0.075), P(top - 0.035, -0.022), cf.u, 0.004, 0.0028);  // fore rail
      strut(P(bot, -0.075), P(bot, 0), cf.u, 0.005, 0.003);               // foot
      strut(P(top - 0.035, -0.022), P(top, 0), cf.u, 0.004, 0.0028);      // top link
      strut(P(bot + 0.06, -0.06), P(bot + 0.10, 0), cf.u, 0.0035, 0.0025); // cross brace
      // pointed clip at the post top holding the glass edge
      B.cyl({ o: P(top, 0.002), u: cf.u, v: cf.n, n: cf.v }, 0, 0, 0, 0.012, 0.004, 0.0012, sty(CMAT.black), 8);
    }
    // the pane's own edge reads as a thin dark line above the posts (usmc_flying_leatherneck)
    const ehw = C.postU - 0.004;
    const edge: [number, number][] = [[ehw, C.postTop - 0.01], [ehw, C.postTop], [C.topHalf, C.top], [-C.topHalf, C.top], [-ehw, C.postTop], [-ehw, C.postTop - 0.01]];
    for (let k = 0; k + 1 < edge.length; k++) strut(at(cf, edge[k][0], edge[k][1], 0), at(cf, edge[k + 1][0], edge[k + 1][1], 0), cf.n, 0.0011, 0.0016);
    B.rbox(cf, 0, C.bottom, -0.02, C.postU, 0.006, 0.026, 0.002, sty(CMAT.black));   // mount across the HUD top
    // small HUD camera box on the left post, low down
    B.rbox(cf, -C.postU - 0.008, C.bottom + 0.045, -0.006, 0.006, 0.020, 0.010, 0.002, sty(CMAT.black));
  }

  // ================================================================ consoles (top panels)
  const consolePanels = (side: -1 | 1, specs: { s0: number; s1: number; title: string; items: Item[] }[]) => {
    for (const p of specs) {
      const sc = (p.s0 + p.s1) / 2, len = p.s1 - p.s0;
      const f = panelFrame([sc, side * 0.318, CONSOLE + 0.006], 0, 90);
      // u = +y (pilot right), v = forward (-s): panel width across y = 0.162, height along s = len
      // console panels are black with white legends (hd_cockpit_3q, rama_6186); the console tops around them are grey
      panel(f, 0.162, len - 0.004, { colour: "black", depth: 0.006, dz: true, title: p.title, items: p.items });
    }
  };
  // left console fwd -> aft, from rama_6182 / 6183 / 6186 (oblique, so panel lengths are estimates):
  // ground-power switches + FIRE TEST just aft of the knee panel; the throttle quadrant beside the seat front;
  // APU / engine crank / fuel / probe; external lights; FCS; COMM aft by the oxygen hose connection
  consolePanels(-1, [
    { s0: 4.58, s1: 4.74, title: "GND PWR", items: [
      { kind: "toggle", u: -0.050, v: 0.024, labels: ["A ON", "AUTO", "B ON"], text: "1", id: "GPWR.1", name: "Ground power switch 1" },
      { kind: "toggle", u: -0.018, v: 0.024, labels: ["A ON", "AUTO", "B ON"], text: "2", id: "GPWR.2", name: "Ground power switch 2" },
      { kind: "toggle", u: -0.050, v: -0.030, labels: ["A ON", "AUTO", "B ON"], text: "3", id: "GPWR.3", name: "Ground power switch 3" },
      { kind: "toggle", u: -0.018, v: -0.030, labels: ["A ON", "AUTO", "B ON"], text: "4", id: "GPWR.4", name: "Ground power switch 4" },
      { kind: "toggle", u: 0.020, v: -0.030, labels: ["RESET", "NORM", "OFF"], text: "EXT PWR", id: "GPWR.EXT", name: "External power" },
      { kind: "knob", u: 0.050, v: 0.020, w: 0.012, labels: ["TEST B", "OFF", "TEST A"], text: "FIRE TEST", id: "FIRE.TEST", name: "FIRE TEST" },
    ] },
    { s0: 5.06, s1: 5.24, title: "APU / FUEL", items: [
      { kind: "toggle", u: -0.052, v: 0.032, labels: ["ON", "OFF"], text: "APU", id: "APU", name: "APU switch" },
      { kind: "lamp", u: -0.052, v: 0.004, w: 0.018, h: 0.010, text: "READY", colour: "green", id: "L.APURDY" },
      { kind: "toggle", u: -0.012, v: 0.032, labels: ["LEFT", "OFF", "RIGHT"], text: "ENG CRANK", id: "CRANK", name: "Engine crank switch" },
      { kind: "toggle", u: 0.032, v: 0.032, labels: ["STOP", "NORM", "ORIDE"], text: "EXT TANKS", id: "FUEL.EXT", name: "External tanks" },
      { kind: "toggle", u: -0.040, v: -0.040, labels: ["EXTD", "RETR"], text: "PROBE", id: "PROBE", name: "Refuelling PROBE switch" },
      { kind: "toggle", u: 0.000, v: -0.040, labels: ["ON", "OFF"], text: "DUMP", id: "FUEL.DUMP", name: "Fuel dump" },
      { kind: "toggle", u: 0.040, v: -0.040, labels: ["INHIBIT", "NORM"], text: "INTR WING", id: "FUEL.INTR", name: "Internal wing fuel" },
    ] },
    { s0: 5.24, s1: 5.40, title: "EXT LT", items: [
      { kind: "knob", u: -0.045, v: 0.0, w: 0.012, labels: ["OFF", "DIM", "BRT"], text: "POSITION", id: "EXT.POS", name: "Position lights" },
      { kind: "knob", u: 0.0, v: 0.0, w: 0.012, labels: ["OFF", "", "BRT"], text: "FORMATION", id: "EXT.FORM", name: "Formation lights" },
      { kind: "toggle", u: 0.045, v: 0.0, labels: ["BRT", "OFF", "DIM"], text: "STROBE", id: "EXT.STROBE", name: "Strobe" },
    ] },
    { s0: 5.40, s1: 5.54, title: "FCS", items: [
      { kind: "toggle", u: -0.03, v: 0.0, labels: ["ORIDE", "NORM"], text: "GAIN", id: "FCS.GAIN", name: "FCS GAIN switch" },
      { kind: "toggle", u: 0.03, v: 0.0, labels: ["ON", "OFF"], text: "FCS RESET", id: "FCS.RESET" },
    ] },
    { s0: 5.54, s1: 5.70, title: "COMM", items: [
      { kind: "knob", u: -0.050, v: 0.020, w: 0.010, text: "VOX", id: "COMM.VOX", labels: [] },
      { kind: "knob", u: -0.017, v: 0.020, w: 0.010, text: "ICS", id: "COMM.ICS", labels: [] },
      { kind: "knob", u: 0.017, v: 0.020, w: 0.010, text: "RWR", id: "COMM.RWR", labels: [] },
      { kind: "knob", u: 0.050, v: 0.020, w: 0.010, text: "WPN", id: "COMM.WPN", labels: [] },
      { kind: "toggle", u: -0.03, v: -0.038, labels: ["ON", "OFF"], text: "IFF MASTER", id: "COMM.IFF" },
      { kind: "toggle", u: 0.03, v: -0.038, labels: ["CIPHER", "OFF", "PLAIN"], text: "CRYPTO", id: "COMM.CRYPTO" },
    ] },
  ]);
  {
    // oxygen / comm lead: hose from the aft left console to the seat (rama_6177)
    B.tube([[5.62, -0.27, CONSOLE + 0.02], [5.55, -0.20, CONSOLE + 0.01], [5.40, -0.15, 0.60]], [0.011, 0.011, 0.011], sty(CMAT.olive), 10);
    // DISP (countermeasure dispense) red button on the forward left sill (rama_6186)
    B.cyl(panelFrame([4.62, -0.385, SILL - 0.02], 90, 0), 0, 0, 0, 0.010, 0.012, 0.012, sty(CMAT.red), 20);
  }
  consolePanels(1, [
    // right console fwd -> aft (rama_6180 / 6183 / 6186): ELEC (BATT volts gauge), ECS (MODE, PITOT anti-ice),
    // INTR LT (CONSOLES ... LT TEST), SNSR (FLIR, RADAR); aft panels unconfirmed
    { s0: 4.58, s1: 4.74, title: "ELEC", items: [
      { kind: "gauge", u: 0.040, v: 0.024, w: 0.034, style: "dial", text: "BATT" },
      { kind: "toggle", u: 0.040, v: -0.034, labels: ["ON", "OFF", "ORIDE"], text: "BATT", id: "ELEC.BATT" },
      { kind: "toggle", u: -0.045, v: -0.010, labels: ["NORM", "OFF"], text: "L GEN", id: "ELEC.LGEN" },
      { kind: "toggle", u: -0.005, v: -0.010, labels: ["NORM", "OFF"], text: "R GEN", id: "ELEC.RGEN" },
    ] },
    { s0: 4.74, s1: 4.92, title: "ECS", items: [
      { kind: "knob", u: -0.040, v: 0.01, w: 0.013, labels: ["OFF", "NORM", "AUTO"], text: "CABIN TEMP", id: "ECS.TEMP" },
      { kind: "knob", u: 0.040, v: 0.01, w: 0.013, labels: ["OFF", "", "HIGH"], text: "DEFOG", id: "ECS.DEFOG" },
      { kind: "toggle", u: -0.040, v: -0.045, labels: ["NORM", "DUMP"], text: "CABIN PRESS", id: "ECS.PRESS" },
      { kind: "toggle", u: 0.0, v: -0.045, labels: ["AUTO", "MAN", "OFF/RAM"], text: "MODE", id: "ECS.MODE2", name: "ECS mode" },
      { kind: "toggle", u: 0.042, v: -0.045, labels: ["ON", "AUTO"], text: "PITOT", id: "ECS.PITOT", name: "Pitot anti-ice" },
    ] },
    { s0: 4.92, s1: 5.10, title: "INTR LT", items: [
      { kind: "knob", u: -0.050, v: 0.012, w: 0.011, text: "CONSOLES", id: "LT.CONSOLE", labels: ["OFF", "", "BRT"], name: "Console lights" },
      { kind: "knob", u: -0.017, v: 0.012, w: 0.011, text: "INST PNL", id: "LT.INST", labels: ["OFF", "", "BRT"], name: "Instrument panel lights" },
      { kind: "knob", u: 0.017, v: 0.012, w: 0.011, text: "FLOOD", id: "LT.FLOOD", labels: ["OFF", "", "BRT"], name: "Flood lights" },
      { kind: "knob", u: 0.050, v: 0.012, w: 0.011, text: "CHART", id: "LT.CHART", labels: ["OFF", "", "BRT"], name: "Chart light" },
      { kind: "toggle", u: -0.03, v: -0.048, labels: ["NVG", "NITE", "DAY"], text: "MODE", id: "LT.MODE", name: "Lighting mode" },
      { kind: "toggle", u: 0.03, v: -0.048, labels: ["TEST", "OFF"], text: "LT TEST", id: "LT.TEST", name: "Light test" },
    ] },
    { s0: 5.10, s1: 5.28, title: "SNSR", items: [
      { kind: "knob", u: -0.035, v: 0.01, w: 0.013, labels: ["OFF", "STBY", "OPR"], text: "RADAR", id: "SNSR.RADAR", name: "Radar" },
      { kind: "knob", u: 0.035, v: 0.01, w: 0.013, labels: ["OFF", "GND", "NAV"], text: "INS", id: "SNSR.INS", name: "INS mode" },
      { kind: "toggle", u: 0.0, v: -0.05, labels: ["ON", "STBY", "OFF"], text: "FLIR", id: "SNSR.FLIR" },
    ] },
    { s0: 5.28, s1: 5.48, title: "KY-58", items: [
      { kind: "knob", u: -0.035, v: 0.01, w: 0.013, labels: ["P", "C", "LD", "RV"], text: "MODE", id: "KY.MODE" },
      { kind: "knob", u: 0.035, v: 0.01, w: 0.013, labels: ["1", "2", "3", "4", "5", "6"], text: "FILL", id: "KY.FILL" },
    ] },
    { s0: 5.48, s1: 5.70, title: "CANOPY", items: [
      { kind: "toggle", u: 0.0, v: 0.01, labels: ["OPEN", "HOLD", "CLOSE"], text: "CANOPY", id: "CANOPY", name: "CANOPY switch" },
    ] },
  ]);

  // ================================================================ throttles (left console, s 4.74..5.06)
  // the grips sit beside the front of the seat cushion (rama_6183 / 6186): one rounded black head per engine,
  // the outboard (left) one taller, finger switches on the inboard face; brush-seal slots in a black panel
  {
    const S = 4.90;
    const f = panelFrame([S, -0.318, CONSOLE + 0.006], 0, 90);
    panel(f, 0.162, 0.32, { colour: "black", depth: 0.006, items: [{ kind: "label", u: 0.045, v: 0.0, text: "OFF  IDLE  MIL  MAX", h: 0.003 }] });
    for (const side of [-1, 1]) {
      const y = -0.318 - 0.012 + side * 0.014;
      B.rbox(panelFrame([S, y, CONSOLE + 0.007], 0, 90), 0, 0, 0, 0.005, 0.13, 0.002, 0.001, sty(CMAT.rubber));
    }
    // both levers move together (one throttle axis); pivot below the console top
    const pivot: V3 = [S + 0.04, -0.318, CONSOLE - 0.06];
    const ctl = addControl({ id: "THROTTLE", name: "Throttles", kind: "lever", hit: { c: [S - 0.03, -0.33, CONSOLE + 0.13], u: [0, 1, 0], v: [1, 0, 0], n: [0, 0, 1], h: [0.045, 0.05, 0.06] }, pivot, axis: [0, 1, 0] });
    for (const side of [-1, 1]) {
      const y = -0.33 + side * 0.014;
      const big = side < 0;
      B.tube([[S + 0.04, y, CONSOLE - 0.06], [S, y, CONSOLE + 0.07]], [0.006, 0.006], { mat: CMAT.metal, ctl }, 8);
      // grip head: rounded block leaning aft-up, domed cap
      const gf = panelFrame([S - 0.015, y + side * 0.010, CONSOLE + (big ? 0.118 : 0.108)], 0, 70);
      B.rbox(gf, 0, 0, 0, big ? 0.022 : 0.016, big ? 0.055 : 0.046, 0.036, big ? 0.018 : 0.014, { mat: CMAT.rubber, ctl });
      B.cyl(panelFrame([S - 0.02, y + side * 0.010, CONSOLE + (big ? 0.168 : 0.150)], 0, 90), 0, 0, -0.004, 0.006, big ? 0.020 : 0.015, big ? 0.012 : 0.009, { mat: CMAT.rubber, ctl }, 18);
    }
    // inboard face of the left grip: ridged finger switches (rama_6186 close-up) and the cage / comm hats
    const sf = panelFrame([S - 0.02, -0.318, CONSOLE + 0.125], 90, 15);
    for (const [a, b, r] of [[0.0, 0.0, 0.005], [-0.020, 0.010, 0.0035], [0.018, -0.006, 0.004], [0.0, 0.024, 0.0035], [-0.012, -0.022, 0.003]] as const)
      B.cyl(sf, a, b, 0, 0.007, r, r * 0.85, { mat: CMAT.metal, ctl }, 10);
    for (let k = 0; k < 3; k++) B.rbox(sf, 0.024, 0.012 - k * 0.008, 0.003, 0.006, 0.0025, 0.003, 0.001, { mat: CMAT.rubber, ctl });
  }

  // ================================================================ closure behind the instrument panel
  // dark box filling the space forward of the panels above the leg well (s 4.02..4.25, z 0.62..1.00), so the
  // slots between the upper housing, the lower panel and the knee panels show black, not the outside
  // (the exterior skin is back-face culled from inside)
  B.rbox(panelFrame([4.135, 0, 0.81], 0, 0), 0, 0, 0, 0.43, 0.19, 0.115, 0.004, sty(CMAT.black));

  // ================================================================ stick, pedals
  {
    const pivot: V3 = [4.68, 0, FLOOR + 0.03];
    const ctl = addControl({ id: "STICK", name: "Control stick", kind: "lever", hit: { c: [4.66, 0, 0.79], u: [0, 1, 0], v: [0, 0, 1], n: [1, 0, 0], h: [0.045, 0.07, 0.035] }, pivot, axis: [0, 1, 0], axis2: [1, 0, 0] });
    const bf = panelFrame([4.68, 0, FLOOR], 0, 90);
    B.cyl(bf, 0, 0, 0, 0.07, 0.075, 0.035, { mat: CMAT.rubber }, 20);   // boot
    // ---------------------------------------------------------------- stick grip (built from scratch, 2026-12-13)
    // Sources: nasa_e95-43155-7 (top-down, head face-on), hd_front_2 (above / aft-right), hd_front_1 (3/4 right,
    // profile), rama_6182 (above / aft). Sizes from a gloved-hand handle (~45 x 52 mm) and the photo ratios
    // (head ~1.9x handle width, collar-to-head-top ~3.4x handle width).
    // Parts, bottom to top: stick housing + collar with a data plate; handle rising straight, then curving
    // forward; head plate facing up-aft (~62 deg), overhanging left of the handle, with a raised lip along its
    // left / top edge; on the head: red weapon-release button (left lobe, on a boss), 4-way castle switch
    // (centre), trim hat in an engraved ring (upper right), two small buttons; on the forward face: trigger in a
    // guard; on the upper left of the handle: the thumb pod with a ridged fore-aft switch and, below it, the
    // curved paddle lever.
    {
      const G: Style = { mat: CMAT.grip, ctl };
      const K: Style = { mat: CMAT.black, ctl };
      const SEG = 48;
      const se = (c: number, ex: number) => Math.sign(c) * Math.pow(Math.abs(c), 2 / ex);
      const loft = (rows: V3[][], st: Style) => {   // closed-ring loft, winding chosen so normals face out
        const n0 = rows[1].length - 1;
        const c1 = rows[1].slice(0, n0).reduce((q, p) => add(q, mul(p, 1 / n0)), [0, 0, 0] as V3);
        const nr = cross(sub(rows[1][1], rows[1][0]), sub(rows[2][0], rows[0][0]));
        B.grid(rows, st, dot(nr, sub(rows[1][0], c1)) < 0);
      };
      // horizontal superelliptic section: u = cos a -> +y, v = sin a -> forward (-s)
      const ring = (cx: number, cy: number, z: number, w: number, d: number, ex = 2.4, fwdFlat = 0): V3[] => {
        const r: V3[] = [];
        for (let j = 0; j <= SEG; j++) {
          const a = j / SEG * Math.PI * 2, sv = Math.sin(a);
          const dv = se(sv, ex) * d / 2 * (sv > 0 ? 1 - fwdFlat : 1);
          r.push([cx - dv, cy + se(Math.cos(a), ex) * w / 2, z]);
        }
        return r;
      };

      // housing and collar
      B.tube([[4.680, 0, FLOOR + 0.05], [4.679, 0.003, 0.55], [4.678, 0.006, 0.672]], [0.017, 0.020, 0.0215], G, 20);
      const colF = panelFrame([4.678, 0.006, 0.668], 0, 90);
      B.cyl(colF, 0, 0, 0, 0.022, 0.0245, 0.0245, K, 32);
      for (let k = 0; k < 3; k++) B.cyl(colF, 0, 0, 0.004 + k * 0.006, 0.0055 + k * 0.006, 0.0252, 0.0252, K, 32);   // collar ribs
      B.rbox(panelFrame([4.700, 0.016, 0.679], 35, 0), 0, 0, 0, 0.011, 0.007, 0.0006, 0.0005, { mat: CMAT.metal, ctl });   // data plate (aft-right)

      // handle: rings from the collar to the neck, then morphing into the head underside
      // head face frame: tipped back 48 deg, turned 20 deg toward the right and rolled 12 deg (left lobe lower),
      // so it faces the pilot's eye, as hd_front_1 / hd_front_2 show it nearly face-on from aft-right
      const H0 = panelFrame([0, 0, 0], 20, 48), rl = -12 * Math.PI / 180;
      const Hu = add(mul(H0.u, Math.cos(rl)), mul(H0.v, Math.sin(rl))), Hv = add(mul(H0.v, Math.cos(rl)), mul(H0.u, -Math.sin(rl)));
      // place it so the bottom of its right lobe sits on the handle's neck
      const neck: V3 = [4.659, 0.012, 0.802];
      const H: Frame = { o: sub(neck, add(add(mul(Hu, 0.030), mul(Hv, -0.031)), mul(H0.n, -0.024))), u: Hu, v: Hv, n: H0.n };
      const OUT: [number, number][] = [[-0.046, -0.017], [-0.045, -0.0048], [-0.038, 0.0095], [-0.0253, 0.020], [-0.0095, 0.0253],
        [0.0095, 0.0275], [0.0285, 0.0262], [0.041, 0.020], [0.0464, 0.0079], [0.0454, -0.0043], [0.0432, -0.014], [0.0367, -0.0227],
        [0.013, -0.0232], [0.0, -0.0232], [-0.0159, -0.027], [-0.0313, -0.0281], [-0.0421, -0.0248]].map(([u, v]) => [u, v * 1.2] as [number, number]);
      const rayOut = (a: number): [number, number] => {
        const d: [number, number] = [Math.cos(a), Math.sin(a)];
        let best = 0;
        for (let k = 0; k < OUT.length; k++) {
          const p0 = OUT[k], p1 = OUT[(k + 1) % OUT.length], ex = p1[0] - p0[0], ey = p1[1] - p0[1];
          const den = d[0] * ey - d[1] * ex; if (Math.abs(den) < 1e-12) continue;
          const tt = (p0[0] * ey - p0[1] * ex) / den, ss = (p0[0] * d[1] - p0[1] * d[0]) / den;
          if (tt > 0 && ss >= -1e-9 && ss <= 1 + 1e-9) best = Math.max(best, tt);
        }
        return [d[0] * best, d[1] * best];
      };
      const headRing = (s: number, c: number): V3[] => {
        const r: V3[] = [];
        for (let j = 0; j <= SEG; j++) { const [u, v] = rayOut(j / SEG * Math.PI * 2); r.push(at(H, u * s, v * s, c)); }
        return r;
      };
      const mix = (A: V3[], Bq: V3[], k: number) => A.map((p, j) => add(mul(p, 1 - k), mul(Bq[j], k)));
      const hand = [
        ring(4.678, 0.006, 0.690, 0.044, 0.048), ring(4.678, 0.006, 0.705, 0.045, 0.052),
        ring(4.678, 0.006, 0.730, 0.046, 0.054, 2.4, 0.08), ring(4.677, 0.006, 0.755, 0.046, 0.054, 2.4, 0.08),
        ring(4.672, 0.006, 0.778, 0.045, 0.052), ring(4.662, 0.006, 0.796, 0.046, 0.050),
      ];
      const hb = headRing(0.80, -0.024);
      const ease = (k: number) => k * k * (3 - 2 * k);
      loft([...hand, ...[0.2, 0.4, 0.6, 0.8].map((k) => mix(hand[5], hb, ease(k))), hb,
        headRing(0.92, -0.020), headRing(0.98, -0.015), headRing(1.0, -0.010), headRing(0.99, -0.004), headRing(0.95, 0.0),
        headRing(0.82, 0.0018), headRing(0.55, 0.0027), headRing(0.25, 0.003), headRing(0.0, 0.003)], G);

      // raised lip: a rail along the left and top edge, rooted in the head's edge (solid, no gap)
      const lip = OUT.slice(0, 10);
      const lipR = lip.map((_, k) => (k === 0 || k === lip.length - 1 ? 0.0022 : 0.0034));
      B.tube(lip.map(([u, v]) => at(H, u * 0.975, v * 0.975, 0.0035)), lipR, G, 10);
      B.tube(lip.map(([u, v]) => at(H, u * 0.975, v * 0.975, -0.0005)), lipR.map((r) => r + 0.0004), G, 10);

      // head switches (positions from the NASA trace, head metres)
      const sw = (u: number, v: number) => offset(H, u, v);
      B.cyl(sw(-0.034, -0.021), 0, 0, 0.0005, 0.0040, 0.0086, 0.0082, K, 24);                               // weapon-release boss
      B.cyl(sw(-0.034, -0.021), 0, 0, 0.0040, 0.0078, 0.0064, 0.0058, { mat: CMAT.red, ctl }, 24);            // red button
      B.cyl(sw(-0.034, -0.021), 0, 0, 0.0078, 0.0088, 0.0058, 0.0036, { mat: CMAT.red, ctl }, 24);            //   domed top
      B.cyl(sw(-0.005, -0.008), 0, 0, 0.0005, 0.0040, 0.0118, 0.0112, K, 32);                                 // castle boss
      B.cyl(sw(-0.005, -0.008), 0, 0, 0.0040, 0.0085, 0.0058, 0.0050, K, 20);                                 // castle stem
      B.cyl(sw(-0.005, -0.008), 0, 0, 0.0085, 0.0098, 0.0050, 0.0026, K, 20);
      for (let k = 0; k < 4; k++) {   // castle: four raised blocks around the stem
        const a = k * Math.PI / 2;
        const f = panelFrame(at(H, -0.005 + Math.cos(a) * 0.0078, -0.008 + Math.sin(a) * 0.0078, 0.0062), 0, 0);
        B.rbox({ ...f, u: H.u, v: H.v, n: H.n }, 0, 0, 0, k % 2 ? 0.0034 : 0.0018, k % 2 ? 0.0018 : 0.0034, 0.0024, 0.0008, K);
      }
      B.cyl(sw(0.0285, 0.002), 0, 0, 0.0005, 0.0035, 0.0140, 0.0136, { mat: CMAT.grey, ctl }, 40);           // engraved trim ring
      B.cyl(sw(0.0285, 0.002), 0, 0, 0.0035, 0.0045, 0.0098, 0.0094, K, 32);                                  // ring recess
      B.cyl(sw(0.0285, 0.002), 0, 0, 0.0045, 0.0085, 0.0052, 0.0047, K, 20);                                  // trim hat
      B.cyl(sw(0.0285, 0.002), 0, 0, 0.0085, 0.0096, 0.0047, 0.0022, K, 20);
      for (let k = 0; k < 4; k++) {
        const a = k * Math.PI / 2 + Math.PI / 4;
        B.rbox({ ...H, o: at(H, 0.0285 + Math.cos(a) * 0.0046, 0.002 + Math.sin(a) * 0.0046, 0.0078) } as Frame, 0, 0, 0, 0.0014, 0.0014, 0.0016, 0.0006, K);
      }
      B.cyl(sw(0.0018, 0.019), 0, 0, 0.0005, 0.0048, 0.0036, 0.0032, K, 14);                                  // small button (top)
      B.cyl(sw(0.0190, -0.0174), 0, 0, 0.0005, 0.0050, 0.0040, 0.0036, K, 14);                                 // undesignate button

      // trigger in its guard on the forward face, just under the head
      B.tube([[4.6505, 0.006, 0.792], [4.640, 0.006, 0.786], [4.636, 0.006, 0.776], [4.641, 0.006, 0.766]], [0.0045, 0.0048, 0.0046, 0.0040], G, 10);
      B.tube([[4.6515, 0.006, 0.797], [4.632, 0.006, 0.791], [4.627, 0.006, 0.776], [4.632, 0.006, 0.762], [4.651, 0.006, 0.757]], [0.0030, 0.0030, 0.0030, 0.0030, 0.0030], G, 8);

      // thumb pod on the upper left of the handle, under the head's left lobe: a rounded block standing out
      // ~20 mm, its top face tipped up-aft toward the thumb, with the ridged fore-aft switch on it
      const pod: Frame = { o: [4.664, -0.024, 0.784], u: H.u, v: H.v, n: H.n };   // same attitude as the head face
      const podRows: V3[][] = [];
      const podHalf = (k: number) => [0.0125, 0.0155, 0.0165, 0.0160, 0.0140, 0.0] [k];
      const podC = [-0.030, -0.022, -0.012, -0.004, 0.0005, 0.0015];
      for (let k = 0; k < podC.length; k++) {
        const r: V3[] = [];
        const hw = podHalf(k), hh = hw * 1.15;
        for (let j = 0; j <= SEG; j++) { const a = j / SEG * Math.PI * 2; r.push(at(pod, se(Math.cos(a), 3.2) * hw, se(Math.sin(a), 3.2) * hh, podC[k])); }
        podRows.push(r);
      }
      loft(podRows, G);
      // ridged switch: rocker body with five ridges across the slide direction (v = fore-aft on the pod face)
      B.rbox(pod, -0.001, 0.001, 0.0035, 0.0085, 0.0115, 0.0025, 0.0012, K);
      for (let k = -2; k <= 2; k++) B.rbox(pod, -0.001, 0.001 + k * 0.0042, 0.0068, 0.0078, 0.0010, 0.0014, 0.0005, G);
      // paddle lever: bright curved hook under the pod, from the forward face round the left side (NASA photo)
      // (a flat lever hugging the handle ~4 mm off its surface, from the forward-left round to the left side)
      const lev: V3[] = [];
      for (let k = 0; k <= 8; k++) { const a = Math.PI * (0.62 + 0.5 * k / 8); lev.push([4.677 - Math.sin(a) * 0.031, 0.006 + Math.cos(a) * 0.027, 0.766 - 0.008 * Math.sin(Math.PI * k / 8)]); }
      B.tube(lev, lev.map((_, k) => (k === 8 ? 0.0018 : 0.0026)), { mat: CMAT.metal, ctl }, 8);
    }
    // pedals
    for (const sd of [-1, 1]) {
      const c = addControl({ id: sd < 0 ? "PEDAL.L" : "PEDAL.R", name: "Rudder pedal", kind: "lever", hit: hitBox(panelFrame([4.15, sd * 0.13, 0.48]), 0, 0, 0), pivot: [4.15, sd * 0.13, 0.48], axis: [1, 0, 0] });
      B.rbox(panelFrame([4.16, sd * 0.13, 0.48], 0, 30), 0, 0, 0, 0.045, 0.07, 0.008, 0.004, { mat: CMAT.metal, ctl: c });
      B.tube([[4.08, sd * 0.13, 0.40], [4.15, sd * 0.13, 0.46]], [0.008, 0.008], { mat: CMAT.metal, ctl: c }, 8);
    }
  }

  // ================================================================ SJU-5/6 ejection seat
  {
    const seatF = panelFrame([5.13, 0, 0.0], 0, 0);   // u = +y, v = +z, n = +s (aft)
    // bucket (dark grey) and side rails
    B.rbox(panelFrame([5.13, 0, 0.46], 0, 0), 0, 0, 0, 0.215, 0.06, 0.20, 0.02, sty(CMAT.black));
    for (const sd of [-1, 1]) B.rbox(panelFrame([5.15, sd * 0.225, 0.56], 0, 0), 0, 0, 0, 0.018, 0.13, 0.18, 0.01, sty(CMAT.black));
    // survival kit cushion (olive)
    B.rbox(panelFrame([5.12, 0, 0.545], 0, 0), 0, 0, 0, 0.19, 0.03, 0.175, 0.02, sty(CMAT.olive));
    // seat back: reclined 17 deg; back pad olive mesh, frame black
    const back = panelFrame([5.255, 0, 0.86], 180, 17);
    B.rbox(back, 0, 0, -0.05, 0.215, 0.34, 0.05, 0.015, sty(CMAT.black));
    B.rbox(back, 0, -0.02, 0.012, 0.18, 0.28, 0.015, 0.012, sty(CMAT.olive));
    // headbox with the parachute container and drogue
    const head = panelFrame([5.36, 0, 1.33], 180, 17);
    B.rbox(head, 0, 0, -0.06, 0.17, 0.13, 0.07, 0.03, sty(CMAT.helmetish));
    B.rbox(head, 0, -0.02, 0.016, 0.11, 0.07, 0.015, 0.012, sty(CMAT.olive));   // head pad
    // ejection handle: yellow/black loop on the front of the seat pan between the knees
    const lp: V3[] = [], lr: number[] = [];
    for (let k = 0; k <= 16; k++) { const t = k / 16 * Math.PI; lp.push([4.925 - Math.sin(t) * 0.05, Math.cos(t) * 0.045, 0.53 + Math.sin(t) * 0.035]); lr.push(0.0075); }
    B.tube(lp, lr, sty(CMAT.stripe), 10);
    // harness: shoulder straps and lap belt (olive webbing) lying on the cushion and back
    for (const sd of [-1, 1]) {
      B.tube([[5.25, sd * 0.09, 1.16], [5.17, sd * 0.10, 0.95], [5.12, sd * 0.11, 0.80], [5.08, sd * 0.12, 0.60]], [0.006, 0.006, 0.006, 0.006], sty(CMAT.webbing), 6);
      B.tube([[5.06, sd * 0.20, 0.57], [5.00, sd * 0.13, 0.575], [4.98, sd * 0.05, 0.575]], [0.006, 0.006, 0.006], sty(CMAT.webbing), 6);
    }
    void seatF;
  }

  // (no pilot legs/boots: the jet is shown empty, 2026-12-11 at the user's request)

  // ================================================================ HUD combiner glass (blended pass, last)
  const glassStart = B.i.length;
  {
    // chamfered pane: full width between the posts up to the post tops, then the top corners cut in to a
    // narrower top edge (usmc_flying_leatherneck: top edge about a third of the width)
    const cf = panelFrame([4.335, 0, 1.24], 0, -6);
    const C = COMBINER, hw = C.postU - 0.004;
    const poly: [number, number][] = [[-hw, C.bottom], [hw, C.bottom], [hw, C.postTop], [C.topHalf, C.top], [-C.topHalf, C.top], [-hw, C.postTop]];
    const st = { mat: CMAT.combiner, uvk: UVK.hud };
    const c0 = B.vert(at(cf, 0, (C.bottom + C.top) / 2, 0), cf.n, [0.5, 0.5], st);
    for (const [u, v] of poly) B.vert(at(cf, u, v, 0), cf.n, [0.5 + u / (2 * hw), 0.5 - v / (C.top - C.bottom)], st);
    for (let k = 0; k < poly.length; k++) B.i.push(c0, c0 + 1 + k, c0 + 1 + (k + 1) % poly.length);
  }
  void lerp;
  return { mesh: B, controls, glassStart, lamps };
}

export { dzus, screw };
