// Panel-face artwork, drawn once at load with Canvas2D and packed into one atlas.
// RGB = albedo (sRGB): paint with fine mottling and wear, Dzus fasteners, screw heads, engraved outlines.
// Opaque (Canvas2D premultiplies alpha). Legends are the only near-white texels: the shader derives the
// back-lit legend mask from luminance (> ~0.6 sRGB), so keep every non-legend colour below ~170.
import type { ArtReq } from "./mesh.ts";

export const ATLAS = 4096;

/** paint colours (sRGB), measured from the reference photos (see COCKPIT.md) and nudged to the FS chips */
export const PAINT = {
  grey: [114, 118, 122],     // main instrument panel surround: light blue-grey (hd_front_2 samples 134-147 under hangar light)
  dgrey: [84, 87, 86],       // HUD control box face (rama_6180)
  black: [30, 31, 34],       // lusterless black housings
  legend: [232, 232, 226],   // legend paint (white, a little warm)
  light: [150, 153, 156],    // light grey sills / side walls (F-18 IMG 6187)
};

export const FONT = `"Helvetica Neue", "Arial Narrow", Arial, sans-serif`;

/** draw condensed uppercase legend text centred at (x, y) with cap height h (px) */
export function legend(g: CanvasRenderingContext2D, txt: string, x: number, y: number, h: number, align: CanvasTextAlign = "center", squeeze = 0.82) {
  g.save();
  g.translate(x, y);
  g.scale(squeeze, 1);
  g.font = `600 ${Math.max(4, h * 1.38)}px ${FONT}`;
  g.textAlign = align;
  g.textBaseline = "middle";
  g.fillText(txt, 0, h * 0.05);
  g.restore();
}

/** fine paint mottling, edge wear and grime on a w x h region already filled with the base colour */
export function weather(g: CanvasRenderingContext2D, w: number, h: number, seed: number, strength = 1) {
  let s = seed * 9301 + 49297;
  const rnd = () => ((s = (s * 9301 + 49297) % 233280) / 233280);
  // large soft blotches (uneven sheen / repaint)
  for (let k = 0; k < (w * h) / 9000; k++) {
    const x = rnd() * w, y = rnd() * h, r = 8 + rnd() * 40;
    const gr = g.createRadialGradient(x, y, 0, x, y, r);
    const a = 0.035 * strength * (rnd() < 0.5 ? 1 : -1);
    gr.addColorStop(0, a > 0 ? `rgba(255,255,255,${a})` : `rgba(0,0,0,${-a})`);
    gr.addColorStop(1, "rgba(0,0,0,0)");
    g.fillStyle = gr;
    g.fillRect(x - r, y - r, 2 * r, 2 * r);
  }
  // scuffs: short light streaks (worn paint) concentrated near the lower edge (glove / knee contact)
  g.lineCap = "round";
  for (let k = 0; k < (w * h) / 20000 * strength; k++) {
    const x = rnd() * w, y = h * Math.pow(rnd(), 0.6), len = 3 + rnd() * 14;
    const t = rnd() * Math.PI;
    g.strokeStyle = `rgba(200,200,195,${0.05 + rnd() * 0.08})`;
    g.lineWidth = 0.6 + rnd();
    g.beginPath(); g.moveTo(x, y); g.lineTo(x + Math.cos(t) * len, y + Math.sin(t) * len); g.stroke();
  }
  // grime darkening at the edges
  const e = Math.min(w, h) * 0.12;
  for (const [x0, y0, x1, y1] of [[0, 0, 0, e], [0, h, 0, h - e], [0, 0, e, 0], [w, 0, w - e, 0]]) {
    const gr = g.createLinearGradient(x0, y0, x1, y1);
    gr.addColorStop(0, `rgba(0,0,0,${0.18 * strength})`);
    gr.addColorStop(1, "rgba(0,0,0,0)");
    g.fillStyle = gr;
    g.fillRect(0, 0, w, h);
  }
}

/** quarter-turn Dzus fastener: dished head with a slot */
export function dzus(g: CanvasRenderingContext2D, x: number, y: number, r: number, ang = 0.6) {
  const gr = g.createRadialGradient(x - r * 0.3, y - r * 0.3, r * 0.1, x, y, r);
  gr.addColorStop(0, "rgb(120,122,124)");
  gr.addColorStop(1, "rgb(48,49,51)");
  g.fillStyle = gr;
  g.beginPath(); g.arc(x, y, r, 0, Math.PI * 2); g.fill();
  g.strokeStyle = "rgba(0,0,0,0.6)"; g.lineWidth = Math.max(1, r * 0.12);
  g.stroke();
  g.strokeStyle = "rgb(18,18,19)"; g.lineWidth = Math.max(1, r * 0.28);
  g.beginPath(); g.moveTo(x - Math.cos(ang) * r * 0.75, y - Math.sin(ang) * r * 0.75); g.lineTo(x + Math.cos(ang) * r * 0.75, y + Math.sin(ang) * r * 0.75); g.stroke();
}

/** small Phillips screw head */
export function screw(g: CanvasRenderingContext2D, x: number, y: number, r: number) {
  g.fillStyle = "rgb(70,72,75)";
  g.beginPath(); g.arc(x, y, r, 0, Math.PI * 2); g.fill();
  g.strokeStyle = "rgb(25,25,27)"; g.lineWidth = Math.max(0.8, r * 0.3);
  g.beginPath(); g.moveTo(x - r * 0.6, y); g.lineTo(x + r * 0.6, y); g.moveTo(x, y - r * 0.6); g.lineTo(x, y + r * 0.6); g.stroke();
}

/** base panel: paint, weathering, Dzus fasteners in the corners (console style) */
export function panelBase(g: CanvasRenderingContext2D, w: number, h: number, colour: number[], seed: number, opts: { dzus?: boolean; border?: boolean } = {}) {
  g.fillStyle = `rgb(${colour.join(",")})`;
  g.fillRect(0, 0, w, h);
  weather(g, w, h, seed);
  if (opts.border !== false) {
    // panel edge: dark gap line and a faint light bevel
    g.strokeStyle = "rgba(0,0,0,0.75)"; g.lineWidth = 3;
    g.strokeRect(1.5, 1.5, w - 3, h - 3);
    g.strokeStyle = "rgba(255,255,255,0.07)"; g.lineWidth = 2;
    g.strokeRect(4, 4, w - 8, h - 8);
  }
  if (opts.dzus) {
    const r = Math.min(w, h) * 0.035 + 4;
    const m = r * 2.0;
    for (const [x, y] of [[m, m], [w - m, m], [m, h - m], [w - m, h - m]]) dzus(g, x, y, Math.min(r, 14), (x + y) * 0.01);
  }
}

/** pack the requests (shelf packer, tallest first) and draw them into one canvas */
export function packAtlas(reqs: ArtReq[]): { canvas: HTMLCanvasElement; rects: [number, number, number, number][] } {
  const pad = 4;
  const order = reqs.map((r, k) => k).sort((a, b) => reqs[b].h - reqs[a].h);
  const rects: [number, number, number, number][] = [];
  let x = 0, y = 0, rowH = 0;
  // shrink everything uniformly if it would not fit
  let scale = 1;
  for (let tries = 0; tries < 8; tries++) {
    x = 0; y = 0; rowH = 0;
    let ok = true;
    for (const k of order) {
      const w = Math.ceil(reqs[k].w * scale), h = Math.ceil(reqs[k].h * scale);
      if (x + w + pad > ATLAS) { x = 0; y += rowH + pad; rowH = 0; }
      if (y + h > ATLAS) { ok = false; break; }
      rects[k] = [x, y, w, h];
      x += w + pad; rowH = Math.max(rowH, h);
    }
    if (ok) break;
    scale *= 0.88;
  }
  if (scale < 1) console.warn(`cockpit art atlas: scaled to ${scale.toFixed(2)} to fit`);
  const canvas = document.createElement("canvas");
  canvas.width = canvas.height = ATLAS;
  const g = canvas.getContext("2d")!;
  g.fillStyle = "rgb(60,62,66)";
  g.fillRect(0, 0, ATLAS, ATLAS);
  reqs.forEach((r, k) => {
    const [rx, ry, rw, rh] = rects[k];
    g.save();
    g.beginPath(); g.rect(rx, ry, rw, rh); g.clip();
    g.translate(rx, ry);
    g.scale(rw / r.w, rh / r.h);
    r.draw(g, r.w, r.h);
    g.restore();
  });
  return { canvas, rects };
}
