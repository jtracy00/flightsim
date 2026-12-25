// Live display pages, drawn with Canvas2D into two textures each frame:
//   display canvas (DISP_W x DISP_H): L/R DDI (green monochrome, as on the legacy Hornet's DDIs), MPCD
//     (colour), UFC scratchpad / option / comm windows, IFEI, standby instrument faces.
//   HUD canvas (HUD_PX square): symbology in angular coordinates (azimuth / elevation from the design eye),
//     sampled by the combiner shader through the eye ray, so it is collimated (conformal at infinity).
// Page contents are a public-level approximation of the Hornet formats (no restricted data).
import { giveWay } from "../slice";
import type { F18 } from "../sim/f18.ts";
import { D2R } from "../sim/f18_data.ts";
import { DISP, DISP_H, DISP_W, HUD_EL0, HUD_PX, HUD_SPAN } from "./displays_layout.ts";
import { type PitState, cautions, ilsDev, pbLabels } from "./state.ts";

const FT = 0.3048, KT = 0.514444;
const MONO = `"DIN Condensed", "Menlo", ui-monospace, monospace`;
const DDI_FONT = `"Menlo", ui-monospace, monospace`;
const G = "rgb(90,255,120)";      // DDI phosphor green
const GD = "rgba(90,255,120,0.55)";

type Ctx = CanvasRenderingContext2D;

export class Displays {
  canvas: HTMLCanvasElement;
  hudCanvas: HTMLCanvasElement;
  private g: Ctx;
  private h: Ctx;
  /** terrain height (world ENU metres), for the MPCD moving map */
  heightAt?: (x: number, y: number) => number;
  private map?: HTMLCanvasElement;
  private mapT = -1e9;
  /** map coverage: +- MAP_HALF metres around the TACAN (KNHK) */
  private static MAP_HALF = 60000;

  /** shaded-relief map built from the terrain heights (water below ~0.8 m), rebuilt while tiles stream in */
  private buildMap(st: PitState) {
    if (!this.heightAt) return;
    if (this.mapBusy || (this.map && st.time - this.mapT < (st.time < 90 ? 15 : 600))) return;
    this.mapT = st.time; this.mapBusy = true;
    void this.drawMap().finally(() => { this.mapBusy = false; });
  }
  private mapBusy = false;
  /** 66,000 ground heights: a few rows a frame, the old map up until the new one is whole */
  private async drawMap() {
    const way = giveWay();
    const N = 256, H = Displays.MAP_HALF, step = 2 * H / N;
    const c = document.createElement("canvas");
    c.width = c.height = N;
    const g = c.getContext("2d")!;
    const img = g.createImageData(N, N);
    const hs = new Float32Array((N + 1) * (N + 1));
    for (let j = 0; j <= N; j++) { if (way.due()) await way.next(); for (let i = 0; i <= N; i++) hs[j * (N + 1) + i] = this.heightAt!(-H + i * step, H - j * step); }
    for (let j = 0; j < N; j++) for (let i = 0; i < N; i++) {
      if (!i && way.due()) await way.next();
      const h = hs[j * (N + 1) + i];
      const dx = hs[j * (N + 1) + i + 1] - h, dy = hs[(j + 1) * (N + 1) + i] - h;
      const shade = Math.max(0.55, Math.min(1.35, 1 + (-dx + dy) / step * 6));
      let r: number, gg: number, b: number;
      if (h < 0.8) { r = 18; gg = 44; b = 86; }
      else { const t = Math.min(1, h / 60); r = (52 + 60 * t) * shade; gg = (82 + 40 * t) * shade; b = (40 + 20 * t) * shade; }
      const o = (j * N + i) * 4;
      img.data[o] = r; img.data[o + 1] = gg; img.data[o + 2] = b; img.data[o + 3] = 255;
    }
    g.putImageData(img, 0, 0);
    this.map = c;
  }
  constructor() {
    this.canvas = document.createElement("canvas");
    this.canvas.width = DISP_W; this.canvas.height = DISP_H;
    this.g = this.canvas.getContext("2d")!;
    this.hudCanvas = document.createElement("canvas");
    this.hudCanvas.width = this.hudCanvas.height = HUD_PX;
    this.h = this.hudCanvas.getContext("2d")!;
  }

  /** redraw the panel displays (call at ~20-30 Hz) */
  drawPanel(st: PitState, jet: F18) {
    const g = this.g;
    g.setTransform(1, 0, 0, 1, 0, 0);
    g.fillStyle = "#000"; g.fillRect(0, 0, DISP_W, DISP_H);
    for (const k of ["LDDI", "RDDI", "MPCD"] as const) this.region(k, (w, h) => this.ddi(st, jet, k, w, h));
    this.region("UFC_SP", (w, h) => this.ufcWin(st.ufc.spErr > 0 ? "ERROR" : st.ufc.sp, w, h, "right", st.ufc.on));
    for (let k = 0; k < 5; k++) this.region(`UFC_O${k + 1}`, (w, h) => this.ufcWin((st.ufc.sel[k] ? ":" : " ") + st.ufc.opts[k], w, h, "left", st.ufc.on));
    this.region("UFC_C1", (w, h) => this.ufcWin(String(st.ufc.comm[0]), w, h, "center", st.ufc.on));
    this.region("UFC_C2", (w, h) => this.ufcWin(String(st.ufc.comm[1]), w, h, "center", st.ufc.on));
    this.region("IFEI", (w, h) => this.ifei(st, jet, w, h));
    this.region("ATT", (w, h) => this.stbyAtt(jet, w, h));
    this.region("ASI", (w, h) => this.stbyAsi(jet, w, h));
    this.region("ALT", (w, h) => this.stbyAlt(st, jet, w, h));
    this.region("VSI", (w, h) => this.stbyVsi(jet, w, h));
  }

  private region(k: string, f: (w: number, h: number) => void) {
    const [x, y, w, h] = DISP[k];
    const g = this.g;
    g.save();
    g.beginPath(); g.rect(x, y, w, h); g.clip();
    g.translate(x, y);
    f(w, h);
    g.restore();
  }

  // ---------------------------------------------------------------- DDI / MPCD
  private ddi(st: PitState, jet: F18, which: "LDDI" | "RDDI" | "MPCD", W: number, H: number) {
    const g = this.g, ds = st.disp[which];
    if (ds.mode === 0) return;   // OFF: black glass
    const colour = which === "MPCD";
    g.lineWidth = 2.2; g.strokeStyle = G; g.fillStyle = G;
    g.font = `bold 19px ${DDI_FONT}`;
    g.textBaseline = "middle";
    // pushbutton legends at the screen edges (buttons at -49, -24.5, 0, 24.5, 49 mm of a 128 mm screen)
    const L = pbLabels(ds);
    const pos = [60, 158, 256, 354, 452];
    const txt = (t: string, x: number, y: number, al: CanvasTextAlign) => {
      const lines = t.split("\n");
      g.textAlign = al;
      lines.forEach((ln, i) => g.fillText(ln, x, y + (i - (lines.length - 1) / 2) * 20));
    };
    g.fillStyle = colour ? "rgb(235,235,235)" : G;
    for (let k = 0; k < 5; k++) {
      if (L[k]) txt(L[k], 8, pos[k], "left");
      if (L[k + 5]) txt(L[k + 5], pos[k], 16, "center");
      if (L[k + 10]) txt(L[k + 10], W - 8, pos[k], "right");
      if (L[k + 15]) txt(L[k + 15], pos[4 - k], H - 16, "center");
    }
    g.fillStyle = G;
    switch (ds.page) {
      case "MENU": this.menu(ds.menu, W, H, colour); break;
      case "ENG": this.eng(jet, W, H); break;
      case "FUEL": this.fuel(st, jet, W, H); break;
      case "FCS": this.fcs(jet, W, H); break;
      case "ADI": this.adi(jet, W, H, colour); break;
      case "HSI": this.hsi(st, jet, W, H, colour); break;
      case "SMS": this.sms(st, jet, W, H); break;
      case "BIT": this.bit(W, H); break;
      case "CHK": this.chk(jet, W, H); break;
      default: break;
    }
    // caution advisories, bottom-left of the left DDI
    if (which === "LDDI") {
      const cs = cautions(jet);
      g.textAlign = "left"; g.font = `bold 18px ${DDI_FONT}`;
      cs.forEach((c, i) => g.fillText(c, 60, H - 60 - i * 22));
    }
  }

  private menu(kind: string, W: number, H: number, colour: boolean) {
    const g = this.g;
    g.textAlign = "center";
    g.font = `bold 26px ${DDI_FONT}`;
    g.fillStyle = colour ? "rgb(235,235,235)" : G;
    g.fillText(kind === "SUPT" ? "SUPT" : "TAC", W / 2, H / 2 - 40);
    g.font = `bold 18px ${DDI_FONT}`;
    g.fillText("MENU", W / 2, H / 2 - 10);
    g.strokeStyle = colour ? "rgb(235,235,235)" : G;
    g.strokeRect(W / 2 - 60, H / 2 - 62, 120, 66);
  }

  private eng(jet: F18, W: number, H: number) {
    const g = this.g, s = jet.surf, a = jet.air;
    g.font = `bold 20px ${DDI_FONT}`;
    g.textAlign = "center";
    g.fillText("ENGINE", W / 2, 50);
    const rows: [string, (e: number) => string][] = [
      ["RPM %", (e) => (s.rpm[e] * 100).toFixed(0)],
      ["EGT °C", (e) => (300 + 480 * Math.pow(s.rpm[e], 3) + 220 * s.ab[e]).toFixed(0)],
      ["FF PPH", (e) => (Math.round(a.ff / 2 / 0.000126 / 10) * 10).toFixed(0)],
      ["NOZ %", (e) => (s.nozzle[e] * 100).toFixed(0)],
      ["OIL PSI", (e) => (s.rpm[e] > 0.5 ? 45 + 30 * s.rpm[e] : 18 * s.rpm[e]).toFixed(0)],
      ["THRUST %", (e) => (Math.min(150, 100 * (0.05 + 0.95 * Math.pow(s.rpm[e], 2.5)) + 55 * s.ab[e])).toFixed(0)],
    ];
    rows.forEach(([lab, f], i) => {
      const y = 110 + i * 52;
      g.textAlign = "right"; g.fillText(f(0), 170, y);
      g.textAlign = "center"; g.fillStyle = GD; g.fillText(lab, W / 2, y); g.fillStyle = G;
      g.textAlign = "left"; g.fillText(f(1), 342, y);
    });
    g.textAlign = "center";
    g.fillText(`FUEL ${Math.round(jet.fuel / 0.4536 / 10) * 10}`, W / 2, 430);
  }

  private fuel(st: PitState, jet: F18, W: number, H: number) {
    const g = this.g;
    const lb = jet.fuel / 0.4536;
    // tank diagram: share internal fuel by the Hornet's tank capacities (lb, approx public figures)
    const cap = [["TK 1", 3000], ["TK 2", 2700], ["TK 3", 1100], ["TK 4", 3000], ["L WING", 1250], ["R WING", 1250], ["L FEED", 540], ["R FEED", 540]] as const;
    const total = cap.reduce((s, c) => s + c[1], 0);
    // feed tanks fill last / empty last: simple fill order
    let left = lb;
    const order = [6, 7, 2, 1, 3, 0, 4, 5];
    const amt = new Array(cap.length).fill(0);
    for (const k of order) { const v = Math.min(cap[k][1], Math.max(0, left)); amt[k] = v; left -= v; }
    void total;
    g.font = `bold 17px ${DDI_FONT}`; g.textAlign = "center";
    const box = (k: number, x: number, y: number, w: number, h: number) => {
      g.strokeRect(x, y, w, h);
      const f = amt[k] / cap[k][1];
      g.fillStyle = "rgba(90,255,120,0.22)"; g.fillRect(x + 2, y + h - 2 - (h - 4) * f, w - 4, (h - 4) * f); g.fillStyle = G;
      g.fillText(cap[k][0], x + w / 2, y - 12);
      g.fillText(String(Math.round(amt[k] / 10) * 10), x + w / 2, y + h / 2);
    };
    box(0, 206, 70, 100, 52); box(1, 206, 150, 100, 52); box(6, 150, 230, 90, 52); box(7, 272, 230, 90, 52);
    box(2, 206, 310, 100, 52); box(3, 206, 390, 100, 44); box(4, 70, 230, 70, 52); box(5, 372, 230, 70, 52);
    g.textAlign = "left";
    g.fillText(`INTERNAL ${Math.round(lb / 10) * 10}`, 60, 465);
    g.fillText(`BINGO ${st.bingo}`, 330, 465);
    if (lb < st.bingo) { g.font = `bold 26px ${DDI_FONT}`; g.textAlign = "center"; g.fillText("BINGO", W / 2, 120 + 0 * H); }
  }

  private fcs(jet: F18, W: number, H: number) {
    const g = this.g, s = jet.surf;
    const deg = (r: number) => Math.round(r / D2R);
    g.font = `bold 20px ${DDI_FONT}`; g.textAlign = "center";
    g.fillText("FCS", W / 2, 50);
    // channel grid (4 channels per axis: all good) and surface positions, Hornet FCS-page style
    g.font = `bold 17px ${DDI_FONT}`;
    const cols = [150, 362];
    const rows: [string, number, number][] = [
      ["LEF", deg(s.lef), deg(s.lef)], ["TEF", deg(s.tef), deg(s.tef)], ["AIL", deg(s.ailL), deg(s.ailR)],
      ["RUD", deg(s.rudL), deg(s.rudR)], ["STAB", deg(s.stabL), deg(s.stabR)],
    ];
    rows.forEach(([lab, l, r], i) => {
      const y = 115 + i * 60;
      g.fillStyle = GD; g.fillText(lab, W / 2, y); g.fillStyle = G;
      for (const [k, v] of [[0, l], [1, r]] as const) {
        const x = cols[k];
        g.strokeRect(x - 70, y - 18, 140, 36);
        g.fillText(`${v >= 0 ? "" : ""}${Math.abs(v)}${v > 0 ? (lab === "STAB" || lab === "AIL" ? " TED" : lab === "RUD" ? " TEL" : " DN") : v < 0 ? (lab === "STAB" || lab === "AIL" ? " TEU" : lab === "RUD" ? " TER" : " UP") : ""}`, x, y);
      }
    });
    g.fillText(`GAIN ${jet.air.mode === "PA" ? "PA" : "UA"}    CAS P R Y`, W / 2, 430);
  }

  /** attitude / heading on a DDI (green) or MPCD (colour sky/ground) */
  private adi(jet: F18, W: number, H: number, colour: boolean) {
    const g = this.g, e = jet.euler();
    const cx = W / 2, cy = H / 2 + 10, R = 170;
    const ppd = 6;
    g.save();
    g.beginPath(); g.arc(cx, cy, R, 0, Math.PI * 2); g.clip();
    g.translate(cx, cy); g.rotate(-e.phi);
    const y0 = e.theta / D2R * ppd;
    if (colour) {
      g.fillStyle = "rgb(40,120,220)"; g.fillRect(-400, -800 + y0, 800, 800);
      g.fillStyle = "rgb(140,90,40)"; g.fillRect(-400, y0, 800, 800);
      g.strokeStyle = g.fillStyle = "rgb(240,240,240)";
    } else { g.strokeStyle = g.fillStyle = G; }
    g.lineWidth = 2;
    g.beginPath(); g.moveTo(-300, y0); g.lineTo(300, y0); g.stroke();
    g.font = `bold 15px ${DDI_FONT}`; g.textAlign = "left";
    for (let p = -80; p <= 80; p += 10) {
      if (!p) continue;
      const y = y0 - p * ppd;
      if (Math.abs(y) > R) continue;
      g.setLineDash(p < 0 ? [8, 6] : []);
      g.beginPath(); g.moveTo(-50, y); g.lineTo(50, y); g.stroke();
      g.setLineDash([]);
      g.fillText(String(Math.abs(p)), 56, y);
    }
    g.restore();
    g.strokeStyle = colour ? "rgb(255,220,0)" : G; g.lineWidth = 3;
    g.beginPath(); g.moveTo(cx - 70, cy); g.lineTo(cx - 25, cy); g.lineTo(cx - 12, cy + 12); g.moveTo(cx + 70, cy); g.lineTo(cx + 25, cy); g.lineTo(cx + 12, cy + 12); g.stroke();
    g.beginPath(); g.arc(cx, cy, 3, 0, Math.PI * 2); g.stroke();
    g.strokeStyle = colour ? "rgb(240,240,240)" : G; g.lineWidth = 2;
    g.beginPath(); g.arc(cx, cy, R, 0, Math.PI * 2); g.stroke();
    // heading
    g.fillStyle = colour ? "rgb(240,240,240)" : G;
    g.font = `bold 20px ${DDI_FONT}`; g.textAlign = "center";
    const hdg = ((e.psi / D2R) % 360 + 360) % 360;
    g.fillText(String(Math.round(hdg)).padStart(3, "0"), cx, 55);
    g.fillText(`${Math.round(jet.air.kcas / KT * KT)}`, 70, H - 60);
    g.fillText(`${Math.round(jet.air.h / FT)}`, W - 80, H - 60);
  }

  /** HSI: compass rose, selected course with deviation bar to the KNHK runway, TACAN bearing/range */
  private hsi(st: PitState, jet: F18, W: number, H: number, colour: boolean) {
    const g = this.g, e = jet.euler();
    const cx = W / 2, cy = H / 2 + 18, R = 165;
    const hdg = ((e.psi / D2R) % 360 + 360) % 360;
    const white = colour ? "rgb(235,235,235)" : G;
    const p = jet.enu();
    const pxm = R / (st.nav.scale * 1852);   // px per metre
    if (colour && st.nav.map) {
      this.buildMap(st);
      g.save();
      g.beginPath(); g.arc(cx, cy, R, 0, Math.PI * 2); g.clip();
      g.translate(cx, cy); g.rotate(-hdg * D2R);
      if (this.map) {
        const Hm = Displays.MAP_HALF;
        g.globalAlpha = 0.85;
        g.imageSmoothingEnabled = true;
        g.drawImage(this.map, (-Hm - p[0]) * pxm, (-Hm + p[1]) * pxm, 2 * Hm * pxm, 2 * Hm * pxm);
        g.globalAlpha = 1;
      }
      // runway
      const N = st.nav;
      g.strokeStyle = "rgb(250,250,250)"; g.lineWidth = 4;
      g.beginPath();
      g.moveTo((N.thr[0] - p[0]) * pxm, -(N.thr[1] - p[1]) * pxm);
      g.lineTo((N.thr[0] + N.axis[0] * N.len - p[0]) * pxm, -(N.thr[1] + N.axis[1] * N.len - p[1]) * pxm);
      g.stroke();
      g.restore();
      g.fillStyle = white; g.font = `bold 16px ${DDI_FONT}`; g.textAlign = "left";
      g.fillText(`${st.nav.scale} NM`, cx + R * 0.72, cy + R * 0.95);
    }
    g.strokeStyle = white; g.fillStyle = white; g.lineWidth = 2;
    g.beginPath(); g.arc(cx, cy, R, 0, Math.PI * 2); g.stroke();
    g.font = `bold 17px ${DDI_FONT}`; g.textAlign = "center";
    for (let d = 0; d < 360; d += 5) {
      const a = (d - hdg) * D2R;
      const s = Math.sin(a), c = -Math.cos(a);
      const r1 = d % 10 === 0 ? R - 14 : R - 8;
      g.beginPath(); g.moveTo(cx + s * R, cy + c * R); g.lineTo(cx + s * r1, cy + c * r1); g.stroke();
      if (d % 30 === 0) {
        const lab = d === 0 ? "N" : d === 90 ? "E" : d === 180 ? "S" : d === 270 ? "W" : String(d / 10);
        g.save(); g.translate(cx + s * (R - 30), cy + c * (R - 30)); g.rotate(a); g.fillText(lab, 0, 0); g.restore();
      }
    }
    // lubber line and ownship
    g.beginPath(); g.moveTo(cx, cy - R - 4); g.lineTo(cx - 8, cy - R - 18); g.lineTo(cx + 8, cy - R - 18); g.closePath(); g.fill();
    g.fillText(String(Math.round(hdg)).padStart(3, "0"), cx, cy - R - 32);
    g.beginPath(); g.moveTo(cx, cy - 16); g.lineTo(cx, cy + 16); g.moveTo(cx - 14, cy - 2); g.lineTo(cx + 14, cy - 2); g.moveTo(cx - 6, cy + 13); g.lineTo(cx + 6, cy + 13); g.stroke();
    // TACAN station at KNHK (world origin): bearing and range
    const brg = ((Math.atan2(-p[0], -p[1]) / D2R) % 360 + 360) % 360;
    const rng = Math.hypot(p[0], p[1]) / 1852;
    const ba = (brg - hdg) * D2R;
    g.strokeStyle = colour ? "rgb(80,230,255)" : G;
    g.lineWidth = 3;
    g.beginPath(); g.moveTo(cx + Math.sin(ba) * (R - 40), cy - Math.cos(ba) * (R - 40)); g.lineTo(cx + Math.sin(ba) * (R + 2), cy - Math.cos(ba) * (R + 2)); g.stroke();
    g.beginPath(); g.moveTo(cx - Math.sin(ba) * (R - 40), cy + Math.cos(ba) * (R - 40)); g.lineTo(cx - Math.sin(ba) * (R - 2), cy + Math.cos(ba) * (R - 2)); g.stroke();
    // selected course arrow with deviation (dots: 4 deg each, radial to the station)
    const ca = (st.hsiCrs - hdg) * D2R;
    const radial = ((brg + 180) % 360);
    let dev = ((radial - st.hsiCrs + 540) % 360) - 180;
    if (Math.abs(dev) > 90) dev = -Math.sign(dev) * (180 - Math.abs(dev));
    let off = Math.max(-2.5, Math.min(2.5, -dev / 4)) * 22;
    // ILS: the course bar follows the localizer (full scale 2.5 deg = 2 dots)
    const il = ilsDev(st, p[0], p[1], p[2]);
    if (st.nav.ils && il.valid) off = Math.max(-2.5, Math.min(2.5, -il.loc / 1.25)) * 22;
    g.strokeStyle = colour ? "rgb(255,0,255)" : G; g.lineWidth = 3;
    g.save(); g.translate(cx, cy); g.rotate(ca);
    g.beginPath(); g.moveTo(0, -R + 20); g.lineTo(0, -60); g.moveTo(-8, -R + 34); g.lineTo(0, -R + 20); g.lineTo(8, -R + 34);
    g.moveTo(0, 60); g.lineTo(0, R - 20); g.stroke();
    g.beginPath(); g.moveTo(off, -55); g.lineTo(off, 55); g.stroke();
    g.fillStyle = white;
    for (const k of [-2, -1, 1, 2]) { g.beginPath(); g.arc(k * 22, 0, 3.5, 0, Math.PI * 2); g.fill(); }
    g.restore();
    g.fillStyle = white; g.textAlign = "left"; g.font = `bold 18px ${DDI_FONT}`;
    g.fillText(`CRS ${String(st.hsiCrs).padStart(3, "0")}`, 60, H - 60);
    g.fillText(st.nav.ils ? `ILS ${st.ufc.ilsCh}` : `TCN ${st.ufc.tcn}X`, 60, H - 84);
    g.textAlign = "right";
    g.fillText(`${rng.toFixed(1)} NM`, W - 60, H - 84);
    const gs = Math.hypot(...jet.velNED().slice(0, 2)) / KT;
    g.fillText(`GS ${Math.round(gs)}`, W - 60, H - 60);
    g.fillText(`${String(Math.round(brg)).padStart(3, "0")}°`, W - 60, 60);
  }

  private sms(st: PitState, jet: F18, W: number, H: number) {
    const g = this.g;
    g.font = `bold 18px ${DDI_FONT}`; g.textAlign = "center";
    g.fillText(st.masterArm ? "ARM" : "SAFE", W / 2, 50);
    g.fillText(st.masterMode, W / 2, 74);
    // planform outline with 9 stations
    g.beginPath();
    g.moveTo(W / 2, 110); g.lineTo(W / 2 + 30, 200); g.lineTo(W / 2 + 190, 290); g.lineTo(W / 2 + 190, 320); g.lineTo(W / 2 + 40, 320);
    g.lineTo(W / 2 + 60, 400); g.lineTo(W / 2 - 60, 400); g.lineTo(W / 2 - 40, 320); g.lineTo(W / 2 - 190, 320); g.lineTo(W / 2 - 190, 290); g.lineTo(W / 2 - 30, 200); g.closePath();
    g.stroke();
    const sta = [-190, -130, -75, -30, 0, 30, 75, 130, 190];
    sta.forEach((x, i) => {
      const load = (i === 0 || i === 8) && jet.stores.aim9 ? "9M" : i === 4 && jet.stores.tank ? "FUEL" : "";
      g.fillText(String(i + 1), W / 2 + x, 345);
      if (load) g.fillText(load, W / 2 + x, 372);
    });
    g.fillText("GUN 578", W / 2, 440);
  }

  private bit(W: number, H: number) {
    const g = this.g;
    g.font = `bold 17px ${DDI_FONT}`; g.textAlign = "left";
    g.fillText("BIT FAILURES", 80, 60);
    ["L DDI", "R DDI", "MPCD", "HUD", "UFC", "FCS-A", "FCS-B", "INS", "ADC", "RADAR", "L ENG", "R ENG"].forEach((s, i) => {
      g.fillText(s, 90, 100 + i * 28); g.fillText("GO", 300, 100 + i * 28);
    });
    void H; void W;
  }

  private chk(jet: F18, W: number, H: number) {
    const g = this.g, c = jet.ctl, a = jet.air;
    g.font = `bold 17px ${DDI_FONT}`; g.textAlign = "left";
    const landing = !a.wow;
    g.textAlign = "center"; g.fillText(landing ? "LANDING CHECKLIST" : "TAKEOFF CHECKLIST", W / 2, 60); g.textAlign = "left";
    const items: [string, boolean][] = landing
      ? [["GEAR DOWN", c.gearDown], ["FLAPS FULL", c.flaps === 2], ["HOOK AS RQD", true], ["SPD BRK IN", !c.speedbrake], ["BRAKES OFF", c.brakes === 0]]
      : [["CANOPY CLOSED", !c.canopy], ["FLAPS HALF", c.flaps === 1], ["TRIM SET", true], ["WINGS SPREAD", !c.wingFold], ["LAUNCH BAR UP", !c.launchBar], ["PROBE RETR", !c.probe]];
    items.forEach(([t, ok], i) => { g.fillText(t, 90, 110 + i * 34); g.fillText(ok ? "OK" : "--", 360, 110 + i * 34); });
    void H;
  }

  // ---------------------------------------------------------------- UFC windows, IFEI
  private ufcWin(t: string, W: number, H: number, align: CanvasTextAlign, on: boolean) {
    const g = this.g;
    if (!on) return;
    g.fillStyle = "rgb(110,255,110)";
    g.font = `bold ${Math.round(H * 0.78)}px ${MONO}`;
    g.textAlign = align; g.textBaseline = "middle";
    g.fillText(t, align === "left" ? 8 : align === "right" ? W - 8 : W / 2, H * 0.55);
  }

  private ifei(st: PitState, jet: F18, W: number, H: number) {
    const g = this.g, s = jet.surf, a = jet.air;
    g.fillStyle = "rgb(4,6,5)"; g.fillRect(0, 0, W, H);
    g.fillStyle = "rgb(235,240,225)";
    g.textBaseline = "middle";
    const rows: [string, (e: number) => string][] = [
      ["RPM", (e) => (s.rpm[e] * 100).toFixed(0)],
      ["TEMP", (e) => (300 + 480 * Math.pow(s.rpm[e], 3) + 220 * s.ab[e]).toFixed(0)],
      ["FF", (e) => String(Math.round(a.ff / 2 / 0.000126 / 100))],
      ["OIL", (e) => (s.rpm[e] > 0.5 ? 45 + 30 * s.rpm[e] : 18 * s.rpm[e]).toFixed(0)],
    ];
    rows.forEach(([lab, f], i) => {
      const y = 34 + i * 48;
      g.font = `bold 40px ${MONO}`;
      g.textAlign = "right"; g.fillText(f(0), 130, y);
      g.textAlign = "left"; g.fillText(f(1), 254, y);
      g.font = `bold 18px ${MONO}`; g.textAlign = "center"; g.fillText(lab, W / 2, y);
    });
    // nozzle position: two arc scales
    for (const e of [0, 1]) {
      const cx = e ? 290 : 94, cy = 262;
      g.strokeStyle = "rgb(235,240,225)"; g.lineWidth = 2;
      g.beginPath(); g.arc(cx, cy, 44, Math.PI, Math.PI * 1.5); g.stroke();
      const t = Math.PI + s.nozzle[e] * Math.PI / 2;
      g.lineWidth = 5; g.beginPath(); g.moveTo(cx, cy); g.lineTo(cx + Math.cos(t) * 40, cy + Math.sin(t) * 40); g.stroke();
    }
    g.font = `bold 18px ${MONO}`; g.textAlign = "center"; g.fillText("NOZ", W / 2, 240);
    const lb = jet.fuel / 0.4536;
    g.font = `bold 38px ${MONO}`; g.textAlign = "right";
    g.fillText(`${Math.round(lb / 10) * 10}T`, W - 14, 330);
    g.fillText(`${Math.round(lb / 10) * 10}I`, W - 14, 372);
    g.font = `bold 18px ${MONO}`; g.textAlign = "left";
    g.fillText(`BINGO ${st.bingo}`, 14, 372);   // FUEL / TIME are printed on the window frames (geometry)
    const t = st.ifei.et != null ? st.time - st.ifei.et : (new Date()).getHours() * 3600 + new Date().getMinutes() * 60 + new Date().getSeconds();
    const hh = Math.floor(t / 3600) % 24, mm = Math.floor(t / 60) % 60, ss = Math.floor(t) % 60;
    g.font = `bold 30px ${MONO}`; g.textAlign = "right";
    g.fillText(`${String(hh).padStart(2, "0")}:${String(mm).padStart(2, "0")}:${String(ss).padStart(2, "0")}`, W - 14, 428);
    g.font = `bold 18px ${MONO}`; g.textAlign = "left"; if (st.ifei.et != null) g.fillText("ET", 14, 428);
  }

  // ---------------------------------------------------------------- standby instruments (reflective faces)
  private dialFace(W: number) {
    const g = this.g;
    g.fillStyle = "rgb(16,16,17)"; g.fillRect(0, 0, W, W);
    g.strokeStyle = g.fillStyle = "rgb(225,225,220)";
    g.translate(W / 2, W / 2);
  }
  private needle(a: number, len: number, w = 5, col = "rgb(235,235,230)") {
    const g = this.g;
    g.save(); g.rotate(a);
    g.fillStyle = col;
    g.beginPath(); g.moveTo(-w / 2, 16); g.lineTo(w / 2, 16); g.lineTo(w * 0.3, -len); g.lineTo(0, -len - 8); g.lineTo(-w * 0.3, -len); g.closePath(); g.fill();
    g.restore();
    g.fillStyle = "rgb(40,40,42)"; g.beginPath(); g.arc(0, 0, 9, 0, Math.PI * 2); g.fill();
  }
  private stbyAsi(jet: F18, W: number, _H: number) {
    const g = this.g;
    this.dialFace(W);
    // non-linear scale: 60..850 kt over ~330 deg
    const ang = (kt: number) => (-165 + 330 * Math.sqrt(Math.max(0, kt - 50) / 800)) * D2R;
    g.font = `bold 20px ${MONO}`; g.textAlign = "center"; g.textBaseline = "middle"; g.lineWidth = 3;
    for (let kt = 60; kt <= 850; kt += kt < 200 ? 10 : kt < 400 ? 25 : 50) {
      const a = ang(kt), big = kt % 100 === 0;
      g.beginPath(); g.moveTo(Math.sin(a) * 112, -Math.cos(a) * 112); g.lineTo(Math.sin(a) * (big ? 92 : 100), -Math.cos(a) * (big ? 92 : 100)); g.stroke();
      if (big && (kt <= 400 || kt % 200 === 0)) g.fillText(String(kt / 10), Math.sin(a) * 72, -Math.cos(a) * 72);
    }
    g.font = `bold 14px ${MONO}`; g.fillText("KNOTS", 0, 34); g.fillText("x10", 0, 52);
    this.needle(ang(Math.max(50, jet.air.kcas / KT)), 104);
  }
  private stbyAlt(st: PitState, jet: F18, W: number, _H: number) {
    const g = this.g;
    this.dialFace(W);
    const ft = (jet.air.h + (st.baro - 29.92) * 1000 * FT) / FT;
    g.font = `bold 24px ${MONO}`; g.textAlign = "center"; g.textBaseline = "middle"; g.lineWidth = 3;
    for (let k = 0; k < 50; k++) {
      const a = k / 50 * Math.PI * 2, big = k % 5 === 0;
      g.beginPath(); g.moveTo(Math.sin(a) * 112, -Math.cos(a) * 112); g.lineTo(Math.sin(a) * (big ? 94 : 103), -Math.cos(a) * (big ? 94 : 103)); g.stroke();
      if (big) g.fillText(String(k / 5), Math.sin(a) * 76, -Math.cos(a) * 76);
    }
    // drum counter: thousands
    g.fillStyle = "rgb(0,0,0)"; g.fillRect(-46, 16, 92, 34);
    g.fillStyle = "rgb(235,235,230)"; g.font = `bold 26px ${MONO}`;
    g.fillText(String(Math.max(0, Math.floor(ft / 1000))).padStart(2, "0") + "000".slice(0, 0), 0, 34);
    g.font = `bold 13px ${MONO}`; g.fillText(`${st.baro.toFixed(2)}`, 0, -40);
    this.needle(((ft % 1000) + 1000) % 1000 / 1000 * Math.PI * 2, 104);
  }
  private stbyVsi(jet: F18, W: number, _H: number) {
    const g = this.g;
    this.dialFace(W);
    const fpm = jet.air.vs / FT * 60;
    // 0 at 9 o'clock, +-6000 fpm over +-170 deg, compressed above 1000
    const ang = (v: number) => (-90 + Math.sign(v) * 170 * Math.min(1, Math.sqrt(Math.abs(v) / 6000))) * D2R;
    g.font = `bold 20px ${MONO}`; g.textAlign = "center"; g.textBaseline = "middle"; g.lineWidth = 3;
    for (const v of [-6, -4, -2, -1, -0.5, 0, 0.5, 1, 2, 4, 6]) {
      const a = ang(v * 1000);
      g.beginPath(); g.moveTo(Math.sin(a) * 112, -Math.cos(a) * 112); g.lineTo(Math.sin(a) * 94, -Math.cos(a) * 94); g.stroke();
      if (Number.isInteger(v)) g.fillText(String(Math.abs(v)), Math.sin(a) * 74, -Math.cos(a) * 74);
    }
    g.font = `bold 13px ${MONO}`; g.fillText("VERT SPEED", 10, 40); g.fillText("x1000", 10, 56);
    this.needle(ang(fpm), 104);
  }
  /** standby attitude: grey sky / black ground ball with pitch lines, fixed orange aircraft symbol */
  private stbyAtt(jet: F18, W: number, _H: number) {
    const g = this.g, e = jet.euler();
    g.fillStyle = "rgb(10,10,10)"; g.fillRect(0, 0, W, W);
    g.translate(W / 2, W / 2);
    g.save();
    g.beginPath(); g.arc(0, 0, 118, 0, Math.PI * 2); g.clip();
    g.rotate(-e.phi);
    const ppd = 3.2, y0 = e.theta / D2R * ppd;
    g.fillStyle = "rgb(190,192,195)"; g.fillRect(-300, -600 + y0, 600, 600);
    g.fillStyle = "rgb(22,22,24)"; g.fillRect(-300, y0, 600, 600);
    g.strokeStyle = "rgb(250,250,250)"; g.lineWidth = 3;
    g.beginPath(); g.moveTo(-200, y0); g.lineTo(200, y0); g.stroke();
    g.lineWidth = 2; g.font = `bold 14px ${MONO}`; g.textAlign = "left"; g.textBaseline = "middle";
    for (let p = -60; p <= 60; p += 10) {
      if (!p) continue;
      const y = y0 - p * ppd;
      g.strokeStyle = g.fillStyle = p > 0 ? "rgb(30,30,30)" : "rgb(240,240,240)";
      g.beginPath(); g.moveTo(-28, y); g.lineTo(28, y); g.stroke();
      g.fillText(String(Math.abs(p)), 32, y);
    }
    g.restore();
    // bank scale and pointer
    g.strokeStyle = "rgb(240,240,240)"; g.lineWidth = 3;
    for (const b of [-60, -30, -20, -10, 0, 10, 20, 30, 60]) { const a = b * D2R; g.beginPath(); g.moveTo(Math.sin(a) * 118, -Math.cos(a) * 118); g.lineTo(Math.sin(a) * 104, -Math.cos(a) * 104); g.stroke(); }
    g.save(); g.rotate(-e.phi); g.fillStyle = "rgb(240,240,240)";
    g.beginPath(); g.moveTo(0, -102); g.lineTo(-8, -88); g.lineTo(8, -88); g.closePath(); g.fill(); g.restore();
    g.strokeStyle = "rgb(255,150,20)"; g.lineWidth = 6;
    g.beginPath(); g.moveTo(-70, 0); g.lineTo(-22, 0); g.lineTo(-12, 10); g.moveTo(70, 0); g.lineTo(22, 0); g.lineTo(12, 10); g.stroke();
    g.fillStyle = "rgb(255,150,20)"; g.beginPath(); g.arc(0, 0, 4, 0, Math.PI * 2); g.fill();
  }

  // ---------------------------------------------------------------- HUD (angular canvas)
  drawHud(st: PitState, jet: F18) {
    // drawn in 512 units; angles and sizes measured on usn_hud_on_cat (27.4 px per degree from its pitch ladder)
    const g = this.h, a = jet.air, S = 512, K = HUD_PX / S;
    g.setTransform(K, 0, 0, K, 0, 0);
    g.clearRect(0, 0, S, S);
    g.fillStyle = "#000"; g.fillRect(0, 0, S, S);
    const ppd = S / HUD_SPAN;
    // body (FRD) direction -> HUD pixel
    const px = (b: number[]): [number, number] | null => {
      if (b[0] <= 0.05) return null;
      const az = Math.atan2(b[1], b[0]) / D2R, el = Math.atan2(-b[2], Math.hypot(b[0], b[1])) / D2R;
      return [S / 2 + az * ppd, S / 2 - (el - HUD_EL0) * ppd];
    };
    // NED -> body
    const [w, x, y, z] = jet.quat();
    const R = [
      [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
      [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
      [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ];
    const toBody = (n: number[]) => [0, 1, 2].map((c) => R[0][c] * n[0] + R[1][c] * n[1] + R[2][c] * n[2]);
    const green = "rgb(120,255,140)";
    g.strokeStyle = green; g.fillStyle = green; g.lineWidth = 1.7; g.lineCap = "round";
    g.font = `bold 13px ${DDI_FONT}`; g.textBaseline = "middle";
    const e = jet.euler();
    const vb = jet.vel;
    const vv = px(a.V > 5 ? vb : [1, 0, 0]);
    // pitch ladder about the velocity-vector heading
    const vN = jet.velNED();
    const psi = a.V > 5 ? Math.atan2(vN[1], vN[0]) : e.psi;
    for (let p = -90; p <= 90; p += 5) {
      const el = p * D2R;
      const dir = (dpsi: number) => toBody([Math.cos(el) * Math.cos(psi + dpsi), Math.cos(el) * Math.sin(psi + dpsi), -Math.sin(el)]);
      const c = px(dir(0));
      if (!c || c[1] < -60 || c[1] > S + 60) continue;
      const sc = 1 / Math.max(Math.cos(el), 0.25);
      const span = (p === 0 ? 6.3 : 2.8) * D2R * sc, gap = (p === 0 ? 0.7 : 1.2) * D2R * sc;
      const L1 = px(dir(-span)), L2 = px(dir(-gap)), R1 = px(dir(gap)), R2 = px(dir(span));
      if (!L1 || !L2 || !R1 || !R2) continue;
      g.setLineDash(p < 0 ? [7, 5] : []);
      g.beginPath(); g.moveTo(...L1); g.lineTo(...L2); g.moveTo(...R1); g.lineTo(...R2); g.stroke();
      g.setLineDash([]);
      if (p === 0) {
        // horizon line: outer ends turned down (NPS 1989 thesis fig. 2 / 12, usn_hud_on_cat)
        const ux = R2[0] - L1[0], uy = R2[1] - L1[1], ul = Math.hypot(ux, uy) || 1;
        const nx = -uy / ul * 10, ny = ux / ul * 10;
        g.beginPath(); g.moveTo(...L1); g.lineTo(L1[0] + nx, L1[1] + ny); g.moveTo(...R2); g.lineTo(R2[0] + nx, R2[1] + ny); g.stroke();
      }
      if (p !== 0) {
        const ux = R2[0] - R1[0], uy = R2[1] - R1[1], ul = Math.hypot(ux, uy) || 1;
        // Hornet ladder: ticks toward the horizon, bent lines below it
        const nx = -uy / ul * 9 * Math.sign(p), ny = ux / ul * 9 * Math.sign(p);
        g.beginPath(); g.moveTo(...L1); g.lineTo(L1[0] + nx, L1[1] + ny); g.moveTo(...R2); g.lineTo(R2[0] + nx, R2[1] + ny); g.stroke();
        g.textAlign = "left"; g.fillText(String(Math.abs(p)), R2[0] + 6, R2[1]);
        g.textAlign = "right"; g.fillText(String(Math.abs(p)), L1[0] - 6, L1[1]);
      }
    }
    // velocity vector
    if (vv) {
      const r = 6.5;
      g.beginPath(); g.arc(vv[0], vv[1], r, 0, Math.PI * 2);
      g.moveTo(vv[0] - r, vv[1]); g.lineTo(vv[0] - r * 2.5, vv[1]); g.moveTo(vv[0] + r, vv[1]); g.lineTo(vv[0] + r * 2.5, vv[1]);
      g.moveTo(vv[0], vv[1] - r); g.lineTo(vv[0], vv[1] - r * 2); g.stroke();
      // AoA E-bracket with the gear down: on-speed 8.1 deg centred on the VV
      if (jet.ctl.gearDown && !a.wow) {
        const dy = (a.alpha / D2R - 8.1) * ppd;
        const bx = vv[0] - r * 4.2, by = vv[1] + dy, hb = 1.0 * ppd;
        g.beginPath(); g.moveTo(bx + 8, by - hb); g.lineTo(bx, by - hb); g.lineTo(bx, by + hb); g.lineTo(bx + 8, by + hb); g.moveTo(bx, by); g.lineTo(bx + 6, by); g.stroke();
      }
    }
    // waterline (boresight)
    const wl = px([1, 0, 0])!;
    g.beginPath();
    g.moveTo(wl[0] - 24, wl[1]); g.lineTo(wl[0] - 12, wl[1]); g.lineTo(wl[0] - 6, wl[1] + 8); g.lineTo(wl[0], wl[1]);
    g.lineTo(wl[0] + 6, wl[1] + 8); g.lineTo(wl[0] + 12, wl[1]); g.lineTo(wl[0] + 24, wl[1]); g.stroke();
    // fixed data, positioned in HUD degrees
    const P = (az: number, el: number): [number, number] => [S / 2 + az * ppd, S / 2 - (el - HUD_EL0) * ppd];
    const box = (az: number, el: number, t: string, al: CanvasTextAlign) => {
      const [x0, y0] = P(az, el);
      g.font = `bold 14.5px ${DDI_FONT}`; g.textAlign = al;
      const tw = g.measureText(t).width;
      const bx = al === "right" ? x0 - tw - 4 : x0 - 4;
      g.strokeRect(bx, y0 - 10, tw + 8, 20);
      g.fillText(t, x0, y0 + 1);
    };
    box(-3.9, -0.8, String(Math.round(a.kcas / KT)), "right");
    const alt = a.agl < 5000 * FT && a.agl > 0 ? `${Math.round(a.agl / FT / 10) * 10}R` : `${Math.round(a.h / FT / 10) * 10}`;
    box(3.4, -0.8, alt, "left");
    g.font = `bold 13px ${DDI_FONT}`;
    g.textAlign = "right";
    const [lx, ly] = P(-3.5, -3.6);
    g.fillText(`α ${(a.alpha / D2R).toFixed(1)}`, lx, ly);
    g.fillText(`M ${a.mach.toFixed(2)}`, lx, ly + 16);
    g.fillText(`G ${a.nz.toFixed(1)}`, lx, ly + 32);
    g.textAlign = "left";
    const [rx, ry] = P(3.4, -2.6);
    g.fillText(`${Math.round(a.vs / FT * 60 / 10) * 10}`, rx, ry);
    g.fillText(st.masterMode === "NAV" ? "NAV" : st.masterMode === "AA" ? "A/A" : "A/G", rx, ry + 16);
    if (st.ufc.ap) g.fillText(`A/P ${st.ufc.ap}`, rx, ry + 32);
    // heading tape across the top
    const hdg = ((e.psi / D2R) % 360 + 360) % 360;
    const [tx, ty] = P(0, 1.9);   // just above the airspeed / altitude boxes (thesis fig. 2; usn_hud_on_cat ~3 deg over the waterline)
    const half = 4 * ppd;
    g.textAlign = "center";
    for (let d = Math.floor(hdg - 15); d <= hdg + 15; d++) {
      const xx = tx + (d - hdg) / 15 * half;
      if (Math.abs(xx - tx) > half) continue;
      if (d % 5 === 0) { g.beginPath(); g.moveTo(xx, ty); g.lineTo(xx, ty + (d % 10 === 0 ? 10 : 5)); g.stroke(); }
      if (d % 10 === 0) g.fillText(String(((d % 360) + 360) % 360).padStart(3, "0"), xx, ty - 10);   // three digits (usn_hud_on_cat: 260 270 280)
    }
    // heading pointer: open caret under the tape centre (thesis fig. 2)
    g.beginPath(); g.moveTo(tx - 6, ty + 23); g.lineTo(tx, ty + 14); g.lineTo(tx + 6, ty + 23); g.stroke();
    // TACAN steering: caret on the heading tape at the bearing to the station, range bottom right
    {
      const p = jet.enu();
      const brg = ((Math.atan2(-p[0], -p[1]) / D2R) % 360 + 360) % 360;
      let db = ((brg - hdg + 540) % 360) - 180;
      db = Math.max(-15, Math.min(15, db));
      const xx = tx + db / 15 * half;
      g.beginPath(); g.moveTo(xx, ty - 24); g.lineTo(xx - 5, ty - 32); g.lineTo(xx + 5, ty - 32); g.closePath(); g.fill();
      const [qx, qy] = P(3.2, -6.6);
      g.textAlign = "left"; g.font = `bold 13px ${DDI_FONT}`;
      g.fillText(`${(Math.hypot(p[0], p[1]) / 1852).toFixed(1)} T`, qx, qy);
      // ILS needles: localizer (vertical) and glide slope (horizontal) about the waterline, +-3 HUD deg full scale
      if (st.nav.ils) {
        const il = ilsDev(st, p[0], p[1], p[2]);
        if (il.valid) {
          const lx = wl[0] + Math.max(-1, Math.min(1, -il.loc / 2.5)) * 3 * ppd;
          const gy = wl[1] + Math.max(-1, Math.min(1, il.gs / 0.7)) * 3 * ppd;
          g.lineWidth = 2;
          g.beginPath(); g.moveTo(lx, wl[1] - 3.2 * ppd); g.lineTo(lx, wl[1] + 3.2 * ppd); g.moveTo(wl[0] - 3.2 * ppd, gy); g.lineTo(wl[0] + 3.2 * ppd, gy); g.stroke();
          g.lineWidth = 1.7;
        }
      }
    }
    // bank scale (bottom)
    const [bx, by] = P(0, -6.7);
    const r0 = 2.6 * ppd;
    for (const t of [-45, -30, -20, -10, 0, 10, 20, 30, 45]) {
      const an = t * D2R;
      g.beginPath(); g.moveTo(bx + Math.sin(an) * r0, by + Math.cos(an) * r0 - r0); g.lineTo(bx + Math.sin(an) * (r0 + 8), by + Math.cos(an) * (r0 + 8) - r0); g.stroke();
    }
    const ba = -e.phi;
    g.beginPath();
    g.moveTo(bx + Math.sin(ba) * (r0 - 3), by + Math.cos(ba) * (r0 - 3) - r0);
    g.lineTo(bx + Math.sin(ba) * (r0 - 13) - 5 * Math.cos(ba), by + Math.cos(ba) * (r0 - 13) - r0 + 5 * Math.sin(ba));
    g.lineTo(bx + Math.sin(ba) * (r0 - 13) + 5 * Math.cos(ba), by + Math.cos(ba) * (r0 - 13) - r0 - 5 * Math.sin(ba));
    g.closePath(); g.stroke();
    // advisories
    const cs = cautions(jet);
    g.textAlign = "center"; g.font = `bold 14px ${DDI_FONT}`;
    const [cx, cy] = P(0, -5.0);
    if (cs.length) g.fillText(cs[0], cx, cy);
    if (jet.ctl.throttle > 0.75) g.fillText("AB", cx, cy + 22);
  }
}
