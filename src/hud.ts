// HUD: Hornet-style conformal symbology in the cockpit view (velocity vector, pitch ladder, heading tape,
// airspeed/altitude boxes, AoA/Mach/G, E-bracket in PA), clipped to the ~20 deg HUD field of view. External
// views get a compact data block. Drawn on a 2D canvas over the WebGPU canvas.
import type { Camera, V3 } from "./camera";
import type { F18 } from "./sim/f18";
import { D2R, KT } from "./sim/f18_data";

const FT = 0.3048;
const GREEN = "rgba(120, 255, 150, 0.95)";

export class Hud {
  private c: HTMLCanvasElement;
  private g: CanvasRenderingContext2D;
  help = true;
  /** short-lived centre message (weather / sound changes) */
  private msg = ""; private msgUntil = 0;
  toast(m: string) { this.msg = m; this.msgUntil = performance.now() + 2500; }
  /** extra help line describing the current wind, turbulence and sound settings */
  status = "";
  private gMax = 1;
  constructor(private under: HTMLCanvasElement) {
    this.c = document.createElement("canvas");
    Object.assign(this.c.style, { position: "fixed", inset: "0", width: "100vw", height: "100vh", pointerEvents: "none" });
    document.body.appendChild(this.c);
    this.g = this.c.getContext("2d")!;
  }

  draw(j: F18, cam: Camera, mode: string, paused: boolean) {
    const dpr = window.devicePixelRatio || 1;
    const W = Math.floor(this.under.clientWidth * dpr), H = Math.floor(this.under.clientHeight * dpr);
    if (this.c.width !== W || this.c.height !== H) { this.c.width = W; this.c.height = H; }
    const g = this.g;
    g.clearRect(0, 0, W, H);
    const a = j.air;
    this.gMax = Math.max(this.gMax, a.nz);
    if (mode === "cockpit") this.hud(j, cam, W, H, dpr);
    else if (mode !== "pit") this.block(j, W, H, dpr);   // "pit": the 3D cockpit draws its own HUD
    if (j.crashed || paused) {
      g.font = `${20 * dpr}px ui-monospace, Menlo, monospace`;
      g.textAlign = "center";
      g.fillStyle = j.crashed ? "rgba(255,120,100,0.95)" : "rgba(255,255,255,0.9)";
      g.fillText(j.crashed ? `CRASHED: ${j.crashed}  (R to restart)` : "PAUSED (P)", W / 2, H * 0.3);
    }
    if (this.msg && performance.now() < this.msgUntil) {
      g.font = `${15 * dpr}px ui-monospace, Menlo, monospace`;
      g.textAlign = "center";
      g.fillStyle = "rgba(255,255,255,0.92)";
      g.fillText(this.msg, W / 2, H * 0.12);
    }
    if (this.help) {
      g.font = `${11 * dpr}px ui-monospace, Menlo, monospace`;
      g.textAlign = "right";
      g.fillStyle = "rgba(230,235,240,0.8)";
      const lines = ["W/S pitch  A/D roll  ←/→ rudder", "↑/↓ throttle (↑ again at MIL = AB)", "G gear  F flaps  V speedbrake  B brakes  H hook",
        "K canopy  J wing fold  L probe  N launch bar",
        "C camera  drag look/orbit  wheel zoom", "Y wind  U turbulence  X humidity  M sound", "R restart  P pause  O smooth / full size  T hide help"];
      if (this.status) lines.push(this.status);
      lines.forEach((l, k) => g.fillText(l, W - 12 * dpr, H - (lines.length - k) * 15 * dpr - 8 * dpr));
    }
  }

  /** compact readout for external views */
  private block(j: F18, W: number, H: number, dpr: number) {
    const g = this.g, a = j.air, c = j.ctl;
    const e = j.euler();
    const thr = c.throttle <= 0.75 ? `${Math.round(c.throttle / 0.75 * 100)}%` : `AB ${Math.round((c.throttle - 0.75) / 0.25 * 100)}%`;
    const rows = [
      `${a.kcas.toFixed(0).padStart(4)} KCAS   M ${a.mach.toFixed(2)}`,
      `${(a.h / FT).toFixed(0).padStart(6)} ft   ${(a.vs / FT * 60).toFixed(0).padStart(6)} fpm`,
      `AoA ${(a.alpha / D2R).toFixed(1).padStart(5)}   G ${a.nz.toFixed(1)}`,
      `HDG ${(((e.psi / D2R) + 360) % 360).toFixed(0).padStart(3)}   ${a.mode}`,
      `THR ${thr.padEnd(7)} RPM ${(j.surf.rpm[0] * 100).toFixed(0)}%`,
      `FUEL ${(j.fuel / 0.4536).toFixed(0)} lb`,
      `GEAR ${j.surf.gear > 0.99 ? "DOWN" : j.surf.gear < 0.01 ? "UP" : "TRANSIT"}  FLAPS ${["AUTO", "HALF", "FULL"][c.flaps]}${c.speedbrake ? "  SPD BRK" : ""}${c.brakes ? "  BRAKES" : ""}${c.hook ? "  HOOK" : ""}`,
    ];
    g.font = `${12 * dpr}px ui-monospace, Menlo, monospace`;
    g.textAlign = "left";
    const x = 12 * dpr, y0 = H - (rows.length * 16 + 14) * dpr;
    g.fillStyle = "rgba(10,12,16,0.55)";
    g.fillRect(x - 6 * dpr, y0 - 14 * dpr, 300 * dpr, (rows.length * 16 + 10) * dpr);
    g.fillStyle = "rgba(225,240,230,0.95)";
    rows.forEach((r, k) => g.fillText(r, x, y0 + k * 16 * dpr));
  }

  /** conformal HUD */
  private hud(j: F18, cam: Camera, W: number, H: number, dpr: number) {
    const g = this.g, a = j.air;
    const vp = cam.viewProj();
    const proj = (d: V3): [number, number] | null => {
      const x = d[0] * 1000, y = d[1] * 1000, z = d[2] * 1000;
      const cx = vp[0] * x + vp[4] * y + vp[8] * z + vp[12], cy = vp[1] * x + vp[5] * y + vp[9] * z + vp[13], cw = vp[3] * x + vp[7] * y + vp[11] * z + vp[15];
      if (cw <= 1e-6) return null;
      return [(cx / cw * 0.5 + 0.5) * W, (0.5 - cy / cw * 0.5) * H];
    };
    const b2e = (v: V3): V3 => { const n = j.bodyToNED(v); return [n[1], n[0], -n[2]]; };
    const bore = proj(b2e([1, 0, 0]));
    if (!bore) return;
    // HUD field: ~20 deg circle around the boresight
    const edge = proj(b2e([Math.cos(10.5 * D2R), 0, -Math.sin(10.5 * D2R)]));
    const R = edge ? Math.hypot(edge[0] - bore[0], edge[1] - bore[1]) : H * 0.3;
    const pxPerDeg = R / 10.5;
    g.save();
    g.beginPath();
    g.arc(bore[0], bore[1] + R * 0.15, R * 1.05, 0, Math.PI * 2);
    g.clip();
    g.strokeStyle = GREEN; g.fillStyle = GREEN;
    g.lineWidth = 1.5 * dpr;
    g.shadowColor = "rgba(120,255,150,0.6)"; g.shadowBlur = 4 * dpr;
    g.font = `${12 * dpr}px ui-monospace, Menlo, monospace`;
    const e = j.euler();
    // velocity vector
    const vN = j.velNED();
    const vv = proj([vN[1], vN[0], -vN[2]].map((x) => x / Math.max(a.V, 1)) as V3);
    // pitch ladder (conformal about the velocity vector heading)
    const psi = Math.atan2(vN[1], vN[0]);
    for (let p = -85; p <= 85; p += 5) {
      const el = p * D2R;
      const dir = (dpsi: number): V3 => [Math.sin(psi + dpsi) * Math.cos(el), Math.cos(psi + dpsi) * Math.cos(el), Math.sin(el)];
      const c0 = proj(dir(0));
      if (!c0 || Math.hypot(c0[0] - bore[0], c0[1] - bore[1]) > R * 1.4) continue;
      const span = (p === 0 ? 9 : 4.2) * D2R / Math.max(Math.cos(el), 0.2);
      const gapA = 1.4 * D2R / Math.max(Math.cos(el), 0.2);
      const L1 = proj(dir(-span)), L2 = proj(dir(-gapA)), R1 = proj(dir(gapA)), R2 = proj(dir(span));
      if (!L1 || !L2 || !R1 || !R2) continue;
      g.setLineDash(p < 0 ? [5 * dpr, 4 * dpr] : []);
      g.beginPath(); g.moveTo(...L1); g.lineTo(...L2); g.moveTo(...R1); g.lineTo(...R2); g.stroke();
      if (p !== 0) {
        // end ticks toward the horizon
        const ux = (R2[0] - R1[0]), uy = (R2[1] - R1[1]), ul = Math.hypot(ux, uy) || 1;
        const nx = -uy / ul * 7 * dpr * Math.sign(p), ny = ux / ul * 7 * dpr * Math.sign(p);
        g.setLineDash([]);
        g.beginPath(); g.moveTo(...L1); g.lineTo(L1[0] + nx, L1[1] + ny); g.moveTo(...R2); g.lineTo(R2[0] + nx, R2[1] + ny); g.stroke();
        g.textAlign = "left"; g.fillText(`${Math.abs(p)}`, R2[0] + 6 * dpr, R2[1] + 4 * dpr);
      }
    }
    g.setLineDash([]);
    if (vv) {
      const r = 6 * dpr;
      g.beginPath(); g.arc(vv[0], vv[1], r, 0, Math.PI * 2);
      g.moveTo(vv[0] - r, vv[1]); g.lineTo(vv[0] - r * 2.6, vv[1]);
      g.moveTo(vv[0] + r, vv[1]); g.lineTo(vv[0] + r * 2.6, vv[1]);
      g.moveTo(vv[0], vv[1] - r); g.lineTo(vv[0], vv[1] - r * 2.0);
      g.stroke();
      // E-bracket (AoA) in PA: centred when on-speed (8.1 deg)
      if (a.mode !== "UA" && j.ctl.gearDown) {
        const ob = proj(b2e([Math.cos(8.1 * D2R), 0, Math.sin(8.1 * D2R)]));
        if (ob) {
          const x = vv[0] - r * 3.6, y = ob[1] - bore[1] + bore[1] - (ob[1] - vv[1]) * 0 ;
          const s = 1.2 * pxPerDeg;
          g.beginPath(); g.moveTo(x + 6 * dpr, ob[1] - s); g.lineTo(x, ob[1] - s); g.lineTo(x, ob[1] + s); g.lineTo(x + 6 * dpr, ob[1] + s);
          g.moveTo(x, ob[1]); g.lineTo(x + 5 * dpr, ob[1]); g.stroke();
          void y;
        }
      }
    }
    // waterline (boresight) symbol
    g.beginPath();
    const w = 8 * dpr;
    g.moveTo(bore[0] - 3 * w, bore[1]); g.lineTo(bore[0] - 1.5 * w, bore[1]); g.lineTo(bore[0] - 0.75 * w, bore[1] + w);
    g.lineTo(bore[0], bore[1]); g.lineTo(bore[0] + 0.75 * w, bore[1] + w); g.lineTo(bore[0] + 1.5 * w, bore[1]); g.lineTo(bore[0] + 3 * w, bore[1]);
    g.stroke();
    g.restore();

    // fixed-position HUD data (relative to the HUD frame centre)
    g.save();
    g.strokeStyle = GREEN; g.fillStyle = GREEN; g.lineWidth = 1.5 * dpr;
    g.shadowColor = "rgba(120,255,150,0.6)"; g.shadowBlur = 4 * dpr;
    const cx = bore[0], cy = bore[1] + R * 0.1;
    g.font = `${14 * dpr}px ui-monospace, Menlo, monospace`;
    // airspeed box (left) and altitude box (right)
    const box = (x: number, y: number, txt: string, align: CanvasTextAlign) => {
      g.textAlign = align;
      const tw = g.measureText(txt).width;
      const bx = align === "right" ? x - tw - 6 * dpr : x - 6 * dpr;
      g.strokeRect(bx, y - 15 * dpr, tw + 12 * dpr, 21 * dpr);
      g.fillText(txt, x, y);
    };
    box(cx - R * 0.55, cy - R * 0.35, `${a.kcas.toFixed(0)}`, "right");
    const alt = a.agl < 1500 && a.agl > 0 ? `${Math.round(a.agl / FT / 10) * 10}R` : `${Math.round(a.h / FT / 10) * 10}`;
    box(cx + R * 0.55, cy - R * 0.35, alt, "left");
    g.font = `${12 * dpr}px ui-monospace, Menlo, monospace`;
    g.textAlign = "left";
    g.fillText(`${Math.round(a.vs / FT * 60 / 10) * 10}`, cx + R * 0.55, cy - R * 0.55);
    g.textAlign = "right";
    const ry = cy - R * 0.1;
    g.fillText(`α ${(a.alpha / D2R).toFixed(1)}`, cx - R * 0.55, ry);
    g.fillText(`M ${a.mach.toFixed(2)}`, cx - R * 0.55, ry + 16 * dpr);
    g.fillText(`G ${a.nz.toFixed(1)}`, cx - R * 0.55, ry + 32 * dpr);
    g.fillText(`${this.gMax.toFixed(1)}`, cx - R * 0.55, ry + 48 * dpr);
    // heading tape
    const hdg = ((e.psi / D2R) % 360 + 360) % 360;
    const ty = cy - R * 0.82, half = R * 0.45;
    g.textAlign = "center";
    for (let d = Math.floor(hdg - 15); d <= hdg + 15; d++) {
      const x = cx + (d - hdg) / 15 * half;
      if (d % 5 === 0) { g.beginPath(); g.moveTo(x, ty); g.lineTo(x, ty + (d % 10 === 0 ? 8 : 4) * dpr); g.stroke(); }
      if (d % 10 === 0) g.fillText(String(((d % 360) + 360) % 360 / 10).padStart(2, "0"), x, ty - 4 * dpr);
    }
    g.beginPath(); g.moveTo(cx, ty + 10 * dpr); g.lineTo(cx - 4 * dpr, ty + 16 * dpr); g.lineTo(cx + 4 * dpr, ty + 16 * dpr); g.closePath(); g.stroke();
    // bank scale
    const by = cy + R * 0.75;
    for (const t of [-45, -30, -20, -10, 0, 10, 20, 30, 45]) {
      const an = t * D2R;
      const r0 = R * 0.28;
      g.beginPath(); g.moveTo(cx + Math.sin(an) * r0, by + Math.cos(an) * r0 - r0); g.lineTo(cx + Math.sin(an) * (r0 + 6 * dpr), by + Math.cos(an) * (r0 + 6 * dpr) - r0); g.stroke();
    }
    const ba = -e.phi;
    const r0 = R * 0.28;
    g.beginPath(); g.moveTo(cx + Math.sin(ba) * (r0 - 2 * dpr), by + Math.cos(ba) * (r0 - 2 * dpr) - r0);
    g.lineTo(cx + Math.sin(ba) * (r0 - 10 * dpr) - 4 * dpr * Math.cos(ba), by + Math.cos(ba) * (r0 - 10 * dpr) - r0 + 4 * dpr * Math.sin(ba));
    g.lineTo(cx + Math.sin(ba) * (r0 - 10 * dpr) + 4 * dpr * Math.cos(ba), by + Math.cos(ba) * (r0 - 10 * dpr) - r0 - 4 * dpr * Math.sin(ba));
    g.closePath(); g.stroke();
    // status line
    g.textAlign = "center";
    const st = [j.ctl.gearDown ? "" : "", j.ctl.throttle > 0.75 ? "AB" : "", j.ctl.speedbrake ? "SPD BRK" : "", a.mode === "PA" ? "PA" : ""].filter(Boolean).join("  ");
    g.fillText(st, cx, cy + R * 0.5);
    g.restore();
    void KT;
  }
}
