// Cockpit state and what each control does. Pure logic (no rendering): displays.ts draws from this,
// cockpit.ts animates controls from it, and control presses come in through press().
import type { F18 } from "../sim/f18.ts";

export type Page = "MENU" | "ENG" | "FUEL" | "FCS" | "ADI" | "HSI" | "SMS" | "BIT" | "CHK" | "OFF";
export interface DisplayState { page: Page; menu: "TAC" | "SUPT"; mode: number; bright: number; cont: number }

export interface PitState {
  disp: Record<"LDDI" | "RDDI" | "MPCD", DisplayState>;
  ufc: { sp: string; fn: string; opts: string[]; sel: boolean[]; comm: [number, number]; on: boolean; bright: number; spErr: number; ilsCh: number; tcn: number; ap: string };
  masterArm: boolean;
  masterMode: "NAV" | "AA" | "AG";
  masterCaution: boolean;
  cautionAck: Set<string>;
  hud: { sym: number; mode: number; blk: number };
  baro: number;           // standby altimeter setting, inHg
  ifei: { et: number | null; zone: boolean };
  lights: { inst: number; console: number; flood: number; mode: number; test: boolean };
  /** generic switch positions (index into ControlDef.positions) and knob angles (0..1) */
  sw: Record<string, number>;
  knob: Record<string, number>;
  /** time each pushbutton was last pressed (for the push animation) */
  pushT: Record<string, number>;
  /** and which way (spring-centred switches) */
  pushDir: Record<string, number>;
  bingo: number;          // lb
  time: number;
  hsiCrs: number;         // selected course (deg)
  /** navigation: runway for the ILS (world ENU metres from KNHK), TACAN at the origin; ILS / map on-off */
  nav: { thr: [number, number]; axis: [number, number]; len: number; elev: number; ils: boolean; map: boolean; scale: number };
}

export function newState(): PitState {
  const d = (page: Page): DisplayState => ({ page, menu: "SUPT", mode: 2, bright: 0.8, cont: 0.5 });
  return {
    disp: { LDDI: d("ENG"), RDDI: d("FCS"), MPCD: d("HSI") },
    ufc: { sp: "", fn: "", opts: ["", "", "", "", ""], sel: [false, false, false, false, false], comm: [1, 2], on: true, bright: 0.8, spErr: 0, ilsCh: 1, tcn: 79, ap: "" },
    masterArm: false, masterMode: "NAV", masterCaution: false, cautionAck: new Set(),
    hud: { sym: 0.8, mode: 0, blk: 0 },
    baro: 29.92,
    ifei: { et: null, zone: false },
    lights: { inst: 0.0, console: 0.0, flood: 0.0, mode: 2, test: false },
    sw: { MASTER_ARM: 1, FLAPS: 0, LBAR: 1, WINGFOLD: 2, PROBE: 1, PROBE2: 1, CANOPY: 2, "HUD.MODE": 0, SPIN: 1, "LT.MODE": 2, "LT.TEST": 1,
      "ELEC.LGEN": 0, "ELEC.RGEN": 0, "ELEC.BATT": 0, APU: 1, CRANK: 1, "FCS.GAIN": 1, "FCS.RESET": 1, "FUEL.INTR": 1, "FUEL.DUMP": 1, "FUEL.EXT": 1,
      "COMM.IFF": 0, "COMM.CRYPTO": 1, "EXT.STROBE": 1, "ECS.PRESS": 0, "SNSR.FLIR": 1,
      "FUEL.EXT2": 1, "GPWR.1": 1, "GPWR.2": 1, "GPWR.3": 1, "GPWR.4": 1, "GPWR.EXT": 1, ADF: 1, ANTISKID: 0, "ECS.MODE2": 0, "HUD.ATT": 1, "HUD.REJ": 0, "VREC.MODE": 1 },
    knob: { "LDDI.MODE": 2, "RDDI.MODE": 2, "MPCD.MODE": 2, "LDDI.BRT": 0.8, "RDDI.BRT": 0.8, "MPCD.BRT": 0.8, "UFC.BRT": 0.8, "HUD.SYM": 0.8, "LT.INST": 0, "LT.CONSOLE": 0, "LT.FLOOD": 0,
      "SNSR.RADAR": 1, "SNSR.INS": 1, "EXT.POS": 0, "EXT.FORM": 0, "ECS.TEMP": 1, "ECS.DEFOG": 0, "KY.MODE": 1, "KY.FILL": 0 },
    pushT: {},
    pushDir: {},
    bingo: 3000,
    time: 0,
    hsiCrs: 22,
    nav: { thr: [0, 0], axis: [0, 1], len: 2900, elev: 0, ils: false, map: true, scale: 10 },
  };
}

/** labels for the 20 pushbuttons of a display page (index 0 = PB1) */
export function pbLabels(ds: DisplayState): string[] {
  const L = new Array(20).fill("");
  if (ds.page === "OFF") return L;
  if (ds.page === "MENU") {
    if (ds.menu === "SUPT") {
      // PB1-5 left, 6-10 top, 11-15 right, 16-20 bottom (right to left)
      L[0] = "FCS"; L[1] = "ENG"; L[2] = "FUEL"; L[3] = "BIT"; L[4] = "CHKLST";
      L[5] = "HSI"; L[6] = "ADI"; L[8] = "SA";
      L[10] = "SMS"; L[11] = "HUD"; L[13] = "FPAS";
      L[17] = "TAC";
    } else {
      L[0] = "SMS"; L[1] = "HSI"; L[2] = "ADI"; L[5] = "RDR"; L[6] = "FLIR"; L[10] = "HUD";
      L[17] = "SUPT";
    }
    return L;
  }
  L[17] = "MENU";
  if (ds.page === "FUEL") { L[10] = "BINGO\n+"; L[11] = "BINGO\n-"; }
  if (ds.page === "HSI") { L[0] = "CRS\n+"; L[1] = "CRS\n-"; L[5] = "TCN"; L[6] = "ILS"; L[10] = "SCL"; L[11] = "MAP"; }
  if (ds.page === "BIT") { L[4] = "STOP"; L[0] = "ALL"; }
  return L;
}

/** react to a display pushbutton */
function displayPB(st: PitState, which: "LDDI" | "RDDI" | "MPCD", pb: number) {
  const ds = st.disp[which];
  if (ds.page === "OFF") return;
  const lab = pbLabels(ds)[pb - 1].replace("\n", " ");
  const go: Record<string, Page> = { FCS: "FCS", ENG: "ENG", FUEL: "FUEL", BIT: "BIT", CHKLST: "CHK", HSI: "HSI", ADI: "ADI", SMS: "SMS" };
  if (lab === "MENU") { ds.page = "MENU"; return; }
  if (ds.page === "MENU") {
    if (lab === "TAC" || lab === "SUPT") { ds.menu = lab; return; }
    if (go[lab]) { ds.page = go[lab]; return; }
    return;
  }
  if (lab === "BINGO +") st.bingo = Math.min(20000, st.bingo + 100);
  if (lab === "BINGO -") st.bingo = Math.max(0, st.bingo - 100);
  if (lab === "CRS +") st.hsiCrs = (st.hsiCrs + 1) % 360;
  if (lab === "CRS -") st.hsiCrs = (st.hsiCrs + 359) % 360;
  if (lab === "ILS") setIls(st, !st.nav.ils);
  if (lab === "MAP") st.nav.map = !st.nav.map;
  if (lab === "SCL") st.nav.scale = st.nav.scale >= 40 ? 5 : st.nav.scale * 2;
}

/** UFC: function buttons fill the option windows; keypad types into the scratchpad; ENT applies */
function ufcPress(st: PitState, key: string) {
  const u = st.ufc;
  if (!u.on && key !== "ONOFF") return;
  if (/^[0-9]$/.test(key)) { if (u.sp.length < 8) u.sp += key; return; }
  switch (key) {
    case "CLR": u.sp = u.sp ? "" : u.sp; u.spErr = 0; return;
    case "ENT": {
      const n = Number(u.sp);
      if (u.sp === "") return;
      if (u.fn === "TCN" && n >= 1 && n <= 126) { u.tcn = n; u.sp = ""; refreshOpts(st); return; }
      if (u.fn === "ILS" && n >= 1 && n <= 20) { u.ilsCh = n; u.sp = ""; refreshOpts(st); return; }
      if (u.fn === "" && n >= 1 && n <= 20) { u.comm[0] = n; u.sp = ""; return; }
      u.spErr = 1.2; return;   // ERROR flashes in the scratchpad
    }
    case "ONOFF": u.on = !u.on; return;
    case "IP": u.sp = "IDENT"; setTimeout(() => { if (u.sp === "IDENT") u.sp = ""; }, 1500); return;
    case "A/P": case "IFF": case "TCN": case "ILS": case "D/L": case "BCN":
      u.fn = u.fn === key ? "" : key; u.sel = [false, false, false, false, false]; refreshOpts(st); return;
  }
  const m = /^OSB(\d)$/.exec(key);
  if (m) {
    const k = Number(m[1]) - 1;
    if (!u.opts[k]) return;
    if (u.fn === "ILS" && k === 0) { setIls(st, !st.nav.ils); return; }
    if (u.fn === "A/P") { u.sel = u.sel.map((_, i) => i === k ? !u.sel[k] : false); u.ap = u.sel[k] ? u.opts[k] : ""; }
    else u.sel[k] = !u.sel[k];
  }
}
function setIls(st: PitState, on: boolean) {
  st.nav.ils = on;
  if (on) st.hsiCrs = Math.round(((Math.atan2(st.nav.axis[0], st.nav.axis[1]) * 180 / Math.PI) + 360) % 360);
  if (st.ufc.fn === "ILS") st.ufc.sel[0] = on;
}
function refreshOpts(st: PitState) {
  const u = st.ufc;
  const O: Record<string, string[]> = {
    "": ["", "", "", "", ""],
    "A/P": ["BALT", "RALT", "", "CPL", "FPAS"],
    IFF: ["M1", "M2", "M3", "M4", "MC"],
    TCN: ["T/R", "RCV", "A/A", "X", String(u.tcn)],
    ILS: ["UFC", "MAN", "", "", String(u.ilsCh)],
    "D/L": ["ON", "OFF", "AUX", "", ""],
    BCN: ["ON", "OFF", "", "", ""],
  };
  u.opts = O[u.fn] ?? O[""];
  if (u.fn === "ILS") u.sel[0] = st.nav.ils;
}

/** ILS deviations in degrees (+ = aircraft right of / above the beam) and distance to the threshold (m) */
export function ilsDev(st: PitState, e: number, n: number, up: number) {
  const N = st.nav, [ax, ay] = N.axis;
  // localizer antenna 300 m beyond the far end, glide-slope antenna 300 m in from the threshold, 3 deg path
  const lx = N.thr[0] + ax * (N.len + 300), ly = N.thr[1] + ay * (N.len + 300);
  const along = (e - lx) * ax + (n - ly) * ay, cross = (e - lx) * ay - (n - ly) * ax;
  const loc = Math.atan2(cross, -along) * 180 / Math.PI;
  const gx = N.thr[0] + ax * 300, gy = N.thr[1] + ay * 300;
  const d = -((e - gx) * ax + (n - gy) * ay);
  const gs = Math.atan2(up - N.elev, Math.max(d, 1)) * 180 / Math.PI - 3;
  return { loc, gs, dist: -((e - N.thr[0]) * ax + (n - N.thr[1]) * ay), valid: d > 0 && Math.abs(loc) < 35 };
}

/** a control was clicked (dir +1 normal click, -1 shift/right click for knobs) */
export function press(st: PitState, jet: F18, id: string, positions: string[] | undefined, dir = 1) {
  st.pushT[id] = st.time;
  const disp = /^(LDDI|RDDI|MPCD)\.PB(\d+)$/.exec(id);
  if (disp) { displayPB(st, disp[1] as "LDDI", Number(disp[2])); return; }
  if (id.startsWith("UFC.")) {
    const k = id.slice(4);
    if (k === "BRT" || k === "VOL1" || k === "VOL2") { st.knob[id] = clamp01((st.knob[id] ?? 0.8) + dir * 0.1); return; }
    if (k === "COMM1" || k === "COMM2") { const i = k === "COMM1" ? 0 : 1; st.ufc.comm[i] = ((st.ufc.comm[i] - 1 + dir + 20) % 20) + 1; st.knob[id] = (st.knob[id] ?? 0) + dir / 20; return; }
    ufcPress(st, k); return;
  }
  const c = jet.ctl;
  switch (id) {
    case "GEAR": c.gearDown = !c.gearDown; return;
    case "HOOK": c.hook = !c.hook; return;
    case "MC": st.masterCaution = false; for (const w of cautions(jet)) st.cautionAck.add(w); return;
    case "MA.AA": if (st.masterArm || true) st.masterMode = st.masterMode === "AA" ? "NAV" : "AA"; return;
    case "MA.AG": st.masterMode = st.masterMode === "AG" ? "NAV" : "AG"; return;
    case "IFEI.ET": st.ifei.et = st.ifei.et == null ? st.time : null; return;
    case "IFEI.ZONE": st.ifei.zone = !st.ifei.zone; return;
    // spring-centred set switches: a flick each way (cockpit.ts animates them from pushT / pushDir)
    case "MPCD.CRS": st.hsiCrs = (st.hsiCrs + dir + 360) % 360; st.pushDir[id] = dir; return;
    case "MPCD.HDG": st.pushDir[id] = dir; return;
    case "ALT.SET": st.baro = Math.round((st.baro + dir * 0.01) * 100) / 100; st.knob[id] = (st.knob[id] ?? 0) + dir * 0.05; return;
  }
  // knobs: step through detents (or a continuous 0..1 in 10% steps)
  if (/\.(MODE|BRT|CONT|SYM|BAL|VOX|ICS|RWR|WPN|TEMP|DEFOG|RADAR|INS|FILL|POS|FORM|CONSOLE|INST|FLOOD|CHART|CAGE|BLKLVL|AOA|INT|HDG|AUDIO|XMIT|SEL)$/.test(id) && !(id === "HUD.MODE" || id === "LT.MODE")) {
    const n = positions?.length ?? 0;
    if (n >= 2) st.knob[id] = Math.max(0, Math.min(n - 1, Math.round(st.knob[id] ?? 0) + dir));
    else st.knob[id] = clamp01((st.knob[id] ?? 0.5) + dir * 0.1);
    applyKnobs(st);
    return;
  }
  // toggles: step through positions (top .. bottom), bouncing at the ends
  if (positions) {
    const n = positions.length;
    let p = st.sw[id] ?? n - 1;
    p = p + dir;
    if (p >= n) p = n - 2; if (p < 0) p = 1;
    if (n === 2) p = (st.sw[id] ?? 1) === 0 ? 1 : 0;
    // probe: a click extends or retracts, shift-click selects EMERG EXTD
    if (id === "PROBE") p = dir < 0 ? 2 : st.sw[id] === 1 ? 0 : 1;
    st.sw[id] = p;
    const pos = positions[p];
    switch (id) {
      case "MASTER_ARM": st.masterArm = p === 0; break;
      case "FLAPS": c.flaps = (["AUTO", "HALF", "FULL"].indexOf(pos) as 0 | 1 | 2); break;
      case "LBAR": c.launchBar = pos === "EXTEND"; break;
      case "WINGFOLD": if (pos !== "HOLD") c.wingFold = pos === "FOLD"; break;
      case "PROBE": case "PROBE2": c.probe = pos !== "RETRACT"; st.sw.PROBE = st.sw.PROBE2 = p; break;
      case "CANOPY": if (pos !== "HOLD") c.canopy = pos === "OPEN"; break;
      case "HUD.MODE": st.hud.mode = p; break;
      case "LT.MODE": st.lights.mode = p; break;
      case "LT.TEST": st.lights.test = pos === "TEST"; break;
    }
  }
}

function applyKnobs(st: PitState) {
  for (const k of ["LDDI", "RDDI", "MPCD"] as const) {
    const ds = st.disp[k];
    const m = Math.round(st.knob[`${k}.MODE`] ?? 2);
    ds.mode = k === "MPCD" ? m : [1, 0, 2][m];   // DDI knobs read NIGHT / OFF / DAY, the MPCD OFF / NGT / DAY; mode 0 off, 1 night, 2 day
    ds.bright = st.knob[`${k}.BRT`] ?? 0.8;
    ds.cont = st.knob[`${k}.CONT`] ?? 0.5;
  }
  st.hud.sym = st.knob["HUD.SYM"] ?? 0.8;
  st.ufc.bright = st.knob["UFC.BRT"] ?? 0.8;
  st.lights.inst = st.knob["LT.INST"] ?? 0;
  st.lights.console = (st.knob["LT.CONSOLE"] ?? 0) / 2;
  st.lights.flood = st.knob["LT.FLOOD"] ?? 0;
}

/** keep switch positions in step with the jet when the keyboard changes things */
export function syncFromJet(st: PitState, jet: F18) {
  const c = jet.ctl;
  st.sw.FLAPS = c.flaps;
  st.sw.LBAR = c.launchBar ? 0 : 1;
  if (!c.probe) st.sw.PROBE = st.sw.PROBE2 = 1; else if (st.sw.PROBE === 1) st.sw.PROBE = st.sw.PROBE2 = 0;
  if ((st.sw.CANOPY ?? 2) !== 1) st.sw.CANOPY = c.canopy ? 0 : 2;
  if ((st.sw.WINGFOLD ?? 2) !== 1) st.sw.WINGFOLD = c.wingFold ? 0 : 2;
  // master caution comes on for any new caution
  const now = cautions(jet);
  for (const w of [...st.cautionAck]) if (!now.includes(w)) st.cautionAck.delete(w);
  if (now.some((w) => !st.cautionAck.has(w))) st.masterCaution = true;
  if (!now.length) st.masterCaution = false;
}

/** caution list (DDI / HUD advisories): a public-level subset */
export function cautions(jet: F18): string[] {
  const a = jet.air, c = jet.ctl, out: string[] = [];
  const lb = jet.fuel / 0.4536;
  if (lb < 2000) out.push("FUEL LO");
  if (!c.gearDown && a.kcas < 160 && a.agl < 2500 && a.vs < -2) out.push("GEAR");   // warning tone territory
  if (c.speedbrake && a.mode === "PA") out.push("SPD BRK");
  if (c.canopy && !a.wow) out.push("CANOPY");
  if (c.wingFold && !a.wow) out.push("WING UNLKD");
  if (jet.crashed) out.push("CRASH");
  return out;
}

export const clamp01 = (x: number) => Math.max(0, Math.min(1, x));
