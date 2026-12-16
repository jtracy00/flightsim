// Flight-test cards: headless runs of the F/A-18 model checked against published Hornet numbers.
// Run: node tools/testcards.ts   (Node strips the TypeScript types itself)
import { F18 } from "../src/sim/f18.ts";
import { D2R, KT, isa } from "../src/sim/f18_data.ts";

const FT = 0.3048;
const rows: string[][] = [];
const card = (name: string, got: string, want: string, ok: boolean) => rows.push([ok ? "PASS" : "FAIL", name, got, want]);

function jet(alt: number, kt: number, fuel?: number) {
  const j = new F18();
  if (fuel != null) j.fuel = fuel;
  j.reset({ north: 0, east: 0, alt, heading: 0, speed: kt * KT });
  return j;
}
const run = (j: F18, secs: number, each?: (t: number) => void) => {
  for (let t = 0; t < secs; t += 1 / 240) { each?.(t); j.step(1 / 240); if (j.crashed) break; }
};

// 1. hands-off stability: trimmed at 350 kt / 10,000 ft, 60 s with no input
{
  const j = jet(10000 * FT, 350);
  const h0 = -j.pos[2];
  run(j, 60);
  const e = j.euler();
  card("hands-off 60 s @350 kt 10k ft", `dh ${((-j.pos[2] - h0) / FT).toFixed(0)} ft, bank ${(e.phi / D2R).toFixed(1)}`, "|dh| < 300 ft, wings level", Math.abs(-j.pos[2] - h0) < 300 * FT && Math.abs(e.phi) < 2 * D2R);
}
// 2. trim alpha
for (const [kt, alt] of [[250, 5000], [350, 10000], [480, 20000]]) {
  const j = new F18();
  const t = j.trim(kt * KT, alt * FT);
  card(`trim ${kt} kt ${alt} ft`, `alpha ${(t.alpha / D2R).toFixed(1)} deg stab ${(t.stab / D2R).toFixed(1)} thr ${(t.throttle * 100).toFixed(0)}%`, "alpha 2-6 deg, below MIL", t.alpha > 1 * D2R && t.alpha < 7 * D2R && t.throttle < 0.75);
}
// 3. max level speed at MAX AB
for (const [alt, want, lo, hi] of [[1000, "~M1.0-1.1 (SL)", 0.95, 1.15], [36000, "~M1.7-1.8", 1.6, 1.9]] as const) {
  const j = jet(alt * FT, alt ? 500 : 500, 3000);
  j.ctl.throttle = 1;
  const h0 = -j.pos[2];
  run(j, 300, () => { j.ctl.stickY = Math.max(-0.3, Math.min(0.3, (h0 + j.pos[2]) * 0.004 - j.air.vs * 0.02)); j.fuel = 3000; });
  card(`Vmax MAX AB ${alt} ft`, `M${j.air.mach.toFixed(2)} (${(j.air.V / KT).toFixed(0)} KTAS)`, want, j.air.mach > lo && j.air.mach < hi);
}
// 4. specific excess power at 1,000 ft, M0.9, MAX (published Hornet max rate of climb ~45,000-50,000 fpm)
{
  const j = jet(1000 * FT, 0.9 * isa(300).a / KT, 4000);
  j.ctl.throttle = 1;
  run(j, 3);
  const v0 = j.air.V;
  run(j, 1);
  const ps = j.air.V * (j.air.V - v0) / 9.81 + j.air.vs;
  card("Ps 1k ft M0.9 MAX", `${(ps / FT).toFixed(0)} ft/s (${(ps / FT * 60).toFixed(0)} fpm)`, "~700-850 ft/s", ps / FT > 650 && ps / FT < 900);
}
// 5. roll rate at M0.8 / 10k ft: full stick
{
  const j = jet(10000 * FT, 0.8 * isa(10000 * FT).a / KT);
  let pmax = 0;
  run(j, 2, () => { j.ctl.stickX = 1; pmax = Math.max(pmax, j.rate[0]); });
  card("max roll rate M0.8 10k ft", `${(pmax / D2R).toFixed(0)} deg/s`, "~200-225 deg/s", pmax > 180 * D2R && pmax < 260 * D2R);
}
// 6. max g at 15k ft M0.8: full aft stick
{
  const j = jet(15000 * FT, 0.8 * isa(15000 * FT).a / KT);
  let gmax = 0;
  run(j, 3, () => { j.ctl.stickY = 1; gmax = Math.max(gmax, j.air.nz); });
  card("g limit full aft M0.8", `${gmax.toFixed(2)} g`, "7.5 g (limiter)", gmax > 7.0 && gmax < 8.2);
}
// 7. AoA limit at low speed: full aft stick from 200 kt
{
  const j = jet(15000 * FT, 220);
  let amax = 0;
  run(j, 8, () => { j.ctl.stickY = 1; amax = Math.max(amax, j.air.alpha); });
  card("AoA limit full aft, slow", `${(amax / D2R).toFixed(1)} deg`, "~35 deg", amax > 30 * D2R && amax < 40 * D2R);
}
// 8. approach: on-speed AoA, full flaps, gear down, 3 deg glide path at landing weight (12,500 kg / 27,500 lb);
//    the jet is trimmed there, then flown hands-off for 30 s with a throttle-only glide-path loop
{
  const j = new F18(); j.fuel = 1400;
  j.reset({ north: 0, east: 0, alt: 600, heading: 0, speed: 0, approach: true });
  const thr0 = j.ctl.throttle;
  let amin = 1, amax = 0;
  run(j, 30, () => {
    const gam = Math.asin(j.air.vs / j.air.V);
    j.ctl.throttle = Math.max(0, Math.min(0.75, thr0 + 2.5 * (-3 * D2R - gam)));
    amin = Math.min(amin, j.air.alpha); amax = Math.max(amax, j.air.alpha);
  });
  card("on-speed approach (12,500 kg, full flaps)", `${j.air.kcas.toFixed(0)} KCAS, AoA ${(amin / D2R).toFixed(1)}-${(amax / D2R).toFixed(1)}, thr ${(thr0 * 100 / 0.75).toFixed(0)}% mil ${j.crashed}`,
    "~130-140 kt @ 8.1 deg", j.air.kcas > 120 && j.air.kcas < 150 && amin > 7 * D2R && amax < 9.2 * D2R);
}
// 9. takeoff roll, MAX AB, half flaps, rotate at 130 kt
{
  const j = new F18();
  j.reset({ north: 0, east: 0, alt: 0, heading: 0, speed: 0, onGround: true });
  j.ctl.brakes = 0; j.ctl.throttle = 1;
  let x0 = j.pos[0], lift = -1, t0 = 0;
  run(j, 40, (t) => {
    j.ctl.stickY = j.air.kcas > 130 ? 0.6 : 0;
    if (lift < 0 && !j.air.wow && j.air.agl > 2) { lift = j.pos[0] - x0; t0 = t; }
  });
  card("takeoff roll MAX, half flaps", lift > 0 ? `${(lift / FT).toFixed(0)} ft, ${t0.toFixed(1)} s` : `no liftoff (${j.crashed || j.air.kcas.toFixed(0) + " kt"})`, "~1,300-2,000 ft", lift > 1100 * FT && lift < 2400 * FT);
}
// 10. sustained turn 15k ft M0.6 MAX: check it holds altitude near the published ~ 6 g region
{
  const j = jet(15000 * FT, 0.6 * isa(15000 * FT).a / KT, 3000);
  j.ctl.throttle = 1;
  run(j, 1.0, () => { j.ctl.stickX = 1; });
  // hold ~80 deg bank and pull to keep altitude for 40 s
  const h0 = -j.pos[2];
  let tr = 0;
  run(j, 40, () => {
    const e = j.euler();
    j.ctl.stickX = Math.max(-1, Math.min(1, (80 * D2R - e.phi) * 3 - j.rate[0] * 0.5));
    j.ctl.stickY = Math.max(-1, Math.min(1, 0.6 + (h0 + j.pos[2]) * 0.003 - j.air.vs * 0.03));
    j.fuel = 3000;
    tr = j.velNED() && Math.abs(j.rate[2] * Math.cos(e.phi) + j.rate[1] * Math.sin(e.phi));
  });
  card("sustained turn 15k ft MAX", `${(tr / D2R).toFixed(1)} deg/s at M${j.air.mach.toFixed(2)}, ${j.air.nz.toFixed(1)} g`, "~13-18 deg/s", tr > 11 * D2R && tr < 20 * D2R);
}

const w = [6, 42, 46, 0];
for (const r of rows) console.log(r.map((c, i) => c.padEnd(w[i])).join(""));
console.log(`${rows.filter((r) => r[0] === "PASS").length}/${rows.length} pass`);
