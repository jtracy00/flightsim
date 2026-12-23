// Jet sound, synthesized with Web Audio (no sample files, so it works offline): two F404s (fan/compressor
// whine, jet roar, afterburner rumble and crackle), wind and buffet, runway roll, gear motor and lock thunks,
// touchdown chirps, the gear warning tone and the high-AoA "deedle" departure warning.
//
// Outside views hear the engines through a delay line of distance / speed of sound: moving the delay is what
// produces Doppler on a fly-by, and the sound lags the jet like the real thing. The roar is beamed aft and the
// whine forward. In the cockpit the engines come through a canopy low-pass instead, and the wind and warnings
// dominate.
import type { F18 } from "./sim/f18";

type V3 = [number, number, number];
const C_SOUND = 343;
const D2R = Math.PI / 180;
const smooth = (a: number, b: number, x: number) => { const t = Math.min(1, Math.max(0, (x - a) / (b - a))); return t * t * (3 - 2 * t); };

export interface AudioView {
  /** camera world position (ENU) and its right vector */
  camPos: V3; camRight: V3;
  /** true when the listener sits in the cockpit */
  inside: boolean;
  paused: boolean;
}

export class JetAudio {
  private ctx?: AudioContext;
  muted = false;
  /** the sky's part (set by the page): rain falling at the listener 0-1; the last lightning stroke, its number and distance (m) */
  sky = { rain: 0, stroke: -1, dist: 0 };
  private heard = -1;
  /** overall volume 0..1 */
  volume = 0.7;
  private master!: GainNode;
  private p!: ReturnType<JetAudio["build"]>;
  private prev = { wow: true, gear: 1, crashed: "", delay: 0.05 };

  /** Browsers start audio only after a user gesture: call this from key / pointer handlers. */
  unlock() {
    if (!this.ctx) {
      try { this.ctx = new AudioContext({ latencyHint: "interactive" }); } catch { return; }
      this.p = this.build(this.ctx);
    }
    if (this.ctx.state === "suspended") void this.ctx.resume();
  }
  toggleMute() { this.muted = !this.muted; return this.muted; }

  // ---------------------------------------------------------------- graph
  private noise(ctx: AudioContext, kind: "white" | "brown" | "crackle", secs = 3) {
    const n = Math.floor(ctx.sampleRate * secs);
    const buf = ctx.createBuffer(1, n, ctx.sampleRate);
    const d = buf.getChannelData(0);
    let seed = kind === "white" ? 1 : kind === "brown" ? 2 : 3;
    const rnd = () => { seed = (seed * 16807) % 2147483647; return seed / 2147483647 * 2 - 1; };
    if (kind === "white") for (let i = 0; i < n; i++) d[i] = rnd();
    else if (kind === "brown") {
      let y = 0;
      for (let i = 0; i < n; i++) { y = (y + 0.02 * rnd()) / 1.02; d[i] = y * 3.5; }
    } else {
      // afterburner crackle: sparse pops with power-law amplitudes, each a short decaying noise burst
      for (let i = 0; i < n; i++) d[i] = 0;
      const pops = Math.floor(secs * 70);
      for (let k = 0; k < pops; k++) {
        const at = Math.floor((rnd() * 0.5 + 0.5) * (n - 2000));
        const amp = Math.pow(rnd() * 0.5 + 0.5, 3);
        const len = 200 + Math.floor((rnd() * 0.5 + 0.5) * 900);
        for (let i = 0; i < len; i++) d[at + i] += amp * rnd() * Math.exp(-i / (len * 0.25));
      }
    }
    // fade the loop seam
    for (let i = 0; i < 256; i++) { const g = i / 256; d[i] *= g; d[n - 1 - i] *= g; }
    return buf;
  }

  private build(ctx: AudioContext) {
    const white = this.noise(ctx, "white"), brown = this.noise(ctx, "brown", 4), crackle = this.noise(ctx, "crackle", 4);
    const src = (buf: AudioBuffer, rate = 1) => { const s = ctx.createBufferSource(); s.buffer = buf; s.loop = true; s.playbackRate.value = rate; s.start(); return s; };
    const gain = (v = 0) => { const g = ctx.createGain(); g.gain.value = v; return g; };
    const filt = (type: BiquadFilterType, f: number, q = 0.7) => { const b = ctx.createBiquadFilter(); b.type = type; b.frequency.value = f; b.Q.value = q; return b; };
    const osc = (type: OscillatorType, f: number) => { const o = ctx.createOscillator(); o.type = type; o.frequency.value = f; o.start(); return o; };
    const chain = (...n: AudioNode[]) => { for (let k = 0; k < n.length - 1; k++) n[k].connect(n[k + 1]); return n[n.length - 1]; };

    const comp = ctx.createDynamicsCompressor();
    comp.threshold.value = -14; comp.ratio.value = 4; comp.attack.value = 0.01; comp.release.value = 0.2;
    this.master = gain(0);
    chain(comp, this.master, ctx.destination);

    // engines: everything lands in engBus, which feeds the outside path (delay, pan, distance) and the cockpit
    // path (canopy low-pass)
    const engBus = gain(1);
    const whine = [0, 1].map(() => {
      const o = osc("sawtooth", 1000), bp = filt("bandpass", 1000, 5), g = gain(0);
      chain(o, bp, g, engBus);
      return { o, bp, g };
    });
    const turb = osc("triangle", 300), turbG = gain(0);
    chain(turb, turbG, engBus);
    const roarLP = filt("lowpass", 600, 0.5), roarG = gain(0);
    chain(src(brown), roarLP, roarG, engBus);
    const roarHi = filt("bandpass", 1800, 0.6), roarHiG = gain(0);
    chain(src(white, 0.9), roarHi, roarHiG, engBus);
    const abLP = filt("lowpass", 160, 0.8), abG = gain(0);
    chain(src(brown, 0.7), abLP, abG, engBus);
    const crackHP = filt("highpass", 700, 0.5), crackG = gain(0);
    chain(src(crackle), crackHP, crackG, engBus);

    const extDelay = ctx.createDelay(6);
    extDelay.delayTime.value = 0.05;
    const extPan = ctx.createStereoPanner(), extG = gain(0);
    chain(engBus, extDelay, extPan, extG, comp);
    const pitLP = filt("lowpass", 650, 0.6), pitG = gain(0);
    chain(engBus, pitLP, pitG, comp);

    // airframe: wind rush, buffet, runway roll, gear motor
    const windBP = filt("bandpass", 600, 0.5), windG = gain(0);
    chain(src(white, 1.1), windBP, windG, comp);
    const buffLP = filt("lowpass", 55, 1.2), buffG = gain(0);
    chain(src(brown, 1.3), buffLP, buffG, comp);
    const rollLP = filt("lowpass", 120, 0.9), rollG = gain(0);
    chain(src(brown, 1.6), rollLP, rollG, comp);
    const gearO = osc("sawtooth", 92), gearLP = filt("lowpass", 380, 1), gearG = gain(0);
    chain(gearO, gearLP, gearG, comp);

    // warnings. Gear: 1 kHz tone gated at 2.5 Hz. Deedle: carrier toggled between ~900 and ~1400 Hz at 7 Hz.
    const gearTone = osc("sine", 1000), gate = gain(0.5), lfo = osc("square", 2.5), lfoAmt = gain(0.5), gearWarnG = gain(0);
    chain(lfo, lfoAmt); lfoAmt.connect(gate.gain);
    chain(gearTone, gate, gearWarnG, comp);
    const deedle = osc("square", 1150), dLfo = osc("square", 7), dAmt = gain(250), dLP = filt("lowpass", 2600), deedleG = gain(0);
    chain(dLfo, dAmt); dAmt.connect(deedle.frequency);
    chain(deedle, dLP, deedleG, comp);

    // rain: hiss on the ground or drumming on the canopy
    const rainF = filt("bandpass", 2600, 0.35), rainG = gain(0);
    chain(src(white, 0.8), rainF, rainG, comp);

    return { rainF, rainG, white, brown, comp, whine, turb, turbG, roarLP, roarG, roarHi, roarHiG, abLP, abG, crackG, extDelay, extPan, extG, pitLP, pitG,
      windBP, windG, buffLP, buffG, rollLP, rollG, gearG, gearWarnG, deedleG };
  }

  // ---------------------------------------------------------------- one-shots
  private burst(buf: AudioBuffer, type: BiquadFilterType, f: number, q: number, peak: number, decay: number, rate = 1) {
    const ctx = this.ctx!, t = ctx.currentTime;
    const s = ctx.createBufferSource(); s.buffer = buf; s.playbackRate.value = rate;
    const b = ctx.createBiquadFilter(); b.type = type; b.frequency.value = f; b.Q.value = q;
    const g = ctx.createGain();
    g.gain.setValueAtTime(peak, t); g.gain.exponentialRampToValueAtTime(1e-4, t + decay);
    s.connect(b); b.connect(g); g.connect(this.p.comp);
    s.start(t, Math.random() * 2); s.stop(t + decay + 0.05);
  }
  private thunk(peak: number) {
    const ctx = this.ctx!, t = ctx.currentTime;
    const o = ctx.createOscillator(); o.type = "sine";
    o.frequency.setValueAtTime(110, t); o.frequency.exponentialRampToValueAtTime(38, t + 0.18);
    const g = ctx.createGain();
    g.gain.setValueAtTime(peak, t); g.gain.exponentialRampToValueAtTime(1e-4, t + 0.3);
    o.connect(g); g.connect(this.p.comp); o.start(t); o.stop(t + 0.35);
    this.burst(this.p.brown, "lowpass", 400, 0.7, peak * 0.6, 0.15);
  }

  private thunder(dist: number, k: number) {
    const ctx = this.ctx!, at = ctx.currentTime + dist / C_SOUND, near = Math.min(1, 1500 / dist);
    const s = ctx.createBufferSource(); s.buffer = this.p.brown; s.loop = true; s.playbackRate.value = 0.55;
    const f = ctx.createBiquadFilter(); f.type = "lowpass"; f.frequency.setValueAtTime(140 + 1500 * near, at); f.frequency.exponentialRampToValueAtTime(70, at + 5);
    const g = ctx.createGain(), peak = 1.6 * k * Math.min(1, 3500 / dist);
    g.gain.setValueAtTime(0, at); g.gain.linearRampToValueAtTime(peak, at + 0.05 + (1 - near) * 0.6);
    for (let n = 1; n < 7; n++) g.gain.linearRampToValueAtTime(peak * Math.exp(-n * 0.5) * (0.5 + Math.random()), at + 0.7 * n + Math.random() * 0.4);
    g.gain.linearRampToValueAtTime(0, at + 6.5);
    s.connect(f); f.connect(g); g.connect(this.p.comp); s.start(at, Math.random() * 3); s.stop(at + 6.6);
  }

  // ---------------------------------------------------------------- per frame
  update(jet: F18, view: AudioView) {
    const ctx = this.ctx;
    if (!ctx) return;
    if (view.paused) { if (ctx.state === "running") void ctx.suspend(); return; }
    if (ctx.state === "suspended") void ctx.resume();
    const t = ctx.currentTime, P = this.p, a = jet.air, s = jet.surf;
    const set = (prm: AudioParam, v: number, tc = 0.06) => prm.setTargetAtTime(v, t, tc);
    set(this.master.gain, this.muted ? 0 : this.volume, 0.05);

    set(P.rainF.frequency, view.inside ? 900 : 2800, 0.2);
    set(P.rainG.gain, this.sky.rain * (view.inside ? 0.30 : 0.16), 0.4);
    if (this.sky.stroke !== this.heard) {
      this.heard = this.sky.stroke;
      // thunder: the crack if it is near, then the roll, as late as the sound takes
      if (this.heard >= 0 && this.sky.dist < 18000) this.thunder(this.sky.dist, view.inside ? 0.45 : 1);
    }
    const dead = !!jet.crashed;
    if (dead && !this.prev.crashed) { this.burst(P.brown, "lowpass", 300, 0.6, 2.5, 3.0, 0.6); this.burst(P.white, "lowpass", 2500, 0.5, 1.2, 1.4); }
    this.prev.crashed = jet.crashed;

    // ---- geometry: listener relative to the jet
    const pos = jet.enu();
    const rel: V3 = [view.camPos[0] - pos[0], view.camPos[1] - pos[1], view.camPos[2] - pos[2]];
    const dist = Math.max(Math.hypot(...rel), 1);
    const dirL: V3 = [rel[0] / dist, rel[1] / dist, rel[2] / dist];
    const fN = jet.bodyToNED([1, 0, 0]);
    const fwd: V3 = [fN[1], fN[0], -fN[2]];
    const front = dirL[0] * fwd[0] + dirL[1] * fwd[1] + dirL[2] * fwd[2];   // +1 listener ahead of the nose, -1 behind
    const pan = -(dirL[0] * view.camRight[0] + dirL[1] * view.camRight[1] + dirL[2] * view.camRight[2]);

    // ---- engines
    let rpm = 0, ab = 0;
    P.whine.forEach((w, e) => {
      const n = dead ? 0 : s.rpm[e];
      rpm += n / 2; ab += (dead ? 0 : s.ab[e]) / 2;
      const f = 3000 * n * n * (1 + 0.004 * e);           // fan/compressor tone: ~1.15 kHz at idle, 3 kHz at MIL
      set(w.o.frequency, f, 0.08); set(w.bp.frequency, f, 0.08);
      const wg = dead ? 0 : (0.05 + 0.10 * smooth(0.6, 1, n)) * (view.inside ? 0.7 : 0.45 + 0.75 * smooth(-0.4, 0.9, front));
      set(w.g.gain, wg);
    });
    const core = smooth(0.62, 1.0, rpm);                    // 0 idle .. 1 MIL
    set(P.turb.frequency, 260 + 520 * core, 0.1);
    set(P.turbG.gain, dead ? 0 : 0.05 + 0.05 * core);
    const aft = view.inside ? 0.6 : 0.3 + 0.9 * smooth(0.2, -0.9, front);   // jet noise is beamed aft
    set(P.roarLP.frequency, 250 + 1100 * core + 600 * ab, 0.1);
    set(P.roarG.gain, dead ? 0 : (0.06 + 0.42 * core * core) * aft);
    set(P.roarHi.frequency, 1200 + 1200 * core, 0.1);
    set(P.roarHiG.gain, dead ? 0 : 0.10 * core * core * aft);
    set(P.abLP.frequency, 120 + 140 * ab, 0.1);
    set(P.abG.gain, dead ? 0 : 1.1 * ab * aft, 0.12);
    set(P.crackG.gain, dead ? 0 : 0.55 * ab * aft * (view.inside ? 0.3 : 1), 0.12);

    // outside path: distance, pan, propagation delay (-> Doppler); cockpit path: canopy low-pass
    const delay = Math.min(5.5, dist / C_SOUND);
    if (Math.abs(delay - this.prev.delay) > 0.15) P.extDelay.delayTime.setValueAtTime(delay, t);   // camera jump
    else P.extDelay.delayTime.setTargetAtTime(delay, t, 0.04);
    this.prev.delay = delay;
    set(P.extPan.pan, view.inside ? 0 : Math.max(-0.85, Math.min(0.85, pan * Math.min(1, dist / 8))), 0.05);
    const distG = Math.min(1, 22 / dist) * (1 / (1 + dist / 4000));
    set(P.extG.gain, view.inside ? 0 : distG, 0.05);
    set(P.pitG.gain, view.inside ? 0.8 : 0, 0.05);

    // ---- airframe
    const q = a.qbar;
    const windIn = view.inside ? 1 : 0.18;
    set(P.windBP.frequency, Math.min(3500, 250 + a.V * 6), 0.1);
    set(P.windG.gain, dead ? 0 : Math.pow(Math.min(1, q / 30000), 0.7) * 0.55 * windIn);
    const buffet = smooth(18 * D2R, 30 * D2R, a.alpha) * Math.min(1, q / 8000) + 0.4 * s.speedbrake * Math.min(1, q / 25000)
      + 0.25 * (s.gear > 0.02 ? 1 : 0) * Math.min(1, q / 15000);
    set(P.buffG.gain, dead ? 0 : Math.min(1.2, buffet) * (view.inside ? 1 : 0.35) * 0.9, 0.08);
    const gs = jet.groundSpeed();
    set(P.rollLP.frequency, 70 + gs * 3, 0.1);
    set(P.rollG.gain, dead || !a.wow ? 0 : Math.min(1, gs / 50) * 0.6 * (view.inside ? 1 : 0.5 * distG), 0.05);
    const moving = s.gear > 0.002 && s.gear < 0.998;
    set(P.gearG.gain, moving && !dead ? (view.inside ? 0.12 : 0.05 * distG) : 0, 0.1);
    if ((this.prev.gear > 0.002 && this.prev.gear < 0.998) && !moving) this.thunk(view.inside ? 0.7 : 0.35 * distG);
    this.prev.gear = s.gear;
    // touchdown: tyre chirp and a thump scaled by sink rate
    if (a.wow && !this.prev.wow && gs > 15 && !dead) {
      const k = Math.min(1, Math.max(0.25, -a.vs / 3));
      const g = view.inside ? 1 : 0.6 * distG;
      this.burst(P.white, "bandpass", 2300, 2.5, 0.8 * k * g, 0.35);
      this.thunk(0.8 * k * g);
    }
    this.prev.wow = a.wow;

    // ---- warnings (cockpit loud, outside barely)
    const warnG = view.inside ? 0.16 : 0.02;
    const FT = 0.3048;
    const gearWarn = !dead && !a.wow && s.gear < 0.98 && a.agl < 7500 * FT && a.kcas < 175 && a.vs < -250 * FT / 60;
    set(P.gearWarnG.gain, gearWarn ? warnG : 0, 0.02);
    const depart = !dead && !a.wow && a.V > 40 && (a.alpha > 34 * D2R || Math.abs(jet.rate[2]) > 30 * D2R);
    set(P.deedleG.gain, depart ? warnG * 0.8 : 0, 0.02);
  }
}
