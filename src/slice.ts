// Long jobs give way (WORKPLAN 21): work that need not be done this very frame runs a few milliseconds at a time, so that no
// frame waits for it. One share a frame for all such jobs together, first come first served.
const SHARE_MS = 2.5;
const line: (() => void)[] = [];
let armed = false;
const frame = (f: () => void) => { if (typeof requestAnimationFrame === "function" && document.visibilityState === "visible") requestAnimationFrame(f); else setTimeout(f, 16); };
function pump() {
  armed = false;
  line.shift()?.();
  if (line.length) { armed = true; frame(pump); }
}
/** `const g = giveWay(); for (...) { work; if (g.due()) await g.next(); }` */
export function giveWay(ms = SHARE_MS) {
  let t0 = performance.now();
  return {
    due: () => performance.now() - t0 > ms,
    next: () => new Promise<void>((go) => { line.push(() => { t0 = performance.now(); go(); }); if (!armed) { armed = true; frame(pump); } }),
  };
}
