export {};   // a module, so its names don't collide with label.html's script
// Blind A/B (WORKPLAN 4.7, 4.8, 5.6): unlabelled pairs of render and photo crops cut by
// `tools/metrics.py topdown <world> renders/<tag> --ab N`; you pick the photo. Answers save as you go to
// reference/labels/<world>/ab_<tag>.json. The gate: you pick the photo no better than 70 % of the time at 1500 m.

interface Pair { id: string; photo: "a" | "b"; shot: string }
interface Key { world: string; tag: string; pairs: Pair[] }
interface Answers { tag: string; picks: Record<string, "a" | "b">; updated?: string }

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const tag = new URLSearchParams(location.search).get("tag") ?? "";
let key: Key, ans: Answers, i = 0;

const save = async () => {
  ans.updated = new Date().toISOString();
  const r = await fetch(`/__labels/${key.world}/ab_${key.tag}.json`, { method: "POST", body: JSON.stringify(ans, null, 1) });
  $("saved").textContent = r.ok ? "Saved" : "Couldn't save: check the dev server";
};

const show = () => {
  const n = key.pairs.length;
  if (i >= n) return results();
  const p = key.pairs[i];
  $("progress").textContent = `Pair ${i + 1} of ${n}`;
  $<HTMLImageElement>("ia").src = `/__renders/${key.tag}/ab/${p.id}_a.png`;
  $<HTMLImageElement>("ib").src = `/__renders/${key.tag}/ab/${p.id}_b.png`;
  $<HTMLButtonElement>("back").disabled = i === 0;
};

const pick = (s: "a" | "b") => { ans.picks[key.pairs[i].id] = s; i++; save(); show(); };

const results = () => {
  $("test").hidden = true;
  const res = $("result");
  res.hidden = false;
  $("progress").textContent = "Done";
  const by: Record<string, [number, number]> = {};
  let right = 0, all = 0;
  for (const p of key.pairs) {
    const a = ans.picks[p.id];
    if (!a) continue;
    const ok = a === p.photo ? 1 : 0;
    (by[p.shot] ??= [0, 0])[0] += ok; by[p.shot][1]++;
    right += ok; all++;
  }
  const pct = (r: number, n: number) => (n ? Math.round((100 * r) / n) : 0);
  res.innerHTML = `<p>You picked the photo in ${right} of ${all} pairs (${pct(right, all)} %). Half is chance; the
    4.7 gate is 70 % or less at 1500 m.</p>
    <table class="res"><tr><th>Shot</th><th>Photo picked</th></tr>${Object.entries(by).map(([s, [r, n]]) =>
      `<tr><td>${s}</td><td>${r} of ${n} (${pct(r, n)} %)</td></tr>`).join("")}</table>
    <p class="hint">Saved to reference/labels/${key.world}/ab_${key.tag}.json.</p>
    <p><button class="btn" id="again">Start over</button></p>`;
  $("again").onclick = () => { ans.picks = {}; i = 0; $("test").hidden = false; res.hidden = true; save(); show(); };
};

(async () => {
  if (!tag) { $("progress").textContent = "Open this page as ab.html?tag=<render tag>"; return; }
  const r = await fetch(`/__renders/${tag}/ab/key.json`);
  if (!r.ok) { $("progress").textContent = `No pairs for ${tag}: run tools/metrics.py topdown with --ab`; return; }
  key = await r.json();
  const a = await fetch(`/__labels/${key.world}/ab_${key.tag}.json`);
  ans = a.ok ? await a.json() : { tag: key.tag, picks: {} };
  if (!ans.picks) ans.picks = {};
  while (i < key.pairs.length && ans.picks[key.pairs[i].id]) i++;
  $("pa").onclick = () => pick("a");
  $("pb").onclick = () => pick("b");
  $("back").onclick = () => { if (i > 0) { i--; delete ans.picks[key.pairs[i].id]; save(); show(); } };
  addEventListener("keydown", (e) => {
    if ($("test").hidden) return;
    if (e.key === "1") pick("a");
    else if (e.key === "2") pick("b");
  });
  show();
})();
