export {};
// Building labels (WORKPLAN 5B.2 precision/recall, 5B.3 roof form): crops cut by `tools/bldg_labels.py`.
// Roofs: is the yellow outline on a real building, and what is the roof? (the detected form is not shown).
// Missed buildings: click every building in the chip that has no outline. Answers save as you go to
// reference/labels/<region>/bldg_answers.json; `tools/bldg_labels.py <region> --score` scores them.

interface Item { id: string; img: string; rings: number[][][]; det_form?: string }
interface Set { region: string; roofs: Item[]; chips: Item[] }
interface Answers { roofs: Record<string, { outline?: string; form?: string }>; chips: Record<string, { missed: number[][]; done?: boolean }>; updated?: string }

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const region = new URLSearchParams(location.search).get("region") ?? "";
const OUTLINE = [["match", "Yes, it fits"], ["off", "Yes, but the outline is off"], ["none", "No building here"]];
const FORMS = [["flat", "Flat"], ["shed", "Shed (one slope)"], ["gable", "Gable"], ["hip", "Hip"], ["half-hip", "Half-hip"],
  ["gambrel", "Gambrel (barn)"], ["mansard", "Mansard"], ["pyramid", "Pyramid"], ["arched", "Arched / barrel"],
  ["dome", "Dome"], ["mixed", "Mixed / other"], ["unsure", "Can't tell"]];
let set: Set, ans: Answers = { roofs: {}, chips: {} };
let task: "roofs" | "chips" = "roofs", i = 0, showOutline = true;

const save = async () => {
  ans.updated = new Date().toISOString();
  const r = await fetch(`/__labels/${region}/bldg_answers.json`, { method: "POST", body: JSON.stringify(ans, null, 1) });
  $("saved").textContent = r.ok ? "Saved" : "Couldn't save: check the dev server";
};
const list = () => (task === "roofs" ? set.roofs : set.chips);

function options(name: string, opts: string[][], cur: string | undefined, one: boolean, set_: (v: string) => void) {
  const q = document.createElement("div");
  q.className = "q";
  q.innerHTML = `<div class="field">${name}</div><div class="opts${one ? " one" : ""}"></div>`;
  for (const [v, label] of opts) {
    const b = document.createElement("button");
    b.textContent = label;
    if (cur === v) b.className = "on";
    b.onclick = () => { set_(v); save(); show(); };
    q.lastElementChild!.appendChild(b);
  }
  return q;
}

function show() {
  const L = list();
  if (i >= L.length) return results();
  const it = L[i];
  $("progress").textContent = `${task === "roofs" ? "Building" : "Chip"} ${i + 1} of ${L.length}`;
  $<HTMLImageElement>("img").src = `/__labelcache/${region}/bldg/${it.img}`;
  $("howto").textContent = task === "roofs"
    ? "Look at the building inside the yellow outline. Say whether it's a real building, then pick its roof. Hide the outline to see the edges."
    : "Every outlined building is already counted. Click each building that has no outline; click a red ring again to remove it.";
  $("work").querySelector(".shot")!.classList.toggle("chips", task === "chips");
  const ov = $("ov") as unknown as SVGSVGElement;
  const pts = (r: number[][]) => r.map((p) => p.join(",")).join(" ");
  const missed = task === "chips" ? (ans.chips[it.id] ??= { missed: [] }).missed : [];
  ov.innerHTML = (showOutline ? it.rings.map((r) => `<polygon points="${pts(r)}"/>`).join("") : "")
    + missed.map((p, k) => `<circle data-k="${k}" cx="${p[0]}" cy="${p[1]}" r="9"/>`).join("");
  const qs = $("qs");
  qs.innerHTML = "";
  if (task === "roofs") {
    const a = (ans.roofs[it.id] ??= {});
    qs.appendChild(options("Is the outline on a building?", OUTLINE, a.outline, true, (v) => { a.outline = v; }));
    if (a.outline !== "none") qs.appendChild(options("Roof shape", FORMS, a.form, false, (v) => { a.form = v; }));
  } else {
    qs.innerHTML = `<div class="q"><div class="field">Missed here</div><p class="hint">${missed.length ? `${missed.length} marked` : "None marked yet. If every building has an outline, go to the next chip."}</p></div>`;
  }
  $<HTMLButtonElement>("back").disabled = i === 0;
  $("outline").textContent = showOutline ? "Hide outline" : "Show outline";
}

function results() {
  const done = (k: string) => task === "roofs" ? !!ans.roofs[k]?.outline : !!ans.chips[k]?.done;
  const n = list().filter((x) => done(x.id)).length;
  $("progress").textContent = "Done";
  $("qs").innerHTML = `<div class="q"><div class="field">${task === "roofs" ? "Roofs" : "Chips"} finished</div>
    <p class="hint">${n} of ${list().length} answered, saved to reference/labels/${region}/bldg_answers.json.
    Run <code>tools/bldg_labels.py ${region} --score</code> for the numbers.</p></div>`;
  ($("ov") as unknown as SVGSVGElement).innerHTML = "";
  $<HTMLImageElement>("img").removeAttribute("src");
}

($("ov") as unknown as SVGSVGElement).addEventListener("click", (e) => {
  if (task !== "chips" || i >= set.chips.length) return;
  const it = set.chips[i];
  const a = (ans.chips[it.id] ??= { missed: [] });
  const t = e.target as Element;
  if (t.tagName === "circle") a.missed.splice(+t.getAttribute("data-k")!, 1);
  else {
    const r = (e.currentTarget as SVGSVGElement).getBoundingClientRect();
    a.missed.push([+((e.clientX - r.left) / r.width * 512).toFixed(1), +((e.clientY - r.top) / r.height * 512).toFixed(1)]);
  }
  save(); show();
});
$("next").onclick = () => {
  if (task === "chips" && i < set.chips.length) { (ans.chips[set.chips[i].id] ??= { missed: [] }).done = true; save(); }
  i = Math.min(i + 1, list().length); show();
};
$("back").onclick = () => { i = Math.max(0, i - 1); show(); };
$("outline").onclick = () => { showOutline = !showOutline; show(); };
for (const b of $("task").querySelectorAll("button")) {
  b.addEventListener("click", () => {
    task = b.dataset.t as "roofs" | "chips";
    for (const o of $("task").querySelectorAll("button")) o.classList.toggle("on", o === b);
    const L = list();
    i = Math.max(0, L.findIndex((x) => task === "roofs" ? !ans.roofs[x.id]?.outline : !ans.chips[x.id]?.done));
    if (i < 0) i = L.length;
    show();
  });
}

(async () => {
  if (!region) { $("progress").textContent = "Open this page as bldg_label.html?region=<region>"; return; }
  const r = await fetch(`/__labels/${region}/bldg_set.json`);
  if (!r.ok) { $("progress").textContent = `No set for ${region}: run tools/bldg_labels.py ${region}`; return; }
  set = await r.json();
  const a = await fetch(`/__labels/${region}/bldg_answers.json`);
  if (a.ok) { const j = await a.json(); ans = { roofs: j.roofs ?? {}, chips: j.chips ?? {} }; }
  $("title").textContent = `Building labels: ${region}`;
  i = Math.max(0, set.roofs.findIndex((x) => !ans.roofs[x.id]?.outline));
  show();
})();
