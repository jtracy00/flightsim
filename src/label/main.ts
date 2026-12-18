// Hand-labelling page (label.html, WORKPLAN 4.1 / 4.3 / 2.5). Tree patches: mark each tree top on the 0.3 m
// photo with the lidar canopy height to check against, broadleaf or conifer, optionally its crown size. Point
// set: say what is under the cross in each 64 m chip. Labels save as you go to reference/labels/<region>/.

const REGIONS = new URLSearchParams(location.search).get("regions")?.split(",") ?? ["pax", "boulder"];
const CLASSES = [
  ["asphalt", "Asphalt"], ["concrete", "Concrete"], ["grass", "Grass or low plants"], ["canopy", "Tree canopy"],
  ["water", "Water"], ["bare", "Bare soil or sand"], ["roof", "Roof"], ["unsure", "Can't tell"],
] as const;

interface PatchMeta {
  name: string; kind: string; task: "trees" | "points"; x0?: number; y0?: number; size_m?: number;
  photo_m_px: number; chm_m_px?: number; chm_step_m?: number; forest?: number; buildings?: number; count?: number; chip_m?: number;
}
interface Tree { x: number; y: number; type: "broadleaf" | "conifer"; r?: number }
interface TreeLabels { patch: string; trees: Tree[]; done: boolean; updated?: string }
interface PointLabels { patch: string; labels: Record<string, string>; updated?: string }

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const canvas = $<HTMLCanvasElement>("view");
const ctx = canvas.getContext("2d")!;
const KIND_NAME: Record<string, string> = { dense: "Dense forest", open: "Forest edge and open trees", suburb: "Suburb", points: "Ground cover points" };

let region = REGIONS[0];
let patches: PatchMeta[] = [];
let cur: PatchMeta | null = null;
let photo: HTMLImageElement | null = null;
let chmImg: HTMLCanvasElement | null = null;
let chmData: Uint8ClampedArray | null = null;
let chmN = 0;
let trees: TreeLabels | null = null;
let points: PointLabels | null = null;
let pointList: { id: number; x: number; y: number }[] = [];
let pIdx = 0;
let view: "photo" | "lidar" | "both" = "photo";
let chmMax = 30;
let chmMin = 0;
let brush: Tree["type"] = "broadleaf";
let zoom = 1, panX = 0, panY = 0;            // screen px per image px (photo), offset of the image's corner
let sel = -1;
let saveTimer = 0;

// ------------------------------------------------------------------ loading
async function json<T>(url: string): Promise<T | null> {
  const r = await fetch(url);
  return r.ok ? r.json() : null;
}

async function loadRegion(r: string) {
  region = r;
  const idx = await json<{ patches: PatchMeta[] }>(`/__labels/${r}/index.json`);
  patches = idx?.patches ?? [];
  await renderList();
  if (patches.length) await open(patches[0]);
  else { $("title").textContent = "No patches for this region yet"; $("facts").textContent = `Run tools/label_patches.py ${r}`; }
}

async function counts(p: PatchMeta): Promise<string> {
  if (p.task === "trees") {
    const l = await json<TreeLabels>(`/__labels/${region}/${p.name}.json`);
    const n = l?.trees.length ?? 0;
    return `${p.size_m} m square · ${n} trees${l?.done ? " · finished" : ""}`;
  }
  const l = await json<PointLabels>(`/__labels/${region}/${p.name}.json`);
  return `${Object.keys(l?.labels ?? {}).length} of ${p.count} labelled`;
}

async function renderList() {
  const ul = $("patches");
  ul.innerHTML = "";
  for (const p of patches) {
    const li = document.createElement("li");
    const b = document.createElement("button");
    b.innerHTML = `<div class="name">${KIND_NAME[p.kind] ?? p.kind}</div><div class="meta"></div>`;
    if (cur?.name === p.name) b.classList.add("current");
    b.onclick = () => open(p);
    li.append(b);
    ul.append(li);
    counts(p).then((t) => { (b.querySelector(".meta") as HTMLElement).textContent = t; });
  }
}

function img(url: string): Promise<HTMLImageElement> {
  return new Promise((ok, bad) => { const i = new Image(); i.onload = () => ok(i); i.onerror = bad; i.src = url; });
}

async function open(p: PatchMeta) {
  cur = p; sel = -1;
  const base = `/__labelcache/${region}/${p.name}`;
  if (p.task === "trees") {
    photo = await img(`${base}/photo.jpg`);
    const c = await img(`${base}/chm.png`);
    chmN = c.width;
    const cv = document.createElement("canvas");
    cv.width = cv.height = chmN;
    const g = cv.getContext("2d")!;
    g.drawImage(c, 0, 0);
    chmData = g.getImageData(0, 0, chmN, chmN).data;
    chmImg = cv;
    // colour range from this patch's canopy: crowns differ by a few metres, so stretch over p10..p99
    const hs: number[] = [];
    for (let k = 0; k < chmN * chmN; k += 7) { const h = chmData[k * 4] * (p.chm_step_m ?? 0.2); if (h > 2) hs.push(h); }
    hs.sort((a, b) => a - b);
    chmMin = hs.length ? Math.floor(hs[Math.floor(hs.length * 0.1)]) : 0;
    chmMax = hs.length ? Math.max(chmMin + 4, Math.ceil(hs[Math.floor(hs.length * 0.99)])) : 30;
    paintChm();
    trees = (await json<TreeLabels>(`/__labels/${region}/${p.name}.json`)) ?? { patch: p.name, trees: [], done: false };
    fit();
  } else {
    const meta = await json<{ points: { id: number; x: number; y: number }[] }>(`${base}/patch.json`);
    pointList = meta?.points ?? [];
    points = (await json<PointLabels>(`/__labels/${region}/${p.name}.json`)) ?? { patch: p.name, labels: {} };
    pIdx = pointList.findIndex((q) => !(String(q.id) in points!.labels));
    if (pIdx < 0) pIdx = 0;
    await openPoint();
  }
  header();
  tools();
  help();
  renderList();
  draw();
}

async function openPoint() {
  const q = pointList[pIdx];
  if (!q) return;
  photo = await img(`/__labelcache/${region}/points/${String(q.id).padStart(3, "0")}.jpg`);
  fit();
}

/** CHM as a false-colour image: dark ground, then green to yellow with height (0 .. chmMax m). */
function paintChm() {
  if (!chmImg || !chmData || !cur) return;
  const g = chmImg.getContext("2d")!;
  const out = g.createImageData(chmN, chmN);
  const step = cur.chm_step_m ?? 0.2;
  for (let k = 0; k < chmN * chmN; k++) {
    const h = chmData[k * 4] * step;
    const t = Math.max(0, Math.min(1, (h - chmMin) / Math.max(1, chmMax - chmMin)));
    const o = k * 4;
    if (h < 1) { out.data[o] = 24; out.data[o + 1] = 22; out.data[o + 2] = 30; }
    else { out.data[o] = 40 + 215 * t * t; out.data[o + 1] = 70 + 170 * t; out.data[o + 2] = 40 + 30 * (1 - t); }
    out.data[o + 3] = 255;
  }
  g.putImageData(out, 0, 0);
}

// ------------------------------------------------------------------ view
function resize() {
  const r = canvas.getBoundingClientRect();
  canvas.width = Math.round(r.width * devicePixelRatio);
  canvas.height = Math.round(r.height * devicePixelRatio);
}

function fit() {
  resize();
  if (!photo) return;
  zoom = Math.min(canvas.width / photo.width, canvas.height / photo.height) * 0.96;
  panX = (canvas.width - photo.width * zoom) / 2;
  panY = (canvas.height - photo.height * zoom) / 2;
}

/** patch metres (x east from the west edge, y south from the north edge) <-> screen px */
const mpp = () => cur?.photo_m_px ?? 0.3125;
const toScreen = (x: number, y: number) => [panX + (x / mpp()) * zoom, panY + (y / mpp()) * zoom];
const toPatch = (sx: number, sy: number) => [((sx - panX) / zoom) * mpp(), ((sy - panY) / zoom) * mpp()];

function chmAt(x: number, y: number): number | null {
  if (!chmData || !cur?.chm_m_px) return null;
  const c = Math.floor(x / cur.chm_m_px), r = Math.floor(y / cur.chm_m_px);
  if (c < 0 || r < 0 || c >= chmN || r >= chmN) return null;
  return chmData[(r * chmN + c) * 4] * (cur.chm_step_m ?? 0.2);
}

function draw() {
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  if (!photo || !cur) return;
  ctx.imageSmoothingEnabled = zoom < 2;
  const w = photo.width * zoom, h = photo.height * zoom;
  if (cur.task === "points") {
    ctx.drawImage(photo, panX, panY, w, h);
    const cx = panX + w / 2, cy = panY + h / 2, s = 14 * devicePixelRatio;
    for (const [col, lw] of [["#000", 5], ["#fff", 2]] as const) {
      ctx.strokeStyle = col; ctx.lineWidth = lw * devicePixelRatio;
      ctx.beginPath();
      ctx.moveTo(cx - s * 2, cy); ctx.lineTo(cx - s / 2, cy); ctx.moveTo(cx + s / 2, cy); ctx.lineTo(cx + s * 2, cy);
      ctx.moveTo(cx, cy - s * 2); ctx.lineTo(cx, cy - s / 2); ctx.moveTo(cx, cy + s / 2); ctx.lineTo(cx, cy + s * 2);
      ctx.stroke();
    }
    return;
  }
  if (view !== "lidar") ctx.drawImage(photo, panX, panY, w, h);
  if (view !== "photo" && chmImg) {
    ctx.globalAlpha = view === "both" ? 0.45 : 1;
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(chmImg, panX, panY, w, h);
    ctx.globalAlpha = 1;
  }
  const R = 6 * devicePixelRatio;
  trees?.trees.forEach((t, k) => {
    const [sx, sy] = toScreen(t.x, t.y);
    const col = t.type === "conifer" ? "#5fd4ff" : "#ffd447";
    if (t.r) {
      ctx.strokeStyle = col; ctx.lineWidth = 1.5 * devicePixelRatio; ctx.setLineDash([4 * devicePixelRatio, 3 * devicePixelRatio]);
      ctx.beginPath(); ctx.arc(sx, sy, (t.r / mpp()) * zoom, 0, Math.PI * 2); ctx.stroke(); ctx.setLineDash([]);
    }
    ctx.lineWidth = 4 * devicePixelRatio; ctx.strokeStyle = "rgba(0,0,0,.75)";
    ctx.beginPath(); ctx.arc(sx, sy, R, 0, Math.PI * 2); ctx.stroke();
    ctx.lineWidth = 2 * devicePixelRatio; ctx.strokeStyle = k === sel ? "#fff" : col;
    ctx.beginPath(); ctx.arc(sx, sy, R, 0, Math.PI * 2); ctx.stroke();
    if (t.type === "conifer") { ctx.beginPath(); ctx.moveTo(sx, sy - R * 0.6); ctx.lineTo(sx, sy + R * 0.6); ctx.stroke(); }
  });
}

// ------------------------------------------------------------------ header, tools, help
function header() {
  if (!cur) return;
  $("title").textContent = KIND_NAME[cur.kind] ?? cur.kind;
  if (cur.task === "trees") {
    const types = trees!.trees.reduce((a, t) => (a[t.type]++, a), { broadleaf: 0, conifer: 0 });
    $("facts").textContent = `${cur.size_m} m square at ${(cur.x0! | 0)}, ${(cur.y0! | 0)} · ${trees!.trees.length} trees ` +
      `(${types.broadleaf} broadleaf, ${types.conifer} conifer)${trees!.done ? " · finished" : ""}`;
  } else {
    const n = Object.keys(points!.labels).length;
    const q = pointList[pIdx];
    $("facts").textContent = `Point ${pIdx + 1} of ${pointList.length} · ${n} labelled · 64 m across · at ${q?.x | 0}, ${q?.y | 0}`;
  }
}

function seg<T extends string>(opts: [T, string][], value: T, set: (v: T) => void): HTMLElement {
  const s = document.createElement("div");
  s.className = "seg";
  for (const [v, label] of opts) {
    const b = document.createElement("button");
    b.textContent = label;
    if (v === value) b.classList.add("on");
    b.onclick = () => { set(v); tools(); draw(); };
    s.append(b);
  }
  return s;
}

function tools() {
  const t = $("tools");
  t.innerHTML = "";
  if (!cur) return;
  if (cur.task === "trees") {
    t.append(seg([["broadleaf", "Broadleaf"], ["conifer", "Conifer"]], brush, (v) => (brush = v)));
    t.append(seg([["photo", "Photo"], ["both", "Both"], ["lidar", "Lidar heights"]], view, (v) => (view = v)));
    const r = document.createElement("label");
    r.className = "range";
    r.innerHTML = `Heights ${chmMin} to <input type="range" min="${chmMin + 2}" max="50" value="${chmMax}"> <span>${chmMax} m</span>`;
    const inp = r.querySelector("input")!;
    inp.oninput = () => { chmMax = +inp.value; r.querySelector("span")!.textContent = `${chmMax} m`; paintChm(); draw(); };
    t.append(r);
    const done = document.createElement("button");
    done.className = trees!.done ? "btn" : "btn primary";
    done.textContent = trees!.done ? "Reopen" : "Mark finished";
    done.onclick = () => { trees!.done = !trees!.done; changed(); tools(); };
    t.append(done);
  } else {
    const g = document.createElement("div");
    g.className = "classes";
    const q = pointList[pIdx];
    const have = q ? points!.labels[String(q.id)] : undefined;
    CLASSES.forEach(([k, label], n) => {
      const b = document.createElement("button");
      b.textContent = `${n + 1}  ${label}`;
      if (have === k) b.classList.add("on");
      b.onclick = () => pick(k);
      g.append(b);
    });
    t.append(g);
    const prev = document.createElement("button");
    prev.className = "btn"; prev.textContent = "← Back";
    prev.onclick = () => step(-1);
    t.append(prev);
  }
}

function help() {
  const h = $("help");
  if (cur?.task === "points") {
    h.innerHTML = `<p>Say what is under the cross: press <kbd>1</kbd>–<kbd>8</kbd> or click a class. The next point opens.</p>
      <p>Grass or low plants covers lawns, fields, crops and shrubs under about 1 m. Tree canopy is any tree crown seen from above.</p>
      <p><kbd>←</kbd> goes back one point.</p>`;
  } else {
    h.innerHTML = `<p>Click the top of every tree whose crown you can see from above. Use the lidar heights to separate crowns that merge in the photo.</p>
      <p><kbd>B</kbd> broadleaf, <kbd>C</kbd> conifer: sets the type for new marks. To change a mark, click it first, then press the key.</p>
      <p>Drag a mark to move it. <kbd>Shift</kbd>-drag from a mark to draw its crown size (optional, a few per patch is enough).</p>
      <p>Right-click or <kbd>Delete</kbd> removes a mark. <kbd>V</kbd> cycles photo, both, lidar. Scroll to zoom, drag empty space to pan, <kbd>F</kbd> fits.</p>`;
  }
}

// ------------------------------------------------------------------ editing
function changed() {
  header();
  $("status").textContent = "Saving…";
  clearTimeout(saveTimer);
  saveTimer = window.setTimeout(save, 400);
}

async function save() {
  if (!cur) return;
  const body = cur.task === "trees" ? trees : points;
  if (!body) return;
  body.updated = new Date().toISOString();
  const r = await fetch(`/__labels/${region}/${cur.name}.json`, { method: "POST", body: JSON.stringify(body, null, 1) });
  $("status").textContent = r.ok ? "Saved" : `Not saved: ${await r.text()}`;
  renderList();
}

function hit(sx: number, sy: number): number {
  const R = 10 * devicePixelRatio;
  let best = -1, bd = R;
  trees?.trees.forEach((t, k) => {
    const [x, y] = toScreen(t.x, t.y);
    const d = Math.hypot(x - sx, y - sy);
    if (d < bd) { bd = d; best = k; }
  });
  return best;
}

function pick(cls: string) {
  const q = pointList[pIdx];
  if (!q || !points) return;
  points.labels[String(q.id)] = cls;
  changed();
  step(1);
}

async function step(d: number) {
  pIdx = Math.max(0, Math.min(pointList.length - 1, pIdx + d));
  await openPoint();
  header(); tools(); draw();
}

let drag: { mode: "move" | "radius" | "pan"; k: number; sx: number; sy: number; px: number; py: number } | null = null;
const pos = (e: MouseEvent) => {
  const r = canvas.getBoundingClientRect();
  return [(e.clientX - r.left) * devicePixelRatio, (e.clientY - r.top) * devicePixelRatio];
};

canvas.addEventListener("contextmenu", (e) => {
  e.preventDefault();
  if (cur?.task !== "trees") return;
  const k = hit(...(pos(e) as [number, number]));
  if (k >= 0) { trees!.trees.splice(k, 1); sel = -1; changed(); draw(); }
});

canvas.addEventListener("mousedown", (e) => {
  if (e.button !== 0) return;
  const [sx, sy] = pos(e);
  if (cur?.task !== "trees") { drag = { mode: "pan", k: -1, sx, sy, px: panX, py: panY }; return; }
  const k = hit(sx, sy);
  if (k >= 0) { sel = k; drag = { mode: e.shiftKey ? "radius" : "move", k, sx, sy, px: panX, py: panY }; draw(); return; }
  drag = { mode: "pan", k: -1, sx, sy, px: panX, py: panY };
});

window.addEventListener("mousemove", (e) => {
  const [sx, sy] = pos(e);
  if (cur?.task === "trees") {
    const [x, y] = toPatch(sx, sy);
    const h = chmAt(x, y);
    $("readout").textContent = h == null ? "" : `Canopy height ${h.toFixed(1)} m`;
  }
  if (!drag) return;
  if (drag.mode === "pan") { panX = drag.px + sx - drag.sx; panY = drag.py + sy - drag.sy; draw(); return; }
  const t = trees!.trees[drag.k];
  const [x, y] = toPatch(sx, sy);
  if (drag.mode === "move") { t.x = +x.toFixed(2); t.y = +y.toFixed(2); }
  else t.r = +Math.hypot(x - t.x, y - t.y).toFixed(2);
  draw();
});

window.addEventListener("mouseup", (e) => {
  if (!drag) return;
  const [sx, sy] = pos(e);
  const moved = Math.hypot(sx - drag.sx, sy - drag.sy) > 3;
  if (drag.mode === "pan" && !moved && cur?.task === "trees") {
    const [x, y] = toPatch(sx, sy);
    const S = cur.size_m!;
    if (x >= 0 && y >= 0 && x <= S && y <= S) {
      trees!.trees.push({ x: +x.toFixed(2), y: +y.toFixed(2), type: brush });
      sel = -1;                                  // B / C after placing set the next type, not this mark's
      changed();
    }
  } else if (drag.mode !== "pan" && moved) changed();
  drag = null;
  draw();
});

canvas.addEventListener("wheel", (e) => {
  e.preventDefault();
  const [sx, sy] = pos(e);
  const f = Math.exp(-e.deltaY * 0.0015);
  panX = sx - (sx - panX) * f; panY = sy - (sy - panY) * f; zoom *= f;
  draw();
}, { passive: false });

window.addEventListener("keydown", (e) => {
  if ((e.target as HTMLElement).tagName === "SELECT") return;
  if (cur?.task === "points") {
    const n = +e.key;
    if (n >= 1 && n <= CLASSES.length) pick(CLASSES[n - 1][0]);
    if (e.key === "ArrowLeft") step(-1);
    if (e.key === "ArrowRight") step(1);
    return;
  }
  const k = e.key.toLowerCase();
  if (k === "b" || k === "c") {
    brush = k === "b" ? "broadleaf" : "conifer";
    if (sel >= 0 && trees) { trees.trees[sel].type = brush; changed(); }
    tools(); draw();
  }
  if (k === "v") { view = view === "photo" ? "both" : view === "both" ? "lidar" : "photo"; tools(); draw(); }
  if (k === "f") { fit(); draw(); }
  if ((e.key === "Delete" || e.key === "Backspace") && sel >= 0 && trees) { trees.trees.splice(sel, 1); sel = -1; changed(); draw(); }
});

window.addEventListener("resize", () => { fit(); draw(); });

// ------------------------------------------------------------------ start
const rs = $<HTMLSelectElement>("region");
for (const r of REGIONS) { const o = document.createElement("option"); o.value = o.textContent = r; rs.append(o); }
rs.onchange = () => loadRegion(rs.value);
loadRegion(region);
