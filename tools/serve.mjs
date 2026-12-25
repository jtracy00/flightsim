// Serves a production build of the sim with this checkout's regions, assets and shot lists (WORKPLAN 21.1), so a frozen old
// build and the working one can be flown side by side:
//   node tools/serve.mjs --dist dist --port 5180 --save <folder for captures and timings>
import fs from "node:fs";
import http from "node:http";
import path from "node:path";
import { fileURLToPath } from "node:url";

const arg = (n, d) => { const k = process.argv.indexOf(`--${n}`); return k > 0 ? process.argv[k + 1] : d; };
const repo = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const dist = path.resolve(arg("dist", path.join(repo, "dist"))), save = path.resolve(arg("save", path.join(repo, "renders"))), port = Number(arg("port", 5180));
const TYPES = { ".html": "text/html", ".js": "text/javascript", ".css": "text/css", ".json": "application/json", ".webp": "image/webp", ".avif": "image/avif", ".png": "image/png", ".jpg": "image/jpeg", ".wasm": "application/wasm" };
const ROOTS = [["/regions/", path.join(repo, "regions")], ["/__shots/", path.join(repo, "reference/regions/shots")], ["/", dist], ["/", path.join(repo, "public")]];

const find = (url) => {
  for (const [pre, root] of ROOTS) {
    if (!url.startsWith(pre)) continue;
    const f = path.resolve(root, "." + path.posix.normalize("/" + url.slice(pre.length)));
    if (!f.startsWith(root + path.sep) && f !== root) continue;
    try { const st = fs.statSync(f); if (st.isFile()) return [f, st]; } catch { /* next */ }
  }
};
http.createServer((req, res) => {
  const u = new URL(req.url ?? "/", "http://x"), url = u.pathname === "/" ? "/index.html" : decodeURIComponent(u.pathname);
  if (req.method === "POST" && url === "/__save") {
    const parts = (u.searchParams.get("name") ?? "capture.png").split("/").map((p) => path.basename(p)).filter((p) => p && p !== "." && p !== "..");
    const file = path.join(save, ...(parts.length ? parts : ["capture.png"])), chunks = [];
    req.on("data", (c) => chunks.push(c));
    req.on("end", () => { fs.mkdirSync(path.dirname(file), { recursive: true }); fs.writeFileSync(file, Buffer.concat(chunks)); res.end("ok"); });
    return;
  }
  const hit = req.method === "GET" || req.method === "HEAD" ? find(url) : undefined;
  if (!hit) { res.statusCode = 404; res.end("not found"); return; }
  const [file, st] = hit;
  res.setHeader("Content-Type", TYPES[path.extname(file)] ?? "application/octet-stream");
  res.setHeader("Cache-Control", "no-cache");
  const g = /^bytes=(\d+)-(\d+)$/.exec(req.headers.range ?? "");
  if (g && +g[1] <= +g[2] && +g[2] < st.size) {
    res.writeHead(206, { "Content-Range": `bytes ${g[1]}-${g[2]}/${st.size}`, "Content-Length": +g[2] - +g[1] + 1 });
    fs.createReadStream(file, { start: +g[1], end: +g[2] }).pipe(res);
    return;
  }
  res.setHeader("Content-Length", st.size);
  if (req.method === "HEAD") { res.end(); return; }
  fs.createReadStream(file).pipe(res);
}).listen(port, "localhost", () => console.log(`http://localhost:${port}  build ${dist}  saves to ${save}`));
