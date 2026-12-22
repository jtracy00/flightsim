import { defineConfig } from "vite";
import fs from "node:fs";
import path from "node:path";

// Local file serving for the sim (everything stays on this machine; WORKPLAN 1.4):
//   /regions/<slug>/...        baked regions in ./regions (tools/region.py), served as plain files
//   /assets/...                shared assets in ./public/assets (tree library, ground detail)
//   /__shots/<slug>/<set>.json shot lists for the look-dev harness (reference/regions/shots, tracked in git)
//   POST /__save?name=foo.png  writes the body to renders/foo.png (frame captures for look checks)
// public/data/<aoi> holds the retired UE-pipeline AOIs, loaded only with ?aois=<name> (WORKPLAN 1.2).

const TYPES: Record<string, string> = {
  ".json": "application/json", ".webp": "image/webp", ".png": "image/png", ".jpg": "image/jpeg",
  ".h16z": "application/octet-stream", ".bin": "application/octet-stream", ".glb": "model/gltf-binary",
};

/** Serve files under `dir` at `prefix`, refusing anything that resolves outside it. */
function staticDir(prefix: string, dir: string) {
  const root = path.resolve(dir);
  return (req: any, res: any, next: () => void) => {
    const url = new URL(req.url ?? "", "http://x");
    const rel = decodeURIComponent(url.pathname);
    const file = path.resolve(root, "." + path.posix.normalize("/" + rel));
    if (!file.startsWith(root + path.sep) || req.method !== "GET" && req.method !== "HEAD") return next();
    fs.stat(file, (err, st) => {
      if (err || !st.isFile()) { res.statusCode = 404; res.end(`not found: ${prefix}${rel}`); return; }
      res.setHeader("Content-Type", TYPES[path.extname(file)] ?? "application/octet-stream");
      res.setHeader("Cache-Control", "no-cache");
      // packed regions are read a tile at a time (WORKPLAN 12.1)
      const g = /^bytes=(\d+)-(\d+)$/.exec(req.headers.range ?? "");
      if (g && +g[1] <= +g[2] && +g[2] < st.size) {
        res.statusCode = 206;
        res.setHeader("Content-Range", `bytes ${g[1]}-${g[2]}/${st.size}`);
        res.setHeader("Content-Length", +g[2] - +g[1] + 1);
        fs.createReadStream(file, { start: +g[1], end: +g[2] }).pipe(res);
        return;
      }
      res.setHeader("Content-Length", st.size);
      if (req.method === "HEAD") { res.end(); return; }
      fs.createReadStream(file).pipe(res);
    });
  };
}

export default defineConfig({
  server: { port: 5173, fs: { allow: [".."], strict: false } },
  preserveSymlinks: true,
  plugins: [{
    name: "local-files",
    configureServer(server) {
      server.middlewares.use("/regions", staticDir("/regions", "regions"));
      server.middlewares.use("/__shots", staticDir("/__shots", "reference/regions/shots"));
      // hand labels (label.html): patches cut by tools/label_patches.py, labels saved to reference/labels (tracked)
      server.middlewares.use("/__labelcache", staticDir("/__labelcache", "cache/labels"));
      // blind A/B pairs cut by tools/metrics.py topdown --ab (ab.html, WORKPLAN 4.7); answers go to /__labels
      server.middlewares.use("/__renders", staticDir("/__renders", "renders"));
      server.middlewares.use("/__labels", (req, res, next) => {
        const parts = decodeURIComponent(new URL(req.url ?? "", "http://x").pathname).split("/")
          .map((p) => path.basename(p)).filter((p) => p && p !== "." && p !== "..");
        if (parts.length !== 2 || !parts[1].endsWith(".json")) { res.statusCode = 400; res.end("want /__labels/<region>/<name>.json"); return; }
        const file = path.join("reference", "labels", ...parts);
        if (req.method === "GET") {
          if (!fs.existsSync(file)) { res.statusCode = 404; res.end("{}"); return; }
          res.setHeader("Content-Type", "application/json");
          res.setHeader("Cache-Control", "no-cache");
          res.end(fs.readFileSync(file));
          return;
        }
        if (req.method !== "POST") return next();
        const chunks: Buffer[] = [];
        req.on("data", (c) => chunks.push(c));
        req.on("end", () => {
          const body = Buffer.concat(chunks).toString("utf8");
          try { JSON.parse(body); } catch { res.statusCode = 400; res.end("not JSON"); return; }
          fs.mkdirSync(path.dirname(file), { recursive: true });
          fs.writeFileSync(file + ".tmp", body);
          fs.renameSync(file + ".tmp", file);
          res.end("ok");
        });
      });
      server.middlewares.use("/__save", (req, res) => {
        // name may hold sub-folders (renders/<tag>/<shot>.png); each part is reduced to a plain file name
        const raw = new URL(req.url ?? "", "http://x").searchParams.get("name") ?? "capture.png";
        const parts = raw.split("/").map((p) => path.basename(p)).filter((p) => p && p !== "." && p !== "..");
        const name = path.join(...(parts.length ? parts : ["capture.png"]));
        const chunks: Buffer[] = [];
        req.on("data", (c) => chunks.push(c));
        req.on("end", () => {
          fs.mkdirSync(path.dirname(path.join("renders", name)), { recursive: true });
          fs.writeFileSync(path.join("renders", name), Buffer.concat(chunks));
          res.end("ok");
        });
      });
    },
  }],
} as any);
