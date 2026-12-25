// Streamed world terrain: CDLOD patches over a 655 km quadtree, heights and colour from page arrays of
// resident tiles (tools/webtiles.py). Each patch reads its own data level and, across its morph zone, blends to
// the next coarser data level, so neighbouring LODs and late-arriving tiles meet without cracks or pops.
// Water (NAIP NDWI mask in colour alpha) is shaded here, at the terrain's own (hydro-flattened) height.
// Earth curvature is applied to camera-relative positions. Prepended: frame, atmo_common, render_common.

struct Inst {
  rel: vec4f,   // node SW corner relative to the camera (m), node size (m), LOD level
  hA: vec4f,    // fine height page: layer, column of node SW corner, row of node SW corner, samples per grid unit
  hB: vec4f,    // coarse height page, same layout
  cA: vec4f,    // colour page: layer, texel x of node SW corner, texel y (from the north edge), texels per grid unit
  ex: vec4f,    // x: fade toward the coarse data while a just-arrived fine tile blends in; y: 1 if the colour page has material weights;
                // z: what may lie on this patch (1 a runway, 2 painted lines or stream ribbons);
                // w: the same fade for a just-arrived colour page, negative where the patch has no ring blend
  cB: vec4f,    // the parent level's colour page, same layout: blended in across the morph zone (WORKPLAN 3.3)
};
struct WorldP {
  dec: vec4f,                 // x: metres per height unit, y: offset units, z: earth radius m, w: grid cells per patch
  dbg: vec4f,                 // x: 0 shaded, 1 raw colour, 2 water mask; y: number of holes
  holes: array<vec4f, 4>,     // world rects (min x, min y, max x, max y) drawn by a detailed AOI instead
  morph: array<vec4f, 16>,    // per LOD level: morph start, morph end (m)
  capSun: vec4f,              // xyz: the sun the imagery was flown under (world frame); w: 1 if known
};

@group(1) @binding(0) var<uniform> P: WorldP;
@group(1) @binding(1) var<storage, read> inst: array<Inst>;
@group(1) @binding(2) var hPages: texture_2d_array<u32>;
@group(1) @binding(3) var cPages: texture_2d_array<f32>;
@group(1) @binding(4) var csmp: sampler;
@group(1) @binding(5) var mPages: texture_2d_array<f32>;   // asphalt, concrete, grass, forest floor

// close-range detail (tools/ground_textures.py, CC0 photo scans) and FAA runways near the camera (tools/airfields.py)
struct Rwy {
  a: vec4f,   // end A (world x, y), unit direction A -> B
  b: vec4f,   // length m, half width m, designator number at A, at B
  c: vec4f,   // marking class at A, at B (0 basic, 1 non-precision, 2 precision), displaced threshold A, B (m)
  d: vec4f,   // letter at A, at B (0 none, 10 L, 11 C, 12 R), 1 if concrete
};
struct GroundP {
  tile: array<vec4f, 8>,      // x: tile size m, yzw: mean linear colour of the flattened detail texture
  n: vec4f,                   // x: runways in use, y: detail strength, z: paint gain
  rw: array<Rwy, 16>,
  wi: vec4f,                  // water_info.png: half size m, px m, pixels per side, 1 if present (2: wNhd holds distances)
  ln: vec4f,                  // ground lines window: SW corner x, y, cell m (0: none), cells per side
  fi: vec4f,                  // fields.png: half size m, px m, pixels per side, 1 if present
  fl: vec4f,                  // floor.png: half size m, px m, pixels per side, 1 if present
  pv: vec4f,                  // paved.png: half size m, px m, pixels per side, 1 if present
};
@group(1) @binding(6) var<uniform> G: GroundP;
@group(1) @binding(7) var gCol: texture_2d_array<f32>;
@group(1) @binding(8) var gNrm: texture_2d_array<f32>;
@group(1) @binding(9) var gSmp: sampler;
@group(1) @binding(10) var wInfo: texture_2d<f32>;
struct Seg { ab: vec4f, k: vec4f };   // ends (world m); kind, half width, distance along the line at a, style
@group(1) @binding(11) var<storage, read> lSeg: array<Seg>;
@group(1) @binding(12) var<storage, read> lCell: array<vec2u>;
@group(1) @binding(13) var<storage, read> lIdx: array<u32>;
@group(1) @binding(14) var wNhd: texture_2d<f32>;
@group(1) @binding(15) var fInfo: texture_2d<f32>;
@group(1) @binding(16) var fFloor: texture_2d<f32>;  // forest floor: the photo's sunlit open ground near each 10 m cell (tools/rb/floor.py)   // crop rows: direction, coherence, streak contrast, field weight

// Crop rows (WORKPLAN 6.3): the photo shows a field's planter passes but not the 0.76 m rows, and near the
// camera not even the passes. Returns (albedo factor, slope across the rows for the normal, weight).
fn cropRows(p: vec2f, fw: f32) -> vec3f {
  if (G.fi.w < 0.5 || fw > 0.6) { return vec3f(1.0, 0.0, 0.0); }
  let uv = vec2f(p.x + G.fi.x, G.fi.x - p.y) / (2.0 * G.fi.x);
  if (any(uv < vec2f(0.0)) || any(uv > vec2f(1.0))) { return vec3f(1.0, 0.0, 0.0); }
  // nearest texel for the direction (angles don't interpolate), bilinear weight for the field edge
  let n = G.fi.z;
  let f = textureLoad(fInfo, vec2i(clamp(uv * n, vec2f(0.0), vec2f(n - 1.0))), 0);
  let w = f.a * smoothstep(0.25, 0.45, f.g);
  if (w < 0.01) { return vec3f(1.0, 0.0, 0.0); }
  let a = f.r * 3.14159265;
  let across = vec2f(-sin(a), cos(a));
  let u = dot(p, across);
  // 0.76 m rows (30 in, corn and soybeans in Maryland): a soft ridge/furrow profile
  let ph = fract(u / 0.76);
  let ridge = smoothstep(0.0, 0.35, ph) * (1.0 - smoothstep(0.55, 1.0, ph));
  // only where the photo can't show them: gone by ~0.15 m pixels (~100 m), where its own streaks take over and
  // 0.76 m rows would alias into moire
  let k = oct(0.76, fw) * (1.0 - smoothstep(0.06, 0.15, fw)) * w;
  // the row plants (or ridges) lighter, the furrows darker; streakier where the photo's passes are contrasty
  let amp = (0.22 + 0.25 * saturate(f.b * 3.0)) * k;
  let alb = 1.0 + amp * (ridge - 0.5) * 2.0;
  let slope = (smoothstep(0.0, 0.35, ph) - smoothstep(0.55, 1.0, ph)) * 0.35 * k;
  return vec3f(alb, slope, w);
}   // NHD open-water coverage over the same square as wInfo

@group(1) @binding(17) var nPages: texture_2d_array<f32>;   // slope of the height pages, same layers (slope.wgsl)

const HN: i32 = 259;   // height page samples per side (256 cells + apron)
const CN: f32 = 260.0; // colour page texels per side (258 used, padded to whole compression blocks)

fn hLoad(layer: i32, c: vec2i) -> f32 {
  let v = f32(textureLoad(hPages, clamp(c, vec2i(0), vec2i(HN - 1)), layer, 0).r);
  return (v - P.dec.y) * P.dec.x;
}
// page coords: x = column, y = row (rows run south)
fn hPage(layer: i32, t: vec2f) -> f32 {
  let i = vec2i(floor(t));
  let f = t - floor(t);
  return mix(mix(hLoad(layer, i), hLoad(layer, i + vec2i(1, 0)), f.x),
             mix(hLoad(layer, i + vec2i(0, 1)), hLoad(layer, i + vec2i(1, 1)), f.x), f.y);
}
fn pageCoord(h: vec4f, g: vec2f) -> vec2f { return vec2f(h.y + g.x * h.w, h.z - g.y * h.w); }

struct VOut {
  @builtin(position) pos: vec4f,
  @location(0) world: vec3f,                    // absolute world position (noise, waves)
  @location(1) rel: vec3f,                      // camera-relative, uncurved
  @location(2) huv: vec4f,                      // slope page uv: own page, coarse page
  @location(3) cuv: vec2f,
  @location(4) @interpolate(flat) clayer: i32,
  @location(5) @interpolate(flat) hl: vec3i,    // slope page layers (own, coarse), patch flags (Inst.ex.z)
  @location(6) @interpolate(flat) hasMat: f32,
  @location(7) cuvB: vec2f,
  @location(8) @interpolate(flat) clayerB: i32,
  @location(9) k: vec2f,                        // morph, 0 own level, 1 parent level (at the ring's outer edge): colour, height
};

fn gridHeight(I: Inst, g: vec2f, k: f32) -> f32 {
  let a = hPage(i32(I.hA.x), pageCoord(I.hA, g));
  if (k <= 0.0) { return a; }
  let b = hPage(i32(I.hB.x), pageCoord(I.hB, g));
  return mix(a, b, k);
}

@vertex
fn vs(@location(0) grid: vec2f, @builtin(instance_index) ii: u32) -> VOut {
  let I = inst[ii];
  let cells = P.dec.w;
  let gm = I.rel.z / cells;                      // metres per grid unit
  let m = P.morph[u32(I.rel.w)];
  // morph factor from the unmorphed vertex distance
  let r0 = I.rel.xy + grid * gm;
  let z0 = hPage(i32(I.hA.x), pageCoord(I.hA, grid));
  let d0 = length(vec3f(r0, z0 - F.camPos.z));
  let km = saturate((d0 - m.x) / max(m.y - m.x, 1e-3));
  let k = max(km, I.ex.x);
  let fr = fract(grid * 0.5) * 2.0;
  let g = grid - fr * k;
  let rel2 = I.rel.xy + g * gm;
  let z = gridHeight(I, g, k);
  var o: VOut;
  o.huv = vec4f(pageCoord(I.hA, g), pageCoord(I.hB, g)) / f32(HN) + 0.5 / f32(HN);
  o.hl = vec3i(i32(I.hA.x), i32(I.hB.x), i32(I.ex.z));
  let rel = vec3f(rel2, z - F.camPos.z);
  // earth curvature: the surface drops d^2 / 2R below the camera's tangent plane
  // (not in shadow passes: lookups use uncurved positions, so the map must match them)
  let drop = select(dot(rel2, rel2) / (2.0 * P.dec.z), 0.0, F.isShadow > 0.5);
  o.pos = F.viewProj * vec4f(rel.xy, rel.z - drop, 1.0);
  o.rel = rel;
  o.world = vec3f(F.camPos.xy + rel2, z);
  o.cuv = vec2f(I.cA.y + g.x * I.cA.w, I.cA.z - g.y * I.cA.w) / CN;
  o.clayer = i32(I.cA.x);
  o.cuvB = vec2f(I.cB.y + g.x * I.cB.w, I.cB.z - g.y * I.cB.w) / CN;
  o.clayerB = i32(I.cB.x);
  o.k = vec2f(select(max(km, I.ex.w), -I.ex.w, I.ex.w < 0.0), k);
  o.hasMat = I.ex.y;
  return o;
}

// ---------------------------------------------------------------- water (WORKPLAN 6.6: looks by NHD type)
// Water info at a point (tools/rb/water.py): type (0 unknown, 1 stream, 2 river, 3 pond, 4 lake, 5 bay, 6 marsh,
// 7 veto), flow direction, distance to the shore (m, coarse: the raster's own resolution).
struct WInfo { t: i32, nhd: f32, edge: f32 };       // open water 0..1; how far out from its edge, 0..1 over ~3 m
fn winfo(p: vec2f) -> WInfo {
  var w: WInfo;
  w.t = 0; w.nhd = 0.0; w.edge = 0.0;
  if (G.wi.w < 0.5) { return w; }
  let uv = (vec2f(p.x, -p.y) + G.wi.x) / (2.0 * G.wi.x);
  if (any(uv < vec2f(0.0)) || any(uv > vec2f(1.0))) { return w; }
  let c = clamp(vec2i(uv * G.wi.z), vec2i(0), vec2i(i32(G.wi.z) - 1));
  w.t = i32(round(textureLoad(wInfo, c, 0).r * 255.0));
  w.nhd = textureSampleLevel(wNhd, csmp, uv, 0.0).r;
  if (G.wi.w > 1.5) { let d = (w.nhd - 0.5) * 16.0; w.nhd = saturate(0.5 + d / 1.6); w.edge = saturate(d / 3.0); }     // (tools/rb/water.py shoreline)
  else { w.edge = smoothstep(0.5, 0.98, w.nhd); }
  return w;
}
// flow direction (xy) and shore distance (z), bilinear (the type is nearest); only looked up where there is water
fn wflow(p: vec2f) -> vec3f {
  if (G.wi.w < 0.5) { return vec3f(0.0, 0.0, 1e4); }
  let uv = (vec2f(p.x, -p.y) + G.wi.x) / (2.0 * G.wi.x);
  if (any(uv < vec2f(0.0)) || any(uv > vec2f(1.0))) { return vec3f(0.0, 0.0, 1e4); }
  let q = textureSampleLevel(wInfo, csmp, uv, 0.0);
  return vec3f((q.gb * 255.0 - 128.0) / 127.0, q.a * q.a * 1024.0);
}

struct WLook { rough: f32, flow: f32, blur: f32, depthM: f32, shallow: vec3f, deep: vec3f, foam: f32 };
fn wlook(t: i32, shore: f32) -> WLook {
  var L: WLook;
  // defaults: bay / estuary (and water the NHD doesn't type): a dark, slightly green estuary tone, wind lanes
  L.rough = 1.0; L.flow = 0.0; L.blur = 1.0; L.depthM = 60.0; L.foam = 1.0;
  L.deep = vec3f(0.030, 0.052, 0.060); L.shallow = vec3f(0.060, 0.075, 0.062);
  if (t == 3) {        // pond: near still, sharp reflections, tea-dark with a green-brown margin
    L.rough = 0.12; L.blur = 0.25; L.depthM = 8.0; L.foam = 0.0;
    L.deep = vec3f(0.018, 0.026, 0.020); L.shallow = vec3f(0.050, 0.055, 0.034);
  } else if (t == 4) { // lake / reservoir: wind waves growing with fetch (shore distance as its proxy)
    L.rough = mix(0.25, 0.8, saturate(shore / 300.0)); L.blur = mix(0.4, 0.9, saturate(shore / 300.0)); L.depthM = 25.0;
    L.foam = 0.5;
    L.deep = vec3f(0.022, 0.040, 0.042); L.shallow = vec3f(0.060, 0.068, 0.048);
  } else if (t == 2) { // river: flow-aligned ripples, turbid
    L.rough = 0.6; L.flow = 1.0; L.blur = 0.7; L.depthM = 15.0; L.foam = 0.3;
    L.deep = vec3f(0.035, 0.045, 0.038); L.shallow = vec3f(0.075, 0.072, 0.052);
  } else if (t == 1) { // stream / creek: small, brown, mostly under canopy
    L.rough = 0.45; L.flow = 1.0; L.blur = 0.5; L.depthM = 2.0; L.foam = 0.0;
    L.deep = vec3f(0.030, 0.030, 0.020); L.shallow = vec3f(0.070, 0.062, 0.042);
  } else if (t == 6) { // marsh: still, dark, low glint
    L.rough = 0.2; L.blur = 0.5; L.depthM = 3.0; L.foam = 0.0;
    L.deep = vec3f(0.022, 0.030, 0.020); L.shallow = vec3f(0.050, 0.058, 0.035);
  }
  return L;
}

// Sea state (src/ocean.ts): slopes of a wind sea in three periodic patches; rg mean slope, ba mean square, mipped.
@group(1) @binding(18) var seaT: texture_2d_array<f32>;
const SEA_L = vec3f(231.0, 53.0, 11.3);
const SEA_WIND = vec2f(0.80, 0.60);
@group(1) @binding(19) var gRel: texture_2d_array<f32>;   // tussocks, clods and stones: heights, slopes (tools/ground_textures.py)
@group(1) @binding(20) var pMap: texture_2d<f32>;         // where pavement is plausible (tools/rb/paved.py)
struct Sea { m: vec2f, v: vec2f };        // slope at the pixel, and the variance of the slopes inside it
fn sea(rel: vec2f, dx: vec2f, dy: vec2f, w: vec3f, drift: vec2f) -> Sea {
  var o: Sea;
  for (var c = 0; c < 3; c++) {
    if (w[c] <= 0.0) { continue; }
    let L = SEA_L[c];
    let q = textureSampleGrad(seaT, gSmp, fract((F.camPos.xy - drift) / L) + rel / L, c, dx / L, dy / L);
    o.m += w[c] * q.xy;
    o.v += w[c] * w[c] * max(q.zw - q.xy * q.xy, vec2f(0.0));
  }
  return o;
}

// Water lit by what it is: a rough mirror. The slopes the pixel resolves tilt it, the ones it doesn't widen it: sky
// reflection and Fresnel averaged over the slopes facing the eye, sun glitter from the slope statistics (Cox and
// Munk), and the light coming back out of the water itself.
// Lamps ashore in the waves: rough water smears each into a column toward the eye. The lamp maps stand for the lamps (what
// lights the ground there comes from them); looked up along the mirrored ray, a step at a time, farther ones coarser.
fn lampsOnWater(world: vec3f, V: vec3f, sv: f32) -> vec3f {
  if (F.wx[4].w <= 0.0) { return vec3f(0.0); }
  let vh = length(V.xy);
  let away = -V.xy / max(vh, 1e-3); let ev = V.z / max(vh, 0.05);
  let s2 = max(sv * sv, 0.0016);
  if (ev * ev * 0.125 > 6.0 * s2) { return vec3f(0.0); }            // too steep: no facet sends them up here
  var c = vec3f(0.0); var s = 20.0;
  // each pixel starts elsewhere within the steps, in an even pattern
  let px = F.viewProj * vec4f(world - F.camPos, 1.0); let q = (px.xy / px.w * 0.5 + 0.5) * F.viewport;
  let j = 1.0 + 0.65 * fract(52.9829189 * fract(dot(floor(q), vec2f(0.06711056, 0.00583715))) + 0.35 * h21(floor(q)));
  for (var k = 0; k < 10; k++) {
    let d = s * j; let m = 0.5 * (ev - 10.0 / d);                   // the tilt that sends a lamp 10 m up to the eye
    let l = select(select(1u, 2u, d > 250.0), 3u, d > 1800.0); let W = F.lamp[l];
    let u = (world.xy + away * d - W.xy) / max(W.z, 1.0);
    if (max(abs(u.x), abs(u.y)) < 0.99) { c += lampMap(l, world.xy + away * d).rgb * exp(-0.5 * m * m / s2); }
    s *= 1.65;
  }
  let fr = 0.02 + 0.98 * pow(1.0 - saturate(max(V.z, sv)), 5.0);
  return c * fr * 0.0065 / sqrt(s2) * F.wx[4].w;
}
fn water(world: vec3f, rel: vec3f, V: vec3f, fw: f32, dx: vec2f, dy: vec2f, tint: vec3f, sh: f32, L: WLook, flow: vec2f, shore: f32) -> vec3f {
  let p = world.xy - floor(world.xy / 8192.0) * 8192.0;
  let up = SEA_WIND; let ac = vec2f(-up.y, up.x);
  // gusts: cat's paws of ruffled water with slicker lanes between, stretched and drifting downwind
  let g = vec2f(dot(p, up) - F.time * 3.0, dot(p, ac));
  let gust = 0.62 * vn(g * vec2f(1.0 / 520.0, 1.0 / 210.0)) + 0.38 * vn(g * vec2f(1.0 / 130.0, 1.0 / 55.0) + 7.3);
  let slick = smoothstep(0.50, 0.85, fbm(g * vec2f(1.0 / 900.0, 1.0 / 120.0) + 3.7));
  var wind = mix(0.72, 1.18, smoothstep(0.15, 0.85, gust)) * mix(1.0, 0.6, slick) * L.rough;
  // waves need room to grow: long ones only well off the shore
  let open = saturate(shore / 220.0);
  let w = wind * vec3f(open * open, mix(0.35, 1.0, saturate(shore / 60.0)), 1.0);
  var S: Sea;
  if (L.flow > 0.5 && dot(flow, flow) > 0.01) {
    // carried by the current: two copies slid along it, crossfaded before either has gone far
    let t0 = F.time / 6.0; let f0 = fract(t0); let f1 = fract(t0 + 0.5);
    let A = sea(rel.xy, dx, dy, w * vec3f(0.0, 0.5, 1.0), flow * f0 * 4.0 + vec2f(3.1, 7.7) * floor(t0));
    let B = sea(rel.xy, dx, dy, w * vec3f(0.0, 0.5, 1.0), flow * f1 * 4.0 + vec2f(5.3, 1.9) * floor(t0 + 0.5));
    let k = abs(f0 * 2.0 - 1.0);
    let n1 = 1.0 / sqrt(k * k + (1.0 - k) * (1.0 - k));
    S.m = (A.m * (1.0 - k) + B.m * k) * n1; S.v = (A.v * (1.0 - k) + B.v * k);
  } else { S = sea(rel.xy, dx, dy, w, vec2f(0.0)); }
  // ripples shorter than the patches carry (under ~9 cm), and the sun's own width
  let var2 = S.v + vec2f(0.0035 * wind * wind + 0.00004 + 0.006 * F.wx[2].x);     // drops pock the surface
  let vh = V.xy / max(length(V.xy), 1e-3);
  let sv = sqrt(dot(var2, vh * vh));
  // sky: three facets across the slopes toward and away from the eye, by how much of each it sees
  var skyC = vec3f(0.0); var fr = 0.0; var ws = 0.0;
  for (var k = -1; k <= 1; k++) {
    let m = S.m + vh * (f32(k) * 1.55 * sv);
    let N = normalize(vec3f(-m, 1.0));
    let c = dot(N, V);
    let wk = select(0.21, 0.58, k == 0) * max(c, 0.0) / N.z + 1e-5;
    let f = 0.02 + 0.98 * pow(1.0 - saturate(c), 5.0);
    var R = reflect(-V, N);
    // a ray sent down meets the next wave, which shows it the sky a little higher
    R = normalize(vec3f(R.xy, abs(R.z) + 0.012 + 0.5 * sv * smoothstep(0.25, 0.0, R.z)));
    skyC += skyRadiance(R) * f * wk; fr += f * wk; ws += wk;
  }
  skyC /= ws; fr /= ws;
  // sun glitter: the share of slopes that mirror the sun to the eye
  let H = normalize(V + F.sunDir);
  let zh = -H.xy / max(H.z, 1e-3) - S.m;
  let pd = exp(-0.5 * (zh.x * zh.x / var2.x + zh.y * zh.y / var2.y)) / (2.0 * PI * sqrt(var2.x * var2.y));
  let fh = 0.02 + 0.98 * pow(1.0 - saturate(dot(V, H)), 5.0);
  let hz2 = H.z * H.z;
  let glint = min(fh * pd / (4.0 * max(V.z, 0.06 + 0.5 * sv) * hz2 * hz2), 40.0);
  let E = sunLight(world.z);
  // out of the water: sun and sky scattered back, a little more through the faces turned to the sun
  let face = 1.0 + 1.6 * clamp(dot(S.m, -F.sunDir.xy), -0.25, 0.25);
  let body = tint * (1.0 - fr) * face;
  // in shade (13.12): sunlight entering the lit water around scatters in sideways, and what casts the shade stands
  // over the water, so the sky's share is smaller and partly leaves. Lit by blue sky alone, a creek under trees was navy
  let shade0 = 1.0 - sh;
  let skyA = atmo.skyAmbient.rgb;
  let amb = mix(skyA, dot(skyA, vec3f(0.2126, 0.7152, 0.0722)) * vec3f(1.0, 1.05, 0.88), 0.7 * shade0);
  let deep = body / PI * E * max(F.sunDir.z, 0.0) * mix(0.24, 1.0, sh) + body * amb;
  let skyL = dot(skyC, vec3f(0.2126, 0.7152, 0.0722));
  return deep + lampsOnWater(world, V, sv) + mix(skyC, skyL * vec3f(0.62, 0.72, 0.52), 0.6 * shade0) + E * glint * sh;
}

// ---------------------------------------------------------------- ground lines (WORKPLAN 6.1, 6.6; src/lines.ts)
// st: how far outside the roadway of the nearest city street (m, negative on it; 99: none), its sidewalk's width, metres along
// and across it; cross: a crosswalk's bars
struct LineHit { paint: f32, yellow: f32, ribbon: f32, st: vec4f, cross: f32, dir: vec2f };
fn dashOn(u: f32, pat: i32, fw: f32) -> f32 {
  if (pat == 1) { let ph = u % 12.0; return band(ph, 1.5, 1.5, fw); }        // 3 m on, 9 m off
  if (pat == 2) { let ph = u % 1.2; return band(ph, 0.3, 0.3, fw); }         // dotted
  return 1.0;
}
fn groundLines(p: vec2f, fw: f32) -> LineHit {
  var h: LineHit; h.st = vec4f(99.0, 0.0, 0.0, 0.0);
  if (G.ln.z <= 0.0) { return h; }
  let c = vec2i(floor((p - G.ln.xy) / G.ln.z));
  let n = i32(G.ln.w);
  if (any(c < vec2i(0)) || any(c >= vec2i(n))) { return h; }
  let cell = lCell[c.y * n + c.x];
  for (var k = 0u; k < cell.y; k++) {
    let s = lSeg[lIdx[cell.x + k]];
    let a = s.ab.xy; let b = s.ab.zw;
    let ab = b - a;
    let L2 = max(dot(ab, ab), 1e-6);
    let t = saturate(dot(p - a, ab) / L2);
    let d = p - a - ab * t;
    let dist = length(d);
    let hw = s.k.y;
    let kind0 = i32(s.k.x);
    if (STREETS && (kind0 == 20 || kind0 > 24)) {
      let along = dot(p - a, ab) / L2;
      if (((kind0 == 25 || kind0 == 35) && along < 0.0) || (kind0 >= 30 && along > 1.0)) { continue; }
      let sd = dist - hw;
      if (sd < h.st.x) {
        let L = sqrt(L2); let td = ab / L; let r = p - a;
        let o = h.st.x;
        h.st = vec4f(sd, s.k.w, s.k.z + dot(r, td), td.x * r.y - td.y * r.x); h.dir = td;
        if (o < 3.0) { let q = max(3.0 - abs(o - sd), 0.0) / 3.0; h.st.x -= q * q * 0.75; }       // corners rounded
      } else if (sd < 3.0) { let q = max(3.0 - (sd - h.st.x), 0.0) / 3.0; h.st.x -= q * q * 0.75 * step(sd, 2.99); }
      continue;
    }
    if (STREETS && kind0 == 21) {
      let L = sqrt(L2); let td = ab / L; let r = p - a; let u = dot(r, td); let v = td.x * r.y - td.y * r.x;
      if (abs(v) > hw - 0.4 + fw || u < -fw || u > L + fw) { continue; }
      let W = 2.0 * hw - 0.8; let n = max(2.0, floor(W / 1.25)); let q = fract((v + 0.5 * W) / W * n) - 0.5;
      h.cross = max(h.cross, saturate((0.31 - abs(q) * W / n) / fw + 0.5) * band(u, 0.5 * L, 0.5 * L, fw));
      continue;
    }
    if (dist > hw + 1.5 + fw) { continue; }
    let kind = i32(s.k.x);
    if (kind == 11) {
      let st = i32(s.k.w);
      let u = s.k.z + t * sqrt(L2);
      var cov = 0.0;
      if ((st & 8) != 0) { cov = max(band(dist, 0.2, hw, fw), 0.0); }   // double line: two stripes 0.3 m apart
      else { cov = band(dist, 0.0, hw, fw); }
      cov *= dashOn(u, (st >> 1) & 3, fw);
      // the stripe has square ends at its segment ends only where the line ends (t in 0..1 already clamps)
      if (cov > h.paint) { h.paint = cov; h.yellow = f32(st & 1); }
    } else if (kind == 1 || kind == 2) {
      // stream ribbon: soft banks over ~0.6 m, width wobbling along the stream
      let w = hw * (0.8 + 0.4 * vn(p * 0.15));
      h.ribbon = max(h.ribbon, smoothstep(w + 0.3 + fw, w - 0.3, dist));
    }
  }
  return h;
}

// ---------------------------------------------------------------- close-range ground materials
// Generic: every material starts from the photo's own colour and only adds detail the photo cannot resolve,
// each octave faded by the pixel footprint (oct), so from altitude the result is the photo exactly.
fn lum3(c: vec3f) -> f32 { return dot(c, vec3f(0.3, 0.59, 0.11)); }

// Photo-scanned detail for one material: two samples at different rotations/scales, blended by low-frequency
// noise so the 1-2 m tile never repeats visibly. Returns colour ratio (detail / its mean, 1 on average and at
// distance through the mips), normal slope (xy) and roughness.
struct Det { r: vec3f, s: vec2f, rough: f32 };
fn gdet(k: i32, p: vec2f, dx: vec2f, dy: vec2f) -> Det {
  let T = G.tile[k];
  let t = T.x;
  // a pixel wider than the tile averages all of it: ratio 1, no slope, mean roughness, without the four lookups
  if (min(dot(dx, dx), dot(dy, dy)) > t * t) {
    var m: Det;
    m.r = vec3f(1.0); m.s = vec2f(0.0); m.rough = textureSampleLevel(gNrm, gSmp, vec2f(0.5), k, 10.0).b;
    return m;
  }
  let u1 = p / t;
  let ca = 0.8253; let sa = 0.5646;   // 34.4 degrees
  let rot = mat2x2f(ca, sa, -sa, ca);
  let s2 = 1.0 / (t * 0.79);
  let u2 = rot * p * s2 + vec2f(0.37, 0.71);
  let w = smoothstep(0.3, 0.7, vn(p / (t * 2.7) + f32(k) * 7.3));
  let c1 = textureSampleGrad(gCol, gSmp, u1, k, dx / t, dy / t).rgb;
  let c2 = textureSampleGrad(gCol, gSmp, u2, k, rot * dx * s2, rot * dy * s2).rgb;
  let n1 = textureSampleGrad(gNrm, gSmp, u1, k, dx / t, dy / t);
  let n2 = textureSampleGrad(gNrm, gSmp, u2, k, rot * dx * s2, rot * dy * s2);
  var d: Det;
  d.r = mix(c1, c2, w) / max(T.yzw, vec3f(1e-3));
  // GL normal maps: green points up the image, and image rows run along +y here, so flip y
  let s1 = vec2f(n1.r * 2.0 - 1.0, 1.0 - n1.g * 2.0);
  let sB = vec2f(n2.r * 2.0 - 1.0, 1.0 - n2.g * 2.0);
  let sB0 = vec2f(ca * sB.x - sa * sB.y, sa * sB.x + ca * sB.y);   // back to world axes (inverse of rot)
  d.s = mix(s1, sB0, w);
  d.rough = mix(n1.b, n2.b, w);
  return d;
}
// apply a detail ratio with a given amount of its own colour (0 = luminance only)
fn applyDet(base: vec3f, r: vec3f, chroma: f32, k: f32) -> vec3f {
  let rl = dot(r, vec3f(0.3, 0.59, 0.11));
  return base * mix(vec3f(1.0), mix(vec3f(rl), r, chroma), k);
}

// Photo shadows (WORKPLAN 5B.4): the ortho bakes in the shade of buildings and trees, dark and blue (lit by sky
// alone). The renderer casts its own shadows, so a baked one doubles up and a shaded NYC street read navy. Dark
// pixels whose blue outweighs their red are lifted toward a neutral, sunlit tone; forest canopy is left alone
// (its dark gaps are the crown relief).
fn deshadow(o: vec3f, keep: f32) -> vec3f {
  let lo = lum3(o);
  let blue = saturate((o.b - o.r) / max(lo, 1e-4) * 1.5);
  let s = smoothstep(0.075, 0.025, lo) * blue * (1.0 - keep);
  let lit = vec3f(min(lo * 2.6, 0.11)) * vec3f(1.02, 1.0, 0.96);
  return mix(o, lit, s);
}

// false in the pipeline for patches outside the lines' window (world.ts), true near the camera
const LINES = true;
// false where the region has no fitted city streets
const STREETS = true;
struct Ground { alb: vec3f, rough: f32, s: vec2f };
// A city street from its fitted section (Phase 20): asphalt laid and dug up again in strips and squares along the street, tar in
// the joints, darker where wheels and oil go, iron covers, a kerb of granite with its gutter, flagged sidewalks. The photo there
// is a redrawn 0.3 m picture of the same section and carries on where this fades out.
fn cityStreet(g0: Ground, h: LineHit, p: vec2f, fw: f32, dx: vec2f, dy: vec2f, paved: f32) -> Ground {
  var g = g0; let sd = h.st.x; let u = h.st.z; let v = h.st.y; let y = h.st.w;
  let lot = 5.0 * paved;                       // flagged on to the building line, where that is paved too
  if (sd > v + 0.6 + lot) { return g; }
  let q = vec2f(u, y);
  if (sd < 0.0) {
    let d = gdet(0, p, dx, dy);
    var t = 1.0 + (fbmN(p * 0.045 + 3.0, 2) - 0.5) * 0.12 + (vn(p * 0.6) - 0.5) * 0.03 * oct(0.8, fw);
    // utility cuts: 14 m stretches, some with a trench along the street, some with a square patch
    let c = floor(u / 14.0); let k = h21(vec2f(c, floor(h.dir.x * 40.0) + 7.0)); let k2 = fract(k * 57.3); let k3 = fract(k * 191.7);
    let lane = (k2 - 0.5) * 9.0; let pu = u - (c + 0.5) * 14.0; let wv = mix(0.5, 1.5, k3);
    let hu = select(mix(1.0, 3.2, k3), 7.2, k > 0.62);
    let e = max(abs(pu) - hu, abs(y - lane) - wv);
    if (k > 0.30) {
      t *= mix(1.0, select(0.80, 1.13, k2 > 0.62), saturate(0.5 - e / max(fw, 0.02)));
      t *= 1.0 - 0.42 * saturate((0.035 - abs(e)) / max(fw, 0.02) + 0.5) * oct(0.3, fw);
    }
    // sealed cracks wander across; wheels polish, the middle of a lane takes the oil
    let cr = abs(y * 0.35 + 0.9 * (vn(vec2f(u * 0.22, c)) + 0.10 * vn(vec2f(u * 2.6, y * 2.0)) - 0.55) - (k3 - 0.5) * 3.0);
    t *= 1.0 - 0.22 * saturate((0.012 + 0.012 * vn(p * 5.0) - cr) / max(fw * 0.35, 0.006) + 0.3) * step(0.72, k2) * oct(0.15, fw);
    let ln = abs(fract(y / 3.3 + 0.5) - 0.5) * 3.3;
    t *= 1.0 - 0.09 * smoothstep(0.55, 0.1, ln) * oct(1.6, fw);
    var alb = vec3f(0.108, 0.108, 0.107) * t;
    alb = applyDet(alb, d.r, 0.3, G.n.y);
    let mc = floor(u / 27.0); let mr = distance(q, vec2f((mc + 0.2 + 0.6 * h21(vec2f(mc, 3.0))) * 27.0, (h21(vec2f(mc, 9.0)) - 0.5) * 5.0));
    let iron = saturate((0.40 - mr) / fw + 0.5) * oct(0.6, fw);
    alb = mix(alb, vec3f(0.055, 0.05, 0.046) * (0.75 + 0.5 * step(0.5, fract(mr * 9.0))), iron);
    alb *= 1.0 - 0.30 * smoothstep(-0.42, -0.10, sd);                                             // gutter
    let wear = 0.60 + 0.40 * smoothstep(0.30, 0.60, vn(p * 3.1) * 0.6 + vn(p * 11.0) * 0.4);
    alb = mix(alb, vec3f(0.62, 0.62, 0.59), h.cross * wear * 0.92);
    g.alb = alb; g.rough = mix(0.86, d.rough, 0.5); g.s = d.s * 0.7;
    return g;
  }
  let d = gdet(1, p, dx, dy);
  let kerb = saturate((0.17 - sd) / fw + 0.5);
  let sl = vec2f(u, sd - 0.17) / 1.52; let cell = floor(sl);
  let jt = abs(fract(sl) - 0.5); let joint = saturate((max(jt.x, jt.y) - 0.5) * 1.52 / fw + 0.9) * oct(0.30, fw);
  let r = h21(cell + 11.0 * floor(h.dir.x * 9.0));
  var alb = vec3f(0.245, 0.238, 0.222) * (0.88 + 0.20 * r * oct(1.6, fw) + 0.14 * (vn(p * 0.25) - 0.5));
  alb *= 1.0 - 0.34 * step(0.93, r) * oct(1.6, fw);
  alb *= 1.0 - 0.45 * joint;
  if (fw < 0.12) { let gc = floor(p / 0.42); let gd = length(p - (gc + 0.2 + 0.6 * vec2f(h21(gc), h21(gc + 3.7))) * 0.42); alb *= 1.0 - 0.5 * saturate((0.022 - gd) / fw + 0.5) * step(0.72, h21(gc + 8.0)) * oct(0.12, fw); }      // old gum
  alb = applyDet(alb, d.r, 0.2, G.n.y);
  alb = mix(alb, vec3f(0.30, 0.295, 0.28) * (0.9 + 0.1 * step(0.03, fract(u / 1.8))), kerb);
  alb *= 1.0 - 0.55 * saturate((0.05 - sd) / fw + 0.5) * oct(0.25, fw);                              // the kerb's face, in shade
  let k = max(saturate((v + 0.3 - sd) / 0.6), paved * saturate((v + 0.5 + lot - sd) / 1.5));
  g.alb = mix(g.alb, alb, k); g.rough = mix(g.rough, 0.85, k); g.s = mix(g.s, d.s * 0.6, k);
  return g;
}

// Relief between the scans (a few cm) and the photo (0.3 m), 14.1. Two copies of the 24 m tile, one turned and larger, swap
// over in patches. h: grass, soil (0 at the mean, ~+-3 deviations at +-1), dry patches, slow tone; sg, ss: their slopes
struct Relief { h: vec4f, sg: vec2f, ss: vec2f };
const REL_M: f32 = 24.0;
fn relief(p: vec2f, dx: vec2f, dy: vec2f) -> Relief {
  let ca = 0.7986; let sa = 0.6018;   // 37 degrees
  let rot = mat2x2f(ca, sa, -sa, ca);
  let s1 = 1.0 / REL_M; let s2 = s1 * 0.71;
  let w = smoothstep(0.35, 0.65, vn(p / 17.0 + 3.7));
  var r: Relief;
  var h = vec4f(0.0); var s = vec4f(0.0);
  if (w < 0.999) {
    h = (textureSampleGrad(gRel, gSmp, p * s1, 0, dx * s1, dy * s1) * 2.0 - 1.0) * (1.0 - w);
    s = (textureSampleGrad(gRel, gSmp, p * s1, 1, dx * s1, dy * s1) * 2.0 - 1.0) * 1.5 * (1.0 - w);
  }
  if (w > 0.001) {
    let q = rot * p * s2 + vec2f(0.31, 0.57); let qx = rot * dx * s2; let qy = rot * dy * s2;
    h += (textureSampleGrad(gRel, gSmp, q, 0, qx, qy) * 2.0 - 1.0) * w;
    let t = (textureSampleGrad(gRel, gSmp, q, 1, qx, qy) * 2.0 - 1.0) * 1.5 * w;
    s += vec4f(ca * t.x + sa * t.y, ca * t.y - sa * t.x, ca * t.z + sa * t.w, ca * t.w - sa * t.z);
  }
  r.h = h; r.sg = s.xy; r.ss = s.zw;
  return r;
}
// Soil is never purple: where the photo's colour stretch leaves blue at or over green, take it down to an earth hue at the
// same brightness (grass.wgsl does the same to its blades)
fn earth(o: vec3f) -> vec3f {
  let b = min(o.b, o.g * 0.86);
  let g = max(o.g, 0.5 * (o.r + b));
  let q = vec3f(o.r, g, b);
  return q * lum3(o) / max(lum3(q), 1e-4);
}
// fbm of its first n octaves, the rest at their mean
fn fbmN(q0: vec2f, n: i32) -> f32 {
  var q = q0; var a = 0.5; var s = 0.0;
  for (var k = 0; k < n; k++) { s += a * vn(q); q = q * 2.03 + 17.1; a *= 0.5; }
  return s + a - 0.03125;
}
// how dry the grass in the photo is: 0 green, 1 straw
fn dryness(o: vec3f) -> f32 { return 1.0 - smoothstep(0.98, 1.16, o.g / max(o.r, 1e-4)); }

// o: photo albedo; m: material weights; slab: 1 where concrete fills its ~10 m neighbourhood (aprons, pads)
fn ground(o: vec3f, m: vec4f, slab: f32, p: vec2f, fw: f32, dx: vec2f, dy: vec2f) -> Ground {
  let lo = lum3(o);
  let wo = saturate(1.0 - (m.r + m.g + m.b + m.a));
  let tot = max(m.r + m.g + m.b + m.a + wo, 1e-3);
  let k = G.n.y;
  var g: Ground;
  g.alb = vec3f(0.0); g.rough = 0.0; g.s = vec2f(0.0);
  if (m.r > 0.01) {
    // asphalt: the photo tone, neutralised (photo tints come from cars, paint, shade), real aggregate on top
    let d = gdet(0, p, dx, dy);
    // tone: measured lot (Rockville, sun) is blue-neutral (111,110,112); the NAIP tint is warm, so mostly drop it
    var asph = mix(o, vec3f(lo), 0.85) * vec3f(0.97, 0.985, 1.02) * 0.76;
    // mid-scale structure the photo blur removes (real lot p5/p95 64/149 at 10-40 m): seal-coat and patch
    // repairs (darker, sharp-edged), lighter ravelled aggregate, oil drips, and polished wheel tracks
    // every term below fades out by oct(<= 1 m, fw): none of it is computed for wider pixels
    if (fw < 1.0) {
      let patchN = fbm(p * 0.11 + 4.0);
      let patchE = smoothstep(0.60, 0.63, patchN);                       // sharp-edged repair patches
      asph *= mix(1.0, 0.88, patchE * oct(1.0, fw));
      if (fw < 0.4) { asph *= 1.0 + 0.14 * smoothstep(0.45, 0.75, fbm(p * 0.6 + 9.0)) * (1.0 - patchE) * oct(0.4, fw); }
      var tone = 1.0;
      if (fw < 0.8) { tone += (fbm(p * 0.35 + 2.0) - 0.5) * 0.16 * oct(0.8, fw); }
      if (fw < 0.25) { tone += (vn(p * 2.2 + 6.0) - 0.5) * 0.25 * oct(0.25, fw); }
      asph *= tone;
      let oilC = floor(p / 2.6);
      let oilP = p - (oilC + 0.5) * 2.6 - (vec2f(h21(oilC), h21(oilC + 5.3)) - 0.5) * 1.6;
      let oil = (1.0 - smoothstep(0.15, 0.55 + 0.4 * h21(oilC + 1.7), length(oilP * vec2f(1.0, 1.6)))) * step(0.72, h21(oilC + 9.9));
      asph *= 1.0 - 0.45 * oil * (0.6 + 0.4 * vn(p * 3.0)) * oct(0.3, fw);
    }
    asph = applyDet(asph, d.r, 0.3, k);
    if (fw < 0.06) { asph *= 1.0 - 0.12 * (1.0 - smoothstep(0.0, 0.02, crack(p * 0.35))) * oct(0.06, fw) * step(0.78, vn(p * 0.12)); }
    g.alb += asph * m.r; g.rough += mix(0.85, d.rough, 0.6) * m.r; g.s += d.s * 0.7 * m.r;
  }
  if (m.g > 0.01) {
    // concrete: slab joints (6 m on aprons and pads, 1.5 m on walks), per-slab tone, scanned surface
    let d = gdet(1, p, dx, dy);
    let oc = o * min(1.0, 0.31 / max(dot(o, vec3f(0.2126, 0.7152, 0.0722)), 1e-3) * 0.75 + 0.25);      // sunlit walks burn out in the photo: old concrete is no lighter than about 0.3
    let js = mix(1.5, 6.0, slab);
    let q = p / js;
    let sj = abs(fract(q) - 0.5);
    var conc = min(o, oc) * (1.0 + (h21(floor(q)) - 0.5) * 0.08 * oct(js, fw));
    if (fw < 1.0) { conc *= 1.0 + (fbm(p * 0.4) - 0.5) * 0.12 * oct(1.0, fw); }
    conc = applyDet(conc, d.r, 0.2, k);
    if (fw < 4.0) {
      let stain = smoothstep(0.62, 0.8, fbm(p * 0.09 + 21.0));
      conc = mix(conc, conc * vec3f(0.78, 0.76, 0.72), stain * 0.6 * oct(4.0, fw));
    }
    conc *= 1.0 + 0.1 * (h21(floor(q) + 3.3) - 0.5) * step(0.85, h21(floor(q) + 9.1)) * oct(js, fw);
    let joint = 1.0 - smoothstep(0.0, 0.01 + fw / js, 0.5 - max(sj.x, sj.y));
    conc *= 1.0 - 0.22 * joint * oct(0.03, fw * 2.0);
    g.alb += conc * m.g; g.rough += mix(0.8, d.rough, 0.5) * m.g; g.s += d.s * 0.6 * m.g;
  }
  // the ground's own relief, below ~0.6 m; from higher up the pixels average it away and the photo is left as it is
  let rk = k * oct(0.7, fw);
  var R: Relief;
  if (rk > 0.0 && m.b + m.a + wo > 0.01) { R = relief(p, dx, dy); }
  if (m.b > 0.01) {
    // grass: tussocks light at the tips and dark between, dry stems and green blades each from their own scan
    let dry = saturate(dryness(o) + R.h.z * 0.8 * rk);
    var gr = o;
    if (dry < 0.98) { let d = gdet(2, p, dx, dy); gr = applyDet(o, d.r, 0.45, k); g.s += d.s * (1.0 - dry) * m.b; }
    if (dry > 0.02) { let d = gdet(5, p, dx, dy); gr = mix(gr, applyDet(o, d.r, 0.35, k), dry); g.s += d.s * dry * m.b; }
    // the mix shows in colour too: straw between the green, green between the straw, the photo's hue on average
    let tint = R.h.z * rk;
    gr *= vec3f(1.0 + 0.16 * tint, 1.0, 1.0 + 0.04 * tint);
    // from above, haze and gaps make a lawn read minty; up close leaves are yellower and thatch shades them (blades: grass.wgsl)
    gr *= mix(vec3f(1.0), mix(vec3f(0.90, 0.92, 0.72), vec3f(0.92, 0.90, 0.84), dry), rk);
    gr *= max(1.0 + (0.42 * R.h.x + 0.12 * R.h.w) * rk, 0.3);
    g.alb += gr * m.b; g.rough += 0.95 * m.b; g.s += R.sg * 0.5 * rk * m.b;
  }
  if (m.a > 0.01) {
    // under canopy: from above the photo is the canopy itself; only very close does litter show through
    let kf = k * oct(0.5, fw);
    let d = gdet(3, p, dx, dy);
    var ff = applyDet(o, d.r, 0.5, kf);
    ff *= max(1.0 + (0.4 * R.h.y + 0.35 * R.h.z) * rk, 0.25);
    ff *= vec3f(1.0 + 0.15 * R.h.z * rk, 1.0, 1.0 - 0.12 * R.h.z * rk);
    g.alb += ff * m.a; g.rough += 0.97 * m.a; g.s += (d.s * 0.9 * oct(0.4, fw) + R.ss * rk) * m.a;
  }
  if (wo > 0.01) {
    // other (bare soil, sand, sparse cover): cracked soil, stony sand where the photo is pale and warm, gravel where it is grey
    let grey = smoothstep(1.32, 1.12, o.r / max(o.b, 1e-4));
    let oe = earth(o);
    let sand = smoothstep(0.16, 0.26, lo) * (1.0 - grey);
    var o2 = vec3f(0.0); var ds = vec2f(0.0);
    if (grey > 0.02) { let d = gdet(7, p, dx, dy); o2 += applyDet(oe, d.r, 0.3, k) * grey; ds += d.s * grey; }
    if (sand > 0.02) { let d = gdet(6, p, dx, dy); o2 += applyDet(oe, d.r, 0.4, k) * sand; ds += d.s * sand; }
    let soil = 1.0 - grey - sand;
    if (soil > 0.02) { let d = gdet(4, p, dx, dy); o2 += applyDet(oe, d.r, 0.4, k) * soil; ds += d.s * soil; }
    else { o2 /= max(grey + sand, 0.5); }
    o2 *= max(1.0 + (0.30 * R.h.y + 0.12 * R.h.w) * rk, 0.25);
    g.alb += o2 * wo; g.rough += 0.9 * wo; g.s += (ds * 0.9 + R.ss * 0.9 * rk) * wo;
  }
  g.alb /= tot; g.rough /= tot; g.s /= tot;
  return g;
}

// ---------------------------------------------------------------- runway markings (FAA AC 150/5340-1)
// Numerals and letters as stroke polylines in a unit box (x right, y away from the threshold). const, not
// var<private>: a private array is copied into every fragment thread before the shader runs (~28 ms a frame).
const SEG = array<vec4f, 49>(
  vec4f(0,0,1,0), vec4f(1,0,1,1), vec4f(1,1,0,1), vec4f(0,1,0,0),                       // 0
  vec4f(0.55,0,0.55,1), vec4f(0.55,1,0.2,0.8),                                           // 1
  vec4f(0,1,1,1), vec4f(1,1,1,0.6), vec4f(1,0.6,0,0), vec4f(0,0,1,0),                    // 2
  vec4f(0,1,1,1), vec4f(1,1,1,0), vec4f(1,0,0,0), vec4f(0.3,0.5,1,0.5),                  // 3
  vec4f(0,1,0,0.35), vec4f(0,0.35,1,0.35), vec4f(0.75,0.7,0.75,0),                       // 4
  vec4f(1,1,0,1), vec4f(0,1,0,0.55), vec4f(0,0.55,1,0.55), vec4f(1,0.55,1,0), vec4f(1,0,0,0),   // 5
  vec4f(1,1,0,1), vec4f(0,1,0,0), vec4f(0,0,1,0), vec4f(1,0,1,0.55), vec4f(1,0.55,0,0.55),     // 6
  vec4f(0,1,1,1), vec4f(1,1,0.35,0),                                                     // 7
  vec4f(0,0,1,0), vec4f(1,0,1,1), vec4f(1,1,0,1), vec4f(0,1,0,0), vec4f(0,0.5,1,0.5),    // 8
  vec4f(1,0.45,0,0.45), vec4f(0,0.45,0,1), vec4f(0,1,1,1), vec4f(1,1,1,0), vec4f(1,0,0,0),     // 9
  vec4f(0,1,0,0), vec4f(0,0,1,0),                                                        // L
  vec4f(1,1,0,1), vec4f(0,1,0,0), vec4f(0,0,1,0),                                        // C
  vec4f(0,0,0,1), vec4f(0,1,1,1), vec4f(1,1,1,0.5), vec4f(1,0.5,0,0.5), vec4f(0.35,0.5,1,0)    // R
);
const GLY = array<vec2u, 13>(
  vec2u(0,4), vec2u(4,2), vec2u(6,4), vec2u(10,4), vec2u(14,3), vec2u(17,5), vec2u(22,5), vec2u(27,2),
  vec2u(29,5), vec2u(34,5), vec2u(39,2), vec2u(41,3), vec2u(44,5));

const GW: f32 = 4.6;    // glyph path box (m): outer size with the stroke is ~20 ft x 60 ft
const GH: f32 = 16.6;
const GS: f32 = 0.76;   // half stroke

fn segD(q: vec2f, s: vec4f) -> f32 {
  let a = s.xy * vec2f(GW, GH);
  let b = s.zw * vec2f(GW, GH);
  let ab = b - a;
  let t = saturate(dot(q - a, ab) / max(dot(ab, ab), 1e-6));
  return length(q - a - ab * t);
}
// coverage of glyph g with its box's lower-left corner at the origin
fn glyph(g: u32, q: vec2f, fw: f32) -> f32 {
  if (q.x < -2.0 || q.x > GW + 2.0 || q.y < -2.0 || q.y > GH + 2.0) { return 0.0; }
  let r = GLY[g];
  var d = 1e9;
  for (var k = r.x; k < r.x + r.y; k++) { d = min(d, segD(q, SEG[k])); }
  return saturate((GS - d) / fw + 0.5);
}
fn band(x: f32, c: f32, h: f32, fw: f32) -> f32 { return saturate((h - abs(x - c)) / fw + 0.5); }
fn box2(u: f32, v: f32, u0: f32, u1: f32, v0: f32, v1: f32, fw: f32) -> f32 {
  return band(u, (u0 + u1) * 0.5, (u1 - u0) * 0.5, fw) * band(v, (v0 + v1) * 0.5, (v1 - v0) * 0.5, fw);
}

// markings for the landing end at u = 0 (u along the runway, v to the landing pilot's right)
struct EndPaint { paint: f32, clStart: f32 };
fn endPaint(u: f32, v: f32, L: f32, hw: f32, num: f32, letter: f32, cls: f32, disp: f32, fw: f32) -> EndPaint {
  var e: EndPaint;
  var p = 0.0;
  let W = hw * 2.0;
  let u0 = disp;
  // displaced threshold bar (10 ft) across the runway
  if (disp > 1.0) { p = max(p, box2(u, v, u0 - 3.0, u0, -hw, hw, fw)); }
  var un = u0 + 6.0;
  if (cls > 0.5) {
    // threshold stripes: 150 ft long, 5.75 ft wide, 5.75 ft apart, 11.5 ft gap on the centreline
    let wft = W / 0.3048;
    let n = select(select(select(select(4.0, 6.0, wft >= 75.0), 8.0, wft >= 100.0), 12.0, wft >= 150.0), 16.0, wft >= 200.0);
    let av = abs(v) - 1.75;
    let k = floor(av / 3.5);
    let inStripe = band(av - k * 3.5, 0.875, 0.875, fw) * step(0.0, av) * step(k, n * 0.5 - 1.0);
    p = max(p, inStripe * band(u, u0 + 6.0 + 22.86, 22.86, fw));
    un = u0 + 6.0 + 45.72 + 6.1;
  }
  // designation: letter nearest the threshold, then the number
  var uNum = un;
  if (letter > 0.5) {
    p = max(p, glyph(u32(letter), vec2f(v + GW * 0.5, u - un), fw));
    uNum = un + GH + 2.0 * GS + 6.1;
  }
  let tens = floor(num / 10.0);
  let ones = num - tens * 10.0;
  if (tens > 0.5) {
    p = max(p, glyph(u32(tens), vec2f(v + GW + 2.3 + GS, u - uNum), fw));
    p = max(p, glyph(u32(ones), vec2f(v - 2.3 - GS, u - uNum), fw));
  } else {
    p = max(p, glyph(u32(ones), vec2f(v + GW * 0.5, u - uNum), fw));
  }
  e.clStart = uNum + GH + 12.2;
  // aiming point (1,020 ft) and touchdown zone stripes, inner edges 72 ft apart
  if (cls > 0.5 && L > 1280.0) {
    let inner = min(10.97, hw * 0.36);
    let aw = min(9.14, hw * 0.3);
    p = max(p, box2(u, abs(v), u0 + 310.9, u0 + 356.6, inner, inner + aw, fw));
  }
  if (cls > 1.5) {
    let inner = min(10.97, hw * 0.36);
    // (distance ft, stripes per side)
    const tz = array<vec2f, 5>(vec2f(500.0, 3.0), vec2f(1500.0, 2.0), vec2f(2000.0, 2.0), vec2f(2500.0, 1.0), vec2f(3000.0, 1.0));
    for (var j = 0; j < 5; j++) {
      let s0 = u0 + tz[j].x * 0.3048;
      if (s0 + 22.86 > L * 0.5) { break; }
      let av = abs(v) - inner;
      let kk = floor(av / 3.35);
      let st = band(av - kk * 3.35, 0.915, 0.915, fw) * step(0.0, av) * step(kk, tz[j].y - 1.0);
      p = max(p, st * band(u, s0 + 11.43, 11.43, fw));
    }
  }
  e.paint = p;
  return e;
}

struct RwyHit { inside: f32, paint: f32, rubber: f32, concrete: f32 };
fn runways(pw: vec2f, fw: f32) -> RwyHit {
  var h: RwyHit;
  for (var i = 0u; i < u32(G.n.x); i++) {
    let R = G.rw[i];
    let d = pw - R.a.xy;
    let u = dot(d, R.a.zw);
    let v = dot(d, vec2f(R.a.w, -R.a.z));   // right of a pilot landing at A
    let L = R.b.x; let hw = R.b.y;
    if (u < -5.0 || u > L + 5.0 || abs(v) > hw + 5.0) { continue; }
    let ins = band(u, L * 0.5, L * 0.5, fw) * band(v, 0.0, hw, fw);
    h.inside = max(h.inside, ins);
    h.concrete = R.d.z;
    let eA = endPaint(u, v, L, hw, R.b.z, R.d.x, R.c.x, R.c.z, fw);
    let eB = endPaint(L - u, -v, L, hw, R.b.w, R.d.y, R.c.y, R.c.w, fw);
    var p = max(eA.paint, eB.paint);
    // centreline: 120 ft stripes, 80 ft gaps; 36 in wide on precision runways, 18 in otherwise
    let cw = select(select(0.15, 0.23, max(R.c.x, R.c.y) > 0.5), 0.46, max(R.c.x, R.c.y) > 1.5);
    if (u > eA.clStart && u < L - eB.clStart) {
      let ph = (u - eA.clStart) % 60.96;
      p = max(p, band(v, 0.0, cw, fw) * band(ph, 18.29, 18.29, fw));
    }
    // side stripes on marked runways (3 ft)
    if (max(R.c.x, R.c.y) > 0.5) { p = max(p, band(abs(v), hw - 0.6, 0.46, fw) * band(u, L * 0.5, L * 0.5, fw)); }
    h.paint = max(h.paint, p * ins);
    // tyre rubber: touchdown 100-900 m past each threshold, streaky along the runway, worst near the centreline
    let tdA = smoothstep(60.0, 220.0, u - R.c.z) * (1.0 - smoothstep(500.0, 950.0, u - R.c.z));
    let tdB = smoothstep(60.0, 220.0, L - u - R.c.w) * (1.0 - smoothstep(500.0, 950.0, L - u - R.c.w));
    let across = exp(-pow(v / (hw * 0.3), 2.0));
    let streak = smoothstep(0.25, 0.85, vn(vec2f(u * 0.02, v * 1.3)) * 0.6 + vn(vec2f(u * 0.15, v * 4.0)) * 0.4);
    h.rubber = max(h.rubber, max(tdA, tdB) * across * mix(0.35, 1.0, streak) * ins);
  }
  return h;
}

struct FOut { @location(0) c: vec4f };

const FLOOR_VIS: f32 = 0.2;
const DL_SKY: f32 = 0.3;
const FLOOR_PHOTO: f32 = 1.0;
const FLOOR_FILL: f32 = 0.15;
const CAN_C0 = vec3f(-0.19, 0.024, -0.185);
const CAN_C1 = vec3f(0.376, 0.277, 0.159);
const CAN_C2 = vec3f(0.251, 0.192, 0.058);
@fragment
fn fs(i: VOut) -> FOut {
  // the ring's own imagery, blended toward the parent level's toward its outer edge, so the sharpness step at
  // a ring boundary (texels 2x larger outside) is spread over the morph zone instead of a line (3.3)
  let dux = dpdx(i.cuvB); let duy = dpdy(i.cuvB);
  var c = textureSample(cPages, csmp, i.cuv, i.clayer);
  if (i.k.x > 0.0) { c = mix(c, textureSampleGrad(cPages, csmp, i.cuvB, i.clayerB, dux, duy), i.k.x); }
  //HOLES
  let V = normalize(-i.rel);
  let fw = max(length(fwidth(i.world.xy)), 1e-4);
  // the ground's slope at this pixel, filtered through the page's mips
  let dhx = dpdx(i.huv.zw); let dhy = dpdy(i.huv.zw);
  var sl = textureSample(nPages, csmp, i.huv.xy, i.hl.x).xy;
  if (i.k.y > 0.0) { sl = mix(sl, textureSampleGrad(nPages, csmp, i.huv.zw, i.hl.y, dhx, dhy).xy, i.k.y); }
  let ng = normalize(vec3f(-sl, 1.0));
  var n = ng;
  // tiles are haze-corrected at bake time (dark-object subtraction), so the imagery is used as reflectance
  let mw = textureSample(mPages, csmp, i.cuv, i.clayer);
  // water info first: wet ground (marsh, weedy margins) is dark and blue-green, not shade (WORKPLAN 6.6)
  let wi = winfo(i.world.xy);
  let wetKeep = max(select(0.0, 1.0, wi.t >= 1 && wi.t <= 6), saturate(wi.nhd * 3.0));
  var alb = deshadow(max(c.rgb, vec3f(0.0)) * P.dbg.z, max(mw.a * i.hasMat, wetKeep));
  // the photo already holds its own sun's slope shading, and the render lights the slope again: on mountain
  // ground the light-dark across slopes came out squared (Boulder from above: brightness spread over 3 m twice the
  // photo's, sunlit open slopes 20 % over it; 6B.0). Divide the capture sun's slope term out (sky share DL_SKY;
  // canopy half as slope-bound as bare ground; capped where the photo's slope sat in its own shade)
  if (P.capSun.w > 0.5) {
    let dl = clamp((P.capSun.z + DL_SKY) / (max(dot(ng, P.capSun.xyz), 0.0) + DL_SKY), 0.6, 1.8);
    alb *= mix(dl, 1.0, 0.5 * saturate(mw.a * i.hasMat));
  }
  // forest floor under the drawn trees: the photo under a forest is a picture of those crowns and shadows, drawn a
  // second time between the sim's own; the floor there is the photo's open ground nearby (floor.png). Out where
  // the trees fade the photo is the forest again (6B.0)
  var wFloor = 0.0;
  if (G.fl.w > 0.5) {
    let fuv = vec2f(i.world.x + G.fl.x, G.fl.x - i.world.y) / (2.0 * G.fl.x);
    let fl = textureSampleLevel(fFloor, csmp, fuv, 0.0);
    wFloor = saturate(mw.a * i.hasMat) * fl.a * (1.0 - smoothstep(2700.0, 4050.0, length(i.rel))) * FLOOR_PHOTO;
    alb = mix(alb, fl.rgb * P.dbg.z, wFloor);
  }
  let lum = dot(alb, vec3f(0.3, 0.59, 0.11));
  let alb0 = alb;      // the photo before ground detail, crop rows and paint: the water's own colour (6.6)
  // the photo's own shadows are lit by blue sky; shaded a second time here they came out navy. No soil or plant is dark
  // and blue at once, so dark blue ground takes a shaded leaf-litter hue at its own brightness (13.12)
  let navy = smoothstep(0.07, 0.03, lum) * smoothstep(0.75, 1.05, alb.b / max(alb.g, 1e-4));
  alb = mix(alb, max(lum, 0.012) * vec3f(1.06, 1.02, 0.72), 0.85 * navy);
  // the time of year: everything that grows takes the place's colour on this date (paving keeps its own)
  let inSeason = mix(seasonK(i.world.xy, alb0), vec3f(1.0), saturate(mw.r + mw.g) * i.hasMat);
  let r0 = alb.r;
  alb *= inSeason;
  alb.r = min(alb.r, max(1.28 * alb.g, r0));            // (a field green in the photo and bare on the satellite: brown, not orange)
  // canopy relief from the photo itself: in forest, sunlit crown tops are bright and gaps dark, so blurred
  // luminance is a crown height field; its gradient re-lights the crowns under the simulated sun
  let tx = 1.0 / CN;
  let mpu = length(fwidth(i.world.xy)) / max(length(fwidth(i.cuv)), 1e-9);   // metres per page uv
  let dm0 = tx * 2.0 * mpu;                   // sample spacing in metres (page v runs south)
  let dm = select(0.6, dm0, dm0 == dm0 && dm0 > 0.01 && dm0 < 1e4);   // derivative ratio can be 0/0 on degenerate quads
  var slab = 0.0;
  if (mw.g > 0.01) { slab = smoothstep(0.55, 0.8, textureSampleLevel(mPages, csmp, i.cuv, i.clayer, 4.0).g); }
  let pfw = footprint(i.world.xy);
  let sdx = dpdx(i.rel.xy); let sdy = dpdy(i.rel.xy);
  var rough = 0.9;
  var rw: RwyHit;
  if ((i.hl.z & 1) != 0) { rw = runways(i.world.xy, pfw); }
  // lying snow (Phase 18): ploughed off runways and roads down to a wet, streaky rest; under a closed canopy seen from afar
  // mostly the crowns show. Worked out before the ground, so that what it hides is never computed
  let pavedS = max(saturate(mw.r + mw.g) * i.hasMat * smoothstep(0.955, 0.98, ng.z), rw.inside);
  var snow = snowOn(i.world, ng, pfw);
  if (snow > 0.0) {
    var left = 0.0;
    if (pavedS > 0.01) { left = 0.03 + 0.30 * smoothstep(0.52, 0.74, fbmN(i.world.xy * 0.23 + 4.0, 3) * 0.55 + fbmN(i.world.xy.yx * 0.9, 2) * 0.45); }
    // where the ground has no material class (the surroundings, tiles seen from far up) what is dark in the photo stands up out of the snow
    let classed = saturate(dot(mw, vec4f(1.0)) * 2.0) * i.hasMat;
    let dark = smoothstep(0.17, 0.08, lum) * max(1.0 - classed, 0.85 * smoothstep(2.0, 8.0, pfw));
    let canopy = smoothstep(0.0, 0.75, max(saturate(mw.a) * i.hasMat, dark));
    let drawn = (1.0 - smoothstep(2700.0, 4050.0, length(i.rel))) * i.hasMat;
    snow *= mix(1.0, left * (1.0 - 0.75 * rw.inside), pavedS) * mix(1.0, mix(0.04, 0.72, drawn), canopy);
  }
  var lh: LineHit; lh.st = vec4f(99.0, 0.0, 0.0, 0.0);
  if (LINES && pfw < 0.6 && (i.hl.z & 2) != 0) { lh = groundLines(i.world.xy, pfw); }
  let buried = snow > 0.97;
  if (!buried && (i.hasMat > 0.5 || rw.inside > 0.0)) {
    // where photo texels are magnified (texel > ~2 px), keep only its low-frequency colour (~5 m average) and
    // let the material supply the detail: blotches (cars, stains, shadows) don't smear across the view.
    // On runways the photo's own (blurred) paint is replaced by the drawn markings at every range.
    let texm = dm * 0.5;
    var mwr = mw;
    if (i.hasMat < 0.5) { mwr = vec4f(0.0); }
    // nothing is paved on a bank steeper than ~1 in 4: grey earth there was classed as asphalt from its colour (Arizona levees, 14.1)
    var pv = smoothstep(0.955, 0.98, ng.z);
    // and nothing is paved far from everything built: grey desert soil and dark shade in woods were classed as asphalt too (14.3)
    if (G.pv.w > 0.5) {
      let puv = vec2f(i.world.x + G.pv.x, G.pv.x - i.world.y) / (2.0 * G.pv.x);
      if (all(puv > vec2f(0.0)) && all(puv < vec2f(1.0))) { pv = min(pv, textureSampleLevel(pMap, csmp, puv, 0.0).r); }
    }
    mwr = vec4f(mwr.rg * pv, mwr.ba);
    let rmat = select(vec4f(1.0, 0.0, 0.0, 0.0), vec4f(0.0, 1.0, 0.0, 0.0), rw.concrete > 0.5);
    mwr = mix(mwr, rmat, rw.inside);
    let mag = max(saturate((0.3 / pfw - 2.0) / 4.0) * saturate(mwr.r + mwr.g + mwr.b), rw.inside);
    if (mag > 0.0) {
    // (only on pavement as far as 5 m: grass and soil have real patches of a metre or two in the photo, 14.1)
    let keepM = mix(0.55, 1.6, max(saturate(mwr.r + mwr.g), rw.inside));
    let oLow = deshadow(max(textureSampleLevel(cPages, csmp, i.cuv, i.clayer, clamp(log2(keepM / max(texm, 0.02)), 0.0, 6.0)).rgb, vec3f(0.0)) * P.dbg.z, max(mw.a * i.hasMat, wetKeep));
    alb = mix(alb, oLow * inSeason, mag);
    }
    var g: Ground;
    let stK = select(0.0, saturate((0.6 - pfw) / 0.25), LINES && STREETS && lh.st.x < lh.st.y + 5.0);       // on a fitted city street
    if (stK < 1.0 || lh.st.x > lh.st.y - 0.4) { g = ground(alb, mwr, slab, i.world.xy, pfw, sdx, sdy); }
    if (LINES && STREETS && stK > 0.0) { let c0 = g; g = cityStreet(g, lh, i.world.xy, pfw, sdx, sdy, 1.0 - smoothstep(1.02, 1.10, alb.g / max(max(alb.r, alb.b), 1e-3)) * smoothstep(0.025, 0.05, alb.g)); if (stK < 1.0) { g.alb = mix(c0.alb, g.alb, stK); g.rough = mix(c0.rough, g.rough, stK); g.s = mix(c0.s, g.s, stK); } }
    n = normalize(n + vec3f(-g.s * 0.35, 0.0));
    // crown relief: ~3 m of height across the canopy's luminance range, only where texels resolve crowns
    let crown = mwr.a * P.dbg.w * saturate((3.0 - dm) / 2.0);
    if (crown > 0.0) {
      let lc = sqrt(lum3(textureSampleLevel(cPages, csmp, i.cuv, i.clayer, 1.0).rgb));
      let lx = sqrt(lum3(textureSampleLevel(cPages, csmp, i.cuv + vec2f(tx * 2.0, 0.0), i.clayer, 1.0).rgb));
      let ly = sqrt(lum3(textureSampleLevel(cPages, csmp, i.cuv - vec2f(0.0, tx * 2.0), i.clayer, 1.0).rgb));
      n = normalize(n + vec3f(-(lx - lc) / dm, -(ly - lc) / dm, 0.0) * 12.0 * crown);
    }
    alb = g.alb;
    rough = g.rough;
    // runway rubber and paint (retroreflective white, worn and partly rubbered over in the touchdown zones)
    alb = mix(alb, alb * 0.38 + vec3f(0.012), rw.rubber * 0.85);
    let wear = 0.82 + 0.18 * vn(i.world.xy * 0.7);
    let paintAlb = vec3f(0.62, 0.62, 0.6) * wear * G.n.z * (1.0 - 0.6 * rw.rubber);
    alb = mix(alb, paintAlb, rw.paint);
    rough = mix(rough, 0.7, rw.paint);
  } else if (!buried) {
    // no material data: generic fine detail where the imagery runs out of pixels
    let d = (vn(i.world.xy * 0.9) - 0.5) * 0.18 + (vn(i.world.xy * 3.7 + 7.0) - 0.5) * 0.1;
    alb *= 1.0 + d * oct(0.6, fw);
  }
  // crop rows across open fields (not on paved or wet ground)
  var cr = vec3f(1.0, 0.0, 0.0);
  if (!buried) { cr = cropRows(i.world.xy, pfw); }
  if (cr.z > 0.0) {
    let fa = cr.z * (1.0 - saturate(mw.r * i.hasMat * 2.0));
    alb *= mix(1.0, cr.x, fa);
    let fi = textureLoad(fInfo, vec2i(clamp(vec2f(i.world.x + G.fi.x, G.fi.x - i.world.y) / (2.0 * G.fi.x) * G.fi.z, vec2f(0.0), vec2f(G.fi.z - 1.0))), 0);
    let a = fi.r * 3.14159265;
    n = normalize(n + vec3f(-sin(a), cos(a), 0.0) * cr.y * fa);
  }
  // road paint and stall lines fitted to the photo, stream ribbons (WORKPLAN 6.1, 6.6)
  let dcam = length(i.rel);
  if (LINES && lh.paint > 0.0) {
    let wearL = 0.75 + 0.25 * vn(i.world.xy * 1.3) * (0.7 + 0.3 * vn(i.world.xy * 9.0));
    let pc = select(vec3f(0.60, 0.60, 0.58), vec3f(0.58, 0.42, 0.10), lh.yellow > 0.5) * wearL * G.n.z;
    let k = lh.paint * saturate((0.6 - pfw) / 0.3);
    alb = mix(alb, pc, k);
    rough = mix(rough, 0.65, k);
  }
  // the shoreline at the photo's resolution, blurred ~2 texels: wet banks and foam lines follow it
  let wnear = textureSampleLevel(cPages, csmp, i.cuv, i.clayer, 2.0).a;
  // the photo's water test (low NIR, NIR ~ green) also fires on shaded rock and soil: on Boulder's forested
  // 30-50 degree slopes it drew grey ponds among the trees (6B.0). Standing water is level: none on ground
  // steeper than ~15 degrees (the mesh normal, before any detail; NHD water and stream ribbons are separate)
  // where no water is mapped at all the photo alone must not put any on a slope of more than ~5 degrees: shade at a forest's
  // edge drew puddles down a hillside (Boulder edge_4m, 14.3)
  let level = select(smoothstep(0.94, 0.975, ng.z), smoothstep(0.988, 0.997, ng.z), wi.t == 0 && wi.nhd < 0.01);
  var wmask = smoothstep(0.35, 0.75, c.a) * level;
  if (wi.t == 7) { wmask = 0.0; }
  // well out from a levelled shoreline it is water whatever the photo shows there: a dock, a boat, their shade
  let open = select(0.0, smoothstep(0.5, 1.0, wi.edge), G.wi.w > 1.5);
  // NHD outlines add the water the photo's NDWI misses (dark, weedy ponds), but not under overhanging canopy
  // (only a confident forest class: sun glint on open water classifies as ~0.55 forest, real crowns >= 0.9)
  wmask = max(wmask, smoothstep(0.35, 0.65, wi.nhd) * (1.0 - smoothstep(0.78, 0.92, mw.a * i.hasMat) * (1.0 - open)));
  // a stream ribbon under canopy is seen between the trunks, not through the crowns from far away
  let rib = lh.ribbon * mix(1.0, smoothstep(350.0, 120.0, dcam), saturate(mw.a * i.hasMat * 1.5));
  wmask = max(wmask, rib);
  // wet bank: a band of land ~1-2 m wide along the water darkens and turns glossy (not on pavement)
  let wet = saturate(smoothstep(0.12, 0.45, wnear) * level * (1.0 - wmask)) * select(1.0, 0.0, wi.t == 7) * (1.0 - saturate(mw.r * i.hasMat * 2.0));
  alb = alb * mix(1.0, 0.62, wet);
  rough = mix(rough, 0.45, wet);
  if (snow > 0.0) {
    alb = mix(alb * mix(1.0, 0.75, pavedS * F.season[2].x), SNOW, snow);
    rough = mix(mix(rough, 0.5, pavedS), 0.75, snow);
    var dr = vec2f(0.0); let od = oct(1.5, pfw);           // drifts
    if (od > 0.0) { let q = i.world.xy * 0.45; let v0 = vn(q); dr = vec2f(v0 - vn(q + vec2f(0.25, 0.0)), v0 - vn(q + vec2f(0.0, 0.25))) * 0.35 * od; }
    n = normalize(mix(n, normalize(ng + vec3f(dr, 0.0)), snow * 0.85));
  }
  // rain (Phase 16): soaked ground is darker, paving shines and holds puddles in its hollows
  let paved = max(saturate(mw.r + mw.g) * i.hasMat * smoothstep(0.955, 0.98, ng.z), rw.inside);
  var rainW = F.wx[2].z;
  if (rainW > 0.0 && F.wx[1].x > 0.0) { rainW *= mix(0.25, 1.0, textureSampleLevel(cloudT, repSmp, (i.world.xy - F.wx[4].xy * F.time) / 49152.0, 0.0).g); }
  alb *= mix(1.0, mix(0.66, 0.58, paved), rainW);
  rough = mix(rough, 0.38, rainW * paved);
  var pool = 0.0;
  // (not worked out where none can show: on slopes, under woods, and past a pixel of 3 m, where only its share is left)
  let bare = 1.0 - saturate(mw.a * i.hasMat);
  if (rainW > 0.0 && pfw >= 3.0) { pool = 0.12 * rainW * paved; }
  if (rainW > 0.0 && pfw < 3.0 && ng.z > 0.985 && max(paved, bare) > 0.05) {
    // water stands where paving has sunk: a metre to a few across, with a clean edge, more of them in some places than others
    let q = i.world.xy + 1.3 * vec2f(vn(i.world.xy * 0.7), vn(i.world.xy * 0.7 + 31.0));
    let hol = vn(q * 0.24) * 0.62 + vn(q * 0.83 + 9.0) * 0.38 + (vn(i.world.xy * 0.03) - 0.5) * 0.42;
    pool = smoothstep(0.66 - 0.04 * paved, 0.70 - 0.04 * paved, hol) * rainW * smoothstep(0.985, 0.998, ng.z) * mix(0.6 * smoothstep(0.60, 0.72, vn(i.world.xy * 0.021 + 5.0)) * bare, 1.0, paved);
    pool = mix(pool, 0.12 * rainW * paved, smoothstep(1.5, 3.0, pfw));
  }
  // forest floor where the shadow map is too coarse for single crowns: the ground seen between crowns lies mostly
  // in their shade, which texels of metres smear to grey (Boulder and pax from 1500 m: 6 points too few dark pixels
  // in the forest, 6B.0). Same fade as the trees' CANOPY_VIS; FLOOR_VIS is the sun the floor keeps there
  var tcx = 0u;
  let dcs = dot(i.world - F.camPos, F.camFwd);
  if (dcs > F.cascadeSplits.x) { tcx = 1u; }
  let ftx = select(F.cascadeTexel[tcx], 100.0, dcs > F.cascadeSplits.y);
  // (13.6: only as far as trees are drawn; past them the photo is the forest, seen in full sun. Without the last term
  // every forest beyond 4 km stood at a fifth of its sunlight, a navy block beside the surroundings)
  let sh = shadowAt(i.world, n) * mix(1.0, FLOOR_VIS, smoothstep(0.3, 2.0, ftx) * saturate(mw.a * i.hasMat) * (1.0 - smoothstep(2700.0, 4050.0, length(i.rel))));
  var land = shade(alb, n, V, i.world, rough, 0.03, sh);
  // shadowed ground also sees sunlit surroundings (facades across a street, crowns around a clearing), which
  // bounce warm-neutral light into it; without this a shaded street is lit by blue sky alone and reads blue next
  // to the street photos (WORKPLAN 5B.4)
  land += alb * (1.0 - sh) * sunFill(i.world.z) * max(F.sunDir.z, 0.0) / PI * 0.09 * vec3f(1.0, 0.96, 0.9);
  // and a neutral share of the surroundings' light, as on shaded walls (meshes.wgsl), off the forest floor
  // (under a canopy the surroundings are leaves; WORKPLAN 5B.6)
  land += alb * (1.0 - sh) * dot(atmo.skyAmbient.rgb, vec3f(0.2126, 0.7152, 0.0722)) * vec3f(1.04, 1.0, 0.92) * 0.5
        * (1.0 - 0.6 * mw.a * i.hasMat);
  // ... where the leaves pass and scatter sunlight down: shade under a canopy is lit green-yellow from above, not
  // by blue sky alone (Boulder from above: the render's shade pixels B/G 1.2-1.5, the photo's 0.65-0.76; 6B.0)
  // (only where the map resolves crowns: past that FLOOR_VIS stands for the floor's whole shade, fill included)
  land += alb * (1.0 - sh) * sunFill(i.world.z) * max(F.sunDir.z, 0.0) / PI * FLOOR_FILL * saturate(mw.a * i.hasMat)
        * (1.0 - smoothstep(0.3, 2.0, ftx)) * vec3f(0.95, 1.0, 0.7);
  land *= 1.0 - 0.25 * pool;
  // far canopy (WORKPLAN 4.8): past the tree instances the photo is the forest, but it was taken from straight
  // above with its own sun. A canopy seen at an angle brightens with the sun behind the viewer (sunlit crown
  // sides, shadows hidden) and darkens looking toward it; fitted per channel to the tree instances over one
  // forest (14 views, pax) so the hand-over from trees to ground doesn't step: ln K = C0 + C1 cos(phase) + C2 (1 - mu)
  // (13.6: the surroundings have no material classes; there forest is what is dark and green in the photo, so the
  // detailed square doesn't stand out of them)
  let green = smoothstep(0.115, 0.07, lum) * smoothstep(1.0, 1.18, alb0.g / max(alb0.r, 1e-3)) * (1.0 - saturate(wi.nhd * 3.0));
  let known = saturate(dot(mw, vec4f(1.0)) * i.hasMat * 2.0);
  let fcan = mix(green, mw.a, known) * smoothstep(800.0, 2000.0, length(i.rel));
  if (fcan > 0.001) {
    let K = exp(CAN_C0 + CAN_C1 * dot(V, F.sunDir) + CAN_C2 * (1.0 - V.z));
    land = mix(land, land * K, fcan * (1.0 - wFloor));
  }
  var col = land;
  if (wmask > 0.0) {
    var wt = wi.t;
    if (lh.ribbon > 0.5 && wt == 0) { wt = 1; }
    let wf = wflow(i.world.xy);
    let wfar = textureSampleLevel(cPages, csmp, i.cuv, i.clayer, 4.0).a;
    let Lk = wlook(wt, wf.z);
    // depth: coarse shore distance (water_info) against the type's depth scale, and the photo's own blurred water
    // edge (dark centre, lighter or browner margins)
    var depth = max(smoothstep(0.55, 1.0, wfar), open);
    if (G.wi.w > 0.5 && wt > 0) { depth = min(depth, saturate(wf.z / Lk.depthM)); }
    // type tints scaled to the photo: pax river/bay rendered 0.49 of the land beside them where the orthophoto
    // has 0.72; now 0.7 (Chesapeake water is turbid, not black; WORKPLAN 6.6)
    var tint = mix(Lk.shallow, Lk.deep, depth) * 2.0;
    // the photo carries the real water colour (sediment plumes, algae, tannin) where it exists; capped so a
    // sun-glint tile in the orthophoto doesn't read as a bright patch
    // Open bay: the photo goes nearly black toward a flight strip's edge and stops at missing quads there, so only
    // its hue counts, at a bay's brightness, fading out as it blackens (a hard switch drew a jagged pale blob and
    // dark lines on the Chesapeake; WORKPLAN 12.5)
    let bay = wt == 5 || wt == 0;
    // (13.6: open water in the tiles is the satellite's measured colour now, so it leads)
    var pc = alb0; var pl = lum;
    let photoK = lum / max(dot(c.rgb, vec3f(0.3, 0.59, 0.11)), 1e-4);
    if (open > 0.0 && dcam < 2500.0) {
      // a dock or a boat in the photo is no colour of the water's: where it is brighter than the places round it, their
      // brightness (the second darkest: the darkest may be a boat's shade) and the water type's own hue
      let W = vec3f(0.3, 0.59, 0.11);
      var a = 1e3; var b = 1e3;
      for (var k = 0; k < 4; k++) {
        let o = vec2f(select(-1.0, 1.0, (k & 1) == 1), select(-1.0, 1.0, k > 1)) * (6.0 / max(mpu, 1e-3));
        let q = dot(textureSampleLevel(cPages, csmp, clamp(i.cuv + o, vec2f(0.002), vec2f(0.998)), i.clayer, 3.0).rgb, W) * photoK;
        if (q > 0.004) { b = min(b, max(a, q)); a = min(a, q); }
      }
      if (b < 1e2) {
        let by = open * smoothstep(1.08, 1.4, lum / b);
        let own = mix(Lk.deep, vec3f(dot(Lk.deep, W)), 0.35);
        pc = mix(alb0, own * (b / dot(own, W)), by); pl = mix(lum, b, by);
      }
    }
    let pa = pc * 1.25 * (clamp(pl, select(0.0, 0.022, bay), 0.09) / max(pl, 1e-4));
    tint = mix(tint, pa, 0.85 * smoothstep(0.004, 0.018, pl));
    var wc = water(i.world, i.rel, V, fw, sdx, sdy, tint, sh, Lk, wf.xy, select(200.0, wf.z, G.wi.w > 0.5 && wt > 0));
    // foam line along lake and bay shores, broken up along the shore
    // shore proximity from the photo's water and the NHD outline together (NHD-only water has no photo edge)
    let edgeF = max(wnear, wi.edge);
    // only on open water: a tidal creek through marsh has no surf, and its 10 m type cells (bay beside marsh)
    // drew foam in stair steps along the banks (marsh_400m, WORKPLAN 6.6). The photo's water ~20 m around says
    // whether this shore faces open water
    let wide = smoothstep(0.45, 0.8, textureSampleLevel(cPages, csmp, i.cuv, i.clayer, 6.0).a);
    let foam = Lk.foam * wide * smoothstep(0.92, 0.6, edgeF) * smoothstep(0.35, 0.6, vn(i.world.xy * 0.35 + F.time * 0.05)) * saturate((1.5 - pfw) / 1.0);
    wc = mix(wc, vec3f(0.55, 0.57, 0.56) * (sunLight(i.world.z) * max(F.sunDir.z, 0.0) * sh / PI + atmo.skyAmbient.rgb), foam * 0.6);
    // ice: still, small water first, from the banks out; grey, with blown snow on it
    let lake = wt == 4 || wt == 6 || (wt == 0 && (i.world.z > 30.0 || (wf.z > 0.0 && wf.z < 30.0)));      // (water the maps don't name: a lake, unless it lies at sea level)
    let fr0 = F.season[2].w * select(select(select(0.0, 0.45, wt == 2), 0.5 + 0.4 * F.season[2].x, lake), 1.0, wt == 3 || wt == 1);
    if (fr0 > 0.0) {
      let ic = smoothstep(0.0, 0.12, fr0 * 1.15 - (0.35 * vn(i.world.xy / 60.0) + 0.65 * saturate(wf.z / 260.0) * select(1.0, 0.0, wt == 3 || wt == 0)));
      let blown = snowOn(i.world, vec3f(0.0, 0.0, 1.0), pfw) * (0.35 + 0.5 * smoothstep(0.35, 0.7, vn(i.world.xy * vec2f(0.03, 0.11)) * 0.6 + vn(i.world.xy * vec2f(0.17, 0.4)) * 0.4));
      let ice = mix(vec3f(0.30, 0.335, 0.35) * (0.85 + 0.3 * vn(i.world.xy * 0.08)), SNOW, blown);
      let up = vec3f(0.0, 0.0, 1.0); let frI = 0.02 + 0.5 * pow(1.0 - saturate(V.z), 5.0);
      wc = mix(wc, shade(ice, up, V, i.world, 0.35, 0.03, sh) + skyRadiance(reflect(-V, up)) * frI * (1.0 - blown), ic);
    }
    col = mix(land, wc, wmask);
  }
  var o: FOut;
  // how wet the ground stands: the composite mirrors the scene in it
  o.c = vec4f(col, 1.0 + max(pool, 0.62 * rainW * paved) * (1.0 - wmask) * (1.0 - snow));
  if (P.dbg.x > 0.5) { o.c = vec4f(c.rgb * 0.08, 1.0); }
  if (P.dbg.x > 1.5) { o.c = vec4f(vec3f(c.a) * 0.08, 1.0); }
  if (P.dbg.x > 2.5) { o.c = vec4f((mw.r * vec3f(0.3, 0.3, 0.33) + mw.g * vec3f(0.9, 0.9, 0.85) + mw.b * vec3f(0.5, 0.8, 0.3) + mw.a * vec3f(0.05, 0.3, 0.08)) * 0.08 * i.hasMat, 1.0); }
  return o;
}
