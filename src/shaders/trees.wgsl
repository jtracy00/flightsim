// Procedural lidar trees: mesh LODs near, octahedral impostors far, plus the impostor bake.
// Prepended: frame, atmo_common, render_common.

struct VarInfo { crown: vec4f, radii: vec4f, info: vec4f, sea: vec4f };   // crown: centre xyz (m, mesh space), bound radius; radii: crown radii, height; info.x: bake centre z, y atlas, z crown transmittance
struct Draw { base: u32, variant: u32, gain: f32, pad1: u32 };   // gain: foliage brightness of this LOD

// sea: how it goes through the year (trees.ts seasonClass; 0: evergreen or not known), layers of its bare atlas and bare impostor

@group(1) @binding(0) var<storage, read> inst: array<vec4f>;
@group(1) @binding(1) var<storage, read> visible: array<u32>;
@group(1) @binding(2) var<storage, read> vars: array<VarInfo>;
@group(1) @binding(3) var texA: texture_2d_array<f32>;   // mesh: leaf atlas (layer = atlas); impostor: albedo frames (layer = variant)
@group(1) @binding(4) var texB: texture_2d_array<f32>;   // impostor: normal frames
@group(1) @binding(5) var smp: sampler;
@group(2) @binding(0) var<uniform> D: Draw;

// mesh coordinates are stored as snorm16 over this (trees.ts posScale)
fn posScale(vi: VarInfo) -> f32 { return (vi.crown.w + vi.info.x) * 1.05; }

const IMP_N: f32 = 8.0;   // impostor frames per side
const IMP_SHADE_FLOOR: f32 = 0.3;   // impostor sunlight never below this share in shade (fsImp)
// Phase 20: the photos' crowns run from 14 20 11 (darkest fifth) to 135 161 93; ours ran 33 50 20 to 120 143 67. Deeper
// interiors (0.38 before) and less light scattered through the crown (0.18)
const CROWN_DARK: f32 = 0.22;
const CROWN_SCATTER: f32 = 0.10;
// Phase 20.4: a crown is a heap of leaf clumps, each lit on top and dark where it meets the next: light and dark over 2-3 m, in
// mesh space, so mesh and baked impostor carry the same clumps
fn clump(p: vec3f) -> f32 {
  let q = p + 0.7 * sin(p.yzx * 0.9 + vec3f(1.3, 4.1, 2.2));
  let s = sin(q * vec3f(2.05, 1.85, 2.6));
  return mix(0.62, 1.14, smoothstep(-0.55, 0.45, s.x * s.y + s.y * s.z * 0.6 + s.z * s.x * 0.6));
}
// needles in sun are olive, not the blue-green a broadleaf canopy takes from the sky (Green Mountain's ponderosas: 110 115 70)
const NEEDLE = vec3f(1.16, 1.24, 0.90);
fn needle(cls: f32) -> vec3f { return select(vec3f(1.0), NEEDLE, cls < 0.5); }
const LEAF_GAIN: f32 = 1.6;   // in-engine canopy shading compensation (render-from-above vs ortho canopy)

fn rotZ(p: vec3f, a: f32) -> vec3f {
  let c = cos(a); let s = sin(a);
  return vec3f(c * p.x - s * p.y, s * p.x + c * p.y, p.z);
}

// leaf colour: per-tree tint (species x form x NAIP brightness), per-tree hue variation, crown depth
fn crownAO(local: vec3f, vi: VarInfo) -> f32 {
  let d = saturate(length((local - vi.crown.xyz) / vi.radii.xyz));
  return mix(CROWN_DARK, 1.0, pow(d, 1.6)) * clump(local);
}
// horizontal stretch of a lidar crown (4.8: the ellipse of its N/E/S/W extents), world x and y; 0 = round
fn aniso(c: vec4f) -> vec2f { let ax = select(1.0, c.w, c.w > 0.0); return vec2f(ax, 1.0 / ax); }
// One leaf hue for every species (4.8): a texel keeps its brightness (the leaf detail) and 30 % of its own colour.
// Sparse sprays (red maple, sweetgum) show much of their red-brown stems, which averaged from 60-150 m away into
// yellow-olive crowns (R/G 0.94 and 1.01 rendered vs 0.80 for the rest, pax); per-species gains can't fix a mix
// that changes with distance. LEAF_HUE: the mean linear leaf colour of the tree atlases over its luma.
// Sunlight reaching foliage when the shadow map is too coarse to resolve it. Leaf-clump and crown-to-crown
// shadows need texels of a few tens of cm; from high up the first cascade's texels grow to metres, and past the
// trees' own cascades (shadowCascades) trees cast nothing, so a closed canopy lost its dark interior and read up
// to 1.8x the photo's forest from 1500 m (4.8, pax). Fades in over that loss: CANOPY_VIS is the share of sun
// the fine map leaves on canopy foliage, calibrated from 400 m nadir (fine map) against 1500 m.
const CANOPY_VIS: f32 = 0.5;
fn canopyShadow(world: vec3f, n: vec3f) -> f32 {
  let s = shadowAt1(world, n);
  let d = dot(world - F.camPos, F.camFwd);
  var c = 0u;
  if (d > F.cascadeSplits.x) { c = 1u; }
  let tx = select(F.cascadeTexel[c], 100.0, d > F.cascadeSplits.y);
  return s * mix(1.0, CANOPY_VIS, smoothstep(0.3, 2.0, tx));
}
const LEAF_HUE = vec3f(0.72, 1.125, 0.56);   // (B 0.388 before Phase 20: the photos' crowns stand at B/R 0.63-0.75 on the screen, ours at 0.54, lime in sun)
const CROWN_NORMAL: f32 = 0.55;
const IMP_CROWN_FLOOR: f32 = 0.2;
const IMP_SKY_OCC: f32 = 1.0;
fn leafColour(tc: vec3f) -> vec3f { return mix(vec3f(dot(tc, vec3f(0.2126, 0.7152, 0.0722))) * LEAF_HUE, tc, 0.3); }
// per-tree variation, mostly brightness: from straight above the photo's crowns differ in R/G by only 0.02 (SD
// over 3 m, pax); the wider swing this had (R/G +-5 %) read as olive and yellow crowns in a green canopy (4.8)
// (20.4: seen from the side trees differ more, in brightness first; a second number of the tree's own leans it to yellow or blue)
fn hueVar(rnd: f32) -> vec3f {
  let k = fract(rnd * 17.31) - 0.5;
  return mix(vec3f(0.80, 0.83, 0.73), vec3f(1.12, 1.14, 0.98), rnd) * vec3f(1.0 + 0.09 * k, 1.0 + 0.02 * k, 1.0 - 0.22 * k);
}

// ---- the time of year (WORKPLAN Phase 18). Each tree has its own days: species first, then its random number.
// the crowns' colour between the satellite's mean for the same woods and weeks and the Shenandoah photos (reference/seasons)
const TURN_GAIN = vec3f(0.68, 0.62, 0.66);
const TWIG_GAIN = vec3f(1.1, 1.0, 1.0);
fn twig(c: vec3f) -> vec3f { return mix(vec3f(dot(c, vec3f(0.2126, 0.7152, 0.0722))), c, 0.45) * TWIG_GAIN; }
// Twigs finer than a pixel are drawn by their cover. Four samples a pixel hold five steps of it, in one fixed pattern: each
// crown and spray shifts the steps its own way, so they neither band nor all fill the same samples.
fn veil(a: f32, px: vec2f, seed: f32) -> f32 {
  let n = fract(52.9829189 * fract(dot(floor(px) + seed * vec2f(5.588, 3.713), vec2f(0.06711056, 0.00583715))));
  return select(0.0, saturate(a + (n - 0.5) * 0.25), a > 0.02);
}
struct Phase { leaf: f32, turn: f32, fresh: f32, col: vec3f };   // share of leaves on; how far turned, how new; its autumn colour (linear)
fn phaseOf(cls: f32, rnd: f32) -> Phase {
  var p: Phase;
  p.leaf = 1.0; p.turn = 0.0; p.fresh = 0.0; p.col = vec3f(0.0);
  if (cls < 0.5 || F.season[0].x <= 0.0) { return p; }
  let k = i32(cls + 0.5);            // 1 oak, 2 tulip poplar, 3 red maple, 4 sweetgum, 5 understory, 6 thinning desert trees
  let r1 = rnd - 0.5; let r2 = fract(rnd * 7.13); let r3 = fract(rnd * 23.71);
  let s = F.season[0].y - array<f32, 7>(0.0, 5.0, -7.0, -6.0, 0.0, 2.0, 0.0)[k] + r1 * 13.0;
  let u = F.season[0].z - array<f32, 7>(0.0, 5.0, -4.0, -3.0, 0.0, -6.0, 0.0)[k] + r1 * 9.0;
  p.leaf = smoothstep(-9.0, 13.0, u) * (1.0 - smoothstep(4.0, 23.0, s));
  p.fresh = 1.0 - smoothstep(8.0, 40.0, u);
  p.turn = max(smoothstep(-24.0, -3.0, s), step(u, -30.0));
  let late = max(smoothstep(6.0, 26.0, s), step(u, -30.0));      // last leaves: brown
  if (k == 1) { p.col = mix(vec3f(0.200, 0.078, 0.026), vec3f(0.265, 0.135, 0.034), r2); p.leaf = max(p.leaf, 0.10 * step(r3, 0.45) * p.turn); }   // some oaks keep dead leaves all winter
  else if (k == 2) { p.col = mix(vec3f(0.350, 0.205, 0.034), vec3f(0.300, 0.190, 0.036), r2); }
  else if (k == 3) { p.col = mix(vec3f(0.265, 0.046, 0.022), vec3f(0.330, 0.130, 0.028), r2); }
  else if (k == 4) { p.col = select(select(vec3f(0.310, 0.200, 0.036), vec3f(0.290, 0.098, 0.026), r2 < 0.65), vec3f(0.200, 0.050, 0.030), r2 < 0.18); }
  else if (k == 5) { p.col = mix(vec3f(0.215, 0.135, 0.038), vec3f(0.180, 0.085, 0.030), r2); }
  else { p.leaf = max(p.leaf, 0.45); p.turn *= 0.35; p.col = vec3f(0.24, 0.18, 0.05); }
  if (k < 6 && r3 < 0.65 * F.season[0].w) { p.col = mix(vec3f(0.36, 0.235, 0.034), vec3f(0.30, 0.165, 0.030), r2 * r2); }   // cottonwood, aspen
  p.col = mix(p.col, vec3f(0.130, 0.072, 0.034), 0.75 * late);
  p.col = mix(vec3f(dot(p.col, vec3f(0.2126, 0.7152, 0.0722))), p.col, 0.86) * TURN_GAIN;
  return p;
}
// leaf albedo b (its tint in) on this date; l: the texel's brightness over the leaf mean
fn seasonLeaf(b: vec3f, l: f32, tint: vec3f, cls: f32, rnd: f32) -> vec3f {
  if (F.season[0].x <= 0.0) { return b; }
  if (cls < 0.5) { return b * mix(vec3f(1.0), vec3f(1.04, 0.84, 0.86), smoothstep(20.0, 45.0, F.season[0].y) + step(F.season[0].z, -15.0)); }   // needles bronze a little in the cold
  let p = phaseOf(cls, rnd);
  let g = clamp(dot(tint, vec3f(0.2126, 0.7152, 0.0722)) / (LEAF_GAIN * 0.8), 0.4, 1.5);
  var o = b * mix(vec3f(1.0), vec3f(1.55, 1.42, 0.85), p.fresh);
  o = mix(o, p.col * l * g * 1.15, p.turn * mix(0.72, 1.0, saturate(fract(rnd * 41.3) * 1.6)));   // many still part green
  return o;
}
fn cardHash(c: vec3f, rnd: f32) -> f32 { let q = floor(c); return fract(sin(dot(q, vec3f(12.9898, 78.233, 37.719)) + rnd * 91.7) * 43758.5453); }
// Share of its leaves a tree still has, 0-255, worked out once a vertex and carried in the top byte of a flat output
// (Phase 19: every twig pixel of both passes worked its tree's date out again)
fn leafShare(cls: f32, rnd: f32) -> u32 {
  if (F.season[0].x <= 0.0 || cls < 0.5) { return 255u; }
  return u32(phaseOf(cls, rnd).leaf * 255.0 + 0.5);
}
// which layer a mesh's leaf card is drawn from: its leaves, or the bare twigs they hung on
fn leafLayer(v: u32, uvx: f32, rel: vec3f, share: u32, rnd: f32) -> u32 {
  if (share == 255u || uvx > 0.5 || (share > 0u && cardHash(rel * 1.7, rnd) * 255.0 < f32(share))) { return u32(vars[v].info.y); }
  return u32(vars[v].sea.y);
}
fn impLayer(v: u32, quv: vec2f, share: u32, rnd: f32) -> u32 {
  if (share == 255u || (share > 0u && cardHash(vec3f(quv * 17.0, 1.0), rnd) * 255.0 < f32(share))) { return v; }
  return u32(vars[v].sea.z);
}
// snow caught on what faces up
fn snowLeaf(b: vec3f, up: f32, h: f32, k: f32) -> vec3f {
  let s = F.season[3].w * k;
  if (s <= 0.0) { return b; }
  return mix(b, SNOW * 0.8, saturate(s * (0.15 + 0.85 * up * up) * (0.55 + 0.9 * h)));
}

fn foliage(base: vec3f, n0: vec3f, V: vec3f, world: vec3f, shadow: f32, scatter: f32, skyVis: f32) -> vec3f {
  let E = sunLight(world.z);
  let L = F.sunDir;
  var n = n0;
  if (dot(n, V) < 0.0) { n = -n; }
  let ndl = dot(n, L);
  // wrap a little: leaf cards are not a smooth surface
  let diff = saturate((ndl + 0.25) / 1.25);
  // light through the leaf: UE two-sided foliage transmits whenever the sun is behind the leaf
  let trans = saturate(-ndl) * (0.6 + 0.4 * pow(saturate(dot(-V, L)), 2.0));
  let sss = base * vec3f(0.85, 1.05, 0.7) * 1.6;
  let h = normalize(L + V);
  // Leaf cuticle: a waxy dielectric (F0 ~0.04, roughness ~0.45). Its sun glint and the sky it mirrors
  // are what make sunlit foliage read blue-green and silvery rather than flat yellow-green.
  let nv = saturate(dot(n, V));
  let fres = 0.04 + 0.16 * pow(1.0 - nv, 5.0);   // rough cuticle: Fresnel rise is damped
  let ndh = saturate(dot(n, h));
  let spec = fres * pow(ndh, 10.0) * 0.12 * saturate(ndl);   // (0.5 frosted whole sprays white against the sun: 19.4)
  let skySpec = fres * 0.15 * ambientFor(reflect(-V, n));
  let direct = (base * diff + sss * trans) / PI + vec3f(spec);
  // Canopy multiple scattering: sunlight transmitted and reflected between leaves fills the crown's
  // shadowed interior with green light (real crowns' shadows are much lighter than a single bounce).
  // scatter (per species, VarInfo info.w): broad thin leaves pass and reflect far more light between them than
  // needles; with the broadleaf amount a ponderosa crown's shaded side stayed half as bright as its sunlit side, and
  // from above touching crowns ran together where the photo shows each one's dark north side (6B.0, Boulder)
  let bounce = base * vec3f(0.8, 1.0, 0.8) * E * CROWN_SCATTER * scatter;
  return direct * E * shadow + base * (ambientFor(n) * 1.1 * skyVis + lampLight(world, vec3f(0.0, 0.0, 1.0)) * 0.30) + bounce + skySpec;
}

// foliage() for bare twigs, without the terms that need the eye: the wax shine is a mean one
fn twigs(base: vec3f, n: vec3f, world: vec3f, shadow: f32, skyVis: f32, scatter: f32) -> vec3f {
  let ndl = dot(n, F.sunDir);
  let E = sunLight(world.z);
  let sun = vec3f(saturate((ndl + 0.25) / 1.25)) + vec3f(0.85, 1.05, 0.7) * 1.1 * saturate(-ndl);
  let sky = ambientFor(n);
  return base * (E * (sun / PI * shadow + vec3f(0.144, 0.18, 0.144) * scatter) + sky * 1.1 * skyVis + lampLight(world, vec3f(0.0, 0.0, 1.0)) * 0.30) + sky * 0.008;
}

// ---------------------------------------------------------------- mesh LODs
// Only what must be interpolated: the GPU writes every vertex's outputs to memory and reads them back per tile, and at
// 60 m over forest that is ~2 M leaf-card vertices (17 floats each cost ~10 ms a frame; WORKPLAN 12.2). Tint, crown
// normal and crown depth follow from the instance and the position, so the fragment shader works them out.
struct MVO {
  @invariant @builtin(position) pos: vec4f,
  @location(0) rel: vec3f,                       // from the tree's base, world axes (m)
  @location(1) nrm: vec3f,
  @location(2) uv: vec2f,
  @location(3) @interpolate(flat) idx: u32,      // instance; top byte: its leaf share
};

@vertex fn vsMesh(@location(0) p0: vec4f, @location(1) nrm: vec4f, @location(2) v: f32, @builtin(instance_index) ii: u32) -> MVO {
  let idx = visible[D.base + ii];
  let a = inst[idx * 3u];
  let b = inst[idx * 3u + 1u];
  let an = aniso(inst[idx * 3u + 2u]);
  let cs = vec2f(cos(a.w), sin(a.w));
  let l = p0.xyz * posScale(vars[D.variant]) * vec3f(b.x, b.x, b.y);
  let rel = vec3f(vec2f(cs.x * l.x - cs.y * l.y, cs.y * l.x + cs.x * l.y) * an, l.z);
  let q = nrm.xyz / vec3f(b.x, b.x, b.y);
  var o: MVO;
  o.pos = F.viewProj * vec4f(a.xyz + rel - F.camPos, 1.0);
  o.rel = rel;
  o.nrm = normalize(vec3f(vec2f(cs.x * q.x - cs.y * q.y, cs.y * q.x + cs.x * q.y) / an, q.z));
  o.uv = vec2f(p0.w, v);
  o.idx = idx | (leafShare(vars[D.variant].sea.x, b.w) << 24u);
  return o;
}

// what the instance adds at a point of its mesh
struct Leaf { world: vec3f, tint: vec3f, ao: f32, cn: vec3f, rnd: f32 };
fn leafAt(i: MVO) -> Leaf {
  let a = inst[(i.idx & 0xffffffu) * 3u];
  let b = inst[(i.idx & 0xffffffu) * 3u + 1u];
  let c = inst[(i.idx & 0xffffffu) * 3u + 2u];
  let crown = vars[D.variant].crown.xyz;
  let radii = max(vars[D.variant].radii.xyz, vec3f(0.1));
  let an = aniso(c);
  let cs = vec2f(cos(a.w), sin(a.w));
  var o: Leaf;
  o.world = a.xyz + i.rel;
  let r = i.rel.xy / an;
  let p = vec3f(vec2f(cs.x * r.x + cs.y * r.y, cs.x * r.y - cs.y * r.x) / b.x, i.rel.z / b.y);   // mesh space
  let e = (p - crown) / radii;
  o.ao = mix(CROWN_DARK, 1.0, pow(saturate(length(e)), 1.6)) * clump(p);                                          // crownAO
  // outward normal of the crown's ellipsoid at this point (world): the crown as a volume facing the sun
  let q = e / radii;
  o.cn = vec3f(vec2f(cs.x * q.x - cs.y * q.y, cs.y * q.x + cs.x * q.y) / an, q.z);
  // LOD1 reads brighter than LOD0 by an amount that depends on the view: straight down it wants ~0.6, at 150 m
  // oblique ~0.8 (WORKPLAN 4.8); lodGain[1] (0.7) is the middle, moved by the depression angle of this tree
  var gain = D.gain;
  if (gain < 0.99) {
    let dv = a.xyz - F.camPos;
    let down = saturate(-dv.z / max(length(dv), 1.0));
    gain += 0.14 - 0.24 * smoothstep(0.35, 0.95, down);
  }
  o.tint = c.rgb * hueVar(b.w) * needle(vars[D.variant].sea.x) * LEAF_GAIN * gain;
  o.rnd = b.w;
  return o;
}

struct FOut { @location(0) c: vec4f };

// Leaf/bark normal map (DirectX convention) applied with a screen-space cotangent frame (no vertex tangents).
fn atlasNormal(N: vec3f, world: vec3f, uv: vec2f, layer: u32) -> vec3f {
  var nm = textureSample(texB, smp, uv, layer).xyz * 2.0 - 1.0;
  nm.y = -nm.y;
  nm = vec3f(nm.xy * select(2.0, 1.0, uv.x > 0.5), nm.z);   // foliage: exaggerate pucker so leaves facet
  let dp1 = dpdx(world); let dp2 = dpdy(world);
  let du1 = dpdx(uv); let du2 = dpdy(uv);
  let p2 = cross(dp2, N); let p1 = cross(N, dp1);
  let T = p2 * du1.x + p1 * du2.x;
  let B = p2 * du1.y + p1 * du2.y;
  let im = inverseSqrt(max(max(dot(T, T), dot(B, B)), 1e-20));
  let n = T * im * nm.x + B * im * nm.y + N * max(nm.z, 0.2);
  return select(N, normalize(n), dot(n, n) > 1e-8);
}

@fragment fn fsMesh(i: MVO) -> FOut {
  // Crown volume (6B.0): from above, real crowns are lit on the sun side and dark on the far side (a cone or a dome
  // shades itself); a cloud of sky-facing leaf cards lit one by one is evenly bright, a flat disc beside the photo's
  // crowns (Boulder ponderosa at 400 m). The leaf normal leans toward the crown's outward normal.
  let lf = leafAt(i);
  let cn = lf.cn;
  let layer = u32(vars[D.variant].info.y);
  let ly = leafLayer(D.variant, i.uv.x, i.rel, i.idx >> 24u, lf.rnd);
  let bareT = ly != layer;
  let t = textureSample(texA, smp, i.uv, ly);
  if (bareT) {
    // twigs: thin wood, a few to a pixel, so no surface detail, no light through them and no waxy shine
    var tw = twig(t.rgb) * mix(0.75, 1.0, lf.ao);
    if (F.season[3].w > 0.0) { tw = snowLeaf(tw, abs(i.nrm.z), cardHash(i.rel * 2.3, lf.rnd), 0.22); }
    let toV = F.camPos - lf.world;
    let nf = normalize(i.nrm) * select(1.0, -1.0, dot(i.nrm, toV) < 0.0);
    var q: FOut;
    q.c = vec4f(twigs(tw, normalize(mix(nf, select(vec3f(0.0, 0.0, 1.0), normalize(cn), dot(cn, cn) > 1e-6), CROWN_NORMAL)), lf.world, canopyShadow(lf.world, nf), 1.0, vars[D.variant].info.w), saturate(t.a * 1.3));
    return q;
  }
  let nmap = normalize(mix(atlasNormal(normalize(i.nrm), i.rel, i.uv, layer), select(vec3f(0.0, 0.0, 1.0), normalize(cn), dot(cn, cn) > 1e-6), CROWN_NORMAL));
  // right half of the atlas is bark: it keeps its own colour (the leaf tint/gain is for foliage only)
  let bark = i.uv.x > 0.5;
  var tc = t.rgb;
  if (bark) { tc = mix(vec3f(dot(tc, vec3f(0.2126, 0.7152, 0.0722))), tc, 0.55) * 0.85;   // bark: greyer, real trunks are muted; plates and the dark between them
    let bl = dot(t.rgb, vec3f(0.2126, 0.7152, 0.0722)); tc *= clamp(pow(bl / 0.09, 0.9), 0.62, 2.0) * select(vec3f(1.0), vec3f(1.12, 1.0, 0.86), vars[D.variant].sea.x < 0.5); }
  else { tc = leafColour(tc); }
  // from beneath, a crown is seen by the light that comes down through its leaves, not by the dark between its clumps
  let V = normalize(F.camPos - lf.world);
  let under = smoothstep(0.15, 0.6, -V.z);
  let ao = mix(lf.ao, max(lf.ao, 0.45 + 0.55 * lf.ao), under);
  var base = tc * select(lf.tint, vec3f(1.0), bark) * ao;
  let cls = vars[D.variant].sea.x;
  if (!bark) { base = seasonLeaf(base, dot(t.rgb, vec3f(0.2126, 0.7152, 0.0722)) / 0.075 * ao, lf.tint, cls, lf.rnd); }
  if (F.season[3].w > 0.0) { base = snowLeaf(base, abs(i.nrm.z), cardHash(i.rel * 2.3, lf.rnd), select(select(0.35, 0.5, cls < 0.5), 0.22, bark)); }
  let sh = canopyShadow(lf.world, normalize(i.nrm));
  var o: FOut;
  // anti-aliased alpha test: crisp leaf coverage (alpha-to-coverage with fractional alpha dithers into a
  // screen-door veil), softened only across the edge pixel
  let ac = saturate((t.a - 0.45) / max(fwidth(t.a), 1e-4) + 0.5);
  o.c = vec4f(foliage(base, nmap, V, lf.world, sh, vars[D.variant].info.w * (1.0 + 1.2 * under), 1.0), ac);
  return o;
}
// Coverage first, colour second (WORKPLAN 12.2). Leaf cards lie 5-10 deep and alpha-to-coverage keeps the GPU from
// dropping the hidden ones, so every layer paid for the full leaf shading. The cut-outs are laid down first with this
// (one lookup, no colour written), then fsMesh / fsImp run at equal depth: once per visible sample.
@fragment fn fsMeshZ(i: MVO) -> FOut {
  let ly = leafLayer(D.variant, i.uv.x, i.rel, i.idx >> 24u, inst[(i.idx & 0xffffffu) * 3u + 1u].w);
  var a = textureSample(texA, smp, i.uv, ly).a;
  // a card seen nearly edge-on is a smear of its texture, not leaves: gone below about 5 degrees
  if (i.uv.x < 0.5) { let ux = dpdx(i.uv); let uy = dpdy(i.uv); a *= smoothstep(0.05, 0.13, abs(ux.x * uy.y * 2.0 - ux.y * uy.x * 2.0) / max(4.0 * (ux.x * ux.x + uy.x * uy.x) + ux.y * ux.y + uy.y * uy.y, 1e-14)); }
  var o: FOut;
  o.c = vec4f(0.0, 0.0, 0.0, select(saturate((a - 0.45) / max(fwidth(a), 1e-4) + 0.5), veil(a * 1.3, i.pos.xy, floor(dot(i.rel, vec3f(1.7, 2.3, 1.1)))), ly != u32(vars[D.variant].info.y)));
  return o;
}
@fragment fn fsImpZ(i: IVO) -> FOut {
  var a = 0.0;
  let ly = impLayer(i.variant & 255u, i.quv, i.variant >> 8u, i.yaw_var.y);
  for (var k = 0u; k < 4u; k++) { a += textureSample(texA, smp, frameUV(i.frames[k], i.quv), ly).a * i.fw[k]; }
  var o: FOut;
  o.c = vec4f(0.0, 0.0, 0.0, select(saturate((a - 0.42) / max(fwidth(a), 1e-4) + 0.5), veil(a * 1.1, i.pos.xy, i.yaw_var.y * 97.0), ly != (i.variant & 255u)));
  return o;
}

// Crown transmittance (6B.0): a needle crown lets a share of the sun through its clumps (ponderosa ~0.4, Douglas fir
// ~0.25); alpha-tested cards in a shadow map of 0.3-1 m texels cast it as a solid disc, so dense western stands went
// black between the lit tops (Boulder 400 m: shadows at 0.12 of the median luma, the photo's at 0.4). Foliage
// fragments drop out of the shadow pass at that rate (hashed on world position, so the pattern is stable);
// the shadow filter turns the holes into partial shade. Bark always casts. Broadleaf species: 0.
fn hash3(p: vec3f) -> f32 { return fract(sin(dot(floor(p * 7.0), vec3f(12.9898, 78.233, 37.719))) * 43758.5453); }
@fragment fn fsMeshShadow(i: MVO) {
  let ly = leafLayer(D.variant, i.uv.x, i.rel, i.idx >> 24u, inst[(i.idx & 0xffffffu) * 3u + 1u].w);
  let a = textureSample(texA, smp, i.uv, ly).a;
  if (a < select(0.45, 0.02 + 0.6 * hash3(inst[(i.idx & 0xffffffu) * 3u].xyz + i.rel + 3.0), ly != u32(vars[D.variant].info.y))) { discard; }
  let tr = vars[D.variant].info.z;
  if (tr > 0.0 && i.uv.x < 0.5 && hash3(inst[(i.idx & 0xffffffu) * 3u].xyz + i.rel) < tr) { discard; }
}

// ---------------------------------------------------------------- impostors
fn hemiOctEncode(d: vec3f) -> vec2f {
  let p = d.xy / (abs(d.x) + abs(d.y) + d.z);
  return vec2f(p.x + p.y, p.x - p.y);
}
fn hemiOctDecode(e: vec2f) -> vec3f {
  let t = vec2f(e.x + e.y, e.x - e.y) * 0.5;
  return normalize(vec3f(t, 1.0 - abs(t.x) - abs(t.y)));
}
fn billboardBasis(d: vec3f) -> mat2x3f {   // (right, up) for a viewer in direction d from the tree
  var r = vec3f(1.0, 0.0, 0.0);
  if (abs(d.z) < 0.999) { r = normalize(cross(vec3f(0.0, 0.0, 1.0), d)); }
  return mat2x3f(r, cross(d, r));
}

struct IVO {
  @invariant @builtin(position) pos: vec4f,
  @location(0) world: vec3f,
  @location(1) quv: vec2f,
  @location(2) tint: vec3f,
  @location(3) @interpolate(flat) frames: vec4u,     // 4 nearest frame indices (x + y * N)
  @location(4) fw: vec4f,                            // their bilinear weights
  @location(5) @interpolate(flat) yaw_var: vec2f,
  @location(6) @interpolate(flat) variant: u32,      // above bit 8: leaf share
  @location(7) @interpolate(flat) crownC: vec3f,     // crown ellipsoid: world centre and radii (shading, fsImp)
  @location(8) @interpolate(flat) crownR: vec3f,
};

@vertex fn vsImp(@builtin(vertex_index) vi_: u32, @builtin(instance_index) ii: u32) -> IVO {
  let idx = visible[D.base + ii];
  let a = inst[idx * 3u];
  let b = inst[idx * 3u + 1u];
  let c = inst[idx * 3u + 2u];
  let vi = vars[u32(b.z)];   // one draw holds every variant's impostors
  let centre = vec3f(a.xy, a.z + vi.info.x * b.y);
  let view = normalize(F.camPos - centre);
  // tree-local view direction (undo yaw, undo anisotropic scale), upper hemisphere only
  var lv = rotZ(view, -a.w);
  lv = normalize(vec3f(lv.xy / b.x, max(lv.z, 0.0) / b.y));
  lv = normalize(vec3f(lv.xy, max(lv.z, 0.02)));
  let g = (hemiOctEncode(lv) * 0.5 + 0.5) * (IMP_N - 1.0);
  let g0 = clamp(floor(g), vec2f(0.0), vec2f(IMP_N - 2.0));
  let f = saturate(g - g0);
  let base = u32(g0.x) + u32(g0.y) * u32(IMP_N);
  const corner = array<vec2f, 4>(vec2f(-1.0, -1.0), vec2f(1.0, -1.0), vec2f(-1.0, 1.0), vec2f(1.0, 1.0));
  let q = corner[vi_];
  let bb = billboardBasis(view);
  let R = vi.crown.w;
  let up = bb[1];
  let sUp = mix(b.x, b.y, abs(up.z));
  var d = bb[0] * q.x * R * b.x + up * q.y * R * sUp;
  d = vec3f(d.xy * aniso(c), d.z);
  let world = centre + d;
  var o: IVO;
  o.pos = F.viewProj * vec4f(world - F.camPos, 1.0);
  o.world = world;
  o.crownC = vec3f(a.xy + rotZ(vec3f(vi.crown.xy * b.x * aniso(c), 0.0), a.w).xy, a.z + vi.crown.z * b.y);
  o.crownR = max(vi.radii.xyz, vec3f(0.1)) * vec3f(b.x * aniso(c), b.y);
  o.quv = vec2f(q.x * 0.5 + 0.5, 0.5 - q.y * 0.5);
  o.tint = c.rgb * hueVar(b.w) * needle(vi.sea.x) * LEAF_GAIN * D.gain;
  o.frames = vec4u(base, base + 1u, base + u32(IMP_N), base + u32(IMP_N) + 1u);
  o.fw = vec4f((1.0 - f.x) * (1.0 - f.y), f.x * (1.0 - f.y), (1.0 - f.x) * f.y, f.x * f.y);
  o.yaw_var = vec2f(a.w, b.w);
  o.variant = u32(b.z) | (leafShare(vi.sea.x, b.w) << 8u);
  return o;
}

fn frameUV(fi: u32, quv: vec2f) -> vec2f {
  let fx = f32(fi % u32(IMP_N));
  let fy = f32(fi / u32(IMP_N));
  // inset half a texel-ish so neighbouring frames don't bleed at lower mips
  return (vec2f(fx, fy) + clamp(quv, vec2f(0.01), vec2f(0.99))) / IMP_N;
}

@fragment fn fsImp(i: IVO) -> FOut {
  var alb = vec4f(0.0);
  var nrm = vec3f(0.0);
  var leafy = 0.0;
  let ly = impLayer(i.variant & 255u, i.quv, i.variant >> 8u, i.yaw_var.y);
  let bareT = ly != (i.variant & 255u);
  for (var k = 0u; k < 4u; k++) {
    let uv = frameUV(i.frames[k], i.quv);
    let ak = textureSample(texA, smp, uv, ly);
    alb += ak * i.fw[k];
    let nk = textureSample(texB, smp, uv, ly);
    if (bareT) { nrm += (nk.xyz * 2.0 - nk.a) * i.fw[k]; continue; }      // (laid over one another: already weighted)
    nrm += (nk.xyz * 2.0 - 1.0) * (i.fw[k] * ak.a);
    leafy += nk.a * i.fw[k] * ak.a;
  }
  leafy = leafy / max(alb.a, 1e-3);
  let depthT = saturate(leafy * 2.0 - 1.0);   // crown depth term of the foliage under this texel
  leafy = saturate(leafy * 2.0);
  let a = select(saturate((alb.a - 0.42) / max(fwidth(alb.a), 1e-4) + 0.5), saturate(alb.a * 1.1), bareT);   // crisp clumps with real holes, no veil
  var base = alb.rgb / max(alb.a, 1e-3) * mix(vec3f(0.85), i.tint, leafy);
  let cls = vars[i.variant & 255u].sea.x;
  if (F.season[0].x > 0.0) {
    if (bareT) { base = twig(base / 0.85); }
    if (!bareT) { base = mix(base, seasonLeaf(base, dot(alb.rgb, vec3f(0.2126, 0.7152, 0.0722)) / max(alb.a, 1e-3) / 0.075, i.tint, cls, i.yaw_var.y), leafy); }
    base = snowLeaf(base, 0.6, cardHash(vec3f(i.quv * 24.0, 2.0), i.yaw_var.y), select(select(0.35, 0.42, cls < 0.5), 0.22, bareT));
  }
  var n = rotZ(normalize(nrm + vec3f(0.0, 0.0, 1e-3)), i.yaw_var.x);
  // where this pixel's view ray meets the crown ellipsoid: the card itself runs through the tree's middle (seen
  // from above it lies at half the height, inside the canopy and under the neighbours' shadows: a stand on a slope
  // facing away from the sun went black from 1500 m), and its baked normals are the leaf cards', so a crown lit
  // evenly across and touching neighbours ran together into one bright blob where the photo's are parted by their
  // shaded north sides (6B.0, Boulder). Past the ellipsoid's outline the ray's closest point stands in.
  let rd = normalize(i.world - F.camPos);
  let ro = (F.camPos - i.crownC) / i.crownR;
  let dd = rd / i.crownR;
  let qa = dot(dd, dd);
  let qb = dot(ro, dd);
  let disc = qb * qb - qa * (dot(ro, ro) - 1.0);
  let tc = select(-qb / qa, (-qb - sqrt(max(disc, 0.0))) / qa, disc > 0.0);
  let ue = ro + dd * tc;                                  // unit-sphere space
  let surf = i.crownC + ue * i.crownR;
  let sph = normalize(ue / i.crownR);
  let selfSun = mix(select(IMP_CROWN_FLOOR, 0.7, bareT), 1.0, smoothstep(0.05, 0.75, dot(sph, F.sunDir)));   // a bare crown hides little of itself
  let V = normalize(F.camPos - i.world);
  // a billboard can't self-shadow through the shadow map: occlude sunlight deep inside the crown instead
  // the floor: light scattered between crowns and leaves fills a real canopy's shade. From straight above the
  // render's crown-to-crown brightness spread was twice the photo's (luma CV 0.18 vs 0.085 at 400 m, pax) with
  // full-depth shade; a floor of 0.5 overshot at 1500 m (4.8)
  let sh = IMP_SHADE_FLOOR + (1.0 - IMP_SHADE_FLOOR) * canopyShadow(mix(i.world, surf, 0.5), n) * mix(1.0, smoothstep(0.1, 0.75, depthT), leafy) * selfSun;
  var o: FOut;
  // sky the crown's surface sees: the half-space above its tangent plane, less on the sides and underneath (a
  // shaded flank lit by the whole sky drew blue-black from above where the photo's shade is dark olive, 6B.0)
  let skyVis = mix(1.0, 0.5 + 0.5 * sph.z, IMP_SKY_OCC);
  if (bareT) { o.c = vec4f(twigs(base, select(n, -n, dot(n, V) < 0.0), i.world, sh, skyVis, vars[i.variant & 255u].info.w), a); return o; }
  o.c = vec4f(foliage(base, n, V, i.world, sh, vars[i.variant & 255u].info.w, skyVis), a);
  return o;
}
// Shadow maps: hundreds of thousands of cards, so the vertex passes on only what the silhouette needs (vsImp's nine
// outputs were most of the pass). One frame is enough seen from the sun: the heaviest-weighted of the four.
struct ISO {
  @builtin(position) pos: vec4f,
  @location(0) uv: vec2f,
  @location(1) world: vec3f,
  @location(2) @interpolate(flat) variant: u32,
  @location(3) @interpolate(flat) rnd: f32,
};
@vertex fn vsImpShadow(@builtin(vertex_index) vi_: u32, @builtin(instance_index) ii: u32) -> ISO {
  let idx = visible[D.base + ii];
  let a = inst[idx * 3u];
  let b = inst[idx * 3u + 1u];
  let c = inst[idx * 3u + 2u];
  let vi = vars[u32(b.z)];
  let view = F.sunDir;
  var lv = rotZ(view, -a.w);
  lv = normalize(vec3f(lv.xy / b.x, max(lv.z, 0.0) / b.y));
  lv = normalize(vec3f(lv.xy, max(lv.z, 0.02)));
  let g = clamp(round((hemiOctEncode(lv) * 0.5 + 0.5) * (IMP_N - 1.0)), vec2f(0.0), vec2f(IMP_N - 1.0));
  const corner = array<vec2f, 4>(vec2f(-1.0, -1.0), vec2f(1.0, -1.0), vec2f(-1.0, 1.0), vec2f(1.0, 1.0));
  let q = corner[vi_];
  let bb = billboardBasis(view);
  let R = vi.crown.w;
  let up = bb[1];
  var d = bb[0] * q.x * R * b.x + up * q.y * R * mix(b.x, b.y, abs(up.z));
  d = vec3f(d.xy * aniso(c), d.z);
  var o: ISO;
  o.world = vec3f(a.xy, a.z + vi.info.x * b.y) + d;
  o.pos = F.viewProj * vec4f(o.world - F.camPos, 1.0);
  o.uv = (g + vec2f(q.x * 0.49 + 0.5, 0.5 - q.y * 0.49)) / IMP_N;
  o.variant = u32(b.z) | (leafShare(vi.sea.x, b.w) << 8u);
  o.rnd = b.w;
  return o;
}
@fragment fn fsImpShadow(i: ISO) {
  let ly = impLayer(i.variant & 255u, fract(i.uv * IMP_N), i.variant >> 8u, i.rnd);
  let a = textureSampleLevel(texA, smp, i.uv, ly, 1.0).a;
  if (a < select(0.45, 0.02 + 0.95 * hash3(i.world + 3.0), ly != (i.variant & 255u))) { discard; }
  let tr = vars[i.variant & 255u].info.z;   // crown transmittance, as fsMeshShadow
  if (tr > 0.0 && hash3(i.world) < tr) { discard; }
}

// ---------------------------------------------------------------- impostor bake (once at load)
struct Bake { dir: vec4f, centreR: vec4f, variant: vec4u };
@group(3) @binding(0) var<uniform> BK: Bake;

struct BVO {
  @builtin(position) pos: vec4f,
  @location(0) nrm: vec3f,
  @location(1) uv: vec2f,
  @location(2) ao: f32,
  @location(3) @interpolate(flat) atlas: u32,
};
@vertex fn vsBake(@location(0) p0: vec4f, @location(1) nrm: vec4f, @location(2) v: f32) -> BVO {
  let d = BK.dir.xyz;
  let bb = billboardBasis(d);
  let p = p0.xyz * posScale(vars[BK.variant.x]);
  let q = p - BK.centreR.xyz;
  let R = BK.centreR.w;
  var o: BVO;
  o.pos = vec4f(dot(q, bb[0]) / R, dot(q, bb[1]) / R, 0.5 - dot(q, d) / (2.0 * R), 1.0);
  o.nrm = nrm.xyz;
  o.uv = vec2f(p0.w, v);
  let vi = vars[BK.variant.x];
  o.ao = crownAO(p, vi);
  o.atlas = BK.variant.y;
  return o;
}
struct BOut { @location(0) alb: vec4f, @location(1) nrm: vec4f };
// Bare crowns: twigs far finer than a pixel, laid over one another by how much of it they cover (blended, no depth)
@fragment fn fsBakeBare(i: BVO) -> BOut {
  let wood = i.uv.x > 0.5;
  let t = textureSample(texA, smp, i.uv, select(BK.variant.z, i.atlas, wood));
  let a = select(saturate(t.a * 1.15), 1.0, wood);
  if (a < 0.004) { discard; }
  var n = normalize(i.nrm);
  if (dot(n, BK.dir.xyz) < 0.0) { n = -n; }
  var tc = t.rgb * mix(0.75, 1.0, i.ao);
  if (wood) { tc = mix(vec3f(dot(t.rgb, vec3f(0.2126, 0.7152, 0.0722))), t.rgb, 0.55); }
  var o: BOut;
  o.alb = vec4f(tc, a);
  o.nrm = vec4f(n * 0.5 + 0.5, a);
  return o;
}
@fragment fn fsBake(i: BVO, @builtin(front_facing) ff: bool) -> BOut {
  let t = textureSample(texA, smp, i.uv, i.atlas);
  if (t.a < 0.45) { discard; }
  var n = normalize(i.nrm);
  if (dot(n, BK.dir.xyz) < 0.0) { n = -n; }   // leaf cards face the viewer
  var o: BOut;
  var tc = t.rgb;
  if (i.uv.x > 0.5) { tc = mix(vec3f(dot(tc, vec3f(0.2126, 0.7152, 0.0722))), tc, 0.55) * 0.85 / 0.85; }
  else { tc = leafColour(tc); }
  o.alb = vec4f(tc * i.ao, 1.0);
  // a: bark 0; foliage 0.5 + 0.5 * crown depth term (1 = outer shell, lower = deep inside the crown)
  o.nrm = vec4f(n * 0.5 + 0.5, select(0.5 + 0.5 * saturate((i.ao - CROWN_DARK) / (1.0 - CROWN_DARK)), 0.0, i.uv.x > 0.5));
  return o;
}
