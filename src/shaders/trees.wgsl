// Procedural lidar trees: mesh LODs near, octahedral impostors far, plus the impostor bake.
// Prepended: frame, atmo_common, render_common.

struct VarInfo { crown: vec4f, radii: vec4f, info: vec4f };   // crown: centre xyz (m, mesh space), bound radius; radii: crown radii, height; info.x: bake centre z, y atlas, z crown transmittance
struct Draw { base: u32, variant: u32, gain: f32, pad1: u32 };   // gain: foliage brightness of this LOD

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
const LEAF_GAIN: f32 = 1.6;   // in-engine canopy shading compensation (render-from-above vs ortho canopy)

fn rotZ(p: vec3f, a: f32) -> vec3f {
  let c = cos(a); let s = sin(a);
  return vec3f(c * p.x - s * p.y, s * p.x + c * p.y, p.z);
}

// leaf colour: per-tree tint (species x form x NAIP brightness), per-tree hue variation, crown depth
fn crownAO(local: vec3f, vi: VarInfo) -> f32 {
  let d = saturate(length((local - vi.crown.xyz) / vi.radii.xyz));
  return mix(0.38, 1.0, pow(d, 1.6));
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
const LEAF_HUE = vec3f(0.72, 1.146, 0.388);
const CROWN_NORMAL: f32 = 0.55;
const IMP_CROWN_FLOOR: f32 = 0.2;
const IMP_SKY_OCC: f32 = 1.0;
fn leafColour(tc: vec3f) -> vec3f { return mix(vec3f(dot(tc, vec3f(0.2126, 0.7152, 0.0722))) * LEAF_HUE, tc, 0.3); }
// per-tree variation, mostly brightness: from straight above the photo's crowns differ in R/G by only 0.02 (SD
// over 3 m, pax); the wider swing this had (R/G +-5 %) read as olive and yellow crowns in a green canopy (4.8)
fn hueVar(rnd: f32) -> vec3f { return mix(vec3f(0.9, 0.93, 0.83), vec3f(1.04, 1.06, 0.9), rnd); }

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
  let spec = fres * pow(ndh, 10.0) * 0.5 * saturate(ndl);
  let skySpec = fres * 0.15 * ambientFor(reflect(-V, n));
  let direct = (base * diff + sss * trans) / PI + vec3f(spec);
  // Canopy multiple scattering: sunlight transmitted and reflected between leaves fills the crown's
  // shadowed interior with green light (real crowns' shadows are much lighter than a single bounce).
  // scatter (per species, VarInfo info.w): broad thin leaves pass and reflect far more light between them than
  // needles; with the broadleaf amount a ponderosa crown's shaded side stayed half as bright as its sunlit side, and
  // from above touching crowns ran together where the photo shows each one's dark north side (6B.0, Boulder)
  let bounce = base * vec3f(0.8, 1.0, 0.8) * E * 0.18 * scatter;
  return direct * E * shadow + base * (ambientFor(n) * 1.1 * skyVis + lampLight(world, vec3f(0.0, 0.0, 1.0)) * 0.30) + bounce + skySpec;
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
  @location(3) @interpolate(flat) idx: u32,      // instance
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
  o.idx = idx;
  return o;
}

// what the instance adds at a point of its mesh
struct Leaf { world: vec3f, tint: vec3f, ao: f32, cn: vec3f };
fn leafAt(i: MVO) -> Leaf {
  let a = inst[i.idx * 3u];
  let b = inst[i.idx * 3u + 1u];
  let c = inst[i.idx * 3u + 2u];
  let crown = vars[D.variant].crown.xyz;
  let radii = max(vars[D.variant].radii.xyz, vec3f(0.1));
  let an = aniso(c);
  let cs = vec2f(cos(a.w), sin(a.w));
  var o: Leaf;
  o.world = a.xyz + i.rel;
  let r = i.rel.xy / an;
  let p = vec3f(vec2f(cs.x * r.x + cs.y * r.y, cs.x * r.y - cs.y * r.x) / b.x, i.rel.z / b.y);   // mesh space
  let e = (p - crown) / radii;
  o.ao = mix(0.38, 1.0, pow(saturate(length(e)), 1.6));                                          // crownAO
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
  o.tint = c.rgb * hueVar(b.w) * LEAF_GAIN * gain;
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
  let nmap = normalize(mix(atlasNormal(normalize(i.nrm), i.rel, i.uv, layer), select(vec3f(0.0, 0.0, 1.0), normalize(cn), dot(cn, cn) > 1e-6), CROWN_NORMAL));
  let t = textureSample(texA, smp, i.uv, layer);
  // right half of the atlas is bark: it keeps its own colour (the leaf tint/gain is for foliage only)
  let bark = i.uv.x > 0.5;
  var tc = t.rgb;
  if (bark) { tc = mix(vec3f(dot(tc, vec3f(0.2126, 0.7152, 0.0722))), tc, 0.55) * 0.85; }   // bark: greyer, real trunks are muted
  else { tc = leafColour(tc); }
  let base = tc * select(lf.tint, vec3f(1.0), bark) * lf.ao;
  let V = normalize(F.camPos - lf.world);
  let sh = canopyShadow(lf.world, normalize(i.nrm));
  var o: FOut;
  // anti-aliased alpha test: crisp leaf coverage (alpha-to-coverage with fractional alpha dithers into a
  // screen-door veil), softened only across the edge pixel
  let ac = saturate((t.a - 0.45) / max(fwidth(t.a), 1e-4) + 0.5);
  o.c = vec4f(foliage(base, nmap, V, lf.world, sh, vars[D.variant].info.w, 1.0), ac);
  return o;
}
// Coverage first, colour second (WORKPLAN 12.2). Leaf cards lie 5-10 deep and alpha-to-coverage keeps the GPU from
// dropping the hidden ones, so every layer paid for the full leaf shading. The cut-outs are laid down first with this
// (one lookup, no colour written), then fsMesh / fsImp run at equal depth: once per visible sample.
@fragment fn fsMeshZ(i: MVO) -> FOut {
  let a = textureSample(texA, smp, i.uv, u32(vars[D.variant].info.y)).a;
  var o: FOut;
  o.c = vec4f(0.0, 0.0, 0.0, saturate((a - 0.45) / max(fwidth(a), 1e-4) + 0.5));
  return o;
}
@fragment fn fsImpZ(i: IVO) -> FOut {
  var a = 0.0;
  for (var k = 0u; k < 4u; k++) { a += textureSample(texA, smp, frameUV(i.frames[k], i.quv), i.variant).a * i.fw[k]; }
  var o: FOut;
  o.c = vec4f(0.0, 0.0, 0.0, saturate((a - 0.42) / max(fwidth(a), 1e-4) + 0.5));
  return o;
}

// Crown transmittance (6B.0): a needle crown lets a share of the sun through its clumps (ponderosa ~0.4, Douglas fir
// ~0.25); alpha-tested cards in a shadow map of 0.3-1 m texels cast it as a solid disc, so dense western stands went
// black between the lit tops (Boulder 400 m: shadows at 0.12 of the median luma, the photo's at 0.4). Foliage
// fragments drop out of the shadow pass at that rate (hashed on world position, so the pattern is stable);
// the shadow filter turns the holes into partial shade. Bark always casts. Broadleaf species: 0.
fn hash3(p: vec3f) -> f32 { return fract(sin(dot(floor(p * 7.0), vec3f(12.9898, 78.233, 37.719))) * 43758.5453); }
@fragment fn fsMeshShadow(i: MVO) {
  if (textureSample(texA, smp, i.uv, u32(vars[D.variant].info.y)).a < 0.45) { discard; }
  let tr = vars[D.variant].info.z;
  if (tr > 0.0 && i.uv.x < 0.5 && hash3(inst[i.idx * 3u].xyz + i.rel) < tr) { discard; }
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
  @location(6) @interpolate(flat) variant: u32,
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
  o.tint = c.rgb * hueVar(b.w) * LEAF_GAIN * D.gain;
  o.frames = vec4u(base, base + 1u, base + u32(IMP_N), base + u32(IMP_N) + 1u);
  o.fw = vec4f((1.0 - f.x) * (1.0 - f.y), f.x * (1.0 - f.y), (1.0 - f.x) * f.y, f.x * f.y);
  o.yaw_var = vec2f(a.w, b.w);
  o.variant = u32(b.z);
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
  for (var k = 0u; k < 4u; k++) {
    let uv = frameUV(i.frames[k], i.quv);
    let ak = textureSample(texA, smp, uv, i.variant);
    alb += ak * i.fw[k];
    let nk = textureSample(texB, smp, uv, i.variant);
    nrm += (nk.xyz * 2.0 - 1.0) * (i.fw[k] * ak.a);
    leafy += nk.a * i.fw[k] * ak.a;
  }
  leafy = leafy / max(alb.a, 1e-3);
  let depthT = saturate(leafy * 2.0 - 1.0);   // crown depth term of the foliage under this texel
  leafy = saturate(leafy * 2.0);
  let a = saturate((alb.a - 0.42) / max(fwidth(alb.a), 1e-4) + 0.5);   // crisp clumps with real holes, no veil
  let base = alb.rgb / max(alb.a, 1e-3) * mix(vec3f(0.85), i.tint, leafy);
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
  let selfSun = mix(IMP_CROWN_FLOOR, 1.0, smoothstep(0.05, 0.75, dot(sph, F.sunDir)));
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
  o.c = vec4f(foliage(base, n, V, i.world, sh, vars[i.variant].info.w, skyVis), a);
  return o;
}
// Shadow maps: hundreds of thousands of cards, so the vertex passes on only what the silhouette needs (vsImp's nine
// outputs were most of the pass). One frame is enough seen from the sun: the heaviest-weighted of the four.
struct ISO {
  @builtin(position) pos: vec4f,
  @location(0) uv: vec2f,
  @location(1) world: vec3f,
  @location(2) @interpolate(flat) variant: u32,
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
  o.variant = u32(b.z);
  return o;
}
@fragment fn fsImpShadow(i: ISO) {
  if (textureSampleLevel(texA, smp, i.uv, i.variant, 1.0).a < 0.45) { discard; }
  let tr = vars[i.variant].info.z;   // crown transmittance, as fsMeshShadow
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
  o.nrm = vec4f(n * 0.5 + 0.5, select(0.5 + 0.5 * saturate((i.ao - 0.38) / 0.62), 0.0, i.uv.x > 0.5));
  return o;
}
