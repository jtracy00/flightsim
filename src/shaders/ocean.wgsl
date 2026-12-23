// Wind waves (WORKPLAN 13.5): the slopes of a sea with a real wave spectrum, three periodic patches of different size,
// by inverse FFT on the GPU each frame. The surface itself stays flat; the water shader reads slopes (and their squares,
// so a mip level still knows how rough the water inside it is).
struct U { t: f32, l0: f32, l1: f32, l2: f32 };
@group(0) @binding(0) var<storage, read> H0: array<vec4f>;          // h0(k), conj h0(-k); cascade, row, column
@group(0) @binding(1) var<storage, read_write> D: array<vec2f>;
@group(0) @binding(2) var<uniform> P: U;
@group(0) @binding(3) var outT: texture_storage_2d_array<rgba16float, write>;

const N = 256u;
const TAU = 6.2831853;
var<workgroup> A: array<vec2f, 512>;                                 // two halves, ping-pong

fn cmul(a: vec2f, b: vec2f) -> vec2f { return vec2f(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x); }

// one radix-2 Stockham butterfly of stage k, reading one half and writing the other
fn stage(j: u32, k: u32) {
  let src = (k & 1u) * N; let dst = N - src;
  let s = 1u << k;
  let p = j / s; let q = j % s;
  let a = A[src + j]; let b = A[src + j + N / 2u];
  let w = TAU * f32(p) * f32(s) / f32(N);
  A[dst + s * 2u * p + q] = a + b;
  A[dst + s * (2u * p + 1u) + q] = cmul(a - b, vec2f(cos(w), sin(w)));
}

// rows: the spectrum at time t as i k h, x and y slope packed into one complex field, then the row transform
@compute @workgroup_size(128) fn rows(@builtin(workgroup_id) g: vec3u, @builtin(local_invocation_index) j: u32) {
  let c = g.y; let row = g.x;
  let L = select(select(P.l2, P.l1, c == 1u), P.l0, c == 0u);
  for (var e = 0u; e < 2u; e++) {
    let x = j + e * 128u;
    let kx = TAU / L * f32(select(i32(x), i32(x) - i32(N), x >= N / 2u));
    let ky = TAU / L * f32(select(i32(row), i32(row) - i32(N), row >= N / 2u));
    let h = H0[c * N * N + row * N + x];
    let w = sqrt(9.81 * length(vec2f(kx, ky))) * P.t;
    let r = vec2f(cos(w), sin(w));
    let z = cmul(h.xy, r) + cmul(h.zw, vec2f(r.x, -r.y));
    // i kx z + i (i ky z)
    A[x] = vec2f(-z.y, z.x) * kx - z * ky;
  }
  workgroupBarrier();
  for (var k = 0u; k < 8u; k++) { stage(j, k); workgroupBarrier(); }
  D[c * N * N + row * N + j] = A[j];
  D[c * N * N + row * N + j + 128u] = A[j + 128u];
}

@compute @workgroup_size(128) fn cols(@builtin(workgroup_id) g: vec3u, @builtin(local_invocation_index) j: u32) {
  let c = g.y; let col = g.x;
  A[j] = D[c * N * N + j * N + col];
  A[j + 128u] = D[c * N * N + (j + 128u) * N + col];
  workgroupBarrier();
  for (var k = 0u; k < 8u; k++) { stage(j, k); workgroupBarrier(); }
  for (var e = 0u; e < 2u; e++) {
    let s = A[j + e * 128u];
    textureStore(outT, vec2u(col, j + e * 128u), c, vec4f(s, s * s));
  }
}
