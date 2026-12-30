// Residual mixing of MAGI-2 in one pass: adds the last branch's result to the four streams, finds the next branch's mixing
// weights from them (32-bit, as the reference), and writes the next branch's input. One warp works on RW rows; the 8 warps
// of a block share the matrix, which streams through shared memory 64 columns at a time.
#include <cstdint>
#define U_ _Pragma("unroll")
typedef uint32_t u32; typedef int64_t i64;
#define DEV static __device__ __forceinline__
#ifndef RW
#define RW 1
#endif
#define MS 2      // parts of the matrix in shared memory: with three, only one block fits on a processor
DEV void cp16(u32 dst, const void* src) { asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src)); }
DEV void commit() { asm volatile("cp.async.commit_group;"); }
template <int N> DEV void waitg() { asm volatile("cp.async.wait_group %0;" :: "n"(N)); }
DEV float lo(u32 a) { return __uint_as_float(a << 16); }
DEV float hi(u32 a) { return __uint_as_float(a & 0xffff0000u); }
DEV u32 bf(float v) { u32 u = __float_as_uint(v); return (u + 0x7fff + ((u >> 16) & 1)) >> 16; }   // nearest, ties to even
DEV u32 bf2(float a, float b) { return bf(a) | bf(b) << 16; }
DEV float sigmoid(float x) { return 1.f / (1.f + expf(-x)); }

// the four streams after a branch: res * streams + post * result, rounded to BF16 as if they had been written and read again
DEV void add(float* a, const float* post, const float* res, float o) {
  float x[4];
  U_ for (int i = 0; i < 4; i++) { x[i] = post[i] * o; U_ for (int j = 0; j < 4; j++) x[i] = fmaf(res[i * 4 + j], a[j], x[i]); }
  U_ for (int i = 0; i < 4; i++) a[i] = __uint_as_float(bf(x[i]) << 16);
}

// FIRST: the result of an earlier branch (Out0, Post0, Res0) is still to be added to the streams before anything else.
// WRITE: the streams are written back; without it they stay as they are, and the earlier branch stays to be added.
template <bool FIRST, bool POST, bool PRE, bool WRITE> DEV void body(const uint16_t* Out0, const uint16_t* Post0, const uint16_t* Res0, uint16_t* S, const uint16_t* Out, const uint16_t* Post, const uint16_t* Res, const float* P, const float* Bias,
                                             uint16_t* X, uint16_t* Post2, uint16_t* Res2, int T, int D) {
  extern __shared__ __align__(16) char smem[];
  const int N = 24, SLOT = N * 4 * 64 * 4;                      // 24 rows x 4 streams x 64 columns of floats
  const int id = threadIdx.x, w = id / 32, t = id % 32, steps = D / 64, base = blockIdx.x * 8 * RW + w * RW;
  const u32 s0 = (u32)__cvta_generic_to_shared(smem);
  float acc[RW][24], ss[RW], post[RW][4], res[RW][16], post0[RW][4], res0[RW][16];
  U_ for (int r = 0; r < RW; r++) {
    ss[r] = 0; U_ for (int n = 0; n < N; n++) acc[r][n] = 0;
    if (FIRST && base + r < T) {
      U_ for (int i = 0; i < 4; i++) post0[r][i] = __uint_as_float((u32)Post0[(base + r) * 4 + i] << 16);
      U_ for (int i = 0; i < 16; i++) res0[r][i] = __uint_as_float((u32)Res0[(base + r) * 16 + i] << 16);
    }
    if (POST && base + r < T) {
      U_ for (int i = 0; i < 4; i++) post[r][i] = __uint_as_float((u32)Post[(base + r) * 4 + i] << 16);
      U_ for (int i = 0; i < 16; i++) res[r][i] = __uint_as_float((u32)Res[(base + r) * 16 + i] << 16);
    }
  }
  auto load = [&](int k) {
    if (PRE && k < steps) for (int i = id; i < SLOT / 16; i += 256) { const int n = i / 64, j = i / 16 % 4, c = i % 16; cp16(s0 + (k % MS) * SLOT + i * 16, P + ((i64)n * 4 + j) * D + k * 64 + c * 4); }
  };
  if (PRE) for (int k = 0; k < MS - 1; k++) { load(k); commit(); }
  for (int k = 0; k < steps; k++) {
    if (PRE) { waitg<MS - 2>(); __syncthreads(); load(k + MS - 1); commit(); }      // all threads are past the step before, so its part may be replaced
    float v[RW][4][2];
    U_ for (int r = 0; r < RW; r++) {
      const int row = base + r; if (row >= T) { U_ for (int j = 0; j < 4; j++) v[r][j][0] = v[r][j][1] = 0; continue; }
      u32* p = (u32*)(S + (i64)row * 4 * D + k * 64) + t; float a[4], b[4];
      U_ for (int j = 0; j < 4; j++) { const u32 u = p[j * (D / 2)]; a[j] = lo(u); b[j] = hi(u); }
      if (FIRST) { const u32 o = *((const u32*)(Out0 + (i64)row * D + k * 64) + t); add(a, post0[r], res0[r], lo(o)); add(b, post0[r], res0[r], hi(o)); }
      if (POST) { const u32 o = *((const u32*)(Out + (i64)row * D + k * 64) + t); add(a, post[r], res[r], lo(o)); add(b, post[r], res[r], hi(o)); }
      if (WRITE) U_ for (int i = 0; i < 4; i++) p[i * (D / 2)] = (__float_as_uint(a[i]) >> 16) | __float_as_uint(b[i]);
      U_ for (int j = 0; j < 4; j++) { v[r][j][0] = a[j]; v[r][j][1] = b[j]; }
      if (PRE) U_ for (int j = 0; j < 4; j++) ss[r] = fmaf(v[r][j][0], v[r][j][0], fmaf(v[r][j][1], v[r][j][1], ss[r]));
    }
    if (PRE) {
      const float2* q = (const float2*)(smem + (k % MS) * SLOT) + t;
      U_ for (int n = 0; n < N; n++) U_ for (int j = 0; j < 4; j++) {
        const float2 z = q[(n * 4 + j) * 32];
        U_ for (int r = 0; r < RW; r++) acc[r][n] = fmaf(z.x, v[r][j][0], fmaf(z.y, v[r][j][1], acc[r][n]));
      }
    }
  }
  if (!PRE) return;
  float pre[RW][4];
  U_ for (int r = 0; r < RW; r++) {
    const int row = base + r;
    U_ for (int o = 1; o < 32; o *= 2) { ss[r] += __shfl_xor_sync(~0u, ss[r], o); U_ for (int n = 0; n < N; n++) acc[r][n] += __shfl_xor_sync(~0u, acc[r][n], o); }
    const float f = 1.f / sqrtf(ss[r] / (4 * D) + 1e-6f); float h[24], m[4][4];
    U_ for (int n = 0; n < N; n++) h[n] = acc[r][n] * f + Bias[n];
    U_ for (int i = 0; i < 4; i++) {
      const float* z = h + 8 + 4 * i; const float top = fmaxf(fmaxf(z[0], z[1]), fmaxf(z[2], z[3])); float sum = 0;
      U_ for (int j = 0; j < 4; j++) { m[i][j] = expf(z[j] - top); sum += m[i][j]; }
      U_ for (int j = 0; j < 4; j++) m[i][j] = m[i][j] / sum + 1e-12f;
    }
    for (int it = 0; it < 20; it++) {
      U_ for (int j = 0; j < 4; j++) { const float c = m[0][j] + m[1][j] + m[2][j] + m[3][j] + 1e-12f; U_ for (int i = 0; i < 4; i++) m[i][j] /= c; }
      U_ for (int i = 0; i < 4; i++) { const float c = m[i][0] + m[i][1] + m[i][2] + m[i][3] + 1e-12f; U_ for (int j = 0; j < 4; j++) m[i][j] /= c; }
    }
    U_ for (int i = 0; i < 4; i++) pre[r][i] = __uint_as_float(bf(sigmoid(h[i])) << 16);
    if (t == 0 && row < T) {
      U_ for (int i = 0; i < 4; i++) Post2[row * 4 + i] = bf(2.f * sigmoid(h[4 + i]));
      U_ for (int i = 0; i < 16; i++) Res2[row * 16 + i] = bf(m[i / 4][i % 4]);
    }
  }
  __syncwarp();
  U_ for (int r = 0; r < RW; r++) {
    const int row = base + r; if (row >= T) continue;
    for (int k = 0; k < D / 256; k++) {                                       // 8 columns per thread, 16 bytes at a time
      const uint4* p = (const uint4*)(S + (i64)row * 4 * D + k * 256) + t; float x[8]; U_ for (int i = 0; i < 8; i++) x[i] = 0;
      if (FIRST && !WRITE) {
        const uint4 o = ((const uint4*)(Out0 + (i64)row * D + k * 256))[t]; const u32 oa[4] = {o.x, o.y, o.z, o.w}; u32 u[4][4];
        U_ for (int j = 0; j < 4; j++) { const uint4 z = p[j * (D / 8)]; u[j][0] = z.x; u[j][1] = z.y; u[j][2] = z.z; u[j][3] = z.w; }
        U_ for (int i = 0; i < 4; i++) {
          float a[4], b[4]; U_ for (int j = 0; j < 4; j++) { a[j] = lo(u[j][i]); b[j] = hi(u[j][i]); }
          add(a, post0[r], res0[r], lo(oa[i])); add(b, post0[r], res0[r], hi(oa[i]));
          U_ for (int j = 0; j < 4; j++) { x[2 * i] = fmaf(pre[r][j], a[j], x[2 * i]); x[2 * i + 1] = fmaf(pre[r][j], b[j], x[2 * i + 1]); }
        }
      } else
      U_ for (int j = 0; j < 4; j++) {
        const uint4 u = p[j * (D / 8)]; const u32 a[4] = {u.x, u.y, u.z, u.w};
        U_ for (int i = 0; i < 4; i++) { x[2 * i] = fmaf(pre[r][j], lo(a[i]), x[2 * i]); x[2 * i + 1] = fmaf(pre[r][j], hi(a[i]), x[2 * i + 1]); }
      }
      ((uint4*)(X + (i64)row * D + k * 256))[t] = make_uint4(bf2(x[0], x[1]), bf2(x[2], x[3]), bf2(x[4], x[5]), bf2(x[6], x[7]));
    }
  }
}
#define ARGS const uint16_t* __restrict__ Out0, const uint16_t* __restrict__ Post0, const uint16_t* __restrict__ Res0, uint16_t* __restrict__ S, \
  const uint16_t* __restrict__ Out, const uint16_t* __restrict__ Post, const uint16_t* __restrict__ Res, \
  const float* __restrict__ P, const float* __restrict__ Bias, uint16_t* __restrict__ X, uint16_t* __restrict__ Post2, uint16_t* __restrict__ Res2, int T, int D
#define KERNEL(name, ...) extern "C" __global__ void name(ARGS) { body<__VA_ARGS__>(Out0, Post0, Res0, S, Out, Post, Res, P, Bias, X, Post2, Res2, T, D); }
KERNEL(mix_both, false, true, true, true)
KERNEL(mix_in, false, false, true, false)
KERNEL(mix_out, false, true, false, true)
KERNEL(mix_peek, true, false, true, false)
KERNEL(mix_first_both, true, true, true, true)
KERNEL(mix_first_out, true, true, false, true)
