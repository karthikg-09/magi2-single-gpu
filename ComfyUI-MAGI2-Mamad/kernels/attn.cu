// INT8 attention for grouped queries with a learned sink, for RTX 50 (bulk copies and their barriers). attn_older.cu gives the same bits on RTX 30 and 40.
// A block has 128 query rows and 8 warps, each with 32 rows: warps 0 to 3 multiply queries and keys and find the softmax weights, warps 4 to 7 multiply the
// weights of the tile before with the values. K and V come in ready-made tiles of 128 keys (see _pack_k in engine/kernels.py). The keys of V are stored in the
// order in which the scores already sit in the registers: the softmax weights go straight from one multiply into the next.
#include <cstdint>
#define U_ _Pragma("unroll")
typedef uint32_t u32; typedef int64_t i64;
#define DEV static __device__ __forceinline__
#ifndef LS
#define LS 3    // tiles in shared memory: the one in use and those on their way
#endif
DEV u32 sm(const void* p) { return (u32)__cvta_generic_to_shared(p); }
DEV void mma_ss(int* c, const u32* a, const u32* b) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
    : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
DEV void mma_us(int* c, const u32* a, const u32* b) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
    : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
DEV void ldm4(u32* r, u32 p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(p));
}
DEV void cp16(u32 dst, const void* src) { asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src)); }
DEV void commit() { asm volatile("cp.async.commit_group;"); }
template <int N> DEV void waitg() { asm volatile("cp.async.wait_group %0;" :: "n"(N)); }
DEV u32 prmt(u32 a, u32 b, u32 c) { u32 y; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(y) : "r"(a), "r"(b), "r"(c)); return y; }
DEV float ex2(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
DEV float lg2(float x) { float y; asm("lg2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
#ifdef PART      // part.cu: the queries of some tokens (rows), the keys and values of all (T)
#define MORE , int rows
#define QT rows
#define QN ((rows + 127) / 128)
#else
#define MORE
#define QT T
#define QN n
#endif
template <class T> DEV T max4(T x) { x = max(x, __shfl_xor_sync(~0u, x, 1)); return max(x, __shfl_xor_sync(~0u, x, 2)); }
DEV float sum4(float x) { x += __shfl_xor_sync(~0u, x, 1); return x + __shfl_xor_sync(~0u, x, 2); }

// A block has 128 query rows and 16 warps: 8 multiply queries and keys and find the softmax weights, 8 multiply the weights of
// the tile before with the values. The weights change hands in shared memory. Each kind of warp needs half the registers, so
// all 16 are on the processor at once, and the exponentials of some run beside the multiplies of the others.
// Q [H, n*128, 128], SQ [H, n*128]; K, V [G, n, 128, 128] packed; SK [G, n]; SV [G, 128]; Sink [H]; Gate [T, H] or null.
// Out: [H, T, 128] without gates, [T, H, 128] times sigmoid(gate) with them.
DEV void bar_init(uint64_t* b, u32 n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(sm(b)), "r"(n) : "memory"); }
DEV void bar_wait(uint64_t* b, u32 phase) {
  asm volatile("{\n .reg .pred p;\n WAIT_%=:\n mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 p, [%0], %1;\n @!p bra WAIT_%=;\n}" :: "r"(sm(b)), "r"(phase) : "memory");
}
DEV void bar_arrive(uint64_t* b) { asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];" :: "r"(sm(b)) : "memory"); }
DEV void fetch(void* to, const void* from, u32 bytes, uint64_t* b) {
  asm volatile("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%0], %1;" :: "r"(sm(b)), "r"(bytes) : "memory");
  asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" :: "r"(sm(to)), "l"(from), "r"(bytes), "r"(sm(b)) : "memory");
}
// int -> float, exact for |c| < 2^22 (a score is at most 128 x 127 x 127): two quick additions instead of a conversion, which only a quarter of the lanes can do
#ifndef SLOW_FLOAT
#define FLT(c) (last ? (float)(c) : __int_as_float((c) + 0x4B400000) - 12582912.f)
#else
#define FLT(c) ((float)(c))
#endif
struct Hand { u32 P[4][4]; };                       // of one thread: weights of its 2 rows for 128 keys
extern "C" __global__ __launch_bounds__(256, 1) void attend(const int8_t* __restrict__ Q, const float* __restrict__ SQ, const int8_t* __restrict__ K, const float* __restrict__ SK,
                                  const int8_t* __restrict__ V, const float* __restrict__ SV, const float* __restrict__ Sink, const float* __restrict__ Gate,
                                  uint16_t* __restrict__ Out, int T, int H, int per MORE) {
  extern __shared__ __align__(128) char smem[];     // K: 2 tiles, V: 2 tiles, weights: 2 x 16 KB, changes of unit: 2 x 512 bytes, sums 512 bytes: 99,840 bytes
  const int TILE = 128 * 128, n = (T + 127) / 128, h = blockIdx.x / QN, b = blockIdx.x % QN, g = h / per;
  const int id = threadIdx.x, W = id / 32, t = id % 32, tr = t / 4, q = t % 4, m8 = t % 8, mt = t / 8, valid = T - (n - 1) * 128;
  const bool second = W >> 2;                       // warps 0-3 find weights, 4-7 sum values: every tensor core has both
  const int w = W & 3, row = b * 128 + w * 32 + tr, me = w * 32 + t;
  const int8_t *kt = K + (i64)g * n * TILE, *vt = V + (i64)g * n * TILE; const float* sk = SK + g * n;
  const u32 m0_ = sm(smem);
  uint4* hand = (uint4*)(smem + 4 * TILE); float2* turn = (float2*)(smem + 6 * TILE); float2* sums = turn + 128; const int mine = w * 16 + tr;   // the four threads of a row hold the same numbers
  // full and empty: tiles of K, tiles of V, weights on the way from warp w to warp w. A step waits only for its own.
  uint64_t *kf = (uint64_t*)(smem + 99840), *ke = kf + 2, *vf = kf + 4, *ve = kf + 6, *hf = kf + 8, *he = kf + 24;
  if (!id) { for (int i = 0; i < 2; i++) { bar_init(kf + i, 1); bar_init(ke + i, 4); bar_init(vf + i, 1); bar_init(ve + i, 4); } for (int i = 0; i < 16; i++) { bar_init(hf + i, 1); bar_init(he + i, 1); } asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
  __syncthreads();
  if (!id) fetch(smem, kt, TILE, kf); if (id == 128) fetch(smem + 2 * TILE, vt, TILE, vf);          // then warp 0 of each kind fetches the next tile as soon as its place is free
  if (!second) {
    u32 A[2][4][4]; float a0[2], a1[2], U0[2], U1[2], M0[2], M1[2];
    const float LOG = 0.08838834764831845f * 1.4426950408889634f;       // scores in powers of two: q.k / sqrt(128) * log2(e)
    // Running softmax of a row: U is the exponent of its unit, M the summed weights in 1/255 units.
    U_ for (int y = 0; y < 2; y++) {
      const i64 at = (i64)h * QN * 128 + row + y * 16; const u32* p = (const u32*)(Q + at * 128);
      U_ for (int c = 0; c < 4; c++) { A[y][c][0] = p[c * 8 + q]; A[y][c][2] = p[c * 8 + 4 + q]; A[y][c][1] = p[256 + c * 8 + q]; A[y][c][3] = p[256 + c * 8 + 4 + q]; }
      a0[y] = SQ[at] * LOG; a1[y] = SQ[at + 8] * LOG; U0[y] = U1[y] = Sink[h] * 1.4426950408889634f; M0[y] = M1[y] = 255.f;
    }
    for (int s = 0; s < n; s++) {
      bar_wait(kf + s % 2, (s / 2) & 1); const bool last = s == n - 1;
      int SS[2][16][4];
      U_ for (int y = 0; y < 2; y++) U_ for (int j = 0; j < 16; j++) U_ for (int i = 0; i < 4; i++) SS[y][j][i] = 0;
      const u32 ks = m0_ + (s % 2) * TILE + m8 * 128;
      U_ for (int c = 0; c < 4; c++) U_ for (int j = 0; j < 16; j += 2) {
        u32 B[4];
        ldm4(B, ks + (j + (mt >> 1)) * 1024 + ((c * 2 + (mt & 1)) ^ m8) * 16);
        U_ for (int y = 0; y < 2; y++) { mma_ss(SS[y][j], A[y][c], B); mma_ss(SS[y][j + 1], A[y][c], B + 2); }
      }
      __syncwarp(); if (!t) bar_arrive(ke + s % 2);      // the scores are in the registers: the next keys may come
      if (!id && s + 1 < n) { const int e = s + 1; if (e > 1) bar_wait(ke + e % 2, (e / 2 - 1) & 1); fetch(smem + (e % 2) * TILE, kt + (i64)e * TILE, TILE, kf + e % 2); }
      if (s > 1) bar_wait(he + w * 2 + s % 2, (s / 2 - 1) & 1);
      U_ for (int y = 0; y < 2; y++) {
        int (&S)[16][4] = SS[y];
        if (last && valid < 128)
          U_ for (int j = 0; j < 16; j++) U_ for (int i = 0; i < 4; i++) if (j * 8 + 2 * q + (i & 1) >= valid) S[j][i] = -(1 << 30);
        int m0 = S[0][0], m1 = S[0][2];
        U_ for (int j = 0; j < 16; j++) { m0 = max(m0, max(S[j][0], S[j][1])); m1 = max(m1, max(S[j][2], S[j][3])); }
        const float f = sk[s], f0 = a0[y] * f, f1 = a1[y] * f;
        // The unit is the tile's largest weight, unless the sums would outgrow 31 bits.
        const float N0 = fmaxf((float)max4(m0) * f0, U0[y] + lg2(M0[y]) - 23.f), N1 = fmaxf((float)max4(m1) * f1, U1[y] + lg2(M1[y]) - 23.f);
        const float r0 = ex2(U0[y] - N0), r1 = ex2(U1[y] - N1), magic = 12582912.f;
        if (!q) turn[(s % 2) * 64 + mine + y * 8] = make_float2(r0, r1);
        float s0 = 0, s1 = 0;
        U_ for (int c = 0; c < 4; c++) {
          u32 P[4];
          U_ for (int z = 0; z < 2; z++) {
            u32 x[2][2];
            U_ for (int e = 0; e < 2; e++) {
              const int* C = S[4 * c + 2 * z + e];
              const float y0 = fmaf(ex2(fmaf(FLT(C[0]), f0, -N0)), 255.f, magic), y1 = fmaf(ex2(fmaf(FLT(C[1]), f0, -N0)), 255.f, magic);
              const float y2 = fmaf(ex2(fmaf(FLT(C[2]), f1, -N1)), 255.f, magic), y3 = fmaf(ex2(fmaf(FLT(C[3]), f1, -N1)), 255.f, magic);
              s0 += (y0 - magic) + (y1 - magic); s1 += (y2 - magic) + (y3 - magic);
              x[0][e] = prmt(__float_as_uint(y0), __float_as_uint(y1), 0x0040); x[1][e] = prmt(__float_as_uint(y2), __float_as_uint(y3), 0x0040);
            }
            P[2 * z] = prmt(x[0][0], x[0][1], 0x5410); P[2 * z + 1] = prmt(x[1][0], x[1][1], 0x5410);
          }
          hand[(s % 2) * 1024 + (y * 4 + c) * 128 + me] = make_uint4(P[0], P[1], P[2], P[3]);
        }
        M0[y] = fmaf(M0[y], r0, sum4(s0)); M1[y] = fmaf(M1[y], r1, sum4(s1)); U0[y] = N0; U1[y] = N1;
      }
      __syncwarp(); if (!t) bar_arrive(hf + w * 2 + s % 2);
    }
    if (n > 1) bar_wait(he + w * 2 + n % 2, (n / 2 - 1) & 1);
    if (!q) U_ for (int y = 0; y < 2; y++) sums[mine + y * 8] = make_float2(M0[y], M1[y]);
    __syncwarp(); if (!t) bar_arrive(hf + w * 2 + n % 2);
    return;
  }
  int acc[2][16][4];                                // summed values of 2 x 2 rows in 1/255 units
  U_ for (int y = 0; y < 2; y++) U_ for (int j = 0; j < 16; j++) U_ for (int i = 0; i < 4; i++) acc[y][j][i] = 0;
  for (int s = 0; s < n; s++) {
    const int o = s % 2; bar_wait(hf + w * 2 + o, (s / 2) & 1); bar_wait(vf + o, (s / 2) & 1); u32 P[2][4][4];
    if (id == 128 && s + 1 < n) { const int e = s + 1; if (e > 1) bar_wait(ve + e % 2, (e / 2 - 1) & 1); fetch(smem + (2 + e % 2) * TILE, vt + (i64)e * TILE, TILE, vf + e % 2); }
    U_ for (int y = 0; y < 2; y++) {
      const float2 r = turn[o * 64 + mine + y * 8];
      U_ for (int j = 0; j < 16; j++) {
        acc[y][j][0] = __float2int_rn((float)acc[y][j][0] * r.x); acc[y][j][1] = __float2int_rn((float)acc[y][j][1] * r.x);
        acc[y][j][2] = __float2int_rn((float)acc[y][j][2] * r.y); acc[y][j][3] = __float2int_rn((float)acc[y][j][3] * r.y);
      }
      U_ for (int c = 0; c < 4; c++) { const uint4 p = hand[o * 1024 + (y * 4 + c) * 128 + me]; P[y][c][0] = p.x; P[y][c][1] = p.y; P[y][c][2] = p.z; P[y][c][3] = p.w; }
    }
    __syncwarp(); if (!t) bar_arrive(he + w * 2 + o);      // the weights are in the registers
    const u32 vs = m0_ + (2 + o) * TILE + m8 * 128;
    U_ for (int c = 0; c < 4; c++) U_ for (int j = 0; j < 16; j += 2) {
      u32 B[4];
      ldm4(B, vs + (j + (mt >> 1)) * 1024 + ((c * 2 + (mt & 1)) ^ m8) * 16);
      U_ for (int y = 0; y < 2; y++) { mma_us(acc[y][j], P[y][c], B); mma_us(acc[y][j + 1], P[y][c], B + 2); }
    }
    __syncwarp(); if (!t) bar_arrive(ve + o);
  }
  bar_wait(hf + w * 2 + n % 2, (n / 2) & 1);
  U_ for (int z = 0; z < 2; z++) {
    const float2 M = sums[mine + z * 8];
    U_ for (int y = 0; y < 2; y++) {
      const int R = row + z * 16 + y * 8;
      if (R < QT) {
        float f = 1.f / (y ? M.y : M.x);
        if (Gate) f = f / (1.f + __expf(-Gate[(i64)R * H + h]));
        uint16_t* o = Out + (Gate ? ((i64)R * H + h) * 128 : ((i64)h * QT + R) * 128);
        U_ for (int j = 0; j < 16; j++) {
          const int d = j * 8 + 2 * q; u32 v[2];
          U_ for (int i = 0; i < 2; i++) { u32 u = __float_as_uint((float)acc[z][j][y * 2 + i] * f * SV[g * 128 + d + i]); u += 0x7fff + ((u >> 16) & 1); v[i] = u >> 16; }
          *(u32*)(o + d) = v[0] | v[1] << 16;
        }
      }
    }
  }
}
