// The arithmetic of attn.cu, bit for bit, with the work shared out differently: see `attend`.
// INT8 attention for grouped queries with a learned sink, for Hopper/Blackwell-class tensor cores (needs only sm_80 instructions).
// A block has 128 query rows; each warp owns 16 of them against all keys, so warps never exchange data. K and V come in
// ready-made tiles of 128 keys (see _pack_k in attn.py). The keys of V are stored in the order in which the scores already
// sit in the registers: the softmax weights go straight from one multiply into the next.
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
struct Hand { u32 P[4][4]; };                       // of one thread: weights of its 2 rows for 128 keys
extern "C" __global__ __launch_bounds__(512, 1) void attend2(const int8_t* __restrict__ Q, const float* __restrict__ SQ, const int8_t* __restrict__ K, const float* __restrict__ SK,
                                  const int8_t* __restrict__ V, const float* __restrict__ SV, const float* __restrict__ Sink, const float* __restrict__ Gate,
                                  uint16_t* __restrict__ Out, int T, int H, int per MORE) {
  extern __shared__ __align__(128) char smem[];     // K: 2 tiles, V: 2 tiles, weights: 2 x 16 KB, changes of unit: 2 x 512 bytes, sums 512 bytes: 99,840 bytes
  const int TILE = 128 * 128, n = (T + 127) / 128, h = blockIdx.x / QN, b = blockIdx.x % QN, g = h / per;
  const int id = threadIdx.x, W = id / 32, t = id % 32, tr = t / 4, q = t % 4, m8 = t % 8, mt = t / 8, valid = T - (n - 1) * 128;
  const bool second = W >> 2 & 1;                   // warps 0-3 and 8-11 find weights, 4-7 and 12-15 sum values: every tensor core has both
  const int w = (W & 3) | (W >> 3) << 2, row = b * 128 + w * 16 + tr, me = w * 32 + t;
  const int8_t *kt = K + (i64)g * n * TILE, *vt = V + (i64)g * n * TILE; const float* sk = SK + g * n;
  const u32 m0_ = sm(smem);
  uint4* hand = (uint4*)(smem + 4 * TILE); float2* turn = (float2*)(smem + 6 * TILE); float2* sums = turn + 128; const int mine = w * 8 + tr;   // the four threads of a row hold the same numbers
  auto load = [&](int s, int slot, const int8_t* from) { U_ for (int i = 0; i < 2; i++) { const int j = (id + i * 512) * 16; cp16(m0_ + slot * TILE + j, from + (i64)s * TILE + j); } };
  load(0, 0, kt); commit();
  if (!second) {
    u32 A[4][4];
    const u32* p = (const u32*)(Q + ((i64)h * QN * 128 + row) * 128);
    U_ for (int c = 0; c < 4; c++) { A[c][0] = p[c * 8 + q]; A[c][2] = p[c * 8 + 4 + q]; A[c][1] = p[256 + c * 8 + q]; A[c][3] = p[256 + c * 8 + 4 + q]; }
    const float LOG = 0.08838834764831845f * 1.4426950408889634f;       // scores in powers of two: q.k / sqrt(128) * log2(e)
    const float a0 = SQ[(i64)h * QN * 128 + row] * LOG, a1 = SQ[(i64)h * QN * 128 + row + 8] * LOG;
    // Running softmax of a row: U is the exponent of its unit, M the summed weights in 1/255 units.
    float U0 = Sink[h] * 1.4426950408889634f, U1 = U0, M0 = 255.f, M1 = 255.f;
    for (int s = 0; s < n; s++) {
      waitg<0>(); __syncthreads();
      load(s, 2 + s % 2, vt); if (s + 1 < n) load(s + 1, (s + 1) % 2, kt);
      commit();
      int S[16][4];
      U_ for (int j = 0; j < 16; j++) U_ for (int i = 0; i < 4; i++) S[j][i] = 0;
      const u32 ks = m0_ + (s % 2) * TILE + m8 * 128;
      U_ for (int c = 0; c < 4; c++) U_ for (int j = 0; j < 16; j += 2) {
        u32 B[4];
        ldm4(B, ks + (j + (mt >> 1)) * 1024 + ((c * 2 + (mt & 1)) ^ m8) * 16);
        mma_ss(S[j], A[c], B); mma_ss(S[j + 1], A[c], B + 2);
      }
      if (s == n - 1 && valid < 128)
        U_ for (int j = 0; j < 16; j++) U_ for (int i = 0; i < 4; i++) if (j * 8 + 2 * q + (i & 1) >= valid) S[j][i] = -(1 << 30);
      int m0 = S[0][0], m1 = S[0][2];
      U_ for (int j = 0; j < 16; j++) { m0 = max(m0, max(S[j][0], S[j][1])); m1 = max(m1, max(S[j][2], S[j][3])); }
      const float f = sk[s], f0 = a0 * f, f1 = a1 * f;
      // The unit is the tile's largest weight, unless the sums would outgrow 31 bits.
      const float N0 = fmaxf((float)max4(m0) * f0, U0 + lg2(M0) - 23.f), N1 = fmaxf((float)max4(m1) * f1, U1 + lg2(M1) - 23.f);
      const float r0 = ex2(U0 - N0), r1 = ex2(U1 - N1), magic = 12582912.f;
      if (!q) turn[(s % 2) * 64 + mine] = make_float2(r0, r1);
      float s0 = 0, s1 = 0;
      U_ for (int c = 0; c < 4; c++) {
        u32 P[4];
        U_ for (int z = 0; z < 2; z++) {
          u32 x[2][2];
          U_ for (int e = 0; e < 2; e++) {
            const int* C = S[4 * c + 2 * z + e];
            const float y0 = fmaf(ex2(fmaf((float)C[0], f0, -N0)), 255.f, magic), y1 = fmaf(ex2(fmaf((float)C[1], f0, -N0)), 255.f, magic);
            const float y2 = fmaf(ex2(fmaf((float)C[2], f1, -N1)), 255.f, magic), y3 = fmaf(ex2(fmaf((float)C[3], f1, -N1)), 255.f, magic);
            s0 += (y0 - magic) + (y1 - magic); s1 += (y2 - magic) + (y3 - magic);
            x[0][e] = prmt(__float_as_uint(y0), __float_as_uint(y1), 0x0040); x[1][e] = prmt(__float_as_uint(y2), __float_as_uint(y3), 0x0040);
          }
          P[2 * z] = prmt(x[0][0], x[0][1], 0x5410); P[2 * z + 1] = prmt(x[1][0], x[1][1], 0x5410);
        }
        hand[(s % 2) * 1024 + c * 256 + me] = make_uint4(P[0], P[1], P[2], P[3]);
      }
      M0 = fmaf(M0, r0, sum4(s0)); M1 = fmaf(M1, r1, sum4(s1)); U0 = N0; U1 = N1;
    }
    if (!q) sums[mine] = make_float2(M0, M1);
    waitg<0>(); __syncthreads();
    return;
  }
  int acc[16][4];                                   // summed values of 2 rows in 1/255 units
  U_ for (int j = 0; j < 16; j++) U_ for (int i = 0; i < 4; i++) acc[j][i] = 0;
  for (int s = 0; s <= n; s++) {
    waitg<0>(); __syncthreads();
    if (s < n) { load(s, 2 + s % 2, vt); if (s + 1 < n) load(s + 1, (s + 1) % 2, kt); commit(); }
    if (!s) continue;
    const int o = (s - 1) % 2; const float2 r = turn[o * 64 + mine];
    U_ for (int j = 0; j < 16; j++) {
      acc[j][0] = __float2int_rn((float)acc[j][0] * r.x); acc[j][1] = __float2int_rn((float)acc[j][1] * r.x);
      acc[j][2] = __float2int_rn((float)acc[j][2] * r.y); acc[j][3] = __float2int_rn((float)acc[j][3] * r.y);
    }
    const u32 vs = m0_ + (2 + o) * TILE + m8 * 128;
    U_ for (int c = 0; c < 4; c++) {
      const uint4 p = hand[o * 1024 + c * 256 + me]; const u32 P[4] = {p.x, p.y, p.z, p.w};
      U_ for (int j = 0; j < 16; j += 2) {
        u32 B[4];
        ldm4(B, vs + (j + (mt >> 1)) * 1024 + ((c * 2 + (mt & 1)) ^ m8) * 16);
        mma_us(acc[j], P, B); mma_us(acc[j + 1], P, B + 2);
      }
    }
  }
  const float2 M = sums[mine];
  U_ for (int y = 0; y < 2; y++) {
    const int R = row + y * 8;
    if (R < QT) {
      float f = 1.f / (y ? M.y : M.x);
      if (Gate) f = f / (1.f + __expf(-Gate[(i64)R * H + h]));
      uint16_t* o = Out + (Gate ? ((i64)R * H + h) * 128 : ((i64)h * QT + R) * 128);
      U_ for (int j = 0; j < 16; j++) {
        const int d = j * 8 + 2 * q; u32 v[2];
        U_ for (int i = 0; i < 2; i++) { u32 u = __float_as_uint((float)acc[j][y * 2 + i] * f * SV[g * 128 + d + i]); u += 0x7fff + ((u >> 16) & 1); v[i] = u >> 16; }
        *(u32*)(o + d) = v[0] | v[1] << 16;
      }
    }
  }
}
