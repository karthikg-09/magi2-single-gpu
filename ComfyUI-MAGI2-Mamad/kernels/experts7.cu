// Routed experts of one MAGI-2 head in INT8. Compiled to PTX and embedded in experts.py by build.py.
//   unpack4, streams : stored weights -> INT8 bank
//   quantx : rotate + quantise the token inputs once per head
//   tiles  : one record per tile of 128 rows (calls) of one expert
//   gather : the inputs of every tile, in the order in which `gate` reads them
//   gate   : inputs[128,512] @ gate/up[2 x 256,512].T, SwiGLU, 256-point rotation, INT8 with one scale per row and 256 columns
//   down   : hidden[128,2048] @ down[256,2048].T, weighted, added into acc[token]
// gate and down run one persistent block per SM. The eight warps are not held together: each waits only for the data of its next
// step, and the last warp to have read a slot asks the copy engine to refill it, also across tiles. There is no branch between the
// multiplies of a step: one there costs 0.2 ms per head.
//
// Everything large is stored in the order in which it is read, as pieces of 64-byte rows (one step):
//   inputs      [tile][8 x 64 bytes][128 rows][64]
//   gate bank   [expert][8 blocks of 256 columns][half: bit 3 of the column][8 x 64 bytes][128 gate + 128 up slots][64]
//   down bank   [expert][2 blocks of 256 columns][32 x 64 bytes][256 slots][64]
//   hidden      [tile][32 x 64 bytes][128 rows][64]
// Inside a piece the 16-byte quarters of a row are swizzled (sw64) and the columns permuted (slot_g, slot_d), so that a piece
// is copied to shared memory as it is, ldmatrix has no bank conflict, and each thread ends up with the columns it wants.
// A gate tile multiplies in two halves of 128 hidden columns. The first half waits as half floats in registers.
#include <cuda_fp16.h>
#include <cstdint>
#define U_ _Pragma("unroll")
typedef uint32_t u32; typedef int64_t i64;
#define DEV static __device__ __forceinline__

// Blocks start at different places along the inner dimension, so that they do not all ask for the same lines at once.
#ifndef PH
#define PH 0
#endif
#ifndef PD
#define PD 0
#endif
// Steps between a request to bring a piece from memory into L2 and its copy to shared memory.
#ifndef PG
#define PG 0
#endif
#ifndef PW
#define PW 0
#endif
#ifndef GS
#define GS 3          // slots: steps in flight + 1
#endif
#ifndef DS
#define DS 3
#endif
#ifdef CP16           // cards without the copy engine of Hopper: RTX 30 and 40
const bool CP = true;
#else
const bool CP = false;
#endif
#define TANH(x) tanh_a(x)
const int R = 128;    // rows of a tile
struct Rec { float s[R]; int e, n, row, pad; int tok[R]; float w[R]; };   // input scales; expert, rows, first row among all calls; tokens, routing weights

DEV void mma(int* c, const u32* a, const u32* b) {
#ifdef NOMMA
  c[0] += a[0] ^ b[0]; c[1] ^= a[1] ^ b[1]; c[2] ^= a[2]; c[3] ^= a[3]; return;
#endif
  asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
    : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
DEV u32 sm(const void* p) { return (u32)__cvta_generic_to_shared(p); }
DEV void ldm4(u32* r, u32 p) {
#ifdef NOLDM
  asm volatile("mov.b32 %0, %1;" : "=r"(r[0]) : "r"(p)); r[1] = r[2] = r[3] = r[0]; return;
#endif
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
    : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(p));
}
DEV float tanh_a(float x) { float y; asm("tanh.approx.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }

DEV u32 prmt(u32 a, u32 b, u32 c) { u32 y; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(y) : "r"(a), "r"(b), "r"(c)); return y; }
DEV void add4(float* p, float4 z) {
#ifdef NOATOM
  if (z.x != 1234.5f) return;
#endif
#ifdef VEC
  atomicAdd((float4*)p, z);
#else
  atomicAdd(p, z.x); atomicAdd(p + 1, z.y); atomicAdd(p + 2, z.z); atomicAdd(p + 3, z.w);
#endif
}

// 64-byte rows stay together in shared memory; the 16-byte quarters are swizzled so that ldmatrix has no bank conflict.
DEV u32 sw64(int row, int h) { return row * 64 + (h ^ ((row >> 1) & 3)) * 16; }

DEV int slot_g(int col) { return ((col >> 6) & 3) * 32 + ((col >> 1) & 3) * 8 + ((col >> 4) & 3) * 2 + (col & 1); }   // + 128 for up
DEV int slot_d(int col) { return (col & 192) + (((col >> 4) & 3) * 2 + ((col >> 1) & 1)) * 8 + ((col >> 2) & 3) * 2 + (col & 1); }

// Hopper and Blackwell: one thread asks the copy engine for a whole piece, which leaves the warps free to multiply.
DEV void mb_init(u32 b, int n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(b), "r"(n)); }
DEV void mb_expect(u32 b, int bytes) { asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(b), "r"(bytes)); }
DEV void mb_wait(u32 b, int parity) {
  int ok;
  do asm volatile("{\n.reg .pred P;\nmbarrier.try_wait.parity.shared::cta.b64 P, [%1], %2;\nselp.b32 %0, 1, 0, P;\n}" : "=r"(ok) : "r"(b), "r"(parity)); while (!ok);
}
DEV u32 count(u32 p) { u32 x; asm volatile("atom.shared.add.u32 %0, [%1], 1;" : "=r"(x) : "r"(p) : "memory"); return x; }
DEV int early(const int* p) { int x; asm volatile("ld.global.b32 %0, [%1];" : "=r"(x) : "l"(p)); return x; }   // a load that stays where it is written
DEV void fetch(const void* p, int bytes) { asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(p), "r"(bytes)); }   // DRAM -> L2
DEV void mb_arrive(u32 b) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(b) : "memory"); }
DEV void bulk(u32 dst, const void* src, int bytes, u32 b) {
  asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" :: "r"(dst), "l"(src), "r"(bytes), "r"(b) : "memory");
}
#ifdef FIXA         // tests: always the same inputs or weights, which then stay in L2
#define FA(t) ((t) & 7)
#else
#define FA(t) (t)
#endif
#ifdef FIXB
#define FB(e) ((e) & 7)
#else
#define FB(e) (e)
#endif
#ifdef NOLOAD
#define DATA(...)
#define EXPECT(b, info) { if (info) mb_expect(b, info); else mb_arrive(b); }
#else
#define DATA(...) __VA_ARGS__
#define EXPECT(b, info) mb_expect(b, SLOT + (info))
#endif
// RTX 30 and 40 have no such engine (CP16): every thread copies its share, 16 bytes at a time, two steps ahead. One barrier a step says two
// things: the data of this step are there, and everybody has left the slot that is filled next.
DEV void cp16(u32 dst, const void* src) { asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src)); }
DEV void commit() { asm volatile("cp.async.commit_group;"); }
template <int N> DEV void waitg() { asm volatile("cp.async.wait_group %0;" :: "n"(N)); }
DEV void share(u32 dst, const void* src, int bytes) { for (int i = threadIdx.x * 16; i < bytes; i += 4096) cp16(dst + i, (const char*)src + i); }   // 256 threads
#ifdef CP16
#define STEP_DATA(n) { waitg<1>(); __syncthreads(); refill((n) + 2); }
#define STEP_LEFT(n)
#define COPY(dst, src, bytes, b) share(dst, src, bytes)
#undef EXPECT
#define EXPECT(b, info)
#define FIRST_STEPS(slots) { refill(0); refill(1); }
#else
#define STEP_DATA(n) mb_wait(full + z * 8, par);
#define STEP_LEFT(n) if (t == 0 && (count(used + z * 4) & 7) == 7) refill(n);
#define COPY(dst, src, bytes, b) bulk(dst, src, bytes, b)
#define FIRST_STEPS(slots) if (T == 0) for (int n = 0; n < slots; n++) refill(n);
#endif
template <int N> DEV void bar(int id) { asm volatile("bar.sync %0, %1;" :: "r"(id), "n"(N) : "memory"); }   // N threads of the block
// H4 = ones - 2 * antidiagonal
DEV void h4(float& a, float& b, float& c, float& d) {
  float s = (a + b) + (c + d); float A = s - 2 * d, B = s - 2 * c, C = s - 2 * b, D = s - 2 * a; a = A; b = B; c = C; d = D;
}
DEV void h4(half2& a, half2& b, half2& c, half2& d) {
  half2 s = __hadd2(__hadd2(a, b), __hadd2(c, d)), m = __float2half2_rn(-2.f);
  half2 A = __hfma2(d, m, s), B = __hfma2(c, m, s), C = __hfma2(b, m, s), D = __hfma2(a, m, s); a = A; b = B; c = C; d = D;
}
template <class T> DEV void h16(T* v) {
  U_ for (int i = 0; i < 4; i++) h4(v[i], v[i + 4], v[i + 8], v[i + 12]);
  U_ for (int i = 0; i < 4; i++) h4(v[4 * i], v[4 * i + 1], v[4 * i + 2], v[4 * i + 3]);
}

// ---------------------------------------------------------------- decoders
// Bank address of weight (row, column byte) of one expert. gate: 4096 x 512, down: 512 x 2048.
DEV i64 at(int down, int row, int c) {
  const int z = down ? slot_d(row & 255) : slot_g(row & 255) + (row >> 11) * 128;
  const int piece = down ? (row >> 8) * 32 : (((row >> 8) & 7) * 2 + ((row >> 3) & 1)) * 8;
  return (i64)((piece + (c >> 6)) * 16384 + z * 64 + ((((c >> 4) & 3) ^ ((z >> 1) & 3)) << 4) + (c & 15));
}
DEV float fp8(u32 v) {                                                          // e4m3 through the bits of a half
  half h; *(uint16_t*)&h = (uint16_t)(((v & 127) << 7) | ((v & 128) << 8)); return __half2float(h) * 256.f;
}
// 4-bit codes [E][R][K/2], FP8 scale per 16 weights, codebook [16] or two of them with a mask per expert. One block: 256 rows.
extern "C" __global__ void unpack4(const uint8_t* __restrict__ Q, const uint8_t* __restrict__ S, const float* __restrict__ lut,
                                   const uint8_t* __restrict__ mask, int8_t* __restrict__ out, int down) {
  __shared__ float tab[16];
  const int K = down ? 2048 : 512, groups = down ? 2 : 16, e = blockIdx.x / groups, T = threadIdx.x, per = K / 32;
  if (T < 16) tab[T] = lut[T + (mask && mask[e] ? 16 : 0)];
  __syncthreads();
  const i64 row0 = (i64)blockIdx.x * 256;
  for (int i = T; i < 256 * per; i += blockDim.x) {                             // 32 weights of one row
    const int r = i / per, p = i % per;
    const uint4 q = ((const uint4*)(Q + (row0 + r) * (K / 2)))[p]; const u32 s = ((const uint16_t*)(S + (row0 + r) * (K / 16)))[p];
    const u32 w[4] = {q.x, q.y, q.z, q.w};
    U_ for (int h = 0; h < 2; h++) {
      const float a = fp8((s >> (8 * h)) & 255); u32 o[4];
      U_ for (int j = 0; j < 4; j++) {
        const u32 c = w[h * 2 + j / 2] >> (16 * (j & 1)); u32 x = 0;
        U_ for (int n = 0; n < 4; n++) x |= (u32)(max(-127, min(127, __float2int_rn(tab[(c >> (4 * n)) & 15] * a))) & 255) << (8 * n);
        o[j] = x;
      }
      *(uint4*)(out + (i64)e * (4096 * 512 >> down) + at(down, (int)(row0 + r - (i64)e * groups * 256), p * 32 + h * 16)) = make_uint4(o[0], o[1], o[2], o[3]);
    }
  }
}
// Trellis streams: u16 [32 chunks of 16 rows][columns][K] per 512 rows, first row in the high bits. The value of a weight is
// tab[last 12 bits of its column's stream], in 1/64 steps. An expert has one stream of K0 = 1 to 4 bits, or two (K0 = K1 = 2):
// first * 128 + second * mul[row], in 1/8192 steps.
// pos [E][2]: start of the streams in bytes, meta [E][3]: K0, table of the first and of the second stream (255 = none).
// One block: 512 rows x 512 columns, 128 threads x 4 columns.
template <int K> struct Stream {
  const uint16_t* s; unsigned long long v[4]; u32 prev[4];
  __device__ __forceinline__ void init(const uint8_t* p, i64 skip) { s = (const uint16_t*)p + skip * K; U_ for (int i = 0; i < 4; i++) prev[i] = 0; }
  __device__ __forceinline__ void next(int N) {                                                       // 16 rows of 4 columns
    U_ for (int i = 0; i < 4; i++) { v[i] = 0; }
    if constexpr (K == 1) { const uint2 a = *(const uint2*)s; v[0] = a.x & 0xffff; v[1] = a.x >> 16; v[2] = a.y & 0xffff; v[3] = a.y >> 16; }
    else if constexpr (K == 2) {
      const uint4 a = *(const uint4*)s; const u32 w[4] = {a.x, a.y, a.z, a.w};
      U_ for (int i = 0; i < 4; i++) v[i] = (w[i] << 16) | (w[i] >> 16);
    } else U_ for (int i = 0; i < 4; i++) U_ for (int k = 0; k < K; k++) v[i] = (v[i] << 16) | s[i * K + k];
    s += N * K;
  }
  __device__ __forceinline__ u32 window(int i, int r) const {
    const int sh = (15 - r) * K; u32 w;
    if constexpr (K <= 3) w = (u32)((v[i] | ((unsigned long long)prev[i] << (16 * K))) >> sh);
    else { w = (u32)(v[i] >> sh); if (sh + 12 > 64) w |= prev[i] << (64 - sh); }
    return w & 4095;
  }
  __device__ __forceinline__ void keep() { U_ for (int i = 0; i < 4; i++) prev[i] = (u32)v[i] & 0xffff; }
};
// Two threads swap values, so that each writes 8 columns of one row and a warp writes two whole cache lines at a time.
template <int K0, int K1> DEV void unit(const uint8_t* p0, const uint8_t* p1, i64 skip, int N, int c, const int16_t* tab, const uint8_t* mul, int8_t* out, int row0, int down) {
  Stream<K0> a; Stream<K1 ? K1 : 1> b; a.init(p0, skip); if (K1) b.init(p1, skip);
  const int odd = threadIdx.x & 1;
  for (int g = 0; g < 32; g++) {
    a.next(N); if (K1) b.next(N);
    U_ for (int r = 0; r < 16; r += 2) {
      u32 o[2] = {0, 0};
      U_ for (int y = 0; y < 2; y++) {
        const int f = K1 ? mul[g * 16 + r + y] : 0;
        U_ for (int i = 0; i < 4; i++) {
          int x = tab[a.window(i, r + y)];
          if (K1) x = (x * 128 + tab[4096 + b.window(i, r + y)] * f + 4096) >> 13; else x = (x + 32) >> 6;
          o[y] |= (u32)(max(-127, min(127, x)) & 255) << (8 * i);
        }
      }
      const u32 other = __shfl_xor_sync(~0u, odd ? o[0] : o[1], 1);
      *(uint2*)(out + at(down, row0 + g * 16 + r + odd, c & ~4)) = odd ? make_uint2(other, o[1]) : make_uint2(o[0], other);
    }
    a.keep(); if (K1) b.keep();
  }
}
// One block: 512 rows x 512 columns of expert e. p0, p1: its streams, t0, t1: their tables (255 = no second stream), mul: a factor per row.
DEV void decode_block(int e, int b, int K0, int t0, int t1, const uint8_t* p0, const uint8_t* p1, const int16_t* tab, const uint8_t* mul, int8_t* out, int down) {
  __shared__ __align__(16) int16_t tb[2 * 4096]; __shared__ __align__(16) uint8_t mb[512];
  const int N = down ? 2048 : 512, T = threadIdx.x, row0 = down ? 0 : b * 512, c = (down ? b * 512 : 0) + T * 4;
  for (int i = T; i < 512; i += blockDim.x) {
    ((uint4*)tb)[i] = ((const uint4*)tab)[t0 * 512 + i];
    if (t1 < 255) ((uint4*)tb)[512 + i] = ((const uint4*)tab)[t1 * 512 + i];
  }
  if (t1 < 255 && T < 32) ((uint4*)mb)[T] = ((const uint4*)(mul + (i64)e * (down ? 512 : 4096) + row0))[T];
  __syncthreads();
  out += (i64)e * (4096 * 512 >> down);
  const i64 skip = (down ? 0 : (i64)b * 32 * N) + c;
  if (t1 < 255) unit<2, 2>(p0, p1, skip, N, c, tb, mb, out, row0, down);
  else if (K0 == 1) unit<1, 0>(p0, p1, skip, N, c, tb, mb, out, row0, down);
  else if (K0 == 2) unit<2, 0>(p0, p1, skip, N, c, tb, mb, out, row0, down);
  else if (K0 == 3) unit<3, 0>(p0, p1, skip, N, c, tb, mb, out, row0, down);
  else unit<4, 0>(p0, p1, skip, N, c, tb, mb, out, row0, down);
}
// MG2T records: pos [E][2] streams in bytes, meta [E][3]: K0, table of the first and of the second stream (255 = none).
extern "C" __global__ void streams(const uint8_t* __restrict__ buf, const i64* __restrict__ pos, const uint8_t* __restrict__ meta,
                                   const int16_t* __restrict__ tab, int8_t* __restrict__ out, int down) {
  const int per = down ? 4 : 8, e = blockIdx.x / per; const uint8_t* m = meta + e * 3;
  decode_block(e, blockIdx.x % per, m[0], m[1], m[2], buf + pos[e * 2], buf + pos[e * 2 + 1], tab, nullptr, out, down);
}
// Layered experts. The first 2048 blocks decode gate/up, the next 1024 down. where [E][3]: pieces A, B, C, level [E]: 1 = A, 2 = B, 4 = B + C.
// Side block, version 3: 32 log scales, 4096 tables [2][TA, TB, TB4, TC4][4096], 69632 factors [2][3][E], 77824 row scales, then row factors of C.
extern "C" __global__ void planes(const uint8_t* __restrict__ buf, const i64* __restrict__ where, const int* __restrict__ level,
                                  const uint8_t* __restrict__ side, int8_t* __restrict__ gate, int8_t* __restrict__ down) {
  const int d = blockIdx.x >= 2048, x = blockIdx.x - d * 2048, per = d ? 4 : 8, e = x / per, L = level[e];
  const i64* w = where + e * 3; const i64 skip = d ? (L == 1 ? 262144 : 524288) : 0;
  decode_block(e, x % per, L == 1 ? 1 : 2, L == 1 ? 0 : L == 2 ? 1 : 2, L == 4 ? 3 : 255, buf + w[L == 1 ? 0 : 1] + skip, buf + w[2] + skip,
               (const int16_t*)(side + 4096 + d * 32768), side + 77824 + 2 * 256 * 4608 + d * (256 * 4096), d ? down : gate, d);
}
extern "C" __global__ void scales(const int* __restrict__ level, const uint8_t* __restrict__ side, float* __restrict__ gate, float* __restrict__ down) {
  const int e = blockIdx.x; const float *q = (const float*)(side + 32), *f = (const float*)(side + 69632) + (level[e] >> 1) * 256 + e;
  const uint16_t* u = (const uint16_t*)(side + 77824);
  for (int i = threadIdx.x; i < 4608; i += blockDim.x) {
    const int d = i >= 4096;
    if (d) down[e * 512 + i - 4096] = expf(q[2] + q[3] * u[256 * 4096 + e * 512 + i - 4096]) * f[3 * 256];
    else gate[e * 4096 + i] = expf(q[0] + q[1] * u[e * 4096 + i]) * f[0];
  }
}

extern "C" __global__ void quantx(const uint16_t* __restrict__ X, int8_t* __restrict__ Q, float* __restrict__ S, int T, int stride) {
  __shared__ float buf[4][512];
  int w = threadIdx.x / 32, t = threadIdx.x % 32, g = t / 16, h = t % 16, row = blockIdx.x * 4 + w;
  if (row >= T) return;
  float v[16];
  const u32* p = (const u32*)(X + (i64)row * stride + g * 256 + h * 16);
  U_ for (int i = 0; i < 8; i++) { u32 a = p[i]; v[2 * i] = __uint_as_float(a << 16); v[2 * i + 1] = __uint_as_float(a & 0xffff0000u); }
  h16(v);
  U_ for (int i = 0; i < 16; i++) buf[w][g * 256 + i * 16 + h] = v[i];
  __syncwarp();
  U_ for (int i = 0; i < 16; i++) v[i] = buf[w][g * 256 + h * 16 + i];
  h16(v);
  float m = 1e-30f;
  U_ for (int i = 0; i < 16; i++) m = fmaxf(m, fabsf(v[i]));
  for (int o = 1; o < 32; o *= 2) m = fmaxf(m, __shfl_xor_sync(~0u, m, o));
  float inv = 127.f / m;
  if (t == 0) S[row] = m / (127.f * 16.f);
  __syncwarp();
  int8_t* b = (int8_t*)buf[w];
  U_ for (int i = 0; i < 16; i++) b[g * 256 + i * 16 + h] = (int8_t)__float2int_rn(v[i] * inv);
  __syncwarp();
  ((uint4*)(Q + (i64)row * 512))[t] = ((uint4*)b)[t];
}

// ---------------------------------------------------------------- tiles
extern "C" __global__ void clear(uint4* __restrict__ p, int n) {                 // n times 16 bytes, one launch for everything that starts at zero
  for (int i = 0; i < 8; i++) { const int k = (blockIdx.x * 8 + i) * blockDim.x + threadIdx.x; if (k < n) p[k] = make_uint4(0, 0, 0, 0); }
}
extern "C" __global__ void tiles(const void* __restrict__ Counts, int wide, const i64* __restrict__ tok, const float* __restrict__ wt,
                                 const float* __restrict__ sx, Rec* __restrict__ rec, int* __restrict__ ntiles) {
  auto counts = [&](int i) { return wide ? (int)((const i64*)Counts)[i] : ((const int*)Counts)[i]; };
  const int e = blockIdx.x; int row0 = 0, first = 0;
  for (int i = 0; i < e; i++) { const int c = counts(i); row0 += c; first += (c + R - 1) / R; }
  const int n = counts(e);
  if (e == gridDim.x - 1 && threadIdx.x == 0) ntiles[0] = first + (n + R - 1) / R;
  for (int i = threadIdx.x; i < n; i += blockDim.x) {
    Rec* r = rec + first + i / R; const int k = (int)tok[row0 + i];
    r->tok[i % R] = k; r->w[i % R] = wt[row0 + i]; r->s[i % R] = sx[k];
    if (i % R == 0) { r->e = e; r->n = min(R, n - i); r->row = row0 + i; }
  }
}
extern "C" __global__ void gather(const int8_t* __restrict__ X, const Rec* __restrict__ rec, const int* __restrict__ ntiles, int8_t* __restrict__ Out) {
  const int row = threadIdx.x;
  if ((int)blockIdx.x >= ntiles[0]) return;
  const Rec* r = rec + blockIdx.x;
  if (row >= r->n) return;
  const uint4* a = (const uint4*)(X + (i64)r->tok[row] * 512); int8_t* o = Out + (i64)blockIdx.x * (R * 512);
  U_ for (int k = 0; k < 8; k++) U_ for (int h = 0; h < 4; h++) *(uint4*)(o + k * (R * 64) + sw64(row, h)) = a[k * 4 + h];
}

// ---------------------------------------------------------------- gate
// Exchange buffer between the two halves of the rotation, 32 rows x 256 half. No bank conflicts when one warp writes
// (8 rows, 4 groups `hi`) or reads (4 rows, 8 column pairs `j`).
DEV int xi(int r, int hi, int j) {
  return (j << 9) | ((r >> 3) << 7) | ((hi >> 2) << 5) | ((r & 3) << 3) | ((((r >> 2) ^ (j >> 2)) & 1) << 2) | ((hi ^ j) & 3);
}
struct InfoG { float s[R]; int e, n, row, pad; float g[256], u[256]; };
const int ASZ = R * 64, BSZ = 256 * 64, SLOT = ASZ + BSZ;
extern "C" __global__ void gate(const int8_t* __restrict__ X, const int8_t* __restrict__ W, const float* __restrict__ SW,
                                const Rec* __restrict__ rec, const int* __restrict__ ntiles,
                                int8_t* __restrict__ Hid, float* __restrict__ SH) {
  extern __shared__ __align__(128) char smem[];
  char* slots = smem; u32* ex = (u32*)(smem + GS * SLOT); char* by = (char*)ex + 16384; InfoG* info = (InfoG*)(by + 8192);
  const u32 full = sm(info + 1), used = full + GS * 8, s0 = sm(slots);
  const int T = threadIdx.x, units = ntiles[0] * 8, u0 = blockIdx.x, du = gridDim.x;
  if (u0 >= units) return;
  const int mine = (units - u0 + du - 1) / du;
  if (!CP && T == 0) for (int n = 0; n < GS; n++) { mb_init(full + n * 8, 1); ((int*)(info + 1))[2 * GS + n] = 0; }
  __syncthreads();
  int e0 = early(&rec[u0 / 8].e), e1 = mine > 1 ? early(&rec[(u0 + du) / 8].e) : 0, now = 0;   // experts of this tile and the next
  auto refill = [&](int n) {                                                   // one thread asks for step n
    if (n >= mine * 16) { if (CP) commit(); return; }
    const int lz = n % GS, i = n / 16, k = n % 16, e = i == now ? e0 : e1, u = u0 + i * du, tile = u / 8, blk = u % 8, c = (k + PH) & 7;
      const u32 m = full + lz * 8, s = s0 + lz * SLOT;
      EXPECT(m, k == 7 ? sizeof(InfoG) : 0);
      DATA(COPY(s + ASZ, W + (i64)FB(e) * (4096 * 512) + (blk * 16 + (k & 8) + c) * BSZ, BSZ, m); COPY(s, X + (i64)FA(tile) * (R * 512) + c * ASZ, ASZ, m);)
      if (PG && n + PG < mine * 16) {
        const int N = n + PG, I = N / 16, K = N % 16, U = u0 + I * du;
        if (I - now < 2) fetch(W + (i64)(I == now ? e0 : e1) * (4096 * 512) + (U % 8 * 16 + (K & 8) + ((K + PH) & 7)) * BSZ, BSZ);
      }
      if (k == 7) {                                                            // everybody has left the previous tile by now
        const float* g = SW + (i64)e * 4096 + blk * 256;
        COPY(sm(info), rec + tile, R * 4 + 16, m); COPY(sm(info->g), g, 1024, m); COPY(sm(info->u), g + 2048, 1024, m);
      }
      if (CP) commit();
  };
  FIRST_STEPS(GS)
  const int w = T / 32, t = T % 32, wr = w / 4, wc = w % 4, q = t % 4, tr = t / 4, m8 = t % 8, mt = t / 8, hi = wc * 4 + q;
  const u32 oa = (wr * 64 + (mt & 1) * 8 + m8) * 64, ob = ASZ + (wc * 32 + (mt >> 1) * 8 + m8) * 64;
  int z = 0, par = 0; int g[4][4][4], up[4][4][4]; half2 keep[4][8];
  for (int i = 0; i < mine; i++) {
    const int u = u0 + i * du, tile = u / 8, blk = u % 8;
    if (i) { now = i; e0 = e1; if (i + 1 < mine) e1 = early(&rec[(u + du) / 8].e); }
    for (int h = 0; h < 2; h++) {
      U_ for (int m = 0; m < 4; m++) U_ for (int j = 0; j < 4; j++) U_ for (int a = 0; a < 4; a++) g[m][j][a] = up[m][j][a] = 0;
      for (int k = 0; k < 8; k++) {
        STEP_DATA(i * 16 + h * 8 + k)
        const u32 s = s0 + z * SLOT, sa = s + oa, sb = s + ob;
        U_ for (int y = 0; y < 2; y++) {
          u32 A[4][4], B[2][4]; const u32 qa = (((y * 2 + (mt >> 1)) ^ (m8 >> 1)) & 3) * 16, qb = (((y * 2 + (mt & 1)) ^ (m8 >> 1)) & 3) * 16;
          ldm4(B[0], sb + qb);
          U_ for (int m = 0; m < 4; m++) ldm4(A[m], sa + m * 1024 + qa);
          U_ for (int b = 0; b < 4; b++) {                                     // the next columns load while these multiply
            if (b < 3) ldm4(B[(b + 1) & 1], sb + (((b + 1) >> 1) * 128 + ((b + 1) & 1) * 16) * 64 + qb);
            U_ for (int m = 0; m < 4; m++) {
              int (&c)[4][4] = b < 2 ? g[m] : up[m]; const int j = (b & 1) * 2;
              mma(c[j], A[m], B[b & 1]); mma(c[j + 1], A[m], B[b & 1] + 2);
            }
          }
        }
        STEP_LEFT(i * 16 + h * 8 + k + GS)   // the last warp to have read it
        if (++z == GS) { z = 0; par ^= 1; }
      }
      // h = g sigmoid(1.702 g) (u + 1) = a (1 + tanh a) (u + 1) / 1.702 with a = 0.851 g. The constant and the 1/16 of the
      // rotation go into the stored scale. A thread has 2 rows (packed) x 8 consecutive columns of each half.
      auto act = [&](int m, half2* v) {
        const float sa = info->s[wr * 64 + m * 16 + tr], sb = info->s[wr * 64 + m * 16 + 8 + tr];
        U_ for (int j = 0; j < 4; j++) U_ for (int p = 0; p < 2; p++) {
          const int col = hi * 16 + h * 8 + 2 * j + p; const float cg = 0.851f * info->g[col], cu = info->u[col]; float o[2];
          U_ for (int y = 0; y < 2; y++) {
            const float sx = y ? sb : sa, a = fminf((float)g[m][j][y * 2 + p] * (sx * cg), 5.957f);
            const float c = fminf(fmaxf(fmaf((float)up[m][j][y * 2 + p], sx * cu, 1.f), -6.f), 8.f);
            o[y] = fmaf(a, TANH(a), a) * c;
          }
          v[2 * j + p] = __floats2half2_rn(o[0], o[1]);
        }
      };
#ifdef NOEPI
      int zz = 0; U_ for (int m = 0; m < 4; m++) U_ for (int j = 0; j < 4; j++) U_ for (int a = 0; a < 4; a++) zz += g[m][j][a] ^ up[m][j][a];
      if (zz == 0x1234567) SH[T] = zz;
      continue;
#endif
      if (h == 0) { U_ for (int m = 0; m < 4; m++) act(m, keep[m]); continue; }
      // Rotation, 32 rows of the block at a time. After the exchange a thread has 1 row x 2 columns of each of the 16 groups.
      const int n = info->n;
      U_ for (int m = 0; m < 4; m++) {
        half2 v[16];
        U_ for (int j = 0; j < 8; j++) v[j] = keep[m][j];
        act(m, v + 8);
        h16(v);
        if (m) bar<128>(wr + 1);
        U_ for (int j = 0; j < 8; j++) {
          const u32 a = *(u32*)&v[2 * j], c = *(u32*)&v[2 * j + 1];
          ex[xi(wr * 16 + tr, hi, j)] = prmt(a, c, 0x5410); ex[xi(wr * 16 + 8 + tr, hi, j)] = prmt(a, c, 0x7632);
        }
        bar<128>(wr + 1);
        const int pr = T / 8, j = T % 8, row = wr * 64 + m * 16 + pr % 16;
        half2 x[16], mx = __float2half2_rn(0.2f);      // floor: down rescales between groups in int32, see there
        U_ for (int o = 0; o < 16; o++) x[o] = *(half2*)&ex[xi(pr, o, j)];
        h16(x);
        U_ for (int o = 0; o < 16; o++) mx = __hmax2(mx, __habs2(x[o]));
        float a = fmaxf(__low2float(mx), __high2float(mx));
        a = fmaxf(a, __shfl_xor_sync(~0u, a, 1)); a = fmaxf(a, __shfl_xor_sync(~0u, a, 2)); a = fmaxf(a, __shfl_xor_sync(~0u, a, 4));
        const float inv = 127.f / a, magic = 12582912.f;
        char* b = by + pr * 256;
        U_ for (int o = 0; o < 16; o++) {
          const u32 c = __float_as_uint(fmaf(__low2float(x[o]), inv, magic)), d = __float_as_uint(fmaf(__high2float(x[o]), inv, magic));
          *(uint16_t*)(b + (o ^ (pr & 3)) * 16 + j * 2) = (uint16_t)prmt(c, d, 0x0040);
        }
        __syncwarp();
#ifdef NOSTORE
        if (row < n && b[j] == 77 && b[j + 9] == 78 && b[j + 60] == 79) {
#else
        if (row < n) {
#endif
          if (j == 0) SH[((i64)tile * R + row) * 8 + blk] = a * (1.f / (127.f * 16.f * 1.702f));
          int8_t* o = Hid + (i64)tile * (R * 2048) + (blk * 4 + j / 4) * ASZ + sw64(row, j & 3);
          *(uint4*)o = *(uint4*)(b + (j ^ (pr & 3)) * 16);
          *(uint4*)(o + 2 * ASZ) = *(uint4*)(b + ((j + 8) ^ (pr & 3)) * 16);
        }
      }
      bar<128>(wr + 1);                                                        // the exchange buffer is free for the next tile
    }
  }
}

// ---------------------------------------------------------------- sums that do not depend on the order
// Float additions are exact, and then their order does not matter, when every term is a multiple of the same power of two q and no
// sum reaches 2^24 q. So `down` rounds each term to a q of its token: C + v - C with C = 1.5 * 2^23 q. q follows from the largest
// call of the token: routing weight * length of the hidden vector (from its scales) * largest row scale of the expert.
// ROOM: |term| <= 2^23.5 * estimate always, because the lengths are at most 127 * 16 per group of 256 hidden values and 127 * sqrt(2048)
// for the weights; eight terms stay below 2^26.5. 2^25 covers both (terms up to ROOM, sums up to 4 ROOM). Real sums reach 2^19.
#ifndef ROOM
#define ROOM 33554432.f
#endif
extern "C" __global__ void bound(const Rec* __restrict__ rec, const int* __restrict__ ntiles, const float* __restrict__ SH,
                                 const float* __restrict__ SW, u32* __restrict__ B, int T) {
  __shared__ float big[4];
  const int t = threadIdx.x; if ((int)blockIdx.x >= ntiles[0]) return;
  const Rec* r = rec + blockIdx.x; const float* w = SW + (i64)r->e * 512; float m = 0;
  for (int i = t; i < 512; i += 128) m = fmaxf(m, w[i]);
  for (int o = 1; o < 32; o *= 2) m = fmaxf(m, __shfl_xor_sync(~0u, m, o));
  if (t % 32 == 0) big[t / 32] = m;
  __syncthreads();
  m = fmaxf(fmaxf(big[0], big[1]), fmaxf(big[2], big[3])); float u = 0;
  if (t < r->n) {
    const float* h = SH + ((i64)blockIdx.x * R + t) * 8; float a = 0; U_ for (int i = 0; i < 8; i++) a += h[i] * h[i];
    u = r->w[t] * m * sqrtf(a); atomicMax(B + r->tok[t], __float_as_uint(u));
  }
  for (int o = 1; o < 32; o *= 2) u = fmaxf(u, __shfl_xor_sync(~0u, u, o));
  if (t % 32 == 0) atomicMax(B + T, __float_as_uint(u));                       // of the whole head, for the energies
}
extern "C" __global__ void quanta(Rec* __restrict__ rec, const int* __restrict__ ntiles, const u32* __restrict__ B) {   // C takes the place of the input scale
  const int t = threadIdx.x; if ((int)blockIdx.x >= ntiles[0]) return;
  Rec* r = rec + blockIdx.x;
  if (t < r->n) r->s[t] = 6.f * ROOM * __uint_as_float(B[r->tok[t]] & 0x7f800000u);
}
extern "C" __global__ void emit(const float* __restrict__ Acc, uint16_t* __restrict__ Out, int T, int stride,
                                const unsigned long long* __restrict__ St, const float* __restrict__ Big, float* __restrict__ Found) {   // 32 bits -> BF16, nearest even
  if (St && blockIdx.x == gridDim.x - 1) {                                       // one block more: the energies in 32 bits
    const double b = (double)Big[0] * (double)ROOM, f = b * b * 64. / 2199023255552.;
    for (int i = threadIdx.x; i < 768; i += blockDim.x) Found[i] = (float)((double)St[i] * f);
    return;
  }
  const int row = blockIdx.x * 4 + threadIdx.x / 64, k = threadIdx.x % 64; if (row >= T) return;
  const float* a = Acc + (i64)row * 512 + k * 8; const float4 p = *(const float4*)a, q = *(const float4*)(a + 4);
  const float v[8] = {p.x, p.y, p.z, p.w, q.x, q.y, q.z, q.w}; u32 o[4];
  U_ for (int i = 0; i < 4; i++) {
    u32 y[2];
    U_ for (int j = 0; j < 2; j++) { const u32 b = __float_as_uint(v[2 * i + j]); y[j] = (b + 0x7fff + ((b >> 16) & 1)) >> 16; }
    o[i] = y[0] | (y[1] << 16);
  }
  *(uint4*)(Out + (i64)row * stride + k * 8) = make_uint4(o[0], o[1], o[2], o[3]);
}

// Energies of the calls -> sums per expert for video, sound and text, [3][256].
extern "C" __global__ void sums(const unsigned long long* __restrict__ St, const Rec* __restrict__ rec, const int* __restrict__ ntiles,
                                unsigned long long* __restrict__ Out, int V, int VA) {
  __shared__ unsigned long long s[3];
  const int t = threadIdx.x; if ((int)blockIdx.x >= ntiles[0]) return;
  if (t < 3) s[t] = 0;
  __syncthreads();
  const Rec* r = rec + blockIdx.x;
  if (t < r->n) { const int k = r->tok[t]; atomicAdd(s + (k < V ? 0 : k < VA ? 1 : 2), St[r->row + t]); }
  __syncthreads();
  if (t < 3 && s[t]) atomicAdd(Out + t * 256 + r->e, s[t]);
}

// ---------------------------------------------------------------- down
struct InfoD { Rec r; float sh[R * 8], w[256]; };
// The hidden values have one scale per row and 256 columns. Between two groups the int32 sums are brought to the next
// group's scale, which costs a rounding of one unit in sums of many thousands and saves a second set of accumulators.
extern "C" __global__ void down(const int8_t* __restrict__ Hid, const float* __restrict__ SH, const int8_t* __restrict__ W,
                                const float* __restrict__ SW, const Rec* __restrict__ rec, const int* __restrict__ ntiles, float* Acc, float* En,
                                unsigned long long* St, const float* __restrict__ Big, int exact) {
  extern __shared__ __align__(128) char smem[];
  InfoD* infos = (InfoD*)(smem + DS * SLOT); const u32 full = sm(infos + 2), used = full + DS * 8, s0 = sm(smem);
  const int T = threadIdx.x, units = ntiles[0] * 2, u0 = blockIdx.x, du = gridDim.x;
  if (u0 >= units) return;
  const int mine = (units - u0 + du - 1) / du;
  if (!CP && T == 0) for (int n = 0; n < DS; n++) { mb_init(full + n * 8, 1); ((int*)(infos + 2))[2 * DS + n] = 0; }
  __syncthreads();
  int e0 = early(&rec[u0 / 2].e), e1 = mine > 1 ? early(&rec[(u0 + du) / 2].e) : 0, now = 0;   // experts of this tile and the next
  auto refill = [&](int n) {                                                   // one thread asks for step n
    if (n >= mine * 32) { if (CP) commit(); return; }
    const int lz = n % DS, i = n / 32, k = n % 32, e = i == now ? e0 : e1, u = u0 + i * du, tile = u / 2, c = (k + PD * 4) & 31;
      const u32 m = full + lz * 8, s = s0 + lz * SLOT;
      EXPECT(m, k == 0 ? sizeof(InfoD) : 0);
      DATA(COPY(s + ASZ, W + (i64)FB(e) * (512 * 2048) + ((u & 1) * 32 + c) * BSZ, BSZ, m); COPY(s, Hid + (i64)FA(tile) * (R * 2048) + c * ASZ, ASZ, m);)
      if (PW && n + PW < mine * 32) {
        const int N = n + PW, I = N / 32, K = N % 32, U = u0 + I * du, C = (K + PD * 4) & 31;
        if (I - now < 2) { fetch(W + (i64)(I == now ? e0 : e1) * (512 * 2048) + ((U & 1) * 32 + C) * BSZ, BSZ); fetch(Hid + (i64)(U / 2) * (R * 2048) + C * ASZ, ASZ); }
      }
      if (k == 0) {
        InfoD* o = infos + (i & 1);
        COPY(sm(o), rec + tile, sizeof(Rec), m); COPY(sm(o->sh), SH + (i64)tile * (R * 8), R * 32, m); COPY(sm(o->w), SW + (i64)e * 512 + (u & 1) * 256, 1024, m);
      }
      if (CP) commit();
  };
  FIRST_STEPS(DS)
  const int w = T / 32, t = T % 32, wr = w / 4, wc = w % 4, q = t % 4, tr = t / 4, m8 = t % 8, mt = t / 8;
  const u32 oa = (wr * 64 + (mt & 1) * 8 + m8) * 64, ob = ASZ + (wc * 64 + (mt >> 1) * 8 + m8) * 64;
  int z = 0, par = 0; int c[4][8][4];
  float es = 0;                                                                // energies in units of 2^-41 of the largest possible one of 64 values
  if (St) { const float b = Big[0] * ROOM; es = b > 0 ? 2199023255552.f / (b * b * 64.f) : 0; }
  for (int i = 0; i < mine; i++) {
    const InfoD* f = infos + (i & 1); const int u = u0 + i * du, g0 = PD & 7;
    if (i) { now = i; e0 = e1; if (i + 1 < mine) e1 = early(&rec[(u + du) / 2].e); }
    U_ for (int m = 0; m < 4; m++) U_ for (int j = 0; j < 8; j++) U_ for (int a = 0; a < 4; a++) c[m][j][a] = 0;
    for (int k = 0; k < 32; k++) {
      STEP_DATA(i * 32 + k)
#ifdef NORES
      if (0) {
#else
      if (k && k % 4 == 0) {
#endif
        const int gr = (k / 4 + g0) & 7;
        U_ for (int m = 0; m < 4; m++) U_ for (int y = 0; y < 2; y++) {
          const float* p = f->sh + (wr * 64 + m * 16 + y * 8 + tr) * 8; const float a = p[(gr + 7) & 7] / p[gr];
          U_ for (int j = 0; j < 8; j++) U_ for (int o = 0; o < 2; o++) c[m][j][y * 2 + o] = __float2int_rn((float)c[m][j][y * 2 + o] * a);
        }
      }
      const u32 s = s0 + z * SLOT, sa = s + oa, sb = s + ob;
      U_ for (int y = 0; y < 2; y++) {
        u32 A[4][4], B[2][4]; const u32 qa = (((y * 2 + (mt >> 1)) ^ (m8 >> 1)) & 3) * 16, qb = (((y * 2 + (mt & 1)) ^ (m8 >> 1)) & 3) * 16;
        ldm4(B[0], sb + qb);
        U_ for (int m = 0; m < 4; m++) ldm4(A[m], sa + m * 1024 + qa);
        U_ for (int b = 0; b < 4; b++) {
          if (b < 3) ldm4(B[(b + 1) & 1], sb + (b + 1) * 1024 + qb);
          U_ for (int m = 0; m < 4; m++) { mma(c[m][2 * b], A[m], B[b & 1]); mma(c[m][2 * b + 1], A[m], B[b & 1] + 2); }
        }
      }
      STEP_LEFT(i * 32 + k + DS)
      if (++z == DS) { z = 0; par ^= 1; }
    }
    const int gr = (7 + g0) & 7, n = f->r.n;
    U_ for (int m = 0; m < 4; m++) U_ for (int y = 0; y < 2; y++) {
      const int row = wr * 64 + m * 16 + y * 8 + tr; const float a = f->r.w[row] * f->sh[row * 8 + gr];
      if (row >= n) continue;
      const float C = exact ? f->r.s[row] : 0.f;
      float* dst = Acc + (i64)f->r.tok[row] * 512 + (u & 1) * 256; float en = 0;
      U_ for (int j = 0; j < 8; j += 2) {
        const int col = wc * 64 + (j / 2) * 16 + q * 4;
#if REP == 2       // pairs of int32 in one 64-bit addition
        const float iv = 1.f / C;
        U_ for (int o = 0; o < 4; o += 2) {
          const float v0 = c[m][j + o / 2][y * 2] * (a * f->w[col + o]), v1 = c[m][j + o / 2][y * 2 + 1] * (a * f->w[col + o + 1]);
          atomicAdd((unsigned long long*)(dst + col + o), (unsigned long long)((i64)__float2int_rn(v0 * iv * 805306368.f) + ((i64)__float2int_rn(v1 * iv * 805306368.f) << 32)));
          en += v0 * v0 + v1 * v1;
        }
      }
#else
        auto term = [&](int x, float s) { return __fsub_rn(__fmaf_rn((float)x, s, C), C); };
        const float4 v = make_float4(term(c[m][j][y * 2], a * f->w[col]), term(c[m][j][y * 2 + 1], a * f->w[col + 1]),
                                     term(c[m][j + 1][y * 2], a * f->w[col + 2]), term(c[m][j + 1][y * 2 + 1], a * f->w[col + 3]));
        add4(dst + col, v); en += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
      }
#endif
      if (St) {                                                                // the same in fixed point, for `sums`
        const u32 quad = 0xfu << (t & ~3);
        en += __shfl_sync(quad, en, t ^ 1); en += __shfl_sync(quad, en, t ^ 2);
        if (q == 0) atomicAdd(St + f->r.row + row, (unsigned long long)(en * es));
      }
      if (En) {                                                                // squared length of the call's weighted output
        const u32 quad = 0xfu << (t & ~3);
        en += __shfl_sync(quad, en, t ^ 1); en += __shfl_sync(quad, en, t ^ 2);
#ifdef SHARES     // shares.cubin, for engine/parts.py: the 8 shares of a call one by one, because St rounds each of them
        if (q == 0) En[((i64)f->r.row + row) * 8 + (u & 1) * 4 + wc] = en;
#else
        if (q == 0) atomicAdd(En + f->r.row + row, en);
#endif
      }
    }
  }
}
