// Mamad-Attn for RTX 30 and 40: the kernels of mamad_table, mamad_pick and mamad_near in one file, with instructions that sm_86 has.
// Differences from RTX 50: values are INT8 as they come (no mean taken off), softmax weights are whole numbers from 0 to 255 in units of the largest weight of a tile (as in attn_older.cu),
// sums are INT32, and all threads of a block copy keys and values themselves (cp.async) instead of one thread with TMA.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include <math.h>
#define U_ _Pragma("unroll")
#define DEV static __device__ __forceinline__
typedef uint32_t u32; typedef int64_t i64;
constexpr float LOG2E = 1.44269504088896340736f, LOG = 0.08838834764831845f * 1.4426950408889634f, MAGIC = 12582912.f;
constexpr int TILE = 16384, CK = 512, CG = 128;       // CK, CG: entries of a chunk of a list
DEV u32 at_(const void* p) { return (u32)__cvta_generic_to_shared(p); }
DEV void ldmatrix_x4(u32& a, u32& b, u32& c, u32& d, const void* p) { asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(a), "=r"(b), "=r"(c), "=r"(d) : "r"(at_(p))); }
DEV void mma_s8_m16n8k32(int& d0, int& d1, int& d2, int& d3, u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};" : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
DEV void mma_us(int* c, const u32* a, u32 b0, u32 b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};" : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
DEV void cp16(void* dst, const void* src) { asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(at_(dst)), "l"(src)); }
DEV void commit() { asm volatile("cp.async.commit_group;"); }
template <int N> DEV void waitg() { asm volatile("cp.async.wait_group %0;" :: "n"(N)); }
DEV float ex2(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
DEV float lg2(float x) { float y; asm("lg2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
DEV float max4f(float x) { x = fmaxf(x, __shfl_xor_sync(~0u, x, 1)); return fmaxf(x, __shfl_xor_sync(~0u, x, 2)); }
DEV float sum4f(float x) { x += __shfl_xor_sync(~0u, x, 1); return x + __shfl_xor_sync(~0u, x, 2); }
DEV u32 prmt(u32 a, u32 b, u32 c) { u32 y; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(y) : "r"(a), "r"(b), "r"(c)); return y; }
DEV u32 pack4(float a, float b, float c, float d) { return prmt(prmt(__float_as_uint(a), __float_as_uint(b), 0x0040), prmt(__float_as_uint(c), __float_as_uint(d), 0x0040), 0x5410); }      // four whole numbers + MAGIC -> bytes
DEV u32 pack_s8(float a, float b, float c, float d) { auto z = [](float x) { return fminf(fmaxf(rintf(x), -127.f), 127.f) + MAGIC; }; return pack4(z(a), z(b), z(c), z(d)); }
// Values whose rows are keys: the transposing load gives pairs of features, a byte shuffle splits them into the even and the odd ones.
DEV void nat_v(u32& e0, u32& e1, u32& o0, u32& o1, const uint8_t* v, int kblk, int d16, int sub_row, int col_bit) {
  const int m8 = sub_row & 7, mt = (sub_row >> 3) * 2 + col_bit; u32 a, b, c, d;
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(a), "=r"(b), "=r"(c), "=r"(d) : "r"(at_(v + (kblk * 32 + mt * 8 + m8) * 128 + (d16 ^ m8) * 16)));
  e0 = prmt(a, b, 0x6420); e1 = prmt(c, d, 0x6420); o0 = prmt(a, b, 0x7531); o1 = prmt(c, d, 0x7531);
}
// 16 rows of queries against a tile of 64 keys, whose weights get log2 `weight(x)` added. O: 2 rows of a thread, features 16 (j / 2) + j % 2 + 4 q and + 2, in units of 2^U / 255; M: the summed weights in the same unit.
struct Run { float U[2], M[2]; int O[16][4]; };
DEV void start(Run& r, float sink) { r.U[0] = r.U[1] = sink; r.M[0] = r.M[1] = 255.f; U_ for (int j = 0; j < 16; j++) U_ for (int i = 0; i < 4; i++) r.O[j][i] = 0; }
template <class W> DEV void run16(Run& r, const u32 A[4][4], float f0, float f1, const uint8_t* k, const uint8_t* v, const W& weight, int q, int sub_row, int col_bit) {
  int S[8][4]; U_ for (int j = 0; j < 8; j++) U_ for (int i = 0; i < 4; i++) S[j][i] = 0;
  U_ for (int c = 0; c < 4; c++) U_ for (int j = 0; j < 4; j++) {
    const int row = j * 16 + sub_row; u32 b[4]; ldmatrix_x4(b[0], b[1], b[2], b[3], k + row * 128 + ((c * 2 + col_bit) ^ (row & 7)) * 16);
    mma_s8_m16n8k32(S[2 * j][0], S[2 * j][1], S[2 * j][2], S[2 * j][3], A[c][0], A[c][1], A[c][2], A[c][3], b[0], b[1]);
    mma_s8_m16n8k32(S[2 * j + 1][0], S[2 * j + 1][1], S[2 * j + 1][2], S[2 * j + 1][3], A[c][0], A[c][1], A[c][2], A[c][3], b[2], b[3]);
  }
  const float f[2] = {f0, f1}; float N[2], s[2] = {0, 0}; u32 P[2][4];
  U_ for (int y = 0; y < 2; y++) {
    float top = -1e30f; U_ for (int j = 0; j < 8; j++) U_ for (int i = 0; i < 2; i++) top = fmaxf(top, fmaf((float)S[j][2 * y + i], f[y], weight(j * 8 + 2 * q + i)));
    N[y] = fmaxf(max4f(top), r.U[y] + lg2(r.M[y]) - 23.f);       // the unit is the tile's largest weight, unless the sums would outgrow 31 bits
    U_ for (int c = 0; c < 4; c++) {
      float e[4]; U_ for (int i = 0; i < 4; i++) { const int j = 2 * c + i / 2; e[i] = fmaf(ex2(fmaf((float)S[j][2 * y + i % 2], f[y], weight(j * 8 + 2 * q + i % 2) - N[y])), 255.f, MAGIC); s[y] += e[i] - MAGIC; }
      P[c / 2][c % 2 * 2 + y] = pack4(e[0], e[1], e[2], e[3]);
    }
  }
  const float r0 = ex2(r.U[0] - N[0]), r1 = ex2(r.U[1] - N[1]);
  U_ for (int d = 0; d < 8; d++) {
    U_ for (int j = 2 * d; j < 2 * d + 2; j++) { r.O[j][0] = __float2int_rn((float)r.O[j][0] * r0); r.O[j][1] = __float2int_rn((float)r.O[j][1] * r0); r.O[j][2] = __float2int_rn((float)r.O[j][2] * r1); r.O[j][3] = __float2int_rn((float)r.O[j][3] * r1); }
    U_ for (int kb = 0; kb < 2; kb++) { u32 e0, e1, o0, o1; nat_v(e0, e1, o0, o1, v, kb, d, sub_row, col_bit); mma_us(r.O[2 * d], P[kb], e0, e1); mma_us(r.O[2 * d + 1], P[kb], o0, o1); }
  }
  r.M[0] = fmaf(r.M[0], r0, sum4f(s[0])); r.M[1] = fmaf(r.M[1], r1, sum4f(s[1])); r.U[0] = N[0]; r.U[1] = N[1];
}
DEV void put_tile(uint8_t* dst, const void* src, int id) {      // 128 rows of 128 bytes, by 256 threads; pieces of row j at c ^ (j & 7)
  U_ for (int c = 0; c < 4; c++) { const int j = id + c * 256, row = j >> 3; cp16(dst + (row * 8 + ((j ^ row) & 7)) * 16, (const char*)src + j * 16); }
}
DEV void mult(int S[16][4], const u32 A[4][4], const uint8_t* k, int m8, int mt) {
  U_ for (int j = 0; j < 16; j++) U_ for (int i = 0; i < 4; i++) S[j][i] = 0;
  U_ for (int c = 0; c < 4; c++) U_ for (int j = 0; j < 16; j += 2) {
    u32 B[4]; ldmatrix_x4(B[0], B[1], B[2], B[3], k + ((j + (mt >> 1)) * 8 + m8) * 128 + ((c * 2 + (mt & 1)) ^ m8) * 16);
    mma_s8_m16n8k32(S[j][0], S[j][1], S[j][2], S[j][3], A[c][0], A[c][1], A[c][2], A[c][3], B[0], B[1]);
    mma_s8_m16n8k32(S[j + 1][0], S[j + 1][1], S[j + 1][2], S[j + 1][3], A[c][0], A[c][1], A[c][2], A[c][3], B[2], B[3]);
  }
}
struct Tables {                 // all of one layer; heads h, key heads g = h / 8
  const int8_t* K; const uint8_t* V; const int8_t* Kb; const uint8_t* Vb;      // [8, Tn, 128], [8, G, 128], all INT8; values in units of Vs
  const float *Sk, *Skb, *Bias, *Size, *SizeG, *Sink;                          // [8], [8], [8, G] log2(32) + var / 2, [64, Vn] and [64, G] log2 |v F|, [64]
  int T, Tn, Vn, G, n, nb;                                                     // tokens, rows of a head, picture tokens (sorted), groups, blocks, sorted blocks
};
DEV uint16_t bf16(float x) { u32 u = __float_as_uint(x); u += 0x7fff + ((u >> 16) & 1); return u >> 16; }

// Keys and values of all key heads in their order, and the means of the groups of 32. K, V: INT8 rows of qkv_rows (pieces of row j at c ^ (j & 7)); Order [8, Vn], rows from Vn on stay where they are.
// Values: (v * Sv - Mu) / Vs as INT8. Mean keys keep the scale of the keys. One block: 128 rows of one key head.
extern "C" __global__ __launch_bounds__(256, 4) void arrange(const int8_t* __restrict__ K, const int8_t* __restrict__ V, const int* __restrict__ Order, const float* __restrict__ Sv, const float* __restrict__ Mu, const float* __restrict__ Vs,
    int8_t* __restrict__ K2, uint8_t* __restrict__ V2, int8_t* __restrict__ Kb, uint8_t* __restrict__ Vb, int T, int Tn, int Vn, int G) {
  __shared__ float part[4][2][256];
  const int tiles = Tn / 128, kv = blockIdx.x / tiles, b = blockIdx.x % tiles, w = threadIdx.x / 32, t = threadIdx.x % 32, c = t / 4; const i64 base = (i64)kv * Tn;
  const float4 sv = *(const float4*)(Sv + kv * 128 + t * 4), mu = *(const float4*)(Mu + kv * 128 + t * 4), vs = *(const float4*)(Vs + kv * 128 + t * 4); const float s[4] = {sv.x / vs.x, sv.y / vs.y, sv.z / vs.z, sv.w / vs.w}, m[4] = {mu.x / vs.x, mu.y / vs.y, mu.z / vs.z, mu.w / vs.w};
  int ks[4] = {0, 0, 0, 0}, vsum[4] = {0, 0, 0, 0};                 // warps 2 g and 2 g + 1 hold group g
  U_ for (int i = 0; i < 16; i++) {
    const int to = b * 128 + w * 16 + i, j = to < Vn ? Order[(i64)kv * Vn + to] : to; const i64 at = (base + j) * 128 + (c ^ (j & 7)) * 16 + (t & 3) * 4; const u32 k = *(const u32*)(K + at), v = *(const u32*)(V + at); float x[4];
    U_ for (int e = 0; e < 4; e++) { ks[e] += (int8_t)(k >> (8 * e)); const int y = (int8_t)(v >> (8 * e)); vsum[e] += y; x[e] = fmaf((float)y, s[e], -m[e]); }
    *(u32*)(K2 + (base + to) * 128 + t * 4) = k; *(u32*)(V2 + (base + to) * 128 + t * 4) = to < T ? pack_s8(x[0], x[1], x[2], x[3]) : 0u;
  }
  if (b * 128 >= Vn) return;
  U_ for (int e = 0; e < 4; e++) { part[w / 2][w & 1][t * 4 + e] = (float)ks[e]; part[w / 2][w & 1][128 + t * 4 + e] = (float)vsum[e]; }
  __syncthreads(); if (w & 1) return;
  float y[4]; u32 o = 0; U_ for (int e = 0; e < 4; e++) { o |= (u32)(__float2int_rn((part[w / 2][0][t * 4 + e] + part[w / 2][1][t * 4 + e]) / 32.f) & 255) << (8 * e); y[e] = (part[w / 2][0][128 + t * 4 + e] + part[w / 2][1][128 + t * 4 + e]) / 32.f * s[e] - m[e]; }
  const i64 g = ((i64)kv * G + b * 4 + w / 2) * 128 + t * 4; *(u32*)(Kb + g) = o; *(u32*)(Vb + g) = pack_s8(y[0], y[1], y[2], y[3]);
}
// log2 |v F| of the keys in their order, for each head, and the root mean square of each group. Size [64, Tn] -> S [64, Vn], SG [64, G]
extern "C" __global__ __launch_bounds__(128) void sizes(const float* __restrict__ Size, const int* __restrict__ Order, float* __restrict__ S, float* __restrict__ SG, int Tn, int Vn, int G) {
  const int tiles = Vn / 128, h = blockIdx.x / tiles, b = blockIdx.x % tiles, id = threadIdx.x; const float x = Size[(i64)h * Tn + Order[(i64)(h / 8) * Vn + b * 128 + id]]; S[(i64)h * Vn + b * 128 + id] = x;
  float y = ex2(2.f * x); U_ for (int e = 1; e < 32; e *= 2) y += __shfl_xor_sync(~0u, y, e);
  if (id % 32 == 0) SG[(i64)h * G + b * 4 + id / 32] = .5f * lg2(y / 32.f);
}

// ==== B: choosing for blocks of 128 queries whose four parts of 32 decide for themselves (T/parts/parts.h, version 4). For ONE key head kv, hh = 0 .. 7 its query heads ====
// loose: the mean query of each block sets which groups are looked at, and sums all other groups. marks: the mean of each part: log2 Z, which listed groups it reads, the sum
// of what it does not read. keys4: the single keys of the groups read. A "part" of the groups: s, 128 groups of 32 keys. A "tile" of parts: 128 mean queries = 32 blocks.
struct Lists4 { int *Next, *KChunk, *KList, *KCount, *GChunk, *GList, *GCount; __half* GRest; float *RU, *RM, *RN; int wide, gwide, room, groom; };
struct Marks { u32 *Loose, *Look, *Any; float *BU, *BM, *BN; int *Work, *Order, *Count; uint4* Taken; int ng, tiles; };   // Loose [8, tiles, ng, 32, 4]; Look [8, tiles, ng, 128, 4]; Any [8, tiles, ng, 4]; BU, BM [8, nb], BN [8, nb, 128]; Work, Order [8 * tiles]; Taken beside GList: for each of the four parts the 32 keys of the group it takes
DEV bool listed(float score, float thr) { return score > thr; }               // the block's mean, log2 of weight x |v F| x gate of a group
DEV bool reads(bool in, float score, float thr) { return in && score > thr; }  // a part and a group of its block's list
DEV bool wants(float score, float thr) { return score > thr; }                 // a part and a single key of a group it reads
DEV void rows16(u32 A[4][4], const int8_t* B, i64 row, int q) { const u32 *p = (const u32*)(B + row * 128), *p1 = (const u32*)(B + (row + 8) * 128); U_ for (int c = 0; c < 4; c++) { A[c][0] = p[c * 8 + q]; A[c][2] = p[c * 8 + 4 + q]; A[c][1] = p1[c * 8 + q]; A[c][3] = p1[c * 8 + 4 + q]; } }

// PARTS false: rows of B are blocks; true: parts, 4 to a block. WHOLE: a part reads every group of its block's list, so one pass is enough. mb: rows of B per head, a multiple of 128.
template <bool PARTS, bool WHOLE> DEV void means_pass(const Tables& a, const Lists4& l, const Marks& mk, const int8_t* B, const float* Sb, const float* Gate, const float* Thr, int kv, int mb) {
  extern __shared__ __align__(128) uint8_t sm[];
  constexpr int SL = 2 * TILE + 1536;                    // a slot: mean keys, mean values, bias, sizes, the lists of 32 blocks
  const int bl = mb / 128, hh = blockIdx.x / bl, qt = blockIdx.x % bl, h = kv * 8 + hh, id = threadIdx.x, w = id / 32, t = id % 32, tr = t / 4, q = t % 4, m8 = t % 8, mt = t / 8, r = qt * 128 + w * 16 + tr, rows = PARTS ? 4 * a.nb : a.nb;
  const i64 row = (i64)h * mb + r; const bool live[2] = {r < rows, r + 8 < rows}; u32 A[4][4]; rows16(A, B, row, q);
  const float sb[2] = {Sb[row] * LOG, Sb[row + 8] * LOG}, f[2] = {sb[0] * a.Sk[kv], sb[1] * a.Sk[kv]}, fm[2] = {sb[0] * a.Skb[kv], sb[1] * a.Skb[kv]};
  const float gt[2] = {live[0] ? Gate[(i64)h * rows + r] : 0, live[1] ? Gate[(i64)h * rows + r + 8] : 0}, lc[2] = {Thr[h] - gt[0], Thr[h] - gt[1]};
  const int8_t *K = a.K + (i64)kv * a.Tn * 128, *Kb = a.Kb + (i64)kv * a.G * 128; const uint8_t* Vb = a.Vb + (i64)kv * a.G * 128; const int ng = mk.ng, ns = (a.T - a.Vn + 127) / 128; int S[16][4];
  float Z[2] = {a.Sink[h] * LOG2E, a.Sink[h] * LOG2E}, M[2] = {1.f, 1.f};
  auto small = [&](uint8_t* p, const void* src) { if (id < 32) cp16(p + id * 16, (const char*)src + id * 16); };
  const i64 tile = (i64)hh * mk.tiles;                   // tiles of 32 blocks
  // log2 Z. A part: the groups of the block's list at its own mean, all others at the mean of the block (A's rule)
  auto first = [&](int s) { if (s < ng + ns) { uint8_t* p = sm + (s & 1) * SL; put_tile(p, s < ng ? Kb + (i64)s * TILE : K + ((i64)a.Vn + (s - ng) * 128) * 128, id); if (s < ng) { small(p + 2 * TILE, a.Bias + (i64)kv * a.G + s * 128); if (PARTS) small(p + 2 * TILE + 1024, mk.Loose + ((tile + qt) * ng + s) * 128); } } commit(); };
  u32* any = (u32*)(sm + 2 * SL); int work = 0; if (id < 8) any[id] = 0;
  first(0); first(1);
  for (int s = 0; s < ng + ns; s++) {
    waitg<1>(); __syncthreads(); const uint8_t* p = sm + (s & 1) * SL; mult(S, A, p, m8, mt);
    const float* z = (const float*)(p + 2 * TILE) + 2 * q; const int valid = s < ng ? 128 : a.T - a.Vn - (s - ng) * 128;
    U_ for (int y = 0; y < 2; y++) {
      const u32* list = (const u32*)(p + 2 * TILE + 1024) + ((w * 16 + tr + 8 * y) / 4) * 4; u32 in[4]; U_ for (int k = 0; k < 4; k++) in[k] = PARTS && s < ng ? list[k] : ~0u;
      const float g = s < ng ? fm[y] : f[y]; float top = -1e30f, sum = 0, x[16][2];
      U_ for (int j = 0; j < 16; j++) U_ for (int i = 0; i < 2; i++) { const int c = j * 8 + 2 * q + i; x[j][i] = c < valid && (in[c >> 5] >> (c & 31) & 1) ? fmaf((float)S[j][2 * y + i], g, s < ng ? z[j * 8 + i] : 0.f) : -1e30f; top = fmaxf(top, x[j][i]); }
      const float N = fmaxf(Z[y], max4f(top)); U_ for (int j = 0; j < 16; j++) U_ for (int i = 0; i < 2; i++) sum += ex2(x[j][i] - N);
      M[y] = fmaf(M[y], ex2(Z[y] - N), sum4f(sum)); Z[y] = N;
      if (WHOLE && s < ng) { const u32 on = live[y] ? ~0u : 0u; if (q == 0) *(uint4*)(mk.Look + (((tile + qt) * ng + s) * 128 + (r + 8 * y) % 128) * 4) = make_uint4(in[0] & on, in[1] & on, in[2] & on, in[3] & on); if (on && !q && !(tr & 3)) U_ for (int k = 0; k < 4; k++) if (in[k]) atomicOr(any + (s & 1) * 4 + k, in[k]); }
    }
    if (WHOLE && s < ng) { __syncthreads(); if (!id) { u32* now = any + (s & 1) * 4; U_ for (int k = 0; k < 4; k++) work += __popc(now[k]); *(uint4*)(mk.Any + ((tile + qt) * ng + s) * 4) = *(const uint4*)now; *(uint4*)now = make_uint4(0, 0, 0, 0); } }
    __syncthreads(); first(s + 2);
  }
  waitg<0>(); __syncthreads();
  if (PARTS) U_ for (int y = 0; y < 2; y++) if (live[y]) { const i64 b = (i64)hh * a.nb + (r + 8 * y) / 4; const float u = mk.BU[b], N = fmaxf(Z[y], u); M[y] = M[y] * ex2(Z[y] - N) + mk.BM[b] * ex2(u - N); Z[y] = N; }
  U_ for (int y = 0; y < 2; y++) Z[y] += lg2(M[y]);
  float acc[16][4]; U_ for (int j = 0; j < 16; j++) U_ for (int i = 0; i < 4; i++) acc[j][i] = 0;
  float mass[2] = {0, 0};
  auto next = [&](int s) {
    if (s < ng) { uint8_t* p = sm + (s & 1) * SL; put_tile(p, Kb + (i64)s * TILE, id); put_tile(p + TILE, Vb + (i64)s * TILE, id); small(p + 2 * TILE, a.Bias + (i64)kv * a.G + s * 128); small(p + 2 * TILE + 512, a.SizeG + (i64)h * a.G + s * 128); if (PARTS) small(p + 2 * TILE + 1024, mk.Loose + ((tile + qt) * ng + s) * 128); }
    commit();
  };
  if (!WHOLE) { next(0); next(1); }
  for (int s = 0; !WHOLE && s < ng; s++) {
    waitg<1>(); __syncthreads(); const uint8_t* p = sm + (s & 1) * SL; mult(S, A, p, m8, mt); const float *bias = (const float*)(p + 2 * TILE) + 2 * q, *sg = bias + 128; float E[2][16][2]; u32 look[2][4];
    U_ for (int y = 0; y < 2; y++) {
      const u32* list = (const u32*)(p + 2 * TILE + 1024) + ((w * 16 + tr + 8 * y) / 4) * 4; u32 in[4]; U_ for (int k = 0; k < 4; k++) { in[k] = PARTS ? list[k] : 0u; look[y][k] = 0; }
      U_ for (int j = 0; j < 16; j++) U_ for (int i = 0; i < 2; i++) {
        const int at = j % 4 * 8 + 2 * q + i; const float e = fmaf((float)S[j][2 * y + i], fm[y], bias[j * 8 + i] - Z[y]); const bool here = PARTS ? in[j / 4] >> at & 1 : true, on = live[y] && (PARTS ? reads(here, e + sg[j * 8 + i], lc[y]) : listed(e + sg[j * 8 + i], lc[y]));
        look[y][j / 4] |= (u32)on << at; E[y][j][i] = live[y] && here && !on ? ex2(e) : 0.f;
      }
      U_ for (int k = 0; k < 4; k++) { look[y][k] |= __shfl_xor_sync(~0u, look[y][k], 1); look[y][k] |= __shfl_xor_sync(~0u, look[y][k], 2); }
      const int R = r + 8 * y; u32* o = PARTS ? mk.Look + (((tile + qt) * ng + s) * 128 + R % 128) * 4 : mk.Loose + (((tile + R / 32) * ng + s) * 32 + R % 32) * 4;
      if (q == 0 && (PARTS || R / 32 < mk.tiles)) *(uint4*)o = make_uint4(look[y][0], look[y][1], look[y][2], look[y][3]);
    }
    u32* now = any + (s & 1) * 4; if (PARTS) U_ for (int k = 0; k < 4; k++) { u32 u = look[0][k] | look[1][k]; U_ for (int e = 4; e < 32; e *= 2) u |= __shfl_xor_sync(~0u, u, e); if (!t && u) atomicOr(now + k, u); }
    u32 P[4][4]; float top[2] = {1e-20f, 1e-20f}; int tmp[16][4]; const uint8_t* vb = p + TILE;
    U_ for (int y = 0; y < 2; y++) {
      float sum = 0; U_ for (int j = 0; j < 16; j++) U_ for (int i = 0; i < 2; i++) { top[y] = fmaxf(top[y], E[y][j][i]); sum += E[y][j][i]; }
      top[y] = max4f(top[y]); const float u = 255.f / top[y], less = top[y] / 255.f; sum = 0;
      U_ for (int c = 0; c < 4; c++) U_ for (int e = 0; e < 2; e++) { const int j = 4 * c + 2 * e; const float z[4] = {fmaf(E[y][j][0], u, MAGIC), fmaf(E[y][j][1], u, MAGIC), fmaf(E[y][j + 1][0], u, MAGIC), fmaf(E[y][j + 1][1], u, MAGIC)}; U_ for (int k = 0; k < 4; k++) sum += z[k] - MAGIC; P[c][2 * e + y] = pack4(z[0], z[1], z[2], z[3]); }
      mass[y] += sum4f(sum) * less;
    }
    U_ for (int j = 0; j < 16; j++) U_ for (int i = 0; i < 4; i++) tmp[j][i] = 0;
    U_ for (int c = 0; c < 4; c++) U_ for (int e = 0; e < 8; e++) { u32 b0, b1, o0, o1; nat_v(b0, b1, o0, o1, vb + (c >> 1) * 8192, c & 1, e, (mt >> 1) * 8 + m8, mt & 1); mma_us(tmp[2 * e], P[c], b0, b1); mma_us(tmp[2 * e + 1], P[c], o0, o1); }
    U_ for (int j = 0; j < 16; j++) { U_ for (int i = 0; i < 4; i++) acc[j][i] = fmaf((float)tmp[j][i], top[i / 2] / 255.f, acc[j][i]); }
    __syncthreads(); if (PARTS && !id) { U_ for (int k = 0; k < 4; k++) work += __popc(now[k]); *(uint4*)(mk.Any + ((tile + qt) * ng + s) * 4) = *(const uint4*)now; *(uint4*)now = make_uint4(0, 0, 0, 0); }
    next(s + 2);
  }
  if (PARTS && !id) mk.Work[tile + qt] = work;
  U_ for (int y = 0; y < 2; y++) if (live[y]) {
    const i64 o = (i64)hh * rows + r + 8 * y; float add = 0; const float* far = nullptr;
    if (PARTS) { const i64 b = (i64)hh * a.nb + (r + 8 * y) / 4; add = ex2(mk.BU[b] - Z[y]); mass[y] += mk.BM[b] * add; far = mk.BN + b * 128; }      // the groups outside the list, at the mean of the block
    if (!q) { (PARTS ? l.RU : mk.BU)[o] = Z[y]; (PARTS ? l.RM : mk.BM)[o] = mass[y]; }
    U_ for (int e = 0; e < 8; e++) { const int at = e * 16 + 4 * q; float4 v = make_float4(acc[2 * e][2 * y], acc[2 * e + 1][2 * y], acc[2 * e][2 * y + 1], acc[2 * e + 1][2 * y + 1]);
      if (PARTS) { const float4 z = *(const float4*)(far + at); v.x += z.x * add; v.y += z.y * add; v.z += z.z * add; v.w += z.w * add; } *(float4*)((PARTS ? l.RN : mk.BN) + o * 128 + at) = v; }
  }
}
extern "C" __global__ __launch_bounds__(256, 1) void loose(const __grid_constant__ Tables a, const __grid_constant__ Lists4 l, const __grid_constant__ Marks mk, const int8_t* __restrict__ B, const float* __restrict__ Sb, const float* __restrict__ Gate, const float* __restrict__ Thr, int kv, int mb) { means_pass<false, false>(a, l, mk, B, Sb, Gate, Thr, kv, mb); }
extern "C" __global__ __launch_bounds__(256, 1) void whole(const __grid_constant__ Tables a, const __grid_constant__ Lists4 l, const __grid_constant__ Marks mk, const int8_t* __restrict__ B, const float* __restrict__ Sb, const float* __restrict__ Gate, const float* __restrict__ Thr, int kv, int mb) { means_pass<true, true>(a, l, mk, B, Sb, Gate, Thr, kv, mb); }

// ==== single keys: one tile of parts after the other, those with most work first. All threads fetch the groups that some part reads, four to a slot. ====
struct StageB { uint8_t K[TILE]; float Z[128]; u32 look[32][4]; int G[4]; int s, tile, fresh, pad; uint8_t fill[992]; };        // 18,432 bytes; look only in the first slot of an s
template <int GS> DEV void keysb_run(const Tables& a, const Lists4& l, const Marks& mk, const int8_t* B, const float* Sb, const float* Gate, const float* ThrD, int kv, int mb) {
  constexpr int KS = 3; extern __shared__ __align__(1024) uint8_t sm[]; StageB* st = (StageB*)sm; int* job = (int*)(sm + KS * sizeof(StageB)); uint4* rows = (uint4*)(job + 4); static_assert(sizeof(StageB) == 18432, "whole kilobytes");
  const int ng = mk.ng, id = threadIdx.x, todo_n = 8 * mk.tiles;      // rows: which groups of a tile some part reads, 16 bytes for each of the ng
  // lanes: q = two of every 8 keys (at the end: the group q of the slot), part = which of a block's four parts, y and t / 16: which of the warp's four blocks
  const int w = id / 32, t = id % 32, tr = t / 4, q = t % 4, part = tr % 4, c16 = t & 15, m8 = t % 8, mt = t / 8, mine = w * 16 + tr, lead = t & 16; const u32 half = 65535u << lead; int last = -1, gc[2] = {0, 0}, gnow[2] = {0, 0}, ghave[2] = {0, 0};
  u32 A[4][4], look[2][4]; float f[2], Z[2], ld[2]; i64 blk[2] = {0, 0}; bool live[2] = {false, false};
  auto done = [&]() { if (last >= 0 && !c16) U_ for (int y = 0; y < 2; y++) if (live[y]) l.GCount[blk[y]] = min(gc[y], ghave[y] * CG); };
  auto work = [&](const StageB& x) {
    const int tile = x.tile;
    if (tile != last) {                                  // other queries
      done(); last = tile; const int hh = tile / mk.tiles, h = kv * 8 + hh, r = tile % mk.tiles * 128 + mine; const i64 row = (i64)h * mb + r; rows16(A, B, row, q);
      U_ for (int y = 0; y < 2; y++) { const int R = r + 8 * y; live[y] = R < 4 * a.nb; blk[y] = (i64)hh * a.nb + R / 4; f[y] = Sb[row + 8 * y] * LOG * a.Sk[kv]; Z[y] = live[y] ? l.RU[(i64)hh * 4 * a.nb + R] : 0; ld[y] = ThrD[h] - (live[y] ? Gate[(i64)h * 4 * a.nb + R] : 0); gc[y] = gnow[y] = ghave[y] = 0; }
    }
    if (x.fresh) U_ for (int y = 0; y < 2; y++) U_ for (int k = 0; k < 4; k++) look[y][k] = live[y] ? x.look[(mine + 8 * y) / 4][k] : 0u;
    int G[4]; u32 lk[2] = {0, 0}; U_ for (int e = 0; e < 4; e++) { const int g = G[e] = x.G[e]; if (g >= 0) U_ for (int y = 0; y < 2; y++) { const int k = g >> 5; const u32 v = k == 0 ? look[y][0] : k == 1 ? look[y][1] : k == 2 ? look[y][2] : look[y][3]; lk[y] |= (v >> (g & 31) & 1) << e; } }
    u32 any = lk[0] | lk[1]; any |= __shfl_xor_sync(~0u, any, 16); const int s = x.s; if (!any) return;
    int sum[2][4]; float rest[2][4]; u32 on[2][4]; U_ for (int y = 0; y < 2; y++) U_ for (int e = 0; e < 4; e++) { sum[y][e] = 0; rest[y][e] = 0; on[y][e] = 0; }
    U_ for (int e0 = 0; e0 < 4; e0 += GS) if (any >> e0 & ((1 << GS) - 1)) {
      int S[4 * GS][4]; U_ for (int j = 0; j < 4 * GS; j++) U_ for (int i = 0; i < 4; i++) S[j][i] = 0;
      U_ for (int c = 0; c < 4; c++) U_ for (int j = 0; j < 4 * GS; j += 2) {
        u32 b[4]; ldmatrix_x4(b[0], b[1], b[2], b[3], x.K + ((e0 * 4 + j + (mt >> 1)) * 8 + m8) * 128 + ((c * 2 + (mt & 1)) ^ m8) * 16);
        mma_s8_m16n8k32(S[j][0], S[j][1], S[j][2], S[j][3], A[c][0], A[c][1], A[c][2], A[c][3], b[0], b[1]);
        mma_s8_m16n8k32(S[j + 1][0], S[j + 1][1], S[j + 1][2], S[j + 1][3], A[c][0], A[c][1], A[c][2], A[c][3], b[2], b[3]);
      }
      { float val[4 * GS][4]; U_ for (int j = 0; j < 4 * GS; j++) { const int e = e0 + j / 4; const float2 z = *(const float2*)(x.Z + (e0 * 4 + j) * 8 + 2 * q);
        U_ for (int y = 0; y < 2; y++) U_ for (int i = 0; i < 2; i++) {      // int + 0x4B400000 read as float is 12582912 + the number: no slow conversion. Subtract at once (exact): folded into Z it lost bits and moved keys over the threshold
          const int c = S[j][2 * y + i]; const float v = fmaf(__int_as_float(c + 0x4B400000) - 12582912.f, f[y], -Z[y]); const bool pick = wants(v + (i ? z.y : z.x), ld[y]);
          sum[y][e] += c; val[j][2 * y + i] = v; if (pick) on[y][e] |= 1u << (j % 4 * 8 + 2 * q + i);
        } }
        U_ for (int y = 0; y < 2; y++) U_ for (int e = e0; e < e0 + GS; e++) { on[y][e] |= __shfl_xor_sync(~0u, on[y][e], 4); on[y][e] |= __shfl_xor_sync(~0u, on[y][e], 8); }      // the picks of the block's four parts together, before the rests
        U_ for (int j = 0; j < 4 * GS; j++) U_ for (int y = 0; y < 2; y++) U_ for (int i = 0; i < 2; i++) if (!(on[y][e0 + j / 4] >> (j % 4 * 8 + 2 * q + i) & 1)) rest[y][e0 + j / 4] += ex2(val[j][2 * y + i]); }
    }
    // four sums over the lanes q, of which lane q keeps number q: halve and swap
    U_ for (int y = 0; y < 2; y++) {
      const bool u2 = q & 2, u1 = q & 1;
      U_ for (int k = 0; k < 2; k++) {
        const int ks = u2 ? sum[y][k + 2] : sum[y][k], gs = u2 ? sum[y][k] : sum[y][k + 2]; const float kr = u2 ? rest[y][k + 2] : rest[y][k], gr = u2 ? rest[y][k] : rest[y][k + 2]; const u32 ko = u2 ? on[y][k + 2] : on[y][k], go = u2 ? on[y][k] : on[y][k + 2];
        sum[y][k] = ks + __shfl_xor_sync(~0u, gs, 2); rest[y][k] = kr + __shfl_xor_sync(~0u, gr, 2); on[y][k] = ko | __shfl_xor_sync(~0u, go, 2);
      }
      const int ks = u1 ? sum[y][1] : sum[y][0], gs = u1 ? sum[y][0] : sum[y][1]; const float kr = u1 ? rest[y][1] : rest[y][0], gr = u1 ? rest[y][0] : rest[y][1]; const u32 ko = u1 ? on[y][1] : on[y][0], go = u1 ? on[y][0] : on[y][1];
      sum[y][0] = ks + __shfl_xor_sync(~0u, gs, 1); rest[y][0] = kr + __shfl_xor_sync(~0u, gr, 1); on[y][0] = ko | __shfl_xor_sync(~0u, go, 1);
    }
    U_ for (int y = 0; y < 2; y++) {
      const int old = gnow[y], room = ghave[y] * CG - gc[y], c = __popc(lk[y]);       // room left in the chunk in use
      if (c > room) { int k = 0; if (!c16) { k = atomicAdd(l.Next + 1, 1); if (k < l.groom) l.GChunk[blk[y] * l.gwide + ghave[y]] = k; } gnow[y] = __shfl_sync(half, k, lead); ghave[y]++; }
      const int k = __popc(lk[y] & ((1u << q) - 1)), chunk = k < room ? old : gnow[y]; const float r = rest[y][0]; const bool some = r > 1e-30f;
      u32 left = (u32)some << part; left |= __shfl_xor_sync(~0u, left, 4); left |= __shfl_xor_sync(~0u, left, 8);      // parts that leave keys of this group (parts.h)
      if ((lk[y] >> q & 1) && chunk < l.groom) {
        const i64 o = (i64)chunk * CG + (gc[y] + k) % CG; const int g = q == 0 ? G[0] : q == 1 ? G[1] : q == 2 ? G[2] : G[3];
        if (!part) l.GList[o] = s * 128 + g | left << 24; ((u32*)(mk.Taken + o))[part] = on[y][0]; l.GRest[o * 4 + part] = __float2half_rn(some ? lg2(r) + Z[y] - (float)sum[y][0] * f[y] / 32.f : -INFINITY);
      }
      gc[y] += c;
    }
  };
  for (;;) {
    __syncthreads(); if (!id) job[0] = atomicAdd(mk.Count, 1); __syncthreads(); const int piece = job[0]; if (piece >= todo_n) break;
    const int hq = mk.Order[piece], h = kv * 8 + hq / mk.tiles; for (int s = id; s < ng; s += 256) rows[s] = *(const uint4*)(mk.Any + ((i64)hq * ng + s) * 4); __syncthreads();
    int s = -1; uint64_t lo = 0, hi = 0; bool fresh = false, more = true;
    auto load = [&](StageB& x) {                         // the next four groups; false: there are none
      while (more && !(lo | hi)) { if (++s >= ng) { more = false; break; } const uint4 u = rows[s]; lo = (uint64_t)u.y << 32 | u.x; hi = (uint64_t)u.w << 32 | u.z; fresh = true; }
      if (!more) { commit(); return false; }
      int G[4]; U_ for (int e = 0; e < 4; e++) { int g = -1; if (lo) { g = __ffsll(lo) - 1; lo &= lo - 1; } else if (hi) { g = 63 + __ffsll(hi); hi &= hi - 1; } G[e] = g; }
      if (!id) { x.s = s; x.tile = hq; x.fresh = fresh; U_ for (int e = 0; e < 4; e++) x.G[e] = G[e]; }
      U_ for (int e = 0; e < 4; e++) if (G[e] >= 0) {     // 32 keys: one piece of 16 bytes for each thread
        const i64 at = (i64)(s * 128 + G[e]) * 32; const int row = id >> 3; cp16(x.K + e * 4096 + (row * 8 + ((id ^ row) & 7)) * 16, a.K + ((i64)kv * a.Tn + at) * 128 + id * 16);
        if (id < 8) cp16(x.Z + e * 32 + id * 4, a.Size + (i64)h * a.Vn + at + id * 4);
      }
      if (fresh && id >= 32 && id < 64) cp16(&x.look[id - 32][0], mk.Loose + (((i64)hq * ng + s) * 32 + id - 32) * 4);
      fresh = false; commit(); return true;
    };
    bool here = load(st[0]), next = load(st[1]);
    for (int n = 0; here; n++) { waitg<1>(); __syncthreads(); work(st[n % KS]); __syncthreads(); here = next; next = load(st[(n + 2) % KS]); }
    waitg<0>();
  }
  done();
}
#define KEYSB(NAME, GS) extern "C" __global__ __launch_bounds__(256, 1) void NAME(const __grid_constant__ Tables a, const __grid_constant__ Lists4 l, const __grid_constant__ Marks mk, const int8_t* __restrict__ B, const float* __restrict__ Sb, const float* __restrict__ Gate, const float* __restrict__ ThrD, int kv, int mb) { keysb_run<GS>(a, l, mk, B, Sb, Gate, ThrD, kv, mb); }
KEYSB(keysb4, 4) KEYSB(keysb1, 1)

// pack4 with the same result, but every warp has its own stretch of the list: no waiting for the others inside the loops, and kinds that nobody in the warp has are skipped.
extern "C" __global__ __launch_bounds__(CG, 8) void pack4b(const __grid_constant__ Lists4 l, const __grid_constant__ Marks mk) {
  __shared__ int cnt[4][16], first; const i64 blk = blockIdx.x; const int id = threadIdx.x, w = id / 32, t = id % 32, gs = l.GCount[blk], rows = (gs + 31) / 32, from = rows * w / 4, to = rows * (w + 1) / 4;
  auto entry = [&](int r, u32 m[4]) -> i64 { const int s = r * 32 + t; if (s >= gs) { m[0] = m[1] = m[2] = m[3] = 0; return 0; } const i64 o = (i64)l.GChunk[blk * l.gwide + s / CG] * CG + s % CG; const uint4 v = mk.Taken[o]; m[0] = v.x; m[1] = v.y; m[2] = v.z; m[3] = v.w; return o; };
  auto kind = [](const u32 m[4], int k) { return (k & 1 ? m[0] : ~m[0]) & (k & 2 ? m[1] : ~m[1]) & (k & 4 ? m[2] : ~m[2]) & (k & 8 ? m[3] : ~m[3]); };
  int have[16]; U_ for (int k = 0; k < 16; k++) have[k] = 0;
  for (int r = from; r < to; r++) { u32 m[4]; entry(r, m); if (m[0] | m[1] | m[2] | m[3]) U_ for (int k = 1; k < 16; k++) have[k] += __popc(kind(m, k)); }
  U_ for (int k = 1; k < 16; k++) { int c = have[k]; U_ for (int e = 1; e < 32; e *= 2) c += __shfl_xor_sync(~0u, c, e); if (!t) cnt[w][k] = c; have[k] = c; }
  __syncthreads();
  if (!id) {
    int sum = 0; U_ for (int k = 1; k < 16; k++) { int c = 0; U_ for (int v = 0; v < 4; v++) { const int x = cnt[v][k]; cnt[v][k] = sum + c; c += x; } if (c & 63) c = (c + 63) / 64 * 64; sum += c; }     // cnt: where the warp's keys of this kind start
    const int chunks = (sum + CK - 1) / CK; first = chunks ? atomicAdd(l.Next, chunks) : 0; if (first + chunks <= l.room) { for (int i = 0; i < chunks; i++) l.KChunk[blk * l.wide + i] = first + i; } else { sum = 0; first = -1; } l.KCount[blk] = sum;
  }
  __syncthreads(); if (first < 0) return; int* out = l.KList + (i64)first * CK; int at[16]; U_ for (int k = 1; k < 16; k++) at[k] = cnt[w][k];
  if (w == 3) U_ for (int k = 1; k < 16; k++) { const int p = at[k] + have[k]; if (p & 63) for (int i = p + t; i < (p + 63) / 64 * 64; i += 32) out[i] = -(p & 63); }      // the last warp ends every kind: free places
  for (int r = from; r < to; r++) {
    u32 m[4]; const i64 o = entry(r, m); u32 has = 0; const bool mine = m[0] | m[1] | m[2] | m[3]; if (!__any_sync(~0u, mine)) continue;
    const int g = mine ? (l.GList[o] & 0xffffff) * 32 : 0; u32 b[16]; U_ for (int k = 1; k < 16; k++) { b[k] = kind(m, k); has |= (u32)(b[k] != 0) << k; } U_ for (int e = 1; e < 32; e *= 2) has |= __shfl_xor_sync(~0u, has, e);
    U_ for (int k = 1; k < 16; k++) if (has >> k & 1) { int c = __popc(b[k]); U_ for (int e = 1; e < 32; e *= 2) { const int v = __shfl_up_sync(~0u, c, e); if (t >= e) c += v; } int p = at[k] + c; at[k] += __shfl_sync(~0u, c, 31); for (u32 z = b[k]; z; z &= z - 1) out[--p] = g + __ffs(z) - 1 | k << 24; }
  }
}


// ==== the exact part ====
// All nb blocks of 128 sorted queries of the 8 heads of key head kv. A block loads tiles of 64 keys: sound and text, the keys that one of its four parts wants, the means of the groups that one of them read.
// A part of 32 is a warp; it leaves out the tiles it does not want. Shared memory: 3 tiles of keys and values, then 1,024 bytes: the 64 list entries of 3 tiles of keys, later the weights of 2 tiles of groups for the four parts (the first of them is copied after the last entries were read). With 512 bytes more a processor would take only one block at a time.
extern "C" __global__ __launch_bounds__(128, 2) void near4(const __grid_constant__ Tables a, const __grid_constant__ Lists4 l, const int8_t* __restrict__ Q, const float* __restrict__ Sq, const int* __restrict__ Perm, const float* __restrict__ Gate,
    const float* __restrict__ Vs, const float* __restrict__ Mu, uint16_t* __restrict__ Out, int kv) {
  constexpr int ST = 3; extern __shared__ __align__(128) uint8_t sm[];
  const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, g = lane >> 2, t4 = lane & 3, sub_row = ((lane >> 4) << 3) | (lane & 7), col_bit = (lane >> 3) & 1;
  const int qb = a.nb - 1 - (int)blockIdx.x / 8, hh = blockIdx.x % 8, h = kv * 8 + hh; const i64 blk = (i64)hh * a.nb + qb, part = blk * 4 + w;
  const int* perm = Perm + (i64)h * a.n * 128 + qb * 128 + w * 32; const int8_t* Qh = Q + (i64)h * a.Tn * 128; const float* Sh = Sq + (i64)h * a.Tn;
  u32 A[2][4][4]; uint8_t* mine = sm + w * 4096;
  U_ for (int it = 0; it < 8; ++it) { const int i = it * 32 + lane, row = i >> 3; *(uint4*)(mine + row * 128 + ((i & 7) ^ (row & 7)) * 16) = *(const uint4*)(Qh + (i64)perm[row] * 128 + (i & 7) * 16); }
  __syncwarp();
  U_ for (int y = 0; y < 2; y++) U_ for (int c = 0; c < 4; c++) { const int r = (lane & 15) + 16 * y; ldmatrix_x4(A[y][c][0], A[y][c][1], A[y][c][2], A[y][c][3], mine + r * 128 + ((c * 2 + (lane >> 4)) ^ (r & 7)) * 16); }
  float qsc[4]; U_ for (int r = 0; r < 4; ++r) qsc[r] = Sh[perm[g + r * 8]] * LOG;
  __syncthreads();
  const int ns = a.T - a.Vn, ts = (ns + 63) / 64, tk = ts + (l.KCount[blk] + 63) / 64, gs = l.GCount[blk], tiles = tk + (gs + 63) / 64;
  const int8_t *K = a.K + (i64)kv * a.Tn * 128, *Kb = a.Kb + (i64)kv * a.G * 128; const uint8_t *V = a.V + (i64)kv * a.Tn * 128, *Vb = a.Vb + (i64)kv * a.G * 128;
  const float sink = a.Sink[h] * LOG2E; Run R[2]; start(R[0], sink); start(R[1], sink);
  auto side = [&](int s) { return sm + ST * 16384 + s % ST * 256; }; auto weights = [&](int s) { return sm + ST * 16384 + s % 2 * 512; };
  int want[ST] = {15, 15, 15}, full[ST] = {64, 64, 64};                    // which parts want the tile, how many of its places are filled
  auto prep = [&](int s) {                                                 // the entries for tile s of keys. Not for groups: their weights are still in use in the place where the entries of a tile three later would go
    if (s < ts || s >= tk || tid >= 16) return;
    const int u = s - ts; cp16(side(s) + tid * 16, l.KList + (i64)l.KChunk[blk * l.wide + u / 8] * CK + u % 8 * 64 + tid * 4);
  };
  auto load = [&](int s) {
    if (s < tiles) {
      const int* e = (const int*)side(s); int j[4]; const int8_t* pk = s < tk ? K : Kb; const uint8_t* pv = s < tk ? V : Vb; const int c = tid & 7;
      if (s < ts) { U_ for (int i = 0; i < 4; i++) { const int x = s * 64 + (tid >> 3) + i * 16; j[i] = a.Vn + (x < ns ? x : 0); } want[s % ST] = 15; full[s % ST] = min(64, ns - s * 64); }
      else if (s < tk) { U_ for (int i = 0; i < 4; i++) { const int x = e[(tid >> 3) + i * 16]; j[i] = x < 0 ? 0 : x & 0xffffff; } const int last = e[63]; want[s % ST] = e[0] >> 24 & 15; full[s % ST] = last < 0 ? -last : 64; }
      else {
        const int u = s - tk; const i64 at = (i64)l.GChunk[blk * l.gwide + u / 2] * CG + u % 2 * 64; full[s % ST] = min(64, gs - u * 64); want[s % ST] = 15;
        if (tid < 32) cp16(weights(s) + tid * 16, l.GRest + (at + tid * 2) * 4);
        U_ for (int i = 0; i < 4; i++) { const int x = (tid >> 3) + i * 16; j[i] = x < full[s % ST] ? l.GList[at + x] & 0xffffff : 0; }
      }
      U_ for (int i = 0; i < 4; i++) { const int row = (tid >> 3) + i * 16; uint8_t* dst = sm + s % ST * 16384 + row * 128 + (c ^ (row & 7)) * 16; cp16(dst, pk + (i64)j[i] * 128 + c * 16); cp16(dst + 8192, pv + (i64)j[i] * 128 + c * 16); }
    }
    prep(s + 2); commit();
  };
  if (ts < 2) { prep(0); prep(1); commit(); waitg<0>(); __syncthreads(); }
  load(0); load(1);
  for (int s = 0; s < tiles; ++s) {
    waitg<1>(); __syncthreads(); const uint8_t* p = sm + s % ST * 16384;
    if (want[s % ST] >> w & 1) {
      const int n = full[s % ST]; const float sk = s < tk ? a.Sk[kv] : a.Skb[kv];
      if (s < tk && n == 64) U_ for (int y = 0; y < 2; y++) run16(R[y], A[y], qsc[2 * y] * sk, qsc[2 * y + 1] * sk, p, p + 8192, [](int) { return 0.f; }, t4, sub_row, col_bit);
      else {
        const __half* z = s < tk ? nullptr : (const __half*)weights(s) + w;
        auto weight = [&](int x) { return x >= n ? -1e9f : z ? __half2float(z[x * 4]) : 0.f; };
        U_ for (int y = 0; y < 2; y++) run16(R[y], A[y], qsc[2 * y] * sk, qsc[2 * y + 1] * sk, p, p + 8192, weight, t4, sub_row, col_bit);
      }
    }
    __syncthreads(); load(s + 2);
  }
  U_ for (int r = 0; r < 4; ++r) {
    const int row = perm[g + r * 8]; const Run& z = R[r / 2]; const int y = r % 2;
    const float m = z.U[y], rel = ex2(l.RU[part] - m), L = z.M[y] / 255.f + l.RM[part] * rel, gate = 1.f / (1.f + __expf(-Gate[(i64)row * 64 + h])), inv = gate / L, near = gate * (1.f - ex2(sink - m) / L);
    uint16_t* o = Out + ((i64)row * 64 + h) * 128;
    U_ for (int d = 0; d < 16; ++d) U_ for (int i = 0; i < 2; i++) { const int e = (d >> 1) * 16 + (d & 1) + 4 * t4 + 2 * i; o[e] = bf16(((float)z.O[d][2 * y + i] / 255.f + l.RN[part * 128 + e] * rel) * inv * Vs[kv * 128 + e] + near * Mu[kv * 128 + e]); }
  }
}

// ==== the sound and text queries (blocks nb .. n - 1 of Perm) against all T keys, for all 64 heads, in pieces of 32 queries x 8 heads x a range of keys ====
struct Long { float *M, *L; u32* O; int* Count; int groups, ranges, per; };      // M, L [8 kv, groups, ranges, 8 hh, 32]; O the same with 4 x 16 pairs of half numbers: the mean value; groups of 32 rows of Perm, `per` tiles of 64 keys to a range
extern "C" __global__ __launch_bounds__(256, 1) void long_(const __grid_constant__ Tables a, const __grid_constant__ Long g, const int8_t* __restrict__ Q, const float* __restrict__ Sq, const int* __restrict__ Perm) {
  constexpr int ST = 3; extern __shared__ __align__(128) uint8_t sm[]; int* job = (int*)(sm + ST * 16384); uint8_t* qs = sm + ST * 16384 + 128;
  const int tid = threadIdx.x, hh = tid >> 5, lane = tid & 31, rl = lane >> 2, t4 = lane & 3, sub_row = ((lane >> 4) << 3) | (lane & 7), col_bit = (lane >> 3) & 1, tiles = (a.T + 63) / 64, pieces = 8 * g.groups * g.ranges, last = a.T - (tiles - 1) * 64;
  for (;;) {
    __syncthreads(); if (!tid) job[0] = atomicAdd(g.Count, 1); __syncthreads();
    const int piece = job[0]; if (piece >= pieces) return;
    const int kv = piece / (g.groups * g.ranges), gr = piece / g.ranges % g.groups, ra = piece % g.ranges, h = kv * 8 + hh, s0 = ra * g.per, s1 = min(tiles, s0 + g.per); const int* perm = Perm + ((i64)h * a.n + a.nb) * 128 + gr * 32; const int8_t* Qh = Q + (i64)h * a.Tn * 128; const float* Sh = Sq + (i64)h * a.Tn;
    u32 A[2][4][4]; uint8_t* mine = qs + hh * 4096;
    U_ for (int it = 0; it < 8; ++it) { const int i = it * 32 + lane, row = i >> 3, p = perm[row]; *(uint4*)(mine + row * 128 + ((i & 7) ^ (row & 7)) * 16) = p < 0 ? make_uint4(0, 0, 0, 0) : *(const uint4*)(Qh + (i64)p * 128 + (i & 7) * 16); }
    __syncwarp();
    U_ for (int y = 0; y < 2; y++) U_ for (int c = 0; c < 4; c++) { const int r = (lane & 15) + 16 * y; ldmatrix_x4(A[y][c][0], A[y][c][1], A[y][c][2], A[y][c][3], mine + r * 128 + ((c * 2 + (lane >> 4)) ^ (r & 7)) * 16); }
    float f[4]; U_ for (int r = 0; r < 4; ++r) { const int p = perm[rl + r * 8]; f[r] = p < 0 ? 0.f : Sh[p] * LOG * a.Sk[kv]; }
    const float sink = a.Sink[h] * LOG2E; Run R[2]; start(R[0], sink); start(R[1], sink); if (ra) R[0].M[0] = R[0].M[1] = R[1].M[0] = R[1].M[1] = 0.f;      // the sink counts once, in the first range
    auto load = [&](int s) {
      if (s < s1) U_ for (int i = 0; i < 2; i++) { const int j = tid + i * 256, row = j >> 3, to = (row * 8 + ((j ^ row) & 7)) * 16; const i64 from = ((i64)kv * a.Tn + s * 64) * 128 + j * 16; uint8_t* p = sm + s % ST * 16384 + to; cp16(p, a.K + from); cp16(p + 8192, a.V + from); }
      commit();
    };
    load(s0); load(s0 + 1);
    for (int s = s0; s < s1; ++s) {
      waitg<1>(); __syncthreads(); const uint8_t* p = sm + s % ST * 16384;
      if (s < tiles - 1) U_ for (int y = 0; y < 2; y++) run16(R[y], A[y], f[2 * y], f[2 * y + 1], p, p + 8192, [](int) { return 0.f; }, t4, sub_row, col_bit);
      else U_ for (int y = 0; y < 2; y++) run16(R[y], A[y], f[2 * y], f[2 * y + 1], p, p + 8192, [&](int x) { return x < last ? 0.f : -1e9f; }, t4, sub_row, col_bit);
      __syncthreads(); load(s + 2);
    }
    waitg<0>(); const i64 at = ((i64)piece * 8 + hh) * 32;
    U_ for (int r = 0; r < 4; ++r) {
      const i64 o = at + rl + r * 8; const Run& z = R[r / 2]; const int y = r % 2; const float one = 1.f / fmaxf(z.M[y], 1.f); if (!t4) { g.M[o] = z.U[y]; g.L[o] = z.M[y] / 255.f; }
      U_ for (int d = 0; d < 16; ++d) { const __half2 v = __floats2half2_rn((float)z.O[d][2 * y] * one, (float)z.O[d][2 * y + 1] * one); g.O[o * 64 + t4 * 16 + d] = *(const u32*)&v; }
    }
  }
}
// The ranges of a row added up in their order. One warp: one row.
extern "C" __global__ __launch_bounds__(256) void long_end(const __grid_constant__ Tables a, const __grid_constant__ Long g, const int* __restrict__ Perm, const float* __restrict__ Gate, const float* __restrict__ Vs, const float* __restrict__ Mu, uint16_t* __restrict__ Out) {
  const int all = blockIdx.x * 8 + threadIdx.x / 32, t = threadIdx.x % 32, h = all / (g.groups * 32), row = all % (g.groups * 32), kv = h / 8; const int R = Perm[((i64)h * a.n + a.nb) * 128 + row]; if (R < 0) return;
  auto at = [&](int ra) { return ((((i64)kv * g.groups + row / 32) * g.ranges + ra) * 8 + h % 8) * 32 + row % 32; };
  float m = -1e30f, l = 0, x[4] = {0, 0, 0, 0}; for (int ra = 0; ra < g.ranges; ra++) m = fmaxf(m, g.M[at(ra)]);
  for (int ra = 0; ra < g.ranges; ra++) { const i64 o = at(ra); const float f = ex2(g.M[o] - m) * g.L[o]; const u32* p = g.O + o * 64 + (t & 3) * 16 + (t >> 2) * 2; const float2 v = __half22float2(*(const __half2*)p), u = __half22float2(*(const __half2*)(p + 1)); l += f; x[0] += v.x * f; x[1] += u.x * f; x[2] += v.y * f; x[3] += u.y * f; }
  const float gate = 1.f / (1.f + __expf(-Gate[(i64)R * 64 + h])), inv = gate / l, near = gate * (1.f - ex2(a.Sink[h] * LOG2E - m) / l);
  U_ for (int i = 0; i < 4; i++) { const int e = t * 4 + i; Out[((i64)R * 64 + h) * 128 + e] = bf16(x[i] * inv * Vs[kv * 128 + e] + near * Mu[kv * 128 + e]); }
}
