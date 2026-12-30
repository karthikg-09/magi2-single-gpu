// Mamad-Attn: sorting. Used: project, dirs, spread, border, sides, move, tree2, leaves, means, means2.
// Attention where every block of 128 like queries computes its own list of single keys exactly. What the other keys add is taken
// from the mean query of each 16 queries ("leaf"), which sees every key. Passes: sorts (tree, assign, place, order), leaves,
// total, pick, exact. One warp owns 16 rows in all of them, so a leaf of exact and two blocks of leaves of pick stay inside a warp.
// Q [H, n*128, 128]; K, V [G, n*128, 128], the 16-byte pieces of row j in the order c ^ (j & 7); one scale per G for K, one per
// feature for V. nb: blocks of picture queries that are sorted; the blocks after them compute everything exactly.
#include <cstdint>
#include <cuda_fp16.h>
#define U_ _Pragma("unroll")
typedef uint32_t u32; typedef int64_t i64;
#define DEV static __device__ __forceinline__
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
DEV void ldm4t(u32* r, u32 p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(p));
}
DEV void cp16(u32 dst, const void* src) { asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src)); }
DEV void commit() { asm volatile("cp.async.commit_group;"); }
template <int N> DEV void waitg() { asm volatile("cp.async.wait_group %0;" :: "n"(N)); }
DEV u32 prmt(u32 a, u32 b, u32 c) { u32 y; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(y) : "r"(a), "r"(b), "r"(c)); return y; }
DEV float ex2(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
DEV float lg2(float x) { float y; asm("lg2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
template <class T> DEV T max4(T x) { x = max(x, __shfl_xor_sync(~0u, x, 1)); return max(x, __shfl_xor_sync(~0u, x, 2)); }
DEV float sum4(float x) { x += __shfl_xor_sync(~0u, x, 1); return x + __shfl_xor_sync(~0u, x, 2); }


constexpr int TILE = 128 * 128;
constexpr float LOG = 0.08838834764831845f * 1.4426950408889634f;       // scores in powers of two: q.k / sqrt(128) * log2(e)
DEV int piece(int id, int row) { return (row * 8 + ((id ^ row) & 7)) * 16; }    // where 16-byte piece (id & 7) of a row lies
DEV void rows2(u32 A[4][4], const u32* p, const u32* r, int q) {
  U_ for (int c = 0; c < 4; c++) { A[c][0] = p ? p[c * 8 + q] : 0; A[c][2] = p ? p[c * 8 + 4 + q] : 0; A[c][1] = r ? r[c * 8 + q] : 0; A[c][3] = r ? r[c * 8 + 4 + q] : 0; }
}
DEV void mult(int S[16][4], const u32 A[4][4], u32 ks, int c, int m8, int mt) {
  U_ for (int j = 0; j < 16; j += 2) {
    u32 B[4];
    ldm4(B, ks + (j + (mt >> 1)) * 1024 + ((c * 2 + (mt & 1)) ^ m8) * 16);
    mma_ss(S[j], A[c], B); mma_ss(S[j + 1], A[c], B + 2);
  }
}
// Running softmax of two rows: U is the exponent of the unit, M the summed weights, acc the summed values, both in 1/255 units.
struct Sum {
  float U0, U1, M0, M1; int acc[16][4];
  // SKIP: a tile whose weights are together below 2^c0 and 2^c1 for all rows of the warp only counts as weight, not with its values.
  template <bool SKIP = false> __device__ __forceinline__ void add(int S[16][4], float f0, float f1, u32 vs, int m8, int mt, float c0 = 0, float c1 = 0) {
    int m0 = S[0][0], m1 = S[0][2]; u32 P[4][4];
    U_ for (int j = 0; j < 16; j++) { m0 = max(m0, max(S[j][0], S[j][1])); m1 = max(m1, max(S[j][2], S[j][3])); }
    // The unit is the tile's largest weight, unless the sums would outgrow 31 bits.
    const float N0 = fmaxf((float)max4(m0) * f0, U0 + lg2(SKIP ? fmaxf(M0, 1e-30f) : M0) - 23.f), N1 = fmaxf((float)max4(m1) * f1, U1 + lg2(SKIP ? fmaxf(M1, 1e-30f) : M1) - 23.f);     // 1e-30: nothing summed yet and an empty tile
    const float r0 = ex2(U0 - N0), r1 = ex2(U1 - N1), magic = 12582912.f;
    float s0 = 0, s1 = 0;
    U_ for (int c = 0; c < 4; c++) U_ for (int z = 0; z < 2; z++) {
      u32 x[2][2];
      U_ for (int e = 0; e < 2; e++) {
        const int* C = S[4 * c + 2 * z + e];
        const float y0 = fmaf(ex2(fmaf((float)C[0], f0, -N0)), 255.f, magic), y1 = fmaf(ex2(fmaf((float)C[1], f0, -N0)), 255.f, magic);
        const float y2 = fmaf(ex2(fmaf((float)C[2], f1, -N1)), 255.f, magic), y3 = fmaf(ex2(fmaf((float)C[3], f1, -N1)), 255.f, magic);
        s0 += (y0 - magic) + (y1 - magic); s1 += (y2 - magic) + (y3 - magic);
        x[0][e] = prmt(__float_as_uint(y0), __float_as_uint(y1), 0x0040); x[1][e] = prmt(__float_as_uint(y2), __float_as_uint(y3), 0x0040);
      }
      P[c][2 * z] = prmt(x[0][0], x[0][1], 0x5410); P[c][2 * z + 1] = prmt(x[1][0], x[1][1], 0x5410);
    }
    if constexpr (SKIP) {
      s0 = sum4(s0); s1 = sum4(s1); const float w0 = ex2(N0 - U0), w1 = ex2(N1 - U1);
      if (__all_sync(~0u, s0 * w0 < c0 && s1 * w1 < c1)) { M0 = fmaf(s0, w0, M0); M1 = fmaf(s1, w1, M1); return; }
      M0 = fmaf(M0, r0, s0); M1 = fmaf(M1, r1, s1);
    } else { M0 = fmaf(M0, r0, sum4(s0)); M1 = fmaf(M1, r1, sum4(s1)); }
    U0 = N0; U1 = N1;
    U_ for (int j = 0; j < 16; j++) {
      acc[j][0] = __float2int_rn((float)acc[j][0] * r0); acc[j][1] = __float2int_rn((float)acc[j][1] * r0);
      acc[j][2] = __float2int_rn((float)acc[j][2] * r1); acc[j][3] = __float2int_rn((float)acc[j][3] * r1);
    }
    // Rows of V are keys: the transposing load gives pairs of features, a byte shuffle splits them into even and odd ones.
    U_ for (int c = 0; c < 4; c++) U_ for (int e = 0; e < 8; e++) {
      u32 B[4]; ldm4t(B, vs + (c * 4 + mt) * 1024 + (e ^ m8) * 16);
      const u32 E[2] = {prmt(B[0], B[1], 0x6420), prmt(B[2], B[3], 0x6420)}, O[2] = {prmt(B[0], B[1], 0x7531), prmt(B[2], B[3], 0x7531)};
      mma_us(acc[2 * e], P[c], E); mma_us(acc[2 * e + 1], P[c], O);
    }
  }
};

// ---- sorting the queries of a head into blocks of 128 and leaves of 16 ----
constexpr int DIM = 16, SAMPLE = 2048, CAP = 1024, ITS = 3;     // numbers per row, rows of the first cuts, rows of a tree (two fit on a processor), power iterations per cut
// Y [H, nb*128, DIM] half: q R / |q R|, the first DIM of 128 numbers. R8 [H, 128, 128]: columns of R as INT8 rows, packed like K.
extern "C" __global__ __launch_bounds__(256) void project(const int8_t* __restrict__ Q, const int8_t* __restrict__ R8, uint16_t* __restrict__ Y, int n, int nb) {
  extern __shared__ __align__(16) char smem[];
  const int h = blockIdx.x / nb, b = blockIdx.x % nb, id = threadIdx.x, w = id / 32, t = id % 32, tr = t / 4, q = t % 4, m8 = t % 8, mt = t / 8; const u32 m0_ = sm(smem);
  const i64 row = (i64)h * n * 128 + b * 128 + w * 16 + tr, out = (i64)h * nb * 128 + b * 128 + w * 16 + tr;
  u32 A[4][4]; rows2(A, (const u32*)(Q + row * 128), (const u32*)(Q + (row + 8) * 128), q);
  U_ for (int i = 0; i < 4; i++) { const int j = (id + i * 256) * 16; cp16(m0_ + j, R8 + (i64)h * TILE + j); }
  commit(); waitg<0>(); __syncthreads();
  int S[16][4]; U_ for (int j = 0; j < 16; j++) U_ for (int i = 0; i < 4; i++) S[j][i] = 0;
  U_ for (int c = 0; c < 4; c++) mult(S, A, m0_ + m8 * 128, c, m8, mt);
  U_ for (int y = 0; y < 2; y++) {
    float s = 1e-20f; U_ for (int j = 0; j < 16; j++) U_ for (int i = 0; i < 2; i++) s += (float)S[j][2 * y + i] * (float)S[j][2 * y + i];
    const float f = 1.f / sqrtf(sum4(s));
    U_ for (int j = 0; j < DIM / 8; j++) *(u32*)(Y + (out + y * 8) * DIM + j * 8 + 2 * q) = (u32)__half_as_ushort(__float2half_rn((float)S[j][2 * y] * f)) | (u32)__half_as_ushort(__float2half_rn((float)S[j][2 * y + 1] * f)) << 16;
  }
}

// A team is a whole block (ALL) or one warp. Rows of a node are dealt out in turn, so every result is the same on every run.
template <int N> struct Work { uint16_t y[N][DIM]; uint16_t ord[N], tmp[N]; u32 key[N]; float red[8][DIM], sum[DIM]; int part[8]; };
template <bool ALL> DEV void bar() { if (ALL) __syncthreads(); else __syncwarp(); }
template <bool ALL, int N> DEV void sumv(Work<N>& W, float* v) {
  const int w = threadIdx.x / 32, t = threadIdx.x % 32;
  U_ for (int i = 0; i < DIM; i++) U_ for (int e = 1; e < 32; e *= 2) v[i] += __shfl_xor_sync(~0u, v[i], e);
  if (ALL) {
    U_ for (int i = 0; i < DIM; i++) if (t == i) W.red[w][i] = v[i];
    __syncthreads();
    if (threadIdx.x < DIM) { float s = 0; U_ for (int k = 0; k < 8; k++) s += W.red[k][threadIdx.x]; W.sum[threadIdx.x] = s; }
    __syncthreads(); U_ for (int i = 0; i < DIM; i++) v[i] = W.sum[i]; __syncthreads();
  }
}
template <bool ALL, int N, class F> DEV int fold(Work<N>& W, int x, F f) {       // one value of the team
  U_ for (int e = 1; e < 32; e *= 2) x = f(x, __shfl_xor_sync(~0u, x, e));
  if (ALL) { if (threadIdx.x % 32 == 0) W.part[threadIdx.x / 32] = x; __syncthreads(); x = W.part[0]; U_ for (int k = 1; k < 8; k++) x = f(x, W.part[k]); __syncthreads(); }
  return x;
}
template <int N> DEV void get(const Work<N>& W, int row, float* d) { const u32* p = (const u32*)W.y[row]; U_ for (int i = 0; i < DIM / 2; i++) { const u32 x = p[i]; d[2 * i] = __half2float(__ushort_as_half((uint16_t)x)); d[2 * i + 1] = __half2float(__ushort_as_half((uint16_t)(x >> 16))); } }

// Cuts the rows at places a .. a+m-1 of the order along their main direction: the r lowest first. dir, limit: the cut, for other rows.
template <bool ALL, int N> __device__ __noinline__ float split(Work<N>& W, int a, int m, int r, float* dir, int its = ITS) {
  const int me = ALL ? threadIdx.x : threadIdx.x % 32, team = ALL ? 256 : 32; float mu[DIM], d[DIM], acc[DIM];
  U_ for (int i = 0; i < DIM; i++) mu[i] = 0;
  for (int k = me; k < m; k += team) { get(W, W.ord[a + k], d); U_ for (int i = 0; i < DIM; i++) mu[i] += d[i]; }
  sumv<ALL>(W, mu); U_ for (int i = 0; i < DIM; i++) mu[i] /= (float)m;
  int far = 0;                                                         // start from the row farthest from the mean
  for (int k = me; k < m; k += team) { get(W, W.ord[a + k], d); float s = 0; U_ for (int i = 0; i < DIM; i++) s += (d[i] - mu[i]) * (d[i] - mu[i]); far = max(far, (__float_as_int(s) & ~4095) | k); }
  far = fold<ALL>(W, far, [](int x, int y) { return max(x, y); }) & 4095;
  get(W, W.ord[a + (far < m ? far : 0)], dir); U_ for (int i = 0; i < DIM; i++) dir[i] -= mu[i];
  for (int it = 0; it < its; it++) {
    U_ for (int i = 0; i < DIM; i++) acc[i] = 0;
    for (int k = me; k < m; k += team) { get(W, W.ord[a + k], d); float s = 0; U_ for (int i = 0; i < DIM; i++) { d[i] -= mu[i]; s += d[i] * dir[i]; } U_ for (int i = 0; i < DIM; i++) acc[i] += s * d[i]; }
    sumv<ALL>(W, acc); float s = 1e-30f; U_ for (int i = 0; i < DIM; i++) s += acc[i] * acc[i];
    s = 1.f / sqrtf(s); U_ for (int i = 0; i < DIM; i++) dir[i] = acc[i] * s;
  }
  // 20 bits of position along the direction, 12 bits of place: no ties. Then the r-th smallest key by bisection. |y| = 1, so |w| <= 2.
  constexpr float UNIT = 262143.f; float c = 0; U_ for (int i = 0; i < DIM; i++) c += mu[i] * dir[i];
  for (int k = me; k < m; k += team) {
    get(W, W.ord[a + k], d); float s = -c; U_ for (int i = 0; i < DIM; i++) s += d[i] * dir[i];
    W.key[a + k] = (u32)max(0, min((1 << 20) - 1, __float2int_rd((s + 2.f) * UNIT))) << 12 | k;
  }
  bar<ALL>(); u32 lo = 0, hi = ~0u;
  while (lo < hi) {
    const u32 mid = lo + (hi - lo) / 2; int s = 0;
    for (int k = me; k < m; k += team) s += W.key[a + k] <= mid;
    if (fold<ALL>(W, s, [](int x, int y) { return x + y; }) >= r) hi = mid; else lo = mid + 1;
  }
  int left = 0, all = 0; for (int k = me; k < m; k += team) { left += W.key[a + k] <= lo; all++; }
  int x = left | all << 16, y = x;                                     // sums over the threads before me
  U_ for (int e = 1; e < 32; e *= 2) { const int z = __shfl_up_sync(~0u, y, e); if (threadIdx.x % 32 >= e) y += z; }
  if (ALL) { if (threadIdx.x % 32 == 31) W.part[threadIdx.x / 32] = y; __syncthreads(); for (int k = 0; k < (int)threadIdx.x / 32; k++) y += W.part[k]; __syncthreads(); }
  y -= x; int pl = a + (y & 0xffff), pr = a + r + (y >> 16) - (y & 0xffff);
  for (int k = me; k < m; k += team) { const uint16_t o = W.ord[a + k]; if (W.key[a + k] <= lo) W.tmp[pl++] = o; else W.tmp[pr++] = o; }
  bar<ALL>(); for (int k = me; k < m; k += team) W.ord[a + k] = W.tmp[a + k];
  bar<ALL>(); return c + (float)((lo >> 12) + 1) / UNIT - 2.f;           // y.dir at the border
}

// The first cuts of a head, from SAMPLE of its rows. Node [H, 2^levels - 1, DIM + 1], node j of level l at 2^l - 1 + j.
extern "C" __global__ __launch_bounds__(256) void top(const uint16_t* __restrict__ Y, float* __restrict__ Node, int V, int levels) {
  extern __shared__ __align__(16) char smem[]; Work<SAMPLE>& W = *(Work<SAMPLE>*)smem; const int h = blockIdx.x, id = threadIdx.x; float dir[DIM];
  for (int k = id; k < SAMPLE; k += 256) { const u32* p = (const u32*)(Y + ((i64)h * V + ((i64)k * V + V / 2) / SAMPLE) * DIM); U_ for (int i = 0; i < DIM / 2; i++) ((u32*)W.y[k])[i] = p[i]; W.ord[k] = k; }
  __syncthreads();
  for (int l = 0; l < levels; l++) for (int j = 0; j < 1 << l; j++) {
    const int m = SAMPLE >> l; const float c = split<true>(W, j * m, m, m / 2, dir); float* o = Node + ((i64)h * ((1 << levels) - 1) + (1 << l) - 1 + j) * (DIM + 1);
    if (id < DIM) { U_ for (int i = 0; i < DIM; i++) if (id == i) o[i] = dir[i]; } else if (id == DIM) o[DIM] = c;
  }
}

// Which node a row ends in, Id [H, V], and how many of each in every 512 rows: Cnt [H, 2^levels, chunks]. V is a multiple of 128.
extern "C" __global__ __launch_bounds__(256) void assign(const uint16_t* __restrict__ Y, const float* __restrict__ Node, uint8_t* __restrict__ Id, int* __restrict__ Cnt, int V, int levels) {
  extern __shared__ __align__(16) char smem[]; const int chunks = (V + 511) / 512, h = blockIdx.x / chunks, c = blockIdx.x % chunks, id = threadIdx.x, inner = ((1 << levels) - 1) * (DIM + 1);
  float* N = (float*)smem; int* H = (int*)(N + inner);
  for (int k = id; k < inner; k += 256) N[k] = Node[(i64)h * inner + k];
  if (id < 1 << levels) H[id] = 0;
  __syncthreads();
  for (int r = c * 512 + id; r < min(V, c * 512 + 512); r += 256) {
    float y[DIM]; const u32* p = (const u32*)(Y + ((i64)h * V + r) * DIM); int j = 0;
    U_ for (int i = 0; i < DIM / 2; i++) { const u32 x = p[i]; y[2 * i] = __half2float(__ushort_as_half((uint16_t)x)); y[2 * i + 1] = __half2float(__ushort_as_half((uint16_t)(x >> 16))); }
    for (int l = 0; l < levels; l++) { const float* o = N + ((1 << l) - 1 + j) * (DIM + 1); float s = -o[DIM]; U_ for (int i = 0; i < DIM; i++) s += y[i] * o[i]; j = 2 * j + (s > 0); }
    Id[(i64)h * V + r] = j; atomicAdd(H + j, 1);
  }
  __syncthreads(); if (id < 1 << levels) Cnt[((i64)h * (1 << levels) + id) * chunks + c] = H[id];
}

// Rows by node, first come first. Start [H, 2^levels, chunks]: places taken before. Ord [H, V].
extern "C" __global__ __launch_bounds__(256) void place(const uint8_t* __restrict__ Id, const int* __restrict__ Start, int* __restrict__ Ord, int V, int levels) {
  extern __shared__ __align__(16) char smem[]; uint8_t* S = (uint8_t*)smem; const int chunks = (V + 511) / 512, h = blockIdx.x / chunks, c = blockIdx.x % chunks, id = threadIdx.x, m = min(512, V - c * 512);
  if (id < 128 && id * 4 < m) ((u32*)S)[id] = *(const u32*)(Id + (i64)h * V + c * 512 + id * 4);
  __syncthreads();
  for (int r = id; r < m; r += 256) { const int j = S[r]; int k = 0; for (int i = 0; i < r; i++) k += S[i] == j; Ord[(i64)h * V + Start[((i64)h * (1 << levels) + j) * chunks + c] + k] = c * 512 + r; }
}

// A tree in every node: Ord in place becomes blocks of 128 like rows made of leaves of 16. Cut [H, nodes + 1]: borders, multiples of 128.
extern "C" __global__ __launch_bounds__(256) void tree(const uint16_t* __restrict__ Y, const int* __restrict__ Cut, int* __restrict__ Ord, int V, int nodes) {
  extern __shared__ __align__(16) char smem[]; Work<CAP>& W = *(Work<CAP>*)smem; const int h = blockIdx.x / nodes, p = blockIdx.x % nodes, id = threadIdx.x, w = id / 32; float dir[DIM];
  const int from = Cut[h * (nodes + 1) + p], to = Cut[h * (nodes + 1) + p + 1]; int name[CAP / 256];
  for (int a = from; a < to; a += CAP) {
    const int m = min(CAP, to - a), blocks = m / 128;
    for (int k = id, i = 0; k < m; k += 256, i++) { const int r = Ord[(i64)h * V + a + k]; name[i] = r; const u32* s = (const u32*)(Y + ((i64)h * V + r) * DIM); U_ for (int e = 0; e < DIM / 2; e++) ((u32*)W.y[k])[e] = s[e]; W.ord[k] = k; }
    __syncthreads();
    for (u32 cuts = 1u | 1u << blocks, again = 1; again;) {
      again = 0; u32 next = cuts;
      for (int x = 0; x < blocks;) { int e = x + 1; while (!(cuts >> e & 1)) e++; if (e - x > 1) { const int c = (e - x) / 2; split<true>(W, x * 128, (e - x) * 128, c * 128, dir); next |= 1u << (x + c); again |= e - x > 2; } x = e; }
      cuts = next;
    }
    for (int b = w; b < blocks; b += 8) for (int s = 128; s > 16; s /= 2) for (int x = 0; x < 128; x += s) split<false>(W, b * 128 + x, s, s / 2, dir);
    __syncthreads();
    // Back to the rows' own numbers. key serves as the table of names.
    for (int k = id, i = 0; k < m; k += 256, i++) W.key[k] = name[i];
    __syncthreads();
    for (int k = id; k < m; k += 256) Ord[(i64)h * V + a + k] = W.key[W.ord[k]];
    __syncthreads();
  }
}

// The same in two stages, so that every cut rests on enough samples and every node fits into tree2: Cut [H, parts + 1] are the borders of the parts made so far, Ord [H, V] their rows (0: rows as they come).
// Node [H, parts, 2^levels - 1, DIM + 1].
extern "C" __global__ __launch_bounds__(256) void top2(const uint16_t* __restrict__ Y, const int* __restrict__ Ord, const int* __restrict__ Cut, float* __restrict__ Node, int V, int parts, int levels, int its) {
  extern __shared__ __align__(16) char smem[]; Work<SAMPLE>& W = *(Work<SAMPLE>*)smem; const int h = blockIdx.x / parts, p = blockIdx.x % parts, id = threadIdx.x, inner = (1 << levels) - 1; float dir[DIM];
  const int from = Cut[h * (parts + 1) + p], size = Cut[h * (parts + 1) + p + 1] - from, S = min(SAMPLE, size) >> (levels + 1) << (levels + 1); float* out = Node + (i64)(h * parts + p) * inner * (DIM + 1);
  if (!S) { for (int k = id; k < inner * (DIM + 1); k += 256) out[k] = 0; return; }
  for (int k = id; k < S; k += 256) {
    const int a = from + (int)(((i64)k * size + size / 2) / S), row = Ord ? Ord[(i64)h * V + a] : a;
    const u32* q = (const u32*)(Y + ((i64)h * V + row) * DIM); U_ for (int i = 0; i < DIM / 2; i++) ((u32*)W.y[k])[i] = q[i]; W.ord[k] = k;
  }
  __syncthreads();
  for (int l = 0; l < levels; l++) for (int j = 0; j < 1 << l; j++) {
    const int m = S >> l; const float c = split<true>(W, j * m, m, m / 2, dir, its); float* o = out + ((1 << l) - 1 + j) * (DIM + 1);
    if (id < DIM) { U_ for (int i = 0; i < DIM; i++) if (id == i) o[i] = dir[i]; } else if (id == DIM) o[DIM] = c;
  }
}
// Id [H, V] by PLACE in Ord: part * 2^levels + node. Cnt [H, parts * 2^levels, chunks of 512 places].
extern "C" __global__ __launch_bounds__(256) void assign2(const uint16_t* __restrict__ Y, const int* __restrict__ Ord, const int* __restrict__ Cut, const float* __restrict__ Node, uint16_t* __restrict__ Id, int* __restrict__ Cnt, int V, int parts, int levels) {
  extern __shared__ __align__(16) char smem[]; const int chunks = (V + 511) / 512, h = blockIdx.x / chunks, c = blockIdx.x % chunks, id = threadIdx.x, inner = ((1 << levels) - 1) * (DIM + 1), nodes = parts << levels;
  float* N = (float*)smem; int *H = (int*)(N + inner * parts), *B = H + nodes;
  for (int k = id; k < inner * parts; k += 256) N[k] = Node[(i64)h * inner * parts + k];
  for (int k = id; k < nodes; k += 256) H[k] = 0;
  for (int k = id; k <= parts; k += 256) B[k] = Cut[h * (parts + 1) + k];
  __syncthreads();
  for (int r = c * 512 + id; r < min(V, c * 512 + 512); r += 256) {
    int p = 0; while (p + 1 < parts && B[p + 1] <= r) p++;
    const int row = Ord ? Ord[(i64)h * V + r] : r; float y[DIM]; const u32* q = (const u32*)(Y + ((i64)h * V + row) * DIM); int j = 0;
    U_ for (int i = 0; i < DIM / 2; i++) { const u32 x = q[i]; y[2 * i] = __half2float(__ushort_as_half((uint16_t)x)); y[2 * i + 1] = __half2float(__ushort_as_half((uint16_t)(x >> 16))); }
    for (int l = 0; l < levels; l++) { const float* o = N + p * inner + ((1 << l) - 1 + j) * (DIM + 1); float s = -o[DIM]; U_ for (int i = 0; i < DIM; i++) s += y[i] * o[i]; j = 2 * j + (s > 0); }
    j += p << levels; Id[(i64)h * V + r] = j; atomicAdd(H + j, 1);
  }
  __syncthreads(); for (int k = id; k < nodes; k += 256) Cnt[((i64)h * nodes + k) * chunks + c] = H[k];
}
extern "C" __global__ __launch_bounds__(256) void place2(const uint16_t* __restrict__ Id, const int* __restrict__ Start, const int* __restrict__ Old, int* __restrict__ Ord, int V, int nodes) {
  extern __shared__ __align__(16) char smem[]; uint16_t* S = (uint16_t*)smem; const int chunks = (V + 511) / 512, h = blockIdx.x / chunks, c = blockIdx.x % chunks, id = threadIdx.x, m = min(512, V - c * 512);
  if (id * 2 < m) ((u32*)S)[id] = *(const u32*)(Id + (i64)h * V + c * 512 + id * 2);
  __syncthreads();
  for (int r = id; r < m; r += 256) { const int j = S[r], a = c * 512 + r; int k = 0; for (int i = 0; i < r; i++) k += S[i] == j; Ord[(i64)h * V + Start[((i64)h * nodes + j) * chunks + c] + k] = Old ? Old[(i64)h * V + a] : a; }
}
extern "C" __global__ __launch_bounds__(256) void tree2(const uint16_t* __restrict__ Y, const int* __restrict__ Cut, int* __restrict__ Ord, int V, int nodes, int its) {
  extern __shared__ __align__(16) char smem[]; Work<CAP>& W = *(Work<CAP>*)smem; const int h = blockIdx.x / nodes, p = blockIdx.x % nodes, id = threadIdx.x, w = id / 32; float dir[DIM];
  const int from = Cut[h * (nodes + 1) + p], to = Cut[h * (nodes + 1) + p + 1]; int name[CAP / 256];
  for (int a = from; a < to; a += CAP) {
    const int m = min(CAP, to - a), blocks = m / 128;
    for (int k = id, i = 0; k < m; k += 256, i++) { const int r = Ord[(i64)h * V + a + k]; name[i] = r; const u32* s = (const u32*)(Y + ((i64)h * V + r) * DIM); U_ for (int e = 0; e < DIM / 2; e++) ((u32*)W.y[k])[e] = s[e]; W.ord[k] = k; }
    __syncthreads();
    for (u32 cuts = 1u | 1u << blocks, again = 1; again;) {
      again = 0; u32 next = cuts;
      for (int x = 0; x < blocks;) { int e = x + 1; while (!(cuts >> e & 1)) e++; if (e - x > 1) { const int c = (e - x) / 2; split<true>(W, x * 128, (e - x) * 128, c * 128, dir, its); next |= 1u << (x + c); again |= e - x > 2; } x = e; }
      cuts = next;
    }
    for (int b = w; b < blocks; b += 8) for (int s = 128; s > 16; s /= 2) for (int x = 0; x < 128; x += s) split<false>(W, b * 128 + x, s, s / 2, dir, its);
    __syncthreads();
    for (int k = id, i = 0; k < m; k += 256, i++) W.key[k] = name[i];
    __syncthreads();
    for (int k = id; k < m; k += 256) Ord[(i64)h * V + a + k] = W.key[W.ord[k]];
    __syncthreads();
  }
}

// ---- one level of the careful sorting: every node is cut in two along its own main direction, with exactly a multiple of 128 rows on the left ----
// Rows lie by node: Ord [H, V], borders Cut [parts + 1], the same for all heads. dirs: Dir [H, parts, DIM + 1] direction and mean . direction, from SAMPLE rows of a node.
extern "C" __global__ __launch_bounds__(256) void dirs(const uint16_t* __restrict__ Y, const int* __restrict__ Ord, const int* __restrict__ Cut, float* __restrict__ Dir, int V, int parts, int its) {
  extern __shared__ __align__(16) char smem[]; Work<SAMPLE>& W = *(Work<SAMPLE>*)smem; const int h = blockIdx.x / parts, p = blockIdx.x % parts, id = threadIdx.x; float dir[DIM];
  const int from = Cut[p], size = Cut[p + 1] - from, S = min(SAMPLE, size);
  for (int k = id; k < S; k += 256) { const u32* q = (const u32*)(Y + ((i64)h * V + Ord[(i64)h * V + from + (int)(((i64)k * size + size / 2) / S)]) * DIM); U_ for (int i = 0; i < DIM / 2; i++) ((u32*)W.y[k])[i] = q[i]; W.ord[k] = k; }
  __syncthreads(); const float c = split<true>(W, 0, S, S / 2, dir, its); float* o = Dir + (i64)(h * parts + p) * (DIM + 1);
  if (id < DIM) { U_ for (int i = 0; i < DIM; i++) if (id == i) o[i] = dir[i]; } else if (id == DIM) o[DIM] = c;
}
// Pos [H, V] by place: 16 bits, how far right of the sampled median the row lies (32768: on it). Hist [H, parts, 65536 >> 6] of the upper 10 bits.
constexpr int BIN = 1024;
DEV float along(const uint16_t* Y, i64 row, const float* o) { const u32* q = (const u32*)(Y + row * DIM); float s = -o[DIM]; U_ for (int i = 0; i < DIM / 2; i++) { const u32 x = q[i]; s += __half2float(__ushort_as_half((uint16_t)x)) * o[2 * i] + __half2float(__ushort_as_half((uint16_t)(x >> 16))) * o[2 * i + 1]; } return s; }
extern "C" __global__ __launch_bounds__(256) void spread(const uint16_t* __restrict__ Y, const int* __restrict__ Ord, const int* __restrict__ Cut, const float* __restrict__ Dir, uint16_t* __restrict__ Pos, int* __restrict__ Hist, int V, int parts) {
  extern __shared__ __align__(16) char smem[]; int* H = (int*)smem; const int per = 4096, chunks = (V + per - 1) / per, h = blockIdx.x / chunks, c = blockIdx.x % chunks, id = threadIdx.x; int p = 0; const int lo = c * per, hi = min(V, lo + per);
  while (p + 1 < parts && Cut[p + 1] <= lo) p++;
  for (int a = lo; a < hi; p++) {                    // usually one node, at a border two
    const int e = min(hi, Cut[p + 1]); float o[DIM + 1]; U_ for (int i = 0; i <= DIM; i++) o[i] = Dir[(i64)(h * parts + p) * (DIM + 1) + i];
    for (int k = id; k < BIN; k += 256) H[k] = 0;
    __syncthreads();
    for (int r = a + id; r < e; r += 256) { const int x = max(0, min(65535, 32768 + __float2int_rd(along(Y, (i64)h * V + Ord[(i64)h * V + r], o) * 32767.f))); Pos[(i64)h * V + r] = x; atomicAdd(H + (x >> 6), 1); }
    __syncthreads(); for (int k = id; k < BIN; k += 256) if (H[k]) atomicAdd(Hist + ((i64)h * parts + p) * BIN + k, H[k]);
    __syncthreads(); a = e;
  }
}
// Lim [H, parts, 2]: bin in which the border falls, rows of that bin that go left. Side by rank: bins below go left; in the border's bin the first Lim[1] rows (in order of place) go left.
extern "C" __global__ __launch_bounds__(256) void border(const int* __restrict__ Hist, const int* __restrict__ Cut, const int* __restrict__ Mid, int* __restrict__ Lim, int parts) {
  extern __shared__ __align__(16) char smem[]; int* H = (int*)smem; const int h = blockIdx.x / parts, p = blockIdx.x % parts, id = threadIdx.x, want = Mid[p] - Cut[p];
  for (int k = id; k < BIN; k += 256) H[k] = Hist[((i64)h * parts + p) * BIN + k];
  __syncthreads(); if (id) return;
  int sum = 0, k = 0; while (k < BIN - 1 && sum + H[k] < want) sum += H[k++];
  Lim[(h * parts + p) * 2] = k; Lim[(h * parts + p) * 2 + 1] = want - sum;
}
// Cnt [H, chunks, 2]: for each 128 places (never of two nodes) the rows left of the border's bin and those in it. A warp takes 128 places.
DEV int node_of(const int* Cut, int parts, int at) { int a = 0, b = parts; while (b - a > 1) { const int m = (a + b) / 2; if (Cut[m] <= at) a = m; else b = m; } return a; }
extern "C" __global__ __launch_bounds__(256) void sides(const uint16_t* __restrict__ Pos, const int* __restrict__ Cut, const int* __restrict__ Lim, int* __restrict__ Cnt, int V, int parts, int heads) {
  const int chunks = V / 128, x = blockIdx.x * 8 + threadIdx.x / 32, t = threadIdx.x % 32, h = x / chunks, c = x % chunks; if (h >= heads) return;
  const int b = Lim[(h * parts + node_of(Cut, parts, c * 128)) * 2]; int less = 0, same = 0;
  U_ for (int r = 0; r < 4; r++) { const int v = Pos[(i64)h * V + c * 128 + r * 32 + t] >> 6; less += __popc(__ballot_sync(~0u, v < b)); same += __popc(__ballot_sync(~0u, v == b)); }
  if (!t) { Cnt[(i64)x * 2] = less; Cnt[(i64)x * 2 + 1] = same; }
}
// Sum [H, chunks + 1, 2]: running sums of Cnt over the head. New [H, V]: the rows after the cut, in each half in the order they had.
extern "C" __global__ __launch_bounds__(256) void move(const uint16_t* __restrict__ Pos, const int* __restrict__ Ord, const int* __restrict__ Cut, const int* __restrict__ Mid, const int* __restrict__ Lim, const int* __restrict__ Sum, int* __restrict__ New, int V, int parts, int heads) {
  const int chunks = V / 128, x = blockIdx.x * 8 + threadIdx.x / 32, t = threadIdx.x % 32, h = x / chunks, c = x % chunks; if (h >= heads) return;
  const int p = node_of(Cut, parts, c * 128), b = Lim[(h * parts + p) * 2], room = Lim[(h * parts + p) * 2 + 1], *s = Sum + (i64)h * (chunks + 1) * 2, a = Cut[p] / 128; int less = s[c * 2] - s[a * 2], same = s[c * 2 + 1] - s[a * 2 + 1];
  const u32 before = (1u << t) - 1;
  U_ for (int r = 0; r < 4; r++) {
    const int at = c * 128 + r * 32 + t, v = Pos[(i64)h * V + at] >> 6; const u32 l = __ballot_sync(~0u, v < b), e = __ballot_sync(~0u, v == b);
    const int nl = less + __popc(l & before), ne = same + __popc(e & before), left = nl + min(ne, room); const bool go = v < b || (v == b && ne < room);
    New[(i64)h * V + (go ? Cut[p] + left : Mid[p] + at - Cut[p] - left)] = Ord[(i64)h * V + at]; less += __popc(l); same += __popc(e);
  }
}

// Mean queries: A [H, na128, 128] INT8 with one scale per row, rows from na on are zero. Perm [H, n*128]. G2 [H, na]: mean of the
// squared gates sigmoid(Gate [T, H]) of the leaf.
extern "C" __global__ __launch_bounds__(256) void leaves(const int8_t* __restrict__ Q, const float* __restrict__ SQ, const int* __restrict__ Perm, u32* __restrict__ A,
                                  float* __restrict__ SA, const float* __restrict__ Gate, float* __restrict__ G2, int n, int na, int na128, int H) {
  const int bl = na128 / 128, h = blockIdx.x / bl, b = blockIdx.x % bl, w = threadIdx.x / 32, t = threadIdx.x % 32;
  for (int i = w; i < 128; i += 8) {
    const int r = b * 128 + i; float x[4] = {0, 0, 0, 0}, m = 1e-30f;
    if (r < na) U_ for (int j = 0; j < 16; j++) {
      const i64 row = (i64)h * n * 128 + Perm[((i64)h * n * 8 + r) * 16 + j]; const float s = SQ[row] / 16.f; const u32 v = *(const u32*)(Q + row * 128 + t * 4);
      U_ for (int k = 0; k < 4; k++) x[k] += (float)(int8_t)(v >> (8 * k)) * s;
    }
    U_ for (int k = 0; k < 4; k++) m = fmaxf(m, fabsf(x[k]));
    m = max4(m); U_ for (int k = 4; k < 32; k *= 2) m = fmaxf(m, __shfl_xor_sync(~0u, m, k));
    if (r < na) {
      float g = 0; if (t < 16) { g = 1.f / (1.f + __expf(-Gate[(i64)Perm[((i64)h * n * 8 + r) * 16 + t] * H + h])); g *= g / 16.f; }
      g = sum4(g); U_ for (int k = 4; k < 32; k *= 2) g += __shfl_xor_sync(~0u, g, k);
      if (!t) G2[(i64)h * na + r] = g;
    }
    const float s = m / 127.f; u32 v = 0;
    U_ for (int k = 0; k < 4; k++) v |= (u32)(__float2int_rn(x[k] / s) & 255) << (8 * k);
    const i64 o = (i64)h * na128 + r; A[o * 32 + t] = v; if (!t) SA[o] = s;
  }
}

// log2 of the sum of all weights, sink included, for every row of A: Z [H, na128].
extern "C" __global__ __launch_bounds__(256) void total(const int8_t* __restrict__ Aq, const float* __restrict__ SA, const int8_t* __restrict__ K, const float* __restrict__ SK,
                                  const float* __restrict__ Sink, float* __restrict__ Z, int T, int n, int na128, int per) {
  extern __shared__ __align__(16) char smem[];
  const int bl = na128 / 128, h = blockIdx.x / bl, g = h / per, id = threadIdx.x, w = id / 32, t = id % 32, tr = t / 4, q = t % 4, m8 = t % 8, mt = t / 8;
  const i64 row = (i64)h * na128 + blockIdx.x % bl * 128 + w * 16 + tr; const u32 m0_ = sm(smem);
  u32 A[4][4]; rows2(A, (const u32*)(Aq + row * 128), (const u32*)(Aq + (row + 8) * 128), q);
  const float f0 = SA[row] * SK[g] * LOG, f1 = SA[row + 8] * SK[g] * LOG;
  float U0 = Sink[h] * 1.4426950408889634f, U1 = U0, M0 = 1.f, M1 = 1.f;
  const int8_t* kt = K + (i64)g * n * TILE;
  auto load = [&](int s, int c) { if (s < n) { int j = (id + c * 256) * 16; cp16(m0_ + (s % 2) * TILE + j, kt + (i64)s * TILE + j); } };
  U_ for (int c = 0; c < 4; c++) load(0, c);
  commit();
  for (int s = 0; s < n; s++) {
    waitg<0>(); __syncthreads();
    int S[16][4]; U_ for (int j = 0; j < 16; j++) U_ for (int i = 0; i < 4; i++) S[j][i] = 0;
    U_ for (int c = 0; c < 4; c++) { mult(S, A, m0_ + (s % 2) * TILE + m8 * 128, c, m8, mt); load(s + 1, c); }
    commit();
    if (s == n - 1) { const int valid = T - s * 128; U_ for (int j = 0; j < 16; j++) U_ for (int i = 0; i < 4; i++) if (j * 8 + 2 * q + (i & 1) >= valid) S[j][i] = -(1 << 30); }
    int a = S[0][0], b = S[0][2]; U_ for (int j = 0; j < 16; j++) { a = max(a, max(S[j][0], S[j][1])); b = max(b, max(S[j][2], S[j][3])); }
    const float N0 = fmaxf((float)max4(a) * f0, U0), N1 = fmaxf((float)max4(b) * f1, U1); float s0 = 0, s1 = 0;
    U_ for (int j = 0; j < 16; j++) { U_ for (int i = 0; i < 2; i++) { s0 += ex2(fmaf((float)S[j][i], f0, -N0)); s1 += ex2(fmaf((float)S[j][2 + i], f1, -N1)); } }
    M0 = fmaf(M0, ex2(U0 - N0), sum4(s0)); M1 = fmaf(M1, ex2(U1 - N1), sum4(s1)); U0 = N0; U1 = N1;
  }
  if (!q) { Z[row] = U0 + lg2(M0); Z[row + 8] = U1 + lg2(M1); }
}

// Mean query of every block, from its 8 leaves: B [H, nb128, 128] INT8, one scale per row, rows from nb on are zero.
extern "C" __global__ __launch_bounds__(256) void means(const int8_t* __restrict__ A, const float* __restrict__ SA, u32* __restrict__ B, float* __restrict__ SB, int nb, int na128, int nb128) {
  const int bl = nb128 / 128, h = blockIdx.x / bl, b = blockIdx.x % bl, w = threadIdx.x / 32, t = threadIdx.x % 32;
  for (int i = w; i < 128; i += 8) {
    const int r = b * 128 + i; float x[4] = {0, 0, 0, 0}, m = 1e-30f;
    if (r < nb) U_ for (int j = 0; j < 8; j++) {
      const i64 row = (i64)h * na128 + r * 8 + j; const float s = SA[row] / 8.f; const u32 v = *(const u32*)(A + row * 128 + t * 4);
      U_ for (int k = 0; k < 4; k++) x[k] += (float)(int8_t)(v >> (8 * k)) * s;
    }
    U_ for (int k = 0; k < 4; k++) m = fmaxf(m, fabsf(x[k]));
    m = max4(m); U_ for (int k = 4; k < 32; k *= 2) m = fmaxf(m, __shfl_xor_sync(~0u, m, k));
    const float s = m / 127.f; u32 v = 0;
    U_ for (int k = 0; k < 4; k++) v |= (u32)(__float2int_rn(x[k] / s) & 255) << (8 * k);
    const i64 o = (i64)h * nb128 + r; B[o * 32 + t] = v; if (!t) SB[o] = s;
  }
}
// The same for the parts of 32, from 2 leaves each.
extern "C" __global__ __launch_bounds__(256) void means2(const int8_t* __restrict__ A, const float* __restrict__ SA, u32* __restrict__ B, float* __restrict__ SB, int nb, int na128, int nb128) {
  const int bl = nb128 / 128, h = blockIdx.x / bl, b = blockIdx.x % bl, w = threadIdx.x / 32, t = threadIdx.x % 32;
  for (int i = w; i < 128; i += 8) {
    const int r = b * 128 + i; float x[4] = {0, 0, 0, 0}, m = 1e-30f;
    if (r < nb) U_ for (int j = 0; j < 2; j++) {
      const i64 row = (i64)h * na128 + r * 2 + j; const float s = SA[row] / 2.f; const u32 v = *(const u32*)(A + row * 128 + t * 4);
      U_ for (int k = 0; k < 4; k++) x[k] += (float)(int8_t)(v >> (8 * k)) * s;
    }
    U_ for (int k = 0; k < 4; k++) m = fmaxf(m, fabsf(x[k]));
    m = max4(m); U_ for (int k = 4; k < 32; k *= 2) m = fmaxf(m, __shfl_xor_sync(~0u, m, k));
    const float s = m / 127.f; u32 v = 0;
    U_ for (int k = 0; k < 4; k++) v |= (u32)(__float2int_rn(x[k] / s) & 255) << (8 * k);
    const i64 o = (i64)h * nb128 + r; B[o * 32 + t] = v; if (!t) SB[o] = s;
  }
}

// The same for less: log2 Z of a leaf = that of its block over all keys (Zb) + leaf minus block over a sample of the keys (Zs, Zc).
// KS [G, ns*128, 128]: nv tiles of picture keys that stand for 2^bias keys each, then all sound and text keys, TS keys in all.
// Blocks of the grid: first the block means over all keys (they take longest), then the block means and the leaves over the sample.
extern "C" __global__ __launch_bounds__(256) void guess(const int8_t* __restrict__ Aq, const float* __restrict__ SA, const int8_t* __restrict__ Bq, const float* __restrict__ SB, const int8_t* __restrict__ K, const int8_t* __restrict__ KS,
                                  const float* __restrict__ SK, const float* __restrict__ Sink, float* __restrict__ Zb, float* __restrict__ Zc, float* __restrict__ Zs, int T, int n, int TS, int ns, int nv, float bias, int na128, int nb128, int H, int per) {
  extern __shared__ __align__(16) char smem[];
  const int bb = nb128 / 128, ba = na128 / 128, x = blockIdx.x, part = x < H * bb ? 0 : x < 2 * H * bb ? 1 : 2, y = part == 2 ? x - 2 * H * bb : x - part * H * bb, bl = part == 2 ? ba : bb;
  const int h = y / bl, g = h / per, id = threadIdx.x, w = id / 32, t = id % 32, tr = t / 4, q = t % 4, m8 = t % 8, mt = t / 8, tiles = part ? ns : n, keys = part ? TS : T;
  const i64 row = (i64)h * bl * 128 + y % bl * 128 + w * 16 + tr; const u32 m0_ = sm(smem); const int8_t* P = part == 2 ? Aq : Bq; const float* SP = part == 2 ? SA : SB;
  u32 A[4][4]; rows2(A, (const u32*)(P + row * 128), (const u32*)(P + (row + 8) * 128), q);
  const float f0 = SP[row] * SK[g] * LOG, f1 = SP[row + 8] * SK[g] * LOG;
  float U0 = Sink[h] * 1.4426950408889634f, U1 = U0, M0 = 1.f, M1 = 1.f;
  const int8_t* kt = part ? KS + (i64)g * ns * TILE : K + (i64)g * n * TILE;
  auto load = [&](int s, int c) { if (s < tiles) { int j = (id + c * 256) * 16; cp16(m0_ + (s % 2) * TILE + j, kt + (i64)s * TILE + j); } };
  U_ for (int c = 0; c < 4; c++) load(0, c);
  commit();
  for (int s = 0; s < tiles; s++) {
    waitg<0>(); __syncthreads();
    int S[16][4]; U_ for (int j = 0; j < 16; j++) U_ for (int i = 0; i < 4; i++) S[j][i] = 0;
    U_ for (int c = 0; c < 4; c++) { mult(S, A, m0_ + (s % 2) * TILE + m8 * 128, c, m8, mt); load(s + 1, c); }
    commit();
    if (s == tiles - 1) { const int valid = keys - s * 128; U_ for (int j = 0; j < 16; j++) U_ for (int i = 0; i < 4; i++) if (j * 8 + 2 * q + (i & 1) >= valid) S[j][i] = -(1 << 30); }
    int a = S[0][0], b = S[0][2]; U_ for (int j = 0; j < 16; j++) { a = max(a, max(S[j][0], S[j][1])); b = max(b, max(S[j][2], S[j][3])); }
    const float more = part && s < nv ? bias : 0.f, N0 = fmaxf(fmaf((float)max4(a), f0, more), U0), N1 = fmaxf(fmaf((float)max4(b), f1, more), U1); float s0 = 0, s1 = 0;
    U_ for (int j = 0; j < 16; j++) { U_ for (int i = 0; i < 2; i++) { s0 += ex2(fmaf((float)S[j][i], f0, more - N0)); s1 += ex2(fmaf((float)S[j][2 + i], f1, more - N1)); } }
    M0 = fmaf(M0, ex2(U0 - N0), sum4(s0)); M1 = fmaf(M1, ex2(U1 - N1), sum4(s1)); U0 = N0; U1 = N1;
  }
  float* Z = part == 2 ? Zs : part ? Zc : Zb;
  if (!q) { Z[row] = U0 + lg2(M0); Z[row + 8] = U1 + lg2(M1); }
}

// Which keys a block computes exactly: weight of the key for one of its 8 mean queries * size of its value * gate > threshold.
// Limit [H, blocks]: log2(threshold / gate). Size [H, n*128]: log2 of |v W|, +inf for keys that are always exact, -inf past the end.
// Lists grow in chunks of 512 keys from one pool of `room` chunks (Next: the first free one): chunk i of block b of head h is number
// Chunk[(h * nb + b) * wide + i]; Count [H, n]. When the pool is empty, the keys go with the rest. The first chunks of the pool
// hold all keys in order: the list of the blocks that are not sorted.
// The rest: RU, RM [H, na128] and RN [H, na128, 128] = unit, summed weights, summed INT8 values of all keys not chosen.
template <typename I> DEV void pick_(const int8_t* Aq, const float* SA, const int8_t* K, const float* SK, const int8_t* V, const float* Z, const float* Limit, const float* Size, int* Next,
                                     int* Chunk, I* List, int* Count, float* RU, float* RM, float* RN, int T, int n, int nb, int na128, int per, int wide, int room, float eps) {
  extern __shared__ __align__(16) char smem[];
  const int bl = na128 / 128, h = blockIdx.x / bl, g = h / per, id = threadIdx.x, w = id / 32, t = id % 32, tr = t / 4, q = t % 4, m8 = t % 8, mt = t / 8;
  const int r = blockIdx.x % bl * 128 + w * 16 + tr, grp[2] = {(r - tr) / 8, (r - tr) / 8 + 1}; const i64 row = (i64)h * na128 + r; const u32 m0_ = sm(smem);
  u32 A[4][4]; rows2(A, (const u32*)(Aq + row * 128), (const u32*)(Aq + (row + 8) * 128), q);
  const float f0 = SA[row] * SK[g] * LOG, f1 = SA[row + 8] * SK[g] * LOG;
  const float l0 = grp[0] < nb ? Limit[(i64)h * nb + grp[0]] + Z[row] : 0, l1 = grp[1] < nb ? Limit[(i64)h * nb + grp[1]] + Z[row + 8] : 0;
  Sum a; a.U0 = Z[row] - 12.f; a.U1 = Z[row + 8] - 12.f; a.M0 = a.M1 = 0; U_ for (int j = 0; j < 16; j++) U_ for (int i = 0; i < 4; i++) a.acc[j][i] = 0;
  const int8_t *kt = K + (i64)g * n * TILE, *vt = V + (i64)g * n * TILE; const float* size = Size + (i64)h * n * 128;
  int cnt[2] = {0, 0}, now[2] = {0, 0}, have[2] = {0, 0};
  auto load = [&](int s) {
    if (s < n) {
      U_ for (int c = 0; c < 4; c++) { int j = (id + c * 256) * 16; cp16(m0_ + (s % 2) * TILE + j, kt + (i64)s * TILE + j); cp16(m0_ + (2 + s % 2) * TILE + j, vt + (i64)s * TILE + j); }
      if (id < 32) cp16(m0_ + 4 * TILE + (s % 2) * 512 + id * 16, size + s * 128 + id * 4);
    }
  };
  load(0); commit();
  for (int s = 0; s < n; s++) {
    waitg<0>(); __syncthreads(); load(s + 1); commit();
    int S[16][4]; U_ for (int j = 0; j < 16; j++) U_ for (int i = 0; i < 4; i++) S[j][i] = 0;
    U_ for (int c = 0; c < 4; c++) mult(S, A, m0_ + (s % 2) * TILE + m8 * 128, c, m8, mt);
    const float* z = (const float*)(smem + 4 * TILE + (s % 2) * 512) + 2 * q; u32 on[2] = {0, 0};
    U_ for (int j = 0; j < 16; j++) U_ for (int i = 0; i < 2; i++) {
      const float y = z[j * 8 + i];
      on[0] |= (u32)(fmaf((float)S[j][i], f0, y) > l0) << (2 * j + i); on[1] |= (u32)(fmaf((float)S[j][2 + i], f1, y) > l1) << (2 * j + i);
    }
    U_ for (int k = 0; k < 2; k++) {
      U_ for (int e = 4; e < 32; e *= 2) on[k] |= __shfl_xor_sync(~0u, on[k], e);
      // My 4 of the 32 bits of this column; keys go into the list in the order of the lanes.
      const int c = __popc(on[k]), c0 = __shfl_sync(~0u, c, 0), c1 = __shfl_sync(~0u, c, 1), c2 = __shfl_sync(~0u, c, 2), c3 = __shfl_sync(~0u, c, 3), all = c0 + c1 + c2 + c3;
      if (grp[k] >= nb || !all) { on[k] = 0; continue; }
      const int first = now[k];
      if (cnt[k] + all > have[k] * 512) {
        int c = 0; if (!t) c = atomicAdd(Next, 1);
        c = __shfl_sync(~0u, c, 0); if (c >= room) { on[k] = 0; continue; }
        if (!t) Chunk[((i64)h * nb + grp[k]) * wide + have[k]] = c;
        now[k] = c; have[k]++;
      }
      const int border = (have[k] - 1) * 512;      // places before it are in the chunk before
      int at = cnt[k] + (q > 0 ? c0 : 0) + (q > 1 ? c1 : 0) + (q > 2 ? c2 : 0) + __popc(on[k] & ((1u << (4 * tr)) - 1)); cnt[k] += all;
      U_ for (int e = 4 * tr; e < 4 * tr + 4; e++) if (on[k] >> e & 1) { List[(i64)(at < border ? first : now[k]) * 512 + at % 512] = (I)(s * 128 + (e >> 1) * 8 + 2 * q + (e & 1)); at++; }
    }
    U_ for (int j = 0; j < 16; j++) U_ for (int i = 0; i < 2; i++) {
      const bool past = s == n - 1 && s * 128 + j * 8 + 2 * q + i >= T;
      if ((on[0] >> (2 * j + i) & 1) || past) S[j][i] = -(1 << 30);
      if ((on[1] >> (2 * j + i) & 1) || past) S[j][2 + i] = -(1 << 30);
    }
    a.add<true>(S, f0, f1, m0_ + (2 + s % 2) * TILE + m8 * 128, m8, mt, 255.f * eps * ex2(Z[row] - a.U0), 255.f * eps * ex2(Z[row + 8] - a.U1));
  }
  if (!t) { U_ for (int k = 0; k < 2; k++) if (grp[k] < nb) Count[(i64)h * n + grp[k]] = cnt[k]; }
  if (!q) { RU[row] = a.U0; RU[row + 8] = a.U1; RM[row] = a.M0; RM[row + 8] = a.M1; }
  U_ for (int e = 0; e < 8; e++) U_ for (int y = 0; y < 2; y++)
    *(float4*)(RN + (row + y * 8) * 128 + e * 16 + 4 * q) = make_float4(a.acc[2 * e][2 * y], a.acc[2 * e + 1][2 * y], a.acc[2 * e][2 * y + 1], a.acc[2 * e + 1][2 * y + 1]);
}

// The exact part of every block, plus what the leaf's mean query found in the keys left out. Perm [H, n*128]: which query sits
// where, -1 for none. Out [T, H, 128] times sigmoid(Gate [T, H]), in the order of the tokens. Blocks from nb on: list = every key.
template <typename I> DEV void exact_(const int8_t* Q, const float* SQ, const int* Perm, const int8_t* K, const float* SK, const int8_t* V, const float* SV, const float* Sink, const float* Gate,
                                      const int* Chunk, const I* List, const int* Count, const float* RU, const float* RM, const float* RN, uint16_t* Out, int T, int n, int nb, int na128, int H, int per, int wide) {
  extern __shared__ __align__(16) char smem[];
  const int h = blockIdx.x / n, b = blockIdx.x % n, g = h / per, id = threadIdx.x, w = id / 32, t = id % 32, tr = t / 4, q = t % 4, m8 = t % 8, mt = t / 8;
  const bool sorted = b < nb; const int keys = sorted ? Count[(i64)h * n + b] : T, cnt = (keys + 127) / 128; const u32 m0_ = sm(smem);
  int* chunk = (int*)(smem + 5 * TILE + 2048); for (int i = id; i * 512 < keys; i += 256) chunk[i] = sorted ? Chunk[((i64)h * nb + b) * wide + i] : i;
  __syncthreads();
  const i64 pr = (i64)h * n * 128 + b * 128 + w * 16 + tr; const int p0 = Perm[pr], p1 = Perm[pr + 8]; const i64 hq = (i64)h * n * 128;
  u32 A[4][4]; rows2(A, p0 < 0 ? nullptr : (const u32*)(Q + (hq + p0) * 128), p1 < 0 ? nullptr : (const u32*)(Q + (hq + p1) * 128), q);
  const float f0 = p0 < 0 ? 0 : SQ[hq + p0] * SK[g] * LOG, f1 = p1 < 0 ? 0 : SQ[hq + p1] * SK[g] * LOG;
  Sum a; a.U0 = a.U1 = Sink[h] * 1.4426950408889634f; a.M0 = a.M1 = 255.f; U_ for (int j = 0; j < 16; j++) U_ for (int i = 0; i < 4; i++) a.acc[j][i] = 0;
  const int8_t *kt = K + (i64)g * n * TILE, *vt = V + (i64)g * n * TILE;
  auto names = [&](int s) { if (s < cnt && id < 8 * (int)sizeof(I)) cp16(m0_ + 5 * TILE + (s % 4) * 512 + id * 16, (const char*)(List + (i64)chunk[s / 4] * 512 + s % 4 * 128) + id * 16); };
  auto load = [&](int s, int part) {       // piece (id & 7) of one key's row
    if (s < cnt) {
      const int slot = (id >> 3) + (part & 3) * 32; int j = ((const I*)(smem + 5 * TILE + (s % 4) * 512))[slot]; if (s * 128 + slot >= keys) j = 0;
      cp16(m0_ + (part < 4 ? s % 2 : 2 + s % 3) * TILE + piece(id, slot), (part < 4 ? kt : vt) + (i64)(j >> 7) * TILE + piece(id, j & 127));
    }
  };
  // Every second warp runs half a step behind the others: while some do the softmax, the rest multiply.
  int S[16][4];
  auto scores = [&](int s) {
    U_ for (int j = 0; j < 16; j++) U_ for (int i = 0; i < 4; i++) S[j][i] = 0;
    U_ for (int c = 0; c < 4; c++) { mult(S, A, m0_ + (s % 2) * TILE + m8 * 128, c, m8, mt); load(s + 1, c); }
  };
  auto values = [&](int s, int next) {
    if (s == cnt - 1) { const int valid = keys - s * 128; U_ for (int j = 0; j < 16; j++) U_ for (int i = 0; i < 4; i++) if (j * 8 + 2 * q + (i & 1) >= valid) S[j][i] = -(1 << 30); }
    a.add(S, f0, f1, m0_ + (2 + s % 3) * TILE + m8 * 128, m8, mt);
    U_ for (int c = 4; c < 8; c++) load(next, c);
  };
  names(0); names(1); commit(); waitg<0>(); __syncthreads();
  U_ for (int i = 0; i < 8; i++) load(0, i);
  commit();
  const bool late = w & 1;
  for (int s = 0; s <= cnt; s++) {
    waitg<0>(); __syncthreads();
    if (late) { if (s) values(s - 1, s + 1); else U_ for (int c = 4; c < 8; c++) load(1, c); }
    if (s < cnt) { scores(s); if (!late) values(s, s + 1); }
    names(s + 2); commit();
  }
  const i64 leaf = (i64)h * na128 + b * 8 + w;
  U_ for (int y = 0; y < 2; y++) {
    const int R = y ? p1 : p0; float M = y ? a.M1 : a.M0, rel = 0;
    if (R >= 0) {
      if (sorted) { rel = ex2(RU[leaf] - (y ? a.U1 : a.U0)); M = fmaf(RM[leaf], rel, M); }
      const float f = 1.f / (M * (1.f + __expf(-Gate[(i64)R * H + h]))); uint16_t* o = Out + ((i64)R * H + h) * 128;
      U_ for (int e = 0; e < 8; e++) {
        const int d = e * 16 + 4 * q; float x[4] = {(float)a.acc[2 * e][2 * y], (float)a.acc[2 * e + 1][2 * y], (float)a.acc[2 * e][2 * y + 1], (float)a.acc[2 * e + 1][2 * y + 1]}; u32 v[4];
        if (sorted) { const float4 r = *(const float4*)(RN + leaf * 128 + d); x[0] += r.x * rel; x[1] += r.y * rel; x[2] += r.z * rel; x[3] += r.w * rel; }
        U_ for (int i = 0; i < 4; i++) { u32 u = __float_as_uint(x[i] * f * SV[g * 128 + d + i]); u += 0x7fff + ((u >> 16) & 1); v[i] = u >> 16; }
        *(uint2*)(o + d) = make_uint2(v[0] | v[1] << 16, v[2] | v[3] << 16);
      }
    }
  }
}
#define BOTH(I, X) \
extern "C" __global__ __launch_bounds__(256) void pick##X(const int8_t* __restrict__ Aq, const float* __restrict__ SA, const int8_t* __restrict__ K, const float* __restrict__ SK, const int8_t* __restrict__ V, \
    const float* __restrict__ Z, const float* __restrict__ Limit, const float* __restrict__ Size, int* __restrict__ Next, int* __restrict__ Chunk, I* __restrict__ List, int* __restrict__ Count, \
    float* __restrict__ RU, float* __restrict__ RM, float* __restrict__ RN, int T, int n, int nb, int na128, int per, int wide, int room, float eps) { pick_<I>(Aq, SA, K, SK, V, Z, Limit, Size, Next, Chunk, List, Count, RU, RM, RN, T, n, nb, na128, per, wide, room, eps); } \
extern "C" __global__ __launch_bounds__(256) void exact##X(const int8_t* __restrict__ Q, const float* __restrict__ SQ, const int* __restrict__ Perm, const int8_t* __restrict__ K, const float* __restrict__ SK, \
    const int8_t* __restrict__ V, const float* __restrict__ SV, const float* __restrict__ Sink, const float* __restrict__ Gate, const int* __restrict__ Chunk, const I* __restrict__ List, \
    const int* __restrict__ Count, const float* __restrict__ RU, const float* __restrict__ RM, const float* __restrict__ RN, uint16_t* __restrict__ Out, int T, int n, int nb, int na128, int H, int per, int wide) { \
  exact_<I>(Q, SQ, Perm, K, SK, V, SV, Sink, Gate, Chunk, List, Count, RU, RM, RN, Out, T, n, nb, na128, H, per, wide); }
BOTH(uint16_t, 16)
BOTH(u32, 32)
