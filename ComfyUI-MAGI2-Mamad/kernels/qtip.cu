// Experts of Alisson's QTIP files (Alissonerdx/MAGI-2-ComfyUI): stored weights -> the INT8 bank that `apply` in engine/experts.py reads.
// The format is Alisson's: a trellis code after QTIP, two weights per code from a table of 1024 pairs; this decoder was written from its description.
//   2 bits   : 4-bit codes, low half of a byte first. Entry = 2 bits of the code before the last, 4 of the last, 4 of this one.
//   1.5 bits : 3-bit codes, high bits first, 8 in 3 bytes. Entry = the last 10 bits of the stream.
// Codes before the start of a row are 0, so every place of a row can be decoded without the others.
// Weight = table value * scale of its 64 columns (FP8) * scale of its row, in the basis rotated by 256 columns, as in our own files.
// Here: INT8 with the row's largest value at 127, and one scale per row.
#include <cuda_fp16.h>
#include <cstdint>
#define U_ _Pragma("unroll")
#define DEV static __device__ __forceinline__
typedef uint32_t u32; typedef int64_t i64;

// Place of 16 weights in the bank, from column c on: as `at` in experts7.cu.
DEV int slot_g(int col) { return ((col >> 6) & 3) * 32 + ((col >> 1) & 3) * 8 + ((col >> 4) & 3) * 2 + (col & 1); }
DEV int slot_d(int col) { return (col & 192) + (((col >> 4) & 3) * 2 + ((col >> 1) & 1)) * 8 + ((col >> 2) & 3) * 2 + (col & 1); }
DEV i64 at(bool down, int row, int c) {
  const int z = down ? slot_d(row & 255) : slot_g(row & 255) + (row >> 11) * 128;
  const int piece = down ? (row >> 8) * 32 : (((row >> 8) & 7) * 2 + ((row >> 3) & 1)) * 8;
  return (i64)((piece + (c >> 6)) * 16384 + z * 64 + ((((c >> 4) & 3) ^ ((z >> 1) & 3)) << 4));
}
DEV float fp8(u32 v) { half h; *(uint16_t*)&h = (uint16_t)(((v & 127) << 7) | ((v & 128) << 8)); return __half2float(h) * 256.f; }

// One warp decodes a row: every thread 16 weights, or 4 times 16 where a row has 2048. They wait in registers for the row's largest value.
template <int K, bool THREE> DEV void row(const uint8_t* q, const uint8_t* rel, float scale, const float2* tab, int8_t* out, float* so, int r) {
  const int lane = threadIdx.x & 31, N = K / 512; float v[N][16], m = 1e-30f;
  U_ for (int p = 0; p < N; p++) {
    const int part = p * 32 + lane; const float s = fp8(rel[part >> 2]);
    if (THREE) {
      const uint8_t* b = q + part * 3;
      const u32 w = (part ? (u32)b[-1] << 24 : 0) | (u32)b[0] << 16 | (u32)b[1] << 8 | b[2];
      U_ for (int i = 0; i < 8; i++) { const float2 t = tab[(w >> (21 - 3 * i)) & 1023]; v[p][2 * i] = t.x * s; v[p][2 * i + 1] = t.y * s; }
    } else {
      const uint8_t* b = q + part * 4;
      const u32 w = *(const u32*)b, before = part ? b[-1] : 0; const uint64_t x = (uint64_t)w << 8 | before;
      U_ for (int i = 0; i < 8; i++) {
        const u32 y = (u32)(x >> (4 * i));
        const float2 t = tab[(y & 3) << 8 | (y & 0xf0) | ((y >> 8) & 15)]; v[p][2 * i] = t.x * s; v[p][2 * i + 1] = t.y * s;
      }
    }
    U_ for (int i = 0; i < 16; i++) m = fmaxf(m, fabsf(v[p][i]));
  }
  U_ for (int o = 1; o < 32; o *= 2) m = fmaxf(m, __shfl_xor_sync(~0u, m, o));
  if (lane == 0) *so = scale * m / 127.f;
  const float f = 127.f / m;
  U_ for (int p = 0; p < N; p++) {
    u32 o[4] = {0, 0, 0, 0};
    U_ for (int i = 0; i < 16; i++) o[i >> 2] |= (u32)(max(-127, min(127, __float2int_rn(v[p][i] * f))) & 255) << (8 * (i & 3));
    *(uint4*)(out + at(K == 2048, r, (p * 32 + lane) * 16)) = make_uint4(o[0], o[1], o[2], o[3]);
  }
}

// One block: 512 rows, 8 warps. codes [E][R][K / 4 or K * 3 / 16], rel [E][R][K / 64], channel [E][R], table [1024][2]. Gate and up: R = 4096, K = 512. Down: R = 512, K = 2048.
extern "C" __global__ void qtip(const uint8_t* __restrict__ codes, const uint8_t* __restrict__ rel, const float* __restrict__ channel, const float2* __restrict__ table,
                                int8_t* __restrict__ out, float* __restrict__ scales, int down, int three) {
  __shared__ float2 tab[1024];
  for (int i = threadIdx.x; i < 1024; i += blockDim.x) tab[i] = table[i];
  __syncthreads();
  const int per = down ? 1 : 8, e = blockIdx.x / per, K = down ? 2048 : 512, bytes = three ? K / 16 * 3 : K / 4;
  const i64 first = (i64)blockIdx.x * 512; int8_t* o = out + (i64)e * (4096 * 512 >> down);
  for (int i = threadIdx.x / 32; i < 512; i += blockDim.x / 32) {
    const i64 n = first + i; const int r = (int)(n - (i64)e * per * 512);
    const uint8_t *q = codes + n * bytes, *s = rel + n * (K / 64);
    if (down) { if (three) row<2048, true>(q, s, channel[n], tab, o, scales + n, r); else row<2048, false>(q, s, channel[n], tab, o, scales + n, r); }
    else { if (three) row<512, true>(q, s, channel[n], tab, o, scales + n, r); else row<512, false>(q, s, channel[n], tab, o, scales + n, r); }
  }
}
