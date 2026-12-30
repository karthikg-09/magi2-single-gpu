// Blackwell SM120 (sm_120a) Native NVFP4 (mxf4nvf4.block_scale.scale_vec::4X.m16n8k64)
// & 512B-Coalesced L2::256B FP8 W8A16 / W8A8 Hardware Kernels for 40-Layer 482B MAGI-2.

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <stdint.h>
#include <string.h>
#include <algorithm>
#include <cmath>
#include <tuple>
#include <vector>

namespace {

__constant__ float kE2M1Lut[16] = {
    0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
   -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

// ============================================================================
// 1. SM120 Inline PTX Primitives (cvt.rn.satfinite.e2m1x2.f32, mxf4nvf4 MMA,
//    L1::no_allocate.L2::256B Streaming Loads, Bit-Exact FP8->BF16 lop3)
// ============================================================================

__device__ __forceinline__ uint8_t encode_e2m1_sw(float x) {
  uint8_t sign = (x < 0.0f) ? 8u : 0u;
  float ax = fabsf(x);
  // IEEE round-to-nearest-even E2M1 thresholds:
  // 0.0 (even:0), 0.5 (odd:1), 1.0 (even:2), 1.5 (odd:3),
  // 2.0 (even:4), 3.0 (odd:5), 4.0 (even:6), 6.0 (odd:7)
  uint8_t mag = 0u;
  if (ax > 5.0f)       mag = 7u;
  else if (ax >= 3.5f) mag = 6u;
  else if (ax > 2.5f)  mag = 5u;
  else if (ax >= 1.75f) mag = 4u;
  else if (ax > 1.25f) mag = 3u;
  else if (ax >= 0.75f) mag = 2u;
  else if (ax > 0.25f) mag = 1u;
  return sign | mag;
}

__device__ __forceinline__ uint32_t cvt_fp4x2(float hi, float lo) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
  uint32_t d;
  asm volatile(
      "{ .reg .b8 t; cvt.rn.satfinite.e2m1x2.f32 t, %1, %2; cvt.u32.u8 %0, t; }"
      : "=r"(d)
      : "f"(hi), "f"(lo));
  return d;
#else
  return static_cast<uint32_t>(encode_e2m1_sw(lo) | (encode_e2m1_sw(hi) << 4));
#endif
}

__device__ __forceinline__ uint4 ld_stream_u4(const void* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
  uint4 v;
  asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(ptr));
  return v;
#elif defined(__CUDA_ARCH__)
  uint4 v;
  asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(ptr));
  return v;
#else
  return *reinterpret_cast<const uint4*>(ptr);
#endif
}

__device__ __forceinline__ void st_cg_u4(uint4* ptr, uint4 v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("st.global.cg.v4.u32 [%0], {%1, %2, %3, %4};"
               :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
#else
  *ptr = v;
#endif
}

__device__ __forceinline__ void pdl_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

__device__ __forceinline__ void pdl_launch() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

__device__ __forceinline__ void transpose_4x4(
    uint4 v, int tid_g, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  int odd = tid_g & 1;
  uint32_t p0 = __shfl_xor_sync(0xFFFFFFFFu, odd ? v.x : v.y, 1);
  uint32_t p1 = __shfl_xor_sync(0xFFFFFFFFu, odd ? v.z : v.w, 1);
  uint32_t u0 = odd ? p0 : v.x;
  uint32_t u1 = odd ? v.y : p0;
  uint32_t u2 = odd ? p1 : v.z;
  uint32_t u3 = odd ? v.w : p1;
  int hi = (tid_g >> 1) & 1;
  uint32_t q0 = __shfl_xor_sync(0xFFFFFFFFu, hi ? u0 : u2, 2);
  uint32_t q1 = __shfl_xor_sync(0xFFFFFFFFu, hi ? u1 : u3, 2);
  r0 = hi ? q0 : u0;
  r1 = hi ? q1 : u1;
  r2 = hi ? u2 : q0;
  r3 = hi ? u3 : q1;
}

__device__ __forceinline__ void nvfp4_mma_m16n8k64(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sfa, uint32_t sfb) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
  asm volatile(
      "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
      "{%0, %1, %2, %3}, "
      "{%4, %5, %6, %7}, "
      "{%8, %9}, "
      "{%0, %1, %2, %3}, "
      "{%10}, {0, 0}, "
      "{%11}, {0, 0};"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
        "r"(b0), "r"(b1), "r"(sfa), "r"(sfb));
#endif
}

__device__ __forceinline__ uint32_t lop3_and_or(uint32_t a, uint32_t b, uint32_t c) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  uint32_t r;
  asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
  return r;
#else
  return (a & b) | c;
#endif
}

__device__ __forceinline__ uint32_t fp8x2_to_bf16x2_fast(__nv_fp8x2_storage_t fp8x2) {
  __half2_raw h = __nv_cvt_fp8x2_to_halfraw2(fp8x2, __NV_E4M3);
  uint32_t h2;
  memcpy(&h2, &h, 4);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  uint32_t raw = lop3_and_or(h2, 0x80008000u, (h2 >> 3) & 0x0FFF0FFFu);
  constexpr uint32_t SCALE_2P112_U32 = 0x77807780u;
  __nv_bfloat162 b_raw, b_sc;
  memcpy(&b_raw, &raw, 4);
  memcpy(&b_sc, &SCALE_2P112_U32, 4);
  __nv_bfloat162 b_out = __hmul2(b_raw, b_sc);
  uint32_t out;
  memcpy(&out, &b_out, 4);
  return out;
#else
  uint32_t mag = h2 & 0x7FFF7FFFu;
  uint32_t nz4 = ((mag + 0x7FFF7FFFu) >> 4) & 0x08000800u;
  uint32_t mag_bf = (mag >> 3) + nz4 * 7u;
  return lop3_and_or(h2, 0x80008000u, mag_bf);
#endif
}

__device__ __forceinline__ void dequant_fp8x8_to_bf16x2x4_fast(uint32_t lo, uint32_t hi, uint32_t out[4]) {
  const __nv_fp8x2_storage_t* p0 = reinterpret_cast<const __nv_fp8x2_storage_t*>(&lo);
  const __nv_fp8x2_storage_t* p1 = reinterpret_cast<const __nv_fp8x2_storage_t*>(&hi);
  out[0] = fp8x2_to_bf16x2_fast(p0[0]);
  out[1] = fp8x2_to_bf16x2_fast(p0[1]);
  out[2] = fp8x2_to_bf16x2_fast(p1[0]);
  out[3] = fp8x2_to_bf16x2_fast(p1[1]);
}

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
}

__device__ __forceinline__ float warp_reduce_max(float v) {
#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) {
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, mask));
  }
  return v;
}

__device__ __forceinline__ void unpack_bf16_16(const uint4* ptr, float vals[16]) {
  uint4 v0 = ptr[0];
  uint4 v1 = ptr[1];
  const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&v0);
  const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&v1);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    vals[2 * i + 0]     = __bfloat162float(p0[i].x);
    vals[2 * i + 1]     = __bfloat162float(p0[i].y);
    vals[8 + 2 * i + 0] = __bfloat162float(p1[i].x);
    vals[8 + 2 * i + 1] = __bfloat162float(p1[i].y);
  }
}

__device__ __forceinline__ void encode_nvfp4_block16_fast(
    const float vals[16], float b_amax, float g_scale, float inv_g,
    uint32_t& q0, uint32_t& q1, uint8_t& sf, float* deq_out) {
  float raw_s = fminf(fmaxf((b_amax * (1.0f / 6.0f)) * inv_g, 0.0f), 448.0f);
  __nv_fp8_e4m3 f_sf(raw_s);
  sf = f_sf.__x;
  float eff_s = static_cast<float>(f_sf) * g_scale;
  float inv_eff = (eff_s > 0.0f) ? (1.0f / eff_s) : 0.0f;
  q0 = 0u;
  q1 = 0u;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    uint32_t b_lo = cvt_fp4x2(vals[2 * i + 1] * inv_eff, vals[2 * i + 0] * inv_eff);
    uint32_t b_hi = cvt_fp4x2(vals[8 + 2 * i + 1] * inv_eff, vals[8 + 2 * i + 0] * inv_eff);
    q0 |= (b_lo << (8 * i));
    q1 |= (b_hi << (8 * i));
    if (deq_out != nullptr) {
      deq_out[2 * i + 0]     = kE2M1Lut[b_lo & 0xFu] * eff_s;
      deq_out[2 * i + 1]     = kE2M1Lut[(b_lo >> 4) & 0xFu] * eff_s;
      deq_out[8 + 2 * i + 0] = kE2M1Lut[b_hi & 0xFu] * eff_s;
      deq_out[8 + 2 * i + 1] = kE2M1Lut[(b_hi >> 4) & 0xFu] * eff_s;
    }
  }
}

// ============================================================================
// 2. Hardware Weight Quantizers (NVFP4 Block-16 MSE, MXFP4 Block-32, FP8)
// ============================================================================

__global__ __launch_bounds__(256)
void expert_amax_u32_kernel(
    const __nv_bfloat16* __restrict__ w,
    const float* __restrict__ col_scale,
    uint32_t* __restrict__ amax_u32,
    int64_t elems_per_expert,
    int64_t K,
    int64_t scale_experts_per_head) {
  const int e = blockIdx.y;
  const int64_t base = static_cast<int64_t>(e) * elems_per_expert;
  const int64_t u4_cnt = elems_per_expert >> 3;  // 8 bf16 per uint4
  const int64_t k_u4 = K >> 3;
  const uint4* w_u4 = reinterpret_cast<const uint4*>(w + base);
  const float* sc_head = (col_scale != nullptr)
      ? (col_scale + (static_cast<int64_t>(e) / scale_experts_per_head) * K)
      : nullptr;

  float local_max = 0.0f;
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
       i < u4_cnt;
       i += static_cast<int64_t>(gridDim.x) * 256) {
    uint4 v = w_u4[i];
    const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&v);
    if (sc_head == nullptr) {
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        local_max = fmaxf(local_max, fabsf(__bfloat162float(p[k].x)));
        local_max = fmaxf(local_max, fabsf(__bfloat162float(p[k].y)));
      }
    } else {
      const int64_t col8 = (i % k_u4) << 3;
      const float2* sc2 = reinterpret_cast<const float2*>(sc_head + col8);
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        float2 s2 = __ldg(sc2 + k);
        local_max = fmaxf(local_max, fabsf(__bfloat162float(p[k].x) * s2.x));
        local_max = fmaxf(local_max, fabsf(__bfloat162float(p[k].y) * s2.y));
      }
    }
  }
  local_max = warp_reduce_max(local_max);
  __shared__ float s_wmax[8];
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  if (lane == 0) s_wmax[wid] = local_max;
  __syncthreads();
  if (wid == 0) {
    float v = (lane < 8) ? s_wmax[lane] : 0.0f;
    v = warp_reduce_max(v);
    if (lane == 0) {
      // Positive IEEE754 float bit pattern preserves ordering under uint32 atomicMax -> deterministic!
      atomicMax(&amax_u32[e], __float_as_uint(v));
    }
  }
}

__global__ __launch_bounds__(256)
void finalize_expert_gscale_kernel(
    const uint32_t* __restrict__ amax_u32,
    float* __restrict__ g_scale,
    int E) {
  int e = blockIdx.x * 256 + threadIdx.x;
  if (e < E) {
    float amax = fmaxf(__uint_as_float(amax_u32[e]), 1e-12f);
    g_scale[e] = amax * (1.0f / (6.0f * 224.0f));
  }
}

__global__ __launch_bounds__(256)
void quantize_nvfp4_weight_b16_mse_kernel(
    const __nv_bfloat16* __restrict__ w,
    const float* __restrict__ g_scale,
    const float* __restrict__ awq_col_weight,
    const float* __restrict__ col_scale,
    uint2* __restrict__ q_out_u2,
    uint8_t* __restrict__ s_out,
    int64_t blocks_per_expert,
    int64_t blocks_per_row,
    int64_t total_blocks,
    int64_t awq_experts_per_head,
    int64_t scale_experts_per_head) {
  const int64_t blk = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
  if (blk >= total_blocks) return;

  const int64_t e = blk / blocks_per_expert;
  const int64_t k0 = (blk % blocks_per_row) << 4;
  const int64_t K = blocks_per_row << 4;
  const float gs = g_scale[e];
  const float inv_g = 1.0f / gs;

  float vals[16];
  unpack_bf16_16(reinterpret_cast<const uint4*>(w + blk * 16), vals);

  if (col_scale != nullptr) {
    const float4* sc4 = reinterpret_cast<const float4*>(
        col_scale + (e / scale_experts_per_head) * K + k0);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float4 s4 = __ldg(sc4 + j);
      vals[4 * j + 0] *= s4.x;
      vals[4 * j + 1] *= s4.y;
      vals[4 * j + 2] *= s4.z;
      vals[4 * j + 3] *= s4.w;
    }
  }

  float b_amax = 0.0f;
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    b_amax = fmaxf(b_amax, fabsf(vals[i]));
  }

  if (b_amax == 0.0f) {
    q_out_u2[blk] = make_uint2(0u, 0u);
    s_out[blk] = 0u;
    return;
  }

  float awq_w[16];
  if (awq_col_weight != nullptr) {
    const float4* aw4 = reinterpret_cast<const float4*>(
        awq_col_weight + (e / awq_experts_per_head) * K + k0);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float4 w4 = __ldg(aw4 + j);
      awq_w[4 * j + 0] = w4.x;
      awq_w[4 * j + 1] = w4.y;
      awq_w[4 * j + 2] = w4.z;
      awq_w[4 * j + 3] = w4.w;
    }
  } else {
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      awq_w[i] = 1.0f;
    }
  }

  const float alphas[7] = {1.00f, 0.96f, 0.92f, 0.88f, 0.84f, 0.80f, 0.76f};
  float best_err = 1e38f;
  uint32_t best_q0 = 0u, best_q1 = 0u;
  uint8_t best_sf = 0u;

#pragma unroll
  for (int a_idx = 0; a_idx < 7; ++a_idx) {
    float raw_s = fminf(fmaxf((b_amax * (alphas[a_idx] * (1.0f / 6.0f))) * inv_g, 0.001953125f), 448.0f);
    __nv_fp8_e4m3 f_sf(raw_s);
    float eff_s = static_cast<float>(f_sf) * gs;
    float inv_eff = (eff_s > 1e-24f) ? (1.0f / eff_s) : 0.0f;

    uint32_t q0 = 0u, q1 = 0u;
    float err = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int idx_lo0 = 2 * i + 0;
      const int idx_lo1 = 2 * i + 1;
      const int idx_hi0 = 8 + 2 * i + 0;
      const int idx_hi1 = 8 + 2 * i + 1;
      uint32_t b_lo = cvt_fp4x2(vals[idx_lo1] * inv_eff, vals[idx_lo0] * inv_eff);
      uint32_t b_hi = cvt_fp4x2(vals[idx_hi1] * inv_eff, vals[idx_hi0] * inv_eff);
      q0 |= (b_lo << (8 * i));
      q1 |= (b_hi << (8 * i));
      float d0 = kE2M1Lut[b_lo & 0xFu] * eff_s - vals[idx_lo0];
      float d1 = kE2M1Lut[(b_lo >> 4) & 0xFu] * eff_s - vals[idx_lo1];
      float d2 = kE2M1Lut[b_hi & 0xFu] * eff_s - vals[idx_hi0];
      float d3 = kE2M1Lut[(b_hi >> 4) & 0xFu] * eff_s - vals[idx_hi1];
      err = fmaf(awq_w[idx_lo0], d0 * d0, err);
      err = fmaf(awq_w[idx_lo1], d1 * d1, err);
      err = fmaf(awq_w[idx_hi0], d2 * d2, err);
      err = fmaf(awq_w[idx_hi1], d3 * d3, err);
    }
    if (a_idx == 0 || err < best_err) {
      best_err = err;
      best_q0 = q0;
      best_q1 = q1;
      best_sf = f_sf.__x;
    }
  }

  q_out_u2[blk] = make_uint2(best_q0, best_q1);
  s_out[blk] = best_sf;
}

__global__ __launch_bounds__(256)
void quantize_mxfp4_weight_b32_e8m0_kernel(
    const __nv_bfloat16* __restrict__ w,
    uint4* __restrict__ q_out_u4,
    uint8_t* __restrict__ s_e8_out,
    int64_t total_blocks32) {
  const int64_t blk = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
  if (blk >= total_blocks32) return;

  float v0[16], v1[16];
  const uint4* w_ptr = reinterpret_cast<const uint4*>(w + blk * 32);
  unpack_bf16_16(w_ptr + 0, v0);
  unpack_bf16_16(w_ptr + 2, v1);

  float amax = 9.4039548e-37f;  // 2^-120
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    amax = fmaxf(amax, fabsf(v0[i]));
    amax = fmaxf(amax, fabsf(v1[i]));
  }
  float exp_f = floorf(log2f(amax * (1.0f / 6.0f)));

  float best_err = 1e38f;
  uint4 best_q = make_uint4(0u, 0u, 0u, 0u);
  uint8_t best_e8 = 127u;

#pragma unroll
  for (int delta = 0; delta <= 1; ++delta) {
    int raw_e = static_cast<int>(exp_f) + delta + 127;
    int e_int = (raw_e < 1) ? 1 : ((raw_e > 254) ? 254 : raw_e);
    float sc = ldexpf(1.0f, e_int - 127);
    float inv_sc = 1.0f / sc;
    uint32_t q0 = 0u, q1 = 0u, q2 = 0u, q3 = 0u;
    float err = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      uint32_t b0 = cvt_fp4x2(v0[2 * i + 1] * inv_sc, v0[2 * i + 0] * inv_sc);
      uint32_t b1 = cvt_fp4x2(v0[8 + 2 * i + 1] * inv_sc, v0[8 + 2 * i + 0] * inv_sc);
      uint32_t b2 = cvt_fp4x2(v1[2 * i + 1] * inv_sc, v1[2 * i + 0] * inv_sc);
      uint32_t b3 = cvt_fp4x2(v1[8 + 2 * i + 1] * inv_sc, v1[8 + 2 * i + 0] * inv_sc);
      q0 |= (b0 << (8 * i));
      q1 |= (b1 << (8 * i));
      q2 |= (b2 << (8 * i));
      q3 |= (b3 << (8 * i));
      float d0 = kE2M1Lut[b0 & 0xFu] * sc - v0[2 * i + 0];
      float d1 = kE2M1Lut[(b0 >> 4) & 0xFu] * sc - v0[2 * i + 1];
      float d2 = kE2M1Lut[b1 & 0xFu] * sc - v0[8 + 2 * i + 0];
      float d3 = kE2M1Lut[(b1 >> 4) & 0xFu] * sc - v0[8 + 2 * i + 1];
      float d4 = kE2M1Lut[b2 & 0xFu] * sc - v1[2 * i + 0];
      float d5 = kE2M1Lut[(b2 >> 4) & 0xFu] * sc - v1[2 * i + 1];
      float d6 = kE2M1Lut[b3 & 0xFu] * sc - v1[8 + 2 * i + 0];
      float d7 = kE2M1Lut[(b3 >> 4) & 0xFu] * sc - v1[8 + 2 * i + 1];
      err = fmaf(d0, d0, fmaf(d1, d1, fmaf(d2, d2, fmaf(d3, d3, err))));
      err = fmaf(d4, d4, fmaf(d5, d5, fmaf(d6, d6, fmaf(d7, d7, err))));
    }
    if (err < best_err) {
      best_err = err;
      best_q = make_uint4(q0, q1, q2, q3);
      best_e8 = static_cast<uint8_t>(e_int);
    }
  }
  q_out_u4[blk] = best_q;
  s_e8_out[blk] = best_e8;
}

// 1 warp (32 lanes) quantizes 1 group of 128 BF16 -> 128 FP8 + 1 FP32 scale (8 warps = 8 groups/CTA)
__global__ __launch_bounds__(256)
void quantize_fp8_group128_kernel(
    const __nv_bfloat16* __restrict__ x,
    uint32_t* __restrict__ q_out_u32,
    float* __restrict__ s_out,
    int64_t total_groups) {
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int64_t g = static_cast<int64_t>(blockIdx.x) * 8 + wid;
  if (g >= total_groups) return;

  const int64_t elem4_idx = g * 32 + lane;
  uint2 raw = reinterpret_cast<const uint2*>(x)[elem4_idx];
  const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&raw);
  float f0 = __bfloat162float(p[0].x);
  float f1 = __bfloat162float(p[0].y);
  float f2 = __bfloat162float(p[1].x);
  float f3 = __bfloat162float(p[1].y);

  float amax = fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3)));
  amax = fmaxf(warp_reduce_max(amax), 1e-12f);
  float sc = amax * (1.0f / 448.0f);
  float inv_sc = 1.0f / sc;
  if (lane == 0) {
    s_out[g] = sc;
  }

  __nv_fp8_e4m3 q0(fminf(fmaxf(f0 * inv_sc, -448.0f), 448.0f));
  __nv_fp8_e4m3 q1(fminf(fmaxf(f1 * inv_sc, -448.0f), 448.0f));
  __nv_fp8_e4m3 q2(fminf(fmaxf(f2 * inv_sc, -448.0f), 448.0f));
  __nv_fp8_e4m3 q3(fminf(fmaxf(f3 * inv_sc, -448.0f), 448.0f));
  uint32_t packed = static_cast<uint32_t>(q0.__x) |
                    (static_cast<uint32_t>(q1.__x) << 8) |
                    (static_cast<uint32_t>(q2.__x) << 16) |
                    (static_cast<uint32_t>(q3.__x) << 24);
  q_out_u32[elem4_idx] = packed;
}

// Per-row FP8 quantizer with optional fused tail zero-padding to multiple of 16 rows (eliminates F.pad!)
__global__ __launch_bounds__(256)
void quantize_fp8_per_row_pad_kernel(
    const __nv_bfloat16* __restrict__ x,
    uint2* __restrict__ q_out_u2,
    float* __restrict__ s_out,
    int M,
    int Mp,
    int K) {
  const int row = blockIdx.x;
  if (row >= Mp) return;
  const int k8 = K >> 3;  // 8 elements per uint4 input / uint2 output
  uint2* q_row = q_out_u2 + static_cast<int64_t>(row) * k8;

  if (row >= M) {
    // Fused zero-fill of padded tail rows for cuBLASLt _scaled_mm alignment
    for (int i = threadIdx.x; i < k8; i += 256) {
      q_row[i] = make_uint2(0u, 0u);
    }
    if (threadIdx.x == 0) s_out[row] = 1.0f;
    return;
  }

  const uint4* x_row = reinterpret_cast<const uint4*>(x + static_cast<int64_t>(row) * K);
  float local_max = 1e-12f;
  for (int i = threadIdx.x; i < k8; i += 256) {
    uint4 v = x_row[i];
    const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&v);
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      local_max = fmaxf(local_max, fabsf(__bfloat162float(p[c].x)));
      local_max = fmaxf(local_max, fabsf(__bfloat162float(p[c].y)));
    }
  }
  local_max = warp_reduce_max(local_max);
  __shared__ float s_wmax[8];
  __shared__ float s_inv_sc;
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  if (lane == 0) s_wmax[wid] = local_max;
  __syncthreads();
  if (wid == 0) {
    float v = (lane < 8) ? s_wmax[lane] : 1e-12f;
    v = warp_reduce_max(v);
    if (lane == 0) {
      float sc = v * (1.0f / 448.0f);
      s_out[row] = sc;
      s_inv_sc = 1.0f / sc;
    }
  }
  __syncthreads();

  const float inv_sc = s_inv_sc;
  for (int i = threadIdx.x; i < k8; i += 256) {
    uint4 v = x_row[i];
    const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&v);
    uint32_t w0 = 0u, w1 = 0u;
#pragma unroll
    for (int c = 0; c < 2; ++c) {
      __nv_fp8_e4m3 a0(fminf(fmaxf(__bfloat162float(p[c].x) * inv_sc, -448.0f), 448.0f));
      __nv_fp8_e4m3 a1(fminf(fmaxf(__bfloat162float(p[c].y) * inv_sc, -448.0f), 448.0f));
      w0 |= (static_cast<uint32_t>(a0.__x) << (16 * c)) |
            (static_cast<uint32_t>(a1.__x) << (16 * c + 8));

      __nv_fp8_e4m3 b0(fminf(fmaxf(__bfloat162float(p[c + 2].x) * inv_sc, -448.0f), 448.0f));
      __nv_fp8_e4m3 b1(fminf(fmaxf(__bfloat162float(p[c + 2].y) * inv_sc, -448.0f), 448.0f));
      w1 |= (static_cast<uint32_t>(b0.__x) << (16 * c)) |
            (static_cast<uint32_t>(b1.__x) << (16 * c + 8));
    }
    q_row[i] = make_uint2(w0, w1);
  }
}

// ============================================================================
// 3. Single-Read Register-Resident Dynamic NVFP4 Activation Quantizers
//    (K=512 1-warp/row, K=2048 1-CTA/row, General K%16==0; 1-Slice & 2-Slice)
// ============================================================================

template <bool kTwoSlice>
__global__ __launch_bounds__(128)
void quantize_act_nvfp4_k512_kernel(
    const __nv_bfloat16* __restrict__ x,
    uint2* __restrict__ q0_out,
    uint8_t* __restrict__ sf0_out,
    uint2* __restrict__ q1_out,
    uint8_t* __restrict__ sf1_out,
    float* __restrict__ row_scale_out,
    int64_t M) {
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int64_t m = static_cast<int64_t>(blockIdx.x) * 4 + wid;
  if (m >= M) return;

  float vals[16];
  unpack_bf16_16(reinterpret_cast<const uint4*>(x + m * 512 + lane * 16), vals);

  float b_amax = 0.0f;
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    b_amax = fmaxf(b_amax, fabsf(vals[i]));
  }
  float row_amax = fmaxf(warp_reduce_max(b_amax), 1e-12f);
  float gs = row_amax * (1.0f / (6.0f * 224.0f));
  float inv_g = 1.0f / gs;
  if (lane == 0) {
    row_scale_out[m] = gs;
  }

  uint32_t q0_a, q0_b;
  uint8_t sf0;
  float deq0[16];
  encode_nvfp4_block16_fast(vals, b_amax, gs, inv_g, q0_a, q0_b, sf0, kTwoSlice ? deq0 : nullptr);
  q0_out[m * 32 + lane] = make_uint2(q0_a, q0_b);
  sf0_out[m * 32 + lane] = sf0;

  if constexpr (kTwoSlice) {
    float res[16];
    float b_amax1 = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      res[i] = vals[i] - deq0[i];
      b_amax1 = fmaxf(b_amax1, fabsf(res[i]));
    }
    uint32_t q1_a, q1_b;
    uint8_t sf1;
    encode_nvfp4_block16_fast(res, b_amax1, gs, inv_g, q1_a, q1_b, sf1, nullptr);
    q1_out[m * 32 + lane] = make_uint2(q1_a, q1_b);
    sf1_out[m * 32 + lane] = sf1;
  }
}

template <bool kTwoSlice>
__global__ __launch_bounds__(128)
void quantize_act_nvfp4_k2048_kernel(
    const __nv_bfloat16* __restrict__ x,
    uint2* __restrict__ q0_out,
    uint8_t* __restrict__ sf0_out,
    uint2* __restrict__ q1_out,
    uint8_t* __restrict__ sf1_out,
    float* __restrict__ row_scale_out,
    int64_t M) {
  const int64_t m = blockIdx.x;
  if (m >= M) return;
  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int lane = tid & 31;

  float vals[16];
  unpack_bf16_16(reinterpret_cast<const uint4*>(x + m * 2048 + tid * 16), vals);

  float b_amax = 0.0f;
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    b_amax = fmaxf(b_amax, fabsf(vals[i]));
  }
  float w_max = warp_reduce_max(b_amax);
  __shared__ float s_wmax[4];
  __shared__ float s_gs;
  if (lane == 0) s_wmax[wid] = w_max;
  __syncthreads();
  if (tid == 0) {
    float rmax = fmaxf(fmaxf(s_wmax[0], s_wmax[1]), fmaxf(s_wmax[2], s_wmax[3]));
    rmax = fmaxf(rmax, 1e-12f);
    float gs_v = rmax * (1.0f / (6.0f * 224.0f));
    s_gs = gs_v;
    row_scale_out[m] = gs_v;
  }
  __syncthreads();

  const float gs = s_gs;
  const float inv_g = 1.0f / gs;
  uint32_t q0_a, q0_b;
  uint8_t sf0;
  float deq0[16];
  encode_nvfp4_block16_fast(vals, b_amax, gs, inv_g, q0_a, q0_b, sf0, kTwoSlice ? deq0 : nullptr);
  q0_out[m * 128 + tid] = make_uint2(q0_a, q0_b);
  sf0_out[m * 128 + tid] = sf0;

  if constexpr (kTwoSlice) {
    float res[16];
    float b_amax1 = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      res[i] = vals[i] - deq0[i];
      b_amax1 = fmaxf(b_amax1, fabsf(res[i]));
    }
    uint32_t q1_a, q1_b;
    uint8_t sf1;
    encode_nvfp4_block16_fast(res, b_amax1, gs, inv_g, q1_a, q1_b, sf1, nullptr);
    q1_out[m * 128 + tid] = make_uint2(q1_a, q1_b);
    sf1_out[m * 128 + tid] = sf1;
  }
}

template <bool kTwoSlice>
__global__ __launch_bounds__(128)
void quantize_act_nvfp4_general_kernel(
    const __nv_bfloat16* __restrict__ x,
    uint2* __restrict__ q0_out,
    uint8_t* __restrict__ sf0_out,
    uint2* __restrict__ q1_out,
    uint8_t* __restrict__ sf1_out,
    float* __restrict__ row_scale_out,
    int64_t M,
    int K) {
  const int64_t m = blockIdx.x;
  if (m >= M) return;
  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int num_g16 = K >> 4;
  const __nv_bfloat16* x_row = x + m * K;

  float local_max = 1e-12f;
  for (int g = tid; g < num_g16; g += 128) {
    float vals[16];
    unpack_bf16_16(reinterpret_cast<const uint4*>(x_row + g * 16), vals);
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      local_max = fmaxf(local_max, fabsf(vals[i]));
    }
  }
  local_max = warp_reduce_max(local_max);
  __shared__ float s_wmax[4];
  __shared__ float s_gs;
  if (lane == 0) s_wmax[wid] = local_max;
  __syncthreads();
  if (tid == 0) {
    float rmax = fmaxf(fmaxf(s_wmax[0], s_wmax[1]), fmaxf(s_wmax[2], s_wmax[3]));
    float gs_v = fmaxf(rmax, 1e-12f) * (1.0f / (6.0f * 224.0f));
    s_gs = gs_v;
    row_scale_out[m] = gs_v;
  }
  __syncthreads();

  const float gs = s_gs;
  const float inv_g = 1.0f / gs;
  for (int g = tid; g < num_g16; g += 128) {
    float vals[16];
    unpack_bf16_16(reinterpret_cast<const uint4*>(x_row + g * 16), vals);
    float b_amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) b_amax = fmaxf(b_amax, fabsf(vals[i]));
    uint32_t q0_a, q0_b;
    uint8_t sf0;
    float deq0[16];
    encode_nvfp4_block16_fast(vals, b_amax, gs, inv_g, q0_a, q0_b, sf0, kTwoSlice ? deq0 : nullptr);
    q0_out[m * num_g16 + g] = make_uint2(q0_a, q0_b);
    sf0_out[m * num_g16 + g] = sf0;
    if constexpr (kTwoSlice) {
      float res[16];
      float b_amax1 = 0.0f;
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        res[i] = vals[i] - deq0[i];
        b_amax1 = fmaxf(b_amax1, fabsf(res[i]));
      }
      uint32_t q1_a, q1_b;
      uint8_t sf1;
      encode_nvfp4_block16_fast(res, b_amax1, gs, inv_g, q1_a, q1_b, sf1, nullptr);
      q1_out[m * num_g16 + g] = make_uint2(q1_a, q1_b);
      sf1_out[m * num_g16 + g] = sf1;
    }
  }
}

// ============================================================================
// 4. Native Blackwell SM120 NVFP4 Block-Scaled Tensor Core Grouped MoE GEMMs
//    (mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3)
// ============================================================================

__device__ __forceinline__ int find_expert_bsearch_dev(
    int pid_m, const int32_t* __restrict__ tile_offsets, int num_experts) {
  int lo = 0;
  int hi = num_experts;
  while (lo + 1 < hi) {
    int mid = (lo + hi) >> 1;
    if (tile_offsets[mid] <= pid_m) {
      lo = mid;
    } else {
      hi = mid;
    }
  }
  return lo;
}

template <bool kTwoSlice>
__global__ __launch_bounds__(128, 3)
void grouped_nvfp4_gate_up_swiglu7_sm120_kernel(
    const uint8_t* __restrict__ A_q0,          // [M_tok, K/2]
    const uint8_t* __restrict__ A_sf0,         // [M_tok, K/16]
    const uint8_t* __restrict__ A_q1,          // [M_tok, K/2] (if kTwoSlice)
    const uint8_t* __restrict__ A_sf1,         // [M_tok, K/16] (if kTwoSlice)
    const float* __restrict__ A_row_scale,     // [M_tok]
    const uint8_t* __restrict__ W_q,           // [E_tot, 2*F_DIM, K/2]
    const uint8_t* __restrict__ W_sf,          // [E_tot, 2*F_DIM, K/16]
    const float* __restrict__ W_g_scale,       // [E_tot] or [1]
    __nv_bfloat16* __restrict__ Out_bf16,      // [M_tok, F_DIM]
    const int32_t* __restrict__ RowOffsets,    // [num_experts + 1]
    const int32_t* __restrict__ TileOffsets,   // [num_experts + 1]
    int expert_base,
    int num_experts,
    int F_DIM,
    int K_DIM,
    bool per_expert_wscale) {
  const int pid_m = blockIdx.x;
  const int tot_tiles = TileOffsets[num_experts];
  if (pid_m >= tot_tiles) return;

  const int e_loc = find_expert_bsearch_dev(pid_m, TileOffsets, num_experts);
  const int r_start = RowOffsets[e_loc] + (pid_m - TileOffsets[e_loc]) * 64;
  const int r_end = RowOffsets[e_loc + 1];
  if (r_start >= r_end) return;

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int grp = lane >> 2;
  const int tid_g = lane & 3;
  const int warp_m = warp_id >> 1;  // 0..1 (32 M rows/warp)
  const int warp_n = warp_id & 1;   // 0..1 (32 N cols/warp)

  const int n_cta_base = blockIdx.y * 64;
  const int64_t e_glob = static_cast<int64_t>(expert_base + e_loc);
  const int N2 = 2 * F_DIM;
  const int K2 = K_DIM >> 1;
  const int G16 = K_DIM >> 4;
  const int num_blks = K_DIM >> 7;  // K_DIM / 128

  const uint8_t* Wq_e = W_q + e_glob * N2 * K2;
  const uint8_t* Wsf_e = W_sf + e_glob * N2 * G16;
  const float w_gs = per_expert_wscale ? W_g_scale[e_glob] : W_g_scale[0];

  __shared__ alignas(16) uint4 s_A0[64][4];
  __shared__ alignas(16) uint4 s_A1[kTwoSlice ? 64 : 1][4];
  __shared__ alignas(16) uint4 s_Wg[64][4];
  __shared__ alignas(16) uint4 s_Wu[64][4];
  __shared__ alignas(8)  uint2 s_SA0[64];
  __shared__ alignas(8)  uint2 s_SA1[kTwoSlice ? 64 : 1];
  __shared__ alignas(8)  uint2 s_SWg[64];
  __shared__ alignas(8)  uint2 s_SWu[64];

  float acc_g[2][4][4];
  float acc_u[2][4][4];
#pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        acc_g[mi][ni][c] = 0.0f;
        acc_u[mi][ni][c] = 0.0f;
      }
    }
  }

  for (int blk = 0; blk < num_blks; ++blk) {
    const int k_byte = blk * 64;
    const int k_sf = blk * 8;

    // 128 threads load 64x64B tiles (256 uint4s -> 2 uint4s/thread) into zero-conflict XOR-swizzled SMEM
#pragma unroll
    for (int step = 0; step < 2; ++step) {
      const int idx = tid + step * 128;
      const int r = idx >> 2;
      const int c4 = idx & 3;
      const int c4_sw = c4 ^ ((r >> 1) & 3);
      const int m_row = r_start + r;
      const bool m_ok = (m_row < r_end);

      s_A0[r][c4_sw] = m_ok
          ? *reinterpret_cast<const uint4*>(A_q0 + static_cast<int64_t>(m_row) * K2 + k_byte + c4 * 16)
          : make_uint4(0u, 0u, 0u, 0u);
      if constexpr (kTwoSlice) {
        s_A1[r][c4_sw] = m_ok
            ? *reinterpret_cast<const uint4*>(A_q1 + static_cast<int64_t>(m_row) * K2 + k_byte + c4 * 16)
            : make_uint4(0u, 0u, 0u, 0u);
      }

      const int ng_row = n_cta_base + r;
      const int nu_row = F_DIM + ng_row;
      s_Wg[r][c4_sw] = (ng_row < F_DIM)
          ? ld_stream_u4(Wq_e + static_cast<int64_t>(ng_row) * K2 + k_byte + c4 * 16)
          : make_uint4(0u, 0u, 0u, 0u);
      s_Wu[r][c4_sw] = (ng_row < F_DIM)
          ? ld_stream_u4(Wq_e + static_cast<int64_t>(nu_row) * K2 + k_byte + c4 * 16)
          : make_uint4(0u, 0u, 0u, 0u);
    }

    if (tid < 64) {
      const int m_row = r_start + tid;
      const bool m_ok = (m_row < r_end);
      s_SA0[tid] = m_ok
          ? *reinterpret_cast<const uint2*>(A_sf0 + static_cast<int64_t>(m_row) * G16 + k_sf)
          : make_uint2(0u, 0u);
      if constexpr (kTwoSlice) {
        s_SA1[tid] = m_ok
            ? *reinterpret_cast<const uint2*>(A_sf1 + static_cast<int64_t>(m_row) * G16 + k_sf)
            : make_uint2(0u, 0u);
      }
      const int nu_row = F_DIM + n_cta_base + tid;
      s_SWu[tid] = ((n_cta_base + tid) < F_DIM)
          ? *reinterpret_cast<const uint2*>(Wsf_e + static_cast<int64_t>(nu_row) * G16 + k_sf)
          : make_uint2(0u, 0u);
    } else {
      const int r = tid - 64;
      const int ng_row = n_cta_base + r;
      s_SWg[r] = (ng_row < F_DIM)
          ? *reinterpret_cast<const uint2*>(Wsf_e + static_cast<int64_t>(ng_row) * G16 + k_sf)
          : make_uint2(0u, 0u);
    }
    __syncthreads();

    // Unpack A fragments for mi=0..1 once and multiply against Gate & Up B fragments
    uint32_t a0_r[2][4];  // [mi][a0_0, a1_0, a2_0, a3_0]
    uint32_t a1_r[2][4];  // [mi][a0_1, a1_1, a2_1, a3_1]
    uint2 sa0_p[2];
    uint32_t a0_s2[kTwoSlice ? 2 : 1][4];
    uint32_t a1_s2[kTwoSlice ? 2 : 1][4];
    uint2 sa1_p[kTwoSlice ? 2 : 1];

#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
      const int ar0 = warp_m * 32 + mi * 16 + grp;
      const int ar1 = ar0 + 8;
      uint4 av0 = s_A0[ar0][tid_g ^ ((ar0 >> 1) & 3)];
      uint4 av1 = s_A0[ar1][tid_g ^ ((ar1 >> 1) & 3)];
      transpose_4x4(av0, tid_g, a0_r[mi][0], a0_r[mi][2], a1_r[mi][0], a1_r[mi][2]);
      transpose_4x4(av1, tid_g, a0_r[mi][1], a0_r[mi][3], a1_r[mi][1], a1_r[mi][3]);
      sa0_p[mi] = s_SA0[ar0 + (tid_g & 1) * 8];
      if constexpr (kTwoSlice) {
        uint4 bv0 = s_A1[ar0][tid_g ^ ((ar0 >> 1) & 3)];
        uint4 bv1 = s_A1[ar1][tid_g ^ ((ar1 >> 1) & 3)];
        transpose_4x4(bv0, tid_g, a0_s2[mi][0], a0_s2[mi][2], a1_s2[mi][0], a1_s2[mi][2]);
        transpose_4x4(bv1, tid_g, a0_s2[mi][1], a0_s2[mi][3], a1_s2[mi][1], a1_s2[mi][3]);
        sa1_p[mi] = s_SA1[ar0 + (tid_g & 1) * 8];
      }
    }

#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
      const int br = warp_n * 32 + ni * 8 + grp;
      const int sw_c = tid_g ^ ((br >> 1) & 3);
      uint4 wgv = s_Wg[br][sw_c];
      uint32_t bg0_0, bg1_0, bg0_1, bg1_1;
      transpose_4x4(wgv, tid_g, bg0_0, bg1_0, bg0_1, bg1_1);
      uint2 sbg = s_SWg[br];

      uint4 wuv = s_Wu[br][sw_c];
      uint32_t bu0_0, bu1_0, bu0_1, bu1_1;
      transpose_4x4(wuv, tid_g, bu0_0, bu1_0, bu0_1, bu1_1);
      uint2 sbu = s_SWu[br];

#pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
        nvfp4_mma_m16n8k64(
            acc_g[mi][ni][0], acc_g[mi][ni][1], acc_g[mi][ni][2], acc_g[mi][ni][3],
            a0_r[mi][0], a0_r[mi][1], a0_r[mi][2], a0_r[mi][3],
            bg0_0, bg1_0, sa0_p[mi].x, sbg.x);
        nvfp4_mma_m16n8k64(
            acc_g[mi][ni][0], acc_g[mi][ni][1], acc_g[mi][ni][2], acc_g[mi][ni][3],
            a1_r[mi][0], a1_r[mi][1], a1_r[mi][2], a1_r[mi][3],
            bg0_1, bg1_1, sa0_p[mi].y, sbg.y);

        nvfp4_mma_m16n8k64(
            acc_u[mi][ni][0], acc_u[mi][ni][1], acc_u[mi][ni][2], acc_u[mi][ni][3],
            a0_r[mi][0], a0_r[mi][1], a0_r[mi][2], a0_r[mi][3],
            bu0_0, bu1_0, sa0_p[mi].x, sbu.x);
        nvfp4_mma_m16n8k64(
            acc_u[mi][ni][0], acc_u[mi][ni][1], acc_u[mi][ni][2], acc_u[mi][ni][3],
            a1_r[mi][0], a1_r[mi][1], a1_r[mi][2], a1_r[mi][3],
            bu0_1, bu1_1, sa0_p[mi].y, sbu.y);

        if constexpr (kTwoSlice) {
          nvfp4_mma_m16n8k64(
              acc_g[mi][ni][0], acc_g[mi][ni][1], acc_g[mi][ni][2], acc_g[mi][ni][3],
              a0_s2[mi][0], a0_s2[mi][1], a0_s2[mi][2], a0_s2[mi][3],
              bg0_0, bg1_0, sa1_p[mi].x, sbg.x);
          nvfp4_mma_m16n8k64(
              acc_g[mi][ni][0], acc_g[mi][ni][1], acc_g[mi][ni][2], acc_g[mi][ni][3],
              a1_s2[mi][0], a1_s2[mi][1], a1_s2[mi][2], a1_s2[mi][3],
              bg0_1, bg1_1, sa1_p[mi].y, sbg.y);

          nvfp4_mma_m16n8k64(
              acc_u[mi][ni][0], acc_u[mi][ni][1], acc_u[mi][ni][2], acc_u[mi][ni][3],
              a0_s2[mi][0], a0_s2[mi][1], a0_s2[mi][2], a0_s2[mi][3],
              bu0_0, bu1_0, sa1_p[mi].x, sbu.x);
          nvfp4_mma_m16n8k64(
              acc_u[mi][ni][0], acc_u[mi][ni][1], acc_u[mi][ni][2], acc_u[mi][ni][3],
              a1_s2[mi][0], a1_s2[mi][1], a1_s2[mi][2], a1_s2[mi][3],
              bu0_1, bu1_1, sa1_p[mi].y, sbu.y);
        }
      }
    }

    if (blk + 1 < num_blks) __syncthreads();
  }

  // Exact MAGI-2 FP32 SwiGLU7 epilogue: gate=min(g,7), up=clamp(u,-7,7), gate*sigmoid(1.702*gate)*(up+1)
#pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
    const int64_t m0 = static_cast<int64_t>(r_start + warp_m * 32 + mi * 16 + grp);
    const int64_t m1 = m0 + 8;
    const bool ok0 = (m0 < r_end);
    const bool ok1 = (m1 < r_end);
    const float sc0 = ok0 ? (A_row_scale[m0] * w_gs) : 0.0f;
    const float sc1 = ok1 ? (A_row_scale[m1] * w_gs) : 0.0f;

#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
      const int n_col = n_cta_base + warp_n * 32 + ni * 8 + tid_g * 2;
      if (n_col + 1 < F_DIM) {
        if (ok0) {
          float g0 = fminf(acc_g[mi][ni][0] * sc0, 7.0f);
          float u0 = fminf(fmaxf(acc_u[mi][ni][0] * sc0, -7.0f), 7.0f);
          float h0 = (g0 / (1.0f + expf(-1.702f * g0))) * (u0 + 1.0f);

          float g1 = fminf(acc_g[mi][ni][1] * sc0, 7.0f);
          float u1 = fminf(fmaxf(acc_u[mi][ni][1] * sc0, -7.0f), 7.0f);
          float h1 = (g1 / (1.0f + expf(-1.702f * g1))) * (u1 + 1.0f);

          *reinterpret_cast<__nv_bfloat162*>(Out_bf16 + m0 * F_DIM + n_col) =
              __floats2bfloat162_rn(h0, h1);
        }
        if (ok1) {
          float g2 = fminf(acc_g[mi][ni][2] * sc1, 7.0f);
          float u2 = fminf(fmaxf(acc_u[mi][ni][2] * sc1, -7.0f), 7.0f);
          float h2 = (g2 / (1.0f + expf(-1.702f * g2))) * (u2 + 1.0f);

          float g3 = fminf(acc_g[mi][ni][3] * sc1, 7.0f);
          float u3 = fminf(fmaxf(acc_u[mi][ni][3] * sc1, -7.0f), 7.0f);
          float h3 = (g3 / (1.0f + expf(-1.702f * g3))) * (u3 + 1.0f);

          *reinterpret_cast<__nv_bfloat162*>(Out_bf16 + m1 * F_DIM + n_col) =
              __floats2bfloat162_rn(h2, h3);
        }
      }
    }
  }
}

template <bool kTwoSlice>
__global__ __launch_bounds__(128, 4)
void grouped_nvfp4_down_sm120_kernel(
    const uint8_t* __restrict__ A_q0,          // [M_tok, F_DIM/2]
    const uint8_t* __restrict__ A_sf0,         // [M_tok, F_DIM/16]
    const uint8_t* __restrict__ A_q1,          // [M_tok, F_DIM/2]
    const uint8_t* __restrict__ A_sf1,         // [M_tok, F_DIM/16]
    const float* __restrict__ A_row_scale,     // [M_tok]
    const uint8_t* __restrict__ W_q,           // [E_tot, D_DIM, F_DIM/2]
    const uint8_t* __restrict__ W_sf,          // [E_tot, D_DIM, F_DIM/16]
    const float* __restrict__ W_g_scale,       // [E_tot] or [1]
    __nv_bfloat16* __restrict__ Out_bf16,      // [M_tok, D_DIM]
    const int32_t* __restrict__ RowOffsets,
    const int32_t* __restrict__ TileOffsets,
    int expert_base,
    int num_experts,
    int D_DIM,
    int F_DIM,
    bool per_expert_wscale) {
  const int pid_m = blockIdx.x;
  const int tot_tiles = TileOffsets[num_experts];
  if (pid_m >= tot_tiles) return;

  const int e_loc = find_expert_bsearch_dev(pid_m, TileOffsets, num_experts);
  const int r_start = RowOffsets[e_loc] + (pid_m - TileOffsets[e_loc]) * 64;
  const int r_end = RowOffsets[e_loc + 1];
  if (r_start >= r_end) return;

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int grp = lane >> 2;
  const int tid_g = lane & 3;
  const int warp_m = warp_id >> 1;
  const int warp_n = warp_id & 1;

  const int n_cta_base = blockIdx.y * 64;
  const int64_t e_glob = static_cast<int64_t>(expert_base + e_loc);
  const int F2 = F_DIM >> 1;
  const int G16 = F_DIM >> 4;
  const int num_blks = F_DIM >> 7;

  const uint8_t* Wq_e = W_q + e_glob * D_DIM * F2;
  const uint8_t* Wsf_e = W_sf + e_glob * D_DIM * G16;
  const float w_gs = per_expert_wscale ? W_g_scale[e_glob] : W_g_scale[0];

  __shared__ alignas(16) uint4 s_A0[64][4];
  __shared__ alignas(16) uint4 s_A1[kTwoSlice ? 64 : 1][4];
  __shared__ alignas(16) uint4 s_Wd[64][4];
  __shared__ alignas(8)  uint2 s_SA0[64];
  __shared__ alignas(8)  uint2 s_SA1[kTwoSlice ? 64 : 1];
  __shared__ alignas(8)  uint2 s_SWd[64];

  float acc[2][4][4];
#pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
#pragma unroll
      for (int c = 0; c < 4; ++c) acc[mi][ni][c] = 0.0f;
    }
  }

  for (int blk = 0; blk < num_blks; ++blk) {
    const int k_byte = blk * 64;
    const int k_sf = blk * 8;

#pragma unroll
    for (int step = 0; step < 2; ++step) {
      const int idx = tid + step * 128;
      const int r = idx >> 2;
      const int c4 = idx & 3;
      const int c4_sw = c4 ^ ((r >> 1) & 3);
      const int m_row = r_start + r;
      const bool m_ok = (m_row < r_end);

      s_A0[r][c4_sw] = m_ok
          ? *reinterpret_cast<const uint4*>(A_q0 + static_cast<int64_t>(m_row) * F2 + k_byte + c4 * 16)
          : make_uint4(0u, 0u, 0u, 0u);
      if constexpr (kTwoSlice) {
        s_A1[r][c4_sw] = m_ok
            ? *reinterpret_cast<const uint4*>(A_q1 + static_cast<int64_t>(m_row) * F2 + k_byte + c4 * 16)
            : make_uint4(0u, 0u, 0u, 0u);
      }

      const int nd_row = n_cta_base + r;
      s_Wd[r][c4_sw] = (nd_row < D_DIM)
          ? ld_stream_u4(Wq_e + static_cast<int64_t>(nd_row) * F2 + k_byte + c4 * 16)
          : make_uint4(0u, 0u, 0u, 0u);
    }

    if (tid < 64) {
      const int m_row = r_start + tid;
      const bool m_ok = (m_row < r_end);
      s_SA0[tid] = m_ok
          ? *reinterpret_cast<const uint2*>(A_sf0 + static_cast<int64_t>(m_row) * G16 + k_sf)
          : make_uint2(0u, 0u);
      if constexpr (kTwoSlice) {
        s_SA1[tid] = m_ok
            ? *reinterpret_cast<const uint2*>(A_sf1 + static_cast<int64_t>(m_row) * G16 + k_sf)
            : make_uint2(0u, 0u);
      }
    } else {
      const int r = tid - 64;
      const int nd_row = n_cta_base + r;
      s_SWd[r] = (nd_row < D_DIM)
          ? *reinterpret_cast<const uint2*>(Wsf_e + static_cast<int64_t>(nd_row) * G16 + k_sf)
          : make_uint2(0u, 0u);
    }
    __syncthreads();

    uint32_t a0_r[2][4];
    uint32_t a1_r[2][4];
    uint2 sa0_p[2];
    uint32_t a0_s2[kTwoSlice ? 2 : 1][4];
    uint32_t a1_s2[kTwoSlice ? 2 : 1][4];
    uint2 sa1_p[kTwoSlice ? 2 : 1];

#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
      const int ar0 = warp_m * 32 + mi * 16 + grp;
      const int ar1 = ar0 + 8;
      uint4 av0 = s_A0[ar0][tid_g ^ ((ar0 >> 1) & 3)];
      uint4 av1 = s_A0[ar1][tid_g ^ ((ar1 >> 1) & 3)];
      transpose_4x4(av0, tid_g, a0_r[mi][0], a0_r[mi][2], a1_r[mi][0], a1_r[mi][2]);
      transpose_4x4(av1, tid_g, a0_r[mi][1], a0_r[mi][3], a1_r[mi][1], a1_r[mi][3]);
      sa0_p[mi] = s_SA0[ar0 + (tid_g & 1) * 8];
      if constexpr (kTwoSlice) {
        uint4 bv0 = s_A1[ar0][tid_g ^ ((ar0 >> 1) & 3)];
        uint4 bv1 = s_A1[ar1][tid_g ^ ((ar1 >> 1) & 3)];
        transpose_4x4(bv0, tid_g, a0_s2[mi][0], a0_s2[mi][2], a1_s2[mi][0], a1_s2[mi][2]);
        transpose_4x4(bv1, tid_g, a0_s2[mi][1], a0_s2[mi][3], a1_s2[mi][1], a1_s2[mi][3]);
        sa1_p[mi] = s_SA1[ar0 + (tid_g & 1) * 8];
      }
    }

#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
      const int br = warp_n * 32 + ni * 8 + grp;
      uint4 wdv = s_Wd[br][tid_g ^ ((br >> 1) & 3)];
      uint32_t bd0_0, bd1_0, bd0_1, bd1_1;
      transpose_4x4(wdv, tid_g, bd0_0, bd1_0, bd0_1, bd1_1);
      uint2 sbd = s_SWd[br];

#pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
        nvfp4_mma_m16n8k64(
            acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3],
            a0_r[mi][0], a0_r[mi][1], a0_r[mi][2], a0_r[mi][3],
            bd0_0, bd1_0, sa0_p[mi].x, sbd.x);
        nvfp4_mma_m16n8k64(
            acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3],
            a1_r[mi][0], a1_r[mi][1], a1_r[mi][2], a1_r[mi][3],
            bd0_1, bd1_1, sa0_p[mi].y, sbd.y);

        if constexpr (kTwoSlice) {
          nvfp4_mma_m16n8k64(
              acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3],
              a0_s2[mi][0], a0_s2[mi][1], a0_s2[mi][2], a0_s2[mi][3],
              bd0_0, bd1_0, sa1_p[mi].x, sbd.x);
          nvfp4_mma_m16n8k64(
              acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3],
              a1_s2[mi][0], a1_s2[mi][1], a1_s2[mi][2], a1_s2[mi][3],
              bd0_1, bd1_1, sa1_p[mi].y, sbd.y);
        }
      }
    }

    if (blk + 1 < num_blks) __syncthreads();
  }

#pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
    const int64_t m0 = static_cast<int64_t>(r_start + warp_m * 32 + mi * 16 + grp);
    const int64_t m1 = m0 + 8;
    const bool ok0 = (m0 < r_end);
    const bool ok1 = (m1 < r_end);
    const float sc0 = ok0 ? (A_row_scale[m0] * w_gs) : 0.0f;
    const float sc1 = ok1 ? (A_row_scale[m1] * w_gs) : 0.0f;

#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
      const int n_col = n_cta_base + warp_n * 32 + ni * 8 + tid_g * 2;
      if (n_col + 1 < D_DIM) {
        if (ok0) {
          *reinterpret_cast<__nv_bfloat162*>(Out_bf16 + m0 * D_DIM + n_col) =
              __floats2bfloat162_rn(acc[mi][ni][0] * sc0, acc[mi][ni][1] * sc0);
        }
        if (ok1) {
          *reinterpret_cast<__nv_bfloat162*>(Out_bf16 + m1 * D_DIM + n_col) =
              __floats2bfloat162_rn(acc[mi][ni][2] * sc1, acc[mi][ni][3] * sc1);
        }
      }
    }
  }
}

// ============================================================================
// 5. 512B-Coalesced L2::256B Native-BF16-MMA FP8 W8A16 Linear (M = 1..32)
//    (Zero activation quantization error on small modality slices + arbitrary N)
// ============================================================================

template <int M_TILES, bool BLOCK_SCALE, bool USE_PDL>
__global__ __launch_bounds__(128)
void rba_fp8_512b_r8_sk1_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_fp8_e4m3* __restrict__ w,
    const float* __restrict__ w_scale,
    __nv_bfloat16* __restrict__ out,
    int M, int N, int K) {
  constexpr int M_PAD = M_TILES * 8;
  constexpr int K_WARPS = 4;
  constexpr int BLOCK_SIZE = 128;

  __shared__ alignas(16) uint4 s_W[8][32];
  __shared__ alignas(16) uint4 s_X[M_PAD][64];
  __shared__ float s_red[K_WARPS][8][M_PAD];

  const int tid     = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane    = tid & 31;
  const int g       = lane >> 2;
  const int t       = lane & 3;
  const int g_par   = g & 1;

  const int n_cta_base = blockIdx.x * 8;
  const int k_tiles    = K >> 9;
  const int k_blks     = K >> 7;

  const uint4* x_g = reinterpret_cast<const uint4*>(x);
  const uint4* w_g = reinterpret_cast<const uint4*>(w);
  const int x_u4_stride = K >> 3;
  const int w_u4_stride = K >> 4;

  float acc[M_TILES][2];
#pragma unroll
  for (int mt = 0; mt < M_TILES; ++mt) {
    acc[mt][0] = 0.0f;
    acc[mt][1] = 0.0f;
  }

  uint4 w_reg0, w_reg1;
  {
    int nr0 = n_cta_base + warp_id;
    int nr1 = n_cta_base + warp_id + 4;
    w_reg0 = (nr0 < N) ? ld_stream_u4(w_g + static_cast<int64_t>(nr0) * w_u4_stride + lane) : make_uint4(0,0,0,0);
    w_reg1 = (nr1 < N) ? ld_stream_u4(w_g + static_cast<int64_t>(nr1) * w_u4_stride + lane) : make_uint4(0,0,0,0);
  }

  for (int kt = 0; kt < k_tiles; ++kt) {
    s_W[warp_id    ][lane ^ ((warp_id & 1) << 2)] = w_reg0;
    s_W[warp_id + 4][lane ^ ((warp_id & 1) << 2)] = w_reg1;

    const int x_col_base = kt * 64;
    const int total_xv   = M_PAD * 64;
#pragma unroll
    for (int i = tid; i < total_xv; i += BLOCK_SIZE) {
      const int m     = i >> 6;
      const int v     = i & 63;
      const int chunk = v >> 3;
      const int t_o   = (v >> 1) & 3;
      const int h_o   = v & 1;
      const int dst   = (chunk << 3) | ((h_o ^ (m & 1)) << 2) | t_o;
      s_X[m][dst] = (m < M)
          ? __ldg(x_g + static_cast<int64_t>(m) * x_u4_stride + x_col_base + v)
          : make_uint4(0, 0, 0, 0);
    }
    __syncthreads();

    if (kt + 1 < k_tiles) {
      if constexpr (USE_PDL) {
        if ((k_tiles >= 4 && kt + 3 == k_tiles) || (k_tiles < 4 && kt + 2 == k_tiles)) pdl_launch();
      }
      const int w_col_nxt = (kt + 1) * 32 + lane;
      int nr0 = n_cta_base + warp_id;
      int nr1 = n_cta_base + warp_id + 4;
      w_reg0 = (nr0 < N) ? ld_stream_u4(w_g + static_cast<int64_t>(nr0) * w_u4_stride + w_col_nxt) : make_uint4(0,0,0,0);
      w_reg1 = (nr1 < N) ? ld_stream_u4(w_g + static_cast<int64_t>(nr1) * w_u4_stride + w_col_nxt) : make_uint4(0,0,0,0);
    }

    const int c0 = warp_id * 2;
    float blk_acc[M_TILES][2];
    if constexpr (BLOCK_SCALE) {
#pragma unroll
      for (int mt = 0; mt < M_TILES; ++mt) {
        blk_acc[mt][0] = 0.0f;
        blk_acc[mt][1] = 0.0f;
      }
    }

#pragma unroll
    for (int ci = 0; ci < 2; ++ci) {
      const int c = c0 + ci;
      const uint4 w_lo = s_W[g][(c * 4 + t) ^ (g_par << 2)];
      auto& dst_acc = BLOCK_SCALE ? blk_acc : acc;
      {
        uint32_t a_lo[4];
        dequant_fp8x8_to_bf16x2x4_fast(w_lo.x, w_lo.y, a_lo);
        const int x_idx0 = (c << 3) | ((0 ^ g_par) << 2) | t;
#pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
          uint4 xv = s_X[mt * 8 + g][x_idx0];
          float d2 = 0.f, d3 = 0.f;
          mma_m16n8k16_bf16(dst_acc[mt][0], dst_acc[mt][1], d2, d3,
                            a_lo[0], 0u, a_lo[1], 0u, xv.x, xv.y);
          mma_m16n8k16_bf16(dst_acc[mt][0], dst_acc[mt][1], d2, d3,
                            a_lo[2], 0u, a_lo[3], 0u, xv.z, xv.w);
        }
      }
      {
        uint32_t a_lo[4];
        dequant_fp8x8_to_bf16x2x4_fast(w_lo.z, w_lo.w, a_lo);
        const int x_idx1 = (c << 3) | ((1 ^ g_par) << 2) | t;
#pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
          uint4 xv = s_X[mt * 8 + g][x_idx1];
          float d2 = 0.f, d3 = 0.f;
          mma_m16n8k16_bf16(dst_acc[mt][0], dst_acc[mt][1], d2, d3,
                            a_lo[0], 0u, a_lo[1], 0u, xv.x, xv.y);
          mma_m16n8k16_bf16(dst_acc[mt][0], dst_acc[mt][1], d2, d3,
                            a_lo[2], 0u, a_lo[3], 0u, xv.z, xv.w);
        }
      }
    }

    if constexpr (BLOCK_SCALE) {
      const int nr = n_cta_base + g;
      const float sc = (nr < N) ? __ldg(w_scale + static_cast<int64_t>(nr >> 7) * k_blks + kt * 4 + warp_id) : 0.0f;
#pragma unroll
      for (int mt = 0; mt < M_TILES; ++mt) {
        acc[mt][0] = fmaf(blk_acc[mt][0], sc, acc[mt][0]);
        acc[mt][1] = fmaf(blk_acc[mt][1], sc, acc[mt][1]);
      }
    }

    if (kt + 1 < k_tiles) __syncthreads();
  }

#pragma unroll
  for (int mt = 0; mt < M_TILES; ++mt) {
    s_red[warp_id][g][mt * 8 + 2 * t]     = acc[mt][0];
    s_red[warp_id][g][mt * 8 + 2 * t + 1] = acc[mt][1];
  }
  __syncthreads();

  constexpr int total_pad = M_PAD * 8;
  for (int idx = tid; idx < total_pad; idx += BLOCK_SIZE) {
    const int m  = idx >> 3;
    const int rr = idx & 7;
    const int nr = n_cta_base + rr;
    float v = 0.0f;
    if (m < M && nr < N) {
      float sum = (s_red[0][rr][m] + s_red[1][rr][m]) + (s_red[2][rr][m] + s_red[3][rr][m]);
      v = BLOCK_SCALE ? sum : (sum * __ldg(w_scale + nr));
    }
    float f0 = v;
    float f1 = __shfl_down_sync(0xFFFFFFFFu, v, 1, 8);
    float f2 = __shfl_down_sync(0xFFFFFFFFu, v, 2, 8);
    float f3 = __shfl_down_sync(0xFFFFFFFFu, v, 3, 8);
    float f4 = __shfl_down_sync(0xFFFFFFFFu, v, 4, 8);
    float f5 = __shfl_down_sync(0xFFFFFFFFu, v, 5, 8);
    float f6 = __shfl_down_sync(0xFFFFFFFFu, v, 6, 8);
    float f7 = __shfl_down_sync(0xFFFFFFFFu, v, 7, 8);
    if (m < M && rr == 0 && (n_cta_base + 8 <= N)) {
      __nv_bfloat162 b0 = __floats2bfloat162_rn(f0, f1);
      __nv_bfloat162 b1 = __floats2bfloat162_rn(f2, f3);
      __nv_bfloat162 b2 = __floats2bfloat162_rn(f4, f5);
      __nv_bfloat162 b3 = __floats2bfloat162_rn(f6, f7);
      uint4 u4{*reinterpret_cast<const uint32_t*>(&b0), *reinterpret_cast<const uint32_t*>(&b1),
               *reinterpret_cast<const uint32_t*>(&b2), *reinterpret_cast<const uint32_t*>(&b3)};
      if constexpr (USE_PDL) st_cg_u4(reinterpret_cast<uint4*>(out + static_cast<int64_t>(m) * N + n_cta_base), u4);
      else                   *reinterpret_cast<uint4*>(out + static_cast<int64_t>(m) * N + n_cta_base) = u4;
    }
  }
  if constexpr (USE_PDL) {
    if (k_tiles <= 1) pdl_launch();
  }
}

template <int WARPS_PER_CTA, bool BLOCK_SCALE, bool USE_PDL>
__global__ __launch_bounds__(WARPS_PER_CTA * 32)
void rba_fp8_m1_stream_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_fp8_e4m3* __restrict__ w,
    const float* __restrict__ w_scale,
    __nv_bfloat16* __restrict__ out,
    int N, int K) {
  const int warp_id = threadIdx.x >> 5;
  const int lane    = threadIdx.x & 31;
  const int n       = blockIdx.x * WARPS_PER_CTA + warp_id;
  if (n >= N) return;

  const uint4* w_row = reinterpret_cast<const uint4*>(w + static_cast<int64_t>(n) * K);
  const uint4* x_row = reinterpret_cast<const uint4*>(x);
  const int num_steps = K >> 9;
  const int k_blks    = K >> 7;

  float acc0 = 0.0f, acc1 = 0.0f;
  uint4 wv_cur = ld_stream_u4(w_row + lane);
  for (int s = 0; s < num_steps; ++s) {
    uint4 wv_nxt;
    if (s + 1 < num_steps) wv_nxt = ld_stream_u4(w_row + (s + 1) * 32 + lane);
    const int x_u4_base = (s * 32 + lane) * 2;
    uint4 xv0 = __ldg(x_row + x_u4_base + 0);
    uint4 xv1 = __ldg(x_row + x_u4_base + 1);

    uint32_t bf0[4], bf1[4];
    dequant_fp8x8_to_bf16x2x4_fast(wv_cur.x, wv_cur.y, bf0);
    dequant_fp8x8_to_bf16x2x4_fast(wv_cur.z, wv_cur.w, bf1);
    const __nv_bfloat162* xp0 = reinterpret_cast<const __nv_bfloat162*>(&xv0);
    const __nv_bfloat162* xp1 = reinterpret_cast<const __nv_bfloat162*>(&xv1);

    float b0 = 0.0f, b1 = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      __nv_bfloat162 wb0, wb1;
      memcpy(&wb0, &bf0[i], 4);
      memcpy(&wb1, &bf1[i], 4);
      float2 wf0 = __bfloat1622float2(wb0);
      float2 xf0 = __bfloat1622float2(xp0[i]);
      b0 = fmaf(xf0.x, wf0.x, b0);
      b1 = fmaf(xf0.y, wf0.y, b1);

      float2 wf1 = __bfloat1622float2(wb1);
      float2 xf1 = __bfloat1622float2(xp1[i]);
      b0 = fmaf(xf1.x, wf1.x, b0);
      b1 = fmaf(xf1.y, wf1.y, b1);
    }

    if constexpr (BLOCK_SCALE) {
      const float sc = __ldg(w_scale + static_cast<int64_t>(n >> 7) * k_blks + s * 4 + (lane >> 3));
      acc0 = fmaf(b0 + b1, sc, acc0);
    } else {
      acc0 += b0;
      acc1 += b1;
    }

    if (s + 1 < num_steps) wv_cur = wv_nxt;
  }

  float sum = acc0 + acc1;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xFFFFFFFFu, sum, off);
  if (lane == 0) {
    out[n] = __float2bfloat16_rn(BLOCK_SCALE ? sum : (sum * __ldg(w_scale + n)));
  }
  if constexpr (USE_PDL) pdl_launch();
}

template <typename KernelT, typename... Args>
void launch_pdl_ex(KernelT kernel, dim3 grid, dim3 block, cudaStream_t stream, bool use_pdl, Args... args) {
  cudaLaunchConfig_t config = {};
  config.gridDim = grid;
  config.blockDim = block;
  config.dynamicSmemBytes = 0;
  config.stream = stream;
  cudaLaunchAttribute attr;
  if (use_pdl) {
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    config.attrs = &attr;
    config.numAttrs = 1;
  }
  cudaError_t err = cudaLaunchKernelEx(&config, kernel, args...);
  TORCH_CHECK(err == cudaSuccess, "cudaLaunchKernelEx failed: ", cudaGetErrorString(err));
}

template <bool BS, bool PDL>
void dispatch_fp8_m1(
    const __nv_bfloat16* xp, const __nv_fp8_e4m3* wp, const float* wsp, __nv_bfloat16* op,
    int N, int K, cudaStream_t stream) {
  if (K >= 6144 || N == 2560) {
    launch_pdl_ex(rba_fp8_m1_stream_kernel<8, BS, PDL>,
                  dim3((N + 7) / 8), dim3(256), stream, PDL, xp, wp, wsp, op, N, K);
  } else {
    launch_pdl_ex(rba_fp8_m1_stream_kernel<4, BS, PDL>,
                  dim3((N + 3) / 4), dim3(128), stream, PDL, xp, wp, wsp, op, N, K);
  }
}

template <int MT, bool BS, bool PDL>
void dispatch_fp8_r8(
    const __nv_bfloat16* xp, const __nv_fp8_e4m3* wp, const float* wsp, __nv_bfloat16* op,
    int M, int N, int K, cudaStream_t stream) {
  launch_pdl_ex(rba_fp8_512b_r8_sk1_kernel<MT, BS, PDL>,
                dim3((N + 7) / 8), dim3(128), stream, PDL, xp, wp, wsp, op, M, N, K);
}

int get_cached_major(int dev) {
  static int8_t major_cache[16] = {0};
  if (dev >= 0 && dev < 16) {
    if (major_cache[dev] == 0) {
      const auto* prop = at::cuda::getDeviceProperties(dev);
      major_cache[dev] = static_cast<int8_t>(prop->major);
    }
    return static_cast<int>(major_cache[dev]);
  }
  return at::cuda::getCurrentDeviceProperties()->major;
}

}  // namespace

// ============================================================================
// 6. C++ / PyBind11 Extension Entry Points
// ============================================================================

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> quantize_nvfp4_weight_b16(
    torch::Tensor w_bf16,
    c10::optional<torch::Tensor> awq_col_weight_opt = c10::nullopt,
    c10::optional<torch::Tensor> col_scale_opt = c10::nullopt) {
  const at::cuda::OptionalCUDAGuard device_guard(device_of(w_bf16));
  TORCH_CHECK(w_bf16.is_cuda() && w_bf16.is_contiguous() && w_bf16.scalar_type() == torch::kBFloat16,
              "w_bf16 must be contiguous CUDA bfloat16");
  TORCH_CHECK(w_bf16.dim() == 3 && (w_bf16.size(2) % 16) == 0,
              "w_bf16 must be 3D [E, N, K] with K % 16 == 0");

  const int64_t E = w_bf16.size(0);
  const int64_t N = w_bf16.size(1);
  const int64_t K = w_bf16.size(2);
  auto dev = w_bf16.device();

  auto q_out = torch::empty({E, N, K / 2}, torch::TensorOptions().dtype(torch::kUInt8).device(dev));
  auto s_out = torch::empty({E, N, K / 16}, torch::TensorOptions().dtype(torch::kFloat8_e4m3fn).device(dev));
  auto g_scale = torch::empty({E}, torch::TensorOptions().dtype(torch::kFloat32).device(dev));
  if (E == 0 || N == 0 || K == 0) {
    return std::make_tuple(q_out, s_out, g_scale);
  }

  torch::Tensor awq_buf;
  const float* awq_ptr = nullptr;
  int64_t awq_experts_per_head = E;
  if (awq_col_weight_opt.has_value() && awq_col_weight_opt->defined() && awq_col_weight_opt->numel() > 0) {
    const torch::Tensor& awq_in = *awq_col_weight_opt;
    TORCH_CHECK(awq_in.is_cuda() && awq_in.device() == dev, "awq_col_weight must be on the same CUDA device as w_bf16");
    TORCH_CHECK(
        (awq_in.dim() == 1 && awq_in.size(0) == K) ||
        (awq_in.dim() == 2 && awq_in.size(1) == K && awq_in.size(0) >= 1 && (E % awq_in.size(0)) == 0),
        "awq_col_weight must have shape [K] or [lH, K] with E % lH == 0");
    const int64_t h_cnt = (awq_in.dim() == 1) ? 1 : awq_in.size(0);
    awq_experts_per_head = E / h_cnt;
    awq_buf = (awq_in.scalar_type() == torch::kFloat32 && awq_in.is_contiguous())
        ? awq_in
        : awq_in.to(torch::kFloat32).contiguous();
    awq_ptr = awq_buf.data_ptr<float>();
  }

  torch::Tensor sc_buf;
  const float* sc_ptr = nullptr;
  int64_t scale_experts_per_head = E;
  if (col_scale_opt.has_value() && col_scale_opt->defined() && col_scale_opt->numel() > 0) {
    const torch::Tensor& sc_in = *col_scale_opt;
    TORCH_CHECK(sc_in.is_cuda() && sc_in.device() == dev, "col_scale must be on the same CUDA device as w_bf16");
    TORCH_CHECK(
        (sc_in.dim() == 1 && sc_in.size(0) == K) ||
        (sc_in.dim() == 2 && sc_in.size(1) == K && sc_in.size(0) >= 1 && (E % sc_in.size(0)) == 0),
        "col_scale must have shape [K] or [lH, K] with E % lH == 0");
    const int64_t h_cnt = (sc_in.dim() == 1) ? 1 : sc_in.size(0);
    scale_experts_per_head = E / h_cnt;
    sc_buf = (sc_in.scalar_type() == torch::kFloat32 && sc_in.is_contiguous())
        ? sc_in
        : sc_in.to(torch::kFloat32).contiguous();
    sc_ptr = sc_buf.data_ptr<float>();
  }

  auto amax_u32 = torch::zeros({E}, torch::TensorOptions().dtype(torch::kInt32).device(dev));
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  const int64_t elems_per_e = N * K;
  const int grid_x_amax = static_cast<int>(std::min<int64_t>((elems_per_e / 8 + 255) / 256, 64));
  expert_amax_u32_kernel<<<dim3(std::max(grid_x_amax, 1), static_cast<unsigned>(E)), 256, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(w_bf16.data_ptr<at::BFloat16>()),
      sc_ptr,
      reinterpret_cast<uint32_t*>(amax_u32.data_ptr<int32_t>()),
      elems_per_e,
      K,
      scale_experts_per_head);

  finalize_expert_gscale_kernel<<<(static_cast<int>(E) + 255) / 256, 256, 0, stream>>>(
      reinterpret_cast<const uint32_t*>(amax_u32.data_ptr<int32_t>()),
      g_scale.data_ptr<float>(),
      static_cast<int>(E));

  const int64_t blocks_per_row = K / 16;
  const int64_t blocks_per_e = N * blocks_per_row;
  const int64_t total_blocks = E * blocks_per_e;
  quantize_nvfp4_weight_b16_mse_kernel<<<static_cast<unsigned>((total_blocks + 255) / 256), 256, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(w_bf16.data_ptr<at::BFloat16>()),
      g_scale.data_ptr<float>(),
      awq_ptr,
      sc_ptr,
      reinterpret_cast<uint2*>(q_out.data_ptr<uint8_t>()),
      reinterpret_cast<uint8_t*>(s_out.data_ptr()),
      blocks_per_e,
      blocks_per_row,
      total_blocks,
      awq_experts_per_head,
      scale_experts_per_head);

  return std::make_tuple(q_out, s_out, g_scale);
}

std::tuple<torch::Tensor, torch::Tensor> quantize_mxfp4_weight_b32(torch::Tensor w_bf16) {
  const at::cuda::OptionalCUDAGuard device_guard(device_of(w_bf16));
  TORCH_CHECK(w_bf16.is_cuda() && w_bf16.is_contiguous() && w_bf16.scalar_type() == torch::kBFloat16,
              "w_bf16 must be contiguous CUDA bfloat16");
  TORCH_CHECK(w_bf16.dim() == 3 && (w_bf16.size(2) % 32) == 0,
              "w_bf16 must be 3D [E, N, K] with K % 32 == 0");

  const int64_t E = w_bf16.size(0);
  const int64_t N = w_bf16.size(1);
  const int64_t K = w_bf16.size(2);
  auto dev = w_bf16.device();

  auto q_tmp = torch::empty({E, N, K / 2}, torch::TensorOptions().dtype(torch::kUInt8).device(dev));
  auto s_e8 = torch::empty({E, N, K / 32}, torch::TensorOptions().dtype(torch::kUInt8).device(dev));
  const int64_t total_b32 = E * N * (K / 32);
  if (total_b32 > 0) {
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    quantize_mxfp4_weight_b32_e8m0_kernel<<<static_cast<unsigned>((total_b32 + 255) / 256), 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(w_bf16.data_ptr<at::BFloat16>()),
        reinterpret_cast<uint4*>(q_tmp.data_ptr<uint8_t>()),
        s_e8.data_ptr<uint8_t>(),
        total_b32);
  }
  return std::make_tuple(q_tmp.transpose(1, 2).contiguous(), s_e8);
}

std::tuple<torch::Tensor, torch::Tensor> quantize_fp8_group128(torch::Tensor x_bf16) {
  const at::cuda::OptionalCUDAGuard device_guard(device_of(x_bf16));
  TORCH_CHECK(x_bf16.is_cuda() && x_bf16.is_contiguous() && x_bf16.scalar_type() == torch::kBFloat16,
              "x_bf16 must be contiguous CUDA bfloat16");
  const int ndim = x_bf16.dim();
  TORCH_CHECK((ndim == 2 || ndim == 3) && (x_bf16.size(-1) % 128) == 0,
              "x_bf16 last dim must divide by 128");

  auto q_out = torch::empty_like(x_bf16, x_bf16.options().dtype(torch::kFloat8_e4m3fn));
  std::vector<int64_t> s_shape;
  for (int i = 0; i < ndim - 1; ++i) s_shape.push_back(x_bf16.size(i));
  s_shape.push_back(x_bf16.size(-1) / 128);
  auto s_out = torch::empty(s_shape, x_bf16.options().dtype(torch::kFloat32));

  const int64_t total_groups = x_bf16.numel() / 128;
  if (total_groups > 0) {
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    quantize_fp8_group128_kernel<<<static_cast<unsigned>((total_groups + 7) / 8), 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x_bf16.data_ptr<at::BFloat16>()),
        reinterpret_cast<uint32_t*>(q_out.data_ptr()),
        s_out.data_ptr<float>(),
        total_groups);
  }
  return std::make_tuple(q_out, s_out);
}

std::tuple<torch::Tensor, torch::Tensor> quantize_fp8_per_row_pad16(torch::Tensor x_bf16, bool pad_to_16) {
  const at::cuda::OptionalCUDAGuard device_guard(device_of(x_bf16));
  TORCH_CHECK(x_bf16.is_cuda() && x_bf16.is_contiguous() && x_bf16.scalar_type() == torch::kBFloat16 && x_bf16.dim() == 2,
              "x_bf16 must be 2D contiguous CUDA bfloat16");
  const int64_t M = x_bf16.size(0);
  const int64_t K = x_bf16.size(1);
  TORCH_CHECK((K % 8) == 0, "K must be a multiple of 8");
  const int64_t Mp = pad_to_16 ? (((M + 15) / 16) * 16) : M;

  auto q_out = torch::empty({Mp, K}, x_bf16.options().dtype(torch::kFloat8_e4m3fn));
  auto s_out = torch::empty({Mp, 1}, x_bf16.options().dtype(torch::kFloat32));
  if (Mp > 0) {
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    quantize_fp8_per_row_pad_kernel<<<static_cast<unsigned>(Mp), 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x_bf16.data_ptr<at::BFloat16>()),
        reinterpret_cast<uint2*>(q_out.data_ptr()),
        s_out.data_ptr<float>(),
        static_cast<int>(M),
        static_cast<int>(Mp),
        static_cast<int>(K));
  }
  return std::make_tuple(q_out, s_out);
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor> quantize_act_nvfp4_b16(
    torch::Tensor x_bf16, bool two_slice) {
  const at::cuda::OptionalCUDAGuard device_guard(device_of(x_bf16));
  TORCH_CHECK(x_bf16.is_cuda() && x_bf16.is_contiguous() && x_bf16.scalar_type() == torch::kBFloat16 && x_bf16.dim() == 2,
              "x_bf16 must be 2D contiguous CUDA bfloat16");
  const int64_t M = x_bf16.size(0);
  const int64_t K = x_bf16.size(1);
  TORCH_CHECK((K % 16) == 0, "K must be divisible by 16");
  auto dev = x_bf16.device();

  auto q0 = torch::empty({M, K / 2}, torch::TensorOptions().dtype(torch::kUInt8).device(dev));
  auto sf0 = torch::empty({M, K / 16}, torch::TensorOptions().dtype(torch::kUInt8).device(dev));
  torch::Tensor q1, sf1;
  if (two_slice) {
    q1 = torch::empty({M, K / 2}, torch::TensorOptions().dtype(torch::kUInt8).device(dev));
    sf1 = torch::empty({M, K / 16}, torch::TensorOptions().dtype(torch::kUInt8).device(dev));
  } else {
    q1 = torch::empty({0}, torch::TensorOptions().dtype(torch::kUInt8).device(dev));
    sf1 = torch::empty({0}, torch::TensorOptions().dtype(torch::kUInt8).device(dev));
  }
  auto row_scale = torch::empty({M}, torch::TensorOptions().dtype(torch::kFloat32).device(dev));

  if (M > 0) {
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const auto* xp = reinterpret_cast<const __nv_bfloat16*>(x_bf16.data_ptr<at::BFloat16>());
    auto* q0p = reinterpret_cast<uint2*>(q0.data_ptr<uint8_t>());
    auto* sf0p = sf0.data_ptr<uint8_t>();
    auto* q1p = two_slice ? reinterpret_cast<uint2*>(q1.data_ptr<uint8_t>()) : nullptr;
    auto* sf1p = two_slice ? sf1.data_ptr<uint8_t>() : nullptr;
    float* rsp = row_scale.data_ptr<float>();

    if (K == 512) {
      unsigned grid = static_cast<unsigned>((M + 3) / 4);
      if (two_slice) {
        quantize_act_nvfp4_k512_kernel<true><<<grid, 128, 0, stream>>>(xp, q0p, sf0p, q1p, sf1p, rsp, M);
      } else {
        quantize_act_nvfp4_k512_kernel<false><<<grid, 128, 0, stream>>>(xp, q0p, sf0p, q1p, sf1p, rsp, M);
      }
    } else if (K == 2048) {
      unsigned grid = static_cast<unsigned>(M);
      if (two_slice) {
        quantize_act_nvfp4_k2048_kernel<true><<<grid, 128, 0, stream>>>(xp, q0p, sf0p, q1p, sf1p, rsp, M);
      } else {
        quantize_act_nvfp4_k2048_kernel<false><<<grid, 128, 0, stream>>>(xp, q0p, sf0p, q1p, sf1p, rsp, M);
      }
    } else {
      unsigned grid = static_cast<unsigned>(M);
      if (two_slice) {
        quantize_act_nvfp4_general_kernel<true><<<grid, 128, 0, stream>>>(xp, q0p, sf0p, q1p, sf1p, rsp, M, static_cast<int>(K));
      } else {
        quantize_act_nvfp4_general_kernel<false><<<grid, 128, 0, stream>>>(xp, q0p, sf0p, q1p, sf1p, rsp, M, static_cast<int>(K));
      }
    }
  }
  return std::make_tuple(q0, sf0, q1, sf1, row_scale);
}

torch::Tensor grouped_nvfp4_gate_up_swiglu7(
    torch::Tensor a_q0,
    torch::Tensor a_sf0,
    torch::Tensor a_q1,
    torch::Tensor a_sf1,
    torch::Tensor a_row_scale,
    torch::Tensor w_q,
    torch::Tensor w_sf,
    torch::Tensor w_g_scale,
    torch::Tensor row_offsets,
    torch::Tensor tile_offsets,
    int64_t expert_base,
    int64_t num_experts,
    int64_t f_dim,
    int64_t k_dim,
    int64_t max_tiles,
    bool two_slice) {
  const at::cuda::OptionalCUDAGuard device_guard(device_of(a_q0));
  TORCH_CHECK(get_cached_major(a_q0.get_device()) == 12, "grouped_nvfp4_gate_up_swiglu7 requires SM120");
  TORCH_CHECK((k_dim % 128) == 0 && (f_dim % 64) == 0, "Requires k_dim % 128 == 0 and f_dim % 64 == 0");

  const int64_t M_tok = a_q0.size(0);
  auto out = torch::empty({M_tok, f_dim}, torch::TensorOptions().dtype(torch::kBFloat16).device(a_q0.device()));
  if (M_tok == 0 || max_tiles == 0) return out;

  const bool per_expert_ws = (w_g_scale.numel() > 1);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  dim3 grid(static_cast<unsigned>(max_tiles), static_cast<unsigned>(f_dim / 64));

  const uint8_t* aq0p = a_q0.data_ptr<uint8_t>();
  const uint8_t* asf0p = reinterpret_cast<const uint8_t*>(a_sf0.data_ptr());
  const uint8_t* aq1p = two_slice ? a_q1.data_ptr<uint8_t>() : nullptr;
  const uint8_t* asf1p = two_slice ? reinterpret_cast<const uint8_t*>(a_sf1.data_ptr()) : nullptr;
  const float* arsp = a_row_scale.data_ptr<float>();
  const uint8_t* wqp = w_q.data_ptr<uint8_t>();
  const uint8_t* wsfp = reinterpret_cast<const uint8_t*>(w_sf.data_ptr());
  const float* wgsp = w_g_scale.data_ptr<float>();
  auto* outp = reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>());
  const int32_t* rop = row_offsets.data_ptr<int32_t>();
  const int32_t* top = tile_offsets.data_ptr<int32_t>();

  if (two_slice) {
    grouped_nvfp4_gate_up_swiglu7_sm120_kernel<true><<<grid, 128, 0, stream>>>(
        aq0p, asf0p, aq1p, asf1p, arsp, wqp, wsfp, wgsp, outp, rop, top,
        static_cast<int>(expert_base), static_cast<int>(num_experts),
        static_cast<int>(f_dim), static_cast<int>(k_dim), per_expert_ws);
  } else {
    grouped_nvfp4_gate_up_swiglu7_sm120_kernel<false><<<grid, 128, 0, stream>>>(
        aq0p, asf0p, aq1p, asf1p, arsp, wqp, wsfp, wgsp, outp, rop, top,
        static_cast<int>(expert_base), static_cast<int>(num_experts),
        static_cast<int>(f_dim), static_cast<int>(k_dim), per_expert_ws);
  }
  return out;
}

torch::Tensor grouped_nvfp4_down(
    torch::Tensor a_q0,
    torch::Tensor a_sf0,
    torch::Tensor a_q1,
    torch::Tensor a_sf1,
    torch::Tensor a_row_scale,
    torch::Tensor w_q,
    torch::Tensor w_sf,
    torch::Tensor w_g_scale,
    torch::Tensor row_offsets,
    torch::Tensor tile_offsets,
    int64_t expert_base,
    int64_t num_experts,
    int64_t d_dim,
    int64_t f_dim,
    int64_t max_tiles,
    bool two_slice) {
  const at::cuda::OptionalCUDAGuard device_guard(device_of(a_q0));
  TORCH_CHECK(get_cached_major(a_q0.get_device()) == 12, "grouped_nvfp4_down requires SM120");
  TORCH_CHECK((f_dim % 128) == 0 && (d_dim % 64) == 0, "Requires f_dim % 128 == 0 and d_dim % 64 == 0");

  const int64_t M_tok = a_q0.size(0);
  auto out = torch::empty({M_tok, d_dim}, torch::TensorOptions().dtype(torch::kBFloat16).device(a_q0.device()));
  if (M_tok == 0 || max_tiles == 0) return out;

  const bool per_expert_ws = (w_g_scale.numel() > 1);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  dim3 grid(static_cast<unsigned>(max_tiles), static_cast<unsigned>(d_dim / 64));

  const uint8_t* aq0p = a_q0.data_ptr<uint8_t>();
  const uint8_t* asf0p = reinterpret_cast<const uint8_t*>(a_sf0.data_ptr());
  const uint8_t* aq1p = two_slice ? a_q1.data_ptr<uint8_t>() : nullptr;
  const uint8_t* asf1p = two_slice ? reinterpret_cast<const uint8_t*>(a_sf1.data_ptr()) : nullptr;
  const float* arsp = a_row_scale.data_ptr<float>();
  const uint8_t* wqp = w_q.data_ptr<uint8_t>();
  const uint8_t* wsfp = reinterpret_cast<const uint8_t*>(w_sf.data_ptr());
  const float* wgsp = w_g_scale.data_ptr<float>();
  auto* outp = reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>());
  const int32_t* rop = row_offsets.data_ptr<int32_t>();
  const int32_t* top = tile_offsets.data_ptr<int32_t>();

  if (two_slice) {
    grouped_nvfp4_down_sm120_kernel<true><<<grid, 128, 0, stream>>>(
        aq0p, asf0p, aq1p, asf1p, arsp, wqp, wsfp, wgsp, outp, rop, top,
        static_cast<int>(expert_base), static_cast<int>(num_experts),
        static_cast<int>(d_dim), static_cast<int>(f_dim), per_expert_ws);
  } else {
    grouped_nvfp4_down_sm120_kernel<false><<<grid, 128, 0, stream>>>(
        aq0p, asf0p, aq1p, asf1p, arsp, wqp, wsfp, wgsp, outp, rop, top,
        static_cast<int>(expert_base), static_cast<int>(num_experts),
        static_cast<int>(d_dim), static_cast<int>(f_dim), per_expert_ws);
  }
  return out;
}

torch::Tensor fp8_linear_w8a16_512b(
    torch::Tensor x,
    torch::Tensor w_nk,
    torch::Tensor w_scale) {
  const at::cuda::OptionalCUDAGuard device_guard(device_of(x));
  const int M = static_cast<int>(x.size(0));
  const int N = static_cast<int>(w_nk.size(0));
  const int K = static_cast<int>(w_nk.size(1));
  TORCH_CHECK(M >= 1 && M <= 32, "fp8_linear_w8a16_512b requires 1 <= M <= 32");
  TORCH_CHECK(x.size(1) == K && (K % 512) == 0 && (N % 8) == 0,
              "fp8_linear_w8a16_512b requires K % 512 == 0 and N % 8 == 0");
  TORCH_CHECK(x.scalar_type() == torch::kBFloat16 &&
              w_nk.scalar_type() == torch::kFloat8_e4m3fn &&
              w_scale.scalar_type() == torch::kFloat32,
              "fp8_linear_w8a16_512b requires bf16 x, fp8_e4m3fn w_nk, float32 w_scale");
  TORCH_CHECK(x.is_contiguous() && w_nk.is_contiguous() && w_scale.is_contiguous(),
              "fp8_linear_w8a16_512b requires contiguous tensors");

  const bool is_block_scale =
      (w_scale.dim() == 2 && w_scale.size(0) == (N + 127) / 128 && w_scale.size(1) == (K / 128));
  TORCH_CHECK(is_block_scale || (w_scale.numel() == N),
              "fp8_linear_w8a16_512b w_scale must have N elements or [ceil(N/128), K/128]");

  auto out = torch::empty({M, N}, x.options());
  const auto* xp  = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>());
  const auto* wp  = reinterpret_cast<const __nv_fp8_e4m3*>(w_nk.data_ptr());
  const float* wsp = w_scale.data_ptr<float>();
  auto* op        = reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>());

  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const bool use_pdl = (get_cached_major(x.get_device()) >= 9);

  if (M == 1) {
    if (is_block_scale) {
      if (use_pdl) dispatch_fp8_m1<true, true>(xp, wp, wsp, op, N, K, stream);
      else         dispatch_fp8_m1<true, false>(xp, wp, wsp, op, N, K, stream);
    } else {
      if (use_pdl) dispatch_fp8_m1<false, true>(xp, wp, wsp, op, N, K, stream);
      else         dispatch_fp8_m1<false, false>(xp, wp, wsp, op, N, K, stream);
    }
    return out;
  }

  if (M <= 8) {
    if (is_block_scale) {
      if (use_pdl) dispatch_fp8_r8<1, true, true>(xp, wp, wsp, op, M, N, K, stream);
      else         dispatch_fp8_r8<1, true, false>(xp, wp, wsp, op, M, N, K, stream);
    } else {
      if (use_pdl) dispatch_fp8_r8<1, false, true>(xp, wp, wsp, op, M, N, K, stream);
      else         dispatch_fp8_r8<1, false, false>(xp, wp, wsp, op, M, N, K, stream);
    }
  } else if (M <= 16) {
    if (is_block_scale) {
      if (use_pdl) dispatch_fp8_r8<2, true, true>(xp, wp, wsp, op, M, N, K, stream);
      else         dispatch_fp8_r8<2, true, false>(xp, wp, wsp, op, M, N, K, stream);
    } else {
      if (use_pdl) dispatch_fp8_r8<2, false, true>(xp, wp, wsp, op, M, N, K, stream);
      else         dispatch_fp8_r8<2, false, false>(xp, wp, wsp, op, M, N, K, stream);
    }
  } else if (M <= 24) {
    if (is_block_scale) {
      if (use_pdl) dispatch_fp8_r8<3, true, true>(xp, wp, wsp, op, M, N, K, stream);
      else         dispatch_fp8_r8<3, true, false>(xp, wp, wsp, op, M, N, K, stream);
    } else {
      if (use_pdl) dispatch_fp8_r8<3, false, true>(xp, wp, wsp, op, M, N, K, stream);
      else         dispatch_fp8_r8<3, false, false>(xp, wp, wsp, op, M, N, K, stream);
    }
  } else {
    if (is_block_scale) {
      if (use_pdl) dispatch_fp8_r8<4, true, true>(xp, wp, wsp, op, M, N, K, stream);
      else         dispatch_fp8_r8<4, true, false>(xp, wp, wsp, op, M, N, K, stream);
    } else {
      if (use_pdl) dispatch_fp8_r8<4, false, true>(xp, wp, wsp, op, M, N, K, stream);
      else         dispatch_fp8_r8<4, false, false>(xp, wp, wsp, op, M, N, K, stream);
    }
  }
  return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("quantize_nvfp4_weight_b16", &quantize_nvfp4_weight_b16,
        "Hardware SM120 NVFP4 block-16 E4M3 AWQ-weighted MSE weight quantizer with optional SmoothFused col_scale",
        py::arg("w_bf16"),
        py::arg("awq_col_weight") = c10::nullopt,
        py::arg("col_scale") = c10::nullopt);
  m.def("quantize_mxfp4_weight_b32", &quantize_mxfp4_weight_b32,
        "Hardware SM120 MXFP4 block-32 E8M0 MSE weight quantizer (transposed for dot_scaled)");
  m.def("quantize_fp8_group128", &quantize_fp8_group128,
        "Fast warp-shuffle Group-128 FP8 E4M3 weight/activation quantizer");
  m.def("quantize_fp8_per_row_pad16", &quantize_fp8_per_row_pad16,
        "Fast per-row FP8 E4M3 quantizer with optional fused 16-row tail zero-padding");
  m.def("quantize_act_nvfp4_b16", &quantize_act_nvfp4_b16,
        "Single-read dynamic SM120 NVFP4 block-16 E4M3 activation quantizer (1-slice & 2-slice)");
  m.def("grouped_nvfp4_gate_up_swiglu7", &grouped_nvfp4_gate_up_swiglu7,
        "Blackwell SM120 Native mxf4nvf4 Tensor Core Grouped Gate+Up + Fused SwiGLU7");
  m.def("grouped_nvfp4_down", &grouped_nvfp4_down,
        "Blackwell SM120 Native mxf4nvf4 Tensor Core Grouped Down GEMM");
  m.def("fp8_linear_w8a16_512b", &fp8_linear_w8a16_512b,
        "Blackwell SM120 512B-Coalesced L2::256B Native-BF16-MMA FP8 W8A16 Linear (M=1..32)");
}
