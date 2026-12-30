// Blackwell SM120 (`sm_120a`) Fused PDL HyperConnection & Attention Kernels for MAGI-2:
//   1. `mhc_pre_fused_sm120`:
//      - `mhc_rms_proj_splitk_sm120_kernel`: 1-launch multi-modality Split-K (`SK=4`)
//        128-bit `L2::256B` streaming RMSNorm + lossless 2-acc 3-slice BF16 Tensor Core
//        projection (`[T, 24576] -> [4, T, 32]`) with `griddepcontrol` PDL overlap.
//      - `mhc_splitk_gates_sinkhorn_sm120_kernel` & `mhc_gates_sinkhorn_sm120_kernel`:
//        16-lane sub-warp cooperative register-resident `softmax + 20-iter Sinkhorn-Knopp
//        + pre/post sigmoid gates` (zero global memory intermediates, exact IEEE FP32).
//      - `mhc_pre_mix_sm120_kernel`: SM120 PDL pre-wait 4-stream `uint4` `L2::256B`
//        prefetch + strict FP32 FMA mix (`[T, 4, 6144] -> [T, 6144]`).
//   2. `mhc_post_mix_sm120`:
//      - Double-sided SM120 PDL pre-wait `4x4` stream mix (`h_res * s` computed BEFORE
//        `griddepcontrol.wait`) + post-wait `h_post * out` FMA (`[T, 4, 6144]`).
//   3. `attn_prenorm_gate_sm120`, `rms_rope_pack_sm120`, `sink_rescale_sm120`,
//      `receive_gate_sm120`:
//      - Zero-`x.float()` 1-pass `RMSNorm(6144)` + 3-slice BF16 Tensor Core `linear_g`,
//        100%-active-lane register-shuffle `q_norm + k_norm + RoPE + Ulysses pack`,
//        strided zero-copy LSE sink rescale, and PDL unpermute + sigmoid output gate.
//   - Full `int64_t` pointer arithmetic throughout (safe well beyond `S = 94,032`).

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <math.h>
#include <string.h>

namespace {

// ============================================================================
// Low-Level SM120 PTX Memory & Programmatic Dependent Launch (PDL) Primitives
// ============================================================================

__device__ __forceinline__ uint4 ld_stream_u4(const uint4* ptr) {
  uint4 v;
#if __CUDA_ARCH__ >= 1200
  asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr));
#else
  asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr));
#endif
  return v;
}

__device__ __forceinline__ uint4 ld_cg_u4(const uint4* ptr) {
  uint4 v;
#if __CUDA_ARCH__ >= 800
  asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr) : "memory");
#else
  v = *ptr;
#endif
  return v;
}

__device__ __forceinline__ void st_cg_u4(uint4* ptr, uint4 v) {
#if __CUDA_ARCH__ >= 800
  asm volatile("st.global.cg.v4.u32 [%0], {%1,%2,%3,%4};"
               :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
#else
  *ptr = v;
#endif
}

__device__ __forceinline__ uint2 ld_cg_u2(const uint2* ptr) {
  uint2 v;
#if __CUDA_ARCH__ >= 800
  asm volatile("ld.global.cg.v2.u32 {%0,%1}, [%2];"
               : "=r"(v.x), "=r"(v.y) : "l"(ptr) : "memory");
#else
  v = *ptr;
#endif
  return v;
}

__device__ __forceinline__ void st_cg_u2(uint2* ptr, uint2 v) {
#if __CUDA_ARCH__ >= 800
  asm volatile("st.global.cg.v2.u32 [%0], {%1,%2};"
               :: "l"(ptr), "r"(v.x), "r"(v.y) : "memory");
#else
  *ptr = v;
#endif
}

__device__ __forceinline__ float ld_cg_f32(const float* ptr) {
  float v;
#if __CUDA_ARCH__ >= 800
  asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(ptr) : "memory");
#else
  v = *ptr;
#endif
  return v;
}

__device__ __forceinline__ void st_cg_f4(float4* ptr, float4 v) {
#if __CUDA_ARCH__ >= 800
  asm volatile("st.global.cg.v4.f32 [%0], {%1,%2,%3,%4};"
               :: "l"(ptr), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
#else
  *ptr = v;
#endif
}

__device__ __forceinline__ void pdl_wait() {
#if __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

__device__ __forceinline__ void pdl_launch() {
#if __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

__device__ __forceinline__ float sigmoid_exact(float x) {
  return (x >= 0.0f) ? (1.0f / (1.0f + expf(-x)))
                     : (expf(x) / (1.0f + expf(x)));
}

__device__ __forceinline__ void bf16x8_to_f32x8(uint4 v, float out[8]) {
  const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&v);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    float2 f = __bfloat1622float2(p[i]);
    out[2 * i + 0] = f.x;
    out[2 * i + 1] = f.y;
  }
}

__device__ __forceinline__ uint4 f32x8_to_bf16x8(const float in[8]) {
  __nv_bfloat162 p[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    p[i] = __floats2bfloat162_rn(in[2 * i + 0], in[2 * i + 1]);
  }
  uint4 u;
  memcpy(&u, p, sizeof(u));
  return u;
}

__device__ __forceinline__ float sq_sum_bf16x8(uint4 v) {
  const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&v);
  float s0 = 0.0f, s1 = 0.0f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    float2 f = __bfloat1622float2(p[i]);
    s0 = fmaf(f.x, f.x, s0);
    s1 = fmaf(f.y, f.y, s1);
  }
  return s0 + s1;
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
  }
  return v;
}

__device__ __forceinline__ void ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* ptr) {
#if __CUDA_ARCH__ >= 800
  uint32_t a = static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
  asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
#endif
}

__device__ __forceinline__ void ldmatrix_x2(
    uint32_t& r0, uint32_t& r1, const void* ptr) {
#if __CUDA_ARCH__ >= 800
  uint32_t a = static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
  asm volatile("ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0,%1}, [%2];\n"
               : "=r"(r0), "=r"(r1) : "r"(a));
#endif
}

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
#if __CUDA_ARCH__ >= 800
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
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

// ============================================================================
// 1A. Fused Multi-Modality Split-K (`SK=4`) RMSNorm + 3-Slice BF16 TC Proj
//     `s` [T, 24576] BF16 x `W0,W1,W2` [M_mod, 24, 24576] BF16 -> `part` [4, T, 32] FP32
// ============================================================================

template <bool kMulti, bool kUsePdl>
__global__ __launch_bounds__(256, 3)
void mhc_rms_proj_splitk_sm120_kernel(
    const __nv_bfloat16* __restrict__ s_ptr,   // [T, 24576]
    const __nv_bfloat16* __restrict__ w0_ptr,  // [M_mod, 24, 24576]
    const __nv_bfloat16* __restrict__ w1_ptr,  // [M_mod, 24, 24576]
    const __nv_bfloat16* __restrict__ w2_ptr,  // [M_mod, 24, 24576]
    float* __restrict__ part_ptr,              // [4, T, 32]
    int64_t T,
    int64_t T0,
    int64_t T1,
    int64_t tiles0,
    int64_t tiles1) {
  constexpr int kBM = 16;
  constexpr int kN = 24;          // 3 x n=8 MMA tiles (zero wasted columns!)
  constexpr int kNTiles = 3;
  constexpr int kKSliceU4 = 768;  // 6144 BF16 = 768 uint4s per split-K slice
  constexpr int kStageU4 = 16;    // BK = 128 BF16 = 16 uint4s per stage (48 stages)

  const int64_t pid_m = static_cast<int64_t>(blockIdx.x);
  const int sk = static_cast<int>(blockIdx.y);  // 0..3
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  int m_idx = 0;
  int64_t row_start = 0;
  int64_t row_limit = T;
  if constexpr (kMulti) {
    if (pid_m < tiles0) {
      m_idx = 0;
      row_start = pid_m * kBM;
      row_limit = T0;
    } else if (pid_m < tiles0 + tiles1) {
      m_idx = 1;
      row_start = T0 + (pid_m - tiles0) * kBM;
      row_limit = T1;
    } else {
      m_idx = 2;
      row_start = T1 + (pid_m - tiles0 - tiles1) * kBM;
      row_limit = T;
    }
  } else {
    row_start = pid_m * kBM;
    row_limit = T;
  }

  if constexpr (kUsePdl) {
    pdl_wait();
  }

  __shared__ alignas(16) uint4 s_X[16 * 16];
  __shared__ alignas(16) uint4 s_W0[24 * 16];
  __shared__ alignas(16) uint4 s_W1[24 * 16];
  __shared__ alignas(16) uint4 s_W2[24 * 16];
  __shared__ alignas(16) float s_red[8][16][32];

  const uint4* xg = reinterpret_cast<const uint4*>(s_ptr);
  const int64_t w_mod_off_u4 = static_cast<int64_t>(m_idx) * (24LL * 3072LL);
  const uint4* w0g = reinterpret_cast<const uint4*>(w0_ptr) + w_mod_off_u4;
  const uint4* w1g = reinterpret_cast<const uint4*>(w1_ptr) + w_mod_off_u4;
  const uint4* w2g = reinterpret_cast<const uint4*>(w2_ptr) + w_mod_off_u4;

  const int x_lm = tid >> 4;   // 0..15
  const int x_lc = tid & 15;   // 0..15
  const int64_t g_row = row_start + x_lm;
  const bool row_ok = (g_row < row_limit);
  const int64_t k_base_u4 = static_cast<int64_t>(sk) * kKSliceU4;

  const int ldm_a_row = lane & 15;
  const int ldm_a_c1  = lane >> 4;
  const int ldm_b_r0  = lane & 7;
  const int ldm_b_c1  = (lane >> 3) & 1;
  const int c_u4_warp = warp * 2;

  float acc0[kNTiles][4];
  float acc1[kNTiles][4];
#pragma unroll
  for (int nt = 0; nt < kNTiles; ++nt) {
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      acc0[nt][r] = 0.0f;
      acc1[nt][r] = 0.0f;
    }
  }
  float sq_local = 0.0f;

  for (int st = 0; st < (kKSliceU4 / kStageU4); ++st) {
    const int64_t k_u4 = k_base_u4 + st * kStageU4;

    uint4 xv = row_ok
        ? ld_stream_u4(xg + g_row * 3072LL + k_u4 + x_lc)
        : make_uint4(0, 0, 0, 0);
    sq_local += sq_sum_bf16x8(xv);
    s_X[(x_lm << 4) | (x_lc ^ (x_lm & 7))] = xv;

    // Load 24 x 16 = 384 uint4s for W0, W1, W2 (256 + 128 threads)
    {
      int wr0 = tid >> 4;
      int wc0 = tid & 15;
      int swz0 = (wr0 << 4) | (wc0 ^ (wr0 & 7));
      int64_t w_off0 = static_cast<int64_t>(wr0) * 3072LL + k_u4 + wc0;
      s_W0[swz0] = __ldg(w0g + w_off0);
      s_W1[swz0] = __ldg(w1g + w_off0);
      s_W2[swz0] = __ldg(w2g + w_off0);
      if (tid < 128) {
        int wr1 = 16 + (tid >> 4);
        int swz1 = (wr1 << 4) | (wc0 ^ (wr1 & 7));
        int64_t w_off1 = static_cast<int64_t>(wr1) * 3072LL + k_u4 + wc0;
        s_W0[swz1] = __ldg(w0g + w_off1);
        s_W1[swz1] = __ldg(w1g + w_off1);
        s_W2[swz1] = __ldg(w2g + w_off1);
      }
    }
    __syncthreads();

    uint32_t a0, a1, a2, a3;
    ldmatrix_x4(a0, a1, a2, a3,
                &s_X[(ldm_a_row << 4) | ((c_u4_warp + ldm_a_c1) ^ (ldm_a_row & 7))]);

#pragma unroll
    for (int nt = 0; nt < kNTiles; ++nt) {
      int br = nt * 8 + ldm_b_r0;
      int b_swz = (br << 4) | ((c_u4_warp + ldm_b_c1) ^ (br & 7));
      uint32_t b0_0, b0_1, b1_0, b1_1, b2_0, b2_1;
      ldmatrix_x2(b0_0, b0_1, &s_W0[b_swz]);
      ldmatrix_x2(b1_0, b1_1, &s_W1[b_swz]);
      ldmatrix_x2(b2_0, b2_1, &s_W2[b_swz]);

      mma_m16n8k16_bf16(acc0[nt][0], acc0[nt][1], acc0[nt][2], acc0[nt][3],
                        a0, a1, a2, a3, b0_0, b0_1);
      mma_m16n8k16_bf16(acc1[nt][0], acc1[nt][1], acc1[nt][2], acc1[nt][3],
                        a0, a1, a2, a3, b1_0, b1_1);
      mma_m16n8k16_bf16(acc1[nt][0], acc1[nt][1], acc1[nt][2], acc1[nt][3],
                        a0, a1, a2, a3, b2_0, b2_1);
    }
    __syncthreads();
  }

  // Reduce sq_local across the 16 lanes sharing x_lm (x_lc = 0..15 inside the same warp!)
  const uint32_t half_mask = (lane < 16) ? 0x0000FFFFu : 0xFFFF0000u;
  sq_local += __shfl_xor_sync(half_mask, sq_local, 1);
  sq_local += __shfl_xor_sync(half_mask, sq_local, 2);
  sq_local += __shfl_xor_sync(half_mask, sq_local, 4);
  sq_local += __shfl_xor_sync(half_mask, sq_local, 8);

  const int g = lane >> 2;
  const int t = lane & 3;
#pragma unroll
  for (int nt = 0; nt < kNTiles; ++nt) {
    s_red[warp][g    ][nt * 8 + 2 * t + 0] = acc0[nt][0] + acc1[nt][0];
    s_red[warp][g    ][nt * 8 + 2 * t + 1] = acc0[nt][1] + acc1[nt][1];
    s_red[warp][g + 8][nt * 8 + 2 * t + 0] = acc0[nt][2] + acc1[nt][2];
    s_red[warp][g + 8][nt * 8 + 2 * t + 1] = acc0[nt][3] + acc1[nt][3];
  }
  if (x_lc == 0) {
    s_red[0][x_lm][24] = sq_local;
  }
  __syncthreads();

  // Coalesced float4 write of [16, 32] partial outputs (128 threads: 8 float4s per row)
  if (tid < 128) {
    const int om = tid >> 3;        // 0..15
    const int oc4 = (tid & 7) * 4;  // 0, 4, 8, 12, 16, 20, 24, 28
    const int64_t out_row = row_start + om;
    if (out_row < row_limit) {
      float4 out_f4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      if (oc4 < kN) {
        auto sum8 = [&](int col) -> float {
          return ((s_red[0][om][col] + s_red[1][om][col]) +
                  (s_red[2][om][col] + s_red[3][om][col])) +
                 ((s_red[4][om][col] + s_red[5][om][col]) +
                  (s_red[6][om][col] + s_red[7][om][col]));
        };
        out_f4.x = sum8(oc4 + 0);
        out_f4.y = sum8(oc4 + 1);
        out_f4.z = sum8(oc4 + 2);
        out_f4.w = sum8(oc4 + 3);
      } else if (oc4 == 24) {
        out_f4.x = s_red[0][om][24];
      }
      float4* dst_f4 = reinterpret_cast<float4*>(
          part_ptr + (static_cast<int64_t>(sk) * T + out_row) * 32LL + oc4);
      if constexpr (kUsePdl) st_cg_f4(dst_f4, out_f4);
      else *dst_f4 = out_f4;
    }
  }

  if constexpr (kUsePdl) {
    pdl_launch();
  }
}

// ============================================================================
// 1B. Warp-Cooperative Register-Resident Softmax + 20-Iter Sinkhorn-Knopp
//     (Shared device core + standalone `h [T,24]` & fused Split-K kernels)
// ============================================================================

template <int kIters>
__device__ __forceinline__ float subwarp16_sinkhorn_4x4(
    float res_v, uint32_t sub_mask, float eps) {
  // Row-wise softmax across c = 0..3 (xor 1, xor 2)
  float rmax = fmaxf(res_v, __shfl_xor_sync(sub_mask, res_v, 1));
  rmax = fmaxf(rmax, __shfl_xor_sync(sub_mask, rmax, 2));
  float e = expf(res_v - rmax);
  float esum = e + __shfl_xor_sync(sub_mask, e, 1);
  esum = esum + __shfl_xor_sync(sub_mask, esum, 2);
  float m_val = __fdiv_rn(e, esum) + eps;

#pragma unroll
  for (int it = 0; it < kIters; ++it) {
    // Column sum across r = 0..3 (xor 4, xor 8) + EPS
    float csum = m_val + __shfl_xor_sync(sub_mask, m_val, 4);
    csum = csum + __shfl_xor_sync(sub_mask, csum, 8);
    m_val = __fdiv_rn(m_val, csum + eps);

    // Row sum across c = 0..3 (xor 1, xor 2) + EPS
    float rsum = m_val + __shfl_xor_sync(sub_mask, m_val, 1);
    rsum = rsum + __shfl_xor_sync(sub_mask, rsum, 2);
    m_val = __fdiv_rn(m_val, rsum + eps);
  }
  return m_val;
}

template <bool kUsePdl>
__device__ __forceinline__ void subwarp16_store_sinkhorn_16(
    __nv_bfloat16* res_out, int64_t t, int64_t T, int sub, uint32_t sub_mask, float m_val) {
  float m1 = __shfl_down_sync(sub_mask, m_val, 1);
  float m2 = __shfl_down_sync(sub_mask, m_val, 2);
  float m3 = __shfl_down_sync(sub_mask, m_val, 3);
  float m4 = __shfl_down_sync(sub_mask, m_val, 4);
  float m5 = __shfl_down_sync(sub_mask, m_val, 5);
  float m6 = __shfl_down_sync(sub_mask, m_val, 6);
  float m7 = __shfl_down_sync(sub_mask, m_val, 7);

  if (t < T && (sub == 0 || sub == 8)) {
    __nv_bfloat162 b0 = __floats2bfloat162_rn(m_val, m1);
    __nv_bfloat162 b1 = __floats2bfloat162_rn(m2, m3);
    __nv_bfloat162 b2 = __floats2bfloat162_rn(m4, m5);
    __nv_bfloat162 b3 = __floats2bfloat162_rn(m6, m7);
    uint4 u4{
        *reinterpret_cast<const uint32_t*>(&b0),
        *reinterpret_cast<const uint32_t*>(&b1),
        *reinterpret_cast<const uint32_t*>(&b2),
        *reinterpret_cast<const uint32_t*>(&b3)};
    uint4* dst = reinterpret_cast<uint4*>(res_out + t * 16LL + sub);
    if constexpr (kUsePdl) st_cg_u4(dst, u4);
    else *dst = u4;
  }
}

template <int kIters, bool kUsePdl>
__global__ __launch_bounds__(256, 4)
void mhc_splitk_gates_sinkhorn_sm120_kernel(
    const float* __restrict__ part_ptr,       // [4, T, 32]
    const float* __restrict__ bias_ptr,       // [24]
    __nv_bfloat16* __restrict__ pre_gate,     // [T, 4]
    __nv_bfloat16* __restrict__ post_gate,    // [T, 4]
    __nv_bfloat16* __restrict__ res_out,      // [T, 16]
    int64_t T,
    float eps) {
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int sub = lane & 15;
  const int base_lane = lane & 16;
  const uint32_t sub_mask = (lane < 16) ? 0x0000FFFFu : 0xFFFF0000u;
  const int64_t t = static_cast<int64_t>(blockIdx.x) * 16LL + (tid >> 4);

  // Pre-wait prefetch of bias[0..23]
  const float b_lo = __ldg(bias_ptr + sub);
  const float b_hi = (sub < 8) ? __ldg(bias_ptr + 16 + sub) : 0.0f;

  if constexpr (kUsePdl) {
    pdl_wait();
  }

  float acc_lo = 0.0f;
  float acc_hi = 0.0f;
  if (t < T) {
    const bool need_hi = (sub < 9);
#pragma unroll
    for (int sk = 0; sk < 4; ++sk) {
      const float* row_p = part_ptr + (static_cast<int64_t>(sk) * T + t) * 32LL;
      acc_lo += kUsePdl ? ld_cg_f32(row_p + sub) : row_p[sub];
      if (need_hi) {
        acc_hi += kUsePdl ? ld_cg_f32(row_p + 16 + sub) : row_p[16 + sub];
      }
    }
  }

  const float sq_tot = __shfl_sync(sub_mask, acc_hi, base_lane + 8);
  const float inv_rms = rsqrtf(sq_tot * (1.0f / 24576.0f) + 1e-6f);
  const float h_lo = fmaf(acc_lo, inv_rms, b_lo);
  const float h_hi = fmaf(acc_hi, inv_rms, b_hi);

  // Sigmoid pre_gate (sub=0..3) & 2*sigmoid post_gate (sub=4..7)
  const float sig = sigmoid_exact(h_lo);
  const float g1 = __shfl_down_sync(sub_mask, sig, 1);
  const float g2 = __shfl_down_sync(sub_mask, sig, 2);
  const float g3 = __shfl_down_sync(sub_mask, sig, 3);
  if (t < T) {
    if (sub == 0) {
      __nv_bfloat162 p0 = __floats2bfloat162_rn(sig, g1);
      __nv_bfloat162 p1 = __floats2bfloat162_rn(g2, g3);
      uint2 u2{*reinterpret_cast<const uint32_t*>(&p0), *reinterpret_cast<const uint32_t*>(&p1)};
      if constexpr (kUsePdl) st_cg_u2(reinterpret_cast<uint2*>(pre_gate + t * 4LL), u2);
      else *reinterpret_cast<uint2*>(pre_gate + t * 4LL) = u2;
    } else if (sub == 4) {
      __nv_bfloat162 p0 = __floats2bfloat162_rn(2.0f * sig, 2.0f * g1);
      __nv_bfloat162 p1 = __floats2bfloat162_rn(2.0f * g2, 2.0f * g3);
      uint2 u2{*reinterpret_cast<const uint32_t*>(&p0), *reinterpret_cast<const uint32_t*>(&p1)};
      if constexpr (kUsePdl) st_cg_u2(reinterpret_cast<uint2*>(post_gate + t * 4LL), u2);
      else *reinterpret_cast<uint2*>(post_gate + t * 4LL) = u2;
    }
  }

  // Assemble res[0..15] across sub=0..15 in 1 xor-8 shuffle
  const float res_src = (sub < 8) ? h_hi : h_lo;
  const float res_v = __shfl_xor_sync(sub_mask, res_src, 8);
  const float m_val = subwarp16_sinkhorn_4x4<kIters>(res_v, sub_mask, eps);
  subwarp16_store_sinkhorn_16<kUsePdl>(res_out, t, T, sub, sub_mask, m_val);

  if constexpr (kUsePdl) {
    pdl_launch();
  }
}

template <int kIters, bool kUsePdl>
__global__ __launch_bounds__(256, 4)
void mhc_gates_sinkhorn_sm120_kernel(
    const float* __restrict__ h_ptr,          // [T, 24]
    __nv_bfloat16* __restrict__ pre_gate,     // [T, 4]
    __nv_bfloat16* __restrict__ post_gate,    // [T, 4]
    __nv_bfloat16* __restrict__ res_out,      // [T, 16]
    int64_t T,
    float eps) {
  if constexpr (kUsePdl) {
    pdl_wait();
  }

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int sub = lane & 15;
  const uint32_t sub_mask = (lane < 16) ? 0x0000FFFFu : 0xFFFF0000u;
  const int64_t t = static_cast<int64_t>(blockIdx.x) * 16LL + (tid >> 4);

  float g_in = 0.0f;
  float res_v = 0.0f;
  if (t < T) {
    const float* row_h = h_ptr + t * 24LL;
    if (sub < 8) {
      g_in = row_h[sub];
    }
    res_v = row_h[8 + sub];
  }

  const float sig = sigmoid_exact(g_in);
  const float g1 = __shfl_down_sync(sub_mask, sig, 1);
  const float g2 = __shfl_down_sync(sub_mask, sig, 2);
  const float g3 = __shfl_down_sync(sub_mask, sig, 3);
  if (t < T) {
    if (sub == 0) {
      __nv_bfloat162 p0 = __floats2bfloat162_rn(sig, g1);
      __nv_bfloat162 p1 = __floats2bfloat162_rn(g2, g3);
      uint2 u2{*reinterpret_cast<const uint32_t*>(&p0), *reinterpret_cast<const uint32_t*>(&p1)};
      if constexpr (kUsePdl) st_cg_u2(reinterpret_cast<uint2*>(pre_gate + t * 4LL), u2);
      else *reinterpret_cast<uint2*>(pre_gate + t * 4LL) = u2;
    } else if (sub == 4) {
      __nv_bfloat162 p0 = __floats2bfloat162_rn(2.0f * sig, 2.0f * g1);
      __nv_bfloat162 p1 = __floats2bfloat162_rn(2.0f * g2, 2.0f * g3);
      uint2 u2{*reinterpret_cast<const uint32_t*>(&p0), *reinterpret_cast<const uint32_t*>(&p1)};
      if constexpr (kUsePdl) st_cg_u2(reinterpret_cast<uint2*>(post_gate + t * 4LL), u2);
      else *reinterpret_cast<uint2*>(post_gate + t * 4LL) = u2;
    }
  }

  const float m_val = subwarp16_sinkhorn_4x4<kIters>(res_v, sub_mask, eps);
  subwarp16_store_sinkhorn_16<kUsePdl>(res_out, t, T, sub, sub_mask, m_val);

  if constexpr (kUsePdl) {
    pdl_launch();
  }
}

// ============================================================================
// 1C. SM120 PDL `mhc_pre_mix_sm120` ([T, 4, 6144] + [T, 4] -> [T, 6144])
//     Pre-Wait prefetches all 4 stream vectors (`L2::256B`) BEFORE `pdl_wait()`!
// ============================================================================

template <bool kUsePdl>
__global__ __launch_bounds__(256, 4)
void mhc_pre_mix_sm120_kernel(
    const __nv_bfloat16* __restrict__ s_ptr,         // [T, 4, 6144]
    const __nv_bfloat16* __restrict__ pre_gate_ptr,  // [T, 4]
    __nv_bfloat16* __restrict__ mixed_ptr) {         // [T, 6144]
  constexpr int64_t kRowU4 = 768;  // 6144 / 8
  const int64_t pid = static_cast<int64_t>(blockIdx.x);
  const int64_t t = pid / 3LL;
  const int64_t col_u4 = (pid % 3LL) * 256LL + static_cast<int64_t>(threadIdx.x);
  const int lane = static_cast<int>(threadIdx.x) & 31;

  // PRE-WAIT PHASE: stream all 4 residual branches from GDDR7 before waiting on Sinkhorn!
  const uint4* sg = reinterpret_cast<const uint4*>(s_ptr);
  const int64_t base_t = t * 4LL * kRowU4 + col_u4;
  uint4 u0 = ld_stream_u4(sg + base_t + 0LL * kRowU4);
  uint4 u1 = ld_stream_u4(sg + base_t + 1LL * kRowU4);
  uint4 u2 = ld_stream_u4(sg + base_t + 2LL * kRowU4);
  uint4 u3 = ld_stream_u4(sg + base_t + 3LL * kRowU4);

  float x0[8], x1[8], x2[8], x3[8];
  bf16x8_to_f32x8(u0, x0);
  bf16x8_to_f32x8(u1, x1);
  bf16x8_to_f32x8(u2, x2);
  bf16x8_to_f32x8(u3, x3);

  if constexpr (kUsePdl) {
    pdl_wait();
  }

  uint32_t pg_lo = 0, pg_hi = 0;
  if (lane == 0) {
    const uint2* pg_ptr = reinterpret_cast<const uint2*>(pre_gate_ptr + t * 4LL);
    uint2 pg = kUsePdl ? ld_cg_u2(pg_ptr) : __ldg(pg_ptr);
    pg_lo = pg.x;
    pg_hi = pg.y;
  }
  pg_lo = __shfl_sync(0xFFFFFFFFu, pg_lo, 0);
  pg_hi = __shfl_sync(0xFFFFFFFFu, pg_hi, 0);

  float2 p01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pg_lo));
  float2 p23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pg_hi));

  float acc[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    float a = fmaf(x0[k], p01.x, 0.0f);
    a = fmaf(x1[k], p01.y, a);
    a = fmaf(x2[k], p23.x, a);
    a = fmaf(x3[k], p23.y, a);
    acc[k] = a;
  }

  uint4* dst = reinterpret_cast<uint4*>(mixed_ptr) + t * kRowU4 + col_u4;
  uint4 out_u4 = f32x8_to_bf16x8(acc);
  if constexpr (kUsePdl) st_cg_u4(dst, out_u4);
  else *dst = out_u4;

  if constexpr (kUsePdl) {
    pdl_launch();
  }
}

// ============================================================================
// 2. Double-Sided SM120 PDL `mhc_post_mix_sm120`
//    Pre-Wait computes ALL `4x4` `h_res * s` accumulators BEFORE `pdl_wait()`,
//    overlapping 80% of `HyperConnection.post` behind upstream Attention/MoE!
// ============================================================================

template <bool kUsePdl>
__global__ __launch_bounds__(256, 3)
void mhc_post_mix_sm120_kernel(
    const __nv_bfloat16* __restrict__ s_ptr,       // [T, 4, 6144]
    const __nv_bfloat16* __restrict__ out_ptr,     // [T, 6144] (produced by upstream kernel!)
    const __nv_bfloat16* __restrict__ h_post_ptr,  // [T, 4]
    const __nv_bfloat16* __restrict__ h_res_ptr,   // [T, 4, 4]
    __nv_bfloat16* __restrict__ result_ptr) {      // [T, 4, 6144]
  constexpr int64_t kRowU4 = 768;
  const int64_t pid = static_cast<int64_t>(blockIdx.x);
  const int64_t t = pid / 3LL;
  const int64_t col_u4 = (pid % 3LL) * 256LL + static_cast<int64_t>(threadIdx.x);
  const int lane = static_cast<int>(threadIdx.x) & 31;

  // === PRE-WAIT PHASE (ZERO dependency on `out_ptr`!) ===
  uint32_t hp_lo = 0, hp_hi = 0;
  uint4 hr0 = make_uint4(0, 0, 0, 0), hr1 = make_uint4(0, 0, 0, 0);
  if (lane == 0) {
    uint2 hp = __ldg(reinterpret_cast<const uint2*>(h_post_ptr + t * 4LL));
    hp_lo = hp.x;
    hp_hi = hp.y;
    const uint4* hr_p = reinterpret_cast<const uint4*>(h_res_ptr + t * 16LL);
    hr0 = __ldg(hr_p + 0);
    hr1 = __ldg(hr_p + 1);
  }
  hp_lo = __shfl_sync(0xFFFFFFFFu, hp_lo, 0);
  hp_hi = __shfl_sync(0xFFFFFFFFu, hp_hi, 0);
  hr0.x = __shfl_sync(0xFFFFFFFFu, hr0.x, 0);
  hr0.y = __shfl_sync(0xFFFFFFFFu, hr0.y, 0);
  hr0.z = __shfl_sync(0xFFFFFFFFu, hr0.z, 0);
  hr0.w = __shfl_sync(0xFFFFFFFFu, hr0.w, 0);
  hr1.x = __shfl_sync(0xFFFFFFFFu, hr1.x, 0);
  hr1.y = __shfl_sync(0xFFFFFFFFu, hr1.y, 0);
  hr1.z = __shfl_sync(0xFFFFFFFFu, hr1.z, 0);
  hr1.w = __shfl_sync(0xFFFFFFFFu, hr1.w, 0);

  float2 p01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hp_lo));
  float2 p23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&hp_hi));
  const float p[4] = {p01.x, p01.y, p23.x, p23.y};

  float r_lo[8], r_hi[8];
  bf16x8_to_f32x8(hr0, r_lo);
  bf16x8_to_f32x8(hr1, r_hi);
  const float R[4][4] = {
      {r_lo[0], r_lo[1], r_lo[2], r_lo[3]},
      {r_lo[4], r_lo[5], r_lo[6], r_lo[7]},
      {r_hi[0], r_hi[1], r_hi[2], r_hi[3]},
      {r_hi[4], r_hi[5], r_hi[6], r_hi[7]}};

  const uint4* sg = reinterpret_cast<const uint4*>(s_ptr);
  const int64_t base_t = t * 4LL * kRowU4 + col_u4;
  uint4 u0 = ld_stream_u4(sg + base_t + 0LL * kRowU4);
  uint4 u1 = ld_stream_u4(sg + base_t + 1LL * kRowU4);
  uint4 u2 = ld_stream_u4(sg + base_t + 2LL * kRowU4);
  uint4 u3 = ld_stream_u4(sg + base_t + 3LL * kRowU4);

  float x0[8], x1[8], x2[8], x3[8];
  bf16x8_to_f32x8(u0, x0);
  bf16x8_to_f32x8(u1, x1);
  bf16x8_to_f32x8(u2, x2);
  bf16x8_to_f32x8(u3, x3);

  float acc[4][8];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      float a = fmaf(x0[k], R[i][0], 0.0f);
      a = fmaf(x1[k], R[i][1], a);
      a = fmaf(x2[k], R[i][2], a);
      a = fmaf(x3[k], R[i][3], a);
      acc[i][k] = a;
    }
  }

  // === WAIT FOR UPSTREAM `out_ptr` ===
  if constexpr (kUsePdl) {
    pdl_wait();
  }

  const uint4* og = reinterpret_cast<const uint4*>(out_ptr) + t * kRowU4 + col_u4;
  uint4 br_u4 = kUsePdl ? ld_cg_u4(og) : __ldg(og);
  float br[8];
  bf16x8_to_f32x8(br_u4, br);

  uint4* dst = reinterpret_cast<uint4*>(result_ptr);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    float y[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      y[k] = fmaf(p[i], br[k], acc[i][k]);
    }
    uint4 yu4 = f32x8_to_bf16x8(y);
    if constexpr (kUsePdl) st_cg_u4(dst + base_t + i * kRowU4, yu4);
    else dst[base_t + i * kRowU4] = yu4;
  }

  if constexpr (kUsePdl) {
    pdl_launch();
  }
}

// ============================================================================
// 3A. 1-Pass Register-Resident Multi-Modality `RMSNorm(6144)` + SM120 PDL
//     3-Slice BF16 Tensor Core `linear_g` (6144 -> 64 FP32, ZERO `x.float()`!)
// ============================================================================

template <bool kMulti, bool kUsePdl>
__global__ __launch_bounds__(256, 4)
void prenorm_6144_sm120_kernel(
    const __nv_bfloat16* __restrict__ x_in,   // [rows, 6144]
    const float* __restrict__ norm_w,         // [M_mod, 6144] FP32
    __nv_bfloat16* __restrict__ x_out,        // [rows, 6144]
    int64_t T0,
    int64_t T1,
    float eps) {
  if constexpr (kUsePdl) {
    pdl_wait();
  }

  const int64_t row = static_cast<int64_t>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const uint4* xr = reinterpret_cast<const uint4*>(x_in) + row * 768LL;
  uint4 u0 = xr[tid];
  uint4 u1 = xr[256 + tid];
  uint4 u2 = xr[512 + tid];

  float f0[8], f1[8], f2[8];
  bf16x8_to_f32x8(u0, f0);
  bf16x8_to_f32x8(u1, f1);
  bf16x8_to_f32x8(u2, f2);

  float sq = 0.0f;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    sq = fmaf(f0[k], f0[k], sq);
    sq = fmaf(f1[k], f1[k], sq);
    sq = fmaf(f2[k], f2[k], sq);
  }

  __shared__ float smem[8];
  __shared__ float s_inv;
  float wsum = warp_reduce_sum(sq);
  if (lane == 0) smem[warp] = wsum;
  __syncthreads();

  if (tid == 0) {
    float tot = ((smem[0] + smem[1]) + (smem[2] + smem[3])) +
                ((smem[4] + smem[5]) + (smem[6] + smem[7]));
    s_inv = rsqrtf(tot * (1.0f / 6144.0f) + eps);
  }
  __syncthreads();

  const float inv = s_inv;
  int m_idx = 0;
  if constexpr (kMulti) {
    m_idx = static_cast<int>(row >= T0) + static_cast<int>(row >= T1);
  }
  const float4* wr4 = reinterpret_cast<const float4*>(norm_w + static_cast<int64_t>(m_idx) * 6144LL);

  auto scale_store = [&](float fv[8], int base_u4) {
    float4 w_lo = __ldg(wr4 + base_u4 * 2 + 0);
    float4 w_hi = __ldg(wr4 + base_u4 * 2 + 1);
    fv[0] = (fv[0] * inv) * w_lo.x;
    fv[1] = (fv[1] * inv) * w_lo.y;
    fv[2] = (fv[2] * inv) * w_lo.z;
    fv[3] = (fv[3] * inv) * w_lo.w;
    fv[4] = (fv[4] * inv) * w_hi.x;
    fv[5] = (fv[5] * inv) * w_hi.y;
    fv[6] = (fv[6] * inv) * w_hi.z;
    fv[7] = (fv[7] * inv) * w_hi.w;
    uint4 out_u4 = f32x8_to_bf16x8(fv);
    uint4* dst = reinterpret_cast<uint4*>(x_out) + row * 768LL + base_u4;
    if constexpr (kUsePdl) st_cg_u4(dst, out_u4);
    else *dst = out_u4;
  };

  scale_store(f0, tid);
  scale_store(f1, 256 + tid);
  scale_store(f2, 512 + tid);

  if constexpr (kUsePdl) {
    pdl_launch();
  }
}

template <bool kMulti, bool kUsePdl>
__global__ __launch_bounds__(256, 3)
void linear_g_3slice_tc_sm120_kernel(
    const __nv_bfloat16* __restrict__ x_ptr,   // [rows, 6144] (L2-hot from prenorm!)
    const __nv_bfloat16* __restrict__ wg0_ptr, // [M_mod, 64, 6144]
    const __nv_bfloat16* __restrict__ wg1_ptr, // [M_mod, 64, 6144]
    const __nv_bfloat16* __restrict__ wg2_ptr, // [M_mod, 64, 6144]
    float* __restrict__ g_out,                 // [rows, 64] FP32
    int64_t rows,
    int64_t T0,
    int64_t T1,
    int64_t tiles0,
    int64_t tiles1) {
  constexpr int kBM = 16;
  constexpr int kBN = 32;          // 2 N-blocks of 32 = 64 outputs
  constexpr int kNTiles = 4;       // 4 x n=8 MMA tiles = 32 outputs/CTA
  constexpr int64_t kKU4 = 768LL;  // 6144 BF16 = 768 uint4s
  constexpr int64_t kStageU4 = 16LL;  // BK = 128 BF16 = 16 uint4s (48 stages)

  const int64_t pid_m = static_cast<int64_t>(blockIdx.x);
  const int n_blk = static_cast<int>(blockIdx.y);  // 0..1
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  int m_idx = 0;
  int64_t row_start = 0;
  int64_t row_limit = rows;
  if constexpr (kMulti) {
    if (pid_m < tiles0) {
      m_idx = 0;
      row_start = pid_m * kBM;
      row_limit = T0;
    } else if (pid_m < tiles0 + tiles1) {
      m_idx = 1;
      row_start = T0 + (pid_m - tiles0) * kBM;
      row_limit = T1;
    } else {
      m_idx = 2;
      row_start = T1 + (pid_m - tiles0 - tiles1) * kBM;
      row_limit = rows;
    }
  } else {
    row_start = pid_m * kBM;
    row_limit = rows;
  }

  __shared__ alignas(16) uint4 s_X[16 * 16];
  __shared__ alignas(16) uint4 s_W0[32 * 16];
  __shared__ alignas(16) uint4 s_W1[32 * 16];
  __shared__ alignas(16) uint4 s_W2[32 * 16];
  __shared__ alignas(16) float s_red[8][16][33];

  const int64_t w_off_u4 = (static_cast<int64_t>(m_idx) * 64LL + n_blk * kBN) * kKU4;
  const uint4* w0g = reinterpret_cast<const uint4*>(wg0_ptr) + w_off_u4;
  const uint4* w1g = reinterpret_cast<const uint4*>(wg1_ptr) + w_off_u4;
  const uint4* w2g = reinterpret_cast<const uint4*>(wg2_ptr) + w_off_u4;
  const uint4* xg  = reinterpret_cast<const uint4*>(x_ptr);

  // Pre-wait prefetch of stage-0 W_g0/1/2 BEFORE pdl_wait()!
  {
    int wr0 = tid >> 4;          // 0..15
    int wc0 = tid & 15;          // 0..15
    int wr1 = 16 + wr0;          // 16..31
    int swz0 = (wr0 << 4) | (wc0 ^ (wr0 & 7));
    int swz1 = (wr1 << 4) | (wc0 ^ (wr1 & 7));
    s_W0[swz0] = __ldg(w0g + wr0 * kKU4 + wc0);
    s_W1[swz0] = __ldg(w1g + wr0 * kKU4 + wc0);
    s_W2[swz0] = __ldg(w2g + wr0 * kKU4 + wc0);
    s_W0[swz1] = __ldg(w0g + wr1 * kKU4 + wc0);
    s_W1[swz1] = __ldg(w1g + wr1 * kKU4 + wc0);
    s_W2[swz1] = __ldg(w2g + wr1 * kKU4 + wc0);
  }

  if constexpr (kUsePdl) {
    pdl_wait();
  }

  const int x_lm = tid >> 4;
  const int x_lc = tid & 15;
  const int64_t g_row = row_start + x_lm;
  const bool row_ok = (g_row < row_limit);

  const int ldm_a_row = lane & 15;
  const int ldm_a_c1  = lane >> 4;
  const int ldm_b_r0  = lane & 7;
  const int ldm_b_c1  = (lane >> 3) & 1;
  const int c_u4_warp = warp * 2;

  float acc0[kNTiles][4];
  float acc1[kNTiles][4];
#pragma unroll
  for (int nt = 0; nt < kNTiles; ++nt) {
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      acc0[nt][r] = 0.0f;
      acc1[nt][r] = 0.0f;
    }
  }

  for (int st = 0; st < (kKU4 / kStageU4); ++st) {
    const int64_t k_u4 = st * kStageU4;
    s_X[(x_lm << 4) | (x_lc ^ (x_lm & 7))] = row_ok
        ? (kUsePdl ? ld_cg_u4(xg + g_row * kKU4 + k_u4 + x_lc)
                   : __ldg(xg + g_row * kKU4 + k_u4 + x_lc))
        : make_uint4(0, 0, 0, 0);

    if (st > 0) {
      int wr0 = tid >> 4;
      int wc0 = tid & 15;
      int wr1 = 16 + wr0;
      int swz0 = (wr0 << 4) | (wc0 ^ (wr0 & 7));
      int swz1 = (wr1 << 4) | (wc0 ^ (wr1 & 7));
      s_W0[swz0] = __ldg(w0g + wr0 * kKU4 + k_u4 + wc0);
      s_W1[swz0] = __ldg(w1g + wr0 * kKU4 + k_u4 + wc0);
      s_W2[swz0] = __ldg(w2g + wr0 * kKU4 + k_u4 + wc0);
      s_W0[swz1] = __ldg(w0g + wr1 * kKU4 + k_u4 + wc0);
      s_W1[swz1] = __ldg(w1g + wr1 * kKU4 + k_u4 + wc0);
      s_W2[swz1] = __ldg(w2g + wr1 * kKU4 + k_u4 + wc0);
    }
    __syncthreads();

    uint32_t a0, a1, a2, a3;
    ldmatrix_x4(a0, a1, a2, a3,
                &s_X[(ldm_a_row << 4) | ((c_u4_warp + ldm_a_c1) ^ (ldm_a_row & 7))]);

#pragma unroll
    for (int nt = 0; nt < kNTiles; ++nt) {
      int br = nt * 8 + ldm_b_r0;
      int b_swz = (br << 4) | ((c_u4_warp + ldm_b_c1) ^ (br & 7));
      uint32_t b0_0, b0_1, b1_0, b1_1, b2_0, b2_1;
      ldmatrix_x2(b0_0, b0_1, &s_W0[b_swz]);
      ldmatrix_x2(b1_0, b1_1, &s_W1[b_swz]);
      ldmatrix_x2(b2_0, b2_1, &s_W2[b_swz]);

      mma_m16n8k16_bf16(acc0[nt][0], acc0[nt][1], acc0[nt][2], acc0[nt][3],
                        a0, a1, a2, a3, b0_0, b0_1);
      mma_m16n8k16_bf16(acc1[nt][0], acc1[nt][1], acc1[nt][2], acc1[nt][3],
                        a0, a1, a2, a3, b1_0, b1_1);
      mma_m16n8k16_bf16(acc1[nt][0], acc1[nt][1], acc1[nt][2], acc1[nt][3],
                        a0, a1, a2, a3, b2_0, b2_1);
    }
    __syncthreads();
  }

  const int g = lane >> 2;
  const int t = lane & 3;
#pragma unroll
  for (int nt = 0; nt < kNTiles; ++nt) {
    s_red[warp][g    ][nt * 8 + 2 * t + 0] = acc0[nt][0] + acc1[nt][0];
    s_red[warp][g    ][nt * 8 + 2 * t + 1] = acc0[nt][1] + acc1[nt][1];
    s_red[warp][g + 8][nt * 8 + 2 * t + 0] = acc0[nt][2] + acc1[nt][2];
    s_red[warp][g + 8][nt * 8 + 2 * t + 1] = acc0[nt][3] + acc1[nt][3];
  }
  __syncthreads();

  if (tid < 128) {
    const int om = tid >> 3;        // 0..15
    const int oc4 = (tid & 7) * 4;  // 0..28
    const int64_t out_row = row_start + om;
    if (out_row < row_limit) {
      auto sum8 = [&](int col) -> float {
        return ((s_red[0][om][col] + s_red[1][om][col]) +
                (s_red[2][om][col] + s_red[3][om][col])) +
               ((s_red[4][om][col] + s_red[5][om][col]) +
                (s_red[6][om][col] + s_red[7][om][col]));
      };
      float4 out_f4 = make_float4(
          sum8(oc4 + 0), sum8(oc4 + 1), sum8(oc4 + 2), sum8(oc4 + 3));
      *reinterpret_cast<float4*>(g_out + out_row * 64LL + n_blk * 32 + oc4) = out_f4;
    }
  }

  if constexpr (kUsePdl) {
    pdl_launch();
  }
}

// ============================================================================
// 3B. 100%-Active-Lane Register-Shuffle `q_norm + k_norm + RoPE + Ulysses Pack`
//     256 threads = 16 half-warps x 5 heads = 80 heads (64 Q + 8 K + 8 V) per row!
//     Preloads `inv_perm[row]`, `rope[row]`, `wq`, `wk` ONCE per row into registers!
// ============================================================================

template <bool kMulti, int kRopeDim, int kWS, bool kUsePdl>
__global__ __launch_bounds__(256, 4)
void rms_rope_pack_sm120_kernel(
    const __nv_bfloat16* __restrict__ qkv_ptr,  // [rows, 80, 128]
    const float* __restrict__ wq_ptr,           // [M_mod, 128] FP32
    const float* __restrict__ wk_ptr,           // [M_mod, 128] FP32
    const int64_t* __restrict__ inv_perm_ptr,   // [rows]
    const float* __restrict__ rope_ptr,         // [rows, kRopeDim] FP32
    __nv_bfloat16* __restrict__ send_ptr,       // [kWS, rows, 80/kWS, 128]
    int64_t rows,
    int64_t M1,
    int64_t M2,
    float eps) {
  constexpr int kHQLoc = 64 / kWS;
  constexpr int kHKVLoc = 8 / kWS;
  constexpr int kPackH = kHQLoc + 2 * kHKVLoc;

  const int64_t row = static_cast<int64_t>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int hw = tid >> 4;     // 0..15 (half-warp id)
  const int lane = tid & 31;
  const int sub = lane & 15;   // 0..15 (8 BF16 elements per lane -> 128 BF16 per half-warp!)
  const int base_lane = lane & 16;
  const uint32_t sub_mask = (lane < 16) ? 0x0000FFFFu : 0xFFFF0000u;

  // Pre-wait prefetch of `inv_perm[row]`, `wq`, `wk`, and `rope[row]` into registers!
  const int64_t src = __ldg(inv_perm_ptr + row);
  int m_idx = 0;
  if constexpr (kMulti) {
    m_idx = static_cast<int>(src >= M1) + static_cast<int>(src >= M2);
  }

  float wq_r[8], wk_r[8];
  {
    const float4* wq4 = reinterpret_cast<const float4*>(wq_ptr + m_idx * 128 + sub * 8);
    const float4* wk4 = reinterpret_cast<const float4*>(wk_ptr + m_idx * 128 + sub * 8);
    float4 q0 = __ldg(wq4 + 0), q1 = __ldg(wq4 + 1);
    float4 k0 = __ldg(wk4 + 0), k1 = __ldg(wk4 + 1);
    wq_r[0] = q0.x; wq_r[1] = q0.y; wq_r[2] = q0.z; wq_r[3] = q0.w;
    wq_r[4] = q1.x; wq_r[5] = q1.y; wq_r[6] = q1.z; wq_r[7] = q1.w;
    wk_r[0] = k0.x; wk_r[1] = k0.y; wk_r[2] = k0.z; wk_r[3] = k0.w;
    wk_r[4] = k1.x; wk_r[5] = k1.y; wk_r[6] = k1.z; wk_r[7] = k1.w;
  }

  float cos_r[8], ssin_r[8];
  int partner_lane = lane ^ 8;
  if constexpr (kRopeDim == 128) {
    const int u_base = (sub & 7) * 8;
    const float sign = (sub < 8) ? -1.0f : 1.0f;
    const float* rp = rope_ptr + row * 128LL;
    float4 s0 = __ldg(reinterpret_cast<const float4*>(rp + u_base));
    float4 s1 = __ldg(reinterpret_cast<const float4*>(rp + u_base + 4));
    float4 c0 = __ldg(reinterpret_cast<const float4*>(rp + 64 + u_base));
    float4 c1 = __ldg(reinterpret_cast<const float4*>(rp + 64 + u_base + 4));
    ssin_r[0] = sign * s0.x; ssin_r[1] = sign * s0.y; ssin_r[2] = sign * s0.z; ssin_r[3] = sign * s0.w;
    ssin_r[4] = sign * s1.x; ssin_r[5] = sign * s1.y; ssin_r[6] = sign * s1.z; ssin_r[7] = sign * s1.w;
    cos_r[0] = c0.x; cos_r[1] = c0.y; cos_r[2] = c0.z; cos_r[3] = c0.w;
    cos_r[4] = c1.x; cos_r[5] = c1.y; cos_r[6] = c1.z; cos_r[7] = c1.w;
  } else {
    // kRopeDim == 96 (half = 48 = 6 lanes of 8 elements)
    partner_lane = base_lane + ((sub < 6) ? (sub + 6) : ((sub < 12) ? (sub - 6) : sub));
    if (sub < 12) {
      const int u_base = ((sub < 6) ? sub : (sub - 6)) * 8;
      const float sign = (sub < 6) ? -1.0f : 1.0f;
      const float* rp = rope_ptr + row * 96LL;
      float4 s0 = __ldg(reinterpret_cast<const float4*>(rp + u_base));
      float4 s1 = __ldg(reinterpret_cast<const float4*>(rp + u_base + 4));
      float4 c0 = __ldg(reinterpret_cast<const float4*>(rp + 48 + u_base));
      float4 c1 = __ldg(reinterpret_cast<const float4*>(rp + 48 + u_base + 4));
      ssin_r[0] = sign * s0.x; ssin_r[1] = sign * s0.y; ssin_r[2] = sign * s0.z; ssin_r[3] = sign * s0.w;
      ssin_r[4] = sign * s1.x; ssin_r[5] = sign * s1.y; ssin_r[6] = sign * s1.z; ssin_r[7] = sign * s1.w;
      cos_r[0] = c0.x; cos_r[1] = c0.y; cos_r[2] = c0.z; cos_r[3] = c0.w;
      cos_r[4] = c1.x; cos_r[5] = c1.y; cos_r[6] = c1.z; cos_r[7] = c1.w;
    } else {
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        ssin_r[k] = 0.0f;
        cos_r[k] = 1.0f;
      }
    }
  }

  if constexpr (kUsePdl) {
    pdl_wait();
  }

  const uint4* qkv_u4 = reinterpret_cast<const uint4*>(qkv_ptr) + src * (80LL * 16LL);
  uint4* send_u4 = reinterpret_cast<uint4*>(send_ptr);

  // Iterations 0..3: 64 Q heads (4 * 16 half-warps)
#pragma unroll
  for (int it = 0; it < 4; ++it) {
    const int q_h = it * 16 + hw;
    const int dst = q_h / kHQLoc;
    const int slot = q_h % kHQLoc;

    uint4 raw_u4 = kUsePdl ? ld_cg_u4(qkv_u4 + q_h * 16 + sub)
                           : ld_stream_u4(qkv_u4 + q_h * 16 + sub);
    float vf[8];
    bf16x8_to_f32x8(raw_u4, vf);

    float sq = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) sq = fmaf(vf[k], vf[k], sq);
    sq += __shfl_xor_sync(sub_mask, sq, 1);
    sq += __shfl_xor_sync(sub_mask, sq, 2);
    sq += __shfl_xor_sync(sub_mask, sq, 4);
    sq += __shfl_xor_sync(sub_mask, sq, 8);
    const float inv_rms = rsqrtf(sq * 0.0078125f + eps);

#pragma unroll
    for (int k = 0; k < 8; ++k) {
      vf[k] = (vf[k] * inv_rms) * wq_r[k];
    }

    float rot[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      float p = (kRopeDim == 128)
                    ? __shfl_xor_sync(sub_mask, vf[k], 8)
                    : __shfl_sync(sub_mask, vf[k], partner_lane);
      rot[k] = vf[k] * cos_r[k] + p * ssin_r[k];
    }

    const int64_t out_idx = ((static_cast<int64_t>(dst) * rows + row) * kPackH + slot) * 16LL + sub;
    send_u4[out_idx] = f32x8_to_bf16x8(rot);
  }

  // Iteration 4: hw 0..7 -> 8 K heads (64..71); hw 8..15 -> 8 V heads (72..79)
  {
    const int head_idx = 64 + hw;
    uint4 raw_u4 = kUsePdl ? ld_cg_u4(qkv_u4 + head_idx * 16 + sub)
                           : ld_stream_u4(qkv_u4 + head_idx * 16 + sub);
    if (hw < 8) {
      const int k_h = hw;
      const int dst = k_h / kHKVLoc;
      const int slot = kHQLoc + (k_h % kHKVLoc);

      float vf[8];
      bf16x8_to_f32x8(raw_u4, vf);
      float sq = 0.0f;
#pragma unroll
      for (int k = 0; k < 8; ++k) sq = fmaf(vf[k], vf[k], sq);
      sq += __shfl_xor_sync(sub_mask, sq, 1);
      sq += __shfl_xor_sync(sub_mask, sq, 2);
      sq += __shfl_xor_sync(sub_mask, sq, 4);
      sq += __shfl_xor_sync(sub_mask, sq, 8);
      const float inv_rms = rsqrtf(sq * 0.0078125f + eps);

#pragma unroll
      for (int k = 0; k < 8; ++k) {
        vf[k] = (vf[k] * inv_rms) * wk_r[k];
      }

      float rot[8];
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        float p = (kRopeDim == 128)
                      ? __shfl_xor_sync(sub_mask, vf[k], 8)
                      : __shfl_sync(sub_mask, vf[k], partner_lane);
        rot[k] = vf[k] * cos_r[k] + p * ssin_r[k];
      }
      const int64_t out_idx = ((static_cast<int64_t>(dst) * rows + row) * kPackH + slot) * 16LL + sub;
      send_u4[out_idx] = f32x8_to_bf16x8(rot);
    } else {
      const int v_h = hw - 8;
      const int dst = v_h / kHKVLoc;
      const int slot = kHQLoc + kHKVLoc + (v_h % kHKVLoc);
      const int64_t out_idx = ((static_cast<int64_t>(dst) * rows + row) * kPackH + slot) * 16LL + sub;
      send_u4[out_idx] = raw_u4;
    }
  }

  if constexpr (kUsePdl) {
    pdl_launch();
  }
}

// ============================================================================
// 3C. SM120 PDL Strided Zero-Copy LSE Sink Rescale & Padding Zero-Fill
// ============================================================================

template <bool kUsePdl>
__global__ __launch_bounds__(128, 6)
void sink_rescale_sm120_kernel(
    const __nv_bfloat16* __restrict__ out_ptr,
    const float* __restrict__ lse_ptr,
    const float* __restrict__ sinks_ptr,
    __nv_bfloat16* __restrict__ y_ptr,
    int64_t valid,
    int h_loc,
    float lse_mult,
    int64_t out_stride_s_u4,
    int64_t out_stride_h_u4,
    int64_t lse_stride_h,
    int64_t lse_stride_s) {
  const int64_t t = static_cast<int64_t>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int h = static_cast<int>(blockIdx.y) * 8 + (tid >> 4);
  const int d_u4 = tid & 15;

  // Pre-wait prefetch of sink logit `sinks[h]`
  const float sink_v = __ldg(sinks_ptr + h);

  if constexpr (kUsePdl) {
    pdl_wait();
  }

  uint4* dst = reinterpret_cast<uint4*>(y_ptr) + (t * h_loc + h) * 16LL + d_u4;
  if (t >= valid) {
    *dst = make_uint4(0, 0, 0, 0);
  } else {
    const uint4* src = reinterpret_cast<const uint4*>(out_ptr) +
                       t * out_stride_s_u4 + h * out_stride_h_u4 + d_u4;
    uint4 ov = kUsePdl ? ld_cg_u4(src) : __ldg(src);
    const float* lp = lse_ptr + h * lse_stride_h + t * lse_stride_s;
    const float lse_v = (kUsePdl ? ld_cg_f32(lp) : __ldg(lp)) * lse_mult;
    const float w = sigmoid_exact(lse_v - sink_v);

    float vf[8];
    bf16x8_to_f32x8(ov, vf);
#pragma unroll
    for (int k = 0; k < 8; ++k) vf[k] *= w;
    *dst = f32x8_to_bf16x8(vf);
  }

  if constexpr (kUsePdl) {
    pdl_launch();
  }
}

// ============================================================================
// 3D. SM120 PDL Ulysses Unpermute + Sigmoid Gate (`receive_gate_sm120`)
//     Pre-Wait prefetches `perm[t]` & computes `sigmoid(g)` BEFORE `pdl_wait()`!
// ============================================================================

template <bool kUsePdl>
__global__ __launch_bounds__(128, 6)
void receive_gate_sm120_kernel(
    const __nv_bfloat16* __restrict__ back_ptr,  // [ws, rows, 64/ws, 128]
    const float* __restrict__ g_ptr,             // [rows, 64] FP32
    const int64_t* __restrict__ perm_ptr,        // [rows]
    __nv_bfloat16* __restrict__ y_ptr,           // [rows, 8192]
    int64_t rows,
    int groups_per_rank) {                       // (64 / ws) / 8
  const int64_t t = static_cast<int64_t>(blockIdx.x);
  const int grp = static_cast<int>(blockIdx.y);  // 0..7
  const int tid = static_cast<int>(threadIdx.x);
  const int h_in_grp = tid >> 4;                 // 0..7

  // Pre-wait: load perm[t] and compute exact sigmoid(g) while NCCL finishes!
  const int64_t src = __ldg(perm_ptr + t);
  const float gv = __ldg(g_ptr + t * 64LL + grp * 8 + h_in_grp);
  const float gate = sigmoid_exact(gv);

  if constexpr (kUsePdl) {
    pdl_wait();
  }

  const int p_idx = grp / groups_per_rank;
  const int sub_g = grp % groups_per_rank;
  const int64_t back_u4_off =
      (((static_cast<int64_t>(p_idx) * rows + src) * groups_per_rank + sub_g) * 128LL) + tid;
  const uint4* bg = reinterpret_cast<const uint4*>(back_ptr) + back_u4_off;
  uint4 bv = kUsePdl ? ld_cg_u4(bg) : ld_stream_u4(bg);

  float vf[8];
  bf16x8_to_f32x8(bv, vf);
#pragma unroll
  for (int k = 0; k < 8; ++k) vf[k] *= gate;

  uint4* yg = reinterpret_cast<uint4*>(y_ptr) + (t * 8LL + grp) * 128LL + tid;
  uint4 out_u4 = f32x8_to_bf16x8(vf);
  if constexpr (kUsePdl) st_cg_u4(yg, out_u4);
  else *yg = out_u4;

  if constexpr (kUsePdl) {
    pdl_launch();
  }
}

}  // namespace

// ============================================================================
// Host Launch Wrappers
// ============================================================================

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> mhc_gates_sinkhorn_sm120(
    torch::Tensor h,
    double eps,
    int64_t iters,
    bool use_pdl) {
  TORCH_CHECK(h.is_cuda() && h.is_contiguous() && h.scalar_type() == torch::kFloat,
              "h must be contiguous CUDA float32");
  TORCH_CHECK(h.dim() == 2 && h.size(1) == 24 && iters == 20,
              "mhc_gates_sinkhorn_sm120 expects [T, 24] and iters == 20");

  const int64_t T = h.size(0);
  auto bf16_opts = h.options().dtype(torch::kBFloat16);
  auto pre_gate = torch::empty({T, 4}, bf16_opts);
  auto post_gate = torch::empty({T, 4}, bf16_opts);
  auto res = torch::empty({T, 4, 4}, bf16_opts);
  if (T == 0) return {pre_gate, post_gate, res};

  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const bool pdl = use_pdl && (at::cuda::getCurrentDeviceProperties()->major >= 9);
  dim3 grid(static_cast<uint32_t>((T + 15) / 16));
  dim3 block(256);

  auto fn = pdl ? mhc_gates_sinkhorn_sm120_kernel<20, true>
                : mhc_gates_sinkhorn_sm120_kernel<20, false>;
  launch_pdl_ex(
      fn, grid, block, stream, pdl,
      h.data_ptr<float>(),
      reinterpret_cast<__nv_bfloat16*>(pre_gate.data_ptr<at::BFloat16>()),
      reinterpret_cast<__nv_bfloat16*>(post_gate.data_ptr<at::BFloat16>()),
      reinterpret_cast<__nv_bfloat16*>(res.data_ptr<at::BFloat16>()),
      T, static_cast<float>(eps));
  return {pre_gate, post_gate, res};
}

torch::Tensor mhc_pre_mix_sm120(
    torch::Tensor s,
    torch::Tensor pre_gate,
    bool use_pdl) {
  TORCH_CHECK(s.is_cuda() && s.is_contiguous() && pre_gate.is_contiguous(),
              "s and pre_gate must be contiguous CUDA tensors");
  TORCH_CHECK(s.scalar_type() == torch::kBFloat16 && pre_gate.scalar_type() == torch::kBFloat16,
              "s and pre_gate must be bfloat16");
  TORCH_CHECK(s.dim() == 3 && s.size(1) == 4 && s.size(2) == 6144,
              "s must have shape [T, 4, 6144]");

  const int64_t T = s.size(0);
  auto mixed = torch::empty({T, 6144}, s.options());
  if (T == 0) return mixed;

  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const bool pdl = use_pdl && (at::cuda::getCurrentDeviceProperties()->major >= 9);
  dim3 grid(static_cast<uint32_t>(T * 3));
  dim3 block(256);

  auto fn = pdl ? mhc_pre_mix_sm120_kernel<true> : mhc_pre_mix_sm120_kernel<false>;
  launch_pdl_ex(
      fn, grid, block, stream, pdl,
      reinterpret_cast<const __nv_bfloat16*>(s.data_ptr<at::BFloat16>()),
      reinterpret_cast<const __nv_bfloat16*>(pre_gate.data_ptr<at::BFloat16>()),
      reinterpret_cast<__nv_bfloat16*>(mixed.data_ptr<at::BFloat16>()));
  return mixed;
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> mhc_pre_fused_sm120(
    torch::Tensor s,
    torch::Tensor w0,
    torch::Tensor w1,
    torch::Tensor w2,
    torch::Tensor bias,
    int64_t t0,
    int64_t t1,
    double eps,
    int64_t iters,
    bool multi,
    bool use_pdl) {
  TORCH_CHECK(s.is_cuda() && s.is_contiguous() && s.scalar_type() == torch::kBFloat16,
              "s must be contiguous CUDA bfloat16");
  TORCH_CHECK(s.dim() == 3 && s.size(1) == 4 && s.size(2) == 6144 && iters == 20,
              "mhc_pre_fused_sm120 expects s [T, 4, 6144] and iters == 20");

  const int64_t T = s.size(0);
  auto bf16_opts = s.options();
  auto pre_gate = torch::empty({T, 4}, bf16_opts);
  auto post_gate = torch::empty({T, 4}, bf16_opts);
  auto res = torch::empty({T, 4, 4}, bf16_opts);
  auto mixed = torch::empty({T, 6144}, bf16_opts);
  if (T == 0) return {post_gate, res, mixed};

  auto part = torch::empty({4, T, 32}, s.options().dtype(torch::kFloat));

  int64_t tiles0 = 0, tiles1 = 0, total_tiles = 0;
  if (multi) {
    tiles0 = (t0 + 15) / 16;
    tiles1 = ((t1 - t0) + 15) / 16;
    int64_t tiles2 = ((T - t1) + 15) / 16;
    total_tiles = tiles0 + tiles1 + tiles2;
  } else {
    total_tiles = (T + 15) / 16;
  }

  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const bool pdl = use_pdl && (at::cuda::getCurrentDeviceProperties()->major >= 9);

  const auto* sp = reinterpret_cast<const __nv_bfloat16*>(s.data_ptr<at::BFloat16>());
  const auto* w0p = reinterpret_cast<const __nv_bfloat16*>(w0.data_ptr<at::BFloat16>());
  const auto* w1p = reinterpret_cast<const __nv_bfloat16*>(w1.data_ptr<at::BFloat16>());
  const auto* w2p = reinterpret_cast<const __nv_bfloat16*>(w2.data_ptr<at::BFloat16>());
  float* pp = part.data_ptr<float>();
  const float* bp = bias.data_ptr<float>();
  auto* preg_p = reinterpret_cast<__nv_bfloat16*>(pre_gate.data_ptr<at::BFloat16>());
  auto* postg_p = reinterpret_cast<__nv_bfloat16*>(post_gate.data_ptr<at::BFloat16>());
  auto* resp = reinterpret_cast<__nv_bfloat16*>(res.data_ptr<at::BFloat16>());
  auto* mixp = reinterpret_cast<__nv_bfloat16*>(mixed.data_ptr<at::BFloat16>());

  if (total_tiles > 0) {
    if (multi) {
      auto k1 = pdl ? mhc_rms_proj_splitk_sm120_kernel<true, true>
                    : mhc_rms_proj_splitk_sm120_kernel<true, false>;
      launch_pdl_ex(k1, dim3(static_cast<uint32_t>(total_tiles), 4), dim3(256), stream, pdl,
                    sp, w0p, w1p, w2p, pp, T, t0, t1, tiles0, tiles1);
    } else {
      auto k1 = pdl ? mhc_rms_proj_splitk_sm120_kernel<false, true>
                    : mhc_rms_proj_splitk_sm120_kernel<false, false>;
      launch_pdl_ex(k1, dim3(static_cast<uint32_t>(total_tiles), 4), dim3(256), stream, pdl,
                    sp, w0p, w1p, w2p, pp, T, 0, 0, 0, 0);
    }
  }

  auto k2 = pdl ? mhc_splitk_gates_sinkhorn_sm120_kernel<20, true>
                : mhc_splitk_gates_sinkhorn_sm120_kernel<20, false>;
  launch_pdl_ex(k2, dim3(static_cast<uint32_t>((T + 15) / 16)), dim3(256), stream, pdl,
                pp, bp, preg_p, postg_p, resp, T, static_cast<float>(eps));

  auto k3 = pdl ? mhc_pre_mix_sm120_kernel<true> : mhc_pre_mix_sm120_kernel<false>;
  launch_pdl_ex(k3, dim3(static_cast<uint32_t>(T * 3)), dim3(256), stream, pdl,
                sp, preg_p, mixp);

  return {post_gate, res, mixed};
}

torch::Tensor mhc_post_mix_sm120(
    torch::Tensor s,
    torch::Tensor out,
    torch::Tensor h_post,
    torch::Tensor h_res,
    bool use_pdl) {
  TORCH_CHECK(s.is_cuda() && s.is_contiguous() && out.is_contiguous() &&
              h_post.is_contiguous() && h_res.is_contiguous(),
              "all inputs to mhc_post_mix_sm120 must be contiguous CUDA tensors");
  TORCH_CHECK(s.dim() == 3 && s.size(1) == 4 && s.size(2) == 6144,
              "s must have shape [T, 4, 6144]");

  const int64_t T = s.size(0);
  auto result = torch::empty_like(s);
  if (T == 0) return result;

  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const bool pdl = use_pdl && (at::cuda::getCurrentDeviceProperties()->major >= 9);

  auto fn = pdl ? mhc_post_mix_sm120_kernel<true> : mhc_post_mix_sm120_kernel<false>;
  launch_pdl_ex(
      fn, dim3(static_cast<uint32_t>(T * 3)), dim3(256), stream, pdl,
      reinterpret_cast<const __nv_bfloat16*>(s.data_ptr<at::BFloat16>()),
      reinterpret_cast<const __nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
      reinterpret_cast<const __nv_bfloat16*>(h_post.data_ptr<at::BFloat16>()),
      reinterpret_cast<const __nv_bfloat16*>(h_res.data_ptr<at::BFloat16>()),
      reinterpret_cast<__nv_bfloat16*>(result.data_ptr<at::BFloat16>()));
  return result;
}

torch::Tensor attn_prenorm_only_sm120(
    torch::Tensor x_in,
    torch::Tensor norm_w,
    int64_t t0,
    int64_t t1,
    double eps,
    bool multi_norm,
    bool use_pdl) {
  TORCH_CHECK(x_in.is_cuda() && x_in.is_contiguous() && x_in.scalar_type() == torch::kBFloat16,
              "x_in must be contiguous CUDA bfloat16");
  TORCH_CHECK(x_in.dim() == 2 && x_in.size(1) == 6144,
              "x_in must have shape [rows, 6144]");
  TORCH_CHECK(norm_w.is_cuda() && norm_w.is_contiguous() && norm_w.scalar_type() == torch::kFloat,
              "norm_w must be contiguous CUDA float32");

  const int64_t rows = x_in.size(0);
  auto x_norm = torch::empty_like(x_in);
  if (rows == 0) return x_norm;

  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const bool pdl = use_pdl && (at::cuda::getCurrentDeviceProperties()->major >= 9);

  if (multi_norm) {
    auto kn = pdl ? prenorm_6144_sm120_kernel<true, true>
                  : prenorm_6144_sm120_kernel<true, false>;
    launch_pdl_ex(kn, dim3(static_cast<uint32_t>(rows)), dim3(256), stream, pdl,
                  reinterpret_cast<const __nv_bfloat16*>(x_in.data_ptr<at::BFloat16>()),
                  norm_w.data_ptr<float>(),
                  reinterpret_cast<__nv_bfloat16*>(x_norm.data_ptr<at::BFloat16>()),
                  t0, t1, static_cast<float>(eps));
  } else {
    auto kn = pdl ? prenorm_6144_sm120_kernel<false, true>
                  : prenorm_6144_sm120_kernel<false, false>;
    launch_pdl_ex(kn, dim3(static_cast<uint32_t>(rows)), dim3(256), stream, pdl,
                  reinterpret_cast<const __nv_bfloat16*>(x_in.data_ptr<at::BFloat16>()),
                  norm_w.data_ptr<float>(),
                  reinterpret_cast<__nv_bfloat16*>(x_norm.data_ptr<at::BFloat16>()),
                  0, 0, static_cast<float>(eps));
  }
  return x_norm;
}

torch::Tensor attn_linear_g_only_sm120(
    torch::Tensor x_norm,
    torch::Tensor wg0,
    torch::Tensor wg1,
    torch::Tensor wg2,
    torch::Tensor g_out,
    int64_t t0,
    int64_t t1,
    bool multi_gate,
    bool use_pdl) {
  TORCH_CHECK(x_norm.is_cuda() && x_norm.is_contiguous() && x_norm.scalar_type() == torch::kBFloat16,
              "x_norm must be contiguous CUDA bfloat16");
  TORCH_CHECK(x_norm.dim() == 2 && x_norm.size(1) == 6144,
              "x_norm must have shape [rows, 6144]");
  const int64_t rows = x_norm.size(0);
  TORCH_CHECK(g_out.is_cuda() && g_out.is_contiguous() && g_out.scalar_type() == torch::kFloat &&
              g_out.dim() == 2 && g_out.size(0) == rows && g_out.size(1) == 64,
              "g_out must be contiguous CUDA float32 [rows, 64]");
  if (rows == 0) return g_out;

  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const bool pdl = use_pdl && (at::cuda::getCurrentDeviceProperties()->major >= 9);

  int64_t tiles0 = 0, tiles1 = 0, total_tiles = 0;
  if (multi_gate) {
    tiles0 = (t0 + 15) / 16;
    tiles1 = ((t1 - t0) + 15) / 16;
    int64_t tiles2 = ((rows - t1) + 15) / 16;
    total_tiles = tiles0 + tiles1 + tiles2;
  } else {
    total_tiles = (rows + 15) / 16;
  }

  if (total_tiles > 0) {
    if (multi_gate) {
      auto kg = pdl ? linear_g_3slice_tc_sm120_kernel<true, true>
                    : linear_g_3slice_tc_sm120_kernel<true, false>;
      launch_pdl_ex(kg, dim3(static_cast<uint32_t>(total_tiles), 2), dim3(256), stream, pdl,
                    reinterpret_cast<const __nv_bfloat16*>(x_norm.data_ptr<at::BFloat16>()),
                    reinterpret_cast<const __nv_bfloat16*>(wg0.data_ptr<at::BFloat16>()),
                    reinterpret_cast<const __nv_bfloat16*>(wg1.data_ptr<at::BFloat16>()),
                    reinterpret_cast<const __nv_bfloat16*>(wg2.data_ptr<at::BFloat16>()),
                    g_out.data_ptr<float>(),
                    rows, t0, t1, tiles0, tiles1);
    } else {
      auto kg = pdl ? linear_g_3slice_tc_sm120_kernel<false, true>
                    : linear_g_3slice_tc_sm120_kernel<false, false>;
      launch_pdl_ex(kg, dim3(static_cast<uint32_t>(total_tiles), 2), dim3(256), stream, pdl,
                    reinterpret_cast<const __nv_bfloat16*>(x_norm.data_ptr<at::BFloat16>()),
                    reinterpret_cast<const __nv_bfloat16*>(wg0.data_ptr<at::BFloat16>()),
                    reinterpret_cast<const __nv_bfloat16*>(wg1.data_ptr<at::BFloat16>()),
                    reinterpret_cast<const __nv_bfloat16*>(wg2.data_ptr<at::BFloat16>()),
                    g_out.data_ptr<float>(),
                    rows, 0, 0, 0, 0);
    }
  }
  return g_out;
}

std::tuple<torch::Tensor, torch::Tensor> attn_prenorm_gate_sm120(
    torch::Tensor x_in,
    torch::Tensor norm_w,
    torch::Tensor wg0,
    torch::Tensor wg1,
    torch::Tensor wg2,
    int64_t t0,
    int64_t t1,
    double eps,
    bool multi_norm,
    bool multi_gate,
    bool use_pdl) {
  auto x_norm = attn_prenorm_only_sm120(x_in, norm_w, t0, t1, eps, multi_norm, use_pdl);
  auto g_out = torch::empty({x_in.size(0), 64}, x_in.options().dtype(torch::kFloat));
  attn_linear_g_only_sm120(x_norm, wg0, wg1, wg2, g_out, t0, t1, multi_gate, use_pdl);
  return {x_norm, g_out};
}

torch::Tensor rms_rope_pack_out_sm120(
    torch::Tensor qkv,
    torch::Tensor wq,
    torch::Tensor wk,
    torch::Tensor inv_perm,
    torch::Tensor rope,
    torch::Tensor send,
    int64_t ws,
    int64_t m1,
    int64_t m2,
    double eps,
    bool multi,
    bool use_pdl) {
  TORCH_CHECK(qkv.is_cuda() && qkv.is_contiguous() && qkv.scalar_type() == torch::kBFloat16,
              "qkv must be contiguous CUDA bfloat16");
  TORCH_CHECK(wq.is_cuda() && wq.is_contiguous() && wq.scalar_type() == torch::kFloat &&
              wk.is_cuda() && wk.is_contiguous() && wk.scalar_type() == torch::kFloat,
              "wq, wk must be contiguous CUDA float32");
  TORCH_CHECK(inv_perm.is_cuda() && inv_perm.is_contiguous() && inv_perm.scalar_type() == torch::kLong,
              "inv_perm must be contiguous CUDA int64");
  TORCH_CHECK(rope.is_cuda() && rope.is_contiguous() && rope.scalar_type() == torch::kFloat,
              "rope must be contiguous CUDA float32");
  TORCH_CHECK(ws == 8 || ws == 4 || ws == 2 || ws == 1, "ws must be in {1, 2, 4, 8}");

  const int64_t rows = qkv.size(0);
  const int64_t pack_h = 80 / ws;
  TORCH_CHECK(send.is_cuda() && send.is_contiguous() && send.scalar_type() == torch::kBFloat16 &&
              send.numel() == ws * rows * pack_h * 128,
              "send must be contiguous CUDA bfloat16 with ws * rows * (80/ws) * 128 elements");
  if (rows == 0) return send;

  const int64_t r_dim = rope.size(-1);
  TORCH_CHECK(r_dim == 128 || r_dim == 96, "rope last dim must be 96 or 128");

  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const bool pdl = use_pdl && (at::cuda::getCurrentDeviceProperties()->major >= 9);
  dim3 grid(static_cast<uint32_t>(rows));
  dim3 block(256);

  const auto* qkv_p = reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr<at::BFloat16>());
  const float* wq_p = wq.data_ptr<float>();
  const float* wk_p = wk.data_ptr<float>();
  const int64_t* inv_p = inv_perm.data_ptr<int64_t>();
  const float* rope_p = rope.data_ptr<float>();
  auto* send_p = reinterpret_cast<__nv_bfloat16*>(send.data_ptr<at::BFloat16>());
  const float eps_f = static_cast<float>(eps);

#define DISPATCH_ROPE_WS(MULTI_B, RDIM, WS_V, PDL_B)                                        \
  launch_pdl_ex(rms_rope_pack_sm120_kernel<MULTI_B, RDIM, WS_V, PDL_B>,                     \
                grid, block, stream, PDL_B,                                                 \
                qkv_p, wq_p, wk_p, inv_p, rope_p, send_p, rows, m1, m2, eps_f)

#define DISPATCH_WS(MULTI_B, RDIM, PDL_B)                                                   \
  do {                                                                                      \
    if (ws == 8) { DISPATCH_ROPE_WS(MULTI_B, RDIM, 8, PDL_B); }                             \
    else if (ws == 4) { DISPATCH_ROPE_WS(MULTI_B, RDIM, 4, PDL_B); }                        \
    else if (ws == 2) { DISPATCH_ROPE_WS(MULTI_B, RDIM, 2, PDL_B); }                        \
    else { DISPATCH_ROPE_WS(MULTI_B, RDIM, 1, PDL_B); }                                     \
  } while (0)

  if (multi) {
    if (r_dim == 128) {
      if (pdl) DISPATCH_WS(true, 128, true); else DISPATCH_WS(true, 128, false);
    } else {
      if (pdl) DISPATCH_WS(true, 96, true); else DISPATCH_WS(true, 96, false);
    }
  } else {
    if (r_dim == 128) {
      if (pdl) DISPATCH_WS(false, 128, true); else DISPATCH_WS(false, 128, false);
    } else {
      if (pdl) DISPATCH_WS(false, 96, true); else DISPATCH_WS(false, 96, false);
    }
  }

#undef DISPATCH_WS
#undef DISPATCH_ROPE_WS
  return send;
}

torch::Tensor rms_rope_pack_sm120(
    torch::Tensor qkv,
    torch::Tensor wq,
    torch::Tensor wk,
    torch::Tensor inv_perm,
    torch::Tensor rope,
    int64_t ws,
    int64_t m1,
    int64_t m2,
    double eps,
    bool multi,
    bool use_pdl) {
  TORCH_CHECK(ws == 8 || ws == 4 || ws == 2 || ws == 1, "ws must be in {1, 2, 4, 8}");
  const int64_t rows = qkv.size(0);
  const int64_t pack_h = 80 / ws;
  auto send = torch::empty({ws, rows, pack_h, 128}, qkv.options());
  return rms_rope_pack_out_sm120(qkv, wq, wk, inv_perm, rope, send, ws, m1, m2, eps, multi, use_pdl);
}

torch::Tensor sink_rescale_sm120(
    torch::Tensor out,
    torch::Tensor lse,
    torch::Tensor sinks,
    int64_t s_total,
    int64_t valid,
    double lse_mult,
    bool use_pdl) {
  // out: [1, valid, H_loc, 128], lse: [1, H_loc, valid], sinks: [H_loc]
  TORCH_CHECK(out.is_cuda() && lse.is_cuda() && sinks.is_cuda() && sinks.is_contiguous(),
              "sink_rescale_sm120 expects CUDA tensors and contiguous sinks");
  TORCH_CHECK(out.scalar_type() == torch::kBFloat16 &&
              lse.scalar_type() == torch::kFloat &&
              sinks.scalar_type() == torch::kFloat,
              "sink_rescale_sm120 expects bf16 out and float32 lse/sinks");
  TORCH_CHECK(out.dim() == 4 && out.size(3) == 128 && out.stride(3) == 1 &&
              (out.size(2) % 8 == 0) && (out.stride(1) % 8 == 0) && (out.stride(2) % 8 == 0),
              "sink_rescale_sm120 expects [1, valid, H_loc, 128] with 8-element aligned strides");

  const int64_t h_loc = out.size(2);
  auto y = torch::empty({s_total, h_loc, 128}, out.options());
  if (s_total == 0) return y;

  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const bool pdl = use_pdl && (at::cuda::getCurrentDeviceProperties()->major >= 9);
  dim3 grid(static_cast<uint32_t>(s_total), static_cast<uint32_t>(h_loc / 8));
  dim3 block(128);

  auto fn = pdl ? sink_rescale_sm120_kernel<true> : sink_rescale_sm120_kernel<false>;
  launch_pdl_ex(
      fn, grid, block, stream, pdl,
      reinterpret_cast<const __nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
      lse.data_ptr<float>(),
      sinks.data_ptr<float>(),
      reinterpret_cast<__nv_bfloat16*>(y.data_ptr<at::BFloat16>()),
      valid,
      static_cast<int>(h_loc),
      static_cast<float>(lse_mult),
      out.stride(1) / 8,
      out.stride(2) / 8,
      lse.stride(1),
      lse.stride(2));
  return y;
}

torch::Tensor receive_gate_out_sm120(
    torch::Tensor back,
    torch::Tensor g,
    torch::Tensor perm,
    torch::Tensor y,
    int64_t rows,
    int64_t ws,
    bool use_pdl) {
  TORCH_CHECK(back.is_cuda() && back.is_contiguous() && back.scalar_type() == torch::kBFloat16 &&
              back.numel() == rows * 8192,
              "back must be contiguous CUDA bfloat16 with rows * 8192 elements");
  TORCH_CHECK(g.is_cuda() && g.is_contiguous() && g.scalar_type() == torch::kFloat &&
              g.numel() == rows * 64,
              "g must be contiguous CUDA float32 with rows * 64 elements");
  TORCH_CHECK(perm.is_cuda() && perm.is_contiguous() && perm.scalar_type() == torch::kLong &&
              perm.numel() == rows,
              "perm must be contiguous CUDA int64 with rows elements");
  TORCH_CHECK(y.is_cuda() && y.is_contiguous() && y.scalar_type() == torch::kBFloat16 &&
              y.numel() == rows * 8192,
              "y must be contiguous CUDA bfloat16 with rows * 8192 elements");
  TORCH_CHECK(ws == 8 || ws == 4 || ws == 2 || ws == 1, "ws must be in {1, 2, 4, 8}");

  if (rows == 0) return y;

  const int groups_per_rank = static_cast<int>((64 / ws) / 8);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const bool pdl = use_pdl && (at::cuda::getCurrentDeviceProperties()->major >= 9);
  dim3 grid(static_cast<uint32_t>(rows), 8);
  dim3 block(128);

  auto fn = pdl ? receive_gate_sm120_kernel<true> : receive_gate_sm120_kernel<false>;
  launch_pdl_ex(
      fn, grid, block, stream, pdl,
      reinterpret_cast<const __nv_bfloat16*>(back.data_ptr<at::BFloat16>()),
      g.data_ptr<float>(),
      perm.data_ptr<int64_t>(),
      reinterpret_cast<__nv_bfloat16*>(y.data_ptr<at::BFloat16>()),
      rows,
      groups_per_rank);
  return y;
}

torch::Tensor receive_gate_sm120(
    torch::Tensor back,
    torch::Tensor g,
    torch::Tensor perm,
    int64_t rows,
    int64_t ws,
    bool use_pdl) {
  auto y = torch::empty({rows, 8192}, back.options());
  return receive_gate_out_sm120(back, g, perm, y, rows, ws, use_pdl);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("mhc_gates_sinkhorn_sm120", &mhc_gates_sinkhorn_sm120,
        "SM120 Warp-Cooperative Register-Resident Softmax + 20-Iter Sinkhorn + Gates");
  m.def("mhc_pre_mix_sm120", &mhc_pre_mix_sm120,
        "SM120 PDL 128-bit uint4 L2::256B HyperConnection Pre-Mix");
  m.def("mhc_pre_fused_sm120", &mhc_pre_fused_sm120,
        "SM120 PDL 3-Stage Fused HyperConnection.pre (Split-K 3-Slice TC + 20-Iter Sinkhorn + Pre-Mix)");
  m.def("mhc_post_mix_sm120", &mhc_post_mix_sm120,
        "SM120 Double-Sided PDL 128-bit uint4 HyperConnection Post-Mix");
  m.def("attn_prenorm_only_sm120", &attn_prenorm_only_sm120,
        "SM120 PDL 1-Pass Register-Resident RMSNorm(6144)");
  m.def("attn_linear_g_only_sm120", &attn_linear_g_only_sm120,
        "SM120 PDL 3-Slice BF16 TC Attention Gate Projection into preallocated FP32 buffer");
  m.def("attn_prenorm_gate_sm120", &attn_prenorm_gate_sm120,
        "SM120 PDL 1-Pass RMSNorm(6144) + 3-Slice BF16 TC Attention Gate Projection");
  m.def("rms_rope_pack_out_sm120", &rms_rope_pack_out_sm120,
        "SM120 100%-Active-Lane Register-Shuffle QK RMSNorm + RoPE + Ulysses Send Pack into preallocated buffer");
  m.def("rms_rope_pack_sm120", &rms_rope_pack_sm120,
        "SM120 100%-Active-Lane Register-Shuffle QK RMSNorm + RoPE + Ulysses Send Pack");
  m.def("sink_rescale_sm120", &sink_rescale_sm120,
        "SM120 PDL Strided Zero-Copy LSE Sink Rescale & Padding Zero-Fill");
  m.def("receive_gate_out_sm120", &receive_gate_out_sm120,
        "SM120 PDL Ulysses Unpermute + Exact Sigmoid Output Gate into preallocated buffer");
  m.def("receive_gate_sm120", &receive_gate_sm120,
        "SM120 PDL Ulysses Unpermute + Exact Sigmoid Output Gate");
}
