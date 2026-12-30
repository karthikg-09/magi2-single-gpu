// Use of this source code is governed by the license in the LICENSE file at the root of this repository.

// Blackwell SM120 Blackwell SM120 (`sm_120` / `sm_120a`) Zero-Sync MultiHeadMoE Bucketing,
// Direct Strided `uint4` Gather, Vectorized Clamped `swiglu7`, and Deterministic FP32 Combine.
//
// Key SM120 Hardware Optimizations:
//   1. `moe_build_block_hist_sm120`: Shared-memory 256-bin histogram per 128-token block (zero
//      `cudaMemsetAsync`, zero `torch.sort` radix passes).
//   2. `moe_scan_offsets_sm120`: Single-CTA fused column scan + warp-shuffle prefix sum producing
//      both `F.grouped_mm` `int32` inclusive `offsets` and exclusive `bases` in 1 launch (~2 us),
//      with `griddepcontrol.launch_dependents` overlapping `moe_bucket_gather_sm120` spin-up.
//   3. `moe_bucket_gather_sm120`: 1-cycle SMEM `int4` multicast deterministic bucket ranking
//      (ZERO global/shared atomics during ranking!) + direct strided `x[s, h, :]` `uint4` 128-bit
//      register load with `K`-way coalesced fan-out (reads `x` ONCE without `x.transpose(0, 1)`
//      copy) + zero-cost in-flight `block_hist` reset eliminating next layer's `zero_` launch.
//   4. `swiglu7_bf16_sm120`: Grid-stride `uint4` (8x BF16) coherent streaming clamped SwiGLU7
//      (`min(g, 7) * sigmoid(1.702 * min(g, 7)) * (clamp(u, -7, 7) + 1)`), supporting both
//      contiguous output and zero-allocation in-place strided `gate_up[:, :F]` overwrite.
//   5. `moe_combine_fp32_sm120`: PDL-overlapped metadata prefetch (`int4`/`float4`) + `uint4`
//      streaming loads + exact fixed-order FP32 weighted sum (`ZERO atomicAdd`, `self_rel_l2 == 0`).
//   6. Full `int64_t` pointer arithmetic everywhere for sequence lengths up to `S = 94,032`
//      (`M_tok > 1.5M`, `M_tok * 4096 > 6.1e9 > 2^31`).

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cmath>

namespace {

constexpr int kBlockS = 128;
constexpr int kMaxExperts = 256;
constexpr int kMaxScanGroups = 4096;  // Up to 16 local heads * 256 experts

__device__ __forceinline__ uint4 ld_cs_u4(const uint4* ptr) {
  uint4 v;
  asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(ptr));
  return v;
}

__device__ __forceinline__ void st_cs_u4(uint4* ptr, uint4 v) {
  asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
               :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
               : "memory");
}

__device__ __forceinline__ void pdl_wait() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

__device__ __forceinline__ void pdl_launch() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

inline bool device_supports_pdl(int dev) {
  static int8_t cache[16] = {-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1};
  if (dev >= 0 && dev < 16) {
    int8_t v = cache[dev];
    if (v < 0) {
      v = (at::cuda::getDeviceProperties(static_cast<c10::DeviceIndex>(dev))->major >= 9) ? 1 : 0;
      cache[dev] = v;
    }
    return v != 0;
  }
  return at::cuda::getCurrentDeviceProperties()->major >= 9;
}

template <typename KernelT, typename... Args>
inline void launch_kernel_pdl(
    KernelT kernel,
    dim3 grid,
    dim3 block,
    cudaStream_t stream,
    bool use_pdl,
    Args... args) {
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
  TORCH_CHECK(err == cudaSuccess, "rba_sm120_moe_grouped launch failed: ", cudaGetErrorString(err));
}

// ============================================================================
// KERNEL 1: Shared-Memory Per-Block Expert Histogram (for standalone _experts)
// ============================================================================
template <bool USE_PDL>
__global__ __launch_bounds__(256, 6)
void moe_build_block_hist_kernel(
    const int32_t* __restrict__ ids,       // [lH, S_chunk, K] (head stride = stride_ids_h)
    int32_t* __restrict__ block_hist,      // [lH, NB_chunk, E] (head stride = stride_bh_h)
    int S,
    int NB,
    int64_t stride_ids_h,
    int64_t stride_bh_h,
    int K,
    int E) {
  if constexpr (USE_PDL) {
    pdl_wait();
  }
  __shared__ int32_t s_hist[kMaxExperts];

  const int b = static_cast<int>(blockIdx.x);
  const int h = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);

  s_hist[tid] = 0;
  __syncthreads();

  const int t_start = b * kBlockS;
  if (t_start < S) {
    const int cnt_t = min(kBlockS, S - t_start);
    const int n_items = cnt_t * K;
    const int64_t id_base = static_cast<int64_t>(h) * stride_ids_h + static_cast<int64_t>(t_start) * K;
    for (int i = tid; i < n_items; i += 256) {
      const int32_t e = ids[id_base + i];
      if (static_cast<uint32_t>(e) < static_cast<uint32_t>(E)) {
        atomicAdd(&s_hist[e], 1);
      }
    }
  }
  __syncthreads();

  if (tid < E) {
    block_hist[static_cast<int64_t>(h) * stride_bh_h + static_cast<int64_t>(b) * E + tid] = s_hist[tid];
  }
  if constexpr (USE_PDL) {
    pdl_launch();
  }
}

// ============================================================================
// KERNEL 2: Single-CTA Fused Column Scan + Prefix Sum (`offsets` + `bases`)
//   Fuses `_scan_hist_cols_kernel` and `_finalize_bases_kernel` into 1 launch!
// ============================================================================
template <bool USE_PDL>
__global__ __launch_bounds__(512, 2)
void moe_scan_offsets_kernel(
    int32_t* __restrict__ block_hist,      // [lH_tot, NB, E] (head stride = stride_bh_h)
    int32_t* __restrict__ offsets,         // [G_TOTAL] inclusive end offsets for F.grouped_mm
    int32_t* __restrict__ bases,           // [G_TOTAL] exclusive start offsets for gather
    int NB,
    int64_t stride_bh_h,
    int h_base,
    int E,
    int G_TOTAL) {
  // Ensure any predecessor kernel writing `ids` / `block_hist` has completed,
  // then immediately trigger dependent `moe_bucket_gather` CTA spin-up + `ids` prefetch!
  if constexpr (USE_PDL) {
    pdl_wait();
    pdl_launch();
  }

  __shared__ int32_t s_totals[kMaxScanGroups];
  __shared__ int32_t s_warp[16];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  // Step 1: Exclusive prefix scan down each expert column across `b = 0 .. NB - 1`
  for (int g = tid; g < G_TOTAL; g += 512) {
    const int h_loc = (E == 256) ? (g >> 8) : (g / E);
    const int e_idx = (E == 256) ? (g & 255) : (g - h_loc * E);
    const int h_tot = h_base + h_loc;
    const int64_t col_base = static_cast<int64_t>(h_tot) * stride_bh_h + e_idx;

    int32_t running = 0;
    for (int b = 0; b < NB; ++b) {
      const int64_t idx = col_base + static_cast<int64_t>(b) * E;
      const int32_t c = block_hist[idx];
      block_hist[idx] = running;
      running += c;
    }
    s_totals[g] = running;
  }
  __syncthreads();

  // Step 2: Warp-shuffle prefix scan across all `G_TOTAL` expert totals
  int32_t running_prefix = 0;
  for (int base = 0; base < G_TOTAL; base += 512) {
    const int g = base + tid;
    const int32_t val = (g < G_TOTAL) ? s_totals[g] : 0;

    int32_t inc = val;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      const int32_t n = __shfl_up_sync(0xFFFFFFFFu, inc, off);
      if (lane >= off) inc += n;
    }
    if (lane == 31) {
      s_warp[warp] = inc;
    }
    __syncthreads();

    if (warp == 0) {
      int32_t wv = (lane < 16) ? s_warp[lane] : 0;
#pragma unroll
      for (int off = 1; off < 16; off <<= 1) {
        const int32_t n = __shfl_up_sync(0xFFFFFFFFu, wv, off);
        if (lane >= off) wv += n;
      }
      if (lane < 16) {
        s_warp[lane] = wv;
      }
    }
    __syncthreads();

    const int32_t warp_prefix = (warp > 0) ? s_warp[warp - 1] : 0;
    const int32_t total_inc = running_prefix + warp_prefix + inc;
    if (g < G_TOTAL) {
      offsets[g] = total_inc;
      bases[g] = total_inc - val;
    }
    running_prefix += s_warp[15];
    __syncthreads();
  }
}

// ============================================================================
// KERNEL 3: Deterministic SMEM Rank + Direct Strided `uint4` Bucket Gather
//   - Zero `x.transpose(0, 1).contiguous()` copy!
//   - Zero global or shared atomics! 1-cycle SMEM `int4` broadcast ranking!
//   - Reads `x[t, h, :]` ONCE into `uint4` registers and fans out across K routes!
//   - Resets `block_hist` to 0 in-flight to eliminate next layer's `zero_` launch!
// ============================================================================
template <int K_CONST, bool D_IS_512, bool USE_PDL>
__global__ __launch_bounds__(256, 6)
void moe_bucket_gather_kernel(
    const __nv_bfloat16* __restrict__ x,   // [S, lH_tot, D] strided
    const int32_t* __restrict__ ids,       // [lH_tot, S, K] (head stride = stride_ids_h)
    int32_t* __restrict__ block_hist,      // [lH_tot, NB, E] (head stride = stride_bh_h)
    const int32_t* __restrict__ bases,     // [n_heads, E] contiguous
    __nv_bfloat16* __restrict__ gathered,  // [M_tok, D] contiguous
    int32_t* __restrict__ inv,             // [n_heads, S, K] contiguous
    int S,
    int NB,
    int64_t stride_xs,
    int64_t stride_xh,
    int64_t stride_ids_h,
    int64_t stride_bh_h,
    int h_base,
    int E,
    int K_rt,
    int D_rt,
    bool reset_hist) {
  __shared__ alignas(16) int32_t s_ids[1024];
  __shared__ alignas(16) int32_t s_dst[1024];

  const int b = static_cast<int>(blockIdx.x);
  const int h_loc = static_cast<int>(blockIdx.y);
  const int h_tot = h_base + h_loc;
  const int tid = static_cast<int>(threadIdx.x);

  const int t_start = b * kBlockS;
  if (t_start >= S) return;

  const int K = (K_CONST > 0) ? K_CONST : K_rt;
  const int cnt_t = min(kBlockS, S - t_start);
  const int n_items = cnt_t * K;
  const int n_items_pad4 = (n_items + 3) & ~3;

  // Prefetch `ids` into SMEM BEFORE `pdl_wait()` (`ids` was written by `_route` before scan!)
  const int64_t id_global_base = static_cast<int64_t>(h_tot) * stride_ids_h + static_cast<int64_t>(t_start) * K;
  for (int i = tid; i < n_items_pad4; i += 256) {
    s_ids[i] = (i < n_items) ? ids[id_global_base + i] : -1;
  }

  // Wait for `moe_scan_offsets_kernel` to finish writing `bases` and `block_hist`
  if constexpr (USE_PDL) {
    pdl_wait();
  }

  int32_t my_pos = 0;
  if (tid < E) {
    const int64_t hist_idx = static_cast<int64_t>(h_tot) * stride_bh_h + static_cast<int64_t>(b) * E + tid;
    my_pos = bases[h_loc * E + tid] + block_hist[hist_idx];
    if (reset_hist) {
      block_hist[hist_idx] = 0;
    }
  }
  __syncthreads();

  // 1-thread-per-expert (`tid == expert_id`) deterministic rank via 1-cycle SMEM `int4` broadcast
  const int n_quads = n_items_pad4 >> 2;
  const int4* s_ids4 = reinterpret_cast<const int4*>(s_ids);
  for (int q = 0; q < n_quads; ++q) {
    const int4 v = s_ids4[q];
    const int base_i = q << 2;
    if (v.x == tid) s_dst[base_i + 0] = my_pos++;
    if (v.y == tid) s_dst[base_i + 1] = my_pos++;
    if (v.z == tid) s_dst[base_i + 2] = my_pos++;
    if (v.w == tid) s_dst[base_i + 3] = my_pos++;
  }
  __syncthreads();

  // Coalesced write of inverse permutation `inv [n_heads, S, K]`
  const int64_t inv_global_base = (static_cast<int64_t>(h_loc) * S + t_start) * K;
  for (int i = tid; i < n_items; i += 256) {
    inv[inv_global_base + i] = s_dst[i];
  }

  // Direct strided `uint4` (8x BF16 = 16B) load from `x` + K-way coalesced fan-out into `gathered`
  uint4* gathered_u4 = reinterpret_cast<uint4*>(gathered);
  if constexpr (D_IS_512) {
    // 64 threads = 64 x uint4 = 512 BF16s = 1,024B per token; 256 threads = 4 tokens in parallel!
    const int sub_tok = tid >> 6;  // 0..3
    const int col_u4 = tid & 63;   // 0..63
    for (int t_loc = sub_tok; t_loc < cnt_t; t_loc += 4) {
      const int64_t t_glob = static_cast<int64_t>(t_start + t_loc);
      const __nv_bfloat16* x_row = x + t_glob * stride_xs + static_cast<int64_t>(h_tot) * stride_xh;
      const uint4 x_val = *reinterpret_cast<const uint4*>(x_row + (col_u4 << 3));
      const int item_base = t_loc * K;
      if constexpr (K_CONST > 0) {
#pragma unroll
        for (int kk = 0; kk < K_CONST; ++kk) {
          const int64_t dst = static_cast<int64_t>(s_dst[item_base + kk]);
          st_cs_u4(gathered_u4 + (dst << 6) + col_u4, x_val);
        }
      } else {
        for (int kk = 0; kk < K; ++kk) {
          const int64_t dst = static_cast<int64_t>(s_dst[item_base + kk]);
          st_cs_u4(gathered_u4 + (dst << 6) + col_u4, x_val);
        }
      }
    }
  } else {
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int d_u4 = D_rt >> 3;
    for (int t_loc = warp; t_loc < cnt_t; t_loc += 8) {
      const int64_t t_glob = static_cast<int64_t>(t_start + t_loc);
      const uint4* x_row_u4 = reinterpret_cast<const uint4*>(
          x + t_glob * stride_xs + static_cast<int64_t>(h_tot) * stride_xh);
      const int item_base = t_loc * K;
      for (int col_u4 = lane; col_u4 < d_u4; col_u4 += 32) {
        const uint4 x_val = x_row_u4[col_u4];
        if constexpr (K_CONST > 0) {
#pragma unroll
          for (int kk = 0; kk < K_CONST; ++kk) {
            const int64_t dst = static_cast<int64_t>(s_dst[item_base + kk]);
            st_cs_u4(gathered_u4 + dst * d_u4 + col_u4, x_val);
          }
        } else {
          for (int kk = 0; kk < K; ++kk) {
            const int64_t dst = static_cast<int64_t>(s_dst[item_base + kk]);
            st_cs_u4(gathered_u4 + dst * d_u4 + col_u4, x_val);
          }
        }
      }
    }
  }

  if constexpr (USE_PDL) {
    pdl_launch();
  }
}

// ============================================================================
// KERNEL 4: Vectorized `uint4` 8x BF16 Clamped SwiGLU7 (`swiglu7_bf16_sm120`)
//   `out = min(g, 7) * sigmoid(1.702 * min(g, 7)) * (clamp(u, -7, 7) + 1)`
//   Supports contiguous output AND zero-alloc in-place `Y == X` (`stride_y = 2*N`)!
// ============================================================================
__device__ __forceinline__ float eval_swiglu7_f32(float g_raw, float u_raw) {
  const float g = fminf(g_raw, 7.0f);
  const float u = fminf(fmaxf(u_raw, -7.0f), 7.0f);
  const float sig = 1.0f / (1.0f + expf(-1.702f * g));
  return g * sig * (u + 1.0f);
}

template <bool N_IS_2048, bool INPLACE, bool USE_PDL>
__global__ __launch_bounds__(256, 4)
void swiglu7_bf16_vec8_kernel(
    const __nv_bfloat16* __restrict__ X,
    __nv_bfloat16* __restrict__ Y,
    int64_t M,
    int N,
    int64_t stride_x,
    int64_t stride_y) {
  if constexpr (USE_PDL) {
    pdl_wait();
  }

  const int tid = static_cast<int>(threadIdx.x);
  const int n_u4 = N_IS_2048 ? 256 : (N >> 3);
  const int tiles_per_row = N_IS_2048 ? 1 : ((n_u4 + 255) >> 8);
  const int64_t total_tiles = M * tiles_per_row;

  for (int64_t tile_idx = static_cast<int64_t>(blockIdx.x);
       tile_idx < total_tiles;
       tile_idx += static_cast<int64_t>(gridDim.x)) {
    int64_t row;
    int col_u4;
    if constexpr (N_IS_2048) {
      row = tile_idx;
      col_u4 = tid;
    } else {
      row = tile_idx / tiles_per_row;
      col_u4 = static_cast<int>(tile_idx - row * tiles_per_row) * 256 + tid;
      if (col_u4 >= n_u4) continue;
    }

    const int c = col_u4 << 3;
    const __nv_bfloat16* x_row = X + row * stride_x;
    __nv_bfloat16* y_row = Y + row * stride_y;

    uint4 gv;
    if constexpr (INPLACE) {
      gv = *reinterpret_cast<const uint4*>(x_row + c);
    } else {
      gv = ld_cs_u4(reinterpret_cast<const uint4*>(x_row + c));
    }
    const uint4 uv = ld_cs_u4(reinterpret_cast<const uint4*>(x_row + N + c));

    const __nv_bfloat162* gp = reinterpret_cast<const __nv_bfloat162*>(&gv);
    const __nv_bfloat162* up = reinterpret_cast<const __nv_bfloat162*>(&uv);

    uint4 out_u4;
    __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&out_u4);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 gf = __bfloat1622float2(gp[i]);
      const float2 uf = __bfloat1622float2(up[i]);
      const float o0 = eval_swiglu7_f32(gf.x, uf.x);
      const float o1 = eval_swiglu7_f32(gf.y, uf.y);
      op[i] = __floats2bfloat162_rn(o0, o1);
    }

    if constexpr (INPLACE) {
      *reinterpret_cast<uint4*>(y_row + c) = out_u4;
    } else {
      st_cs_u4(reinterpret_cast<uint4*>(y_row + c), out_u4);
    }
  }

  if constexpr (USE_PDL) {
    pdl_launch();
  }
}

__global__ __launch_bounds__(256, 4)
void swiglu7_bf16_scalar_kernel(
    const __nv_bfloat16* __restrict__ X,
    __nv_bfloat16* __restrict__ Y,
    int64_t M,
    int N,
    int64_t stride_x,
    int64_t stride_y) {
  const int64_t total = M * N;
  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total;
       idx += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    const int64_t row = idx / N;
    const int c = static_cast<int>(idx - row * N);
    const float g = __bfloat162float(X[row * stride_x + c]);
    const float u = __bfloat162float(X[row * stride_x + N + c]);
    Y[row * stride_y + c] = __float2bfloat16_rn(eval_swiglu7_f32(g, u));
  }
}

// ============================================================================
// KERNEL 5: Deterministic FP32 MoE Combine (`moe_combine_fp32_sm120`)
//   - Prefetches `inv` & `probs` into registers BEFORE `pdl_wait()` (hiding
//     pointer-chase latency behind the tail wave of `grouped_mm` #2)!
//   - Exact fixed-order `kk = 0 .. K-1` FP32 weighted sum (ZERO `atomicAdd`,
//     `self_rel_l2 == 0.0` bit-exact across runs)!
// ============================================================================
template <int K_CONST, bool D_IS_512, bool USE_PDL>
__global__ __launch_bounds__(256, 4)
void moe_combine_fp32_kernel(
    const __nv_bfloat16* __restrict__ out,  // [M_tok, D] contiguous
    const int32_t* __restrict__ inv,        // [n_heads, S, K] contiguous
    const float* __restrict__ probs,        // [lH_tot, S, K] (head stride = stride_probs_h)
    __nv_bfloat16* __restrict__ y,          // [S, lH_tot, D] strided
    int S,
    int64_t stride_probs_h,
    int64_t stride_ys,
    int64_t stride_yh,
    int h_base,
    int K_rt,
    int D_rt) {
  const int tid = static_cast<int>(threadIdx.x);
  const int h_loc = static_cast<int>(blockIdx.y);
  const int h_tot = h_base + h_loc;
  const uint4* out_u4 = reinterpret_cast<const uint4*>(out);

  if constexpr (D_IS_512 && K_CONST == 8) {
    const int sub_tok = tid >> 6;  // 0..3 (4 token-heads per 256T CTA)
    const int col_u4 = tid & 63;   // 0..63 (64 x uint4 = 512 BF16s)
    const int t = static_cast<int>(blockIdx.x) * 4 + sub_tok;
    if (t >= S) return;

    // Prefetch `inv` and `probs` (32B = 2 x 128-bit each) BEFORE waiting on `grouped_mm` #2!
    const int64_t inv_base = (static_cast<int64_t>(h_loc) * S + t) * 8;
    const int64_t p_base = static_cast<int64_t>(h_tot) * stride_probs_h + static_cast<int64_t>(t) * 8;
    const int4 r0 = *reinterpret_cast<const int4*>(inv + inv_base);
    const int4 r1 = *reinterpret_cast<const int4*>(inv + inv_base + 4);
    const float4 p0 = *reinterpret_cast<const float4*>(probs + p_base);
    const float4 p1 = *reinterpret_cast<const float4*>(probs + p_base + 4);

    if constexpr (USE_PDL) {
      pdl_wait();
    }

    const int32_t rows[8] = {r0.x, r0.y, r0.z, r0.w, r1.x, r1.y, r1.z, r1.w};
    const float ws[8] = {p0.x, p0.y, p0.z, p0.w, p1.x, p1.y, p1.z, p1.w};

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int kk = 0; kk < 8; ++kk) {
      const uint4 v_u4 = ld_cs_u4(out_u4 + (static_cast<int64_t>(rows[kk]) << 6) + col_u4);
      const __nv_bfloat162* vp = reinterpret_cast<const __nv_bfloat162*>(&v_u4);
      const float w = ws[kk];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float2 vf = __bfloat1622float2(vp[i]);
        acc[2 * i + 0] = fmaf(vf.x, w, acc[2 * i + 0]);
        acc[2 * i + 1] = fmaf(vf.y, w, acc[2 * i + 1]);
      }
    }

    uint4 y_u4;
    __nv_bfloat162* yp = reinterpret_cast<__nv_bfloat162*>(&y_u4);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      yp[i] = __floats2bfloat162_rn(acc[2 * i + 0], acc[2 * i + 1]);
    }
    __nv_bfloat16* y_row = y + static_cast<int64_t>(t) * stride_ys + static_cast<int64_t>(h_tot) * stride_yh;
    *reinterpret_cast<uint4*>(y_row + (col_u4 << 3)) = y_u4;
  } else if constexpr (D_IS_512 && K_CONST == 2) {
    const int sub_tok = tid >> 6;
    const int col_u4 = tid & 63;
    const int t = static_cast<int>(blockIdx.x) * 4 + sub_tok;
    if (t >= S) return;

    const int64_t inv_base = (static_cast<int64_t>(h_loc) * S + t) * 2;
    const int64_t p_base = static_cast<int64_t>(h_tot) * stride_probs_h + static_cast<int64_t>(t) * 2;
    const int2 r0 = *reinterpret_cast<const int2*>(inv + inv_base);
    const float2 p0 = *reinterpret_cast<const float2*>(probs + p_base);

    if constexpr (USE_PDL) {
      pdl_wait();
    }

    const int32_t rows[2] = {r0.x, r0.y};
    const float ws[2] = {p0.x, p0.y};

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
      const uint4 v_u4 = ld_cs_u4(out_u4 + (static_cast<int64_t>(rows[kk]) << 6) + col_u4);
      const __nv_bfloat162* vp = reinterpret_cast<const __nv_bfloat162*>(&v_u4);
      const float w = ws[kk];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float2 vf = __bfloat1622float2(vp[i]);
        acc[2 * i + 0] = fmaf(vf.x, w, acc[2 * i + 0]);
        acc[2 * i + 1] = fmaf(vf.y, w, acc[2 * i + 1]);
      }
    }

    uint4 y_u4;
    __nv_bfloat162* yp = reinterpret_cast<__nv_bfloat162*>(&y_u4);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      yp[i] = __floats2bfloat162_rn(acc[2 * i + 0], acc[2 * i + 1]);
    }
    __nv_bfloat16* y_row = y + static_cast<int64_t>(t) * stride_ys + static_cast<int64_t>(h_tot) * stride_yh;
    *reinterpret_cast<uint4*>(y_row + (col_u4 << 3)) = y_u4;
  } else {
    if constexpr (USE_PDL) {
      pdl_wait();
    }
    const int warp = tid >> 5;  // 8 token-heads per CTA (1 warp per token)
    const int lane = tid & 31;
    const int t = static_cast<int>(blockIdx.x) * 8 + warp;
    if (t >= S) return;

    const int K = (K_CONST > 0) ? K_CONST : K_rt;
    const int d_u4 = D_rt >> 3;
    const int64_t inv_base = (static_cast<int64_t>(h_loc) * S + t) * K;
    const int64_t p_base = static_cast<int64_t>(h_tot) * stride_probs_h + static_cast<int64_t>(t) * K;
    uint4* y_row_u4 = reinterpret_cast<uint4*>(
        y + static_cast<int64_t>(t) * stride_ys + static_cast<int64_t>(h_tot) * stride_yh);

    for (int col_u4 = lane; col_u4 < d_u4; col_u4 += 32) {
      float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
      for (int kk = 0; kk < K; ++kk) {
        const int64_t row = static_cast<int64_t>(inv[inv_base + kk]);
        const float w = probs[p_base + kk];
        const uint4 v_u4 = ld_cs_u4(out_u4 + row * d_u4 + col_u4);
        const __nv_bfloat162* vp = reinterpret_cast<const __nv_bfloat162*>(&v_u4);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const float2 vf = __bfloat1622float2(vp[i]);
          acc[2 * i + 0] = fmaf(vf.x, w, acc[2 * i + 0]);
          acc[2 * i + 1] = fmaf(vf.y, w, acc[2 * i + 1]);
        }
      }
      uint4 y_u4;
      __nv_bfloat162* yp = reinterpret_cast<__nv_bfloat162*>(&y_u4);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        yp[i] = __floats2bfloat162_rn(acc[2 * i + 0], acc[2 * i + 1]);
      }
      y_row_u4[col_u4] = y_u4;
    }
  }

  if constexpr (USE_PDL) {
    pdl_launch();
  }
}

template <int K_CONST, bool D_IS_512>
void dispatch_bucket_gather(
    const __nv_bfloat16* xp,
    const int32_t* idp,
    int32_t* bhp,
    const int32_t* bsp,
    __nv_bfloat16* gp,
    int32_t* invp,
    int S,
    int NB,
    int n_heads,
    int64_t stride_xs,
    int64_t stride_xh,
    int64_t stride_ids_h,
    int64_t stride_bh_h,
    int h_base,
    int E,
    int K,
    int D,
    bool reset_hist,
    bool use_pdl,
    cudaStream_t stream) {
  const dim3 grid(static_cast<uint32_t>(NB), static_cast<uint32_t>(n_heads));
  const dim3 block(256);
  if (use_pdl) {
    launch_kernel_pdl(
        moe_bucket_gather_kernel<K_CONST, D_IS_512, true>,
        grid, block, stream, true,
        xp, idp, bhp, bsp, gp, invp, S, NB, stride_xs, stride_xh, stride_ids_h, stride_bh_h,
        h_base, E, K, D, reset_hist);
  } else {
    launch_kernel_pdl(
        moe_bucket_gather_kernel<K_CONST, D_IS_512, false>,
        grid, block, stream, false,
        xp, idp, bhp, bsp, gp, invp, S, NB, stride_xs, stride_xh, stride_ids_h, stride_bh_h,
        h_base, E, K, D, reset_hist);
  }
}

}  // namespace

// ============================================================================
// C++ / PyBind11 Entry Points
// ============================================================================

void moe_build_block_hist_sm120(
    torch::Tensor ids,
    torch::Tensor block_hist,
    int64_t S,
    int64_t K,
    int64_t E) {
  if (S <= 0) return;
  TORCH_CHECK(ids.is_cuda() && block_hist.is_cuda(), "Tensors must be CUDA");
  TORCH_CHECK(ids.scalar_type() == torch::kInt32 && block_hist.scalar_type() == torch::kInt32);
  TORCH_CHECK(ids.stride(1) == K && ids.stride(2) == 1, "ids inner dims must be contiguous");
  TORCH_CHECK(block_hist.stride(1) == E && block_hist.stride(2) == 1,
              "block_hist inner dims must be contiguous");
  TORCH_CHECK(E >= 1 && E <= kMaxExperts, "E must be in [1, 256]");

  const int lH = static_cast<int>(ids.size(0));
  const int NB = static_cast<int>((S + kBlockS - 1) / kBlockS);
  TORCH_CHECK(block_hist.size(0) >= lH && block_hist.size(1) >= NB && block_hist.size(2) == E);

  auto stream = at::cuda::getCurrentCUDAStream(ids.get_device()).stream();
  const dim3 grid(static_cast<uint32_t>(NB), static_cast<uint32_t>(lH));
  const dim3 block(256);
  launch_kernel_pdl(
      moe_build_block_hist_kernel<false>,
      grid, block, stream, false,
      static_cast<const int32_t*>(ids.data_ptr()),
      static_cast<int32_t*>(block_hist.data_ptr()),
      static_cast<int>(S),
      NB,
      ids.stride(0),
      block_hist.stride(0),
      static_cast<int>(K),
      static_cast<int>(E));
}

void moe_bucket_gather_sm120(
    torch::Tensor x,
    torch::Tensor ids,
    torch::Tensor block_hist,
    torch::Tensor offsets,
    torch::Tensor bases,
    torch::Tensor gathered,
    torch::Tensor inv,
    int64_t h_base,
    int64_t n_heads,
    int64_t E,
    int64_t K,
    bool build_hist,
    bool reset_hist,
    bool allow_pdl) {
  const int S = static_cast<int>(x.size(0));
  const int D = static_cast<int>(x.size(2));
  if (S <= 0 || n_heads <= 0) return;

  TORCH_CHECK(x.is_cuda() && ids.is_cuda() && block_hist.is_cuda(), "Tensors must be CUDA");
  TORCH_CHECK(x.scalar_type() == torch::kBFloat16 && gathered.scalar_type() == torch::kBFloat16);
  TORCH_CHECK(ids.scalar_type() == torch::kInt32 && block_hist.scalar_type() == torch::kInt32);
  TORCH_CHECK(offsets.scalar_type() == torch::kInt32 && bases.scalar_type() == torch::kInt32);
  TORCH_CHECK(inv.scalar_type() == torch::kInt32);
  TORCH_CHECK(x.stride(2) == 1, "x inner dim must have stride 1");
  TORCH_CHECK((D & 7) == 0 && (x.stride(0) & 7) == 0 && (x.stride(1) & 7) == 0,
              "D and x strides must be 16-byte (8 BF16) aligned");
  TORCH_CHECK(ids.stride(1) == K && ids.stride(2) == 1, "ids inner dims must be contiguous");
  TORCH_CHECK(block_hist.stride(1) == E && block_hist.stride(2) == 1,
              "block_hist inner dims must be contiguous");
  TORCH_CHECK(offsets.is_contiguous() && bases.is_contiguous() &&
              gathered.is_contiguous() && inv.is_contiguous());

  const int NB = static_cast<int>(block_hist.size(1));
  const int G_TOTAL = static_cast<int>(n_heads * E);
  TORCH_CHECK(E >= 1 && E <= kMaxExperts, "E must be <= 256");
  TORCH_CHECK(K >= 1 && K <= 8, "K must be <= 8 for 128-token SMEM tile");
  TORCH_CHECK(G_TOTAL <= kMaxScanGroups, "G_TOTAL must be <= 4096");

  const int dev = x.get_device();
  auto stream = at::cuda::getCurrentCUDAStream(dev).stream();
  const bool use_pdl = allow_pdl && device_supports_pdl(dev);

  const int32_t* idp = static_cast<const int32_t*>(ids.data_ptr());
  int32_t* bhp = static_cast<int32_t*>(block_hist.data_ptr());
  int32_t* offp = static_cast<int32_t*>(offsets.data_ptr());
  int32_t* bsp = static_cast<int32_t*>(bases.data_ptr());
  const int64_t sidh = ids.stride(0);
  const int64_t sbhh = block_hist.stride(0);

  if (build_hist) {
    const int lH_ids = static_cast<int>(ids.size(0));
    const dim3 h_grid(static_cast<uint32_t>(NB), static_cast<uint32_t>(lH_ids));
    if (use_pdl) {
      launch_kernel_pdl(
          moe_build_block_hist_kernel<true>,
          h_grid, dim3(256), stream, true,
          idp, bhp, S, NB, sidh, sbhh, static_cast<int>(K), static_cast<int>(E));
    } else {
      launch_kernel_pdl(
          moe_build_block_hist_kernel<false>,
          h_grid, dim3(256), stream, false,
          idp, bhp, S, NB, sidh, sbhh, static_cast<int>(K), static_cast<int>(E));
    }
  }

  // Launch Single-CTA fused column scan + prefix sum
  if (use_pdl) {
    launch_kernel_pdl(
        moe_scan_offsets_kernel<true>,
        dim3(1), dim3(512), stream, true,
        bhp, offp, bsp, NB, sbhh, static_cast<int>(h_base), static_cast<int>(E), G_TOTAL);
  } else {
    launch_kernel_pdl(
        moe_scan_offsets_kernel<false>,
        dim3(1), dim3(512), stream, false,
        bhp, offp, bsp, NB, sbhh, static_cast<int>(h_base), static_cast<int>(E), G_TOTAL);
  }

  // Launch PDL-overlapped deterministic SMEM rank + direct strided uint4 gather
  const auto* xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  auto* gp = reinterpret_cast<__nv_bfloat16*>(gathered.data_ptr());
  int32_t* invp = static_cast<int32_t*>(inv.data_ptr());

  const int64_t sxs = x.stride(0);
  const int64_t sxh = x.stride(1);
  const int hb = static_cast<int>(h_base);
  const int nh = static_cast<int>(n_heads);
  const int Ei = static_cast<int>(E);
  const int Ki = static_cast<int>(K);

  if (D == 512) {
    if (Ki == 8) {
      dispatch_bucket_gather<8, true>(xp, idp, bhp, bsp, gp, invp, S, NB, nh, sxs, sxh, sidh, sbhh, hb, Ei, Ki, D, reset_hist, use_pdl, stream);
    } else if (Ki == 2) {
      dispatch_bucket_gather<2, true>(xp, idp, bhp, bsp, gp, invp, S, NB, nh, sxs, sxh, sidh, sbhh, hb, Ei, Ki, D, reset_hist, use_pdl, stream);
    } else {
      dispatch_bucket_gather<0, true>(xp, idp, bhp, bsp, gp, invp, S, NB, nh, sxs, sxh, sidh, sbhh, hb, Ei, Ki, D, reset_hist, use_pdl, stream);
    }
  } else {
    if (Ki == 8) {
      dispatch_bucket_gather<8, false>(xp, idp, bhp, bsp, gp, invp, S, NB, nh, sxs, sxh, sidh, sbhh, hb, Ei, Ki, D, reset_hist, use_pdl, stream);
    } else if (Ki == 2) {
      dispatch_bucket_gather<2, false>(xp, idp, bhp, bsp, gp, invp, S, NB, nh, sxs, sxh, sidh, sbhh, hb, Ei, Ki, D, reset_hist, use_pdl, stream);
    } else {
      dispatch_bucket_gather<0, false>(xp, idp, bhp, bsp, gp, invp, S, NB, nh, sxs, sxh, sidh, sbhh, hb, Ei, Ki, D, reset_hist, use_pdl, stream);
    }
  }
}

void moe_scan_and_gather_sm120(
    torch::Tensor x,
    torch::Tensor ids,
    torch::Tensor block_hist,
    torch::Tensor offsets,
    torch::Tensor bases,
    torch::Tensor gathered,
    torch::Tensor inv,
    int64_t h_base,
    int64_t n_heads,
    int64_t E,
    int64_t K,
    bool reset_hist,
    bool allow_pdl) {
  moe_bucket_gather_sm120(
      x, ids, block_hist, offsets, bases, gathered, inv,
      h_base, n_heads, E, K, /*build_hist=*/false, reset_hist, allow_pdl);
}

torch::Tensor swiglu7_bf16_sm120(
    torch::Tensor x,
    torch::Tensor y,
    bool allow_pdl) {
  TORCH_CHECK(x.is_cuda() && y.is_cuda(), "x and y must be CUDA");
  TORCH_CHECK(x.scalar_type() == torch::kBFloat16 && y.scalar_type() == torch::kBFloat16);
  TORCH_CHECK(x.dim() == 2 && y.dim() == 2, "x and y must be 2D");
  TORCH_CHECK(x.stride(1) == 1 && y.stride(1) == 1, "x and y inner stride must be 1");

  const int64_t M = x.size(0);
  const int64_t N2 = x.size(1);
  TORCH_CHECK((N2 & 1) == 0, "x.size(1) must be even");
  const int N = static_cast<int>(N2 >> 1);
  TORCH_CHECK(y.size(0) == M && y.size(1) == N, "y shape mismatch");
  if (M == 0 || N == 0) return y;

  const int dev = x.get_device();
  auto stream = at::cuda::getCurrentCUDAStream(dev).stream();
  const bool use_pdl = allow_pdl && device_supports_pdl(dev);

  const auto* xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  auto* yp = reinterpret_cast<__nv_bfloat16*>(y.data_ptr());
  const int64_t sx = x.stride(0);
  const int64_t sy = y.stride(0);
  const bool inplace = (xp == yp);
  if (inplace) {
    TORCH_CHECK(sy == sx, "In-place swiglu7 requires y.stride(0) == x.stride(0)");
  }

  const bool vec8_ok = ((N & 7) == 0) && ((sx & 7) == 0) && ((sy & 7) == 0) &&
                       ((reinterpret_cast<uintptr_t>(xp) & 15) == 0) &&
                       ((reinterpret_cast<uintptr_t>(yp) & 15) == 0);

  if (vec8_ok) {
    const int n_u4 = N >> 3;
    const int tiles_per_row = (n_u4 + 255) >> 8;
    const int64_t total_tiles = M * tiles_per_row;
    const uint32_t grid_x = static_cast<uint32_t>(std::min<int64_t>(total_tiles, 16384));
    const dim3 grid(grid_x);
    const dim3 block(256);

    if (N == 2048) {
      if (inplace) {
        if (use_pdl) launch_kernel_pdl(swiglu7_bf16_vec8_kernel<true, true, true>, grid, block, stream, true, xp, yp, M, N, sx, sy);
        else         launch_kernel_pdl(swiglu7_bf16_vec8_kernel<true, true, false>, grid, block, stream, false, xp, yp, M, N, sx, sy);
      } else {
        if (use_pdl) launch_kernel_pdl(swiglu7_bf16_vec8_kernel<true, false, true>, grid, block, stream, true, xp, yp, M, N, sx, sy);
        else         launch_kernel_pdl(swiglu7_bf16_vec8_kernel<true, false, false>, grid, block, stream, false, xp, yp, M, N, sx, sy);
      }
    } else {
      if (inplace) {
        if (use_pdl) launch_kernel_pdl(swiglu7_bf16_vec8_kernel<false, true, true>, grid, block, stream, true, xp, yp, M, N, sx, sy);
        else         launch_kernel_pdl(swiglu7_bf16_vec8_kernel<false, true, false>, grid, block, stream, false, xp, yp, M, N, sx, sy);
      } else {
        if (use_pdl) launch_kernel_pdl(swiglu7_bf16_vec8_kernel<false, false, true>, grid, block, stream, true, xp, yp, M, N, sx, sy);
        else         launch_kernel_pdl(swiglu7_bf16_vec8_kernel<false, false, false>, grid, block, stream, false, xp, yp, M, N, sx, sy);
      }
    }
  } else {
    const int64_t total = M * N;
    const uint32_t grid_x = static_cast<uint32_t>(std::min<int64_t>((total + 255) / 256, 16384));
    launch_kernel_pdl(swiglu7_bf16_scalar_kernel, dim3(grid_x), dim3(256), stream, false, xp, yp, M, N, sx, sy);
  }
  return y;
}

void moe_combine_fp32_sm120(
    torch::Tensor out,
    torch::Tensor inv,
    torch::Tensor probs,
    torch::Tensor y,
    int64_t h_base,
    int64_t n_heads,
    int64_t K,
    bool allow_pdl) {
  const int S = static_cast<int>(y.size(0));
  const int D = static_cast<int>(y.size(2));
  if (S <= 0 || n_heads <= 0) return;

  TORCH_CHECK(out.is_cuda() && inv.is_cuda() && probs.is_cuda() && y.is_cuda());
  TORCH_CHECK(out.scalar_type() == torch::kBFloat16 && y.scalar_type() == torch::kBFloat16);
  TORCH_CHECK(inv.scalar_type() == torch::kInt32 && probs.scalar_type() == torch::kFloat32);
  TORCH_CHECK(out.is_contiguous() && inv.is_contiguous());
  TORCH_CHECK(probs.stride(1) == K && probs.stride(2) == 1, "probs inner dims must be contiguous");
  TORCH_CHECK(y.stride(2) == 1 && (D & 7) == 0 && (y.stride(0) & 7) == 0 && (y.stride(1) & 7) == 0);

  const int dev = out.get_device();
  auto stream = at::cuda::getCurrentCUDAStream(dev).stream();
  const bool use_pdl = allow_pdl && device_supports_pdl(dev);

  const auto* outp = reinterpret_cast<const __nv_bfloat16*>(out.data_ptr());
  const int32_t* invp = static_cast<const int32_t*>(inv.data_ptr());
  const float* pp = static_cast<const float*>(probs.data_ptr());
  auto* yp = reinterpret_cast<__nv_bfloat16*>(y.data_ptr());

  const int64_t sph = probs.stride(0);
  const int64_t sys = y.stride(0);
  const int64_t syh = y.stride(1);
  const int hb = static_cast<int>(h_base);
  const int nh = static_cast<int>(n_heads);
  const int Ki = static_cast<int>(K);

  if (D == 512 && Ki == 8) {
    const dim3 grid(static_cast<uint32_t>((S + 3) / 4), static_cast<uint32_t>(nh));
    if (use_pdl) launch_kernel_pdl(moe_combine_fp32_kernel<8, true, true>, grid, dim3(256), stream, true, outp, invp, pp, yp, S, sph, sys, syh, hb, Ki, D);
    else         launch_kernel_pdl(moe_combine_fp32_kernel<8, true, false>, grid, dim3(256), stream, false, outp, invp, pp, yp, S, sph, sys, syh, hb, Ki, D);
  } else if (D == 512 && Ki == 2) {
    const dim3 grid(static_cast<uint32_t>((S + 3) / 4), static_cast<uint32_t>(nh));
    if (use_pdl) launch_kernel_pdl(moe_combine_fp32_kernel<2, true, true>, grid, dim3(256), stream, true, outp, invp, pp, yp, S, sph, sys, syh, hb, Ki, D);
    else         launch_kernel_pdl(moe_combine_fp32_kernel<2, true, false>, grid, dim3(256), stream, false, outp, invp, pp, yp, S, sph, sys, syh, hb, Ki, D);
  } else {
    const dim3 grid(static_cast<uint32_t>((S + 7) / 8), static_cast<uint32_t>(nh));
    if (use_pdl) launch_kernel_pdl(moe_combine_fp32_kernel<0, false, true>, grid, dim3(256), stream, true, outp, invp, pp, yp, S, sph, sys, syh, hb, Ki, D);
    else         launch_kernel_pdl(moe_combine_fp32_kernel<0, false, false>, grid, dim3(256), stream, false, outp, invp, pp, yp, S, sph, sys, syh, hb, Ki, D);
  }
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("moe_build_block_hist_sm120", &moe_build_block_hist_sm120,
        "SM120 shared-memory 256-bin MoE block histogram");
  m.def("moe_bucket_gather_sm120", &moe_bucket_gather_sm120,
        "SM120 PDL-fused MoE bucketing + deterministic SMEM rank + direct strided uint4 gather");
  m.def("moe_scan_and_gather_sm120", &moe_scan_and_gather_sm120,
        "SM120 PDL-fused single-CTA column scan + deterministic SMEM rank + direct strided uint4 gather");
  m.def("swiglu7_bf16_sm120", &swiglu7_bf16_sm120,
        "SM120 uint4 vectorized BF16 clamped SwiGLU7 (contiguous or in-place strided)");
  m.def("moe_combine_fp32_sm120", &moe_combine_fp32_sm120,
        "SM120 PDL-overlapped deterministic FP32 MoE combine (zero atomicAdd)");
}
