// Mamad-Attn: chooses groups of keys for blocks of queries and single keys for their parts; the rows of the sound and text queries. Used: loose, whole, keysb1, pack4b, long_, long_end.
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <stdint.h>
#include <math.h>
#include <stdio.h>

// ============================================================================
// K4 v7 (Production): Blackwell SM120a (RTX 5090 170 SMs / RTX PRO 6000 188 SMs)
// ZERO-SPILL Watt-Optimal Hardware-TMA Persistent Native 8:1 GQA Attention
//
// Highlights:
//  - 8-Warp (256-thread, 1 CTA/SM, 255 regs/thread) -> exact 2 warps/sub-partition,
//    ZERO register spills (`0 bytes stack/spill`), zero __syncthreads() in loop.
//  - Native 8:1 GQA shared-KV reuse: all 8 warps = all 8 Q heads of `h_kv`,
//    sharing every TMA 2D SWIZZLE_128B K & V tile in SMEM (8x less K/V VRAM/BW).
//  - Fused-AB 4x-MMA-per-LDSM (`i8fp8` & `i8f16`):
//    Each `ldmatrix_x4` on K or V feeds BOTH Slice A & Slice B (4 MMAs/LDSM!),
//    cutting SMEM reads & dynamic power by 50% (raises SM boost clock under 575W TDP!).
//  - Exact `sh -> m` fold (`l > 32 -> m += 1, l *= 0.5, O *= 0.5`): eliminates 4
//    live float registers & 4 FADDs per tile with bit-exact softmax/sink/LSE math!
//  - Reusable K5 block-list sparse interface (`tile_indices`, `tile_counts`) +
//    exact MAGI-2 `sinks[Hq]` + Smooth-KV (`k_mean`, `v_mean`) + optional `LSE`.
// ============================================================================

static constexpr float LOG2E       = 1.44269504088896340736f;
static constexpr float LN2         = 0.69314718055994530942f;
static constexpr float P_FP8_SCALE = 64.0f;
static constexpr float P_FP8_LOG2  = 6.0f;
static constexpr float V_FP8_MAX   = 4.0f;

__device__ __forceinline__ uint32_t smem_u32addr(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void mbarrier_init(uint64_t* mbar, uint32_t arrive_cnt) {
    uint32_t addr = smem_u32addr(mbar);
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(addr), "r"(arrive_cnt));
}

__device__ __forceinline__ void mbarrier_arrive(uint64_t* mbar) {
    uint32_t addr = smem_u32addr(mbar);
    asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];\n" :: "r"(addr) : "memory");
}

__device__ __forceinline__ void mbarrier_arrive_expect_tx(uint64_t* mbar, uint32_t tx_bytes) {
    uint32_t addr = smem_u32addr(mbar);
    asm volatile("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%0], %1;\n"
                 :: "r"(addr), "r"(tx_bytes) : "memory");
}

__device__ __forceinline__ void mbarrier_wait_parity(uint64_t* mbar, uint32_t phase) {
    uint32_t addr = smem_u32addr(mbar);
    asm volatile(
        "{\n.reg .pred p;\n"
        "W_%=:\n"
        "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 p, [%0], %1, 0x989680;\n"
        "@!p bra W_%=;\n}\n"
        :: "r"(addr), "r"(phase) : "memory"
    );
}

__device__ __forceinline__ void tma_load_2d(
    void* smem_dst, const CUtensorMap* tmap, uint64_t* mbar, int32_t c0, int32_t c1
) {
    uint32_t s_addr = smem_u32addr(smem_dst);
    uint32_t m_addr = smem_u32addr(mbar);
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes"
        " [%0], [%1, {%2, %3}], [%4];\n"
        :: "r"(s_addr), "l"(tmap), "r"(c0), "r"(c1), "r"(m_addr) : "memory"
    );
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* p) {
    uint32_t a = smem_u32addr(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}

__device__ __forceinline__ void ldmatrix_x4_trans(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* p) {
    uint32_t a = smem_u32addr(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}

__device__ __forceinline__ void mma_s8_m16n8k32(
    int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma_e4m3_f16_m16n8k32(
    uint32_t& d0, uint32_t& d1,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 "
        "{%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
        : "+r"(d0), "+r"(d1)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma_f16_f16_m16n8k16(
    uint32_t& d0, uint32_t& d1,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
        "{%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
        : "+r"(d0), "+r"(d1)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ float fast_exp2(float x) {
    float y;
    asm volatile("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ uint16_t cvt_f32x2_e4m3x2(float a, float b) {
    uint16_t res;
    asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(res) : "f"(b), "f"(a));
    return res;
}

__device__ __forceinline__ uint32_t pack_4xe4m3(float a, float b, float c, float d) {
    uint16_t lo = cvt_f32x2_e4m3x2(a, b);
    uint16_t hi = cvt_f32x2_e4m3x2(c, d);
    return (uint32_t)lo | ((uint32_t)hi << 16);
}

__device__ __forceinline__ uint32_t pack_4xs8(float a, float b, float c, float d) {
    int ia = __float2int_rn(fminf(fmaxf(a, -127.0f), 127.0f));
    int ib = __float2int_rn(fminf(fmaxf(b, -127.0f), 127.0f));
    int ic = __float2int_rn(fminf(fmaxf(c, -127.0f), 127.0f));
    int id = __float2int_rn(fminf(fmaxf(d, -127.0f), 127.0f));
    return (uint32_t)(uint8_t)(int8_t)ia |
           ((uint32_t)(uint8_t)(int8_t)ib << 8) |
           ((uint32_t)(uint8_t)(int8_t)ic << 16) |
           ((uint32_t)(uint8_t)(int8_t)id << 24);
}

__device__ __forceinline__ uint32_t hmul2_u32(uint32_t a, uint32_t b) {
    uint32_t out;
    asm volatile("mul.f16x2 %0, %1, %2;\n" : "=r"(out) : "r"(a), "r"(b));
    return out;
}

__device__ __forceinline__ uint32_t f32_to_h2_u32(float x) {
    __half2 h2 = __float2half2_rn(x);
    return *reinterpret_cast<uint32_t*>(&h2);
}

__device__ __forceinline__ uint32_t f32x2_to_h2_u32(float a, float b) {
    __half2 h2 = __floats2half2_rn(a, b);
    return *reinterpret_cast<uint32_t*>(&h2);
}

__device__ __forceinline__ float warp_max_4(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, 1));
    v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, 2));
    return v;
}

__device__ __forceinline__ int32_t warp_imax_4(int32_t v) {
    v = max(v, __shfl_xor_sync(0xffffffff, v, 1));
    v = max(v, __shfl_xor_sync(0xffffffff, v, 2));
    return v;
}

__device__ __forceinline__ float warp_sum_4(float v) {
    v += __shfl_xor_sync(0xffffffff, v, 1);
    v += __shfl_xor_sync(0xffffffff, v, 2);
    return v;
}

__device__ __forceinline__ float warp_reduce_max32(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, off));
    return v;
}

// ============================================================================
// 1. TMA-Native Coalesced Packing Kernels (zero-alloc fused V amax!)
// ============================================================================

template <int Q_TOK_BLK>
__global__ void pack_q_gqa_i8_kernel(
    const __nv_bfloat16* __restrict__ q_bf16,
    int8_t* __restrict__ q_i8,
    float* __restrict__ q_scale,
    int B, int Hq, int Hkv, int Tq, int Nq_blk
) {
    constexpr int GQA = 8;
    const int warp_id = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int64_t row_id = (int64_t)blockIdx.x * 8 + warp_id;
    const int64_t total_rows = (int64_t)B * Hkv * Nq_blk * GQA * Q_TOK_BLK;
    if (row_id >= total_rows) return;

    const int tok_in_blk = (int)(row_id & (Q_TOK_BLK - 1));
    const int64_t t1 = row_id / Q_TOK_BLK;
    const int g = (int)(t1 & 7);
    const int64_t t2 = t1 >> 3;
    const int qb = (int)(t2 % Nq_blk);
    const int64_t bh_kv = t2 / Nq_blk;
    const int b = (int)(bh_kv / Hkv);
    const int h_kv = (int)(bh_kv % Hkv);
    const int h_q = h_kv * GQA + g;
    const int t_idx = qb * Q_TOK_BLK + tok_in_blk;

    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
    if (t_idx < Tq) {
        const __nv_bfloat16* src = q_bf16 + (((int64_t)b * Hq + h_q) * Tq + t_idx) * 128;
        uint2 raw = reinterpret_cast<const uint2*>(src)[lane];
        float2 f01 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&raw.x));
        float2 f23 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&raw.y));
        v0 = f01.x; v1 = f01.y; v2 = f23.x; v3 = f23.y;
    }
    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    amax = fmaxf(warp_reduce_max32(amax), 1e-8f);
    float inv = 127.0f / amax;
    if (lane == 0) q_scale[row_id] = amax * (1.0f / 127.0f);
    reinterpret_cast<uint32_t*>(q_i8 + row_id * 128)[lane] = pack_4xs8(v0 * inv, v1 * inv, v2 * inv, v3 * inv);
}

__global__ void v_chan_amax_kernel(
    const __nv_bfloat16* __restrict__ v_bf16,
    const float* __restrict__ v_mean,
    float* __restrict__ v_chan_scale,
    int Tk
) {
    const int64_t bh = (int64_t)blockIdx.x;
    const int d = threadIdx.x;
    float mu = (v_mean != nullptr) ? v_mean[bh * 128 + d] : 0.0f;
    float mx = 1e-8f;
    const __nv_bfloat16* base = v_bf16 + bh * Tk * 128 + d;
    for (int t = blockIdx.y; t < Tk; t += gridDim.y) {
        float val = fabsf(__bfloat162float(base[(int64_t)t * 128]) - mu);
        mx = fmaxf(mx, val);
    }
    atomicMax(reinterpret_cast<unsigned int*>(&v_chan_scale[bh * 128 + d]), __float_as_uint(mx * (1.0f / V_FP8_MAX)));
}

__global__ void pack_k_tma_i8_kernel(
    const __nv_bfloat16* __restrict__ k_bf16,
    const float* __restrict__ k_mean,
    int8_t* __restrict__ k_i8,
    float* __restrict__ k_scale,
    int B, int Hkv, int Tk, int Nk_pad
) {
    __shared__ float smem_tile[64][132];
    __shared__ float smem_wmax[8];
    const int64_t bh = (int64_t)blockIdx.y;
    const int tile = blockIdx.x;
    const int warp_id = threadIdx.x >> 5, lane = threadIdx.x & 31;

    float m0 = 0.0f, m1 = 0.0f, m2 = 0.0f, m3 = 0.0f;
    if (k_mean != nullptr) {
        const float4 mv = reinterpret_cast<const float4*>(k_mean + bh * 128)[lane];
        m0 = mv.x; m1 = mv.y; m2 = mv.z; m3 = mv.w;
    }
    float wmax = 0.0f;
    #pragma unroll
    for (int it = 0; it < 8; ++it) {
        int lk = warp_id * 8 + it;
        int gk = tile * 64 + lk;
        float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
        if (gk < Tk) {
            uint2 raw = reinterpret_cast<const uint2*>(k_bf16 + (bh * Tk + gk) * 128)[lane];
            float2 f01 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&raw.x));
            float2 f23 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&raw.y));
            v0 = f01.x - m0; v1 = f01.y - m1; v2 = f23.x - m2; v3 = f23.y - m3;
        }
        smem_tile[lk][4 * lane + 0] = v0; smem_tile[lk][4 * lane + 1] = v1;
        smem_tile[lk][4 * lane + 2] = v2; smem_tile[lk][4 * lane + 3] = v3;
        wmax = fmaxf(wmax, fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
    }
    wmax = warp_reduce_max32(wmax);
    if (lane == 0) smem_wmax[warp_id] = wmax;
    __syncthreads();

    float tmax = (lane < 8) ? smem_wmax[lane] : 0.0f;
    tmax = fmaxf(warp_reduce_max32(tmax), 1e-8f);
    float inv = 127.0f / tmax;
    if (threadIdx.x == 0) k_scale[bh * Nk_pad + tile] = tmax * (1.0f / 127.0f);

    int8_t* dst = k_i8 + (bh * Nk_pad + tile) * 8192;
    #pragma unroll
    for (int it = 0; it < 8; ++it) {
        int lk = warp_id * 8 + it;
        reinterpret_cast<uint32_t*>(dst + lk * 128)[lane] = pack_4xs8(
            smem_tile[lk][4 * lane + 0] * inv, smem_tile[lk][4 * lane + 1] * inv,
            smem_tile[lk][4 * lane + 2] * inv, smem_tile[lk][4 * lane + 3] * inv);
    }
}

__global__ void pack_v_tma_fp8_kernel(
    const __nv_bfloat16* __restrict__ v_bf16,
    const float* __restrict__ v_chan_scale,
    const float* __restrict__ v_mean,
    uint8_t* __restrict__ v_tma,
    int B, int Hkv, int Tk, int Nk_pad
) {
    __shared__ float smem_v[64][132];
    __shared__ float smem_inv_sc[128];
    __shared__ float smem_mu[128];

    const int64_t bh = (int64_t)blockIdx.y;
    const int tile = blockIdx.x;
    const int tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31;

    if (tid < 128) {
        smem_inv_sc[tid] = 1.0f / fmaxf(v_chan_scale[bh * 128 + tid], 1e-8f);
        smem_mu[tid] = (v_mean != nullptr) ? v_mean[bh * 128 + tid] : 0.0f;
    }
    __syncthreads();

    #pragma unroll
    for (int it = 0; it < 8; ++it) {
        int lk = warp_id * 8 + it;
        int gk = tile * 64 + lk;
        float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
        if (gk < Tk) {
            uint2 raw = reinterpret_cast<const uint2*>(v_bf16 + (bh * Tk + gk) * 128)[lane];
            float2 f01 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&raw.x));
            float2 f23 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&raw.y));
            int d0 = 4 * lane;
            v0 = (f01.x - smem_mu[d0 + 0]) * smem_inv_sc[d0 + 0];
            v1 = (f01.y - smem_mu[d0 + 1]) * smem_inv_sc[d0 + 1];
            v2 = (f23.x - smem_mu[d0 + 2]) * smem_inv_sc[d0 + 2];
            v3 = (f23.y - smem_mu[d0 + 3]) * smem_inv_sc[d0 + 3];
        }
        smem_v[lk][4 * lane + 0] = v0; smem_v[lk][4 * lane + 1] = v1;
        smem_v[lk][4 * lane + 2] = v2; smem_v[lk][4 * lane + 3] = v3;
    }
    __syncthreads();

    uint8_t* dst = v_tma + (bh * Nk_pad + tile) * 8192;
    const int d_base = tid >> 4;
    const int col4 = tid & 15;
    const int k_base = (col4 >> 2) * 16;
    const int sub = col4 & 3;
    const int k0 = k_base + 2 * sub, k1 = k0 + 1, k2 = k0 + 8, k3 = k0 + 9;

    #pragma unroll
    for (int it = 0; it < 8; ++it) {
        int d = it * 16 + d_base;
        int sr = d & 63;
        int sc_byte = (d >> 6) * 64 + col4 * 4;
        *reinterpret_cast<uint32_t*>(dst + sr * 128 + sc_byte) = pack_4xe4m3(
            smem_v[k0][d], smem_v[k1][d], smem_v[k2][d], smem_v[k3][d]);
    }
}

__global__ void pack_v_tma_f16_kernel(
    const __nv_bfloat16* __restrict__ v_bf16,
    const float* __restrict__ v_mean,
    uint8_t* __restrict__ v_tma,
    int B, int Hkv, int Tk, int Nk_pad
) {
    const int64_t bh = (int64_t)blockIdx.y;
    const int tile = blockIdx.x;
    const int warp_id = threadIdx.x >> 5, lane = threadIdx.x & 31;

    float m0 = 0.0f, m1 = 0.0f, m2 = 0.0f, m3 = 0.0f;
    if (v_mean != nullptr) {
        const float4 mv = reinterpret_cast<const float4*>(v_mean + bh * 128)[lane];
        m0 = mv.x; m1 = mv.y; m2 = mv.z; m3 = mv.w;
    }

    uint8_t* dst = v_tma + (bh * Nk_pad + tile) * 16384;
    const int d_half = lane >> 4, sub_lane = lane & 15;
    #pragma unroll
    for (int it = 0; it < 8; ++it) {
        int lk = warp_id * 8 + it;
        int gk = tile * 64 + lk;
        uint2 out_u2 = {0u, 0u};
        if (gk < Tk) {
            uint2 raw = reinterpret_cast<const uint2*>(v_bf16 + (bh * Tk + gk) * 128)[lane];
            float2 f01 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&raw.x));
            float2 f23 = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&raw.y));
            out_u2.x = f32x2_to_h2_u32(f01.x - m0, f01.y - m1);
            out_u2.y = f32x2_to_h2_u32(f23.x - m2, f23.y - m3);
        }
        reinterpret_cast<uint2*>(dst + (d_half * 64 + lk) * 128)[sub_lane] = out_u2;
    }
}

// ============================================================================
// 2. ZERO-SPILL CORE COMPUTE HELPERS (`sh` folded into `m` -> -4 regs & -4 FADDs!)
// ============================================================================

__device__ __forceinline__ void run_i8fp8_slice_ragged(
    const uint32_t Qr[4][4], uint32_t O_acc[16][2],
    float q_sc0, float q_sc1,
    float& m0, float& m1, float& l0, float& l1,
    const uint8_t* k_sm, const uint8_t* v_sm,
    float k_sc, bool is_ragged, int valid_cols,
    int tid4, int k_sub_row, int k_col_bit
) {
    int32_t S[8][4];
    #pragma unroll
    for (int j = 0; j < 8; ++j) { S[j][0]=0; S[j][1]=0; S[j][2]=0; S[j][3]=0; }

    uint32_t kb0, kb1, kb2, kb3;
    ldmatrix_x4(kb0, kb1, kb2, kb3, k_sm + k_sub_row * 128 + (k_col_bit ^ (k_sub_row & 7)) * 16);
    #pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
        #pragma unroll
        for (int j2 = 0; j2 < 4; ++j2) {
            uint32_t nb0, nb1, nb2, nb3;
            int nj2 = (j2 + 1) & 3, nkk = kk + (j2 == 3 ? 1 : 0);
            if (nkk < 4) {
                int nkr = nj2 * 16 + k_sub_row;
                ldmatrix_x4(nb0, nb1, nb2, nb3, k_sm + nkr * 128 + ((nkk * 2 + k_col_bit) ^ (nkr & 7)) * 16);
            }
            mma_s8_m16n8k32(S[2*j2][0], S[2*j2][1], S[2*j2][2], S[2*j2][3],
                            Qr[kk][0], Qr[kk][1], Qr[kk][2], Qr[kk][3], kb0, kb1);
            mma_s8_m16n8k32(S[2*j2+1][0], S[2*j2+1][1], S[2*j2+1][2], S[2*j2+1][3],
                            Qr[kk][0], Qr[kk][1], Qr[kk][2], Qr[kk][3], kb2, kb3);
            kb0 = nb0; kb1 = nb1; kb2 = nb2; kb3 = nb3;
        }
    }

    const float sc0 = q_sc0 * k_sc, sc1 = q_sc1 * k_sc;
    float rm0 = -1e20f, rm1 = -1e20f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        int c0 = j * 8 + 2 * tid4, c1 = c0 + 1;
        if (!is_ragged || c0 < valid_cols) { rm0 = fmaxf(rm0, (float)S[j][0] * sc0); rm1 = fmaxf(rm1, (float)S[j][2] * sc1); }
        if (!is_ragged || c1 < valid_cols) { rm0 = fmaxf(rm0, (float)S[j][1] * sc0); rm1 = fmaxf(rm1, (float)S[j][3] * sc1); }
    }
    float tmax0 = warp_max_4(rm0), tmax1 = warp_max_4(rm1);

    const bool upd0 = (tmax0 > m0 + 0.25f), upd1 = (tmax1 > m1 + 0.25f);
    const bool hlf0 = (!upd0) && (l0 > 32.0f), hlf1 = (!upd1) && (l1 > 32.0f);
    if (upd0 || upd1 || hlf0 || hlf1) {
        float mn0 = upd0 ? tmax0 : (hlf0 ? (m0 + 1.0f) : m0);
        float mn1 = upd1 ? tmax1 : (hlf1 ? (m1 + 1.0f) : m1);
        float a0 = upd0 ? fast_exp2(m0 - mn0) : (hlf0 ? 0.5f : 1.0f);
        float a1 = upd1 ? fast_exp2(m1 - mn1) : (hlf1 ? 0.5f : 1.0f);
        l0 *= a0; l1 *= a1;
        uint32_t ha0 = f32_to_h2_u32(a0), ha1 = f32_to_h2_u32(a1);
        #pragma unroll
        for (int dt = 0; dt < 16; ++dt) { O_acc[dt][0] = hmul2_u32(O_acc[dt][0], ha0); O_acc[dt][1] = hmul2_u32(O_acc[dt][1], ha1); }
        m0 = mn0; m1 = mn1;
    }

    const float neg_m0 = P_FP8_LOG2 - m0, neg_m1 = P_FP8_LOG2 - m1;
    float psum0 = 0.0f, psum1 = 0.0f;
    uint32_t P0[4], P1[4];
    #pragma unroll
    for (int kblk = 0; kblk < 2; ++kblk) {
        int jb = kblk * 4;
        uint32_t* Po = kblk ? P1 : P0;
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            int j0 = jb + half * 2, j1 = j0 + 1;
            int c00 = j0 * 8 + 2 * tid4, c01 = c00 + 1, c10 = j1 * 8 + 2 * tid4, c11 = c10 + 1;
            float a0 = (!is_ragged || c00 < valid_cols) ? fast_exp2(fmaf((float)S[j0][0], sc0, neg_m0)) : 0.0f;
            float a1 = (!is_ragged || c01 < valid_cols) ? fast_exp2(fmaf((float)S[j0][1], sc0, neg_m0)) : 0.0f;
            float a2 = (!is_ragged || c10 < valid_cols) ? fast_exp2(fmaf((float)S[j1][0], sc0, neg_m0)) : 0.0f;
            float a3 = (!is_ragged || c11 < valid_cols) ? fast_exp2(fmaf((float)S[j1][1], sc0, neg_m0)) : 0.0f;
            psum0 += (a0 + a1) + (a2 + a3);
            Po[half * 2] = pack_4xe4m3(a0, a1, a2, a3);

            float b0 = (!is_ragged || c00 < valid_cols) ? fast_exp2(fmaf((float)S[j0][2], sc1, neg_m1)) : 0.0f;
            float b1 = (!is_ragged || c01 < valid_cols) ? fast_exp2(fmaf((float)S[j0][3], sc1, neg_m1)) : 0.0f;
            float b2 = (!is_ragged || c10 < valid_cols) ? fast_exp2(fmaf((float)S[j1][2], sc1, neg_m1)) : 0.0f;
            float b3 = (!is_ragged || c11 < valid_cols) ? fast_exp2(fmaf((float)S[j1][3], sc1, neg_m1)) : 0.0f;
            psum1 += (b0 + b1) + (b2 + b3);
            Po[half * 2 + 1] = pack_4xe4m3(b0, b1, b2, b3);
        }
    }
    l0 += warp_sum_4(psum0) * (1.0f / P_FP8_SCALE);
    l1 += warp_sum_4(psum1) * (1.0f / P_FP8_SCALE);

    uint32_t vb0, vb1, vb2, vb3;
    ldmatrix_x4(vb0, vb1, vb2, vb3, v_sm + k_sub_row * 128 + (k_col_bit ^ (k_sub_row & 7)) * 16);
    #pragma unroll
    for (int kblk = 0; kblk < 2; ++kblk) {
        const uint32_t* Pp = kblk ? P1 : P0;
        #pragma unroll
        for (int dt2 = 0; dt2 < 8; ++dt2) {
            uint32_t nb0, nb1, nb2, nb3;
            int ndt2 = (dt2 + 1) & 7, nkblk = kblk + (dt2 == 7 ? 1 : 0);
            if (nkblk < 2) {
                int nd = ndt2 * 16 + k_sub_row, nsr = nd & 63;
                int nsc = (((nd >> 6) << 2) + nkblk * 2 + k_col_bit) ^ (nsr & 7);
                ldmatrix_x4(nb0, nb1, nb2, nb3, v_sm + nsr * 128 + nsc * 16);
            }
            mma_e4m3_f16_m16n8k32(O_acc[2*dt2][0], O_acc[2*dt2][1], Pp[0], Pp[1], Pp[2], Pp[3], vb0, vb1);
            mma_e4m3_f16_m16n8k32(O_acc[2*dt2+1][0], O_acc[2*dt2+1][1], Pp[0], Pp[1], Pp[2], Pp[3], vb2, vb3);
            vb0 = nb0; vb1 = nb1; vb2 = nb2; vb3 = nb3;
        }
    }
}

// ZERO-SPILL Fused-AB `i8fp8` (64 keys): 4x MMA/LDSM (-50% SMEM power!), `sh` folded into `m`!
__device__ __forceinline__ void run_i8fp8_fused_ab(
    const uint32_t QA[4][4], const uint32_t QB[4][4],
    uint32_t OA[16][2], uint32_t OB[16][2],
    const float* sm_qsc,
    float& mA0, float& mA1, float& lA0, float& lA1,
    float& mB0, float& mB1, float& lB0, float& lB1,
    const uint8_t* k_sm, const uint8_t* v_sm, float k_sc,
    int k_sub_row, int k_col_bit
) {
    int32_t SA[8][4], SB[8][4];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        SA[j][0]=0; SA[j][1]=0; SA[j][2]=0; SA[j][3]=0;
        SB[j][0]=0; SB[j][1]=0; SB[j][2]=0; SB[j][3]=0;
    }

    uint32_t kb0, kb1, kb2, kb3;
    ldmatrix_x4(kb0, kb1, kb2, kb3, k_sm + k_sub_row * 128 + (k_col_bit ^ (k_sub_row & 7)) * 16);
    int32_t imA0 = -2147483647, imA1 = -2147483647, imB0 = -2147483647, imB1 = -2147483647;
    #pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
        #pragma unroll
        for (int j2 = 0; j2 < 4; ++j2) {
            uint32_t nb0, nb1, nb2, nb3;
            int nj2 = (j2 + 1) & 3, nkk = kk + (j2 == 3 ? 1 : 0);
            if (nkk < 4) {
                int nkr = nj2 * 16 + k_sub_row;
                ldmatrix_x4(nb0, nb1, nb2, nb3, k_sm + nkr * 128 + ((nkk * 2 + k_col_bit) ^ (nkr & 7)) * 16);
            }
            mma_s8_m16n8k32(SA[2*j2][0], SA[2*j2][1], SA[2*j2][2], SA[2*j2][3],
                            QA[kk][0], QA[kk][1], QA[kk][2], QA[kk][3], kb0, kb1);
            mma_s8_m16n8k32(SB[2*j2][0], SB[2*j2][1], SB[2*j2][2], SB[2*j2][3],
                            QB[kk][0], QB[kk][1], QB[kk][2], QB[kk][3], kb0, kb1);
            mma_s8_m16n8k32(SA[2*j2+1][0], SA[2*j2+1][1], SA[2*j2+1][2], SA[2*j2+1][3],
                            QA[kk][0], QA[kk][1], QA[kk][2], QA[kk][3], kb2, kb3);
            mma_s8_m16n8k32(SB[2*j2+1][0], SB[2*j2+1][1], SB[2*j2+1][2], SB[2*j2+1][3],
                            QB[kk][0], QB[kk][1], QB[kk][2], QB[kk][3], kb2, kb3);
            if (kk == 3) {
                imA0 = max(imA0, max(max(SA[2*j2][0], SA[2*j2][1]), max(SA[2*j2+1][0], SA[2*j2+1][1])));
                imA1 = max(imA1, max(max(SA[2*j2][2], SA[2*j2][3]), max(SA[2*j2+1][2], SA[2*j2+1][3])));
                imB0 = max(imB0, max(max(SB[2*j2][0], SB[2*j2][1]), max(SB[2*j2+1][0], SB[2*j2+1][1])));
                imB1 = max(imB1, max(max(SB[2*j2][2], SB[2*j2][3]), max(SB[2*j2+1][2], SB[2*j2+1][3])));
            }
            kb0 = nb0; kb1 = nb1; kb2 = nb2; kb3 = nb3;
        }
    }

    auto do_rsc = [](int32_t im0, int32_t im1, float sc0, float sc1,
                     float& m0, float& m1, float& l0, float& l1, uint32_t O[16][2]) {
        float tmax0 = (float)warp_imax_4(im0) * sc0, tmax1 = (float)warp_imax_4(im1) * sc1;
        bool u0 = (tmax0 > m0 + 0.25f), u1 = (tmax1 > m1 + 0.25f);
        bool h0 = (!u0) && (l0 > 32.0f), h1 = (!u1) && (l1 > 32.0f);
        if (u0 || u1 || h0 || h1) {
            float mn0 = u0 ? tmax0 : (h0 ? (m0 + 1.0f) : m0);
            float mn1 = u1 ? tmax1 : (h1 ? (m1 + 1.0f) : m1);
            float a0 = u0 ? fast_exp2(m0 - mn0) : (h0 ? 0.5f : 1.0f);
            float a1 = u1 ? fast_exp2(m1 - mn1) : (h1 ? 0.5f : 1.0f);
            l0 *= a0; l1 *= a1;
            uint32_t ha0 = f32_to_h2_u32(a0), ha1 = f32_to_h2_u32(a1);
            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) { O[dt][0] = hmul2_u32(O[dt][0], ha0); O[dt][1] = hmul2_u32(O[dt][1], ha1); }
            m0 = mn0; m1 = mn1;
        }
    };
    const float scA0 = sm_qsc[0] * k_sc, scA1 = sm_qsc[1] * k_sc;
    const float scB0 = sm_qsc[2] * k_sc, scB1 = sm_qsc[3] * k_sc;
    do_rsc(imA0, imA1, scA0, scA1, mA0, mA1, lA0, lA1, OA);
    do_rsc(imB0, imB1, scB0, scB1, mB0, mB1, lB0, lB1, OB);

    const float nmA0 = P_FP8_LOG2 - mA0, nmA1 = P_FP8_LOG2 - mA1;
    const float nmB0 = P_FP8_LOG2 - mB0, nmB1 = P_FP8_LOG2 - mB1;

    uint32_t vb0, vb1, vb2, vb3;
    ldmatrix_x4(vb0, vb1, vb2, vb3, v_sm + k_sub_row * 128 + (k_col_bit ^ (k_sub_row & 7)) * 16);

    auto sm_half = [](const int32_t S[8][4], int jb, float sc0, float sc1, float nm0, float nm1,
                      uint32_t P[4], float& ps0, float& ps1) {
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            int j0 = jb + h * 2, j1 = j0 + 1;
            float a0 = fast_exp2(fmaf((float)S[j0][0], sc0, nm0)), a1 = fast_exp2(fmaf((float)S[j0][1], sc0, nm0));
            float a2 = fast_exp2(fmaf((float)S[j1][0], sc0, nm0)), a3 = fast_exp2(fmaf((float)S[j1][1], sc0, nm0));
            ps0 += (a0 + a1) + (a2 + a3);
            P[h * 2] = pack_4xe4m3(a0, a1, a2, a3);
            float b0 = fast_exp2(fmaf((float)S[j0][2], sc1, nm1)), b1 = fast_exp2(fmaf((float)S[j0][3], sc1, nm1));
            float b2 = fast_exp2(fmaf((float)S[j1][2], sc1, nm1)), b3 = fast_exp2(fmaf((float)S[j1][3], sc1, nm1));
            ps1 += (b0 + b1) + (b2 + b3);
            P[h * 2 + 1] = pack_4xe4m3(b0, b1, b2, b3);
        }
    };

    float psA0 = 0.0f, psA1 = 0.0f, psB0 = 0.0f, psB1 = 0.0f;
    uint32_t PA0[4], PB0[4], PA1[4], PB1[4];
    sm_half(SA, 0, scA0, scA1, nmA0, nmA1, PA0, psA0, psA1);
    sm_half(SB, 0, scB0, scB1, nmB0, nmB1, PB0, psB0, psB1);

    // FUSED PV(A+B, kblk=0) [8 LDSM.x4 for 32 QMMAs!] || Softmax(A+B, kblk=1)!
    #pragma unroll
    for (int dt2 = 0; dt2 < 8; ++dt2) {
        uint32_t nb0, nb1, nb2, nb3;
        int ndt2 = (dt2 + 1) & 7, nkblk = (dt2 == 7) ? 1 : 0;
        int nd = ndt2 * 16 + k_sub_row, nsr = nd & 63;
        int nsc = (((nd >> 6) << 2) + nkblk * 2 + k_col_bit) ^ (nsr & 7);
        ldmatrix_x4(nb0, nb1, nb2, nb3, v_sm + nsr * 128 + nsc * 16);

        mma_e4m3_f16_m16n8k32(OA[2*dt2][0],   OA[2*dt2][1],   PA0[0], PA0[1], PA0[2], PA0[3], vb0, vb1);
        mma_e4m3_f16_m16n8k32(OB[2*dt2][0],   OB[2*dt2][1],   PB0[0], PB0[1], PB0[2], PB0[3], vb0, vb1);
        int is_B = dt2 >> 2, sub = dt2 & 3, row2 = sub >> 1, jbase = 4 + (sub & 1) * 2;
        const int32_t (*Sp)[4] = is_B ? SB : SA;
        float sc = is_B ? (row2 ? scB1 : scB0) : (row2 ? scA1 : scA0);
        float nm = is_B ? (row2 ? nmB1 : nmB0) : (row2 ? nmA1 : nmA0);
        float f0 = fast_exp2(fmaf((float)Sp[jbase][row2*2+0],   sc, nm));
        float f1 = fast_exp2(fmaf((float)Sp[jbase][row2*2+1],   sc, nm));
        mma_e4m3_f16_m16n8k32(OA[2*dt2+1][0], OA[2*dt2+1][1], PA0[0], PA0[1], PA0[2], PA0[3], vb2, vb3);
        float f2 = fast_exp2(fmaf((float)Sp[jbase+1][row2*2+0], sc, nm));
        float f3 = fast_exp2(fmaf((float)Sp[jbase+1][row2*2+1], sc, nm));
        mma_e4m3_f16_m16n8k32(OB[2*dt2+1][0], OB[2*dt2+1][1], PB0[0], PB0[1], PB0[2], PB0[3], vb2, vb3);
        uint32_t pk = pack_4xe4m3(f0, f1, f2, f3);
        float s4 = (f0 + f1) + (f2 + f3);
        if (!is_B) {
            if (row2 == 0) { psA0 += s4; if ((sub&1)==0) PA1[0]=pk; else PA1[2]=pk; }
            else           { psA1 += s4; if ((sub&1)==0) PA1[1]=pk; else PA1[3]=pk; }
        } else {
            if (row2 == 0) { psB0 += s4; if ((sub&1)==0) PB1[0]=pk; else PB1[2]=pk; }
            else           { psB1 += s4; if ((sub&1)==0) PB1[1]=pk; else PB1[3]=pk; }
        }
        vb0 = nb0; vb1 = nb1; vb2 = nb2; vb3 = nb3;
    }

    lA0 += warp_sum_4(psA0) * (1.0f / P_FP8_SCALE);
    lA1 += warp_sum_4(psA1) * (1.0f / P_FP8_SCALE);
    lB0 += warp_sum_4(psB0) * (1.0f / P_FP8_SCALE);
    lB1 += warp_sum_4(psB1) * (1.0f / P_FP8_SCALE);

    #pragma unroll
    for (int dt2 = 0; dt2 < 8; ++dt2) {
        uint32_t nb0, nb1, nb2, nb3;
        if (dt2 < 7) {
            int nd = (dt2 + 1) * 16 + k_sub_row, nsr = nd & 63;
            int nsc = (((nd >> 6) << 2) + 2 + k_col_bit) ^ (nsr & 7);
            ldmatrix_x4(nb0, nb1, nb2, nb3, v_sm + nsr * 128 + nsc * 16);
        }
        mma_e4m3_f16_m16n8k32(OA[2*dt2][0],   OA[2*dt2][1],   PA1[0], PA1[1], PA1[2], PA1[3], vb0, vb1);
        mma_e4m3_f16_m16n8k32(OB[2*dt2][0],   OB[2*dt2][1],   PB1[0], PB1[1], PB1[2], PB1[3], vb0, vb1);
        mma_e4m3_f16_m16n8k32(OA[2*dt2+1][0], OA[2*dt2+1][1], PA1[0], PA1[1], PA1[2], PA1[3], vb2, vb3);
        mma_e4m3_f16_m16n8k32(OB[2*dt2+1][0], OB[2*dt2+1][1], PB1[0], PB1[1], PB1[2], PB1[3], vb2, vb3);
        vb0 = nb0; vb1 = nb1; vb2 = nb2; vb3 = nb3;
    }
}

__device__ __forceinline__ void run_i8f16_slice_ragged(
    const uint32_t Qr[4][4], uint32_t O_acc[16][2],
    float q_sc0, float q_sc1,
    float& m0, float& m1, float& l0, float& l1,
    const uint8_t* k_sm, const uint8_t* v_sm,
    float k_sc, bool is_ragged, int valid_cols,
    int tid4, int k_sub_row, int k_col_bit, int v_lane_r, int v_lane_hi
) {
    int32_t S[8][4];
    #pragma unroll
    for (int j = 0; j < 8; ++j) { S[j][0]=0; S[j][1]=0; S[j][2]=0; S[j][3]=0; }

    uint32_t kb0, kb1, kb2, kb3;
    ldmatrix_x4(kb0, kb1, kb2, kb3, k_sm + k_sub_row * 128 + (k_col_bit ^ (k_sub_row & 7)) * 16);
    #pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
        #pragma unroll
        for (int j2 = 0; j2 < 4; ++j2) {
            uint32_t nb0, nb1, nb2, nb3;
            int nj2 = (j2 + 1) & 3, nkk = kk + (j2 == 3 ? 1 : 0);
            if (nkk < 4) {
                int nkr = nj2 * 16 + k_sub_row;
                ldmatrix_x4(nb0, nb1, nb2, nb3, k_sm + nkr * 128 + ((nkk * 2 + k_col_bit) ^ (nkr & 7)) * 16);
            }
            mma_s8_m16n8k32(S[2*j2][0], S[2*j2][1], S[2*j2][2], S[2*j2][3],
                            Qr[kk][0], Qr[kk][1], Qr[kk][2], Qr[kk][3], kb0, kb1);
            mma_s8_m16n8k32(S[2*j2+1][0], S[2*j2+1][1], S[2*j2+1][2], S[2*j2+1][3],
                            Qr[kk][0], Qr[kk][1], Qr[kk][2], Qr[kk][3], kb2, kb3);
            kb0 = nb0; kb1 = nb1; kb2 = nb2; kb3 = nb3;
        }
    }

    const float sc0 = q_sc0 * k_sc, sc1 = q_sc1 * k_sc;
    float rm0 = -1e20f, rm1 = -1e20f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        int c0 = j * 8 + 2 * tid4, c1 = c0 + 1;
        if (!is_ragged || c0 < valid_cols) { rm0 = fmaxf(rm0, (float)S[j][0] * sc0); rm1 = fmaxf(rm1, (float)S[j][2] * sc1); }
        if (!is_ragged || c1 < valid_cols) { rm0 = fmaxf(rm0, (float)S[j][1] * sc0); rm1 = fmaxf(rm1, (float)S[j][3] * sc1); }
    }
    float tmax0 = warp_max_4(rm0), tmax1 = warp_max_4(rm1);

    const bool upd0 = (tmax0 > m0 + 1.0f), upd1 = (tmax1 > m1 + 1.0f);
    const bool hlf0 = (!upd0) && (l0 > 64.0f), hlf1 = (!upd1) && (l1 > 64.0f);
    if (upd0 || upd1 || hlf0 || hlf1) {
        float mn0 = upd0 ? tmax0 : (hlf0 ? (m0 + 1.0f) : m0);
        float mn1 = upd1 ? tmax1 : (hlf1 ? (m1 + 1.0f) : m1);
        float a0 = upd0 ? fast_exp2(m0 - mn0) : (hlf0 ? 0.5f : 1.0f);
        float a1 = upd1 ? fast_exp2(m1 - mn1) : (hlf1 ? 0.5f : 1.0f);
        l0 *= a0; l1 *= a1;
        uint32_t ha0 = f32_to_h2_u32(a0), ha1 = f32_to_h2_u32(a1);
        #pragma unroll
        for (int dt = 0; dt < 16; ++dt) { O_acc[dt][0] = hmul2_u32(O_acc[dt][0], ha0); O_acc[dt][1] = hmul2_u32(O_acc[dt][1], ha1); }
        m0 = mn0; m1 = mn1;
    }

    const float neg_m0 = -m0, neg_m1 = -m1;
    float psum0 = 0.0f, psum1 = 0.0f;
    uint32_t vb0, vb1, vb2, vb3;
    ldmatrix_x4_trans(vb0, vb1, vb2, vb3, v_sm + v_lane_r * 128 + (v_lane_hi ^ (v_lane_r & 7)) * 16);

    #pragma unroll
    for (int k16 = 0; k16 < 4; ++k16) {
        int j0 = k16 * 2, j1 = j0 + 1;
        int c00 = j0 * 8 + 2 * tid4, c01 = c00 + 1, c10 = j1 * 8 + 2 * tid4, c11 = c10 + 1;
        float p00 = (!is_ragged || c00 < valid_cols) ? fast_exp2(fmaf((float)S[j0][0], sc0, neg_m0)) : 0.0f;
        float p01 = (!is_ragged || c01 < valid_cols) ? fast_exp2(fmaf((float)S[j0][1], sc0, neg_m0)) : 0.0f;
        float p10 = (!is_ragged || c10 < valid_cols) ? fast_exp2(fmaf((float)S[j1][0], sc0, neg_m0)) : 0.0f;
        float p11 = (!is_ragged || c11 < valid_cols) ? fast_exp2(fmaf((float)S[j1][1], sc0, neg_m0)) : 0.0f;
        psum0 += (p00 + p01) + (p10 + p11);
        uint32_t pa0 = f32x2_to_h2_u32(p00, p01), pa2 = f32x2_to_h2_u32(p10, p11);

        float q00 = (!is_ragged || c00 < valid_cols) ? fast_exp2(fmaf((float)S[j0][2], sc1, neg_m1)) : 0.0f;
        float q01 = (!is_ragged || c01 < valid_cols) ? fast_exp2(fmaf((float)S[j0][3], sc1, neg_m1)) : 0.0f;
        float q10 = (!is_ragged || c10 < valid_cols) ? fast_exp2(fmaf((float)S[j1][2], sc1, neg_m1)) : 0.0f;
        float q11 = (!is_ragged || c11 < valid_cols) ? fast_exp2(fmaf((float)S[j1][3], sc1, neg_m1)) : 0.0f;
        psum1 += (q00 + q01) + (q10 + q11);
        uint32_t pa1 = f32x2_to_h2_u32(q00, q01), pa3 = f32x2_to_h2_u32(q10, q11);

        #pragma unroll
        for (int dt2 = 0; dt2 < 8; ++dt2) {
            uint32_t nb0, nb1, nb2, nb3;
            int ndt2 = (dt2 + 1) & 7, nk16 = k16 + (dt2 == 7 ? 1 : 0);
            if (nk16 < 4) {
                int nvr = nk16 * 16 + v_lane_r, ndh = ndt2 >> 2;
                int nch = ((ndt2 & 3) * 2 + v_lane_hi) ^ (nvr & 7);
                ldmatrix_x4_trans(nb0, nb1, nb2, nb3, v_sm + (ndh * 64 + nvr) * 128 + nch * 16);
            }
            mma_f16_f16_m16n8k16(O_acc[2*dt2][0], O_acc[2*dt2][1], pa0, pa1, pa2, pa3, vb0, vb1);
            mma_f16_f16_m16n8k16(O_acc[2*dt2+1][0], O_acc[2*dt2+1][1], pa0, pa1, pa2, pa3, vb2, vb3);
            vb0 = nb0; vb1 = nb1; vb2 = nb2; vb3 = nb3;
        }
    }
    l0 += warp_sum_4(psum0);
    l1 += warp_sum_4(psum1);
}

// ZERO-SPILL Fused-AB `i8f16` (4x HMMA/LDSM, -50% SMEM power, 75% Softmax hidden!)
__device__ __forceinline__ void run_i8f16_fused_ab(
    const uint32_t QA[4][4], const uint32_t QB[4][4],
    uint32_t OA[16][2], uint32_t OB[16][2],
    const float* sm_qsc,
    float& mA0, float& mA1, float& lA0, float& lA1,
    float& mB0, float& mB1, float& lB0, float& lB1,
    const uint8_t* k_sm, const uint8_t* v_sm, float k_sc,
    int k_sub_row, int k_col_bit, int v_lane_r, int v_lane_hi
) {
    int32_t SA[8][4], SB[8][4];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        SA[j][0]=0; SA[j][1]=0; SA[j][2]=0; SA[j][3]=0;
        SB[j][0]=0; SB[j][1]=0; SB[j][2]=0; SB[j][3]=0;
    }

    uint32_t kb0, kb1, kb2, kb3;
    ldmatrix_x4(kb0, kb1, kb2, kb3, k_sm + k_sub_row * 128 + (k_col_bit ^ (k_sub_row & 7)) * 16);
    int32_t imA0 = -2147483647, imA1 = -2147483647, imB0 = -2147483647, imB1 = -2147483647;
    #pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
        #pragma unroll
        for (int j2 = 0; j2 < 4; ++j2) {
            uint32_t nb0, nb1, nb2, nb3;
            int nj2 = (j2 + 1) & 3, nkk = kk + (j2 == 3 ? 1 : 0);
            if (nkk < 4) {
                int nkr = nj2 * 16 + k_sub_row;
                ldmatrix_x4(nb0, nb1, nb2, nb3, k_sm + nkr * 128 + ((nkk * 2 + k_col_bit) ^ (nkr & 7)) * 16);
            }
            mma_s8_m16n8k32(SA[2*j2][0], SA[2*j2][1], SA[2*j2][2], SA[2*j2][3],
                            QA[kk][0], QA[kk][1], QA[kk][2], QA[kk][3], kb0, kb1);
            mma_s8_m16n8k32(SB[2*j2][0], SB[2*j2][1], SB[2*j2][2], SB[2*j2][3],
                            QB[kk][0], QB[kk][1], QB[kk][2], QB[kk][3], kb0, kb1);
            mma_s8_m16n8k32(SA[2*j2+1][0], SA[2*j2+1][1], SA[2*j2+1][2], SA[2*j2+1][3],
                            QA[kk][0], QA[kk][1], QA[kk][2], QA[kk][3], kb2, kb3);
            mma_s8_m16n8k32(SB[2*j2+1][0], SB[2*j2+1][1], SB[2*j2+1][2], SB[2*j2+1][3],
                            QB[kk][0], QB[kk][1], QB[kk][2], QB[kk][3], kb2, kb3);
            if (kk == 3) {
                imA0 = max(imA0, max(max(SA[2*j2][0], SA[2*j2][1]), max(SA[2*j2+1][0], SA[2*j2+1][1])));
                imA1 = max(imA1, max(max(SA[2*j2][2], SA[2*j2][3]), max(SA[2*j2+1][2], SA[2*j2+1][3])));
                imB0 = max(imB0, max(max(SB[2*j2][0], SB[2*j2][1]), max(SB[2*j2+1][0], SB[2*j2+1][1])));
                imB1 = max(imB1, max(max(SB[2*j2][2], SB[2*j2][3]), max(SB[2*j2+1][2], SB[2*j2+1][3])));
            }
            kb0 = nb0; kb1 = nb1; kb2 = nb2; kb3 = nb3;
        }
    }

    auto do_rsc = [](int32_t im0, int32_t im1, float sc0, float sc1,
                     float& m0, float& m1, float& l0, float& l1, uint32_t O[16][2]) {
        float tmax0 = (float)warp_imax_4(im0) * sc0, tmax1 = (float)warp_imax_4(im1) * sc1;
        bool u0 = (tmax0 > m0 + 1.0f), u1 = (tmax1 > m1 + 1.0f);
        bool h0 = (!u0) && (l0 > 64.0f), h1 = (!u1) && (l1 > 64.0f);
        if (u0 || u1 || h0 || h1) {
            float mn0 = u0 ? tmax0 : (h0 ? (m0 + 1.0f) : m0);
            float mn1 = u1 ? tmax1 : (h1 ? (m1 + 1.0f) : m1);
            float a0 = u0 ? fast_exp2(m0 - mn0) : (h0 ? 0.5f : 1.0f);
            float a1 = u1 ? fast_exp2(m1 - mn1) : (h1 ? 0.5f : 1.0f);
            l0 *= a0; l1 *= a1;
            uint32_t ha0 = f32_to_h2_u32(a0), ha1 = f32_to_h2_u32(a1);
            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) { O[dt][0] = hmul2_u32(O[dt][0], ha0); O[dt][1] = hmul2_u32(O[dt][1], ha1); }
            m0 = mn0; m1 = mn1;
        }
    };
    const float scA0 = sm_qsc[0] * k_sc, scA1 = sm_qsc[1] * k_sc;
    const float scB0 = sm_qsc[2] * k_sc, scB1 = sm_qsc[3] * k_sc;
    do_rsc(imA0, imA1, scA0, scA1, mA0, mA1, lA0, lA1, OA);
    do_rsc(imB0, imB1, scB0, scB1, mB0, mB1, lB0, lB1, OB);

    const float nmA0 = -mA0, nmA1 = -mA1, nmB0 = -mB0, nmB1 = -mB1;
    float psA0 = 0.0f, psA1 = 0.0f, psB0 = 0.0f, psB1 = 0.0f;

    uint32_t vb0, vb1, vb2, vb3;
    ldmatrix_x4_trans(vb0, vb1, vb2, vb3, v_sm + v_lane_r * 128 + (v_lane_hi ^ (v_lane_r & 7)) * 16);

    auto sm_k16 = [](const int32_t S[8][4], int k16, float sc0, float sc1, float nm0, float nm1,
                     uint32_t P[4], float& ps0, float& ps1) {
        int j0 = k16 * 2, j1 = j0 + 1;
        float e0 = fast_exp2(fmaf((float)S[j0][0], sc0, nm0)), e1 = fast_exp2(fmaf((float)S[j0][1], sc0, nm0));
        ps0 += e0 + e1; P[0] = f32x2_to_h2_u32(e0, e1);
        e0 = fast_exp2(fmaf((float)S[j1][0], sc0, nm0)); e1 = fast_exp2(fmaf((float)S[j1][1], sc0, nm0));
        ps0 += e0 + e1; P[2] = f32x2_to_h2_u32(e0, e1);
        e0 = fast_exp2(fmaf((float)S[j0][2], sc1, nm1)); e1 = fast_exp2(fmaf((float)S[j0][3], sc1, nm1));
        ps1 += e0 + e1; P[1] = f32x2_to_h2_u32(e0, e1);
        e0 = fast_exp2(fmaf((float)S[j1][2], sc1, nm1)); e1 = fast_exp2(fmaf((float)S[j1][3], sc1, nm1));
        ps1 += e0 + e1; P[3] = f32x2_to_h2_u32(e0, e1);
    };

    uint32_t PA[4], PB[4];
    sm_k16(SA, 0, scA0, scA1, nmA0, nmA1, PA, psA0, psA1);
    sm_k16(SB, 0, scB0, scB1, nmB0, nmB1, PB, psB0, psB1);

    #pragma unroll
    for (int k16 = 0; k16 < 4; ++k16) {
        uint32_t nPA[4], nPB[4];
        #pragma unroll
        for (int dt2 = 0; dt2 < 8; ++dt2) {
            uint32_t nb0, nb1, nb2, nb3;
            int ndt2 = (dt2 + 1) & 7, nk16 = k16 + (dt2 == 7 ? 1 : 0);
            if (nk16 < 4) {
                int nvr = nk16 * 16 + v_lane_r, ndh = ndt2 >> 2;
                int nch = ((ndt2 & 3) * 2 + v_lane_hi) ^ (nvr & 7);
                ldmatrix_x4_trans(nb0, nb1, nb2, nb3, v_sm + (ndh * 64 + nvr) * 128 + nch * 16);
            }
            mma_f16_f16_m16n8k16(OA[2*dt2][0], OA[2*dt2][1], PA[0], PA[1], PA[2], PA[3], vb0, vb1);
            mma_f16_f16_m16n8k16(OB[2*dt2][0], OB[2*dt2][1], PB[0], PB[1], PB[2], PB[3], vb0, vb1);
            if (k16 < 3) {
                int is_B = dt2 >> 2, sub = dt2 & 3, jj = (k16 + 1) * 2 + (sub & 1), r2 = sub >> 1;
                const int32_t (*Sp)[4] = is_B ? SB : SA;
                float sc = is_B ? (r2 ? scB1 : scB0) : (r2 ? scA1 : scA0);
                float nm = is_B ? (r2 ? nmB1 : nmB0) : (r2 ? nmA1 : nmA0);
                float e0 = fast_exp2(fmaf((float)Sp[jj][r2*2+0], sc, nm));
                float e1 = fast_exp2(fmaf((float)Sp[jj][r2*2+1], sc, nm));
                uint32_t pk = f32x2_to_h2_u32(e0, e1);
                int slot = (sub & 1) * 2 + r2;
                if (!is_B) { if (r2 == 0) psA0 += e0 + e1; else psA1 += e0 + e1; nPA[slot] = pk; }
                else       { if (r2 == 0) psB0 += e0 + e1; else psB1 += e0 + e1; nPB[slot] = pk; }
            }
            mma_f16_f16_m16n8k16(OA[2*dt2+1][0], OA[2*dt2+1][1], PA[0], PA[1], PA[2], PA[3], vb2, vb3);
            mma_f16_f16_m16n8k16(OB[2*dt2+1][0], OB[2*dt2+1][1], PB[0], PB[1], PB[2], PB[3], vb2, vb3);
            vb0 = nb0; vb1 = nb1; vb2 = nb2; vb3 = nb3;
        }
        if (k16 < 3) {
            PA[0]=nPA[0]; PA[1]=nPA[1]; PA[2]=nPA[2]; PA[3]=nPA[3];
            PB[0]=nPB[0]; PB[1]=nPB[1]; PB[2]=nPB[2]; PB[3]=nPB[3];
        }
    }
    lA0 += warp_sum_4(psA0); lA1 += warp_sum_4(psA1);
    lB0 += warp_sum_4(psB0); lB1 += warp_sum_4(psB1);
}

// ============================================================================
// 3. ZERO-SPILL KERNEL TEMPLATES
//    - i8fp8 BN=64  Fused-AB (`STAGES=4` 65KB / `STAGES=5` 81KB, Dense & K5 Sparse!)
//    - i8fp8 BN=128 Fused-AB (`STAGES=3` 97KB, `#pragma unroll 1` ht=0..1, Dense!)
//    - i8f16 BN=64  Fused-AB (`STAGES=3` 73KB / `STAGES=4` 97KB, Dense & K5 Sparse!)
// ============================================================================



// Values whose rows are keys (as single keys arrive): the transposing load gives pairs of features, a byte shuffle splits them into the even and the odd ones.
__device__ __forceinline__ void nat_v(uint32_t& e0, uint32_t& e1, uint32_t& o0, uint32_t& o1, const uint8_t* v, int kblk, int d16, int sub_row, int col_bit) {
    const int m8 = sub_row & 7, mt = (sub_row >> 3) * 2 + col_bit; uint32_t a, b, c, d;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(a), "=r"(b), "=r"(c), "=r"(d) : "r"((uint32_t)__cvta_generic_to_shared(v + (kblk * 32 + mt * 8 + m8) * 128 + (d16 ^ m8) * 16)));
    asm("prmt.b32 %0, %1, %2, 0x6420;" : "=r"(e0) : "r"(a), "r"(b)); asm("prmt.b32 %0, %1, %2, 0x6420;" : "=r"(e1) : "r"(c), "r"(d));
    asm("prmt.b32 %0, %1, %2, 0x7531;" : "=r"(o0) : "r"(a), "r"(b)); asm("prmt.b32 %0, %1, %2, 0x7531;" : "=r"(o1) : "r"(c), "r"(d));
}
// ZERO-SPILL Fused-AB `i8fp8` (64 keys): 4x MMA/LDSM (-50% SMEM power!), `sh` folded into `m`!
__device__ __forceinline__ void run_nat(
    const uint32_t QA[4][4], const uint32_t QB[4][4],
    uint32_t OA[16][2], uint32_t OB[16][2],
    const float* sm_qsc,
    float& mA0, float& mA1, float& lA0, float& lA1,
    float& mB0, float& mB1, float& lB0, float& lB1,
    const uint8_t* k_sm, const uint8_t* v_sm, float k_sc,
    int k_sub_row, int k_col_bit
) {
    int32_t SA[8][4], SB[8][4];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        SA[j][0]=0; SA[j][1]=0; SA[j][2]=0; SA[j][3]=0;
        SB[j][0]=0; SB[j][1]=0; SB[j][2]=0; SB[j][3]=0;
    }

    uint32_t kb0, kb1, kb2, kb3;
    ldmatrix_x4(kb0, kb1, kb2, kb3, k_sm + k_sub_row * 128 + (k_col_bit ^ (k_sub_row & 7)) * 16);
    int32_t imA0 = -2147483647, imA1 = -2147483647, imB0 = -2147483647, imB1 = -2147483647;
    #pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
        #pragma unroll
        for (int j2 = 0; j2 < 4; ++j2) {
            uint32_t nb0, nb1, nb2, nb3;
            int nj2 = (j2 + 1) & 3, nkk = kk + (j2 == 3 ? 1 : 0);
            if (nkk < 4) {
                int nkr = nj2 * 16 + k_sub_row;
                ldmatrix_x4(nb0, nb1, nb2, nb3, k_sm + nkr * 128 + ((nkk * 2 + k_col_bit) ^ (nkr & 7)) * 16);
            }
            mma_s8_m16n8k32(SA[2*j2][0], SA[2*j2][1], SA[2*j2][2], SA[2*j2][3],
                            QA[kk][0], QA[kk][1], QA[kk][2], QA[kk][3], kb0, kb1);
            mma_s8_m16n8k32(SB[2*j2][0], SB[2*j2][1], SB[2*j2][2], SB[2*j2][3],
                            QB[kk][0], QB[kk][1], QB[kk][2], QB[kk][3], kb0, kb1);
            mma_s8_m16n8k32(SA[2*j2+1][0], SA[2*j2+1][1], SA[2*j2+1][2], SA[2*j2+1][3],
                            QA[kk][0], QA[kk][1], QA[kk][2], QA[kk][3], kb2, kb3);
            mma_s8_m16n8k32(SB[2*j2+1][0], SB[2*j2+1][1], SB[2*j2+1][2], SB[2*j2+1][3],
                            QB[kk][0], QB[kk][1], QB[kk][2], QB[kk][3], kb2, kb3);
            if (kk == 3) {
                imA0 = max(imA0, max(max(SA[2*j2][0], SA[2*j2][1]), max(SA[2*j2+1][0], SA[2*j2+1][1])));
                imA1 = max(imA1, max(max(SA[2*j2][2], SA[2*j2][3]), max(SA[2*j2+1][2], SA[2*j2+1][3])));
                imB0 = max(imB0, max(max(SB[2*j2][0], SB[2*j2][1]), max(SB[2*j2+1][0], SB[2*j2+1][1])));
                imB1 = max(imB1, max(max(SB[2*j2][2], SB[2*j2][3]), max(SB[2*j2+1][2], SB[2*j2+1][3])));
            }
            kb0 = nb0; kb1 = nb1; kb2 = nb2; kb3 = nb3;
        }
    }

    auto do_rsc = [](int32_t im0, int32_t im1, float sc0, float sc1,
                     float& m0, float& m1, float& l0, float& l1, uint32_t O[16][2]) {
        float tmax0 = (float)warp_imax_4(im0) * sc0, tmax1 = (float)warp_imax_4(im1) * sc1;
        bool u0 = (tmax0 > m0 + 0.25f), u1 = (tmax1 > m1 + 0.25f);
        bool h0 = (!u0) && (l0 > 32.0f), h1 = (!u1) && (l1 > 32.0f);
        if (u0 || u1 || h0 || h1) {
            float mn0 = u0 ? tmax0 : (h0 ? (m0 + 1.0f) : m0);
            float mn1 = u1 ? tmax1 : (h1 ? (m1 + 1.0f) : m1);
            float a0 = u0 ? fast_exp2(m0 - mn0) : (h0 ? 0.5f : 1.0f);
            float a1 = u1 ? fast_exp2(m1 - mn1) : (h1 ? 0.5f : 1.0f);
            l0 *= a0; l1 *= a1;
            uint32_t ha0 = f32_to_h2_u32(a0), ha1 = f32_to_h2_u32(a1);
            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) { O[dt][0] = hmul2_u32(O[dt][0], ha0); O[dt][1] = hmul2_u32(O[dt][1], ha1); }
            m0 = mn0; m1 = mn1;
        }
    };
    const float scA0 = sm_qsc[0] * k_sc, scA1 = sm_qsc[1] * k_sc;
    const float scB0 = sm_qsc[2] * k_sc, scB1 = sm_qsc[3] * k_sc;
    do_rsc(imA0, imA1, scA0, scA1, mA0, mA1, lA0, lA1, OA);
    do_rsc(imB0, imB1, scB0, scB1, mB0, mB1, lB0, lB1, OB);

    const float nmA0 = P_FP8_LOG2 - mA0, nmA1 = P_FP8_LOG2 - mA1;
    const float nmB0 = P_FP8_LOG2 - mB0, nmB1 = P_FP8_LOG2 - mB1;

    uint32_t vb0, vb1, vb2, vb3;
    nat_v(vb0, vb1, vb2, vb3, v_sm, 0, 0, k_sub_row, k_col_bit);

    auto sm_half = [](const int32_t S[8][4], int jb, float sc0, float sc1, float nm0, float nm1,
                      uint32_t P[4], float& ps0, float& ps1) {
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            int j0 = jb + h * 2, j1 = j0 + 1;
            float a0 = fast_exp2(fmaf((float)S[j0][0], sc0, nm0)), a1 = fast_exp2(fmaf((float)S[j0][1], sc0, nm0));
            float a2 = fast_exp2(fmaf((float)S[j1][0], sc0, nm0)), a3 = fast_exp2(fmaf((float)S[j1][1], sc0, nm0));
            ps0 += (a0 + a1) + (a2 + a3);
            P[h * 2] = pack_4xe4m3(a0, a1, a2, a3);
            float b0 = fast_exp2(fmaf((float)S[j0][2], sc1, nm1)), b1 = fast_exp2(fmaf((float)S[j0][3], sc1, nm1));
            float b2 = fast_exp2(fmaf((float)S[j1][2], sc1, nm1)), b3 = fast_exp2(fmaf((float)S[j1][3], sc1, nm1));
            ps1 += (b0 + b1) + (b2 + b3);
            P[h * 2 + 1] = pack_4xe4m3(b0, b1, b2, b3);
        }
    };

    float psA0 = 0.0f, psA1 = 0.0f, psB0 = 0.0f, psB1 = 0.0f;
    uint32_t PA0[4], PB0[4], PA1[4], PB1[4];
    sm_half(SA, 0, scA0, scA1, nmA0, nmA1, PA0, psA0, psA1);
    sm_half(SB, 0, scB0, scB1, nmB0, nmB1, PB0, psB0, psB1);

    // FUSED PV(A+B, kblk=0) [8 LDSM.x4 for 32 QMMAs!] || Softmax(A+B, kblk=1)!
    #pragma unroll
    for (int dt2 = 0; dt2 < 8; ++dt2) {
        uint32_t nb0, nb1, nb2, nb3;
        int ndt2 = (dt2 + 1) & 7, nkblk = (dt2 == 7) ? 1 : 0;
        nat_v(nb0, nb1, nb2, nb3, v_sm, nkblk, ndt2, k_sub_row, k_col_bit);

        mma_e4m3_f16_m16n8k32(OA[2*dt2][0],   OA[2*dt2][1],   PA0[0], PA0[1], PA0[2], PA0[3], vb0, vb1);
        mma_e4m3_f16_m16n8k32(OB[2*dt2][0],   OB[2*dt2][1],   PB0[0], PB0[1], PB0[2], PB0[3], vb0, vb1);
        int is_B = dt2 >> 2, sub = dt2 & 3, row2 = sub >> 1, jbase = 4 + (sub & 1) * 2;
        const int32_t (*Sp)[4] = is_B ? SB : SA;
        float sc = is_B ? (row2 ? scB1 : scB0) : (row2 ? scA1 : scA0);
        float nm = is_B ? (row2 ? nmB1 : nmB0) : (row2 ? nmA1 : nmA0);
        float f0 = fast_exp2(fmaf((float)Sp[jbase][row2*2+0],   sc, nm));
        float f1 = fast_exp2(fmaf((float)Sp[jbase][row2*2+1],   sc, nm));
        mma_e4m3_f16_m16n8k32(OA[2*dt2+1][0], OA[2*dt2+1][1], PA0[0], PA0[1], PA0[2], PA0[3], vb2, vb3);
        float f2 = fast_exp2(fmaf((float)Sp[jbase+1][row2*2+0], sc, nm));
        float f3 = fast_exp2(fmaf((float)Sp[jbase+1][row2*2+1], sc, nm));
        mma_e4m3_f16_m16n8k32(OB[2*dt2+1][0], OB[2*dt2+1][1], PB0[0], PB0[1], PB0[2], PB0[3], vb2, vb3);
        uint32_t pk = pack_4xe4m3(f0, f1, f2, f3);
        float s4 = (f0 + f1) + (f2 + f3);
        if (!is_B) {
            if (row2 == 0) { psA0 += s4; if ((sub&1)==0) PA1[0]=pk; else PA1[2]=pk; }
            else           { psA1 += s4; if ((sub&1)==0) PA1[1]=pk; else PA1[3]=pk; }
        } else {
            if (row2 == 0) { psB0 += s4; if ((sub&1)==0) PB1[0]=pk; else PB1[2]=pk; }
            else           { psB1 += s4; if ((sub&1)==0) PB1[1]=pk; else PB1[3]=pk; }
        }
        vb0 = nb0; vb1 = nb1; vb2 = nb2; vb3 = nb3;
    }

    lA0 += warp_sum_4(psA0) * (1.0f / P_FP8_SCALE);
    lA1 += warp_sum_4(psA1) * (1.0f / P_FP8_SCALE);
    lB0 += warp_sum_4(psB0) * (1.0f / P_FP8_SCALE);
    lB1 += warp_sum_4(psB1) * (1.0f / P_FP8_SCALE);

    #pragma unroll
    for (int dt2 = 0; dt2 < 8; ++dt2) {
        uint32_t nb0, nb1, nb2, nb3;
        if (dt2 < 7) {
            nat_v(nb0, nb1, nb2, nb3, v_sm, 1, dt2 + 1, k_sub_row, k_col_bit);
        }
        mma_e4m3_f16_m16n8k32(OA[2*dt2][0],   OA[2*dt2][1],   PA1[0], PA1[1], PA1[2], PA1[3], vb0, vb1);
        mma_e4m3_f16_m16n8k32(OB[2*dt2][0],   OB[2*dt2][1],   PB1[0], PB1[1], PB1[2], PB1[3], vb0, vb1);
        mma_e4m3_f16_m16n8k32(OA[2*dt2+1][0], OA[2*dt2+1][1], PA1[0], PA1[1], PA1[2], PA1[3], vb2, vb3);
        mma_e4m3_f16_m16n8k32(OB[2*dt2+1][0], OB[2*dt2+1][1], PB1[0], PB1[1], PB1[2], PB1[3], vb2, vb3);
        vb0 = nb0; vb1 = nb1; vb2 = nb2; vb3 = nb3;
    }
}

__device__ __forceinline__ void run_bias(
    const uint32_t QA[4][4], const uint32_t QB[4][4],
    uint32_t OA[16][2], uint32_t OB[16][2],
    const float* sm_qsc,
    float& mA0, float& mA1, float& lA0, float& lA1,
    float& mB0, float& mB1, float& lB0, float& lB1,
    const uint8_t* k_sm, const uint8_t* v_sm, float k_sc, const float* bias, int tid4,
    int k_sub_row, int k_col_bit
) {
    int32_t SA[8][4], SB[8][4];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        SA[j][0]=0; SA[j][1]=0; SA[j][2]=0; SA[j][3]=0;
        SB[j][0]=0; SB[j][1]=0; SB[j][2]=0; SB[j][3]=0;
    }

    uint32_t kb0, kb1, kb2, kb3;
    ldmatrix_x4(kb0, kb1, kb2, kb3, k_sm + k_sub_row * 128 + (k_col_bit ^ (k_sub_row & 7)) * 16);
    int32_t imA0 = -2147483647, imA1 = -2147483647, imB0 = -2147483647, imB1 = -2147483647;
    #pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
        #pragma unroll
        for (int j2 = 0; j2 < 4; ++j2) {
            uint32_t nb0, nb1, nb2, nb3;
            int nj2 = (j2 + 1) & 3, nkk = kk + (j2 == 3 ? 1 : 0);
            if (nkk < 4) {
                int nkr = nj2 * 16 + k_sub_row;
                ldmatrix_x4(nb0, nb1, nb2, nb3, k_sm + nkr * 128 + ((nkk * 2 + k_col_bit) ^ (nkr & 7)) * 16);
            }
            mma_s8_m16n8k32(SA[2*j2][0], SA[2*j2][1], SA[2*j2][2], SA[2*j2][3],
                            QA[kk][0], QA[kk][1], QA[kk][2], QA[kk][3], kb0, kb1);
            mma_s8_m16n8k32(SB[2*j2][0], SB[2*j2][1], SB[2*j2][2], SB[2*j2][3],
                            QB[kk][0], QB[kk][1], QB[kk][2], QB[kk][3], kb0, kb1);
            mma_s8_m16n8k32(SA[2*j2+1][0], SA[2*j2+1][1], SA[2*j2+1][2], SA[2*j2+1][3],
                            QA[kk][0], QA[kk][1], QA[kk][2], QA[kk][3], kb2, kb3);
            mma_s8_m16n8k32(SB[2*j2+1][0], SB[2*j2+1][1], SB[2*j2+1][2], SB[2*j2+1][3],
                            QB[kk][0], QB[kk][1], QB[kk][2], QB[kk][3], kb2, kb3);
            if (kk == 3) {
                imA0 = max(imA0, max(max(SA[2*j2][0], SA[2*j2][1]), max(SA[2*j2+1][0], SA[2*j2+1][1])));
                imA1 = max(imA1, max(max(SA[2*j2][2], SA[2*j2][3]), max(SA[2*j2+1][2], SA[2*j2+1][3])));
                imB0 = max(imB0, max(max(SB[2*j2][0], SB[2*j2][1]), max(SB[2*j2+1][0], SB[2*j2+1][1])));
                imB1 = max(imB1, max(max(SB[2*j2][2], SB[2*j2][3]), max(SB[2*j2+1][2], SB[2*j2+1][3])));
            }
            kb0 = nb0; kb1 = nb1; kb2 = nb2; kb3 = nb3;
        }
    }

    auto do_rsc = [&](const int32_t S[8][4], float sc0, float sc1,
                     float& m0, float& m1, float& l0, float& l1, uint32_t O[16][2]) {
        float t0 = -1e30f, t1 = -1e30f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) { const float z0 = bias[j * 8 + 2 * tid4], z1 = bias[j * 8 + 2 * tid4 + 1]; t0 = fmaxf(t0, fmaxf(fmaf((float)S[j][0], sc0, z0), fmaf((float)S[j][1], sc0, z1))); t1 = fmaxf(t1, fmaxf(fmaf((float)S[j][2], sc1, z0), fmaf((float)S[j][3], sc1, z1))); }
        float tmax0 = warp_max_4(t0), tmax1 = warp_max_4(t1);
        bool u0 = (tmax0 > m0 + 0.25f), u1 = (tmax1 > m1 + 0.25f);
        bool h0 = (!u0) && (l0 > 32.0f), h1 = (!u1) && (l1 > 32.0f);
        if (u0 || u1 || h0 || h1) {
            float mn0 = u0 ? tmax0 : (h0 ? (m0 + 1.0f) : m0);
            float mn1 = u1 ? tmax1 : (h1 ? (m1 + 1.0f) : m1);
            float a0 = u0 ? fast_exp2(m0 - mn0) : (h0 ? 0.5f : 1.0f);
            float a1 = u1 ? fast_exp2(m1 - mn1) : (h1 ? 0.5f : 1.0f);
            l0 *= a0; l1 *= a1;
            uint32_t ha0 = f32_to_h2_u32(a0), ha1 = f32_to_h2_u32(a1);
            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) { O[dt][0] = hmul2_u32(O[dt][0], ha0); O[dt][1] = hmul2_u32(O[dt][1], ha1); }
            m0 = mn0; m1 = mn1;
        }
    };
    const float scA0 = sm_qsc[0] * k_sc, scA1 = sm_qsc[1] * k_sc;
    const float scB0 = sm_qsc[2] * k_sc, scB1 = sm_qsc[3] * k_sc;
    do_rsc(SA, scA0, scA1, mA0, mA1, lA0, lA1, OA);
    do_rsc(SB, scB0, scB1, mB0, mB1, lB0, lB1, OB);

    const float nmA0 = P_FP8_LOG2 - mA0, nmA1 = P_FP8_LOG2 - mA1;
    const float nmB0 = P_FP8_LOG2 - mB0, nmB1 = P_FP8_LOG2 - mB1;

    uint32_t vb0, vb1, vb2, vb3;
    nat_v(vb0, vb1, vb2, vb3, v_sm, 0, 0, k_sub_row, k_col_bit);

    auto sm_half = [&](const int32_t S[8][4], int jb, float sc0, float sc1, float nm0, float nm1,
                      uint32_t P[4], float& ps0, float& ps1) {
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            int j0 = jb + h * 2, j1 = j0 + 1;
            float a0 = fast_exp2(fmaf((float)S[j0][0], sc0, nm0 + bias[j0 * 8 + 2 * tid4 + 0])), a1 = fast_exp2(fmaf((float)S[j0][1], sc0, nm0 + bias[j0 * 8 + 2 * tid4 + 1]));
            float a2 = fast_exp2(fmaf((float)S[j1][0], sc0, nm0 + bias[j1 * 8 + 2 * tid4 + 0])), a3 = fast_exp2(fmaf((float)S[j1][1], sc0, nm0 + bias[j1 * 8 + 2 * tid4 + 1]));
            ps0 += (a0 + a1) + (a2 + a3);
            P[h * 2] = pack_4xe4m3(a0, a1, a2, a3);
            float b0 = fast_exp2(fmaf((float)S[j0][2], sc1, nm1 + bias[j0 * 8 + 2 * tid4 + 0])), b1 = fast_exp2(fmaf((float)S[j0][3], sc1, nm1 + bias[j0 * 8 + 2 * tid4 + 1]));
            float b2 = fast_exp2(fmaf((float)S[j1][2], sc1, nm1 + bias[j1 * 8 + 2 * tid4 + 0])), b3 = fast_exp2(fmaf((float)S[j1][3], sc1, nm1 + bias[j1 * 8 + 2 * tid4 + 1]));
            ps1 += (b0 + b1) + (b2 + b3);
            P[h * 2 + 1] = pack_4xe4m3(b0, b1, b2, b3);
        }
    };

    float psA0 = 0.0f, psA1 = 0.0f, psB0 = 0.0f, psB1 = 0.0f;
    uint32_t PA0[4], PB0[4], PA1[4], PB1[4];
    sm_half(SA, 0, scA0, scA1, nmA0, nmA1, PA0, psA0, psA1);
    sm_half(SB, 0, scB0, scB1, nmB0, nmB1, PB0, psB0, psB1);

    // FUSED PV(A+B, kblk=0) [8 LDSM.x4 for 32 QMMAs!] || Softmax(A+B, kblk=1)!
    #pragma unroll
    for (int dt2 = 0; dt2 < 8; ++dt2) {
        uint32_t nb0, nb1, nb2, nb3;
        int ndt2 = (dt2 + 1) & 7, nkblk = (dt2 == 7) ? 1 : 0;
        nat_v(nb0, nb1, nb2, nb3, v_sm, nkblk, ndt2, k_sub_row, k_col_bit);

        mma_e4m3_f16_m16n8k32(OA[2*dt2][0],   OA[2*dt2][1],   PA0[0], PA0[1], PA0[2], PA0[3], vb0, vb1);
        mma_e4m3_f16_m16n8k32(OB[2*dt2][0],   OB[2*dt2][1],   PB0[0], PB0[1], PB0[2], PB0[3], vb0, vb1);
        int is_B = dt2 >> 2, sub = dt2 & 3, row2 = sub >> 1, jbase = 4 + (sub & 1) * 2;
        const int32_t (*Sp)[4] = is_B ? SB : SA;
        float sc = is_B ? (row2 ? scB1 : scB0) : (row2 ? scA1 : scA0);
        float nm = is_B ? (row2 ? nmB1 : nmB0) : (row2 ? nmA1 : nmA0);
        float f0 = fast_exp2(fmaf((float)Sp[jbase][row2*2+0], sc, nm + bias[(jbase) * 8 + 2 * tid4 + 0]));
        float f1 = fast_exp2(fmaf((float)Sp[jbase][row2*2+1], sc, nm + bias[(jbase) * 8 + 2 * tid4 + 1]));
        mma_e4m3_f16_m16n8k32(OA[2*dt2+1][0], OA[2*dt2+1][1], PA0[0], PA0[1], PA0[2], PA0[3], vb2, vb3);
        float f2 = fast_exp2(fmaf((float)Sp[jbase+1][row2*2+0], sc, nm + bias[(jbase+1) * 8 + 2 * tid4 + 0]));
        float f3 = fast_exp2(fmaf((float)Sp[jbase+1][row2*2+1], sc, nm + bias[(jbase+1) * 8 + 2 * tid4 + 1]));
        mma_e4m3_f16_m16n8k32(OB[2*dt2+1][0], OB[2*dt2+1][1], PB0[0], PB0[1], PB0[2], PB0[3], vb2, vb3);
        uint32_t pk = pack_4xe4m3(f0, f1, f2, f3);
        float s4 = (f0 + f1) + (f2 + f3);
        if (!is_B) {
            if (row2 == 0) { psA0 += s4; if ((sub&1)==0) PA1[0]=pk; else PA1[2]=pk; }
            else           { psA1 += s4; if ((sub&1)==0) PA1[1]=pk; else PA1[3]=pk; }
        } else {
            if (row2 == 0) { psB0 += s4; if ((sub&1)==0) PB1[0]=pk; else PB1[2]=pk; }
            else           { psB1 += s4; if ((sub&1)==0) PB1[1]=pk; else PB1[3]=pk; }
        }
        vb0 = nb0; vb1 = nb1; vb2 = nb2; vb3 = nb3;
    }

    lA0 += warp_sum_4(psA0) * (1.0f / P_FP8_SCALE);
    lA1 += warp_sum_4(psA1) * (1.0f / P_FP8_SCALE);
    lB0 += warp_sum_4(psB0) * (1.0f / P_FP8_SCALE);
    lB1 += warp_sum_4(psB1) * (1.0f / P_FP8_SCALE);

    #pragma unroll
    for (int dt2 = 0; dt2 < 8; ++dt2) {
        uint32_t nb0, nb1, nb2, nb3;
        if (dt2 < 7) {
            nat_v(nb0, nb1, nb2, nb3, v_sm, 1, dt2 + 1, k_sub_row, k_col_bit);
        }
        mma_e4m3_f16_m16n8k32(OA[2*dt2][0],   OA[2*dt2][1],   PA1[0], PA1[1], PA1[2], PA1[3], vb0, vb1);
        mma_e4m3_f16_m16n8k32(OB[2*dt2][0],   OB[2*dt2][1],   PB1[0], PB1[1], PB1[2], PB1[3], vb0, vb1);
        mma_e4m3_f16_m16n8k32(OA[2*dt2+1][0], OA[2*dt2+1][1], PA1[0], PA1[1], PA1[2], PA1[3], vb2, vb3);
        mma_e4m3_f16_m16n8k32(OB[2*dt2+1][0], OB[2*dt2+1][1], PB1[0], PB1[1], PB1[2], PB1[3], vb2, vb3);
        vb0 = nb0; vb1 = nb1; vb2 = nb2; vb3 = nb3;
    }
}


// ---- Attention with chosen keys and shared means (A/form.md, "shared mean, own weight") -------------------------------------------------
// Keys of a key head lie sorted: groups of 32 like keys, then sound and text. One mean query per block of 128 sorted queries reads the means of
// all groups, looks at the single keys of the groups that matter, and picks keys. Every query then computes: sound, text and picked keys exactly;
// each group that was looked at as ONE key (its mean) with the weight of its keys that were not picked; all other groups at the mean query.
#define U_ _Pragma("unroll")
#define DEV __device__ __forceinline__
typedef uint32_t u32; typedef int64_t i64;
constexpr int TILE = 16384; constexpr float LOG = 0.08838834764831845f * 1.4426950408889634f;
DEV void cp16(void* dst, const void* src) { asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"((u32)__cvta_generic_to_shared(dst)), "l"(src)); }
DEV void commit() { asm volatile("cp.async.commit_group;"); }
template <int N> DEV void waitg() { asm volatile("cp.async.wait_group %0;" :: "n"(N)); }
DEV float ex2(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
DEV float lg2(float x) { float y; asm("lg2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
DEV float max4f(float x) { x = fmaxf(x, __shfl_xor_sync(~0u, x, 1)); return fmaxf(x, __shfl_xor_sync(~0u, x, 2)); }
DEV float sum4f(float x) { x += __shfl_xor_sync(~0u, x, 1); return x + __shfl_xor_sync(~0u, x, 2); }
DEV void mma88(float* c, const u32* a, u32 b0, u32 b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
    : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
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
  const int8_t* K; const uint8_t* V; const int8_t* Kb; const uint8_t* Vb;      // [8, Tn, 128], [8, G, 128] (values as e4m3 in units of Vs, mean taken off)
  const float *Sk, *Skb, *Bias, *Size, *SizeG, *Sink;                          // [8], [8], [8, G] log2(32) + var / 2, [64, Vn] and [64, G] log2 |v F|, [64]
  int T, Tn, Vn, G, n, nb;                                                     // tokens, rows of a head, picture tokens (sorted), groups, blocks, sorted blocks
};
struct Lists { int *Next, *KChunk, *KList, *KCount, *GChunk, *GCount; int2* GList; float *RU, *RM, *RN; int wide, gwide, room, groom; };   // of ONE key head: [8, ...]
constexpr int CK = 512, CG = 128;       // entries of a chunk

// ThrC, ThrD [64]: log2 of the least weight x |v F| x gate of a group that is looked at, of a key that is picked. B [64, mb, 128]: the mean queries.
extern "C" __global__ __launch_bounds__(256, 1) void choose(const __grid_constant__ Tables a, const __grid_constant__ Lists l, const int8_t* __restrict__ B, const float* __restrict__ Sb, const float* __restrict__ Gate,
                                                            const float* __restrict__ ThrC, const float* __restrict__ ThrD, int kv, int mb) {
  extern __shared__ __align__(128) uint8_t sm[];
  uint8_t *ring = sm, *kb = sm + 2 * TILE, *vb = kb; float *zring = (float*)(sm + 3 * TILE), *bias = zring + 256, *sg = zring + 384; __half* W = (__half*)(zring + 512); u32* any = (u32*)(W + 8 * 16 * 128);      // 82 KB: the card has 99
  const int bl = mb / 128, hh = blockIdx.x / bl, h = kv * 8 + hh, id = threadIdx.x, w = id / 32, t = id % 32, tr = t / 4, q = t % 4, m8 = t % 8, mt = t / 8, r = blockIdx.x % bl * 128 + w * 16 + tr;
  const i64 row = (i64)h * mb + r; const bool live[2] = {r < a.nb, r + 8 < a.nb};
  u32 A[4][4]; { const u32 *p = (const u32*)(B + row * 128), *p1 = (const u32*)(B + (row + 8) * 128); U_ for (int c = 0; c < 4; c++) { A[c][0] = p[c * 8 + q]; A[c][2] = p[c * 8 + 4 + q]; A[c][1] = p1[c * 8 + q]; A[c][3] = p1[c * 8 + 4 + q]; } }
  const float sb[2] = {Sb[row] * LOG, Sb[row + 8] * LOG}, f[2] = {sb[0] * a.Sk[kv], sb[1] * a.Sk[kv]}, fm[2] = {sb[0] * a.Skb[kv], sb[1] * a.Skb[kv]};
  const float gt[2] = {live[0] ? Gate[(i64)h * a.nb + r] : 0, live[1] ? Gate[(i64)h * a.nb + r + 8] : 0};
  const int8_t *K = a.K + (i64)kv * a.Tn * 128, *Kb = a.Kb + (i64)kv * a.G * 128; const uint8_t* Vb = a.Vb + (i64)kv * a.G * 128;
  const int ng = a.G / 128, ns = (a.T - a.Vn + 127) / 128; int S[16][4];
  // 1. log2 of the sum of all weights, from the means, sound, text and the sink
  float Z[2] = {a.Sink[h] * LOG2E, a.Sink[h] * LOG2E}, M[2] = {1.f, 1.f};
  auto first = [&](int s) { if (s < ng + ns) { put_tile(ring + (s & 1) * TILE, s < ng ? Kb + (i64)s * TILE : K + ((i64)a.Vn + (s - ng) * 128) * 128, id); if (s < ng && id < 32) cp16(zring + (s & 1) * 128 + id * 4, a.Bias + (i64)kv * a.G + s * 128 + id * 4); } };
  first(0); commit();
  for (int s = 0; s < ng + ns; s++) {
    waitg<0>(); __syncthreads(); first(s + 1); commit(); mult(S, A, ring + (s & 1) * TILE, m8, mt);
    const float* z = zring + (s & 1) * 128 + 2 * q; const int valid = s < ng ? 128 : a.T - a.Vn - (s - ng) * 128;
    U_ for (int y = 0; y < 2; y++) {
      const float g = s < ng ? fm[y] : f[y]; float top = -1e30f, sum = 0, x[16][2];
      U_ for (int j = 0; j < 16; j++) U_ for (int i = 0; i < 2; i++) { const int c = j * 8 + 2 * q + i; x[j][i] = c < valid ? fmaf((float)S[j][2 * y + i], g, s < ng ? z[j * 8 + i] : 0.f) : -1e30f; top = fmaxf(top, x[j][i]); }
      const float N = fmaxf(Z[y], max4f(top)); U_ for (int j = 0; j < 16; j++) U_ for (int i = 0; i < 2; i++) sum += ex2(x[j][i] - N);
      M[y] = fmaf(M[y], ex2(Z[y] - N), sum4f(sum)); Z[y] = N;
    }
  }
  U_ for (int y = 0; y < 2; y++) Z[y] += lg2(M[y]);
  // 2. the groups: far ones are summed here, the keys of the others are looked at
  float acc[16][4]; U_ for (int j = 0; j < 16; j++) U_ for (int i = 0; i < 4; i++) acc[j][i] = 0;
  float mass[2] = {0, 0}; int cnt[2] = {0, 0}, now[2] = {0, 0}, have[2] = {0, 0}, gc[2] = {0, 0}, gnow[2] = {0, 0}, ghave[2] = {0, 0};
  const float lc[2] = {ThrC[h] - gt[0], ThrC[h] - gt[1]}, ld[2] = {ThrD[h] - gt[0], ThrD[h] - gt[1]};
  for (int s = 0; s < ng; s++) {
    put_tile(kb, Kb + (i64)s * TILE, id);
    if (id < 32) { cp16(bias + id * 4, a.Bias + (i64)kv * a.G + s * 128 + id * 4); cp16(sg + id * 4, a.SizeG + (i64)h * a.G + s * 128 + id * 4); }
    if (id < 4) any[id] = 0;
    commit(); waitg<0>(); __syncthreads();
    mult(S, A, kb, m8, mt); u32 look[2][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}};
    U_ for (int y = 0; y < 2; y++) {
      __half* o = W + (w * 16 + tr + y * 8) * 128 + 2 * q;
      U_ for (int j = 0; j < 16; j++) U_ for (int i = 0; i < 2; i++) {
        const float x = (float)S[j][2 * y + i] * fm[y], e = x + bias[j * 8 + 2 * q + i] - Z[y]; const bool on = live[y] && e + sg[j * 8 + 2 * q + i] > lc[y];
        look[y][j / 4] |= (u32)on << (j % 4 * 8 + 2 * q + i); o[j * 8 + i] = __float2half_rn(on ? x : live[y] ? ex2(e) : 0.f);      // looked at: the score of the mean, needed below
      }
      U_ for (int k = 0; k < 4; k++) { look[y][k] |= __shfl_xor_sync(~0u, look[y][k], 1); look[y][k] |= __shfl_xor_sync(~0u, look[y][k], 2); }
    }
    U_ for (int k = 0; k < 4; k++) { u32 u = look[0][k] | look[1][k]; U_ for (int e = 4; e < 32; e *= 2) u |= __shfl_xor_sync(~0u, u, e); if (!t) atomicOr(any + k, u); }
    __syncthreads(); put_tile(vb, Vb + (i64)s * TILE, id);                  // the mean values take the place of the mean keys
    u32 todo[4]; int wanted = 0; U_ for (int k = 0; k < 4; k++) { todo[k] = any[k]; wanted += __popc(todo[k]); }
    if (!id) atomicAdd(l.Next + 2, wanted);          // for the statistics: groups that some query of the block looks at
    // the wanted groups, four at a time, make a tile of 128 keys
    int slot = 0, G4[2][4]; auto fetch = [&](int to) {
      U_ for (int e = 0; e < 4; e++) {
        int g = -1; U_ for (int k = 3; k >= 0; k--) if (todo[k]) g = k * 32 + __ffs(todo[k]) - 1;
        G4[to][e] = g; if (g < 0) continue;
        todo[g >> 5] &= todo[g >> 5] - 1; const i64 at = ((i64)s * 128 + g) * 32; const int row = e * 32 + (id >> 3);
        cp16(ring + to * TILE + (row * 8 + ((id ^ row) & 7)) * 16, K + at * 128 + id * 16); if (id < 8) cp16(zring + to * 128 + e * 32 + id * 4, a.Size + (i64)h * a.Vn + at + id * 4);
      }
      commit();
    };
    fetch(0);
    while (G4[slot][0] >= 0) {
      waitg<0>(); __syncthreads(); fetch(slot ^ 1); const int* G = G4[slot];
      mult(S, A, ring + slot * TILE, m8, mt); const float* z = zring + slot * 128 + 2 * q;
      U_ for (int y = 0; y < 2; y++) {
        u32 lk = 0; U_ for (int e = 0; e < 4; e++) if (G[e] >= 0) lk |= (look[y][G[e] >> 5] >> (G[e] & 31) & 1) << e;
        if (!lk) continue;
        u32 on = 0;
        U_ for (int j = 0; j < 16; j++) U_ for (int i = 0; i < 2; i++) on |= (u32)((lk >> (j / 4) & 1) && fmaf((float)S[j][2 * y + i], f[y], z[j * 8 + i] - Z[y]) > ld[y]) << (2 * j + i);
        const int c = __popc(on), qb = t & ~3; const u32 four = 15u << qb; const int c0 = __shfl_sync(four, c, qb), c1 = __shfl_sync(four, c, qb + 1), c2 = __shfl_sync(four, c, qb + 2), c3 = __shfl_sync(four, c, qb + 3), all = c0 + c1 + c2 + c3; bool full = false;
        if (all) {
          const int before = now[y];
          if (cnt[y] + all > have[y] * CK) { int n = 0; if (!q) n = atomicAdd(l.Next, 1); n = __shfl_sync(four, n, qb); if (n >= l.room) full = true; else { if (!q) l.KChunk[((i64)hh * a.nb + r + 8 * y) * l.wide + have[y]] = n; now[y] = n; have[y]++; } }
          if (full) on = 0;
          else {
            const int border = (have[y] - 1) * CK; int at = cnt[y] + (q > 0 ? c0 : 0) + (q > 1 ? c1 : 0) + (q > 2 ? c2 : 0); cnt[y] += all;
            for (u32 m = on; m; m &= m - 1) { const int e = __ffs(m) - 1; l.KList[(i64)(at < border ? before : now[y]) * CK + at % CK] = (s * 128 + G[e >> 3]) * 32 + (e >> 1 & 3) * 8 + 2 * q + (e & 1); at++; }
          }
        }
        float rest[4] = {0, 0, 0, 0};
        U_ for (int j = 0; j < 16; j++) U_ for (int i = 0; i < 2; i++) if (!(on >> (2 * j + i) & 1)) rest[j / 4] += ex2(fmaf((float)S[j][2 * y + i], f[y], -Z[y]));
        U_ for (int e = 0; e < 4; e++) { rest[e] += __shfl_sync(four, rest[e], t ^ 1); rest[e] += __shfl_sync(four, rest[e], t ^ 2); }
        if (!q) {
          __half* o = W + (w * 16 + tr + y * 8) * 128;
          U_ for (int e = 0; e < 4; e++) if (lk >> e & 1) {
            const float x = __half2float(o[G[e]]); o[G[e]] = __float2half_rn(0.f); if (!(rest[e] > 1e-30f)) continue;
            if (gc[y] == ghave[y] * CG) { const int n = ghave[y] < l.gwide ? atomicAdd(l.Next + 1, 1) : l.groom; if (n >= l.groom) { o[G[e]] = __float2half_rn(rest[e]); continue; } l.GChunk[((i64)hh * a.nb + r + 8 * y) * l.gwide + ghave[y]] = n; gnow[y] = n; ghave[y]++; }
            l.GList[(i64)gnow[y] * CG + gc[y] % CG] = make_int2(s * 128 + G[e], __float_as_int(lg2(rest[e]) + Z[y] - x)); gc[y]++;
          }
        }
      }
      slot ^= 1;
    }
    commit(); waitg<0>(); __syncthreads();
    // the far groups: weight at the mean query x mean value
    u32 P[4][4]; float top[2] = {1e-20f, 1e-20f}, tmp[16][4];
    U_ for (int y = 0; y < 2; y++) {
      const __half* o = W + (w * 16 + tr + y * 8) * 128 + 2 * q; float sum = 0; U_ for (int j = 0; j < 16; j++) U_ for (int i = 0; i < 2; i++) { const float x = __half2float(o[j * 8 + i]); top[y] = fmaxf(top[y], x); sum += x; }
      top[y] = max4f(top[y]); mass[y] += sum4f(sum); const float u = P_FP8_SCALE / top[y];
      U_ for (int c = 0; c < 4; c++) U_ for (int e = 0; e < 2; e++) { const __half* p = o + (4 * c + 2 * e) * 8; P[c][2 * e + y] = pack_4xe4m3(__half2float(p[0]) * u, __half2float(p[1]) * u, __half2float(p[8]) * u, __half2float(p[9]) * u); }
    }
    U_ for (int j = 0; j < 16; j++) U_ for (int i = 0; i < 4; i++) tmp[j][i] = 0;
    U_ for (int c = 0; c < 4; c++) U_ for (int e = 0; e < 8; e++) { u32 b0, b1, o0, o1; nat_v(b0, b1, o0, o1, vb + (c >> 1) * 8192, c & 1, e, (mt >> 1) * 8 + m8, mt & 1); mma88(tmp[2 * e], P[c], b0, b1); mma88(tmp[2 * e + 1], P[c], o0, o1); }
    U_ for (int j = 0; j < 16; j++) { U_ for (int i = 0; i < 4; i++) acc[j][i] = fmaf(tmp[j][i], top[i / 2] / P_FP8_SCALE, acc[j][i]); }
  }
  U_ for (int y = 0; y < 2; y++) if (live[y]) {
    const i64 o = (i64)hh * a.nb + r + 8 * y;
    if (!q) { l.KCount[o] = cnt[y]; l.GCount[o] = gc[y]; l.RU[o] = Z[y]; l.RM[o] = mass[y]; }
    U_ for (int e = 0; e < 8; e++) *(float4*)(l.RN + o * 128 + e * 16 + 4 * q) = make_float4(acc[2 * e][2 * y], acc[2 * e + 1][2 * y], acc[2 * e][2 * y + 1], acc[2 * e + 1][2 * y + 1]);
  }
}

// Blocks: all n query blocks of the 8 heads of key head kv, the heads of a block one after another. Blocks from nb on (sound and text queries) read every key.
extern "C" __global__ __launch_bounds__(128, 2) void near_(const __grid_constant__ Tables a, const __grid_constant__ Lists l, const int8_t* __restrict__ Q, const float* __restrict__ Sq, const int* __restrict__ Perm, const float* __restrict__ Gate,
    const float* __restrict__ Vs, const float* __restrict__ Mu, uint16_t* __restrict__ Out, int kv) {
  constexpr int ST = 3; extern __shared__ __align__(128) uint8_t sm[];
  const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, g = lane >> 2, t4 = lane & 3, k_sub_row = ((lane >> 4) << 3) | (lane & 7), k_col_bit = (lane >> 3) & 1;
  const int qb = a.n - 1 - (int)blockIdx.x / 8, hh = blockIdx.x % 8, h = kv * 8 + hh;      // the long ones first: sound and text queries read every key
  const bool sorted = qb < a.nb; const i64 blk = (i64)hh * a.nb + qb; float* bring = (float*)(sm + ST * 16384);
  const int* perm = Perm + (i64)h * a.n * 128 + qb * 128 + w * 32; const int8_t* Qh = Q + (i64)h * a.Tn * 128; const float* Sh = Sq + (i64)h * a.Tn;
  u32 QA[4][4], QB[4][4]; uint8_t* mine = sm + w * 4096;
  U_ for (int it = 0; it < 8; ++it) { const int i = it * 32 + lane, row = i >> 3, p = perm[row]; *(uint4*)(mine + row * 128 + ((i & 7) ^ (row & 7)) * 16) = p < 0 ? make_uint4(0, 0, 0, 0) : *(const uint4*)(Qh + (i64)p * 128 + (i & 7) * 16); }
  __syncwarp();
  U_ for (int kk = 0; kk < 4; ++kk) { const int lr = lane & 15, lb = lr + 16; ldmatrix_x4(QA[kk][0], QA[kk][1], QA[kk][2], QA[kk][3], mine + lr * 128 + ((kk * 2 + (lane >> 4)) ^ (lr & 7)) * 16); ldmatrix_x4(QB[kk][0], QB[kk][1], QB[kk][2], QB[kk][3], mine + lb * 128 + ((kk * 2 + (lane >> 4)) ^ (lb & 7)) * 16); }
  float qsc[4]; U_ for (int r = 0; r < 4; ++r) { const int p = perm[g + r * 8]; qsc[r] = p < 0 ? 0.f : Sh[p] * LOG; }
  __syncthreads();
  const int ns = a.T - a.Vn, keys = sorted ? ns + l.KCount[blk] : a.T, gs = sorted ? l.GCount[blk] : 0, tk = (keys + 63) / 64, tiles = tk + (gs + 63) / 64;
  const int8_t *K = a.K + (i64)kv * a.Tn * 128, *Kb = a.Kb + (i64)kv * a.G * 128; const uint8_t *V = a.V + (i64)kv * a.Tn * 128, *Vb = a.Vb + (i64)kv * a.G * 128;
  const float sink = a.Sink[h] * LOG2E; float mA0 = sink, mA1 = sink, mB0 = sink, mB1 = sink, lA0 = 1, lA1 = 1, lB0 = 1, lB1 = 1; u32 OA[16][2], OB[16][2]; U_ for (int d = 0; d < 16; ++d) OA[d][0] = OA[d][1] = OB[d][0] = OB[d][1] = 0u;
  auto load = [&](int s) {
    if (s < tiles) U_ for (int i = tid; i < 512; i += 128) {
      const int row = i >> 3, c = i & 7, at = row * 128 + (c ^ (row & 7)) * 16; int x = (s < tk ? s : s - tk) * 64 + row; float z = 0; const void *pk, *pv;
      if (s < tk) {
        int j = 0; if (x >= keys) z = -1e9f; else if (!sorted) j = x; else if (x < ns) j = a.Vn + x; else { x -= ns; j = l.KList[(i64)l.KChunk[blk * l.wide + x / CK] * CK + x % CK]; }
        pk = K + (i64)j * 128; pv = V + (i64)j * 128;
      } else {
        int j = 0; if (x >= gs) z = -1e9f; else { const int2 y = l.GList[(i64)l.GChunk[blk * l.gwide + x / CG] * CG + x % CG]; j = y.x; z = __int_as_float(y.y); }
        pk = Kb + (i64)j * 128; pv = Vb + (i64)j * 128;
      }
      uint8_t* dst = sm + (s % ST) * 16384; cp16(dst + at, (const char*)pk + c * 16); cp16(dst + 8192 + at, (const char*)pv + c * 16); if (!c) bring[(s % ST) * 64 + row] = z;
    }
    commit();
  };
  load(0); load(1);
  for (int s = 0; s < tiles; ++s) {
    waitg<1>(); __syncthreads(); const uint8_t* p = sm + (s % ST) * 16384;
    if (s < keys / 64) run_nat(QA, QB, OA, OB, qsc, mA0, mA1, lA0, lA1, mB0, mB1, lB0, lB1, p, p + 8192, a.Sk[kv], k_sub_row, k_col_bit);
    else {
      const float *z = bring + (s % ST) * 64, sk = s < tk ? a.Sk[kv] : a.Skb[kv];
      run_bias(QA, QB, OA, OB, qsc, mA0, mA1, lA0, lA1, mB0, mB1, lB0, lB1, p, p + 8192, sk, z, t4, k_sub_row, k_col_bit);
    }
    __syncthreads(); load(s + 2);
  }
  U_ for (int r = 0; r < 4; ++r) {
    const int R = perm[g + r * 8]; if (R < 0) continue;
    const float m = r == 0 ? mA0 : r == 1 ? mA1 : r == 2 ? mB0 : mB1, l0 = r == 0 ? lA0 : r == 1 ? lA1 : r == 2 ? lB0 : lB1, rel = sorted ? ex2(l.RU[blk] - m) : 0.f, L = l0 + (sorted ? l.RM[blk] * rel : 0.f), gate = 1.f / (1.f + __expf(-Gate[(i64)R * 64 + h])), inv = gate / L, near = gate * (1.f - ex2(sink - m) / L);
    uint16_t* o = Out + ((i64)R * 64 + h) * 128;
    U_ for (int d = 0; d < 16; ++d) {
      const float2 f = __half22float2(*reinterpret_cast<__half2*>(r < 2 ? &OA[d][r] : &OB[d][r - 2])); const int d0 = (d >> 1) * 16 + (d & 1) + 4 * t4; float x[2] = {f.x / P_FP8_SCALE, f.y / P_FP8_SCALE};
      U_ for (int i = 0; i < 2; i++) { const int e = d0 + 2 * i; if (sorted) x[i] += l.RN[blk * 128 + e] * rel; u32 u = __float_as_uint(x[i] * inv * Vs[kv * 128 + e] + near * Mu[kv * 128 + e]); u += 0x7fff + ((u >> 16) & 1); o[e] = u >> 16; }
    }
  }
}

// Keys and values of all key heads in their order, and the means of the groups of 32. K, V: INT8 rows of qkv_rows (pieces of row j at c ^ (j & 7)); Order [8, Vn], rows from Vn on stay where they are.
// Values: (v * Sv - Mu) / Vs as e4m3. Mean keys keep the scale of the keys. One block: 128 rows of one key head.
extern "C" __global__ __launch_bounds__(256, 4) void arrange(const int8_t* __restrict__ K, const int8_t* __restrict__ V, const int* __restrict__ Order, const float* __restrict__ Sv, const float* __restrict__ Mu, const float* __restrict__ Vs,
    int8_t* __restrict__ K2, uint8_t* __restrict__ V2, int8_t* __restrict__ Kb, uint8_t* __restrict__ Vb, int T, int Tn, int Vn, int G) {
  __shared__ float part[4][2][256];
  const int tiles = Tn / 128, kv = blockIdx.x / tiles, b = blockIdx.x % tiles, w = threadIdx.x / 32, t = threadIdx.x % 32, c = t / 4; const i64 base = (i64)kv * Tn;
  const float4 sv = *(const float4*)(Sv + kv * 128 + t * 4), mu = *(const float4*)(Mu + kv * 128 + t * 4), vs = *(const float4*)(Vs + kv * 128 + t * 4); const float s[4] = {sv.x / vs.x, sv.y / vs.y, sv.z / vs.z, sv.w / vs.w}, m[4] = {mu.x / vs.x, mu.y / vs.y, mu.z / vs.z, mu.w / vs.w};
  int ks[4] = {0, 0, 0, 0}, vsum[4] = {0, 0, 0, 0};                 // warps 2 g and 2 g + 1 hold group g
  U_ for (int i = 0; i < 16; i++) {
    const int to = b * 128 + w * 16 + i, j = to < Vn ? Order[(i64)kv * Vn + to] : to; const i64 at = (base + j) * 128 + (c ^ (j & 7)) * 16 + (t & 3) * 4; const u32 k = *(const u32*)(K + at), v = *(const u32*)(V + at); float x[4];
    U_ for (int e = 0; e < 4; e++) { ks[e] += (int8_t)(k >> (8 * e)); const int y = (int8_t)(v >> (8 * e)); vsum[e] += y; x[e] = fmaf((float)y, s[e], -m[e]); }
    *(u32*)(K2 + (base + to) * 128 + t * 4) = k; *(u32*)(V2 + (base + to) * 128 + t * 4) = to < T ? pack_4xe4m3(x[0], x[1], x[2], x[3]) : 0u;
  }
  if (b * 128 >= Vn) return;
  U_ for (int e = 0; e < 4; e++) { part[w / 2][w & 1][t * 4 + e] = (float)ks[e]; part[w / 2][w & 1][128 + t * 4 + e] = (float)vsum[e]; }
  __syncthreads(); if (w & 1) return;
  float y[4]; u32 o = 0; U_ for (int e = 0; e < 4; e++) { o |= (u32)(__float2int_rn((part[w / 2][0][t * 4 + e] + part[w / 2][1][t * 4 + e]) / 32.f) & 255) << (8 * e); y[e] = (part[w / 2][0][128 + t * 4 + e] + part[w / 2][1][128 + t * 4 + e]) / 32.f * s[e] - m[e]; }
  const i64 g = ((i64)kv * G + b * 4 + w / 2) * 128 + t * 4; *(u32*)(Kb + g) = o; *(u32*)(Vb + g) = pack_4xe4m3(y[0], y[1], y[2], y[3]);
}
// log2 |v F| of the keys in their order, for each head, and the root mean square of each group. Size [64, Tn] -> S [64, Vn], SG [64, G]
extern "C" __global__ __launch_bounds__(128) void sizes(const float* __restrict__ Size, const int* __restrict__ Order, float* __restrict__ S, float* __restrict__ SG, int Tn, int Vn, int G) {
  const int tiles = Vn / 128, h = blockIdx.x / tiles, b = blockIdx.x % tiles, id = threadIdx.x; const float x = Size[(i64)h * Tn + Order[(i64)(h / 8) * Vn + b * 128 + id]]; S[(i64)h * Vn + b * 128 + id] = x;
  float y = ex2(2.f * x); U_ for (int e = 1; e < 32; e *= 2) y += __shfl_xor_sync(~0u, y, e);
  if (id % 32 == 0) SG[(i64)h * G + b * 4 + id / 32] = .5f * lg2(y / 32.f);
}

// ==== Choosing for blocks of 128 queries whose four parts of 32 decide for themselves. For ONE key head kv, hh = 0 .. 7 its query heads ====
// loose: the mean query of each block sets which groups are looked at, and sums all other groups. marks: the mean of each part: log2 Z, which listed groups it reads, the sum
// of what it does not read. keys4: the single keys of the groups read. A "part" of the groups: s, 128 groups of 32 keys. A "tile" of parts: 128 mean queries = 32 blocks.
struct Lists4 { int *Next, *KChunk, *KList, *KCount, *GChunk, *GList, *GCount; __half* GRest; float *RU, *RM, *RN; int wide, gwide, room, groom; };
struct Marks { u32 *Loose, *Look, *Any; float *BU, *BM, *BN; int *Work, *Order, *Count; uint4* Taken; int ng, tiles; };   // Loose [8, tiles, ng, 32, 4]; Look [8, tiles, ng, 128, 4]; Any [8, tiles, ng, 4]; BU, BM [8, nb], BN [8, nb, 128]; Work, Order [8 * tiles]; Taken beside GList: for each of the four parts the 32 keys of the group it takes
DEV bool listed(float score, float thr) { return score > thr; }               // the block's mean, log2 of weight x |v F| x gate of a group
DEV bool reads(bool in, float score, float thr) { return in && score > thr; }  // a part and a group of its block's list
DEV bool wants(float score, float thr) { return score > thr; }                 // a part and a single key of a group it reads
DEV void bulkcp(void* dst, const void* src, u32 bytes, uint64_t* b) { asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" :: "r"(smem_u32addr(dst)), "l"(src), "r"(bytes), "r"(smem_u32addr(b)) : "memory"); }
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
  // log2 Z. A part: the groups of the block's list at its own mean, all others at the mean of the block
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
    u32 P[4][4]; float top[2] = {1e-20f, 1e-20f}, tmp[16][4]; const uint8_t* vb = p + TILE;
    U_ for (int y = 0; y < 2; y++) {
      float sum = 0; U_ for (int j = 0; j < 16; j++) U_ for (int i = 0; i < 2; i++) { top[y] = fmaxf(top[y], E[y][j][i]); sum += E[y][j][i]; }
      top[y] = max4f(top[y]); mass[y] += sum4f(sum); const float u = P_FP8_SCALE / top[y];
      U_ for (int c = 0; c < 4; c++) U_ for (int e = 0; e < 2; e++) { const int j = 4 * c + 2 * e; P[c][2 * e + y] = pack_4xe4m3(E[y][j][0] * u, E[y][j][1] * u, E[y][j + 1][0] * u, E[y][j + 1][1] * u); }
    }
    U_ for (int j = 0; j < 16; j++) U_ for (int i = 0; i < 4; i++) tmp[j][i] = 0;
    U_ for (int c = 0; c < 4; c++) U_ for (int e = 0; e < 8; e++) { u32 b0, b1, o0, o1; nat_v(b0, b1, o0, o1, vb + (c >> 1) * 8192, c & 1, e, (mt >> 1) * 8 + m8, mt & 1); mma88(tmp[2 * e], P[c], b0, b1); mma88(tmp[2 * e + 1], P[c], o0, o1); }
    U_ for (int j = 0; j < 16; j++) { U_ for (int i = 0; i < 4; i++) acc[j][i] = fmaf(tmp[j][i], top[i / 2] / P_FP8_SCALE, acc[j][i]); }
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
extern "C" __global__ __launch_bounds__(256, 1) void marks(const __grid_constant__ Tables a, const __grid_constant__ Lists4 l, const __grid_constant__ Marks mk, const int8_t* __restrict__ B, const float* __restrict__ Sb, const float* __restrict__ Gate, const float* __restrict__ Thr, int kv, int mb) { means_pass<true, false>(a, l, mk, B, Sb, Gate, Thr, kv, mb); }
extern "C" __global__ __launch_bounds__(256, 1) void whole(const __grid_constant__ Tables a, const __grid_constant__ Lists4 l, const __grid_constant__ Marks mk, const int8_t* __restrict__ B, const float* __restrict__ Sb, const float* __restrict__ Gate, const float* __restrict__ Thr, int kv, int mb) { means_pass<true, true>(a, l, mk, B, Sb, Gate, Thr, kv, mb); }

// One tile of parts after the other, those with most work first. The ninth warp's first lane fetches the groups that some part reads, four to a slot.
struct Stage { uint8_t K[TILE]; float Z[128]; u32 look[128][4]; int G[4]; int s, tile, fresh, pad; uint8_t fill[480]; };        // 19,456 bytes; look only in the first slot of an s
constexpr int KS = 5;
extern "C" __global__ __launch_bounds__(288, 1) void keys4(const __grid_constant__ Tables a, const __grid_constant__ Lists4 l, const __grid_constant__ Marks mk, const __grid_constant__ CUtensorMap Kmap, const int8_t* __restrict__ B, const float* __restrict__ Sb, const float* __restrict__ Gate, const float* __restrict__ ThrD, int kv, int mb) {
  extern __shared__ __align__(1024) uint8_t sm[]; Stage* st = (Stage*)sm; uint64_t* full = (uint64_t*)(sm + KS * sizeof(Stage)); uint64_t* empty = full + KS; static_assert(sizeof(Stage) == 19456, "whole kilobytes");
  const int ng = mk.ng, id = threadIdx.x, pieces = 8 * mk.tiles;
  if (!id) { U_ for (int i = 0; i < KS; i++) { mbarrier_init(full + i, 1); mbarrier_init(empty + i, 8); } asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
  __syncthreads();
  if (id >= 256) {
    if (id > 256) return;
    int n = 0; auto open = [&]() -> Stage& { const int i = n % KS; if (n >= KS) mbarrier_wait_parity(empty + i, (n / KS - 1) & 1); return st[i]; };
    for (;;) {
      const int piece = atomicAdd(mk.Count, 1); if (piece >= pieces) break;
      const int hq = mk.Order[piece], h = kv * 8 + hq / mk.tiles;
      for (int s = 0; s < ng; s++) {
        u32 todo[4]; { const uint4 u = *(const uint4*)(mk.Any + ((i64)hq * ng + s) * 4); todo[0] = u.x; todo[1] = u.y; todo[2] = u.z; todo[3] = u.w; } bool fresh = true;
        while (todo[0] | todo[1] | todo[2] | todo[3]) {
          Stage& x = open(); uint64_t* b = full + n % KS; int G[4], c = 0;
          for (int e = 0; e < 4; e++) { int g = -1; for (int k = 0; k < 4; k++) if (todo[k]) { g = k * 32 + __ffs(todo[k]) - 1; todo[k] &= todo[k] - 1; break; } G[e] = g; x.G[e] = g; c += g >= 0; }
          x.s = s; x.tile = hq; x.fresh = fresh; mbarrier_arrive_expect_tx(b, c * (4096 + 128) + (fresh ? 2048 : 0));
          for (int e = 0; e < c; e++) { const int at = (s * 128 + G[e]) * 32; tma_load_2d(x.K + e * 4096, &Kmap, b, 0, kv * a.Tn + at); bulkcp(x.Z + e * 32, a.Size + (i64)h * a.Vn + at, 128, b); }
          if (fresh) bulkcp(x.look, mk.Look + ((i64)hq * ng + s) * 512, 2048, b);
          fresh = false; n++;
        }
      }
    }
    Stage& x = open(); x.tile = -1; mbarrier_arrive(full + n % KS); return;
  }
  // lanes: q = two of every 8 keys, part = which of a block's four parts, y and t / 16: which of the warp's four blocks
  const int w = id / 32, t = id % 32, tr = t / 4, q = t % 4, part = tr % 4, c16 = t & 15, m8 = t % 8, mt = t / 8, mine = w * 16 + tr; int S[4][4], last = -1, gc[2] = {0, 0}, gnow[2] = {0, 0}, ghave[2] = {0, 0};
  u32 A[4][4], look[2][4]; float f[2], Z[2], ld[2]; i64 blk[2] = {0, 0}; bool live[2] = {false, false}; const int lead = t & 16;
  auto done = [&]() { if (last >= 0 && !c16) U_ for (int y = 0; y < 2; y++) if (live[y]) l.GCount[blk[y]] = min(gc[y], ghave[y] * CG); };
  for (int n = 0;; n++) {
    const Stage& x = st[n % KS]; mbarrier_wait_parity(full + n % KS, (n / KS) & 1); const int tile = x.tile; if (tile < 0) break;
    if (tile != last) {                                  // other queries
      done(); last = tile; const int hh = tile / mk.tiles, h = kv * 8 + hh, r = tile % mk.tiles * 128 + mine; const i64 row = (i64)h * mb + r; rows16(A, B, row, q);
      U_ for (int y = 0; y < 2; y++) { const int R = r + 8 * y; live[y] = R < 4 * a.nb; blk[y] = (i64)hh * a.nb + R / 4; f[y] = Sb[row + 8 * y] * LOG * a.Sk[kv]; Z[y] = live[y] ? l.RU[(i64)hh * 4 * a.nb + R] : 0; ld[y] = ThrD[h] - (live[y] ? Gate[(i64)h * 4 * a.nb + R] : 0); gc[y] = gnow[y] = ghave[y] = 0; }
    }
    if (x.fresh) U_ for (int y = 0; y < 2; y++) U_ for (int k = 0; k < 4; k++) look[y][k] = x.look[mine + 8 * y][k];
    const int s = x.s; u32 lk = 0; int G[4]; U_ for (int e = 0; e < 4; e++) { G[e] = x.G[e]; if (G[e] >= 0) U_ for (int y = 0; y < 2; y++) lk |= (look[y][G[e] >> 5] >> (G[e] & 31) & 1) << (4 * y + e); }
    u32 four = lk; U_ for (int e = 4; e < 16; e *= 2) four |= __shfl_xor_sync(~0u, four, e);          // what a part of my own blocks reads
    const u32 any = four | __shfl_xor_sync(~0u, four, 16);                                              // ... and of the warp's four blocks
    U_ for (int e = 0; e < 4; e++) if ((any | any >> 4) >> e & 1) {
      U_ for (int j = 0; j < 4; j++) U_ for (int i = 0; i < 4; i++) S[j][i] = 0;
      U_ for (int c = 0; c < 4; c++) U_ for (int j = 0; j < 4; j += 2) {
        u32 b[4]; ldmatrix_x4(b[0], b[1], b[2], b[3], x.K + ((e * 4 + j + (mt >> 1)) * 8 + m8) * 128 + ((c * 2 + (mt & 1)) ^ m8) * 16);
        mma_s8_m16n8k32(S[j][0], S[j][1], S[j][2], S[j][3], A[c][0], A[c][1], A[c][2], A[c][3], b[0], b[1]);
        mma_s8_m16n8k32(S[j + 1][0], S[j + 1][1], S[j + 1][2], S[j + 1][3], A[c][0], A[c][1], A[c][2], A[c][3], b[2], b[3]);
      }
      const float* z = x.Z + e * 32 + 2 * q;
      U_ for (int y = 0; y < 2; y++) if (four >> (4 * y + e) & 1) {     // the 16 lanes of a block agree
        const bool own = lk >> (4 * y + e) & 1; const u32 half = 65535u << lead; u32 on = 0; float rest = 0; int sum = 0;
        U_ for (int j = 0; j < 4; j++) U_ for (int i = 0; i < 2; i++) { const int c = S[j][2 * y + i]; const float v = fmaf((float)c, f[y], -Z[y]); const bool pick = own && wants(v + z[j * 8 + i], ld[y]); on |= (u32)pick << (j * 8 + 2 * q + i); sum += c; rest += pick ? 0.f : ex2(v); }
        U_ for (int k = 1; k < 4; k *= 2) { on |= __shfl_xor_sync(half, on, k); sum += __shfl_xor_sync(half, sum, k); rest += __shfl_xor_sync(half, rest, k); }
        const bool some = own && rest > 1e-30f; u32 left = (u32)some << part; U_ for (int k = 4; k < 16; k *= 2) left |= __shfl_xor_sync(half, left, k);
        if (gc[y] == ghave[y] * CG) { int k = 0; if (!c16) { k = atomicAdd(l.Next + 1, 1); if (k < l.groom) l.GChunk[blk[y] * l.gwide + ghave[y]] = k; } gnow[y] = __shfl_sync(half, k, lead); ghave[y]++; }
        if (gnow[y] < l.groom && !q) { const i64 o = (i64)gnow[y] * CG + gc[y] % CG; if (!part) l.GList[o] = s * 128 + G[e] | left << 24; ((u32*)(mk.Taken + o))[part] = on; l.GRest[o * 4 + part] = __float2half_rn(some ? lg2(rest) + Z[y] - (float)sum * f[y] / 32.f : -INFINITY); }
        gc[y]++;
      }
    }
    __syncwarp(); if (!t) mbarrier_arrive(empty + n % KS);
  }
  done();
}

// The keys taken, for each block sorted by which parts take them (bits 24 .. 27), every kind from a new tile of 64 on, empty places of a tile minus the number of its filled ones (parts.h). A thread: one group.
extern "C" __global__ __launch_bounds__(CG, 6) void pack4(const __grid_constant__ Lists4 l, const __grid_constant__ Marks mk) {
  __shared__ int cnt[4][16], base[16], first; const i64 blk = blockIdx.x; const int id = threadIdx.x, w = id / 32, t = id % 32, gs = l.GCount[blk]; if (id < 16) base[id] = 0; __syncthreads();
  auto entry = [&](int s, u32 m[4]) -> i64 { if (s + id >= gs) { m[0] = m[1] = m[2] = m[3] = 0; return 0; } const i64 o = (i64)l.GChunk[blk * l.gwide + s / CG] * CG + id; const uint4 v = mk.Taken[o]; m[0] = v.x; m[1] = v.y; m[2] = v.z; m[3] = v.w; return o; };
  auto kind = [](const u32 m[4], int k) { return (k & 1 ? m[0] : ~m[0]) & (k & 2 ? m[1] : ~m[1]) & (k & 4 ? m[2] : ~m[2]) & (k & 8 ? m[3] : ~m[3]); };
  int have[16]; U_ for (int k = 1; k < 16; k++) have[k] = 0;
  for (int s = 0; s < gs; s += CG) { u32 m[4]; entry(s, m); if (m[0] | m[1] | m[2] | m[3]) U_ for (int k = 1; k < 16; k++) have[k] += __popc(kind(m, k)); }
  U_ for (int k = 1; k < 16; k++) { int c = have[k]; U_ for (int e = 1; e < 32; e *= 2) c += __shfl_xor_sync(~0u, c, e); if (!t && c) atomicAdd(base + k, c); }
  __syncthreads();
  if (!id) {
    int sum = 0; U_ for (int k = 1; k < 16; k++) { const int c = base[k]; base[k] = sum; sum += (c + 63) / 64 * 64; }
    const int chunks = (sum + CK - 1) / CK; first = chunks ? atomicAdd(l.Next, chunks) : 0; if (first + chunks <= l.room) { for (int i = 0; i < chunks; i++) l.KChunk[blk * l.wide + i] = first + i; } else { sum = 0; first = -1; } l.KCount[blk] = sum;
  }
  __syncthreads(); if (first < 0) return; int* out = l.KList + (i64)first * CK; int to[16]; U_ for (int k = 1; k < 16; k++) to[k] = base[k];
  for (int s = 0; s < gs; s += CG) {
    u32 m[4]; const i64 o = entry(s, m); const int g = m[0] | m[1] | m[2] | m[3] ? (l.GList[o] & 0xffffff) * 32 : 0; int up[16];
    U_ for (int k = 1; k < 16; k++) { int c = __popc(kind(m, k)); U_ for (int e = 1; e < 32; e *= 2) { const int v = __shfl_up_sync(~0u, c, e); if (t >= e) c += v; } up[k] = c; if (t == 31) cnt[w][k] = c; }
    __syncthreads();
    U_ for (int k = 1; k < 16; k++) { int p = to[k] + up[k]; U_ for (int v = 0; v < 4; v++) { const int c = cnt[v][k]; if (v < w) p += c; to[k] += c; } for (u32 b = kind(m, k); b; b &= b - 1) out[--p] = g + __ffs(b) - 1 | k << 24; }
    __syncthreads();
  }
  if (id < 16 && id) { int p = 0; U_ for (int k = 1; k < 16; k++) if (k == id) p = to[k]; if (p & 63) for (int i = p; i < (p + 63) / 64 * 64; i++) out[i] = -(p & 63); }
}

// ==== B: choosing pieces of 4 neighbouring keys. A part of 32 queries reads every group of its block's list, with its own log2 Z (kernel whole). For ONE key head kv ====================
constexpr float PIECE = 2.f;      // log2 of the keys of a piece
DEV bool takes(float score, float thr) { return score > thr; }                 // a part and a piece: log2 of weight x |v F| x gate of a key of the piece
// Mean keys of the pieces (INT8, scale of the keys) and the root mean square of |v F|. P [8, Vn / 4, 128], SP [64, Vn / 4]. One block: 128 pieces.
extern "C" __global__ __launch_bounds__(256) void pieces(const __grid_constant__ Tables a, int8_t* __restrict__ P, float* __restrict__ SP) {
  const int n = a.Vn / 4, tiles = (n + 127) / 128, kv = blockIdx.x / tiles, b = blockIdx.x % tiles, id = threadIdx.x, w = id / 32, t = id % 32;
  for (int i = w; i < 128; i += 8) {
    const i64 p = b * 128 + i; if (p >= n) break; const u32* k = (const u32*)(a.K + ((i64)kv * a.Tn + p * 4) * 128) + t; int s[4] = {0, 0, 0, 0};
    U_ for (int r = 0; r < 4; r++) { const u32 v = k[r * 32]; U_ for (int e = 0; e < 4; e++) s[e] += (int8_t)(v >> (8 * e)); }
    u32 o = 0; U_ for (int e = 0; e < 4; e++) o |= (u32)(__float2int_rn((float)s[e] * .25f) & 255) << (8 * e); ((u32*)(P + ((i64)kv * n + p) * 128))[t] = o;
    if (t < 8) { const float* z = a.Size + (i64)(kv * 8 + t) * a.Vn + p * 4; float y = 0; U_ for (int r = 0; r < 4; r++) y += ex2(2.f * z[r]); SP[(i64)(kv * 8 + t) * n + p] = .5f * lg2(y * .25f); }
  }
}
DEV void expect_tx(uint64_t* b, u32 n) { asm volatile("mbarrier.expect_tx.relaxed.cta.shared::cta.b64 [%0], %1;" :: "r"(smem_u32addr(b)), "r"(n) : "memory"); }
struct Stage4 { uint8_t K[TILE]; float Z[128]; u32 look[32][4]; int G[16]; int s, tile, fresh, pad; uint8_t fill[944]; };       // 18,432 bytes; look only in the first slot of an s
extern "C" __global__ __launch_bounds__(288, 1) void take4(const __grid_constant__ Tables a, const __grid_constant__ Lists4 l, const __grid_constant__ Marks mk, const __grid_constant__ CUtensorMap Pmap, const float* __restrict__ SP, const int8_t* __restrict__ B, const float* __restrict__ Sb, const float* __restrict__ Gate, const float* __restrict__ ThrD, int kv, int mb) {
  extern __shared__ __align__(1024) uint8_t sm[]; Stage4* st = (Stage4*)sm; uint64_t* full = (uint64_t*)(sm + KS * sizeof(Stage4)); uint64_t* empty = full + KS; static_assert(sizeof(Stage4) == 18432, "whole kilobytes");
  const int ng = mk.ng, id = threadIdx.x, todo_n = 8 * mk.tiles, np = a.Vn / 4;
  if (!id) { U_ for (int i = 0; i < KS; i++) { mbarrier_init(full + i, 1); mbarrier_init(empty + i, 8); } asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
  __syncthreads();
  if (id >= 256) {
    if (id > 256) return;
    int n = 0; auto open = [&]() -> Stage4& { const int i = n % KS; if (n >= KS) mbarrier_wait_parity(empty + i, (n / KS - 1) & 1); return st[i]; };
    for (;;) {
      const int piece = atomicAdd(mk.Count, 1); if (piece >= todo_n) break;
      const int hq = mk.Order[piece], h = kv * 8 + hq / mk.tiles;
      for (int s = 0; s < ng; s++) {
        const uint4 u = *(const uint4*)(mk.Any + ((i64)hq * ng + s) * 4); uint64_t lo = (uint64_t)u.y << 32 | u.x, hi = (uint64_t)u.w << 32 | u.z; int c = __popcll(lo) + __popcll(hi); bool fresh = true;
        while (c > 0) {
          Stage4& x = open(); uint64_t* b = full + n % KS; const int m = min(c, 16); c -= m; x.s = s; x.tile = hq; x.fresh = fresh; expect_tx(b, m * (1024 + 32) + (fresh ? 512 : 0));
          for (int e = 0; e < 16; e++) {
            int g = -1; if (e < m) { if (lo) { g = __ffsll(lo) - 1; lo &= lo - 1; } else { g = 63 + __ffsll(hi); hi &= hi - 1; } }
            x.G[e] = g; if (g >= 0) { const int at = (s * 128 + g) * 8; tma_load_2d(x.K + e * 1024, &Pmap, b, 0, kv * np + at); bulkcp(x.Z + e * 8, SP + (i64)h * np + at, 32, b); }
          }
          if (fresh) bulkcp(x.look, mk.Loose + ((i64)hq * ng + s) * 128, 512, b);
          mbarrier_arrive(b); fresh = false; n++;
        }
      }
    }
    Stage4& x = open(); x.tile = -1; mbarrier_arrive(full + n % KS); return;
  }
  // lanes: q = two of the 8 pieces of a group, part = which of a block's four parts, y and t / 16: which of the warp's four blocks
  const int w = id / 32, t = id % 32, tr = t / 4, q = t % 4, part = tr % 4, c16 = t & 15, m8 = t % 8, mt = t / 8, mine = w * 16 + tr, lead = t & 16; const u32 half = 65535u << lead; int last = -1, gc[2] = {0, 0}, gnow[2] = {0, 0}, ghave[2] = {0, 0};
  u32 A[4][4], look[2][4]; float f[2], Z[2], ld[2]; i64 blk[2] = {0, 0}; bool live[2] = {false, false};
  auto done = [&]() { if (last >= 0 && !c16) U_ for (int y = 0; y < 2; y++) if (live[y]) l.GCount[blk[y]] = min(gc[y], ghave[y] * CG); };
  for (int n = 0;; n++) {
    const Stage4& x = st[n % KS]; mbarrier_wait_parity(full + n % KS, (n / KS) & 1); const int tile = x.tile; if (tile < 0) break;
    if (tile != last) {                                  // other queries
      done(); last = tile; const int hh = tile / mk.tiles, h = kv * 8 + hh, r = tile % mk.tiles * 128 + mine; const i64 row = (i64)h * mb + r; rows16(A, B, row, q);
      U_ for (int y = 0; y < 2; y++) { const int R = r + 8 * y; live[y] = R < 4 * a.nb; blk[y] = (i64)hh * a.nb + R / 4; f[y] = Sb[row + 8 * y] * LOG * a.Sk[kv]; Z[y] = live[y] ? l.RU[(i64)hh * 4 * a.nb + R] : 0; ld[y] = ThrD[h] - (live[y] ? Gate[(i64)h * 4 * a.nb + R] : 0); gc[y] = gnow[y] = ghave[y] = 0; }
    }
    if (x.fresh) U_ for (int y = 0; y < 2; y++) U_ for (int k = 0; k < 4; k++) look[y][k] = live[y] ? x.look[(mine + 8 * y) / 4][k] : 0u;
    u32 lk[2] = {0, 0}; U_ for (int e = 0; e < 16; e++) { const int g = x.G[e]; if (g >= 0) U_ for (int y = 0; y < 2; y++) { const int k = g >> 5; const u32 v = k == 0 ? look[y][0] : k == 1 ? look[y][1] : k == 2 ? look[y][2] : look[y][3]; lk[y] |= (v >> (g & 31) & 1) << e; } }
    u32 any = lk[0] | lk[1]; any |= __shfl_xor_sync(~0u, any, 16); const int s = x.s;                     // groups that one of the warp's four blocks reads
    for (int e0 = 0; e0 < 16; e0 += 2) {
      if (!(any >> e0 & 3)) continue; int S[2][4]; U_ for (int j = 0; j < 2; j++) U_ for (int i = 0; i < 4; i++) S[j][i] = 0;
      U_ for (int c = 0; c < 4; c++) {
        u32 b[4]; ldmatrix_x4(b[0], b[1], b[2], b[3], x.K + ((e0 + (mt >> 1)) * 8 + m8) * 128 + ((c * 2 + (mt & 1)) ^ m8) * 16);
        mma_s8_m16n8k32(S[0][0], S[0][1], S[0][2], S[0][3], A[c][0], A[c][1], A[c][2], A[c][3], b[0], b[1]);
        mma_s8_m16n8k32(S[1][0], S[1][1], S[1][2], S[1][3], A[c][0], A[c][1], A[c][2], A[c][3], b[2], b[3]);
      }
      U_ for (int j = 0; j < 2; j++) { const int e = e0 + j; const float z0 = x.Z[e * 8 + 2 * q], z1 = x.Z[e * 8 + 2 * q + 1];
        U_ for (int y = 0; y < 2; y++) if (lk[y] >> e & 1) {      // the 16 lanes of a block agree
          const int c0 = S[j][2 * y], c1 = S[j][2 * y + 1]; const float v0 = fmaf((float)c0, f[y], -Z[y]), v1 = fmaf((float)c1, f[y], -Z[y]); const bool p0 = takes(v0 + z0, ld[y]), p1 = takes(v1 + z1, ld[y]);
          u32 on = ((u32)p0 | (u32)p1 << 1) << (8 * part + 2 * q); int sum = c0 + c1; float rest = (p0 ? 0.f : ex2(v0)) + (p1 ? 0.f : ex2(v1));
          U_ for (int k = 1; k < 4; k *= 2) { sum += __shfl_xor_sync(half, sum, k); rest += __shfl_xor_sync(half, rest, k); } U_ for (int k = 1; k < 16; k *= 2) on |= __shfl_xor_sync(half, on, k);
          if (gc[y] == ghave[y] * CG) { int k = 0; if (!c16) { k = atomicAdd(l.Next + 1, 1); if (k < l.groom) l.GChunk[blk[y] * l.gwide + ghave[y]] = k; } gnow[y] = __shfl_sync(half, k, lead); ghave[y]++; }
          if (gnow[y] < l.groom && !q) { const i64 o = (i64)gnow[y] * CG + gc[y] % CG; if (!part) { l.GList[o] = s * 128 + x.G[e] | 15 << 24; ((u32*)mk.Taken)[o] = on; } l.GRest[o * 4 + part] = __float2half_rn(rest > 1e-30f ? lg2(rest) + PIECE + Z[y] - (float)sum * f[y] * .125f : -INFINITY); }
          gc[y]++;
        } }
    }
    __syncwarp(); if (!t) mbarrier_arrive(empty + n % KS);
  }
  done();
}
// The pieces taken, for each block sorted by which parts take them (bits 24 .. 27), every kind from a new tile on (64 keys: 16 pieces), empty places of a tile minus the number of its filled ones. A thread: one group.
// UNIT 1: an entry is a piece, rows 4 e .. 4 e + 3 of a.K. UNIT 4: an entry is a key (parts.h).
template <int UNIT> DEV void pack_pieces(const Lists4& l, const Marks& mk) {
  constexpr int TL = 16 * UNIT; __shared__ u32 cnt[4][8]; __shared__ int base[16], first; const i64 blk = blockIdx.x; const int id = threadIdx.x, w = id / 32, t = id % 32, gs = l.GCount[blk]; if (id < 16) base[id] = 0; __syncthreads();
  auto kinds = [](u32 v, u32 b[16]) { const u32 m0 = v & 255, m1 = v >> 8 & 255, m2 = v >> 16 & 255, m3 = v >> 24; b[0] = 0; U_ for (int k = 1; k < 16; k++) b[k] = (k & 1 ? m0 : ~m0) & (k & 2 ? m1 : ~m1) & (k & 4 ? m2 : ~m2) & (k & 8 ? m3 : ~m3) & 255; };
  auto place = [&](int s) { return (i64)l.GChunk[blk * l.gwide + s / CG] * CG + id; };
  u32 have[8]; U_ for (int k = 0; k < 8; k++) have[k] = 0;           // two counts to a word: kinds 2 k and 2 k + 1
  for (int s = 0; s + id < gs; s += CG) { u32 b[16]; const u32 v = ((const u32*)mk.Taken)[place(s)]; if (v) { kinds(v, b); U_ for (int k = 0; k < 8; k++) have[k] += __popc(b[2 * k]) | __popc(b[2 * k + 1]) << 16; } }
  U_ for (int k = 0; k < 8; k++) { u32 c = have[k]; U_ for (int e = 1; e < 32; e *= 2) c += __shfl_xor_sync(~0u, c, e); if (!t) { if (c & 65535) atomicAdd(base + 2 * k, (int)(c & 65535)); if (c >> 16) atomicAdd(base + 2 * k + 1, (int)(c >> 16)); } }
  __syncthreads();
  if (!id) {
    int sum = 0; U_ for (int k = 1; k < 16; k++) { const int c = base[k] * UNIT; base[k] = sum; sum += (c + TL - 1) / TL * TL; }
    const int chunks = (sum + CK - 1) / CK; first = chunks ? atomicAdd(l.Next, chunks) : 0; if (first + chunks <= l.room) { for (int i = 0; i < chunks; i++) l.KChunk[blk * l.wide + i] = first + i; } else { sum = 0; first = -1; } l.KCount[blk] = sum;
  }
  __syncthreads(); if (first < 0) return; int* out = l.KList + (i64)first * CK; int to[16]; U_ for (int k = 1; k < 16; k++) to[k] = base[k];
  for (int s = 0; s < gs; s += CG) {
    u32 b[16], v = 0; int g = 0; if (s + id < gs) { const i64 o = place(s); v = ((const u32*)mk.Taken)[o]; if (v) g = (l.GList[o] & 0xffffff) * 8; } kinds(v, b); u32 up[8];
    U_ for (int k = 0; k < 8; k++) { u32 c = __popc(b[2 * k]) | __popc(b[2 * k + 1]) << 16; U_ for (int e = 1; e < 32; e *= 2) { const u32 z = __shfl_up_sync(~0u, c, e); if (t >= e) c += z; } up[k] = c; if (t == 31) cnt[w][k] = c; }
    __syncthreads();
    U_ for (int k = 0; k < 8; k++) {
      u32 before = up[k], all = 0; U_ for (int x = 0; x < 4; x++) { const u32 c = cnt[x][k]; if (x < w) before += c; all += c; }
      U_ for (int j = 0; j < 2; j++) if (2 * k + j) { const int K = 2 * k + j; int p = to[K] + (int)(before >> (16 * j) & 65535) * UNIT; to[K] += (int)(all >> (16 * j) & 65535) * UNIT; for (u32 m = b[K]; m; m &= m - 1) { p -= UNIT; const int e = (g + __ffs(m) - 1) * UNIT; U_ for (int i = 0; i < UNIT; i++) out[p + i] = e + i | K << 24; } }
    }
    __syncthreads();
  }
  if (id < 16 && id) { int p = 0; U_ for (int k = 1; k < 16; k++) if (k == id) p = to[k]; if (p % TL) for (int i = p; i < (p + TL - 1) / TL * TL; i++) out[i] = -(p % TL); }
}
extern "C" __global__ __launch_bounds__(CG, 6) void pack_by4(const __grid_constant__ Lists4 l, const __grid_constant__ Marks mk) { pack_pieces<1>(l, mk); }
extern "C" __global__ __launch_bounds__(CG, 6) void pack_by1(const __grid_constant__ Lists4 l, const __grid_constant__ Marks mk) { pack_pieces<4>(l, mk); }

// ==== B: choosing in two stages. hint: a part lists pieces of 4 neighbouring keys by their mean, all others go into its leftover weight. pick2: single keys of the listed pieces.
// pack2: the lists. For ONE key head kv; a part of 32 queries looks at every group of its block's list, with its own log2 Z (kernel whole). ==============================
struct Two { u32* Hint; __half2* Left; __half* Rest; uint4* Union; };   // beside GList: Hint, part p's 8 pieces from bit 8 p on; Left [.., 4]: log2 of the weight of the pieces not listed, score of the group's mean, both relative to Z;
                                                                      // Rest [.., 4]: log2 of the weight of the single keys not taken, only where Hint is not 0. Union [8 tiles, ng, 8]: 8 bits for each of the 16 groups of a slot
DEV bool lists_piece(float score, float thr) { return score > thr; }          // log2 of weight x |v F| x gate of a key of the piece, half its spread included
struct Stage1 { uint8_t K[TILE]; float Z[128], Bi[128]; u32 look[32][4]; int G[16]; int s, tile, fresh, sl; uint8_t fill[432]; };        // 18,432 bytes; look only in the first slot of an s
template <int MODE> DEV void hint_run(const Tables& a, const Lists4& l, const Marks& mk, const Two& tw, const CUtensorMap& Pmap, const float* __restrict__ PT, const float* __restrict__ Bi, const int8_t* __restrict__ B, const float* __restrict__ Sb, const float* __restrict__ Gate, const float* __restrict__ ThrP, int kv, int mb) {
  extern __shared__ __align__(1024) uint8_t sm[]; Stage1* st = (Stage1*)sm; uint64_t* full = (uint64_t*)(sm + KS * sizeof(Stage1)); uint64_t* empty = full + KS; static_assert(sizeof(Stage1) == 18432, "whole kilobytes");
  const int ng = mk.ng, id = threadIdx.x, todo_n = 8 * mk.tiles, np = a.Vn / 4;
  if (!id) { U_ for (int i = 0; i < KS; i++) { mbarrier_init(full + i, 1); mbarrier_init(empty + i, 8); } asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
  __syncthreads();
  if (id >= 256) {
    if (id > 256) return;
    int n = 0; auto open = [&]() -> Stage1& { const int i = n % KS; if (n >= KS) mbarrier_wait_parity(empty + i, (n / KS - 1) & 1); return st[i]; };
    for (;;) {
      const int piece = atomicAdd(mk.Count, 1); if (piece >= todo_n) break;
      const int hq = mk.Order[piece], h = kv * 8 + hq / mk.tiles;
      for (int s = 0; s < ng; s++) {
        const uint4 u = *(const uint4*)(mk.Any + ((i64)hq * ng + s) * 4); uint64_t lo = (uint64_t)u.y << 32 | u.x, hi = (uint64_t)u.w << 32 | u.z; const int c = __popcll(lo) + __popcll(hi);
        for (int sl = 0; sl * 16 < c; sl++) {
          Stage1& x = open(); uint64_t* b = full + n % KS; const int m = min(c - sl * 16, 16); x.s = s; x.tile = hq; x.fresh = !sl; x.sl = sl; expect_tx(b, m * (1024 + 64) + (sl ? 0 : 512));
          for (int e = 0; e < 16; e++) {
            int g = -1; if (e < m) { if (lo) { g = __ffsll(lo) - 1; lo &= lo - 1; } else { g = 63 + __ffsll(hi); hi &= hi - 1; } }
            x.G[e] = g; if (g >= 0) { const int at = (s * 128 + g) * 8; tma_load_2d(x.K + e * 1024, &Pmap, b, 0, kv * np + at); bulkcp(x.Z + e * 8, PT + (i64)h * np + at, 32, b); bulkcp(x.Bi + e * 8, Bi + (i64)kv * np + at, 32, b); }
          }
          if (!sl) bulkcp(x.look, mk.Loose + ((i64)hq * ng + s) * 128, 512, b);
          mbarrier_arrive(b); n++;
        }
      }
    }
    Stage1& x = open(); x.tile = -1; mbarrier_arrive(full + n % KS); return;
  }
  // lanes: q = two of the 8 pieces of a group, part = which of a block's four parts, y and t / 16: which of the warp's four blocks
  const int w = id / 32, t = id % 32, tr = t / 4, q = t % 4, part = tr % 4, c16 = t & 15, m8 = t % 8, mt = t / 8, mine = w * 16 + tr, lead = t & 16; const u32 half = 65535u << lead; int last = -1, gc[2] = {0, 0}, gnow[2] = {0, 0}, ghave[2] = {0, 0};
  u32 A[4][4], look[2][4]; float f[2], Z[2], ld[2]; i64 blk[2] = {0, 0}; bool live[2] = {false, false};
  auto done = [&]() { if (last >= 0 && !c16) U_ for (int y = 0; y < 2; y++) if (live[y]) l.GCount[blk[y]] = min(gc[y], ghave[y] * CG); };
  for (int n = 0;; n++) {
    const Stage1& x = st[n % KS]; mbarrier_wait_parity(full + n % KS, (n / KS) & 1); const int tile = x.tile; if (tile < 0) break;
    if (tile != last) {                                  // other queries
      done(); last = tile; const int hh = tile / mk.tiles, h = kv * 8 + hh, r = tile % mk.tiles * 128 + mine; const i64 row = (i64)h * mb + r; rows16(A, B, row, q);
      U_ for (int y = 0; y < 2; y++) { const int R = r + 8 * y; live[y] = R < 4 * a.nb; blk[y] = (i64)hh * a.nb + R / 4; f[y] = Sb[row + 8 * y] * LOG * a.Sk[kv]; Z[y] = live[y] ? l.RU[(i64)hh * 4 * a.nb + R] : 0; ld[y] = ThrP[h] - (live[y] ? Gate[(i64)h * 4 * a.nb + R] : 0); gc[y] = gnow[y] = ghave[y] = 0; }
    }
    if (MODE == 1) { __syncwarp(); if (!t) mbarrier_arrive(empty + n % KS); continue; }
    if (x.fresh) U_ for (int y = 0; y < 2; y++) U_ for (int k = 0; k < 4; k++) look[y][k] = live[y] ? x.look[(mine + 8 * y) / 4][k] : 0u;
    u32 lk[2] = {0, 0}; U_ for (int e = 0; e < 16; e++) { const int g = x.G[e]; if (g >= 0) U_ for (int y = 0; y < 2; y++) { const int k = g >> 5; const u32 v = k == 0 ? look[y][0] : k == 1 ? look[y][1] : k == 2 ? look[y][2] : look[y][3]; lk[y] |= (v >> (g & 31) & 1) << e; } }
    u32 any = lk[0] | lk[1], un[4] = {0, 0, 0, 0}; any |= __shfl_xor_sync(~0u, any, 16); const int s = x.s;                     // groups that one of the warp's four blocks looks at
    for (int e0 = 0; e0 < 16; e0 += 2) {
      if (!(any >> e0 & 3)) continue; int S[2][4]; U_ for (int j = 0; j < 2; j++) U_ for (int i = 0; i < 4; i++) S[j][i] = 0;
      U_ for (int c = 0; c < 4; c++) {
        u32 b[4]; ldmatrix_x4(b[0], b[1], b[2], b[3], x.K + ((e0 + (mt >> 1)) * 8 + m8) * 128 + ((c * 2 + (mt & 1)) ^ m8) * 16);
        mma_s8_m16n8k32(S[0][0], S[0][1], S[0][2], S[0][3], A[c][0], A[c][1], A[c][2], A[c][3], b[0], b[1]);
        mma_s8_m16n8k32(S[1][0], S[1][1], S[1][2], S[1][3], A[c][0], A[c][1], A[c][2], A[c][3], b[2], b[3]);
      }
      if (MODE == 2) { int c = 0; U_ for (int j = 0; j < 2; j++) U_ for (int i = 0; i < 4; i++) c ^= S[j][i]; if (c == 0x12345678) l.Next[0] = 1; continue; }
      U_ for (int j = 0; j < 2; j++) { const int e = e0 + j; const float z0 = x.Z[e * 8 + 2 * q], z1 = x.Z[e * 8 + 2 * q + 1], b0 = x.Bi[e * 8 + 2 * q], b1 = x.Bi[e * 8 + 2 * q + 1];
        U_ for (int y = 0; y < 2; y++) if (lk[y] >> e & 1) {      // the 16 lanes of a block agree
          const int c0 = S[j][2 * y], c1 = S[j][2 * y + 1]; const float v0 = fmaf((float)c0, f[y], -Z[y]), v1 = fmaf((float)c1, f[y], -Z[y]); const bool p0 = lists_piece(v0 + z0, ld[y]), p1 = lists_piece(v1 + z1, ld[y]);
          u32 on = ((u32)p0 | (u32)p1 << 1) << (8 * part + 2 * q); int sum = c0 + c1; float rest = (p0 ? 0.f : ex2(v0 + b0)) + (p1 ? 0.f : ex2(v1 + b1));
          U_ for (int k = 1; k < 4; k *= 2) { sum += __shfl_xor_sync(half, sum, k); rest += __shfl_xor_sync(half, rest, k); } U_ for (int k = 1; k < 16; k *= 2) on |= __shfl_xor_sync(half, on, k);
          const u32 u = (on | on >> 8 | on >> 16 | on >> 24) & 255; U_ for (int k = 0; k < 4; k++) if (e >> 2 == k) un[k] |= u << (e % 4 * 8);
          if (gc[y] == ghave[y] * CG) { int k = 0; if (!c16) { k = atomicAdd(l.Next + 1, 1); if (k < l.groom) l.GChunk[blk[y] * l.gwide + ghave[y]] = k; } gnow[y] = __shfl_sync(half, k, lead); ghave[y]++; }
          if (gnow[y] < l.groom && !q) { const i64 o = (i64)gnow[y] * CG + gc[y] % CG; if (!part) { l.GList[o] = s * 128 + x.G[e] | 15 << 24; tw.Hint[o] = on; } tw.Left[o * 4 + part] = __floats2half2_rn(rest > 1e-30f ? lg2(rest) + PIECE : -INFINITY, (float)sum * f[y] * .125f - Z[y]); }
          gc[y]++;
        } }
    }
    U_ for (int k = 0; k < 4; k++) un[k] |= __shfl_xor_sync(~0u, un[k], 16); u32* U = (u32*)(tw.Union + ((i64)tile * ng + s) * 8 + x.sl); U_ for (int k = 0; k < 4; k++) if (t == k && un[k]) atomicOr(U + k, un[k]);
    __syncwarp(); if (!t) mbarrier_arrive(empty + n % KS);
  }
  done();
}
extern "C" __global__ __launch_bounds__(288, 1) void hint(const __grid_constant__ Tables a, const __grid_constant__ Lists4 l, const __grid_constant__ Marks mk, const __grid_constant__ Two tw, const __grid_constant__ CUtensorMap Pmap, const float* __restrict__ PT, const float* __restrict__ Bi, const int8_t* __restrict__ B, const float* __restrict__ Sb, const float* __restrict__ Gate, const float* __restrict__ ThrP, int kv, int mb) { hint_run<0>(a, l, mk, tw, Pmap, PT, Bi, B, Sb, Gate, ThrP, kv, mb); }
extern "C" __global__ __launch_bounds__(288, 1) void hint1(const __grid_constant__ Tables a, const __grid_constant__ Lists4 l, const __grid_constant__ Marks mk, const __grid_constant__ Two tw, const __grid_constant__ CUtensorMap Pmap, const float* __restrict__ PT, const float* __restrict__ Bi, const int8_t* __restrict__ B, const float* __restrict__ Sb, const float* __restrict__ Gate, const float* __restrict__ ThrP, int kv, int mb) { hint_run<1>(a, l, mk, tw, Pmap, PT, Bi, B, Sb, Gate, ThrP, kv, mb); }
extern "C" __global__ __launch_bounds__(288, 1) void hint2(const __grid_constant__ Tables a, const __grid_constant__ Lists4 l, const __grid_constant__ Marks mk, const __grid_constant__ Two tw, const __grid_constant__ CUtensorMap Pmap, const float* __restrict__ PT, const float* __restrict__ Bi, const int8_t* __restrict__ B, const float* __restrict__ Sb, const float* __restrict__ Gate, const float* __restrict__ ThrP, int kv, int mb) { hint_run<2>(a, l, mk, tw, Pmap, PT, Bi, B, Sb, Gate, ThrP, kv, mb); }
template <int MODE> DEV void hintb_run(const Tables& a, const Lists4& l, const Marks& mk, const Two& tw, const CUtensorMap& Pmap, const float* __restrict__ PT, const float* __restrict__ Bi, const int8_t* __restrict__ B, const float* __restrict__ Sb, const float* __restrict__ Gate, const float* __restrict__ ThrP, int kv, int mb) {
  extern __shared__ __align__(1024) uint8_t sm[]; Stage1* st = (Stage1*)sm; uint64_t* full = (uint64_t*)(sm + KS * sizeof(Stage1)); uint64_t* empty = full + KS; static_assert(sizeof(Stage1) == 18432, "whole kilobytes");
  const int ng = mk.ng, id = threadIdx.x, todo_n = 8 * mk.tiles, np = a.Vn / 4;
  if (!id) { U_ for (int i = 0; i < KS; i++) { mbarrier_init(full + i, 1); mbarrier_init(empty + i, 8); } asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
  __syncthreads();
  if (id >= 256) {
    if (id > 256) return;
    int n = 0; auto open = [&]() -> Stage1& { const int i = n % KS; if (n >= KS) mbarrier_wait_parity(empty + i, (n / KS - 1) & 1); return st[i]; };
    for (;;) {
      const int piece = atomicAdd(mk.Count, 1); if (piece >= todo_n) break;
      const int hq = mk.Order[piece], h = kv * 8 + hq / mk.tiles;
      for (int s = 0; s < ng; s++) {
        const uint4 u = *(const uint4*)(mk.Any + ((i64)hq * ng + s) * 4); uint64_t lo = (uint64_t)u.y << 32 | u.x, hi = (uint64_t)u.w << 32 | u.z; const int c = __popcll(lo) + __popcll(hi);
        for (int sl = 0; sl * 16 < c; sl++) {
          Stage1& x = open(); uint64_t* b = full + n % KS; const int m = min(c - sl * 16, 16); x.s = s; x.tile = hq; x.fresh = !sl; x.sl = sl; expect_tx(b, m * (1024 + 64) + (sl ? 0 : 512));
          for (int e = 0; e < 16; e++) {
            int g = -1; if (e < m) { if (lo) { g = __ffsll(lo) - 1; lo &= lo - 1; } else { g = 63 + __ffsll(hi); hi &= hi - 1; } }
            x.G[e] = g; if (g >= 0) { const int at = (s * 128 + g) * 8; tma_load_2d(x.K + e * 1024, &Pmap, b, 0, kv * np + at); bulkcp(x.Z + e * 8, PT + (i64)h * np + at, 32, b); bulkcp(x.Bi + e * 8, Bi + (i64)kv * np + at, 32, b); }
          }
          if (!sl) bulkcp(x.look, mk.Loose + ((i64)hq * ng + s) * 128, 512, b);
          mbarrier_arrive(b); n++;
        }
      }
    }
    Stage1& x = open(); x.tile = -1; mbarrier_arrive(full + n % KS); return;
  }
  // lanes: q = two of the 8 pieces of a group, part = which of a block's four parts, y and t / 16: which of the warp's four blocks
  const int w = id / 32, t = id % 32, tr = t / 4, q = t % 4, part = tr % 4, c16 = t & 15, m8 = t % 8, mt = t / 8, mine = w * 16 + tr, lead = t & 16; const u32 half = 65535u << lead; int last = -1, gc[2] = {0, 0}, gnow[2] = {0, 0}, ghave[2] = {0, 0};
  u32 A[4][4], look[2][4]; float f[2], Z[2], ld[2]; i64 blk[2] = {0, 0}; bool live[2] = {false, false};
  auto done = [&]() { if (last >= 0 && !c16) U_ for (int y = 0; y < 2; y++) if (live[y]) l.GCount[blk[y]] = min(gc[y], ghave[y] * CG); };
  for (int n = 0;; n++) {
    const Stage1& x = st[n % KS]; mbarrier_wait_parity(full + n % KS, (n / KS) & 1); const int tile = x.tile; if (tile < 0) break;
    if (tile != last) {                                  // other queries
      done(); last = tile; const int hh = tile / mk.tiles, h = kv * 8 + hh, r = tile % mk.tiles * 128 + mine; const i64 row = (i64)h * mb + r; rows16(A, B, row, q);
      U_ for (int y = 0; y < 2; y++) { const int R = r + 8 * y; live[y] = R < 4 * a.nb; blk[y] = (i64)hh * a.nb + R / 4; f[y] = Sb[row + 8 * y] * LOG * a.Sk[kv]; Z[y] = live[y] ? l.RU[(i64)hh * 4 * a.nb + R] : 0; ld[y] = ThrP[h] - (live[y] ? Gate[(i64)h * 4 * a.nb + R] : 0); gc[y] = gnow[y] = ghave[y] = 0; }
    }
    if (MODE == 1) { __syncwarp(); if (!t) mbarrier_arrive(empty + n % KS); continue; }
    if (x.fresh) U_ for (int y = 0; y < 2; y++) U_ for (int k = 0; k < 4; k++) look[y][k] = live[y] ? x.look[(mine + 8 * y) / 4][k] : 0u;
    u32 lk[2] = {0, 0}; U_ for (int e = 0; e < 16; e++) { const int g = x.G[e]; if (g >= 0) U_ for (int y = 0; y < 2; y++) { const int k = g >> 5; const u32 v = k == 0 ? look[y][0] : k == 1 ? look[y][1] : k == 2 ? look[y][2] : look[y][3]; lk[y] |= (v >> (g & 31) & 1) << e; } }
    u32 any = lk[0] | lk[1]; any |= __shfl_xor_sync(~0u, any, 16); const int s = x.s; if (!any) { __syncwarp(); if (!t) mbarrier_arrive(empty + n % KS); continue; }
    int S[16][4]; mult(S, A, x.K, m8, mt);
    if (MODE == 2) { int c = 0; U_ for (int j = 0; j < 16; j++) U_ for (int i = 0; i < 4; i++) c ^= S[j][i]; if (c == 0x12345678) l.Next[0] = 1; __syncwarp(); if (!t) mbarrier_arrive(empty + n % KS); continue; }
    int sum[2][16]; float rest[2][16]; u32 bt[2][4]; U_ for (int y = 0; y < 2; y++) U_ for (int k = 0; k < 4; k++) bt[y][k] = 0;
    U_ for (int e = 0; e < 16; e++) { const float2 z = *(const float2*)(x.Z + e * 8 + 2 * q), b = *(const float2*)(x.Bi + e * 8 + 2 * q);
      U_ for (int y = 0; y < 2; y++) {
        const bool on = lk[y] >> e & 1; const int c0 = S[e][2 * y], c1 = S[e][2 * y + 1]; const float v0 = fmaf((float)c0, f[y], -Z[y]), v1 = fmaf((float)c1, f[y], -Z[y]); const bool p0 = lists_piece(v0 + z.x, ld[y]), p1 = lists_piece(v1 + z.y, ld[y]);
        bt[y][e / 4] |= (on ? (u32)p0 | (u32)p1 << 1 : 0u) << (e % 4 * 8 + 2 * q); sum[y][e] = c0 + c1; rest[y][e] = (p0 ? 0.f : ex2(v0 + b.x)) + (p1 ? 0.f : ex2(v1 + b.y));
      } }
    U_ for (int k = 1; k < 4; k *= 2) { U_ for (int y = 0; y < 2; y++) U_ for (int e = 0; e < 16; e++) sum[y][e] += __shfl_xor_sync(~0u, sum[y][e], k); U_ for (int y = 0; y < 2; y++) U_ for (int e = 0; e < 16; e++) rest[y][e] += __shfl_xor_sync(~0u, rest[y][e], k); U_ for (int y = 0; y < 2; y++) U_ for (int c = 0; c < 4; c++) bt[y][c] |= __shfl_xor_sync(~0u, bt[y][c], k); }
    u32 un[4]; U_ for (int k = 0; k < 4; k++) un[k] = bt[0][k] | bt[1][k]; U_ for (int e = 4; e < 32; e *= 2) U_ for (int k = 0; k < 4; k++) un[k] |= __shfl_xor_sync(~0u, un[k], e);
    u32* U = (u32*)(tw.Union + ((i64)tile * ng + s) * 8 + x.sl); U_ for (int k = 0; k < 4; k++) if (t == k && un[k]) atomicOr(U + k, un[k]);
    U_ for (int y = 0; y < 2; y++) {
      const int c = __popc(lk[y]), old = gnow[y], room = ghave[y] * CG - gc[y];       // room left in the chunk in use
      if (c > room) { int k = 0; if (!c16) { k = atomicAdd(l.Next + 1, 1); if (k < l.groom) l.GChunk[blk[y] * l.gwide + ghave[y]] = k; } gnow[y] = __shfl_sync(half, k, lead); ghave[y]++; }
      if (!q) U_ for (int e = 0; e < 16; e++) if (lk[y] >> e & 1) {
        const int k = __popc(lk[y] & ((1u << e) - 1)), chunk = k < room ? old : gnow[y];
        if (chunk < l.groom) { const i64 o = (i64)chunk * CG + (gc[y] + k) % CG; if (!part) l.GList[o] = s * 128 + x.G[e] | 15 << 24; ((uint8_t*)(tw.Hint + o))[part] = bt[y][e / 4] >> (e % 4 * 8); const float w = rest[y][e]; tw.Left[o * 4 + part] = __floats2half2_rn(w > 1e-30f ? lg2(w) + PIECE : -INFINITY, (float)sum[y][e] * f[y] * .125f - Z[y]); }
      }
      gc[y] += c;
    }
    __syncwarp(); if (!t) mbarrier_arrive(empty + n % KS);
  }
  done();
}
extern "C" __global__ __launch_bounds__(288, 1) void hintb(const __grid_constant__ Tables a, const __grid_constant__ Lists4 l, const __grid_constant__ Marks mk, const __grid_constant__ Two tw, const __grid_constant__ CUtensorMap Pmap, const float* __restrict__ PT, const float* __restrict__ Bi, const int8_t* __restrict__ B, const float* __restrict__ Sb, const float* __restrict__ Gate, const float* __restrict__ ThrP, int kv, int mb) { hintb_run<0>(a, l, mk, tw, Pmap, PT, Bi, B, Sb, Gate, ThrP, kv, mb); }
extern "C" __global__ __launch_bounds__(288, 1) void hintb1(const __grid_constant__ Tables a, const __grid_constant__ Lists4 l, const __grid_constant__ Marks mk, const __grid_constant__ Two tw, const __grid_constant__ CUtensorMap Pmap, const float* __restrict__ PT, const float* __restrict__ Bi, const int8_t* __restrict__ B, const float* __restrict__ Sb, const float* __restrict__ Gate, const float* __restrict__ ThrP, int kv, int mb) { hintb_run<1>(a, l, mk, tw, Pmap, PT, Bi, B, Sb, Gate, ThrP, kv, mb); }
extern "C" __global__ __launch_bounds__(288, 1) void hintb2(const __grid_constant__ Tables a, const __grid_constant__ Lists4 l, const __grid_constant__ Marks mk, const __grid_constant__ Two tw, const __grid_constant__ CUtensorMap Pmap, const float* __restrict__ PT, const float* __restrict__ Bi, const int8_t* __restrict__ B, const float* __restrict__ Sb, const float* __restrict__ Gate, const float* __restrict__ ThrP, int kv, int mb) { hintb_run<2>(a, l, mk, tw, Pmap, PT, Bi, B, Sb, Gate, ThrP, kv, mb); }
// A slot: up to 32 pieces of 4 keys that some part of the tile of 32 blocks has listed; the pieces of a group never lie in two slots.
struct Stage2 { uint8_t K[TILE]; float Z[128]; u32 look[32][4]; int place[32]; int s, tile, fresh, count; uint8_t fill[880]; };     // 18,432 bytes; place: group (0 .. 127) * 8 + piece, -1: empty
template <int MODE> DEV void pick2_run(const Tables& a, const Lists4& l, const Marks& mk, const Two& tw, const CUtensorMap& Kmap, const int8_t* __restrict__ B, const float* __restrict__ Sb, const float* __restrict__ Gate, const float* __restrict__ ThrD, int kv, int mb) {
  extern __shared__ __align__(1024) uint8_t sm[]; Stage2* st = (Stage2*)sm; uint64_t* full = (uint64_t*)(sm + KS * sizeof(Stage2)); uint64_t* empty = full + KS; int* spot = (int*)(empty + KS); static_assert(sizeof(Stage2) == 18432, "whole kilobytes");
  const int ng = mk.ng, id = threadIdx.x, todo_n = 8 * mk.tiles;
  if (!id) { U_ for (int i = 0; i < KS; i++) { mbarrier_init(full + i, 1); mbarrier_init(empty + i, 8); } asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
  __syncthreads();
  if (id >= 256) {
    if (id > 256) return;
    int n = 0; auto open = [&]() -> Stage2& { const int i = n % KS; if (n >= KS) mbarrier_wait_parity(empty + i, (n / KS - 1) & 1); return st[i]; };
    for (;;) {
      const int piece = atomicAdd(mk.Count, 1); if (piece >= todo_n) break;
      const int hq = mk.Order[piece], h = kv * 8 + hq / mk.tiles;
      for (int s = 0; s < ng; s++) {
        const uint4 u = *(const uint4*)(mk.Any + ((i64)hq * ng + s) * 4); uint64_t lo = (uint64_t)u.y << 32 | u.x, hi = (uint64_t)u.w << 32 | u.z; const int c = __popcll(lo) + __popcll(hi); if (!c) continue;
        Stage2* x = &open(); uint64_t* b = full + n % KS; int m = 0; x->s = s; x->tile = hq; x->fresh = 1; expect_tx(b, 512); bulkcp(x->look, mk.Loose + ((i64)hq * ng + s) * 128, 512, b);       // also without pieces: the blocks count their groups
        for (int sl = 0; sl * 16 < c; sl++) {
          const uint4 v = tw.Union[((i64)hq * ng + s) * 8 + sl]; const u32 bits[4] = {v.x, v.y, v.z, v.w};
          for (int e = 0; e < 16 && sl * 16 + e < c; e++) {
            int g; if (lo) { g = __ffsll(lo) - 1; lo &= lo - 1; } else { g = 63 + __ffsll(hi); hi &= hi - 1; }
            const int ew = e >> 2; u32 p = (ew == 0 ? bits[0] : ew == 1 ? bits[1] : ew == 2 ? bits[2] : bits[3]) >> (e % 4 * 8) & 255; if (!p) continue;
            if (m + __popc(p) > 32) { x->count = m; for (; m < 32; m++) x->place[m] = -1; mbarrier_arrive(b); n++; x = &open(); b = full + n % KS; m = 0; x->s = s; x->tile = hq; x->fresh = 0; }
            for (; p; p &= p - 1, m++) { const int k = __ffs(p) - 1, at = (s * 128 + g) * 32 + k * 4; x->place[m] = g * 8 + k; expect_tx(b, 512 + 16); tma_load_2d(x->K + m * 512, &Kmap, b, 0, kv * a.Tn + at); bulkcp(x->Z + m * 4, a.Size + (i64)h * a.Vn + at, 16, b); }
          }
        }
        x->count = m; for (; m < 32; m++) x->place[m] = -1; mbarrier_arrive(b); n++;
      }
    }
    Stage2& x = open(); x.tile = -1; mbarrier_arrive(full + n % KS); return;
  }
  // rows: 16 parts of the warp's four blocks; lanes hold part tr of block t / 16 + 2 y and two of every 8 keys (two pieces: q / 2)
  const int w = id / 32, t = id % 32, tr = t / 4, q = t % 4, part = tr % 4, m8 = t % 8, mt = t / 8, mine = w * 16 + tr, side = t >> 4; const u32 half = 65535u << (t & 16); int last = -1, at[4] = {0, 0, 0, 0}, ch[4][2]; spot += w * 128;
  u32 A[4][4], look[4][4]; float f[2], Z[2], ld[2]; int blk0 = 0; bool live[4] = {false, false, false, false}; U_ for (int b = 0; b < 4; b++) U_ for (int k = 0; k < 4; k++) look[b][k] = 0;
  for (int n = 0;; n++) {
    const Stage2& x = st[n % KS]; mbarrier_wait_parity(full + n % KS, (n / KS) & 1); const int tile = x.tile; if (tile < 0) break;
    if (tile != last) {
      last = tile; const int hh = tile / mk.tiles, h = kv * 8 + hh, r = tile % mk.tiles * 128 + mine; const i64 row = (i64)h * mb + r; rows16(A, B, row, q); blk0 = hh * a.nb + tile % mk.tiles * 32 + w * 4;
      U_ for (int y = 0; y < 2; y++) { const int R = r + 8 * y; const bool on = R < 4 * a.nb; f[y] = Sb[row + 8 * y] * LOG * a.Sk[kv]; Z[y] = on ? l.RU[(i64)hh * 4 * a.nb + R] : 0; ld[y] = ThrD[h] - (on ? Gate[(i64)h * 4 * a.nb + R] : 0); }
      U_ for (int b = 0; b < 4; b++) { live[b] = tile % mk.tiles * 32 + w * 4 + b < a.nb; at[b] = 0; U_ for (int k = 0; k < 4; k++) look[b][k] = 0; }
    }
    if (MODE == 1) { __syncwarp(); if (!t) mbarrier_arrive(empty + n % KS); continue; }
    if (x.fresh) U_ for (int b = 0; b < 4; b++) {
      U_ for (int k = 0; k < 4; k++) { at[b] += __popc(look[b][k]); look[b][k] = live[b] ? x.look[w * 4 + b][k] : 0u; }
      const int* c = l.GChunk + (i64)(blk0 + b) * l.gwide + at[b] / CG; ch[b][0] = live[b] ? c[0] : 0; ch[b][1] = live[b] ? c[1] : 0;       // gwide has room for one more
    }
    // lane t: place t. Which parts of the four blocks have listed the piece, and where the group stands in their lists
    const int pl = x.place[t]; u32 want = 0;
    if (pl >= 0) { const int g = pl >> 3, gk = g >> 5; U_ for (int b = 0; b < 4; b++) {
      const u32 v = gk == 0 ? look[b][0] : gk == 1 ? look[b][1] : gk == 2 ? look[b][2] : look[b][3];
      if (v >> (g & 31) & 1) { int k = at[b] + __popc(v & ((1u << (g & 31)) - 1)); if (gk > 0) k += __popc(look[b][0]); if (gk > 1) k += __popc(look[b][1]); if (gk > 2) k += __popc(look[b][2]);
        const int c = k / CG == at[b] / CG ? ch[b][0] : ch[b][1]; if (c < l.groom) { const int o = c * CG + k % CG; spot[b * 32 + t] = o; const u32 z = tw.Hint[o] >> (pl & 7) & 0x01010101u; want |= ((z | z >> 7 | z >> 14 | z >> 21) & 15) << (4 * b); } }
    } }
    __syncwarp(); u32 has[4], own[2] = {0, 0}, all = 0;             // over the 32 places: some part of block b; my own part
    U_ for (int b = 0; b < 4; b++) { has[b] = 0; U_ for (int p = 0; p < 4; p++) { const u32 z = __ballot_sync(~0u, want >> (4 * b + p) & 1); has[b] |= z; if (p == part && (b & 1) == side) { if (b < 2) own[0] = z; else own[1] = z; } } all |= has[b]; }
    const u32 mine_[2] = {side ? has[1] : has[0], side ? has[3] : has[2]};
    int cur = -1, seat = 0; bool hit[2] = {false, false}; u32 bits[2] = {0, 0}; float rest[2] = {0, 0};
    auto flush = [&]() { U_ for (int y = 0; y < 2; y++) if (hit[y]) {
      u32 on = bits[y]; float r = rest[y]; U_ for (int k = 1; k < 4; k *= 2) { on |= __shfl_xor_sync(half, on, k); r += __shfl_xor_sync(half, r, k); }
      if (!q) { const i64 o = spot[(side + 2 * y) * 32 + (y ? seat >> 8 : seat & 255)]; ((u32*)(mk.Taken + o))[part] = on; tw.Rest[o * 4 + part] = __float2half_rn(r > 1e-30f ? lg2(r) : -INFINITY); }
      hit[y] = false; bits[y] = 0; rest[y] = 0;
    } };
    for (int j = 0; j < 16; j += 2) {
      if (!(all >> (2 * j) & 15)) continue; int S[2][4]; U_ for (int c = 0; c < 2; c++) U_ for (int i = 0; i < 4; i++) S[c][i] = 0;
      U_ for (int c = 0; c < 4; c++) {
        u32 b[4]; ldmatrix_x4(b[0], b[1], b[2], b[3], x.K + ((j + (mt >> 1)) * 8 + m8) * 128 + ((c * 2 + (mt & 1)) ^ m8) * 16);
        mma_s8_m16n8k32(S[0][0], S[0][1], S[0][2], S[0][3], A[c][0], A[c][1], A[c][2], A[c][3], b[0], b[1]);
        mma_s8_m16n8k32(S[1][0], S[1][1], S[1][2], S[1][3], A[c][0], A[c][1], A[c][2], A[c][3], b[2], b[3]);
      }
      if (MODE == 2) { int c = 0; U_ for (int k = 0; k < 2; k++) U_ for (int i = 0; i < 4; i++) c ^= S[k][i]; if (c == 0x12345678) l.Next[0] = 1; continue; }
      U_ for (int i = 0; i < 4; i++) {
        const int pp = 2 * j + i; if (!(all >> pp & 1)) continue; const int z = x.place[pp], g = z >> 3; if (g != cur) { flush(); cur = g; }
        U_ for (int y = 0; y < 2; y++) if (mine_[y] >> pp & 1) {
          hit[y] = true; seat = y ? (seat & 255) | pp << 8 : (seat & ~255) | pp;
          if ((q >> 1) == (i & 1) && (own[y] >> pp & 1)) U_ for (int k = 0; k < 2; k++) { const float v = fmaf((float)S[i >> 1][2 * y + k], f[y], -Z[y]); const bool pick = wants(v + x.Z[pp * 4 + (q & 1) * 2 + k], ld[y]); bits[y] |= (u32)pick << ((z & 7) * 4 + (q & 1) * 2 + k); rest[y] += pick ? 0.f : ex2(v); }
        }
      }
    }
    flush(); __syncwarp(); if (!t) mbarrier_arrive(empty + n % KS);
  }
}
extern "C" __global__ __launch_bounds__(288, 1) void pick2(const __grid_constant__ Tables a, const __grid_constant__ Lists4 l, const __grid_constant__ Marks mk, const __grid_constant__ Two tw, const __grid_constant__ CUtensorMap Kmap, const int8_t* __restrict__ B, const float* __restrict__ Sb, const float* __restrict__ Gate, const float* __restrict__ ThrD, int kv, int mb) { pick2_run<0>(a, l, mk, tw, Kmap, B, Sb, Gate, ThrD, kv, mb); }
extern "C" __global__ __launch_bounds__(288, 1) void pick21(const __grid_constant__ Tables a, const __grid_constant__ Lists4 l, const __grid_constant__ Marks mk, const __grid_constant__ Two tw, const __grid_constant__ CUtensorMap Kmap, const int8_t* __restrict__ B, const float* __restrict__ Sb, const float* __restrict__ Gate, const float* __restrict__ ThrD, int kv, int mb) { pick2_run<1>(a, l, mk, tw, Kmap, B, Sb, Gate, ThrD, kv, mb); }
extern "C" __global__ __launch_bounds__(288, 1) void pick22(const __grid_constant__ Tables a, const __grid_constant__ Lists4 l, const __grid_constant__ Marks mk, const __grid_constant__ Two tw, const __grid_constant__ CUtensorMap Kmap, const int8_t* __restrict__ B, const float* __restrict__ Sb, const float* __restrict__ Gate, const float* __restrict__ ThrD, int kv, int mb) { pick2_run<2>(a, l, mk, tw, Kmap, B, Sb, Gate, ThrD, kv, mb); }
// The leftover weights of both stages together, and the keys taken, for each block sorted by which parts take them (parts.h). A thread: one group.
extern "C" __global__ __launch_bounds__(CG, 6) void pack2(const __grid_constant__ Lists4 l, const __grid_constant__ Marks mk, const __grid_constant__ Two tw) {
  __shared__ u32 cnt[4][8]; __shared__ int base[16], first; const i64 blk = blockIdx.x; const int id = threadIdx.x, w = id / 32, t = id % 32, gs = l.GCount[blk]; if (id < 16) base[id] = 0; __syncthreads();
  auto kinds = [](const uint4& v, u32 b[16]) { b[0] = 0; U_ for (int k = 1; k < 16; k++) b[k] = (k & 1 ? v.x : ~v.x) & (k & 2 ? v.y : ~v.y) & (k & 4 ? v.z : ~v.z) & (k & 8 ? v.w : ~v.w); };
  auto place = [&](int s) { return (i64)l.GChunk[blk * l.gwide + s / CG] * CG + id; };
  u32 have[8]; U_ for (int k = 0; k < 8; k++) have[k] = 0;           // two counts to a word: kinds 2 k and 2 k + 1
  for (int s = 0; s + id < gs; s += CG) {
    const i64 o = place(s); const bool some = tw.Hint[o] != 0; const __half2* left = tw.Left + o * 4; float r[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
    if (some) { u32 b[16]; kinds(mk.Taken[o], b); U_ for (int k = 0; k < 8; k++) have[k] += __popc(b[2 * k]) | __popc(b[2 * k + 1]) << 16; U_ for (int p = 0; p < 4; p++) r[p] = __half2float(tw.Rest[o * 4 + p]); }
    U_ for (int p = 0; p < 4; p++) { const float2 e = __half22float2(left[p]); const float m = fmaxf(e.x, r[p]); l.GRest[o * 4 + p] = __float2half_rn(m > -200.f ? m + lg2(1.f + ex2(fminf(e.x, r[p]) - m)) - e.y : -INFINITY); }
  }
  U_ for (int k = 0; k < 8; k++) { u32 c0 = have[k] & 65535, c1 = have[k] >> 16; U_ for (int e = 1; e < 32; e *= 2) { c0 += __shfl_xor_sync(~0u, c0, e); c1 += __shfl_xor_sync(~0u, c1, e); } if (!t) { if (c0) atomicAdd(base + 2 * k, (int)c0); if (c1) atomicAdd(base + 2 * k + 1, (int)c1); } }
  __syncthreads();
  if (!id) {
    int sum = 0; U_ for (int k = 1; k < 16; k++) { const int c = base[k]; base[k] = sum; sum += (c + 63) / 64 * 64; }
    const int chunks = (sum + CK - 1) / CK; first = chunks ? atomicAdd(l.Next, chunks) : 0; if (first + chunks <= l.room) { for (int i = 0; i < chunks; i++) l.KChunk[blk * l.wide + i] = first + i; } else { sum = 0; first = -1; } l.KCount[blk] = sum;
  }
  __syncthreads(); if (first < 0) return; int* out = l.KList + (i64)first * CK; int to[16]; U_ for (int k = 1; k < 16; k++) to[k] = base[k];
  for (int s = 0; s < gs; s += CG) {
    u32 b[16]; uint4 v = make_uint4(0, 0, 0, 0); int g = 0; if (s + id < gs) { const i64 o = place(s); if (tw.Hint[o]) { v = mk.Taken[o]; g = (l.GList[o] & 0xffffff) * 32; } } kinds(v, b); u32 up[8];
    U_ for (int k = 0; k < 8; k++) { u32 c = __popc(b[2 * k]) | __popc(b[2 * k + 1]) << 16; U_ for (int e = 1; e < 32; e *= 2) { const u32 z = __shfl_up_sync(~0u, c, e); if (t >= e) c += z; } up[k] = c; if (t == 31) cnt[w][k] = c; }
    __syncthreads();
    U_ for (int k = 0; k < 8; k++) {
      u32 before = up[k], all = 0; U_ for (int x = 0; x < 4; x++) { const u32 c = cnt[x][k]; if (x < w) before += c; all += c; }
      U_ for (int j = 0; j < 2; j++) if (2 * k + j) { const int K = 2 * k + j; int p = to[K] + (int)(before >> (16 * j) & 65535); to[K] += (int)(all >> (16 * j) & 65535); for (u32 m = b[K]; m; m &= m - 1) out[--p] = g + __ffs(m) - 1 | K << 24; }
    }
    __syncthreads();
  }
  if (id < 16 && id) { int p = 0; U_ for (int k = 1; k < 16; k++) if (k == id) p = to[k]; if (p & 63) for (int i = p; i < (p + 63) / 64 * 64; i++) out[i] = -(p & 63); }
}
// Mean keys of the pieces of 4, half their spread (the 16 numbers y R by which the keys are sorted, R [8, 128, 16]), and for each head log2 |v F| (root mean square) + that. One warp: one piece.
extern "C" __global__ __launch_bounds__(256) void pieces2(const __grid_constant__ Tables a, const float* __restrict__ R, int8_t* __restrict__ P, float* __restrict__ PT, float* __restrict__ Bi) {
  const int n = a.Vn / 4, tiles = (n + 127) / 128, kv = blockIdx.x / tiles, b = blockIdx.x % tiles, id = threadIdx.x, w = id / 32, t = id % 32; const float* r = R + (i64)kv * 128 * 16 + t * 64;
  float D[4][16]; U_ for (int e = 0; e < 4; e++) U_ for (int i = 0; i < 4; i++) { const float4 v = *(const float4*)(r + e * 16 + i * 4); D[e][4 * i] = v.x; D[e][4 * i + 1] = v.y; D[e][4 * i + 2] = v.z; D[e][4 * i + 3] = v.w; }
  for (int i = w; i < 128; i += 8) {
    const i64 p = b * 128 + i; if (p >= n) break; const u32* k = (const u32*)(a.K + ((i64)kv * a.Tn + p * 4) * 128) + t; float x[4][4], m[4] = {0, 0, 0, 0};
    U_ for (int j = 0; j < 4; j++) { const u32 v = k[j * 32]; U_ for (int e = 0; e < 4; e++) { x[j][e] = (float)(int8_t)(v >> (8 * e)); m[e] += x[j][e] * .25f; } }
    u32 o = 0; U_ for (int e = 0; e < 4; e++) o |= (u32)(__float2int_rn(m[e]) & 255) << (8 * e); ((u32*)(P + ((i64)kv * n + p) * 128))[t] = o; float var = 0;
    U_ for (int j = 0; j < 4; j++) {                     // 16 sums over the 32 lanes: halve and swap, at the end each lane holds half of one
      float y[16]; U_ for (int c = 0; c < 16; c++) { y[c] = 0; U_ for (int e = 0; e < 4; e++) y[c] = fmaf(x[j][e] - m[e], D[e][c], y[c]); }
      U_ for (int s = 8; s; s /= 2) { const bool up = t & s; U_ for (int c = 0; c < s; c++) y[c] = (up ? y[c + s] : y[c]) + __shfl_xor_sync(~0u, up ? y[c] : y[c + s], s); }
      const float z = y[0] + __shfl_xor_sync(~0u, y[0], 16); var += z * z;
    }
    U_ for (int s = 1; s < 16; s *= 2) var += __shfl_xor_sync(~0u, var, s);
    const float bi = .5f * LOG2E * fminf(var * .25f * a.Sk[kv] * a.Sk[kv], 4.f); if (!t) Bi[(i64)kv * n + p] = bi;
    if (t < 8) { const float* z = a.Size + (i64)(kv * 8 + t) * a.Vn + p * 4; float y = 0; U_ for (int j = 0; j < 4; j++) y += ex2(2.f * z[j]); PT[(i64)(kv * 8 + t) * n + p] = .5f * lg2(y * .25f) + bi; }
  }
}

// ==== B: single keys in one stage, written so that a warp always has independent instructions in flight. For the short rule (a part reads its block's whole list). ==============
// Measured before: a copy started by one thread costs about 150 cycles of that thread, and handling groups one after the other costs a warp about 600 cycles of waiting for each.
struct StageB { uint8_t K[TILE]; float Z[128]; u32 look[32][4]; int G[4]; int s, tile, fresh, pad; uint8_t fill[992]; };        // 18,432 bytes; look only in the first slot of an s
// MODE 0 all, 1 only fetching, 2 fetching and multiplying (for timing). GS: groups that are multiplied or skipped together
template <int MODE, int GS> DEV void keysb_run(const Tables& a, const Lists4& l, const Marks& mk, const CUtensorMap& Kmap, const int8_t* B, const float* Sb, const float* Gate, const float* ThrD, int kv, int mb) {
  extern __shared__ __align__(1024) uint8_t sm[]; StageB* st = (StageB*)sm; uint64_t* full = (uint64_t*)(sm + KS * sizeof(StageB)); uint64_t* empty = full + KS; static_assert(sizeof(StageB) == 18432, "whole kilobytes");
  const int ng = mk.ng, id = threadIdx.x, todo_n = 8 * mk.tiles;
  if (!id) { U_ for (int i = 0; i < KS; i++) { mbarrier_init(full + i, 1); mbarrier_init(empty + i, 8); } asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
  __syncthreads();
  if (id >= 256) {
    if (id > 256) return;
    int n = 0; auto open = [&]() -> StageB& { const int i = n % KS; if (n >= KS) mbarrier_wait_parity(empty + i, (n / KS - 1) & 1); return st[i]; };
    for (;;) {
      const int piece = atomicAdd(mk.Count, 1); if (piece >= todo_n) break;
      const int hq = mk.Order[piece], h = kv * 8 + hq / mk.tiles;
      for (int s = 0; s < ng; s++) {
        const uint4 u = *(const uint4*)(mk.Any + ((i64)hq * ng + s) * 4); uint64_t lo = (uint64_t)u.y << 32 | u.x, hi = (uint64_t)u.w << 32 | u.z; const int c = __popcll(lo) + __popcll(hi);
        for (int sl = 0; sl * 4 < c; sl++) {
          StageB& x = open(); uint64_t* b = full + n % KS; const int m = min(c - sl * 4, 4); x.s = s; x.tile = hq; x.fresh = !sl; expect_tx(b, m * (4096 + 128) + (sl ? 0 : 512));
          U_ for (int e = 0; e < 4; e++) {
            int g = -1; if (e < m) { if (lo) { g = __ffsll(lo) - 1; lo &= lo - 1; } else { g = 63 + __ffsll(hi); hi &= hi - 1; } }
            x.G[e] = g; if (g >= 0) { const int at = (s * 128 + g) * 32; tma_load_2d(x.K + e * 4096, &Kmap, b, 0, kv * a.Tn + at); bulkcp(x.Z + e * 32, a.Size + (i64)h * a.Vn + at, 128, b); }
          }
          if (!sl) bulkcp(x.look, mk.Loose + ((i64)hq * ng + s) * 128, 512, b);
          mbarrier_arrive(b); n++;
        }
      }
    }
    StageB& x = open(); x.tile = -1; mbarrier_arrive(full + n % KS); return;
  }
  // lanes: q = two of every 8 keys (at the end: the group q of the slot), part = which of a block's four parts, y and t / 16: which of the warp's four blocks
  const int w = id / 32, t = id % 32, tr = t / 4, q = t % 4, part = tr % 4, c16 = t & 15, m8 = t % 8, mt = t / 8, mine = w * 16 + tr, lead = t & 16; const u32 half = 65535u << lead; int last = -1, gc[2] = {0, 0}, gnow[2] = {0, 0}, ghave[2] = {0, 0};
  u32 A[4][4], look[2][4]; float f[2], Z[2], ld[2]; i64 blk[2] = {0, 0}; bool live[2] = {false, false};
  auto done = [&]() { if (last >= 0 && !c16) U_ for (int y = 0; y < 2; y++) if (live[y]) l.GCount[blk[y]] = min(gc[y], ghave[y] * CG); };
  for (int n = 0;; n++) {
    const StageB& x = st[n % KS]; mbarrier_wait_parity(full + n % KS, (n / KS) & 1); const int tile = x.tile; if (tile < 0) break;
    if (MODE == 1) { __syncwarp(); if (!t) mbarrier_arrive(empty + n % KS); continue; }
    if (tile != last) {                                  // other queries
      done(); last = tile; const int hh = tile / mk.tiles, h = kv * 8 + hh, r = tile % mk.tiles * 128 + mine; const i64 row = (i64)h * mb + r; rows16(A, B, row, q);
      U_ for (int y = 0; y < 2; y++) { const int R = r + 8 * y; live[y] = R < 4 * a.nb; blk[y] = (i64)hh * a.nb + R / 4; f[y] = Sb[row + 8 * y] * LOG * a.Sk[kv]; Z[y] = live[y] ? l.RU[(i64)hh * 4 * a.nb + R] : 0; ld[y] = ThrD[h] - (live[y] ? Gate[(i64)h * 4 * a.nb + R] : 0); gc[y] = gnow[y] = ghave[y] = 0; }
    }
    if (x.fresh) U_ for (int y = 0; y < 2; y++) U_ for (int k = 0; k < 4; k++) look[y][k] = live[y] ? x.look[(mine + 8 * y) / 4][k] : 0u;
    int G[4]; u32 lk[2] = {0, 0}; U_ for (int e = 0; e < 4; e++) { const int g = G[e] = x.G[e]; if (g >= 0) U_ for (int y = 0; y < 2; y++) { const int k = g >> 5; const u32 v = k == 0 ? look[y][0] : k == 1 ? look[y][1] : k == 2 ? look[y][2] : look[y][3]; lk[y] |= (v >> (g & 31) & 1) << e; } }
    u32 any = lk[0] | lk[1]; any |= __shfl_xor_sync(~0u, any, 16); const int s = x.s; if (!any) { __syncwarp(); if (!t) mbarrier_arrive(empty + n % KS); continue; }
    int sum[2][4]; float rest[2][4]; u32 on[2][4]; U_ for (int y = 0; y < 2; y++) U_ for (int e = 0; e < 4; e++) { sum[y][e] = 0; rest[y][e] = 0; on[y][e] = 0; }
    U_ for (int e0 = 0; e0 < 4; e0 += GS) if (any >> e0 & ((1 << GS) - 1)) {
      int S[4 * GS][4]; U_ for (int j = 0; j < 4 * GS; j++) U_ for (int i = 0; i < 4; i++) S[j][i] = 0;
      U_ for (int c = 0; c < 4; c++) U_ for (int j = 0; j < 4 * GS; j += 2) {
        u32 b[4]; ldmatrix_x4(b[0], b[1], b[2], b[3], x.K + ((e0 * 4 + j + (mt >> 1)) * 8 + m8) * 128 + ((c * 2 + (mt & 1)) ^ m8) * 16);
        mma_s8_m16n8k32(S[j][0], S[j][1], S[j][2], S[j][3], A[c][0], A[c][1], A[c][2], A[c][3], b[0], b[1]);
        mma_s8_m16n8k32(S[j + 1][0], S[j + 1][1], S[j + 1][2], S[j + 1][3], A[c][0], A[c][1], A[c][2], A[c][3], b[2], b[3]);
      }
      if (MODE == 2) { int c = 0; U_ for (int j = 0; j < 4 * GS; j++) U_ for (int i = 0; i < 4; i++) c ^= S[j][i]; if (c == 0x12345678) l.Next[0] = 1; }
      else { float val[4 * GS][4]; U_ for (int j = 0; j < 4 * GS; j++) { const int e = e0 + j / 4; const float2 z = *(const float2*)(x.Z + (e0 * 4 + j) * 8 + 2 * q);
        U_ for (int y = 0; y < 2; y++) U_ for (int i = 0; i < 2; i++) {      // int + 0x4B400000 read as float is 12582912 + the number: no slow conversion. Subtract at once (exact): folded into Z it lost bits and moved keys over the threshold
          const int c = S[j][2 * y + i]; const float v = fmaf(__int_as_float(c + 0x4B400000) - 12582912.f, f[y], -Z[y]); const bool pick = wants(v + (i ? z.y : z.x), ld[y]);
          sum[y][e] += c; val[j][2 * y + i] = v; if (pick) on[y][e] |= 1u << (j % 4 * 8 + 2 * q + i);
        } }
        U_ for (int y = 0; y < 2; y++) U_ for (int e = e0; e < e0 + GS; e++) { on[y][e] |= __shfl_xor_sync(~0u, on[y][e], 4); on[y][e] |= __shfl_xor_sync(~0u, on[y][e], 8); }      // the picks of the block's four parts together, before the rests
        U_ for (int j = 0; j < 4 * GS; j++) U_ for (int y = 0; y < 2; y++) U_ for (int i = 0; i < 2; i++) if (!(on[y][e0 + j / 4] >> (j % 4 * 8 + 2 * q + i) & 1)) rest[y][e0 + j / 4] += ex2(val[j][2 * y + i]); }
    }
    if (MODE == 2) { __syncwarp(); if (!t) mbarrier_arrive(empty + n % KS); continue; }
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
    __syncwarp(); if (!t) mbarrier_arrive(empty + n % KS);
  }
  if (MODE == 0) done();
}
#define KEYSB(NAME, MODE, GS) extern "C" __global__ __launch_bounds__(288, 1) void NAME(const __grid_constant__ Tables a, const __grid_constant__ Lists4 l, const __grid_constant__ Marks mk, const __grid_constant__ CUtensorMap Kmap, const int8_t* __restrict__ B, const float* __restrict__ Sb, const float* __restrict__ Gate, const float* __restrict__ ThrD, int kv, int mb) { keysb_run<MODE, GS>(a, l, mk, Kmap, B, Sb, Gate, ThrD, kv, mb); }
KEYSB(keysb4, 0, 4) KEYSB(keysb2, 0, 2) KEYSB(keysb1, 0, 1) KEYSB(keysb_fetch, 1, 4) KEYSB(keysb_mult, 2, 4)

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

// ==== B: long_: the sound and text queries (blocks nb .. n - 1 of Perm) against all T keys, for all 64 heads, in pieces of 32 queries x 8 heads x a range of keys ====
struct Long { float *M, *L; u32* O; int* Count; int groups, ranges, per; };      // M, L [8 kv, groups, ranges, 8 hh, 32]; O the same with 4 x 16 pairs of half numbers; groups of 32 rows of Perm, `per` tiles of 64 keys to a range
extern "C" __global__ __launch_bounds__(256, 1) void long_(const __grid_constant__ Tables a, const __grid_constant__ Long g, const __grid_constant__ CUtensorMap Kmap, const __grid_constant__ CUtensorMap Vmap, const int8_t* __restrict__ Q, const float* __restrict__ Sq, const int* __restrict__ Perm) {
  constexpr int ST = 4; extern __shared__ __align__(1024) uint8_t sm[]; uint64_t* full = (uint64_t*)(sm + ST * 16384); uint64_t* empty = full + ST; float* zs = (float*)(empty + ST); int* job = (int*)(zs + 64); uint8_t* qs = (uint8_t*)zs + 1024 - 64;
  const int tid = threadIdx.x, hh = tid >> 5, lane = tid & 31, rl = lane >> 2, t4 = lane & 3, k_sub_row = ((lane >> 4) << 3) | (lane & 7), k_col_bit = (lane >> 3) & 1, tiles = (a.T + 63) / 64, pieces = 8 * g.groups * g.ranges;
  if (!tid) { U_ for (int i = 0; i < ST; i++) { mbarrier_init(full + i, 1); mbarrier_init(empty + i, 8); } asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
  if (tid < 64) zs[tid] = (tiles - 1) * 64 + tid < a.T ? 0.f : -1e9f;
  int n = 0;                                             // tiles used so far, over all pieces
  for (;;) {
    __syncthreads(); if (!tid) job[0] = atomicAdd(g.Count, 1); __syncthreads();
    const int piece = job[0]; if (piece >= pieces) return;
    const int kv = piece / (g.groups * g.ranges), gr = piece / g.ranges % g.groups, ra = piece % g.ranges, h = kv * 8 + hh, s0 = ra * g.per, s1 = min(tiles, s0 + g.per); const int* perm = Perm + ((i64)h * a.n + a.nb) * 128 + gr * 32; const int8_t* Qh = Q + (i64)h * a.Tn * 128; const float* Sh = Sq + (i64)h * a.Tn;
    u32 QA[4][4], QB[4][4]; uint8_t* mine = qs + hh * 4096;
    U_ for (int it = 0; it < 8; ++it) { const int i = it * 32 + lane, row = i >> 3, p = perm[row]; *(uint4*)(mine + row * 128 + ((i & 7) ^ (row & 7)) * 16) = p < 0 ? make_uint4(0, 0, 0, 0) : *(const uint4*)(Qh + (i64)p * 128 + (i & 7) * 16); }
    __syncwarp();
    U_ for (int kk = 0; kk < 4; ++kk) { const int lr = lane & 15, lb = lr + 16; ldmatrix_x4(QA[kk][0], QA[kk][1], QA[kk][2], QA[kk][3], mine + lr * 128 + ((kk * 2 + (lane >> 4)) ^ (lr & 7)) * 16); ldmatrix_x4(QB[kk][0], QB[kk][1], QB[kk][2], QB[kk][3], mine + lb * 128 + ((kk * 2 + (lane >> 4)) ^ (lb & 7)) * 16); }
    float qsc[4]; U_ for (int r = 0; r < 4; ++r) { const int p = perm[rl + r * 8]; qsc[r] = p < 0 ? 0.f : Sh[p] * LOG; }
    const float sink = a.Sink[h] * LOG2E, one = ra ? 0.f : 1.f; float mA0 = sink, mA1 = sink, mB0 = sink, mB1 = sink, lA0 = one, lA1 = one, lB0 = one, lB1 = one; u32 OA[16][2], OB[16][2]; U_ for (int d = 0; d < 16; ++d) OA[d][0] = OA[d][1] = OB[d][0] = OB[d][1] = 0u;
    auto load = [&](int s, int m) {                      // one lane; tile s of the keys into the slot of the m-th tile
      const int i = m % ST; if (m >= ST) mbarrier_wait_parity(empty + i, (m / ST - 1) & 1);
      mbarrier_arrive_expect_tx(full + i, 16384); const int y = kv * a.Tn + s * 64; tma_load_2d(sm + i * 16384, &Kmap, full + i, 0, y); tma_load_2d(sm + i * 16384 + 8192, &Vmap, full + i, 0, y);
    };
    if (!tid) for (int s = s0; s < min(s1, s0 + ST - 1); s++) load(s, n + s - s0);
    for (int s = s0; s < s1; ++s, ++n) {
      if (!tid && s > s0 && s + ST - 2 < s1) load(s + ST - 2, n + ST - 2);
      const int i = n % ST; mbarrier_wait_parity(full + i, (n / ST) & 1); const uint8_t* p = sm + i * 16384;
      if (s < a.T / 64) run_nat(QA, QB, OA, OB, qsc, mA0, mA1, lA0, lA1, mB0, mB1, lB0, lB1, p, p + 8192, a.Sk[kv], k_sub_row, k_col_bit);
      else run_bias(QA, QB, OA, OB, qsc, mA0, mA1, lA0, lA1, mB0, mB1, lB0, lB1, p, p + 8192, a.Sk[kv], zs, t4, k_sub_row, k_col_bit);
      __syncwarp(); if (!lane) mbarrier_arrive(empty + i);
    }
    const i64 at = ((i64)piece * 8 + hh) * 32;
    U_ for (int r = 0; r < 4; ++r) {
      const i64 o = at + rl + r * 8; if (!t4) { g.M[o] = r == 0 ? mA0 : r == 1 ? mA1 : r == 2 ? mB0 : mB1; g.L[o] = r == 0 ? lA0 : r == 1 ? lA1 : r == 2 ? lB0 : lB1; }
      U_ for (int d = 0; d < 16; ++d) g.O[o * 64 + t4 * 16 + d] = r < 2 ? OA[d][r] : OB[d][r - 2];       // values e and e + 2 with e = d / 2 * 16 + d % 2 + 4 * t4, as in near_
    }
  }
}
// The ranges of a row added up in their order, then what near_ does at its end. One warp: one row.
extern "C" __global__ __launch_bounds__(256) void long_end(const __grid_constant__ Tables a, const __grid_constant__ Long g, const int* __restrict__ Perm, const float* __restrict__ Gate, const float* __restrict__ Vs, const float* __restrict__ Mu, uint16_t* __restrict__ Out) {
  const int all = blockIdx.x * 8 + threadIdx.x / 32, t = threadIdx.x % 32, h = all / (g.groups * 32), row = all % (g.groups * 32), kv = h / 8; const int R = Perm[((i64)h * a.n + a.nb) * 128 + row]; if (R < 0) return;
  auto at = [&](int ra) { return ((((i64)kv * g.groups + row / 32) * g.ranges + ra) * 8 + h % 8) * 32 + row % 32; };
  float m = -1e30f, l = 0, x[4] = {0, 0, 0, 0}; for (int ra = 0; ra < g.ranges; ra++) m = fmaxf(m, g.M[at(ra)]);
  for (int ra = 0; ra < g.ranges; ra++) { const i64 o = at(ra); const float f = ex2(g.M[o] - m); const u32* p = g.O + o * 64 + (t & 3) * 16 + (t >> 2) * 2; const float2 v = __half22float2(*(const __half2*)p), u = __half22float2(*(const __half2*)(p + 1)); l += g.L[o] * f; x[0] += v.x * f; x[1] += u.x * f; x[2] += v.y * f; x[3] += u.y * f; }
  const float gate = 1.f / (1.f + __expf(-Gate[(i64)R * 64 + h])), inv = gate / l, near = gate * (1.f - ex2(a.Sink[h] * LOG2E - m) / l);
  U_ for (int i = 0; i < 4; i++) { const int e = t * 4 + i; u32 u = __float_as_uint(x[i] / P_FP8_SCALE * inv * Vs[kv * 128 + e] + near * Mu[kv * 128 + e]); u += 0x7fff + ((u >> 16) & 1); Out[((i64)R * 64 + h) * 128 + e] = u >> 16; }
}
