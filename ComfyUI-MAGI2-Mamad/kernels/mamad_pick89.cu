// Mamad-Attn for RTX 40: the kernels of mamad_pick.cu without TMA. Used: loose, whole, keysb1, pack4b, long_, long_end.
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

// ==== B: long_: the sound and text queries (blocks nb .. n - 1 of Perm) against all T keys, for all 64 heads, in pieces of 32 queries x 8 heads x a range of keys ====
struct Long { float *M, *L; u32* O; int* Count; int groups, ranges, per; };      // M, L [8 kv, groups, ranges, 8 hh, 32]; O the same with 4 x 16 pairs of half numbers; groups of 32 rows of Perm, `per` tiles of 64 keys to a range
extern "C" __global__ __launch_bounds__(256, 1) void long_(const __grid_constant__ Tables a, const __grid_constant__ Long g, const int8_t* __restrict__ Q, const float* __restrict__ Sq, const int* __restrict__ Perm) {
  constexpr int ST = 3; extern __shared__ __align__(1024) uint8_t sm[]; float* zs = (float*)(sm + ST * 16384); int* job = (int*)(zs + 64); uint8_t* qs = (uint8_t*)zs + 1024;
  const int tid = threadIdx.x, hh = tid >> 5, lane = tid & 31, rl = lane >> 2, t4 = lane & 3, k_sub_row = ((lane >> 4) << 3) | (lane & 7), k_col_bit = (lane >> 3) & 1, tiles = (a.T + 63) / 64, pieces = 8 * g.groups * g.ranges;
  if (tid < 64) zs[tid] = (tiles - 1) * 64 + tid < a.T ? 0.f : -1e9f;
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
    auto load = [&](int s) {
      if (s < s1) U_ for (int i = 0; i < 2; i++) { const int j = tid + i * 256, row = j >> 3, to = (row * 8 + ((j ^ row) & 7)) * 16; const i64 from = ((i64)kv * a.Tn + s * 64) * 128 + j * 16; uint8_t* p = sm + s % ST * 16384 + to; cp16(p, a.K + from); cp16(p + 8192, a.V + from); }
      commit();
    };
    load(s0); load(s0 + 1);
    for (int s = s0; s < s1; ++s) {
      waitg<1>(); __syncthreads(); const uint8_t* p = sm + s % ST * 16384;
      if (s < a.T / 64) run_nat(QA, QB, OA, OB, qsc, mA0, mA1, lA0, lA1, mB0, mB1, lB0, lB1, p, p + 8192, a.Sk[kv], k_sub_row, k_col_bit);
      else run_bias(QA, QB, OA, OB, qsc, mA0, mA1, lA0, lA1, mB0, mB1, lB0, lB1, p, p + 8192, a.Sk[kv], zs, t4, k_sub_row, k_col_bit);
      __syncthreads(); load(s + 2);
    }
    waitg<0>();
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
