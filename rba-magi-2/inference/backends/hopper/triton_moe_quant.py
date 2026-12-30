# Copyright (c) 2026 SandAI. All Rights Reserved.
# Low-GPU Quantization & Fused Triton Grouped-GEMM MoE Kernels for MAGI-2 (v2 Zero-Bias Edition).

"""Fused FP8 (e4m3fn group-128: W8A8 on symmetric gate_up + W8A16 on asymmetric SwiGLU down) and
Zero-Bias FP16-Scale/Zero W4 (Asymmetric L2-Optimal + Mean-Unbiased INT4 group-64/128) MoE kernels
with fused `tl.atomic_add` scatter epilogues.
"""

from __future__ import annotations

import os
from typing import Optional

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
    HAS_TL_FP8 = hasattr(tl, "float8e4nv")
except Exception:
    HAS_TRITON = False
    HAS_TL_FP8 = False

FP8_DTYPE = torch.float8_e4m3fn
FP8_MAX = 448.0


def _can_use_fp8_tc(device: torch.device, env_key: str, default_on: str = "1") -> bool:
    if os.environ.get(env_key, default_on).strip().lower() in ("0", "false", "no", "off"):
        return False
    if not (HAS_TRITON and HAS_TL_FP8 and device.type == "cuda"):
        return False
    major, minor = torch.cuda.get_device_capability(device)
    return (major > 8) or (major == 8 and minor >= 9)


def _can_use_grouped_mm(device: torch.device) -> bool:
    """SM90 CUTLASS BF16 grouped GEMM with the packed 2-head W4 path (from 1.0265x 2G Champion)."""
    if os.environ.get("MAGI2_W4_GROUPED_MM", "1").strip().lower() in ("0", "false", "no", "off"):
        return False
    if not (HAS_TRITON and device.type == "cuda" and hasattr(torch, "_grouped_mm")):
        return False
    return torch.cuda.get_device_capability(device)[0] == 9


@torch.no_grad()
def quantize_fp8_per_row(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize 2D linear weight [Out, In] -> (w_fp8 [Out, In], scale [Out, 1] float32)."""
    wf = w.float()
    amax = wf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
    scale = amax / FP8_MAX
    q = (wf / scale).clamp(-FP8_MAX, FP8_MAX).to(FP8_DTYPE)
    return q.contiguous(), scale.to(torch.float32).contiguous()


def linear_fp8_per_row(x: torch.Tensor, w_fp8: torch.Tensor, w_scale: torch.Tensor) -> torch.Tensor:
    """High-fidelity W8A16 FP8 linear (eliminates 8192-channel single-amax activation quantization drift & color cast)."""
    orig_shape = x.shape
    x2d = x.reshape(-1, orig_shape[-1])
    N = w_fp8.shape[0]
    if x2d.shape[0] == 0:
        return x2d.new_empty((*orig_shape[:-1], N))
    w_deq = (w_fp8.float() * w_scale).to(x2d.dtype)
    return F.linear(x2d, w_deq).reshape(*orig_shape[:-1], N)


def dequant_fp8_per_row_bf16(w_fp8: torch.Tensor, w_scale: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    """Fused per-row FP8 -> BF16 dequantization into a preallocated destination."""
    if not (HAS_TRITON and w_fp8.is_cuda):
        out.copy_((w_fp8.float() * w_scale).to(out.dtype))
        return out
    N, K = w_fp8.shape
    block_k = 1024
    _dequant_fp8_row_bf16_kernel[(N, triton.cdiv(K, block_k))](
        w_fp8,
        w_scale,
        out,
        K=K,
        BLOCK_K=block_k,
        num_warps=4,
    )
    return out


@torch.no_grad()
def quantize_fp8_group128(w: torch.Tensor, chunk_experts: int = 128) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize 3D MoE weight [E, N, K] -> (w_fp8 [E, N, K], scale [E, N, K // 128] float32) in expert chunks."""
    E, N, K = w.shape
    if K % 128 != 0:
        raise ValueError(f"K={K} must be divisible by 128 for group-128 FP8")
    G = K // 128
    q_out = torch.empty((E, N, K), dtype=FP8_DTYPE, device=w.device)
    s_out = torch.empty((E, N, G), dtype=torch.float32, device=w.device)
    for st in range(0, E, chunk_experts):
        ed = min(E, st + chunk_experts)
        wc = w[st:ed].float().reshape(ed - st, N, G, 128)
        amax = wc.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
        sc = amax / FP8_MAX
        qc = (wc / sc).clamp(-FP8_MAX, FP8_MAX).to(FP8_DTYPE).reshape(ed - st, N, K)
        q_out[st:ed].copy_(qc)
        s_out[st:ed].copy_(sc.squeeze(-1))
    return q_out, s_out


@torch.no_grad()
def quantize_w4_asym(
    w: torch.Tensor,
    group_size: int = 128,
    chunk_experts: int = 64,
    out_device: Optional[torch.device] = None,
    pin_output: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Zero-Bias FP16-Scale/Zero Asymmetric L2-Optimal W4 Quantizer:
    `w [E, N, K] -> (q_pack [E, N, K//8] int32, scale [E, N, K//gs] fp16, zero [E, N, K//gs] fp16)`.

    Stores `scale` and `zero` in `torch.float16` (10-bit mantissa = 8x finer precision than BF16, 0 extra bytes!)
    and applies exact L2 Zero-Mean-Bias re-centering `z = mean(w - q * s)` so `E[w_deq - w] == 0` per group,
    eliminating SwiGLU `row_sum(hid) * z` DC/color-cast drift across 36 MoE layers x 16 Euler steps!
    """
    E, N, K = w.shape
    if group_size not in (64, 128) or K % group_size != 0:
        raise ValueError(f"K={K} must be divisible by group_size={group_size} in {{64, 128}}")
    G = K // group_size
    dst = out_device if out_device is not None else w.device
    pin = bool(pin_output and dst.type == "cpu" and torch.cuda.is_available())

    q_out = torch.empty((E, N, K // 8), dtype=torch.int32, device=dst, pin_memory=pin)
    s_out = torch.empty((E, N, G), dtype=torch.float16, device=dst, pin_memory=pin)
    z_out = torch.empty((E, N, G), dtype=torch.float16, device=dst, pin_memory=pin)

    work_dev = w.device
    shifts = torch.arange(0, 32, 4, device=work_dev, dtype=torch.int32).view(1, 1, 1, 8)
    alphas = (1.00, 0.96, 0.92, 0.88)

    for st in range(0, E, chunk_experts):
        ed = min(E, st + chunk_experts)
        cE = ed - st
        wg = w[st:ed].float().reshape(cE, N, G, group_size)
        w_min0 = wg.amin(dim=-1, keepdim=True)
        w_max0 = wg.amax(dim=-1, keepdim=True)
        mid = 0.5 * (w_min0 + w_max0)
        half_span = 0.5 * (w_max0 - w_min0)

        best_err = torch.full((cE, N, G, 1), float("inf"), dtype=torch.float32, device=work_dev)
        best_q = torch.zeros((cE, N, G, group_size), dtype=torch.int32, device=work_dev)
        best_s = torch.ones((cE, N, G, 1), dtype=torch.float32, device=work_dev)
        best_z = torch.zeros((cE, N, G, 1), dtype=torch.float32, device=work_dev)

        for alpha in alphas:
            z_init = mid - alpha * half_span
            hi_init = mid + alpha * half_span
            s_cand = (hi_init - z_init).clamp(min=1e-7) / 15.0
            sf = s_cand.to(torch.float16).float().clamp(min=1e-7)
            zf = z_init.to(torch.float16).float()
            # Step 1: initial integer grid assignment
            q_cand = torch.round((wg - zf) / sf).clamp(0.0, 15.0)
            # Step 2: exact L2 & Zero-Mean-Bias alternating projection in FP16-rounded zero space!
            zf = (wg - q_cand * sf).mean(dim=-1, keepdim=True).to(torch.float16).float()
            q_cand = torch.round((wg - zf) / sf).clamp(0.0, 15.0)
            zf = (wg - q_cand * sf).mean(dim=-1, keepdim=True).to(torch.float16).float()

            deq = q_cand * sf + zf
            err = (deq - wg).square().mean(dim=-1, keepdim=True)
            better = err < best_err
            best_err = torch.where(better, err, best_err)
            best_s = torch.where(better, sf, best_s)
            best_z = torch.where(better, zf, best_z)
            best_q = torch.where(better, q_cand.to(torch.int32), best_q)

        packed = (best_q.reshape(cE, N, K // 8, 8) << shifts).sum(dim=-1).to(torch.int32)
        q_out[st:ed].copy_(packed, non_blocking=pin)
        s_out[st:ed].copy_(best_s.squeeze(-1).to(torch.float16), non_blocking=pin)
        z_out[st:ed].copy_(best_z.squeeze(-1).to(torch.float16), non_blocking=pin)

    if pin:
        torch.cuda.synchronize()
    return q_out, s_out, z_out


@torch.no_grad()
def quantize_w4_asym_group64(
    w: torch.Tensor,
    chunk_experts: int = 64,
    out_device: Optional[torch.device] = None,
    pin_output: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return quantize_w4_asym(w, group_size=64, chunk_experts=chunk_experts, out_device=out_device, pin_output=pin_output)


def dequantize_fp8_group128_ref(w_fp8: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    E, N, K = w_fp8.shape
    wf = w_fp8.float().reshape(E, N, K // 128, 128)
    return (wf * scale.float().unsqueeze(-1)).reshape(E, N, K).to(torch.bfloat16)


def dequantize_w4_asym_ref(q_pack: torch.Tensor, scale: torch.Tensor, zero: torch.Tensor) -> torch.Tensor:
    E, N, K8 = q_pack.shape
    K = K8 * 8
    G = scale.shape[-1]
    gs = K // G
    shifts = torch.arange(0, 32, 4, device=q_pack.device, dtype=torch.int32).view(1, 1, 1, 8)
    q = ((q_pack.unsqueeze(-1) >> shifts) & 0xF).reshape(E, N, G, gs).float()
    deq = q * scale.float().unsqueeze(-1) + zero.float().unsqueeze(-1)
    return deq.reshape(E, N, K).to(torch.bfloat16)


# ---------------------------------------------------------------------------
# Triton Kernels: Grouped-GEMM FP8 & Zero-Bias W4 with Fused atomic_add Epilogue
# ---------------------------------------------------------------------------

if HAS_TRITON:

    @triton.jit
    def _find_expert_id(pid_m, tile_offsets_ptr, NUM_EXPERTS: tl.constexpr):
        e = 0
        for step in tl.static_range(10):
            bit = 1 << (9 - step)
            cand = e + bit
            if cand <= NUM_EXPERTS:
                v = tl.load(tile_offsets_ptr + cand)
                if v <= pid_m:
                    e = cand
        return e

    @triton.jit
    def _grouped_fp8_gate_up_swiglu_kernel(
        a_ptr,
        w_ptr,
        s_ptr,
        out_ptr,
        row_offsets_ptr,
        tile_offsets_ptr,
        expert_base,
        NUM_EXPERTS: tl.constexpr,
        F_DIM: tl.constexpr,
        K_DIM: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        USE_FP8_TC: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        tot_tiles = tl.load(tile_offsets_ptr + NUM_EXPERTS)
        if pid_m >= tot_tiles:
            return

        e_local = _find_expert_id(pid_m, tile_offsets_ptr, NUM_EXPERTS)
        row_start = tl.load(row_offsets_ptr + e_local) + (pid_m - tl.load(tile_offsets_ptr + e_local)) * BLOCK_M
        row_end = tl.load(row_offsets_ptr + e_local + 1)

        offs_m = row_start + tl.arange(0, BLOCK_M)
        mask_m = offs_m < row_end
        offs_n_gate = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_n_up = F_DIM + offs_n_gate

        e_glob = (expert_base + e_local).to(tl.int64)
        N2 = 2 * F_DIM
        G_K = K_DIM // 128

        w_exp_base = w_ptr + e_glob * N2 * K_DIM
        s_exp_base = s_ptr + e_glob * N2 * G_K

        acc_g = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        acc_u = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

        for k0 in range(0, K_DIM, BLOCK_K):
            offs_k = k0 + tl.arange(0, BLOCK_K)
            a_tile = tl.load(a_ptr + offs_m[:, None] * K_DIM + offs_k[None, :], mask=mask_m[:, None], other=0.0)

            g_idx = k0 // 128
            sg = tl.load(s_exp_base + offs_n_gate * G_K + g_idx)
            su = tl.load(s_exp_base + offs_n_up * G_K + g_idx)

            wg_fp8 = tl.load(w_exp_base + offs_n_gate[:, None] * K_DIM + offs_k[None, :])
            wu_fp8 = tl.load(w_exp_base + offs_n_up[:, None] * K_DIM + offs_k[None, :])

            if USE_FP8_TC:
                af = a_tile.to(tl.float32)
                sa = tl.maximum(tl.max(tl.abs(af), axis=1), 1e-12) / 448.0
                a_q = (af / sa[:, None]).to(tl.float8e4nv)
                acc_g += tl.dot(a_q, tl.trans(wg_fp8)) * (sa[:, None] * sg[None, :])
                acc_u += tl.dot(a_q, tl.trans(wu_fp8)) * (sa[:, None] * su[None, :])
            else:
                acc_g += tl.dot(a_tile, tl.trans(wg_fp8.to(tl.bfloat16))) * sg[None, :]
                acc_u += tl.dot(a_tile, tl.trans(wu_fp8.to(tl.bfloat16))) * su[None, :]

        gate = tl.minimum(acc_g, 7.0)
        up = tl.minimum(tl.maximum(acc_u, -7.0), 7.0)
        hid = gate * tl.sigmoid(1.702 * gate) * (up + 1.0)
        tl.store(
            out_ptr + offs_m[:, None] * F_DIM + offs_n_gate[None, :],
            hid.to(tl.bfloat16),
            mask=mask_m[:, None],
        )

    @triton.jit
    def _grouped_fp8_down_atomic_kernel(
        hid_ptr,
        w_ptr,
        s_ptr,
        prob_ptr,
        dst_idx_ptr,
        out_chunk_ptr,
        row_offsets_ptr,
        tile_offsets_ptr,
        expert_base,
        NUM_EXPERTS: tl.constexpr,
        D_DIM: tl.constexpr,
        F_DIM: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        USE_FP8_TC: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        tot_tiles = tl.load(tile_offsets_ptr + NUM_EXPERTS)
        if pid_m >= tot_tiles:
            return

        e_local = _find_expert_id(pid_m, tile_offsets_ptr, NUM_EXPERTS)
        row_start = tl.load(row_offsets_ptr + e_local) + (pid_m - tl.load(tile_offsets_ptr + e_local)) * BLOCK_M
        row_end = tl.load(row_offsets_ptr + e_local + 1)

        offs_m = row_start + tl.arange(0, BLOCK_M)
        mask_m = offs_m < row_end
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

        e_glob = (expert_base + e_local).to(tl.int64)
        G_K = F_DIM // 128
        w_exp_base = w_ptr + e_glob * D_DIM * F_DIM
        s_exp_base = s_ptr + e_glob * D_DIM * G_K

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k0 in range(0, F_DIM, BLOCK_K):
            offs_k = k0 + tl.arange(0, BLOCK_K)
            a_tile = tl.load(hid_ptr + offs_m[:, None] * F_DIM + offs_k[None, :], mask=mask_m[:, None], other=0.0)
            g_idx = k0 // 128
            sd = tl.load(s_exp_base + offs_n * G_K + g_idx)
            wd_fp8 = tl.load(w_exp_base + offs_n[:, None] * F_DIM + offs_k[None, :])
            if USE_FP8_TC:
                af = a_tile.to(tl.float32)
                sa = tl.maximum(tl.max(tl.abs(af), axis=1), 1e-12) / 448.0
                a_q = (af / sa[:, None]).to(tl.float8e4nv)
                acc += tl.dot(a_q, tl.trans(wd_fp8)) * (sa[:, None] * sd[None, :])
            else:
                acc += tl.dot(a_tile, tl.trans(wd_fp8.to(tl.bfloat16))) * sd[None, :]

        prob = tl.load(prob_ptr + offs_m, mask=mask_m, other=0.0).to(tl.float32)
        out_val = acc.to(tl.bfloat16).to(tl.float32) * prob[:, None]
        dst_row = tl.load(dst_idx_ptr + offs_m, mask=mask_m, other=0).to(tl.int64)
        tl.atomic_add(out_chunk_ptr + dst_row[:, None] * D_DIM + offs_n[None, :], out_val, mask=mask_m[:, None])

    @triton.jit
    def _grouped_w4_gate_up_swiglu_kernel(
        a_ptr,
        q_ptr,
        s_ptr,              # float16
        z_ptr,              # float16
        out_ptr,
        row_offsets_ptr,
        tile_offsets_ptr,
        expert_base,
        NUM_EXPERTS: tl.constexpr,
        F_DIM: tl.constexpr,
        K_DIM: tl.constexpr,
        GROUP_SIZE: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        USE_FP8_TC: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        tot_tiles = tl.load(tile_offsets_ptr + NUM_EXPERTS)
        if pid_m >= tot_tiles:
            return

        e_local = _find_expert_id(pid_m, tile_offsets_ptr, NUM_EXPERTS)
        row_start = tl.load(row_offsets_ptr + e_local) + (pid_m - tl.load(tile_offsets_ptr + e_local)) * BLOCK_M
        row_end = tl.load(row_offsets_ptr + e_local + 1)

        offs_m = row_start + tl.arange(0, BLOCK_M)
        mask_m = offs_m < row_end
        offs_n_gate = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_n_up = F_DIM + offs_n_gate

        e_glob = (expert_base + e_local).to(tl.int64)
        N2 = 2 * F_DIM
        K8 = K_DIM // 8
        G_K = K_DIM // GROUP_SIZE
        STEPS_64: tl.constexpr = K_DIM // 64

        q_exp_base = q_ptr + e_glob * N2 * K8
        s_exp_base = s_ptr + e_glob * N2 * G_K
        z_exp_base = z_ptr + e_glob * N2 * G_K

        shifts = (tl.arange(0, 8) * 4)[None, None, :]
        offs_p = tl.arange(0, 8)
        offs_k64 = tl.arange(0, 64)

        acc_g = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        acc_u = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

        for step_k in range(0, STEPS_64):
            k0 = step_k * 64
            p0 = step_k * 8
            g_idx = k0 // GROUP_SIZE
            a_tile = tl.load(
                a_ptr + offs_m[:, None] * K_DIM + (k0 + offs_k64)[None, :],
                mask=mask_m[:, None],
                other=0.0,
            )
            af = a_tile.to(tl.float32)
            row_sum_a = tl.sum(af, axis=1)

            sg = tl.load(s_exp_base + offs_n_gate * G_K + g_idx).to(tl.float32)
            zg = tl.load(z_exp_base + offs_n_gate * G_K + g_idx).to(tl.float32)
            su = tl.load(s_exp_base + offs_n_up * G_K + g_idx).to(tl.float32)
            zu = tl.load(z_exp_base + offs_n_up * G_K + g_idx).to(tl.float32)

            pg = tl.load(q_exp_base + offs_n_gate[:, None] * K8 + (p0 + offs_p)[None, :])
            pu = tl.load(q_exp_base + offs_n_up[:, None] * K8 + (p0 + offs_p)[None, :])

            if USE_FP8_TC:
                sa = tl.maximum(tl.max(tl.abs(af), axis=1), 1e-12) / 448.0
                a_q = (af / sa[:, None]).to(tl.float8e4nv)
                qg = tl.reshape((pg[:, :, None] >> shifts) & 0xF, (BLOCK_N, 64)).to(tl.float32).to(tl.float8e4nv)
                qu = tl.reshape((pu[:, :, None] >> shifts) & 0xF, (BLOCK_N, 64)).to(tl.float32).to(tl.float8e4nv)
                acc_g += tl.dot(a_q, tl.trans(qg)) * (sa[:, None] * sg[None, :]) + row_sum_a[:, None] * zg[None, :]
                acc_u += tl.dot(a_q, tl.trans(qu)) * (sa[:, None] * su[None, :]) + row_sum_a[:, None] * zu[None, :]
            else:
                qg = tl.reshape((pg[:, :, None] >> shifts) & 0xF, (BLOCK_N, 64)).to(tl.bfloat16)
                qu = tl.reshape((pu[:, :, None] >> shifts) & 0xF, (BLOCK_N, 64)).to(tl.bfloat16)
                acc_g += tl.dot(a_tile, tl.trans(qg)) * sg[None, :] + row_sum_a[:, None] * zg[None, :]
                acc_u += tl.dot(a_tile, tl.trans(qu)) * su[None, :] + row_sum_a[:, None] * zu[None, :]

        gate = tl.minimum(acc_g, 7.0)
        up = tl.minimum(tl.maximum(acc_u, -7.0), 7.0)
        hid = gate * tl.sigmoid(1.702 * gate) * (up + 1.0)
        tl.store(
            out_ptr + offs_m[:, None] * F_DIM + offs_n_gate[None, :],
            hid.to(tl.bfloat16),
            mask=mask_m[:, None],
        )

    @triton.jit
    def _grouped_w4_down_atomic_kernel(
        hid_ptr,
        q_ptr,
        s_ptr,              # float16
        z_ptr,              # float16
        prob_ptr,
        dst_idx_ptr,
        out_chunk_ptr,
        row_offsets_ptr,
        tile_offsets_ptr,
        expert_base,
        NUM_EXPERTS: tl.constexpr,
        D_DIM: tl.constexpr,
        F_DIM: tl.constexpr,
        GROUP_SIZE: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        USE_FP8_TC: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        tot_tiles = tl.load(tile_offsets_ptr + NUM_EXPERTS)
        if pid_m >= tot_tiles:
            return

        e_local = _find_expert_id(pid_m, tile_offsets_ptr, NUM_EXPERTS)
        row_start = tl.load(row_offsets_ptr + e_local) + (pid_m - tl.load(tile_offsets_ptr + e_local)) * BLOCK_M
        row_end = tl.load(row_offsets_ptr + e_local + 1)

        offs_m = row_start + tl.arange(0, BLOCK_M)
        mask_m = offs_m < row_end
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

        e_glob = (expert_base + e_local).to(tl.int64)
        F8 = F_DIM // 8
        G_K = F_DIM // GROUP_SIZE
        STEPS_64: tl.constexpr = F_DIM // 64
        q_exp_base = q_ptr + e_glob * D_DIM * F8
        s_exp_base = s_ptr + e_glob * D_DIM * G_K
        z_exp_base = z_ptr + e_glob * D_DIM * G_K

        shifts = (tl.arange(0, 8) * 4)[None, None, :]
        offs_p = tl.arange(0, 8)
        offs_k64 = tl.arange(0, 64)

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for step_k in range(0, STEPS_64):
            k0 = step_k * 64
            p0 = step_k * 8
            g_idx = k0 // GROUP_SIZE
            a_tile = tl.load(
                hid_ptr + offs_m[:, None] * F_DIM + (k0 + offs_k64)[None, :],
                mask=mask_m[:, None],
                other=0.0,
            )
            af = a_tile.to(tl.float32)
            row_sum_a = tl.sum(af, axis=1)
            sd = tl.load(s_exp_base + offs_n * G_K + g_idx).to(tl.float32)
            zd = tl.load(z_exp_base + offs_n * G_K + g_idx).to(tl.float32)
            pd = tl.load(q_exp_base + offs_n[:, None] * F8 + (p0 + offs_p)[None, :])
            if USE_FP8_TC:
                sa = tl.maximum(tl.max(tl.abs(af), axis=1), 1e-12) / 448.0
                a_q = (af / sa[:, None]).to(tl.float8e4nv)
                qd = tl.reshape((pd[:, :, None] >> shifts) & 0xF, (BLOCK_N, 64)).to(tl.float32).to(tl.float8e4nv)
                acc += tl.dot(a_q, tl.trans(qd)) * (sa[:, None] * sd[None, :]) + row_sum_a[:, None] * zd[None, :]
            else:
                qd = tl.reshape((pd[:, :, None] >> shifts) & 0xF, (BLOCK_N, 64)).to(tl.bfloat16)
                acc += tl.dot(a_tile, tl.trans(qd)) * sd[None, :] + row_sum_a[:, None] * zd[None, :]

        prob = tl.load(prob_ptr + offs_m, mask=mask_m, other=0.0).to(tl.float32)
        out_val = acc.to(tl.bfloat16).to(tl.float32) * prob[:, None]
        dst_row = tl.load(dst_idx_ptr + offs_m, mask=mask_m, other=0).to(tl.int64)
        tl.atomic_add(out_chunk_ptr + dst_row[:, None] * D_DIM + offs_n[None, :], out_val, mask=mask_m[:, None])

    @triton.jit
    def _rmsnorm_kernel(
        x_ptr,
        w_ptr,
        out_ptr,
        n_rows,
        S0,
        S1,
        eps,
        D: tl.constexpr,
        ROWS_PER_TOKEN: tl.constexpr,
        NUM_MODALITY: tl.constexpr,
        HAS_WEIGHT: tl.constexpr,
        OUT_FP32: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        row = tl.program_id(0)
        if row >= n_rows:
            return
        tok = row // ROWS_PER_TOKEN if ROWS_PER_TOKEN > 1 else row
        base = row.to(tl.int64) * D

        sum_sq = 0.0
        for k0 in range(0, D, BLOCK_D):
            offs = k0 + tl.arange(0, BLOCK_D)
            mask = offs < D
            v = tl.load(x_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
            sum_sq += tl.sum(v * v, axis=0)
        inv = tl.rsqrt(sum_sq / D + eps)

        if HAS_WEIGHT:
            mod = 0
            if NUM_MODALITY > 1:
                mod = (tok >= S0).to(tl.int32) + (tok >= S1).to(tl.int32)
            wbase = mod.to(tl.int64) * D
        for k0 in range(0, D, BLOCK_D):
            offs = k0 + tl.arange(0, BLOCK_D)
            mask = offs < D
            v = tl.load(x_ptr + base + offs, mask=mask, other=0.0).to(tl.float32) * inv
            if HAS_WEIGHT:
                w = tl.load(w_ptr + wbase + offs, mask=mask, other=0.0).to(tl.float32)
                v = v * w
            if OUT_FP32:
                tl.store(out_ptr + base + offs, v, mask=mask)
            else:
                tl.store(out_ptr + base + offs, v.to(tl.bfloat16), mask=mask)

    @triton.jit
    def _quant_act_fp8_g128_kernel(
        x_ptr,
        q_ptr,
        s_ptr,
        M,
        K: tl.constexpr,
        BLOCK_M: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        g = tl.program_id(1)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        mask_m = offs_m < M
        offs_k = g * 128 + tl.arange(0, 128)
        x = tl.load(x_ptr + offs_m[:, None].to(tl.int64) * K + offs_k[None, :], mask=mask_m[:, None], other=0.0).to(tl.float32)
        amax = tl.max(tl.abs(x), axis=1)
        scale = tl.maximum(amax, 1e-12) / 448.0
        q = (x / scale[:, None]).to(tl.float8e4nv)
        tl.store(q_ptr + offs_m[:, None].to(tl.int64) * K + offs_k[None, :], q, mask=mask_m[:, None])
        tl.store(s_ptr + offs_m.to(tl.int64) * (K // 128) + g, scale, mask=mask_m)

    @triton.jit
    def _mhc_params_kernel(
        h_ptr,
        post_ptr,
        res_ptr,
        mixw_ptr,
        n_tokens,
        BLOCK_T: tl.constexpr,
    ):
        pid = tl.program_id(0)
        t = pid * BLOCK_T + tl.arange(0, BLOCK_T)
        mask = t < n_tokens
        base = t.to(tl.int64) * 24

        pre0 = tl.load(h_ptr + base + 0, mask=mask, other=0.0)
        pre1 = tl.load(h_ptr + base + 1, mask=mask, other=0.0)
        pre2 = tl.load(h_ptr + base + 2, mask=mask, other=0.0)
        pre3 = tl.load(h_ptr + base + 3, mask=mask, other=0.0)
        post0 = tl.load(h_ptr + base + 4, mask=mask, other=0.0)
        post1 = tl.load(h_ptr + base + 5, mask=mask, other=0.0)
        post2 = tl.load(h_ptr + base + 6, mask=mask, other=0.0)
        post3 = tl.load(h_ptr + base + 7, mask=mask, other=0.0)

        r00 = tl.load(h_ptr + base + 8, mask=mask, other=0.0)
        r01 = tl.load(h_ptr + base + 9, mask=mask, other=0.0)
        r02 = tl.load(h_ptr + base + 10, mask=mask, other=0.0)
        r03 = tl.load(h_ptr + base + 11, mask=mask, other=0.0)
        r10 = tl.load(h_ptr + base + 12, mask=mask, other=0.0)
        r11 = tl.load(h_ptr + base + 13, mask=mask, other=0.0)
        r12 = tl.load(h_ptr + base + 14, mask=mask, other=0.0)
        r13 = tl.load(h_ptr + base + 15, mask=mask, other=0.0)
        r20 = tl.load(h_ptr + base + 16, mask=mask, other=0.0)
        r21 = tl.load(h_ptr + base + 17, mask=mask, other=0.0)
        r22 = tl.load(h_ptr + base + 18, mask=mask, other=0.0)
        r23 = tl.load(h_ptr + base + 19, mask=mask, other=0.0)
        r30 = tl.load(h_ptr + base + 20, mask=mask, other=0.0)
        r31 = tl.load(h_ptr + base + 21, mask=mask, other=0.0)
        r32 = tl.load(h_ptr + base + 22, mask=mask, other=0.0)
        r33 = tl.load(h_ptr + base + 23, mask=mask, other=0.0)

        mx0 = tl.maximum(tl.maximum(r00, r01), tl.maximum(r02, r03))
        mx1 = tl.maximum(tl.maximum(r10, r11), tl.maximum(r12, r13))
        mx2 = tl.maximum(tl.maximum(r20, r21), tl.maximum(r22, r23))
        mx3 = tl.maximum(tl.maximum(r30, r31), tl.maximum(r32, r33))
        e00, e01, e02, e03 = tl.exp(r00 - mx0), tl.exp(r01 - mx0), tl.exp(r02 - mx0), tl.exp(r03 - mx0)
        e10, e11, e12, e13 = tl.exp(r10 - mx1), tl.exp(r11 - mx1), tl.exp(r12 - mx1), tl.exp(r13 - mx1)
        e20, e21, e22, e23 = tl.exp(r20 - mx2), tl.exp(r21 - mx2), tl.exp(r22 - mx2), tl.exp(r23 - mx2)
        e30, e31, e32, e33 = tl.exp(r30 - mx3), tl.exp(r31 - mx3), tl.exp(r32 - mx3), tl.exp(r33 - mx3)
        inv0 = 1.0 / (e00 + e01 + e02 + e03)
        inv1 = 1.0 / (e10 + e11 + e12 + e13)
        inv2 = 1.0 / (e20 + e21 + e22 + e23)
        inv3 = 1.0 / (e30 + e31 + e32 + e33)
        m00, m01, m02, m03 = e00 * inv0 + 1e-12, e01 * inv0 + 1e-12, e02 * inv0 + 1e-12, e03 * inv0 + 1e-12
        m10, m11, m12, m13 = e10 * inv1 + 1e-12, e11 * inv1 + 1e-12, e12 * inv1 + 1e-12, e13 * inv1 + 1e-12
        m20, m21, m22, m23 = e20 * inv2 + 1e-12, e21 * inv2 + 1e-12, e22 * inv2 + 1e-12, e23 * inv2 + 1e-12
        m30, m31, m32, m33 = e30 * inv3 + 1e-12, e31 * inv3 + 1e-12, e32 * inv3 + 1e-12, e33 * inv3 + 1e-12

        for _ in tl.range(0, 20, loop_unroll_factor=1):
            c0 = m00 + m10 + m20 + m30 + 1e-12
            c1 = m01 + m11 + m21 + m31 + 1e-12
            c2 = m02 + m12 + m22 + m32 + 1e-12
            c3 = m03 + m13 + m23 + m33 + 1e-12
            m00, m10, m20, m30 = m00 / c0, m10 / c0, m20 / c0, m30 / c0
            m01, m11, m21, m31 = m01 / c1, m11 / c1, m21 / c1, m31 / c1
            m02, m12, m22, m32 = m02 / c2, m12 / c2, m22 / c2, m32 / c2
            m03, m13, m23, m33 = m03 / c3, m13 / c3, m23 / c3, m33 / c3
            s0 = m00 + m01 + m02 + m03 + 1e-12
            s1 = m10 + m11 + m12 + m13 + 1e-12
            s2 = m20 + m21 + m22 + m23 + 1e-12
            s3 = m30 + m31 + m32 + m33 + 1e-12
            m00, m01, m02, m03 = m00 / s0, m01 / s0, m02 / s0, m03 / s0
            m10, m11, m12, m13 = m10 / s1, m11 / s1, m12 / s1, m13 / s1
            m20, m21, m22, m23 = m20 / s2, m21 / s2, m22 / s2, m23 / s2
            m30, m31, m32, m33 = m30 / s3, m31 / s3, m32 / s3, m33 / s3

        rbase = t.to(tl.int64) * 16
        tl.store(res_ptr + rbase + 0, m00.to(tl.bfloat16), mask=mask)
        tl.store(res_ptr + rbase + 1, m01.to(tl.bfloat16), mask=mask)
        tl.store(res_ptr + rbase + 2, m02.to(tl.bfloat16), mask=mask)
        tl.store(res_ptr + rbase + 3, m03.to(tl.bfloat16), mask=mask)
        tl.store(res_ptr + rbase + 4, m10.to(tl.bfloat16), mask=mask)
        tl.store(res_ptr + rbase + 5, m11.to(tl.bfloat16), mask=mask)
        tl.store(res_ptr + rbase + 6, m12.to(tl.bfloat16), mask=mask)
        tl.store(res_ptr + rbase + 7, m13.to(tl.bfloat16), mask=mask)
        tl.store(res_ptr + rbase + 8, m20.to(tl.bfloat16), mask=mask)
        tl.store(res_ptr + rbase + 9, m21.to(tl.bfloat16), mask=mask)
        tl.store(res_ptr + rbase + 10, m22.to(tl.bfloat16), mask=mask)
        tl.store(res_ptr + rbase + 11, m23.to(tl.bfloat16), mask=mask)
        tl.store(res_ptr + rbase + 12, m30.to(tl.bfloat16), mask=mask)
        tl.store(res_ptr + rbase + 13, m31.to(tl.bfloat16), mask=mask)
        tl.store(res_ptr + rbase + 14, m32.to(tl.bfloat16), mask=mask)
        tl.store(res_ptr + rbase + 15, m33.to(tl.bfloat16), mask=mask)

        pbase = t.to(tl.int64) * 4
        tl.store(post_ptr + pbase + 0, (2.0 * tl.sigmoid(post0)).to(tl.bfloat16), mask=mask)
        tl.store(post_ptr + pbase + 1, (2.0 * tl.sigmoid(post1)).to(tl.bfloat16), mask=mask)
        tl.store(post_ptr + pbase + 2, (2.0 * tl.sigmoid(post2)).to(tl.bfloat16), mask=mask)
        tl.store(post_ptr + pbase + 3, (2.0 * tl.sigmoid(post3)).to(tl.bfloat16), mask=mask)
        tl.store(mixw_ptr + pbase + 0, tl.sigmoid(pre0).to(tl.bfloat16), mask=mask)
        tl.store(mixw_ptr + pbase + 1, tl.sigmoid(pre1).to(tl.bfloat16), mask=mask)
        tl.store(mixw_ptr + pbase + 2, tl.sigmoid(pre2).to(tl.bfloat16), mask=mask)
        tl.store(mixw_ptr + pbase + 3, tl.sigmoid(pre3).to(tl.bfloat16), mask=mask)

    @triton.jit
    def _mhc_mix_kernel(
        s_ptr,
        w_ptr,
        out_ptr,
        n_tokens,
        C: tl.constexpr,
        BLOCK_T: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        pid_t = tl.program_id(0)
        pid_c = tl.program_id(1)
        offs_t = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
        offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        mask_t = offs_t < n_tokens
        mask_c = offs_c < C
        mask = mask_t[:, None] & mask_c[None, :]
        wbase = offs_t.to(tl.int64) * 4
        w0 = tl.load(w_ptr + wbase + 0, mask=mask_t, other=0.0).to(tl.float32)
        w1 = tl.load(w_ptr + wbase + 1, mask=mask_t, other=0.0).to(tl.float32)
        w2 = tl.load(w_ptr + wbase + 2, mask=mask_t, other=0.0).to(tl.float32)
        w3 = tl.load(w_ptr + wbase + 3, mask=mask_t, other=0.0).to(tl.float32)
        sbase = offs_t[:, None].to(tl.int64) * (4 * C) + offs_c[None, :]
        s0 = tl.load(s_ptr + sbase + 0 * C, mask=mask, other=0.0).to(tl.float32)
        s1 = tl.load(s_ptr + sbase + 1 * C, mask=mask, other=0.0).to(tl.float32)
        s2 = tl.load(s_ptr + sbase + 2 * C, mask=mask, other=0.0).to(tl.float32)
        s3 = tl.load(s_ptr + sbase + 3 * C, mask=mask, other=0.0).to(tl.float32)
        out = w0[:, None] * s0 + w1[:, None] * s1 + w2[:, None] * s2 + w3[:, None] * s3
        tl.store(out_ptr + offs_t[:, None].to(tl.int64) * C + offs_c[None, :], out.to(tl.bfloat16), mask=mask)

    @triton.jit
    def _mhc_post_kernel(
        s_ptr,
        out_ptr,
        hp_ptr,
        hr_ptr,
        res_ptr,
        n_tokens,
        C: tl.constexpr,
        BLOCK_T: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        pid_t = tl.program_id(0)
        pid_c = tl.program_id(1)
        offs_t = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
        offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        mask_t = offs_t < n_tokens
        mask_c = offs_c < C
        mask = mask_t[:, None] & mask_c[None, :]
        sbase = offs_t[:, None].to(tl.int64) * (4 * C) + offs_c[None, :]
        s0 = tl.load(s_ptr + sbase + 0 * C, mask=mask, other=0.0).to(tl.float32)
        s1 = tl.load(s_ptr + sbase + 1 * C, mask=mask, other=0.0).to(tl.float32)
        s2 = tl.load(s_ptr + sbase + 2 * C, mask=mask, other=0.0).to(tl.float32)
        s3 = tl.load(s_ptr + sbase + 3 * C, mask=mask, other=0.0).to(tl.float32)
        obase = offs_t[:, None].to(tl.int64) * C + offs_c[None, :]
        ov = tl.load(out_ptr + obase, mask=mask, other=0.0).to(tl.float32)
        hpbase = offs_t.to(tl.int64) * 4
        hrbase = offs_t.to(tl.int64) * 16
        hp0 = tl.load(hp_ptr + hpbase + 0, mask=mask_t, other=0.0).to(tl.float32)
        hp1 = tl.load(hp_ptr + hpbase + 1, mask=mask_t, other=0.0).to(tl.float32)
        hp2 = tl.load(hp_ptr + hpbase + 2, mask=mask_t, other=0.0).to(tl.float32)
        hp3 = tl.load(hp_ptr + hpbase + 3, mask=mask_t, other=0.0).to(tl.float32)

        r00 = tl.load(hr_ptr + hrbase + 0, mask=mask_t, other=0.0).to(tl.float32)
        r01 = tl.load(hr_ptr + hrbase + 1, mask=mask_t, other=0.0).to(tl.float32)
        r02 = tl.load(hr_ptr + hrbase + 2, mask=mask_t, other=0.0).to(tl.float32)
        r03 = tl.load(hr_ptr + hrbase + 3, mask=mask_t, other=0.0).to(tl.float32)
        y0 = r00[:, None] * s0 + r01[:, None] * s1 + r02[:, None] * s2 + r03[:, None] * s3 + hp0[:, None] * ov
        tl.store(res_ptr + sbase + 0 * C, y0.to(tl.bfloat16), mask=mask)

        r10 = tl.load(hr_ptr + hrbase + 4, mask=mask_t, other=0.0).to(tl.float32)
        r11 = tl.load(hr_ptr + hrbase + 5, mask=mask_t, other=0.0).to(tl.float32)
        r12 = tl.load(hr_ptr + hrbase + 6, mask=mask_t, other=0.0).to(tl.float32)
        r13 = tl.load(hr_ptr + hrbase + 7, mask=mask_t, other=0.0).to(tl.float32)
        y1 = r10[:, None] * s0 + r11[:, None] * s1 + r12[:, None] * s2 + r13[:, None] * s3 + hp1[:, None] * ov
        tl.store(res_ptr + sbase + 1 * C, y1.to(tl.bfloat16), mask=mask)

        r20 = tl.load(hr_ptr + hrbase + 8, mask=mask_t, other=0.0).to(tl.float32)
        r21 = tl.load(hr_ptr + hrbase + 9, mask=mask_t, other=0.0).to(tl.float32)
        r22 = tl.load(hr_ptr + hrbase + 10, mask=mask_t, other=0.0).to(tl.float32)
        r23 = tl.load(hr_ptr + hrbase + 11, mask=mask_t, other=0.0).to(tl.float32)
        y2 = r20[:, None] * s0 + r21[:, None] * s1 + r22[:, None] * s2 + r23[:, None] * s3 + hp2[:, None] * ov
        tl.store(res_ptr + sbase + 2 * C, y2.to(tl.bfloat16), mask=mask)

        r30 = tl.load(hr_ptr + hrbase + 12, mask=mask_t, other=0.0).to(tl.float32)
        r31 = tl.load(hr_ptr + hrbase + 13, mask=mask_t, other=0.0).to(tl.float32)
        r32 = tl.load(hr_ptr + hrbase + 14, mask=mask_t, other=0.0).to(tl.float32)
        r33 = tl.load(hr_ptr + hrbase + 15, mask=mask_t, other=0.0).to(tl.float32)
        y3 = r30[:, None] * s0 + r31[:, None] * s1 + r32[:, None] * s2 + r33[:, None] * s3 + hp3[:, None] * ov
        tl.store(res_ptr + sbase + 3 * C, y3.to(tl.bfloat16), mask=mask)

    @triton.jit
    def _mhc_rms_proj_kernel(
        s_ptr,
        w_ptr,
        bias_ptr,
        h_ptr,
        seg_starts_ptr,
        seg_lens_ptr,
        K: tl.constexpr,
        OUT_N: tl.constexpr,
        PAD_N: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        mod = tl.program_id(1)
        seg_start = tl.load(seg_starts_ptr + mod)
        seg_len = tl.load(seg_lens_ptr + mod)
        row0 = pid_m * BLOCK_M
        if row0 >= seg_len:
            return
        offs_m = row0 + tl.arange(0, BLOCK_M)
        mask_m = offs_m < seg_len
        rows = (seg_start + offs_m).to(tl.int64)
        offs_n = tl.arange(0, PAD_N)
        mask_n = offs_n < OUT_N
        w_base = w_ptr + mod.to(tl.int64) * OUT_N * K
        acc = tl.zeros((BLOCK_M, PAD_N), dtype=tl.float32)
        sum_sq = tl.zeros((BLOCK_M,), dtype=tl.float32)
        for k0 in range(0, K, BLOCK_K):
            offs_k = k0 + tl.arange(0, BLOCK_K)
            a = tl.load(s_ptr + rows[:, None] * K + offs_k[None, :], mask=mask_m[:, None], other=0.0).to(tl.float32)
            sum_sq += tl.sum(a * a, axis=1)
            w = tl.load(
                w_base + offs_n[:, None].to(tl.int64) * K + offs_k[None, :],
                mask=mask_n[:, None],
                other=0.0,
            )
            acc += tl.dot(a, tl.trans(w), input_precision="tf32")
        inv = tl.rsqrt(sum_sq / K + 1e-6)
        bias = tl.load(bias_ptr + offs_n, mask=mask_n, other=0.0)
        acc = acc * inv[:, None] + bias[None, :]
        tl.store(
            h_ptr + (seg_start + offs_m)[:, None].to(tl.int64) * OUT_N + offs_n[None, :],
            acc,
            mask=mask_m[:, None] & mask_n[None, :],
        )

    @triton.jit
    def _pack_qk_rope_kernel(
        qkv_ptr,
        w_ptr,
        rope_ptr,
        inv_perm_ptr,
        out_ptr,
        n_rows,
        S0,
        S1,
        QKV_STRIDE: tl.constexpr,
        BASE_OFF: tl.constexpr,
        D: tl.constexpr,
        BLOCK_HALF: tl.constexpr,
        HALF: tl.constexpr,
        ROPE_DIM: tl.constexpr,
        H_TOTAL: tl.constexpr,
        H_PER_RANK: tl.constexpr,
        HEAD_OFFSET: tl.constexpr,
        N_PACKED_HEADS: tl.constexpr,
        NUM_MODALITY: tl.constexpr,
        BLOCK_H: tl.constexpr,
        EPS: tl.constexpr,
    ):
        r = tl.program_id(0)
        hb = tl.program_id(1) * BLOCK_H
        s = tl.load(inv_perm_ptr + r).to(tl.int64)
        mod = 0
        if NUM_MODALITY > 1:
            mod = (s >= S0).to(tl.int32) + (s >= S1).to(tl.int32)
        h = hb + tl.arange(0, BLOCK_H)
        mask_h = h < H_TOTAL
        d = tl.arange(0, BLOCK_HALF)
        mask_rope = d < HALF
        mask_rest = (2 * HALF + d) < D
        row_base = s * QKV_STRIDE + BASE_OFF + h[:, None].to(tl.int64) * D

        v1 = tl.load(qkv_ptr + row_base + d[None, :], mask=mask_h[:, None] & mask_rope[None, :], other=0.0).to(tl.float32)
        v2 = tl.load(
            qkv_ptr + row_base + (HALF + d)[None, :], mask=mask_h[:, None] & mask_rope[None, :], other=0.0
        ).to(tl.float32)
        v3 = tl.load(
            qkv_ptr + row_base + (2 * HALF + d)[None, :], mask=mask_h[:, None] & mask_rest[None, :], other=0.0
        ).to(tl.float32)
        sum_sq = tl.sum(v1 * v1 + v2 * v2 + v3 * v3, axis=1)
        inv = tl.rsqrt(sum_sq / D + EPS)

        w_base = mod.to(tl.int64) * D
        w1 = tl.load(w_ptr + w_base + d, mask=mask_rope, other=0.0).to(tl.float32)
        w2 = tl.load(w_ptr + w_base + HALF + d, mask=mask_rope, other=0.0).to(tl.float32)
        w3 = tl.load(w_ptr + w_base + 2 * HALF + d, mask=mask_rest, other=0.0).to(tl.float32)
        y1 = v1 * inv[:, None] * w1[None, :]
        y2 = v2 * inv[:, None] * w2[None, :]
        y3 = v3 * inv[:, None] * w3[None, :]

        sin = tl.load(rope_ptr + r.to(tl.int64) * ROPE_DIM + d, mask=mask_rope, other=0.0).to(tl.float32)
        cos = tl.load(rope_ptr + r.to(tl.int64) * ROPE_DIM + HALF + d, mask=mask_rope, other=0.0).to(tl.float32)
        o1 = y1 * cos[None, :] - y2 * sin[None, :]
        o2 = y2 * cos[None, :] + y1 * sin[None, :]

        j = h // H_PER_RANK
        hl = h % H_PER_RANK
        out_base = ((j.to(tl.int64) * n_rows + r) * N_PACKED_HEADS + (HEAD_OFFSET + hl)) * D
        tl.store(
            out_ptr + out_base[:, None] + d[None, :],
            o1.to(tl.bfloat16),
            mask=mask_h[:, None] & mask_rope[None, :],
        )
        tl.store(
            out_ptr + out_base[:, None] + (HALF + d)[None, :],
            o2.to(tl.bfloat16),
            mask=mask_h[:, None] & mask_rope[None, :],
        )
        tl.store(
            out_ptr + out_base[:, None] + (2 * HALF + d)[None, :],
            y3.to(tl.bfloat16),
            mask=mask_h[:, None] & mask_rest[None, :],
        )

    @triton.jit
    def _pack_v_kernel(
        qkv_ptr,
        inv_perm_ptr,
        out_ptr,
        n_rows,
        QKV_STRIDE: tl.constexpr,
        BASE_OFF: tl.constexpr,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
        G_TOTAL: tl.constexpr,
        KV_PER_RANK: tl.constexpr,
        HEAD_OFFSET: tl.constexpr,
        N_PACKED_HEADS: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        r = tl.program_id(0)
        hb = tl.program_id(1) * BLOCK_H
        s = tl.load(inv_perm_ptr + r).to(tl.int64)
        h = hb + tl.arange(0, BLOCK_H)
        mask_h = h < G_TOTAL
        d = tl.arange(0, BLOCK_D)
        mask_d = d < D
        v = tl.load(
            qkv_ptr + s * QKV_STRIDE + BASE_OFF + h[:, None].to(tl.int64) * D + d[None, :],
            mask=mask_h[:, None] & mask_d[None, :],
            other=0.0,
        )
        j = h // KV_PER_RANK
        hl = h % KV_PER_RANK
        out_base = ((j.to(tl.int64) * n_rows + r) * N_PACKED_HEADS + (HEAD_OFFSET + hl)) * D
        tl.store(
            out_ptr + out_base[:, None] + d[None, :],
            v,
            mask=mask_h[:, None] & mask_d[None, :],
        )

    @triton.jit
    def _attn_sink_scale_kernel(
        x_ptr,
        lse_ptr,
        sinks_ptr,
        out_ptr,
        valid,
        total_rows,
        H_LOCAL: tl.constexpr,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
        BLOCK_R: tl.constexpr,
    ):
        pid_r = tl.program_id(0)
        pid_h = tl.program_id(1)
        offs_r = pid_r * BLOCK_R + tl.arange(0, BLOCK_R)
        offs_d = tl.arange(0, BLOCK_D)
        mask_r = offs_r < total_rows
        valid_r = offs_r < valid
        mask_d = offs_d < D
        x_base = (offs_r[:, None].to(tl.int64) * H_LOCAL + pid_h) * D
        x = tl.load(x_ptr + x_base + offs_d[None, :], mask=(valid_r[:, None] & mask_d[None, :]), other=0.0).to(
            tl.float32
        )
        lse = tl.load(lse_ptr + pid_h.to(tl.int64) * valid + offs_r, mask=valid_r, other=0.0).to(tl.float32)
        sink = tl.load(sinks_ptr + pid_h).to(tl.float32)
        w = tl.sigmoid(lse - sink)
        y = (x * w[:, None]).to(tl.bfloat16)
        out_base = (offs_r[:, None].to(tl.int64) * H_LOCAL + pid_h) * D
        tl.store(out_ptr + out_base + offs_d[None, :], y, mask=mask_r[:, None] & mask_d[None, :])

    @triton.jit
    def _attn_epilogue_kernel(
        recv_ptr,
        perm_ptr,
        g_ptr,
        out_ptr,
        rows,
        H_LOCAL: tl.constexpr,
        H_TOTAL: tl.constexpr,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
        BLOCK_R: tl.constexpr,
    ):
        pid_r = tl.program_id(0)
        hl = tl.program_id(1)
        k = tl.program_id(2)
        offs_r = pid_r * BLOCK_R + tl.arange(0, BLOCK_R)
        mask_r = offs_r < rows
        offs_d = tl.arange(0, BLOCK_D)
        mask_d = offs_d < D
        r_local = tl.load(perm_ptr + offs_r, mask=mask_r, other=0).to(tl.int64)
        src_base = ((k.to(tl.int64) * rows + r_local) * H_LOCAL + hl) * D
        val = tl.load(
            recv_ptr + src_base[:, None] + offs_d[None, :],
            mask=mask_r[:, None] & mask_d[None, :],
            other=0.0,
        ).to(tl.float32)
        h_glob = k * H_LOCAL + hl
        gval = tl.load(g_ptr + offs_r.to(tl.int64) * H_TOTAL + h_glob, mask=mask_r, other=0.0).to(tl.float32)
        w = tl.sigmoid(gval)
        y = (val * w[:, None]).to(tl.bfloat16)
        dst_base = offs_r[:, None].to(tl.int64) * (H_TOTAL * D) + h_glob * D
        tl.store(out_ptr + dst_base + offs_d[None, :], y, mask=mask_r[:, None] & mask_d[None, :])

    @triton.jit
    def _attn_gate_perm_kernel(
        x_ptr,
        perm_ptr,
        g_ptr,
        out_ptr,
        rows,
        H_TOTAL: tl.constexpr,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
        BLOCK_R: tl.constexpr,
    ):
        pid_r = tl.program_id(0)
        h = tl.program_id(1)
        offs_r = pid_r * BLOCK_R + tl.arange(0, BLOCK_R)
        mask_r = offs_r < rows
        offs_d = tl.arange(0, BLOCK_D)
        mask_d = offs_d < D
        r_seq = tl.load(perm_ptr + offs_r, mask=mask_r, other=0).to(tl.int64)
        src_base = (r_seq * H_TOTAL + h) * D
        val = tl.load(
            x_ptr + src_base[:, None] + offs_d[None, :],
            mask=mask_r[:, None] & mask_d[None, :],
            other=0.0,
        ).to(tl.float32)
        gval = tl.load(g_ptr + offs_r.to(tl.int64) * H_TOTAL + h, mask=mask_r, other=0.0).to(tl.float32)
        y = (val * tl.sigmoid(gval)[:, None]).to(tl.bfloat16)
        dst_base = offs_r[:, None].to(tl.int64) * (H_TOTAL * D) + h * D
        tl.store(out_ptr + dst_base + offs_d[None, :], y, mask=mask_r[:, None] & mask_d[None, :])

    @triton.jit
    def _grouped_fp8_gate_up_preq_kernel(
        a_ptr,
        as_ptr,
        w_ptr,
        s_ptr,
        out_ptr,
        os_ptr,
        row_offsets_ptr,
        tile_offsets_ptr,
        src_rows_ptr,
        expert_base,
        NUM_EXPERTS: tl.constexpr,
        F_DIM: tl.constexpr,
        K_DIM: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        USE_FP8_TC: tl.constexpr,
        QUANT_OUT_FP8: tl.constexpr,
        INDIRECT_A: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_m = tl.program_id(1)
        tot_tiles = tl.load(tile_offsets_ptr + NUM_EXPERTS)
        if pid_m >= tot_tiles:
            return
        e_local = _find_expert_id(pid_m, tile_offsets_ptr, NUM_EXPERTS)
        row_start = tl.load(row_offsets_ptr + e_local) + (pid_m - tl.load(tile_offsets_ptr + e_local)) * BLOCK_M
        row_end = tl.load(row_offsets_ptr + e_local + 1)
        offs_m = row_start + tl.arange(0, BLOCK_M)
        mask_m = offs_m < row_end
        offs_n_gate = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_n_up = F_DIM + offs_n_gate
        e_glob = (expert_base + e_local).to(tl.int64)
        N2 = 2 * F_DIM
        KG = K_DIM // 128
        w_exp_base = w_ptr + e_glob * N2 * K_DIM
        s_exp_base = s_ptr + e_glob * N2 * KG
        acc_g = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        acc_u = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        if INDIRECT_A:
            src_rows = tl.load(src_rows_ptr + offs_m, mask=mask_m, other=0).to(tl.int64)
        else:
            src_rows = offs_m.to(tl.int64)
        for k0 in range(0, K_DIM, BLOCK_K):
            offs_k = k0 + tl.arange(0, BLOCK_K)
            a_q = tl.load(
                a_ptr + src_rows[:, None] * K_DIM + offs_k[None, :],
                mask=mask_m[:, None],
                other=0.0,
            )
            sa = tl.load(as_ptr + src_rows * KG + (k0 // 128), mask=mask_m, other=1.0)
            g_idx = k0 // 128
            sg = tl.load(s_exp_base + offs_n_gate.to(tl.int64) * KG + g_idx)
            su = tl.load(s_exp_base + offs_n_up.to(tl.int64) * KG + g_idx)
            wg = tl.load(w_exp_base + offs_n_gate[:, None].to(tl.int64) * K_DIM + offs_k[None, :])
            wu = tl.load(w_exp_base + offs_n_up[:, None].to(tl.int64) * K_DIM + offs_k[None, :])
            if USE_FP8_TC:
                acc_g += tl.dot(a_q, tl.trans(wg)) * (sa[:, None] * sg[None, :])
                acc_u += tl.dot(a_q, tl.trans(wu)) * (sa[:, None] * su[None, :])
            else:
                ab = a_q.to(tl.bfloat16)
                acc_g += tl.dot(ab, tl.trans(wg.to(tl.bfloat16))) * (sa[:, None] * sg[None, :])
                acc_u += tl.dot(ab, tl.trans(wu.to(tl.bfloat16))) * (sa[:, None] * su[None, :])
        gate = tl.minimum(acc_g, 7.0)
        up = tl.minimum(tl.maximum(acc_u, -7.0), 7.0)
        hid = gate * tl.sigmoid(1.702 * gate) * (up + 1.0)
        if QUANT_OUT_FP8:
            hb = hid.to(tl.bfloat16).to(tl.float32)
            amax = tl.max(tl.abs(hb), axis=1)
            hs = tl.maximum(amax, 1e-12) / 448.0
            hq = (hb / hs[:, None]).to(tl.float8e4nv)
            tl.store(
                out_ptr + offs_m[:, None].to(tl.int64) * F_DIM + offs_n_gate[None, :],
                hq,
                mask=mask_m[:, None],
            )
            tl.store(os_ptr + offs_m.to(tl.int64) * (F_DIM // BLOCK_N) + pid_n, hs, mask=mask_m)
        else:
            tl.store(
                out_ptr + offs_m[:, None].to(tl.int64) * F_DIM + offs_n_gate[None, :],
                hid.to(tl.bfloat16),
                mask=mask_m[:, None],
            )

    @triton.jit
    def _grouped_fp8_down_store_kernel(
        hid_ptr,
        hs_ptr,
        w_ptr,
        s_ptr,
        out_ptr,
        row_offsets_ptr,
        tile_offsets_ptr,
        expert_base,
        NUM_EXPERTS: tl.constexpr,
        D_DIM: tl.constexpr,
        F_DIM: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        USE_FP8_TC: tl.constexpr,
        ACT_GROUP: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_m = tl.program_id(1)
        tot_tiles = tl.load(tile_offsets_ptr + NUM_EXPERTS)
        if pid_m >= tot_tiles:
            return
        e_local = _find_expert_id(pid_m, tile_offsets_ptr, NUM_EXPERTS)
        row_start = tl.load(row_offsets_ptr + e_local) + (pid_m - tl.load(tile_offsets_ptr + e_local)) * BLOCK_M
        row_end = tl.load(row_offsets_ptr + e_local + 1)
        offs_m = row_start + tl.arange(0, BLOCK_M)
        mask_m = offs_m < row_end
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        e_glob = (expert_base + e_local).to(tl.int64)
        G = F_DIM // 128
        G_A = F_DIM // ACT_GROUP
        w_exp_base = w_ptr + e_glob * D_DIM * F_DIM
        s_exp_base = s_ptr + e_glob * D_DIM * G
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k0 in range(0, F_DIM, BLOCK_K):
            offs_k = k0 + tl.arange(0, BLOCK_K)
            if USE_FP8_TC:
                sd = tl.load(s_exp_base + offs_n.to(tl.int64) * G + (k0 // 128))
                if ACT_GROUP == 128:
                    a_q = tl.load(
                        hid_ptr + offs_m[:, None].to(tl.int64) * F_DIM + offs_k[None, :],
                        mask=mask_m[:, None],
                        other=0.0,
                    )
                    sa = tl.load(hs_ptr + offs_m.to(tl.int64) * G_A + (k0 // 128), mask=mask_m, other=1.0)
                    wd = tl.load(w_exp_base + offs_n[:, None].to(tl.int64) * F_DIM + offs_k[None, :])
                    acc += tl.dot(a_q, tl.trans(wd)) * (sa[:, None] * sd[None, :])
                else:
                    half_k = BLOCK_K // 2
                    offs_k0 = k0 + tl.arange(0, half_k)
                    offs_k1 = offs_k0 + half_k
                    a_q0 = tl.load(
                        hid_ptr + offs_m[:, None].to(tl.int64) * F_DIM + offs_k0[None, :],
                        mask=mask_m[:, None],
                        other=0.0,
                    )
                    a_q1 = tl.load(
                        hid_ptr + offs_m[:, None].to(tl.int64) * F_DIM + offs_k1[None, :],
                        mask=mask_m[:, None],
                        other=0.0,
                    )
                    sa0 = tl.load(hs_ptr + offs_m.to(tl.int64) * G_A + (k0 // ACT_GROUP), mask=mask_m, other=1.0)
                    sa1 = tl.load(
                        hs_ptr + offs_m.to(tl.int64) * G_A + (k0 // ACT_GROUP + 1), mask=mask_m, other=1.0
                    )
                    wd0 = tl.load(w_exp_base + offs_n[:, None].to(tl.int64) * F_DIM + offs_k0[None, :])
                    wd1 = tl.load(w_exp_base + offs_n[:, None].to(tl.int64) * F_DIM + offs_k1[None, :])
                    acc += tl.dot(a_q0, tl.trans(wd0)) * (sa0[:, None] * sd[None, :])
                    acc += tl.dot(a_q1, tl.trans(wd1)) * (sa1[:, None] * sd[None, :])
            else:
                a = tl.load(
                    hid_ptr + offs_m[:, None].to(tl.int64) * F_DIM + offs_k[None, :],
                    mask=mask_m[:, None],
                    other=0.0,
                )
                sd = tl.load(s_exp_base + offs_n.to(tl.int64) * G + (k0 // 128))
                wd = tl.load(w_exp_base + offs_n[:, None].to(tl.int64) * F_DIM + offs_k[None, :])
                acc += tl.dot(a, tl.trans(wd.to(tl.bfloat16))) * sd[None, :]
        tl.store(
            out_ptr + offs_m[:, None].to(tl.int64) * D_DIM + offs_n[None, :],
            acc.to(tl.bfloat16),
            mask=mask_m[:, None],
        )

    @triton.jit
    def _scatter_sum_topk_kernel(
        down_ptr,
        weights_ptr,
        src_ptr,
        out_ptr,
        S,
        L_H,
        h0,
        D: tl.constexpr,
        TOP_K: tl.constexpr,
        BLOCK_R: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid_r = tl.program_id(0)
        pid_h = tl.program_id(1)
        pid_d = tl.program_id(2)
        offs_r = pid_r * BLOCK_R + tl.arange(0, BLOCK_R)
        offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        mask_r = offs_r < S
        mask_d = offs_d < D
        mask = mask_r[:, None] & mask_d[None, :]
        route_base = (pid_h.to(tl.int64) * S + offs_r.to(tl.int64)) * TOP_K
        acc = tl.zeros((BLOCK_R, BLOCK_D), dtype=tl.float32)
        for k in range(0, TOP_K):
            src = tl.load(src_ptr + route_base + k, mask=mask_r, other=0).to(tl.int64)
            prob = tl.load(weights_ptr + src, mask=mask_r, other=0.0).to(tl.float32)
            v = tl.load(down_ptr + src[:, None] * D + offs_d[None, :], mask=mask, other=0.0).to(tl.float32)
            acc += v * prob[:, None]
        dest_row = offs_r.to(tl.int64) * L_H + (h0 + pid_h)
        tl.store(
            out_ptr + dest_row[:, None] * D + offs_d[None, :],
            acc.to(tl.bfloat16),
            mask=mask,
        )

    @triton.jit
    def _dequant_fp8_row_bf16_kernel(
        w_ptr,
        s_ptr,
        out_ptr,
        K: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        row = tl.program_id(0)
        offs_k = tl.program_id(1) * BLOCK_K + tl.arange(0, BLOCK_K)
        mask = offs_k < K
        scale = tl.load(s_ptr + row)
        w = tl.load(w_ptr + row.to(tl.int64) * K + offs_k, mask=mask, other=0.0).to(tl.float32)
        tl.store(out_ptr + row.to(tl.int64) * K + offs_k, (w * scale).to(tl.bfloat16), mask=mask)

    @triton.jit
    def _w4_unpack_to_bf16_kernel(
        q_ptr,
        s_ptr,
        z_ptr,
        out_ptr,
        total_rows,
        K_DIM: tl.constexpr,
        K8: tl.constexpr,
        G_K: tl.constexpr,
        GROUP_SIZE: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_k = tl.program_id(1)
        rows = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_r = rows < total_rows

        k0 = pid_k * BLOCK_K
        p0 = k0 // 8
        BK8: tl.constexpr = BLOCK_K // 8
        offs_p = tl.arange(0, BK8)
        packed = tl.load(
            q_ptr + rows[:, None].to(tl.int64) * K8 + (p0 + offs_p)[None, :],
            mask=mask_r[:, None],
            other=0,
        )
        shifts = (tl.arange(0, 8) * 4)[None, None, :]
        q = ((packed[:, :, None] >> shifts) & 0xF).to(tl.float32)

        NG: tl.constexpr = BLOCK_K // GROUP_SIZE
        g0 = k0 // GROUP_SIZE
        offs_g = g0 + tl.arange(0, NG)
        s = tl.load(
            s_ptr + rows[:, None].to(tl.int64) * G_K + offs_g[None, :], mask=mask_r[:, None], other=0.0
        ).to(tl.float32)
        z = tl.load(
            z_ptr + rows[:, None].to(tl.int64) * G_K + offs_g[None, :], mask=mask_r[:, None], other=0.0
        ).to(tl.float32)
        q3 = tl.reshape(q, (BLOCK_N, NG, GROUP_SIZE))
        w = tl.reshape((q3 * s[:, :, None] + z[:, :, None]).to(tl.bfloat16), (BLOCK_N, BLOCK_K))
        offs_k = k0 + tl.arange(0, BLOCK_K)
        tl.store(
            out_ptr + rows[:, None].to(tl.int64) * K_DIM + offs_k[None, :],
            w,
            mask=mask_r[:, None],
        )

    @triton.jit
    def _w4_swiglu7_inplace_kernel(
        gu_ptr,
        total_rows,
        F_DIM: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        cols = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask = rows[:, None] < total_rows
        base = rows[:, None].to(tl.int64) * (2 * F_DIM) + cols[None, :]
        gate = tl.load(gu_ptr + base, mask=mask, other=0.0).to(tl.float32)
        up = tl.load(gu_ptr + base + F_DIM, mask=mask, other=0.0).to(tl.float32)
        gate = tl.minimum(gate, 7.0)
        up = tl.minimum(tl.maximum(up, -7.0), 7.0)
        hid = gate * tl.sigmoid(1.702 * gate) * (up + 1.0)
        tl.store(gu_ptr + base, hid.to(tl.bfloat16), mask=mask)

    @triton.jit
    def _w4_scatter_weighted_kernel(
        y_ptr,
        src_row_ptr,
        dst_row_ptr,
        prob_ptr,
        out_ptr,
        num_rows,
        D_DIM: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        mask_m = offs_m < num_rows
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        src = tl.load(src_row_ptr + offs_m, mask=mask_m, other=0).to(tl.int64)
        dst = tl.load(dst_row_ptr + offs_m, mask=mask_m, other=0).to(tl.int64)
        prob = tl.load(prob_ptr + offs_m, mask=mask_m, other=0.0).to(tl.float32)
        vals = tl.load(
            y_ptr + src[:, None] * D_DIM + offs_n[None, :],
            mask=mask_m[:, None],
            other=0.0,
        ).to(tl.float32)
        tl.atomic_add(
            out_ptr + dst[:, None] * D_DIM + offs_n[None, :],
            vals * prob[:, None],
            mask=mask_m[:, None],
        )

def rms_norm_triton(
    x: torch.Tensor,
    weight: Optional[torch.Tensor],
    sizes: list[int],
    eps: float,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    if x.numel() == 0:
        return x.to(out_dtype)
    orig_shape = x.shape
    D = int(orig_shape[-1])
    n_tokens = int(orig_shape[0])
    n_rows = x.numel() // D
    rows_per_token = max(1, n_rows // max(1, n_tokens))
    x_c = x.contiguous()
    out = torch.empty_like(x_c, dtype=out_dtype)
    if weight is None:
        w_arg = x_c
        has_weight = False
        num_mod = 1
        s0 = s1 = n_tokens
    else:
        w_arg = weight.contiguous()
        has_weight = True
        num_mod = max(1, w_arg.numel() // D)
        if num_mod > 1 and len(sizes) >= 2:
            s0 = int(sizes[0])
            s1 = int(sizes[0] + sizes[1])
        else:
            s0 = s1 = n_tokens
    block_d = 1024 if D >= 1024 else triton.next_power_of_2(D)
    _rmsnorm_kernel[(n_rows,)](
        x_c,
        w_arg,
        out,
        n_rows,
        s0,
        s1,
        float(eps),
        D=D,
        ROWS_PER_TOKEN=rows_per_token,
        NUM_MODALITY=num_mod,
        HAS_WEIGHT=has_weight,
        OUT_FP32=(out_dtype == torch.float32),
        BLOCK_D=block_d,
        num_warps=4,
    )
    return out.reshape(orig_shape)


def mhc_rms_proj(
    s: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    seg_starts: torch.Tensor,
    seg_lens: torch.Tensor,
    num_modality: int,
    max_seg_len: int,
) -> torch.Tensor:
    T = s.shape[0]
    K = s.shape[1] * s.shape[2]
    s_c = s.contiguous()
    out = torch.empty((T, 24), dtype=torch.float32, device=s.device)
    BLOCK_M = max(1, int(os.environ.get("MAGI2_MHC_BM", "32")))
    BLOCK_K = max(32, int(os.environ.get("MAGI2_MHC_BK", "128")))
    MHC_WARPS = max(1, int(os.environ.get("MAGI2_MHC_WARPS", "4")))
    MHC_STAGES = max(1, int(os.environ.get("MAGI2_MHC_STAGES", "2")))
    grid = (triton.cdiv(max(1, max_seg_len), BLOCK_M), num_modality)
    _mhc_rms_proj_kernel[grid](
        s_c,
        weight.contiguous(),
        bias.contiguous(),
        out,
        seg_starts,
        seg_lens,
        K=K,
        OUT_N=24,
        PAD_N=32,
        BLOCK_M=BLOCK_M,
        BLOCK_K=BLOCK_K,
        num_warps=MHC_WARPS,
        num_stages=MHC_STAGES,
    )
    return out


def mhc_params(h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    T = h.shape[0]
    h_post = torch.empty((T, 4), dtype=torch.bfloat16, device=h.device)
    h_res = torch.empty((T, 16), dtype=torch.bfloat16, device=h.device)
    mixw = torch.empty((T, 4), dtype=torch.bfloat16, device=h.device)
    _mhc_params_kernel[(triton.cdiv(T, 64),)](
        h,
        h_post,
        h_res,
        mixw,
        T,
        BLOCK_T=64,
        num_warps=4,
    )
    return h_post, h_res, mixw


def mhc_mix(s: torch.Tensor, mixw: torch.Tensor) -> torch.Tensor:
    T, _, C = s.shape
    out = torch.empty((T, C), dtype=torch.bfloat16, device=s.device)
    BLOCK_T, BLOCK_C = 4, 512
    grid = (triton.cdiv(T, BLOCK_T), triton.cdiv(C, BLOCK_C))
    _mhc_mix_kernel[grid](
        s,
        mixw,
        out,
        T,
        C=C,
        BLOCK_T=BLOCK_T,
        BLOCK_C=BLOCK_C,
        num_warps=4,
    )
    return out


def mhc_post(
    s: torch.Tensor, out: torch.Tensor, h_post: torch.Tensor, h_res: torch.Tensor, inplace: bool = True
) -> torch.Tensor:
    T, _, C = s.shape
    use_inplace = inplace and s.is_contiguous() and os.environ.get("MAGI2_MHC_INPLACE", "1") != "0"
    res = s if use_inplace else torch.empty_like(s)
    BLOCK_T, BLOCK_C = 8, 256
    grid = (triton.cdiv(T, BLOCK_T), triton.cdiv(C, BLOCK_C))
    _mhc_post_kernel[grid](
        s,
        out,
        h_post,
        h_res,
        res,
        T,
        C=C,
        BLOCK_T=BLOCK_T,
        BLOCK_C=BLOCK_C,
        num_warps=4,
    )
    return res


def fused_mhc_pre(h: torch.Tensor, s: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if HAS_TRITON and h.is_cuda:
        h_post, h_res, mixw = mhc_params(h)
        return h_post, h_res, mhc_mix(s, mixw)
    T, n, _ = s.shape
    pre, post, res = h.split([n, n, n * n], dim=-1)
    m = torch.softmax(res.view(T, n, n), dim=-1) + 1e-12
    for _ in range(20):
        m = m / (m.sum(dim=-2, keepdim=True) + 1e-12)
        m = m / (m.sum(dim=-1, keepdim=True) + 1e-12)
    mixed = torch.einsum("tn,tnc->tc", torch.sigmoid(pre).to(s.dtype).float(), s.float())
    return (2 * torch.sigmoid(post)).to(s.dtype), m.to(s.dtype), mixed.to(s.dtype)


def pack_qk_rope(
    qkv: torch.Tensor,
    qkv_stride: int,
    base_off: int,
    weight: torch.Tensor,
    rope: torch.Tensor,
    inv_perm: torch.Tensor,
    out: torch.Tensor,
    s0: int,
    s1: int,
    num_modality: int,
    h_total: int,
    h_per_rank: int,
    head_offset: int,
    n_packed_heads: int,
    n_rows: int,
    rope_dim: int,
    d_dim: int,
) -> None:
    half = rope_dim // 2
    block_half = triton.next_power_of_2(max(1, half))
    block_h = 8
    grid = (n_rows, triton.cdiv(h_total, block_h))
    _pack_qk_rope_kernel[grid](
        qkv,
        weight.contiguous(),
        rope,
        inv_perm,
        out,
        n_rows,
        s0,
        s1,
        QKV_STRIDE=qkv_stride,
        BASE_OFF=base_off,
        D=d_dim,
        BLOCK_HALF=block_half,
        HALF=half,
        ROPE_DIM=rope_dim,
        H_TOTAL=h_total,
        H_PER_RANK=h_per_rank,
        HEAD_OFFSET=head_offset,
        N_PACKED_HEADS=n_packed_heads,
        NUM_MODALITY=num_modality,
        BLOCK_H=block_h,
        EPS=1e-6,
        num_warps=4,
    )


def pack_v(
    qkv: torch.Tensor,
    qkv_stride: int,
    base_off: int,
    inv_perm: torch.Tensor,
    out: torch.Tensor,
    g_total: int,
    kv_per_rank: int,
    head_offset: int,
    n_packed_heads: int,
    n_rows: int,
    d_dim: int,
) -> None:
    block_h = 8
    block_d = triton.next_power_of_2(d_dim)
    grid = (n_rows, triton.cdiv(g_total, block_h))
    _pack_v_kernel[grid](
        qkv,
        inv_perm,
        out,
        n_rows,
        QKV_STRIDE=qkv_stride,
        BASE_OFF=base_off,
        D=d_dim,
        BLOCK_D=block_d,
        G_TOTAL=g_total,
        KV_PER_RANK=kv_per_rank,
        HEAD_OFFSET=head_offset,
        N_PACKED_HEADS=n_packed_heads,
        BLOCK_H=block_h,
        num_warps=4,
    )


def attn_sink_scale(
    x: torch.Tensor,
    lse: torch.Tensor,
    sinks: torch.Tensor,
    valid: int,
    total_rows: int,
    h_local: int,
    d_dim: int,
) -> torch.Tensor:
    out = torch.empty((total_rows, h_local, d_dim), dtype=x.dtype, device=x.device)
    block_r = 16
    block_d = triton.next_power_of_2(d_dim)
    _attn_sink_scale_kernel[(triton.cdiv(total_rows, block_r), h_local)](
        x,
        lse,
        sinks,
        out,
        valid,
        total_rows,
        H_LOCAL=h_local,
        D=d_dim,
        BLOCK_D=block_d,
        BLOCK_R=block_r,
        num_warps=4,
    )
    return out


def attn_epilogue(
    recv_out: torch.Tensor,
    perm: torch.Tensor,
    g: torch.Tensor,
    ws: int,
    rows: int,
    h_local: int,
    h_total: int,
    d_dim: int,
) -> torch.Tensor:
    out = torch.empty((rows, h_total * d_dim), dtype=torch.bfloat16, device=recv_out.device)
    block_r = 16
    block_d = triton.next_power_of_2(d_dim)
    _attn_epilogue_kernel[(triton.cdiv(rows, block_r), h_local, ws)](
        recv_out,
        perm,
        g,
        out,
        rows,
        H_LOCAL=h_local,
        H_TOTAL=h_total,
        D=d_dim,
        BLOCK_D=block_d,
        BLOCK_R=block_r,
        num_warps=4,
    )
    return out


def attn_gate_perm(
    x: torch.Tensor,
    perm: torch.Tensor,
    g: torch.Tensor,
    rows: int,
    h_total: int,
    d_dim: int,
) -> torch.Tensor:
    out = torch.empty((rows, h_total * d_dim), dtype=torch.bfloat16, device=x.device)
    block_r = 16
    block_d = triton.next_power_of_2(d_dim)
    _attn_gate_perm_kernel[(triton.cdiv(rows, block_r), h_total)](
        x,
        perm,
        g,
        out,
        rows,
        H_TOTAL=h_total,
        D=d_dim,
        BLOCK_D=block_d,
        BLOCK_R=block_r,
        num_warps=4,
    )
    return out


def quantize_act_fp8_group128(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    M, K = x.shape
    q = torch.empty((M, K), dtype=FP8_DTYPE, device=x.device)
    s = torch.empty((M, K // 128), dtype=torch.float32, device=x.device)
    if M:
        BLOCK_M = 64
        _quant_act_fp8_g128_kernel[(triton.cdiv(M, BLOCK_M), K // 128)](
            x,
            q,
            s,
            M,
            K=K,
            BLOCK_M=BLOCK_M,
            num_warps=4,
        )
    return q, s


def _select_chunk_h(S: int, eff_H: int, block_m: int = 64, top_k: int = 8, num_experts: int = 256) -> int:
    env_ch = os.environ.get("MAGI2_MOE_CHUNK_H", "").strip()
    ch = max(1, min(eff_H, int(env_ch))) if env_ch else min(4, max(1, eff_H))
    while ch > 1 and ((ch * S * top_k // block_m) + ch * num_experts) > 60000:
        ch -= 1
    return ch


def _prepare_chunk_schedule(
    x_chunk: torch.Tensor,
    probs_chunk: torch.Tensor,
    ids_chunk: torch.Tensor,
    num_experts: int,
    block_m: int = 64,
):
    S, cH, D = x_chunk.shape
    top_k = ids_chunk.shape[-1]
    cE = cH * num_experts
    head_offsets = (torch.arange(cH, device=x_chunk.device, dtype=ids_chunk.dtype) * num_experts)[:, None, None]
    glob_ids = (ids_chunk + head_offsets).reshape(-1)
    sorted_ids, order = torch.sort(glob_ids)

    sk = S * top_k
    h_idx = torch.div(order, sk, rounding_mode="floor")
    t_idx = torch.div(order % sk, top_k, rounding_mode="floor")
    dst_flat_idx = (h_idx * S + t_idx).contiguous()

    x_h_major = x_chunk.permute(1, 0, 2).contiguous().view(cH * S, D)
    inputs = x_h_major.index_select(0, dst_flat_idx).contiguous()
    weights = probs_chunk.reshape(-1).index_select(0, order).float().contiguous()

    counts = torch.zeros(cE, dtype=torch.int32, device=x_chunk.device)
    counts.scatter_add_(0, sorted_ids, torch.ones_like(sorted_ids, dtype=torch.int32))
    row_offsets = torch.zeros(cE + 1, dtype=torch.int32, device=x_chunk.device)
    torch.cumsum(counts, dim=0, out=row_offsets[1:])
    tiles = torch.div(counts + (block_m - 1), block_m, rounding_mode="floor")
    tile_offsets = torch.zeros(cE + 1, dtype=torch.int32, device=x_chunk.device)
    torch.cumsum(tiles, dim=0, out=tile_offsets[1:])
    max_tiles = (inputs.shape[0] // block_m) + cE
    inv_order = torch.empty_like(order)
    inv_order.scatter_(0, order, torch.arange(order.numel(), device=order.device, dtype=order.dtype))
    return inputs, weights, dst_flat_idx, counts, row_offsets, tile_offsets, max_tiles, cE, inv_order


def _prepare_chunk_schedule_preq(
    x_q: torch.Tensor,
    probs_chunk: torch.Tensor,
    ids_chunk: torch.Tensor,
    h0: int,
    num_experts: int,
    block_m: int = 64,
):
    S, lH, _ = x_q.shape
    cH = ids_chunk.shape[0]
    top_k = ids_chunk.shape[-1]
    cE = cH * num_experts
    head_offsets = (torch.arange(cH, device=x_q.device, dtype=ids_chunk.dtype) * num_experts)[:, None, None]
    glob_ids = (ids_chunk + head_offsets).reshape(-1)
    sorted_ids, order = torch.sort(glob_ids)

    sk = S * top_k
    h_idx = torch.div(order, sk, rounding_mode="floor")
    t_idx = torch.div(order % sk, top_k, rounding_mode="floor")
    src_rows = (t_idx * lH + (h0 + h_idx)).to(torch.int32).contiguous()
    weights = probs_chunk.reshape(-1).index_select(0, order).float().contiguous()

    counts = torch.zeros(cE, dtype=torch.int32, device=x_q.device)
    counts.scatter_add_(0, sorted_ids, torch.ones_like(sorted_ids, dtype=torch.int32))
    row_offsets = torch.zeros(cE + 1, dtype=torch.int32, device=x_q.device)
    torch.cumsum(counts, dim=0, out=row_offsets[1:])
    tiles = torch.div(counts + (block_m - 1), block_m, rounding_mode="floor")
    tile_offsets = torch.zeros(cE + 1, dtype=torch.int32, device=x_q.device)
    torch.cumsum(tiles, dim=0, out=tile_offsets[1:])
    max_tiles = (cH * S * top_k // block_m) + cE
    inv_order = torch.empty_like(order)
    inv_order.scatter_(0, order, torch.arange(order.numel(), device=order.device, dtype=order.dtype))
    return src_rows, weights, row_offsets, tile_offsets, max_tiles, cE, inv_order


def grouped_moe_fp8_forward(
    x: torch.Tensor,
    probs: torch.Tensor,
    ids: torch.Tensor,
    w_gate_up_fp8: torch.Tensor,
    s_gate_up: torch.Tensor,
    w_down_fp8: torch.Tensor,
    s_down: torch.Tensor,
    num_experts: int = 256,
    active_heads: Optional[int] = None,
    x_q: Optional[torch.Tensor] = None,
    x_s: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    prequantized = x_q is not None and x_s is not None
    S, lH, D = x_q.shape if prequantized else x.shape
    F_DIM = w_down_fp8.shape[2]
    eff_H = lH if active_heads is None else min(lH, active_heads)

    if not prequantized and not (HAS_TRITON and x.is_cuda):
        out_cpu = torch.zeros((S, lH, D), dtype=torch.float32, device=x.device)
        for h in range(eff_H):
            for e in range(num_experts):
                mask = ids[h] == e
                if not mask.any():
                    continue
                tok_idx, k_idx = mask.nonzero(as_tuple=True)
                rows = x[tok_idx, h]
                ge = h * num_experts + e
                wgu = dequantize_fp8_group128_ref(w_gate_up_fp8[ge : ge + 1], s_gate_up[ge : ge + 1])[0]
                wd = dequantize_fp8_group128_ref(w_down_fp8[ge : ge + 1], s_down[ge : ge + 1])[0]
                gu = rows.float() @ wgu.float().t()
                gate, up = gu[:, :F_DIM].clamp(max=7.0), gu[:, F_DIM:].clamp(-7.0, 7.0)
                hid = (gate * torch.sigmoid(1.702 * gate) * (up + 1.0)).to(x.dtype)
                y = (hid.float() @ wd.float().t()).to(x.dtype).float() * probs[h, tok_idx, k_idx][:, None]
                out_cpu[:, h].index_add_(0, tok_idx, y)
        return out_cpu.to(x.dtype)

    # Pre-quantize routed activations once (eliminating per-N-tile redundant activation quantization), use native
    # SM90 FP8 TensorCores on W_gate_up, and replace atomic scatter-adds with a deterministic top-k reduction.
    device = x_q.device if prequantized else x.device
    use_gu_fp8_tc = _can_use_fp8_tc(device, "MAGI2_FP8_W8A8_TC", "1") and (D % 128 == 0)
    use_dn_fp8_tc = _can_use_fp8_tc(device, "MAGI2_FP8_DOWN_TC", "1") and (F_DIM % 128 == 0)
    BLOCK_M = max(1, int(os.environ.get("MAGI2_FP8_BM", "64")))
    BLOCK_N_GU = int(os.environ.get("MAGI2_FP8_GU_BN", "128"))
    BLOCK_N_DN = int(os.environ.get("MAGI2_FP8_DN_BN", "128"))
    if use_dn_fp8_tc and BLOCK_N_GU not in (64, 128):
        raise ValueError(f"MAGI2_FP8_GU_BN={BLOCK_N_GU} must be 64 or 128 when down uses FP8 TensorCores")
    GU_WARPS = int(os.environ.get("MAGI2_FP8_GU_WARPS", "8"))
    DN_WARPS = int(os.environ.get("MAGI2_FP8_DN_WARPS", "4"))
    GU_STAGES = int(os.environ.get("MAGI2_FP8_GU_STAGES", "3"))
    DN_STAGES = int(os.environ.get("MAGI2_FP8_DN_STAGES", "3"))
    chunk_h = _select_chunk_h(S, eff_H)
    out = torch.zeros((S, lH, D), dtype=torch.bfloat16, device=device)
    top_k = ids.shape[-1]

    for h0 in range(0, eff_H, chunk_h):
        h1 = min(eff_H, h0 + chunk_h)
        cH = h1 - h0
        if prequantized:
            assert x_q is not None and x_s is not None
            (
                src_rows,
                weights,
                row_offsets,
                tile_offsets,
                max_tiles,
                cE,
                inv_order,
            ) = _prepare_chunk_schedule_preq(
                x_q, probs[h0:h1], ids[h0:h1], h0, num_experts=num_experts, block_m=BLOCK_M
            )
            M_c = cH * S * top_k
            gu_a = x_q.view(-1, D)
            gu_as = x_s.view(-1, x_s.shape[-1])
            gu_src = src_rows
        else:
            inputs, weights, dst_flat_idx, _, row_offsets, tile_offsets, max_tiles, cE, inv_order = (
                _prepare_chunk_schedule(
                    x[:, h0:h1], probs[h0:h1], ids[h0:h1], num_experts=num_experts, block_m=BLOCK_M
                )
            )
            M_c = inputs.shape[0]
            inputs_q, inputs_s = quantize_act_fp8_group128(inputs)
            del inputs
            gu_a = inputs_q
            gu_as = inputs_s
            gu_src = row_offsets
        if use_dn_fp8_tc:
            hidden = torch.empty((M_c, F_DIM), dtype=FP8_DTYPE, device=device)
            hidden_s = torch.empty((M_c, F_DIM // BLOCK_N_GU), dtype=torch.float32, device=device)
        else:
            hidden = torch.empty((M_c, F_DIM), dtype=torch.bfloat16, device=device)
            hidden_s = gu_as
        down_out = torch.empty((M_c, D), dtype=torch.bfloat16, device=device)
        exp_base = h0 * num_experts

        _grouped_fp8_gate_up_preq_kernel[(F_DIM // BLOCK_N_GU, max_tiles)](
            gu_a,
            gu_as,
            w_gate_up_fp8,
            s_gate_up,
            hidden,
            hidden_s,
            row_offsets,
            tile_offsets,
            gu_src,
            exp_base,
            NUM_EXPERTS=cE,
            F_DIM=F_DIM,
            K_DIM=D,
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N_GU,
            BLOCK_K=128,
            USE_FP8_TC=use_gu_fp8_tc,
            QUANT_OUT_FP8=use_dn_fp8_tc,
            INDIRECT_A=prequantized,
            num_warps=GU_WARPS,
            num_stages=GU_STAGES,
        )
        _grouped_fp8_down_store_kernel[(D // BLOCK_N_DN, max_tiles)](
            hidden,
            hidden_s,
            w_down_fp8,
            s_down,
            down_out,
            row_offsets,
            tile_offsets,
            exp_base,
            NUM_EXPERTS=cE,
            D_DIM=D,
            F_DIM=F_DIM,
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N_DN,
            BLOCK_K=128,
            USE_FP8_TC=use_dn_fp8_tc,
            ACT_GROUP=BLOCK_N_GU,
            num_warps=DN_WARPS,
            num_stages=DN_STAGES,
        )
        _scatter_sum_topk_kernel[(triton.cdiv(S, 8), cH, triton.cdiv(D, 256))](
            down_out,
            weights,
            inv_order,
            out,
            S,
            lH,
            h0,
            D=D,
            TOP_K=top_k,
            BLOCK_R=8,
            BLOCK_D=256,
            num_warps=4,
        )
        del weights, hidden, down_out, inv_order
        if prequantized:
            del src_rows
        else:
            del inputs_q, inputs_s, dst_flat_idx

    return out


def _prepare_padded_chunk_schedule(
    x_chunk: torch.Tensor,
    probs_chunk: torch.Tensor,
    ids_chunk: torch.Tensor,
    num_experts: int,
    align: int = 8,
):
    """Sort assignments by `(head, expert)` and round every expert group up to `align` rows for CUTLASS grouped_mm."""
    S, cH, D = x_chunk.shape
    top_k = ids_chunk.shape[-1]
    cE = cH * num_experts
    head_offsets = (torch.arange(cH, device=x_chunk.device, dtype=ids_chunk.dtype) * num_experts)[:, None, None]
    glob_ids = (ids_chunk + head_offsets).reshape(-1)
    sorted_ids, order = torch.sort(glob_ids)

    sk = S * top_k
    h_idx = torch.div(order, sk, rounding_mode="floor")
    t_idx = torch.div(order % sk, top_k, rounding_mode="floor")
    dst_flat_idx = (h_idx * S + t_idx).contiguous()

    x_h_major = x_chunk.permute(1, 0, 2).contiguous().view(cH * S, D)
    real_inputs = x_h_major.index_select(0, dst_flat_idx)
    weights = probs_chunk.reshape(-1).index_select(0, order).float().contiguous()

    counts = torch.bincount(sorted_ids, minlength=cE).to(torch.int32)
    real_ends = torch.cumsum(counts, dim=0, dtype=torch.int32)
    real_starts = real_ends - counts
    padded_counts = ((counts + (align - 1)) // align) * align
    padded_ends = torch.cumsum(padded_counts, dim=0, dtype=torch.int32)
    padded_starts = padded_ends - padded_counts

    seq = torch.arange(real_inputs.shape[0], device=x_chunk.device, dtype=torch.int32)
    src_starts = real_starts.index_select(0, sorted_ids)
    dst_starts = padded_starts.index_select(0, sorted_ids)
    padded_positions = dst_starts + seq - src_starts

    m_bound = real_inputs.shape[0] + cE * (align - 1)
    inputs = torch.zeros((m_bound, D), dtype=x_chunk.dtype, device=x_chunk.device)
    inputs.index_copy_(0, padded_positions.long(), real_inputs)
    del real_inputs
    return inputs, weights, dst_flat_idx, padded_positions, padded_ends, cE


def _pick_unpack_block_k(k_dim: int, max_k: int) -> int:
    for cand in (max_k, 1024, 512, 256, 128, 64):
        if cand <= k_dim and k_dim % cand == 0:
            return cand
    raise ValueError(f"unsupported unpack K dimension {k_dim}")


def _grouped_moe_w4_run_chunk(
    x_chunk: torch.Tensor,
    probs_chunk: torch.Tensor,
    ids_chunk: torch.Tensor,
    q_gate_up: torch.Tensor,
    s_gate_up: torch.Tensor,
    z_gate_up: torch.Tensor,
    q_down: torch.Tensor,
    s_down: torch.Tensor,
    z_down: torch.Tensor,
    h0: int,
    cH: int,
    num_experts: int,
    out: torch.Tensor,
    w_buf: torch.Tensor,
) -> None:
    S, _, D = x_chunk.shape
    F_DIM = q_down.shape[2] * 8
    group_size = D // s_gate_up.shape[-1]
    inputs, weights, dst_flat_idx, padded_positions, padded_ends, cE = _prepare_padded_chunk_schedule(
        x_chunk, probs_chunk, ids_chunk, num_experts, align=8
    )
    m_bound = inputs.shape[0]

    w_gu = w_buf[: cE * 2 * F_DIM * D].view(cE, 2 * F_DIM, D)
    total_gu_rows = cE * 2 * F_DIM
    bk_gu = _pick_unpack_block_k(D, 512)
    _w4_unpack_to_bf16_kernel[((total_gu_rows + 15) // 16, (D + bk_gu - 1) // bk_gu)](
        q_gate_up[h0 * num_experts :],
        s_gate_up[h0 * num_experts :],
        z_gate_up[h0 * num_experts :],
        w_gu,
        total_gu_rows,
        K_DIM=D,
        K8=D // 8,
        G_K=D // group_size,
        GROUP_SIZE=group_size,
        BLOCK_N=16,
        BLOCK_K=bk_gu,
        num_warps=8,
        num_stages=2,
    )
    gu = torch._grouped_mm(inputs, w_gu.transpose(-2, -1), offs=padded_ends)
    del inputs, w_gu

    _w4_swiglu7_inplace_kernel[((m_bound + 63) // 64, (F_DIM + 127) // 128)](
        gu,
        m_bound,
        F_DIM=F_DIM,
        BLOCK_M=64,
        BLOCK_N=128,
        num_warps=8,
        num_stages=2,
    )

    w_dn = w_buf[: cE * D * F_DIM].view(cE, D, F_DIM)
    total_dn_rows = cE * D
    bk_dn = _pick_unpack_block_k(F_DIM, 2048)
    _w4_unpack_to_bf16_kernel[((total_dn_rows + 15) // 16, (F_DIM + bk_dn - 1) // bk_dn)](
        q_down[h0 * num_experts :],
        s_down[h0 * num_experts :],
        z_down[h0 * num_experts :],
        w_dn,
        total_dn_rows,
        K_DIM=F_DIM,
        K8=F_DIM // 8,
        G_K=F_DIM // group_size,
        GROUP_SIZE=group_size,
        BLOCK_N=16,
        BLOCK_K=bk_dn,
        num_warps=8,
        num_stages=2,
    )
    hidden = gu[:, :F_DIM]
    y = torch._grouped_mm(hidden, w_dn.transpose(-2, -1), offs=padded_ends)
    del gu, hidden, w_dn

    out_chunk = torch.zeros((cH * S, D), dtype=torch.float32, device=x_chunk.device)
    scatter_bn = 128 if D % 128 == 0 else 64
    _w4_scatter_weighted_kernel[((weights.shape[0] + 31) // 32, (D + scatter_bn - 1) // scatter_bn)](
        y,
        padded_positions,
        dst_flat_idx,
        weights,
        out_chunk,
        weights.shape[0],
        D_DIM=D,
        BLOCK_M=32,
        BLOCK_N=scatter_bn,
        num_warps=4,
        num_stages=2,
    )
    out[:, h0 : h0 + cH].copy_(out_chunk.view(cH, S, D).permute(1, 0, 2).to(x_chunk.dtype))
    del y, out_chunk


def grouped_moe_w4_forward(
    x: torch.Tensor,
    probs: torch.Tensor,
    ids: torch.Tensor,
    q_gate_up: torch.Tensor,
    s_gate_up: torch.Tensor,
    z_gate_up: torch.Tensor,
    q_down: torch.Tensor,
    s_down: torch.Tensor,
    z_down: torch.Tensor,
    num_experts: int = 256,
    active_heads: Optional[int] = None,
) -> torch.Tensor:
    S, lH, D = x.shape
    F_DIM = q_down.shape[2] * 8
    group_size = D // s_gate_up.shape[-1]
    eff_H = lH if active_heads is None else min(lH, active_heads)

    if not (HAS_TRITON and x.is_cuda):
        out_cpu = torch.zeros((S, lH, D), dtype=torch.float32, device=x.device)
        for h in range(eff_H):
            for e in range(num_experts):
                mask = ids[h] == e
                if not mask.any():
                    continue
                tok_idx, k_idx = mask.nonzero(as_tuple=True)
                rows = x[tok_idx, h]
                ge = h * num_experts + e
                wgu = dequantize_w4_asym_ref(
                    q_gate_up[ge : ge + 1], s_gate_up[ge : ge + 1], z_gate_up[ge : ge + 1]
                )[0]
                wd = dequantize_w4_asym_ref(
                    q_down[ge : ge + 1], s_down[ge : ge + 1], z_down[ge : ge + 1]
                )[0]
                gu = rows.float() @ wgu.float().t()
                gate, up = gu[:, :F_DIM].clamp(max=7.0), gu[:, F_DIM:].clamp(-7.0, 7.0)
                hid = (gate * torch.sigmoid(1.702 * gate) * (up + 1.0)).to(x.dtype)
                y = (hid.float() @ wd.float().t()).to(x.dtype).float() * probs[h, tok_idx, k_idx][:, None]
                out_cpu[:, h].index_add_(0, tok_idx, y)
        return out_cpu.to(x.dtype)

    if _can_use_grouped_mm(x.device):
        raw_chunk_h = os.environ.get("MAGI2_W4_CHUNK_H", "").strip()
        chunk_h = max(1, min(eff_H, int(raw_chunk_h))) if raw_chunk_h else min(1 if S > 30000 else 2, eff_H)
        out = torch.zeros((S, lH, D), dtype=x.dtype, device=x.device)
        max_cE = chunk_h * num_experts
        w_buf = torch.empty((max_cE * 2 * F_DIM * D,), dtype=torch.bfloat16, device=x.device)
        for h0 in range(0, eff_H, chunk_h):
            h1 = min(eff_H, h0 + chunk_h)
            cH = h1 - h0
            _grouped_moe_w4_run_chunk(
                x[:, h0:h1],
                probs[h0:h1],
                ids[h0:h1],
                q_gate_up,
                s_gate_up,
                z_gate_up,
                q_down,
                s_down,
                z_down,
                h0,
                cH,
                num_experts,
                out,
                w_buf,
            )
        del w_buf
        return out

    # Default W4A16 (`MAGI2_W4_GU_FP8_TC=0`) for highest 16-step trajectory fidelity; RBA loop can test `=1` (`W4A8`)
    use_gu_fp8_tc = _can_use_fp8_tc(x.device, "MAGI2_W4_GU_FP8_TC", "0")
    use_dn_fp8_tc = _can_use_fp8_tc(x.device, "MAGI2_W4_DN_FP8_TC", "0")
    BLOCK_M, BLOCK_N = 64, 64
    chunk_h = _select_chunk_h(S, eff_H)
    out = torch.zeros((S, lH, D), dtype=x.dtype, device=x.device)

    for h0 in range(0, eff_H, chunk_h):
        h1 = min(eff_H, h0 + chunk_h)
        cH = h1 - h0
        inputs, weights, dst_flat_idx, _, row_offsets, tile_offsets, max_tiles, cE, _ = _prepare_chunk_schedule(
            x[:, h0:h1], probs[h0:h1], ids[h0:h1], num_experts=num_experts, block_m=BLOCK_M
        )
        M_c = inputs.shape[0]
        hidden = torch.empty((M_c, F_DIM), dtype=torch.bfloat16, device=x.device)
        out_chunk = torch.zeros((cH * S, D), dtype=torch.float32, device=x.device)
        exp_base = h0 * num_experts

        _grouped_w4_gate_up_swiglu_kernel[(max_tiles, F_DIM // BLOCK_N)](
            inputs,
            q_gate_up,
            s_gate_up,
            z_gate_up,
            hidden,
            row_offsets,
            tile_offsets,
            exp_base,
            NUM_EXPERTS=cE,
            F_DIM=F_DIM,
            K_DIM=D,
            GROUP_SIZE=group_size,
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
            USE_FP8_TC=use_gu_fp8_tc,
            num_warps=4,
            num_stages=2,
        )
        _grouped_w4_down_atomic_kernel[(max_tiles, D // BLOCK_N)](
            hidden,
            q_down,
            s_down,
            z_down,
            weights,
            dst_flat_idx,
            out_chunk,
            row_offsets,
            tile_offsets,
            exp_base,
            NUM_EXPERTS=cE,
            D_DIM=D,
            F_DIM=F_DIM,
            GROUP_SIZE=group_size,
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
            USE_FP8_TC=use_dn_fp8_tc,
            num_warps=4,
            num_stages=2,
        )
        out[:, h0:h1].copy_(out_chunk.view(cH, S, D).permute(1, 0, 2).to(x.dtype))
        del inputs, weights, dst_flat_idx, hidden, out_chunk

    return out
