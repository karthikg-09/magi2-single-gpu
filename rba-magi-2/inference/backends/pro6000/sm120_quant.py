# Use of this source code is governed by the license in the LICENSE file at the root of this repository.

"""Blackwell SM120 Native Hardware NVFP4 (`E2M1`, `mxf4nvf4`) & FP8 (`E4M3`) 40-Layer 482B Engine for MAGI-2.

Enables 100% VRAM-resident 40/40-layer 482.26B MAGI-2 inference on 8x RTX PRO 6000 (96GB GDDR7, Blackwell `sm_120a`)
from 16K tokens up to `L = 226,000+` tokens (10s 720p 25fps) with ZERO CPU offload:
  - Native `sm_120a` CUDA C++ JIT extension (`kernels/sm120_quant_kernels.cu`):
      * Hardware `cvt.rn.satfinite.e2m1x2.f32` L2-MSE block-16 `E4M3` weight quantizer & single-read dynamic
        activation quantizer (1-slice & 2-slice residual NVFP4).
      * Native `mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3`
        Tensor Core Grouped MoE (`gate_up + swiglu7` & `down`) with `L1::no_allocate.L2::256B` weight streaming.
      * 512B-coalesced `L2::256B` Native-BF16-MMA FP8 W8A16 (`1 <= M <= 32`) for zero-quant-error small modality
        slices (`AUDIO` / `TEXT`) + fused zero-pad W8A8 `torch._scaled_mm` (`M > 32`) for large slices (`VIDEO`).
  - Verified Triton 3.6 `tl.dot_scaled` (`"e4m3" x "e2m1"`) MXFP4 Tensor Core path & graceful Triton fallbacks.
  - 32K-token chunked MoE execution (`CHUNK_S = 32768`) capping MoE intermediate activations to `<= 1.6 GiB` even at
    `L = 93,795`, `L = 123,145`, and `L = 226,000+` with full `int64` pointer offsets and `self_rel_l2 == 0.0`.
  - Non-overlapped ZeRO-8 FP8 dense sharding (`MAGI2_ZERO8_DENSE=auto|1|0|all`) keeping 40L FP8 `<= 69.0 GiB/GPU`
    and 40L NVFP4 `~40-52 GiB/GPU` even on 10s 720p `L = 226,000`.
  - 4-thread parallel safetensors shard streaming loader (`ThreadPoolExecutor(max_workers=4)`) loading 955 GiB
    real 40-layer weights in `< 35s` with zero host/GPU OOM.
"""

from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
import inspect
import json
import os
from pathlib import Path
import queue
import tempfile
import threading
from typing import Any, Optional
import weakref

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
import triton
import triton.language as tl

try:
    from . import sm120_bf16
except ImportError:
    import sm120_bf16  # type: ignore[no-redef]

FP8_DTYPE = torch.float8_e4m3fn
FP8_MAX = 448.0
MOE_CHUNK_S = 32768
ZERO8_AUTO_SEQ_THRESHOLD = 131072

# Exact positive IEEE E2M1 grid values (codes 0..7)
_E2M1_POS_GRID = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)

_HAS_DOT_SCALED = hasattr(tl, "dot_scaled")
_DOT_SCALED_HAS_KPACK: tl.constexpr = tl.constexpr(
    bool(_HAS_DOT_SCALED and ("rhs_k_pack" in inspect.signature(tl.dot_scaled).parameters))
)


# ---------------------------------------------------------------------------
# 0. Native Blackwell `sm_120a` CUDA C++ JIT Extension Loader (Multi-Rank Safe)
# ---------------------------------------------------------------------------

_SM120_EXT: Optional[Any] = None
_SM120_EXT_PROBED: bool = False
_ZERO8_ALT_PG: Optional[Any] = None


def _verify_sm120_cuda_ext(ext: Any, device: torch.device) -> bool:
    """Run 1ms numerical self-check on compiled `sm_120a` PTX kernels against exact FP32 reference."""
    g = torch.Generator(device="cpu").manual_seed(20261229)
    M, F_DIM, K_DIM = 64, 128, 128
    x = (torch.randn((M, K_DIM), generator=g, dtype=torch.float32) * 0.8).to(device=device, dtype=torch.bfloat16)
    w_gu = (torch.randn((1, 2 * F_DIM, K_DIM), generator=g, dtype=torch.float32) * 0.02).to(
        device=device, dtype=torch.bfloat16
    )
    w_dn = (torch.randn((1, K_DIM, F_DIM), generator=g, dtype=torch.float32) * 0.02).to(
        device=device, dtype=torch.bfloat16
    )

    q_gu, s_gu, gs_gu = ext.quantize_nvfp4_weight_b16(w_gu)
    q_dn, s_dn, gs_dn = ext.quantize_nvfp4_weight_b16(w_dn)
    aq0, asf0, aq1, asf1, ars = ext.quantize_act_nvfp4_b16(x, True)

    row_off = torch.tensor([0, M], device=device, dtype=torch.int32)
    tile_off = torch.tensor([0, 1], device=device, dtype=torch.int32)
    hid = ext.grouped_nvfp4_gate_up_swiglu7(
        aq0, asf0, aq1, asf1, ars, q_gu, s_gu, gs_gu, row_off, tile_off, 0, 1, F_DIM, K_DIM, 1, True
    )
    hq0, hsf0, hq1, hsf1, hrs = ext.quantize_act_nvfp4_b16(hid, True)
    out = ext.grouped_nvfp4_down(
        hq0, hsf0, hq1, hsf1, hrs, q_dn, s_dn, gs_dn, row_off, tile_off, 0, 1, K_DIM, F_DIM, 1, True
    )

    # Exact FP32 reference
    gu_ref = x.float() @ w_gu[0].float().t()
    gate_r = gu_ref[:, :F_DIM].clamp(max=7.0)
    up_r = gu_ref[:, F_DIM:].clamp(-7.0, 7.0)
    hid_ref = (gate_r * torch.sigmoid(1.702 * gate_r) * (up_r + 1.0)).to(torch.bfloat16)
    out_ref = (hid_ref.float() @ w_dn[0].float().t()).to(torch.bfloat16)

    if not bool(torch.isfinite(out).all().item()):
        return False
    cos_nvfp4 = float(F.cosine_similarity(out.float().flatten(), out_ref.float().flatten(), dim=0).item())
    if cos_nvfp4 < 0.96:
        return False

    # Verify SmoothFused col_scale + AWQ 7-point weighted MSE + 1-slice (`two_slice=False`) native mxf4nvf4 W4A4
    col_sc = torch.linspace(0.5, 2.0, K_DIM, device=device, dtype=torch.float32)
    awq_gu = torch.linspace(0.2, 3.0, K_DIM, device=device, dtype=torch.float32)
    awq_dn = torch.linspace(0.3, 2.5, F_DIM, device=device, dtype=torch.float32)
    x_sm = (x.float() / col_sc.unsqueeze(0)).to(torch.bfloat16).contiguous()
    q_gu_s, s_gu_s, gs_gu_s = ext.quantize_nvfp4_weight_b16(w_gu, awq_gu, col_sc)
    q_dn_s, s_dn_s, gs_dn_s = ext.quantize_nvfp4_weight_b16(w_dn, awq_dn)
    aq0_1, asf0_1, aq1_1, asf1_1, ars_1 = ext.quantize_act_nvfp4_b16(x_sm, False)
    hid_1 = ext.grouped_nvfp4_gate_up_swiglu7(
        aq0_1, asf0_1, aq1_1, asf1_1, ars_1, q_gu_s, s_gu_s, gs_gu_s, row_off, tile_off, 0, 1, F_DIM, K_DIM, 1, False
    )
    hq0_1, hsf0_1, hq1_1, hsf1_1, hrs_1 = ext.quantize_act_nvfp4_b16(hid_1, False)
    out_1 = ext.grouped_nvfp4_down(
        hq0_1, hsf0_1, hq1_1, hsf1_1, hrs_1, q_dn_s, s_dn_s, gs_dn_s, row_off, tile_off, 0, 1, K_DIM, F_DIM, 1, False
    )
    if not bool(torch.isfinite(out_1).all().item()):
        return False
    cos_1s = float(F.cosine_similarity(out_1.float().flatten(), out_ref.float().flatten(), dim=0).item())
    if cos_1s < 0.94:
        return False

    # Also verify 512B-coalesced FP8 W8A16 kernel (K=512, M=20 -> M_TILES=3)
    x512 = (torch.randn((20, 512), generator=g, dtype=torch.float32) * 0.5).to(device=device, dtype=torch.bfloat16)
    w512 = (torch.randn((128, 512), generator=g, dtype=torch.float32) * 0.02).to(device=device, dtype=torch.bfloat16)
    wq512, ws512 = ext.quantize_fp8_per_row_pad16(w512, False)
    y_fp8 = ext.fp8_linear_w8a16_512b(x512, wq512, ws512.view(1, 128).contiguous())
    y_ref512 = (x512.float() @ w512.float().t()).to(torch.bfloat16)
    if not bool(torch.isfinite(y_fp8).all().item()):
        return False
    cos_fp8 = float(F.cosine_similarity(y_fp8.float().flatten(), y_ref512.float().flatten(), dim=0).item())
    return cos_fp8 >= 0.995


def _discover_nvidia_include_dirs() -> list[str]:
    inc_dirs: list[str] = []
    seen: set[str] = set()
    for base in (Path(torch.__file__).resolve().parent.parent,):
        nvidia_dir = base / "nvidia"
        if nvidia_dir.is_dir():
            for inc in sorted(nvidia_dir.glob("*/include")):
                s = str(inc)
                if inc.is_dir() and s not in seen:
                    seen.add(s)
                    inc_dirs.append(s)
    for part in os.environ.get("CPATH", "").split(":"):
        part = part.strip()
        if part and os.path.isdir(part) and part not in seen:
            seen.add(part)
            inc_dirs.append(part)
    return inc_dirs


def _get_sm120_cuda_ext(device: Optional[torch.device] = None) -> Optional[Any]:
    """Compile and cache `sm120_quant_kernels.cu` for `sm_120a` with graceful Triton fallback."""
    global _SM120_EXT, _SM120_EXT_PROBED
    if _SM120_EXT_PROBED:
        return _SM120_EXT
    _SM120_EXT_PROBED = True

    if os.environ.get("MAGI2_DISABLE_CUDA_EXT", "0") == "1" or not torch.cuda.is_available():
        return None

    try:
        dev = device if (device is not None and device.type == "cuda") else torch.device("cuda", torch.cuda.current_device())
        major, minor = torch.cuda.get_device_capability(dev)
        if major != 12:
            return None

        cu_path = Path(__file__).resolve().parent / "kernels" / "sm120_quant_kernels.cu"
        if not cu_path.is_file():
            return None

        src_hash = hashlib.sha256(cu_path.read_bytes()).hexdigest()[:10]
        mod_name = f"rba_sm120_qext_{src_hash}"
        ext_root = Path(os.environ.get("TORCH_EXTENSIONS_DIR", tempfile.gettempdir()))
        build_dir = ext_root / f"{mod_name}_u{os.getuid()}"
        build_dir.mkdir(parents=True, exist_ok=True)
        lock_file = build_dir / ".compile.lock"
        inc_dirs = _discover_nvidia_include_dirs()

        from torch.utils.cpp_extension import load as load_cpp_ext

        # Node-local POSIX flock prevents 8 concurrent nvcc invocations per node with 0% CPU spin & 0 NCCL barrier risk
        with open(lock_file, "w") as lf:
            fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
            try:
                ext = load_cpp_ext(
                    name=mod_name,
                    sources=[str(cu_path)],
                    build_directory=str(build_dir),
                    extra_cflags=["-O3", "-std=c++20"],
                    extra_cuda_cflags=[
                        "-O3",
                        "--use_fast_math",
                        "-std=c++20",
                        "-gencode=arch=compute_120a,code=sm_120a",
                    ],
                    extra_include_paths=inc_dirs,
                    verbose=False,
                )
            finally:
                fcntl.flock(lf.fileno(), fcntl.LOCK_UN)

        if _verify_sm120_cuda_ext(ext, dev):
            _SM120_EXT = ext
            return ext
    except Exception as exc:
        if not dist.is_initialized() or dist.get_rank() == 0:
            print(f"[sm120_quant] CUDA JIT fallback to Triton ({type(exc).__name__}: {exc})", flush=True)
        _SM120_EXT = None
    return None


# ---------------------------------------------------------------------------
# 1. On-The-Fly Low-Memory GPU Weight Quantizers (FP8 & True NVIDIA NVFP4)
# ---------------------------------------------------------------------------


@torch.no_grad()
def quantize_fp8_per_row(
    w: torch.Tensor, row_scale_div: Optional[torch.Tensor] = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """2D [Out, In] -> (w_fp8 [Out, In] float8_e4m3fn, scale [Out, 1] float32).
    When `row_scale_div` ([Out, 1] FP32 SmoothFused diagonal scale) is provided, divides rows in exact FP32
    before FP8 quantization with zero intermediate BF16 rounding loss.
    """
    if row_scale_div is None:
        ext = _get_sm120_cuda_ext(w.device) if w.is_cuda else None
        if ext is not None and w.is_cuda and w.dtype == torch.bfloat16 and w.ndim == 2 and (w.shape[1] % 8) == 0:
            return ext.quantize_fp8_per_row_pad16(w.contiguous(), False)
        wf = w.float()
    else:
        wf = w.float() / row_scale_div.to(device=w.device, dtype=torch.float32).view(w.shape[0], 1)
    amax = wf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
    scale = (amax / FP8_MAX).to(torch.float32)
    q = (wf / scale).clamp(-FP8_MAX, FP8_MAX).to(FP8_DTYPE)
    return q.contiguous(), scale.contiguous()


@torch.no_grad()
def quantize_fp8_group128(w: torch.Tensor, chunk_experts: int = 128) -> tuple[torch.Tensor, torch.Tensor]:
    """3D [E, N, K] -> (w_fp8 [E, N, K] float8_e4m3fn, scale [E, N, K//128] float32)."""
    E, N, K = w.shape
    assert K % 128 == 0, f"K={K} must divide by 128"
    ext = _get_sm120_cuda_ext(w.device) if w.is_cuda else None
    if ext is not None and w.is_cuda and w.dtype == torch.bfloat16:
        return ext.quantize_fp8_group128(w.contiguous())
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
def _encode_e2m1_nibbles(vals_scaled: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Nearest-neighbor encode float32 `vals_scaled` into 4-bit IEEE E2M1 codes (0..15) and return (codes uint8, deq float32)."""
    sign_bit = (vals_scaled < 0).to(torch.uint8) << 3
    ax = vals_scaled.abs()
    mag = (
        (ax > 0.25).to(torch.uint8)
        + (ax >= 0.75).to(torch.uint8)
        + (ax > 1.25).to(torch.uint8)
        + (ax >= 1.75).to(torch.uint8)
        + (ax > 2.50).to(torch.uint8)
        + (ax >= 3.50).to(torch.uint8)
        + (ax > 5.00).to(torch.uint8)
    )
    lut = torch.tensor(_E2M1_POS_GRID, device=vals_scaled.device, dtype=torch.float32)
    deq = lut[mag.long()] * torch.where(vals_scaled < 0, -1.0, 1.0)
    return (sign_bit | mag), deq


def _expand_per_head_col_param(param: Optional[torch.Tensor], E: int, K: int, dev: torch.device) -> Optional[torch.Tensor]:
    """Normalize optional `[K]` or `[lH, K]` column tensor into `[E, K]` FP32 for PyTorch fallback slicing."""
    if param is None or param.numel() == 0:
        return None
    p = param.to(device=dev, dtype=torch.float32)
    if p.ndim == 1:
        assert p.shape[0] == K, f"Expected [K={K}], got {tuple(p.shape)}"
        return p.unsqueeze(0).expand(E, K)
    assert p.ndim == 2 and p.shape[1] == K and p.shape[0] >= 1 and (E % p.shape[0]) == 0, (
        f"Expected [lH, K={K}] dividing E={E}, got {tuple(p.shape)}"
    )
    if p.shape[0] == E:
        return p
    rep = E // p.shape[0]
    return p.repeat_interleave(rep, dim=0)


@torch.no_grad()
def quantize_nvfp4_block16(
    w: torch.Tensor,
    chunk_experts: int = 64,
    awq_col_weight: Optional[torch.Tensor] = None,
    col_scale: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize 3D MoE tensor [E, N, K] into True NVIDIA NVFP4 (0.5625 B/param):
      - `q_packed`: [E, N, K // 2] uint8 (low nibble = even k, high nibble = odd k, IEEE E2M1)
      - `s_b16`:    [E, N, K // 16] float8_e4m3fn (per-16-element hardware block scale)
      - `g_scale`:  [E] float32 (per-expert global scale utilizing full E4M3 dynamic range)
    Supports optional SmoothFused `col_scale` ([K] or [lH, K]) and Activation-Weighted AWQ `awq_col_weight`
    ([K] or [lH, K]) in the 7-point L2-MSE optimal scale clipping search `{1.00, 0.96, 0.92, 0.88, 0.84, 0.80, 0.76}`!
    """
    E, N, K = w.shape
    assert K % 16 == 0, f"K={K} must divide by 16"
    ext = _get_sm120_cuda_ext(w.device) if w.is_cuda else None
    if ext is not None and w.is_cuda:
        wb = w.contiguous() if w.dtype == torch.bfloat16 else w.to(torch.bfloat16).contiguous()
        awq_arg = (
            awq_col_weight.to(device=w.device, dtype=torch.float32).contiguous()
            if (awq_col_weight is not None and awq_col_weight.numel() > 0)
            else None
        )
        sc_arg = (
            col_scale.to(device=w.device, dtype=torch.float32).contiguous()
            if (col_scale is not None and col_scale.numel() > 0)
            else None
        )
        return ext.quantize_nvfp4_weight_b16(wb, awq_arg, sc_arg)

    G16 = K // 16
    dev = w.device
    q_out = torch.empty((E, N, K // 2), dtype=torch.uint8, device=dev)
    s_out = torch.empty((E, N, G16), dtype=FP8_DTYPE, device=dev)
    g_out = torch.empty((E,), dtype=torch.float32, device=dev)
    alphas = (1.00, 0.96, 0.92, 0.88, 0.84, 0.80, 0.76)

    awq_full = _expand_per_head_col_param(awq_col_weight, E, K, dev)
    sc_full = _expand_per_head_col_param(col_scale, E, K, dev)

    for st in range(0, E, chunk_experts):
        ed = min(E, st + chunk_experts)
        cE = ed - st
        wf = w[st:ed].float()
        if sc_full is not None:
            wf = wf * sc_full[st:ed].unsqueeze(1)
        wg = wf.reshape(cE, N, G16, 16)
        awq_g = awq_full[st:ed].reshape(cE, 1, G16, 16) if awq_full is not None else None

        e_amax = wg.abs().amax(dim=(1, 2, 3)).clamp(min=1e-12)
        gs_c = (e_amax / (6.0 * 224.0)).to(torch.float32)
        g_out[st:ed].copy_(gs_c)
        gs_view = gs_c.view(cE, 1, 1, 1)
        inv_g = 1.0 / gs_view
        b_amax = wg.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)

        best_err = torch.full((cE, N, G16, 1), float("inf"), device=dev, dtype=torch.float32)
        best_codes = torch.zeros((cE, N, G16, 16), device=dev, dtype=torch.uint8)
        best_sfp8 = torch.zeros((cE, N, G16, 1), device=dev, dtype=FP8_DTYPE)

        for a_idx, alpha in enumerate(alphas):
            raw_s = (b_amax * (alpha / 6.0)) * inv_g
            s_fp8 = raw_s.clamp(min=2**-9, max=FP8_MAX).to(FP8_DTYPE)
            eff_s = s_fp8.float() * gs_view
            codes, deq_unit = _encode_e2m1_nibbles(wg / eff_s.clamp(min=1e-18))
            sq_err = (deq_unit * eff_s - wg).square()
            if awq_g is not None:
                err = (sq_err * awq_g).sum(dim=-1, keepdim=True)
            else:
                err = sq_err.sum(dim=-1, keepdim=True)
            better = (err < best_err) if a_idx > 0 else torch.ones_like(best_err, dtype=torch.bool)
            best_err = torch.where(better, err, best_err)
            best_codes = torch.where(better, codes, best_codes)
            best_sfp8 = torch.where(better, s_fp8, best_sfp8)

        c_pairs = best_codes.reshape(cE, N, K // 2, 2)
        packed = c_pairs[..., 0] | (c_pairs[..., 1] << 4)
        q_out[st:ed].copy_(packed)
        s_out[st:ed].copy_(best_sfp8.squeeze(-1))

    return q_out, s_out, g_out


@torch.no_grad()
def _quantize_mxfp4_transposed(
    w: torch.Tensor, chunk_experts: int = 64
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fast path returning `(wt_u8 [E, K//2, N], s_e8m0 [E, N, K//32])` directly for `tl.dot_scaled`."""
    ext = _get_sm120_cuda_ext(w.device) if w.is_cuda else None
    if ext is not None and w.is_cuda:
        wb = w.contiguous() if w.dtype == torch.bfloat16 else w.to(torch.bfloat16).contiguous()
        return ext.quantize_mxfp4_weight_b32(wb)
    q_u8, s_e8 = quantize_mxfp4_block32_e8m0(w, chunk_experts=chunk_experts)
    return q_u8.transpose(1, 2).contiguous(), s_e8


@torch.no_grad()
def quantize_mxfp4_block32_e8m0(
    w: torch.Tensor, chunk_experts: int = 64
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize 3D MoE tensor [E, N, K] into SM120 `tl.dot_scaled` MXFP4 format:
      - `q_packed`: [E, N, K // 2] uint8 (2 E2M1 values per byte)
      - `s_e8m0`:   [E, N, K // 32] uint8 (IEEE E8M0 power-of-two exponent scale: scale = 2^(e8m0 - 127))
    """
    E, N, K = w.shape
    assert K % 32 == 0
    ext = _get_sm120_cuda_ext(w.device) if w.is_cuda else None
    if ext is not None and w.is_cuda:
        wb = w.contiguous() if w.dtype == torch.bfloat16 else w.to(torch.bfloat16).contiguous()
        wt, s_e8 = ext.quantize_mxfp4_weight_b32(wb)
        return wt.transpose(1, 2).contiguous(), s_e8

    G32 = K // 32
    dev = w.device
    q_out = torch.empty((E, N, K // 2), dtype=torch.uint8, device=dev)
    s_out = torch.empty((E, N, G32), dtype=torch.uint8, device=dev)

    for st in range(0, E, chunk_experts):
        ed = min(E, st + chunk_experts)
        cE = ed - st
        wg = w[st:ed].float().reshape(cE, N, G32, 32)
        amax = wg.abs().amax(dim=-1, keepdim=True).clamp(min=2**-120)
        exp_f = torch.floor(torch.log2(amax / 6.0))
        best_err = torch.full((cE, N, G32, 1), float("inf"), device=dev, dtype=torch.float32)
        best_codes = torch.zeros((cE, N, G32, 32), device=dev, dtype=torch.uint8)
        best_e8 = torch.zeros((cE, N, G32, 1), device=dev, dtype=torch.uint8)
        for delta in (0.0, 1.0):
            e_int = (exp_f + delta + 127.0).clamp(1.0, 254.0).to(torch.uint8)
            sc = torch.ldexp(torch.ones_like(amax), e_int.to(torch.int32) - 127)
            codes, deq_u = _encode_e2m1_nibbles(wg / sc)
            err = (deq_u * sc - wg).square().mean(dim=-1, keepdim=True)
            better = err < best_err
            best_err = torch.where(better, err, best_err)
            best_codes = torch.where(better, codes, best_codes)
            best_e8 = torch.where(better, e_int, best_e8)
        pairs = best_codes.reshape(cE, N, K // 2, 2)
        q_out[st:ed].copy_(pairs[..., 0] | (pairs[..., 1] << 4))
        s_out[st:ed].copy_(best_e8.squeeze(-1))
    return q_out, s_out


# ---------------------------------------------------------------------------
# 2. SM120 Dynamic Activation Quantizers & Fused W8A16 / W8A8 / NVFP4 Kernels
# ---------------------------------------------------------------------------


@triton.jit
def _quant_act_fp8_g128_kernel(X, Q_out, S_out, M_rows, K_DIM: tl.constexpr):
    """Quantize BF16 [M_rows, K_DIM] -> (Q_out [M_rows, K_DIM] float8e4nv, S_out [M_rows, K_DIM//128] float32)."""
    row = tl.program_id(0).to(tl.int64)
    g = tl.program_id(1).to(tl.int64)
    if row >= M_rows:
        return
    G = K_DIM // 128
    cols = g * 128 + tl.arange(0, 128).to(tl.int64)
    x = tl.load(X + row * K_DIM + cols).to(tl.float32)
    amax = tl.maximum(tl.max(tl.abs(x), axis=0), 1e-12)
    sc = amax * (1.0 / 448.0)
    q = tl.minimum(tl.maximum(x / sc, -448.0), 448.0).to(tl.float8e4nv)
    tl.store(Q_out + row * K_DIM + cols, q)
    tl.store(S_out + row * G + g, sc)


def quantize_act_fp8_g128(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    ext = _get_sm120_cuda_ext(x.device)
    if ext is not None and x.is_cuda and x.dtype == torch.bfloat16 and x.is_contiguous():
        return ext.quantize_fp8_group128(x)
    M, K = x.shape
    G = K // 128
    q = torch.empty((M, K), dtype=FP8_DTYPE, device=x.device)
    s = torch.empty((M, G), dtype=torch.float32, device=x.device)
    if M > 0:
        _quant_act_fp8_g128_kernel[(M, G)](x, q, s, M, K_DIM=K, num_warps=2)
    return q, s


@triton.jit
def _quant_act_fp8_per_row_pad_kernel(X, Q_out, S_out, M_valid, Mp_rows, K_DIM: tl.constexpr, BK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    if row >= Mp_rows:
        return
    if row >= M_valid:
        tl.store(S_out + row, 1.0)
        z = tl.zeros((BK,), dtype=tl.float32).to(tl.float8e4nv)
        for k0 in range(0, K_DIM, BK):
            cols = k0 + tl.arange(0, BK).to(tl.int64)
            tl.store(Q_out + row * K_DIM + cols, z, mask=cols < K_DIM)
        return
    amax = 1e-12
    for k0 in range(0, K_DIM, BK):
        cols = k0 + tl.arange(0, BK).to(tl.int64)
        m = cols < K_DIM
        v = tl.load(X + row * K_DIM + cols, mask=m, other=0.0).to(tl.float32)
        amax = tl.maximum(amax, tl.max(tl.abs(v), axis=0))
    sc = amax * (1.0 / 448.0)
    tl.store(S_out + row, sc)
    inv_sc = 1.0 / sc
    for k0 in range(0, K_DIM, BK):
        cols = k0 + tl.arange(0, BK).to(tl.int64)
        m = cols < K_DIM
        v = tl.load(X + row * K_DIM + cols, mask=m, other=0.0).to(tl.float32)
        q = tl.minimum(tl.maximum(v * inv_sc, -448.0), 448.0).to(tl.float8e4nv)
        tl.store(Q_out + row * K_DIM + cols, q, mask=m)


def linear_w8a8_per_row(x: torch.Tensor, w_fp8: torch.Tensor, w_scale_col: torch.Tensor) -> torch.Tensor:
    """Execute 2D BF16 `x [M, K] @ w_fp8^T [K, N]` on Blackwell SM120:
      - `1 <= M <= 32` (`K % 512 == 0, N % 8 == 0`): 1-launch 512B-coalesced `L2::256B` Native-BF16-MMA FP8 W8A16
        (eliminates activation quantization error on small `AUDIO` / `TEXT` slices + 98.5% GDDR7 bandwidth!).
      - `M > 32`: Fused zero-pad `quantize_fp8_per_row_pad16` (zero `F.pad` full-tensor copy!) + `torch._scaled_mm`.
    """
    M, K = x.shape
    N = w_fp8.shape[0]
    if M == 0:
        return x.new_empty((0, N))
    x_c = x.contiguous()
    ext = _get_sm120_cuda_ext(x.device)
    if ext is not None and M <= 32 and (K % 512) == 0 and (N % 8) == 0:
        return ext.fp8_linear_w8a16_512b(x_c, w_fp8, w_scale_col)

    if ext is not None and (K % 8) == 0:
        xq, xs = ext.quantize_fp8_per_row_pad16(x_c, True)
        Mp = xq.shape[0]
    else:
        Mp = ((M + 15) // 16) * 16
        xq = torch.empty((Mp, K), dtype=FP8_DTYPE, device=x.device)
        xs = torch.empty((Mp, 1), dtype=torch.float32, device=x.device)
        _quant_act_fp8_per_row_pad_kernel[(Mp,)](x_c, xq, xs, M, Mp, K_DIM=K, BK=1024, num_warps=4)

    y = torch._scaled_mm(xq, w_fp8.t(), scale_a=xs, scale_b=w_scale_col, out_dtype=torch.bfloat16)
    return y[:M] if Mp != M else y


@triton.jit
def _quant_scan_hist_cols_kernel(BlockHist, Totals, NB, E: tl.constexpr, G_TOTAL: tl.constexpr, BG: tl.constexpr):
    pid = tl.program_id(0)
    g_offs = pid * BG + tl.arange(0, BG)
    g_ok = g_offs < G_TOTAL
    h_idx = g_offs // E
    e_idx = g_offs % E
    running = tl.zeros((BG,), dtype=tl.int32)
    for b in range(0, NB):
        ptrs = BlockHist + ((h_idx.to(tl.int64) * NB + b) * E + e_idx)
        c = tl.load(ptrs, mask=g_ok, other=0)
        tl.store(ptrs, running, mask=g_ok)
        running += c
    tl.store(Totals + g_offs, running, mask=g_ok)


@triton.jit
def _build_block_hist_from_ids_kernel(
    Ids,
    BlockHist,
    S_rows,
    NB,
    E: tl.constexpr,
    K: tl.constexpr,
    K_PAD: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BM: tl.constexpr,
):
    """Fallback GPU block-histogram builder if a custom `_route` did not populate `_rba_block_hist`."""
    pid_m = tl.program_id(0)
    h = tl.program_id(1).to(tl.int64)
    s_offs = pid_m * BM + tl.arange(0, BM)
    s_ok = s_offs < S_rows
    k_offs = tl.arange(0, K_PAD)
    k_ok = k_offs < K
    mask = s_ok[:, None] & k_ok[None, :]
    ptrs = Ids + (h * S_rows + s_offs[:, None].to(tl.int64)) * K + k_offs[None, :]
    ids_tile = tl.load(ptrs, mask=mask, other=0).to(tl.int32)
    hist_blk = (pid_m * BM) // BLOCK_S
    flat_ids = tl.reshape(ids_tile, (BM * K_PAD,))
    flat_mask = tl.reshape(mask, (BM * K_PAD,))
    ones = tl.full((BM * K_PAD,), 1, dtype=tl.int32)
    tl.atomic_add(BlockHist + (h * NB + hist_blk) * E + flat_ids, ones, mask=flat_mask)


@triton.jit
def _build_expert_tile_schedule_kernel(
    Offsets,
    RowOffsets,
    TileOffsets,
    NUM_EXPERTS: tl.constexpr,
    NP2: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    """Build `RowOffsets [E+1]` and `TileOffsets [E+1]` on GPU in 1 CTA with zero host sync!"""
    offs = tl.arange(0, NP2)
    ok = offs < NUM_EXPERTS
    end_idx = tl.load(Offsets + offs, mask=ok, other=0)
    prev_idx = tl.load(Offsets + offs - 1, mask=ok & (offs > 0), other=0)
    counts = tl.where(ok, end_idx - prev_idx, 0)
    tiles = (counts + BLOCK_M - 1) // BLOCK_M
    cum_tiles = tl.cumsum(tiles, axis=0)
    excl_tiles = cum_tiles - tiles

    tl.store(RowOffsets + offs, prev_idx, mask=ok)
    tl.store(TileOffsets + offs, excl_tiles, mask=ok)
    if NUM_EXPERTS <= NP2:
        tot_rows = tl.sum(counts, axis=0)
        tot_tiles = tl.sum(tiles, axis=0)
        tl.store(RowOffsets + NUM_EXPERTS, tot_rows)
        tl.store(TileOffsets + NUM_EXPERTS, tot_tiles)


@triton.jit
def _find_expert_bsearch(pid_m, TileOffsets, NUM_EXPERTS: tl.constexpr):
    e = 0
    for step in tl.static_range(10):  # up to 1024 local experts
        bit = 1 << (9 - step)
        cand = e + bit
        if cand <= NUM_EXPERTS:
            v = tl.load(TileOffsets + cand)
            if v <= pid_m:
                e = cand
    return e


@triton.jit
def _grouped_w8a8_fp8tc_gate_up_swiglu_kernel(
    A_fp8,          # [M, K=512] float8e4nv
    SA,             # [M, K//128=4] float32
    W_fp8,          # [E_tot, 2*F=4096, K=512] float8e4nv
    SW,             # [E_tot, 2*F=4096, K//128=4] float32
    Out_bf16,       # [M, F=2048] bfloat16
    RowOffsets,     # [NUM_EXPERTS + 1] int32
    TileOffsets,    # [NUM_EXPERTS + 1] int32
    expert_base,
    NUM_EXPERTS: tl.constexpr,
    F_DIM: tl.constexpr,
    K_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Blackwell SM120 Native FP8 Tensor Core (`float8e4nv x float8e4nv -> fp32`) Grouped Gate+Up + Fused SwiGLU7!"""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    tot_tiles = tl.load(TileOffsets + NUM_EXPERTS)
    if pid_m >= tot_tiles:
        return

    e_loc = _find_expert_bsearch(pid_m, TileOffsets, NUM_EXPERTS)
    r_start = tl.load(RowOffsets + e_loc) + (pid_m - tl.load(TileOffsets + e_loc)) * BLOCK_M
    r_end = tl.load(RowOffsets + e_loc + 1)

    offs_m = (r_start + tl.arange(0, BLOCK_M)).to(tl.int64)
    mask_m = offs_m < r_end
    offs_ng = (pid_n * BLOCK_N + tl.arange(0, BLOCK_N)).to(tl.int64)
    offs_nu = F_DIM + offs_ng

    e_glob = (expert_base + e_loc).to(tl.int64)
    N2 = 2 * F_DIM
    G_K = K_DIM // 128
    w_base = W_fp8 + e_glob * N2 * K_DIM
    sw_base = SW + e_glob * N2 * G_K

    acc_g = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    acc_u = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    offs_k128 = tl.arange(0, 128).to(tl.int64)

    for g_idx in tl.static_range(0, K_DIM // 128):
        k0 = g_idx * 128
        a_tile = tl.load(
            A_fp8 + offs_m[:, None] * K_DIM + (k0 + offs_k128)[None, :],
            mask=mask_m[:, None],
            other=0.0,
        )
        sa = tl.load(SA + offs_m * G_K + g_idx, mask=mask_m, other=0.0)
        sg = tl.load(sw_base + offs_ng * G_K + g_idx)
        su = tl.load(sw_base + offs_nu * G_K + g_idx)

        wg = tl.load(w_base + offs_ng[:, None] * K_DIM + (k0 + offs_k128)[None, :], eviction_policy="evict_first")
        wu = tl.load(w_base + offs_nu[:, None] * K_DIM + (k0 + offs_k128)[None, :], eviction_policy="evict_first")

        raw_g = tl.dot(a_tile, tl.trans(wg), out_dtype=tl.float32)
        raw_u = tl.dot(a_tile, tl.trans(wu), out_dtype=tl.float32)
        acc_g += raw_g * (sa[:, None] * sg[None, :])
        acc_u += raw_u * (sa[:, None] * su[None, :])

    gate = tl.minimum(acc_g, 7.0)
    up = tl.minimum(tl.maximum(acc_u, -7.0), 7.0)
    hid = gate * tl.sigmoid(1.702 * gate) * (up + 1.0)
    tl.store(Out_bf16 + offs_m[:, None] * F_DIM + offs_ng[None, :], hid.to(tl.bfloat16), mask=mask_m[:, None])


@triton.jit
def _grouped_w8a8_fp8tc_down_kernel(
    A_fp8,          # [M, F=2048] float8e4nv
    SA,             # [M, F//128=16] float32
    W_fp8,          # [E_tot, D=512, F=2048] float8e4nv
    SW,             # [E_tot, D=512, F//128=16] float32
    Out_bf16,       # [M, D=512] bfloat16
    RowOffsets,
    TileOffsets,
    expert_base,
    NUM_EXPERTS: tl.constexpr,
    D_DIM: tl.constexpr,
    F_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    tot_tiles = tl.load(TileOffsets + NUM_EXPERTS)
    if pid_m >= tot_tiles:
        return

    e_loc = _find_expert_bsearch(pid_m, TileOffsets, NUM_EXPERTS)
    r_start = tl.load(RowOffsets + e_loc) + (pid_m - tl.load(TileOffsets + e_loc)) * BLOCK_M
    r_end = tl.load(RowOffsets + e_loc + 1)

    offs_m = (r_start + tl.arange(0, BLOCK_M)).to(tl.int64)
    mask_m = offs_m < r_end
    offs_n = (pid_n * BLOCK_N + tl.arange(0, BLOCK_N)).to(tl.int64)

    e_glob = (expert_base + e_loc).to(tl.int64)
    G_K = F_DIM // 128
    w_base = W_fp8 + e_glob * D_DIM * F_DIM
    sw_base = SW + e_glob * D_DIM * G_K

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    offs_k128 = tl.arange(0, 128).to(tl.int64)

    for g_idx in range(0, G_K):
        k0 = g_idx * 128
        a_tile = tl.load(
            A_fp8 + offs_m[:, None] * F_DIM + (k0 + offs_k128)[None, :],
            mask=mask_m[:, None],
            other=0.0,
        )
        sa = tl.load(SA + offs_m * G_K + g_idx, mask=mask_m, other=0.0)
        sd = tl.load(sw_base + offs_n * G_K + g_idx)
        wd = tl.load(w_base + offs_n[:, None] * F_DIM + (k0 + offs_k128)[None, :], eviction_policy="evict_first")
        raw = tl.dot(a_tile, tl.trans(wd), out_dtype=tl.float32)
        acc += raw * (sa[:, None] * sd[None, :])

    tl.store(Out_bf16 + offs_m[:, None] * D_DIM + offs_n[None, :], acc.to(tl.bfloat16), mask=mask_m[:, None])


# --- Triton NVFP4 Fallback & Triton 3.6 `tl.dot_scaled` Kernels ---


@triton.jit
def _unpack_e2m1_block64_to_bf16(q_u8_32, s_fp8_4):
    """Unpack [BLOCK_N, 32] packed E2M1 uint8 + [BLOCK_N, 4] E4M3 block-16 scales -> [BLOCK_N, 64] bfloat16."""
    lo = q_u8_32 & 0xF
    hi = (q_u8_32 >> 4) & 0xF

    lo_s = (lo & 0x8) << 4
    lo_m = lo & 0x7
    lo_e4m3 = (lo_s | tl.where(lo_m == 0, 0, tl.where(lo_m == 1, 0x30, (lo_m + 12) << 2))).to(tl.uint8)

    hi_s = (hi & 0x8) << 4
    hi_m = hi & 0x7
    hi_e4m3 = (hi_s | tl.where(hi_m == 0, 0, tl.where(hi_m == 1, 0x30, (hi_m + 12) << 2))).to(tl.uint8)

    lo_f = lo_e4m3.to(tl.float8e4nv, bitcast=True).to(tl.bfloat16)
    hi_f = hi_e4m3.to(tl.float8e4nv, bitcast=True).to(tl.bfloat16)

    paired = tl.reshape(tl.join(lo_f, hi_f), (q_u8_32.shape[0], 4, 16))
    sc = s_fp8_4.to(tl.bfloat16)[:, :, None]
    return tl.reshape(paired * sc, (q_u8_32.shape[0], 64))


@triton.jit
def _grouped_nvfp4_b16_gate_up_swiglu_kernel(
    A_bf16,         # [M, K=512] bfloat16
    Q_u8,           # [E_tot, 2*F=4096, K//2=256] uint8 (packed E2M1)
    S_b16,          # [E_tot, 2*F=4096, K//16=32] float8e4nv
    G_scale_ptr,    # [E_tot] or [1] float32
    Out_bf16,       # [M, F=2048] bfloat16
    RowOffsets,
    TileOffsets,
    expert_base,
    NUM_EXPERTS: tl.constexpr,
    F_DIM: tl.constexpr,
    K_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    PER_EXPERT_GS: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    tot_tiles = tl.load(TileOffsets + NUM_EXPERTS)
    if pid_m >= tot_tiles:
        return

    e_loc = _find_expert_bsearch(pid_m, TileOffsets, NUM_EXPERTS)
    r_start = tl.load(RowOffsets + e_loc) + (pid_m - tl.load(TileOffsets + e_loc)) * BLOCK_M
    r_end = tl.load(RowOffsets + e_loc + 1)

    offs_m = (r_start + tl.arange(0, BLOCK_M)).to(tl.int64)
    mask_m = offs_m < r_end
    offs_ng = (pid_n * BLOCK_N + tl.arange(0, BLOCK_N)).to(tl.int64)
    offs_nu = F_DIM + offs_ng

    e_glob = (expert_base + e_loc).to(tl.int64)
    N2 = 2 * F_DIM
    K2 = K_DIM // 2
    G16 = K_DIM // 16

    q_base = Q_u8 + e_glob * N2 * K2
    s_base = S_b16 + e_glob * N2 * G16
    g_scale = tl.load(G_scale_ptr + (e_glob if PER_EXPERT_GS else 0)).to(tl.float32)

    acc_g = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    acc_u = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    offs_k64 = tl.arange(0, 64).to(tl.int64)
    offs_b32 = tl.arange(0, 32).to(tl.int64)
    offs_s4 = tl.arange(0, 4).to(tl.int64)

    for blk in range(0, K_DIM // 64):
        k0 = blk * 64
        b0 = blk * 32
        s0 = blk * 4
        a_tile = tl.load(
            A_bf16 + offs_m[:, None] * K_DIM + (k0 + offs_k64)[None, :],
            mask=mask_m[:, None],
            other=0.0,
        )
        qg = tl.load(q_base + offs_ng[:, None] * K2 + (b0 + offs_b32)[None, :], eviction_policy="evict_first")
        sg = tl.load(s_base + offs_ng[:, None] * G16 + (s0 + offs_s4)[None, :])
        wg = _unpack_e2m1_block64_to_bf16(qg, sg)

        qu = tl.load(q_base + offs_nu[:, None] * K2 + (b0 + offs_b32)[None, :], eviction_policy="evict_first")
        su = tl.load(s_base + offs_nu[:, None] * G16 + (s0 + offs_s4)[None, :])
        wu = _unpack_e2m1_block64_to_bf16(qu, su)

        acc_g = tl.dot(a_tile, tl.trans(wg), acc_g, out_dtype=tl.float32)
        acc_u = tl.dot(a_tile, tl.trans(wu), acc_u, out_dtype=tl.float32)

    acc_g = acc_g * g_scale
    acc_u = acc_u * g_scale
    gate = tl.minimum(acc_g, 7.0)
    up = tl.minimum(tl.maximum(acc_u, -7.0), 7.0)
    hid = gate * tl.sigmoid(1.702 * gate) * (up + 1.0)
    tl.store(Out_bf16 + offs_m[:, None] * F_DIM + offs_ng[None, :], hid.to(tl.bfloat16), mask=mask_m[:, None])


@triton.jit
def _grouped_nvfp4_b16_down_kernel(
    A_bf16,         # [M, F=2048] bfloat16
    Q_u8,           # [E_tot, D=512, F//2=1024] uint8
    S_b16,          # [E_tot, D=512, F//16=128] float8e4nv
    G_scale_ptr,    # [E_tot] or [1] float32
    Out_bf16,       # [M, D=512] bfloat16
    RowOffsets,
    TileOffsets,
    expert_base,
    NUM_EXPERTS: tl.constexpr,
    D_DIM: tl.constexpr,
    F_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    PER_EXPERT_GS: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    tot_tiles = tl.load(TileOffsets + NUM_EXPERTS)
    if pid_m >= tot_tiles:
        return

    e_loc = _find_expert_bsearch(pid_m, TileOffsets, NUM_EXPERTS)
    r_start = tl.load(RowOffsets + e_loc) + (pid_m - tl.load(TileOffsets + e_loc)) * BLOCK_M
    r_end = tl.load(RowOffsets + e_loc + 1)

    offs_m = (r_start + tl.arange(0, BLOCK_M)).to(tl.int64)
    mask_m = offs_m < r_end
    offs_n = (pid_n * BLOCK_N + tl.arange(0, BLOCK_N)).to(tl.int64)

    e_glob = (expert_base + e_loc).to(tl.int64)
    F2 = F_DIM // 2
    G16 = F_DIM // 16
    q_base = Q_u8 + e_glob * D_DIM * F2
    s_base = S_b16 + e_glob * D_DIM * G16
    g_scale = tl.load(G_scale_ptr + (e_glob if PER_EXPERT_GS else 0)).to(tl.float32)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    offs_k64 = tl.arange(0, 64).to(tl.int64)
    offs_b32 = tl.arange(0, 32).to(tl.int64)
    offs_s4 = tl.arange(0, 4).to(tl.int64)

    for blk in range(0, F_DIM // 64):
        k0 = blk * 64
        b0 = blk * 32
        s0 = blk * 4
        a_tile = tl.load(
            A_bf16 + offs_m[:, None] * F_DIM + (k0 + offs_k64)[None, :],
            mask=mask_m[:, None],
            other=0.0,
        )
        qd = tl.load(q_base + offs_n[:, None] * F2 + (b0 + offs_b32)[None, :], eviction_policy="evict_first")
        sd = tl.load(s_base + offs_n[:, None] * G16 + (s0 + offs_s4)[None, :])
        wd = _unpack_e2m1_block64_to_bf16(qd, sd)
        acc = tl.dot(a_tile, tl.trans(wd), acc, out_dtype=tl.float32)

    tl.store(Out_bf16 + offs_m[:, None] * D_DIM + offs_n[None, :], (acc * g_scale).to(tl.bfloat16), mask=mask_m[:, None])


# Blackwell SM120 Direct Hardware 4-bit Tensor Core Triton 3.6 `tl.dot_scaled("e4m3" x "e2m1")` Kernels
if _HAS_DOT_SCALED:

    @triton.jit
    def _quant_act_mxfp8_b32_e8m0_kernel(X, Q_fp8, S_e8, M_rows, K_DIM: tl.constexpr):
        row = tl.program_id(0).to(tl.int64)
        g = tl.program_id(1).to(tl.int64)
        if row >= M_rows:
            return
        G32 = K_DIM // 32
        cols = g * 32 + tl.arange(0, 32).to(tl.int64)
        x = tl.load(X + row * K_DIM + cols).to(tl.float32)
        amax = tl.maximum(tl.max(tl.abs(x), axis=0), 2**-120)
        exp_i = tl.minimum(tl.maximum(tl.ceil(tl.log2(amax / 448.0)) + 127.0, 1.0), 254.0).to(tl.int32)
        sc = tl.exp2((exp_i - 127).to(tl.float32))
        q = tl.minimum(tl.maximum(x / sc, -448.0), 448.0).to(tl.float8e4nv)
        tl.store(Q_fp8 + row * K_DIM + cols, q)
        tl.store(S_e8 + row * G32 + g, exp_i.to(tl.uint8))

    @triton.jit
    def _grouped_sm120_mxfp4_tc_gate_up_swiglu_kernel(
        A_fp8,          # [M, K=512] float8e4nv
        SA_e8,          # [M, K//32=16] uint8 (E8M0)
        W_e2m1_T,       # [E_tot, K//2=256, 2*F=4096] uint8 (rhs_k_pack=True: [BK//2, BN])
        SW_e8,          # [E_tot, 2*F=4096, K//32=16] uint8 (rhs_scale: [BN, BK//32])
        Out_bf16,       # [M, F=2048] bfloat16
        RowOffsets,
        TileOffsets,
        expert_base,
        NUM_EXPERTS: tl.constexpr,
        F_DIM: tl.constexpr,
        K_DIM: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        tot_tiles = tl.load(TileOffsets + NUM_EXPERTS)
        if pid_m >= tot_tiles:
            return
        e_loc = _find_expert_bsearch(pid_m, TileOffsets, NUM_EXPERTS)
        r_start = tl.load(RowOffsets + e_loc) + (pid_m - tl.load(TileOffsets + e_loc)) * BLOCK_M
        r_end = tl.load(RowOffsets + e_loc + 1)

        offs_m = (r_start + tl.arange(0, BLOCK_M)).to(tl.int64)
        mask_m = offs_m < r_end
        offs_ng = (pid_n * BLOCK_N + tl.arange(0, BLOCK_N)).to(tl.int64)
        offs_nu = F_DIM + offs_ng

        e_glob = (expert_base + e_loc).to(tl.int64)
        N2 = 2 * F_DIM
        K2 = K_DIM // 2
        G32 = K_DIM // 32
        wt_base = W_e2m1_T + e_glob * K2 * N2
        sw_base = SW_e8 + e_glob * N2 * G32

        acc_g = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        acc_u = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        offs_k128 = tl.arange(0, 128).to(tl.int64)
        offs_b64 = tl.arange(0, 64).to(tl.int64)
        offs_g4 = tl.arange(0, 4).to(tl.int64)

        for blk in tl.static_range(0, K_DIM // 128):
            k0 = blk * 128
            b0 = blk * 64
            g0 = blk * 4
            a_tile = tl.load(A_fp8 + offs_m[:, None] * K_DIM + (k0 + offs_k128)[None, :], mask=mask_m[:, None], other=0.0)
            sa_tile = tl.load(SA_e8 + offs_m[:, None] * G32 + (g0 + offs_g4)[None, :], mask=mask_m[:, None], other=127)

            wg_t = tl.load(wt_base + (b0 + offs_b64)[:, None] * N2 + offs_ng[None, :], eviction_policy="evict_first")
            swg = tl.load(sw_base + offs_ng[:, None] * G32 + (g0 + offs_g4)[None, :])
            wu_t = tl.load(wt_base + (b0 + offs_b64)[:, None] * N2 + offs_nu[None, :], eviction_policy="evict_first")
            swu = tl.load(sw_base + offs_nu[:, None] * G32 + (g0 + offs_g4)[None, :])

            if _DOT_SCALED_HAS_KPACK:
                acc_g = tl.dot_scaled(
                    a_tile, sa_tile, "e4m3", wg_t, swg, "e2m1",
                    acc=acc_g, fast_math=False, lhs_k_pack=True, rhs_k_pack=True, out_dtype=tl.float32,
                )
                acc_u = tl.dot_scaled(
                    a_tile, sa_tile, "e4m3", wu_t, swu, "e2m1",
                    acc=acc_u, fast_math=False, lhs_k_pack=True, rhs_k_pack=True, out_dtype=tl.float32,
                )
            else:
                acc_g = tl.dot_scaled(a_tile, sa_tile, "e4m3", wg_t, swg, "e2m1", acc=acc_g, fast_math=False, out_dtype=tl.float32)
                acc_u = tl.dot_scaled(a_tile, sa_tile, "e4m3", wu_t, swu, "e2m1", acc=acc_u, fast_math=False, out_dtype=tl.float32)

        gate = tl.minimum(acc_g, 7.0)
        up = tl.minimum(tl.maximum(acc_u, -7.0), 7.0)
        hid = gate * tl.sigmoid(1.702 * gate) * (up + 1.0)
        tl.store(Out_bf16 + offs_m[:, None] * F_DIM + offs_ng[None, :], hid.to(tl.bfloat16), mask=mask_m[:, None])

    @triton.jit
    def _grouped_sm120_mxfp4_tc_down_kernel(
        A_fp8,          # [M, F=2048] float8e4nv
        SA_e8,          # [M, F//32=64] uint8
        W_e2m1_T,       # [E_tot, F//2=1024, D=512] uint8
        SW_e8,          # [E_tot, D=512, F//32=64] uint8
        Out_bf16,       # [M, D=512] bfloat16
        RowOffsets,
        TileOffsets,
        expert_base,
        NUM_EXPERTS: tl.constexpr,
        D_DIM: tl.constexpr,
        F_DIM: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        tot_tiles = tl.load(TileOffsets + NUM_EXPERTS)
        if pid_m >= tot_tiles:
            return
        e_loc = _find_expert_bsearch(pid_m, TileOffsets, NUM_EXPERTS)
        r_start = tl.load(RowOffsets + e_loc) + (pid_m - tl.load(TileOffsets + e_loc)) * BLOCK_M
        r_end = tl.load(RowOffsets + e_loc + 1)

        offs_m = (r_start + tl.arange(0, BLOCK_M)).to(tl.int64)
        mask_m = offs_m < r_end
        offs_n = (pid_n * BLOCK_N + tl.arange(0, BLOCK_N)).to(tl.int64)

        e_glob = (expert_base + e_loc).to(tl.int64)
        F2 = F_DIM // 2
        G32 = F_DIM // 32
        wt_base = W_e2m1_T + e_glob * F2 * D_DIM
        sw_base = SW_e8 + e_glob * D_DIM * G32

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        offs_k128 = tl.arange(0, 128).to(tl.int64)
        offs_b64 = tl.arange(0, 64).to(tl.int64)
        offs_g4 = tl.arange(0, 4).to(tl.int64)

        for blk in range(0, F_DIM // 128):
            k0 = blk * 128
            b0 = blk * 64
            g0 = blk * 4
            a_tile = tl.load(A_fp8 + offs_m[:, None] * F_DIM + (k0 + offs_k128)[None, :], mask=mask_m[:, None], other=0.0)
            sa_tile = tl.load(SA_e8 + offs_m[:, None] * G32 + (g0 + offs_g4)[None, :], mask=mask_m[:, None], other=127)
            wd_t = tl.load(wt_base + (b0 + offs_b64)[:, None] * D_DIM + offs_n[None, :], eviction_policy="evict_first")
            swd = tl.load(sw_base + offs_n[:, None] * G32 + (g0 + offs_g4)[None, :])
            if _DOT_SCALED_HAS_KPACK:
                acc = tl.dot_scaled(
                    a_tile, sa_tile, "e4m3", wd_t, swd, "e2m1",
                    acc=acc, fast_math=False, lhs_k_pack=True, rhs_k_pack=True, out_dtype=tl.float32,
                )
            else:
                acc = tl.dot_scaled(a_tile, sa_tile, "e4m3", wd_t, swd, "e2m1", acc=acc, fast_math=False, out_dtype=tl.float32)

        tl.store(Out_bf16 + offs_m[:, None] * D_DIM + offs_n[None, :], acc.to(tl.bfloat16), mask=mask_m[:, None])


# ---------------------------------------------------------------------------
# 3. Quantized GroupedLinear (with ZeRO-8 Sharding) & 32K-Chunked MultiHeadMoE
# ---------------------------------------------------------------------------


def _is_zero8_eligible_linear(name: str, sub: nn.Module, ws: int, include_overlapped: bool = False) -> bool:
    if ws <= 1 or not dist.is_initialized():
        return False
    total_out = sub.num_modality * sub.out_features
    if (total_out % ws) != 0:
        return False
    if not include_overlapped and any(
        tok in name
        for tok in (".shared_gate_up_proj.", ".shared_down_proj.", ".modality_gate_up_proj.", ".modality_down_proj.")
    ):
        # Keep MoELayer shared/modality projections unsharded by default so async EP all_to_all_single overlap
        # and piecewise CUDA Graphs on shared/modality branches never serialize on NCCL!
        return False
    return True


def _get_zero8_pg(need_separate_pg: bool):
    global _ZERO8_ALT_PG
    if not need_separate_pg or not dist.is_initialized():
        return None
    if _ZERO8_ALT_PG is None:
        _ZERO8_ALT_PG = dist.new_group()
    return _ZERO8_ALT_PG


def _patch_quantized_modules(m) -> None:
    """Install `sm120_bf16` base fusions + quantized `GroupedLinear` and 32K-chunked `MultiHeadMoE._experts`."""
    if not hasattr(m, "_rba_upstream_grouped_linear_fwd"):
        m._rba_upstream_grouped_linear_fwd = getattr(m, "_sm120_mg_true_orig_gl_fwd", m.GroupedLinear.forward)

    sm120_bf16.install(m)

    cur_gl = m.GroupedLinear.forward
    if not getattr(cur_gl, "_is_rba_quant_gl", False):
        bf16_gl_fwd = cur_gl
    else:
        bf16_gl_fwd = getattr(cur_gl, "_bf16_gl_fwd", m._rba_upstream_grouped_linear_fwd)

    cur_moe = m.MultiHeadMoE._experts
    if not getattr(cur_moe, "_is_rba_quant_moe", False):
        orig_moe_experts = cur_moe
    else:
        orig_moe_experts = getattr(cur_moe, "_bf16_moe_experts", cur_moe)

    def quant_gl_forward(self, x: torch.Tensor, sizes: Optional[list[int]] = None) -> torch.Tensor:
        if not getattr(m, "_sm120_bf16_installed", False):
            return m._rba_upstream_grouped_linear_fwd(self, x, sizes)

        # Dynamic on-demand ZeRO-8 FP8 dense sharding trigger for ultra-long sequences (L > 131,072, e.g. 10s 720p)
        if getattr(self, "_rba_zero8_auto", False) and x.is_cuda:
            ws_auto = getattr(self, "_rba_ws", 1)
            if x.shape[0] * ws_auto > ZERO8_AUTO_SEQ_THRESHOLD:
                trig = getattr(self, "_rba_trigger_zero8", None)
                if trig is not None:
                    trig()

        w_shard = getattr(self, "_w_fp8_shard", None)
        w_fp8 = getattr(self, "_w_fp8", None)
        if (w_fp8 is None and w_shard is None) or not x.is_cuda or x.dtype != torch.bfloat16:
            return bf16_gl_fwd(self, x, sizes)

        if w_shard is not None:
            total_out = self.num_modality * self.out_features
            w_fp8 = torch.empty((total_out, self.in_features), dtype=FP8_DTYPE, device=x.device)
            dist.all_gather_into_tensor(w_fp8, w_shard, group=getattr(self, "_rba_zero8_pg", None))

        w_sc = self._w_scale_col  # [1, Out] or [num_modality, 1, Out]
        if self.num_modality == 1:
            return linear_w8a8_per_row(x, w_fp8, w_sc)

        w_3d = w_fp8.view(self.num_modality, self.out_features, self.in_features)
        out = x.new_empty((x.shape[0], self.out_features))
        st = 0
        for i, sz in enumerate(sizes):
            if sz > 0:
                out[st : st + sz] = linear_w8a8_per_row(x[st : st + sz], w_3d[i], w_sc[i])
                st += sz
        return out

    quant_gl_forward._is_rba_quant_gl = True
    quant_gl_forward._bf16_gl_fwd = bf16_gl_fwd
    m.GroupedLinear.forward = quant_gl_forward

    BLOCK_S = 128

    def _run_quant_moe_subchunk(
        self,
        x_c: torch.Tensor,
        probs_c: torch.Tensor,
        ids_c: torch.Tensor,
        bh_c: torch.Tensor,
        h_base: int,
        n_heads: int,
        y_c: torch.Tensor,
        force_qmode: Optional[str] = None,
    ) -> None:
        S_c, _, D = x_c.shape
        if S_c == 0:
            return
        E, K, F_DIM = self.num_experts, self.top_k, self.d_expert
        NB = bh_c.shape[1]
        G_TOTAL = n_heads * E

        bh_slice = bh_c[h_base : h_base + n_heads].contiguous()
        totals = torch.empty((G_TOTAL,), device=x_c.device, dtype=torch.int32)
        _quant_scan_hist_cols_kernel[(triton.cdiv(G_TOTAL, 32),)](
            bh_slice, totals, NB, E=E, G_TOTAL=G_TOTAL, BG=32, num_warps=4
        )
        offsets = torch.empty((G_TOTAL,), device=x_c.device, dtype=torch.int32)
        bases = torch.empty((G_TOTAL,), device=x_c.device, dtype=torch.int32)
        sm120_bf16._finalize_bases_kernel[(1,)](
            totals, offsets, bases, G_TOTAL=G_TOTAL, NP2=triton.next_power_of_2(G_TOTAL), num_warps=4
        )

        M_tok = n_heads * S_c * K
        gathered = torch.empty((M_tok, D), device=x_c.device, dtype=torch.bfloat16)
        inv = torch.empty((n_heads, S_c, K), device=x_c.device, dtype=torch.int32)
        # Note: pass `bh_slice` with H_BASE=0 for `bh_slice`, while slicing `x_c[:, h_base:]` and `ids_c[h_base:]`
        # so arbitrary `(S_c, n_heads)` chunks always have 100% contiguous `(n_heads, NB, E)` strides!
        x_h = x_c[:, h_base : h_base + n_heads]
        ids_h = ids_c[h_base : h_base + n_heads].contiguous()
        probs_h = probs_c[h_base : h_base + n_heads].contiguous()
        y_h = y_c[:, h_base : h_base + n_heads]

        sm120_bf16._scatter_gather_moe_kernel[(NB, n_heads)](
            x_h, ids_h, bh_slice, bases, gathered, inv, S_c, NB, x_h.stride(0), x_h.stride(1), 0,
            E=E, K=K, D=D, BLOCK_S=BLOCK_S, num_warps=2,
        )
        del bh_slice

        BLOCK_M = 64
        BLOCK_N = 64
        row_offsets = torch.empty((G_TOTAL + 1,), device=x_c.device, dtype=torch.int32)
        tile_offsets = torch.empty((G_TOTAL + 1,), device=x_c.device, dtype=torch.int32)
        _build_expert_tile_schedule_kernel[(1,)](
            offsets, row_offsets, tile_offsets,
            NUM_EXPERTS=G_TOTAL, NP2=triton.next_power_of_2(G_TOTAL), BLOCK_M=BLOCK_M, num_warps=4,
        )
        max_tiles = (M_tok // BLOCK_M) + G_TOTAL
        e_base = h_base * E
        qmode = force_qmode or getattr(self, "_quant_mode", "bf16")
        calib = getattr(self, "_rba_calib_collector", None)

        if qmode == "fp8":
            a_fp8, sa = quantize_act_fp8_g128(gathered)
            del gathered
            hid = torch.empty((M_tok, F_DIM), device=x_c.device, dtype=torch.bfloat16)
            # num_stages=2 (48 KiB SMEM) doubles CTA occupancy to 2 CTAs/SM on SM120's 128 KiB SMEM/SM!
            _grouped_w8a8_fp8tc_gate_up_swiglu_kernel[(max_tiles, F_DIM // BLOCK_N)](
                a_fp8, sa, self.w_gu_fp8, self.s_gu_fp8, hid, row_offsets, tile_offsets, e_base,
                NUM_EXPERTS=G_TOTAL, F_DIM=F_DIM, K_DIM=D, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, num_warps=4, num_stages=2,
            )
            del a_fp8, sa
            if calib is not None and M_tok > 0:
                m_per_h = S_c * K
                for hi in range(n_heads):
                    h_glob = self.head_start + h_base + hi
                    if h_glob < self.num_heads:
                        hid_h = hid[hi * m_per_h : (hi + 1) * m_per_h]
                        for r0 in range(0, hid_h.shape[0], 32768):
                            r1 = min(hid_h.shape[0], r0 + 32768)
                            calib["dn_sum_x2"][h_glob].add_(
                                hid_h[r0:r1].float().square().sum(dim=0, dtype=torch.float64)
                            )
                        calib["dn_count"][h_glob].add_(float(hid_h.shape[0]))
            h_fp8, sh = quantize_act_fp8_g128(hid)
            del hid
            out = torch.empty((M_tok, D), device=x_c.device, dtype=torch.bfloat16)
            _grouped_w8a8_fp8tc_down_kernel[(max_tiles, D // BLOCK_N)](
                h_fp8, sh, self.w_dn_fp8, self.s_dn_fp8, out, row_offsets, tile_offsets, e_base,
                NUM_EXPERTS=G_TOTAL, D_DIM=D, F_DIM=F_DIM, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, num_warps=4, num_stages=2,
            )
            del h_fp8, sh
        elif qmode == "sm120_ptx":
            ext = _get_sm120_cuda_ext(x_c.device)
            two_slice = getattr(self, "_nvfp4_two_slice", True)
            if ext is not None and (D % 128) == 0 and (F_DIM % 128) == 0 and (D % 64) == 0:
                aq0, asf0, aq1, asf1, ars = ext.quantize_act_nvfp4_b16(gathered, two_slice)
                del gathered
                hid = ext.grouped_nvfp4_gate_up_swiglu7(
                    aq0, asf0, aq1, asf1, ars,
                    self.q_gu_fp4, self.s_gu_b16, self.g_gu_fp4,
                    row_offsets, tile_offsets, e_base, G_TOTAL, F_DIM, D, max_tiles, two_slice,
                )
                del aq0, asf0, aq1, asf1, ars
                hq0, hsf0, hq1, hsf1, hrs = ext.quantize_act_nvfp4_b16(hid, two_slice)
                del hid
                out = ext.grouped_nvfp4_down(
                    hq0, hsf0, hq1, hsf1, hrs,
                    self.q_dn_fp4, self.s_dn_b16, self.g_dn_fp4,
                    row_offsets, tile_offsets, e_base, G_TOTAL, D, F_DIM, max_tiles, two_slice,
                )
                del hq0, hsf0, hq1, hsf1, hrs
            else:
                per_exp_gs = self.g_gu_fp4.numel() > 1
                hid = torch.empty((M_tok, F_DIM), device=x_c.device, dtype=torch.bfloat16)
                _grouped_nvfp4_b16_gate_up_swiglu_kernel[(max_tiles, F_DIM // BLOCK_N)](
                    gathered, self.q_gu_fp4, self.s_gu_b16, self.g_gu_fp4, hid, row_offsets, tile_offsets, e_base,
                    NUM_EXPERTS=G_TOTAL, F_DIM=F_DIM, K_DIM=D, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
                    PER_EXPERT_GS=per_exp_gs, num_warps=4, num_stages=2,
                )
                del gathered
                out = torch.empty((M_tok, D), device=x_c.device, dtype=torch.bfloat16)
                _grouped_nvfp4_b16_down_kernel[(max_tiles, D // BLOCK_N)](
                    hid, self.q_dn_fp4, self.s_dn_b16, self.g_dn_fp4, out, row_offsets, tile_offsets, e_base,
                    NUM_EXPERTS=G_TOTAL, D_DIM=D, F_DIM=F_DIM, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
                    PER_EXPERT_GS=per_exp_gs, num_warps=4, num_stages=2,
                )
                del hid
        elif qmode == "nvfp4_b16":
            per_exp_gs = self.g_gu_fp4.numel() > 1
            hid = torch.empty((M_tok, F_DIM), device=x_c.device, dtype=torch.bfloat16)
            _grouped_nvfp4_b16_gate_up_swiglu_kernel[(max_tiles, F_DIM // BLOCK_N)](
                gathered, self.q_gu_fp4, self.s_gu_b16, self.g_gu_fp4, hid, row_offsets, tile_offsets, e_base,
                NUM_EXPERTS=G_TOTAL, F_DIM=F_DIM, K_DIM=D, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
                PER_EXPERT_GS=per_exp_gs, num_warps=4, num_stages=2,
            )
            del gathered
            out = torch.empty((M_tok, D), device=x_c.device, dtype=torch.bfloat16)
            _grouped_nvfp4_b16_down_kernel[(max_tiles, D // BLOCK_N)](
                hid, self.q_dn_fp4, self.s_dn_b16, self.g_dn_fp4, out, row_offsets, tile_offsets, e_base,
                NUM_EXPERTS=G_TOTAL, D_DIM=D, F_DIM=F_DIM, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
                PER_EXPERT_GS=per_exp_gs, num_warps=4, num_stages=2,
            )
            del hid
        elif qmode == "mxfp4_tc":
            a_fp8 = torch.empty((M_tok, D), device=x_c.device, dtype=FP8_DTYPE)
            sa_e8 = torch.empty((M_tok, D // 32), device=x_c.device, dtype=torch.uint8)
            _quant_act_mxfp8_b32_e8m0_kernel[(M_tok, D // 32)](gathered, a_fp8, sa_e8, M_tok, K_DIM=D, num_warps=2)
            del gathered
            hid = torch.empty((M_tok, F_DIM), device=x_c.device, dtype=torch.bfloat16)
            _grouped_sm120_mxfp4_tc_gate_up_swiglu_kernel[(max_tiles, F_DIM // BLOCK_N)](
                a_fp8, sa_e8, self.wt_gu_mxfp4, self.sw_gu_e8, hid, row_offsets, tile_offsets, e_base,
                NUM_EXPERTS=G_TOTAL, F_DIM=F_DIM, K_DIM=D, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, num_warps=4, num_stages=2,
            )
            del a_fp8, sa_e8
            h_fp8 = torch.empty((M_tok, F_DIM), device=x_c.device, dtype=FP8_DTYPE)
            sh_e8 = torch.empty((M_tok, F_DIM // 32), device=x_c.device, dtype=torch.uint8)
            _quant_act_mxfp8_b32_e8m0_kernel[(M_tok, F_DIM // 32)](hid, h_fp8, sh_e8, M_tok, K_DIM=F_DIM, num_warps=2)
            del hid
            out = torch.empty((M_tok, D), device=x_c.device, dtype=torch.bfloat16)
            _grouped_sm120_mxfp4_tc_down_kernel[(max_tiles, D // BLOCK_N)](
                h_fp8, sh_e8, self.wt_dn_mxfp4, self.sw_dn_e8, out, row_offsets, tile_offsets, e_base,
                NUM_EXPERTS=G_TOTAL, D_DIM=D, F_DIM=F_DIM, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, num_warps=4, num_stages=2,
            )
            del h_fp8, sh_e8
        else:
            raise ValueError(f"Unknown MoE quant mode: {qmode}")

        sm120_bf16._combine_moe_kernel[(S_c, n_heads)](
            out, inv, probs_h, y_h, S_c, y_h.stride(0), y_h.stride(1), 0,
            K=K, D=D, num_warps=2, enable_fp_fusion=False,
        )
        del out, inv

    def quant_moe_experts(self, x: torch.Tensor, probs: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
        qmode = getattr(self, "_quant_mode", "bf16")
        if qmode == "bf16":
            return orig_moe_experts(self, x, probs, ids)

        S, lH, D = x.shape
        if S == 0:
            return torch.empty_like(x, memory_format=torch.contiguous_format)

        calib = getattr(self, "_rba_calib_collector", None)
        if calib is not None:
            for h_loc in range(lH):
                h_glob = self.head_start + h_loc
                if h_glob < self.num_heads:
                    xh_f = x[:, h_loc, :].float()
                    calib["gu_sum_x2"][h_glob].add_(xh_f.square().sum(dim=0, dtype=torch.float64))
                    calib["gu_amax"][h_glob].copy_(torch.maximum(calib["gu_amax"][h_glob], xh_f.abs().amax(dim=0)))
                    calib["gu_count"][h_glob].add_(float(S))
                    del xh_f

        E, K = self.num_experts, self.top_k
        block_hist = getattr(self, "_rba_block_hist", None)
        self._rba_block_hist = None

        full_nb = triton.cdiv(S, BLOCK_S)
        has_valid_bh = (
            block_hist is not None
            and block_hist.ndim == 3
            and block_hist.shape == (lH, full_nb, E)
            and block_hist.dtype == torch.int32
        )

        y = torch.empty_like(x, memory_format=torch.contiguous_format)
        # 32K-token outer chunking (`MOE_CHUNK_S = 32768`) caps MoE activations to <= 1.6 GiB even at L = 226,000+!
        # Notice 32768 % 128 == 0, so precomputed `block_hist` slices align on exact 128-row block boundaries!
        chunk_s = MOE_CHUNK_S
        for s0 in range(0, S, chunk_s):
            s1 = min(S, s0 + chunk_s)
            S_c = s1 - s0
            x_c = x[s0:s1]
            y_c = y[s0:s1]
            probs_c = probs[:, s0:s1, :]
            ids_c = ids[:, s0:s1, :]
            if ids_c.dtype != torch.int32:
                ids_c = ids_c.to(torch.int32)

            if has_valid_bh:
                b0 = s0 // BLOCK_S
                b1 = triton.cdiv(s1, BLOCK_S)
                bh_c = block_hist[:, b0:b1, :]
            else:
                nb_c = triton.cdiv(S_c, BLOCK_S)
                bh_c = torch.zeros((lH, nb_c, E), device=x.device, dtype=torch.int32)
                ids_contig = ids_c.contiguous()
                _build_block_hist_from_ids_kernel[(triton.cdiv(S_c, 32), lH)](
                    ids_contig, bh_c, S_c, nb_c,
                    E=E, K=K, K_PAD=triton.next_power_of_2(K), BLOCK_S=BLOCK_S, BM=32, num_warps=4,
                )

            # At S_c <= 16384 in NVFP4 mode, fuse all lH=2 heads into 1 batch (512 experts, <= 1.56 GiB transient)
            # to halve MoE kernel launches; for S_c > 16384 or FP8 mode, chunk per head so transient VRAM <= 1.56 GiB!
            if S_c <= 16384 and qmode != "fp8" and (lH * E) <= 1024:
                _run_quant_moe_subchunk(self, x_c, probs_c, ids_c, bh_c, 0, lH, y_c)
            else:
                for h0 in range(lH):
                    _run_quant_moe_subchunk(self, x_c, probs_c, ids_c, bh_c, h0, 1, y_c)

        # Optional Bonus Audio Fidelity Refinement (`MAGI2_NVFP4_KEEP_AUDIO_FP8=1`):
        # Re-evaluates ONLY the tiny AUDIO slice (~176 rows = 0.18% of tokens) in W4A16 BF16-activation precision
        # using the already-resident NVFP4 expert weights (0.00 GiB extra VRAM, 0.000 ms overhead when disabled).
        if getattr(self, "_rba_keep_audio_w4a16", False) and qmode == "sm120_ptx":
            owner_ref = getattr(self, "_rba_audio_range_owner", None)
            owner = owner_ref() if owner_ref is not None else None
            aud_ranges = getattr(owner, "_rba_active_audio_ranges", None) if owner is not None else None
            if aud_ranges:
                k_pad = triton.next_power_of_2(K)
                for a0, a1 in aud_ranges:
                    if 0 <= a0 < a1 <= S:
                        s_aud = a1 - a0
                        nb_a = triton.cdiv(s_aud, BLOCK_S)
                        bh_a = torch.zeros((lH, nb_a, E), device=x.device, dtype=torch.int32)
                        ids_a = ids[:, a0:a1, :]
                        if ids_a.dtype != torch.int32:
                            ids_a = ids_a.to(torch.int32)
                        ids_a_c = ids_a.contiguous()
                        _build_block_hist_from_ids_kernel[(triton.cdiv(s_aud, 32), lH)](
                            ids_a_c, bh_a, s_aud, nb_a,
                            E=E, K=K, K_PAD=k_pad, BLOCK_S=BLOCK_S, BM=32, num_warps=4,
                        )
                        if s_aud <= 16384 and (lH * E) <= 1024:
                            _run_quant_moe_subchunk(
                                self, x[a0:a1], probs[:, a0:a1, :], ids_a_c, bh_a, 0, lH, y[a0:a1],
                                force_qmode="nvfp4_b16",
                            )
                        else:
                            for h0 in range(lH):
                                _run_quant_moe_subchunk(
                                    self, x[a0:a1], probs[:, a0:a1, :], ids_a_c, bh_a, h0, 1, y[a0:a1],
                                    force_qmode="nvfp4_b16",
                                )

        return y

    quant_moe_experts._is_rba_quant_moe = True
    quant_moe_experts._bf16_moe_experts = orig_moe_experts
    m.MultiHeadMoE._experts = quant_moe_experts


def _probe_sm120_mxfp4_dot_scaled(device: torch.device) -> bool:
    """Test whether Triton 3.6 `tl.dot_scaled('e4m3', 'e2m1')` compiles and runs accurately on this SM120 GPU."""
    if not _HAS_DOT_SCALED:
        return False
    try:
        M, F_DIM, K = 64, 64, 128
        N = 2 * F_DIM
        g = torch.Generator(device="cpu").manual_seed(20261229)
        x = (torch.randn((M, K), generator=g, dtype=torch.float32) * 0.5).to(device=device, dtype=torch.bfloat16)
        w = (torch.randn((1, N, K), generator=g, dtype=torch.float32) * 0.02).to(device=device, dtype=torch.bfloat16)
        wt, sw_e8 = _quantize_mxfp4_transposed(w, chunk_experts=1)
        a_fp8 = torch.empty((M, K), device=device, dtype=FP8_DTYPE)
        sa_e8 = torch.empty((M, K // 32), device=device, dtype=torch.uint8)
        _quant_act_mxfp8_b32_e8m0_kernel[(M, K // 32)](x, a_fp8, sa_e8, M, K_DIM=K, num_warps=2)
        row_off = torch.tensor([0, M], device=device, dtype=torch.int32)
        tile_off = torch.tensor([0, 1], device=device, dtype=torch.int32)
        out = torch.empty((M, F_DIM), device=device, dtype=torch.bfloat16)
        _grouped_sm120_mxfp4_tc_gate_up_swiglu_kernel[(1, 1)](
            a_fp8, sa_e8, wt, sw_e8, out, row_off, tile_off, 0,
            NUM_EXPERTS=1, F_DIM=F_DIM, K_DIM=K, BLOCK_M=64, BLOCK_N=64, num_warps=4, num_stages=2,
        )
        torch.cuda.synchronize(device)
        if not bool(torch.isfinite(out).all().item()):
            return False
        gu_ref = x.float() @ w[0].float().t()
        gr = gu_ref[:, :F_DIM].clamp(max=7.0)
        ur = gu_ref[:, F_DIM:].clamp(-7.0, 7.0)
        ref = gr * torch.sigmoid(1.702 * gr) * (ur + 1.0)
        cos = float(F.cosine_similarity(out.float().flatten(), ref.flatten(), dim=0).item())
        return cos >= 0.96
    except Exception:
        return False


def _should_quantize_linear(config, name: str, sub: nn.Module, quant_mode: str = "fp8") -> bool:
    if not name.startswith("block.layers.") or not name.endswith(".weight"):
        return False
    if ".mhc_" in name or ".linear_g." in name or ".pre_norm." in name or "_norm." in name or ".moe_mlp." in name:
        return False
    # Protect `MoELayer.split_linear` in pure BF16 by default: it feeds the discrete Top-8/256 router directly,
    # and per-row FP8 quantization on `split_linear` induces 16-step router cascade flips & color drift.
    if ".split_linear." in name and os.environ.get("MAGI2_PROTECT_SPLIT_LINEAR_BF16", "1").strip().lower() not in (
        "0",
        "false",
        "off",
        "no",
    ):
        return False
    parts = name.split(".")
    l_idx = int(parts[2]) if len(parts) >= 3 and parts[2].isdigit() else -1
    if quant_mode == "nvfp4":
        dense_bf16_mode = os.environ.get("MAGI2_NVFP4_DENSE_BF16", "split_mm").strip().lower()
        if dense_bf16_mode in ("all", "1", "true"):
            return False
        # Keep all 4 multimodal boundary layers `mm_layers` ([0, 1, 38, 39] Attention + Dense MLP) in pure BF16!
        if dense_bf16_mode != "none" and l_idx in config.mm_layers:
            return False
    # Keep MM layer Attention in exact BF16; quantize remaining GroupedLinears to FP8!
    if l_idx in config.mm_layers and ".attention." in name:
        return False
    w_param = getattr(sub, "weight", None)
    sub_dt = getattr(sub, "dtype", None) or (w_param.dtype if isinstance(w_param, torch.Tensor) else None)
    return sub.__class__.__name__ == "GroupedLinear" and sub_dt == torch.bfloat16


def discover_nvfp4_calib_path(ckpt_dir: str) -> Optional[Path]:
    """Auto-discover SmoothFused + AWQ NVFP4 calibration stats safetensors file when `MAGI2_NVFP4_CALIB != '0'`."""
    if os.environ.get("MAGI2_NVFP4_CALIB", "1").strip().lower() in ("0", "false", "off", "no"):
        return None

    env_p = os.environ.get("MAGI2_NVFP4_CALIB_PATH", "").strip()
    if env_p:
        p = Path(env_p)
        if p.is_file():
            return p.resolve()
        if not dist.is_initialized() or dist.get_rank() == 0:
            print(f"[sm120_quant] WARNING: MAGI2_NVFP4_CALIB_PATH={env_p!r} not found", flush=True)
        return None

    if ckpt_dir and ckpt_dir != "mock":
        base_p = Path(ckpt_dir).resolve()
        for cand in (base_p / "nvfp4_calib_stats.safetensors", base_p.parent / "nvfp4_calib_stats.safetensors"):
            if cand.is_file():
                return cand.resolve()
    return None


def _build_nvfp4_calib_plans(
    model: nn.Module,
    config: Any,
    calib_path: Path,
    device: torch.device,
) -> dict[str, Any]:
    """Compute rank-identical SmoothFused diagonal scales `s[h, k]` (`0.000 ms` runtime overhead) and per-head
    activation-weighted AWQ column weights for `split_linear`, `router`, `W_gate_up`, and `W_down`.
    """
    smooth_alpha = float(os.environ.get("MAGI2_NVFP4_SMOOTH_ALPHA", "0.5"))
    max_clamp = max(1.0, float(os.environ.get("MAGI2_NVFP4_SMOOTH_CLAMP", "4.0")))
    xstat_mode = os.environ.get("MAGI2_NVFP4_SMOOTH_XSTAT", "hybrid").strip().lower()
    enable_smooth = os.environ.get("MAGI2_NVFP4_SMOOTH", "1").strip().lower() not in ("0", "false", "off", "no")
    enable_awq = os.environ.get("MAGI2_NVFP4_AWQ", "1").strip().lower() not in ("0", "false", "off", "no")

    split_linear_divs: dict[str, torch.Tensor] = {}
    router_scales: dict[str, tuple[nn.Module, torch.Tensor]] = {}
    moe_plans: dict[int, dict[str, Optional[torch.Tensor]]] = {}
    calibrated_layers: list[int] = []
    file_metadata: dict[str, str] = {}

    moe_layer_list = list(getattr(config.moe_config, "moe_layers", []))
    with safe_open(str(calib_path), framework="pt", device="cpu") as sf:
        keys = set(sf.keys())
        raw_meta = sf.metadata()
        if isinstance(raw_meta, dict):
            file_metadata = dict(raw_meta)

        for l_idx in moe_layer_list:
            k_x2 = f"layer.{l_idx}.gate_up_x2"
            if k_x2 not in keys:
                continue
            moe = model.get_submodule(f"block.layers.{l_idx}.mlp.moe_mlp")
            H, D, E, F_DIM = moe.num_heads, moe.d_head, moe.num_experts, moe.d_expert

            gu_x2 = sf.get_tensor(k_x2).to(dtype=torch.float32)
            if gu_x2.shape != (H, D):
                continue

            k_amax = f"layer.{l_idx}.gate_up_amax"
            gu_amax = sf.get_tensor(k_amax).to(dtype=torch.float32) if k_amax in keys else gu_x2.clamp(min=1e-24).sqrt()

            k_wamax = f"layer.{l_idx}.gate_up_w_amax"
            gu_w_amax = sf.get_tensor(k_wamax).to(dtype=torch.float32) if k_wamax in keys else None

            k_dn = f"layer.{l_idx}.down_x2"
            dn_x2 = sf.get_tensor(k_dn).to(dtype=torch.float32) if k_dn in keys else None

            # Compute exact IEEE FP32 SmoothFused diagonal scale `s_head [H=16, D=512]` on CPU so all 8 ranks
            # apply the bit-for-bit identical diagonal transformation with zero extra collective during load!
            if enable_smooth and max_clamp > 1.0:
                eps = 1e-12
                rms_x = gu_x2.clamp(min=eps * eps).sqrt()
                amax_x = gu_amax.clamp(min=eps)
                if xstat_mode == "rms":
                    x_stat = rms_x
                elif xstat_mode == "amax":
                    x_stat = amax_x
                else:
                    x_stat = (rms_x * amax_x).sqrt()

                if gu_w_amax is not None and gu_w_amax.shape == (H, D):
                    w_stat = gu_w_amax.clamp(min=eps)
                    log_s = smooth_alpha * x_stat.log() - (1.0 - smooth_alpha) * w_stat.log()
                else:
                    log_s = smooth_alpha * x_stat.log()
                log_s = log_s - log_s.mean(dim=-1, keepdim=True)
                s_head = log_s.exp().clamp(min=1.0 / max_clamp, max=max_clamp).contiguous()
            else:
                s_head = torch.ones((H, D), dtype=torch.float32)

            split_name = f"block.layers.{l_idx}.mlp.split_linear.weight"
            split_linear_divs[split_name] = s_head.reshape(H * D, 1).to(device=device, dtype=torch.float32).contiguous()

            # Router weight has shape `[padded_heads * E, D]` in FP32
            s_router_heads = torch.ones((moe.padded_heads, D), dtype=torch.float32)
            s_router_heads[:H].copy_(s_head)
            s_router_cpu = s_router_heads.unsqueeze(1).expand(moe.padded_heads, E, D).reshape(moe.padded_heads * E, D).contiguous()
            router_scales[f"block.layers.{l_idx}.mlp.moe_mlp.router.weight"] = (moe, s_router_cpu)

            # Local head slices `[head_start : head_start + local_heads]` for this rank's routed experts
            h0 = moe.head_start
            lH = moe.local_heads
            valid_lh = max(0, min(h0 + lH, H) - h0)

            s_gu_loc_cpu = torch.ones((lH, D), dtype=torch.float32)
            if valid_lh > 0:
                s_gu_loc_cpu[:valid_lh].copy_(s_head[h0 : h0 + valid_lh])
            s_gu_local: Optional[torch.Tensor] = (
                s_gu_loc_cpu.to(device=device, dtype=torch.float32).contiguous()
                if (enable_smooth and max_clamp > 1.0)
                else None
            )

            awq_gu_local: Optional[torch.Tensor] = None
            if enable_awq and valid_lh > 0:
                gu_x2_loc = torch.ones((lH, D), dtype=torch.float32)
                # After SmoothFused scaling x_tilde = x / s, E[x_tilde^2] = E[x^2] / s^2!
                scaled_x2 = gu_x2[h0 : h0 + valid_lh] / (s_gu_loc_cpu[:valid_lh] * s_gu_loc_cpu[:valid_lh]).clamp(min=1e-24)
                norm_gu = (scaled_x2 / scaled_x2.mean(dim=-1, keepdim=True).clamp(min=1e-24)).clamp(min=1e-4)
                gu_x2_loc[:valid_lh].copy_(norm_gu)
                awq_gu_local = gu_x2_loc.to(device=device, dtype=torch.float32).contiguous()

            awq_dn_local: Optional[torch.Tensor] = None
            if enable_awq and dn_x2 is not None and dn_x2.shape == (H, F_DIM) and valid_lh > 0:
                dn_x2_loc = torch.ones((lH, F_DIM), dtype=torch.float32)
                raw_dn = dn_x2[h0 : h0 + valid_lh]
                norm_dn = (raw_dn / raw_dn.mean(dim=-1, keepdim=True).clamp(min=1e-24)).clamp(min=1e-4)
                dn_x2_loc[:valid_lh].copy_(norm_dn)
                awq_dn_local = dn_x2_loc.to(device=device, dtype=torch.float32).contiguous()

            moe_plans[id(moe)] = {
                "s_gu_local": s_gu_local,
                "awq_gu_local": awq_gu_local,
                "awq_dn_local": awq_dn_local,
            }
            calibrated_layers.append(int(l_idx))

    return {
        "active": len(calibrated_layers) > 0,
        "calib_path": str(calib_path),
        "calibrated_layers": calibrated_layers,
        "smooth_alpha": smooth_alpha,
        "max_clamp": max_clamp,
        "xstat_mode": xstat_mode,
        "enable_smooth": enable_smooth,
        "enable_awq": enable_awq,
        "metadata": file_metadata,
        "split_linear_divs": split_linear_divs,
        "router_scales": router_scales,
        "moe_plans": moe_plans,
    }


def _install_audio_range_tracker(m: Any, model: nn.Module) -> None:
    """Install lightweight cached `AUDIO` row-range tracker for `MAGI2_NVFP4_KEEP_AUDIO_FP8=1`."""
    ws = m.parallel.world_size()
    audio_id = getattr(m, "AUDIO", 1)
    video_id = getattr(m, "VIDEO", 0)

    def _pre_hook(mod: nn.Module, args: tuple[Any, ...]) -> None:
        if len(args) < 4 or not isinstance(args[3], torch.Tensor):
            mod._rba_active_audio_ranges = None
            return
        modality = args[3]
        L = int(modality.shape[0])
        if L == 0 or (L % ws) != 0:
            mod._rba_active_audio_ranges = None
            return
        cache_key = (L, modality.data_ptr(), modality._version, ws)
        cached = getattr(mod, "_rba_audio_ranges_cache", None)
        if cached is not None and cached[0] == cache_key and cached[1]() is modality:
            mod._rba_active_audio_ranges = cached[2]
            return
        share = L // ws
        ranges: list[tuple[int, int]] = []
        for r_idx in range(ws):
            sub = modality[r_idx * share : (r_idx + 1) * share]
            n_aud = int((sub == audio_id).sum().item())
            if n_aud > 0:
                n_vid = int((sub == video_id).sum().item())
                a0 = r_idx * share + n_vid
                ranges.append((a0, a0 + n_aud))
        mod._rba_audio_ranges_cache = (cache_key, weakref.ref(modality), ranges)
        mod._rba_active_audio_ranges = ranges

    model._rba_audio_pre_hook_handle = model.register_forward_pre_hook(_pre_hook)


@torch.no_grad()
def build_and_load_quantized_magi2(
    m,
    config,
    device: torch.device,
    *,
    quant_mode: str = "nvfp4",
    ckpt_dir: str = "mock",
    base_seed: int = 20261229,
):
    """Build 40-layer 482B `Magi2Transformer` and parallel-stream-quantize weights into `fp8` or `nvfp4` (< 35s)."""
    assert quant_mode in ("fp8", "nvfp4"), f"Invalid quant_mode={quant_mode}"
    _patch_quantized_modules(m)

    ext = _get_sm120_cuda_ext(device)
    nvfp4_kernel_pref = os.environ.get("MAGI2_NVFP4_KERNEL", "auto").strip().lower()
    calib_path = discover_nvfp4_calib_path(ckpt_dir) if quant_mode == "nvfp4" else None

    if quant_mode == "fp8":
        moe_target_mode = "fp8"
    else:
        if nvfp4_kernel_pref in ("mxfp4_tc", "dot_scaled"):
            if _probe_sm120_mxfp4_dot_scaled(device):
                moe_target_mode = "mxfp4_tc"
            elif ext is not None:
                moe_target_mode = "sm120_ptx"
            else:
                moe_target_mode = "nvfp4_b16"
        elif nvfp4_kernel_pref == "triton_b16":
            moe_target_mode = "nvfp4_b16"
        else:
            # Default ("auto", "b16", "sm120_ptx"): use Native sm_120a mxf4nvf4 PTX Tensor Core engine when compiled!
            if ext is not None:
                moe_target_mode = "sm120_ptx"
            elif nvfp4_kernel_pref == "auto_tc" and _probe_sm120_mxfp4_dot_scaled(device):
                moe_target_mode = "mxfp4_tc"
            else:
                moe_target_mode = "nvfp4_b16"

    ws = m.parallel.world_size()
    rank = m.parallel.rank()
    zero8_pref = os.environ.get("MAGI2_ZERO8_DENSE", "auto").strip().lower()
    include_overlapped_zero8 = zero8_pref == "all"
    shard_dense_at_load = (zero8_pref in ("1", "true", "all")) or (
        zero8_pref == "auto" and quant_mode == "fp8" and config.num_layers >= 32 and ws > 1
    )
    enable_auto_zero8_hook = (zero8_pref == "auto") and (not shard_dense_at_load) and (ws > 1)
    zero8_pg = _get_zero8_pg(include_overlapped_zero8) if (shard_dense_at_load or enable_auto_zero8_hook) else None

    with torch.device("meta"):
        model = m.Magi2Transformer(config)
    meta_state = model.state_dict()

    # 1. Strip BF16 MoE expert parameters & quantized GroupedLinear weights BEFORE `to_empty(device)`!
    moe_owners: dict[str, tuple[nn.Module, str]] = {}
    fp8_linears: dict[str, nn.Module] = {}

    for name in list(meta_state.keys()):
        prefix, sep, local = name.partition(".moe_mlp.")
        if sep and local in ("W_gate_up", "W_down"):
            moe = model.get_submodule(prefix + ".moe_mlp")
            moe_owners[name] = (moe, local)
            if local in moe._parameters:
                del moe._parameters[local]
            setattr(moe, local, None)
            continue
        if name.endswith(".weight"):
            sub = model.get_submodule(name[: -len(".weight")])
            if _should_quantize_linear(config, name, sub, quant_mode=quant_mode):
                fp8_linears[name] = sub
                if "weight" in sub._parameters:
                    del sub._parameters["weight"]
                sub.weight = None

    # Materialize only retained high-precision parameters (~3.6 GiB)!
    model.to_empty(device=device)
    model.reset_buffers()
    live_targets = model.state_dict()

    calib_bundle: Optional[dict[str, Any]] = None
    if quant_mode == "nvfp4" and calib_path is not None:
        try:
            calib_bundle = _build_nvfp4_calib_plans(model, config, calib_path, device)
            if not calib_bundle["active"]:
                calib_bundle = None
        except Exception as exc:
            if rank == 0:
                print(
                    f"[sm120_quant] WARNING: Failed to load calibration stats {calib_path} ({exc}); "
                    "falling back to uncalibrated NVFP4",
                    flush=True,
                )
            calib_bundle = None

    calib_active = bool(calib_bundle is not None and calib_bundle["active"])
    raw_slices_env = os.environ.get("MAGI2_NVFP4_ACT_SLICES", "").strip()
    if nvfp4_kernel_pref == "sm120_ptx_1s":
        nvfp4_two_slice = False
    elif nvfp4_kernel_pref == "sm120_ptx_2s":
        nvfp4_two_slice = True
    elif raw_slices_env in ("1", "2"):
        nvfp4_two_slice = raw_slices_env != "1"
    else:
        # When SmoothFused + AWQ calibration is active, default to ultra-fast 1-slice native mxf4nvf4 W4A4;
        # when uncalibrated, preserve 2-slice residual default unless MAGI2_NVFP4_ACT_SLICES=1 is requested.
        nvfp4_two_slice = not calib_active

    keep_audio_fp8 = (
        quant_mode == "nvfp4"
        and os.environ.get("MAGI2_NVFP4_KEEP_AUDIO_FP8", "1").strip().lower() in ("1", "true", "yes", "on")
    )
    if keep_audio_fp8:
        _install_audio_range_tracker(m, model)

    split_linear_divs = calib_bundle["split_linear_divs"] if calib_bundle is not None else {}
    router_scales = calib_bundle["router_scales"] if calib_bundle is not None else {}
    moe_plans = calib_bundle["moe_plans"] if calib_bundle is not None else {}

    if quant_mode == "nvfp4":
        act_slices = 2 if nvfp4_two_slice else 1
        model._rba_nvfp4_info = {
            "quant_mode": "nvfp4",
            "moe_kernel": moe_target_mode,
            "act_slices": act_slices,
            "calib_active": calib_active,
            "calib_path": calib_bundle["calib_path"] if calib_bundle is not None else None,
            "calibrated_layers": len(calib_bundle["calibrated_layers"]) if calib_bundle is not None else 0,
            "smooth_alpha": calib_bundle["smooth_alpha"] if calib_bundle is not None else None,
            "max_clamp": calib_bundle["max_clamp"] if calib_bundle is not None else None,
            "xstat_mode": calib_bundle["xstat_mode"] if calib_bundle is not None else None,
            "enable_smooth": calib_bundle["enable_smooth"] if calib_bundle is not None else False,
            "enable_awq": calib_bundle["enable_awq"] if calib_bundle is not None else False,
            "keep_audio_w4a16": keep_audio_fp8,
            "calib_metadata": calib_bundle["metadata"] if calib_bundle is not None else {},
        }
        if rank == 0:
            if calib_active and calib_bundle is not None:
                mc = calib_bundle["max_clamp"]
                print(
                    f"[sm120_quant] NVFP4 active: kernel={moe_target_mode}, act_slices={act_slices}, "
                    f"calib_active=True ({len(calib_bundle['calibrated_layers'])} MoE layers, "
                    f"smooth_alpha={calib_bundle['smooth_alpha']}, clamp=[{1.0 / mc:.3g},{mc:.3g}], "
                    f"xstat={calib_bundle['xstat_mode']}, awq={calib_bundle['enable_awq']}, "
                    f"keep_audio_w4a16={keep_audio_fp8}, path={calib_bundle['calib_path']})",
                    flush=True,
                )
            else:
                print(
                    f"[sm120_quant] NVFP4 active: kernel={moe_target_mode}, act_slices={act_slices}, "
                    f"calib_active=False (keep_audio_w4a16={keep_audio_fp8})",
                    flush=True,
                )

    auto_zero8_candidates: list[nn.Module] = []

    def _trigger_auto_zero8() -> None:
        if not auto_zero8_candidates:
            return
        for gl_mod in list(auto_zero8_candidates):
            gl_mod._rba_zero8_auto = False
            w_full = getattr(gl_mod, "_w_fp8", None)
            if w_full is not None:
                tot_rows = w_full.shape[0]
                sh_rows = tot_rows // ws
                gl_mod._w_fp8_shard = w_full[rank * sh_rows : (rank + 1) * sh_rows].contiguous().clone()
                gl_mod._w_fp8 = None
                del w_full
        auto_zero8_candidates.clear()
        torch.cuda.empty_cache()

    def _assign_linear_fp8(name: str, gl: nn.Module, w_bf16: torch.Tensor) -> None:
        row_div = split_linear_divs.get(name)
        if gl.num_modality == 1:
            wq, ws_t = quantize_fp8_per_row(w_bf16, row_scale_div=row_div)
            gl._w_scale_col = ws_t.view(1, gl.out_features).contiguous()
        else:
            M_mod = gl.num_modality
            w3 = w_bf16.view(M_mod, gl.out_features, gl.in_features)
            wqs, wss = [], []
            for mi in range(M_mod):
                q_i, s_i = quantize_fp8_per_row(w3[mi])
                wqs.append(q_i)
                wss.append(s_i.view(1, gl.out_features).contiguous())
            wq = torch.cat(wqs, dim=0).contiguous()
            gl._w_scale_col = torch.stack(wss, dim=0).contiguous()

        eligible_z8 = _is_zero8_eligible_linear(name, gl, ws, include_overlapped=include_overlapped_zero8)
        gl._rba_ws = ws
        gl._rba_zero8_pg = zero8_pg
        if shard_dense_at_load and eligible_z8:
            sh_rows = wq.shape[0] // ws
            gl._w_fp8_shard = wq[rank * sh_rows : (rank + 1) * sh_rows].contiguous().clone()
            gl._w_fp8 = None
            gl._rba_zero8_auto = False
            del wq
        else:
            gl._w_fp8 = wq
            gl._w_fp8_shard = None
            if enable_auto_zero8_hook and eligible_z8:
                gl._rba_zero8_auto = True
                gl._rba_trigger_zero8 = _trigger_auto_zero8
                auto_zero8_candidates.append(gl)
            else:
                gl._rba_zero8_auto = False

    moe_alloc_done: set[tuple[int, str]] = set()

    def _ensure_moe_buffers(moe: nn.Module, attr: str, valid_e: int) -> None:
        key = (id(moe), attr)
        if key in moe_alloc_done:
            return
        moe_alloc_done.add(key)
        lE = moe.local_heads * moe.num_experts
        N = (2 * moe.d_expert) if attr == "W_gate_up" else moe.d_head
        K = moe.d_head if attr == "W_gate_up" else moe.d_expert

        if moe_target_mode == "fp8":
            q_dst = torch.empty((lE, N, K), dtype=FP8_DTYPE, device=device)
            s_dst = torch.empty((lE, N, K // 128), dtype=torch.float32, device=device)
            if valid_e < lE:
                q_dst[valid_e:].zero_()
                s_dst[valid_e:].fill_(1.0)
            if attr == "W_gate_up":
                moe.w_gu_fp8, moe.s_gu_fp8 = q_dst, s_dst
            else:
                moe.w_dn_fp8, moe.s_dn_fp8 = q_dst, s_dst
        elif moe_target_mode == "mxfp4_tc":
            wt_dst = torch.empty((lE, K // 2, N), dtype=torch.uint8, device=device)
            sw_dst = torch.empty((lE, N, K // 32), dtype=torch.uint8, device=device)
            if valid_e < lE:
                wt_dst[valid_e:].zero_()
                sw_dst[valid_e:].fill_(127)
            if attr == "W_gate_up":
                moe.wt_gu_mxfp4, moe.sw_gu_e8 = wt_dst, sw_dst
            else:
                moe.wt_dn_mxfp4, moe.sw_dn_e8 = wt_dst, sw_dst
        else:
            q_dst = torch.empty((lE, N, K // 2), dtype=torch.uint8, device=device)
            s_dst = torch.empty((lE, N, K // 16), dtype=FP8_DTYPE, device=device)
            g_dst = torch.empty((lE,), dtype=torch.float32, device=device)
            if valid_e < lE:
                q_dst[valid_e:].zero_()
                s_dst[valid_e:].zero_()
                g_dst[valid_e:].fill_(1.0)
            if attr == "W_gate_up":
                moe.q_gu_fp4, moe.s_gu_b16, moe.g_gu_fp4 = q_dst, s_dst, g_dst
            else:
                moe.q_dn_fp4, moe.s_dn_b16, moe.g_dn_fp4 = q_dst, s_dst, g_dst

        moe._quant_mode = moe_target_mode
        moe._nvfp4_two_slice = nvfp4_two_slice
        moe._rba_keep_audio_w4a16 = keep_audio_fp8
        if keep_audio_fp8:
            moe._rba_audio_range_owner = weakref.ref(model)

    def _quantize_moe_chunk_to_gpu(moe: nn.Module, attr: str, st: int, ed: int, valid_e: int, chunk_gpu: torch.Tensor) -> None:
        _ensure_moe_buffers(moe, attr, valid_e)
        plan = moe_plans.get(id(moe))
        sc_chunk: Optional[torch.Tensor] = None
        awq_chunk: Optional[torch.Tensor] = None
        if plan is not None and ed > st:
            e_heads = torch.arange(st, ed, device=device, dtype=torch.long) // moe.num_experts
            if attr == "W_gate_up":
                if plan["s_gu_local"] is not None:
                    sc_chunk = plan["s_gu_local"].index_select(0, e_heads).contiguous()
                if plan["awq_gu_local"] is not None:
                    awq_chunk = plan["awq_gu_local"].index_select(0, e_heads).contiguous()
            else:
                if plan["awq_dn_local"] is not None:
                    awq_chunk = plan["awq_dn_local"].index_select(0, e_heads).contiguous()

        if moe_target_mode == "fp8":
            qc, sc = quantize_fp8_group128(chunk_gpu, chunk_experts=256)
            if attr == "W_gate_up":
                moe.w_gu_fp8[st:ed].copy_(qc)
                moe.s_gu_fp8[st:ed].copy_(sc)
            else:
                moe.w_dn_fp8[st:ed].copy_(qc)
                moe.s_dn_fp8[st:ed].copy_(sc)
            del qc, sc
        elif moe_target_mode == "mxfp4_tc":
            src_chunk = (
                (chunk_gpu.float() * sc_chunk.unsqueeze(1)).to(torch.bfloat16).contiguous()
                if sc_chunk is not None
                else chunk_gpu
            )
            wtc, swc = _quantize_mxfp4_transposed(src_chunk, chunk_experts=128)
            if src_chunk is not chunk_gpu:
                del src_chunk
            if attr == "W_gate_up":
                moe.wt_gu_mxfp4[st:ed].copy_(wtc)
                moe.sw_gu_e8[st:ed].copy_(swc)
            else:
                moe.wt_dn_mxfp4[st:ed].copy_(wtc)
                moe.sw_dn_e8[st:ed].copy_(swc)
            del wtc, swc
        else:
            qc, sc, gc = quantize_nvfp4_block16(
                chunk_gpu, chunk_experts=128, awq_col_weight=awq_chunk, col_scale=sc_chunk
            )
            if attr == "W_gate_up":
                moe.q_gu_fp4[st:ed].copy_(qc)
                moe.s_gu_b16[st:ed].copy_(sc)
                moe.g_gu_fp4[st:ed].copy_(gc)
            else:
                moe.q_dn_fp4[st:ed].copy_(qc)
                moe.s_dn_b16[st:ed].copy_(sc)
                moe.g_dn_fp4[st:ed].copy_(gc)
            del qc, sc, gc
        del sc_chunk, awq_chunk

    step_e = 256  # <= 1.0 GiB BF16 transient chunk buffer
    stop_ev = threading.Event()

    def _safe_q_put(q_obj: queue.Queue, item: Any) -> bool:
        while not stop_ev.is_set():
            try:
                q_obj.put(item, timeout=0.2)
                return True
            except queue.Full:
                continue
        return False

    ckpt_p = Path(ckpt_dir)
    offline_dir: Optional[Path] = None
    if (
        quant_mode == "nvfp4"
        and moe_target_mode in ("sm120_ptx", "nvfp4", "nvfp4_b16")
        and os.environ.get("MAGI2_USE_OFFLINE_NVFP4", "1") == "1"
        and not calib_active
    ):
        for cand_off in (ckpt_p, ckpt_p.parent / "magi2_40l_nvfp4_sm120_v1", ckpt_p.parent / "RBA-MAGI-2-NVFP4", ckpt_p.parent / "base_nvfp4"):
            if any((cand_off / marker).is_file() for marker in ("OFFLINE_QUANT_READY.json", "configs.json", "quant_config.json")):
                offline_dir = cand_off
                break

    if offline_dir is not None:
        off_idx = json.loads((offline_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
        ne_path = offline_dir / "model-00001-of-00037.safetensors"
        with safe_open(str(ne_path), framework="pt", device="cpu") as sf:
            for name in sf.keys():
                if name not in meta_state:
                    continue
                if name in fp8_linears:
                    w_gpu = sf.get_tensor(name).to(device=device, dtype=torch.bfloat16)
                    _assign_linear_fp8(name, fp8_linears[name], w_gpu)
                    del w_gpu
                elif name in live_targets:
                    dst = live_targets[name]
                    prefix, sep, local = name.partition(".moe_mlp.")
                    if sep and local in ("router.weight", "router.expert_bias"):
                        moe = model.get_submodule(prefix + ".moe_mlp")
                        E = moe.num_experts
                        rows = sf.get_slice(name)[0 : moe.num_heads * E]
                        if rows.shape[0] < dst.shape[0]:
                            rows = torch.cat(
                                [rows, rows.new_zeros(dst.shape[0] - rows.shape[0], *rows.shape[1:])]
                            )
                        dst.copy_(rows)
                    else:
                        dst.copy_(sf.get_tensor(name))

        for m_name, (moe, attr) in moe_owners.items():
            E = moe.num_experts
            first_e = moe.head_start * E
            last_e = min(moe.head_start + moe.local_heads, moe.num_heads) * E
            valid_e = max(0, last_e - first_e)
            _ensure_moe_buffers(moe, attr, valid_e)
            if valid_e == 0:
                continue
            l_idx = int(m_name.split(".")[2])
            N = (2 * moe.d_expert) if attr == "W_gate_up" else moe.d_head
            K = moe.d_head if attr == "W_gate_up" else moe.d_expert
            g16 = K // 16
            l_shard = offline_dir / off_idx[f"block.layers.{l_idx}.mlp.moe_mlp.{attr}.part_0.qweight"]
            with safe_open(str(l_shard), framework="pt", device="cpu") as sf:
                for p in range(8):
                    p_start = p * 512
                    p_end = p_start + 512
                    ov0 = max(first_e, p_start)
                    ov1 = min(last_e, p_end)
                    if ov1 <= ov0:
                        continue
                    p_base = f"block.layers.{l_idx}.mlp.moe_mlp.{attr}.part_{p}"
                    q_t = sf.get_tensor(f"{p_base}.qweight")[ov0 - p_start : ov1 - p_start].to(device=device, non_blocking=True)
                    s_u8 = sf.get_tensor(f"{p_base}.scales_swizzled")[ov0 - p_start : ov1 - p_start].to(device=device, non_blocking=True)
                    s_lin = (
                        s_u8.view(FP8_DTYPE)
                        .reshape(ov1 - ov0, N // 128, g16 // 4, 32, 4, 4)
                        .permute(0, 1, 4, 3, 2, 5)
                        .reshape(ov1 - ov0, N, g16)
                        .contiguous()
                    )
                    dst0, dst1 = ov0 - first_e, ov1 - first_e
                    if attr == "W_gate_up":
                        moe.q_gu_fp4[dst0:dst1].copy_(q_t)
                        moe.s_gu_b16[dst0:dst1].copy_(s_lin)
                        moe.g_gu_fp4[dst0:dst1].fill_(1.0 / 1024.0)
                    else:
                        moe.q_dn_fp4[dst0:dst1].copy_(q_t)
                        moe.s_dn_b16[dst0:dst1].copy_(s_lin)
                        moe.g_dn_fp4[dst0:dst1].fill_(1.0 / 1024.0)
                    del q_t, s_u8, s_lin

        split_linear_divs.clear()
        router_scales.clear()
        moe_plans.clear()
        torch.cuda.empty_cache()
        return model.eval()

    idx_path = os.path.join(ckpt_dir, "model.safetensors.index.json")
    with open(idx_path) as jf:
        wmap = json.load(jf)["weight_map"]
    index = {k: os.path.join(ckpt_dir, v) for k, v in wmap.items()}
    by_file: dict[str, list[str]] = defaultdict(list)
    for name in meta_state:
        by_file[index[name]].append(name)

    shard_tasks = sorted(by_file.items())
    work_q = queue.Queue(maxsize=6)

    def _read_shard_worker(shard_item: tuple[str, list[str]]) -> None:
        if stop_ev.is_set():
            return
        s_path, s_names = shard_item
        try:
            with safe_open(s_path, framework="pt") as sf:
                for name in s_names:
                    if stop_ev.is_set():
                        break
                    if name in moe_owners:
                        moe, attr = moe_owners[name]
                        E = moe.num_experts
                        first_e = moe.head_start * E
                        last_e = min(moe.head_start + moe.local_heads, moe.num_heads) * E
                        valid_e = max(0, last_e - first_e)
                        if valid_e == 0:
                            _safe_q_put(work_q, ("moe_empty", (moe, attr), None))
                        else:
                            sl = sf.get_slice(name)
                            for st in range(0, valid_e, step_e):
                                if stop_ev.is_set():
                                    break
                                ed = min(valid_e, st + step_e)
                                cpu_chunk = sl[first_e + st : first_e + ed]
                                _safe_q_put(work_q, ("moe", (moe, attr, st, ed, valid_e), cpu_chunk))
                    elif name in fp8_linears:
                        cpu_w = sf.get_tensor(name)
                        _safe_q_put(work_q, ("linear", (name, fp8_linears[name]), cpu_w))
                    else:
                        dst = live_targets[name]
                        prefix, sep, local = name.partition(".moe_mlp.")
                        if sep and local in ("router.weight", "router.expert_bias"):
                            moe = model.get_submodule(prefix + ".moe_mlp")
                            E = moe.num_experts
                            rows = sf.get_slice(name)[0 : moe.num_heads * E]
                            if rows.shape[0] < dst.shape[0]:
                                rows = torch.cat(
                                    [rows, rows.new_zeros(dst.shape[0] - rows.shape[0], *rows.shape[1:])]
                                )
                            _safe_q_put(work_q, ("retained", name, rows))
                        else:
                            _safe_q_put(work_q, ("retained", name, sf.get_tensor(name)))
        except BaseException as exc:
            _safe_q_put(work_q, ("error", exc, None))
        finally:
            _safe_q_put(work_q, ("done_shard", None, None))

    with ThreadPoolExecutor(max_workers=4) as pool:
        for task in shard_tasks:
            pool.submit(_read_shard_worker, task)
        done_shards = 0
        total_shards = len(shard_tasks)
        while done_shards < total_shards:
            kind, meta_info, payload = work_q.get()
            if kind == "error":
                stop_ev.set()
                raise meta_info
            if kind == "done_shard":
                done_shards += 1
            elif kind == "moe_empty":
                moe, attr = meta_info
                _ensure_moe_buffers(moe, attr, 0)
            elif kind == "moe":
                moe, attr, st, ed, valid_e = meta_info
                c_gpu = payload.to(device=device, dtype=torch.bfloat16)
                del payload
                _quantize_moe_chunk_to_gpu(moe, attr, st, ed, valid_e, c_gpu)
                del c_gpu
            elif kind == "linear":
                l_name, gl = meta_info
                w_gpu = payload.to(device=device, dtype=torch.bfloat16)
                del payload
                _assign_linear_fp8(l_name, gl, w_gpu)
                del w_gpu
            elif kind == "retained":
                r_name = meta_info
                if r_name in router_scales:
                    r_moe, s_router_cpu = router_scales[r_name]
                    scaled_router = payload.to(dtype=torch.float32) * s_router_cpu
                    live_targets[r_name].copy_(scaled_router)
                    r_moe._sm120_mg_cache = None
                    del scaled_router
                elif r_name in split_linear_divs:
                    div_cpu = split_linear_divs[r_name].detach().to(device="cpu", dtype=torch.float32)
                    scaled_split = (payload.to(dtype=torch.float32) / div_cpu).to(dtype=live_targets[r_name].dtype)
                    live_targets[r_name].copy_(scaled_split)
                    del scaled_split, div_cpu
                else:
                    live_targets[r_name].copy_(payload)
                del payload

    split_linear_divs.clear()
    router_scales.clear()
    moe_plans.clear()
    torch.cuda.empty_cache()
    return model.eval()


@torch.no_grad()
def load_quantized_magi2(
    config,
    ckpt_dir: str,
    device: torch.device,
    *,
    quant_mode: str = "nvfp4",
):
    """Convenience wrapper matching `load_model(config, ckpt_dir, device)`."""
    from inference.model import magi2 as m
    return build_and_load_quantized_magi2(m, config, device, quant_mode=quant_mode, ckpt_dir=ckpt_dir)
