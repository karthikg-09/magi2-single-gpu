"""Optional FP8 E4M3 score-only transforms, independent of attention QK/PV quantization."""
from __future__ import annotations

import math

import torch
from torch import Tensor

from magi_sparse.protect.se.harness.errors import Refused

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None

_FP8_E4M3_MAX = 448.0


if triton is not None:
    @triton.jit
    def _fp8_row_quant_kernel(X, VR, Q_OUT, SC_OUT, D, BD: tl.constexpr, HAS_VR: tl.constexpr):
        """Fused 1-launch per-row symmetric FP8 E4M3 quantizer with optional invalid-row sentinel."""
        row = tl.program_id(0).to(tl.int64)
        d = tl.arange(0, BD)
        m = d < D
        if HAS_VR:
            valid = tl.load(VR + row) != 0
            if not valid:
                tl.store(SC_OUT + row, -1.0)
                tl.store(Q_OUT + row * D + d, tl.zeros([BD], dtype=tl.float8e4nv), mask=m)
                return
        x = tl.load(X + row * D + d, mask=m, other=0.0).to(tl.float32)
        amax = tl.max(tl.abs(x), axis=0)
        sc = tl.maximum(amax, 1e-12) * (1.0 / 448.0)
        q = tl.clamp(tl.math.div_rn(x, sc), -448.0, 448.0).to(tl.float8e4nv)
        tl.store(SC_OUT + row, sc)
        tl.store(Q_OUT + row * D + d, q, mask=m)

def fp8_row_quant(x: Tensor, valid_row: Tensor | None = None) -> tuple[Tensor, Tensor]:
    """Per-row symmetric FP8 E4M3 quantizer for ``x`` ``[..., D]``.

    Returns ``(q_fp8, scale)`` where ``scale`` is FP32 ``[...]`` and ``q_fp8.float() * scale.unsqueeze(-1)``
    approximates ``x``. On CUDA, ``q_fp8`` has dtype ``torch.float8_e4m3fn``; on CPU, returns FP32 values rounded
    through ``torch.float8_e4m3fn``. When ``valid_row``
    (bool tensor broadcastable to ``x.shape[:-1]``) is given, invalid rows are marked with ``scale = -1.0`` and
    zeroed quantized values. Callers using FP8 compute MUST check ``"fp8" in setting.precisions``.
    """
    if x.ndim < 1 or x.shape[-1] == 0:
        raise Refused(f"fp8_row_quant: expected tensor with non-empty last dim, got shape {tuple(x.shape)}")
    if not x.is_floating_point():
        raise Refused(f"fp8_row_quant: expected floating-point tensor, got dtype {x.dtype}")
    D = x.shape[-1]
    lead = x.shape[:-1]
    # On SM89 the Triton conversion diverges from FP32 -> E4M3 near rounding
    # boundaries. Keep the fused path on Hopper and cast directly elsewhere.
    if (triton is not None and x.is_cuda and x.stride(-1) == 1 and D <= 4096
            and torch.cuda.get_device_capability(x.device)[0] == 9):
        rows = int(math.prod(lead)) if lead else 1
        xc = x.contiguous().view(rows, D)
        q_out = torch.empty((rows, D), dtype=torch.float8_e4m3fn, device=x.device)
        sc_out = torch.empty((rows,), dtype=torch.float32, device=x.device)
        has_vr = valid_row is not None
        vr_t = (
            valid_row.to(dtype=torch.bool, device=x.device).expand(lead).contiguous().view(rows).view(torch.uint8)
            if has_vr else torch.empty((1,), dtype=torch.uint8, device=x.device)
        )
        if rows > 0:
            _fp8_row_quant_kernel[(rows,)](
                xc, vr_t, q_out, sc_out, D,
                BD=triton.next_power_of_2(D), HAS_VR=has_vr, num_warps=4,
            )
        return q_out.reshape(*lead, D), sc_out.reshape(lead)
    xf = x.float()
    sc = xf.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12) * (1.0 / _FP8_E4M3_MAX)
    scaled = (xf / sc).clamp(-_FP8_E4M3_MAX, _FP8_E4M3_MAX)
    sc_out = sc.squeeze(-1).contiguous()
    if valid_row is not None:
        vr = valid_row.to(dtype=torch.bool, device=x.device).expand(sc_out.shape)
        sc_out = sc_out.masked_fill(~vr, -1.0)
        scaled = scaled.masked_fill(~vr.unsqueeze(-1), 0.0)
    q = scaled.to(torch.float8_e4m3fn).contiguous()
    if not x.is_cuda:
        q = q.float()
    return q, sc_out


def fp8_dot_scores(q: Tensor, k: Tensor, scale: float = 1.0) -> Tensor:
    """Score-only FP8 E4M3 dot product ``scale * (q @ k^T)`` -> fp32 ``[..., M, N]`` via ``fp8_row_quant``.

    Quantizes rows of ``q`` ``[..., M, D]`` and ``k`` ``[..., N, D]`` to FP8 E4M3, computes the scaled dot product
    with FP32 accumulation (using ``torch._scaled_mm`` on CUDA when shapes satisfy cuBLASLt FP8 alignment, else
    dequantized matmul on CPU/unaligned shapes). Supports native GQA when ``q.ndim >= 3`` with ``q.shape[:-3] ==
    k.shape[:-3]`` and ``k.shape[-3]`` dividing ``q.shape[-3]`` (quantizing ``k`` once over ``H_k`` heads with zero
    K expansion). Callers MUST check ``"fp8" in setting.precisions``.
    """
    if q.ndim < 2 or k.ndim != q.ndim or q.shape[-1] != k.shape[-1]:
        raise Refused(f"fp8_dot_scores: incompatible shapes q={tuple(q.shape)}, k={tuple(k.shape)}")
    M, D = q.shape[-2], q.shape[-1]
    N = k.shape[-2]
    if q.shape[:-2] == k.shape[:-2]:
        lead = q.shape[:-2]
        qf, sq = fp8_row_quant(q)
        kf, sk = fp8_row_quant(k)
        batch = int(math.prod(lead)) if lead else 1
        if q.is_cuda and D % 16 == 0 and M % 16 == 0 and N % 16 == 0 and hasattr(torch, "_scaled_mm"):
            q2 = qf.reshape(batch, M, D)
            k2 = kf.reshape(batch, N, D)
            sq2 = sq.reshape(batch, M, 1)
            sk2 = sk.reshape(batch, 1, N)
            out = torch.empty((batch, M, N), dtype=torch.float32, device=q.device)
            one = torch.ones((), dtype=torch.float32, device=q.device)
            for i in range(batch):
                raw = torch._scaled_mm(q2[i], k2[i].t(), scale_a=one, scale_b=one, out_dtype=torch.float32)
                out[i] = raw * (sq2[i] * sk2[i]) * float(scale)
            return out.reshape(*lead, M, N)
        raw = torch.matmul(qf.float(), kf.float().transpose(-2, -1))
        return (raw * (sq.unsqueeze(-1) * sk.unsqueeze(-2)) * float(scale)).contiguous()

    # Native GQA: q [..., H_q, M, D], k [..., H_k, N, D] with H_k | H_q
    if q.ndim < 3 or q.shape[:-3] != k.shape[:-3] or k.shape[-3] <= 0 or q.shape[-3] % k.shape[-3] != 0:
        raise Refused(f"fp8_dot_scores: incompatible shapes q={tuple(q.shape)}, k={tuple(k.shape)}")
    lead_b = q.shape[:-3]
    hq, hk = q.shape[-3], k.shape[-3]
    gqa = hq // hk
    qf, sq = fp8_row_quant(q)
    kf, sk = fp8_row_quant(k)
    batch_kv = (int(math.prod(lead_b)) if lead_b else 1) * hk
    if q.is_cuda and D % 16 == 0 and (gqa * M) % 16 == 0 and N % 16 == 0 and hasattr(torch, "_scaled_mm"):
        q2 = qf.reshape(batch_kv, gqa * M, D)
        k2 = kf.reshape(batch_kv, N, D)
        sq2 = sq.reshape(batch_kv, gqa * M, 1)
        sk2 = sk.reshape(batch_kv, 1, N)
        out = torch.empty((batch_kv, gqa * M, N), dtype=torch.float32, device=q.device)
        one = torch.ones((), dtype=torch.float32, device=q.device)
        for i in range(batch_kv):
            raw = torch._scaled_mm(q2[i], k2[i].t(), scale_a=one, scale_b=one, out_dtype=torch.float32)
            out[i] = raw * (sq2[i] * sk2[i]) * float(scale)
        return out.reshape(*lead_b, hq, M, N)
    q_g = qf.float().reshape(*lead_b, hk, gqa * M, D)
    raw = torch.matmul(q_g, kf.float().transpose(-2, -1)).reshape(*lead_b, hq, M, N)
    sk_g = sk.unsqueeze(-2).expand(*lead_b, hk, gqa, N).reshape(*lead_b, hq, 1, N)
    return (raw * (sq.unsqueeze(-1) * sk_g) * float(scale)).contiguous()


def value_residual_bias(values: Tensor, means: Tensor, mask: Tensor, beta: float) -> Tensor:
    """Center log residual norms over masked tokens per head, zero elsewhere.

    values [B,H,n,block,D], valid block means [B,H,n,D], shared mask [n*block].
    The FP32 result [B,H,n*block] is an additive per-key score bias.
    """
    if (values.ndim != 5 or means.shape != (*values.shape[:3], values.shape[-1])
            or mask.shape != (values.shape[2] * values.shape[3],) or mask.dtype != torch.bool):
        raise Refused("incompatible block values, means or residual mask")
    log_norm = (values.float() - means.float().unsqueeze(3)).norm(dim=-1).flatten(2).clamp_min(1e-3).log()
    mean = log_norm.masked_fill(~mask, 0.).sum(-1, keepdim=True) / mask.sum().clamp_min(1)
    return ((log_norm - mean) * beta).masked_fill(~mask, 0.)


__all__ = ["fp8_row_quant", "fp8_dot_scores", "value_residual_bias"]
