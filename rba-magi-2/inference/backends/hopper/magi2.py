# Copyright (c) 2026 SandAI. All Rights Reserved.
#
# Use of this source code is governed by the license in the LICENSE file at the root of this repository.

"""The MAGI-2 diffusion transformer with Low-GPU FP8/W4 Fused Grouped-GEMM MoE, ZeRO-Sharded GroupedLinear,
Fused mHC Sinkhorn, Direct FlashAttention LSE, 16-Step Context Caching, and Dual-Slot Pre-Warmed Async Prefetch.
"""

from __future__ import annotations

import math
import os
from typing import Any, Optional

import torch
import torch.nn.functional as F
from flash_attn import flash_attn_func
from torch import nn

from inference.common.magi2_config import ModelConfig, MoEConfig
from inference.infra import parallel
from inference.backends.hopper.triton_moe_quant import (
    FP8_DTYPE,
    HAS_TRITON,
    attn_epilogue,
    attn_gate_perm,
    attn_sink_scale,
    fused_mhc_pre,
    grouped_moe_fp8_forward,
    grouped_moe_w4_forward,
    dequant_fp8_per_row_bf16,
    linear_fp8_per_row,
    mhc_mix,
    mhc_params,
    mhc_post,
    mhc_rms_proj,
    pack_qk_rope,
    pack_v,
    quantize_act_fp8_group128,
    rms_norm_triton,
)

try:
    from flash_attn.flash_attn_interface import _wrapped_flash_attn_forward as _fa_fwd
except Exception:
    _fa_fwd = None

VIDEO, AUDIO, TEXT = 0, 1, 2
NUM_MODALITY = 3

_COMM_STREAMS: dict[int, torch.cuda.Stream] = {}


def _get_comm_stream(device: torch.device) -> torch.cuda.Stream:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    stream = _COMM_STREAMS.get(idx)
    if stream is None:
        stream = torch.cuda.Stream(device=device)
        _COMM_STREAMS[idx] = stream
    return stream


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------


class ForwardContext:
    """This rank's rows of one forward, cached across all 16 denoising steps of a request."""

    def __init__(self, modality: torch.Tensor, valid: int) -> None:
        self.perm = torch.argsort(modality, stable=True)
        self.inv_perm = torch.argsort(self.perm)
        self.sizes = torch.bincount(modality, minlength=NUM_MODALITY).tolist()
        self.valid = valid
        self.video_rows = (modality == VIDEO).nonzero().flatten()
        self.audio_rows = (modality == AUDIO).nonzero().flatten()
        self.text_mask = modality == TEXT
        self.seg_lens = torch.tensor(self.sizes, dtype=torch.int32, device=modality.device)
        self.seg_starts = torch.tensor(
            [0, self.sizes[0], self.sizes[0] + self.sizes[1]], dtype=torch.int32, device=modality.device
        )
        self.all_starts = torch.zeros(1, dtype=torch.int32, device=modality.device)
        self.all_lens = torch.tensor([sum(self.sizes)], dtype=torch.int32, device=modality.device)


def rms_norm(
    x: torch.Tensor, weight: Optional[torch.Tensor], sizes: list[int], eps: float, out_dtype: torch.dtype
) -> torch.Tensor:
    if (
        HAS_TRITON
        and x.is_cuda
        and x.dtype in (torch.bfloat16, torch.float32)
        and out_dtype in (torch.bfloat16, torch.float32)
    ):
        return rms_norm_triton(x, weight, sizes, eps, out_dtype)
    t = x.float()
    t = t * torch.rsqrt(t.pow(2).mean(-1, keepdim=True) + eps)
    if weight is None:
        return t.to(out_dtype)
    w = weight.float().view(-1, x.shape[-1])
    if w.shape[0] > 1:
        w = w.repeat_interleave(torch.tensor(sizes, device=x.device), dim=0, output_size=x.shape[0])
        w = w.view(x.shape[0], *([1] * (x.dim() - 2)), x.shape[-1])
    return (t * w).to(out_dtype)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, num_modality: int = 1, out_dtype: Optional[torch.dtype] = None, eps: float = 1e-6):
        super().__init__()
        self.num_modality, self.out_dtype, self.eps = num_modality, out_dtype, eps
        self.weight = nn.Parameter(torch.ones(num_modality * dim, dtype=torch.float32))

    def forward(self, x: torch.Tensor, sizes: list[int]) -> torch.Tensor:
        return rms_norm(x, self.weight, sizes, self.eps, self.out_dtype or x.dtype)


class GroupedLinear(nn.Module):
    """A bias-free linear with one weight per modality ([E * out, in]), supporting per-row FP8 and ZeRO row-sharding."""

    def __init__(self, in_features: int, out_features: int, num_modality: int = 1, dtype: torch.dtype = torch.bfloat16):
        super().__init__()
        self.in_features, self.out_features, self.num_modality = in_features, out_features, num_modality
        self.dtype = dtype
        self.weight = nn.Parameter(torch.empty(num_modality * out_features, in_features, dtype=dtype))
        self.w_shard: Optional[torch.Tensor] = None
        self.w_fp8: Optional[torch.Tensor] = None
        self.w_scale: Optional[torch.Tensor] = None
        self.sharded: bool = False
        self._prefetched_weight: Optional[torch.Tensor] = None

    def strip_param(self) -> None:
        if "weight" in self._parameters:
            del self._parameters["weight"]
        self.weight = None  # type: ignore[assignment]

    def set_sharded_bf16_weight(self, w_shard: torch.Tensor) -> None:
        self.strip_param()
        self.w_shard = w_shard
        self.sharded = True

    def set_fp8_weight(self, w_fp8: torch.Tensor, w_scale: torch.Tensor, sharded: bool = False) -> None:
        self.strip_param()
        self.w_fp8 = w_fp8
        self.w_scale = w_scale
        self.sharded = sharded

    def forward(self, x: torch.Tensor, sizes: Optional[list[int]] = None) -> torch.Tensor:
        if self._prefetched_weight is not None:
            w_full = self._prefetched_weight
            if self.num_modality == 1:
                return F.linear(x, w_full)
            weight = w_full.view(self.num_modality, self.out_features, self.in_features)
            out = x.new_empty(x.shape[0], self.out_features)
            assert sizes is not None
            for i, (rows, out_rows) in enumerate(zip(x.split(sizes), out.split(sizes))):
                if rows.shape[0]:
                    torch.mm(rows, weight[i].t(), out=out_rows)
            return out
        if self.w_fp8 is not None and self.w_scale is not None:
            wq = parallel.gather_rows(self.w_fp8) if self.sharded else self.w_fp8
            ws = parallel.gather_rows(self.w_scale) if self.sharded else self.w_scale
            if self.num_modality == 1:
                return linear_fp8_per_row(x, wq, ws)
            w_q = wq.view(self.num_modality, self.out_features, self.in_features)
            w_s = ws.view(self.num_modality, self.out_features, 1)
            out = x.new_empty(x.shape[0], self.out_features)
            assert sizes is not None
            for i, (rows, out_rows) in enumerate(zip(x.split(sizes), out.split(sizes))):
                if rows.shape[0]:
                    out_rows.copy_(linear_fp8_per_row(rows, w_q[i], w_s[i]))
            return out

        w_full = self._prefetched_weight
        if w_full is None:
            w_full = parallel.gather_rows(self.w_shard) if (self.sharded and self.w_shard is not None) else self.weight
        assert w_full is not None
        if self.num_modality == 1:
            return F.linear(x, w_full)
        weight = w_full.view(self.num_modality, self.out_features, self.in_features)
        out = x.new_empty(x.shape[0], self.out_features)
        assert sizes is not None
        for i, (rows, out_rows) in enumerate(zip(x.split(sizes), out.split(sizes))):
            if rows.shape[0]:
                torch.mm(rows, weight[i].t(), out=out_rows)
        return out


def swiglu7_pair(gate: torch.Tensor, linear: torch.Tensor) -> torch.Tensor:
    gate, linear = gate.float().clamp(max=7.0), linear.float().clamp(-7.0, 7.0)
    return gate * torch.sigmoid(1.702 * gate) * (linear + 1)


def swiglu7(x: torch.Tensor) -> torch.Tensor:
    return swiglu7_pair(*x.chunk(2, dim=-1))


def apply_rope(x: torch.Tensor, rope: torch.Tensor) -> torch.Tensor:
    half = rope.shape[-1] // 2
    sin, cos = rope.float()[:, None].tensor_split(2, -1)
    x1, x2, rest = x[..., :half], x[..., half : 2 * half], x[..., 2 * half :]
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin, rest], -1).bfloat16()


# ---------------------------------------------------------------------------
# Attention
# ---------------------------------------------------------------------------


def attention_with_sinks(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, sinks: torch.Tensor, valid: int) -> torch.Tensor:
    S, H, D = q.shape
    if _fa_fwd is not None and q.is_cuda and D % 8 == 0:
        out_p, lse, _, _ = _fa_fwd(
            q[None, :valid],
            k[None, :valid],
            v[None, :valid],
            0.0,
            D**-0.5,
            causal=False,
            window_size_left=-1,
            window_size_right=-1,
            softcap=0.0,
            alibi_slopes=None,
            return_softmax=False,
        )
        out0 = out_p[0]
    else:
        out_p, lse, _ = flash_attn_func(
            q[None, :valid], k[None, :valid], v[None, :valid], softmax_scale=D**-0.5, return_attn_probs=True
        )
        out0 = out_p[0]
    weight = torch.sigmoid(lse[0].T - sinks.float())
    out = out0.float() * weight[..., None]
    if S == valid:
        return out.to(q.dtype)
    return torch.cat([out.to(q.dtype), out.new_zeros(S - valid, H, D, dtype=q.dtype)])


def _run_sdpa_with_sinks_chunked(
    q_all: torch.Tensor,
    k_valid: torch.Tensor,
    v_valid: torch.Tensor,
    sinks: torch.Tensor,
    valid: int,
    total_rows: int,
    h_local: int,
    d_dim: int,
    prefer_cudnn: bool = True,
    inplace_q: bool = False,
) -> torch.Tensor:
    """Bidirectional (`causal=False`) SDPA + sink gating with query chunking & automatic cuDNN -> FlashAttention fallback."""
    scale = d_dim**-0.5
    raw_qc = int(os.environ.get("MAGI2_ATTN_Q_CHUNK", "32768"))
    q_chunk = total_rows if (raw_qc <= 0 or total_rows <= raw_qc) else raw_qc

    def _eval_slice(q_sub: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if prefer_cudnn:
            try:
                out_h, lse_h, *_ = torch.ops.aten._scaled_dot_product_cudnn_attention(
                    q_sub[None].transpose(1, 2),
                    k_valid[None].transpose(1, 2),
                    v_valid[None].transpose(1, 2),
                    None,
                    True,
                    0.0,
                    False,
                    False,
                    scale=scale,
                )
                lse_2d = lse_h[0].squeeze(-1) if lse_h[0].dim() == 3 else lse_h[0]
                return out_h.transpose(1, 2)[0].contiguous(), lse_2d.contiguous()
            except RuntimeError:
                pass
        if _fa_fwd is not None and d_dim % 8 == 0:
            out_p, lse, _, _ = _fa_fwd(
                q_sub[None],
                k_valid[None],
                v_valid[None],
                0.0,
                scale,
                causal=False,
                window_size_left=-1,
                window_size_right=-1,
                softcap=0.0,
                alibi_slopes=None,
                return_softmax=False,
            )
            return out_p[0], lse[0]
        out_p, lse, _ = flash_attn_func(q_sub[None], k_valid[None], v_valid[None], softmax_scale=scale, return_attn_probs=True)
        return out_p[0], lse[0]

    if q_chunk >= total_rows:
        if valid <= 0:
            if inplace_q:
                q_all.zero_()
                return q_all
            return torch.zeros((total_rows, h_local, d_dim), dtype=q_all.dtype, device=q_all.device)
        out_v, lse_v = _eval_slice(q_all[:valid])
        res = attn_sink_scale(out_v, lse_v, sinks, valid, total_rows, h_local, d_dim)
        del out_v, lse_v
        return res

    scaled = q_all if inplace_q else torch.empty((total_rows, h_local, d_dim), dtype=q_all.dtype, device=q_all.device)
    for q0 in range(0, total_rows, q_chunk):
        q1 = min(total_rows, q0 + q_chunk)
        c_len = q1 - q0
        c_valid = max(0, min(c_len, valid - q0))
        if c_valid <= 0:
            scaled[q0:q1].zero_()
            continue
        out_c, lse_c = _eval_slice(q_all[q0 : q0 + c_valid])
        scaled_c = attn_sink_scale(out_c, lse_c, sinks, c_valid, c_len, h_local, d_dim)
        scaled[q0:q1].copy_(scaled_c)
        del out_c, lse_c, scaled_c
    return scaled


class Attention(nn.Module):
    def __init__(self, config: ModelConfig, num_modality: int) -> None:
        super().__init__()
        hidden, D = config.hidden_size, config.head_dim
        self.num_heads_q, self.num_heads_kv, self.head_dim = config.num_heads_q, config.num_heads_kv, D
        self.num_modality = num_modality
        self.q_size, self.kv_size = self.num_heads_q * D, self.num_heads_kv * D
        self.pre_norm = RMSNorm(hidden, num_modality)
        self.linear_g = GroupedLinear(hidden, self.num_heads_q, num_modality, dtype=torch.float32)
        self.linear_qkv = GroupedLinear(hidden, self.q_size + 2 * self.kv_size, num_modality)
        self.linear_proj = GroupedLinear(self.q_size, hidden, num_modality)
        self.sinks = nn.Parameter(torch.empty(self.num_heads_q, dtype=torch.float32))
        self.q_norm = RMSNorm(D, num_modality, out_dtype=torch.float32)
        self.k_norm = RMSNorm(D, num_modality, out_dtype=torch.float32)

    def _chunked_linear_g(self, x: torch.Tensor, sizes: list[int], c_rows: int) -> torch.Tensor:
        if c_rows >= x.shape[0]:
            return self.linear_g(x.float(), sizes)
        g = torch.empty((x.shape[0], self.num_heads_q), dtype=torch.float32, device=x.device)
        for t0 in range(0, x.shape[0], c_rows):
            t1 = min(x.shape[0], t0 + c_rows)
            g[t0:t1].copy_(self.linear_g(x[t0:t1].float(), _slice_modality_sizes(sizes, t0, t1)))
        return g

    def _chunked_linear_proj(self, out: torch.Tensor, sizes: list[int], c_rows: int) -> torch.Tensor:
        if c_rows >= out.shape[0]:
            return self.linear_proj(out, sizes)
        res = out.new_empty((out.shape[0], self.linear_proj.out_features))
        for t0 in range(0, out.shape[0], c_rows):
            t1 = min(out.shape[0], t0 + c_rows)
            res[t0:t1].copy_(self.linear_proj(out[t0:t1], _slice_modality_sizes(sizes, t0, t1)))
        return res

    def forward(
        self,
        x: torch.Tensor,
        rope: torch.Tensor,
        ctx: ForwardContext,
        inp_holder: Optional[list[torch.Tensor]] = None,
    ) -> torch.Tensor:
        rows, H, G, D = x.shape[0], self.num_heads_q, self.num_heads_kv, self.head_dim
        raw_qc = int(os.environ.get("MAGI2_ATTN_Q_CHUNK", "32768"))
        c_rows = rows if (raw_qc <= 0 or rows <= raw_qc) else raw_qc
        if c_rows >= rows:
            xn = self.pre_norm(x, ctx.sizes)
            del x
            if inp_holder is not None:
                inp_holder.clear()
            g = self.linear_g(xn.float(), ctx.sizes)
            qkv = self.linear_qkv(xn, ctx.sizes)
            del xn
        else:
            g = torch.empty((rows, H), dtype=torch.float32, device=x.device)
            qkv = torch.empty((rows, self.q_size + 2 * self.kv_size), dtype=x.dtype, device=x.device)
            for t0 in range(0, rows, c_rows):
                t1 = min(rows, t0 + c_rows)
                sz_c = _slice_modality_sizes(ctx.sizes, t0, t1)
                xn_c = self.pre_norm(x[t0:t1], sz_c)
                g[t0:t1].copy_(self.linear_g(xn_c.float(), sz_c))
                qkv[t0:t1].copy_(self.linear_qkv(xn_c, sz_c))
                del xn_c
            del x
            if inp_holder is not None:
                inp_holder.clear()
        ws = parallel.world_size()
        sinks = self.sinks.chunk(ws, dim=-1)[parallel.rank()]
        use_cudnn = os.environ.get("MAGI2_ATTN_CUDNN", "1").strip().lower() not in ("0", "false", "no", "off")
        packed_flag = os.environ.get("MAGI2_ATTN_PACKED", "1").strip().lower() not in ("0", "false", "no", "off")
        attn_mode = os.environ.get("MAGI2_ATTN_MODE", "ulysses").strip().lower()
        kv_gather_ok = (
            HAS_TRITON
            and qkv.is_cuda
            and packed_flag
            and (ws == 1 or attn_mode in ("kv", "kv_gather"))
        )
        if kv_gather_ok:
            qkv_stride = self.q_size + 2 * self.kv_size
            s0, s1 = ctx.sizes[0], ctx.sizes[0] + ctx.sizes[1]
            q_buf = torch.empty((rows, H, D), dtype=qkv.dtype, device=qkv.device)
            kv_buf = torch.empty((rows, 2 * G, D), dtype=qkv.dtype, device=qkv.device)
            pack_qk_rope(
                qkv,
                qkv_stride,
                0,
                self.q_norm.weight,
                rope,
                ctx.inv_perm,
                q_buf,
                s0,
                s1,
                self.num_modality,
                H,
                H,
                0,
                H,
                rows,
                rope.shape[-1],
                D,
            )
            pack_qk_rope(
                qkv,
                qkv_stride,
                self.q_size,
                self.k_norm.weight,
                rope,
                ctx.inv_perm,
                kv_buf,
                s0,
                s1,
                self.num_modality,
                G,
                G,
                0,
                2 * G,
                rows,
                rope.shape[-1],
                D,
            )
            pack_v(
                qkv,
                qkv_stride,
                self.q_size + self.kv_size,
                ctx.inv_perm,
                kv_buf,
                G,
                G,
                G,
                2 * G,
                rows,
                D,
            )
            del qkv
            kv_full = parallel.gather_rows(kv_buf)
            del kv_buf
            k = kv_full[: ctx.valid, :G]
            v = kv_full[: ctx.valid, G:]
            row_start = parallel.rank() * rows
            local_valid = max(0, min(rows, ctx.valid - row_start))
            out_q = _run_sdpa_with_sinks_chunked(
                q_buf, k, v, self.sinks, local_valid, rows, H, D, prefer_cudnn=use_cudnn, inplace_q=True
            )
            del q_buf, kv_full, k, v
            if c_rows >= rows:
                out = attn_gate_perm(out_q, ctx.perm, g, rows, H, D)
                del out_q, g
                return self.linear_proj(out, ctx.sizes)
            proj_out = out_q.new_empty((rows, self.linear_proj.out_features))
            for t0 in range(0, rows, c_rows):
                t1 = min(rows, t0 + c_rows)
                gated_c = attn_gate_perm(out_q, ctx.perm[t0:t1], g[t0:t1], t1 - t0, H, D)
                proj_out[t0:t1].copy_(self.linear_proj(gated_c, _slice_modality_sizes(ctx.sizes, t0, t1)))
                del gated_c
            del out_q, g
            return proj_out
        packed_ok = (
            HAS_TRITON
            and qkv.is_cuda
            and _fa_fwd is not None
            and ws > 1
            and H % ws == 0
            and G % ws == 0
            and packed_flag
        )
        if packed_ok:
            h_local, kv_local = H // ws, G // ws
            n_packed = h_local + 2 * kv_local
            qkv_stride = self.q_size + 2 * self.kv_size
            s0, s1 = ctx.sizes[0], ctx.sizes[0] + ctx.sizes[1]
            packed = torch.empty((ws, rows, n_packed, D), dtype=qkv.dtype, device=qkv.device)
            pack_qk_rope(
                qkv,
                qkv_stride,
                0,
                self.q_norm.weight,
                rope,
                ctx.inv_perm,
                packed,
                s0,
                s1,
                self.num_modality,
                H,
                h_local,
                0,
                n_packed,
                rows,
                rope.shape[-1],
                D,
            )
            pack_qk_rope(
                qkv,
                qkv_stride,
                self.q_size,
                self.k_norm.weight,
                rope,
                ctx.inv_perm,
                packed,
                s0,
                s1,
                self.num_modality,
                G,
                kv_local,
                h_local,
                n_packed,
                rows,
                rope.shape[-1],
                D,
            )
            pack_v(
                qkv,
                qkv_stride,
                self.q_size + self.kv_size,
                ctx.inv_perm,
                packed,
                G,
                kv_local,
                h_local + kv_local,
                n_packed,
                rows,
                D,
            )
            del qkv
            recv = parallel.all_to_all(packed).reshape(ws * rows, n_packed, D)
            del packed
            q = recv[:, :h_local]
            k = recv[: ctx.valid, h_local : h_local + kv_local]
            v = recv[: ctx.valid, h_local + kv_local :]
            scaled = _run_sdpa_with_sinks_chunked(
                q, k, v, sinks, ctx.valid, ws * rows, h_local, D, prefer_cudnn=use_cudnn, inplace_q=True
            )
            del recv, q, k, v
            recv_back = parallel.all_to_all(scaled.reshape(ws, rows, h_local, D))
            del scaled
            out = attn_epilogue(recv_back, ctx.perm, g, ws, rows, h_local, H, D)
            del recv_back, g
            res_proj = self._chunked_linear_proj(out, ctx.sizes, c_rows)
            del out
            return res_proj

        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=1)
        del qkv
        q = apply_rope(self.q_norm(q.reshape(rows, H, D), ctx.sizes)[ctx.inv_perm], rope)
        k = apply_rope(self.k_norm(k.reshape(rows, G, D), ctx.sizes)[ctx.inv_perm], rope)
        v = v.reshape(rows, G, D)[ctx.inv_perm]

        q, k, v = parallel.seq_to_head(q), parallel.seq_to_head(k), parallel.seq_to_head(v)
        out = parallel.head_to_seq(attention_with_sinks(q, k, v, sinks, ctx.valid))

        gate = torch.sigmoid(g).view(rows, H)
        out = (out[ctx.perm].float() * gate.float()[..., None]).flatten(1).bfloat16()
        return self.linear_proj(out, ctx.sizes)


# ---------------------------------------------------------------------------
# Dual-Slot Pre-Warmed Async CUDA-Stream Staging Pools (1-GPU W4 & 8-GPU BF16)
# ---------------------------------------------------------------------------


class W4AsyncPrefetchPool:
    """2-slot double-buffered GPU staging pool for streaming pinned-CPU W4 MoE layers asynchronously."""

    def __init__(self, lE: int, f_dim: int, d_dim: int, group_size: int, device: torch.device) -> None:
        self.device = device
        self.is_cuda = device.type == "cuda"
        self.copy_stream = torch.cuda.Stream(device=device) if self.is_cuda else None
        self.slots: list[dict[str, Any]] = []
        for _ in range(2):
            self.slots.append(
                {
                    "layer_id": -1,
                    "ready_event": torch.cuda.Event() if self.is_cuda else None,
                    "compute_done_event": torch.cuda.Event() if self.is_cuda else None,
                    "q_gu": torch.empty((lE, 2 * f_dim, d_dim // 8), dtype=torch.int32, device=device),
                    "s_gu": torch.empty((lE, 2 * f_dim, d_dim // group_size), dtype=torch.float16, device=device),
                    "z_gu": torch.empty((lE, 2 * f_dim, d_dim // group_size), dtype=torch.float16, device=device),
                    "q_dn": torch.empty((lE, d_dim, f_dim // 8), dtype=torch.int32, device=device),
                    "s_dn": torch.empty((lE, d_dim, f_dim // group_size), dtype=torch.float16, device=device),
                    "z_dn": torch.empty((lE, d_dim, f_dim // group_size), dtype=torch.float16, device=device),
                }
            )

    def prefetch(self, slot_idx: int, layer_id: int, moe: "MultiHeadMoE") -> None:
        slot = self.slots[slot_idx]
        if slot["layer_id"] == layer_id:
            return
        if self.is_cuda and self.copy_stream is not None:
            with torch.cuda.stream(self.copy_stream):
                self.copy_stream.wait_event(slot["compute_done_event"])
                slot["q_gu"].copy_(moe.cpu_q_gu, non_blocking=True)
                slot["s_gu"].copy_(moe.cpu_s_gu, non_blocking=True)
                slot["z_gu"].copy_(moe.cpu_z_gu, non_blocking=True)
                slot["q_dn"].copy_(moe.cpu_q_dn, non_blocking=True)
                slot["s_dn"].copy_(moe.cpu_s_dn, non_blocking=True)
                slot["z_dn"].copy_(moe.cpu_z_dn, non_blocking=True)
                slot["layer_id"] = layer_id
                slot["ready_event"].record(self.copy_stream)
        else:
            slot["q_gu"].copy_(moe.cpu_q_gu)
            slot["s_gu"].copy_(moe.cpu_s_gu)
            slot["z_gu"].copy_(moe.cpu_z_gu)
            slot["q_dn"].copy_(moe.cpu_q_dn)
            slot["s_dn"].copy_(moe.cpu_s_dn)
            slot["z_dn"].copy_(moe.cpu_z_dn)
            slot["layer_id"] = layer_id


class BF16AsyncPrefetchPool:
    """2-slot double-buffered GPU staging pool for streaming pure BF16 MoE layers without any quantization."""

    def __init__(self, lE: int, f_dim: int, d_dim: int, device: torch.device) -> None:
        self.device = device
        self.is_cuda = device.type == "cuda"
        self.copy_stream = torch.cuda.Stream(device=device) if self.is_cuda else None
        self.slots: list[dict[str, Any]] = []
        for _ in range(2):
            self.slots.append(
                {
                    "layer_id": -1,
                    "ready_event": torch.cuda.Event() if self.is_cuda else None,
                    "compute_done_event": torch.cuda.Event() if self.is_cuda else None,
                    "w_gu": torch.empty((lE, 2 * f_dim, d_dim), dtype=torch.bfloat16, device=device),
                    "w_dn": torch.empty((lE, d_dim, f_dim), dtype=torch.bfloat16, device=device),
                }
            )

    def prefetch(self, slot_idx: int, layer_id: int, moe: "MultiHeadMoE") -> None:
        slot = self.slots[slot_idx]
        if slot["layer_id"] == layer_id:
            return
        if self.is_cuda and self.copy_stream is not None:
            with torch.cuda.stream(self.copy_stream):
                self.copy_stream.wait_event(slot["compute_done_event"])
                slot["w_gu"].copy_(moe.cpu_w_gu, non_blocking=True)
                slot["w_dn"].copy_(moe.cpu_w_dn, non_blocking=True)
                slot["layer_id"] = layer_id
                slot["ready_event"].record(self.copy_stream)
        else:
            slot["w_gu"].copy_(moe.cpu_w_gu)
            slot["w_dn"].copy_(moe.cpu_w_dn)
            slot["layer_id"] = layer_id


class FP8AsyncPrefetchPool:
    """2-slot double-buffered GPU staging pool for streaming Group-128 FP8 MoE layers on 679k-token 30s workloads."""

    def __init__(self, lE: int, f_dim: int, d_dim: int, device: torch.device) -> None:
        self.device = device
        self.is_cuda = device.type == "cuda"
        self.copy_stream = torch.cuda.Stream(device=device) if self.is_cuda else None
        self.slots: list[dict[str, Any]] = []
        for _ in range(2):
            self.slots.append(
                {
                    "layer_id": -1,
                    "ready_event": torch.cuda.Event() if self.is_cuda else None,
                    "compute_done_event": torch.cuda.Event() if self.is_cuda else None,
                    "w_gu": torch.empty((lE, 2 * f_dim, d_dim), dtype=FP8_DTYPE, device=device),
                    "s_gu": torch.empty((lE, 2 * f_dim, d_dim // 128), dtype=torch.float32, device=device),
                    "w_dn": torch.empty((lE, d_dim, f_dim), dtype=FP8_DTYPE, device=device),
                    "s_dn": torch.empty((lE, d_dim, f_dim // 128), dtype=torch.float32, device=device),
                }
            )

    def prefetch(self, slot_idx: int, layer_id: int, moe: "MultiHeadMoE") -> None:
        slot = self.slots[slot_idx]
        if slot["layer_id"] == layer_id:
            return
        if self.is_cuda and self.copy_stream is not None:
            with torch.cuda.stream(self.copy_stream):
                self.copy_stream.wait_event(slot["compute_done_event"])
                slot["w_gu"].copy_(moe.cpu_w_gu_fp8, non_blocking=True)
                slot["s_gu"].copy_(moe.cpu_s_gu_fp8, non_blocking=True)
                slot["w_dn"].copy_(moe.cpu_w_dn_fp8, non_blocking=True)
                slot["s_dn"].copy_(moe.cpu_s_dn_fp8, non_blocking=True)
                slot["layer_id"] = layer_id
                slot["ready_event"].record(self.copy_stream)
        else:
            slot["w_gu"].copy_(moe.cpu_w_gu_fp8)
            slot["s_gu"].copy_(moe.cpu_s_gu_fp8)
            slot["w_dn"].copy_(moe.cpu_w_dn_fp8)
            slot["s_dn"].copy_(moe.cpu_s_dn_fp8)
            slot["layer_id"] = layer_id


class MoEWeightPrefetchPool:
    """Double-buffered async all-gather + FP8 dequantization of each MoE layer's dense weights."""

    def __init__(self, layers: nn.ModuleList, moe_ids: list[int], device: torch.device) -> None:
        self.moe_ids = moe_ids
        self.pos = {layer_idx: j for j, layer_idx in enumerate(moe_ids)}
        self.copy_stream = torch.cuda.Stream(device=device)
        ws = parallel.world_size()
        self.layer_gls: list[list[GroupedLinear]] = []
        sample_specs: list[tuple[str, torch.Size, torch.dtype]] | None = None
        for idx in moe_ids:
            gls = [
                mod
                for mod in layers[idx].modules()
                if isinstance(mod, GroupedLinear)
                and mod.sharded
                and (
                    mod.w_shard is not None
                    or (mod.w_fp8 is not None and mod.w_scale is not None)
                )
            ]
            specs: list[tuple[str, torch.Size, torch.dtype]] = []
            for gl in gls:
                if gl.w_shard is not None:
                    specs.append(("bf16", gl.w_shard.shape, gl.w_shard.dtype))
                else:
                    assert gl.w_fp8 is not None
                    specs.append(("fp8", gl.w_fp8.shape, torch.bfloat16))
            if sample_specs is None:
                sample_specs = specs
            elif specs != sample_specs:
                raise ValueError("MoE layers do not share the same sharded dense linear layout")
            self.layer_gls.append(gls)
        assert sample_specs is not None and sample_specs
        self.max_fp8_numel = max(
            (shape.numel() for kind, shape, _ in sample_specs if kind == "fp8"),
            default=0,
        )
        self.max_scale_numel = max(
            (shape[0] for kind, shape, _ in sample_specs if kind == "fp8"),
            default=0,
        )
        self.fp8_tmp = (
            torch.empty(self.max_fp8_numel, dtype=FP8_DTYPE, device=device)
            if self.max_fp8_numel
            else None
        )
        self.scale_tmp = (
            torch.empty(self.max_scale_numel, dtype=torch.float32, device=device)
            if self.max_scale_numel
            else None
        )
        self.slots: list[dict[str, Any]] = []
        for _ in range(2):
            weights = [
                torch.empty(
                    (ws * shape[0], *shape[1:]),
                    dtype=dtype,
                    device=device,
                )
                for _, shape, dtype in sample_specs
            ]
            self.slots.append(
                {
                    "weights": weights,
                    "ready": torch.cuda.Event(),
                    "done": torch.cuda.Event(),
                    "used": False,
                }
            )

    def prefetch(self, slot_idx: int, layer_idx: int) -> None:
        slot = self.slots[slot_idx]
        gls = self.layer_gls[self.pos[layer_idx]]
        with torch.cuda.stream(self.copy_stream):
            if slot["used"]:
                self.copy_stream.wait_event(slot["done"])
            for gl, dst in zip(gls, slot["weights"]):
                if gl.w_shard is not None:
                    parallel.gather_rows_into(dst, gl.w_shard)
                    continue
                assert gl.w_fp8 is not None and gl.w_scale is not None
                assert self.fp8_tmp is not None and self.scale_tmp is not None
                n_full, k_dim = dst.shape
                w_full = self.fp8_tmp[: n_full * k_dim].view(n_full, k_dim)
                s_full = self.scale_tmp[:n_full].view(n_full, 1)
                parallel.gather_rows_into(w_full, gl.w_fp8)
                parallel.gather_rows_into(s_full, gl.w_scale)
                dequant_fp8_per_row_bf16(w_full, s_full, dst)
            slot["ready"].record(self.copy_stream)

    def wait(self, slot_idx: int) -> None:
        torch.cuda.current_stream().wait_event(self.slots[slot_idx]["ready"])

    def bind(self, slot_idx: int, layer_idx: int) -> None:
        for gl, weight in zip(self.layer_gls[self.pos[layer_idx]], self.slots[slot_idx]["weights"]):
            gl._prefetched_weight = weight

    def unbind(self, layer_idx: int) -> None:
        for gl in self.layer_gls[self.pos[layer_idx]]:
            gl._prefetched_weight = None

    def mark_done(self, slot_idx: int) -> None:
        slot = self.slots[slot_idx]
        slot["done"].record(torch.cuda.current_stream())
        slot["used"] = True


class MLPWeightPrefetchPool:
    """Single-slot async all-gather of an MM layer's ZeRO-sharded MLP weights, overlapped with its attention."""

    def __init__(
        self,
        layers: nn.ModuleList,
        mlp_ids: list[int],
        device: torch.device,
        copy_stream: Optional[torch.cuda.Stream] = None,
    ) -> None:
        self.mlp_ids = mlp_ids
        self.pos = {layer_idx: j for j, layer_idx in enumerate(mlp_ids)}
        self.copy_stream = copy_stream if copy_stream is not None else torch.cuda.Stream(device=device)
        self.layer_gls: list[list[GroupedLinear]] = []
        sample_shapes: list[torch.Size] | None = None
        for idx in mlp_ids:
            mlp = layers[idx].mlp
            assert isinstance(mlp, MLP)
            gls = [mlp.gate_up_proj, mlp.down_proj]
            shapes = [gl.w_shard.shape for gl in gls if gl.w_shard is not None]
            if len(shapes) != 2:
                raise ValueError("MM MLP weights must be sharded for async MLP prefetch")
            if sample_shapes is None:
                sample_shapes = shapes
            elif shapes != sample_shapes:
                raise ValueError("MM layers do not share the same sharded MLP layout")
            self.layer_gls.append(gls)
        assert sample_shapes is not None
        ws = parallel.world_size()
        self.slot: dict[str, Any] = {
            "weights": [
                torch.empty((ws * shape[0], *shape[1:]), dtype=gl.dtype, device=device)
                for shape, gl in zip(sample_shapes, self.layer_gls[0])
            ],
            "layer_id": -1,
            "ready": torch.cuda.Event(),
            "done": torch.cuda.Event(),
            "used": False,
        }

    def prefetch(self, slot_idx: int, layer_idx: int) -> None:
        slot = self.slot
        if slot["layer_id"] == layer_idx:
            return
        gls = self.layer_gls[self.pos[layer_idx]]
        with torch.cuda.stream(self.copy_stream):
            if slot["used"]:
                self.copy_stream.wait_event(slot["done"])
            for gl, dst in zip(gls, slot["weights"]):
                assert gl.w_shard is not None
                parallel.gather_rows_into(dst, gl.w_shard)
            slot["layer_id"] = layer_idx
            slot["ready"].record(self.copy_stream)

    def wait(self, slot_idx: int) -> None:
        torch.cuda.current_stream().wait_event(self.slot["ready"])

    def bind(self, slot_idx: int, layer_idx: int) -> None:
        for gl, weight in zip(self.layer_gls[self.pos[layer_idx]], self.slot["weights"]):
            gl._prefetched_weight = weight

    def unbind(self, layer_idx: int) -> None:
        for gl in self.layer_gls[self.pos[layer_idx]]:
            gl._prefetched_weight = None

    def mark_done(self, slot_idx: int) -> None:
        self.slot["done"].record(torch.cuda.current_stream())
        self.slot["used"] = True


# ---------------------------------------------------------------------------
# MLPs & Quantized MultiHeadMoE
# ---------------------------------------------------------------------------


def _slice_modality_sizes(sizes: list[int], t0: int, t1: int) -> list[int]:
    """Modality row counts `[video, audio, text]` inside slice `[t0:t1]` of modality-sorted `hidden`."""
    if len(sizes) != 3:
        return [t1 - t0]
    b0 = sizes[0]
    b1 = b0 + sizes[1]
    b2 = b1 + sizes[2]
    return [
        max(0, min(t1, b0) - max(t0, 0)),
        max(0, min(t1, b1) - max(t0, b0)),
        max(0, min(t1, b2) - max(t0, b1)),
    ]


def _get_local_token_chunk(local_rows: int) -> int:
    """Per-rank token chunk size so global MoE tokens `ws * chunk <= MAGI2_MOE_MAX_GLOBAL_TOKENS` (default 32768)."""
    max_glob = int(os.environ.get("MAGI2_MOE_MAX_GLOBAL_TOKENS", "32768"))
    if max_glob <= 0:
        return local_rows
    ws = max(1, parallel.world_size())
    if local_rows * ws <= max_glob:
        return local_rows
    return max(1024, max_glob // ws)


class MLP(nn.Module):
    def __init__(self, hidden: int, intermediate: int, num_modality: int) -> None:
        super().__init__()
        self.pre_norm = RMSNorm(hidden, num_modality)
        self.gate_up_proj = GroupedLinear(hidden, 2 * intermediate, num_modality)
        self.down_proj = GroupedLinear(intermediate, hidden, num_modality)

    def _forward_chunk(self, x: torch.Tensor, sizes: list[int]) -> torch.Tensor:
        x = self.pre_norm(x, sizes)
        return self.down_proj(swiglu7(self.gate_up_proj(x, sizes)).to(x.dtype), sizes)

    def forward(self, x: torch.Tensor, ctx: ForwardContext) -> torch.Tensor:
        c_rows = _get_local_token_chunk(x.shape[0])
        if c_rows >= x.shape[0]:
            return self._forward_chunk(x, ctx.sizes)
        out = torch.empty_like(x)
        for t0 in range(0, x.shape[0], c_rows):
            t1 = min(x.shape[0], t0 + c_rows)
            out[t0:t1].copy_(self._forward_chunk(x[t0:t1], _slice_modality_sizes(ctx.sizes, t0, t1)))
        return out


class MultiHeadMoE(nn.Module):
    """Routed Multi-Head MoE supporting BF16, BF16-Offload, Group-128 FP8, Group-64/128 W4, and Async W4 Prefetch."""

    def __init__(self, hidden: int, config: MoEConfig) -> None:
        super().__init__()
        ws, r = parallel.world_size(), parallel.rank()
        if hidden % config.num_heads:
            raise ValueError(f"MoE hidden {hidden} does not split into {config.num_heads} heads")
        self.num_heads, self.num_experts, self.top_k = config.num_heads, config.num_experts, config.top_k
        self.route_scale = config.route_scale
        self.d_head, self.d_expert = hidden // config.num_heads, config.expert_intermediate_size
        self.padded_heads = math.ceil(self.num_heads / ws) * ws
        self.local_heads = self.padded_heads // ws
        self.head_start = r * self.local_heads

        E, lE, d, f = self.num_experts, self.local_heads * self.num_experts, self.d_head, self.d_expert
        self.router = nn.Module()
        self.router.weight = nn.Parameter(torch.empty(self.padded_heads * E, d, dtype=torch.float32))
        self.router.register_buffer("expert_bias", torch.zeros(self.padded_heads * E, dtype=torch.float32))
        self.W_gate_up = nn.Parameter(torch.empty(lE, 2 * f, d, dtype=torch.bfloat16))
        self.W_down = nn.Parameter(torch.empty(lE, d, f, dtype=torch.bfloat16))

        self.quant_mode: str = "bf16"
        self.w_gu_fp8: Optional[torch.Tensor] = None
        self.s_gu_fp8: Optional[torch.Tensor] = None
        self.w_dn_fp8: Optional[torch.Tensor] = None
        self.s_dn_fp8: Optional[torch.Tensor] = None

        self.q_gu_w4: Optional[torch.Tensor] = None
        self.s_gu_w4: Optional[torch.Tensor] = None
        self.z_gu_w4: Optional[torch.Tensor] = None
        self.q_dn_w4: Optional[torch.Tensor] = None
        self.s_dn_w4: Optional[torch.Tensor] = None
        self.z_dn_w4: Optional[torch.Tensor] = None

        self.cpu_w_gu: Optional[torch.Tensor] = None
        self.cpu_w_dn: Optional[torch.Tensor] = None
        self.cpu_w_gu_fp8: Optional[torch.Tensor] = None
        self.cpu_s_gu_fp8: Optional[torch.Tensor] = None
        self.cpu_w_dn_fp8: Optional[torch.Tensor] = None
        self.cpu_s_dn_fp8: Optional[torch.Tensor] = None
        self.cpu_q_gu: Optional[torch.Tensor] = None
        self.cpu_s_gu: Optional[torch.Tensor] = None
        self.cpu_z_gu: Optional[torch.Tensor] = None
        self.cpu_q_dn: Optional[torch.Tensor] = None
        self.cpu_s_dn: Optional[torch.Tensor] = None
        self.cpu_z_dn: Optional[torch.Tensor] = None
        self._prefetch_pool: Optional[Any] = None
        self._prefetch_slot: int = 0
        self._layer_id: int = -1
        self._a2a_events: Optional[list[torch.cuda.Event]] = None

    def _get_a2a_events(self) -> list[torch.cuda.Event]:
        if self._a2a_events is None:
            self._a2a_events = [torch.cuda.Event() for _ in range(3)]
        return self._a2a_events

    def strip_bf16_expert_params(self) -> None:
        for pname in ("W_gate_up", "W_down"):
            if pname in self._parameters:
                del self._parameters[pname]
            setattr(self, pname, None)

    def _run_bf16_experts_from(
        self, x: torch.Tensor, probs: torch.Tensor, ids: torch.Tensor, w_gu: torch.Tensor, w_dn: torch.Tensor
    ) -> torch.Tensor:
        S, lH, d = x.shape
        f = self.d_expert
        out = torch.zeros(S, lH, d, dtype=torch.float32, device=x.device)
        for h in range(lH):
            if self.head_start + h >= self.num_heads:
                continue
            flat = ids[h].flatten()
            order = torch.argsort(flat, stable=True)
            tokens = order // self.top_k
            weights = probs[h].flatten()[order]
            inputs = x[:, h].index_select(0, tokens)
            outputs = torch.empty_like(inputs)
            start = 0
            for e, n in enumerate(torch.bincount(flat, minlength=self.num_experts).tolist()):
                if n:
                    idx_e = h * self.num_experts + e
                    w_gate = w_gu[idx_e, :f].t()
                    w_up = w_gu[idx_e, f:].t()
                    w_down = w_dn[idx_e].t()
                    rows = inputs[start : start + n]
                    hidden = swiglu7_pair(rows @ w_gate, rows @ w_up).to(x.dtype)
                    outputs[start : start + n] = hidden @ w_down
                    start += n
            out[:, h].index_add_(0, tokens, outputs.float() * weights[:, None])
        return out.to(x.dtype)

    def _route(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        lH, E = self.local_heads, self.num_experts
        rows = slice(self.head_start * E, (self.head_start + lH) * E)
        gate = self.router.weight[rows].view(lH, E, self.d_head).float()
        scores = torch.sigmoid(torch.bmm(x.permute(1, 0, 2).float(), gate.transpose(1, 2)))
        biased = scores + self.router.expert_bias[rows].view(lH, 1, E)
        ids = biased.topk(self.top_k, dim=-1).indices
        probs = F.normalize(scores.gather(-1, ids), p=1, dim=-1, eps=1e-12) * self.route_scale
        return probs, ids

    def _route_local(self, heads: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        H, E, d = self.num_heads, self.num_experts, self.d_head
        gate = self.router.weight[: H * E].view(H, E, d).float()
        logits = torch.bmm(heads.permute(1, 0, 2).float(), gate.transpose(1, 2))
        bias = self.router.expert_bias[: H * E].view(H, E)
        scores = torch.sigmoid(logits)
        biased = scores + bias[:, None, :]
        ids = biased.topk(self.top_k, dim=-1).indices
        probs = F.normalize(scores.gather(-1, ids), p=1, dim=-1, eps=1e-12) * self.route_scale
        return probs, ids

    def _redistribute_route(self, probs: torch.Tensor, ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        ws = parallel.world_size()
        H, s, K = probs.shape
        lH = H // ws
        ps = probs.view(ws, lH, s, K).permute(0, 2, 1, 3).contiguous()
        is_ = ids.to(torch.int32).view(ws, lH, s, K).permute(0, 2, 1, 3).contiguous()
        route = parallel.all_to_all(torch.cat((ps, is_.view(torch.float32)), dim=-1))
        N = ws * s
        probs_r = route[..., :K].reshape(N, lH, K).permute(1, 0, 2).contiguous()
        ids_r = (
            route[..., K:]
            .view(torch.int32)
            .reshape(N, lH, K)
            .permute(1, 0, 2)
            .to(torch.int64)
            .contiguous()
        )
        return probs_r, ids_r

    def _experts(self, x: torch.Tensor, probs: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
        active_h = max(0, min(self.local_heads, self.num_heads - self.head_start))
        if self.quant_mode == "fp8":
            assert self.w_gu_fp8 is not None and self.s_gu_fp8 is not None
            assert self.w_dn_fp8 is not None and self.s_dn_fp8 is not None
            return grouped_moe_fp8_forward(
                x, probs, ids, self.w_gu_fp8, self.s_gu_fp8, self.w_dn_fp8, self.s_dn_fp8, self.num_experts, active_h
            )
        if self.quant_mode == "fp8_offload":
            pool = self._prefetch_pool
            assert pool is not None
            pool.prefetch(self._prefetch_slot, self._layer_id, self)
            slot = pool.slots[self._prefetch_slot]
            if pool.is_cuda:
                torch.cuda.current_stream(x.device).wait_event(slot["ready_event"])
            res = grouped_moe_fp8_forward(
                x, probs, ids, slot["w_gu"], slot["s_gu"], slot["w_dn"], slot["s_dn"], self.num_experts, active_h
            )
            if pool.is_cuda:
                slot["compute_done_event"].record(torch.cuda.current_stream(x.device))
            return res
        if self.quant_mode == "w4":
            assert self.q_gu_w4 is not None and self.s_gu_w4 is not None and self.z_gu_w4 is not None
            assert self.q_dn_w4 is not None and self.s_dn_w4 is not None and self.z_dn_w4 is not None
            return grouped_moe_w4_forward(
                x,
                probs,
                ids,
                self.q_gu_w4,
                self.s_gu_w4,
                self.z_gu_w4,
                self.q_dn_w4,
                self.s_dn_w4,
                self.z_dn_w4,
                self.num_experts,
                active_h,
            )
        if self.quant_mode == "w4_offload":
            pool = self._prefetch_pool
            assert pool is not None
            pool.prefetch(self._prefetch_slot, self._layer_id, self)
            slot = pool.slots[self._prefetch_slot]
            if pool.is_cuda:
                torch.cuda.current_stream(x.device).wait_event(slot["ready_event"])
            res = grouped_moe_w4_forward(
                x,
                probs,
                ids,
                slot["q_gu"],
                slot["s_gu"],
                slot["z_gu"],
                slot["q_dn"],
                slot["s_dn"],
                slot["z_dn"],
                self.num_experts,
                active_h,
            )
            if pool.is_cuda:
                slot["compute_done_event"].record(torch.cuda.current_stream(x.device))
            return res
        if self.quant_mode == "bf16_offload":
            pool = self._prefetch_pool
            assert pool is not None
            pool.prefetch(self._prefetch_slot, self._layer_id, self)
            slot = pool.slots[self._prefetch_slot]
            if pool.is_cuda:
                torch.cuda.current_stream(x.device).wait_event(slot["ready_event"])
            res = self._run_bf16_experts_from(x, probs, ids, slot["w_gu"], slot["w_dn"])
            if pool.is_cuda:
                slot["compute_done_event"].record(torch.cuda.current_stream(x.device))
            return res

        return self._run_bf16_experts_from(x, probs, ids, self.W_gate_up, self.W_down)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s = x.shape[0]
        use_fp8_preq = (
            self.quant_mode in ("fp8", "fp8_offload")
            and HAS_TRITON
            and x.is_cuda
            and self.padded_heads == self.num_heads
            and self.d_head % 128 == 0
            and os.environ.get("MAGI2_FP8_MOE_A2A", "1").strip().lower() not in ("0", "false", "no", "off")
        )
        if use_fp8_preq:
            heads = x.view(s, self.num_heads, self.d_head)
            q_flat, q_s_flat = quantize_act_fp8_group128(heads.reshape(s * self.num_heads, self.d_head))
            q = q_flat.view(s, self.num_heads, self.d_head)
            q_s = q_s_flat.view(s, self.num_heads, self.d_head // 128)

            overlap = os.environ.get("MAGI2_MOE_OVERLAP_A2A", "0").strip().lower() not in ("0", "false", "no", "off")
            if overlap:
                default_stream = torch.cuda.current_stream(x.device)
                comm_stream = _get_comm_stream(x.device)
                ev_q, ev_route, ev_done = self._get_a2a_events()
                ev_q.record(default_stream)
                q_flat.record_stream(comm_stream)
                q_s_flat.record_stream(comm_stream)
                with torch.cuda.stream(comm_stream):
                    comm_stream.wait_event(ev_q)
                    q_recv_u8 = parallel.seq_to_head(q.view(torch.uint8))
                    s_recv = parallel.seq_to_head(q_s)

                probs_loc, ids_loc = self._route_local(heads)
                ws = parallel.world_size()
                H, s_loc, K = probs_loc.shape
                lH = H // ws
                ps = probs_loc.view(ws, lH, s_loc, K).permute(0, 2, 1, 3).contiguous()
                is_ = ids_loc.to(torch.int32).view(ws, lH, s_loc, K).permute(0, 2, 1, 3).contiguous()
                route = torch.cat((ps, is_.view(torch.float32)), dim=-1)
                route.record_stream(comm_stream)
                ev_route.record(default_stream)
                with torch.cuda.stream(comm_stream):
                    comm_stream.wait_event(ev_route)
                    rr = parallel.all_to_all(route)
                ev_done.record(comm_stream)
                default_stream.wait_event(ev_done)
                q_recv_u8.record_stream(default_stream)
                s_recv.record_stream(default_stream)
                rr.record_stream(default_stream)
                N = ws * s_loc
                q_recv = q_recv_u8.view(FP8_DTYPE)
                probs = rr[..., :K].reshape(N, lH, K).permute(1, 0, 2).contiguous()
                ids = rr[..., K:].view(torch.int32).reshape(N, lH, K).permute(1, 0, 2).to(torch.int64).contiguous()
            else:
                probs_loc, ids_loc = self._route_local(heads)
                q_recv = parallel.seq_to_head(q.view(torch.uint8)).view(FP8_DTYPE)
                s_recv = parallel.seq_to_head(q_s)
                probs, ids = self._redistribute_route(probs_loc, ids_loc)
            active_h = max(0, min(self.local_heads, self.num_heads - self.head_start))
            if self.quant_mode == "fp8_offload":
                pool = self._prefetch_pool
                assert pool is not None
                pool.prefetch(self._prefetch_slot, self._layer_id, self)
                slot = pool.slots[self._prefetch_slot]
                if pool.is_cuda:
                    torch.cuda.current_stream(x.device).wait_event(slot["ready_event"])
                w_gu, s_gu, w_dn, s_dn = slot["w_gu"], slot["s_gu"], slot["w_dn"], slot["s_dn"]
            else:
                assert self.w_gu_fp8 is not None and self.s_gu_fp8 is not None
                assert self.w_dn_fp8 is not None and self.s_dn_fp8 is not None
                w_gu, s_gu, w_dn, s_dn = self.w_gu_fp8, self.s_gu_fp8, self.w_dn_fp8, self.s_dn_fp8
            out = grouped_moe_fp8_forward(
                None,
                probs,
                ids,
                w_gu,
                s_gu,
                w_dn,
                s_dn,
                self.num_experts,
                active_h,
                x_q=q_recv,
                x_s=s_recv,
            )
            if self.quant_mode == "fp8_offload" and self._prefetch_pool is not None and self._prefetch_pool.is_cuda:
                self._prefetch_pool.slots[self._prefetch_slot]["compute_done_event"].record(
                    torch.cuda.current_stream(x.device)
                )
            out = parallel.head_to_seq(out)
            return out[:, : self.num_heads].reshape(s, -1)
        heads = x.view(s, self.num_heads, self.d_head)
        if self.padded_heads > self.num_heads:
            heads = torch.cat([heads, heads.new_zeros(s, self.padded_heads - self.num_heads, self.d_head)], dim=1)
        heads = parallel.seq_to_head(heads)
        out = self._experts(heads, *self._route(heads))
        out = parallel.head_to_seq(out)
        return out[:, : self.num_heads].reshape(s, -1)


class MoELayer(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        hidden, moe = config.hidden_size, config.moe_config
        mid = moe.split_merge_intermediate_size or hidden
        self.pre_norm = RMSNorm(hidden, NUM_MODALITY)
        self.split_linear = GroupedLinear(hidden, mid)
        self.merge_linear = GroupedLinear(mid, hidden)
        self.moe_mlp = MultiHeadMoE(mid, moe)
        shared, specific = moe.shared_expert_intermediate_size, moe.modality_specific_expert_intermediate_size
        self.shared_gate_up_proj = GroupedLinear(hidden, 2 * shared)
        self.shared_down_proj = GroupedLinear(shared, hidden)
        self.modality_gate_up_proj = GroupedLinear(hidden, 2 * specific, NUM_MODALITY)
        self.modality_down_proj = GroupedLinear(specific, hidden, NUM_MODALITY)

    def _forward_chunk(self, x: torch.Tensor, sizes: list[int]) -> torch.Tensor:
        x = self.pre_norm(x, sizes)
        routed = self.merge_linear(self.moe_mlp(self.split_linear(x)))
        shared = self.shared_down_proj(swiglu7(self.shared_gate_up_proj(x)).to(x.dtype))
        specific = swiglu7(self.modality_gate_up_proj(x, sizes)).to(x.dtype)
        return routed + (shared + self.modality_down_proj(specific, sizes))

    def forward(self, x: torch.Tensor, ctx: ForwardContext) -> torch.Tensor:
        c_rows = _get_local_token_chunk(x.shape[0])
        if c_rows >= x.shape[0]:
            return self._forward_chunk(x, ctx.sizes)
        out = torch.empty_like(x)
        for t0 in range(0, x.shape[0], c_rows):
            t1 = min(x.shape[0], t0 + c_rows)
            out[t0:t1].copy_(self._forward_chunk(x[t0:t1], _slice_modality_sizes(ctx.sizes, t0, t1)))
        return out


# ---------------------------------------------------------------------------
# Layer & mHC
# ---------------------------------------------------------------------------


class HyperConnection(nn.Module):
    SINKHORN_ITERS = 20
    EPS = 1e-12

    def __init__(self, n: int, c: int, num_modality: int) -> None:
        super().__init__()
        self.n = n
        self.num_modality = num_modality
        self.proj = GroupedLinear(n * c, 2 * n + n * n, num_modality, dtype=torch.float32)
        self.bias = nn.Parameter(torch.empty(2 * n + n * n, dtype=torch.float32))

    def pre(self, s: torch.Tensor, ctx: ForwardContext) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if HAS_TRITON and s.is_cuda and self.proj.weight is not None:
            if self.num_modality == 1:
                seg_starts, seg_lens, max_seg = ctx.all_starts, ctx.all_lens, s.shape[0]
            else:
                seg_starts, seg_lens, max_seg = ctx.seg_starts, ctx.seg_lens, max(ctx.sizes)
            h = mhc_rms_proj(
                s,
                self.proj.weight,
                self.bias,
                seg_starts,
                seg_lens,
                self.num_modality,
                max_seg,
            )
            h_post, h_res, mixw = mhc_params(h)
            return h_post, h_res, mhc_mix(s, mixw)
        x = rms_norm(s.flatten(1), None, [], 1e-6, torch.float32)
        h = self.proj(x, ctx.sizes) + self.bias
        return fused_mhc_pre(h, s)

    @staticmethod
    def post(s: torch.Tensor, out: torch.Tensor, h_post: torch.Tensor, h_res: torch.Tensor) -> torch.Tensor:
        if HAS_TRITON and s.is_cuda:
            return mhc_post(s, out, h_post, h_res)
        spread = h_post.float().unsqueeze(-1) * out.float().unsqueeze(1)
        mixed_s = torch.bmm(h_res.float(), s.float())
        return (mixed_s + spread).to(s.dtype)


class TransformerLayer(nn.Module):
    def __init__(self, config: ModelConfig, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        num_modality = NUM_MODALITY if layer_idx in config.mm_layers else 1
        n, c = config.mhc_config.num_stream, config.hidden_size
        self.n = n
        self.attention = Attention(config, num_modality)
        if layer_idx in config.moe_config.moe_layers:
            self.mlp = MoELayer(config)
        else:
            self.mlp = MLP(c, config.intermediate_size, num_modality)
        self.mhc_attn = HyperConnection(n, c, num_modality)
        self.mhc_mlp = HyperConnection(n, c, num_modality)

    def forward(self, x: torch.Tensor, rope: torch.Tensor, ctx: ForwardContext) -> torch.Tensor:
        s = x.view(x.shape[0], self.n, -1)
        mlp_pool = getattr(self.mlp, "_prefetch_pool", None)
        if mlp_pool is not None:
            mlp_pool.prefetch(self.mlp._prefetch_slot, self.layer_idx)
        h_post, h_res, inp = self.mhc_attn.pre(s, ctx)
        holder = [inp]
        del inp
        attn_out = self.attention(holder[0], rope, ctx, inp_holder=holder)
        holder.clear()
        s = HyperConnection.post(s, attn_out, h_post, h_res)
        del attn_out, h_post, h_res
        h_post, h_res, inp = self.mhc_mlp.pre(s, ctx)
        if mlp_pool is not None:
            mlp_pool.wait(self.mlp._prefetch_slot)
            mlp_pool.bind(self.mlp._prefetch_slot, self.layer_idx)
        out = self.mlp(inp, ctx)
        del inp
        if mlp_pool is not None:
            mlp_pool.unbind(self.layer_idx)
            mlp_pool.mark_done(self.mlp._prefetch_slot)
        s = HyperConnection.post(s, out, h_post, h_res)
        del out, h_post, h_res
        return s.reshape(x.shape[0], -1)


# ---------------------------------------------------------------------------
# Adapters & Model (with 16-Step Static Context Cache & Dual-Slot Pre-Warm)
# ---------------------------------------------------------------------------


def _freq_bands(num_bands: int) -> torch.Tensor:
    exponent = torch.arange(0, num_bands, dtype=torch.int64).to(torch.float32) / num_bands
    return 1.0 / (10000.0**exponent)


class FourierRope(nn.Module):
    def __init__(self, head_dim: int, multimodal: bool) -> None:
        super().__init__()
        self.head_dim, self.multimodal = head_dim, multimodal
        self.register_buffer("bands", _freq_bands(head_dim // 8), persistent=False)

    def reset_buffers(self) -> None:
        self.bands = _freq_bands(self.head_dim // 8).to(self.bands.device)

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        first = 1 if self.multimodal else 0
        thw, sizes, refs = coords[:, first : first + 3], coords[:, first + 3 : first + 6], coords[:, first + 6 : first + 9]
        scales = (refs - 1) / (sizes - 1)
        scales[(refs == 1) & (sizes == 1)] = 1
        centers = (sizes - 1) / 2
        centers[:, 0] = 0
        pos = (thw - centers) * scales
        if self.multimodal:
            pos = torch.cat([coords[:, :1], pos], dim=-1)
        proj = pos.unsqueeze(-1) * self.bands
        return torch.cat([proj.sin(), proj.cos()], dim=1).flatten(1)


class PreAdapter(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.width = config.hidden_size * config.mhc_config.num_stream
        self.text_in_channels = config.text_in_channels
        self.video_embedder = nn.Linear(config.video_in_channels, self.width, dtype=torch.float32)
        self.text_embedder = nn.Linear(config.text_in_channels, self.width, dtype=torch.float32)
        self.audio_embedder = nn.Linear(config.audio_in_channels, self.width, dtype=torch.float32)
        self.rope = FourierRope(config.hidden_size // config.num_heads_q, config.use_multimodal_rope)

    def forward(
        self,
        x: torch.Tensor,
        text: torch.Tensor,
        modality: torch.Tensor,
        ctx: Optional[ForwardContext] = None,
        cached_text_emb: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        out = torch.zeros(x.shape[0], self.width, dtype=torch.bfloat16, device=x.device)
        text_mask = ctx.text_mask if ctx is not None else (modality == TEXT)
        if cached_text_emb is not None:
            out[text_mask] = cached_text_emb
        else:
            out[text_mask] = self.text_embedder(text.float()).to(out.dtype)

        a_rows = ctx.audio_rows if ctx is not None else (modality == AUDIO).nonzero().flatten()
        v_rows = ctx.video_rows if ctx is not None else (modality == VIDEO).nonzero().flatten()
        if a_rows.numel():
            for t0 in range(0, a_rows.numel(), 32768):
                ar = a_rows[t0 : t0 + 32768]
                out[ar] = self.audio_embedder(x[ar, : self.audio_embedder.in_features].float()).to(out.dtype)
        if v_rows.numel():
            for t0 in range(0, v_rows.numel(), 32768):
                vr = v_rows[t0 : t0 + 32768]
                out[vr] = self.video_embedder(x[vr, : self.video_embedder.in_features].float()).to(out.dtype)
        return out

    def forward_permuted(
        self,
        x: torch.Tensor,
        text: torch.Tensor,
        tf_local: torch.Tensor,
        ctx: ForwardContext,
        cached_text_emb: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Build `[rows, width]` directly in `ctx.perm` order in 32k chunks (eliminates +93 GiB FP32 & +31 GiB perm copy)."""
        out = torch.empty((x.shape[0], self.width), dtype=torch.bfloat16, device=x.device)
        s0, s1, s2 = ctx.sizes[0], ctx.sizes[1], ctx.sizes[2]
        v_rows, a_rows = ctx.video_rows, ctx.audio_rows
        if s0:
            for t0 in range(0, s0, 32768):
                t1 = min(s0, t0 + 32768)
                vr = v_rows[t0:t1]
                out[t0:t1].copy_(self.video_embedder(x[vr, : self.video_embedder.in_features].float()).to(out.dtype))
        if s1:
            for t0 in range(0, s1, 32768):
                t1 = min(s1, t0 + 32768)
                ar = a_rows[t0:t1]
                out[s0 + t0 : s0 + t1].copy_(
                    self.audio_embedder(x[ar, : self.audio_embedder.in_features].float()).to(out.dtype)
                )
        if s2:
            if cached_text_emb is not None:
                out[s0 + s1 : s0 + s1 + s2].copy_(cached_text_emb)
            else:
                out[s0 + s1 : s0 + s1 + s2].copy_(self.text_embedder(text.float()).to(out.dtype))
        tf_perm = tf_local.index_select(0, ctx.perm).to(out.dtype)
        out[:, : tf_perm.shape[-1]].copy_(tf_perm)
        del tf_perm
        return out


class PostAdapter(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        width = config.hidden_size * config.mhc_config.num_stream
        self.out_dim = max(config.video_in_channels, config.audio_in_channels)
        self.final_linear_video = nn.Linear(width, config.video_in_channels, bias=False, dtype=torch.float32)
        self.final_linear_audio = nn.Linear(width, config.audio_in_channels, bias=False, dtype=torch.float32)

    def forward(self, x: torch.Tensor, modality: torch.Tensor, ctx: Optional[ForwardContext] = None) -> torch.Tensor:
        out = torch.zeros(x.shape[0], self.out_dim, dtype=torch.float32, device=x.device)
        v_rows = ctx.video_rows if ctx is not None else (modality == VIDEO).nonzero().flatten()
        a_rows = ctx.audio_rows if ctx is not None else (modality == AUDIO).nonzero().flatten()
        if v_rows.numel():
            wv = self.final_linear_video.weight.float()
            for t0 in range(0, v_rows.numel(), 32768):
                vr = v_rows[t0 : t0 + 32768]
                out[vr, : self.final_linear_video.out_features] = F.linear(
                    rms_norm(x[vr], None, [], 1e-6, torch.float32), wv
                )
        if a_rows.numel():
            wa = self.final_linear_audio.weight.float()
            for t0 in range(0, a_rows.numel(), 32768):
                ar = a_rows[t0 : t0 + 32768]
                out[ar, : self.final_linear_audio.out_features] = F.linear(
                    rms_norm(x[ar], None, [], 1e-6, torch.float32), wa
                )
        return out

    def forward_permuted(self, hidden_perm: torch.Tensor, ctx: ForwardContext) -> torch.Tensor:
        """Project directly from `ctx.perm`-ordered `hidden_perm` in 32k chunks (eliminates +31 GiB inv_perm copy)."""
        out = torch.zeros(hidden_perm.shape[0], self.out_dim, dtype=torch.float32, device=hidden_perm.device)
        s0, s1 = ctx.sizes[0], ctx.sizes[1]
        v_rows, a_rows = ctx.video_rows, ctx.audio_rows
        if s0:
            wv = self.final_linear_video.weight.float()
            for t0 in range(0, s0, 32768):
                t1 = min(s0, t0 + 32768)
                out[v_rows[t0:t1], : self.final_linear_video.out_features] = F.linear(
                    rms_norm(hidden_perm[t0:t1], None, [], 1e-6, torch.float32), wv
                )
        if s1:
            wa = self.final_linear_audio.weight.float()
            for t0 in range(0, s1, 32768):
                t1 = min(s1, t0 + 32768)
                out[a_rows[t0:t1], : self.final_linear_audio.out_features] = F.linear(
                    rms_norm(hidden_perm[s0 + t0 : s0 + t1], None, [], 1e-6, torch.float32), wa
                )
        return out


class _Block(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.layers = nn.ModuleList([TransformerLayer(config, i) for i in range(config.num_layers)])


class Magi2Transformer(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        if config.num_heads_kv % parallel.world_size():
            raise ValueError(
                f"attention splits its {config.num_heads_kv} key / value heads over the ranks: run on a number of "
                f"GPUs that divides {config.num_heads_kv}, not {parallel.world_size()}"
            )
        self.config = config
        self.pre_adapter = PreAdapter(config)
        self.post_adapter = PostAdapter(config)
        self.block = _Block(config)
        self._step_cache_key: Optional[tuple[int, ...]] = None
        self._step_cache_val: Optional[dict[str, Any]] = None
        self._offloaded_moes: list[MultiHeadMoE] = []
        self._moe_weight_pool: Optional[MoEWeightPrefetchPool] = None
        self._moe_weight_pool_checked: bool = False
        self._mlp_weight_pool: Optional[MLPWeightPrefetchPool] = None
        self._mlp_weight_pool_checked: bool = False

    def _get_moe_weight_pool(self) -> Optional[MoEWeightPrefetchPool]:
        if self._moe_weight_pool_checked:
            return self._moe_weight_pool
        self._moe_weight_pool_checked = True
        if (
            not torch.cuda.is_available()
            or parallel.world_size() <= 1
            or os.environ.get("MAGI2_MOE_WEIGHT_PREFETCH", "1").strip().lower() in ("0", "false", "no", "off")
        ):
            return None
        moe_ids = [i for i, layer in enumerate(self.block.layers) if isinstance(layer.mlp, MoELayer)]
        if not moe_ids or self._offloaded_moes:
            return None
        device = next(self.parameters()).device
        self._moe_weight_pool = MoEWeightPrefetchPool(self.block.layers, moe_ids, device)
        return self._moe_weight_pool

    def _get_mlp_weight_pool(self) -> Optional[MLPWeightPrefetchPool]:
        if self._mlp_weight_pool_checked:
            return self._mlp_weight_pool
        self._mlp_weight_pool_checked = True
        if (
            not torch.cuda.is_available()
            or parallel.world_size() <= 1
            or os.environ.get("MAGI2_MLP_WEIGHT_PREFETCH", "1").strip().lower() in ("0", "false", "no", "off")
        ):
            return None
        mlp_ids = [
            i
            for i, layer in enumerate(self.block.layers)
            if isinstance(layer.mlp, MLP)
            and layer.mlp.gate_up_proj.sharded
            and layer.mlp.down_proj.sharded
            and layer.mlp.gate_up_proj.w_fp8 is None
            and layer.mlp.down_proj.w_fp8 is None
        ]
        if not mlp_ids:
            return None
        moe_pool = self._get_moe_weight_pool()
        device = next(self.parameters()).device
        copy_stream = moe_pool.copy_stream if moe_pool is not None else None
        self._mlp_weight_pool = MLPWeightPrefetchPool(self.block.layers, mlp_ids, device, copy_stream=copy_stream)
        for idx in mlp_ids:
            mlp = self.block.layers[idx].mlp
            mlp._prefetch_pool = self._mlp_weight_pool
            mlp._prefetch_slot = 0
        return self._mlp_weight_pool

    def _get_or_build_step_context(
        self,
        total_len: int,
        text_full: torch.Tensor,
        coords_full: torch.Tensor,
        modality_full: torch.Tensor,
        valid: int,
    ) -> dict[str, Any]:
        key = (
            id(coords_full),
            coords_full.data_ptr(),
            id(text_full),
            text_full.data_ptr(),
            id(modality_full),
            modality_full.data_ptr(),
            total_len,
            valid,
        )
        if self._step_cache_key == key and self._step_cache_val is not None:
            sc = self._step_cache_val
            if sc["coords_ref"] is coords_full and sc["text_ref"] is text_full and sc["mod_ref"] is modality_full:
                return sc

        start, end = parallel.row_range(total_len)
        is_text = modality_full == TEXT
        t_start = int(is_text[:start].sum())
        t_end = int(is_text[:end].sum())
        text_slice = text_full[t_start:t_end]
        coords_slice = coords_full[start:end]
        mod_slice = modality_full[start:end]

        rope = self.pre_adapter.rope(coords_slice)
        ctx = ForwardContext(mod_slice, valid)
        text_emb = self.pre_adapter.text_embedder(text_slice.float()).to(torch.bfloat16)

        sc = {
            "coords_ref": coords_full,
            "text_ref": text_full,
            "mod_ref": modality_full,
            "start": start,
            "end": end,
            "text_slice": text_slice,
            "mod_slice": mod_slice,
            "rope": rope,
            "ctx": ctx,
            "text_emb": text_emb,
        }
        self._step_cache_key = key
        self._step_cache_val = sc
        return sc

    @torch.no_grad()
    def forward(
        self,
        x: torch.Tensor,
        text: torch.Tensor,
        coords: torch.Tensor,
        modality: torch.Tensor,
        time_features: torch.Tensor,
        valid: int,
    ) -> torch.Tensor:
        sc = self._get_or_build_step_context(x.shape[0], text, coords, modality, valid)
        start, end = sc["start"], sc["end"]
        x_local = x[start:end]
        tf_local = time_features[start:end]
        mod_local = sc["mod_slice"]
        ctx = sc["ctx"]
        rope = sc["rope"]

        hidden = self.pre_adapter.forward_permuted(
            x_local, sc["text_slice"], tf_local, ctx=ctx, cached_text_emb=sc["text_emb"]
        )
        del x_local, tf_local

        # Pre-warm BOTH slot 0 and slot 1 before Dense MM Layer 0 & Layer 1 start!
        if self._offloaded_moes:
            for pre_i in range(min(2, len(self._offloaded_moes))):
                m_pre = self._offloaded_moes[pre_i]
                assert m_pre._prefetch_pool is not None
                m_pre._prefetch_pool.prefetch(m_pre._prefetch_slot, m_pre._layer_id, m_pre)

        off_cursor = 0
        mlp_weight_pool = self._get_mlp_weight_pool()
        if mlp_weight_pool is not None and mlp_weight_pool.mlp_ids and mlp_weight_pool.mlp_ids[0] == 0:
            mlp_weight_pool.prefetch(0, 0)
        weight_pool = self._get_moe_weight_pool()
        n_moe_weight_layers = len(weight_pool.moe_ids) if weight_pool is not None else 0
        if weight_pool is not None:
            if n_moe_weight_layers >= 1:
                weight_pool.prefetch(0, weight_pool.moe_ids[0])
            if n_moe_weight_layers >= 2:
                weight_pool.prefetch(1, weight_pool.moe_ids[1])
        for layer_idx, layer in enumerate(self.block.layers):
            is_off_moe = (
                bool(self._offloaded_moes)
                and isinstance(layer.mlp, MoELayer)
                and layer.mlp.moe_mlp.quant_mode in ("w4_offload", "bf16_offload", "fp8_offload")
            )
            if weight_pool is not None and layer_idx in weight_pool.pos:
                moe_pos = weight_pool.pos[layer_idx]
                slot_idx = moe_pos & 1
                weight_pool.wait(slot_idx)
                weight_pool.bind(slot_idx, layer_idx)
                hidden = layer(hidden, rope, ctx)
                weight_pool.unbind(layer_idx)
                weight_pool.mark_done(slot_idx)
                if moe_pos + 2 < n_moe_weight_layers:
                    weight_pool.prefetch(slot_idx, weight_pool.moe_ids[moe_pos + 2])
            else:
                hidden = layer(hidden, rope, ctx)
            if is_off_moe:
                # Immediately reuse this slot (`off_cursor % 2`) to prefetch `off_cursor + 2` asynchronously!
                if off_cursor + 2 < len(self._offloaded_moes):
                    nxt = self._offloaded_moes[off_cursor + 2]
                    assert nxt._prefetch_pool is not None
                    nxt._prefetch_pool.prefetch(nxt._prefetch_slot, nxt._layer_id, nxt)
                off_cursor += 1

        out_post = self.post_adapter.forward_permuted(hidden, ctx=ctx)
        del hidden
        return parallel.gather_rows(out_post)

    def reset_buffers(self) -> None:
        self.pre_adapter.rope.reset_buffers()
