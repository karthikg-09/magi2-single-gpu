"""Selection: which keys each Q block computes exactly. Selectors are functions of block statistics; their result is a
``Selection`` (``layout.py``: sorted index rows). Means are fp32 [B, H, n, D] in their side's order, sizes int32
[B, H, n]; a density is a float, [H] or [B, H, nq] (``budget.py``).

| component | signature | keeps |
|---|---|---|
| ``pooled_topk`` | ``(q_mean, k_mean, k_size, density, scale, keep_first=1) -> Selection`` | per Q block the round(density x nk) K blocks with the best pooled logit + log size; the first ``keep_first`` always |
| ``per_head_adaptive_select`` | ``(scores [B, H, nq, nk], mean_density, *, min_k=1, max_k=None, keep_first=0) -> Selection`` | global per-head threshold over log-normalized row scores ``s - logsumexp(s)``, conserving ``nq * round(mean_density * nk)`` budget per head with per-row ``[min_k, max_k]`` clamping and optional ``keep_first`` pinning |
| ``select_tokens_bitmask`` | ``(q_mean, k, density, *, pin_first_k=16, pin_nv_qblks=0, pin_nv_k=0, pin_k_mask=None, thresh=None, max_tok=None, max_tok_mult=1.5, emit_bias=True, alpha=1.0) -> (Selection, Tensor | None)`` | split-K zero-materialization BF16 1-token threshold selector emitting packed ``Selection(unit="token")`` + optional residual-count block-128 centroid bias (supports ``Lq != Lk``, precomputed external ``thresh``, and non-contiguous ``pin_k_mask``) |
| ``fp8_row_quant`` | ``(x [..., D], valid_row=None) -> (q_fp8, scale fp32 [...])`` | per-row symmetric FP8 E4M3 quantization (``float8_e4m3fn`` on CUDA; FP32 fake-quant on CPU) with optional invalid-row sentinel (``scale = -1.0``) |
| ``fp8_dot_scores`` | ``(q [..., M, D], k [..., N, D], scale=1.0) -> fp32 [..., M, N]`` | score-only FP8 E4M3 matrix product ``scale * (q_fp8 @ k_fp8^T) * (s_q * s_k)`` in fp32 accumulation (via ``fp8_row_quant``) |
| ``keys_of``, ``density`` | ``(sel or map, k_sizes) -> [B, H, nq]``; ``(q_sizes, keys, k_sizes) -> fp32 [H]`` | the attended share of (query, key) pairs |
"""

from __future__ import annotations

import math
from typing import Any

import torch
from torch import Tensor

from magi_sparse.protect.se.harness.errors import Refused
from magi_sparse.protect.se.lib.core.budget import blocks_per_row
from magi_sparse.protect.se.lib.core.layout import Selection, fixed_side, unpack_rows
from magi_sparse.protect.se.lib.selection.scoring import fp8_dot_scores, fp8_row_quant  # compatibility exports

try:  # GPU environments; the torch code serves the rest
    import triton
    import triton.language as tl
    _mul_rn = tl.extra.cuda.libdevice.mul_rn
except ImportError:
    triton = None
    _mul_rn = None


_SM90_CUTE_SCORE_BY_DEV: dict[int, Any] = {}


def _get_sm90_score(device: torch.device):
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    fn = _SM90_CUTE_SCORE_BY_DEV.get(dev_idx)
    if fn is None:
        try:
            if torch.cuda.is_available() and torch.cuda.get_device_capability(device)[0] == 9:
                from magi_sparse.protect.se.lib.backends.sm90._select_cute import score_to_bitmask_sm90
                fn = score_to_bitmask_sm90
            else:
                fn = False
        except Exception:
            fn = False
        _SM90_CUTE_SCORE_BY_DEV[dev_idx] = fn
    return fn


def _gpu(x: Tensor) -> bool:
    return triton is not None and x.is_cuda


def per_head_adaptive_select(
    scores: Tensor,
    mean_density: float | Tensor,
    *,
    min_k: int = 1,
    max_k: int | None = None,
    keep_first: int = 0,
) -> Selection:
    """Minimal per-head global-threshold adaptive-Q selection over block/page scores ``[B, H, nq, nk]``.

    Subtracts each Q-block's own ``logsumexp`` (putting all Q-blocks of a head on a common log-probability scale),
    pins the first ``keep_first`` keys, guarantees every Q-block at least ``min_k`` and at most ``max_k`` keys, and
    allocates the exact per-head budget ``nq * round(mean_density * nk)`` (clamped to ``[nq * min_k, nq * max_k]``)
    by selecting the globally highest remaining log-probabilities within each ``(b, h)`` head (never transferring
    budget across heads). Returns a standard block ``Selection`` with sorted ascending indices padded by ``-1``.
    """
    if scores.ndim != 4:
        raise Refused(f"per_head_adaptive_select: expected 4D scores [B, H, nq, nk], got {tuple(scores.shape)}")
    B, H, nq, nk = scores.shape
    dev = scores.device
    hi_k = nk if max_k is None else min(int(max_k), nk)
    lo_k = max(0, int(min_k), min(int(keep_first), hi_k))
    kf = max(0, min(int(keep_first), hi_k))
    if lo_k > hi_k or nk < 1 or nq < 1:
        raise Refused(f"per_head_adaptive_select: invalid min_k={min_k}, max_k={max_k}, keep_first={keep_first}, nk={nk}")

    # Log-normalize each Q-block row so scores are comparable log-probabilities within each head
    sf = scores.float()
    lse = torch.logsumexp(sf, dim=-1, keepdim=True)
    finite_lse = torch.isfinite(lse)
    logp = torch.where(finite_lse, sf - torch.where(finite_lse, lse, 0.0), float("-inf"))

    # Target total budget per (b, h) head: nq * round(density_h * nk), clamped to [nq * lo_k, nq * hi_k]
    if isinstance(mean_density, Tensor):
        d_t = mean_density.float().to(dev)
        if d_t.ndim == 0:
            d_bh = d_t.view(1, 1).expand(B, H)
        elif d_t.ndim == 1 and d_t.shape[0] == H:
            d_bh = d_t.view(1, H).expand(B, H)
        elif d_t.shape == (B, H):
            d_bh = d_t
        else:
            raise Refused(f"per_head_adaptive_select: mean_density shape {tuple(d_t.shape)} incompatible with {(B, H)}")
    else:
        d_bh = torch.full((B, H), float(mean_density), dtype=torch.float32, device=dev)
    per_row_target = torch.round(d_bh * nk).to(torch.int64).clamp(lo_k, hi_k)
    head_budget = per_row_target * nq  # [B, H], strictly conserved per head

    # Force keep_first columns to +inf so they are always in every row's mandatory lo_k prefix
    rank_scores = logp.clone()
    if kf > 0:
        rank_scores[..., :kf] = float("inf")

    # Sort each row descending once: first lo_k are guaranteed; slots [lo_k, hi_k) compete globally per head
    sorted_vals, sorted_cols = torch.sort(rank_scores, dim=-1, descending=True, stable=True)  # [B, H, nq, nk]
    keep_sorted = torch.zeros((B, H, nq, nk), dtype=torch.bool, device=dev)
    if lo_k > 0:
        keep_sorted[..., :lo_k] = True

    pool_w = hi_k - lo_k
    if pool_w > 0:
        pool_vals = sorted_vals[..., lo_k:hi_k].reshape(B, H, nq * pool_w)  # [B, H, nq * pool_w]
        extra_budget = (head_budget - nq * lo_k).clamp(min=0, max=nq * pool_w)  # [B, H]
        max_extra = int(extra_budget.max().item())
        if max_extra > 0:
            # Global per-head top-k over eligible slots (strictly within each (b, h), zero cross-head transfer)
            top_flat = torch.topk(pool_vals, max_extra, dim=-1, sorted=True).indices  # [B, H, max_extra]
            slot_ar = torch.arange(max_extra, device=dev).view(1, 1, max_extra)
            valid_top = slot_ar < extra_budget.unsqueeze(-1)
            # Scatter invalid entries into a scratch column (nq * pool_w) so they never overwrite slot 0
            pool_mask = torch.zeros((B, H, nq * pool_w + 1), dtype=torch.bool, device=dev)
            pool_mask.scatter_(2, torch.where(valid_top, top_flat, nq * pool_w), True)
            keep_sorted[..., lo_k:hi_k] = pool_mask[..., : nq * pool_w].view(B, H, nq, pool_w)

    # Scatter keep_sorted back into column order and pack into a standard Selection
    keep_map = torch.zeros((B, H, nq, nk), dtype=torch.bool, device=dev)
    keep_map.scatter_(-1, sorted_cols, keep_sorted)
    count = keep_map.sum(dim=-1, dtype=torch.int32)
    width = max(int(count.max().item()), 1)
    sel = Selection.from_map(keep_map, max_k=width)
    return sel


def _gqa_ratio(hq: int, hk: int, name: str) -> int:
    if hk <= 0 or hq % hk != 0:
        raise Refused(f"{name}: KV heads ({hk}) must divide Q heads ({hq})")
    return hq // hk


def density(q_sizes: Tensor, keys: Tensor, k_sizes: Tensor) -> Tensor:
    """Actual density per head: attended (query, key) pairs / all pairs. q_sizes [B, Hq, nq], keys [B, Hq, nq] (keys
    attended by each Q block), k_sizes [B, Hk, nk] (supports native GQA where Hk divides Hq)."""
    qsz = q_sizes.float()
    k_sum = k_sizes.float().sum(-1)
    hq = keys.shape[1]
    if k_sum.shape[1] != hq:
        gqa = _gqa_ratio(hq, k_sum.shape[1], "density")
        k_sum = k_sum.unsqueeze(-1).expand(k_sum.shape[0], k_sum.shape[1], gqa).reshape(k_sum.shape[0], hq)
    return ((qsz * keys.float()).sum(-1) / (qsz.sum(-1) * k_sum)).mean(0)


def keys_of(sel: "Selection | Tensor", k_sizes: Tensor) -> Tensor:
    """Keys attended per Q block [B, Hq, nq]: from a token Selection, a block Selection or a bool block map.
    Supports native GQA where ``k_sizes`` has ``H_k`` dividing ``H_q``."""
    if isinstance(sel, Tensor):
        B, Hq, nq, nk = sel.shape
        Hk = k_sizes.shape[1]
        if Hk == Hq:
            return (sel.float() * k_sizes.float().unsqueeze(2)).sum(-1)
        gqa = _gqa_ratio(Hq, Hk, "keys_of")
        return (sel.float().reshape(B, Hk, gqa, nq, nk) * k_sizes.float().reshape(B, Hk, 1, 1, nk)).sum(-1).reshape(B, Hq, nq)
    if sel.unit == "token":
        return sel.count.float()
    B, Hq, nq, max_k = sel.idx.shape
    Hk = k_sizes.shape[1]
    if Hk == Hq:
        g = torch.gather(k_sizes.float(), 2, sel.idx.clamp_min(0).long().flatten(2)).view(sel.idx.shape)
    else:
        gqa = _gqa_ratio(Hq, Hk, "keys_of")
        idx_g = sel.idx.clamp_min(0).long().reshape(B, Hk, gqa * nq * max_k)
        g = torch.gather(k_sizes.float(), 2, idx_g).view(B, Hq, nq, max_k)
    return (g * (sel.idx >= 0)).sum(-1)


def pooled_topk(q_mean: Tensor, k_mean: Tensor, k_size: Tensor, density: float | Tensor, scale: float,
                keep_first: int = 1) -> Selection:
    """Pooled block top-k: each Q block scores every K block by ``scale * q_mean . k_mean + log(k_size)`` and keeps the
    ``round(density * nk)`` best (at least one); the first ``keep_first`` K blocks always (in H3 they hold the text
    and audio tokens). q_mean [B, Hq, nq, D], k_mean [B, Hk, nk, D] fp32, k_size int32 [B, Hk|Hq, nk] (supports native
    GQA where Hk divides Hq with zero K expansion). On the GPU a budget tensor may stay on the CPU (no device sync)."""
    if q_mean.ndim != 4 or k_mean.ndim != 4 or k_size.ndim != 3:
        raise Refused(
            f"pooled_topk: expected q_mean/k_mean 4D and k_size 3D, got {tuple(q_mean.shape)}, "
            f"{tuple(k_mean.shape)}, {tuple(k_size.shape)}"
        )
    B, H, nq, D = q_mean.shape
    Bk, Hk, nk, Dk = k_mean.shape
    if Bk != B or Dk != D or k_size.shape[0] != B or k_size.shape[2] != nk:
        raise Refused(
            f"pooled_topk: incompatible shapes q_mean={tuple(q_mean.shape)}, k_mean={tuple(k_mean.shape)}, "
            f"k_size={tuple(k_size.shape)}"
        )
    gqa = _gqa_ratio(H, Hk, "pooled_topk")
    Hks = k_size.shape[1]
    ks_gqa = _gqa_ratio(H, Hks, "pooled_topk")
    if gqa == 1:
        raw = torch.einsum("bhqd,bhkd->bhqk", q_mean, k_mean)
    else:
        raw = torch.matmul(q_mean.reshape(B, Hk, gqa * nq, D), k_mean.transpose(-1, -2)).reshape(B, H, nq, nk)
    # the scores; the means read once and the ids written (fused, the score matrix never leaves the chip)
    if not _gpu(raw):
        s = scale * raw
        if ks_gqa == 1:
            s = s + k_size.float().clamp_min(1).log().unsqueeze(2)
            s = s.masked_fill((k_size == 0).unsqueeze(2), float("-inf"))  # empty varlen blocks
        else:
            sv = s.reshape(B, Hks, ks_gqa, nq, nk)
            sv = sv + k_size.float().clamp_min(1).log().reshape(B, Hks, 1, 1, nk)
            sv = sv.masked_fill((k_size == 0).reshape(B, Hks, 1, 1, nk), float("-inf"))
            s = sv.reshape(B, H, nq, nk)
        s[..., :keep_first] = float("inf")
        n = blocks_per_row(density, B, H, nq, nk, s.device)
        top = torch.topk(s, int(n.max()), dim=-1).indices.to(torch.int32)
        top = torch.where(torch.arange(top.shape[-1], device=s.device) < n.unsqueeze(-1), top,
                          torch.full_like(top, nk))
        idx = top.sort(-1).values
        return Selection(unit="block", idx=torch.where(idx == nk, -1, idx).contiguous(), count=n)
    dev = raw.device
    if isinstance(density, Tensor) and density.is_cuda:
        n = blocks_per_row(density, B, H, nq, nk, dev).contiguous()
        max_n = int(n.max())
    else:  # the counts on the host (the same fp32 arithmetic), copied without waiting for the stream
        n_cpu = blocks_per_row(density, B, H, nq, nk, "cpu")
        max_n = int(n_cpu.max())
        n = (n_cpu.contiguous().to(dev, non_blocking=True) if isinstance(density, Tensor)
             else torch.full((B, H, nq), max_n, dtype=torch.int32, device=dev))
    logsz = k_size.float().clamp_min(1).log().contiguous()
    idx = torch.empty(B, H, nq, max_n, dtype=torch.int32, device=dev)
    rows, ROWS = B * H * nq, 1
    _topn_rows[(triton.cdiv(rows, ROWS),)](raw.contiguous(), logsz, k_size.contiguous(), n, idx, rows, nq, nk, max_n,
                                           scale, keep_first, ROWS=ROWS, BLOCK=triton.next_power_of_2(nk),
                                           KS_GQA=ks_gqa, num_warps=4)
    return Selection(unit="block", idx=idx, count=n)


# ---------------------------------------------------------------------------------------------------------------------
# GPU paths


if triton is not None:


    @triton.jit
    def _topn_rows(S, LOGSZ, KSZ, N, IDX, rows, nq, nk, max_n, scale, keep_first,
                   ROWS: tl.constexpr, BLOCK: tl.constexpr, KS_GQA: tl.constexpr = 1):
        """Per row of raw pooled scores: s = raw * scale + log size, -inf for empty blocks, +inf for the first
        ``keep_first``; the n best (ties at the n-th value to the lowest index) written in increasing order, -1 after
        them up to ``max_n``."""
        r = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
        rmask = r < rows
        r64 = r.to(tl.int64)
        bh = r64 // nq
        kv_bh = bh // KS_GQA
        j = tl.arange(0, BLOCK)
        valid = rmask[:, None] & (j[None, :] < nk)
        raw = tl.load(S + r64[:, None] * nk + j[None, :], mask=valid, other=0.0)
        s = _mul_rn(raw, scale)  # then the add, as torch's two kernels
        s = s + tl.load(LOGSZ + kv_bh[:, None] * nk + j[None, :], mask=valid, other=0.0)
        sz = tl.load(KSZ + kv_bh[:, None] * nk + j[None, :], mask=valid, other=1)
        s = tl.where(sz == 0, float("-inf"), s)
        s = tl.where(j[None, :] < keep_first, float("inf"), s)
        s = tl.where(s == 0.0, 0.0, s)  # -0 as +0 (equal for topk)
        bits = s.to(tl.int32, bitcast=True)
        key = tl.where(bits < 0, bits ^ 0x7FFFFFFF, bits)  # signed int32 in float order
        key = tl.where(valid, key, -2147483648)
        n = tl.load(N + r64, mask=rmask, other=0)
        # the largest t with #(key >= t) >= n (the n-th largest key), bit by bit from the sign
        t = tl.where(tl.sum((key >= 0).to(tl.int32), axis=1) >= n, 0, -2147483648)
        for b in tl.static_range(30, -1, -1):
            cand = t + (1 << b)
            c = tl.sum((key >= cand[:, None]).to(tl.int32), axis=1)
            t = tl.where(c >= n, cand, t)
        gt = key > t[:, None]
        eq = (key == t[:, None]) & valid
        need = n - tl.sum(gt.to(tl.int32), axis=1)
        eqi = eq.to(tl.int32)
        take = gt | (eq & ((tl.cumsum(eqi, axis=1) - eqi) < need[:, None]))
        ti = take.to(tl.int32)
        pos = tl.cumsum(ti, axis=1) - ti
        base = IDX + r64[:, None] * max_n
        tl.store(base + pos, j[None, :] + tl.zeros([ROWS, BLOCK], dtype=tl.int32), mask=take)
        tl.store(base + j[None, :], tl.full([ROWS, BLOCK], -1, dtype=tl.int32),
                 mask=rmask[:, None] & (j[None, :] >= n[:, None]) & (j[None, :] < max_n))

    @triton.jit
    def _k_sub_gather_pad_kernel(
        K, K_SUB, Lk, H, Lsub, Lsub_pad, stride,
        skb, skl, skh,
        D: tl.constexpr, BL: tl.constexpr,
    ):
        """1-launch strided K[:, ::stride] -> contiguous [B, H, Lsub_pad, D] with 16-aligned zero-padding."""
        pid_l = tl.program_id(0)
        bh = tl.program_id(1).to(tl.int64)
        b = bh // H
        h = bh % H
        offs = pid_l * BL + tl.arange(0, BL)
        in_pad = offs < Lsub_pad
        in_src = offs < Lsub
        k_idx = (offs * stride).to(tl.int64)
        d = tl.arange(0, D)
        vals = tl.load(K + b * skb + h * skh + k_idx[:, None] * skl + d[None, :], mask=in_src[:, None], other=0.0)
        tl.store(K_SUB + bh * (Lsub_pad * D) + offs[:, None].to(tl.int64) * D + d[None, :], vals, mask=in_pad[:, None])

    @triton.jit
    def _bf16_row_quantile_radix_kernel(
        S_SUB, K_RANK_BH, THRESH,
        rows, nq, Lsub, stride_r,
        BLOCK: tl.constexpr, PER_ROW: tl.constexpr = False,
    ):
        """Exact per-row k_rank-th largest BF16 score via 2-pass 256-bin radix histogram."""
        r = tl.program_id(0).to(tl.int64)
        if r >= rows:
            return
        rank_idx = r if PER_ROW else (r // nq)
        k_rank = tl.maximum(1, tl.minimum(Lsub, tl.load(K_RANK_BH + rank_idx)))
        j = tl.arange(0, BLOCK)
        valid = j < Lsub
        vals = tl.load(S_SUB + r * stride_r + j, mask=valid, other=float("-inf"))
        bits = vals.to(tl.int16, bitcast=True).to(tl.int32)
        skey = tl.where(bits < 0, bits ^ 0x7FFF, bits)
        dkey = 65535 - (skey + 32768)
        h_hi = tl.histogram(dkey >> 8, 256, mask=valid)
        cum_hi = tl.cumsum(h_hi, axis=0)
        b = tl.arange(0, 256)
        b_hi = tl.minimum(tl.sum((cum_hi < k_rank).to(tl.int32), axis=0), 255)
        before_hi = tl.sum(tl.where(b < b_hi, h_hi, 0), axis=0)
        rem = k_rank - before_hi
        hit = valid & ((dkey >> 8) == b_hi)
        h_lo = tl.histogram(dkey & 0xFF, 256, mask=hit)
        cum_lo = tl.cumsum(h_lo, axis=0)
        b_lo = tl.minimum(tl.sum((cum_lo < rem).to(tl.int32), axis=0), 255)
        t = (65535 - ((b_hi << 8) | b_lo)) - 32768
        raw_bits = tl.where(t < 0, t ^ 0x7FFF, t).to(tl.int16)
        fval = raw_bits.to(tl.bfloat16, bitcast=True).to(tl.float32)
        tl.store(THRESH + r, fval)

    @triton.jit
    def _score_to_bitmask_splitk_kernel(
        QM, K, THRESH, BITS_U32, TOK_CNT, EXTRA_BIAS, PIN_BITS,
        Lk, H, nq, nk, n_words, pin_first_k, pin_nv_qblks, pin_nv_k, log_alpha,
        sqb, sqh, sqn, skb, skl, skh,
        D: tl.constexpr, BM: tl.constexpr, K_BLKS_PER_CTA: tl.constexpr,
        EMIT_BIAS: tl.constexpr, HAS_PIN_BITS: tl.constexpr, GQA: tl.constexpr = 1,
    ):
        """Split-K BM=64 BN=128 zero-materialization BF16 1-token selector emitting bitmask + residual-count bias."""
        pid_m = tl.program_id(0)
        pid_k = tl.program_id(1)
        bh = tl.program_id(2).to(tl.int64)
        b = bh // H
        h = bh % H
        kv_h = h // GQA

        q_ids = pid_m * BM + tl.arange(0, BM)
        q_valid = q_ids < nq
        rd = tl.arange(0, D)

        q_tile = tl.load(
            QM + b * sqb + h * sqh + q_ids[:, None].to(tl.int64) * sqn + rd[None, :],
            mask=q_valid[:, None], other=0.0,
        )
        thresh = tl.load(THRESH + bh * nq + q_ids, mask=q_valid, other=1e30)
        row_pin_k = tl.where(q_ids < pin_nv_qblks, pin_nv_k, pin_first_k)
        row_apply_pin_mask = (pin_nv_qblks < 0) | (q_ids < pin_nv_qblks)

        k_base = K + b * skb + kv_h * skh
        bits_base = BITS_U32 + (bh * nq + q_ids.to(tl.int64)) * n_words
        eb_base = EXTRA_BIAS + (bh * nq + q_ids.to(tl.int64)) * nk

        bit_pos = tl.arange(0, 32).to(tl.uint32)
        bit_mask = (1 << bit_pos)
        loc_cnt = tl.zeros([BM], dtype=tl.int32)

        blk0 = pid_k * K_BLKS_PER_CTA
        blk1 = tl.minimum(blk0 + K_BLKS_PER_CTA, nk)
        for blk in range(blk0, blk1):
            k_ids = blk * 128 + tl.arange(0, 128)
            k_valid = k_ids < Lk
            k_tile = tl.load(
                k_base + k_ids[:, None].to(tl.int64) * skl + rd[None, :],
                mask=k_valid[:, None], other=0.0,
            )
            s = tl.dot(q_tile, tl.trans(k_tile))
            mask = k_valid[None, :] & ((s >= thresh[:, None]) | (k_ids[None, :] < row_pin_k[:, None]))
            if HAS_PIN_BITS:
                w_idx_b = blk * 4 + (tl.arange(0, 128) // 32)
                pw = tl.load(PIN_BITS + w_idx_b, mask=w_idx_b < n_words, other=0).to(tl.uint32)
                pm_k = ((pw >> (tl.arange(0, 128) & 31).to(tl.uint32)) & 1) != 0
                mask = mask | (k_valid[None, :] & row_apply_pin_mask[:, None] & pm_k[None, :])
            taken = tl.sum(mask.to(tl.int32), axis=1)
            loc_cnt += taken
            m4 = tl.reshape(mask, [BM, 4, 32])
            words = tl.sum(tl.where(m4, bit_mask[None, None, :], 0), axis=2)
            w_idx = blk * 4 + tl.arange(0, 4)
            tl.store(
                bits_base[:, None] + w_idx[None, :], words,
                mask=q_valid[:, None] & (w_idx[None, :] < n_words),
            )
            if EMIT_BIAS:
                blk_sz = tl.minimum(128, Lk - blk * 128)
                rem = blk_sz - taken
                bias = tl.where(rem > 0, tl.log(rem.to(tl.float32)) + log_alpha, float("-inf"))
                tl.store(eb_base + blk, bias, mask=q_valid)

        tl.atomic_add(TOK_CNT + bh * nq + q_ids, loc_cnt, mask=q_valid)

    @triton.jit
    def _popcnt_u32(x):
        """Branchless SWAR 32-bit popcount returning int32."""
        x = x - ((x >> 1) & 0x55555555)
        x = (x & 0x33333333) + ((x >> 2) & 0x33333333)
        x = (x + (x >> 4)) & 0x0F0F0F0F
        return ((x * 0x01010101) >> 24).to(tl.int32)

    @triton.jit
    def _apply_valid_k_mask_kernel(
        BITS, RAW_CNT, VALID_BITS, VALID_BLK_SZ, EXTRA_BIAS,
        Lk, nk, n_words, log_alpha,
        EMIT_BIAS: tl.constexpr, BLOCK_B: tl.constexpr,
    ):
        """Clear invalid K bits in ``BITS``, update ``RAW_CNT``, and recompute exact ``EXTRA_BIAS`` for masked blocks."""
        row = tl.program_id(0).to(tl.int64)
        bits_base = BITS + row * n_words
        eb_base = EXTRA_BIAS + row * nk
        removed = tl.zeros((), dtype=tl.int32)
        for b0 in range(0, nk, BLOCK_B):
            blks = b0 + tl.arange(0, BLOCK_B)
            vb = blks < nk
            w_ids = blks[:, None] * 4 + tl.arange(0, 4)[None, :]
            vw = vb[:, None] & (w_ids < n_words)
            v_u32 = tl.load(VALID_BITS + w_ids, mask=vw, other=0).to(tl.uint32)
            o_u32 = tl.load(bits_base + w_ids, mask=vw, other=0).to(tl.uint32)
            n_u32 = o_u32 & v_u32
            cleared = o_u32 & (~v_u32)
            tl.store(bits_base + w_ids, n_u32, mask=vw & (cleared != 0))
            removed += tl.sum(_popcnt_u32(cleared))
            if EMIT_BIAS:
                v_bsz = tl.load(VALID_BLK_SZ + blks, mask=vb, other=0)
                raw_bsz = tl.minimum(128, Lk - blks * 128)
                has_masked = v_bsz < raw_bsz
                kept_blk = tl.sum(_popcnt_u32(n_u32), axis=1)
                rem = tl.maximum(0, v_bsz - kept_blk)
                bias = tl.where(rem > 0, tl.log(rem.to(tl.float32)) + log_alpha, float("-inf"))
                tl.store(eb_base + blks, bias, mask=vb & has_masked)
        if removed > 0:
            raw_cnt = tl.load(RAW_CNT + row)
            tl.store(RAW_CNT + row, tl.maximum(0, raw_cnt - removed))

    @triton.jit
    def _fixup_truncated_bias_kernel(
        RAW_CNT, TOK_IDX, EXTRA_BIAS, VALID_BLK_SZ,
        Lk, nk, max_tok, log_alpha,
        BLOCK_K: tl.constexpr, HAS_VALID_BLK_SZ: tl.constexpr, BIAS_BLOCK: tl.constexpr = 128,
    ):
        """Recompute exact block-(128|256) residual-count bias for rows truncated at ``max_tok`` (early-exit otherwise).

        Because ``unpack_rows`` keeps the first ``max_tok`` selected keys in ascending order, blocks ``< last_blk``
        (where ``last_blk = tok_idx[max_tok - 1] // BIAS_BLOCK``) were not truncated, block ``last_blk`` kept only its
        retained suffix inside ``tok_idx[max_tok - BIAS_BLOCK : max_tok]``, and all blocks ``> last_blk`` kept zero keys.
        """
        row = tl.program_id(0).to(tl.int64)
        raw_cnt = tl.load(RAW_CNT + row)
        if raw_cnt <= max_tok:
            return
        eb_base = EXTRA_BIAS + row * nk
        if max_tok <= 0:
            for b0 in range(0, nk, BLOCK_K):
                bk = b0 + tl.arange(0, BLOCK_K)
                vb = bk < nk
                if HAS_VALID_BLK_SZ:
                    bsz = tl.load(VALID_BLK_SZ + bk, mask=vb, other=0)
                else:
                    bsz = tl.minimum(BIAS_BLOCK, Lk - bk * BIAS_BLOCK)
                bias = tl.where(bsz > 0, tl.log(bsz.to(tl.float32)) + log_alpha, float("-inf"))
                tl.store(eb_base + bk, bias, mask=vb)
            return
        idx_base = TOK_IDX + row * max_tok
        last_k = tl.load(idx_base + (max_tok - 1))
        last_blk = last_k // BIAS_BLOCK
        lo_slot = max_tok - BIAS_BLOCK
        s = lo_slot + tl.arange(0, BIAS_BLOCK)
        m_s = s >= 0
        k_tail = tl.load(idx_base + s, mask=m_s, other=-1)
        kept_last = tl.sum((m_s & (k_tail >= last_blk * BIAS_BLOCK)).to(tl.int32), axis=0)
        if HAS_VALID_BLK_SZ:
            last_blk_sz = tl.load(VALID_BLK_SZ + last_blk)
        else:
            last_blk_sz = tl.minimum(BIAS_BLOCK, Lk - last_blk * BIAS_BLOCK)
        rem_last = tl.maximum(0, last_blk_sz - kept_last)
        bias_last = tl.where(rem_last > 0, tl.log(rem_last.to(tl.float32)) + log_alpha, float("-inf"))
        tl.store(eb_base + last_blk, bias_last)
        for b0 in range(last_blk + 1, nk, BLOCK_K):
            bk = b0 + tl.arange(0, BLOCK_K)
            vb = bk < nk
            if HAS_VALID_BLK_SZ:
                bsz = tl.load(VALID_BLK_SZ + bk, mask=vb, other=0)
            else:
                bsz = tl.minimum(BIAS_BLOCK, Lk - bk * BIAS_BLOCK)
            bias = tl.where(bsz > 0, tl.log(bsz.to(tl.float32)) + log_alpha, float("-inf"))
            tl.store(eb_base + bk, bias, mask=vb)

    @triton.jit
    def _enforce_pin_priority_kernel(
        BITS, RAW_CNT, PIN_BITS, VALID_BITS, VALID_BLK_SZ, EXTRA_BIAS,
        Lk, nq, nk, n_words, max_tok, pin_first_k, pin_nv_qblks, pin_nv_k, log_alpha,
        EMIT_BIAS: tl.constexpr, HAS_VALID_BITS: tl.constexpr,
    ):
        """Ensure pinned keys (``k < row_pin`` and ``PIN_BITS``) survive ``max_tok`` truncation ahead of unpinned hits.

        Early-exits in 1 scalar load for every untruncated row (``raw_cnt <= max_tok``), adding negligible overhead.
        When truncated, keeps pinned bits first (up to ``max_tok``) and fills remaining capacity with unpinned bits in
        ascending order, updating ``BITS``, ``RAW_CNT``, and ``EXTRA_BIAS`` in place.
        """
        row = tl.program_id(0).to(tl.int64)
        raw_cnt = tl.load(RAW_CNT + row)
        if raw_cnt <= max_tok:
            return
        qb = row % nq
        apply_pin = (pin_nv_qblks < 0) or (qb < pin_nv_qblks)
        if not apply_pin:
            return
        row_pin = tl.where(qb < pin_nv_qblks, pin_nv_k, pin_first_k)
        bits_base = BITS + row * n_words

        # Pass 1: count pinned bits in this row
        pin_cnt = tl.zeros((), dtype=tl.int32)
        for w in range(0, n_words):
            k0 = w * 32
            bit_idx = tl.arange(0, 32)
            k_ids = k0 + bit_idx
            valid = k_ids < Lk
            if HAS_VALID_BITS:
                vb_u32 = tl.load(VALID_BITS + w).to(tl.uint32)
                valid = valid & (((vb_u32 >> bit_idx.to(tl.uint32)) & 1) != 0)
            pb_u32 = tl.load(PIN_BITS + w).to(tl.uint32)
            p_bit = (((pb_u32 >> bit_idx.to(tl.uint32)) & 1) != 0) & valid
            p_bit = p_bit | (valid & (k_ids < row_pin))
            pin_cnt += tl.sum(p_bit.to(tl.int32), axis=0)

        nonpin_budget = tl.maximum(0, max_tok - pin_cnt)
        pin_budget = tl.maximum(0, max_tok)
        used_pin = tl.zeros((), dtype=tl.int32)
        used_nonpin = tl.zeros((), dtype=tl.int32)
        blk_sel = tl.zeros((), dtype=tl.int32)
        eb_base = EXTRA_BIAS + row * nk

        # Pass 2: rewrite bitmask word-by-word preserving pinned bits first, and update per-128-block bias
        for w in range(0, n_words):
            k0 = w * 32
            bit_idx = tl.arange(0, 32)
            k_ids = k0 + bit_idx
            valid = k_ids < Lk
            if HAS_VALID_BITS:
                vb_u32 = tl.load(VALID_BITS + w).to(tl.uint32)
                valid = valid & (((vb_u32 >> bit_idx.to(tl.uint32)) & 1) != 0)
            orig_u32 = tl.load(bits_base + w).to(tl.uint32)
            pb_u32 = tl.load(PIN_BITS + w).to(tl.uint32)
            orig_bit = (((orig_u32 >> bit_idx.to(tl.uint32)) & 1) != 0) & valid
            p_bit = ((((pb_u32 >> bit_idx.to(tl.uint32)) & 1) != 0) | (k_ids < row_pin)) & valid
            np_bit = orig_bit & (~p_bit)

            p_rank = tl.cumsum(p_bit.to(tl.int32), axis=0) + used_pin
            keep_p = p_bit & (p_rank <= pin_budget)
            used_pin += tl.sum(keep_p.to(tl.int32), axis=0)

            np_rank = tl.cumsum(np_bit.to(tl.int32), axis=0) + used_nonpin
            keep_np = np_bit & (np_rank <= nonpin_budget)
            used_nonpin += tl.sum(keep_np.to(tl.int32), axis=0)

            keep = keep_p | keep_np
            new_u32 = tl.sum(keep.to(tl.uint32) << bit_idx.to(tl.uint32), axis=0)
            tl.store(bits_base + w, new_u32)

            if EMIT_BIAS:
                blk_sel += tl.sum(keep.to(tl.int32), axis=0)
                if ((w & 3) == 3) or (w == n_words - 1):
                    blk = w >> 2
                    if HAS_VALID_BITS:
                        bsz = tl.load(VALID_BLK_SZ + blk)
                    else:
                        bsz = tl.minimum(128, Lk - blk * 128)
                    rem = tl.maximum(0, bsz - blk_sel)
                    bias = tl.where(rem > 0, tl.log(rem.to(tl.float32)) + log_alpha, float("-inf"))
                    tl.store(eb_base + blk, bias)
                    blk_sel = tl.zeros((), dtype=tl.int32)

        tl.store(RAW_CNT + row, used_pin + used_nonpin)


def bf16_quantile_threshold(scores: Tensor, ranks: Tensor, valid_length: int) -> Tensor:
    """Per-row kth largest score on a valid prefix, FP32 [B,H,nq], +inf for no keys.

    One 1-based rank per (batch, head) or per (batch, head, nq) query row. BF16 CUDA uses two radix passes.
    Row padding is excluded; ties yield a threshold, not a fixed-size selection.
    """
    B, H, nq, stride = scores.shape
    per_row = ranks.ndim == 3 and tuple(ranks.shape) == (B, H, nq)
    if not 0 <= valid_length <= stride or (not per_row and ranks.numel() != B * H):
        raise Refused("invalid score prefix or number of per-head/per-row ranks")
    rows = B * H * nq
    if not rows or not valid_length:
        return scores.new_full((B, H, nq), float('inf'), dtype=torch.float32)
    ranks_flat = ranks.to(device=scores.device, dtype=torch.int32).reshape(-1).contiguous()
    if _gpu(scores) and scores.dtype == torch.bfloat16:
        out = torch.empty((B, H, nq), dtype=torch.float32, device=scores.device)
        _bf16_row_quantile_radix_kernel[(rows,)](
            scores.contiguous(), ranks_flat, out, rows, nq, valid_length, stride,
            BLOCK=triton.next_power_of_2(valid_length), PER_ROW=per_row, num_warps=4,
        )
        return out
    out = scores.new_empty((B, H, nq), dtype=torch.float32)
    if per_row:
        sc_sorted = scores[..., :valid_length].float().sort(dim=-1, descending=True).values
        r_idx = (ranks.to(device=scores.device, dtype=torch.long).clamp(1, valid_length) - 1).unsqueeze(-1)
        out.copy_(torch.gather(sc_sorted, -1, r_idx).squeeze(-1))
        return out
    for bh, rank in enumerate(ranks_flat.tolist()):
        b, h = divmod(bh, H)
        k = max(1, min(valid_length, rank))
        out[b, h] = scores[b, h, :, :valid_length].float().kthvalue(valid_length - k + 1, dim=-1).values
    return out


def _pack_pin_mask_u32(pin_k_mask: Tensor, Lk: int, n_words: int, device: torch.device) -> Tensor:
    """Pack a 1D bool mask ``[Lk]`` into ``uint32 [n_words]`` with all bits ``>= Lk`` guaranteed 0."""
    if pin_k_mask.ndim != 1 or pin_k_mask.shape[0] != Lk:
        raise Refused(f"select_tokens_bitmask: pin_k_mask shape {tuple(pin_k_mask.shape)} != ({Lk},)")
    m = pin_k_mask.to(device=device, dtype=torch.bool)
    pad = n_words * 32 - Lk
    if pad > 0:
        m = torch.cat([m, torch.zeros((pad,), dtype=torch.bool, device=device)], dim=0)
    m32 = m.view(n_words, 32).to(torch.int64)
    shifts = torch.arange(32, device=device, dtype=torch.int64).view(1, 32)
    packed = (m32 << shifts).sum(dim=-1)
    return packed.to(torch.uint32).contiguous()


def _select_tokens_bitmask_ref(
    q_mean: Tensor,
    k: Tensor,
    density: float | Tensor,
    *,
    pin_first_k: int = 16,
    pin_nv_qblks: int = 0,
    pin_nv_k: int = 0,
    pin_k_mask: Tensor | None = None,
    valid_k_mask: Tensor | None = None,
    thresh: Tensor | None = None,
    max_tok: int | None = None,
    max_tok_mult: float = 1.6,
    emit_bias: bool = True,
    alpha: float = 1.0,
) -> tuple[Selection, Tensor | None]:
    """Exact PyTorch reference for 3-pass BF16 1-token threshold selection + block-128 residual-count bias."""
    if q_mean.ndim != 4 or k.ndim != 4 or q_mean.shape[0] != k.shape[0] or q_mean.shape[3] != k.shape[3]:
        raise Refused(f"select_tokens_bitmask: incompatible q_mean={tuple(q_mean.shape)}, k={tuple(k.shape)}")
    tile_n = 128
    B, Lk, Hk, D = k.shape
    H, nq = q_mean.shape[1], q_mean.shape[2]
    gqa = _gqa_ratio(H, Hk, "select_tokens_bitmask")
    dev = k.device
    if isinstance(density, Tensor):
        d_bh = density.float().to(dev).reshape(1, H).expand(B, H)
    else:
        d_bh = torch.full((B, H), float(density), dtype=torch.float32, device=dev)
    d_max = float(d_bh.max().item())

    k_hm = k.permute(0, 2, 1, 3)  # [B, Hk, Lk, D]
    score_dt = k.dtype if k.dtype in (torch.bfloat16, torch.float16) else torch.bfloat16
    qm_s = q_mean.to(score_dt)

    if Lk == 0:
        tok_idx = torch.full((B, H, nq, 0), -1, dtype=torch.int32, device=dev)
        emitted = torch.zeros((B, H, nq), dtype=torch.int32, device=dev)
        extra_bias = torch.empty((B, H, nq, 0), dtype=torch.float32, device=dev) if emit_bias else None
        return Selection(idx=tok_idx, count=emitted, unit="token"), extra_bias

    valid_m_1d: Tensor | None = None
    if valid_k_mask is not None:
        if valid_k_mask.ndim != 1 or valid_k_mask.shape[0] != Lk:
            raise Refused(f"select_tokens_bitmask: valid_k_mask shape {tuple(valid_k_mask.shape)} != ({Lk},)")
        valid_m_1d = valid_k_mask.to(device=dev, dtype=torch.bool)

    if thresh is None:
        stride = max(1, (Lk + 4095) // 4096)
        k_sub = k_hm[:, :, ::stride, :].contiguous()
        Lsub = k_sub.shape[2]
        if gqa == 1:
            s_sub = torch.matmul(qm_s.float(), k_sub.to(score_dt).float().transpose(-1, -2)).to(torch.bfloat16)
        else:
            s_sub = torch.matmul(
                qm_s.float().reshape(B, Hk, gqa * nq, D),
                k_sub.to(score_dt).float().transpose(-1, -2),
            ).reshape(B, H, nq, Lsub).to(torch.bfloat16)
        n_valid_sub = Lsub
        if valid_m_1d is not None:
            v_sub = valid_m_1d[::stride]
            if not bool(v_sub.all()):
                s_sub = s_sub.masked_fill(~v_sub.view(1, 1, 1, Lsub), float("-inf"))
                n_valid_sub = max(1, int(v_sub.sum().item()))
        n_valid_k = int(valid_m_1d.sum().item()) if valid_m_1d is not None else Lk
        thresh_t = torch.empty((B, H, nq), dtype=torch.float32, device=dev)
        for b in range(B):
            for h in range(H):
                d_val = float(d_bh[b, h].item())
                if d_val >= 1.0:
                    thresh_t[b, h] = float("-inf")
                else:
                    eff_d = max(1.0 / max(n_valid_sub, 1), d_val - pin_first_k / max(n_valid_k, 1))
                    k_rank = max(1, min(n_valid_sub, int(round(eff_d * n_valid_sub))))
                    thresh_t[b, h] = torch.kthvalue(s_sub[b, h].float(), Lsub - k_rank + 1, dim=-1).values
    else:
        if thresh.shape != (B, H, nq):
            raise Refused(f"select_tokens_bitmask: thresh shape {tuple(thresh.shape)} != {(B, H, nq)}")
        thresh_t = thresh.to(device=dev, dtype=torch.float32).contiguous()

    eff_max_tok = (
        max(0, min(Lk, int(max_tok)))
        if max_tok is not None
        else min(Lk, max(pin_first_k + 128, pin_nv_k + 128, int(round(d_max * Lk * max_tok_mult)) + 256))
    )
    if gqa == 1:
        s_full = torch.matmul(qm_s.float(), k_hm.to(score_dt).float().transpose(-1, -2))
    else:
        s_full = torch.matmul(
            qm_s.float().reshape(B, Hk, gqa * nq, D),
            k_hm.to(score_dt).float().transpose(-1, -2),
        ).reshape(B, H, nq, Lk)
    q_ids = torch.arange(nq, device=dev)
    row_pin = torch.where(q_ids < pin_nv_qblks, pin_nv_k, pin_first_k).view(1, 1, nq, 1)
    k_ids = torch.arange(Lk, device=dev).view(1, 1, 1, Lk)
    pin_mask_full = k_ids < row_pin
    if pin_k_mask is not None:
        if pin_k_mask.ndim != 1 or pin_k_mask.shape[0] != Lk:
            raise Refused(f"select_tokens_bitmask: pin_k_mask shape {tuple(pin_k_mask.shape)} != ({Lk},)")
        pm = pin_k_mask.to(device=dev, dtype=torch.bool).view(1, 1, 1, Lk)
        apply_q = ((pin_nv_qblks < 0) | (q_ids < pin_nv_qblks)).view(1, 1, nq, 1)
        pin_mask_full = pin_mask_full | (apply_q & pm)
    if valid_m_1d is not None:
        pin_mask_full = pin_mask_full & valid_m_1d.view(1, 1, 1, Lk)
    raw_mask = (s_full >= thresh_t.unsqueeze(-1)) | pin_mask_full
    if valid_m_1d is not None:
        raw_mask = raw_mask & valid_m_1d.view(1, 1, 1, Lk)

    nk = (Lk + tile_n - 1) // tile_n
    # Preserve pinned keys ahead of unpinned hits under max_tok truncation (matches GPU _enforce_pin_priority_kernel)
    pin_rank = pin_mask_full.cumsum(dim=-1, dtype=torch.int32)
    keep_pin = pin_mask_full & (pin_rank <= eff_max_tok)
    pin_kept = keep_pin.sum(dim=-1, keepdim=True, dtype=torch.int32)
    nonpin_mask = raw_mask & (~pin_mask_full)
    nonpin_rank = nonpin_mask.cumsum(dim=-1, dtype=torch.int32)
    keep_nonpin = nonpin_mask & (nonpin_rank <= (eff_max_tok - pin_kept))
    mask = keep_pin | keep_nonpin
    emitted = mask.sum(dim=-1, dtype=torch.int32)

    tok_idx = torch.full((B, H, nq, eff_max_tok), -1, dtype=torch.int32, device=dev)
    for b in range(B):
        for h in range(H):
            for qb in range(nq):
                ids = torch.nonzero(mask[b, h, qb], as_tuple=False).flatten().to(torch.int32)
                tok_idx[b, h, qb, :ids.numel()] = ids

    extra_bias = None
    if emit_bias:
        pad = nk * tile_n - Lk
        m_pad = torch.cat([mask, torch.zeros((B, H, nq, pad), dtype=torch.bool, device=dev)], dim=-1) if pad else mask
        sel_blk = m_pad.view(B, H, nq, nk, tile_n).sum(dim=-1).float()
        if valid_m_1d is not None:
            vm_pad = torch.cat([valid_m_1d, torch.zeros((pad,), dtype=torch.bool, device=dev)], dim=0) if pad else valid_m_1d
            blk_sz = vm_pad.view(nk, tile_n).sum(dim=-1).float().view(1, 1, 1, nk)
        else:
            blk_sz = fixed_side(Lk, tile_n, dev).sizes(B, H).float().unsqueeze(2)
        rem = (blk_sz - sel_blk).clamp_min(0.0)
        log_alpha = math.log(float(alpha))
        extra_bias = torch.where(rem > 0.5, rem.log() + log_alpha, float("-inf"))

    return Selection(idx=tok_idx, count=emitted, unit="token"), extra_bias


def select_tokens_bitmask(
    q_mean: Tensor,
    k: Tensor,
    density: float | Tensor,
    *,
    pin_first_k: int = 16,
    pin_nv_qblks: int = 0,
    pin_nv_k: int = 0,
    pin_k_mask: Tensor | None = None,
    valid_k_mask: Tensor | None = None,
    thresh: Tensor | None = None,
    max_tok: int | None = None,
    max_tok_mult: float = 1.5,
    emit_bias: bool = True,
    alpha: float = 1.0,
) -> tuple[Selection, Tensor | None]:
    """Split-K zero-materialization BF16 1-token discrete selector + exact residual-count block-128 bias.

    Supports native GQA where ``k`` has shape ``[B, Lk, H_k, D]`` and ``q_mean`` has ``[B, H_q, nq, D]`` with ``H_k``
    dividing ``H_q`` (zero K expansion). When ``thresh`` (fp32 ``[B, H_q, nq]``) is supplied, skips internal strided
    quantile estimation and applies ``thresh`` directly (supporting global cross-shard or per-head thresholds). When
    ``pin_k_mask`` (bool ``[Lk]``) is supplied, pins those non-contiguous key positions for Q-blocks ``qb <
    pin_nv_qblks`` (or all Q-blocks when ``pin_nv_qblks < 0``). When ``valid_k_mask`` (bool ``[Lk]``) is supplied,
    masked-out (``False``) key slots are never selected and excluded from block-128 residual counts.
    """
    if q_mean.ndim != 4 or k.ndim != 4 or q_mean.shape[0] != k.shape[0] or q_mean.shape[3] != k.shape[3]:
        raise Refused(f"select_tokens_bitmask: incompatible q_mean={tuple(q_mean.shape)}, k={tuple(k.shape)}")
    B, Lk, Hk, D = k.shape
    H, nq = q_mean.shape[1], q_mean.shape[2]
    gqa = _gqa_ratio(H, Hk, "select_tokens_bitmask")

    if not _gpu(k) or k.stride(-1) != 1 or (D & (D - 1)) or Lk == 0:
        return _select_tokens_bitmask_ref(
            q_mean, k, density,
            pin_first_k=pin_first_k, pin_nv_qblks=pin_nv_qblks, pin_nv_k=pin_nv_k,
            pin_k_mask=pin_k_mask, valid_k_mask=valid_k_mask, thresh=thresh, max_tok=max_tok,
            max_tok_mult=max_tok_mult, emit_bias=emit_bias, alpha=alpha,
        )

    tile_n = 128
    dev = k.device
    qm_bf16 = q_mean.to(k.dtype).contiguous()
    rows = B * H * nq

    if thresh is not None:
        if thresh.shape != (B, H, nq):
            raise Refused(f"select_tokens_bitmask: thresh shape {tuple(thresh.shape)} != {(B, H, nq)}")
        thresh_t = thresh.to(device=dev, dtype=torch.float32).contiguous()
        d_max = float(density.detach().float().max().item()) if isinstance(density, Tensor) else float(density)
    else:
        stride = max(1, (Lk + 4095) // 4096)
        Lsub = (Lk + stride - 1) // stride
        Lsub_pad = ((Lsub + 15) // 16) * 16
        k_sub = torch.empty((B, Hk, Lsub_pad, D), dtype=k.dtype, device=dev)
        if Lsub > 0:
            _k_sub_gather_pad_kernel[(triton.cdiv(Lsub_pad, 64), B * Hk)](
                k, k_sub, Lk, Hk, Lsub, Lsub_pad, stride, *k.stride()[:3], D=D, BL=64, num_warps=4,
            )
        if gqa == 1:
            s_sub = torch.matmul(qm_bf16, k_sub.transpose(-1, -2))
        else:
            s_sub = torch.matmul(
                qm_bf16.reshape(B, Hk, gqa * nq, D), k_sub.transpose(-1, -2),
            ).reshape(B, H, nq, Lsub_pad)
        if s_sub.dtype != torch.bfloat16:
            s_sub = s_sub.to(torch.bfloat16)
        n_valid_sub = Lsub
        n_valid_k = max(Lk, 1)
        if valid_k_mask is not None and Lsub > 0:
            if valid_k_mask.ndim != 1 or valid_k_mask.shape[0] != Lk:
                raise Refused(f"select_tokens_bitmask: valid_k_mask shape {tuple(valid_k_mask.shape)} != ({Lk},)")
            vm_bool = valid_k_mask.to(device=dev, dtype=torch.bool)
            v_sub = vm_bool[::stride]
            s_sub[:, :, :, :Lsub].masked_fill_(~v_sub.view(1, 1, 1, Lsub), float("-inf"))
            n_valid_sub = max(1, int(v_sub.sum().item()))
            n_valid_k = max(1, int(vm_bool.sum().item()))
        s_sub = s_sub.contiguous()

        if isinstance(density, Tensor):
            d_cpu = density.detach().float().cpu().reshape(1, H).expand(B, H)
            d_max = float(d_cpu.max().item())
            eff_d = torch.where(d_cpu >= 1.0, torch.ones_like(d_cpu), (d_cpu - pin_first_k / n_valid_k).clamp_min(1.0 / max(n_valid_sub, 1)))
            k_rank_bh = (eff_d * n_valid_sub).round().clamp(1, n_valid_sub).to(torch.int32).reshape(B * H).to(dev, non_blocking=True)
        else:
            d_max = float(density)
            eff_d = 1.0 if d_max >= 1.0 else max(1.0 / max(n_valid_sub, 1), d_max - pin_first_k / n_valid_k)
            k_rank_val = max(1, min(n_valid_sub, int(round(eff_d * n_valid_sub))))
            k_rank_bh = torch.full((B * H,), k_rank_val, dtype=torch.int32, device=dev)

        if rows > 0 and Lsub > 0:
            thresh_t = bf16_quantile_threshold(s_sub, k_rank_bh, Lsub)
            if isinstance(density, Tensor):
                full_h = (density.detach().float().to(dev).reshape(1, H) >= 1.0).unsqueeze(-1)
                if bool(full_h.any()):
                    thresh_t = torch.where(full_h, torch.full_like(thresh_t, float("-inf")), thresh_t)
            elif d_max >= 1.0:
                thresh_t.fill_(float("-inf"))
        else:
            thresh_t = torch.full((B, H, nq), float("inf"), dtype=torch.float32, device=dev)

    nk = (Lk + tile_n - 1) // tile_n
    n_words = (Lk + 31) // 32
    eff_max_tok = (
        max(0, min(Lk, int(max_tok)))
        if max_tok is not None
        else min(Lk, max(pin_first_k + 128, pin_nv_k + 128, int(round(d_max * Lk * max_tok_mult)) + 256))
    )
    bits = torch.empty((B, H, nq, n_words), dtype=torch.uint32, device=dev)
    tok_cnt = torch.zeros((B, H, nq), dtype=torch.int32, device=dev)
    extra_bias = (
        torch.empty((B, H, nq, nk), dtype=torch.float32, device=dev)
        if emit_bias else torch.empty((1,), dtype=torch.float32, device=dev)
    )
    valid_bits_u32: Tensor | None = None
    valid_blk_sz: Tensor | None = None
    if valid_k_mask is not None and Lk > 0:
        if valid_k_mask.ndim != 1 or valid_k_mask.shape[0] != Lk:
            raise Refused(f"select_tokens_bitmask: valid_k_mask shape {tuple(valid_k_mask.shape)} != ({Lk},)")
        vm = valid_k_mask.to(device=dev, dtype=torch.bool)
        valid_bits_u32 = _pack_pin_mask_u32(vm, Lk, n_words, dev)
        pad_b = nk * tile_n - Lk
        vm_pad = torch.cat([vm, torch.zeros((pad_b,), dtype=torch.bool, device=dev)], dim=0) if pad_b else vm
        valid_blk_sz = vm_pad.view(nk, tile_n).sum(dim=-1, dtype=torch.int32).contiguous()

    pin_bits_u32 = _pack_pin_mask_u32(pin_k_mask, Lk, n_words, dev) if (pin_k_mask is not None and Lk > 0) else None
    if pin_bits_u32 is not None and valid_bits_u32 is not None:
        pin_bits_u32 = (pin_bits_u32.view(torch.int32) & valid_bits_u32.view(torch.int32)).view(torch.uint32).contiguous()

    log_alpha = math.log(float(alpha))
    sm90_score = _get_sm90_score(dev)
    can_sm90 = (
        gqa == 1
        and bool(sm90_score)
        and D == 128
        and k.dtype in (torch.bfloat16, torch.float16)
        and Lk > 0 and nq > 0
        and (qm_bf16.data_ptr() & 15) == 0
        and (k.data_ptr() & 15) == 0
        and ((qm_bf16.stride(0) * qm_bf16.element_size()) & 15) == 0
        and ((qm_bf16.stride(1) * qm_bf16.element_size()) & 15) == 0
        and ((qm_bf16.stride(2) * qm_bf16.element_size()) & 15) == 0
        and ((k.stride(0) * k.element_size()) & 15) == 0
        and ((k.stride(1) * k.element_size()) & 15) == 0
        and ((k.stride(2) * k.element_size()) & 15) == 0
    )
    if can_sm90:
        sm90_score(
            qm_bf16, k, thresh_t, bits, tok_cnt, extra_bias,
            pin_first_k=pin_first_k, pin_nv_qblks=pin_nv_qblks, pin_nv_k=pin_nv_k,
            log_alpha=log_alpha, emit_bias=emit_bias, pin_bits_u32=pin_bits_u32,
        )
    else:
        bm = 64
        k_blks_per_cta = 64
        pb_arg = pin_bits_u32 if pin_bits_u32 is not None else torch.empty((1,), dtype=torch.uint32, device=dev)
        _score_to_bitmask_splitk_kernel[(triton.cdiv(nq, bm), triton.cdiv(nk, k_blks_per_cta), B * H)](
            qm_bf16, k, thresh_t, bits, tok_cnt, extra_bias, pb_arg,
            Lk, H, nq, nk, n_words, pin_first_k, pin_nv_qblks, pin_nv_k, log_alpha,
            *qm_bf16.stride()[:3], *k.stride()[:3],
            D=D, BM=bm, K_BLKS_PER_CTA=k_blks_per_cta, EMIT_BIAS=emit_bias,
            HAS_PIN_BITS=pin_bits_u32 is not None, GQA=gqa,
            num_warps=4, num_stages=3,
        )
    if valid_bits_u32 is not None and valid_blk_sz is not None and rows > 0:
        _apply_valid_k_mask_kernel[(rows,)](
            bits, tok_cnt, valid_bits_u32, valid_blk_sz, extra_bias,
            Lk, nk, n_words, log_alpha,
            EMIT_BIAS=emit_bias, BLOCK_B=64, num_warps=4,
        )
    if pin_bits_u32 is not None and rows > 0:
        vb_arg = valid_bits_u32 if valid_bits_u32 is not None else pin_bits_u32
        vbsz_arg = valid_blk_sz if valid_blk_sz is not None else tok_cnt
        _enforce_pin_priority_kernel[(rows,)](
            bits, tok_cnt, pin_bits_u32, vb_arg, vbsz_arg, extra_bias,
            Lk, nq, nk, n_words, eff_max_tok, pin_first_k, pin_nv_qblks, pin_nv_k, log_alpha,
            EMIT_BIAS=emit_bias, HAS_VALID_BITS=valid_bits_u32 is not None, num_warps=4,
        )
    tok_cnt_clamped = tok_cnt.clamp_max(eff_max_tok)
    bits_u8 = bits.view(torch.uint8).reshape(rows, n_words * 4)
    tok_idx = unpack_rows(bits_u8, tok_cnt_clamped.reshape(rows), eff_max_tok).view(B, H, nq, eff_max_tok)
    if emit_bias and rows > 0:
        vbsz_arg = valid_blk_sz if valid_blk_sz is not None else tok_cnt
        _fixup_truncated_bias_kernel[(rows,)](
            tok_cnt, tok_idx, extra_bias, vbsz_arg,
            Lk, nk, eff_max_tok, log_alpha,
            BLOCK_K=128, HAS_VALID_BLK_SZ=valid_blk_sz is not None, num_warps=4,
        )
    return Selection(idx=tok_idx, count=tok_cnt_clamped, unit="token"), (extra_bias if emit_bias else None)


__all__ = [
    "bf16_quantile_threshold",
    "density", "fp8_dot_scores", "fp8_row_quant", "keys_of", "per_head_adaptive_select", "pooled_topk",
    "select_tokens_bitmask",
]
