"""SM103 BF16 Multi-Head MoE: zero-sort bucketing, fused 3-slice FP32 router, and strided scatter/gather.

Drop-in module for SandAI MAGI-2 (`inference.model.magi2`):
    from . import neon
    neon.install(m)

Composes cleanly with `overlap.py`, `attn.py`, `mhc.py`, `norms.py`, and `bench.py`
(patches only `MultiHeadMoE._route` and `MultiHeadMoE._experts` so `MoELayer.forward`
and module-level globals remain untouched).

Environment toggles (all optional):
    NEON_MOE_ROUTER=1          "1" (default): lossless 23-bit 3-slice BF16 TC fused router + inline block hist
                               "sgemm": exact FP32 bmm + fused sigmoid/bias/top8/norm/hist kernel
                               "0": keep upstream eager router (still uses zero-sort bucketing in _experts)
    NEON_MOE_CHUNK_HEADS=0     "0" (default): combined lH*E grouped_mm for max SM occupancy
                               "1": loop over local heads to halve gate/hidden peak VRAM (~3.5 GB saved at 32K)
"""

from __future__ import annotations

import os
import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from torch.nn.functional import grouped_mm


# ---------------------------------------------------------------------------
# 1. Fused Lossless 23-bit 3-Slice BF16 TC Router + Exact FP32 Top-8 + Block Hist
# ---------------------------------------------------------------------------


def _get_router_3slice_weights(mod):
    """Cache lossless 3-slice BF16 decomposition (w = w0 + w1 + w2) of frozen FP32 router weights."""
    w = mod.router.weight
    key = (w.data_ptr(), w._version, mod.head_start, mod.local_heads, mod.num_experts)
    cached = getattr(mod, "_neon_3slice_cache", None)
    if cached is not None and cached[0] == key:
        return cached[1]
    lH, E, D = mod.local_heads, mod.num_experts, mod.d_head
    rows = slice(mod.head_start * E, (mod.head_start + lH) * E)
    gate = w[rows].view(lH, E, D).float()
    w0 = gate.to(torch.bfloat16)
    r1 = gate - w0.float()
    w1 = r1.to(torch.bfloat16)
    r2 = r1 - w1.float()
    w2 = r2.to(torch.bfloat16)
    # Store transposed [lH, D, E] contiguous for coalesced [BK, E] loads inside tl.dot
    w0_t = w0.transpose(1, 2).contiguous()
    w1_t = w1.transpose(1, 2).contiguous()
    w2_t = w2.transpose(1, 2).contiguous()
    bias = mod.router.expert_bias[rows].view(lH, E).float().contiguous()
    val = (w0_t, w1_t, w2_t, bias)
    mod._neon_3slice_cache = (key, val)
    return val


@triton.jit
def _route_3slice_top8_hist_kernel(
    X,
    W0,
    W1,
    W2,
    Bias,
    Probs,
    Ids,
    BlockHist,
    S,
    NB,
    stride_xs,
    stride_xh,
    route_scale,
    D: tl.constexpr,
    E: tl.constexpr,
    E_PAD: tl.constexpr,
    K: tl.constexpr,
    K_PAD: tl.constexpr,
    BM: tl.constexpr,
    BK: tl.constexpr,
    BLOCK_S: tl.constexpr,
):
    pid_m = tl.program_id(0)
    h = tl.program_id(1)

    s_offs = pid_m * BM + tl.arange(0, BM)
    s_ok = s_offs < S
    e_offs = tl.arange(0, E_PAD)
    e_ok = e_offs < E

    acc0 = tl.zeros((BM, E_PAD), dtype=tl.float32)
    acc1 = tl.zeros((BM, E_PAD), dtype=tl.float32)
    acc2 = tl.zeros((BM, E_PAD), dtype=tl.float32)

    w_h_base = h.to(tl.int64) * (D * E)
    x_h_base = h.to(tl.int64) * stride_xh

    for k0 in range(0, D, BK):
        k_offs = k0 + tl.arange(0, BK)
        k_ok = k_offs < D
        x_ptrs = X + s_offs[:, None].to(tl.int64) * stride_xs + x_h_base + k_offs[None, :]
        x_tile = tl.load(x_ptrs, mask=s_ok[:, None] & k_ok[None, :], other=0.0).to(tl.bfloat16)

        w_ptrs = w_h_base + k_offs[:, None].to(tl.int64) * E + e_offs[None, :]
        w_mask = k_ok[:, None] & e_ok[None, :]
        w0_tile = tl.load(W0 + w_ptrs, mask=w_mask, other=0.0)
        w1_tile = tl.load(W1 + w_ptrs, mask=w_mask, other=0.0)
        w2_tile = tl.load(W2 + w_ptrs, mask=w_mask, other=0.0)

        acc0 = tl.dot(x_tile, w0_tile, acc0, out_dtype=tl.float32)
        acc1 = tl.dot(x_tile, w1_tile, acc1, out_dtype=tl.float32)
        acc2 = tl.dot(x_tile, w2_tile, acc2, out_dtype=tl.float32)

    logits = (acc0 + acc1) + acc2
    scores = tl.sigmoid(logits)
    bias = tl.load(Bias + h.to(tl.int64) * E + e_offs, mask=e_ok, other=0.0)
    biased = tl.where(e_ok[None, :], scores + bias[None, :], -3.4028235e38)

    # Exact deterministic Top-K in registers (low-index tie-breaking matching torch.topk)
    k_offs = tl.arange(0, K_PAD)
    topk_ids = tl.zeros((BM, K_PAD), dtype=tl.int32)
    topk_p = tl.zeros((BM, K_PAD), dtype=tl.float32)
    for kk in tl.static_range(K):
        idx = tl.argmax(biased, axis=1)
        is_win = e_offs[None, :] == idx[:, None]
        p_k = tl.sum(tl.where(is_win, scores, 0.0), axis=1)
        biased = tl.where(is_win, -3.4028235e38, biased)
        km = (k_offs == kk)[None, :]
        topk_ids = tl.where(km, idx[:, None], topk_ids)
        topk_p = tl.where(km, p_k[:, None], topk_p)

    denom = tl.maximum(tl.sum(topk_p, axis=1), 1e-12)
    topk_p = (topk_p / denom[:, None]) * route_scale

    out_mask = s_ok[:, None] & (k_offs < K)[None, :]
    out_ptrs = (h.to(tl.int64) * S + s_offs[:, None].to(tl.int64)) * K + k_offs[None, :]
    tl.store(Ids + out_ptrs, topk_ids, mask=out_mask)
    tl.store(Probs + out_ptrs, topk_p, mask=out_mask)

    # Inline Pass-1 block histogram: BM=16 divides BLOCK_S=64 so all BM rows share one hist_blk
    hist_blk = (pid_m * BM) // BLOCK_S
    flat_ids = tl.reshape(topk_ids, (BM * K_PAD,))
    flat_mask = tl.reshape(out_mask, (BM * K_PAD,))
    ones = tl.full((BM * K_PAD,), 1, dtype=tl.int32)
    tl.atomic_add(BlockHist + (h.to(tl.int64) * NB + hist_blk) * E + flat_ids, ones, mask=flat_mask)


@triton.jit
def _post_route_top8_hist_kernel(
    Logits,
    Bias,
    Probs,
    Ids,
    BlockHist,
    S,
    NB,
    route_scale,
    E: tl.constexpr,
    E_PAD: tl.constexpr,
    K: tl.constexpr,
    K_PAD: tl.constexpr,
    BM: tl.constexpr,
    BLOCK_S: tl.constexpr,
):
    """Fused sigmoid + bias + exact FP32 Top-K + L1 norm + inline block histogram over precomputed FP32 logits."""
    pid_m = tl.program_id(0)
    h = tl.program_id(1)

    s_offs = pid_m * BM + tl.arange(0, BM)
    s_ok = s_offs < S
    e_offs = tl.arange(0, E_PAD)
    e_ok = e_offs < E

    row_ptrs = (h.to(tl.int64) * S + s_offs[:, None].to(tl.int64)) * E + e_offs[None, :]
    logits = tl.load(Logits + row_ptrs, mask=s_ok[:, None] & e_ok[None, :], other=0.0).to(tl.float32)
    scores = tl.sigmoid(logits)
    bias = tl.load(Bias + h.to(tl.int64) * E + e_offs, mask=e_ok, other=0.0)
    biased = tl.where(e_ok[None, :], scores + bias[None, :], -3.4028235e38)

    k_offs = tl.arange(0, K_PAD)
    topk_ids = tl.zeros((BM, K_PAD), dtype=tl.int32)
    topk_p = tl.zeros((BM, K_PAD), dtype=tl.float32)
    for kk in tl.static_range(K):
        idx = tl.argmax(biased, axis=1)
        is_win = e_offs[None, :] == idx[:, None]
        p_k = tl.sum(tl.where(is_win, scores, 0.0), axis=1)
        biased = tl.where(is_win, -3.4028235e38, biased)
        km = (k_offs == kk)[None, :]
        topk_ids = tl.where(km, idx[:, None], topk_ids)
        topk_p = tl.where(km, p_k[:, None], topk_p)

    denom = tl.maximum(tl.sum(topk_p, axis=1), 1e-12)
    topk_p = (topk_p / denom[:, None]) * route_scale

    out_mask = s_ok[:, None] & (k_offs < K)[None, :]
    out_ptrs = (h.to(tl.int64) * S + s_offs[:, None].to(tl.int64)) * K + k_offs[None, :]
    tl.store(Ids + out_ptrs, topk_ids, mask=out_mask)
    tl.store(Probs + out_ptrs, topk_p, mask=out_mask)

    hist_blk = (pid_m * BM) // BLOCK_S
    flat_ids = tl.reshape(topk_ids, (BM * K_PAD,))
    flat_mask = tl.reshape(out_mask, (BM * K_PAD,))
    ones = tl.full((BM * K_PAD,), 1, dtype=tl.int32)
    tl.atomic_add(BlockHist + (h.to(tl.int64) * NB + hist_blk) * E + flat_ids, ones, mask=flat_mask)


def route(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused FP32 sigmoid + bias + exact top-k router with inline Pass-1 block histogram."""
    mode = os.environ.get("NEON_MOE_ROUTER", "1")
    S, lH, D = x.shape
    E, K = self.num_experts, self.top_k

    if mode == "0" or not x.is_cuda or E > 512 or K > 16 or x.stride(-1) != 1:
        rows = slice(self.head_start * E, (self.head_start + lH) * E)
        gate = self.router.weight[rows].view(lH, E, D).float()
        scores = torch.sigmoid(torch.einsum("shd,hed->hse", x.float(), gate))
        biased = scores + self.router.expert_bias[rows].view(lH, 1, E)
        ids = biased.topk(K, dim=-1).indices
        probs = F.normalize(scores.gather(-1, ids), p=1, dim=-1, eps=1e-12) * self.route_scale
        return probs, ids

    BLOCK_S = 64
    BM = 16
    NB = triton.cdiv(S, BLOCK_S)
    E_PAD = triton.next_power_of_2(E)
    K_PAD = triton.next_power_of_2(K)

    probs = torch.empty((lH, S, K), device=x.device, dtype=torch.float32)
    ids = torch.empty((lH, S, K), device=x.device, dtype=torch.int32)
    block_hist = torch.zeros((lH, NB, E), device=x.device, dtype=torch.int32)

    if mode == "1" and x.dtype == torch.bfloat16 and (D % 16 == 0):
        w0_t, w1_t, w2_t, bias = _get_router_3slice_weights(self)
        BK = 64 if D >= 64 else triton.next_power_of_2(D)
        grid = (triton.cdiv(S, BM), lH)
        _route_3slice_top8_hist_kernel[grid](
            x,
            w0_t,
            w1_t,
            w2_t,
            bias,
            probs,
            ids,
            block_hist,
            S,
            NB,
            x.stride(0),
            x.stride(1),
            float(self.route_scale),
            D=D,
            E=E,
            E_PAD=E_PAD,
            K=K,
            K_PAD=K_PAD,
            BM=BM,
            BK=BK,
            BLOCK_S=BLOCK_S,
            num_warps=8,
            num_stages=2,
            enable_fp_fusion=False,
        )
    else:
        rows = slice(self.head_start * E, (self.head_start + lH) * E)
        gate = self.router.weight[rows].view(lH, E, D).float()
        bias = self.router.expert_bias[rows].view(lH, E).float().contiguous()
        logits = torch.bmm(x.transpose(0, 1).float(), gate.transpose(1, 2)).contiguous()
        grid = (triton.cdiv(S, BM), lH)
        _post_route_top8_hist_kernel[grid](
            logits,
            bias,
            probs,
            ids,
            block_hist,
            S,
            NB,
            float(self.route_scale),
            E=E,
            E_PAD=E_PAD,
            K=K,
            K_PAD=K_PAD,
            BM=BM,
            BLOCK_S=BLOCK_S,
            num_warps=8,
            enable_fp_fusion=False,
        )
        del logits

    # Hand off precomputed block_hist to _experts without breaking the (probs, ids) API
    self._neon_hist_cache = (ids.data_ptr(), block_hist, NB, BLOCK_S)
    return probs, ids


# ---------------------------------------------------------------------------
# 2. Zero-Sort 2-Pass Deterministic Counting Bucketing + Direct Strided Gather
# ---------------------------------------------------------------------------


@triton.jit
def _block_hist_kernel(
    Ids,
    BlockHist,
    S,
    NB,
    stride_ih,
    stride_is,
    E: tl.constexpr,
    K: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    """Pass 1 (fallback when _experts is called standalone): per-block private histogram."""
    blk = tl.program_id(0)
    h = tl.program_id(1)
    slot = tl.arange(0, BLOCK_M)
    i = slot // K
    kk = slot - i * K
    t = blk * BLOCK_S + i
    valid = (slot < BLOCK_S * K) & (t < S)
    e = tl.load(Ids + h.to(tl.int64) * stride_ih + t.to(tl.int64) * stride_is + kk, mask=valid, other=0).to(tl.int32)
    ones = tl.full((BLOCK_M,), 1, dtype=tl.int32)
    tl.atomic_add(BlockHist + (h.to(tl.int64) * NB + blk) * E + e, ones, mask=valid)


@triton.jit
def _prefix_scan_kernel(
    BlockHist,
    Offsets,
    ExpertStart,
    NB,
    E: tl.constexpr,
    G: tl.constexpr,
    G_PAD: tl.constexpr,
):
    """Pass 2: in-place exclusive prefix scan over blocks -> block_offs, plus global offsets & expert_start."""
    g = tl.arange(0, G_PAD)
    g_ok = g < G
    h = g // E
    e = g - h * E

    running = tl.zeros((G_PAD,), dtype=tl.int32)
    base_h = h.to(tl.int64) * NB * E + e.to(tl.int64)
    for blk in range(0, NB):
        ptrs = BlockHist + base_h + blk.to(tl.int64) * E
        c = tl.load(ptrs, mask=g_ok, other=0)
        tl.store(ptrs, running, mask=g_ok)
        running = running + c

    offs = tl.cumsum(running, axis=0)
    tl.store(Offsets + g, offs, mask=g_ok)
    tl.store(ExpertStart + g, offs - running, mask=g_ok)


@triton.jit
def _assign_inv_kernel(
    Ids,
    BlockOffs,
    ExpertStart,
    Inv,
    S,
    NB,
    stride_ih,
    stride_is,
    E: tl.constexpr,
    E_PAD: tl.constexpr,
    K: tl.constexpr,
    K_PAD: tl.constexpr,
    BLOCK_S: tl.constexpr,
):
    """Pass 3A: CTA-private cursor assignment -> Inv [H, S, K] bitwise-identical to torch.sort(stable=True)."""
    blk = tl.program_id(0)
    h = tl.program_id(1)

    e_offs = tl.arange(0, E_PAD)
    e_ok = e_offs < E
    base_ptr = BlockOffs + (h.to(tl.int64) * NB + blk) * E
    init_cur = tl.load(ExpertStart + h.to(tl.int64) * E + e_offs, mask=e_ok, other=0) + tl.load(
        base_ptr + e_offs, mask=e_ok, other=0
    )
    tl.store(base_ptr + e_offs, init_cur, mask=e_ok)
    tl.debug_barrier()

    k_offs = tl.arange(0, K_PAD)
    k_ok = k_offs < K
    ones = tl.full((K_PAD,), 1, dtype=tl.int32)
    t0 = blk * BLOCK_S
    h_id_base = h.to(tl.int64) * stride_ih
    h_inv_base = h.to(tl.int64) * S * K

    for i in range(BLOCK_S):
        t = t0 + i
        if t < S:
            e_vec = tl.load(Ids + h_id_base + t.to(tl.int64) * stride_is + k_offs, mask=k_ok, other=0).to(tl.int32)
            # CTA-private cursor increment: zero cross-CTA contention, coherent across warp lanes
            dst_vec = tl.atomic_add(base_ptr + e_vec, ones, mask=k_ok)
            tl.debug_barrier()
            tl.store(Inv + h_inv_base + t.to(tl.int64) * K + k_offs, dst_vec, mask=k_ok)


@triton.jit
def _gather_x_kernel(
    X,
    Inv,
    Out,
    S,
    stride_xs,
    stride_xh,
    K: tl.constexpr,
    D: tl.constexpr,
    D_PAD: tl.constexpr,
):
    """Pass 3B: read each x[s, h, :] ONCE directly (strided) and scatter to its K expert rows."""
    pid = tl.program_id(0)
    h = pid // S
    s = pid - h * S
    j = tl.arange(0, D_PAD)
    j_ok = j < D

    x_vec = tl.load(X + s.to(tl.int64) * stride_xs + h.to(tl.int64) * stride_xh + j, mask=j_ok)
    inv_base = pid.to(tl.int64) * K
    for kk in tl.static_range(K):
        dst = tl.load(Inv + inv_base + kk).to(tl.int64)
        tl.store(Out + dst * D + j, x_vec, mask=j_ok, eviction_policy="evict_first")


# ---------------------------------------------------------------------------
# 3. Vectorized Multi-Row Clamped SwiGLU & Direct Strided FP32 Combine
# ---------------------------------------------------------------------------


@triton.jit
def _swiglu7_kernel(
    X,
    Y,
    M,
    N: tl.constexpr,
    ROWS: tl.constexpr,
    BN: tl.constexpr,
):
    """4-row vectorized clamped SwiGLU (a = min(a, 7), b = clamp(b, -7, 7), a*sigmoid(1.702*a)*(1+b))."""
    pid_r = tl.program_id(0)
    pid_c = tl.program_id(1)
    r = pid_r * ROWS + tl.arange(0, ROWS)
    c = pid_c * BN + tl.arange(0, BN)
    mask = (r[:, None] < M) & (c[None, :] < N)

    row_in = r[:, None].to(tl.int64) * (2 * N)
    a = tl.load(X + row_in + c[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)
    b = tl.load(X + row_in + N + c[None, :], mask=mask, other=0.0, eviction_policy="evict_first").to(tl.float32)

    a = tl.minimum(a, 7.0)
    b = tl.maximum(tl.minimum(b, 7.0), -7.0)
    out = a * tl.sigmoid(1.702 * a) * (1.0 + b)
    tl.store(Y + r[:, None].to(tl.int64) * N + c[None, :], out, mask=mask)


def activation(x: torch.Tensor) -> torch.Tensor:
    """Fused clamped SwiGLU over [M, 2*N] -> [M, N] (same dtype as x, FP32 internal math)."""
    M = x.size(0)
    N = x.shape[-1] // 2
    y = x.new_empty((M, N))
    if M == 0:
        return y
    ROWS = 4
    BN = 1024 if N >= 1024 else triton.next_power_of_2(N)
    grid = (triton.cdiv(M, ROWS), triton.cdiv(N, BN))
    _swiglu7_kernel[grid](x, y, M, N=N, ROWS=ROWS, BN=BN, num_warps=8, enable_fp_fusion=False)
    return y


@triton.jit
def _combine_kernel(
    X,
    Inv,
    P,
    Y,
    S,
    stride_ph,
    stride_ps,
    stride_pk,
    stride_ys,
    stride_yh,
    K: tl.constexpr,
    D: tl.constexpr,
    D_PAD: tl.constexpr,
):
    """Exact FP32 top-K weighted reduction directly from scattered expert rows into Y[s, h, :]."""
    pid = tl.program_id(0)
    h = pid // S
    s = pid - h * S
    j = tl.arange(0, D_PAD)
    j_ok = j < D

    acc = tl.zeros((D_PAD,), dtype=tl.float32)
    inv_base = pid.to(tl.int64) * K
    p_base = h.to(tl.int64) * stride_ph + s.to(tl.int64) * stride_ps

    for kk in tl.static_range(K):
        row = tl.load(Inv + inv_base + kk).to(tl.int64)
        p = tl.load(P + p_base + kk * stride_pk).to(tl.float32)
        val = tl.load(X + row * D + j, mask=j_ok, other=0.0, eviction_policy="evict_first").to(tl.float32)
        acc = acc + val * p

    tl.store(Y + s.to(tl.int64) * stride_ys + h.to(tl.int64) * stride_yh + j, acc, mask=j_ok)


def _bucket_and_gather(
    x: torch.Tensor,
    ids: torch.Tensor,
    E: int,
    K: int,
    cached_hist=None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Zero-sort deterministic counting bucketing + strided direct gather -> (inputs, offsets, inv)."""
    S, H, D = x.shape
    G = H * E
    BLOCK_S = 64

    if cached_hist is not None and cached_hist[0] == ids.data_ptr() and cached_hist[1].shape == (H, triton.cdiv(S, BLOCK_S), E):
        _, block_hist, NB, BLOCK_S = cached_hist
    else:
        NB = triton.cdiv(S, BLOCK_S)
        block_hist = torch.zeros((H, NB, E), device=x.device, dtype=torch.int32)
        BLOCK_M = triton.next_power_of_2(BLOCK_S * K)
        _block_hist_kernel[(NB, H)](
            ids,
            block_hist,
            S,
            NB,
            ids.stride(0),
            ids.stride(1),
            E=E,
            K=K,
            BLOCK_S=BLOCK_S,
            BLOCK_M=BLOCK_M,
            num_warps=4,
        )

    offsets = torch.empty((G,), device=x.device, dtype=torch.int32)
    expert_start = torch.empty((G,), device=x.device, dtype=torch.int32)

    if G <= 2048:
        G_PAD = triton.next_power_of_2(G)
        _prefix_scan_kernel[(1,)](
            block_hist,
            offsets,
            expert_start,
            NB,
            E=E,
            G=G,
            G_PAD=G_PAD,
            num_warps=8,
        )
    else:
        totals = block_hist.sum(dim=1).reshape(-1)
        block_offs = block_hist.cumsum(dim=1, dtype=torch.int32) - block_hist
        block_hist.copy_(block_offs)
        torch.cumsum(totals, dim=0, dtype=torch.int32, out=offsets)
        torch.sub(offsets, totals, out=expert_start)

    inv = torch.empty((H, S, K), device=x.device, dtype=torch.int32)
    E_PAD = triton.next_power_of_2(E)
    K_PAD = triton.next_power_of_2(K)
    _assign_inv_kernel[(NB, H)](
        ids,
        block_hist,
        expert_start,
        inv,
        S,
        NB,
        ids.stride(0),
        ids.stride(1),
        E=E,
        E_PAD=E_PAD,
        K=K,
        K_PAD=K_PAD,
        BLOCK_S=BLOCK_S,
        num_warps=1,
    )
    del block_hist, expert_start

    inputs = torch.empty((H * S * K, D), device=x.device, dtype=x.dtype)
    D_PAD = triton.next_power_of_2(D)
    _gather_x_kernel[(S * H,)](
        x,
        inv,
        inputs,
        S,
        x.stride(0),
        x.stride(1),
        K=K,
        D=D,
        D_PAD=D_PAD,
        num_warps=4,
    )
    return inputs, offsets, inv


def _run_grouped_experts_slice(
    x_slice: torch.Tensor,
    probs_slice: torch.Tensor,
    ids_slice: torch.Tensor,
    w_gate_up: torch.Tensor,
    w_down: torch.Tensor,
    y_slice: torch.Tensor,
    E: int,
    K: int,
    cached_hist=None,
) -> None:
    S, H, D = x_slice.shape
    inputs, offsets, inv = _bucket_and_gather(x_slice, ids_slice, E, K, cached_hist=cached_hist)
    gate = grouped_mm(inputs, w_gate_up.mT, offs=offsets)
    del inputs
    hidden = activation(gate)
    del gate
    out = grouped_mm(hidden, w_down.mT, offs=offsets)
    del hidden, offsets

    D_PAD = triton.next_power_of_2(D)
    _combine_kernel[(S * H,)](
        out,
        inv,
        probs_slice,
        y_slice,
        S,
        probs_slice.stride(0),
        probs_slice.stride(1),
        probs_slice.stride(2),
        y_slice.stride(0),
        y_slice.stride(1),
        K=K,
        D=D,
        D_PAD=D_PAD,
        num_warps=4,
        enable_fp_fusion=False,
    )


def experts(self, x: torch.Tensor, probs: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
    """Zero-sort SM103 BF16 grouped experts with exact FP32 top-K combination."""
    S, H, D = x.shape
    K, E = self.top_k, self.num_experts

    cached_hist = getattr(self, "_neon_hist_cache", None)
    if cached_hist is not None:
        self._neon_hist_cache = None

    y = torch.empty((S, H, D), device=x.device, dtype=x.dtype)
    real_h = max(0, min(H, self.num_heads - self.head_start))
    if real_h == 0:
        y.zero_()
        return y

    chunk_heads = os.environ.get("NEON_MOE_CHUNK_HEADS", "0") == "1"
    if chunk_heads and real_h > 1:
        for h in range(real_h):
            h_hist = None
            if cached_hist is not None and cached_hist[0] == ids.data_ptr():
                h_hist = (ids[h : h + 1].data_ptr(), cached_hist[1][h : h + 1].contiguous(), cached_hist[2], cached_hist[3])
            _run_grouped_experts_slice(
                x[:, h : h + 1, :],
                probs[h : h + 1],
                ids[h : h + 1],
                self.W_gate_up[h * E : (h + 1) * E],
                self.W_down[h * E : (h + 1) * E],
                y[:, h : h + 1, :],
                E,
                K,
                cached_hist=h_hist,
            )
    else:
        use_hist = cached_hist if real_h == H else None
        _run_grouped_experts_slice(
            x[:, :real_h, :],
            probs[:real_h],
            ids[:real_h],
            self.W_gate_up[: real_h * E],
            self.W_down[: real_h * E],
            y[:, :real_h, :],
            E,
            K,
            cached_hist=use_hist,
        )

    if real_h < H:
        y[:, real_h:, :].zero_()
    return y


def install(m) -> None:
    """Install Neon's SM103 BF16 MoE router, zero-sort bucketing, and fused scatter/gather."""
    m.MultiHeadMoE._route = route
    m.MultiHeadMoE._experts = experts
