"""Full-covariance Mahalanobis metric partitioning (exact softmax geometry).

Replaces diagonal cross-RMS weighting with the exact quadratic form governing attention logit sensitivity:

  - For queries ``Q``, softmax is shift-invariant in keys (``softmax_k(q^T k) = softmax_k(q^T (k - mu_k))``),
    so the exact logit-variance metric is the centered key covariance ``M_Q = Cov(K) / avg_eig(Cov(K))``.
  - For keys ``K``, pairwise logit differences ``q^T (k_1 - k_2)`` depend on both query covariance and query mean
    (``(q - mu_q)^T dk + mu_q^T dk``), so the exact metric is
    ``M_K = Cov(Q) / avg_eig(Cov(Q)) + min(k_mean_weight * ||mu_q||^2 / avg_eig, k_mean_cap) * (u_q u_q^T)``
    where ``u_q = mu_q / ||mu_q||``. Capping the rank-1 mean eigenvalue prevents mean-dominated layers
    from collapsing to 1D while preserving full mean-direction sensitivity on early/mid layers.

Both assignment and TSP centroid tour ordering use ``M`` directly with ZERO eigendecomposition and ZERO scaled copy of
``x``: ``||x - c_k||_M^2 = x^T M x + c_k^T M c_k + x^T (-2 M c_k)``, and
``||c_i - c_j||_M^2 = c_i^T M c_i + c_j^T M c_j - 2 c_i^T (M c_j)``.

| component | signature | what it computes |
|---|---|---|
| ``compute_cov_metric`` | ``(other, *, mean_weight=0.0, mean_cap=20.0, stride=8) -> Tensor`` | Normalized ``[BH, D, D]`` FP32 Mahalanobis metric matrix (no eigendecomposition) |
| ``tour_order_centroids_mahal`` | ``(c, M) -> Tensor`` | Greedy nearest-neighbor TSP tour ordering of ``c [BH, K, D]`` under metric ``M [BH, D, D]`` |
| ``cov_aligned_kmeans`` | ``(x, K, iters, centroids=None, *, M, block=128, pin_first=128, align=True, init_stride=4, tour=True) -> (SideLayout, Tensor)`` | Full-covariance Mahalanobis block-aligned k-means (cold init or multi-iter warm) |
"""

from __future__ import annotations

import torch
from torch import Tensor

from magi_sparse.protect.se.harness.errors import Refused
from magi_sparse.protect.se.lib.core.layout import SideLayout, fixed_side
from magi_sparse.protect.se.lib.partition.standard import TOL, _bh, _cluster_means, _gpu, segment_means

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None

_FIXED_OFFS: dict[tuple[int, int, str], Tensor] = {}


def _cached_fixed_offsets(L: int, block: int, device) -> Tensor:
    key = (L, block, str(device))
    offs = _FIXED_OFFS.get(key)
    if offs is None:
        offs = fixed_side(L, block, device).offsets
        _FIXED_OFFS[key] = offs
    return offs


def compute_cov_metric(
    other: Tensor,
    *,
    mean_weight: float = 0.0,
    mean_cap: float = 20.0,
    stride: int = 8,
) -> Tensor:
    """Normalized ``[B*H, D, D]`` FP32 Mahalanobis metric ``M`` from ``other [B, L, H, D]``.

    Computes ``Cov(other) / avg_eig + w_eff * (u u^T)`` on strided tokens ``other[:, ::stride]``, where
    ``u = mu / ||mu||`` and ``w_eff = min(mean_weight * ||mu||^2 / avg_eig, mean_cap)``.
    Requires zero eigendecomposition.
    """
    if stride < 1:
        raise Refused(f"compute_cov_metric: stride must be >= 1, got {stride}")
    if mean_weight < 0.0 or mean_cap < 0.0:
        raise Refused(f"compute_cov_metric: mean_weight ({mean_weight}) and mean_cap ({mean_cap}) must be >= 0")
    B, L, H, D = other.shape
    BH = B * H
    Ls = (L + stride - 1) // stride
    if _gpu(other) and D >= 32 and D <= 256 and (D & (D - 1)) == 0 and Ls >= 16:
        dev = other.device
        inv_Ls = 1.0 / float(Ls)
        sum_x = torch.zeros((BH, D), dtype=torch.float32, device=dev)
        gram = torch.zeros((BH, D, D), dtype=torch.float32, device=dev)
        out = torch.empty((BH, D, D), dtype=torch.float32, device=dev)
        ch = 1024
        _cov_mean_splitk_kernel[(BH, triton.cdiv(Ls, ch))](
            other, sum_x, Ls, H, stride, other.stride(0), other.stride(1), other.stride(2),
            D=D, CH=ch, num_warps=4,
        )
        _cov_gram_sym3_splitk_kernel[(BH, triton.cdiv(Ls, ch), 3)](
            other, sum_x, gram, Ls, H, stride, inv_Ls, other.stride(0), other.stride(1), other.stride(2),
            D=D, HALF=D // 2, CH=ch, num_warps=4,
        )
        add_m = (mean_weight != 0.0 and mean_cap != 0.0)
        _cov_finalize_sym_kernel[(BH,)](
            gram, sum_x, out, inv_Ls, float(mean_weight), float(mean_cap),
            D=D, HALF=D // 2, ADD_MEAN=add_m, num_warps=4,
        )
        return out
    xs = other[:, ::stride].transpose(1, 2).reshape(BH, -1, D)
    Ls = xs.shape[1]
    xf = xs.float()
    mu = xf.mean(dim=1)  # [BH, D]
    xc = xf - mu.unsqueeze(1)  # centered in FP32: guarantees PSD and avoids BF16/FP16 cancellation & FP16 overflow
    with torch.amp.autocast(device_type=other.device.type, enabled=False):
        cov = torch.bmm(xc.transpose(1, 2), xc) * (1.0 / float(Ls))
    cov = 0.5 * (cov + cov.transpose(1, 2))
    avg_eig = cov.diagonal(dim1=-2, dim2=-1).mean(dim=-1).clamp_min(1e-8)  # [BH]
    cov_n = cov / avg_eig.view(BH, 1, 1)
    if mean_weight == 0.0 or mean_cap == 0.0:
        return cov_n.contiguous()
    mu_sq = mu.square().sum(dim=-1).clamp_min(1e-12)
    w = (float(mean_weight) * (mu_sq / avg_eig)).clamp(max=float(mean_cap))
    u = mu / mu_sq.sqrt().unsqueeze(-1)
    return (cov_n + w.view(BH, 1, 1) * (u.unsqueeze(2) * u.unsqueeze(1))).contiguous()


def _kmeans_means_fast_gpu(
    x: Tensor,
    labels: Tensor,
    old_c: Tensor,
    K: int,
    BH: int,
    H: int,
    D: int,
) -> Tensor:
    """Zero-atomic 4-launch deterministic centroid update on CUDA: bitonic counting sort -> per-cluster mean."""
    _, L, _, _ = x.shape
    dev = x.device
    CHUNK = 512
    SHIFT = 9
    BK_p = triton.next_power_of_2(K)
    nchunks = triton.cdiv(L, CHUNK)
    tc = torch.empty(BH, nchunks, K, dtype=torch.int32, device=dev)
    to = torch.empty_like(tc)
    cnt = torch.empty(BH, K, dtype=torch.int32, device=dev)
    cb = torch.empty(BH, K, dtype=torch.int32, device=dev)
    order = torch.empty(BH, L, dtype=torch.int32, device=dev)
    _single_hist_kernel[(nchunks, BH)](labels, tc, L, nchunks, K=K, BK=BK_p, CHUNK=CHUNK, num_warps=2)
    _single_scan_flat_kernel[(BH,)](tc, to, cnt, cb, nchunks, K=K, BK=BK_p, num_warps=4)
    _single_bitonic_flat_scatter_kernel[(nchunks, BH)](
        labels, to, cb, order, L, nchunks, K=K, CHUNK=CHUNK, SHIFT=SHIFT, num_warps=8,
    )
    out = torch.empty_like(old_c)
    _kmeans_means_from_order_kernel[(BH * K,)](
        x, order, cb, cnt, old_c, out, L, K, H,
        x.stride(0), x.stride(1), x.stride(2),
        D=D, T=32, num_warps=4,
    )
    return out


def _assign_mahal(
    x: Tensor,
    c: Tensor,
    M: Tensor,
    labels: Tensor,
    stop: Tensor,
    tok_idx: Tensor | None = None,
    precomp: tuple[Tensor, Tensor] | None = None,
) -> None:
    """Mahalanobis nearest-centroid assign: argmin_k c_k^T M c_k + x^T (-2 M c_k), zero copy of x."""
    B, L_x, H, D = x.shape
    L = int(tok_idx.numel()) if tok_idx is not None else L_x
    BH = B * H
    K = c.shape[1]
    is_pow2_d = D > 0 and (D & (D - 1)) == 0
    if _gpu(x) and is_pow2_d and D >= 32 and K <= 2048:
        from magi_sparse.protect.se.lib.partition.standard import _assign_indexed_kernel, _assign_kernel

        if precomp is not None and precomp[0].dtype == x.dtype:
            c2, csq = precomp
        else:
            c2 = torch.empty(BH, K, D, dtype=x.dtype, device=x.device)
            csq = torch.empty(BH, K, dtype=torch.float32, device=x.device)
            _mahal_c2_csq_1launch_kernel[(triton.cdiv(K, 64), BH)](
                c.contiguous(), M.contiguous(), c2, csq, K=K, D=D, BM=64, num_warps=4, num_stages=2,
            )
        bk = 64 if K >= 64 else 32
        nw = 8 if bk == 64 else 4
        if tok_idx is not None:
            _assign_indexed_kernel[(triton.cdiv(L, 128), BH)](
                x, tok_idx.contiguous(), c2, csq, labels, stop.view(torch.uint8), L, K, H,
                x.stride(0), x.stride(1), x.stride(2), D=D, BN=128, BK=bk, num_warps=nw, num_stages=3,
            )
        else:
            _assign_kernel[(triton.cdiv(L, 128), BH)](
                x, c2, csq, labels, stop.view(torch.uint8), L, K, H,
                x.stride(0), x.stride(1), x.stride(2), D=D, BN=128, BK=bk, num_warps=nw, num_stages=3,
            )
        return
    x_use = x[:, tok_idx.long()] if tok_idx is not None else x
    cf = c.float()
    Mc = torch.bmm(cf, M)  # [BH, K, D]
    csq = (cf * Mc).sum(-1).contiguous()  # [BH, K]
    c2 = (-2.0 * Mc).to(x.dtype).contiguous()  # [BH, K, D]
    if not (_gpu(x_use) and is_pow2_d and D >= 16):
        s = csq.unsqueeze(1) + torch.bmm(_bh(x_use).float(), c2.float().transpose(1, 2))
        labels.copy_(torch.where(stop, labels, s.argmin(-1).to(torch.int32)))
        return
    from magi_sparse.protect.se.lib.partition.standard import _assign_kernel

    _assign_kernel[(triton.cdiv(L, 128), BH)](
        x_use, c2, csq, labels, stop.view(torch.uint8), L, K, H,
        x_use.stride(0), x_use.stride(1), x_use.stride(2), D=D, BN=128, BK=32, num_warps=4, num_stages=3,
    )


def _tour_order_mahal_gpu(c: Tensor, M: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """GPU fast path returning ``(c_ord, c2_ord, csq_ord)`` so ``_assign_mahal`` skips redundant ``C @ M``."""
    BH, K, D = c.shape
    dev = c.device
    c_c = c.contiguous()
    c_bf = c_c.to(torch.bfloat16) if c_c.dtype != torch.bfloat16 else c_c
    c2 = torch.empty((BH, K, D), dtype=torch.bfloat16, device=dev)
    csq = torch.empty((BH, K), dtype=torch.float32, device=dev)
    _mahal_c2_csq_1launch_kernel[(triton.cdiv(K, 64), BH)](
        c_c, M.float().contiguous(), c2, csq, K=K, D=D, BM=64, num_warps=4, num_stages=2,
    )
    # Keep neg2dot directly in BF16 (2x smaller L2 footprint, zero .float() cast launch!)
    neg2dot = torch.bmm(c_bf, c2.transpose(1, 2)).contiguous()
    order = torch.empty((BH, K), dtype=torch.int32, device=dev)
    bk = triton.next_power_of_2(K)
    _greedy_tsp_from_dot_kernel[(BH,)](
        neg2dot, csq, order, K=K, BK=bk, num_warps=1 if bk <= 256 else 4,
    )
    out = torch.empty_like(c_c)
    c2_ord = torch.empty_like(c2)
    csq_ord = torch.empty_like(csq)
    _gather_centroids3_kernel[(BH * K,)](c_c, c2, csq, order, out, c2_ord, csq_ord, K, D=D, num_warps=2)
    return out, c2_ord, csq_ord


def tour_order_centroids_mahal(c: Tensor, M: Tensor) -> Tensor:
    """Greedy nearest-neighbor TSP tour ordering of ``c [BH, K, D]`` under Mahalanobis metric ``M [BH, D, D]``."""
    BH, K, D = c.shape
    if K <= 2:
        return c.contiguous()
    if _gpu(c) and D >= 32 and (D & (D - 1)) == 0 and K <= 2048:
        out, _, _ = _tour_order_mahal_gpu(c, M)
        return out
    cf = c.float()
    Mc = torch.bmm(cf, M)  # [BH, K, D]
    sq = (cf * Mc).sum(-1)  # [BH, K]
    if _gpu(c):
        dot = torch.bmm(cf.to(torch.bfloat16), Mc.to(torch.bfloat16).transpose(1, 2)).float()
    else:
        dot = torch.bmm(cf, Mc.transpose(1, 2))
    d2 = (sq.unsqueeze(2) + sq.unsqueeze(1) - 2.0 * dot).clamp_min(0.0).contiguous()
    dc = cf - cf.mean(dim=1, keepdim=True)
    start = (dc * torch.bmm(dc, M)).sum(-1).argmax(dim=-1)  # [BH]
    if _gpu(c) and K <= 2048:
        order = torch.empty(BH, K, dtype=torch.int32, device=c.device)
        _greedy_tsp_order_kernel[(BH,)](
            d2, start.to(torch.int32).contiguous(), order, K=K, BK=triton.next_power_of_2(K), num_warps=4,
        )
        return torch.gather(c, 1, order.long().unsqueeze(-1).expand(BH, K, D)).contiguous()
    visited = torch.zeros(BH, K, dtype=torch.bool, device=c.device)
    order = torch.empty(BH, K, dtype=torch.long, device=c.device)
    curr = start.long()
    bh_idx = torch.arange(BH, device=c.device)
    for step in range(K):
        visited[bh_idx, curr] = True
        order[bh_idx, step] = curr
        if step < K - 1:
            curr = d2[bh_idx, curr].masked_fill(visited, float("inf")).argmin(dim=-1)
    return torch.gather(c, 1, order.unsqueeze(-1).expand(BH, K, D)).contiguous()


def cov_aligned_kmeans(
    x: Tensor,
    K: int,
    iters: int,
    centroids: Tensor | None = None,
    *,
    M: Tensor,
    block: int = 128,
    pin_first: int = 128,
    align: bool = True,
    init_stride: int = 4,
    tour: bool | str = True,
    tok_idx: Tensor | None = None,
    update_centroids: bool = True,
    warm_sub_iters: int = 0,
) -> tuple[SideLayout, Tensor]:
    """Full-covariance Mahalanobis block-aligned k-means returning ``(SideLayout, centroids)``.

    Optional ``tok_idx`` (1D int32 indices into ``x``) clusters the indexed token subset directly without
    copying ``x[:, tok_idx]`` on CUDA and emits ``perm`` already remapped into ``x``'s coordinate space
    (requires ``pin_first == 0``). Set ``update_centroids=False`` with warm ``centroids`` and ``iters=1`` to
    skip the post-scatter centroid mean reduction when reusing centroids across adjacent steps. Set
    ``warm_sub_iters > 0`` with warm ``centroids`` and ``update_centroids=True`` to run ``warm_sub_iters``
    subsampled (``init_stride``) Lloyd updates before TSP tour ordering and the full-token assignment.
    """
    B, L_x, H, D = x.shape
    BH = B * H
    if iters < 1:
        raise Refused(f"cov_aligned_kmeans: iters must be >= 1, got {iters}")
    if warm_sub_iters < 0:
        raise Refused(f"cov_aligned_kmeans: warm_sub_iters must be >= 0, got {warm_sub_iters}")
    if tok_idx is not None:
        if pin_first != 0:
            raise Refused(f"cov_aligned_kmeans: tok_idx requires pin_first == 0, got {pin_first}")
        L = int(tok_idx.numel())
        Lv = L
        idx_c = tok_idx.to(device=x.device, dtype=torch.int32).contiguous()
    else:
        L = L_x
        if pin_first < 0 or pin_first >= L:
            raise Refused(f"cov_aligned_kmeans: pin_first={pin_first} out of [0, {L})")
        Lv = L - pin_first
        idx_c = None
    if init_stride < 1:
        raise Refused(f"cov_aligned_kmeans: init_stride must be >= 1, got {init_stride}")
    if K < 1 or K > Lv:
        raise Refused(f"cov_aligned_kmeans: K={K} out of [1, {Lv}]")
    Mf = M.float().reshape(BH, D, D).contiguous()
    stop = torch.zeros((), dtype=torch.bool, device=x.device)

    if _gpu(x) and D >= 32 and (D & (D - 1)) == 0 and K <= 2048:
        # Fast GPU path: zero CUB radix sort, zero per-iter searchsorted/argmax/where chains
        dev = x.device
        CHUNK = 512
        SHIFT = 9
        BK_p = triton.next_power_of_2(K)
        full_iters = iters
        if centroids is None:
            if init_stride > 1 and Lv // init_stride >= K:
                if idx_c is not None:
                    x_sub = x[:, idx_c[::init_stride].long()].contiguous()
                else:
                    x_sub = x[:, pin_first:][:, ::init_stride]
                Ls = x_sub.shape[1]
                c = torch.empty((BH, K, D), dtype=x.dtype, device=dev)
                _strided_segment_means_kernel[(BH * K,)](
                    x_sub, c, K, Ls // K, H,
                    x_sub.stride(0), x_sub.stride(1), x_sub.stride(2),
                    D=D, T=32, num_warps=4,
                )
                labels_s = torch.empty(BH, Ls, dtype=torch.int32, device=dev)
                for _ in range(iters):
                    _assign_mahal(x_sub, c, Mf, labels_s, stop)
                    c = _kmeans_means_fast_gpu(x_sub, labels_s, c, K, BH, H, D)
                full_iters = 1
            else:
                x_init = x[:, idx_c.long()].contiguous() if idx_c is not None else x[:, pin_first:]
                c = torch.empty((BH, K, D), dtype=x.dtype, device=dev)
                _strided_segment_means_kernel[(BH * K,)](
                    x_init, c, K, Lv // K, H,
                    x_init.stride(0), x_init.stride(1), x_init.stride(2),
                    D=D, T=32, num_warps=4,
                )
        else:
            c = centroids.reshape(BH, K, D).contiguous()
            if warm_sub_iters > 0 and update_centroids and Lv // init_stride >= K:
                if idx_c is not None:
                    x_sub = x[:, idx_c[::init_stride].long()].contiguous()
                else:
                    x_sub = x[:, pin_first:][:, ::init_stride]
                Ls = x_sub.shape[1]
                labels_s = torch.empty(BH, Ls, dtype=torch.int32, device=dev)
                for _ in range(warm_sub_iters):
                    _assign_mahal(x_sub, c, Mf, labels_s, stop)
                    c = _kmeans_means_fast_gpu(x_sub, labels_s, c, K, BH, H, D)

        precomp_assign: tuple[Tensor, Tensor] | None = None
        if tour is True or (tour == "init" and centroids is None):
            if K > 2:
                c, c2_ord, csq_ord = _tour_order_mahal_gpu(c, Mf)
                precomp_assign = (c2_ord, csq_ord)

        x_vid = x if idx_c is not None else x[:, pin_first:]
        labels = torch.empty(BH, Lv, dtype=torch.int32, device=dev)
        for _ in range(full_iters - 1):
            _assign_mahal(x_vid, c, Mf, labels, stop, tok_idx=idx_c, precomp=precomp_assign)
            precomp_assign = None
            if idx_c is not None:
                c = _kmeans_means_fast_gpu(x[:, idx_c.long()].contiguous(), labels, c, K, BH, H, D)
            else:
                c = _kmeans_means_fast_gpu(x_vid, labels, c, K, BH, H, D)
        _assign_mahal(x_vid, c, Mf, labels, stop, tok_idx=idx_c, precomp=precomp_assign)

        offs_side = _cached_fixed_offsets(L, block, dev)
        nchunks = triton.cdiv(Lv, CHUNK)
        tc = torch.empty(BH, nchunks, K, dtype=torch.int32, device=dev)
        to = torch.empty_like(tc)
        cnt = torch.empty(BH, K, dtype=torch.int32, device=dev)
        cb = torch.empty(BH, K, dtype=torch.int32, device=dev)
        rb = torch.empty(BH, K, dtype=torch.int32, device=dev)
        perm = torch.empty(B, H, L, dtype=torch.int32, device=dev)
        P_pin = max(16, triton.next_power_of_2(pin_first)) if pin_first > 0 else 16
        eff_blk = block if align else 1
        _single_hist_kernel[(nchunks, BH)](labels, tc, Lv, nchunks, K=K, BK=BK_p, CHUNK=CHUNK, num_warps=2)
        _single_scan_align_kernel[(BH,)](
            tc, to, cnt, cb, rb, perm, L, pin_first, nchunks,
            K=K, BK=BK_p, BLOCK=eff_blk, P=P_pin, num_warps=4,
        )
        idx_arg = idx_c if idx_c is not None else perm
        _single_bitonic_scatter_kernel[(nchunks, BH)](
            labels, to, cnt, cb, rb, perm, idx_arg, Lv, L, pin_first, nchunks,
            K=K, CHUNK=CHUNK, SHIFT=SHIFT, BLOCK=eff_blk, HAS_IDX=(idx_c is not None), num_warps=8,
        )
        if not update_centroids and centroids is not None and full_iters == 1:
            return SideLayout(perm=perm, offsets=offs_side, block=block), c
        c_new = torch.empty_like(c)
        _kmeans_means_from_aligned_perm_kernel[(BH * K,)](
            x, perm, cb, rb, cnt, c, c_new, L, K, H, pin_first,
            x.stride(0), x.stride(1), x.stride(2),
            D=D, BLOCK=eff_blk, T=32, num_warps=4,
        )
        return SideLayout(perm=perm, offsets=offs_side, block=block), c_new

    x_vid = x[:, idx_c.long()].contiguous() if idx_c is not None else x[:, pin_first:]

    use_i16 = _gpu(x) and (BH * K < 32767)
    base = torch.arange(BH, device=x.device, dtype=torch.int32).view(BH, 1) * K
    bins = torch.arange(BH * K + 1, device=x.device, dtype=torch.int16 if use_i16 else torch.int32)

    full_iters = iters
    if centroids is None:
        if init_stride > 1 and Lv // init_stride >= K:
            x_sub = x_vid[:, ::init_stride].contiguous()
            Ls = x_sub.shape[1]
            c = segment_means(_bh(x_sub), K)
            labels_s = torch.empty(BH, Ls, dtype=torch.int32, device=x.device)
            for _ in range(iters):
                _assign_mahal(x_sub, c, Mf, labels_s, stop)
                flat = (labels_s + base).view(-1)
                skeys, sidx = torch.sort(flat.to(torch.int16) if use_i16 else flat, stable=True)
                offs = torch.searchsorted(skeys, bins)
                new, shift = _cluster_means(x_sub, sidx, offs, labels_s, K, c, None)
                stop = stop | (shift.amax() < TOL)
                c = torch.where(stop, c, new)
            stop = torch.zeros((), dtype=torch.bool, device=x.device)
            full_iters = 1
        else:
            c = segment_means(_bh(x_vid), K)
    else:
        c = centroids.reshape(BH, K, D).contiguous()
        if warm_sub_iters > 0 and update_centroids and Lv // init_stride >= K:
            x_sub = x_vid[:, ::init_stride].contiguous()
            Ls = x_sub.shape[1]
            labels_s = torch.empty(BH, Ls, dtype=torch.int32, device=x.device)
            for _ in range(warm_sub_iters):
                _assign_mahal(x_sub, c, Mf, labels_s, stop)
                flat = (labels_s + base).view(-1)
                skeys, sidx = torch.sort(flat.to(torch.int16) if use_i16 else flat, stable=True)
                offs = torch.searchsorted(skeys, bins)
                new, shift = _cluster_means(x_sub, sidx, offs, labels_s, K, c, None)
                stop = stop | (shift.amax() < TOL)
                c = torch.where(stop, c, new)
            stop = torch.zeros((), dtype=torch.bool, device=x.device)

    if tour is True or (tour == "init" and centroids is None):
        c = tour_order_centroids_mahal(c, Mf)

    labels = torch.empty(BH, Lv, dtype=torch.int32, device=x.device)
    for _ in range(full_iters):
        _assign_mahal(x_vid, c, Mf, labels, stop)
        flat = (labels + base).view(-1)
        skeys, sidx = torch.sort(flat.to(torch.int16) if use_i16 else flat, stable=True)
        offs = torch.searchsorted(skeys, bins)
        new, shift = _cluster_means(x_vid, sidx, offs, labels, K, c, None)
        stop = stop | (shift.amax() < TOL)
        c = torch.where(stop, c, new)

    offs_side = _cached_fixed_offsets(L, block, x.device)
    if align:
        if _gpu(x):
            o = offs.view(BH * K + 1)
            cnt = (o[1:] - o[:-1]).view(BH, K)
            full_sz = (cnt // block) * block
            rem_sz = cnt - full_sz
            total_core = full_sz.sum(dim=1, keepdim=True)
            core_base = (full_sz.cumsum(dim=1) - full_sz).to(torch.int32).contiguous()
            rem_base = (total_core + rem_sz.cumsum(dim=1) - rem_sz).to(torch.int32).contiguous()
            perm = torch.empty(B, H, L, dtype=torch.int32, device=x.device)
            if pin_first > 0:
                _prefix_fill_kernel[(BH,)](
                    perm, L, pin_first, P=triton.next_power_of_2(pin_first), num_warps=2,
                )
            _align_scatter_kernel[(BH * K,)](
                sidx, offs, core_base, rem_base, perm, Lv, K, pin_first,
                BLOCK=block, T=128, num_warps=4,
            )
            return SideLayout(perm=perm, offsets=offs_side, block=block), c
        row = torch.arange(BH, device=x.device).view(BH, 1)
        perm_raw = (sidx.view(BH, Lv) - row * Lv).to(torch.int32)
        starts = (offs[:-1].view(BH, K) - row * Lv).to(torch.int32)
        ends = torch.cat([starts[:, 1:], torch.full_like(starts[:, :1], Lv)], dim=1)
        full_sizes = ((ends - starts) // block) * block
        lab_s = torch.gather(labels, 1, perm_raw.long())
        tok_start = torch.gather(starts, 1, lab_s.long())
        tok_full = torch.gather(full_sizes, 1, lab_s.long())
        pos_in_c = torch.arange(Lv, device=x.device, dtype=torch.int32).unsqueeze(0) - tok_start
        is_rem = pos_in_c >= tok_full
        sort_key = is_rem.to(torch.int32) * K + lab_s
        order = torch.argsort(sort_key.to(torch.int16 if 2 * K <= 32767 else torch.int32), dim=-1, stable=True)
        perm_v = torch.gather(perm_raw, 1, order).view(B, H, Lv) + pin_first
    else:
        row = torch.arange(BH, device=x.device).view(BH, 1)
        perm_v = (sidx.view(BH, Lv) - row * Lv).to(torch.int32).view(B, H, Lv) + pin_first
    if pin_first > 0:
        prefix = torch.arange(pin_first, device=x.device, dtype=torch.int32).view(1, 1, pin_first).expand(B, H, pin_first)
        perm = torch.cat([prefix, perm_v], dim=-1).contiguous()
    else:
        perm = idx_c[perm_v.long()].to(torch.int32).contiguous() if idx_c is not None else perm_v.contiguous()
    return SideLayout(perm=perm, offsets=offs_side, block=block), c


if triton is not None:

    @triton.jit
    def _cov_mean_splitk_kernel(X, SUM_X, Ls, H, stride, sxb, sxl, sxh, D: tl.constexpr, CH: tl.constexpr):
        """Split-K strided FP32 sum over X[:, ::stride] without materializing any intermediate copy."""
        bh = tl.program_id(0).to(tl.int64)
        pid_c = tl.program_id(1)
        b = bh // H
        h = bh % H
        r0 = pid_c * CH
        d = tl.arange(0, D)
        acc = tl.zeros([D], dtype=tl.float32)
        base = X + b * sxb + h * sxh
        for off in range(0, CH, 64):
            idx = r0 + off + tl.arange(0, 64)
            m = idx < Ls
            tok = (idx * stride).to(tl.int64)
            v = tl.load(base + tok[:, None] * sxl + d[None, :], mask=m[:, None], other=0.0).to(tl.float32)
            acc += tl.sum(v, axis=0)
        tl.atomic_add(SUM_X + bh * D + d, acc)

    @triton.jit
    def _cov_gram_sym3_splitk_kernel(
        X, SUM_X, GRAM, Ls, H, stride, inv_Ls, sxb, sxl, sxh,
        D: tl.constexpr, HALF: tl.constexpr, CH: tl.constexpr,
    ):
        """Compute upper 3 HALF x HALF blocks of centered FP32 Gram (x - mu)^T (x - mu) with zero register spill."""
        bh = tl.program_id(0).to(tl.int64)
        pid_c = tl.program_id(1)
        q = tl.program_id(2)  # 0=(0,0), 1=(0,1), 2=(1,1)
        b = bh // H
        h = bh % H
        row_off = tl.where(q == 2, HALF, 0)
        col_off = tl.where(q == 0, 0, HALF)
        dr = row_off + tl.arange(0, HALF)
        dc = col_off + tl.arange(0, HALF)
        mu_r = tl.load(SUM_X + bh * D + dr) * inv_Ls
        mu_c = tl.load(SUM_X + bh * D + dc) * inv_Ls
        base = X + b * sxb + h * sxh
        r0 = pid_c * CH
        acc = tl.zeros([HALF, HALF], dtype=tl.float32)
        for off in range(0, CH, 64):
            idx = r0 + off + tl.arange(0, 64)
            m = idx < Ls
            tok = (idx * stride).to(tl.int64)
            vr = tl.load(base + tok[:, None] * sxl + dr[None, :], mask=m[:, None], other=0.0).to(tl.float32)
            xcr = tl.where(m[:, None], vr - mu_r[None, :], 0.0)
            if q == 1:
                vc = tl.load(base + tok[:, None] * sxl + dc[None, :], mask=m[:, None], other=0.0).to(tl.float32)
                xcc = tl.where(m[:, None], vc - mu_c[None, :], 0.0)
                acc = tl.dot(tl.trans(xcr), xcc, acc=acc, allow_tf32=True)
            else:
                acc = tl.dot(tl.trans(xcr), xcr, acc=acc, allow_tf32=True)
        tl.atomic_add(GRAM + bh * (D * D) + dr[:, None] * D + dc[None, :], acc)

    @triton.jit
    def _cov_finalize_sym_kernel(
        GRAM, SUM_X, OUT, inv_Ls, mean_weight, mean_cap,
        D: tl.constexpr, HALF: tl.constexpr, ADD_MEAN: tl.constexpr,
    ):
        """Symmetrize upper-3-block Gram, normalize by avg_eig, and apply optional capped rank-1 mean metric."""
        bh = tl.program_id(0).to(tl.int64)
        g_base = GRAM + bh * (D * D)
        o_base = OUT + bh * (D * D)
        d0 = tl.arange(0, HALF)
        d1 = HALF + tl.arange(0, HALF)
        g00 = tl.load(g_base + d0[:, None] * D + d0[None, :]) * inv_Ls
        g01 = tl.load(g_base + d0[:, None] * D + d1[None, :]) * inv_Ls
        g11 = tl.load(g_base + d1[:, None] * D + d1[None, :]) * inv_Ls
        g00 = 0.5 * (g00 + tl.trans(g00))
        g11 = 0.5 * (g11 + tl.trans(g11))
        diag0 = tl.sum(tl.where(d0[:, None] == d0[None, :], g00, 0.0))
        diag1 = tl.sum(tl.where(d0[:, None] == d0[None, :], g11, 0.0))
        avg_eig = tl.maximum((diag0 + diag1) * (1.0 / D), 1e-8)
        inv_e = 1.0 / avg_eig
        r00 = g00 * inv_e
        r01 = g01 * inv_e
        r10 = tl.trans(r01)
        r11 = g11 * inv_e
        if ADD_MEAN:
            mu0 = tl.load(SUM_X + bh * D + d0) * inv_Ls
            mu1 = tl.load(SUM_X + bh * D + d1) * inv_Ls
            mu_sq = tl.maximum(tl.sum(mu0 * mu0, axis=0) + tl.sum(mu1 * mu1, axis=0), 1e-12)
            w = tl.minimum(mean_weight * (mu_sq * inv_e), mean_cap)
            inv_n = 1.0 / tl.sqrt(mu_sq)
            u0 = mu0 * inv_n
            u1 = mu1 * inv_n
            r00 = r00 + w * (u0[:, None] * u0[None, :])
            r01 = r01 + w * (u0[:, None] * u1[None, :])
            r10 = r10 + w * (u1[:, None] * u0[None, :])
            r11 = r11 + w * (u1[:, None] * u1[None, :])
        tl.store(o_base + d0[:, None] * D + d0[None, :], r00)
        tl.store(o_base + d0[:, None] * D + d1[None, :], r01)
        tl.store(o_base + d1[:, None] * D + d0[None, :], r10)
        tl.store(o_base + d1[:, None] * D + d1[None, :], r11)

    @triton.jit
    def _strided_segment_means_kernel(X, OUT, K, run, H, sx_b, sx_l, sx_h, D: tl.constexpr, T: tl.constexpr):
        """1-launch strided segment means directly on [B, L, H, D] without contiguous copy."""
        g = tl.program_id(0).to(tl.int64)
        bh = g // K
        seg = g % K
        b = bh // H
        h = bh % H
        r0 = seg * run
        d = tl.arange(0, D)
        base = X + b * sx_b + h * sx_h
        acc = tl.zeros([D], dtype=tl.float32)
        for p in range(0, run, T):
            off = p + tl.arange(0, T)
            m = off < run
            tok = (r0 + off).to(tl.int64)
            v = tl.load(base + tok[:, None] * sx_l + d[None, :], mask=m[:, None], other=0.0).to(tl.float32)
            acc += tl.sum(v, axis=0)
        tl.store(OUT + g * D + d, (acc / run.to(tl.float32)).to(OUT.dtype.element_ty))

    @triton.jit
    def _greedy_tsp_from_dot_kernel(NEG2DOT, CSQ, ORDER, K: tl.constexpr, BK: tl.constexpr):
        """1-launch farthest-from-mean start + greedy nearest-neighbor TSP tour directly from BF16 (-2 C M C^T) and csq."""
        bh = tl.program_id(0).to(tl.int64)
        j = tl.arange(0, BK)
        valid = j < K
        csq = tl.load(CSQ + bh * K + j, mask=valid, other=0.0)
        base = NEG2DOT + bh * K * K
        # Compute start = argmax_i (csq[i] + mean_j(neg2dot[i, j])) via 1-warp accumulation
        inv_k = 1.0 / K
        row_mean = tl.zeros([BK], dtype=tl.float32)
        for i in range(K):
            # Accumulate column j across all rows i (symmetric neg2dot -> col mean == row mean, zero reductions in loop!)
            row_mean += tl.load(base + i * K + j, mask=valid, other=0.0).to(tl.float32)
        start_sc = tl.where(valid, csq + row_mean * inv_k, -1e30)
        curr = tl.argmax(start_sc, axis=0).to(tl.int32)
        visited = ~valid
        obase = ORDER + bh * K
        for step in range(K):
            tl.store(obase + step, curr)
            visited = visited | (j == curr)
            row = tl.load(base + curr.to(tl.int64) * K + j, mask=valid, other=float("inf")).to(tl.float32) + csq
            row = tl.where(visited, float("inf"), row)
            curr = tl.argmin(row, axis=0).to(tl.int32)

    @triton.jit
    def _gather_centroids3_kernel(C_IN, C2_IN, CSQ_IN, ORDER, C_OUT, C2_OUT, CSQ_OUT, K, D: tl.constexpr):
        """1-launch fused reorder of (c, c2, csq) by TSP tour ORDER."""
        g = tl.program_id(0).to(tl.int64)
        bh = g // K
        src = tl.load(ORDER + g).to(tl.int64)
        d = tl.arange(0, D)
        src_g = bh * K + src
        tl.store(C_OUT + g * D + d, tl.load(C_IN + src_g * D + d))
        tl.store(C2_OUT + g * D + d, tl.load(C2_IN + src_g * D + d))
        tl.store(CSQ_OUT + g, tl.load(CSQ_IN + src_g))

    @triton.jit
    def _seg_first_op(lab_a, pos_a, lab_b, pos_b):
        return lab_b, tl.where(lab_a == lab_b, pos_a, pos_b)

    @triton.jit
    def _greedy_tsp_order_kernel(D2, START, ORDER, K: tl.constexpr, BK: tl.constexpr):
        """One program per head: greedy nearest-neighbor TSP tour over K centroids from [BH, K, K] dist^2."""
        bh = tl.program_id(0).to(tl.int64)
        j = tl.arange(0, BK)
        valid = j < K
        visited = ~valid
        curr = tl.load(START + bh).to(tl.int32)
        base = D2 + bh * K * K
        obase = ORDER + bh * K
        for step in range(K):
            tl.store(obase + step, curr)
            visited = visited | (j == curr)
            row = tl.load(base + curr.to(tl.int64) * K + j, mask=valid, other=float("inf"))
            row = tl.where(visited, float("inf"), row)
            curr = tl.argmin(row, axis=0).to(tl.int32)

    @triton.jit
    def _prefix_fill_kernel(PERM_OUT, L, pin_first, P: tl.constexpr):
        bh = tl.program_id(0).to(tl.int64)
        i = tl.arange(0, P)
        m = i < pin_first
        tl.store(PERM_OUT + bh * L + i, i.to(tl.int32), mask=m)

    @triton.jit
    def _align_scatter_kernel(
        SIDX, OFFS, CORE_BASE, REM_BASE, PERM_OUT,
        Lv, K, pin_first, BLOCK: tl.constexpr, T: tl.constexpr,
    ):
        """Pack core blocks to CORE_BASE[g] and remainder tokens to REM_BASE[g] directly from sorted SIDX."""
        g = tl.program_id(0).to(tl.int64)
        bh = g // K
        start = tl.load(OFFS + g)
        end = tl.load(OFFS + g + 1)
        cnt = end - start
        full_sz = (cnt // BLOCK) * BLOCK
        cbase = tl.load(CORE_BASE + g).to(tl.int64)
        rbase = tl.load(REM_BASE + g).to(tl.int64)
        out_bh = PERM_OUT + bh * (Lv + pin_first) + pin_first
        row_off = bh * Lv
        for off in range(0, full_sz, T):
            i = off + tl.arange(0, T)
            m = i < full_sz
            tok = (tl.load(SIDX + start + i, mask=m, other=0) - row_off).to(tl.int32) + pin_first
            tl.store(out_bh + cbase + i, tok, mask=m)
        rem_sz = cnt - full_sz
        for off in range(0, rem_sz, T):
            i = off + tl.arange(0, T)
            m = i < rem_sz
            tok = (tl.load(SIDX + start + full_sz + i, mask=m, other=0) - row_off).to(tl.int32) + pin_first
            tl.store(out_bh + rbase + i, tok, mask=m)

    @triton.jit
    def _mahal_c2_csq_1launch_kernel(
        C_IN, M_IN, C2_OUT, CSQ_OUT,
        K: tl.constexpr, D: tl.constexpr, BM: tl.constexpr,
    ):
        """Fused 1-launch Mc = C @ M -> c2 = (-2*Mc).to(x.dtype), csq = sum(c * Mc)."""
        bid_m = tl.program_id(0)
        bh = tl.program_id(1).to(tl.int64)
        rm = bid_m * BM + tl.arange(0, BM)
        mm = rm < K
        c_base = C_IN + bh * K * D
        m_base = M_IN + bh * D * D
        HALF: tl.constexpr = D // 2
        d0 = tl.arange(0, HALF)
        d1 = HALF + tl.arange(0, HALF)
        acc0 = tl.zeros([BM, HALF], dtype=tl.float32)
        acc1 = tl.zeros([BM, HALF], dtype=tl.float32)
        for k0 in range(0, D, 32):
            kk = k0 + tl.arange(0, 32)
            c_sub = tl.load(c_base + rm[:, None] * D + kk[None, :], mask=mm[:, None], other=0.0).to(tl.float32)
            m0 = tl.load(m_base + kk[:, None] * D + d0[None, :])
            m1 = tl.load(m_base + kk[:, None] * D + d1[None, :])
            acc0 += tl.dot(c_sub, m0, allow_tf32=True)
            acc1 += tl.dot(c_sub, m1, allow_tf32=True)
        c0 = tl.load(c_base + rm[:, None] * D + d0[None, :], mask=mm[:, None], other=0.0).to(tl.float32)
        c1 = tl.load(c_base + rm[:, None] * D + d1[None, :], mask=mm[:, None], other=0.0).to(tl.float32)
        csq = tl.sum(c0 * acc0, axis=1) + tl.sum(c1 * acc1, axis=1)
        tl.store(CSQ_OUT + bh * K + rm, csq, mask=mm)
        tl.store(C2_OUT + (bh * K + rm[:, None]) * D + d0[None, :], (-2.0 * acc0).to(C2_OUT.dtype.element_ty), mask=mm[:, None])
        tl.store(C2_OUT + (bh * K + rm[:, None]) * D + d1[None, :], (-2.0 * acc1).to(C2_OUT.dtype.element_ty), mask=mm[:, None])

    @triton.jit
    def _single_hist_kernel(
        LAB, TC, Lv, nchunks, K: tl.constexpr, BK: tl.constexpr, CHUNK: tl.constexpr,
    ):
        """Zero-memset 1-launch chunk histogram for single-side cold k-means aligned sort."""
        cid = tl.program_id(0)
        bh = tl.program_id(1).to(tl.int64)
        r = cid * CHUNK + tl.arange(0, CHUNK)
        m = r < Lv
        lab = tl.load(LAB + bh * Lv + r, mask=m, other=0)
        h = tl.histogram(lab, BK, mask=m)
        k = tl.arange(0, BK)
        tl.store(TC + (bh * nchunks + cid) * K + k, h, mask=k < K)

    @triton.jit
    def _single_scan_flat_kernel(
        TC, TO, CNT, BASE, nchunks, K: tl.constexpr, BK: tl.constexpr,
    ):
        """1-launch prefix scan + cluster base offsets for zero-atomic cold k-means centroid update."""
        bh = tl.program_id(0).to(tl.int64)
        k = tl.arange(0, BK)
        m = k < K
        acc = tl.zeros([BK], dtype=tl.int32)
        for c in range(0, nchunks):
            idx = (bh * nchunks + c) * K + k
            v = tl.load(TC + idx, mask=m, other=0)
            tl.store(TO + idx, acc, mask=m)
            acc += v
        tl.store(CNT + bh * K + k, acc, mask=m)
        base = tl.cumsum(acc, axis=0) - acc
        tl.store(BASE + bh * K + k, base, mask=m)

    @triton.jit
    def _single_bitonic_flat_scatter_kernel(
        LAB, TO, BASE, ORDER,
        Lv, nchunks, K: tl.constexpr, CHUNK: tl.constexpr, SHIFT: tl.constexpr,
    ):
        """1-launch bitwise-exact in-register bitonic stable counting sort -> flat token order [BH, Lv]."""
        cid = tl.program_id(0)
        bh = tl.program_id(1).to(tl.int64)
        r0 = cid * CHUNK
        idx = tl.arange(0, CHUNK)
        r = r0 + idx
        m = r < Lv
        lab = tl.load(LAB + bh * Lv + r, mask=m, other=K)
        sp = tl.sort((lab << SHIFT) | idx)
        s_lab = sp >> SHIFT
        s_idx = sp & (CHUNK - 1)
        valid = s_lab < K
        _, run_start = tl.associative_scan((s_lab, idx), axis=0, combine_fn=_seg_first_op)
        rank_in_chunk = idx - run_start
        dst = tl.load(BASE + bh * K + s_lab, mask=valid, other=0) + tl.load(
            TO + (bh * nchunks + cid) * K + s_lab, mask=valid, other=0
        ) + rank_in_chunk
        tl.store(ORDER + bh * Lv + dst.to(tl.int64), (r0 + s_idx).to(tl.int32), mask=valid)

    @triton.jit
    def _kmeans_means_from_order_kernel(
        X, ORDER, BASE, CNT, OLD_C, NEW_C,
        L, K, H, sx_b, sx_l, sx_h,
        D: tl.constexpr, T: tl.constexpr,
    ):
        """1-launch deterministic cluster mean over sorted token order (zero atomics, zero CUB sort)."""
        g = tl.program_id(0).to(tl.int64)
        bh = g // K
        b = bh // H
        h = bh % H
        n = tl.load(CNT + g)
        d = tl.arange(0, D)
        if n <= 0:
            old = tl.load(OLD_C + g * D + d)
            tl.store(NEW_C + g * D + d, old)
            return
        start = tl.load(BASE + g).to(tl.int64)
        base_x = X + b * sx_b + h * sx_h
        base_o = ORDER + bh * L + start
        acc = tl.zeros([D], dtype=tl.float32)
        for p in range(0, n, T):
            off = p + tl.arange(0, T)
            m = off < n
            tok = tl.load(base_o + off, mask=m, other=0).to(tl.int64)
            xv = tl.load(base_x + tok[:, None] * sx_l + d[None, :], mask=m[:, None], other=0.0).to(tl.float32)
            acc += tl.sum(xv, axis=0)
        mean = (acc / n.to(tl.float32)).to(NEW_C.dtype.element_ty)
        tl.store(NEW_C + g * D + d, mean)

    @triton.jit
    def _single_scan_align_kernel(
        TC, TO, CNT, CB, RB, PERM,
        L, pin_first, nchunks,
        K: tl.constexpr, BK: tl.constexpr, BLOCK: tl.constexpr, P: tl.constexpr,
    ):
        """1-launch prefix scan + core/remainder base + prefix fill for single-side cold k-means."""
        bh = tl.program_id(0).to(tl.int64)
        if pin_first > 0:
            p = tl.arange(0, P)
            tl.store(PERM + bh * L + p, p.to(tl.int32), mask=p < pin_first)
        k = tl.arange(0, BK)
        m = k < K
        acc = tl.zeros([BK], dtype=tl.int32)
        for c in range(0, nchunks):
            idx = (bh * nchunks + c) * K + k
            v = tl.load(TC + idx, mask=m, other=0)
            tl.store(TO + idx, acc, mask=m)
            acc += v
        tl.store(CNT + bh * K + k, acc, mask=m)
        full = (acc // BLOCK) * BLOCK
        rem = acc - full
        tot_core = tl.sum(full, axis=0)
        cb = tl.cumsum(full, axis=0) - full
        rb = tot_core + tl.cumsum(rem, axis=0) - rem
        tl.store(CB + bh * K + k, cb, mask=m)
        tl.store(RB + bh * K + k, rb, mask=m)

    @triton.jit
    def _single_bitonic_scatter_kernel(
        LAB, TO, CNT, CB, RB, PERM, TOK_IDX,
        Lv, L, pin_first, nchunks,
        K: tl.constexpr, CHUNK: tl.constexpr, SHIFT: tl.constexpr, BLOCK: tl.constexpr,
        HAS_IDX: tl.constexpr = False,
    ):
        """1-launch single-side bitwise-exact in-register bitonic stable aligned scatter (optional TOK_IDX remap)."""
        cid = tl.program_id(0)
        bh = tl.program_id(1).to(tl.int64)
        r0 = cid * CHUNK
        idx = tl.arange(0, CHUNK)
        r = r0 + idx
        m = r < Lv
        lab = tl.load(LAB + bh * Lv + r, mask=m, other=K)
        sp = tl.sort((lab << SHIFT) | idx)
        s_lab = sp >> SHIFT
        s_idx = sp & (CHUNK - 1)
        valid = s_lab < K
        _, run_start = tl.associative_scan((s_lab, idx), axis=0, combine_fn=_seg_first_op)
        rank_in_chunk = idx - run_start
        pos_in_c = tl.load(TO + (bh * nchunks + cid) * K + s_lab, mask=valid, other=0) + rank_in_chunk
        cnt = tl.load(CNT + bh * K + s_lab, mask=valid, other=0)
        full = (cnt // BLOCK) * BLOCK
        is_rem = pos_in_c >= full
        dst = tl.where(
            is_rem,
            tl.load(RB + bh * K + s_lab, mask=valid, other=0) + (pos_in_c - full),
            tl.load(CB + bh * K + s_lab, mask=valid, other=0) + pos_in_c,
        )
        local_pos = (r0 + s_idx).to(tl.int32)
        if HAS_IDX:
            val = tl.load(TOK_IDX + local_pos, mask=valid, other=0)
        else:
            val = local_pos + pin_first
        tl.store(PERM + bh * L + pin_first + dst.to(tl.int64), val, mask=valid)

    @triton.jit
    def _kmeans_means_from_aligned_perm_kernel(
        X, PERM, CB, RB, CNT, OLD_C, NEW_C,
        L, K, H, pin_first, sx_b, sx_l, sx_h,
        D: tl.constexpr, BLOCK: tl.constexpr, T: tl.constexpr,
    ):
        """1-launch deterministic cluster mean reading directly from aligned PERM (core + remainder)."""
        g = tl.program_id(0).to(tl.int64)
        bh = g // K
        b = bh // H
        h = bh % H
        n = tl.load(CNT + g)
        d = tl.arange(0, D)
        if n <= 0:
            old = tl.load(OLD_C + g * D + d)
            tl.store(NEW_C + g * D + d, old)
            return
        full = (n // BLOCK) * BLOCK
        rem = n - full
        base_x = X + b * sx_b + h * sx_h
        base_p = PERM + bh * L + pin_first
        acc = tl.zeros([D], dtype=tl.float32)
        if full > 0:
            c0 = tl.load(CB + g).to(tl.int64)
            for p in range(0, full, T):
                off = p + tl.arange(0, T)
                m = off < full
                tok = tl.load(base_p + c0 + off, mask=m, other=0).to(tl.int64)
                xv = tl.load(base_x + tok[:, None] * sx_l + d[None, :], mask=m[:, None], other=0.0).to(tl.float32)
                acc += tl.sum(xv, axis=0)
        if rem > 0:
            r0 = tl.load(RB + g).to(tl.int64)
            for p in range(0, rem, T):
                off = p + tl.arange(0, T)
                m = off < rem
                tok = tl.load(base_p + r0 + off, mask=m, other=0).to(tl.int64)
                xv = tl.load(base_x + tok[:, None] * sx_l + d[None, :], mask=m[:, None], other=0.0).to(tl.float32)
                acc += tl.sum(xv, axis=0)
        mean = (acc / n.to(tl.float32)).to(NEW_C.dtype.element_ty)
        tl.store(NEW_C + g * D + d, mean)


__all__ = [
    "compute_cov_metric",
    "cov_aligned_kmeans",
    "tour_order_centroids_mahal",
]
