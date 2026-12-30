"""Partitions: how query and key tokens are grouped into blocks. q, k, v are [B, L, H, D] in original order; each
returns the layout of both sides (``SideLayout``, ``layout.py``) and, where it already has them, the rows in permuted
order.

| component | signature | blocks |
|---|---|---|
| ``fixed_side`` (``layout.py``) | ``(L, block, device) -> SideLayout`` | fixed raster blocks, no permutation |
| ``segment_means`` | ``(x [B, L, D], n) -> [B, n, D]`` | means of ``n`` equal consecutive runs of rows (used by ``kmeans(init="segments")``) |
| ``kmeans`` | ``(q, k, num_q, num_k, iters, q_centroids, k_centroids, init, v=None, rows=False, head_major=False, impl="triton", q_weight=None, k_weight=None) -> (side_q, side_k, q_centroids, k_centroids[, v_means][, q_rows, k_rows[, v_rows]])`` | one variable Euclidean cluster per head; centroids [B*H, n, D] model dtype (warm start); optional diagonal channel weights ``q_weight``/``k_weight`` (centroids and rows stay unscaled); with ``v``, fp32 means of v; with ``rows`` (True or ``"q"``/``"qkv"``), permuted rows |
| ``pddp_perm`` | ``(q, block_q=128, pow_iters=4, proj_dim=None, weight=None, metric=None, impl="exact") -> int32 [B, H, L]`` | Q reordered so each fixed block is a PDDP leaf (``impl="exact"`` or ``"triton"``); optional diagonal ``weight`` ``[B, H, D]``/``[B*H, D]`` or full PSD Mahalanobis ``metric`` ``[B, H, D, D]``/``[B*H, D, D]`` |
| ``balanced_pddp_perm`` | ``(q, *, block_q=128, proj_dim=32, pow_iters=6, weight=None, metric=None, cached_w_proj=None) -> (int32 [B, H, L], w_proj)`` | balanced PDDP (principal-direction recursive bisection) with 2-pass radix-histogram exact median, optional diagonal ``weight`` or full PSD ``metric``, and optional cross-step basis ``cached_w_proj`` reuse |
| ``pddp_group_perm`` | ``(x [BH, N, D], C=128, pow_iters=4, seed=0, proj_dim=None, gram_identity=False) -> int64 [BH, N]`` | balanced PDDP (recursive principal-direction bisection) without per-level host syncs |
| ``cross_rms_weight`` | ``(x [B, L, H, D], power=0.5) -> fp32 [B, H, D]`` | normalized per-channel RMS of ``x`` raised to ``power`` (mean 1 over ``D``) for attention-aligned channel weighting before any partitioner |
"""

from __future__ import annotations

import math

import torch
from torch import Tensor

from magi_sparse.protect.se.harness.errors import Refused
from magi_sparse.protect.se.lib.core.layout import (
    SideLayout,
    block_mean,
    fixed_side,
    head_major,
    permute_rows,
    stable_counting_sort,
    varlen_side,
)

try:  # GPU environments; torch paths serve the rest
    import triton
    import triton.language as tl
except ImportError:
    triton = None

_PDDP_LEVELS: dict = {}  # (BH, N, C, device) -> per-level index tensors of pddp_group_perm (static)
_PDDP_FAST_TREES: dict = {}  # (N, C, device) -> per-level (nodes, maxlen, starts, lens, node_ids) (static)
_PDDP_INIT_U: dict = {}  # (BH, D, P, device) -> fixed deterministic initial subspace matrix (shape-only)
_PDDP_BAL_PLANS: dict = {}  # (L, block_q, device, chunk, small_max) -> static balanced PDDP tree plan
TOL = 1e-4  # official k-means convergence tolerance

def _triton(x: Tensor) -> bool:
    return triton is not None and x.is_cuda


# --- row gathers -------------------------------------------------------------------------------------------------

def _gather_rows(src: Tensor, idx: Tensor, pad: bool = False) -> Tensor:
    """out [S, n, W] contiguous, out[s, i] = src[s, idx[s, i]] for src [S, R, W] (any strides, last dim contiguous)
    and idx int [S | 1, n] (last dim contiguous); with ``pad``, entries >= R give zero rows. One pass at copy
    bandwidth (torch's index_select and gather of these shapes ran at 0.6 TB/s on an H200)."""
    S, R, W = src.shape
    n = idx.shape[-1]
    if not _triton(src) or src.stride(-1) != 1 or idx.stride(-1) != 1:
        ii = idx.long().expand(S, n)
        out = torch.gather(src, 1, ii.clamp(max=R - 1).unsqueeze(-1).expand(S, n, W))
        return torch.where((ii < R).unsqueeze(-1), out, 0) if pad else out
    out = torch.empty(S, n, W, dtype=src.dtype, device=src.device)
    bw = min(triton.next_power_of_2(W), 1024)
    rows = max(1, 4096 // bw)
    _rows_kernel[(triton.cdiv(n, rows), triton.cdiv(W, bw), S)](
        src, idx, out, n, W, R, src.stride(0), src.stride(1), idx.stride(0) if idx.shape[0] > 1 else 0,
        PAD=pad, ROWS=rows, BW=bw, num_warps=4)
    return out


# --- k-means -----------------------------------------------------------------------------------------------------

def segment_means(x: Tensor, n: int) -> Tensor:
    """[B, n, D] means of n equal runs of consecutive rows of x [B, L, D] (the last L mod n rows are left out)."""
    B, L, D = x.shape
    run = L // n
    if run < 1:
        raise ValueError(f"cannot take {n} segments of {L} tokens")
    return x[:, :n * run].reshape(B, n, run, D).mean(2, dtype=torch.float32).to(x.dtype)


def _bh(x: Tensor) -> Tensor:
    """[B, L, H, D] -> [B * H, L, D] (a view for B = 1)."""
    B, L, H, D = x.shape
    return x.transpose(1, 2).reshape(B * H, L, D)


def _gpu(x: Tensor) -> bool:
    return _triton(x) and x.stride(-1) == 1


def _norm_weight(weight: Tensor, B: int, H: int, D: int, device) -> Tensor:
    """Validate and reshape diagonal channel weights ``[B, H, D]`` or ``[B*H, D]`` -> fp32 ``[B*H, 1, D]``."""
    if weight.shape == (B, H, D):
        w = weight.reshape(B * H, 1, D)
    elif weight.shape == (B * H, D):
        w = weight.reshape(B * H, 1, D)
    else:
        raise Refused(f"channel weight shape {tuple(weight.shape)} must be {(B, H, D)} or {(B * H, D)}")
    return w.to(device=device, dtype=torch.float32).contiguous()


def _metric_sqrt(metric: Tensor, B: int, H: int, D: int, device) -> Tensor:
    """Validate PSD Mahalanobis metric ``[B, H, D, D]`` or ``[B*H, D, D]`` and return symmetric fp32 ``M^{1/2}`` ``[BH, D, D]``."""
    if metric.shape == (B, H, D, D):
        m = metric.reshape(B * H, D, D)
    elif metric.shape == (B * H, D, D):
        m = metric
    else:
        raise Refused(f"metric shape {tuple(metric.shape)} must be {(B, H, D, D)} or {(B * H, D, D)}")
    m = m.to(device=device, dtype=torch.float32)
    if not torch.isfinite(m).all():
        raise Refused("metric must be finite")
    m = 0.5 * (m + m.transpose(-1, -2))
    evals, evecs = torch.linalg.eigh(m)
    scale = evals.amax(dim=-1).clamp_min(1.0)
    if (evals.amin(dim=-1) < -1e-3 * scale).any():
        raise Refused("metric must be positive semidefinite")
    s = evals.clamp_min(0.0).sqrt()
    return torch.bmm(evecs * s.unsqueeze(1), evecs.transpose(-1, -2)).contiguous()


def _assign(x: Tensor, c: Tensor, labels: Tensor, stop: Tensor, w2: Tensor | None = None) -> None:
    """labels int32 [BH, L] <- the nearest centroid (c [BH, K, D]) of each token of x [B, L, H, D], unless
    ``stop``: argmin of ``|w*c|^2 - 2 x.(w^2 c)`` (fp32; reduces to ``|c|^2 - 2 x.c`` when ``w2 is None``), the
    first index on ties. Never materializes a scaled copy of ``x``."""
    B, L, H, D = x.shape
    K = c.shape[1]
    use_triton = _gpu(x) and D >= 16 and (D & (D - 1)) == 0
    if w2 is None:
        csq = c.float().square().sum(-1)  # [BH, K]
        if not use_triton:
            s = csq.unsqueeze(1) - 2 * torch.bmm(_bh(x).float(), c.float().transpose(1, 2))
            labels.copy_(torch.where(stop, labels, s.argmin(-1).to(torch.int32)))  # argmin: the first index on ties
            return
        c2 = c * -2
    else:
        cf = c.float()
        csq = (cf.square() * w2).sum(-1)  # [BH, K]
        if not use_triton:
            s = csq.unsqueeze(1) - 2 * torch.bmm(_bh(x).float(), (cf * w2).transpose(1, 2))
            labels.copy_(torch.where(stop, labels, s.argmin(-1).to(torch.int32)))
            return
        c2 = (cf * (-2.0 * w2)).to(c.dtype).contiguous()
    _assign_kernel[(triton.cdiv(L, 128), B * H)](x, c2, csq, labels, stop.view(torch.uint8), L, K, H,
                                                 x.stride(0), x.stride(1), x.stride(2), D=D, BN=128, BK=32,
                                                 num_warps=4, num_stages=3)


def _cluster_means(x: Tensor, sidx: Tensor, offs: Tensor, labels: Tensor, K: int, old: Tensor | None,
                   rows: Tensor | None = None):
    """Means of the tokens of x [B, L, H, D] per (head, cluster): cluster g = bh * K + label holds tokens
    ``sidx[offs[g]:offs[g + 1]] - bh * L`` (labels int32 [BH, L] say the same). With ``old`` [BH, K, D]: (means in
    old's dtype, empty clusters keeping old, fp32 [BH * K] shift norms); without: fp32 means, empty clusters 0.
    ``rows`` [B, L, H, D]: also filled with x's rows in that order (``permute_rows``), from the same reads."""
    B, L, H, D = x.shape
    BH = B * H
    if not (_gpu(x) and D > 0 and (D & (D - 1)) == 0):
        sums = torch.zeros(BH, K, D, dtype=torch.float32, device=x.device)
        sums.scatter_add_(1, labels.long().unsqueeze(-1).expand(BH, L, D), _bh(x).float())
        n = (offs[1:] - offs[:-1]).view(BH, K, 1)
        mean = sums / n.clamp_min(1)
        if rows is not None:
            rows.copy_(permute_rows(x, (sidx.view(B, H, L) - torch.arange(BH, device=x.device).view(B, H, 1) * L)))
        if old is None:
            return mean
        new = torch.where(n > 0, mean.to(old.dtype), old)
        return new, (new.float() - old.float()).norm(dim=-1).flatten()
    out = torch.empty(BH, K, D, dtype=torch.float32 if old is None else old.dtype, device=x.device)
    shift = torch.empty(BH * K, dtype=torch.float32, device=x.device)
    r = rows if rows is not None else x
    _means_kernel[(BH * K,)](x, sidx, offs, out if old is None else old, out, shift, r, L, K, H, x.stride(0),
                             x.stride(1), x.stride(2), r.stride(0), r.stride(1), r.stride(2), D=D, T=32,
                             OLD=old is not None, ROWS=rows is not None, num_warps=4)
    return out if old is None else (out, shift)


def _sort_labels_csort(labels: Tensor, K: int, row_off: Tensor, end_off: Tensor) -> tuple[Tensor, Tensor]:
    """Convert ``stable_counting_sort(labels, K)`` output into flat ``(sidx int64 [BH*L], offs int64 [BH*K+1])``."""
    perm, _, offsets = stable_counting_sort(labels, K)
    sidx = (perm.to(torch.int64) + row_off).view(-1)
    start = (offsets[:, :-1].to(torch.int64) + row_off).view(-1)
    offs = torch.cat([start, end_off])
    return sidx, offs


def _lloyd(x: Tensor, K: int, iters: int, c: Tensor | None, rows: Tensor | None = None,
           weight: Tensor | None = None):
    """The official ``batch_kmeans_Euclid`` loop on the tokens of x [B, L, H, D], per (batch, head), without host
    syncs. Returns (labels int32 [BH, L], sidx int64 [BH * L]: flat token ids sorted by (head, label), stable; offs
    int64 [BH * K + 1]: where each (head, label) starts in sidx; centroids [BH, K, D]). ``rows``: filled with x's
    rows in cluster order by the last iteration. Optional diagonal channel ``weight`` (``[B, H, D]`` or ``[B*H, D]``)
    weights assignment distances while keeping returned centroids and ``rows`` in original unscaled coordinates."""
    B, L, H, D = x.shape
    BH = B * H
    if iters < 1:
        raise ValueError("kmeans needs at least one iteration")
    w2 = _norm_weight(weight, B, H, D, x.device).square() if weight is not None else None
    if c is None:  # as official: random tokens from the default generator
        idx = torch.randint(0, L, (BH, K), device=x.device)
        c = torch.gather(_bh(x), 1, idx[..., None].expand(-1, -1, D))
    c = c.reshape(BH, K, D).contiguous()
    labels = torch.empty(BH, L, dtype=torch.int32, device=x.device)
    use_csort = _gpu(x) and K <= 4096
    if use_csort:
        row_off = torch.arange(BH, device=x.device, dtype=torch.int64).view(BH, 1) * L
        end_off = torch.full((1,), BH * L, dtype=torch.int64, device=x.device)
    else:
        base = torch.arange(BH, device=x.device, dtype=torch.int32).view(BH, 1) * K
        bins = torch.arange(BH * K + 1, device=x.device, dtype=torch.int32)
    stop = torch.zeros((), dtype=torch.bool, device=x.device)
    for it in range(iters):
        _assign(x, c, labels, stop, w2=w2)
        if use_csort:
            sidx, offs = _sort_labels_csort(labels, K, row_off, end_off)
        else:
            skeys, sidx = torch.sort((labels + base).view(-1), stable=True)
            offs = torch.searchsorted(skeys, bins)
        new, shift = _cluster_means(x, sidx, offs, labels, K, c, rows if it == iters - 1 else None)
        stop = stop | (shift.amax() < TOL)
        c = torch.where(stop, c, new)  # as official: on convergence, the centroids it assigned with
    return labels, sidx, offs, c


def _side(sidx: Tensor, offs: Tensor, B: int, H: int, L: int, K: int) -> SideLayout:
    BH = B * H
    row = torch.arange(BH, device=sidx.device).view(BH, 1)
    perm = (sidx.view(BH, L) - row * L).to(torch.int32).view(B, H, L)
    start = (offs[:-1].view(BH, K) - row * L).to(torch.int32)
    offsets = torch.cat([start, torch.full_like(start[:, :1], L)], 1).view(B, H, K + 1)
    return SideLayout(perm=perm, offsets=offsets, block=None)


def kmeans(q: Tensor, k: Tensor, num_q: int, num_k: int, iters: int, q_centroids: Tensor | None = None,
           k_centroids: Tensor | None = None, init: str = "random", v: Tensor | None = None, rows: bool | str = False,
           head_major: bool = False, impl: str = "triton",
           q_weight: Tensor | None = None, k_weight: Tensor | None = None):
    """SVG2 / SVG-EAR semantic clustering (official ``batch_kmeans_Euclid``) of q and k [B, L, H, D], each per (batch,
    head), from the given centroids (warm start) or, without them, from ``init``: ``random`` (random tokens, as
    official) or ``segments`` (the means of equal runs of consecutive tokens: deterministic, and already close for
    video tokens). Returns (side_q, side_k, q_centroids, k_centroids): blocks ordered by cluster label (the tokens of
    a cluster in increasing order), centroids [B * H, n, D] in the model dtype (the block means of the clusters, as
    the official code uses them, unless it stopped on convergence; keep them to warm-start the next call).

    Options, each adding values to the return in this order:

    - ``v`` [B, L, H, D]: the fp32 means of v over the K clusters [B, H, num_k, D] (empty clusters 0;
      ``layout.block_mean`` of the permuted v).
    - ``rows``: q_rows, k_rows (and v_rows with ``v``), [B, L, H, D] in their side's order, equal to
      ``layout.permute_rows``: written by the last iteration's pass that already reads every row in cluster order.
      A string names the tensors that get rows (``"q"``, ``"qk"``, ...; True: all). With ``head_major`` the rows are
      written into contiguous [B, H, L, D] buffers and returned as their [B, L, H, D] views (``layout.head_major``
      of them is free: no copy for kernels that read head-major rows).
    - ``q_weight``, ``k_weight``: optional diagonal channel weights ``[B, H, D]`` or ``[B*H, D]`` (e.g. from
      ``cross_rms_weight``); assignment minimizes ``sum_d w_d^2 (x_d - c_d)^2`` with zero scaled copy of ``x`` on
      CUDA, while centroids and ``rows`` stay in the original unscaled space.

    ``impl``: ``triton`` (Triton kernels on GPU, deterministic PyTorch path on CPU)."""
    B, Lq, H, D = q.shape
    Lk = k.shape[1]
    if impl != "triton":
        raise Refused(f"kmeans impl must be 'triton', got {impl!r}")
    if init == "segments":
        if q_centroids is None:
            q_centroids = segment_means(_bh(q), num_q)
        if k_centroids is None:
            k_centroids = segment_means(_bh(k), num_k)
    q_rows, k_rows, v_rows = (_rows_buffer(x, head_major) if x is not None and rows and (rows is True or n in rows)
                              else None for x, n in ((q, "q"), (k, "k"), (v, "v")))
    _, qi, qo, qc = _lloyd(q, num_q, iters, q_centroids, q_rows, weight=q_weight)
    kl, ki, ko, kc = _lloyd(k, num_k, iters, k_centroids, k_rows, weight=k_weight)
    out = (_side(qi, qo, B, H, Lq, num_q), _side(ki, ko, B, H, Lk, num_k), qc, kc)
    if v is not None:
        out += (_cluster_means(v, ki, ko, kl, num_k, None, v_rows).view(B, H, num_k, D),)
    return out + tuple(x for x in (q_rows, k_rows, v_rows) if x is not None)


def _rows_buffer(x: Tensor, head_major: bool) -> Tensor:
    """An empty [B, L, H, D] buffer for x's rows: x's layout, or a view of a contiguous [B, H, L, D] one."""
    if not head_major:
        return torch.empty_like(x)
    B, L, H, D = x.shape
    return torch.empty(B, H, L, D, dtype=x.dtype, device=x.device).transpose(1, 2)


# --- PDDP (Principal Direction Divisive Partitioning) ------------------------------------------------------------

def _pddp_levels(BH: int, N: int, C: int, device):
    """The index tensors of every level of ``pddp_group_perm`` (they depend on the shape only), built once."""
    key = (BH, N, C, str(device))
    if key in _PDDP_LEVELS:
        return _PDDP_LEVELS[key]
    levels, ranges = [], [(0, -(-N // C))]
    while any(hi - lo > 1 for lo, hi in ranges):
        starts = torch.tensor([lo * C for lo, hi in ranges])
        sizes = torch.tensor([min(hi * C, N) for lo, hi in ranges]) - starts
        nodes, maxlen = len(ranges), int(sizes.max())
        ar = torch.arange(maxlen)
        valid = ar.unsqueeze(0) < sizes.unsqueeze(1)
        pos = torch.where(valid, starts.unsqueeze(1) + ar.unsqueeze(0), 0).reshape(1, -1)
        flat = valid.reshape(1, -1)
        full = bool(flat.all())
        cnt = valid.sum(1, keepdim=True).clamp(min=1).float().repeat(BH, 1)  # (M, 1): the official vmask sum
        keep = pos[:, flat[0]]
        dev = [t.to(device) for t in (pos, flat, cnt, keep, torch.nonzero(flat[0]).flatten())]
        levels.append((nodes, maxlen, dev[0].expand(BH, -1), None if full else dev[1].expand(BH, -1), dev[2],
                       dev[3].expand(BH, -1), None if full else dev[4]))
        ranges = [r for lo, hi in ranges
                  for r in ([(lo, hi)] if hi - lo <= 1 else [(lo, lo + (hi - lo) // 2), (lo + (hi - lo) // 2, hi)])]
    _PDDP_LEVELS.clear()
    _PDDP_LEVELS[key] = levels
    return levels


@torch.no_grad()
def pddp_group_perm(x: Tensor, C: int = 128, pow_iters: int = 4, seed: int = 0, proj_dim: int | None = None,
                    *, gram_identity: bool = False) -> Tensor:
    """Balanced PDDP (Principal Direction Divisive Partitioning into leaves of ``C`` rows; ``x [BH, N, D]``,
    any strides). Builds level indices once (no host syncs or host-to-device copies per level) and gathers node rows
    in one pass (no padded copy of ``x``). With ``gram_identity``, form XᵀX in input precision and subtract
    the FP32 mean term instead of materializing FP32 centered rows. Returns int64 ``[BH, N]``."""
    BH, N, D = x.shape
    device = x.device
    perm = torch.arange(N, device=device).unsqueeze(0).expand(BH, N).contiguous()
    if N <= C:
        return perm
    if proj_dim is not None and proj_dim < D:
        if proj_dim <= 0:
            raise ValueError(f"proj_dim must be positive, got {proj_dim}")
        xf = x.float()
        xc = xf - xf.mean(dim=1, keepdim=True)
        G = torch.bmm(xc.transpose(1, 2), xc)
        gen_p = torch.Generator(device=device)
        gen_p.manual_seed(seed)
        Q, _ = torch.linalg.qr(torch.randn(BH, D, proj_dim, device=device, generator=gen_p))
        for _ in range(2):
            Q, _ = torch.linalg.qr(torch.bmm(G, Q))
        x = torch.bmm(xf, Q).to(x.dtype)
        D = proj_dim
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    for nodes, maxlen, pos, flat, cnt, keep, keep_cols in _pddp_levels(BH, N, C, device):
        M = BH * nodes
        ids = perm.gather(1, pos)
        if flat is not None:
            ids = torch.where(flat, ids, torch.full_like(ids, N))  # padding: a zero row
        Xg = _gather_rows(x, ids, pad=True).view(M, maxlen, D)
        ids = ids.view(M, maxlen)
        with torch.amp.autocast(device_type=device.type, enabled=False):
            if gram_identity:
                # Gathered padding is zero. Only real rows contribute to cnt.
                s = Xg.sum(1, dtype=torch.float32)
                G = torch.bmm(Xg.mT, Xg).float()
                G -= s.unsqueeze(2) * s.unsqueeze(1) / cnt.unsqueeze(2)
            else:
                Xf = Xg.float()
                s = Xf.sum(1)
                mu = s / cnt.clamp(min=1).view(M, 1)
                Xc = Xf - mu.unsqueeze(1)
                if flat is not None:
                    Xc = Xc * flat.reshape(M, maxlen, 1).to(Xc.dtype)
                G = torch.bmm(Xc.transpose(1, 2), Xc)
        vec = torch.randn(M, D, device=device, generator=gen)
        vec /= vec.norm(dim=-1, keepdim=True).clamp(min=1e-12)
        for _ in range(pow_iters):
            vec = torch.bmm(G, vec.unsqueeze(-1)).squeeze(-1)
            vec /= vec.norm(dim=-1, keepdim=True).clamp(min=1e-12)
        a = torch.bmm(Xg, vec.to(Xg.dtype).unsqueeze(-1)).squeeze(-1).float()
        if flat is not None:
            a = torch.where(flat.reshape(M, maxlen), a, torch.full_like(a, float("inf")))
        ids_sorted = ids.gather(1, a.argsort(dim=1)).view(BH, nodes * maxlen)
        if keep_cols is not None:
            ids_sorted = ids_sorted.index_select(1, keep_cols)
        perm = perm.scatter(1, keep, ids_sorted)
    return perm


def _pddp_fast_tree(N: int, C: int, device):
    """Static balanced binary bisection tree for ``_fast_pddp_perm_cuda`` (built once per ``(N, C, device)``)."""
    key = (N, C, str(device))
    cached = _PDDP_FAST_TREES.get(key)
    if cached is not None:
        return cached
    levels = []
    ranges = [(0, -(-N // C))]
    while any(hi - lo > 1 for lo, hi in ranges):
        starts = [lo * C for lo, hi in ranges]
        lens = [min(hi * C, N) - lo * C for lo, hi in ranges]
        maxlen = max(lens)
        node_ids = torch.empty(N, dtype=torch.int32)
        for ni, (st, ln) in enumerate(zip(starts, lens)):
            node_ids[st:st + ln] = ni
        levels.append((
            len(ranges), maxlen,
            torch.tensor(starts, dtype=torch.int32, device=device),
            torch.tensor(lens, dtype=torch.int32, device=device),
            node_ids.to(device),
        ))
        ranges = [r for lo, hi in ranges
                  for r in ([(lo, hi)] if hi - lo <= 1 else [(lo, lo + (hi - lo) // 2), (lo + (hi - lo) // 2, hi)])]
    if len(_PDDP_FAST_TREES) > 16:
        _PDDP_FAST_TREES.clear()
    _PDDP_FAST_TREES[key] = levels
    return levels


@torch.no_grad()
def _fast_pddp_perm_cuda(
    q: Tensor,
    block_q: int,
    pow_iters: int,
    proj_dim: int,
    weight: Tensor | None,
    metric: Tensor | None = None,
) -> Tensor:
    """Fast Triton balanced PDDP (recursive principal-direction bisection) on CUDA without cuSOLVER QR or Gram
    matrices at deep levels.

    Uses 2-step stabilized ``[BH, P, P]`` ``eigh`` subspace iteration + Rayleigh-Ritz rotation (avoiding any
    ``[BH, L, D]`` weighted copy and providing the exact Level-0 principal component directly), followed by L2-resident
    Triton centered power-iteration and ``tl.sort`` splits for node sizes ``<= 1024``.
    """
    B, L, H, D = q.shape
    BH = B * H
    dev = q.device
    if L <= block_q:
        return torch.arange(L, dtype=torch.int32, device=dev).view(1, 1, L).expand(B, H, L).contiguous()

    q_hm = head_major(q).view(BH, L, D)
    stride = max(1, L // 4096)
    with torch.amp.autocast(device_type=dev.type, enabled=False):
        qf = q_hm[:, ::stride, :].float()
        qc = qf - qf.mean(dim=1, keepdim=True)
        G = torch.bmm(qc.transpose(1, 2), qc) * float(stride)
    w_bh = None
    l_mat = None
    if metric is not None:
        l_mat = _metric_sqrt(metric, B, H, D, dev)
        G = torch.bmm(torch.bmm(l_mat, G), l_mat)
    elif weight is not None:
        w_bh = _norm_weight(weight, B, H, D, dev).squeeze(1)  # [BH, D]
        G = G * (w_bh.unsqueeze(2) * w_bh.unsqueeze(1))

    if proj_dim >= D:
        _, U = torch.linalg.eigh(G)
        eff_p = D
        top_col = eff_p - 1
    else:
        ukey = (BH, D, proj_dim, str(dev))
        U_init = _PDDP_INIT_U.get(ukey)
        if U_init is None:
            gen = torch.Generator(device=dev)
            gen.manual_seed(0)
            U_init = torch.randn(BH, D, proj_dim, device=dev, generator=gen)
            if len(_PDDP_INIT_U) > 16:
                _PDDP_INIT_U.clear()
            _PDDP_INIT_U[ukey] = U_init
        # Put exact top-1 PC in col 0 via 4 fast pure-cuBLAS power iterations (zero cuSOLVER!)
        v0 = G.diagonal(dim1=1, dim2=2).clamp_min(0.0).sqrt() + 1e-6
        v0 = v0 / v0.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        for _ in range(4):
            v0 = torch.bmm(G, v0.unsqueeze(-1)).squeeze(-1)
            v0 = v0 / v0.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        U = U_init.clone()
        U[:, :, 0] = v0
        U_orth = torch.empty_like(U)
        for _ in range(2):
            Z = torch.bmm(G, U)
            _pddp_mgs_orthonorm_kernel[(BH,)](Z, U_orth, D=D, P=proj_dim, num_warps=4)
            U, U_orth = U_orth, U
        eff_p = proj_dim
        top_col = 0

    if l_mat is not None:
        U = torch.bmm(l_mat, U)
    elif w_bh is not None:
        U = U * w_bh.unsqueeze(2)
    xp = torch.bmm(q_hm, U.to(q.dtype).contiguous()).contiguous()
    xp_buf = torch.empty_like(xp)
    perm = torch.arange(L, dtype=torch.int32, device=dev).unsqueeze(0).expand(BH, L).contiguous()
    perm_buf = torch.empty_like(perm)
    a_buf = torch.empty((BH, L), dtype=torch.float32, device=dev)
    key_i32 = torch.empty((BH, L), dtype=torch.int32, device=dev)
    key_i64: Tensor | None = None

    levels = _pddp_fast_tree(L, block_q, dev)
    for li, (nodes, maxlen, starts, lens, node_ids) in enumerate(levels):
        is_last = li == len(levels) - 1
        if li == 0 and maxlen > 1024:
            idx = torch.argsort(xp[:, :, top_col], dim=1)
            _pddp_gather_perm_x_kernel[(triton.cdiv(L, 256), BH)](
                xp, perm, idx, xp_buf, perm_buf, L,
                xp.stride(0), xp.stride(1), P=eff_p, BLOCK_N=256, num_warps=4,
            )
            perm, perm_buf = perm_buf, perm
            xp, xp_buf = xp_buf, xp
        elif maxlen <= 1024:
            max_m = max(128, 1 << (maxlen - 1).bit_length())
            _pddp_node_split_kernel[(BH * nodes,)](
                xp, perm, xp_buf, perm_buf,
                starts, lens, nodes, L,
                xp.stride(0), xp.stride(1), perm.stride(0),
                P=eff_p, MAX_M=max_m, POW_ITERS=pow_iters, WRITE_X=not is_last,
                num_warps=4 if max_m <= 512 else 8,
            )
            perm, perm_buf = perm_buf, perm
            if not is_last:
                xp, xp_buf = xp_buf, xp
        else:
            _pddp_node_proj_large_kernel[(BH * nodes,)](
                xp, a_buf, starts, lens, nodes,
                xp.stride(0), xp.stride(1), a_buf.stride(0),
                P=eff_p, BLOCK_N=256, POW_ITERS=pow_iters, num_warps=4,
            )
            if nodes <= 16:
                _pddp_pack_sort_key_i32_kernel[(triton.cdiv(L, 1024), BH)](
                    a_buf, node_ids, key_i32, L, a_buf.stride(0), BLOCK_N=1024, num_warps=4,
                )
                idx = torch.argsort(key_i32, dim=1)
            else:
                if key_i64 is None:
                    key_i64 = torch.empty((BH, L), dtype=torch.int64, device=dev)
                _pddp_pack_sort_key_kernel[(triton.cdiv(L, 1024), BH)](
                    a_buf, node_ids, key_i64, L, a_buf.stride(0), BLOCK_N=1024, num_warps=4,
                )
                idx = torch.argsort(key_i64, dim=1)
            _pddp_gather_perm_x_kernel[(triton.cdiv(L, 256), BH)](
                xp, perm, idx, xp_buf, perm_buf, L,
                xp.stride(0), xp.stride(1), P=eff_p, BLOCK_N=256, num_warps=4,
            )
            perm, perm_buf = perm_buf, perm
            xp, xp_buf = xp_buf, xp
    return perm.view(B, H, L)


def pddp_perm(q: Tensor, block_q: int = 128, pow_iters: int = 4, proj_dim: int | None = None,
              weight: Tensor | None = None, metric: Tensor | None = None, impl: str = "exact") -> Tensor:
    """Tile-aligned PDDP query grouping (recursive principal-direction bisection): int32 ``[B, H, L]``, each fixed
    block of ``block_q`` permuted queries one PDDP leaf. Accepts either optional diagonal channel ``weight``
    (``[B, H, D]`` or ``[B*H, D]``, e.g. from ``cross_rms_weight``) OR full PSD Mahalanobis ``metric``
    (``[B, H, D, D]`` or ``[B*H, D, D]``, e.g. from ``compute_cov_metric``), transforming the working projection
    without mutating ``q``.

    ``impl="exact"`` runs ``pddp_group_perm``; ``impl="triton"`` uses fast stabilized subspace projection +
    L2-resident Triton recursive bisection on CUDA (power-of-two ``proj_dim <= 64``, default ``16``; falls back
    cleanly to ``pddp_group_perm`` on CPU or unsupported dims).
    """
    if impl not in ("exact", "triton"):
        raise Refused(f"pddp_perm: impl must be 'exact' or 'triton', got {impl!r}")
    if weight is not None and metric is not None:
        raise Refused("pddp_perm: pass at most one of weight and metric")
    B, L, H, D = q.shape
    if impl == "triton":
        eff_p = 16 if proj_dim is None else int(proj_dim)
        if eff_p < 1:
            raise Refused(f"pddp_perm: proj_dim must be positive, got {proj_dim}")
        p_use = min(eff_p, D)
        if _gpu(q) and (p_use & (p_use - 1)) == 0 and (D & (D - 1)) == 0 and p_use <= 64 and pow_iters >= 1:
            return _fast_pddp_perm_cuda(q, block_q=block_q, pow_iters=pow_iters, proj_dim=p_use, weight=weight, metric=metric)
        proj_dim = eff_p if eff_p < D else None
    qx = q.transpose(1, 2).reshape(B * H, L, D)
    if metric is not None:
        l_mat = _metric_sqrt(metric, B, H, D, q.device)
        qx = torch.bmm(qx.float(), l_mat).to(q.dtype)
    elif weight is not None:
        w = _norm_weight(weight, B, H, D, q.device)
        qx = (qx.float() * w).to(q.dtype)
    perm = pddp_group_perm(qx, C=block_q, pow_iters=pow_iters, proj_dim=proj_dim)
    return perm.view(B, H, L).to(torch.int32)


def _build_balanced_pddp_plan(L: int, block_q: int, device: torch.device, chunk: int = 512, small_max: int = 512):
    key = (L, block_q, str(device), chunk, small_max)
    if key in _PDDP_BAL_PLANS:
        return _PDDP_BAL_PLANS[key]
    n_leaves = (L + block_q - 1) // block_q
    ranges = [(0, n_leaves)]
    levels: list[dict] = []
    while any(hi - lo > 1 for lo, hi in ranges):
        splits, leaves, new_ranges = [], [], []
        for lo, hi in ranges:
            a, b = lo * block_q, min(hi * block_q, L)
            if hi - lo <= 1:
                leaves.append((a, b - a))
                new_ranges.append((lo, hi))
            else:
                mid = lo + (hi - lo) // 2
                splits.append((a, b - a, (mid - lo) * block_q))
                new_ranges.extend([(lo, mid), (mid, hi)])
        M = len(splits)
        max_len = max(s[1] for s in splits)
        if max_len > small_max:
            g_stride = 8 if max_len >= 4096 else (4 if max_len >= 1024 else 1)
            c_node, c_start, c_len, n_c0, n_c1, node_cnt_s = [], [], [], [], [], []
            for nid, (a, nlen, _) in enumerate(splits):
                n_c0.append(len(c_node))
                cnt_s = 0
                for off in range(0, nlen, chunk):
                    cl = min(chunk, nlen - off)
                    c_node.append(nid)
                    c_start.append(a + off)
                    c_len.append(cl)
                    cnt_s += (cl + g_stride - 1) // g_stride
                n_c1.append(len(c_node))
                node_cnt_s.append(cnt_s)
            levels.append(dict(
                small=False, M=M, NC=len(c_node), max_len=max_len, g_stride=g_stride,
                bc=triton.next_power_of_2(max(1, max(c1 - c0 for c0, c1 in zip(n_c0, n_c1)))),
                node_start=torch.tensor([s[0] for s in splits], dtype=torch.int32, device=device),
                node_len=torch.tensor([s[1] for s in splits], dtype=torch.int32, device=device),
                node_cnt_s=torch.tensor(node_cnt_s, dtype=torch.int32, device=device),
                left_tgt=torch.tensor([s[2] for s in splits], dtype=torch.int32, device=device),
                c_node=torch.tensor(c_node, dtype=torch.int32, device=device),
                c_start=torch.tensor(c_start, dtype=torch.int32, device=device),
                c_len=torch.tensor(c_len, dtype=torch.int32, device=device),
                n_c0=torch.tensor(n_c0, dtype=torch.int32, device=device),
                n_c1=torch.tensor(n_c1, dtype=torch.int32, device=device),
                leaf_start=torch.tensor([x[0] for x in leaves], dtype=torch.int32, device=device) if leaves else None,
                leaf_len=torch.tensor([x[1] for x in leaves], dtype=torch.int32, device=device) if leaves else None,
                n_leaves_pass=len(leaves),
            ))
        else:
            levels.append(dict(
                small=True, M=M, max_len=max_len, bn=triton.next_power_of_2(max(16, max_len)),
                node_start=torch.tensor([s[0] for s in splits], dtype=torch.int32, device=device),
                node_len=torch.tensor([s[1] for s in splits], dtype=torch.int32, device=device),
                leaf_start=torch.tensor([x[0] for x in leaves], dtype=torch.int32, device=device) if leaves else None,
                leaf_len=torch.tensor([x[1] for x in leaves], dtype=torch.int32, device=device) if leaves else None,
                n_leaves_pass=len(leaves),
            ))
        ranges = new_ranges
    _PDDP_BAL_PLANS[key] = levels
    return levels


def balanced_pddp_perm(
    q: Tensor,
    *,
    block_q: int = 128,
    proj_dim: int = 32,
    pow_iters: int = 6,
    weight: Tensor | None = None,
    metric: Tensor | None = None,
    cached_w_proj: Tensor | None = None,
) -> tuple[Tensor, Tensor | None]:
    """Exact-``block_q`` balanced PDDP (Principal Direction Divisive Partitioning) permutation
    ``([B, H, L] int32, w_proj)`` with optional basis reuse.

    Accepts either optional diagonal ``weight`` (``[B, H, D]`` / ``[B*H, D]``) OR full PSD Mahalanobis ``metric``
    (``[B, H, D, D]`` / ``[B*H, D, D]``, e.g. from ``compute_cov_metric``). When ``metric`` is supplied, projects
    into the top-``proj_dim`` variance directions under ``M`` via ``w_proj = M^{1/2} U_P`` so all downstream
    bisection kernels run unchanged at zero extra per-token cost.

    Uses 2-pass radix-histogram exact median partitioning + in-register ``tl.sort`` for small leaves on CUDA
    (``proj_dim in (16, 32, 64)``, ``block_q <= 256``), falling back to ``pddp_perm`` elsewhere.
    """
    if weight is not None and metric is not None:
        raise Refused("balanced_pddp_perm: pass at most one of weight and metric")
    B, L, H, D = q.shape
    BH = B * H
    dev = q.device
    if L <= block_q:
        if metric is not None:
            _metric_sqrt(metric, B, H, D, dev)
        elif weight is not None:
            _norm_weight(weight, B, H, D, dev)
        perm = torch.arange(L, device=dev, dtype=torch.int32).view(1, 1, L).expand(B, H, L).contiguous()
        return perm, cached_w_proj

    P = min(proj_dim, D)
    can_triton = _gpu(q) and q.stride(-1) == 1 and P in (16, 32, 64) and block_q <= 256
    if not can_triton:
        return pddp_perm(q, block_q=block_q, pow_iters=pow_iters, proj_dim=P if P < D else None, weight=weight, metric=metric), None

    q_hm = q.transpose(1, 2).reshape(BH, L, D)
    if cached_w_proj is not None and cached_w_proj.shape == (BH, D, P) and cached_w_proj.device == dev and cached_w_proj.dtype == q.dtype:
        w_proj = cached_w_proj
        col0_is_pc1 = False
    else:
        stride = max(1, L // 2048)
        xs = q_hm[:, ::stride, :].float()
        l_mat = None
        w = None
        if metric is not None:
            l_mat = _metric_sqrt(metric, B, H, D, dev)
            xs = torch.bmm(xs, l_mat)
        elif weight is not None:
            w = _norm_weight(weight, B, H, D, dev)
            xs = xs * w
        xs = xs - xs.mean(dim=1, keepdim=True)
        G = torch.bmm(xs.transpose(1, 2), xs)
        if P < D and (D & (D - 1)) == 0:
            # Zero-cuSOLVER fast subspace basis: col 0 = exact top-1 PC via power-iter, cols 1..P-1 via 2-step MGS
            ukey = (BH, D, P, str(dev))
            U_init = _PDDP_INIT_U.get(ukey)
            if U_init is None:
                gen = torch.Generator(device=dev)
                gen.manual_seed(0)
                U_init = torch.randn(BH, D, P, device=dev, generator=gen)
                if len(_PDDP_INIT_U) > 16:
                    _PDDP_INIT_U.clear()
                _PDDP_INIT_U[ukey] = U_init
            v0 = G.diagonal(dim1=1, dim2=2).clamp_min(0.0).sqrt() + 1e-6
            v0 = v0 / v0.norm(dim=-1, keepdim=True).clamp_min(1e-12)
            for _ in range(4):
                v0 = torch.bmm(G, v0.unsqueeze(-1)).squeeze(-1)
                v0 = v0 / v0.norm(dim=-1, keepdim=True).clamp_min(1e-12)
            U = U_init.clone()
            U[:, :, 0] = v0
            U_orth = torch.empty_like(U)
            for _ in range(2):
                Z = torch.bmm(G, U)
                _pddp_mgs_orthonorm_kernel[(BH,)](Z, U_orth, D=D, P=P, num_warps=4)
                U, U_orth = U_orth, U
            q_mat = U
        else:
            _, evecs = torch.linalg.eigh(G)
            q_mat = evecs[:, :, -P:].flip(-1)  # col 0 = top-1 PC
        if l_mat is not None:
            w_proj = torch.bmm(l_mat, q_mat).to(q.dtype).contiguous()
        elif w is not None:
            w_proj = (w.transpose(1, 2) * q_mat).to(q.dtype).contiguous()
        else:
            w_proj = q_mat.to(q.dtype).contiguous()
        col0_is_pc1 = True

    x_a = torch.bmm(q_hm, w_proj).contiguous()
    x_b = torch.empty_like(x_a)
    p_a = torch.arange(L, device=dev, dtype=torch.int32).unsqueeze(0).expand(BH, L).contiguous()
    p_b = torch.empty_like(p_a)

    chunk = 512
    levels = _build_balanced_pddp_plan(L, block_q, dev, chunk=chunk, small_max=1024)
    key_buf = torch.empty((BH, L), dtype=torch.uint16, device=dev)

    max_M_top = max((lv["M"] for lv in levels if not lv["small"]), default=1)
    max_NC = max((lv["NC"] for lv in levels if not lv["small"]), default=1)
    # Allocated zeroed once; self-cleared by consumer kernels (_bal_pc1_solve / _bal_find_*_med) to avoid per-level memsets.
    sum_x = torch.zeros((BH, max_M_top, P), dtype=torch.float32, device=dev)
    gram = torch.zeros((BH, max_M_top, P, P), dtype=torch.float32, device=dev)
    vec = torch.empty((BH, max_M_top, P), dtype=torch.float32, device=dev)
    h_coarse = torch.zeros((BH, max_M_top, 256), dtype=torch.int32, device=dev)
    h_fine = torch.zeros((BH, max_M_top, 256), dtype=torch.int32, device=dev)
    med_hi = torch.empty((BH, max_M_top), dtype=torch.int32, device=dev)
    rem_tgt = torch.empty((BH, max_M_top), dtype=torch.int32, device=dev)
    med_key = torch.empty((BH, max_M_top), dtype=torch.int32, device=dev)
    eq_quota = torch.empty((BH, max_M_top), dtype=torch.int32, device=dev)
    tot_lt = torch.empty((BH, max_M_top), dtype=torch.int32, device=dev)
    tot_eq = torch.empty((BH, max_M_top), dtype=torch.int32, device=dev)
    c_lt = torch.empty((BH, max_NC), dtype=torch.int32, device=dev)
    c_eq = torch.empty((BH, max_NC), dtype=torch.int32, device=dev)
    c_gt = torch.empty((BH, max_NC), dtype=torch.int32, device=dev)
    off_lt = torch.empty((BH, max_NC), dtype=torch.int32, device=dev)
    off_eq = torch.empty((BH, max_NC), dtype=torch.int32, device=dev)
    off_gt = torch.empty((BH, max_NC), dtype=torch.int32, device=dev)

    n_lv = len(levels)
    for li, lv in enumerate(levels):
        write_x = (li < n_lv - 1)
        if not lv["small"]:
            M, NC = lv["M"], lv["NC"]
            vec_v = vec.view(-1)[:BH * M * P].view(BH, M, P)
            hc_v = h_coarse.view(-1)[:BH * M * 256].view(BH, M, 256)
            hf_v = h_fine.view(-1)[:BH * M * 256].view(BH, M, 256)
            mh_v = med_hi.view(-1)[:BH * M].view(BH, M)
            rt_v = rem_tgt.view(-1)[:BH * M].view(BH, M)
            mk_v = med_key.view(-1)[:BH * M].view(BH, M)
            eq_v = eq_quota.view(-1)[:BH * M].view(BH, M)
            tl_v = tot_lt.view(-1)[:BH * M].view(BH, M)
            te_v = tot_eq.view(-1)[:BH * M].view(BH, M)
            clt_v = c_lt.view(-1)[:BH * NC].view(BH, NC)
            ceq_v = c_eq.view(-1)[:BH * NC].view(BH, NC)
            cgt_v = c_gt.view(-1)[:BH * NC].view(BH, NC)
            olt_v = off_lt.view(-1)[:BH * NC].view(BH, NC)
            oeq_v = off_eq.view(-1)[:BH * NC].view(BH, NC)
            ogt_v = off_gt.view(-1)[:BH * NC].view(BH, NC)
            use_col0 = (li == 0) and col0_is_pc1
            if not use_col0:
                s_v = sum_x.view(-1)[:BH * M * P].view(BH, M, P)
                g_v = gram.view(-1)[:BH * M * P * P].view(BH, M, P, P)
                _bal_gram_accum_kernel[(NC, BH)](
                    x_a, lv["c_node"], lv["c_start"], lv["c_len"], s_v, g_v,
                    L, M, P=P, CHUNK=chunk, STRIDE=lv["g_stride"], num_warps=4,
                )
                _bal_pc1_solve_kernel[(M, BH)](
                    s_v, g_v, lv["node_cnt_s"], vec_v, M, P=P, POW_ITERS=pow_iters, num_warps=4,
                )
            _bal_proj_coarse_hist_kernel[(NC, BH)](
                x_a, vec_v, lv["c_node"], lv["c_start"], lv["c_len"], key_buf, hc_v,
                L, M, P=P, CHUNK=chunk, COL0_ONLY=use_col0, num_warps=4,
            )
            _bal_find_coarse_med_kernel[(M, BH)](hc_v, lv["left_tgt"], mh_v, rt_v, M, num_warps=4)
            _bal_fine_hist_kernel[(NC, BH)](
                key_buf, lv["c_node"], lv["c_start"], lv["c_len"], mh_v, hf_v, L, M, CHUNK=chunk, num_warps=4,
            )
            _bal_find_exact_med_kernel[(M, BH)](hf_v, mh_v, rt_v, mk_v, eq_v, M, num_warps=4)
            _bal_chunk_count_kernel[(NC, BH)](
                key_buf, lv["c_node"], lv["c_start"], lv["c_len"], mk_v,
                clt_v, ceq_v, cgt_v, L, M, NC, CHUNK=chunk, num_warps=4,
            )
            _bal_chunk_scan_kernel[(M, BH)](
                lv["n_c0"], lv["n_c1"], clt_v, ceq_v, cgt_v,
                olt_v, oeq_v, ogt_v, tl_v, te_v, M, NC, BC=lv["bc"], num_warps=4,
            )
            _bal_scatter_partition_kernel[(NC, BH)](
                x_a, p_a, key_buf, x_b, p_b,
                lv["c_node"], lv["c_start"], lv["c_len"], lv["node_start"], lv["left_tgt"],
                mk_v, eq_v, tl_v, te_v, olt_v, oeq_v, ogt_v, L, M, NC, P=P, CHUNK=chunk, num_warps=4,
            )
        else:
            _bal_small_node_bisect_kernel[(lv["M"], BH)](
                x_a, p_a, x_b, p_b, key_buf, lv["node_start"], lv["node_len"],
                L, lv["M"], P=P, BN=lv["bn"], POW_ITERS=pow_iters, WRITE_X=write_x, num_warps=4,
            )
        if lv["n_leaves_pass"] > 0:
            _bal_copy_passthrough_kernel[(lv["n_leaves_pass"], BH)](
                x_a, p_a, x_b, p_b, lv["leaf_start"], lv["leaf_len"],
                L, P=P, BN=block_q, WRITE_X=write_x, num_warps=4,
            )
        x_a, x_b = x_b, x_a
        p_a, p_b = p_b, p_a

    return p_a.view(B, H, L).contiguous(), w_proj


def centered_std_weight(x: Tensor, power: float = 0.5, stride_l: int = 4) -> Tensor:
    """Mean-normalized channel std**power of strided [B,L,H,D] samples, FP32 [B,H,D]."""
    if x.ndim != 4 or stride_l < 1 or not math.isfinite(power):
        raise Refused("expected [B,L,H,D], a positive sample stride and finite power")
    if not x.numel():
        return x.new_ones((x.shape[0], x.shape[2], x.shape[3]), dtype=torch.float32)
    B, L, H, D = x.shape
    if x.is_cuda and triton is not None and x.stride(-1) == 1 and (D & (D - 1)) == 0 and D >= 16:
        w = torch.empty((B, H, D), dtype=torch.float32, device=x.device)
        _centered_std_weight_kernel[(B * H,)](
            x, w, L, H, stride_l,
            x.stride(0), x.stride(1), x.stride(2),
            0.5 * float(power),
            BLOCK_L=256, D=D, num_warps=4,
        )
        return w
    xs = x[:, ::stride_l].float()
    var = xs.var(dim=1, unbiased=False).clamp_min(1e-12)
    w = var.pow(0.5 * float(power))
    w = w / w.mean(dim=-1, keepdim=True).clamp_min(1e-12)
    return w.contiguous()


def cross_rms_weight(x: Tensor, power: float = 0.5) -> Tensor:
    """Diagonal attention-aligned channel weighting: per-channel RMS of ``x`` ``[B, L, H, D]`` normalized so mean
    weight over ``D`` is 1, then raised to ``power`` -> fp32 ``[B, H, D]``.

    With ``power == 0.0``, returns ones ``[B, H, D]``. On CUDA with power-of-two ``D`` runs a single fused Triton
    sum-of-squares pass (no fp32 temporary of ``x``); exact PyTorch fp32 path elsewhere.
    """
    if x.ndim != 4:
        raise Refused(f"cross_rms_weight: expected 4D [B, L, H, D], got shape {tuple(x.shape)}")
    B, L, H, D = x.shape
    if L == 0 or D == 0:
        raise Refused(f"cross_rms_weight: non-empty L and D required, got shape {tuple(x.shape)}")
    if power == 0.0:
        return torch.ones(B, H, D, dtype=torch.float32, device=x.device)
    if _gpu(x) and D == triton.next_power_of_2(D):
        ss = torch.zeros(B, H, D, dtype=torch.float32, device=x.device)
        CH = 2048
        _sum_sq_kernel[(B * H, triton.cdiv(L, CH))](
            x, ss, L, H, x.stride(0), x.stride(1), x.stride(2),
            CH=CH, D=D, num_warps=1,
        )
        rms = (ss / float(L)).sqrt()
    else:
        rms = x.float().square().mean(dim=1).sqrt()  # [B, H, D]
    normed = rms / rms.mean(dim=-1, keepdim=True).clamp_min(1e-6)
    out = normed if power == 1.0 else normed.pow(power)
    return out.contiguous()


# --- e-means / e-means-balanced (arXiv:2611.09501) ---------------------------------------------------------------


# --- kernels -----------------------------------------------------------------------------------------------------

if triton is not None:
    @triton.jit
    def _rows_kernel(src, idx, out, n, W, R, s_s, s_r, s_i, PAD: tl.constexpr, ROWS: tl.constexpr,
                     BW: tl.constexpr):
        s = tl.program_id(2).to(tl.int64)
        rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
        rm = rows < n
        i = tl.load(idx + s * s_i + rows, mask=rm, other=0).to(tl.int64)
        cols = tl.program_id(1) * BW + tl.arange(0, BW)
        m = rm[:, None] & (cols < W)[None, :]
        lm = m & (i < R)[:, None] if PAD else m
        val = tl.load(src + s * s_s + i[:, None] * s_r + cols[None, :], mask=lm, other=0.0)
        tl.store(out + (s * n + rows[:, None].to(tl.int64)) * W + cols[None, :], val, mask=m)

    @triton.jit
    def _assign_kernel(x, c2, csq, labels, stop, L, K, H, s_b, s_l, s_h, D: tl.constexpr, BN: tl.constexpr,
                       BK: tl.constexpr):
        # argmin_k |c_k|^2 + x.(-2 c_k) per token (c2 = -2 c, exact; |c|^2 is the dot's accumulator); per column slot
        # a running best (strict <: the earlier chunk on ties), then the smallest index among the slots at the
        # minimum: the first index overall
        if tl.load(stop) != 0:
            return
        bh = tl.program_id(1).to(tl.int64)
        base = x + (bh // H) * s_b + (bh % H) * s_h
        n = tl.program_id(0) * BN + tl.arange(0, BN)
        nm = n < L
        d = tl.arange(0, D)
        xt = tl.load(base + n[:, None].to(tl.int64) * s_l + d[None, :], mask=nm[:, None], other=0.0)
        best = tl.full([BN, BK], float("inf"), tl.float32)
        arg = tl.zeros([BN, BK], tl.int32)
        for k0 in range(0, K, BK):
            kk = k0 + tl.arange(0, BK)
            km = kk < K
            ct = tl.load(c2 + (bh * K + kk[:, None]) * D + d[None, :], mask=km[:, None], other=0.0)
            cs = tl.load(csq + bh * K + kk, mask=km, other=float("inf"))
            sc = tl.dot(xt, tl.trans(ct), tl.broadcast_to(cs[None, :], [BN, BK]))
            upd = sc < best
            best = tl.minimum(sc, best)
            arg = tl.where(upd, kk[None, :], arg)
        low = tl.min(best, 1)
        lab = tl.min(tl.where(best == low[:, None], arg, K), 1)
        tl.store(labels + bh * L + n, lab, mask=nm)

    @triton.jit
    def _assign_indexed_kernel(x, tok_idx, c2, csq, labels, stop, L, K, H, s_b, s_l, s_h,
                               D: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
        """Zero-copy indexed variant of _assign_kernel reading x[:, tok_idx[n]] directly."""
        if tl.load(stop) != 0:
            return
        bh = tl.program_id(1).to(tl.int64)
        base = x + (bh // H) * s_b + (bh % H) * s_h
        n = tl.program_id(0) * BN + tl.arange(0, BN)
        nm = n < L
        src = tl.load(tok_idx + n, mask=nm, other=0).to(tl.int64)
        d = tl.arange(0, D)
        xt = tl.load(base + src[:, None] * s_l + d[None, :], mask=nm[:, None], other=0.0)
        best = tl.full([BN, BK], float("inf"), tl.float32)
        arg = tl.zeros([BN, BK], tl.int32)
        for k0 in range(0, K, BK):
            kk = k0 + tl.arange(0, BK)
            km = kk < K
            ct = tl.load(c2 + (bh * K + kk[:, None]) * D + d[None, :], mask=km[:, None], other=0.0)
            cs = tl.load(csq + bh * K + kk, mask=km, other=float("inf"))
            sc = tl.dot(xt, tl.trans(ct), tl.broadcast_to(cs[None, :], [BN, BK]))
            upd = sc < best
            best = tl.minimum(sc, best)
            arg = tl.where(upd, kk[None, :], arg)
        low = tl.min(best, 1)
        lab = tl.min(tl.where(best == low[:, None], arg, K), 1)
        tl.store(labels + bh * L + n, lab, mask=nm)

    @triton.jit
    def _means_kernel(x, sidx, offs, old, out, shift, rows, L, K, H, s_b, s_l, s_h, r_b, r_l, r_h, D: tl.constexpr,
                      T: tl.constexpr, OLD: tl.constexpr, ROWS: tl.constexpr):
        g = tl.program_id(0).to(tl.int64)
        bh = g // K
        base = x + (bh // H) * s_b + (bh % H) * s_h
        rbase = rows + (bh // H) * r_b + (bh % H) * r_h
        start = tl.load(offs + g)
        end = tl.load(offs + g + 1)
        d = tl.arange(0, D)
        acc = tl.zeros([T, D], tl.float32)
        for r0 in range(start, end, T):
            r = r0 + tl.arange(0, T)
            m = r < end
            tok = tl.load(sidx + r, mask=m, other=0) - bh * L
            val = tl.load(base + tok[:, None] * s_l + d[None, :], mask=m[:, None], other=0.0)
            acc += val.to(tl.float32)
            if ROWS:
                tl.store(rbase + (r - bh * L)[:, None] * r_l + d[None, :], val, mask=m[:, None])
        cnt = end - start
        mean = tl.sum(acc, 0) / tl.maximum(cnt, 1).to(tl.float32)
        if OLD:
            o = tl.load(old + g * D + d)
            new = tl.where(cnt > 0, mean.to(o.dtype), o)
            tl.store(out + g * D + d, new)
            diff = new.to(tl.float32) - o.to(tl.float32)
            tl.store(shift + g, tl.sqrt(tl.sum(diff * diff, 0)))
        else:
            tl.store(out + g * D + d, mean)

    @triton.jit
    def _centered_std_weight_kernel(
        X_ptr, W_ptr,
        L, H, stride_l_step,
        sx_b, sx_l, sx_h,
        power_half,
        BLOCK_L: tl.constexpr, D: tl.constexpr,
    ):
        """Single-pass strided per-channel centered Std(X)^power normalized to mean 1 over D."""
        bh = tl.program_id(0).to(tl.int64)
        b = bh // H
        h = bh % H
        base = b * sx_b + h * sx_h
        rd = tl.arange(0, D)
        n_sub = (L + stride_l_step - 1) // stride_l_step
        sum_x = tl.zeros([D], dtype=tl.float32)
        sum_x2 = tl.zeros([D], dtype=tl.float32)
        for start in range(0, n_sub, BLOCK_L):
            idx = start + tl.arange(0, BLOCK_L)
            valid = idx < n_sub
            pos = idx * stride_l_step
            x = tl.load(X_ptr + base + pos[:, None].to(tl.int64) * sx_l + rd[None, :],
                        mask=valid[:, None], other=0.0).to(tl.float32)
            sum_x += tl.sum(x, axis=0)
            sum_x2 += tl.sum(x * x, axis=0)
        inv_n = 1.0 / tl.maximum(n_sub, 1)
        mu = sum_x * inv_n
        var = tl.maximum(sum_x2 * inv_n - mu * mu, 1e-12)
        w = tl.exp(power_half * tl.log(var))
        w_mean = tl.maximum(tl.sum(w, axis=0) * (1.0 / D), 1e-12)
        tl.store(W_ptr + bh * D + rd, w * (1.0 / w_mean))

    @triton.jit
    def _sum_sq_kernel(X, SS, L, H, sxb, sxl, sxh, CH: tl.constexpr, D: tl.constexpr):
        """Fused fp32 sum-of-squares over L for [B, L, H, D] -> atomic add into SS [B, H, D]."""
        bh = tl.program_id(0).to(tl.int64)
        pid_c = tl.program_id(1)
        b = bh // H
        h = bh % H
        r0 = pid_c * CH
        d = tl.arange(0, D)
        acc = tl.zeros([D], dtype=tl.float32)
        base = X + b * sxb + h * sxh
        for off in range(0, CH, 64):
            r = r0 + off + tl.arange(0, 64)
            m = r < L
            v = tl.load(base + r[:, None].to(tl.int64) * sxl + d[None, :], mask=m[:, None], other=0.0).to(tl.float32)
            acc += tl.sum(v * v, axis=0)
        tl.atomic_add(SS + bh * D + d, acc)

    @triton.jit
    def _pddp_node_split_kernel(
        X_in, ID_in, X_out, ID_out, STARTS, LENS, H_nodes, N_tot,
        sx_h, sx_n, sid_h,
        P: tl.constexpr, MAX_M: tl.constexpr, POW_ITERS: tl.constexpr, WRITE_X: tl.constexpr,
    ):
        """One CTA per (bh, node) for node_len <= 1024: centered power-iter + packed uint64 tl.sort split."""
        pid = tl.program_id(0)
        bh = (pid // H_nodes).to(tl.int64)
        node = pid % H_nodes
        start = tl.load(STARTS + node)
        nlen = tl.load(LENS + node)
        offs = tl.arange(0, MAX_M)
        ok = offs < nlen
        pd = tl.arange(0, P)
        x = tl.load(
            X_in + bh * sx_h + (start + offs[:, None]).to(tl.int64) * sx_n + pd[None, :],
            mask=ok[:, None], other=0.0,
        ).to(tl.float32)
        cnt = tl.maximum(nlen, 1).to(tl.float32)
        mean = tl.sum(x, axis=0) / cnt
        xc = tl.where(ok[:, None], x - mean[None, :], 0.0)
        var = tl.sum(xc * xc, axis=0)
        v = tl.sqrt(tl.maximum(var, 0.0)) + 1e-6
        v = v / tl.sqrt(tl.maximum(tl.sum(v * v, axis=0), 1e-12))
        for _ in tl.static_range(0, POW_ITERS):
            proj = tl.sum(xc * v[None, :], axis=1)
            v = tl.sum(xc * proj[:, None], axis=0)
            v = v / tl.sqrt(tl.maximum(tl.sum(v * v, axis=0), 1e-12))
        a = tl.sum(xc * v[None, :], axis=1)
        bits = a.to(tl.uint32, bitcast=True)
        mask_sign = tl.where((bits & 0x80000000) != 0, 0xFFFFFFFF, 0x80000000)
        key_u32 = tl.where(ok, bits ^ mask_sign, 0xFFFFFFFF)
        sorted_packed = tl.sort((key_u32.to(tl.uint64) << 32) | offs.to(tl.uint64), dim=0)
        src_local = (sorted_packed & 0xFFFFFFFF).to(tl.int32)
        src_pos = (start + src_local).to(tl.int64)
        dst_pos = (start + offs).to(tl.int64)
        ids = tl.load(ID_in + bh * sid_h + src_pos, mask=ok, other=0)
        tl.store(ID_out + bh * sid_h + dst_pos, ids, mask=ok)
        if WRITE_X:
            xs = tl.load(X_in + bh * sx_h + src_pos[:, None] * sx_n + pd[None, :], mask=ok[:, None], other=0.0)
            tl.store(X_out + bh * sx_h + dst_pos[:, None] * sx_n + pd[None, :], xs, mask=ok[:, None])

    @triton.jit
    def _pddp_node_proj_large_kernel(
        X_in, A_out, STARTS, LENS, H_nodes,
        sx_h, sx_n, sa_h,
        P: tl.constexpr, BLOCK_N: tl.constexpr, POW_ITERS: tl.constexpr,
    ):
        """One CTA per (bh, node) for large nodes (len > 1024): centered power-iter + 1D projection."""
        pid = tl.program_id(0)
        bh = (pid // H_nodes).to(tl.int64)
        node = pid % H_nodes
        start = tl.load(STARTS + node)
        nlen = tl.load(LENS + node)
        pd = tl.arange(0, P)
        offs_b = tl.arange(0, BLOCK_N)
        base_h = X_in + bh * sx_h
        acc_m = tl.zeros([P], dtype=tl.float32)
        acc_sq = tl.zeros([P], dtype=tl.float32)
        for k0 in range(0, nlen, BLOCK_N):
            r = k0 + offs_b
            ok = r < nlen
            x = tl.load(base_h + (start + r[:, None]).to(tl.int64) * sx_n + pd[None, :],
                        mask=ok[:, None], other=0.0).to(tl.float32)
            acc_m += tl.sum(x, axis=0)
            acc_sq += tl.sum(x * x, axis=0)
        cnt = tl.maximum(nlen, 1).to(tl.float32)
        mean = acc_m / cnt
        var = tl.maximum(acc_sq / cnt - mean * mean, 0.0)
        v = tl.sqrt(var) + 1e-6
        v = v / tl.sqrt(tl.maximum(tl.sum(v * v, axis=0), 1e-12))
        for _ in tl.static_range(0, POW_ITERS):
            v_new = tl.zeros([P], dtype=tl.float32)
            for k0 in range(0, nlen, BLOCK_N):
                r = k0 + offs_b
                ok = r < nlen
                x = tl.load(base_h + (start + r[:, None]).to(tl.int64) * sx_n + pd[None, :],
                            mask=ok[:, None], other=0.0).to(tl.float32)
                xc = tl.where(ok[:, None], x - mean[None, :], 0.0)
                proj = tl.sum(xc * v[None, :], axis=1)
                v_new += tl.sum(xc * proj[:, None], axis=0)
            v = v_new / tl.sqrt(tl.maximum(tl.sum(v_new * v_new, axis=0), 1e-12))
        out_h = A_out + bh * sa_h
        for k0 in range(0, nlen, BLOCK_N):
            r = k0 + offs_b
            ok = r < nlen
            x = tl.load(base_h + (start + r[:, None]).to(tl.int64) * sx_n + pd[None, :],
                        mask=ok[:, None], other=0.0).to(tl.float32)
            a = tl.sum((x - mean[None, :]) * v[None, :], axis=1)
            tl.store(out_h + (start + r).to(tl.int64), a, mask=ok)

    @triton.jit
    def _pddp_mgs_orthonorm_kernel(Z_ptr, U_ptr, D: tl.constexpr, P: tl.constexpr):
        """One CTA per head: Modified Gram-Schmidt orthonormalization of Z [BH, D, P] -> U [BH, D, P] in registers."""
        bh = tl.program_id(0).to(tl.int64)
        rd = tl.arange(0, D)
        base_z = Z_ptr + bh * (D * P)
        base_u = U_ptr + bh * (D * P)
        for j in range(0, P):
            v = tl.load(base_z + rd * P + j).to(tl.float32)
            for i in range(0, j):
                ui = tl.load(base_u + rd * P + i).to(tl.float32)
                v = v - tl.sum(ui * v, axis=0) * ui
            nrm = tl.sqrt(tl.sum(v * v, axis=0))
            v = tl.where(nrm > 1e-8, v / tl.maximum(nrm, 1e-12), 0.0)
            tl.store(base_u + rd * P + j, v)

    @triton.jit
    def _pddp_pack_sort_key_i32_kernel(A_ptr, NODE_ID_ptr, KEY_out, N, sa_h, BLOCK_N: tl.constexpr):
        """Pack (node_id << 27) | (order_preserving_u32(a) >> 5) into int32 (node_id < 16)."""
        pid = tl.program_id(0)
        bh = tl.program_id(1).to(tl.int64)
        r = pid * BLOCK_N + tl.arange(0, BLOCK_N)
        ok = r < N
        a = tl.load(A_ptr + bh * sa_h + r, mask=ok, other=0.0)
        nid = tl.load(NODE_ID_ptr + r, mask=ok, other=0).to(tl.int32)
        bits = a.to(tl.uint32, bitcast=True)
        mask_sign = tl.where((bits & 0x80000000) != 0, 0xFFFFFFFF, 0x80000000)
        ku = ((bits ^ mask_sign) >> 5).to(tl.int32)
        tl.store(KEY_out + bh * N + r, (nid << 27) | ku, mask=ok)

    @triton.jit
    def _pddp_pack_sort_key_kernel(A_ptr, NODE_ID_ptr, KEY_out, N, sa_h, BLOCK_N: tl.constexpr):
        pid = tl.program_id(0)
        bh = tl.program_id(1).to(tl.int64)
        r = pid * BLOCK_N + tl.arange(0, BLOCK_N)
        ok = r < N
        a = tl.load(A_ptr + bh * sa_h + r, mask=ok, other=0.0)
        nid = tl.load(NODE_ID_ptr + r, mask=ok, other=0).to(tl.uint64)
        bits = a.to(tl.uint32, bitcast=True)
        mask_sign = tl.where((bits & 0x80000000) != 0, 0xFFFFFFFF, 0x80000000)
        ku = (bits ^ mask_sign).to(tl.uint64)
        tl.store(KEY_out + bh * N + r, ((nid << 32) | ku).to(tl.int64), mask=ok)

    @triton.jit
    def _pddp_gather_perm_x_kernel(X_in, ID_in, IDX, X_out, ID_out, N, sx_h, sx_n, P: tl.constexpr, BLOCK_N: tl.constexpr):
        pid = tl.program_id(0)
        bh = tl.program_id(1).to(tl.int64)
        r = pid * BLOCK_N + tl.arange(0, BLOCK_N)
        ok = r < N
        src = tl.load(IDX + bh * N + r, mask=ok, other=0).to(tl.int64)
        ids = tl.load(ID_in + bh * N + src, mask=ok, other=0)
        tl.store(ID_out + bh * N + r, ids, mask=ok)
        pd = tl.arange(0, P)
        x = tl.load(X_in + bh * sx_h + src[:, None] * sx_n + pd[None, :], mask=ok[:, None], other=0.0)
        tl.store(X_out + bh * sx_h + r[:, None].to(tl.int64) * sx_n + pd[None, :], x, mask=ok[:, None])

    @triton.jit
    def _bal_gram_accum_kernel(
        X, CHUNK_NODE, CHUNK_START, CHUNK_LEN, SUM_X, GRAM,
        L, M, P: tl.constexpr, CHUNK: tl.constexpr, STRIDE: tl.constexpr,
    ):
        cid = tl.program_id(0)
        bh = tl.program_id(1).to(tl.int64)
        node = tl.load(CHUNK_NODE + cid)
        start = tl.load(CHUNK_START + cid)
        clen = tl.load(CHUNK_LEN + cid)
        rp = tl.arange(0, P)
        s_acc = tl.zeros([P], dtype=tl.float32)
        g_acc = tl.zeros([P, P], dtype=tl.float32)
        x_base = X + bh * L * P
        step: tl.constexpr = 128 * STRIDE
        for off in range(0, CHUNK, step):
            r = off + tl.arange(0, 128) * STRIDE
            m = r < clen
            idx = (start + r).to(tl.int64)
            xt = tl.load(x_base + idx[:, None] * P + rp[None, :], mask=m[:, None], other=0.0)
            s_acc += tl.sum(xt.to(tl.float32), axis=0)
            g_acc = tl.dot(tl.trans(xt), xt, acc=g_acc)
        n_off = bh * M + node.to(tl.int64)
        tl.atomic_add(SUM_X + n_off * P + rp, s_acc)
        tl.atomic_add(GRAM + n_off * (P * P) + rp[:, None] * P + rp[None, :], g_acc)

    @triton.jit
    def _bal_pc1_solve_kernel(SUM_X, GRAM, NODE_CNT, VEC, M, P: tl.constexpr, POW_ITERS: tl.constexpr):
        node = tl.program_id(0)
        bh = tl.program_id(1).to(tl.int64)
        n_off = bh * M + node.to(tl.int64)
        cnt = tl.maximum(tl.load(NODE_CNT + node), 1).to(tl.float32)
        rp = tl.arange(0, P)
        s = tl.load(SUM_X + n_off * P + rp)
        g = tl.load(GRAM + n_off * (P * P) + rp[:, None] * P + rp[None, :])
        # Self-clear accumulators for reuse on subsequent levels (eliminates per-level zero_() launches)
        tl.store(SUM_X + n_off * P + rp, tl.zeros([P], dtype=tl.float32))
        tl.store(GRAM + n_off * (P * P) + rp[:, None] * P + rp[None, :], tl.zeros([P, P], dtype=tl.float32))
        g = g - (s[:, None] * s[None, :]) * (1.0 / cnt)
        diag = tl.sum(tl.where(rp[:, None] == rp[None, :], g, 0.0), axis=1)
        idx_first = tl.min(tl.where(diag == tl.max(diag, axis=0), rp, P), axis=0)
        v = tl.sum(tl.where((rp == idx_first)[:, None], g, 0.0), axis=0)
        vn = tl.sqrt(tl.sum(v * v, axis=0))
        v = tl.where(vn > 1e-12, v / tl.maximum(vn, 1e-12), tl.where(rp == 0, 1.0, 0.0))
        for _ in tl.static_range(0, POW_ITERS):
            v_new = tl.sum(g * v[None, :], axis=1)
            vn = tl.sqrt(tl.sum(v_new * v_new, axis=0))
            v = tl.where(vn > 1e-12, v_new / tl.maximum(vn, 1e-12), v)
        tl.store(VEC + n_off * P + rp, v)

    @triton.jit
    def _bal_proj_coarse_hist_kernel(
        X, VEC, CHUNK_NODE, CHUNK_START, CHUNK_LEN, KEY, H_COARSE,
        L, M, P: tl.constexpr, CHUNK: tl.constexpr, COL0_ONLY: tl.constexpr,
    ):
        cid = tl.program_id(0)
        bh = tl.program_id(1).to(tl.int64)
        node = tl.load(CHUNK_NODE + cid)
        start = tl.load(CHUNK_START + cid)
        clen = tl.load(CHUNK_LEN + cid)
        rp = tl.arange(0, P)
        if not COL0_ONLY:
            vec = tl.load(VEC + (bh * M + node.to(tl.int64)) * P + rp)
        x_base = X + bh * L * P
        k_base = KEY + bh * L
        h_base = H_COARSE + (bh * M + node.to(tl.int64)) * 256
        h_loc = tl.zeros([256], dtype=tl.int32)
        for off in range(0, CHUNK, 128):
            r = off + tl.arange(0, 128)
            m = r < clen
            idx = (start + r).to(tl.int64)
            if COL0_ONLY:
                a = tl.load(x_base + idx * P, mask=m, other=0.0).to(tl.float32)
            else:
                xt = tl.load(x_base + idx[:, None] * P + rp[None, :], mask=m[:, None], other=0.0).to(tl.float32)
                a = tl.sum(xt * vec[None, :], axis=1)
            bf = a.to(tl.bfloat16)
            bits = bf.to(tl.uint16, bitcast=True).to(tl.int32)
            key = tl.where((bits & 0x8000) != 0, bits ^ 0xFFFF, bits ^ 0x8000)
            tl.store(k_base + idx, key.to(tl.uint16), mask=m)
            h_loc += tl.histogram(key >> 8, 256, mask=m)
        b = tl.arange(0, 256)
        tl.atomic_add(h_base + b, h_loc, mask=(h_loc > 0))

    @triton.jit
    def _bal_find_coarse_med_kernel(H_COARSE, LEFT_TARGET, MED_HI, REM_TARGET, M):
        node = tl.program_id(0)
        bh = tl.program_id(1).to(tl.int64)
        n_off = bh * M + node.to(tl.int64)
        lt = tl.load(LEFT_TARGET + node)
        b = tl.arange(0, 256)
        h = tl.load(H_COARSE + n_off * 256 + b)
        tl.store(H_COARSE + n_off * 256 + b, tl.zeros([256], dtype=tl.int32))
        cum = tl.cumsum(h, axis=0)
        b_med = tl.minimum(tl.sum((cum < lt).to(tl.int32), axis=0), 255)
        before = tl.sum(tl.where(b < b_med, h, 0), axis=0)
        tl.store(MED_HI + n_off, b_med)
        tl.store(REM_TARGET + n_off, lt - before)

    @triton.jit
    def _bal_fine_hist_kernel(KEY, CHUNK_NODE, CHUNK_START, CHUNK_LEN, MED_HI, H_FINE, L, M, CHUNK: tl.constexpr):
        cid = tl.program_id(0)
        bh = tl.program_id(1).to(tl.int64)
        node = tl.load(CHUNK_NODE + cid)
        start = tl.load(CHUNK_START + cid)
        clen = tl.load(CHUNK_LEN + cid)
        n_off = bh * M + node.to(tl.int64)
        b_med = tl.load(MED_HI + n_off)
        r = tl.arange(0, CHUNK)
        m = r < clen
        key = tl.load(KEY + bh * L + (start + r).to(tl.int64), mask=m, other=0).to(tl.int32)
        hit = m & ((key >> 8) == b_med)
        h_loc = tl.histogram(key & 0xFF, 256, mask=hit)
        b = tl.arange(0, 256)
        tl.atomic_add(H_FINE + n_off * 256 + b, h_loc, mask=(h_loc > 0))

    @triton.jit
    def _bal_find_exact_med_kernel(H_FINE, MED_HI, REM_TARGET, MED_KEY, EQ_QUOTA, M):
        node = tl.program_id(0)
        bh = tl.program_id(1).to(tl.int64)
        n_off = bh * M + node.to(tl.int64)
        b_med = tl.load(MED_HI + n_off)
        rem = tl.load(REM_TARGET + n_off)
        b = tl.arange(0, 256)
        h = tl.load(H_FINE + n_off * 256 + b)
        tl.store(H_FINE + n_off * 256 + b, tl.zeros([256], dtype=tl.int32))
        cum = tl.cumsum(h, axis=0)
        b_lo = tl.minimum(tl.sum((cum < rem).to(tl.int32), axis=0), 255)
        before = tl.sum(tl.where(b < b_lo, h, 0), axis=0)
        tl.store(MED_KEY + n_off, (b_med << 8) | b_lo)
        tl.store(EQ_QUOTA + n_off, rem - before)

    @triton.jit
    def _bal_chunk_count_kernel(
        KEY, CHUNK_NODE, CHUNK_START, CHUNK_LEN, MED_KEY, C_LT, C_EQ, C_GT,
        L, M, NC, CHUNK: tl.constexpr,
    ):
        cid = tl.program_id(0)
        bh = tl.program_id(1).to(tl.int64)
        node = tl.load(CHUNK_NODE + cid)
        start = tl.load(CHUNK_START + cid)
        clen = tl.load(CHUNK_LEN + cid)
        med = tl.load(MED_KEY + bh * M + node.to(tl.int64))
        r = tl.arange(0, CHUNK)
        m = r < clen
        key = tl.load(KEY + bh * L + (start + r).to(tl.int64), mask=m, other=0).to(tl.int32)
        out_off = bh * NC + cid
        tl.store(C_LT + out_off, tl.sum((m & (key < med)).to(tl.int32), axis=0))
        tl.store(C_EQ + out_off, tl.sum((m & (key == med)).to(tl.int32), axis=0))
        tl.store(C_GT + out_off, tl.sum((m & (key > med)).to(tl.int32), axis=0))

    @triton.jit
    def _bal_chunk_scan_kernel(
        NODE_C0, NODE_C1, C_LT, C_EQ, C_GT, OFF_LT, OFF_EQ, OFF_GT, TOT_LT, TOT_EQ,
        M, NC, BC: tl.constexpr,
    ):
        node = tl.program_id(0)
        bh = tl.program_id(1).to(tl.int64)
        c0 = tl.load(NODE_C0 + node)
        c1 = tl.load(NODE_C1 + node)
        i = tl.arange(0, BC)
        m = i < (c1 - c0)
        c_off = bh * NC + (c0 + i).to(tl.int64)
        v_lt = tl.load(C_LT + c_off, mask=m, other=0)
        v_eq = tl.load(C_EQ + c_off, mask=m, other=0)
        v_gt = tl.load(C_GT + c_off, mask=m, other=0)
        tl.store(OFF_LT + c_off, tl.cumsum(v_lt, axis=0) - v_lt, mask=m)
        tl.store(OFF_EQ + c_off, tl.cumsum(v_eq, axis=0) - v_eq, mask=m)
        tl.store(OFF_GT + c_off, tl.cumsum(v_gt, axis=0) - v_gt, mask=m)
        n_off = bh * M + node.to(tl.int64)
        tl.store(TOT_LT + n_off, tl.sum(v_lt, axis=0))
        tl.store(TOT_EQ + n_off, tl.sum(v_eq, axis=0))

    @triton.jit
    def _bal_scatter_partition_kernel(
        X_IN, P_IN, KEY, X_OUT, P_OUT,
        CHUNK_NODE, CHUNK_START, CHUNK_LEN,
        NODE_START, LEFT_TARGET,
        MED_KEY, EQ_QUOTA, TOT_LT, TOT_EQ,
        OFF_LT, OFF_EQ, OFF_GT,
        L, M, NC, P: tl.constexpr, CHUNK: tl.constexpr,
    ):
        cid = tl.program_id(0)
        bh = tl.program_id(1).to(tl.int64)
        node = tl.load(CHUNK_NODE + cid)
        start = tl.load(CHUNK_START + cid)
        clen = tl.load(CHUNK_LEN + cid)
        a_m = tl.load(NODE_START + node)
        l_tgt = tl.load(LEFT_TARGET + node)
        n_off = bh * M + node.to(tl.int64)
        c_off = bh * NC + cid
        med = tl.load(MED_KEY + n_off)
        eq_q = tl.load(EQ_QUOTA + n_off)
        t_lt = tl.load(TOT_LT + n_off)
        t_eq = tl.load(TOT_EQ + n_off)
        o_lt = tl.load(OFF_LT + c_off)
        o_eq = tl.load(OFF_EQ + c_off)
        o_gt = tl.load(OFF_GT + c_off)
        r = tl.arange(0, CHUNK)
        m = r < clen
        src_idx = (start + r).to(tl.int64)
        key = tl.load(KEY + bh * L + src_idx, mask=m, other=0).to(tl.int32)
        is_lt = m & (key < med)
        is_eq = m & (key == med)
        is_gt = m & (key > med)
        r_lt = o_lt + tl.cumsum(is_lt.to(tl.int32), axis=0) - 1
        r_eq = o_eq + tl.cumsum(is_eq.to(tl.int32), axis=0) - 1
        r_gt = o_gt + tl.cumsum(is_gt.to(tl.int32), axis=0) - 1
        dst_eq = tl.where(r_eq < eq_q, a_m + t_lt + r_eq, a_m + l_tgt + (r_eq - eq_q))
        dst = tl.where(is_lt, a_m + r_lt, tl.where(is_eq, dst_eq, a_m + l_tgt + (t_eq - eq_q) + r_gt))
        p_val = tl.load(P_IN + bh * L + src_idx, mask=m, other=0)
        tl.store(P_OUT + bh * L + dst.to(tl.int64), p_val, mask=m)
        rp = tl.arange(0, P)
        x_val = tl.load(X_IN + bh * L * P + src_idx[:, None] * P + rp[None, :], mask=m[:, None], other=0.0)
        tl.store(X_OUT + bh * L * P + dst[:, None].to(tl.int64) * P + rp[None, :], x_val, mask=m[:, None])

    @triton.jit
    def _bal_small_node_bisect_kernel(
        X_IN, P_IN, X_OUT, P_OUT, KEY_TMP, NODE_START, NODE_LEN,
        L, M, P: tl.constexpr, BN: tl.constexpr, POW_ITERS: tl.constexpr, WRITE_X: tl.constexpr,
    ):
        """Zero-spill small-node bisection: chunks [128, P] for Gram, projection, and X scatter."""
        node = tl.program_id(0)
        bh = tl.program_id(1).to(tl.int64)
        start = tl.load(NODE_START + node)
        nlen = tl.load(NODE_LEN + node)
        rp = tl.arange(0, P)
        x_in_base = X_IN + bh * L * P
        p_in_base = P_IN + bh * L
        k_base = KEY_TMP + bh * L + start.to(tl.int64)
        s_acc = tl.zeros([P], dtype=tl.float32)
        g_acc = tl.zeros([P, P], dtype=tl.float32)
        for off in range(0, BN, 128):
            r = off + tl.arange(0, 128)
            m = r < nlen
            idx = (start + r).to(tl.int64)
            xt = tl.load(x_in_base + idx[:, None] * P + rp[None, :], mask=m[:, None], other=0.0)
            s_acc += tl.sum(xt.to(tl.float32), axis=0)
            g_acc = tl.dot(tl.trans(xt), xt, acc=g_acc)
        cnt = tl.maximum(nlen, 1).to(tl.float32)
        g = g_acc - (s_acc[:, None] * s_acc[None, :]) * (1.0 / cnt)
        diag = tl.sum(tl.where(rp[:, None] == rp[None, :], g, 0.0), axis=1)
        idx_first = tl.min(tl.where(diag == tl.max(diag, axis=0), rp, P), axis=0)
        v = tl.sum(tl.where((rp == idx_first)[:, None], g, 0.0), axis=0)
        vn = tl.sqrt(tl.sum(v * v, axis=0))
        v = tl.where(vn > 1e-12, v / tl.maximum(vn, 1e-12), tl.where(rp == 0, 1.0, 0.0))
        for _ in tl.static_range(0, POW_ITERS):
            v_new = tl.sum(g * v[None, :], axis=1)
            vn = tl.sqrt(tl.sum(v_new * v_new, axis=0))
            v = tl.where(vn > 1e-12, v_new / tl.maximum(vn, 1e-12), v)
        for off in range(0, BN, 128):
            r = off + tl.arange(0, 128)
            m = r < nlen
            idx = (start + r).to(tl.int64)
            xt = tl.load(x_in_base + idx[:, None] * P + rp[None, :], mask=m[:, None], other=0.0).to(tl.float32)
            a = tl.sum(xt * v[None, :], axis=1)
            bits = a.to(tl.bfloat16).to(tl.uint16, bitcast=True).to(tl.int32)
            key = tl.where((bits & 0x8000) != 0, bits ^ 0xFFFF, bits ^ 0x8000)
            tl.store(k_base + r, key.to(tl.uint16), mask=m)
        tl.debug_barrier()
        r_all = tl.arange(0, BN)
        m_all = r_all < nlen
        key_all = tl.load(k_base + r_all, mask=m_all, other=0).to(tl.int32)
        sp = tl.sort(tl.where(m_all, (key_all << 12) | r_all, 0x7FFFFFFF))
        src_local = sp & 0xFFF
        src_idx = (start + src_local).to(tl.int64)
        idx_all = (start + r_all).to(tl.int64)
        p_val = tl.load(p_in_base + src_idx, mask=m_all, other=0)
        tl.store(P_OUT + bh * L + idx_all, p_val, mask=m_all)
        if WRITE_X:
            tl.store(k_base + r_all, src_local.to(tl.uint16), mask=m_all)
            tl.debug_barrier()
            x_out_base = X_OUT + bh * L * P
            for off in range(0, BN, 128):
                r = off + tl.arange(0, 128)
                m = r < nlen
                sl = tl.load(k_base + r, mask=m, other=0).to(tl.int64)
                xv = tl.load(x_in_base + (start + sl)[:, None] * P + rp[None, :], mask=m[:, None], other=0.0)
                tl.store(x_out_base + (start + r)[:, None].to(tl.int64) * P + rp[None, :], xv, mask=m[:, None])

    @triton.jit
    def _bal_copy_passthrough_kernel(
        X_IN, P_IN, X_OUT, P_OUT, START, LEN, L,
        P: tl.constexpr, BN: tl.constexpr, WRITE_X: tl.constexpr,
    ):
        nid = tl.program_id(0)
        bh = tl.program_id(1).to(tl.int64)
        start = tl.load(START + nid)
        nlen = tl.load(LEN + nid)
        r = tl.arange(0, BN)
        m = r < nlen
        idx = (start + r).to(tl.int64)
        tl.store(P_OUT + bh * L + idx, tl.load(P_IN + bh * L + idx, mask=m, other=0), mask=m)
        if WRITE_X:
            rp = tl.arange(0, P)
            tl.store(
                X_OUT + bh * L * P + idx[:, None] * P + rp[None, :],
                tl.load(X_IN + bh * L * P + idx[:, None] * P + rp[None, :], mask=m[:, None], other=0.0),
                mask=m[:, None],
            )


__all__ = [
    "balanced_pddp_perm",
    "centered_std_weight",
    "cross_rms_weight",
    "fixed_side",
    "kmeans",
    "pddp_group_perm",
    "pddp_perm",
    "segment_means",
]
