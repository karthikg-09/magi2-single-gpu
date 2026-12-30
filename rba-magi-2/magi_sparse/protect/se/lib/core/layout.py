"""Token layouts of a call and the data structures every other module of ``se.lib`` passes around: block layouts
(``SideLayout``), selections (``Selection``, ``PackedSelection``) and partial attention results (``Partial``). The
cross-module structures live here only; the other modules import them from here.

Conventions (every part of ``se.lib`` follows them): q, k, v stay in the model's layout ``[B, L, H, D]`` (last
dimension contiguous); a partition is an index map, applied by whoever needs permuted rows (``permute_rows``).
Indices and lengths are int32; statistics and lse are fp32; lse uses the natural log and is ``[B, H, L]``.

On CUDA the row moves (permute, unpermute, head-major, block means) and the selection conversions (``from_map``,
``map``, ``bits``) are Triton kernels, one pass each (``_rows``: one program per block and head); elsewhere, and for
inputs whose last dimension is not contiguous, the PyTorch paths (``_*_torch``) they are tested against. Rows and
selections are bitwise the PyTorch paths' results; means differ by the fp32 summation order only.

| component | signature | what it returns |
|---|---|---|
| ``SideLayout`` | ``(perm: int32 [B, H, L] or None, offsets: int32 [B|1, H|1, n+1], block: int or None)`` | the blocks of one side; ``sizes(B, H)`` int32 [B, H, n] |
| ``fixed_side`` | ``(L, block, device) -> SideLayout`` | fixed raster blocks, the last may be partial |
| ``varlen_side`` | ``(labels int [B*H, L], sizes int [B*H, n], B, H, L) -> SideLayout`` | one block per cluster, tokens sorted by label |
| ``stable_counting_sort`` | ``(labels int [BH, Lv], num_buckets: int, *, pin_first: int = 0) -> (perm int32 [BH, pin_first + Lv], counts int32 [BH, num_buckets], offsets int32 [BH, num_buckets + 1])`` | stable bucket counting sort via in-register bitonic sort on CUDA (exact PyTorch fallback on CPU); optional pinned prefix ``[0..pin_first)`` |
| ``permute_rows`` | ``(x [B, L, H, D], perm) -> [B, L, H, D]`` | rows in permuted order (x itself for None) |
| ``rows_and_means`` | ``(x [B, L, H, D] original order, side, head_major=False, rows=True) -> (rows or None, fp32 [B, H, n, D])`` | one pass: the rows in the side's order (model layout or head-major) and their block means |
| ``unpermute_rows`` | ``(out [B, L, H, D], o [B, L, H, D], perm) -> None`` | writes o back into original order, in place |
| ``unpermute_lse`` | ``(lse fp32 [B, H, L], perm) -> fp32 [B, H, L]`` | lse in original order |
| ``block_mean`` | ``(x [B, L, H, D] in the side's order, side) -> fp32 [B, H, n, D]`` | block means (empty blocks 0) |
| ``head_major`` | ``(x [B, L, H, D], perm=None) -> [B, H, L, D]`` | a contiguous head-major copy, rows in permuted order with ``perm`` (one pass) |
| ``Partial`` | ``(o [B, L, H, D], lse fp32 [B, H, L] or None)`` | attention over a key subset; ``merge(a, b)`` joins two disjoint ones |
| ``Selection`` | ``(unit "block"/"token", idx int32 [B, H, nq, max_k], count int32 [B, H, nq])`` | sorted keys per Q block, -1 padding; ``from_map(map, max_k=None)`` (``max_k`` given: no host sync), ``map(nk)``, ``pack(n)`` |
| ``PackedSelection`` | ``(unit, bits uint8 [B, H, nq, ceil(n/8)], count, max_k)`` | a Selection kept as a bitmask; ``unpack()`` |
| ``pack_rows`` / ``unpack_rows`` / ``unpack_map`` | ``(idx int32 [rows, max_k], n) -> uint8 [rows, ceil(n/8)]`` and back (``pad=-1``), or straight to bool ``[rows, n]`` | 1-bit selection bitmasks: row r marks key j with bit j % 8 of byte j // 8; one Triton kernel per row on CUDA (no host sync), torch elsewhere |
| ``modality_spans`` | ``(tokens, groups, start=0, end=None)`` | coalesced local slices per disjoint tag group in ``[start, end)`` |
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import torch
from torch import Tensor

from magi_sparse.protect.se.harness.errors import Refused
from magi_sparse.protect.se.harness.interface import TokenLayout


try:  # GPU environments; the PyTorch paths serve the rest
    import triton
    import triton.language as tl
    from triton.language.extra import libdevice
except ImportError:
    triton = None

Unit = Literal["block", "token"]

FIXED_BLOCK_MULTIPLE = 16  # fixed block sizes should be multiples of this


@dataclass
class SideLayout:
    """The blocks of one side (Q or K); what ``Inspection.layout_q`` / ``layout_k`` take.

    perm    : int32 [B, H, L] or None (identity). Permuted position i holds original token perm[..., i].
    offsets : int32 [B|1, H|1, n+1], 0 = o_0 <= ... <= o_n = L, in permuted order. Fixed blocks: strictly
              increasing. Variable blocks may be empty (e.g. an empty k-means cluster).
    block   : fixed block size (the last block may be partial), or None for variable blocks.
    """

    perm: Tensor | None
    offsets: Tensor
    block: int | None

    @property
    def num_blocks(self) -> int:
        return self.offsets.shape[-1] - 1

    def sizes(self, B: int, H: int) -> Tensor:
        """int32 [B, H, n]."""
        o = self.offsets.expand(B, H, -1)
        return (o[..., 1:] - o[..., :-1]).to(torch.int32).contiguous()


def fixed_side(L: int, block: int, device) -> SideLayout:
    """Fixed blocks of ``block`` tokens in the original order (the last one may be partial)."""
    # one kernel, no host-to-device copy (torch.tensor([L], device=...) synchronized the host on every call)
    offs = torch.arange(0, L + block, block, device=device, dtype=torch.int32).clamp_max_(L)
    if offs[-1].numel():  # attach host metadata for O(1) zero-sync validation in block_mean / compensate
        offs_3d = offs.view(1, 1, -1)
        offs_3d._se_fixed_block = int(block)
        offs_3d._se_seq_len = int(L)
        return SideLayout(perm=None, offsets=offs_3d, block=block)
    return SideLayout(perm=None, offsets=offs.view(1, 1, -1), block=block)


def varlen_side(labels: Tensor, sizes: Tensor, B: int, H: int, L: int) -> SideLayout:
    """Variable blocks from cluster labels ([B * H, L]) and cluster sizes ([B * H, n]): tokens ordered by label
    (``argsort``, as the official SVG permutation), one block per cluster."""
    # stable radix sort on the narrowest key: the order torch's (radix) argsort of the labels gives, faster
    key = labels.to(torch.int16 if sizes.shape[-1] <= 2 ** 15 else torch.int32)
    perm = torch.argsort(key, dim=-1, stable=True).to(torch.int32).view(B, H, L)
    sizes = sizes.view(B, H, -1).to(torch.int32)
    offs = torch.cat([torch.zeros_like(sizes[..., :1]), torch.cumsum(sizes, dim=-1, dtype=torch.int32)], dim=-1)
    return SideLayout(perm=perm, offsets=offs.contiguous(), block=None)


def stable_counting_sort(
    labels: Tensor,
    num_buckets: int,
    *,
    pin_first: int = 0,
) -> tuple[Tensor, Tensor, Tensor]:
    """Stable counting sort of integer ``labels`` ``[BH, Lv]`` in ``[0, num_buckets)`` into a permutation preserving
    ascending token order within every bucket.

    Returns ``(perm, counts, offsets)``:
      - ``perm``: int32 ``[BH, pin_first + Lv]``, with ``[0..pin_first)`` pinned to identity when ``pin_first > 0``,
        followed by bucket-sorted original token indices ``pin_first + i``.
      - ``counts``: int32 ``[BH, num_buckets]`` per-bucket token counts (over the ``Lv`` sorted tokens).
      - ``offsets``: int32 ``[BH, num_buckets + 1]`` exclusive prefix sum of ``counts`` (starting at 0, ending at ``Lv``).

    On CUDA with Triton (when ``num_buckets <= 4096``), runs a 3-kernel tiled histogram + prefix scan + in-register
    bitonic scatter (no host sync, zero CUB radix sort); falls back to exact PyTorch stable argsort + bincount elsewhere.
    """
    if labels.ndim != 2:
        raise ValueError(f"stable_counting_sort: expected 2D labels [BH, Lv], got shape {tuple(labels.shape)}")
    if num_buckets < 1:
        raise ValueError(f"stable_counting_sort: num_buckets must be >= 1, got {num_buckets}")
    if pin_first < 0:
        raise ValueError(f"stable_counting_sort: pin_first must be >= 0, got {pin_first}")
    BH, Lv = labels.shape
    L = pin_first + Lv
    dev = labels.device

    if Lv == 0:
        perm = torch.arange(pin_first, device=dev, dtype=torch.int32).unsqueeze(0).expand(BH, pin_first).contiguous()
        counts = torch.zeros(BH, num_buckets, device=dev, dtype=torch.int32)
        offsets = torch.zeros(BH, num_buckets + 1, device=dev, dtype=torch.int32)
        return perm, counts, offsets

    if triton is not None and labels.is_cuda and num_buckets <= 4096:
        lab = labels.to(torch.int32).contiguous()
        CHUNK = 512
        SHIFT = 9  # 2**9 == CHUNK
        nchunks = triton.cdiv(Lv, CHUNK)
        tcounts = torch.zeros(BH, nchunks, num_buckets, dtype=torch.int32, device=dev)
        toffs = torch.empty_like(tcounts)
        counts = torch.empty(BH, num_buckets, dtype=torch.int32, device=dev)
        offsets = torch.empty(BH, num_buckets + 1, dtype=torch.int32, device=dev)
        perm = torch.empty(BH, L, dtype=torch.int32, device=dev)
        _csort_tiled_hist_kernel[(nchunks, BH)](
            lab, tcounts, Lv, nchunks, K=num_buckets, CHUNK=CHUNK, num_warps=4,
        )
        _csort_tiled_scan_kernel[(BH,)](
            tcounts, toffs, counts, offsets, perm, L, Lv, pin_first, nchunks,
            K=num_buckets, BK=triton.next_power_of_2(num_buckets),
            P=max(16, triton.next_power_of_2(pin_first)) if pin_first > 0 else 16,
            num_warps=4,
        )
        _csort_bitonic_scatter_kernel[(nchunks, BH)](
            lab, toffs, offsets, perm, Lv, L, pin_first, nchunks,
            K=num_buckets, CHUNK=CHUNK, SHIFT=SHIFT, num_warps=4,
        )
        return perm, counts, offsets

    # Exact PyTorch CPU / fallback path
    lab = labels.to(torch.int64)
    key = lab.to(torch.int16 if num_buckets <= 2 ** 15 else torch.int32)
    order = torch.argsort(key, dim=-1, stable=True).to(torch.int32) + pin_first
    if pin_first > 0:
        prefix = torch.arange(pin_first, device=dev, dtype=torch.int32).unsqueeze(0).expand(BH, pin_first)
        perm = torch.cat([prefix, order], dim=-1).contiguous()
    else:
        perm = order.contiguous()
    counts = torch.zeros(BH, num_buckets, device=dev, dtype=torch.int32)
    counts.scatter_add_(1, lab, torch.ones((BH, Lv), device=dev, dtype=torch.int32))
    offsets = torch.cat([
        torch.zeros((BH, 1), device=dev, dtype=torch.int32),
        torch.cumsum(counts, dim=-1, dtype=torch.int32),
    ], dim=-1).contiguous()
    return perm, counts, offsets


def _fast(*xs) -> bool:
    """The Triton paths: CUDA tensors whose last dimension is contiguous."""
    return triton is not None and all(x.is_cuda and x.stride(-1) == 1 for x in xs)


_CHUNK = 16  # rows per program when no blocks are given (one tile)
# launch configuration per case (rows per load, heads per program, warps), measured on H200 (bench in operators.md)
_CFG = {"gather": (16, 8, 4), "shared": (16, 16, 4), "mean": (128, 1, 2), "rows_mean": (128, 1, 2)}


def _rows_launch(x: Tensor, out: Tensor | None, perm: Tensor | None, scatter: bool = False,
                 side: SideLayout | None = None, means: Tensor | None = None,
                 var: Tensor | None = None) -> None:
    """One pass over the rows of x [B, L, H, D] (any strides, last dimension contiguous): out [B, L, H, D] (any such
    strides, e.g. a head-major buffer's transposed view) gets x[perm[i]] at i (gather), or x[i] at perm[i] (scatter),
    or x[i] at i; means (fp32 [B, H, n, D]) the mean of each block of the side (blocks in the read order); with ``var``
    (fp32 [B, H, n, D]) also the per-dim variance of each block in the same pass."""
    B, L, H, D = x.shape
    if perm is not None:
        perm = perm.expand(B, H, L)
        if perm.stride(-1) != 1:
            perm = perm.contiguous()
    if side is not None and side.block is None:
        offs = side.offsets.expand(B, H, -1)
        if offs.stride(-1) != 1:
            offs = offs.contiguous()
        n, block, sf = side.num_blocks, 0, offs.stride()
    else:
        offs, block, sf = x, (side.block if side is not None else _CHUNK), (0, 0, 0)
        n = -(-L // block)
    o = out if out is not None else x
    p = perm if perm is not None else x
    m = means if means is not None else x
    v = var if var is not None else x
    ps = perm.stride() if perm is not None else (0, 0, 0)
    ms = means.stride() if means is not None else (0, 0, 0, 0)
    vs = var.stride() if var is not None else (0, 0, 0, 0)
    mode = 0 if perm is None else (2 if scatter else 1)
    case = "mean" if out is None else ("gather" if perm is not None and ps[1] != 0 else "shared")
    if means is not None and out is not None:
        case = "rows_mean"
    bl, hg, warps = _CFG[case]
    if block == 0:
        hg = 1  # variable blocks differ per head
    _rows[(n, -(-H // hg), B)](x, p, o, m, v, offs, x.stride(0), x.stride(1), x.stride(2), ps[0], ps[1],
                               o.stride(0), o.stride(1), o.stride(2), ms[0], ms[1], ms[2], vs[0], vs[1], vs[2],
                               sf[0], sf[1], L, H, D, BLOCK=block, PERM=mode, WRITE=out is not None,
                               MEAN=means is not None, VAR=var is not None, BL=bl, HG=hg,
                               BD=triton.next_power_of_2(D),
                               EVEN=triton.next_power_of_2(D) == D and H % hg == 0, num_warps=warps)


def permute_rows(x: Tensor, perm: Tensor | None) -> Tensor:
    """x [B, L, H, D] -> rows in permuted order (per head), same layout; x itself for the identity."""
    if perm is None:
        return x
    if not _fast(x):
        return _permute_rows_torch(x, perm)
    out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    _rows_launch(x, out, perm)
    return out


def _permute_rows_torch(x: Tensor, perm: Tensor) -> Tensor:
    idx = perm.transpose(1, 2).long().unsqueeze(-1).expand_as(x)  # [B, L, H, D]
    return torch.gather(x, 1, idx)


def unpermute_rows(out: Tensor, o: Tensor, perm: Tensor | None) -> None:
    """Write o (permuted order) into out (original order), both [B, L, H, D]."""
    if not _fast(out, o) or (perm is None and o.stride() == out.stride()):  # torch's copy is at the floor there
        return _unpermute_rows_torch(out, o, perm)
    _rows_launch(o, out, perm, scatter=True)


def _unpermute_rows_torch(out: Tensor, o: Tensor, perm: Tensor | None) -> None:
    if perm is None:
        out.copy_(o)
    else:
        out.scatter_(1, perm.transpose(1, 2).long().unsqueeze(-1).expand_as(o), o.to(out.dtype))


def unpermute_lse(lse: Tensor, perm: Tensor | None) -> Tensor:
    """lse [B, H, L] in permuted order -> original order."""
    if perm is None:
        return lse
    return torch.empty_like(lse).scatter_(2, perm.long().expand_as(lse), lse)


def _validate_side(L: int, side: SideLayout, name: str) -> None:
    """Validate that ``side`` is compatible with input sequence length ``L`` (no CUDA host sync)."""
    if side.perm is not None and side.perm.shape[-1] != L:
        raise Refused(f"{name}: side.perm length {side.perm.shape[-1]} != input length L={L}")
    if side.block is not None:
        if side.block <= 0:
            raise Refused(f"{name}: side.block must be > 0, got {side.block}")
        expected_n = -(-L // side.block) if L > 0 else 0
        if side.num_blocks != expected_n:
            raise Refused(
                f"{name}: fixed side has {side.num_blocks} blocks (block={side.block}), "
                f"incompatible with input length L={L} (expected {expected_n})"
            )
        recorded_len = getattr(side.offsets, "_se_seq_len", None)
        if recorded_len is not None and recorded_len != L:
            raise Refused(f"{name}: fixed side length {recorded_len} != input length L={L}")
        if not side.offsets.is_cuda and L > 0:
            end_off = int(side.offsets[..., -1].max().item())
            if end_off != L:
                raise Refused(f"{name}: fixed side end offset {end_off} != input length L={L}")


def block_mean(x: Tensor, side: SideLayout) -> Tensor:
    """fp32 [B, H, n, D] block means of x [B, L, H, D] (rows already in the side's order); empty blocks give 0."""
    B, L, H, D = x.shape
    _validate_side(L, side, "block_mean")
    if not _fast(x):
        return _block_mean_torch(x, side)
    means = torch.empty(B, H, side.num_blocks, D, dtype=torch.float32, device=x.device)
    _rows_launch(x, None, None, side=side, means=means)
    return means


def _block_mean_torch(x: Tensor, side: SideLayout) -> Tensor:
    B, L, H, D = x.shape
    if side.block is not None:  # fixed blocks: a reshape and an fp32-accumulated sum, no copy of x
        b, full = side.block, L // side.block
        means = [x[:, :full * b].reshape(B, full, b, H, D).sum(2, dtype=torch.float32) / b]
        if L > full * b:
            means.append(x[:, full * b:].sum(1, keepdim=True, dtype=torch.float32) / (L - full * b))
        return (torch.cat(means, 1) if len(means) > 1 else means[0]).transpose(1, 2).contiguous()
    n = side.num_blocks
    o = side.offsets.expand(B, H, -1).contiguous()
    pos = torch.arange(L, device=x.device, dtype=torch.int32).expand(B, H, L).contiguous()
    ids = torch.searchsorted(o[..., 1:].contiguous(), pos, right=True)  # [B, H, L]
    sums = torch.zeros(B, H, n, D, device=x.device, dtype=torch.float32)
    sums.scatter_add_(2, ids.unsqueeze(-1).expand(B, H, L, D), x.transpose(1, 2).float())
    return sums / side.sizes(B, H).clamp_min(1).unsqueeze(-1).float()


def head_major(x: Tensor, perm: Tensor | None = None) -> Tensor:
    """[B, L, H, D] -> a contiguous [B, H, L, D] copy, for kernels that need it; with ``perm`` ([B, H, L]) the rows in
    permuted order, in the same pass (``head_major(permute_rows(x, perm))`` without the intermediate copy)."""
    B, L, H, D = x.shape
    if perm is None and x.transpose(1, 2).is_contiguous():
        return x.transpose(1, 2)  # already head-major in memory: no copy (as .contiguous())
    if not _fast(x):
        return (x if perm is None else _permute_rows_torch(x, perm)).transpose(1, 2).contiguous()
    out = torch.empty(B, H, L, D, dtype=x.dtype, device=x.device)
    _rows_launch(x, out.transpose(1, 2), perm)
    return out


def rows_and_means(x: Tensor, side: SideLayout, head_major: bool = False,
                   rows: bool = True, out: Tensor | None = None,
                   return_var: bool = False):
    """One pass over x [B, L, H, D] (original order): the rows in the side's order (``permute_rows(x, side.perm)``,
    or with ``head_major`` a contiguous [B, H, L, D] copy of them; None with ``rows=False``) and their fp32 block means
    [B, H, n, D] (``block_mean`` of those rows). Without a permutation and in the model layout, the rows are x.
    ``out``: the buffer the rows are written into ([B, L, H, D], or [B, H, L, D] with ``head_major``; any row strides,
    e.g. a view of a longer buffer). ``return_var``: also return per-block per-dim fp32 variance [B, H, n, D] computed
    in the same pass (zero extra HBM reads)."""
    B, L, H, D = x.shape
    _validate_side(L, side, "rows_and_means")
    if not return_var and _fast(x) and side.perm is None and not head_major and out is None:  # the rows are x (block_mean declares its work)
        return (x if rows else None), block_mean(x, side)
    copy = rows and (side.perm is not None or head_major or out is not None)
    if not _fast(x):
        r = x if side.perm is None else _permute_rows_torch(x, side.perm)
        m = _block_mean_torch(r, side)
        if out is not None and rows:
            out.copy_(r.transpose(1, 2) if head_major else r)
            res_r = out
        else:
            res_r = (r.transpose(1, 2).contiguous() if head_major else r) if rows else None
        if return_var:
            m2 = _block_mean_torch(r.float().square(), side)
            v = (m2 - m.square()).clamp_min(0.0)
            return res_r, m, v
        return res_r, m
    means = torch.empty(B, H, side.num_blocks, D, dtype=torch.float32, device=x.device)
    var = torch.empty(B, H, side.num_blocks, D, dtype=torch.float32, device=x.device) if return_var else None
    if not rows:
        out = None
    elif out is None:
        if side.perm is None and not head_major:
            out = None
            res_r = x
        else:
            out = torch.empty((B, H, L, D) if head_major else (B, L, H, D), dtype=x.dtype, device=x.device)
            res_r = out
    else:
        res_r = out
    _rows_launch(x, None if out is None else (out.transpose(1, 2) if head_major else out), side.perm, side=side,
                 means=means, var=var)
    if return_var:
        return (res_r if rows else None), means, var
    return (res_r if rows else None), means


@dataclass
class Partial:
    """Attention over a set of keys: o [B, Lq, H, D] (model dtype or fp32) and lse fp32 [B, H, Lq], in the rows' order.
    Rows with no keys: lse = -inf, o = 0."""

    o: Tensor
    lse: Tensor | None


def merge(a: Partial, b: Partial) -> Partial:
    """Attention over two disjoint key sets, as one (fused single-pass Triton kernel on CUDA, exact fp32 softmax)."""
    B, L, H, D = a.o.shape
    if _fast(a.o, b.o) and a.lse is not None and b.lse is not None and (D & (D - 1)) == 0:
        out = torch.empty_like(a.o)
        lse = torch.empty((B, H, L), dtype=torch.float32, device=a.o.device)
        la = a.lse.contiguous()
        lb = b.lse.contiguous()
        BLOCK_L = 16
        _merge_lse_kernel[(triton.cdiv(L, BLOCK_L), B * H)](
            a.o, la, b.o, lb, out, lse,
            a.o.stride(0), a.o.stride(1), a.o.stride(2),
            b.o.stride(0), b.o.stride(1), b.o.stride(2),
            out.stride(0), out.stride(1), out.stride(2),
            la.stride(0), la.stride(1),
            lb.stride(0), lb.stride(1),
            lse.stride(0), lse.stride(1),
            L, H, D=D, BLOCK_L=BLOCK_L, num_warps=4,
        )
        return Partial(o=out, lse=lse)
    lse = torch.logaddexp(a.lse, b.lse)
    finite = torch.isfinite(lse)
    safe = torch.where(finite, lse, 0.0)
    wa = torch.where(finite, torch.exp(a.lse - safe), 0.0).transpose(1, 2).unsqueeze(-1)
    wb = torch.where(finite, torch.exp(b.lse - safe), 0.0).transpose(1, 2).unsqueeze(-1)
    return Partial(o=(a.o.float() * wa + b.o.float() * wb).to(a.o.dtype), lse=lse)


@dataclass
class Selection:
    """Which keys each Q block attends to exactly; every other key is left to compensation (or dropped).

    unit  : "block" (K block ids) or "token" (K token positions), in permuted K order.
    idx   : int32 [B, H, nq, max_k]; the first count entries of a row are valid and strictly increasing, the rest -1.
    count : int32 [B, H, nq].
    """

    unit: Unit
    idx: Tensor
    count: Tensor
    _map: Tensor | None = field(default=None, repr=False)

    @classmethod
    def from_map(cls, block_map: Tensor, max_k: int | None = None) -> "Selection":
        """bool [B, H, nq, nk] -> block Selection (keeps the map for later readers). The width of ``idx`` is the
        largest count (read back to the host: one synchronization), or ``max_k`` when given (no synchronization; it
        must be at least the largest count, wider rows are padded with -1)."""
        nk = block_map.shape[-1]
        if _fast(block_map) and max_k is not None:
            return cls._from_map_gpu(block_map, max(int(max_k), 1), None)
        count = block_map.sum(-1, dtype=torch.int32)
        width = max(int(count.max()), 1) if max_k is None else max(int(max_k), 1)
        if _fast(block_map):
            return cls._from_map_gpu(block_map, width, count)
        ar = torch.arange(nk, device=block_map.device, dtype=torch.int32)
        keyed = torch.where(block_map, ar, torch.full_like(ar, nk))
        idx = torch.sort(keyed, dim=-1).values[..., :width]
        if idx.shape[-1] < width:
            idx = torch.cat([idx, idx.new_full((*idx.shape[:-1], width - idx.shape[-1]), nk)], -1)
        idx = torch.where(idx == nk, torch.full_like(idx, -1), idx).contiguous()
        return cls(unit="block", idx=idx, count=count, _map=block_map)

    @classmethod
    def _from_map_gpu(cls, block_map: Tensor, width: int, count: Tensor | None) -> "Selection":
        """GPU: one kernel compacts each row by a prefix count (no sort), pads it with -1 and counts it."""
        nk = block_map.shape[-1]
        rows = block_map.numel() // max(nk, 1)
        dev = block_map.device
        idx = torch.empty((*block_map.shape[:-1], width), dtype=torch.int32, device=dev)
        cnt = torch.empty(block_map.shape[:-1], dtype=torch.int32, device=dev) if count is None else count
        if rows:
            _compact[(rows,)](block_map.contiguous().view(torch.uint8), idx, cnt, nk, width, BLOCK=1024)
        return cls(unit="block", idx=idx, count=cnt, _map=block_map)

    def map(self, nk: int) -> Tensor:
        """bool [B, H, nq, nk] of a block Selection, built once."""
        if self._map is None:
            B, H, nq, max_k = self.idx.shape
            if _fast(self.idx):
                m = torch.zeros(B, H, nq, nk, dtype=torch.bool, device=self.idx.device)
                if m.numel():
                    _scatter_map[(B * H * nq,)](self.idx.contiguous(), m.view(torch.uint8), max_k, nk, BLOCK=1024)
                self._map = m
            else:
                m = torch.zeros(B, H, nq, nk + 1, dtype=torch.bool, device=self.idx.device)
                m.scatter_(-1, torch.where(self.idx < 0, torch.full_like(self.idx, nk), self.idx).long(), True)
                self._map = m[..., :nk]
        return self._map

    def pack(self, n: int) -> "Selection | PackedSelection":
        """The form to keep a selection in across steps: a bitmask over the ``n`` keys (K blocks or tokens) when that
        is smaller than ``idx``, else this Selection."""
        max_k = self.idx.shape[-1]
        if -(-n // 8) >= 4 * max_k:
            return self
        return PackedSelection(self.unit, self.bits(n), self.count, max_k)

    def unpack(self) -> "Selection":
        return self

    def bits(self, n: int) -> Tensor:
        """uint8 [B, H, nq, ceil(n / 8)]: key j of a row is bit j % 8 of byte j // 8 (``pack_rows``)."""
        B, H, nq, max_k = self.idx.shape
        return pack_rows(self.idx.reshape(-1, max_k).contiguous(), n).view(B, H, nq, -1)


@dataclass
class PackedSelection:
    """A Selection kept as a bitmask: bits uint8 [B, H, nq, ceil(n / 8)] (key j of a row is bit j % 8 of byte
    j // 8), count as in Selection, max_k the width of the unpacked idx."""

    unit: Unit
    bits: Tensor
    count: Tensor
    max_k: int

    def unpack(self) -> Selection:
        B, H, nq, n8 = self.bits.shape
        idx = unpack_rows(self.bits.view(-1, n8), self.count.reshape(-1), self.max_k)
        return Selection(self.unit, idx.view(B, H, nq, self.max_k), self.count)


_SM90_CUTE_UNPACK_BY_DEV: dict[int, Any] = {}


def _get_sm90_unpack(device: torch.device):
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    fn = _SM90_CUTE_UNPACK_BY_DEV.get(dev_idx)
    if fn is None:
        try:
            if torch.cuda.is_available() and torch.cuda.get_device_capability(device)[0] == 9:
                from magi_sparse.protect.se.lib.backends.sm90._select_cute import unpack_u32_sm90
                fn = unpack_u32_sm90
            else:
                fn = False
        except Exception:
            fn = False
        _SM90_CUTE_UNPACK_BY_DEV[dev_idx] = fn
    return fn


def unpack_rows(bits: Tensor, count: Tensor, max_k: int, pad: int = -1) -> Tensor:
    rows, n8 = bits.shape
    if bits.is_cuda and rows:
        if n8 > 0 and (n8 & 3) == 0 and bits.is_contiguous() and (bits.data_ptr() & 3) == 0 and max_k > 0:
            fn = _get_sm90_unpack(bits.device)
            if fn:
                return fn(bits, max_k, pad)
        out = torch.empty((rows, max_k), dtype=torch.int32, device=bits.device)
        _unpack[(rows,)](bits, out, n8, max_k, pad, BLOCK=_chunk(n8, 256), num_warps=1)
        return out
    out = torch.full((rows, max_k), pad, dtype=torch.int32, device=bits.device)
    if rows == 0:
        return out
    m = ((bits.unsqueeze(-1) >> torch.arange(8, dtype=torch.uint8)) & 1).view(rows, n8 * 8)
    row, pos = m.nonzero(as_tuple=True)  # row-major: each row's keys in increasing order
    rank = torch.arange(row.numel()) - (torch.cumsum(count, 0) - count)[row]
    out[row, rank] = pos.to(torch.int32)
    return out


def unpack_map(bits: Tensor, n: int) -> Tensor:
    rows, n8 = bits.shape
    if bits.is_cuda and rows:
        out = torch.empty((rows, n), dtype=torch.bool, device=bits.device)
        block = min(triton.next_power_of_2(n), 1024)
        r = max(2048 // block, 1)
        _unpack_map[(triton.cdiv(rows, r), triton.cdiv(n, block))](bits, out.view(torch.uint8), rows, n8, n, ROWS=r,
                                                                    BLOCK=block, num_warps=4)
        return out
    shifts = torch.arange(8, dtype=torch.uint8, device=bits.device)
    return ((bits.unsqueeze(-1) >> shifts) & 1).view(rows, n8 * 8)[:, :n].bool()


def pack_rows(idx: Tensor, n: int) -> Tensor:
    rows, max_k = idx.shape
    n8 = -(-n // 8)
    if idx.is_cuda and rows:
        out = torch.empty((rows, n8), dtype=torch.uint8, device=idx.device)
        _pack[(rows,)](idx, out, n8, max_k, BLOCK=_chunk(max_k, 512), num_warps=1)
        return out
    m = torch.zeros(rows, n8 * 8 + 1, dtype=torch.bool, device=idx.device)
    m.scatter_(-1, torch.where(idx < 0, n8 * 8, idx).long(), True)
    m = m[:, :n8 * 8].view(rows, n8, 8).to(torch.uint8)
    return (m << torch.arange(8, dtype=torch.uint8, device=idx.device)).sum(-1, dtype=torch.uint8)


def _chunk(width: int, cap: int) -> int:
    # shortcut: one warp per row and chunks swept by hand on H200 for block rows (n8 102, max_k 81-244: one chunk) and
    # token rows (n8 12,998, max_k 15,616); wider chunks or more warps were slower there; retune for other shapes
    return min(max(triton.next_power_of_2(width), 32), cap)


if triton is not None:
    @triton.jit
    def _tile(r, end, xb, ob, pb, sxl, sol, hm, dm, out_ty: tl.constexpr, PERM: tl.constexpr, WRITE: tl.constexpr,
              MEAN: tl.constexpr, VAR: tl.constexpr, BL: tl.constexpr):
        """Rows [r, r + BL) (below end) of a _rows program; returns (sum, sum_sq) [HG, BD] (0 without MEAN/VAR)."""
        i = r + tl.arange(0, BL)
        m = i < end
        src = i[:, None]
        dst = i[:, None]
        if PERM == 1:
            src = tl.load(pb + i[:, None], mask=m[:, None] & hm[None, :], other=0)
        if PERM == 2:
            dst = tl.load(pb + i[:, None], mask=m[:, None] & hm[None, :], other=0)
        mm = m[:, None, None] & dm
        val = tl.load(xb + src.to(tl.int64)[:, :, None] * sxl, mask=mm, other=0.0)
        if WRITE:
            tl.store(ob + dst.to(tl.int64)[:, :, None] * sol, val.to(out_ty), mask=mm)
        if MEAN or VAR:
            vf = val.to(tl.float32)
            s1 = tl.sum(vf, axis=0)
            s2 = tl.sum(vf * vf, axis=0) if VAR else tl.zeros([val.shape[1], val.shape[2]], dtype=tl.float32)
            return s1, s2
        else:
            z = tl.zeros([val.shape[1], val.shape[2]], dtype=tl.float32)
            return z, z

    @triton.jit
    def _rows(x_ptr, perm_ptr, out_ptr, mean_ptr, var_ptr, offs_ptr, sxb, sxl, sxh, spb, sph, sob, sol, soh, smb, smh,
              smn, svb, svh, svn, sfb, sfh, L, H, D, BLOCK: tl.constexpr, PERM: tl.constexpr, WRITE: tl.constexpr,
              MEAN: tl.constexpr, VAR: tl.constexpr, BL: tl.constexpr, HG: tl.constexpr, BD: tl.constexpr,
              EVEN: tl.constexpr):
        """Program (block n, heads [g HG, (g + 1) HG), batch b): rows [start, end) of the block, BL at a time. PERM 0:
        out[i] = x[i]; 1: out[i] = x[perm[i]]; 2: out[perm[i]] = x[i]. MEAN: the fp32 mean of the rows read. VAR: also
        the fp32 per-dim variance of each block in the same pass."""
        n = tl.program_id(0)
        h0 = tl.program_id(1) * HG
        b = tl.program_id(2).to(tl.int64)
        if BLOCK > 0:
            start = n * BLOCK
            end = tl.minimum(start + BLOCK, L)
        else:
            f = offs_ptr + b * sfb + h0 * sfh + n
            start = tl.load(f)
            end = tl.load(f + 1)
        d = tl.arange(0, BD)
        hh = h0 + tl.arange(0, HG)
        if EVEN:  # BD == D and HG divides H: no column mask (vector loads)
            hm = tl.full([HG], 1, tl.int1)
            dm = tl.full([1, HG, BD], 1, tl.int1)
        else:
            hm = hh < H
            dm = (d < D)[None, None, :] & hm[None, :, None]  # [1, HG, BD]
        xb = x_ptr + b * sxb + hh[None, :, None] * sxh + d[None, None, :]
        ob = out_ptr + b * sob + hh[None, :, None] * soh + d[None, None, :]
        pb = perm_ptr + b * spb + hh[None, :] * sph  # [1, HG]
        if BLOCK == BL:  # one tile per program (the copies): no loop
            acc, acc2 = _tile(start, end, xb, ob, pb, sxl, sol, hm, dm, out_ptr.dtype.element_ty, PERM, WRITE, MEAN,
                              VAR, BL)
        else:
            acc = tl.zeros([HG, BD], dtype=tl.float32)
            acc2 = tl.zeros([HG, BD], dtype=tl.float32)
            for r in range(start, end, BL):
                s1, s2 = _tile(r, end, xb, ob, pb, sxl, sol, hm, dm, out_ptr.dtype.element_ty, PERM, WRITE, MEAN, VAR,
                               BL)
                acc += s1
                if VAR:
                    acc2 += s2
        if MEAN or VAR:
            cnt = tl.maximum((end - start).to(tl.float32), 1.0)
            mu = acc / cnt
            if MEAN:
                tl.store(mean_ptr + b * smb + hh[:, None] * smh + n * smn + d[None, :], mu,
                         mask=hm[:, None] & (d < D)[None, :])
            if VAR:
                v_out = tl.maximum(acc2 / cnt - mu * mu, 0.0)
                tl.store(var_ptr + b * svb + hh[:, None] * svh + n * svn + d[None, :], v_out,
                         mask=hm[:, None] & (d < D)[None, :])

    @triton.jit
    def _compact(map_ptr, idx_ptr, count_ptr, nk, width, BLOCK: tl.constexpr):
        """Row r of a bool map -> its set columns, ascending, in the first slots of row r of idx (prefix count), -1
        after them; count[r] = its number of set columns."""
        row = tl.program_id(0).to(tl.int64)
        seen = 0
        for start in range(0, nk, BLOCK):
            offs = start + tl.arange(0, BLOCK)
            bit = (tl.load(map_ptr + row * nk + offs, mask=offs < nk, other=0) != 0).to(tl.int32)
            slot = seen + tl.cumsum(bit, 0) - bit
            tl.store(idx_ptr + row * width + slot, offs.to(tl.int32), mask=(bit == 1) & (slot < width))
            seen += tl.sum(bit, 0)
        tl.store(count_ptr + row, seen)
        for start in range(seen, width, BLOCK):
            offs = start + tl.arange(0, BLOCK)
            tl.store(idx_ptr + row * width + offs, tl.full([BLOCK], -1, tl.int32), mask=offs < width)


    @triton.jit
    def _scatter_map(idx_ptr, map_ptr, width, nk, BLOCK: tl.constexpr):
        row = tl.program_id(0).to(tl.int64)
        for start in range(0, width, BLOCK):
            offs = start + tl.arange(0, BLOCK)
            j = tl.load(idx_ptr + row * width + offs, mask=offs < width, other=-1)
            tl.store(map_ptr + row * nk + j, tl.full([BLOCK], 1, tl.uint8), mask=(j >= 0) & (j < nk))

    @triton.jit
    def _merge_lse_kernel(
        O1, L1, O2, L2, OUT, LOUT,
        s1_b, s1_l, s1_h,
        s2_b, s2_l, s2_h,
        so_b, so_l, so_h,
        l1_b, l1_h,
        l2_b, l2_h,
        lo_b, lo_h,
        L, H, D: tl.constexpr, BLOCK_L: tl.constexpr,
    ):
        """Fused single-pass online-softmax merge of two disjoint Partial(o, lse) outputs."""
        pid_l = tl.program_id(0)
        pid_bh = tl.program_id(1).to(tl.int64)
        b = pid_bh // H
        h = pid_bh % H
        offs_l = pid_l * BLOCK_L + tl.arange(0, BLOCK_L)
        mask_l = offs_l < L
        offs_l64 = offs_l.to(tl.int64)
        offs_d = tl.arange(0, D)

        l1 = tl.load(L1 + b * l1_b + h * l1_h + offs_l64, mask=mask_l, other=-float("inf"))
        l2 = tl.load(L2 + b * l2_b + h * l2_h + offs_l64, mask=mask_l, other=-float("inf"))
        m = tl.maximum(l1, l2)
        finite = m > -1e30
        m_safe = tl.where(finite, m, 0.0)
        e1 = tl.where(finite, tl.exp(l1 - m_safe), 0.0)
        e2 = tl.where(finite, tl.exp(l2 - m_safe), 0.0)
        denom = e1 + e2
        lout = tl.where(finite, m_safe + tl.log(tl.maximum(denom, 1e-38)), -float("inf"))
        tl.store(LOUT + b * lo_b + h * lo_h + offs_l64, lout, mask=mask_l)

        w1 = tl.where(denom > 0.0, e1 / denom, 0.0)
        w2 = tl.where(denom > 0.0, e2 / denom, 0.0)
        v1 = tl.load(O1 + b * s1_b + offs_l64[:, None] * s1_l + h * s1_h + offs_d[None, :],
                     mask=mask_l[:, None], other=0.0).to(tl.float32)
        v2 = tl.load(O2 + b * s2_b + offs_l64[:, None] * s2_l + h * s2_h + offs_d[None, :],
                     mask=mask_l[:, None], other=0.0).to(tl.float32)
        res = v1 * w1[:, None] + v2 * w2[:, None]
        tl.store(OUT + b * so_b + offs_l64[:, None] * so_l + h * so_h + offs_d[None, :],
                 res.to(OUT.dtype.element_ty), mask=mask_l[:, None])

    @triton.jit
    def _csort_seg_first_op(lab_a, pos_a, lab_b, pos_b):
        return lab_b, tl.where(lab_a == lab_b, pos_a, pos_b)

    @triton.jit
    def _csort_tiled_hist_kernel(LABELS, TCOUNTS, Lv, nchunks, K: tl.constexpr, CHUNK: tl.constexpr):
        cid = tl.program_id(0)
        bh = tl.program_id(1).to(tl.int64)
        base_out = TCOUNTS + (bh * nchunks + cid) * K
        r = cid * CHUNK + tl.arange(0, CHUNK)
        m = r < Lv
        lab = tl.load(LABELS + bh * Lv + r, mask=m, other=0)
        tl.atomic_add(base_out + lab, 1, mask=m)

    @triton.jit
    def _csort_tiled_scan_kernel(
        TCOUNTS, TOFFS, COUNTS, OFFSETS, PERM_OUT,
        L, Lv, pin_first, nchunks,
        K: tl.constexpr, BK: tl.constexpr, P: tl.constexpr,
    ):
        bh = tl.program_id(0).to(tl.int64)
        if pin_first > 0:
            for p0 in range(0, pin_first, P):
                p = p0 + tl.arange(0, P)
                tl.store(PERM_OUT + bh * L + p, p.to(tl.int32), mask=p < pin_first)
        k = tl.arange(0, BK)
        m = k < K
        acc = tl.zeros([BK], dtype=tl.int32)
        for c in range(0, nchunks):
            idx = (bh * nchunks + c) * K + k
            v = tl.load(TCOUNTS + idx, mask=m, other=0)
            tl.store(TOFFS + idx, acc, mask=m)
            acc += v
        tl.store(COUNTS + bh * K + k, acc, mask=m)
        bucket_base = tl.cumsum(acc, axis=0) - acc
        off_base = OFFSETS + bh * (K + 1)
        tl.store(off_base + k, bucket_base, mask=m)
        tl.store(off_base + K, Lv)

    @triton.jit
    def _csort_bitonic_scatter_kernel(
        LABELS, TOFFS, OFFSETS, PERM_OUT,
        Lv, L, pin_first, nchunks,
        K: tl.constexpr, CHUNK: tl.constexpr, SHIFT: tl.constexpr,
    ):
        """Bitwise-exact stable counting scatter via in-register bitonic sort of CHUNK contiguous tokens."""
        cid = tl.program_id(0)
        bh = tl.program_id(1).to(tl.int64)
        r0 = cid * CHUNK
        idx = tl.arange(0, CHUNK)
        r = r0 + idx
        m = r < Lv
        lab = tl.load(LABELS + bh * Lv + r, mask=m, other=K)
        packed = (lab << SHIFT) | idx
        sp = tl.sort(packed)
        s_lab = sp >> SHIFT
        s_idx = sp & (CHUNK - 1)
        valid = s_lab < K
        _, run_start = tl.associative_scan((s_lab, idx), axis=0, combine_fn=_csort_seg_first_op)
        rank_in_chunk = idx - run_start

        toff_base = TOFFS + (bh * nchunks + cid) * K
        off_base = OFFSETS + bh * (K + 1)
        out_bh = PERM_OUT + bh * L + pin_first

        pos_in_bucket = tl.load(toff_base + s_lab, mask=valid, other=0) + rank_in_chunk
        dst = tl.load(off_base + s_lab, mask=valid, other=0) + pos_in_bucket
        tl.store(out_bh + dst.to(tl.int64), (r0 + s_idx + pin_first).to(tl.int32), mask=valid)

    @triton.jit
    def _imax(a, b):
        return tl.maximum(a, b)

    @triton.jit
    def _unpack(bits_ptr, out_ptr, n8, max_k, pad, BLOCK: tl.constexpr):
        """Work per key, not per bit: per chunk of BLOCK bytes, its slots [seen, seen + total) of the output row are
        cleared, each nonzero byte writes a key (first slot, byte, value) at its first slot, and each slot takes the
        running max of the keys: its byte and its rank in it, then its bit by a 3-step select."""
        row = tl.program_id(0).to(tl.int64)
        src = bits_ptr + row * n8
        dst = out_ptr + row * max_k
        seen = 0
        for start in range(0, n8, BLOCK):
            if seen < max_k:
                offs = start + tl.arange(0, BLOCK)
                byte = tl.load(src + offs, mask=offs < n8, other=0).to(tl.int32)
                pc = libdevice.popc(byte)
                excl = tl.cumsum(pc, 0) - pc
                total = tl.sum(pc, 0)
                for o in range(0, total, BLOCK):
                    s = seen + o + tl.arange(0, BLOCK)
                    tl.store(dst + s, tl.full((BLOCK,), -1, tl.int32), mask=(s < seen + total) & (s < max_k))
                tl.debug_barrier()
                key = (excl << 18) | (tl.arange(0, BLOCK) << 8) | byte  # excl < 8 * BLOCK <= 2^13: fits 31 bits
                tl.store(dst + seen + excl, key, mask=(byte != 0) & (seen + excl < max_k))
                tl.debug_barrier()
                carry = -1
                for o in range(0, total, BLOCK):
                    loc = o + tl.arange(0, BLOCK)
                    s = seen + loc
                    live = (loc < total) & (s < max_k)
                    k = tl.maximum(tl.associative_scan(tl.load(dst + s, mask=live, other=-1), 0, _imax), carry)
                    carry = tl.max(k, 0)
                    r = loc - (k >> 18)
                    v = k & 255
                    p = (start + ((k >> 8) & 1023)) * 8
                    c = libdevice.popc(v & 15)
                    up = r >= c
                    r = tl.where(up, r - c, r)
                    v = tl.where(up, v >> 4, v)
                    p = tl.where(up, p + 4, p)
                    c = libdevice.popc(v & 3)
                    up = r >= c
                    r = tl.where(up, r - c, r)
                    v = tl.where(up, v >> 2, v)
                    p = tl.where(up, p + 2, p)
                    tl.store(dst + s, tl.where(r >= (v & 1), p + 1, p), mask=live)  # each thread its own slots
                seen += total
        for start in range(seen, max_k, BLOCK):
            offs = start + tl.arange(0, BLOCK)
            tl.store(dst + offs, tl.full((BLOCK,), pad, tl.int32), mask=offs < max_k)

    @triton.jit
    def _unpack_map(bits_ptr, out_ptr, rows, n8, n, ROWS: tl.constexpr, BLOCK: tl.constexpr):
        r = (tl.program_id(0) * ROWS + tl.arange(0, ROWS)).to(tl.int64)[:, None]
        c = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)[None, :]
        m = (r < rows) & (c < n)
        byte = tl.load(bits_ptr + r * n8 + (c >> 3), mask=m, other=0)
        tl.store(out_ptr + r * n + c, (byte >> (c & 7).to(tl.uint8)) & 1, mask=m)

    @triton.jit
    def _seg_sum(a, b):  # segmented sum: bit 16 starts a segment, the low bits are the sum
        return tl.where(b >= 65536, b, (a & 65536) | ((a & 65535) + b))

    @triton.jit
    def _pack(idx_ptr, out_ptr, n8, max_k, BLOCK: tl.constexpr):
        row = tl.program_id(0).to(tl.int64)
        src = idx_ptr + row * max_k
        dst = out_ptr + row * n8
        for start in range(0, n8, BLOCK):
            offs = start + tl.arange(0, BLOCK)
            tl.store(dst + offs, tl.zeros((BLOCK,), tl.uint8), mask=offs < n8)
        tl.debug_barrier()  # the zeros land before the bytes below
        carry = 0
        for start in range(0, max_k, BLOCK):
            offs = start + tl.arange(0, BLOCK)
            x = tl.load(src + offs, mask=offs < max_k, other=-1)
            prv = tl.load(src + offs - 1, mask=(offs >= 1) & (offs <= max_k), other=-1)
            nxt = tl.load(src + offs + 1, mask=offs + 1 < max_k, other=-1)
            byte = x >> 3
            first = (prv >> 3) != byte
            val = tl.where(x >= 0, 1 << (x & 7), 0)
            val += tl.where((offs == start) & ~first, carry, 0)  # the byte the previous chunk left open
            seg = tl.associative_scan(tl.where(first, 65536, 0) | val, 0, _seg_sum) & 65535
            tl.store(dst + byte, seg.to(tl.uint8), mask=(x >= 0) & ((nxt >> 3) != byte))
            carry = tl.sum(tl.where(offs == start + BLOCK - 1, seg, 0), 0)


def modality_spans(
    tokens: TokenLayout | None,
    groups: tuple[tuple[int, ...], ...],
    start: int = 0,
    end: int | None = None,
) -> tuple[tuple[slice, ...], ...]:
    """Coalesced slices per disjoint tag group, relative to the start of the requested interval."""
    if start < 0 or (end is not None and end < start):
        raise Refused(f"invalid modality span bounds [{start}, {end})")
    by_tag = {}
    for i, group in enumerate(groups):
        for tag in group:
            if tag in by_tag:
                raise Refused(f"duplicate modality tag {tag}")
            by_tag[tag] = i

    if tokens is None or start >= len(tokens) or start == end:
        return tuple(() for _ in groups)
    hi = len(tokens) if end is None else end
    spans: list[list[slice]] = [[] for _ in groups]
    for tag, a, b in tokens.segments:
        if a >= hi:
            break
        if b <= start or tag not in by_tag:
            continue
        runs = spans[by_tag[tag]]
        lo = max(a, start) - start
        if runs and runs[-1].stop == lo:
            lo = runs.pop().start
        runs.append(slice(lo, min(b, hi) - start))
    return tuple(tuple(runs) for runs in spans)


__all__ = ["FIXED_BLOCK_MULTIPLE", "PackedSelection", "Partial", "Selection", "SideLayout", "Unit", "block_mean", "fixed_side", "head_major", "merge", "modality_spans", "pack_rows", "permute_rows", "rows_and_means", "stable_counting_sort", "unpack_map", "unpack_rows", "unpermute_lse", "unpermute_rows", "varlen_side"]
