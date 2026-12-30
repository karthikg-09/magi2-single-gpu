"""BF16 SM103 expert dispatch. Install after ap_router + ap_gatedirect.

Only the layout of rows within each expert is allowed to vary. Every projection
and the ordered FP32 weighted sum are the original kernels. No collectives.
"""

import os

import torch
import triton
import triton.language as tl
from .ap_direct import gated
from .fast import _combine
from torch.nn.functional import grouped_mm


@triton.jit
def _hist(Ids, Counts, N, B: tl.constexpr):
    h = tl.program_id(1)
    start = tl.program_id(0) * B
    lane = tl.arange(0, B)
    remaining = tl.minimum(B, N - start)
    idx = tl.load(Ids + h * N + start + lane, lane < remaining, 0)
    bins = tl.arange(0, 256)
    counts = tl.histogram(idx, 256) - tl.where(bins == 0, B - remaining, 0)
    tl.atomic_add(Counts + h * 256 + bins, counts, counts != 0, sem="relaxed")


@triton.jit
def _scan(Starts, Ends):
    e = tl.arange(0, 512)
    count = tl.load(Starts + e)
    end = tl.cumsum(count, 0)
    tl.store(Ends + e, end)
    tl.store(Starts + e, end - count)


@triton.jit
def _assign(Ids, Starts, Inv, N, B: tl.constexpr):
    h = tl.program_id(1)
    j = tl.program_id(0) * B + tl.arange(0, B)
    off = h * N + j
    e = tl.load(Ids + off, j < N, 0)
    rank = tl.atomic_add(Starts + h * 256 + e, 1, j < N, sem="relaxed")
    tl.store(Inv + off, rank, j < N)


@triton.jit
def _scatter(X, Inv, Out, S):
    t = tl.program_id(0)
    h = tl.program_id(1)
    cols = tl.arange(0, 512)
    x = tl.load(X + (t * 2 + h) * 512 + cols)
    for k in tl.static_range(8):
        row = tl.load(Inv + (h * S + t) * 8 + k)
        tl.store(Out + row * 512 + cols, x, eviction_policy="evict_first")


def bucket(x, ids, warps=2):
    s = x.shape[0]
    n = s * 8
    starts = ids.new_zeros((512,))
    ends = torch.empty_like(starts)
    inv = torch.empty_like(ids)
    _hist[(triton.cdiv(n, 1024), 2)](ids, starts, n, 1024, num_warps=4)
    _scan[(1,)](starts, ends, num_warps=4)
    _assign[(triton.cdiv(n, 256), 2)](ids, starts, inv, n, 256, num_warps=4)
    inputs = x.new_empty((n * 2, 512))
    _scatter[(s, 2)](x, inv, inputs, s, num_warps=warps)
    return inputs, ends, inv


def install(m):
    orig = m.MultiHeadMoE._experts
    scatter_warps = int(os.getenv("EV_SCATTER_WARPS", "2"))
    combine_warps = int(os.getenv("EV_COMBINE_WARPS", "2"))
    if scatter_warps not in (1, 2, 4, 8) or combine_warps not in (1, 2, 4, 8):
        raise ValueError("EV_SCATTER_WARPS and EV_COMBINE_WARPS must be 1, 2, 4 or 8")

    def experts(self, x, probs, ids):
        s, h, d = x.shape
        w = self.W_gate_up
        if (
            torch.is_grad_enabled()
            or not x.is_cuda
            or x.dtype != torch.bfloat16
            or s == 0
            or h != 2
            or d != 512
            or s * 16 * 512 >= 2**31
            or self.num_experts != 256
            or self.top_k != 8
            or not x.is_contiguous()
            or ids.dtype != torch.int32
            or ids.shape != (h, s, 8)
            or not ids.is_contiguous()
            or probs.shape != (h, s, 8)
            or probs.dtype != torch.float32
            or w.shape != (512, 4096, 512)
            or w.dtype != torch.bfloat16
            or not w.is_contiguous()
            or torch.cuda.get_device_capability(x.device) != (10, 3)
            or torch.cuda.is_current_stream_capturing()
        ):
            return orig(self, x, probs, ids)
        inputs, ends, inv = bucket(x, ids, scatter_warps)
        hidden = gated(inputs, w, ends, 128, 256, 64, 16, 8, 3, True)
        del inputs
        out = grouped_mm(hidden, self.W_down.mT, offs=ends)
        del hidden
        y = torch.empty_like(x)
        _combine[(s * h,)](
            out, inv, probs.contiguous(), y, s, 8, h, d, enable_fp_fusion=False, num_warps=combine_warps
        )
        return y

    m.MultiHeadMoE._experts = experts
