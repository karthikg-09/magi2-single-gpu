"""Four-stream inference kernels for manifold hyper-connections."""

import torch
import triton
import triton.language as tl


@triton.jit
def _sinkhorn(matrix, result, tokens, steps: tl.constexpr, eps: tl.constexpr):
    token = tl.program_id(0).to(tl.int64) * 8 + tl.arange(0, 8)
    axis = tl.arange(0, 4)
    offsets = token[:, None, None] * 16 + axis[None, :, None] * 4 + axis[None, None, :]
    valid = token[:, None, None] < tokens
    values = tl.load(matrix + offsets, valid, 0.0) + eps
    for iteration in range(steps):
        cols = tl.sum(values, 1) + eps
        values = tl.div_rn(values, tl.broadcast_to(cols[:, None, :], 8, 4, 4))
        rows = tl.sum(values, 2) + eps
        values = tl.div_rn(values, tl.broadcast_to(rows[:, :, None], 8, 4, 4))
    tl.store(result + offsets, values, valid)


@triton.jit
def _mix(streams, weights, branch, gates, result, width: tl.constexpr, post: tl.constexpr):
    token = tl.program_id(0).to(tl.int64)
    channel = tl.program_id(1) * 512 + tl.arange(0, 512)
    base = token * (4 * width) + channel
    first = tl.load(streams + base).to(tl.float32)
    second = tl.load(streams + base + width).to(tl.float32)
    third = tl.load(streams + base + 2 * width).to(tl.float32)
    fourth = tl.load(streams + base + 3 * width).to(tl.float32)
    count: tl.constexpr = 4 if post else 1
    for row in tl.static_range(count):
        index = token * count + row
        coeff = weights + index * 4
        mixed = first * tl.load(coeff).to(tl.float32)
        mixed += second * tl.load(coeff + 1).to(tl.float32)
        mixed += third * tl.load(coeff + 2).to(tl.float32)
        mixed += fourth * tl.load(coeff + 3).to(tl.float32)
        if post:
            mixed += tl.load(gates + index).to(tl.float32) * tl.load(branch + token * width + channel).to(tl.float32)
        tl.store(result + index * width + channel, mixed)


def pre_mix(streams, pre, post, res, steps, eps):
    tokens, _, width = streams.shape
    matrix = torch.softmax(res.view(tokens, 4, 4), dim=-1)
    residual = torch.empty_like(matrix, dtype=streams.dtype)
    _sinkhorn[(triton.cdiv(tokens, 8),)](matrix, residual, tokens, steps, eps, num_warps=1)
    weights = torch.sigmoid(pre).to(streams.dtype).contiguous()
    mixed = streams.new_empty((tokens, width))
    _mix[(tokens, width // 512)](streams, weights, None, None, mixed, width, False)
    return (2 * torch.sigmoid(post)).to(streams.dtype), residual, mixed


def post_mix(streams, branch, gates, residual):
    tokens, _, width = streams.shape
    result = torch.empty_like(streams)
    _mix[(tokens, width // 512)](streams, residual, branch, gates, result, width, True)
    return result
