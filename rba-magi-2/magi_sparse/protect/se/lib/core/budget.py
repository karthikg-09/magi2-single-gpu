"""Sparse call budgets and row counts."""

from __future__ import annotations

import math
from numbers import Real
from operator import index

import torch
from torch import Tensor

from magi_sparse.protect.se.harness.errors import Refused


def per_row(value: float | Tensor, B: int, H: int, nq: int, device) -> Tensor:
    """A budget (float, [H] or [B, H, nq]) as fp32 [B, H, nq]."""
    v = torch.as_tensor(value, dtype=torch.float32, device=device)
    return (v.view(1, H, 1) if v.ndim == 1 else v).expand(B, H, nq)


def blocks_per_row(density: float | Tensor, B: int, H: int, nq: int, nk: int, device) -> Tensor:
    """K blocks per Q block: round(density x nk), at least 1 and at most nk."""
    return (per_row(density, B, H, nq, device) * nk).round().clamp(1, nk).to(torch.int32)


def tokens_per_row(density: float, Lk: int, tile: int = 128) -> int:
    """K tokens per Q block: density x Lk rounded up to a multiple of ``tile`` (at least one tile), at most Lk."""
    tokens = max(1, math.ceil(float(density) * Lk))
    return min(((tokens + tile - 1) // tile) * tile, Lk)


def constant(kind: str, value: float) -> float:
    if kind == "threshold":
        if not math.isfinite(value):
            raise Refused(f"a threshold budget is a finite number, got {value}")
    elif kind not in ("density", "mass") or not 0 <= value <= 1:
        raise Refused(f"budget must be density or mass in [0, 1], or a threshold, got {kind} {value}")
    return float(value)


def _index(value, name):
    try:
        if isinstance(value, bool) or getattr(value, "dtype", None) == torch.bool:
            raise TypeError
        i = index(value)
    except TypeError as exc:
        raise Refused(f"{name} requires integer indices") from exc
    if i < 0:
        raise Refused(f"{name} requires nonnegative indices")
    return i


def layer_set(spec, *, limit: int | None = None) -> frozenset[int]:
    """5, "3-7" (inclusive), "0-3,7" or a list of them -> layer set."""
    if isinstance(spec, (list, tuple, set, frozenset)):
        return frozenset().union(*(layer_set(s, limit=limit) for s in spec))
    indices = set()
    for part in spec.split(",") if isinstance(spec, str) else [spec]:
        if isinstance(part, str):
            lo, sep, hi = part.strip().partition("-")
            hi = hi if sep else lo
            if not lo.strip().isdecimal() or not hi.strip().isdecimal() or int(lo) > int(hi):
                raise Refused(f"invalid index range {part!r}")
            start, end = int(lo), int(hi)
        else:
            start = end = _index(part, "range")
        if limit is not None and end >= limit:
            raise Refused(f"index {end} outside [0, {limit})")
        indices.update(range(start, end + 1))
    return frozenset(indices)


def _is_real(value):
    # Inspect sequence elements before tensor promotion can turn [True, 2] into integers.
    if isinstance(value, (list, tuple)):
        return all(_is_real(item) for item in value)
    if isinstance(value, Real):
        return not isinstance(value, bool)
    raw = torch.as_tensor(value)
    return raw.dtype != torch.bool and not raw.is_complex()


def _fp64(value, name, device=None):
    try:
        if not _is_real(value):
            raise TypeError
        x = torch.as_tensor(value, dtype=torch.float64, device=device).detach()
    except (TypeError, ValueError, RuntimeError, OverflowError) as exc:
        raise Refused(f"{name} must contain real numbers") from exc
    if not x.numel() or not x.isfinite().all():
        raise Refused(f"{name} must be nonempty and finite")
    return x


def allocate(weights, target, lo=0.0, hi=1.0, cost=None) -> Tensor:
    """Return FP64 clamp(scale * weights, lo, hi) with cost-weighted mean target.

    Supply only active entries. Bounds and costs broadcast to the shape of weights.
    """
    weights = _fp64(weights, "weights")
    target = _fp64(target, "target", weights.device)
    if target.ndim:
        raise Refused("target must be a scalar")
    target = float(target)

    def broadcast(value, name):
        x = _fp64(value, name, weights.device)
        try:
            return x.expand_as(weights)
        except RuntimeError as exc:
            raise Refused(f"{name} must broadcast to weights.shape {tuple(weights.shape)}") from exc

    lo, hi = broadcast(lo, "lo"), broadcast(hi, "hi")
    cost = broadcast(1.0 if cost is None else cost, "cost")
    if (weights <= 0).any() or (cost <= 0).any():
        raise Refused("weights and cost must be positive")
    if ((lo < 0) | (lo > hi) | (hi > 1)).any():
        raise Refused("bounds must satisfy 0 <= lo <= hi <= 1")

    # A common power of two keeps the sum finite without changing cost ratios.
    cost = torch.ldexp(cost, 1 - torch.frexp(cost.max()).exponent)
    total_cost = cost.sum()

    def mean(d):
        # Center first so a constant bound has its exact mean at any grid size.
        base = d.min()
        return float(base + (cost * (d - base)).sum() / total_cost)

    minimum, maximum = mean(lo), mean(hi)
    if not minimum <= target <= maximum:
        raise Refused(f"infeasible target {target} outside cost-weighted bounds [{minimum}, {maximum}]")
    if target == minimum:
        return lo.clone()
    if target == maximum:
        return hi.clone()

    # Bracket the scale by powers of two first. The scale itself can exceed FP64
    # range even when every input and every allocated density is representable.
    fraction, exponent = torch.frexp(weights)

    def scaled(multiplier, power):
        return torch.ldexp(fraction * multiplier, exponent + power).clamp(lo, hi)

    low_power = -1075 - int(exponent.max())  # below the smallest FP64 subnormal
    high_power = 1 - int(exponent.min())     # even the smallest weight reaches 1
    while high_power - low_power > 1:
        power = (low_power + high_power) // 2
        if mean(scaled(1., power)) < target:
            low_power = power
        else:
            high_power = power

    left, right = 1., 2.
    while True:
        mid = (left + right) / 2
        d = scaled(mid, low_power)
        actual = mean(d)
        if actual == target or mid in (left, right):
            return d
        if actual < target:
            left = mid
        else:
            right = mid


__all__ = ["allocate", "blocks_per_row", "constant", "layer_set", "per_row", "tokens_per_row"]
