"""S8 + stable Protect. B300 kernels are imported only for selected requests."""
from contextlib import contextmanager
from functools import lru_cache
import json
from math import prod, isfinite
from pathlib import Path
from types import MethodType

# Frozen measurements. Budget interpolation varies with the number of video
# positions, not a whitelist of durations, aspect ratios, or text lengths.
ANCHORS = ((93600, 4), (226800, 10))
SKIP = (5, 6, 8, 9, 10, 12, 13, 14)
KEYS = {(s, j) for s in (3, 4, 7, 11) for j in range(6, 23)}
KEYS.update((15, j) for j in range(2, 38))


@lru_cache(maxsize=2)
def _table(label):
    path = Path(__file__).with_name(f"protect_{label}.json")
    raw = json.loads(path.read_text(encoding="utf-8"))
    table = {tuple(map(int, key.split("."))): value for key, value in raw.items()}
    if (table.keys() != KEYS or any(not isfinite(x) or not 0 < x < 1 for x in table.values())
            or abs(sum(table.values()) / len(KEYS) - 0.24) > 1e-7):
        raise ValueError(f"Invalid Protect schedule in {path.name}")
    return table


def budget(video):
    (lo, short), (hi, long) = ANCHORS
    if video <= lo:
        return _table(short).copy()
    if video >= hi:
        return _table(long).copy()
    weight = (video - lo) / (hi - lo)
    a, b = _table(short), _table(long)
    return {k: x + weight * (b[k] - x) for k, x in a.items()}


def resolve_mode(mode, seq, fps, steps, preset, world, capability):
    if mode not in ("auto", "protect"):
        return mode
    if capability != (10, 3) and mode == "auto":
        return "late384" if capability == (10, 0) else "off"
    # The selector packs at most 2048 128-key blocks. Tiny video partitions
    # cannot initialize the K clustering or form a useful sparse selection.
    supported = (
        capability == (10, 3) and world == 8 and steps == 16 and preset == "stack9"
        and seq.V == prod(seq.grid) and seq.A > 0 and seq.valid > seq.V + seq.A
        and seq.total % world == 0 and 0 <= seq.total - seq.valid < world
        and seq.V >= 128 * 2 and seq.valid <= 2048 * 128
    )
    if not supported and mode == "protect":
        raise ValueError("Protect requires 8 SM103 GPUs, stack9, 16 T2V steps, "
                         "at least 256 video positions and at most 262144 valid positions")
    return "protect" if supported else "off"


@contextmanager
def _neon(owner, seq, *, prealloc_buffer: bool = False):
    # Keep the normal stack9 path for the short kernels' row range. For
    # larger sequences, reuse a single workspace only if its size matches.
    rows = seq.total // 8
    if rows <= 12288 or rows >= 32768:
        yield None
        return
    import torch
    from inference.model import magi2 as m
    from .neon_long import LongBuffer, OptIn
    impl = owner._b300_long
    if impl is None or (impl.rows, impl.valid) != (rows, seq.valid):
        if impl is not None:
            impl.buffer = None
        owner._b300_long = None
        impl = OptIn(m, owner.model, seq.valid)
        if not impl.ready:
            raise RuntimeError("B300 long Neon validation failed across ranks")
        owner._b300_long = impl
    if prealloc_buffer and impl.buffer is None:
        dev = getattr(owner, "device", torch.device(f"cuda:{impl.device}"))
        if getattr(dev, "type", None) == "cuda":
            impl.buffer = LongBuffer(torch.empty((1,), device=dev, dtype=torch.bfloat16), impl.rows)
    impl.n = 0
    bound = []
    try:
        for layer in owner.model.modules():
            if isinstance(layer, m.MoELayer):
                previous = vars(layer).get("forward")
                bound.append((layer, previous))
                layer.forward = MethodType(impl.candidate, layer)
        yield impl
    finally:
        for layer, previous in bound:
            if previous is None:
                del layer.forward
            else:
                layer.forward = previous


@contextmanager
def s8_scope(owner, seq, plan, cache_stats, mode, spec, *, fa4_rebalancer=None):
    from magi_cache.dit import cached
    from magi_cache.sharded_hybrid import HybridPlan, agy_hybrid_cached

    is_hybrid = isinstance(plan, HybridPlan)
    if mode != "protect":
        from magi_sparse import activate
        cache_cm = (
            agy_hybrid_cached(owner.model, seq, 16, plan, stats=cache_stats, fa4_rebalancer=fa4_rebalancer)
            if is_hybrid
            else cached(owner.model, seq, 16, plan, stats=cache_stats)
        )
        with cache_cm, activate(owner.model, seq, spec) as stats:
            yield stats
        return
    from .overlay import overlay
    if is_hybrid:
        if plan.skip != SKIP or not (0 <= plan.front <= 2 and 0 <= plan.back <= 2):
            raise ValueError("Protect requires the S8 skip schedule with 0 <= front, back <= 2")
    elif (plan.skip, plan.front, plan.back, plan.order, plan.gain, plan.feedback) != (SKIP, 2, 2, 1, .65, .7):
        raise ValueError("Protect requires the S8 plan")
    if len(owner.model.block.layers) != 40:
        raise ValueError("Protect requires 40 transformer layers")
    table = budget(seq.V)
    stats = {}
    with _neon(owner, seq, prealloc_buffer=(fa4_rebalancer is not None)) as impl:
        cache_cm = (
            agy_hybrid_cached(owner.model, seq, 16, plan, stats=cache_stats, fa4_rebalancer=fa4_rebalancer)
            if is_hybrid
            else cached(owner.model, seq, 16, plan, stats=cache_stats)
        )
        with cache_cm:
            with overlay(owner.model, seq, table, stats, 'spread', front=plan.front):
                yield stats
        if (cache_stats.get("cache_dit_hits") != list(SKIP) or stats.get("visits") != len(KEYS)
                or (impl is not None and impl.n != 36 * (16 - len(SKIP)))):
            raise RuntimeError("Incomplete S8 + Protect execution")
        stats.update(sparse_calls=stats["calls"], neon_long_calls=impl.n if impl else 0)
