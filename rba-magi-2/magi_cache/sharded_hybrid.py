"""AGY-Hybrid-ShardedKV: Sharded 1/8th Video KV cache + Log-SNR Lambda residual extrapolator.

Key improvements over the legacy replicated Cache-DiT S8 adapter:
  1. ShardedPackedKV: stores only each rank's 1/W BF16 Video KV shard (~4.33 GiB/rank vs
     33.8 GiB replicated on 8x B300 -> saves 29.10 GiB VRAM, bit-equivalent), reusing a single
     scratch buffer to overlap async `dist.all_gather_into_tensor` with A/T `pre_norm` + QKV.
  2. LambdaVideoResidual: zero `cache-dit` dependency; 1st-order capped extrapolation in MAGI-2's
     shifted flow-matching log-SNR coordinate `lambda_t = log((1 - t) / t)` with `VideoCorrection`.
  3. Supports `front=0, back=0` (320 video blocks) as well as any valid `front, back >= 0`,
     arbitrary T2V sequence lengths (`seq.V % world == 0` fast path and general padded shard path),
     exact 104/104 SparseEngine Protect compatibility, and optional bit-exact FA4 rebalancing.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import math
from types import SimpleNamespace
from typing import Any, Optional

import torch
import torch.distributed as dist

from .dit import Middle, VideoCorrection
from .runner import validate
from .video_kv import VideoKV, _attend


@dataclass(frozen=True)
class HybridPlan:
    skip: tuple[int, ...]
    front: int = 0
    back: int = 0
    video_coeff: float = 0.80
    max_ratio: float = 2.0
    feedback: float = 0.70
    video_shift: float = 7.0

    def check(self, steps: int, depth: int) -> None:
        if not isinstance(self.skip, tuple) or any(
            type(n) is not int for n in (steps, self.front, self.back)
        ):
            raise ValueError("Use a tuple of step indices and integer layer counts")
        validate(self.skip, steps)
        if not self.skip or self.front < 0 or self.back < 0 or self.front + self.back >= depth:
            raise ValueError("Need a nonempty cached middle and a nonempty schedule")
        if self.feedback and (self.skip[-1] == steps - 1 or not 0 < self.feedback <= 1):
            raise ValueError("Video correction needs a final full step and 0 < feedback <= 1")
        if not 0.0 <= self.video_coeff <= 2.0 or self.max_ratio < 0.0 or self.video_shift <= 0.0:
            raise ValueError("Invalid LambdaVideoResidual settings")


class LambdaVideoResidual:
    """1st-order capped log-SNR lambda-coordinate residual extrapolator (zero cache-dit dependency)."""

    def __init__(self, plan: HybridPlan, steps: int) -> None:
        self.plan = plan
        self.steps = steps
        self.index = -1
        s = plan.video_shift
        self.t: list[float] = []
        self.lam: list[float] = []
        for i in range(steps):
            u = 1.0 - i / steps
            ti = (s * u) / (1.0 + (s - 1.0) * u)
            ti_c = max(1e-5, min(1.0 - 1e-5, ti))
            self.t.append(ti)
            self.lam.append(math.log((1.0 - ti_c) / ti_c))
        self._last_res: Optional[torch.Tensor] = None
        self._prev_res: Optional[torch.Tensor] = None
        self._last_lam: Optional[float] = None
        self._prev_lam: Optional[float] = None
        self.hits: list[int] = []

    def begin(self, x: torch.Tensor) -> bool:
        self.index += 1
        hit = self.index in self.plan.skip
        if hit:
            self.hits.append(self.index)
        return hit

    def update(self, x: torch.Tensor, y: torch.Tensor) -> None:
        delta = (y - x).detach()
        lam_cur = self.lam[self.index]
        self._prev_res = self._last_res
        self._prev_lam = self._last_lam
        self._last_res = delta
        self._last_lam = lam_cur

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        if self._last_res is None:
            raise RuntimeError("No cached video residual available for prediction")
        if self._prev_res is None or self.plan.video_coeff == 0.0:
            return x + self._last_res
        assert self._last_lam is not None and self._prev_lam is not None
        d_prev = self._last_lam - self._prev_lam
        if abs(d_prev) < 1e-8:
            return x + self._last_res
        ratio = (self.lam[self.index] - self._last_lam) / d_prev
        ratio = max(-self.plan.max_ratio, min(self.plan.max_ratio, ratio))
        alpha = self.plan.video_coeff * ratio
        pred = self._last_res + alpha * (self._last_res - self._prev_res)
        return x + pred.to(x.dtype)

    def close(self) -> None:
        self._last_res = None
        self._prev_res = None


class ShardedPackedKV(VideoKV):
    """Stores each rank's 1/W BF16 video KV shard and overlaps 1-layer async all-gather with A/T QKV."""

    def __init__(
        self,
        m,
        model,
        seq,
        skip_steps,
        check_finite: bool = False,
        *,
        fa4_rebalancer: Any = None,
        layer_offset: int = 0,
    ) -> None:
        super().__init__(m, model, seq, skip_steps, check_finite=check_finite)
        self.shard_v = (self.video + self.world - 1) // self.world
        self.padded_v = self.shard_v * self.world
        self.local_v = self.shard_v
        self._scratch_kv: Optional[torch.Tensor] = None
        self.fa4_rebalancer = fa4_rebalancer
        self._layer_offset = layer_offset
        self.sparse_keys: set[tuple[int, int]] = set()
        self._staged_ex: Any = None

    def _active_rebalancer(self, layer: int) -> Any:
        if self.fa4_rebalancer is None or self._reuse:
            return None
        if self.sparse_keys and (self._current, layer + self._layer_offset) in self.sparse_keys:
            return None
        return self.fa4_rebalancer

    def project(self, attn, x, rope, ctx):
        from rba_magi2.kernels.attnopt import _qkv

        rebal = getattr(self, "_cur_rebalancer", None)
        if rebal is not None:
            q, kv, g, staged_ex = _qkv(
                attn, x, rope, ctx, self.world,
                fa4_rebalancer=rebal, return_staged=True, reuse_kv_buf=True,
            )
            self._staged_ex = staged_ex
            return q, kv, g
        return _qkv(attn, x, rope, ctx, self.world, reuse_kv_buf=True)

    def attend(self, q, kv, g, ctx, sinks):
        rebal = getattr(self, "_cur_rebalancer", None)
        if rebal is not None:
            from rba_magi2.kernels.attnopt import _attend_packed_rebalanced

            return _attend_packed_rebalanced(
                q, kv, g, ctx, sinks, self.rank, fa4_rebalancer=rebal, staged_ex=self._staged_ex
            )
        from rba_magi2.kernels.attnopt import _finish

        return _attend(q, kv, g, ctx, sinks, self.rank, finish=_finish, pack=True)

    @property
    def cache_bytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in self._cache.values())

    def _forward(self, layer, attn, x, rope, ctx):
        if torch.is_grad_enabled():
            raise RuntimeError("video_kv supports inference only")
        if layer != self._seen:
            raise RuntimeError("unexpected layer order or duplicate attention call")
        expected = self.active_total if self._reuse else self.total
        valid = self.active_valid if self._reuse else self.valid

        # On reuse steps, launch async all-gather of THIS layer's sharded video KV
        # BEFORE A/T pre_norm + QKV projection to hide NVLink latency.
        ag_op = None
        if self._reuse:
            shard = self._cache[layer]
            scratch_rows = max(self.valid, self.padded_v)
            scratch_shape = (scratch_rows, *shard.shape[1:])
            if (
                self._scratch_kv is None
                or self._scratch_kv.shape != scratch_shape
                or self._scratch_kv.dtype != shard.dtype
                or self._scratch_kv.device != shard.device
            ):
                self._scratch_kv = torch.empty(scratch_shape, dtype=shard.dtype, device=shard.device)
            ag_op = dist.all_gather_into_tensor(self._scratch_kv[: self.padded_v], shard, async_op=True)

        x = attn.pre_norm(x, ctx.sizes)
        if x.shape[0] * self.world != expected or ctx.valid != valid or sum(ctx.sizes) != x.shape[0]:
            raise ValueError("wrong query sequence for this step")
        if rope.shape != (x.shape[0], 96) or x.dtype != torch.bfloat16:
            raise ValueError("expected BF16 inputs and [local rows, 96] RoPE")

        self._cur_rebalancer = self._active_rebalancer(layer)
        self._staged_ex = None
        try:
            q, kv, g = self.project(attn, x, rope, ctx)
            if kv.shape[0] != expected or kv.dtype != torch.bfloat16:
                raise ValueError("expected globally gathered BF16 KV")
            self._record(kv[:valid])

            if self._capture:
                s0 = self.rank * self.shard_v
                s1 = min(self.video, s0 + self.shard_v)
                if s1 - s0 == self.shard_v:
                    self._cache[layer] = kv[s0:s1].detach().clone()
                else:
                    buf = kv.new_zeros((self.shard_v, *kv.shape[1:]))
                    if s1 > s0:
                        buf[: s1 - s0].copy_(kv[s0:s1].detach())
                    self._cache[layer] = buf
                kv_use = kv[: self.valid]
            elif self._reuse:
                ag_op.wait()
                # Overwrite [video:valid] with fresh A/T KV (also cleans any padded_v tail when V % world != 0).
                self._scratch_kv[self.video : self.valid].copy_(kv[:valid])
                kv_use = self._scratch_kv[: self.valid]
            else:
                kv_use = kv[: self.valid]

            y = self.attend(q, kv_use, g, ctx, attn.sinks)
        finally:
            self._cur_rebalancer = None
            self._staged_ex = None

        out = attn.linear_proj(y, ctx.sizes)
        self._record(out)
        self._seen += 1
        return out

    def close(self) -> None:
        self._scratch_kv = None
        self._staged_ex = None
        self._cur_rebalancer = None
        super().close()


@contextmanager
def agy_hybrid_cached(
    model,
    seq,
    steps: int,
    plan: Optional[HybridPlan] = None,
    *,
    stats: Optional[dict[str, Any]] = None,
    check_finite: bool = True,
    fa4_rebalancer: Any = None,
):
    """Context manager for AGY-Hybrid-ShardedKV (supports front=0/back=0 and any valid front/back)."""
    if plan is None:
        yield model
        return
    from inference.model import magi2 as m

    original = model.block.layers
    plan.check(steps, len(original))
    world = m.parallel.world_size()
    if (
        model.training
        or torch.is_grad_enabled()
        or seq.total % world
        or not 0 <= seq.total - seq.valid < world
    ):
        raise ValueError("Expected a padded eval T2V sequence with equal full-sequence shards")
    end = len(original) - plan.back
    layers = list(original)
    inner = layers[plan.front : end]
    view = SimpleNamespace(block=SimpleNamespace(layers=inner))
    video = LambdaVideoResidual(plan, steps)
    try:
        with ShardedPackedKV(
            m,
            view,
            seq,
            plan.skip,
            check_finite,
            fa4_rebalancer=fa4_rebalancer,
            layer_offset=plan.front,
        ) as kv:
            mid = Middle(m, inner, kv, video, seq)
            hook = None
            try:
                if plan.feedback:
                    hook = model.register_forward_hook(VideoCorrection(video, seq.V, steps))
                model.block.layers = torch.nn.ModuleList(layers[: plan.front] + [mid] + layers[end:])
                yield model
                if video.index + 1 != steps or video.hits != kv.reuse_steps or video.hits != list(plan.skip):
                    raise RuntimeError(
                        f"Incomplete or mismatched AGY-Hybrid cache trajectory: "
                        f"hits={video.hits}, reuse={kv.reuse_steps}"
                    )
                if stats is not None:
                    stats.update(
                        kv.stats,
                        cache_dit_hits=list(video.hits),
                        hits=list(video.hits),
                        peak_kv_gib=round(kv.peak_cache_bytes / (1024**3), 3),
                    )
            finally:
                if hook is not None:
                    hook.remove()
                model.block.layers = original
    finally:
        video.close()
