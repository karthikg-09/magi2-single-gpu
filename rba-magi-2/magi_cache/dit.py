"""Request-local Cache-DiT adapter for MAGI-2's ordered T2V sequence on RBA segment."""
from contextlib import contextmanager
from dataclasses import dataclass
from types import SimpleNamespace

import torch
import torch.distributed as dist

from .runner import validate
from .video_kv import VideoKV, _attend


@dataclass(frozen=True)
class Plan:
    skip: tuple
    front: int = 2
    back: int = 2
    order: int = 1
    gain: float = 1.0
    feedback: float = 0.0

    def check(self, steps, depth):
        if not isinstance(self.skip, tuple) or any(type(n) is not int for n in
                (steps, self.front, self.back, self.order)):
            raise ValueError("Use a tuple of indices and integer layer counts")
        validate(self.skip, steps)
        if not self.skip or self.front < 0 or self.back < 0 or self.front+self.back >= depth:
            raise ValueError("Need a nonempty cached middle and a nonempty schedule")
        if self.feedback and (steps != 16 or self.skip[-1] == steps-1 or not 0 < self.feedback <= 1):
            raise ValueError("Video correction needs 16 steps and a final full step")
        if self.order not in (0, 1, 2) or not 0 <= self.gain <= 2:
            raise ValueError("Invalid Taylor settings")


class Residual:
    """Use the pinned Cache-DiT 1.5.1 manager API, with no global hooks."""
    def __init__(self, plan, steps):
        import cache_dit
        from cache_dit.caching.cache_contexts.cache_manager import CachedContextManager
        if cache_dit.__version__.split("+")[0] != "1.5.1":
            raise RuntimeError("Use cache-dit==1.5.1 for this adapter")
        self.plan = plan
        self.manager = mgr = CachedContextManager(name="magi-video")
        cfg = cache_dit.DBCacheConfig(
            Fn_compute_blocks=plan.front, Bn_compute_blocks=plan.back,
            max_warmup_steps=plan.skip[0], num_inference_steps=steps,
            enable_separate_cfg=False, steps_computation_policy="static",
            steps_computation_mask=[int(i not in plan.skip) for i in range(steps)])
        ts = (cache_dit.TaylorSeerCalibratorConfig(taylorseer_order=plan.order,
              calibrator_cache_type="residual") if plan.order else None)
        ctx = mgr.new_context(name="middle", cache_config=cfg, calibrator_config=ts)
        mgr.set_context(ctx)
        if ts is not None:
            ctx.calibrator.maybe_init_state("Bn")
        self.anchor = None
        self.index = -1

    def begin(self, x):
        mgr = self.manager
        mgr.mark_step_begin()
        self.index += 1
        hit = mgr.can_cache(x)
        if mgr.get_current_step() != self.index or hit != (self.index in self.plan.skip):
            raise RuntimeError("Cache-DiT and local KV schedule disagree")
        return hit

    def update(self, x, y):
        delta = y - x
        self.manager.set_Bn_buffer(delta)
        if self.plan.gain != 1:
            self.anchor = delta

    def predict(self, x):
        mgr = self.manager
        if self.plan.gain == 1:
            y, _ = mgr.apply_cache(x)
        else:
            pred = mgr.get_Bn_buffer()
            y = x + torch.lerp(self.anchor, pred, self.plan.gain)
        mgr.add_cached_step()
        return y

    def close(self):
        self.manager.clear_contexts()
        self.manager = self.anchor = None


class VideoCorrection:
    """Reconcile skipped video increments at the next exact velocity evaluation.

    A secant between full evaluations estimates the integrated velocity over
    the gap. Only a fraction of the estimated defect goes into the next
    Euler update. No extra model calls or changes to audio and text.
    """
    def __init__(self, video, rows, steps):
        self.video, self.rows = video, rows
        s = getattr(video.plan, "video_shift", 7.0)
        self.t = [s * (steps - i) / (steps + (s - 1.0) * (steps - i)) for i in range(steps + 1)]
        self.before = None
        self.pending = []

    def __call__(self, model, args, out):
        i = self.video.index
        v = out[:self.rows]
        plan = self.video.plan
        if i in plan.skip:
            self.pending.append((i, v))
            return out
        result = out
        if self.pending:
            left, anchor = self.before
            t = self.t
            correction = torch.zeros_like(v)
            for j, guess in self.pending:
                fraction = (t[left]-t[j])/(t[left]-t[i])
                delta = torch.lerp(anchor, v, fraction) - guess
                correction.add_(delta, alpha=(t[j]-t[j+1])/(t[i]-t[i+1]))
            result = torch.cat((v.add(correction, alpha=plan.feedback), out[self.rows:]))
            self.pending.clear()
        self.before = (i, v) if i+1 in plan.skip else None
        return result


class PackedKV(VideoKV):
    def project(self, attn, x, rope, ctx):
        from rba_magi2.kernels.attnopt import _qkv
        return _qkv(attn, x, rope, ctx, self.world)

    def attend(self, q, kv, g, ctx, sinks):
        from rba_magi2.kernels.attnopt import _finish
        return _attend(q, kv, g, ctx, sinks, self.rank, finish=_finish, pack=True)


class Middle(torch.nn.Module):
    """Refresh the A/T suffix on every step. Each rank predicts its own video rows."""
    def __init__(self, m, layers, kv, video, seq):
        super().__init__()
        self.layers = layers
        self.kv, self.video, self.m = kv, video, m
        self.n = kv.active_total
        self.local = self.n // kv.world
        self.start = kv.rank * self.local
        self.end = self.start + self.local
        # Full and compact sequences are independently padded. Compute
        # ownership in global coordinates before slicing either sequence.
        rows = seq.total // kv.world
        self.rows = rows
        self.suffix = seq.total - seq.V
        self.nv = min(rows, max(0, seq.V - kv.rank * rows))
        self.offset = max(0, kv.rank * rows - seq.V)
        self.parts = []
        for rank in range(kv.world):
            start = max(seq.V, rank * rows)
            end = min(seq.valid, (rank + 1) * rows)
            if start < end:
                self.parts.append((rank, start - rank * rows, start - seq.V, end - start))
        mods = seq.modality[seq.V:seq.valid]
        if self.n > len(mods):
            mods = torch.cat((mods, mods.new_full((self.n - len(mods),), m.TEXT)))
        self.ctx = m.ForwardContext(mods[self.start:self.end], kv.active_valid)
        self.rope = None

    def share(self, x):
        # Preserve the original one-broadcast path when the padded suffix
        # belongs to the last rank and the two padding counts coincide.
        if self.suffix == self.n and self.suffix <= self.rows:
            last = self.kv.world - 1
            value = x[-self.n:].contiguous().clone() if self.kv.rank == last else x.new_empty(
                (self.n, *x.shape[1:]))
            dist.broadcast(value, src=last)
        else:
            value = x.new_zeros((self.n, *x.shape[1:]))
            for rank, local, dest, count in self.parts:
                part = value[dest:dest + count]
                if self.kv.rank == rank:
                    part.copy_(x[local:local + count])
                dist.broadcast(part, src=rank)
        return value[self.start:self.end].clone()

    def compute(self, x, rope, ctx):
        for layer in self.layers:
            x = layer(x, rope, ctx)
        return x

    def forward(self, x, rope, ctx):
        nv = self.nv
        v = x[:nv]
        hit = self.video.begin(v)
        i = self.video.index
        with self.kv.step(i) as reuse:
            if hit != reuse:
                raise RuntimeError("Missing KV or video state")
            if not hit:
                out = self.compute(x, rope, ctx)
                if i < self.video.plan.skip[-1]:
                    self.video.update(v, out[:nv])
                return out
            if self.rope is None:
                self.rope = self.share(rope)
            active = self.compute(self.share(x), self.rope, self.ctx)
            tail = self.m.parallel.gather_rows(active)
            result = self.video.predict(v)
            if nv < self.rows:
                # Drop compact padding. Restore the original rank's exact
                # row count, including any different full-sequence padding.
                count = self.rows - nv
                part = tail[self.offset:self.offset + count]
                if len(part) < count:
                    part = torch.cat((part, tail.new_zeros((count - len(part), *tail.shape[1:]))))
                return torch.cat((result, part))
            return result


@contextmanager
def cached(model, seq, steps, plan=None, *, stats=None, check_finite=True):
    """None uses the untouched model, without requiring cache-dit or allocating state."""
    if plan is None:
        yield model
        return
    from inference.model import magi2 as m
    original = model.block.layers
    plan.check(steps, len(original))
    world = m.parallel.world_size()
    if (model.training or torch.is_grad_enabled() or seq.total % world or
            not 0 <= seq.total-seq.valid < world):
        raise ValueError("Expected a padded eval T2V sequence with equal full-sequence shards")
    end = len(original) - plan.back
    layers = list(original)
    inner = layers[plan.front:end]
    view = SimpleNamespace(block=SimpleNamespace(layers=inner))
    video = Residual(plan, steps)
    try:
        with PackedKV(m, view, seq, plan.skip, check_finite) as kv:
            mid = Middle(m, inner, kv, video, seq)
            hook = None
            try:
                if plan.feedback:
                    hook = model.register_forward_hook(VideoCorrection(video, seq.V, steps))
                model.block.layers = torch.nn.ModuleList(layers[:plan.front]+[mid]+layers[end:])
                yield model
                hits = list(video.manager.get_cached_steps())
                if video.index+1 != steps or hits != kv.reuse_steps or hits != list(plan.skip):
                    raise RuntimeError("Incomplete or mismatched cache trajectory")
                if stats is not None:
                    stats.update(kv.stats, cache_dit_hits=hits)
            finally:
                if hook is not None:
                    hook.remove()
                model.block.layers = original
    finally:
        video.close()
