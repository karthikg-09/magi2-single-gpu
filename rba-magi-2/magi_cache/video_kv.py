"""Per-request T2V video KV reuse for the project's BF16 at_heads path.

Bind after all other model patches. Pass zero-based steps in order on every
rank. A reuse step runs the model only on compact audio, text and padding.
The runner supplies the video velocity separately. Reusing a prior step's
video keys and values is an approximation even though KV storage is BF16.

    with install(m, model, seq, {3, 5}, check_finite=True) as cache:
        for i in range(steps):
            with cache.step(i) as skip:
                out = model(*(cache.compact_args(*args) if skip else args))
        cache.assert_finite()
"""
from contextlib import contextmanager
from operator import index
from types import MethodType

import torch


def _qkv(attn, x, rope, ctx, world):
    from attnopt import _qkv as project
    return project(attn, x, rope, ctx, world)


def _attend(q, kv, gate, ctx, sinks, rank, *, finish=None, pack=False):
    if finish is None:
        from attnopt import _finish as finish
    from flash_attn.cute.interface import flash_attn_func

    # kv never contains padding. ctx.valid describes current queries only.
    rows = q.shape[0]
    k, v = kv[None].split((8, 8), 2)
    out, lse = flash_attn_func(q[None], k, v, return_lse=True, pack_gqa=pack)
    y = q.new_empty((rows, 8192))
    local_valid = max(0, min(rows, ctx.valid - rank * rows))
    finish[(rows, 8)](out, lse.contiguous(), sinks, gate, ctx.perm, y, rows,
                        local_valid, out.stride(2), out.stride(1))
    return y


def _pad(t, n, value=0):
    if n == 0:
        return t
    return torch.cat((t, t.new_full((n, *t.shape[1:]), value)))


class VideoKV:
    """One model, one sequence, one immutable skip schedule. Not thread-safe."""

    def __init__(self, m, model, seq, skip_steps, check_finite=False):
        self.world = index(m.parallel.world_size())
        self.rank = index(m.parallel.rank())
        self.video = index(seq.V)
        self.audio = index(seq.A)
        self.valid = index(seq.valid)
        self.total = index(seq.total)
        self.text_id = m.TEXT
        self.active_valid = self.valid - self.video
        self.text_rows = self.active_valid - self.audio
        self.active_total = self.active_valid + (-self.active_valid) % self.world
        self.skip_steps = frozenset(index(i) for i in skip_steps)
        self.check_finite = bool(check_finite)
        if any(i <= 0 for i in self.skip_steps):
            raise ValueError("skip_steps must be positive zero-based indices")
        if self.world < 2 or not 0 <= self.rank < self.world:
            raise ValueError("video_kv requires sequence parallelism")
        if self.video <= 0 or self.audio <= 0 or self.text_rows < 0:
            raise ValueError("expected positive video and audio lengths")
        if self.total < self.valid or self.total % self.world:
            raise ValueError("full input must be padded to equal rank lengths")
        if seq.text.shape[0] != self.total - self.video - self.audio:
            raise ValueError("only T2V without reference tokens is supported")
        mods = seq.modality
        if mods.shape != (self.total,):
            raise ValueError("invalid modality vector")
        v, a = self.video, self.video + self.audio
        ordered = ((mods[:v] == m.VIDEO).all() & (mods[v:a] == m.AUDIO).all()
                   & (mods[a:] == m.TEXT).all())
        if not bool(ordered):
            raise ValueError("expected [video, audio, text, text padding] in sequence order")
        layers = [layer.attention for layer in model.block.layers]
        if not layers or len({id(layer) for layer in layers}) != len(layers):
            raise ValueError("expected distinct attention instances")
        for attn in layers:
            if (attn.num_heads_q, attn.num_heads_kv, attn.head_dim) != (64, 8, 128):
                raise ValueError("video_kv requires 64 query heads and 8 KV heads of width 128")
            if getattr(attn.forward, "_video_kv_owner", None) is not None:
                raise RuntimeError("a video cache is already bound to this model")
        self._bindings = []
        self._closed = False
        self._current = None
        self._cache = {}
        self._bounds = []
        self._source = None
        self._next = 0
        self.num_layers = len(layers)
        self.peak_cache_bytes = 0
        self.full_steps = []
        self.capture_steps = []
        self.reuse_steps = []
        try:
            for i, attn in enumerate(layers):
                self._bind(i, attn)
        except BaseException:
            self.close()
            raise

    def _bind(self, layer, attn):
        original = attn.forward
        def forward(module, x, rope, ctx):
            if self._current is None:
                return original(x, rope, ctx)
            return self._forward(layer, module, x, rope, ctx)
        forward._video_kv_owner = self
        self._bindings.append((attn, 'forward' in vars(attn), original))
        attn.forward = MethodType(forward, attn)

    def compact_args(self, x, text, coords, modality, time_features, valid):
        """Slice before row_range and preserve original audio/text RoPE coordinates."""
        if valid != self.valid or any(t.shape[0] != self.total for t in
                                      (x, coords, modality, time_features)):
            raise ValueError("full input lengths differ from the bound sequence")
        if text.shape[0] != self.total - self.video - self.audio:
            raise ValueError("unexpected text length or reference tokens")
        pad = self.active_total - self.active_valid
        keep = slice(self.video, self.valid)
        if self.total - self.video == self.active_total:
            return (x[self.video:], text, coords[self.video:], modality[self.video:],
                    time_features[self.video:], self.active_valid)
        # Arbitrary video lengths can change the amount of sequence padding.
        short_coords = coords[keep]
        if pad:
            short_coords = torch.cat((short_coords, short_coords[-1:].expand(pad, -1)))
        return (_pad(x[keep], pad), _pad(text[:self.text_rows], pad), short_coords,
                _pad(modality[keep], pad, self.text_id), _pad(time_features[keep], pad),
                self.active_valid)

    @property
    def cache_bytes(self):
        return sum(t.numel() * t.element_size() for t in self._cache.values())

    @property
    def stats(self):
        return dict(full_steps=list(self.full_steps), capture_steps=list(self.capture_steps),
                    reuse_steps=list(self.reuse_steps), peak_cache_bytes=self.peak_cache_bytes,
                    cache_bytes=self.cache_bytes, active_valid=self.active_valid,
                    active_total=self.active_total, saved_valid_queries=self.video * len(self.reuse_steps))

    @contextmanager
    def step(self, i):
        """Enter exactly one model forward. Full steps refresh only when needed."""
        i = index(i)
        if self._closed or self._current is not None or i != self._next:
            raise RuntimeError(f"expected step {self._next} of an open, inactive cache, got {i}")
        reuse = i in self.skip_steps
        if reuse and (self._source is None or len(self._cache) != self.num_layers):
            raise RuntimeError("no complete video cache from a prior full step")
        self._reuse = reuse
        self._capture = not reuse and i + 1 in self.skip_steps
        self._current, self._seen = i, 0
        try:
            yield reuse
            if self._seen != self.num_layers:
                raise RuntimeError(f"visited {self._seen} of {self.num_layers} attention layers")
            if self._capture:
                self._source = i
                self.capture_steps.append(i)
                self.peak_cache_bytes = max(self.peak_cache_bytes, self.cache_bytes)
            (self.reuse_steps if reuse else self.full_steps).append(i)
            if i + 1 not in self.skip_steps:
                self._cache.clear()
                self._source = None
            self._next += 1
        except BaseException:
            self._cache.clear()
            self._source = None
            self._next = -1
            raise
        finally:
            self._current = None

    def _record(self, tensor):
        if self.check_finite and tensor.numel():
            # Scalar reductions avoid allocating a boolean mask the size of video KV.
            self._bounds.extend(torch.aminmax(tensor.detach()))

    def project(self, attn, x, rope, ctx):
        return _qkv(attn, x, rope, ctx, self.world)

    def attend(self, q, kv, g, ctx, sinks):
        return _attend(q, kv, g, ctx, sinks, self.rank)

    def _forward(self, layer, attn, x, rope, ctx):
        if torch.is_grad_enabled():
            raise RuntimeError("video_kv supports inference only")
        if layer != self._seen:
            raise RuntimeError("unexpected layer order or duplicate attention call")
        expected = self.active_total if self._reuse else self.total
        valid = self.active_valid if self._reuse else self.valid
        # stack9 defers its mHC mix until this norm materializes BF16 rows.
        x = attn.pre_norm(x, ctx.sizes)
        if x.shape[0] * self.world != expected or ctx.valid != valid or sum(ctx.sizes) != x.shape[0]:
            raise ValueError("wrong query sequence for this step, compact globally before sharding")
        if rope.shape != (x.shape[0], 96) or x.dtype != torch.bfloat16:
            raise ValueError("expected BF16 inputs and [local rows, 96] RoPE")
        q, kv, g = self.project(attn, x, rope, ctx)
        # _qkv uses inv_perm before all-gather. Its output is globally ordered,
        # even if a rank straddles a modality boundary or contains only pad rows.
        if kv.shape[0] != expected or kv.dtype != torch.bfloat16:
            raise ValueError("expected globally gathered BF16 KV")
        self._record(kv[:valid])
        if self._capture:
            # Retain the gathered allocation. Later steps overwrite only its
            # audio/text suffix, eliminating a full video-sized cat per layer.
            self._cache[layer] = kv.detach()
        elif self._reuse:
            full = self._cache[layer]
            if full.device != kv.device or full.shape[1:] != kv.shape[1:]:
                raise RuntimeError("cached and active KV are incompatible")
            full[self.video:self.valid].copy_(kv[:valid])
            kv = full
        y = self.attend(q, kv[:self.valid], g, ctx, attn.sinks)
        out = attn.linear_proj(y, ctx.sizes)
        self._record(out)
        self._seen += 1
        return out

    def assert_finite(self):
        """Check all recorded KV and attention projections, once, on every rank."""
        if self._bounds:
            ok = torch.isfinite(torch.stack(self._bounds)).all().int()
            dist = torch.distributed
            if dist.is_initialized():
                dist.all_reduce(ok, op=dist.ReduceOp.MIN)
            if not ok.item():
                raise FloatingPointError("nonfinite KV or attention projection in video cache run")
            self._bounds.clear()

    def close(self):
        if self._closed:
            return
        for attn, had_method, original in reversed(self._bindings):
            if had_method:
                attn.forward = original
            else:
                del attn.forward
        self._bindings.clear()
        self._cache.clear()
        self._bounds.clear()
        self._closed = True

    def __enter__(self):
        if self._closed:
            raise RuntimeError("video cache already closed")
        return self

    def __exit__(self, kind, error, traceback):
        try:
            if kind is None:
                self.assert_finite()
        finally:
            self.close()


def install(m, model, seq, skip_steps, check_finite=False):
    """Attach to this model instance only. Use as a context manager or call close()."""
    return VideoKV(m, model, seq, skip_steps, check_finite)
