"""Dynamic-shape exact mHC for the stack9 preset, after neon_segment.

Supports any sequence shard length 1 <= rows <= 655,360 (480p/720p/1080p, 4s/10s/30s):
- Pre-step uses warp-shuffle parallel Sinkhorn and returns a deferred PendingMix to RMSNorm.
- Post-step accepts a (merged, shared) MoE branch tuple and fuses BF16 addition into the
  4-stream residual update (_addpost), with int64 indexing throughout.
"""

import torch
import triton
import triton.language as tl

from .mhc import _mix

_MAX_ROWS = 655360


@triton.jit
def _pick(a, i):
    return tl.inline_asm_elementwise(
        "shfl.sync.idx.b32 $0, $1, $2, 31, 0xffffffff;",
        constraints="=f,f,r",
        dtype=tl.float32,
        is_pure=True,
        pack=1,
        args=[a, i],
    )


@triton.jit
def _sink_parallel(X, Y, T, EPS: tl.constexpr, W: tl.constexpr):
    j = tl.arange(0, 32 * W)
    n = tl.program_id(0).to(tl.int64) * (32 * W) + j
    total = T.to(tl.int64) * 16
    a = tl.load(X + n, n < total, 0.0) + EPS
    col = j & 19
    for _ in range(20):
        d = _pick(a, col) + _pick(a, col + 4) + _pick(a, col + 8) + _pick(a, col + 12) + EPS
        a = tl.div_rn(a, d)
        pair = a + _pick(a, (j & 31) ^ 1)
        a = tl.div_rn(a, pair + _pick(pair, (j & 31) ^ 2) + EPS)
    tl.store(Y + n, a, n < total)


def sink(mat, res, warps=2):
    t = mat.size(0)
    _sink_parallel[(triton.cdiv(t * 16, warps * 32),)](
        mat, res, t, 1e-12, warps, num_warps=warps, enable_fp_fusion=False
    )


@triton.jit
def _mixnorm(S, P, W, Y, T0, T1, MULTI: tl.constexpr, EPS: tl.constexpr):
    t = tl.program_id(0).to(tl.int64)
    a = tl.arange(0, 8192)
    v = tl.full((8192,), 0.0, tl.float32)
    for j in tl.static_range(4):
        x = tl.load(S + (t * 4 + j) * 6144 + a, a < 6144, 0.0).to(tl.float32)
        p = tl.load(P + t * 4 + j).to(tl.float32)
        v = tl.fma(x, p, v)
    u = v.to(tl.bfloat16).to(tl.float32)
    inv = tl.rsqrt(tl.sum(u * u, 0) / 6144 + EPS)
    if MULTI:
        W += ((t >= T0).to(tl.int64) + (t >= T1).to(tl.int64)) * 6144
    w = tl.load(W + a, a < 6144, 0.0).to(tl.float32)
    tl.store(Y + t * 6144 + a, u * inv * w, a < 6144)


def mixnorm(s, p, w, sizes, eps=1e-6):
    t = s.size(0)
    y = s.new_empty((t, 6144))
    t0 = sizes[0] if len(sizes) > 0 else t
    t1 = t0 + (sizes[1] if len(sizes) > 1 else 0)
    _mixnorm[(t,)](s, p, w, y, t0, t1, w.numel() > 6144, eps, num_warps=8)
    return y


class PendingMix:
    """Deferred four-stream mix consumed by the immediately following RMSNorm."""

    __slots__ = ("s", "p")

    def __init__(self, s, p):
        self.s = s
        self.p = p

    @property
    def shape(self):
        return (self.s.size(0), self.s.size(2))

    @property
    def ndim(self):
        return 2

    def __len__(self):
        return self.s.size(0)

    def size(self, i=None):
        if i is None:
            return self.shape
        return self.shape[i]

    @property
    def device(self):
        return self.s.device

    @property
    def dtype(self):
        return self.s.dtype

    @property
    def is_cuda(self):
        return self.s.is_cuda


@triton.jit
def _addpost(S, H, G, P, R, Result, C: tl.constexpr, B: tl.constexpr):
    t = tl.program_id(0).to(tl.int64) // (C // B)
    idx = (tl.program_id(0) % (C // B)) * B + tl.arange(0, B)
    h = tl.load(H + t * C + idx)
    if G is not None:
        h = (h.to(tl.float32) + tl.load(G + t * C + idx).to(tl.float32)).to(tl.bfloat16)
    branch = h.to(tl.float32)
    xs = ()
    for j in tl.static_range(4):
        xs += (tl.load(S + (t * 4 + j) * C + idx).to(tl.float32),)
    for i in tl.static_range(4):
        v = tl.full((B,), 0.0, tl.float32)
        for j in tl.static_range(4):
            w = tl.load(R + t * 16 + i * 4 + j).to(tl.float32)
            v = tl.fma(xs[j], w, v)
        p = tl.load(P + t * 4 + i).to(tl.float32)
        tl.store(Result + (t * 4 + i) * C + idx, v + p * branch)


def addpost(s, h, g, p, r, y, b, nw):
    _addpost[(s.size(0) * (6144 // b),)](s, h, g, p, r, y, 6144, b, num_warps=nw, enable_fp_fusion=False)


def _eligible_shape(s) -> bool:
    return (
        s.ndim == 3
        and 1 <= s.shape[0] <= _MAX_ROWS
        and s.shape[1] == 4
        and s.shape[2] == 6144
    )


def _branch(m, b=1024, nw=4):
    orig = m.HyperConnection.post

    def post(s, out, p, r):
        if isinstance(out, tuple):
            h, g = out
            if (
                _eligible_shape(s)
                and s.is_cuda
                and s.dtype == torch.bfloat16
                and not torch.cuda.is_current_stream_capturing()
                and all(i.is_contiguous() and i.dtype == s.dtype for i in (s, h, g, p, r))
            ):
                y = torch.empty_like(s)
                addpost(s, h, g, p, r, y, b, nw)
                return y
            out = h + g
        return orig(s, out, p, r)

    post._branch7 = True
    m.HyperConnection.post = staticmethod(post)


def install(m):
    if getattr(m.HyperConnection.pre, "_mhc9_exact", False):
        return
    if not getattr(m.MoELayer.forward, "_rba_direct", False):
        raise RuntimeError("stack9 requires neon_segment to be installed first")
    orig_pre = m.HyperConnection.pre
    orig_post = m.HyperConnection.post
    orig_norm = m.RMSNorm.forward

    def eligible(s):
        return (
            _eligible_shape(s)
            and not torch.is_grad_enabled()
            and s.is_cuda
            and s.dtype == torch.bfloat16
            and s.is_contiguous()
            and s.data_ptr() % 16 == 0
            and not torch.cuda.is_current_stream_capturing()
            and torch.cuda.get_device_capability(s.device) == (10, 3)
        )

    def fused(self, x, sizes):
        if isinstance(x, PendingMix):
            if self.out_dtype in (None, torch.bfloat16) and self.weight.numel() in (6144, 3 * 6144):
                return mixnorm(x.s, x.p, self.weight, sizes, self.eps)
            mixed = torch.einsum("tn,tnc->tc", x.p.float(), x.s.float()).to(x.s.dtype)
            return orig_norm(self, mixed, sizes)
        return orig_norm(self, x, sizes)

    def pre(self, s, ctx):
        if not eligible(s) or self.SINKHORN_ITERS != 20 or self.EPS != 1e-12:
            return orig_pre(self, s, ctx)
        t = s.size(0)
        x = m.rms_norm(s.flatten(1), None, [], 1e-6, torch.float32)
        h = self.proj(x, ctx.sizes) + self.bias
        del x
        a, b, r = h.split([4, 4, 16], -1)
        mat = torch.softmax(r.view(t, 4, 4), -1)
        res = torch.empty_like(mat, dtype=s.dtype)
        sink(mat, res, 2)
        p = a.sigmoid().to(s.dtype).contiguous()
        q = (2 * b.sigmoid()).to(s.dtype)
        return q, res, PendingMix(s, p)

    def post_step(s, out, p, r):
        if not eligible(s) or not all(x.is_contiguous() for x in (out, p, r)):
            return orig_post(s, out, p, r)
        y = torch.empty_like(s)
        _mix[(s.size(0) * 3,)](s, out, p, r, y, 6144, True, 2048, num_warps=4, enable_fp_fusion=False)
        return y

    pre._mhc9_exact = True
    pre._mhc_dynamic = True
    m.HyperConnection.pre = pre
    m.HyperConnection.post = staticmethod(post_step)
    m.RMSNorm.forward = fused
    _branch(m, 2048, 4)
