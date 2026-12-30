"""Inference-only mHC kernels for MAGI-2 (four streams, FP32 accumulation)."""
import torch
import triton
import triton.language as tl


@triton.jit
def _sinkhorn(X, Out, T, EPS: tl.constexpr, ITERS: tl.constexpr,
              B: tl.constexpr):
    # One thread owns an entire 4x4 matrix throughout the iteration.
    row = tl.program_id(0).to(tl.int64) * B + tl.arange(0, B)
    vals = ()
    for i in tl.static_range(16):
        vals += (tl.load(X + row * 16 + i, mask=row < T, other=0.0),)
    for _ in range(ITERS):
        cols = ()
        for j in tl.static_range(4):
            cols += (vals[j] + vals[j+4] + vals[j+8] + vals[j+12] + EPS,)
        tmp = ()
        for k in tl.static_range(16):
            tmp += (tl.div_rn(vals[k], cols[k % 4]),)
        nxt = ()
        for r in tl.static_range(4):
            # CUDA eager reduces contiguous groups of four in adjacent pairs.
            z = (tmp[4*r] + tmp[4*r+1]) + (tmp[4*r+2] + tmp[4*r+3]) + EPS
            for c in tl.static_range(4):
                nxt += (tl.div_rn(tmp[4*r+c], z),)
        vals = nxt
    for i in tl.static_range(16):
        tl.store(Out + row * 16 + i, vals[i], mask=row < T)


@triton.jit
def _mix(S, Out, P, R, Result, C: tl.constexpr, POST: tl.constexpr, B: tl.constexpr):
    t = tl.program_id(0).to(tl.int64) // (C // B)
    idx = (tl.program_id(0) % (C // B)) * B + tl.arange(0, B)
    xs = ()
    for j in tl.static_range(4):
        xs += (tl.load(S + (t * 4 + j) * C + idx).to(tl.float32),)
    if POST:
        branch = tl.load(Out + t * C + idx).to(tl.float32)
        for i in tl.static_range(4):
            acc = tl.full((B,), 0., tl.float32)
            for j in tl.static_range(4):
                w = tl.load(R + t * 16 + i * 4 + j).to(tl.float32)
                acc = tl.fma(xs[j], w, acc)
            p = tl.load(P + t * 4 + i).to(tl.float32)
            tl.store(Result + (t * 4 + i) * C + idx, acc + p * branch)
    else:
        acc = tl.full((B,), 0., tl.float32)
        for j in tl.static_range(4):
            p = tl.load(P + t * 4 + j).to(tl.float32)
            acc = tl.fma(xs[j], p, acc)
        tl.store(Result + t * C + idx, acc)


def install(m):
    cls = m.HyperConnection
    if getattr(cls, '_rba_mhc', False):
        return
    ref_pre, ref_post = cls.pre, cls.post

    def supports(s):
        return (s.is_cuda and s.is_contiguous() and s.shape[0] > 0
                and s.shape[1] == 4 and s.shape[2] % 512 == 0
                and s.dtype == torch.bfloat16 and not torch.is_grad_enabled())

    def pre(self, s, ctx):
        if not supports(s):
            return ref_pre(self, s, ctx)
        T, _, C = s.shape
        x = m.rms_norm(s.flatten(1), None, [], 1e-6, torch.float32)
        h = self.proj(x, ctx.sizes) + self.bias
        a, b, r = h.split([4, 4, 16], -1)
        mat = torch.softmax(r.view(T, 4, 4), -1) + self.EPS
        res = torch.empty_like(mat, dtype=s.dtype)
        _sinkhorn[(triton.cdiv(T, 32),)](mat, res, T, self.EPS, self.SINKHORN_ITERS, 32, num_warps=1)
        p = a.sigmoid().to(s.dtype).contiguous()
        mixed = s.new_empty((T, C))
        _mix[(T * (C // 512),)](s, None, p, None, mixed, C, False, 512, enable_fp_fusion=False)
        return (2 * b.sigmoid()).to(s.dtype), res, mixed

    def post(s, out, h_post, h_res):
        if not supports(s) or not all(x.is_contiguous() for x in (out, h_post, h_res)):
            return ref_post(s, out, h_post, h_res)
        T, _, C = s.shape
        result = torch.empty_like(s)
        _mix[(T * (C // 512),)](s, out, h_post, h_res, result, C, True, 512, enable_fp_fusion=False)
        return result

    cls.pre = pre
    cls.post = staticmethod(post)
    cls._rba_mhc = True
