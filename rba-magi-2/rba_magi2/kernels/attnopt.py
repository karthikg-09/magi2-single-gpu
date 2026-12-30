"""MAGI-2 GQA path. Keep local queries, asynchronously gather K/V only.

Includes:
- Split-KV/Q projection on long sequences (rows > 12288) to overlap async KV all-gather
  with linear_q + Q-norm/RoPE + linear_g (bit-exact).
- Persistent per-device local/all_kv scratch buffers (opt-in via `reuse_kv_buf=True` so
  legacy replicated `PackedKV` keeps independent allocations).
- Zero-copy strided LSE `_finish_strided` and split-pointer `_finish_split` for AGY v4/v5
  FA4 rebalancing (preserving legacy 10-arg `_finish` for `magi_cache.video_kv`).
- Weakref/version-safe cross-step `FourierRope` cache (`install_rope_cache`).
"""
from contextlib import contextmanager
import weakref

import torch
import torch.distributed as dist
import torch.nn.functional as F
import triton
import triton.language as tl

_FA4_REBALANCER = None
_KV_SCRATCH: dict[tuple, torch.Tensor] = {}


def set_fa4_rebalancer(rebalancer):
    global _FA4_REBALANCER
    _FA4_REBALANCER = rebalancer


def get_fa4_rebalancer():
    return _FA4_REBALANCER


@contextmanager
def use_fa4_rebalancer(rebalancer):
    prev = get_fa4_rebalancer()
    set_fa4_rebalancer(rebalancer)
    try:
        yield rebalancer
    finally:
        set_fa4_rebalancer(prev)


def _get_scratch(tag: str, shape: tuple[int, ...], dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    key = (tag, device, dtype)
    buf = _KV_SCRATCH.get(key)
    if buf is None or buf.shape != shape:
        _KV_SCRATCH.pop(key, None)
        buf = torch.empty(shape, dtype=dtype, device=device)
        _KV_SCRATCH[key] = buf
    return buf


def _get_split_qkv_weights(qkv_layer):
    w = qkv_layer.weight
    ptr = w.data_ptr()
    cached = getattr(qkv_layer, "_rba_split_qkv_w", None)
    if cached is not None and cached[0] == ptr:
        return cached[1], cached[2]
    n = qkv_layer.num_modality
    w3 = w.view(n, 10240, -1)
    w_q = w3[:, :8192, :]
    w_kv = w3[:, 8192:, :]
    qkv_layer._rba_split_qkv_w = (ptr, w_q, w_kv)
    return w_q, w_kv


def _grouped_linear_split(x: torch.Tensor, sizes: list[int], w3: torch.Tensor, out_features: int) -> torch.Tensor:
    if w3.shape[0] == 1:
        return F.linear(x, w3[0])
    out = x.new_empty((x.shape[0], out_features))
    off = 0
    for i, sz in enumerate(sizes):
        if sz:
            torch.mm(x[off : off + sz], w3[i].t(), out=out[off : off + sz])
            off += sz
    return out


@triton.jit
def _project_split(X, W, INV, ROPE, OUT, M1, M2, EPS: tl.constexpr, MULTI: tl.constexpr, KV: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    group = tl.program_id(1)
    src = tl.load(INV + row).to(tl.int64)
    c = tl.arange(0, 128)[None, :]
    h = tl.arange(0, 8)[:, None] + group * 8
    if KV:
        base = (src * 16 + h) * 128
        dest = (row * 16 + h) * 128
        tl.store(OUT + dest + 1024 + c, tl.load(X + base + 1024 + c))
    else:
        base = (src * 64 + h) * 128
        dest = (row * 64 + h) * 128
    if MULTI:
        W += ((src >= M1).to(tl.int64) + (src >= M2).to(tl.int64)) * 128
    x = tl.load(X + base + c).to(tl.float32)
    inv = tl.rsqrt(tl.sum(x * x, axis=1) * 0.0078125 + EPS)[:, None]
    v = x * inv * tl.load(W + c)
    i = tl.where(c < 48, c, c - 48)
    j = tl.where(c < 48, c + 48, c - 48)
    sn = tl.load(ROPE + row * 96 + i, c < 96, 0.0)
    cs = tl.load(ROPE + row * 96 + i + 48, c < 96, 1.0)
    z = tl.load(X + base + j, c < 96, 0.0).to(tl.float32) * inv * tl.load(W + j)
    tl.store(OUT + dest + c, v * cs + z * tl.where(c < 48, -sn, sn))


@triton.jit
def _project(QKV, W, INV, ROPE, OUT, M1, M2, EPS: tl.constexpr, MULTI: tl.constexpr, KV: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    group = tl.program_id(1)
    src = tl.load(INV + row).to(tl.int64)
    c = tl.arange(0, 128)[None, :]
    h = tl.arange(0, 8)[:, None] + group * 8
    if KV:
        base = (src * 80 + 64 + h) * 128
        dest = (row * 16 + h) * 128
        tl.store(OUT + dest + 1024 + c, tl.load(QKV + base + 1024 + c))
    else:
        base = (src * 80 + h) * 128
        dest = (row * 64 + h) * 128
    if MULTI:
        W += ((src >= M1).to(tl.int64) + (src >= M2).to(tl.int64)) * 128
    x = tl.load(QKV + base + c).to(tl.float32)
    inv = tl.rsqrt(tl.sum(x * x, axis=1) * 0.0078125 + EPS)[:, None]
    v = x * inv * tl.load(W + c)
    i = tl.where(c < 48, c, c - 48)
    j = tl.where(c < 48, c + 48, c - 48)
    sn = tl.load(ROPE + row * 96 + i, c < 96, 0.0)
    cs = tl.load(ROPE + row * 96 + i + 48, c < 96, 1.0)
    z = tl.load(QKV + base + j, c < 96, 0.0).to(tl.float32) * inv * tl.load(W + j)
    tl.store(OUT + dest + c, v * cs + z * tl.where(c < 48, -sn, sn))


@triton.jit
def _finish_split(
    O_LOC, L_LOC, O_ST, L_ST, N_ST, S, G, PERM, Y, LocalValid,
    SH: tl.constexpr, SS: tl.constexpr, LH, LS,
    SH_ST: tl.constexpr, SS_ST: tl.constexpr,
):
    """Zero-copy split-pointer _finish: reads src < N_ST from symm_mem (O_ST, L_ST [1, N_ST, 64])
    and src >= N_ST from local (O_LOC, L_LOC) at index src - N_ST."""
    row = tl.program_id(0).to(tl.int64)
    group = tl.program_id(1)
    src = tl.load(PERM + row).to(tl.int64)
    h = tl.arange(0, 8)[:, None] + group * 8
    c = tl.arange(0, 128)[None, :]
    if src < N_ST:
        v = tl.load(O_ST + src * SS_ST + h * SH_ST + c).to(tl.float32)
        l_val = tl.load(L_ST + src * 64 + h).to(tl.float32)
    else:
        loc = src - N_ST
        v = tl.load(O_LOC + loc * SS + h * SH + c).to(tl.float32)
        l_val = tl.load(L_LOC + h * LH + loc * LS).to(tl.float32)
    w = tl.sigmoid(l_val - tl.load(S + h))
    g = tl.sigmoid(tl.load(G + row * 64 + h))
    mask = src < LocalValid
    out = tl.where(mask, (v * w).to(tl.bfloat16).to(tl.float32) * g, 0.0)
    tl.store(Y + (row * 64 + h) * 128 + c, out.to(tl.bfloat16))


@triton.jit
def _finish_strided(O, L, S, G, PERM, Y, LocalValid, SH: tl.constexpr, SS: tl.constexpr, LH, LS):
    """Zero-copy strided-LSE _finish (avoids per-layer lse.contiguous() copy)."""
    row = tl.program_id(0).to(tl.int64)
    group = tl.program_id(1)
    src = tl.load(PERM + row).to(tl.int64)
    h = tl.arange(0, 8)[:, None] + group * 8
    c = tl.arange(0, 128)[None, :]
    v = tl.load(O + src * SS + h * SH + c).to(tl.float32)
    w = tl.sigmoid(tl.load(L + h * LH + src * LS).to(tl.float32) - tl.load(S + h))
    g = tl.sigmoid(tl.load(G + row * 64 + h))
    v = (v * w).to(tl.bfloat16).to(tl.float32)
    tl.store(Y + (row * 64 + h) * 128 + c, tl.where(src < LocalValid, v * g, 0.0))


@triton.jit
def _finish(O, L, S, G, PERM, Y, Rows, LocalValid, SH: tl.constexpr, SS: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    group = tl.program_id(1)
    src = tl.load(PERM + row).to(tl.int64)
    h = tl.arange(0, 8)[:, None] + group * 8
    c = tl.arange(0, 128)[None, :]
    v = tl.load(O + src * SS + h * SH + c).to(tl.float32)
    w = tl.sigmoid(tl.load(L + h * Rows + src) - tl.load(S + h))
    g = tl.sigmoid(tl.load(G + row * 64 + h))
    v = (v * w).to(tl.bfloat16).to(tl.float32)
    tl.store(Y + (row * 64 + h) * 128 + c, tl.where(src < LocalValid, v * g, 0.0))


def _qkv(
    self,
    x,
    rope,
    ctx,
    ws,
    *,
    fa4_rebalancer=None,
    return_staged=False,
    split_kv=None,
    reuse_kv_buf: bool = False,
):
    rows = x.shape[0]
    if not rope.is_contiguous():
        rope = rope.contiguous()
    m1 = ctx.sizes[0]
    m2 = m1 + ctx.sizes[1] if len(ctx.sizes) > 1 else m1

    if reuse_kv_buf:
        local = _get_scratch("local_kv", (rows, 16, 128), x.dtype, x.device)
        all_kv = _get_scratch("all_kv", (rows * ws, 16, 128), x.dtype, x.device)
    else:
        local = x.new_empty((rows, 16, 128))
        all_kv = x.new_empty((rows * ws, 16, 128))

    qkv_layer = self.linear_qkv
    use_split = (rows > 12288) if split_kv is None else bool(split_kv)
    can_split = (
        use_split
        and hasattr(qkv_layer, "weight")
        and hasattr(qkv_layer, "num_modality")
        and qkv_layer.weight.ndim == 2
        and qkv_layer.weight.shape[0] == qkv_layer.num_modality * 10240
    )

    if can_split:
        w_q, w_kv = _get_split_qkv_weights(qkv_layer)
        kv_raw = _grouped_linear_split(x, ctx.sizes, w_kv, 2048)
        _project_split[(rows, 1)](
            kv_raw, self.k_norm.weight, ctx.inv_perm, rope, local,
            m1, m2, self.k_norm.eps, self.k_norm.num_modality > 1, True,
            enable_fp_fusion=False, num_warps=4,
        )
        del kv_raw
        op = dist.all_gather_into_tensor(all_kv, local, async_op=True)
        q_raw = _grouped_linear_split(x, ctx.sizes, w_q, 8192)
        _q_dst, _staged_ex0 = (
            fa4_rebalancer.get_q_target(rows, x)
            if (fa4_rebalancer is not None and hasattr(fa4_rebalancer, "get_q_target"))
            else (None, None)
        )
        q = _q_dst if _q_dst is not None else x.new_empty((rows, 64, 128))
        _project_split[(rows, 8)](
            q_raw, self.q_norm.weight, ctx.inv_perm, rope, q,
            m1, m2, self.q_norm.eps, self.q_norm.num_modality > 1, False,
            enable_fp_fusion=False, num_warps=4,
        )
        del q_raw
    else:
        qkv = qkv_layer(x, ctx.sizes)
        _project[(rows, 1)](
            qkv, self.k_norm.weight, ctx.inv_perm, rope, local,
            m1, m2, self.k_norm.eps, self.k_norm.num_modality > 1, True,
            enable_fp_fusion=False, num_warps=4,
        )
        op = dist.all_gather_into_tensor(all_kv, local, async_op=True)
        _q_dst, _staged_ex0 = (
            fa4_rebalancer.get_q_target(rows, x)
            if (fa4_rebalancer is not None and hasattr(fa4_rebalancer, "get_q_target"))
            else (None, None)
        )
        q = _q_dst if _q_dst is not None else x.new_empty((rows, 64, 128))
        _project[(rows, 8)](
            qkv, self.q_norm.weight, ctx.inv_perm, rope, q,
            m1, m2, self.q_norm.eps, self.q_norm.num_modality > 1, False,
            enable_fp_fusion=False, num_warps=4,
        )
        del qkv

    staged_ex = (
        fa4_rebalancer.pre_stage_q(q, _staged_ex0)
        if (fa4_rebalancer is not None and hasattr(fa4_rebalancer, "pre_stage_q"))
        else None
    )
    g = self.linear_g(x.float(), ctx.sizes)
    op.wait()
    if return_staged:
        return q, all_kv, g, staged_ex
    return q, all_kv, g


def _attend_packed_rebalanced(q, kv, g, ctx, sinks, rank, *, fa4_rebalancer=None, staged_ex=None, pack_gqa=True):
    from flash_attn.cute.interface import flash_attn_func

    rows = q.shape[0]
    k, v = kv[None].split((8, 8), 2)
    o_st = lse_st = None
    n_st = 0
    if fa4_rebalancer is not None and hasattr(fa4_rebalancer, "run_fa4_split"):
        o, lse, o_st, lse_st, n_st = fa4_rebalancer.run_fa4_split(
            flash_attn_func, q, k, v, pack_gqa=pack_gqa, staged_ex=staged_ex
        )
    else:
        o, lse = flash_attn_func(q[None], k, v, return_lse=True, pack_gqa=pack_gqa)
    if o.stride(3) != 1:
        o = o.contiguous()
    if lse.ndim != 3 or lse.dtype != torch.float32:
        lse = lse.float().contiguous()
    y = q.new_empty((rows, 8192))
    local_valid = max(0, min(rows, ctx.valid - rows * rank))
    if n_st > 0:
        _finish_split[(rows, 8)](
            o, lse, o_st, lse_st, n_st, sinks, g, ctx.perm, y, local_valid,
            o.stride(2), o.stride(1), lse.stride(1), lse.stride(2),
            o_st.stride(2), o_st.stride(1),
        )
    else:
        _finish_strided[(rows, 8)](
            o, lse, sinks, g, ctx.perm, y, local_valid,
            o.stride(2), o.stride(1), lse.stride(1), lse.stride(2),
        )
    return y


def _attend(q, kv, g, ctx, sinks, rank, backend):
    rows = q.shape[0]
    k, v = kv[None, : ctx.valid].split((8, 8), 2)
    if backend == "fa4":
        from flash_attn.cute.interface import flash_attn_func
        o, lse = flash_attn_func(q[None], k, v, return_lse=True)
    elif backend == "cudnn":
        o, lse = torch.ops.aten._scaled_dot_product_cudnn_attention(
            q[None].transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), None, True
        )[:2]
        o = o.transpose(1, 2)
    else:
        raise ValueError(backend)
    if o.stride(3) != 1:
        o = o.contiguous()
    if lse.ndim != 3 or lse.dtype != torch.float32:
        lse = lse.float().contiguous()
    y = q.new_empty((rows, 8192))
    _finish_strided[(rows, 8)](
        o, lse, sinks, g, ctx.perm, y, ctx.valid - rows * rank,
        o.stride(2), o.stride(1), lse.stride(1), lse.stride(2),
    )
    return y


def install_rope_cache(m) -> None:
    """Hoist FourierRope computation across Euler steps with weakref + tensor-version safety."""
    cls = getattr(m, "FourierRope", None)
    if cls is None or getattr(cls.forward, "_rba_rope_cached", False):
        return
    orig_fwd = cls.forward
    orig_reset = cls.reset_buffers

    def cached_forward(self, coords: torch.Tensor) -> torch.Tensor:
        if torch.is_grad_enabled() or (coords.is_cuda and torch.cuda.is_current_stream_capturing()):
            return orig_fwd(self, coords)
        base = coords._base if coords._base is not None else coords
        version = None if base.is_inference() else base._version
        key = (
            coords.data_ptr(),
            tuple(coords.shape),
            tuple(coords.stride()),
            coords.dtype,
            coords.device,
            self.bands.data_ptr(),
            version,
        )
        cached = getattr(self, "_rba_rope_cache", None)
        if cached is not None and cached[0] == key:
            ref = cached[1]
            if ref is None or ref() is base:
                return cached[2]
        rope = orig_fwd(self, coords).contiguous()
        try:
            ref = weakref.ref(base)
        except TypeError:
            ref = None
        self._rba_rope_cache = (key, ref, rope)
        return rope

    def reset_buffers(self):
        self._rba_rope_cache = None
        return orig_reset(self)

    cached_forward._rba_rope_cached = True
    cached_forward._rba_orig_forward = orig_fwd
    cls.forward = cached_forward
    cls.reset_buffers = reset_buffers


def install(m, backend="fa4", pack=True):
    install_rope_cache(m)
    previous = m.Attention.forward
    p = m.parallel

    def forward(self, x, rope, ctx):
        if (
            not pack
            or backend not in ("fa4", "cudnn")
            or p.world_size() < 2
            or (self.num_heads_q, self.num_heads_kv, self.head_dim, rope.size(-1)) != (64, 8, 128, 96)
        ):
            return previous(self, x, rope, ctx)
        x = self.pre_norm(x, ctx.sizes)
        q, kv, g = _qkv(self, x, rope, ctx, p.world_size(), reuse_kv_buf=True)
        y = _attend(q, kv, g, ctx, self.sinks, p.rank(), backend)
        return self.linear_proj(y, ctx.sizes)

    m.Attention.forward = forward
