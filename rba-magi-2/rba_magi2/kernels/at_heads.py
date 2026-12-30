"""Force per-head query tiles for dense attention. Preserve LSE and FP32 sinks.
Supports optional bit-exact AGY v4/v5 FA4 load balancing via `attnopt.use_fa4_rebalancer`,
split-KV/Q async overlap on long sequences, persistent KV scratch, and zero-copy strided LSE.
"""
import torch

from .attnopt import _attend_packed_rebalanced, _finish_strided, _qkv, get_fa4_rebalancer, install_rope_cache


def install(m, *, pack_gqa=False):
    install_rope_cache(m)
    from flash_attn.cute.interface import flash_attn_func
    fallback = m.Attention.forward
    p = m.parallel

    def forward(self, x, rope, ctx):
        if p.world_size() < 2 or (self.num_heads_q, self.num_heads_kv, self.head_dim, rope.size(-1)) != (64, 8, 128, 96):
            return fallback(self, x, rope, ctx)
        x = self.pre_norm(x, ctx.sizes)
        rows = x.shape[0]
        rebal = get_fa4_rebalancer() if pack_gqa else None
        if rebal is not None:
            q, kv, g, staged_ex = _qkv(
                self, x, rope, ctx, p.world_size(),
                fa4_rebalancer=rebal, return_staged=True, reuse_kv_buf=True,
            )
            y = _attend_packed_rebalanced(
                q, kv[: ctx.valid], g, ctx, self.sinks, p.rank(),
                fa4_rebalancer=rebal, staged_ex=staged_ex, pack_gqa=pack_gqa,
            )
            return self.linear_proj(y, ctx.sizes)
        q, kv, g = _qkv(self, x, rope, ctx, p.world_size(), reuse_kv_buf=True)
        k, v = kv[None, : ctx.valid].split((8, 8), 2)
        o, lse = flash_attn_func(q[None], k, v, return_lse=True, pack_gqa=pack_gqa)
        if o.stride(3) != 1:
            o = o.contiguous()
        if lse.ndim != 3 or lse.dtype != torch.float32:
            lse = lse.float().contiguous()
        y = q.new_empty((rows, 8192))
        _finish_strided[(rows, 8)](
            o, lse, self.sinks, g, ctx.perm, y,
            ctx.valid - rows * p.rank(), o.stride(2), o.stride(1), lse.stride(1), lse.stride(2),
        )
        return self.linear_proj(y, ctx.sizes)

    m.Attention.forward = forward
