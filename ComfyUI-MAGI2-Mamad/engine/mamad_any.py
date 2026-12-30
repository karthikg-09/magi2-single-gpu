"""Mamad-Attn for every NVIDIA card, in plain PyTorch: no kernels of our own. The rule of mamad.py in a simpler form.

Per head, queries alike are sorted into blocks and keys alike into small groups. A block meets the groups that matter most to it key by key, and every other group as one mean key that
counts as often as it has keys. Sound, text, references and the learned sink are exact as keys, and as queries they meet every key. A number per key (how often it counts) is a 129th feature:
attention then needs no mask, and PyTorch can take its fastest kernel."""
import math

import torch
import torch.nn.functional as F

WIDE = 136                    # 128 features, the bias, and filling up to a multiple of 8
BLOCK, GROUP = 64, 16         # most queries in a block, most keys in a group
MORE = 2.5                    # one choice per block and whole groups need more keys than mamad.py: so many times its share. Error of five recorded layers: half of what 1.6 with 128 and 32 gave
FULL = .25                    # a head that needs a larger share meets every key: about the same time, no error
ROOM = 1 << 28                # bytes of gathered keys and values at once; the most memory is about three times that


def _swap(x):
    """Rows [.., m*128, 128] whose 16-byte pieces lie at c ^ (j & 7), in plain order."""
    j = torch.arange(8, device=x.device)
    at = ((j[None] ^ j[:, None])[:, :, None] * 16 + torch.arange(16, device=x.device)).view(8, 128).repeat(x.shape[-2] // 8, 1)
    return x.gather(-1, at.expand(x.shape))


def _spread(n, m, device):
    return (torch.arange(m, device=device) * n + n // 2) // m


def _tree(y, levels):
    """y [H, n, C], n a multiple of 2 ** levels -> places [H, 2 ** levels, n / 2 ** levels]: every row of places holds tokens that are alike. Each part is cut in halves along its main direction."""
    H, n, C = y.shape
    y, at = y[:, None], torch.arange(n, device=y.device).expand(H, 1, n)
    for _ in range(levels):
        some = y if y.shape[2] <= 1024 else y[:, :, _spread(y.shape[2], 1024, y.device)]
        some = some - some.mean(2, keepdim=True)
        M = some.transpose(2, 3) @ some
        w = M.gather(2, M.diagonal(dim1=2, dim2=3).argmax(2)[:, :, None, None].expand(-1, -1, 1, C)).transpose(2, 3)
        for _ in range(6):
            w = M @ (w / w.norm(dim=2, keepdim=True).clamp_min(1e-20))
        i = (y @ w)[..., 0].argsort(2)
        y, at = y.gather(2, i[..., None].expand(-1, -1, -1, C)), at.gather(2, i)
        y, at = y.view(H, -1, y.shape[2] // 2, C), at.view(H, -1, at.shape[2] // 2)
    return at


def _wide(x, bias):
    """[.., n, 128] and [.., n] -> [.., n, WIDE]"""
    y = x.new_zeros((*x.shape[:-1], WIDE))
    y[..., :128], y[..., 128] = x, bias
    return y


def _attend(q, k, v):
    """[N, n, WIDE], [N, m, WIDE], [N, m, 128] -> [N, n, 128]"""
    return F.scaled_dot_product_attention(q[:, None], k[:, None], v[:, None], scale=1.)[:, 0]


def run(packed, sinks, T, V, gate, read, chosen, kept=None, level=None):
    """As run() of mamad.py. packed: q, sq, key, sk, v, sv, size. V: tokens of the clip's own video, a multiple of 128; the tokens from V to T are always exact.
    -> [T, 8192] BF16 times the gates, and the share of the video's keys that each head met one by one [64]"""
    q, sq, key, sk, v, sv, size = packed
    d, kind, share = gate.device, torch.bfloat16, torch.ones(64)
    out = torch.empty((T, 64, 128), dtype=kind, device=d)
    depth, cuts = max(0, math.ceil(math.log2(V / GROUP))), max(0, math.ceil(math.log2(V / BLOCK)))
    G, B = 1 << depth, 1 << cuts                                                  # groups of keys, blocks of queries
    kn, qn = V // G * G, V // (4 * B) * (4 * B)                                    # tokens that take part in the sorting; the few others are exact
    late = torch.arange(qn, T, device=d)
    for kv in range(8):
        heads = range(8 * kv, 8 * kv + 8)
        k = _swap(key[kv].reshape(-1, 128))[:T].float()
        val = _swap(v[kv].reshape(-1, 128))[:T].float() * sv[kv]
        qs = torch.stack([q[h, :T].float() * (sq[h, :T, None] * (sk[kv] / 128 ** .5)) for h in heads])         # q @ k is what goes into the exponential
        some = qs[:, _spread(V, min(V, 4096), d)]
        e, u = torch.linalg.eigh((some.transpose(1, 2) @ some / some.shape[1]).mean(0))                        # keys as these queries see them
        z = k[:V] @ (u * e.clamp_min(0).sqrt())
        z = z - z.mean(0)
        look = torch.linalg.eigh(z.T @ z)[1].flip(1)
        order = _tree((z[:kn] @ look[:, :16])[None], depth)[0]                                                 # [G, keys of a group]
        n = order.shape[1]
        near = z[order.view(-1)].view(G, n, 128)
        var = (near - near.mean(1, keepdim=True)).square().sum(2).mean(1)
        kg, vg = k[order.view(-1)].view(G, n, 128), val[order.view(-1)].view(G, n, 128)
        mk, mv = _wide(kg.mean(1), math.log(n) + .5 * var.clamp(max=4.)), vg.mean(1).to(kind)
        far = torch.cat([torch.arange(kn, V, device=d), torch.arange(V, T, device=d)])                         # always exact, and the sink
        ek, ev = _wide(torch.cat([k[far], k.new_zeros(1, 128)]), 0.), torch.cat([val[far], val.new_zeros(1, 128)]).to(kind)
        kg, vg, all_k, all_v = _wide(kg, 0.).to(kind), vg.to(kind), _wide(torch.cat([k, k.new_zeros(1, 128)]), 0.).to(kind), torch.cat([val, val.new_zeros(1, 128)]).to(kind)
        del z, near, val
        L = torch.linalg.cholesky((lambda M: M / M.diagonal().mean() + 1e-4 * torch.eye(128, device=d))(k[_spread(V, min(V, 8192), d)].T @ k[_spread(V, min(V, 8192), d)]))
        y = qs[:, :qn] @ L
        y = y / y.norm(dim=2, keepdim=True).clamp_min(1e-20)
        y = y - y.mean(1, keepdim=True)
        y = y @ torch.linalg.eigh(y.transpose(1, 2) @ y)[1].flip(2)[:, :, :16]
        blocks = _tree(y, cuts + 2).view(8, B, -1)                                                            # four parts of a block are alike in themselves
        del y
        for j, h in enumerate(heads):
            ek[-1, 128] = all_k[-1, 128] = sinks[h]
            many = math.ceil(min(1., MORE * float(chosen[h])) * G)
            sig = torch.sigmoid(gate[:, h].float())[:, None]
            full = many > FULL * G
            rows = torch.arange(T, device=d) if full else late
            if len(rows):
                out[rows, h] = (_attend(_wide(qs[j, rows], 1.).to(kind)[None], all_k[None], all_v[None])[0].float() * sig[rows]).to(kind)
            if full:
                continue
            share[h] = many / G
            qb = _wide(qs[j, blocks[j].view(-1)], 1.).view(B, -1, WIDE)
            mean = qb.view(4 * B, -1, WIDE).mean(1)
            s = mean @ torch.cat([mk, ek]).T
            w = torch.softmax(s, 1)[:, :G].view(B, 4, G).amax(1) * torch.exp2(size[h, order.view(-1)].float()).view(G, n).square().mean(1).sqrt()
            pick = w.argsort(1, descending=True)
            near, rest, qb = pick[:, :many], pick[:, many:], qb.to(kind)
            step = max(1, ROOM // ((many * n + G - many + len(ek)) * 2 * (WIDE + 128)))
            mk_, ek_ = mk.to(kind), ek.to(kind)
            for a in range(0, B, step):
                i, r = near[a:a + step], rest[a:a + step]
                c = len(i)
                ks = torch.cat([kg[i].view(c, -1, WIDE), mk_[r], ek_.expand(c, -1, -1)], 1)
                vs = torch.cat([vg[i].view(c, -1, 128), mv[r], ev.expand(c, -1, -1)], 1)
                at = blocks[j, a:a + step].reshape(-1)
                out[at, h] = (_attend(qb[a:a + step], ks, vs).reshape(-1, 128).float() * sig[at]).to(kind)
    return out.view(T, 8192), share


def extra_gb(tokens, tail=0):
    """Memory beyond full attention, for the plan."""
    return .6 + 1.6 * tokens / 61700


def attention(layer, x, clip):
    """The same as model.attention, with the pairs chosen. x [T, 6144] -> [T, 6144], written at the very end."""
    from . import mamad
    return mamad.attention(layer, x, clip, run)
