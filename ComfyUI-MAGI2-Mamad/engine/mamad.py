"""Mamad-Attn 0.4 (experimental): attention that computes only the important pairs of video tokens exactly.

Queries are sorted into blocks of 128 like ones, in four parts of 32. Keys are sorted into groups of 32 like ones. A block looks at the mean key of every group,
reads the groups that matter, and each part takes the single keys that matter to it. Every other key still counts, through the mean of its group.
Sound, text and all references are exact: as keys for every token, and as queries for all keys. How many groups and keys a head gets was learned beforehand
(mamad_shares.safetensors: for each noise level, layer and head). This changes the clip a little.

With its own kernels for RTX 50, 40 and 30 cards; older ones use mamad_any.py. attention() writes into x only at the end, so that after an error x is still the input."""
import ctypes
import math
import os
import traceback
from types import SimpleNamespace

import torch

from . import cu, kernels as k
from .files import SafeFile
from .mamad_check import check

HERE = os.path.dirname(os.path.abspath(__file__))
LEAST = 2048                                                         # fewer video tokens: full attention
PIECE = 32768                                                        # tokens at a time while queries are made with a LoRA
CLIP = 6.0                                                           # the largest key in INT8, in units of the keys' rms: all keys of a head share one scale
TAIL = 2048                                                          # exact queries (sound, text, references) at a time: 0.14 GB
CUTS = 8                                                             # rounds for each cut of the sorting
LOG = math.log2(math.e) / 128 ** .5
FILES = {card: {name: file.format(name) for name in ("sort", "table", "pick", "near")} for card, file in ((50, "mamad_{}.cubin"), (40, "mamad_{}.sm89.cubin"), (30, "mamad.sm86.cubin"))}
FILES[30]["sort"] = FILES[40]["sort"] = "mamad_sort.sm86.cubin"                       # the same code
SHARES, LONG = "mamad_shares.safetensors", "mamad_shares_long.safetensors"
LONG_FROM = 190000                                                   # picture tokens: LONG was tested at 193,800 (30 s at 960x544) and 342,000 (1280x720). With fewer tokens the same share of the keys gives a larger error
TEST = [z for z in os.environ.get("MAMAD_TEST", "").split(":", 1) if z]             # only for tests: "40:/folder" runs the kernels for RTX 40 (or 30) on an RTX 50, from the PTX files in that folder
P, I = ctypes.c_void_p, ctypes.c_int
_modules, _shares, _turn, _pieces, _plans = {}, {}, {}, {}, {}


def card():
    """Which set of kernels: RTX 50, 40 or 30. RTX 40 has no TMA: its threads copy the keys. RTX 30 has no 8-bit floats either: it takes the values in INT8."""
    if TEST:
        return int(TEST[0])
    chip = tuple(torch.cuda.get_device_capability())
    return 50 if chip[0] >= 10 else 40 if chip >= (8, 9) else 30


def ready(device="cuda"):
    """Why it cannot run here, or None."""
    chip = tuple(torch.cuda.get_device_capability(device))
    if chip not in ((8, 6), (8, 9)) and chip[0] != 12:
        return f"Mamad-Attn is made for RTX 30, 40 and 50 cards, and this is {torch.cuda.get_device_name(device)}. Choose spark or sol."
    lacking = [name for name in (*dict.fromkeys(FILES[card()].values()), SHARES, LONG) if not os.path.exists(os.path.join(HERE, name))]
    return f"engine/ lacks {', '.join(lacking)}. Install this pack again." if lacking else None


def extra_gb(tokens, tail=0):
    """Card memory beyond full attention, in GB. tail: how many of these tokens are exact: sound, text and references."""
    return .1 + 2.3e-5 * tokens                                      # measured: 0.14 at 15,900 tokens, 1.37 at 61,700, where two thirds of the keys were taken


# ---- launching

def _kind(name, pointers, numbers):
    return type(name, (ctypes.Structure,), {"_fields_": [(n, P) for n in pointers.split()] + [(n, I) for n in numbers.split()]})


Tables = _kind("Tables", "K V Kb Vb Sk Skb Bias Size SizeG Sink", "T Tn Vn G n nb")
Lists = _kind("Lists", "Next KChunk KList KCount GChunk GList GCount GRest RU RM RN", "wide gwide room groom")
Marks = _kind("Marks", "Loose Look Any BU BM BN Work Order Count Taken", "ng tiles")
Long = _kind("Long", "M L O Count", "groups ranges per")


def _struct(kind, **v):
    s = kind()
    s.keep = v
    for n, _ in kind._fields_:
        setattr(s, n, v[n].data_ptr() if torch.is_tensor(v[n]) else v[n])
    return s


def _go(file, name, grid, threads, memory, *args):
    file = FILES[card()][file]
    if file not in _modules:
        with open(os.path.join(TEST[1], file.replace(".cubin", ".ptx")) if TEST else os.path.join(HERE, file), "rb") as f:
            _modules[file] = cu.Module(f.read() + b"\0" * bool(TEST))
    m = _modules[file]
    m.smem(name, memory)
    vals = [a if isinstance(a, (ctypes.Structure, ctypes.Array)) else P(a.data_ptr()) if torch.is_tensor(a) else I(a) for a in args]
    ptrs = (P * len(vals))(*[ctypes.addressof(v) for v in vals])
    cu._ck(cu._d().cuLaunchKernel(m.fn(name), grid, 1, 1, threads, 1, 1, memory, P(torch.cuda.current_stream().cuda_stream), ptrs, None), name)


def _up(a, b):
    return -(-a // b)


def _spread(n, m, device):
    """m places spread evenly over n."""
    return (torch.arange(m, device=device) * n + n // 2) // m


def _swap(x):
    """Rows [.., m * 128, 128]: the 16-byte pieces of row j in the order c ^ (j & 7), or back."""
    d = x.device
    if d not in _pieces:
        _pieces[d] = ((torch.arange(8, device=d)[None] ^ torch.arange(8, device=d)[:, None])[:, :, None] * 16 + torch.arange(16, device=d)).view(8, 128)
    return x.gather(-1, _pieces[d].repeat(x.shape[-2] // 8, 1).expand(x.shape))


# ---- the inputs in 8 bits

def _against_outliers(device):
    """The orthogonal 128 x 128 matrix that k.quantise() and k.queries8() turn queries with."""
    if device not in _turn:
        y = torch.eye(128, device=device)
        for a, b, c in ((1, 4, 32), (4, 4, 8), (16, 4, 2)):
            y = y.reshape(128 * a, b, c)
            y = y.sum(1, keepdim=True) - 2 * y.flip(1)
        y = y.reshape(128 * 64, 2)
        _turn[device] = torch.stack((y[:, 0] + y[:, 1], y[:, 0] - y[:, 1]), 1).view(128, 128) * 128 ** -.5
    return _turn[device]


def pack_keys(key, k_norm):
    """[8, T, 128] BF16, after norm and rotation -> INT8 [8, n, 128, 128] and one scale for each head."""
    (H, T, D), n = key.shape, _up(key.shape[1], 128)
    scale = k_norm.float().square().mean().sqrt() * (CLIP / 127)
    out, turn = torch.zeros((H, n * 128, D), dtype=torch.int8, device=key.device), _against_outliers(key.device)
    for h in range(H):
        out[h, :T] = (key[h].float() @ turn / scale).round_().clamp_(-127, 127).to(torch.int8)
    return _swap(out).view(H, n, 128, D).contiguous(), scale.expand(H).contiguous()


def pack_values(v):
    """[8, T, 128] BF16 -> INT8 [8, n, 128, 128] in rows like the keys, and one scale for each head and feature."""
    (H, T, D), n = v.shape, _up(v.shape[1], 128)
    scale = v.abs().amax(1).float().clamp_(min=1e-30).div_(127)
    out = torch.zeros((H, n * 128, D), dtype=torch.int8, device=v.device)
    for h in range(H):
        out[h, :T] = (v[h].float() / scale[h]).round_().to(torch.int8)
    return _swap(out).view(H, n, 128, D).contiguous(), scale


def value_matrix(w, sw):
    """For each head of the output matrix the 32 numbers whose length is that of value x matrix. w [6144, 8192] INT8, turned like all matrices of this pack. -> [8, 128, 256] BF16"""
    d = w.device
    r = 1 - 2 * torch.eye(4, device=d).flip(1)
    r = torch.kron(torch.kron(torch.kron(r, r), r), r) / 16
    gram = torch.zeros((64, 128, 128), device=d)
    for a in range(0, len(w), 1024):
        y = ((w[a:a + 1024].float() * sw[a:a + 1024].view(-1, 1)).view(-1, 256) @ r.T).view(-1, 64, 128).transpose(0, 1)
        gram += y.transpose(1, 2) @ y
    e, u = torch.linalg.eigh(gram)
    return (u[..., -32:] * e[:, None, -32:].clamp_min(0).sqrt()).view(8, 8, 128, 32).transpose(1, 2).reshape(8, 128, 256).bfloat16()


def value_sizes(v, size, V, n):
    """log2 of the length of value x output matrix [64, n * 128]. The exact tokens count as endless, so that they are always read."""
    T, s = v.shape[1], torch.full((64, n * 128), -1e30, device=v.device)
    s[:, V:T] = 1e30
    for a in range(0, V, PIECE):
        y = torch.bmm(v[:, a:min(V, a + PIECE)], size).float().view(8, -1, 8, 32)
        s[:, a:a + y.shape[1]] = y.square().sum(-1).clamp_min_(1e-30).log2_().mul_(.5).transpose(1, 2).reshape(64, -1)
    return s


# ---- sorting

def _query_directions(q, key, V):
    """For each head a matrix R: |q R - p R| = how differently two queries see the keys, most of it in the first numbers. INT8, columns as rows."""
    d = q.device
    kk = _swap(key.view(8, -1, 128))[:, _spread(V, 8192, d)].float()
    M = kk.transpose(1, 2) @ kk
    M /= M.diagonal(dim1=1, dim2=2).mean(1)[:, None, None]
    L = torch.linalg.cholesky(M + 1e-4 * torch.eye(128, device=d)).repeat_interleave(8, 0)
    z = q[:, _spread(V, 4096, d)].float() @ L
    z /= z.norm(dim=2, keepdim=True).clamp_min(1e-20)
    z -= z.mean(1, keepdim=True)
    R = (L @ torch.linalg.eigh(z.transpose(1, 2) @ z)[1].flip(2)).transpose(1, 2)
    return _swap((R / R.abs().amax((1, 2), keepdim=True) * 127).round().to(torch.int8)).contiguous()


def _key_directions(key, q, sq, V):
    """[8, 128, 16]: the 16 numbers of a key by which keys are sorted, as the 8 query heads see them."""
    d, at = key.device, _spread(V, 4096, key.device)
    s = (q[:, at].float() * sq[:, at, None]).view(8, -1, 128)
    e, u = torch.linalg.eigh(s.transpose(1, 2) @ s / s.shape[1] / 128)
    root = u * e.clamp_min(0).sqrt()[:, None]
    z = _swap(key.view(8, -1, 128)[:, :V])[:, _spread(V, 8192, d)].float() @ root
    z = z - z.mean(1, keepdim=True)
    return root @ torch.linalg.eigh(z.transpose(1, 2) @ z / z.shape[1])[1].flip(2)[:, :, :16]


def _halves(V, device):
    """How _cut() cuts V rows: for each round the borders and the middles, then the last borders. Made once for each size."""
    if (V, device) not in _plans:
        up, cut, rounds = lambda x: torch.tensor(x, dtype=torch.int32, device=device), [0, V], []
        while max(b - a for a, b in zip(cut, cut[1:])) > 1024:
            mid = [a + (b - a + 128) // 256 * 128 for a, b in zip(cut, cut[1:])]
            rounds.append((len(mid), up(cut), up(mid)))
            cut = sorted({*cut, *mid})
        if len(_plans) > 7:
            _plans.clear()
        _plans[V, device] = rounds, len(cut) - 1, up(cut)
    return _plans[V, device]


def _cut(y, V):
    """y [H, V, 16] in 16 bits, lengths up to 1 -> places [H, V] in which neighbours are alike. Every part is cut along its own main direction, down to 1,024 rows, then by a tree."""
    d, H, go, i32 = y.device, len(y), lambda *a: _go("sort", *a), torch.int32
    order, chunks = torch.arange(V, dtype=i32, device=d).expand(H, -1).contiguous(), V // 128
    rounds, last, c_last = _halves(V, d)
    for parts, c, m in rounds:
        way = torch.empty((H, parts, 17), device=d)
        go("dirs", H * parts, 256, 83968, y, order, c, way, V, parts, CUTS)
        pos, hist, lim = torch.empty((H, V), dtype=torch.uint16, device=d), torch.zeros((H, parts, 1024), dtype=i32, device=d), torch.empty((H, parts, 2), dtype=i32, device=d)
        go("spread", H * _up(V, 4096), 256, 4096, y, order, c, way, pos, hist, V, parts)
        go("border", H * parts, 256, 4096, hist, c, m, lim, parts)
        count, new = torch.empty((H, chunks, 2), dtype=i32, device=d), torch.empty((H, V), dtype=i32, device=d)
        go("sides", _up(H * chunks, 8), 256, 0, pos, c, lim, count, V, parts, H)
        total = torch.zeros((H, chunks + 1, 2), dtype=i32, device=d)
        total[:, 1:] = count.cumsum(1, dtype=i32)
        go("move", _up(H * chunks, 8), 256, 0, pos, order, c, m, lim, total, new, V, parts, H)
        order = new
    go("tree2", H * last, 256, 42240, y, c_last.expand(H, -1).contiguous(), order, V, last, CUTS)
    return order


def _tables(packed, sinks, T, V, look):
    """Keys, values and their sizes in the order of the groups, and the mean of each group. packed: a list, emptied here."""
    q, sq, key, sk, v, sv, size = packed
    packed.clear()
    d, Tn, n, nb, g0 = q.device, q.shape[1], _up(T, 128), V // 128, V // 32
    G = _up(g0, 128) * 128
    y = torch.cat([_swap(key.view(8, Tn, 128)[g:g + 1, :V]).float() @ look[g:g + 1] for g in range(8)])
    z = y - y.mean(1, keepdim=True)
    order = _cut((z / z.abs().amax((1, 2), keepdim=True)).half().contiguous(), V)
    var = y.gather(1, order.long()[:, :, None].expand(-1, -1, 16)).view(8, g0, 32, 16).var(2, unbiased=False).sum(2) * sk.view(8, 1).square()
    bias = torch.full((8, G), -1e9, device=d)
    bias[:, :g0] = 5 + .5 * var.clamp_max(4) * math.log2(math.e)
    del y, z
    m, sv = T // 8 * 8, sv.view(8, 128)
    mu = (_swap(v.view(8, Tn, 128)[:, :m].reshape(8, -1, 8, 128).sum(1, dtype=torch.int32)).sum(1) * sv / m).contiguous()
    vs = ((127 * sv + mu.abs()) / 4).contiguous()                    # values are 8-bit floats up to 4, with their mean taken off
    if card() == 30:
        mu, vs = torch.zeros_like(mu), sv.contiguous()               # INT8 as they are
    K, V8 = torch.empty((8, Tn, 128), dtype=torch.int8, device=d), torch.empty((8, Tn, 128), dtype=torch.uint8, device=d)
    Kb, Vb = torch.zeros((8, G, 128), dtype=torch.int8, device=d), torch.zeros((8, G, 128), dtype=torch.uint8, device=d)
    _go("table", "arrange", 8 * Tn // 128, 256, 8192, key, v, order, sv.contiguous(), mu, vs, K, V8, Kb, Vb, T, Tn, V, G)
    S, SG = torch.empty((64, V), device=d), torch.full((64, G), -1e30, device=d)
    _go("table", "sizes", 64 * nb, 128, 0, size, order, S, SG, Tn, V, G)
    t = _struct(Tables, K=K, V=V8, Kb=Kb, Vb=Vb, Sk=sk.contiguous(), Skb=sk.contiguous(), Bias=bias, Size=S, SizeG=SG, Sink=sinks.float().contiguous(), T=T, Tn=Tn, Vn=V, G=G, n=n, nb=nb)
    return dict(t=t, q=q, sq=sq, vs=vs, mu=mu)


def _queries(tab, gate, R):
    """The order of the queries [64, n * 128], then mean query, scale, log2 of the gate and rows for the blocks of 128, and the same for their parts of 32."""
    t, q, sq = tab["t"], tab["q"], tab["sq"]
    d, n, nb, V = q.device, t.n, t.nb, t.nb * 128
    y = torch.empty((64, V, 16), dtype=torch.float16, device=d)
    _go("sort", "project", 64 * nb, 256, 16384, q, R, y, n, nb)
    rest = torch.arange(V, n * 128, dtype=torch.int32, device=d)
    rest[t.T - V:] = -1
    order = torch.cat([_cut(y, V), rest.expand(64, -1)], 1).contiguous()
    del y
    na, m = nb * 8, _up(nb * 8, 128) * 128
    a, sa, g = torch.empty((64, m, 128), dtype=torch.int8, device=d), torch.empty((64, m), device=d), torch.empty((64, na), device=d)
    _go("sort", "leaves", 64 * m // 128, 256, 0, q, sq, order, a, sa, gate, g, n, na, m, 64)
    out, most = [order], _up(nb, 128) * 128
    for name, rows, room in (("means", nb, most), ("means2", nb * 4, 4 * most)):
        b, sb = torch.empty((64, room, 128), dtype=torch.int8, device=d), torch.empty((64, room), device=d)
        _go("sort", name, 64 * room // 128, 256, 0, a, sa, b, sb, rows, m, room)
        out += [b, sb, g.view(64, rows, -1).mean(2).log2_().mul_(.5).contiguous(), room]
    return out


# ---- choosing

def _ranks(t, nb, means, blocks, keys):
    """For each head, from some blocks: log2 of weight x value x gate of all groups, of some keys, and of the groups of these keys."""
    (b, sb, g), d, kept = means, means[0].device, t.keep
    at, G, l2 = _spread(nb, min(blocks, nb), d), t.Vn // 32, math.log(2)
    some = _spread(G, min(t.Vn, keys) // 32, d)
    rows = (some[:, None] * 32 + torch.arange(32, device=d)).view(-1)
    for kv in range(8):
        s = slice(kv * 8, kv * 8 + 8)
        f, gt = (b[s][:, at].float() * (sb[s][:, at, None] * LOG)).view(-1, 128), g[s][:, at, None]
        e = (f @ (kept["Kb"][kv, :G].float() * kept["Skb"][kv]).T).view(8, len(at), G) + kept["Bias"][kv, :G]
        st = (f @ (kept["K"][kv, t.Vn:t.T].float() * kept["Sk"][kv]).T).view(8, len(at), -1)
        sink = kept["Sink"][s].view(8, 1, 1) * math.log2(math.e)
        Z = torch.logsumexp(torch.cat((e, st, sink.expand(8, len(at), 1)), 2) * l2, 2, keepdim=True) / l2
        rg = e - Z + kept["SizeG"][s, None, :G] + gt
        rk = (f @ (kept["K"][kv, rows].float() * kept["Sk"][kv]).T).view(8, len(at), -1) - Z + kept["Size"][s][:, None, rows] + gt
        own = rg[:, :, some].repeat_interleave(32, 2)
        for h in range(8):
            yield kv * 8 + h, rg[h].flatten(), rk[h].flatten(), own[h].flatten()


def _border(x, n):
    """The threshold that keeps the n largest of x."""
    return 1e9 if n <= 0 else -1e9 if n >= len(x) else x.sort(descending=True).values[n]


def _thresholds(tab, qs, read, chosen, blocks=48, keys=65536):
    """For each head: from which weight on a block reads a group, and a part takes a key, so that they get the shares `read` and `chosen`."""
    t, d = tab["t"], tab["q"].device
    _, b, sb, g, _, b4, sb4, g4, _ = qs
    groups, single, read, chosen = torch.empty(64, device=d), torch.empty(64, device=d), read.tolist(), chosen.tolist()
    for h, rg, _, _ in _ranks(t, t.nb, (b, sb, g), blocks, 1024):
        groups[h] = _border(rg, int(read[h] * len(rg)))
    for h, rg, rk, own in _ranks(t, 4 * t.nb, (b4, sb4, g4), blocks, keys):
        single[h] = _border(rk.masked_fill(own <= _border(rg, int(read[h] * len(rg))), -1e9), int(chosen[h] * len(rk))) if chosen[h] < 1 else -1e9
    return groups, single


def _lists(t, d, keys, groups):
    """Room for the choice of one key head. keys, groups: mean number per block."""
    N, wide, gwide = 8 * t.nb, t.Vn // 512 + 4, t.G // 128 + 2
    room, groom = int(N * (keys / 512 + 1)), int(N * (groups / 128 + 1))
    i, f = lambda *s: torch.zeros(s, dtype=torch.int32, device=d), lambda *s: torch.zeros(s, device=d)
    return _struct(Lists, Next=i(2), KChunk=i(N, wide), KList=i(room, 512), KCount=i(8, t.nb), GChunk=i(N, gwide), GList=i(groom, 128), GCount=i(8, t.nb),
                   GRest=torch.zeros((groom, 128, 4), dtype=torch.float16, device=d), RU=f(N, 4), RM=f(N, 4), RN=f(N, 4, 128), wide=wide, gwide=gwide, room=room, groom=groom)


def _marks(t, d, rows, l):
    ng, tiles = t.G // 128, rows // 32
    i, f = lambda *s: torch.zeros(s, dtype=torch.int32, device=d), lambda *s: torch.zeros(s, device=d)
    return _struct(Marks, Loose=i(8, tiles, ng, 32, 4), Look=i(8, tiles, ng, 128, 4), Any=i(8, tiles, ng, 4), BU=f(8, t.nb), BM=f(8, t.nb), BN=f(8, t.nb, 128),
                   Work=i(8 * tiles), Order=i(8 * tiles), Count=i(1), Taken=i(l.groom, 128, 4), ng=ng, tiles=tiles)


def _map(x, rows, box):
    """The map with which the card copies boxes of `box` rows of 128 bytes; the pieces of row j land at c ^ (j & 7)."""
    raw = ctypes.create_string_buffer(192)
    m = (ctypes.c_char * 128).from_buffer(raw, -ctypes.addressof(raw) % 64)
    m.keep = raw
    cu._ck(cu._d().cuTensorMapEncodeTiled(ctypes.byref(m), 0, 2, P(x.data_ptr()), (ctypes.c_uint64 * 2)(128, rows), (ctypes.c_uint64 * 1)(128), (ctypes.c_uint32 * 2)(128, box),
                                          (ctypes.c_uint32 * 2)(1, 1), 0, 3, 2, 0), "cuTensorMapEncodeTiled")
    return m


def _choose(t, keys_map, qs, l, mk, groups, single, kv):
    _, b, sb, g, mb, b4, sb4, g4, mb4 = qs
    _go("pick", "loose", 8 * mb // 128, 256, 2 * (2 * 16384 + 1536) + 32, t, l, mk, b, sb, g, groups, kv, mb)
    _go("pick", "whole", 8 * mb4 // 128, 256, 2 * (2 * 16384 + 1536) + 32, t, l, mk, b4, sb4, g4, groups, kv, mb4)
    for n in ("Next", "KCount", "GCount"):
        l.keep[n].zero_()
    mk.keep["Count"].zero_()
    mk.keep["Order"].copy_(mk.keep["Work"].argsort(descending=True, stable=True))
    if keys_map is None:
        _go("pick", "keysb1", min(170, 8 * mk.tiles), 256, 3 * 18432 + 16 + 16 * mk.ng, t, l, mk, b4, sb4, g4, single, kv, mb4)
    else:
        _go("pick", "keysb1", min(170, 8 * mk.tiles), 288, 5 * 18432 + 80, t, l, mk, keys_map, b4, sb4, g4, single, kv, mb4)
    _go("pick", "pack4b", 8 * t.nb, 128, 0, l, mk)


def _exact(tab, order, gate, out, ranges=4):
    """The rows of the exact queries, against all keys: sound, text, references and the last few tokens of the video. In parts, because references can be many."""
    t, d = tab["t"], gate.device
    maps, tiles = ([_map(t.keep[n], 8 * t.Tn, 64) for n in "KV"], 4) if card() == 50 else ([], 3)
    for first in range(t.nb, t.n, TAIL // 128):
        groups = min(TAIL // 128, t.n - first) * 4
        N, part = 8 * groups * ranges * 8 * 32, _struct(Tables, **{**t.keep, "nb": first})                 # the two kernels begin at block nb
        g = _struct(Long, M=torch.empty(N, device=d), L=torch.empty(N, device=d), O=torch.empty((N, 64), dtype=torch.int32, device=d), Count=torch.zeros(1, dtype=torch.int32, device=d),
                    groups=groups, ranges=ranges, per=_up(_up(t.T, 64), ranges))
        _go("pick", "long_", min(170, 8 * groups * ranges), 256, tiles * 16384 + 1024 + 32768, part, g, *maps, tab["q"], tab["sq"], order)
        _go("pick", "long_end", 64 * groups * 32 // 8, 256, 0, part, g, order, gate, tab["vs"], tab["mu"], out)


def run(packed, sinks, T, V, gate, read, chosen, kept, level):
    """packed: queries INT8 [64, n * 128, 128] and scales, keys and scale, values and scales, value sizes. V: tokens of the clip's own video, a multiple of 128; all behind them are exact. kept: a namespace for this layer and clip.
    -> [T, 8192] BF16 and, for each head, the share of the video keys that a block took."""
    d, packed = gate.device, list(packed)
    fresh = getattr(kept, "level", None) != level                    # once per noise level: some samplers run the model twice there
    if fresh:
        kept.level, kept.R, kept.look = None, _query_directions(packed[0], packed[2], V), _key_directions(packed[2], packed[0], packed[1], V)
    tab = _tables(packed, sinks, T, V, kept.look)
    qs, t = _queries(tab, gate, kept.R), tab["t"]
    if fresh:
        kept.thr = _thresholds(tab, qs, read, chosen)
        most = lambda x: float(x.view(8, 8).mean(1).max())
        kept.room, kept.level = [min(1.05, 2.2 * most(chosen) + .002) * V, min(1., 1.6 * most(read) + .02) * t.G], level
    out, share, todo, again = torch.empty((T, 8192), dtype=torch.bfloat16, device=d), torch.zeros(8, 8, device=d), list(range(8)), 0
    keys_map = _map(t.keep["K"], 8 * t.Tn, 32) if card() == 50 else None
    while todo:
        l = _lists(t, d, *kept.room)
        mk, seen = _marks(t, d, qs[4], l), []
        for kv in todo:
            _choose(t, keys_map, qs, l, mk, *kept.thr, kv)
            _go("near", "near4", 8 * t.nb, 128, 3 * 16384 + 1024, t, l, tab["q"], tab["sq"], qs[0], gate, tab["vs"], tab["mu"], out, kv)
            share[kv] = l.keep["KCount"].float().mean(1) / V
            seen.append(l.keep["Next"].clone())
        seen = torch.stack(seen).tolist()
        todo = [kv for kv, (a, b) in zip(todo, seen) if a > l.room or b > l.groom]           # their lists were too small: once more with larger ones
        if todo:
            again += 1
            if again == 12:
                raise RuntimeError("Mamad-Attn: the lists of keys do not get large enough.")
            need, N = [max(z[j] for z in seen) for j in (0, 1)], 8 * t.nb
            kept.room = [max(1.3 * kept.room[j], 1.3 * need[j] / N * n) if need[j] > there else kept.room[j] for j, (n, there) in enumerate(((512, l.room), (128, l.groom)))]
        del l, mk
    _exact(tab, qs[0], gate, out)
    return out, share.view(64)


def run_ranges(safe, packed, sinks, T, V, gate, read, chosen, kept, level, take, rows=90112):
    """run() for clips that leave little room on the card. All queries are sorted together, then their blocks go in ranges of at most `rows` tokens, and of fewer where the card has no room for that: the result is the same.
    safe(work): work(), again with more room if the card's memory runs out. packed: a list, emptied here. take(out): gets the result [T, 8192] BF16 when nothing else is needed any more.
    -> for each head, the share of the video keys that a block took."""
    d, fresh = gate.device, getattr(kept, "level", None) != level
    if fresh:
        kept.level = None
        kept.R, kept.look = safe(lambda: (_query_directions(packed[0], packed[2], V), _key_directions(packed[2], packed[0], packed[1], V)))
    tab = safe(lambda: _tables(list(packed), sinks, T, V, kept.look))
    packed.clear()
    t = tab["t"]

    def sort():
        x = _queries(tab, gate, kept.R)
        if fresh:
            kept.thr = _thresholds(tab, x, read, chosen)
        return x
    order, *means = safe(sort)
    if fresh:
        most = lambda x: float(x.view(8, 8).mean(1).max())
        kept.room, kept.level = [min(1.05, 1.4 * most(chosen) + .002) * V, min(1., 1.2 * most(read) + .02) * t.G], level       # little: the lists of a head with many keys take gigabytes. A range that finds too little gets more
    out = safe(lambda: torch.empty((T, 8192), dtype=torch.bfloat16, device=d))

    def one(a, b):
        first, count, qs = a // 128, (b - a) // 128, [order[:, a:]]                     # rows count from the clip's first token, blocks from a
        tt = _struct(Tables, **{**t.keep, "nb": count})
        for per, (x, sx, gx, _) in zip((1, 4), (means[:4], means[4:])):
            room, part = _up(count, 128) * 128 * per, slice(first * per, (first + count) * per)
            y, sy = torch.zeros((64, room, 128), dtype=torch.int8, device=d), torch.ones((64, room), device=d)
            y[:, :count * per], sy[:, :count * per] = x[:, part], sx[:, part]
            qs += [y, sy, gx[:, part].contiguous(), room]
        share, todo, again = torch.zeros(8, 8, device=d), list(range(8)), 0
        keys_map = _map(t.keep["K"], 8 * t.Tn, 32) if card() == 50 else None
        while todo:
            l = _lists(tt, d, *kept.room)
            mk, seen = _marks(tt, d, qs[4], l), []
            for kv in todo:
                _choose(tt, keys_map, qs, l, mk, *kept.thr, kv)
                _go("near", "near4", 8 * count, 128, 3 * 16384 + 1024, tt, l, tab["q"], tab["sq"], qs[0], gate, tab["vs"], tab["mu"], out, kv)
                share[kv] = l.keep["KCount"].float().mean(1) / V
                seen.append(l.keep["Next"].clone())
            seen = torch.stack(seen).tolist()
            todo = [kv for kv, (x, y) in zip(todo, seen) if x > l.room or y > l.groom]           # their lists were too small: once more with larger ones
            if todo:
                again += 1
                if again == 12:
                    raise RuntimeError("Mamad-Attn: the lists of keys do not get large enough.")
                need, N = [max(z[j] for z in seen) for j in (0, 1)], 8 * count
                kept.room = [max(1.15 * kept.room[j], 1.1 * need[j] / N * n) if need[j] > there else kept.room[j] for j, (n, there) in enumerate(((512, l.room), (128, l.groom)))]
            del l, mk
        return share

    total, a, step = torch.zeros(8, 8, device=d), 0, min(getattr(kept, "step", V), _up(_up(V, _up(V, rows)), 128) * 128)
    while a < V:
        b = min(V, a + step)
        try:
            total += safe(lambda: one(a, b)) * ((b - a) / V)
        except torch.cuda.OutOfMemoryError as e:
            if step <= 8192:
                raise
            traceback.clear_frames(e.__traceback__)                  # they hold the lists
            kept.step = step = _up(step // 2, 128) * 128             # also in the steps that follow
            continue
        a = b
    safe(lambda: _exact(tab, order, gate, out))
    tab.clear()
    means.clear()
    del t, order
    take(out)
    return total.view(64)


# ---- in the clip

def table(s, V):
    """The file with the shares for a clip of V picture tokens. Only the length decides, so that a clip is the same on every card. s: the clip's sparse.Sparse, for the line in the report."""
    name = LONG if V >= LONG_FROM else SHARES
    if name == LONG and not getattr(s, "long", True):
        s.long = True
        s.say(f"Attention: Mamad-Attn uses its table for long clips ({name}), because this clip has {V:,} picture tokens. It is for {LONG_FROM:,} or more.")
    return name


def shares(level, layer, name=None):
    """How many groups and keys each head gets [64], [64]: those of the nearest noise level in the file that is not above this one, so rather too many than too few."""
    name = name or SHARES
    if name not in _shares:
        file = SafeFile(os.path.join(HERE, name))
        _shares[name] = {n: file.tensor(n).clone() for n in ("levels", "layers", "read", "chosen")}
    kept = _shares[name]
    levels, layers = kept["levels"].tolist(), kept["layers"].tolist()
    below = [i for i, v in enumerate(levels) if v <= level + 1e-4]
    i, j = max(below, key=levels.__getitem__) if below else levels.index(min(levels)), min(range(len(layers)), key=lambda j: abs(layers[j] - layer))
    return kept["read"][i, j], kept["chosen"][i, j]


def fits(layer, clip):
    """Whether it can work here at all: one matrix for video, sound and text (layers 2 to 37), and enough video to sort."""
    return layer.qkv.mods == layer.proj.mods == len(layer.gate) == len(layer.q_norm) == 1 and clip.V >= LEAST


def branch(layer, x, clip, gate, run):
    """x [T, 6144] -> the result of the attention [T, 8192] before the output matrix. Leaves x alone."""
    s, sizes, T, d = clip.sparse, clip.sizes, len(x), x.device
    V, n = clip.V // 128 * 128, _up(T, 128)                          # reference pictures and videos stand behind the clip's own video: exact, like sound and text
    lora = (getattr(layer, "lora", None) or {}).get("attention.linear_qkv")
    more = (lora.down(x, sizes, layer.norm), lora.part()[1]) if lora else None
    xq, sx = k.quant_in(x, layer.norm, sizes)
    (w, sw), q_norm, k_norm = layer.qkv(), layer.q_norm[0].contiguous(), layer.k_norm[0].contiguous()
    key, v = x.new_empty((8, T, 128)), x.new_empty((8, T, 128))
    q, sq = k.queries8(xq, sx, w, sw, q_norm, clip.rope, more)
    raw = k.mm8(xq, sx, w[8192:9216], sw[8192:9216])
    k.norm_rope(k.lora_out(more[0], more[1][8192:9216], raw) if lora else raw, 0, 8, k_norm, clip.rope, key, 0)
    v.copy_(k.values16(xq, sx, w, sw, more).view(T, 8, 128).transpose(0, 1))
    del xq, sx, more, raw
    kept = s.kept.setdefault(layer.i, SimpleNamespace())
    if not hasattr(kept, "size"):
        kept.size = value_matrix(*layer.proj())
    packed = [q, sq, *pack_keys(key, layer.k_norm[0]), *pack_values(v), value_sizes(v, kept.size, V, n)]
    del q, sq, key, v
    read, chosen = shares(s.level, layer.i, table(s, clip.V))
    out, share = run(packed, layer.sinks, T, V, gate, read, chosen, kept, s.level)
    s.shares.append((V * (share.mean() * V + T - V) + (T - V) * T) / T ** 2)
    return out


def output(layer, out, x, sizes):
    """The output matrix, written into x."""
    lora = (getattr(layer, "lora", None) or {}).get("attention.linear_proj")
    more = lora.down(out, sizes) if lora else None
    xq, sx = k.quant_blocks(out)
    k.mm8(xq, sx, *layer.proj(), dst=x, bm=256)
    return lora.up(more, x, sizes) if lora else x


def attention(layer, x, clip, run=run):
    """The same as model.attention, with the pairs chosen. x [T, 6144] -> [T, 6144], in place. run: another way to compute it (mamad_any.py)."""
    if not fits(layer, clip):
        from .model import attention as full
        return full(layer, x, clip)
    gate = torch.empty((len(x), 64), device=x.device)
    start = 0
    for kind, n in enumerate(clip.sizes if len(layer.gate) > 1 else [len(x)]):
        k.gates(x[start:start + n], layer.gate[kind], gate[start:start + n])
        start += n
    out = branch(layer, x, clip, gate, run)
    check(layer, x, clip, gate, out)                                 # x is still the input: a wrong result can be thrown away
    return output(layer, out, x, clip.sizes)
