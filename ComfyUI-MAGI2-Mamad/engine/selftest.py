"""Checks every kernel of this pack on the user's own card: small random inputs, each result against the same formula in plain PyTorch.
Runs before the first clip and again after a new driver, card, PyTorch or kernel."""
import hashlib, json, os, time
from types import SimpleNamespace

import torch

from . import experts, kernels as k, model
from .cu import driver_version
from .lora import Lora
from .layout import HEADS, ROUTE_SCALE, STREAMS, WIDTH
from .settings import not_tested
from .system import names_the_test

LIMIT = dict(unpacking=0., routing=.01, mixing=.01, attention=.05, feed_forward=.05, experts=.05)      # largest relative error; INT8 rounding alone gives under half of it


def _off(a, b):
    a, b = a.float(), b.float()
    r = float((a - b).norm() / b.norm().clamp_min(1e-30))
    return r if r == r else float("inf")


def _turn(x):
    """The orthogonal matrix of the weights file, on every 256 features."""
    m = 1 - 2 * torch.eye(4, device=x.device).flip(1)
    for _ in range(3):
        m = torch.kron(m, 1 - 2 * torch.eye(4, device=x.device).flip(1))
    return (x.reshape(-1, 256) @ (m / 16)).view(x.shape)


def _rms(x):
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6)


def _glu(x, w):
    g, u = (x @ w.T).chunk(2, 1)
    g, u = g.clamp(max=7), u.clamp(-7, 7)
    return _turn(g * torch.sigmoid(1.702 * g) * (u + 1))


class _Matrix:
    """Random INT8 weights, one matrix for all tokens or one each for video, sound and text."""
    def __init__(self, rows, columns, mods, gen):
        self.mods, self.lora, d = mods, None, gen.device
        self.parts = [(torch.randint(-90, 91, (rows, columns), dtype=torch.int8, device=d, generator=gen),
                       (torch.rand(rows, device=d, generator=gen) + .5) / (52 * columns ** .5)) for _ in range(mods)]

    def __call__(self, kind=0):
        return self.parts[kind if self.mods > 1 else 0]

    def plain(self, kind):
        w, s = self(kind)
        w = w.float() * s[:, None]
        if self.lora:
            a, b = self.lora.parts[kind if self.mods > 1 else 0]
            w += b.float() @ _turn(a.float())
        return w

    def add_lora(self, gen):
        """A random one of rank 4 that changes this matrix by about a third."""
        rows, columns = self.parts[0][0].shape
        normal = lambda *n: torch.randn(n, device=gen.device, generator=gen)
        self.lora = Lora([(normal(4, columns).bfloat16(), (normal(rows, 4) * (.17 * s.mean() * 52)).bfloat16()) for _, s in self.parts])
        return self.lora


def _layer(gen, moe, mods, lora=False):
    d, r = gen.device, lambda *s: torch.rand(s, device=d, generator=gen) + .5
    m = lambda rows, columns: _Matrix(rows, columns, mods, gen)
    f = SimpleNamespace(moe=moe, norm=r(mods, WIDTH), mlp_norm=r(mods, WIDTH), q_norm=r(mods, 128), k_norm=r(mods, 128), sinks=torch.randn(64, device=d, generator=gen))
    f.gate = [torch.randn((64, WIDTH), device=d, generator=gen) / WIDTH ** .5 for _ in range(mods)]
    f.qkv, f.proj = m(10240, WIDTH), m(WIDTH, 8192)
    f.ffn = [(m(4096, WIDTH), m(WIDTH, 2048)) for _ in range(2)] if moe else [(m(32768, WIDTH), m(WIDTH, 16384))]
    if moe:
        f.split, f.merge = m(8192, WIDTH), m(WIDTH, 8192)
    f.lora = {}
    if lora:
        named = {"attention.linear_qkv": f.qkv, "attention.linear_proj": f.proj}
        for prefix, (up, down) in zip(("mlp.shared_", "mlp.modality_") if moe else ("mlp.",), f.ffn):
            named |= {prefix + "gate_up_proj": up, prefix + "down_proj": down}
        if moe:
            named["mlp.split_linear"] = f.split
        f.lora = {name: matrix.add_lora(gen) for name, matrix in named.items()}
    return f


def _spans(sizes):
    at = 0
    for kind, n in enumerate(sizes):
        yield kind, slice(at, at + n)
        at += n


def _attention(f, x, clip):
    n, d = _rms(x.float()), x.device
    raw, gate = torch.empty((clip.T, 10240), device=d), torch.empty((clip.T, 64), device=d)
    q, key = torch.empty((clip.T, 64, 128), device=d), torch.empty((clip.T, 8, 128), device=d)
    for kind, s in _spans(clip.sizes):
        raw[s] = _turn(n[s] * model.pick(f.norm, kind)) @ f.qkv.plain(kind).T
        gate[s] = n[s] @ f.gate[kind if len(f.gate) > 1 else 0].T
        q[s] = _rms(raw[s, :8192].reshape(-1, 64, 128)) * model.pick(f.q_norm, kind)
        key[s] = _rms(raw[s, 8192:9216].reshape(-1, 8, 128)) * model.pick(f.k_norm, kind)

    def turn(y):
        sin, cos = clip.rope[:, None, :48], clip.rope[:, None, 48:]
        a, b = y[..., :48], y[..., 48:96]
        return torch.cat((a * cos - b * sin, b * cos + a * sin, y[..., 96:]), 2)
    q, key, v = turn(q).transpose(0, 1), turn(key).transpose(0, 1).repeat_interleave(8, 0), raw[:, 9216:].reshape(-1, 8, 128).transpose(0, 1).repeat_interleave(8, 0)
    p = torch.cat((q @ key.mT / 128 ** .5, f.sinks[:, None, None].expand(-1, clip.T, 1)), 2).softmax(2)[..., :-1]
    out = _turn(((p @ v).transpose(0, 1) * torch.sigmoid(gate)[:, :, None]).reshape(clip.T, 8192))
    return torch.cat([out[s] @ f.proj.plain(kind).T for kind, s in _spans(clip.sizes)])


def _feed_forward(f, x, sizes):
    n, out, src = _rms(x.float()), [], []
    for kind, s in _spans(sizes):
        y = _turn(n[s] * model.pick(f.mlp_norm, kind))
        out.append(sum(_glu(y, up.plain(kind)) @ down.plain(kind).T for up, down in f.ffn))
        if f.moe:
            src.append(y @ f.split.plain(kind).T)
    return torch.cat(out), torch.cat(src) if f.moe else None


def _mix(s, last, nxt, first):
    T, plain = len(s), s.float().view(len(s), STREAMS, WIDTH)
    for out, post, res in (z for z in (first, last) if z):
        plain = (res.float().view(T, 4, 4) @ plain + post.float()[:, :, None] * out.float()[:, None]).bfloat16().float()
    if nxt is None:
        return plain.flatten(1), None, None, None
    h = plain.flatten(1) @ nxt[0][0].T * torch.rsqrt(plain.square().mean((1, 2)) + 1e-6)[:, None] + nxt[1]
    m = h[:, 8:].view(T, 4, 4).softmax(2) + 1e-12
    for _ in range(20):
        m = m / (m.sum(1, keepdim=True) + 1e-12)
        m = m / (m.sum(2, keepdim=True) + 1e-12)
    return plain.flatten(1), (torch.sigmoid(h[:, :4, None]) * plain).sum(1), 2 * torch.sigmoid(h[:, 4:8]), m.flatten(1)


def _windows(b, bits, rows, columns):
    """The last 12 bits of each column's stream at every row."""
    v = b.view(torch.uint16).view(rows // 16, columns, bits).long()
    w = torch.zeros_like(v[:, :, 0])
    for i in range(bits):
        w = w << 16 | v[:, :, i]
    s = torch.stack([w >> (15 - r) * bits & (1 << bits) - 1 for r in range(16)], 1).view(rows // 512, 512, columns)
    out = torch.zeros_like(s)
    for i in range(-(-12 // bits)):
        out[:, i:] |= s[:, :512 - i] << i * bits
    return (out & 4095).view(rows, columns)


def _bank(gen):
    """Pieces for two experts, used in turn by all 256 in 1, 2 and 4 bits, and the head's side block. -> what the loader would hand over, and the six pairs of plain matrices"""
    d, byte = gen.device, lambda *s: torch.randint(0, 256, s, dtype=torch.uint8, device=gen.device, generator=gen)
    sizes, e = (393216, 786432, 786432), torch.arange(256)
    data = [byte(2, n) for n in sizes]
    where = torch.stack([sum(2 * n for n in sizes[:p]) + e % 2 * sizes[p] for p in range(3)], 1)
    level, kind = torch.tensor([1, 2, 4])[e % 3], (e % 6).to(d)
    tables = (torch.randn((2, 4, 4096), device=d, generator=gen) * 2000).clamp(-8000, 8000)
    tables[:, 3] *= .1
    tables = tables.round().to(torch.int16)
    factors = (torch.rand((2, 3, 1), device=d, generator=gen) + .5).expand(2, 3, 256).contiguous()
    rows, mul = torch.randint(0, 65536, (4608,), device=d, generator=gen), byte(4608)
    logs = torch.tensor([-7., 1e-5, -6.5, 1e-5], device=d)
    side = torch.zeros(3616768, dtype=torch.uint8, device=d)
    side[32:48], side[4096:69632], side[69632:75776] = logs.view(torch.uint8), tables.flatten().view(torch.uint8), factors.flatten().view(torch.uint8)
    u = rows.to(torch.uint16)
    side[77824:77824 + 512 * 4608] = torch.cat((u[:4096].repeat(256), u[4096:].repeat(256))).view(torch.uint8)
    side[77824 + 512 * 4608:] = torch.cat((mul[:4096].repeat(256), mul[4096:].repeat(256)))
    plain = {}
    for x in range(2):
        for i, (r, c, cut, a, b) in enumerate(((4096, 512, slice(None), 0, 4096), (512, 2048, slice(None), 4096, 4608))):
            w = []
            for p, bits in enumerate((1, 2, 2)):
                half = 4096 * 512 * bits // 8
                w.append(_windows((data[p][x][half:] if i else data[p][x][:half]).contiguous(), bits, r, c))
            t, m = tables[i].int(), mul[a:b].int()[:, None]
            for j, v in enumerate(((t[0][w[0]] + 32) >> 6, (t[1][w[1]] + 32) >> 6, (t[2][w[1]] * 128 + t[3][w[2]] * m + 4096) >> 13)):
                plain[x, j, i] = v.clamp(-127, 127).to(torch.int8), torch.exp(logs[2 * i] + logs[2 * i + 1] * rows[a:b]) * factors[i, j, 0]
    return dict(data=torch.cat([z.flatten() for z in data]), where=where, level=level, side=side), kind, plain


@torch.inference_mode()
def lora_errors(device):
    """{kernel group: relative error} of layers with a LoRA on every matrix"""
    gen, off, sizes = torch.Generator(device).manual_seed(6), dict(attention=0., feed_forward=0.), [200, 60, 45]
    clip = SimpleNamespace(sizes=sizes, T=sum(sizes))
    angle = torch.randn((clip.T, 48), device=device, generator=gen) * 3
    clip.rope = torch.cat((angle.sin(), angle.cos()), 1)
    for moe, mods in ((True, 1), (False, 3)):
        f, x = _layer(gen, moe, mods, lora=True), torch.randn((clip.T, WIDTH), device=device, generator=gen).bfloat16()
        off["attention"] = max(off["attention"], _off(model.attention(f, x.clone(), clip), _attention(f, x, clip)))
        want, got = _feed_forward(f, x, sizes), model.feed_forward(f, x, sizes)
        off["feed_forward"] = max([off["feed_forward"]] + [_off(a, b) for a, b in zip(got, want) if b is not None])
    return off


@torch.inference_mode()
def errors(device):
    """{kernel group: relative error}"""
    gen, off = torch.Generator(device).manual_seed(5), dict.fromkeys(LIMIT, 0.)
    normal = lambda *s: torch.randn(s, device=device, generator=gen)

    def saw(name, a, b):
        off[name] = max(off[name], _off(a, b))
    sizes = [200, 60, 45]
    clip = SimpleNamespace(sizes=sizes, T=sum(sizes))
    angle = normal(clip.T, 48) * 3
    clip.rope = torch.cat((angle.sin(), angle.cos()), 1)
    # mixing, in the order of a step
    s = normal(clip.T, STREAMS * WIDTH).bfloat16()
    mixers = [((normal(1, 24, STREAMS * WIDTH) / 150).contiguous(), normal(24)) for _ in range(4)]
    before = [None, None]
    for step, (use_last, use_next) in enumerate(((0, 1), (0, 1), (1, 1), (0, 1), (1, 0))):
        first, last = before if use_last else (before[0], None)
        nxt = mixers[step] if use_next else None
        want = _mix(s, last, nxt, first)
        x, post, res = k.mix(s, last, nxt, sizes, first)
        if use_last:
            saw("mixing", s, want[0])
        if use_next:
            for a, b in zip((x, post, res), want[1:]):
                saw("mixing", a, b)
            made = (normal(clip.T, WIDTH) * .5).bfloat16(), post, res
            before = [made, None] if step % 2 == 0 else [before[0], made]
        del want
    del s, mixers, before
    # the trunk: one layer with experts, one with a matrix each for video, sound and text
    for moe, mods in ((True, 1), (False, 3)):
        f, x = _layer(gen, moe, mods), normal(clip.T, WIDTH).bfloat16()
        want = _attention(f, x, clip)
        saw("attention", model.attention(f, x.clone(), clip), want)
        want, src = _feed_forward(f, x, sizes)
        ff, got = model.feed_forward(f, x, sizes)
        saw("feed_forward", ff, want)
        if moe:
            saw("feed_forward", got, src)
            q, scale = k.quant_blocks(got)
            saw("feed_forward", k.mm8(q, scale, *f.merge(), out=ff.clone(), bm=256), ff.float() + _turn(got.float()) @ f.merge.plain(0).T)
        del f, x, want, src, ff, got
    # routing and the experts of one head
    x = normal(clip.T, HEADS, 512).bfloat16()
    router, bias = (normal(HEADS * 256, 512) / 16).bfloat16(), normal(HEADS * 256) / 10
    tokens, weights, counts = k.route_all(x, router, bias, ROUTE_SCALE)
    p = torch.sigmoid(torch.einsum("thk,hek->the", x.float(), router.float().view(HEADS, 256, 512)))
    at = (p + bias.view(HEADS, 256)).topk(8, 2).indices
    want = torch.zeros_like(p).scatter_(2, at, p.gather(2, at))
    want *= ROUTE_SCALE / want.sum(2, keepdim=True)
    got, expert = torch.zeros_like(p), torch.arange(256, device=device)
    for h in range(HEADS):
        got[tokens[h], h, expert.repeat_interleave(counts[h].long(), output_size=clip.T * 8)] = weights[h]
    saw("routing", got, want)
    packed, kind, plain = _bank(gen)
    bank = experts.decode_planes(packed["data"], packed["where"], packed["level"], packed["side"])
    gate, down = experts.plain(bank)
    y, add, energy = _turn(x[:, 3].float()), torch.zeros((clip.T, 512), device=device), torch.zeros((3, 256), device=device)
    owner = torch.repeat_interleave(torch.arange(3, device=device), torch.tensor(sizes, device=device), output_size=clip.T)
    for c in range(6):
        (wg, sg), (wd, sd) = plain[c % 2, c % 3, 0], plain[c % 2, c % 3, 1]
        off["unpacking"] = max(off["unpacking"], float((gate[c::6] != wg).sum() + (down[c::6] != wd).sum()))
        out = _glu(y, wg.float() * sg[:, None]) @ (wd.float() * sd[:, None]).T
        mine = got[:, 3] * (kind == c)
        add += out * mine.sum(1, keepdim=True)
        energy.index_add_(0, owner, out.square().sum(1, keepdim=True) * mine.square())
    del gate, down
    found = experts.add_head(bank, x, 3, tokens[3], weights[3], counts[3], sizes)
    saw("experts", x[:, 3], add)
    saw("experts", found, energy)
    return off


def _place(device):
    """What a result holds for: card, driver, PyTorch and the files of the kernels."""
    try:
        with open("/proc/driver/nvidia/version") as f:
            driver = f.readline().strip()
    except OSError:                                                           # Windows and WSL
        driver = str(driver_version())
    code, here = hashlib.sha256(), os.path.dirname(os.path.abspath(__file__))
    for name in ("attn.cubin", "mix.cubin", "attn.sm86.cubin", "mix.sm86.cubin", "triton.zip", "triton.sm86.zip", "experts.py", "kernels.py", "cu.py", "model.py", "lora.py", "selftest.py"):
        with open(os.path.join(here, name), "rb") as f:
            code.update(f.read())
    return " | ".join((torch.cuda.get_device_name(device), driver, torch.__version__, code.hexdigest()[:16]))


_failed = {}                                                       # {with a LoRA or not: what was said}


@names_the_test
def check(device, file=None, say=lambda line: None, lora=False):
    """Says so loudly if a kernel is wrong on this card. file: where a good result is remembered. Call it before the model is loaded: it needs 2.5 GB of the card for a moment.
    -> seconds, or None if this card has passed before"""
    device, place = torch.device(device), None
    if file:
        place = _place(device)
        try:
            with open(file) as f:
                if json.load(f) == place:
                    return None
        except (OSError, ValueError):
            pass
    if lora in _failed:                                             # known since this ComfyUI started
        return not_tested(_failed[lora])
    say("Checking the kernels on this card. Only the first time, about half a minute.")
    start = time.time()
    with torch.cuda.device(device):
        off = lora_errors(device) if lora else errors(device)
        torch.cuda.empty_cache()
    bad = [f"{name.replace('_', ' ')} {off[name]:.3g}, allowed {limit:g}" for name, limit in LIMIT.items() if name in off and not off[name] <= limit]
    if bad:
        _failed[lora] = (f"The self-test failed: {torch.cuda.get_device_name(device)} computes different results than ours ({'; '.join(bad)}). The clip may be noise. Trying anyway. "
                         "Please report this line. What can help: undo any overclocking, install the newest NVIDIA driver, restart ComfyUI.")
        not_tested(_failed[lora])
        return time.time() - start
    if file:
        try:
            os.makedirs(os.path.dirname(file), exist_ok=True)
            with open(file + ".new", "w") as f:
                json.dump(place, f)
            os.replace(file + ".new", file)
        except OSError:
            pass                                                              # then it runs again next time
    return time.time() - start
