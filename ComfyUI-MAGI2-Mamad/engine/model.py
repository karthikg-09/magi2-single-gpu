"""The full MAGI-2 on one card, for one clip or several of the same size.

The experts are 96% of the model. The loader (loader.py) brings them from the SSD, one head after the other, once for all clips. Everything else,
the trunk, is there in 8 bits: on the card, or in RAM as far as it does not fit (trunk.py)."""
import torch
import torch.nn.functional as F

from . import experts, kernels as k
from .trunk import Shuttle, layer_keys, layer_sizes
from .layout import EXPERT_LAYERS, HEADS, LAYERS, ROUTE_SCALE, STREAMS, WIDTH, FPS, lengths, noise, rope, time_features, tokens

CHUNK = 8192


class Matrix:
    """An INT8 matrix with one scale per output row. Four layers have one matrix each for video, sound and text."""
    def __init__(self, file, key, rows, device):
        w, s = file.tensor(key + ".weight").to(device), file.tensor(key + ".weight_scale").to(device)
        self.mods = len(w) // rows
        self.parts = [(w[i * rows:(i + 1) * rows], s[i * rows:(i + 1) * rows]) for i in range(self.mods)]

    def __call__(self, kind=0):
        return self.parts[kind if self.mods > 1 else 0]


def pick(w, kind):
    return w[kind if len(w) > 1 else 0]


class Layer:
    """lora: what LoRAs add to this layer's matrices, see lora.py."""
    def __init__(self, file, i, device, lora=None):
        self.lora = lora or {}
        name = f"block.layers.{i}."
        get = lambda key, *shape: file.tensor(f"{name}{key}.weight").to(device).view(-1, *shape).contiguous()
        dense = lambda key, rows: Matrix(file, name + key, rows, device)
        self.i, self.moe = i, i in EXPERT_LAYERS
        self.norm, gate = get("attention.pre_norm", WIDTH), get("attention.linear_g", 64, WIDTH)
        self.gate = [(pick(gate, m) * pick(self.norm, m)).contiguous() for m in range(max(len(gate), len(self.norm)))]
        self.qkv, self.proj = dense("attention.linear_qkv", 10240), dense("attention.linear_proj", WIDTH)
        self.q_norm, self.k_norm = get("attention.q_norm", 128), get("attention.k_norm", 128)
        self.sinks = file.tensor(name + "attention.sinks").to(device)
        self.mixers = [(get(n + ".proj", 24, STREAMS * WIDTH), file.tensor(f"{name}{n}.bias").to(device).float().contiguous()) for n in ("mhc_attn", "mhc_mlp")]
        self.mlp_norm = get("mlp.pre_norm", WIDTH)
        if self.moe:
            self.split, self.merge = dense("mlp.split_linear", 8192), dense("mlp.merge_linear", WIDTH)
            self.ffn = [(dense("mlp.shared_gate_up_proj", 4096), dense("mlp.shared_down_proj", WIDTH)),
                        (dense("mlp.modality_gate_up_proj", 4096), dense("mlp.modality_down_proj", WIDTH))]
            self.router = get("mlp.moe_mlp.router", 256, 512).bfloat16().contiguous().view(4096, 512)
            self.bias = file.tensor(name + "mlp.moe_mlp.router.expert_bias").to(device).contiguous().view(-1)
        else:
            self.ffn = [(dense("mlp.gate_up_proj", 32768), dense("mlp.down_proj", WIDTH))]


def attention(layer, x, clip):
    """x [T, 6144] -> [T, 6144], in place."""
    T, sizes = len(x), clip.sizes
    g, start = torch.empty((T, 64), device=x.device), 0
    for kind, n in enumerate(sizes if len(layer.gate) > 1 else [T]):
        k.gates(x[start:start + n], layer.gate[kind], g[start:start + n])
        start += n
    xq, sx = k.quant_in(x, layer.norm, sizes)
    lora, lora_out = layer.lora.get("attention.linear_qkv"), layer.lora.get("attention.linear_proj")
    if layer.qkv.mods == 1 and layer.proj.mods == 1 and len(layer.q_norm) == 1:
        packed = k.qkv8(xq, sx, *layer.qkv(), layer.q_norm[0].contiguous(), layer.k_norm[0].contiguous(), clip.rope, lora=lora and (lora.down(x, sizes, layer.norm), lora.part()[1]))
        del xq, sx
        out = k.attend8(packed, layer.sinks, T, g)
        del packed
        more = lora_out and lora_out.down(out, sizes)
        xq, sx = k.quant_blocks(out)
        del out
        k.mm8(xq, sx, *layer.proj(), dst=x, bm=256)
        return lora_out.up(more, x, sizes) if lora_out else x
    more = lora and lora.down(x, sizes, layer.norm)
    q, key, v = x.new_empty((64, T, 128)), x.new_empty((8, T, 128)), x.new_empty((8, T, 128))
    start = 0
    for kind, n in enumerate([T] if layer.qkv.mods == 1 else sizes):
        if n:
            sl = slice(start, start + n)
            raw = k.mm8(xq[sl], sx[sl], *layer.qkv(kind))
            if lora:
                lora.up(more[sl], raw, sizes if layer.qkv.mods == 1 else [n if j == kind else 0 for j in range(3)])
            k.norm_rope(raw, 0, 64, pick(layer.q_norm, kind), clip.rope, q, start)
            k.norm_rope(raw, 8192, 8, pick(layer.k_norm, kind), clip.rope, key, start)
            v[:, sl] = raw[:, 9216:].view(-1, 8, 128).transpose(0, 1)
            del raw
        start += n
    del xq, sx, more
    out = k.attention8(q, key, v, layer.sinks, g)
    del q, key, v
    more = lora_out and lora_out.down(out, sizes)
    xq, sx = k.quant_blocks(out)
    del out
    start = 0
    for kind, n in enumerate([T] if layer.proj.mods == 1 else sizes):
        if n:
            k.mm8(xq[start:start + n], sx[start:start + n], *layer.proj(kind), dst=x[start:start + n], bm=256)
        start += n
    return lora_out.up(more, x, sizes) if lora_out else x


def gated_up(xq, sx, w, sw, part=None, kind=0, x=None, norm=None, keep=None):
    """k.gated_up for tokens of one kind, with a LoRA on this matrix (part) or on the next one (keep). Returns its result, and A(x) of the next one."""
    if part is None and keep is None:
        return k.gated_up(xq, sx, w, sw), None
    a, b = part.part(kind) if part else (None, None)
    return k.gated_up_lora(xq, sx, w, sw, part and (k.lora_in(x, a, norm[kind if len(norm) > 1 else 0]), b), keep and keep.part(kind)[0])


def feed_forward(layer, x, sizes):
    """x [T, 6144] -> the feed-forward result [T, 6144] and, in layers with experts, their input [T, 8192]."""
    xq, sx = k.quant_in(x, layer.mlp_norm, sizes)
    ff, start = torch.empty_like(x), 0
    (up, down), extra = layer.ffn[0], layer.ffn[1] if layer.moe else None
    names = ("mlp.shared_gate_up_proj", "mlp.shared_down_proj", "mlp.modality_gate_up_proj", "mlp.modality_down_proj") if extra else ("mlp.gate_up_proj", "mlp.down_proj")
    lora = [layer.lora.get(name) for name in names]
    for kind, n in enumerate(sizes):
        if n:
            sl, only = slice(start, start + n), [n if j == kind else 0 for j in range(3)]
            a, after = gated_up(xq[sl], sx[sl], *up(kind), lora[0], kind, x[sl], layer.mlp_norm, lora[1])
            if extra:
                b, after_b = gated_up(xq[sl], sx[sl], *extra[0](kind), lora[2], kind, x[sl], layer.mlp_norm, lora[3])
                k.down(a, *down(kind), b, *extra[1](kind), out=ff[sl])
                if lora[3]:
                    lora[3].up(after_b, ff[sl], only)
            else:
                k.down(a, *down(kind), out=ff[sl])
            if lora[1]:
                lora[1].up(after, ff[sl], only)
        start += n
    if not layer.moe:
        return ff, None
    src, lora = k.mm8(xq, sx, *layer.split(), bm=256), layer.lora.get("mlp.split_linear")
    return ff, lora.up(lora.down(x, sizes, layer.mlp_norm), src, sizes) if lora else src


def turn(clip, level):
    """Before a step: which LoRAs have started at this noise level. level: one number, or one per token."""
    some = getattr(clip, "stages", None)
    if some:
        level = float(level.max() if torch.is_tensor(level) else level)
        clip.loras = [loras for i, (at, loras) in enumerate(some) if not i or level <= at][-1]


class Clip:
    """One clip: its tokens, positions, text, references and first noise. Reference pictures and videos stand behind the video, reference
    sounds behind the sound: every kind stays together, as the layers want it."""
    sparse = None                                                    # what the attention node chose, sparse.Sparse
    loras = None                                                     # {layer: {part: Lora}} of this clip alone, instead of the model's: together.py
    stages = None                                                    # [(noise level, LoRAs)] if they change on the way: when.timed()

    def __init__(self, model, text, width, height, seconds, seed, fps=FPS, start=None, refs=None, frames=None, sound=None):
        """frames: given latent frames, {number: [48, 1, h, w]}. sound: the given beginning of the sound, [up to A, 64]."""
        t, a = lengths(seconds, fps)
        self.grid = t, height // 16, width // 16
        self.V, self.A = t * self.grid[1] * self.grid[2], a
        self.refs = [torch.cat(rows) if rows else None for rows in (([tokens(x) for x in (*refs.images, *refs.videos)], refs.audios) if refs else ([], []))]
        more = [0 if rows is None else len(rows) for rows in self.refs]
        self.S = self.V + more[0]                                  # where the sound begins
        self.sizes = [self.S, a + more[1], len(text)]
        self.T = sum(self.sizes)
        self.rope = rope(self.grid, a, len(text), model.device, fps, refs)
        self.text = model.project(text)
        if start is None:
            self.video, self.audio = noise((48, *self.grid), seed, "base_video", model.device), noise((a, 64), seed, "base_audio", model.device)
        else:
            self.video, self.audio = (x.detach().to(model.device, torch.float32, copy=True) for x in start)
            if tuple(self.video.shape) != (48, *self.grid) or tuple(self.audio.shape) != (a, 64):
                raise ValueError(f"The noise must have the shapes {(48, *self.grid)} and {(a, 64)}, not {tuple(self.video.shape)} and {tuple(self.audio.shape)}.")
        self.frames, self.sound = frames or {}, sound


class Model:
    look = staticmethod(lambda layer: None)                         # with several clips: called after each one's part of a layer, before the next one takes memory

    def __init__(self, file, device="cuda", check=lambda: None, trunk=None, loras=None):
        """trunk: the layers that wait in RAM, see trunk.py. All others stay on the card. loras: {layer: {part: Lora}}, always on the card."""
        self.loras = loras or {}
        self.device, self.text, self.energy, away = torch.device(device), {}, {}, trunk.away if trunk else []
        keys, rest = layer_keys(file)
        sizes, file = layer_sizes(file), file.load(self.device, check, keys=rest + [key for i in range(LAYERS) if i not in away for key in keys[i]])
        f = lambda key: file.tensor(key).to(device)
        self.embed = {n: (f(f"pre_adapter.{n}_embedder.weight"), f(f"pre_adapter.{n}_embedder.bias")) for n in ("video", "audio", "text")}
        self.final = [f(f"post_adapter.final_linear_{n}.weight") for n in ("video", "audio")]
        self.layers = {i: Layer(file, i, device, self.loras.get(i)) for i in range(LAYERS) if i not in away}
        self.shuttle = Shuttle(trunk, sizes, self.device) if away else None

    def leave(self):
        """Gives the card back for a while. back() loads everything again."""
        self.embed, self.final, self.layers, self.shuttle, self.energy = {}, [], {}, None, {}                # the LoRAs stay: they are small

    def back(self, file, check, trunk):
        texts = self.known
        self.__init__(file, self.device, check, trunk, self.loras)
        self.project(*texts)

    def project(self, *texts):
        """The text in the width of the model. Its matrix (0.5 GB) goes after the first call: give the texts of all clips together."""
        if "text" in self.embed:
            matrix, self.known = self.embed.pop("text"), texts
            self.text = {id(t): F.linear(t.to(self.device).float(), *matrix).bfloat16() for t in texts}
        return self.text[id(texts[0])]

    parts = None                                                    # parts.Parts for clips that are computed in pieces

    def layer(self, i):
        return self.layers.get(i) or Layer(self.shuttle.get(i), i, self.device, self.loras.get(i))

    def layer_done(self, i):
        if i not in self.layers:
            self.shuttle.done(i)

    def note(self, plan, layer, head, found):
        """What each expert added in this step to each clip, for video, sound and text: the next step's plan follows it. All clips count the same."""
        self.energy[head] = found[0] if len(found) == 1 else sum(e / e.sum(-1, keepdim=True).clamp_min(1) for e in found)
        if len(self.energy) == HEADS:
            plan.saw(layer - 2, torch.stack([self.energy.pop(h) for h in range(HEADS)]))

    def embed_state(self, c, video, audio, tv, ta):
        """The four residual streams [T, 4 * 6144] at the start of a step. tv, ta: the noise levels, one number or one per token.
        References are clean, at time 0, in every step."""
        if c.sparse:
            c.sparse.begin(tv)
        s = torch.empty((c.T, STREAMS * WIDTH), device=self.device, dtype=torch.bfloat16)
        for name, rows, more, first in (("video", tokens(video), c.refs[0], 0), ("audio", audio, c.refs[1], c.S)):
            rows = (rows if more is None else torch.cat((rows, more))).float()
            for p in range(0, len(rows), CHUNK):
                part = rows[p:p + CHUNK]
                s[first + p:first + p + len(part)] = F.linear(part, *self.embed[name]).bfloat16()
        s[c.T - len(c.text):] = c.text
        times = torch.zeros(c.T, device=self.device)
        times[:c.V], times[c.S:c.S + c.A] = tv, ta
        s[:, :64] = time_features(64, times).bfloat16()
        return s

    def step(self, clips, states, tv, ta, plan, loader, tick):
        """One pass over the whole model: the velocities of video and sound of every clip. The clips take turns in every layer and share
        each head of experts. `tick` runs after every layer and may raise. tv, ta: the noise levels of video and sound, or lists with those of
        every clip. A plan with split() and note() gives every clip bits of its own."""
        each = lambda t: t if isinstance(t, list) else [t] * len(clips)
        for c, t in zip(clips, each(tv)):
            turn(c, t)
        if self.parts:
            return self.parts.step(self, clips, states, tv, ta, plan, loader, tick)
        streams = [self.embed_state(c, *state, *t) for c, state, *t in zip(clips, states, each(tv), each(ta))]
        split, note = getattr(plan, "split", None), getattr(plan, "note", None)
        done = [None] * len(clips)                                  # per clip, results of the last two branches with their mixing weights, not
        #                                                             yet in its streams: both are added together, so those are written once a layer
        for i in range(LAYERS):
            layer = self.layer(i)
            shared, waiting = layer.lora, []
            own = [shared if getattr(c, "loras", None) is None else c.loras.get(i, {}) for c in clips]
            for j, c in enumerate(clips):
                layer.lora = own[j]
                s, last = streams[j], done[j] or (None, None)
                done[j] = None
                x, post, res = k.mix(s, last[1], layer.mixers[0], c.sizes, last[0])
                del last
                c.sparse(layer, x, c, attention) if c.sparse else attention(layer, x, c)
                first = x, post, res
                x, post, res = k.mix(s, None, layer.mixers[1], c.sizes, first)
                ff, src = feed_forward(layer, x, c.sizes)
                del x
                if layer.moe:
                    src = src.view(-1, HEADS, 512).contiguous()      # every head's rows are replaced by its result
                    waiting.append((src, *k.route_all(src, layer.router, layer.bias, ROUTE_SCALE)))
                    done[j] = first, (ff, post, res)
                else:
                    k.mix(s, (ff, post, res), first=first)
                del ff, post, res, first, src
                self.look(i)
            if layer.moe:
                for h in range(HEADS):
                    bank = loader.get((layer.i, h))
                    changed, found = [o["experts"] if "experts" in o and h in o["experts"].heads else None for o in own], [None] * len(clips)
                    for level, some in split(layer.i - 2, h, bank["level"]) if split and "decode" not in bank else [(bank["level"], range(len(clips)))]:
                        weights = bank["decode"]() if "decode" in bank else experts.decode_planes(bank["data"], bank["where"], level, bank["side"])
                        before = {j: waiting[j][0][:, h].clone() for j in some if changed[j]}
                        for j in some:
                            src, tok, w, counts = waiting[j]
                            found[j] = experts.add_head(weights, src, h, tok[h], w[h], counts[h], clips[j].sizes)                     # in place
                        for j, x in before.items():
                            src, tok, w, counts = waiting[j]
                            changed[j].add(weights, x, h, tok[h], w[h], counts[h], src[:, h])
                        weights = src = tok = w = counts = before = x = None                    # else .5 GB would stay on the card through the next layer
                    note(layer.i - 2, h, found) if note else self.note(plan, layer.i, h, found)
                    loader.release()
                    del bank
                for j, c in enumerate(clips):
                    lora = own[j].get("mlp.merge_linear")
                    if lora:
                        lora.up(lora.down(waiting[j][0].flatten(1), c.sizes), done[j][1][0], c.sizes)
                    q, scale = k.quant_blocks(waiting[j][0].flatten(1))
                    waiting[j] = None
                    k.mm8(q, scale, *layer.merge(), out=done[j][1][0], bm=256)
                    del q, scale
                    self.look(i)
            layer.lora = shared
            del layer
            self.layer_done(i)
            tick()
        return [self.velocities(c, s) for c, s in zip(clips, streams)]

    def velocities(self, c, s):
        out = []
        for w, first, n in ((self.final[0], 0, c.V), (self.final[1], c.S, c.A)):
            parts = []
            for p in range(first, first + n, CHUNK):
                t = s[p:min(first + n, p + CHUNK)].float()
                parts.append(F.linear(t * torch.rsqrt(t.pow(2).mean(-1, keepdim=True) + 1e-6), w))
            out.append(torch.cat(parts))
        return out[0].reshape(*c.grid, -1).permute(3, 0, 1, 2), out[1]
