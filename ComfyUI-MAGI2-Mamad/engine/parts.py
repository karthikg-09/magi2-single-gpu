"""One step of the model for clips that do not fit on the card at once: the tokens go through every layer in pieces.

As in Model.step, with the same kernels in the same order, so the clip has the same bits. What is large at once there is small here: every piece has its
own tensors, which go as soon as they are used, and the experts' inputs wait in 8 bits. The residual streams, 49 KB per token and by far the largest
part, can wait in locked RAM: a piece of them comes to the card before its attention and before its experts, and goes back changed.
If the card's memory runs out, the streams of one more piece go to RAM and only the work of the current piece is done again."""
import time
import traceback

import torch
import torch.nn.functional as F

from . import experts, kernels as k
from .layout import HEADS, LAYERS, ROUTE_SCALE, STREAMS, WIDTH, time_features, tokens

CHUNK = 8192                                                        # as in model.py: 32-bit products may depend on how many rows they have
LEAVE = 1.5                                                         # GB of RAM that stay free when more of a clip has to wait there
TILE = 128                                                          # keys in one tile of the attention kernels
ROW = 2 * STREAMS * WIDTH                                           # bytes of one token's streams


class Piece:
    """Tokens a to b of clip number j, and what the layer has made of them so far."""
    def __init__(self, j, clip, a, b):
        self.j, self.a, self.b, self.n, start, self.sizes = j, a, b, b - a, 0, []
        for n in clip.sizes:
            self.sizes.append(max(0, min(b, start + n) - max(a, start)))
            start += n
        self.s = self.room = self.last = None


class Parts:
    """piece: tokens computed at once, a multiple of 128. waiting: tokens, from the end of the clip, whose streams wait in RAM. Lives as long as a clip."""
    trouble = staticmethod(lambda layer, tries: None)               # only for tests: may raise torch.cuda.OutOfMemoryError before any part of the work
    layer = -1                                                      # the layer at work, -1 at both ends of a step

    def __init__(self, piece, waiting=0, device="cuda", memory=None):
        if piece < TILE or piece % TILE:
            raise ValueError(f"piece must be a multiple of {TILE}, not {piece}.")
        self.piece, self.waiting, self.device, self.pieces, self.moved = piece, waiting, torch.device(device), None, []
        self.memory, self.rooms, self.free, self.shapes = memory, [], [], None                         # memory(bytes): locked RAM
        self.copied = self.copy_seconds = self.repeated = 0

    # ---- where the streams are

    def cut(self, clips):
        """The pieces of every clip. RAM that was locked in an earlier step is used again."""
        if self.pieces is None or self.shapes != [tuple(c.sizes) for c in clips]:
            self.shapes, self.free = [tuple(c.sizes) for c in clips], list(self.rooms)
            self.pieces, left = [[Piece(j, c, a, min(a + self.piece, c.T)) for a in range(0, c.T, self.piece)] for j, c in enumerate(clips)], self.waiting
            for p in reversed([p for some in self.pieces for p in some]):
                if left > 0:
                    self.lock(p)
                    left -= self.piece
        for p in (p for some in self.pieces for p in some):
            p.s = p.last = None
        return self.pieces

    def lock(self, p):
        if self.memory is None:
            from .loader import Memory
            self.memory = lambda size: Memory(size, self.device)
        room = min((room for room in self.free if room.size >= p.n * ROW), key=lambda room: room.size, default=None)
        if room is None:
            room = self.memory(p.n * ROW)
            self.rooms.append(room)
        else:
            self.free.remove(room)
        p.room = room.data[:p.n * ROW].view(torch.bfloat16).view(p.n, STREAMS * WIDTH)

    @property
    def ram_bytes(self):
        return sum(room.size for room in self.rooms)

    @staticmethod
    def ram():
        from .settings import free_ram_gb
        return free_ram_gb()

    def close(self):
        """Gives the RAM back."""
        for p in (p for some in self.pieces or [] for p in some):
            p.s = p.room = p.last = None
        for room in self.rooms:
            room.close()
        self.rooms, self.free, self.pieces = [], [], None

    def copy(self, to, source):
        """On the card's own queue, so nothing overtakes it. The time is read at the end of the step."""
        start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2)) if self.device.type == "cuda" else (None, None)
        if start:
            start.record()
        to.copy_(source, non_blocking=True)
        if end:
            end.record()
            self.moved.append((start, end))
        self.copied += to.nbytes

    def load(self, p):
        if p.room is None:
            return p.s
        s = torch.empty((p.n, STREAMS * WIDTH), dtype=torch.bfloat16, device=self.device)
        self.copy(s, p.room)
        return s

    def store(self, p, s):
        if p.room is None:
            p.s = s
        else:
            self.copy(p.room, s)

    def timed(self):
        """Seconds of the step that went into copies."""
        self.copy_seconds = sum(a.elapsed_time(b) for a, b in self.moved) / 1e3 if self.moved else 0.
        self.moved = []

    def safe(self, work, here=None):
        """work(), again if the card's memory runs out: first after the pool gave back what it holds, then with the streams of one more piece in RAM.
        work must leave everything as it was until its last allocation is made."""
        tries = 0
        while True:
            try:
                self.trouble(self.layer, tries)
                return work()
            except torch.cuda.OutOfMemoryError as e:
                traceback.clear_frames(e.__traceback__)
                error = e.with_traceback(None)
            if tries:
                p = next((p for some in reversed(self.pieces) for p in reversed(some) if p.s is not None and p is not here), None)
                if p is not None and not self.free and self.ram() < p.n * ROW / 1e9 + LEAVE:
                    p = None                                            # the system would close the program: better slower, or a message
                if p is None:
                    try:
                        raise error
                    finally:
                        del error                                       # else it would keep itself, and all that this step holds on the card
                self.lock(p)
                self.copy(p.room, p.s)
                p.s = None
                self.waiting += self.piece
            tries, self.repeated = tries + 1, self.repeated + 1
            if self.device.type == "cuda":
                torch.cuda.synchronize()                                # the pool can only give back what the card has finished with
            torch.cuda.empty_cache()

    # ---- the ends of the step

    def embed(self, model, c, pieces, video, audio, tv, ta):
        """Model.embed_state, piece by piece."""
        if c.sparse:
            c.sparse.begin(tv)
        times = torch.zeros(c.T, device=self.device)
        times[:c.V], times[c.S:c.S + c.A] = tv, ta
        def make(p):
            s = torch.empty((p.n, STREAMS * WIDTH), device=self.device, dtype=torch.bfloat16)
            for name, rows, more, first in (("video", tokens(video), c.refs[0], 0), ("audio", audio, c.refs[1], c.S)):
                count = len(rows) + (0 if more is None else len(more))
                a, b = max(p.a - first, 0), min(p.b - first, count)
                if a < b:
                    rows = (rows if more is None else torch.cat((rows, more))).float()
                    for q in range(a // CHUNK * CHUNK, b, CHUNK):          # the same products as for the whole clip
                        i, j = max(q, a), min(q + CHUNK, b)
                        s[first + i - p.a:first + j - p.a] = F.linear(rows[q:q + CHUNK], *model.embed[name]).bfloat16()[i - q:j - q]
            first = c.T - len(c.text)
            if p.b > first:
                a = max(p.a, first)
                s[a - p.a:] = c.text[a - first:p.b - first]
            s[:, :64] = time_features(64, times[p.a:p.b]).bfloat16()
            return s

        for p in pieces:
            self.store(p, self.safe(lambda: make(p), p))

    def velocities(self, model, c, pieces):
        """Model.velocities, piece by piece."""
        spans = [(w, q, min(first + n, q + CHUNK)) for w, first, n in ((model.final[0], 0, c.V), (model.final[1], c.S, c.A)) for q in range(first, first + n, CHUNK)]
        parts, open_ = [], {}
        def make(w, a, b):
            t = torch.empty((b - a, STREAMS * WIDTH), device=self.device)
            for p, s in open_.items():
                t[max(p.a, a) - a:min(p.b, b) - a] = s[max(a - p.a, 0):min(p.b, b) - p.a]
            for rows in t.split(1024):                              # in place and in small parts: a third of the memory
                rows.mul_(torch.rsqrt(rows.pow(2).mean(-1, keepdim=True) + 1e-6))
            return F.linear(t, w)

        for w, a, b in spans:
            for p in pieces:
                if p.a < b and a < p.b and p not in open_:
                    open_[p] = self.safe(lambda: self.load(p), p)
            for p in [p for p in open_ if p.b <= a]:
                del open_[p]
            parts.append(self.safe(lambda: make(w, a, b)))
        n = -(-c.V // CHUNK)
        return torch.cat(parts[:n]).reshape(*c.grid, -1).permute(3, 0, 1, 2), torch.cat(parts[n:])

    # ---- one layer

    def step(self, model, clips, states, tv, ta, plan, loader, tick):
        each = lambda t: t if isinstance(t, list) else [t] * len(clips)
        cut, self.look = self.cut(clips), lambda: model.look(max(self.layer, 0))      # keeps a part of the card free: after every piece, because each lets the pool grow
        for c, some, state, *t in zip(clips, cut, states, each(tv), each(ta)):
            self.embed(model, c, some, *state, *t)
        for i in range(LAYERS):
            self.layer, layer = i, model.layer(i)
            shared = layer.lora
            for c, some in zip(clips, cut):
                if getattr(c, "loras", None) is not None:               # all clips of a pass have the same
                    layer.lora = c.loras.get(i, {})
                attention(self, layer, c, some)
                if c.sparse and i == LAYERS - 1:
                    c.sparse.report(c.sparse.first <= c.sparse.step <= c.sparse.choice.last)
            if layer.moe:
                self.experts(model, layer, clips, [p for some in cut for p in some], plan, loader)
            layer.lora = shared
            del layer
            model.layer_done(i)
            tick()
        self.layer = -1
        out = [self.velocities(model, c, some) for c, some in zip(clips, cut)]
        for p in (p for some in cut for p in some):
            p.s = p.last = None
        if self.moved:
            torch.cuda.synchronize()
        self.timed()
        return out

    def experts(self, model, layer, clips, pieces, plan, loader):
        split, note = getattr(plan, "split", None), getattr(plan, "note", None)
        for h in range(HEADS):
            bank = loader.get((layer.i, h))
            found = [None] * len(clips)
            for level, some in split(layer.i - 2, h, bank["level"]) if split and "decode" not in bank else [(bank["level"], range(len(clips)))]:
                weights = self.safe(lambda: bank["decode"]() if "decode" in bank else experts.decode_planes(bank["data"], bank["where"], level, bank["side"]))
                for j in some:
                    calls = []
                    for p in (p for p in pieces if p.j == j):
                        calls.append(self.safe(lambda: head(layer, weights, p, h), p))
                        self.look()
                    found[j] = energies([p for p in pieces if p.j == j], calls, h, clips[j].sizes)
                    del calls
                weights = None
            note(layer.i - 2, h, found) if note else model.note(plan, layer.i, h, found)
            loader.release()
            del bank
        for p in pieces:
            p.last = self.safe(lambda: finish(layer, p.hidden, p.sizes, p), p), p.post, p.res
            p.hidden = p.results = p.tok = p.w = p.counts = p.post = p.res = p.raw = p.after = None
            self.look()


def attention(parts, layer, c, pieces, may=True):
    """The streams get what the last layer's experts gave and this layer's attention. Leaves in every piece the input of its experts, and what its
    feed-forward part has made so far; in a layer without experts that is finished. may: whether it can be Mamad-Attn."""
    T, n, d = c.T, k.cdiv(c.T, TILE), parts.device
    lora, lora_out = layer.lora.get("attention.linear_qkv"), layer.lora.get("attention.linear_proj")
    plain = layer.qkv.mods == 1 and layer.proj.mods == 1 and len(layer.q_norm) == 1
    norms = (layer.q_norm[0].contiguous(), layer.k_norm[0].contiguous()) if plain else None
    chosen = may and plain and by_choice(layer, c)                     # Mamad-Attn: queries, keys and values of the whole clip first, then all of it at once
    if may and plain and c.sparse and c.sparse.broken and c.sparse.first <= c.sparse.step <= c.sparse.choice.last and layer.i not in c.sparse.choice.full_layers:
        c.sparse.failed += 1                                            # for the report's line of this step
    v = parts.safe(lambda: torch.empty((8, T, 128), dtype=torch.bfloat16, device=d))
    if chosen:
        whole = parts.safe(lambda: [torch.empty((64, n * TILE, 128), dtype=torch.int8, device=d), torch.empty((64, n * TILE), device=d)])
        key, sk = parts.safe(lambda: torch.empty_like(v)), None
    elif plain:
        key, sk = parts.safe(lambda: (torch.empty((8, n, TILE, 128), dtype=torch.int8, device=d), torch.empty((8, n), device=d)))
    else:
        key, sk = parts.safe(lambda: torch.empty_like(v)), None

    def more(p):
        return lora and (p.more, lora.part()[1])

    def products(p):
        """Queries, keys and values in 16 bits, for the layers with a matrix per kind or a LoRA."""
        start = 0
        for kind, m in enumerate([p.n] if layer.qkv.mods == 1 else p.sizes):
            if m:
                sl = slice(start, start + m)
                raw = k.mm8(p.xq[sl], p.sx[sl], *layer.qkv(kind))
                if lora:
                    lora.up(p.more[sl], raw, p.sizes if layer.qkv.mods == 1 else [m if j == kind else 0 for j in range(3)])
                yield kind, sl, raw
            start += m

    for p in pieces:
        def begin():
            s = parts.load(p)
            x, post, res = k.mix(s, p.last, layer.mixers[0], p.sizes)
            p.last, p.post, p.res = None, post, res                         # the streams have it now
            parts.store(p, s)
            return x
        x = parts.safe(begin, p)

        def quantise():
            p.g, start = torch.empty((p.n, 64), device=d), 0
            for kind, m in enumerate(p.sizes if len(layer.gate) > 1 else [p.n]):
                k.gates(x[start:start + m], layer.gate[kind], p.g[start:start + m])
                start += m
            p.xq, p.sx = k.quant_in(x, layer.norm, p.sizes)
            p.more = lora and lora.down(x, p.sizes, layer.norm)
        parts.safe(quantise, p)
        del x

        def keys():
            if chosen:
                (w, sw), low = layer.qkv(), more(p)
                q, sq = k.queries8(p.xq, p.sx, w, sw, norms[0], c.rope[p.a:p.b], low)
                whole[0][:, p.a:p.a + q.shape[1]], whole[1][:, p.a:p.a + q.shape[1]] = q, sq
                del q, sq
                raw = k.mm8(p.xq, p.sx, w[8192:9216], sw[8192:9216])
                k.norm_rope(k.lora_out(low[0], low[1][8192:9216], raw) if low else raw, 0, 8, norms[1], c.rope, key, p.a)
                v[:, p.a:p.b] = k.values16(p.xq, p.sx, w, sw, low).view(p.n, 8, 128).transpose(0, 1)
            elif plain:
                a, m = p.a // TILE, k.cdiv(p.n, TILE)
                key[:, a:a + m], sk[:, a:a + m] = k.keys8(p.xq, p.sx, *layer.qkv(), norms[1], c.rope[p.a:p.b], more(p))
                v[:, p.a:p.b] = k.values16(p.xq, p.sx, *layer.qkv(), more(p)).view(p.n, 8, 128).transpose(0, 1)
            else:
                for kind, sl, raw in products(p):
                    k.norm_rope(raw, 8192, 8, layer.k_norm[kind if len(layer.k_norm) > 1 else 0], c.rope, key, p.a + sl.start)
                    v[:, p.a + sl.start:p.a + sl.stop] = raw[:, 9216:].view(-1, 8, 128).transpose(0, 1)
        parts.safe(keys, p)
        if chosen:
            p.xq = p.sx = p.more = None
        parts.look()

    if chosen:
        whole += [key, v]
        key = v = sv = result = None
        try:
            result = chosen_pairs(parts, layer, c, whole, pieces, lora_out)
        except Exception as e:                                          # no room, a kernel's error or a wrong result
            traceback.clear_frames(e.__traceback__)                     # they hold the tables
            c.sparse.missed(layer, e)
        if result is None:
            whole.clear()
            torch.cuda.empty_cache()
            for p in pieces:
                p.g = p.xq = p.sx = p.more = None
            return attention(parts, layer, c, pieces, False)            # the streams have the last branch already (p.last is None), so the input comes out of them once more
    elif not plain:
        key, sk = parts.safe(lambda: k.pack(key, False))
    if not chosen:
        v, sv = parts.safe(lambda: k.pack(v, True))

    for p in pieces:
        def attend():
            if chosen:
                x8, s8, low = result
                return output(x8[p.a:p.b], s8[p.a:p.b], None if low is None else low[p.a:p.b])
            if plain:
                q = k.queries8(p.xq, p.sx, *layer.qkv(), norms[0], c.rope[p.a:p.b], more(p))
            else:
                q = torch.empty((64, p.n, 128), dtype=torch.bfloat16, device=d)
                for kind, sl, raw in products(p):
                    k.norm_rope(raw, 0, 64, layer.q_norm[kind if len(layer.q_norm) > 1 else 0], c.rope[p.a:p.b], q, sl.start)
                    del raw
                q = k.quantise(q, 0)
            out = k.attend_part(*q, key, sk, v, sv, layer.sinks, T, p.g)
            del q
            return output(*k.quant_blocks(out), lora_out and lora_out.down(out, p.sizes))

        def output(xq, sx, low):
            start = 0
            x = torch.empty((p.n, WIDTH), dtype=torch.bfloat16, device=d)
            for kind, m in enumerate([p.n] if layer.proj.mods == 1 else p.sizes):
                if m:
                    k.mm8(xq[start:start + m], sx[start:start + m], *layer.proj(kind), dst=x[start:start + m], bm=256)
                start += m
            return lora_out.up(low, x, p.sizes) if lora_out else x
        x = parts.safe(attend, p)
        p.xq = p.sx = p.g = p.more = None

        def between():
            s = parts.load(p)
            y, post, res = k.mix(s, (x, p.post, p.res), layer.mixers[1], p.sizes)
            p.post, p.res = post, res
            if layer.moe:
                parts.store(p, s)
            return y, s
        x, s = parts.safe(between, p)
        if layer.moe:
            del s
            hidden, src = parts.safe(lambda: feed_forward(layer, x, p.sizes), p)
            del x

            def route():
                y = src.view(-1, HEADS, 512).contiguous()
                p.tok, p.w, p.counts = k.route_all(y, layer.router, layer.bias, ROUTE_SCALE)
                extra = layer.lora.get("experts")
                p.raw = {h: y[:, h].clone() for h in extra.heads} if extra else {}
                p.inputs = [[experts.quantise(y[:, h]) for h in range(first, first + 4)] for first in range(0, HEADS, 4)]
            parts.safe(route, p)
            p.hidden, p.results, p.now, p.after = hidden, [], None, None
            del hidden, src
        else:
            ff = parts.safe(lambda: finish(layer, feed_forward(layer, x, p.sizes)[0], p.sizes), p)
            k.mix(s, (ff, p.post, p.res))
            parts.store(p, s)
            p.post = p.res = None
            del x, s, ff
        parts.look()


def by_choice(layer, c):
    """Whether this layer gets Mamad-Attn now."""
    s = c.sparse
    if not s or s.choice.method != "mamad" or s.plain or s.broken or not s.first <= s.step <= s.choice.last or layer.i in s.choice.full_layers:
        return False
    from . import mamad
    return mamad.fits(layer, c)


def chosen_pairs(parts, layer, c, whole, pieces, lora_out):
    """mamad.branch() from the queries and their scales, keys and values that the pieces have made. whole: a list with them, emptied here.
    -> the result in 8 bits [T, 8192] with its scales, as k.quant_blocks() gives it, and what the LoRA of the output matrix takes from it."""
    from types import SimpleNamespace

    from . import mamad as M
    from . import mamad_check as check
    s, T, V, d = c.sparse, c.T, c.V // TILE * TILE, parts.device
    # What a layer keeps for its next step (1.6 MB) waits in RAM. On the card it would lie between the large tensors, and ComfyUI's pool (cudaMallocAsync) could
    # neither give those places back nor join them: in a clip of 30 s more and more layers found no room, from step 5 on
    kept, want, rows, made = _moved(s.kept.get(layer.i, SimpleNamespace()), d), None, None, []
    if not hasattr(kept, "size"):
        kept.size = parts.safe(lambda: M.value_matrix(*layer.proj()))
    gate = parts.safe(lambda: torch.cat([p.g for p in pieces]))
    for p in pieces:
        p.g = None
    if s.error is None:                                                 # once per clip, like mamad_check.check()
        try:
            rows = check.rows_of(c.V, d)
            want = check.exact_rows(*whole, layer.sinks, gate, rows)
        except torch.cuda.OutOfMemoryError as e:
            traceback.clear_frames(e.__traceback__)
            s.error = -1.
            s.say("Mamad-Attn was not checked on this card: no room for it.")
    v, key = whole.pop(), whole.pop()
    packed = [*whole, *parts.safe(lambda: M.pack_keys(key, layer.k_norm[0]))]
    whole.clear()
    del key
    packed += parts.safe(lambda: (*M.pack_values(v), M.value_sizes(v, kept.size, V, k.cdiv(T, TILE))))
    del v

    def shrink(out):
        x8, s8, low = torch.empty((T, 8192), dtype=torch.int8, device=d), torch.empty((T, 8), device=d), None
        for i in range(0, T, CHUNK):
            j = min(T, i + CHUNK)
            x8[i:j], s8[i:j] = k.quant_blocks(out[i:j])
            if lora_out:
                a = lora_out.down(out[i:j], [j - i, 0, 0])
                low = torch.empty((T, a.shape[1]), dtype=a.dtype, device=d) if low is None else low
                low[i:j] = a
        return x8, s8, low

    def take(out):
        if want is not None:
            check.judge(layer, c, want, out[rows])
        made.extend(parts.safe(lambda: shrink(out)))

    read, chosen = M.shares(s.level, layer.i, M.table(s, c.V))
    parts.look()
    share = M.run_ranges(parts.safe, packed, layer.sinks, T, V, gate, read, chosen, kept, s.level, take)
    s.kept[layer.i] = _moved(kept, "cpu")
    s.shares.append(((V * (share.mean() * V + T - V) + (T - V) * T) / T ** 2).cpu())
    return made


def _moved(kept, device):
    """A copy of what a layer keeps, with its tensors there."""
    from types import SimpleNamespace
    there = lambda x: x.to(device) if torch.is_tensor(x) else type(x)(map(there, x)) if isinstance(x, (tuple, list)) else x
    return SimpleNamespace(**{name: there(x) for name, x in vars(kept).items()})


def feed_forward(layer, x, sizes):
    """model.feed_forward up to the hidden values: those, per kind of token, and the experts' input."""
    from .model import gated_up
    xq, sx = k.quant_in(x, layer.mlp_norm, sizes)
    up, start, hidden = [pair[0] for pair in layer.ffn], 0, []
    names = ("mlp.shared_gate_up_proj", "mlp.shared_down_proj", "mlp.modality_gate_up_proj", "mlp.modality_down_proj") if layer.moe else ("mlp.gate_up_proj", "mlp.down_proj")
    lora = [layer.lora.get(name) for name in names]
    for kind, n in enumerate(sizes):
        if n:
            sl, only = slice(start, start + n), [n if j == kind else 0 for j in range(3)]
            hidden.append((kind, sl, only, [gated_up(xq[sl], sx[sl], *w(kind), lora[2 * i], kind, x[sl], layer.mlp_norm, lora[2 * i + 1]) for i, w in enumerate(up)]))
        start += n
    if not layer.moe:
        return hidden, None
    src, more = k.mm8(xq, sx, *layer.split(), bm=256), layer.lora.get("mlp.split_linear")
    return hidden, more.up(more.down(x, sizes, layer.mlp_norm), src, sizes) if more else src


def finish(layer, hidden, sizes, p=None):
    """The rest of model.feed_forward. p: the piece with what the experts add to it."""
    ff = torch.empty((sum(sizes), WIDTH), dtype=torch.bfloat16, device=layer.sinks.device)
    lora = [layer.lora.get(name) for name in (("mlp.shared_down_proj", "mlp.modality_down_proj") if layer.moe else ("mlp.down_proj",))]
    for kind, sl, only, made in hidden:
        k.down(*(x for i, (values, _) in enumerate(made) for x in (values, *layer.ffn[i][1](kind))), out=ff[sl])
        for i in reversed(range(len(made))):
            if lora[i]:
                lora[i].up(made[i][1], ff[sl], only)
    if p:
        if p.after is not None:
            layer.lora["mlp.merge_linear"].up(p.after, ff, sizes)
        k.mm8(torch.cat([q for q, _ in p.results], 1), torch.cat([s for _, s in p.results], 1), *layer.merge(), out=ff, bm=256)
    return ff


def head(layer, weights, p, h):
    """The experts of one head for one piece. Four heads together become 8-bit input of the next matrix. Returns the energy of every call, in 8 shares, and their bound."""
    if h % 4 == 0:
        p.now = torch.empty((p.n, 4, 512), dtype=torch.bfloat16, device=p.tok.device)
    out, rows, lora, merge = p.now[:, h % 4], p.tok.shape[1], layer.lora.get("experts"), layer.lora.get("mlp.merge_linear")
    energy, most = torch.empty((rows, 8), device=out.device), torch.empty(1, device=out.device)
    x, tok, w, counts = p.inputs[h // 4][h % 4], p.tok[h], p.w[h], p.counts[h]
    experts.apply(weights, x[0], tok, w, counts, _into=out, _ready=x, _most=most, _shares=(k.cuda("shares"), energy))
    if h in p.raw:
        lora.add(weights, p.raw[h], h, tok, w, counts, out)
    if h % 4 == 3:
        four = p.now.flatten(1)
        after = merge and type(merge)([(a[:, h * 512 - 1536:h * 512 + 512], b) for a, b in merge.parts]).down(four, p.sizes)      # a quarter of its input
        q = k.quant_blocks(four)
        p.after = after if p.after is None else p.after.add_(after)
        p.results, p.now, p.inputs[h // 4] = p.results + [q], None, None
    return energy, most


def energies(pieces, calls, h, sizes):
    """What each expert added, [3, 256], as experts.apply gives it for a whole clip: every share is rounded to
    a whole number, in a unit that follows the largest bound of the clip, and only then added."""
    most, total = torch.stack([m for _, m in calls]).amax(0), torch.zeros(768, dtype=torch.int64, device=calls[0][0].device)
    for p, (energy, _) in zip(pieces, calls):
        k.cuda("part")("tally", k.cdiv(len(energy), 65536), 256, 0, energy, p.tok[h], p.counts[h].cumsum(0).int(), most, total, len(energy), sizes[0] - p.a, sizes[0] + sizes[1] - p.a)
    return experts.found(total, most)
