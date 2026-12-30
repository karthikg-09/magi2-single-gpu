"""Attention that leaves most pairs of tokens out: Sol-Attn and Spark-Attn, with the kernels of ComfyUI (comfy_kitchen.sol_attn), and Mamad-Attn (mamad.py).

The tokens of the video are taken in blocks of 64. Each block of queries meets the keys of some blocks one by one; every other block reaches it as
one mean key. Sol-Attn (arXiv 2607.24027) takes the blocks in the video's order, Spark-Attn (arXiv 2611.24256) first groups the tokens by their keys.
Sound and text stay exact: as keys for every token, and as queries for all keys. This changes the clip, also what happens in it."""
import json
import logging
import math
import os
import traceback
import zipfile
from dataclasses import dataclass, field, replace
from types import SimpleNamespace

import torch

from . import kernels as k
from .layout import BEST, LAYERS, SHIFT, UNUSED, attention_settings, first_step, lora_start
from .mamad_check import WrongResult, machine
from .report import Changed

log = logging.getLogger(__name__)
BLOCK, ROWS = 64, 32768
METHODS = ("full", "mamad", "sol", "spark", "spark adaptive")
MAMAD = "Mamad-Attn 0.4"                                             # its version, for the report and the log
SLOWER_BELOW = {50: 31000, 40: 34000, 30: 34000}                     # tokens. Full attention is faster below: measured on an RTX 5090, also with the kernels for RTX 40 and 30
KERNELS = tuple(f"_qk|bfloat16.float32.float32.bfloat16|1024.8.128.0.96|4.3|{start}" for start in ("even", "any"))      # in triton.zip only for this file; the three methods need the same
LEAST = 2048                                                         # as in mamad.py: with fewer picture tokens it cannot sort them
SEPARATE = (0, 1, 38, 39)                                            # layers with a matrix each for video, sound and text: only full attention, Sol and Spark can compute them
_rehearsed = set()


@dataclass(frozen=True)
class Choice:
    """What the attention node was set to. tau: a block is exact if its score lies more than tau standard deviations above the mean score.
    tau_noise: the same at pure noise; 0 keeps tau in all steps. keep: share of the blocks that stay exact, for "spark"."""
    method: str = "full"
    tau: float = 1.3
    tau_noise: float = 0.0
    keep: float = 0.3
    extra: int = 256                    # single tokens per block of queries beyond the exact blocks, for "sol"
    first: int = 7                      # steps, counted from 1. 0: auto, first_step(). In our tests cheaper attention in steps 1 to 6 changed actions
    last: int = 10000
    full_layers: tuple = (0, 1, 38, 39)
    shift: float = SHIFT                # of the clip's noise schedule, for tau_noise
    lora: bool = False                  # whether the clip has one, for first_step()
    short: int = 0                      # steps before a LoRA starts, for first_step()
    typed: tuple = field(default=None, compare=False)      # the node's inputs that were not left automatic. None: not chosen in the node

    def __post_init__(self):
        if self.method not in METHODS:
            raise ValueError(f"The attention method must be one of {', '.join(METHODS)}, not {self.method!r}.")
        if any(not 0 <= i < LAYERS for i in self.full_layers):
            raise ValueError(f"full_layers must name layers from 0 to {LAYERS - 1}.")
        if self.extra not in (0, 64, 128, 192, 256):
            raise ValueError("extra_tokens must be 0, 64, 128, 192 or 256.")


def layers(text):
    """'0, 1, 38-39' -> (0, 1, 38, 39)"""
    out = set()
    for part in filter(None, (p.strip() for p in text.split(","))):
        a, _, b = part.partition("-")
        if not a.strip().isdigit() or b and not b.strip().isdigit():
            raise ValueError(f"Write layers like 0, 1, 38-39, not {text!r}.")
        out.update(range(int(a), int(b or a) + 1))
    return tuple(sorted(out))


def choose(method, *inputs, **named):
    """The Choice for what the attention node was set to. Automatic values come from layout.BEST."""
    s, typed = attention_settings(method, *inputs, **named)
    full = layers(s["full_layers"]) if isinstance(s["full_layers"], str) else tuple(s["full_layers"])
    return Choice(method, s["tau"], s["tau_noise"], s["keep"], int(s["extra_tokens"]), s["first_step"], s["last_step"], full, typed=typed)


def ready(device):
    """Why the kernels cannot run here, or None."""
    try:
        import comfy_kitchen as ck
    except ImportError:
        return "Sol-Attn and Spark-Attn need the package comfy_kitchen of a current ComfyUI."
    if not hasattr(ck, "sol_attn_is_available") or not ck.sol_attn_is_available(torch.device(device), 128):
        return "This version of comfy_kitchen has no Sol-Attn and Spark-Attn for this card. Update ComfyUI."
    if k.ready():                                                    # the compiled kernels come with this pack
        file = "triton.zip" if k.cards() == "RTX 50" else "triton.sm86.zip"
        with zipfile.ZipFile(os.path.join(k.HERE, file)) as z:
            there = json.loads(z.read("index.json"))["kernels"]
        lacking = [key for key in KERNELS if key not in there]
        if lacking:
            return f"engine/{file} lacks {len(lacking)} of the {len(KERNELS)} kernels for Sol-Attn and Spark-Attn. Install this pack again. ({', '.join(lacking)})"
    return None


def rehearse(choice, device):
    """Runs the chosen attention once on a small made-up layer, so that whatever cannot work here stops the run before the first step and not at the first step that uses it."""
    how = choice.method, choice.extra, str(device)
    if how in _rehearsed:
        return
    from .selftest import _Matrix
    from .settings import SetupError
    gen, sizes = torch.Generator(device).manual_seed(0), [700, 101, 29]
    r = lambda *shape: torch.randn(shape, device=device, generator=gen)
    layer = SimpleNamespace(norm=r(1, 6144).abs(), q_norm=r(1, 128).abs(), k_norm=r(1, 128).abs(), sinks=r(64), gate=[r(64, 6144) / 78], qkv=_Matrix(10240, 6144, 1, gen), proj=_Matrix(6144, 8192, 1, gen))
    angle = r(sum(sizes), 48)
    clip = SimpleNamespace(sizes=sizes, sparse=Sparse(choice, [1., 0.], SHIFT, torch.cat((angle.sin(), angle.cos()), 1), sum(sizes[1:])))
    try:
        ok = bool(torch.isfinite(attention(layer, r(sum(sizes), 6144).bfloat16(), clip)).all())
        why = "it gave values that are not numbers"
    except torch.cuda.OutOfMemoryError:
        raise
    except Exception as e:
        ok, why = False, f"{type(e).__name__}: {e}"
    del layer, clip
    if not ok:
        raise SetupError(f"The attention '{choice.method}' does not work here. No step was made. Set 'MAGI-2 Home Attention' to full, or bypass it. Reason: {why}")
    torch.cuda.empty_cache()
    _rehearsed.add(how)


def _start(choice, steps):
    """The first step with cheaper attention, and the line about it for the report."""
    first, last, name = choice.first or first_step(choice.method, steps, choice.lora, choice.short), min(choice.last, steps), MAMAD if choice.method == "mamad" else choice.method
    if first > steps:
        return first, Changed(f"Attention: full in the whole clip. {name} was to start in step {first}, and the clip has {steps}. Lower first_step.")
    if first > last:
        return first, Changed(f"Attention: full in the whole clip, because last_step {choice.last} comes before step {first}.")
    low = f"{choice.tau_noise:g} at pure noise to " if 0 < choice.tau_noise < choice.tau else ""
    rule = {"spark": f" {100 * choice.keep:g}% of the blocks,", "sol": f" tau {low}{choice.tau:g}, {choice.extra} extra tokens,", "spark adaptive": f" tau {low}{choice.tau:g},"}.get(choice.method, "")
    text = f"Attention: {name} from step {first} to {last},{rule} all pairs in {'layers ' + ', '.join(map(str, choice.full_layers)) if choice.full_layers else 'no layer'}"
    if choice.typed is None:
        return first, text + "."
    idle = [n for n in choice.typed if n in UNUSED and n not in BEST[choice.method]]
    used = [n for n in choice.typed if n not in idle]
    possible = 3 + sum(n in UNUSED for n in BEST[choice.method])                         # first_step, last_step, full_layers and the method's own
    text += f" ({_and(used)} set in the node{'' if len(used) == possible else ', the rest automatic'})." if used else " (automatic)."
    if not choice.first and first != first_step(choice.method, steps, short=choice.short):
        text += lora_start()
    return first, text + (f" {_and(idle)} {'does' if len(idle) == 1 else 'do'} nothing with {choice.method}." if idle else "")


def _and(names):
    return " and ".join(filter(None, (", ".join(names[:-1]), names[-1])))


def _card():
    from . import mamad
    return mamad.card()


def _without_kernels(device):
    """Why Mamad-Attn runs in plain PyTorch here, or None. MAGI2_MAMAD_PLAIN=1 asks for that, for tests."""
    if os.environ.get("MAGI2_MAMAD_PLAIN") == "1":
        return "MAGI2_MAMAD_PLAIN is set."
    try:
        from . import mamad
        return mamad.ready(device)
    except Exception as e:
        return f"{type(e).__name__}: {e}"


def tables_gb(tokens, clips=1, refs=0, plain=False):
    """The card's memory that Mamad-Attn needs beyond full attention. The large tables are there for one clip at a time; from step to step every clip keeps .06 GB. refs: tokens of the references."""
    from . import mamad
    return (.6 + 1.6 * tokens / 61700 if plain else max(1., mamad.extra_gb(tokens, refs))) + .06 * (clips - 1)


def give(clip, choice, levels, together=1, name="", cfg=False):
    """Puts the choice of the attention node into a clip. levels: noise levels of the video before every step, and the 0 at the end. together: clips that are computed side by side.
    name: how the report calls this clip. cfg: they are the texts of one clip. It runs as chosen; what we have not tested is only said."""
    if choice is None or choice.method == "full":
        return clip
    given, own = any(rows is not None for rows in getattr(clip, "refs", ())), getattr(clip, "V", clip.sizes[0])
    if choice.method == "mamad" and own < LEAST:
        clip.attention_note = Changed(f"Attention: full instead of {MAMAD}, which needs at least {LEAST:,} picture tokens. This clip has {own:,}.")
        log.warning("%s", clip.attention_note)
        return clip
    lacking = sorted(set(SEPARATE) - set(choice.full_layers)) if choice.method == "mamad" else []
    if lacking:
        choice = replace(choice, full_layers=tuple(sorted({*choice.full_layers, *SEPARATE})))
    if choice.method != "mamad":
        rehearse(choice, clip.rope.device)
    clip.sparse, more = Sparse(choice, levels, choice.shift, clip.rope, sum(clip.sizes[1:]), name), ""
    if choice.method == "mamad":
        why = _without_kernels(clip.rope.device)
        if why:
            log.info("%s: %s", MAMAD, why)
            clip.sparse.plain = True
            more += " Mamad-Attn runs in plain PyTorch on this card, slower than full attention."
        elif own < SLOWER_BELOW[_card()] and clip.sparse.first <= min(choice.last, len(levels) - 1):
            more += " At this size full attention is faster."
        if cfg:
            more += " Not tested yet with cfg above 1."
    elif given:
        more += " Not tested with references. They count as video or sound here, so parts of reference pictures and videos can be left out too."
    if lacking:
        more += f" Layers {', '.join(map(str, lacking))} keep full attention: {MAMAD} cannot compute them, because they have separate matrices for picture, sound and text."
        log.warning("Attention:%s", more[more.index(" Layers"):])
    clip.sparse.note = (Changed if lacking else type(clip.sparse.note))(clip.sparse.note + more)
    clip.attention_note = clip.sparse.note
    if "Not tested" in more:
        log.warning("Attention, %s:%s", choice.method, more[more.index(" Not tested"):])
    return clip


class Sparse:
    """The choice through one clip. levels: noise levels of the video before every step. begin() before every pass, then called for every layer in order."""
    def __init__(self, choice, levels, shift, rope, tail, name=""):
        levels = [*sorted({round(float(v), 6) for v in levels[:-1]}, reverse=True), levels[-1]]             # a step is a noise level, however often a sampler or cfg runs the model there
        self.choice, self.levels, self.shift, self.step, self.level, self.shares = choice, levels, shift, 1, 1., []
        self.first, self.note = _start(choice, len(levels) - 1)
        self.name, self.roomless, self.told = name, 0, None                  # how the report calls the clip; layers without room in all steps, and the line about them
        self.long = False                                                    # whether the report already names the table for long clips, see mamad.table()
        self.error, self.notes = None, []                                    # what mamad_check.py found on this card; the notes of the clip's report
        self.kept, self.full, self.failed, self.plain, self.broken = {}, 0, 0, False, False   # for Mamad-Attn: what a clip keeps from step to step; this step's layers without room and after an error; without our kernels; an error ended it
        V = len(rope) - tail
        self.tail, self.rope = tail, torch.cat([rope[V:], rope.new_zeros(1, rope.shape[1]), rope[:V]])                 # sound, text, sink, video

    def begin(self, level):
        """level: noise level of the video in this pass, one number or one per token. The step follows from it, because some samplers run the model twice per step."""
        self.level = float(level.max()) if isinstance(level, torch.Tensor) else float(level)
        self.step, self.shares, self.full = max(1, sum(v >= self.level - 2e-6 for v in self.levels[:-1])), [], 0
        self.failed = 0

    def __call__(self, layer, x, clip, full):
        c = self.choice
        on = self.first <= self.step <= c.last
        if on and layer.i not in c.full_layers:
            x = self.mamad(layer, x, clip, full) if c.method == "mamad" else attention(layer, x, clip)
        else:
            x = full(layer, x, clip)
        if layer.i == LAYERS - 1:
            self.report(on)
        return x

    def say(self, text, changed=False):
        """A line for the log and for the clip's report. changed: something ran differently from what the user chose."""
        text = self.name + text
        (log.warning if changed else log.info)("%s", text)
        self.notes.append(Changed(text) if changed else text)

    def no_room(self):
        """One line in the report about all layers that found no room, kept up to date."""
        if not self.roomless:
            self.at = self.step
            log.warning("%sThe card has no room for %s in step %d. Layers without room get full attention.", self.name, MAMAD, self.step)
        self.roomless += 1
        line = Changed(f"{self.name}Attention: {self.roomless} times a layer got full attention instead of {MAMAD}, because the card had no room for it, first in step {self.at}.")
        if self.told in self.notes:
            self.notes[self.notes.index(self.told)] = line
        else:
            self.notes.append(line)
        self.told = line

    def mamad(self, layer, x, clip, full):
        """Mamad-Attn: our kernels for RTX 30, 40 and 50, or plain PyTorch where they cannot run. Full attention for a layer that finds no room, and for the rest of the clip after an error: x is still the input then."""
        if self.broken:
            self.failed += 1
            return full(layer, x, clip)
        try:
            if self.plain:
                from .mamad_any import attention as own
            else:
                from .mamad import attention as own
            return own(layer, x, clip)
        except Exception as e:
            traceback.clear_frames(e.__traceback__)                          # they hold the tables
            self.missed(layer, e)
        torch.cuda.empty_cache()
        return full(layer, x, clip)

    def missed(self, layer, e):
        """This layer gets full attention, because of the error e. If that was not the card's memory, the rest of the clip does too."""
        if isinstance(e, torch.cuda.OutOfMemoryError):
            self.full += 1
            self.no_room()
            self.kept.pop(layer.i, None)
            return
        self.broken, self.failed = True, self.failed + 1
        if isinstance(e, WrongResult):
            self.say(f"{MAMAD} gave a wrong result on this card ({e}), so from step {self.step} on the clip gets full attention. Please open an issue on github.com/mamad8c/ComfyUI-MAGI2-Mamad with this line: {machine()}.", True)
        else:
            self.say(f"{MAMAD} failed in step {self.step}, layer {layer.i}. The rest of the clip gets full attention. Please report this: {type(e).__name__}: {e}", True)
        self.kept.clear()

    def tau(self):
        """As in ComfyUI's spark-attn-adaptive: tau_noise at pure noise, then with the 4th power of the schedule's own time towards tau."""
        c, s = self.choice, self.level
        even = s / (self.shift - (self.shift - 1) * s)
        return c.tau - (c.tau - c.tau_noise) * even ** 4 if 0 < c.tau_noise < c.tau else c.tau

    def report(self, on):
        c = self.choice
        if not on:
            log.info("Attention, step %d: all pairs in all layers (%s is set for steps %d to %d)", self.step, c.method, self.first, min(c.last, len(self.levels) - 1))
            return
        if c.method == "mamad":
            share = torch.stack([torch.as_tensor(s, dtype=torch.float32).cpu().reshape(()) for s in self.shares]) if self.shares else None
            log.info("Attention, step %d: %s%s. All pairs in layers %s", self.step, f"{MAMAD} computed no layer, all pairs in all layers" if share is None else f"{MAMAD}, {100 * share.mean():.1f}% of the pairs exact in {len(share)} layers ({100 * share.min():.1f} to {100 * share.max():.1f}% per layer)",
                     (f", all pairs in {self.full} more because the card had no room" if self.full else "") + (f", all pairs in {self.failed} more after an error" if self.failed else "") + (", plain PyTorch" if self.plain else ""), ", ".join(map(str, c.full_layers)) or "none")
            return
        rule = f"{100 * c.keep:g}% of the blocks" if c.method == "spark" else f"tau {self.tau():.2f}"
        share = torch.stack(self.shares).cpu() if self.shares else torch.ones(1)
        log.info("Attention, step %d: %s, %s. Exact pairs in %d layers: %.0f%% (%.0f to %.0f%% per layer, counted in 1 of 64 heads%s). All pairs in layers %s",
                 self.step, c.method, rule, len(self.shares), 100 * share.mean(), 100 * share.min(), 100 * share.max(), ", without the extra tokens" if c.method == "sol" and c.extra else "",
                 ", ".join(map(str, c.full_layers)) or "none")


def counted(q, key, tau, keep, front, order):
    """Share of exact pairs of one head, by the kernel's own rule. q, key [T, 128]; front: exact blocks at the start."""
    T, n = len(q), -(-len(q) // BLOCK)
    if order is not None:
        q, key = q[order], key[order]
    block = torch.arange(T, device=q.device) // BLOCK
    size = torch.bincount(block, minlength=n).float()[:, None]
    a, b = (torch.zeros((n, 128), device=q.device).index_add_(0, block, x.float()) / size for x in (q, key))
    b = b - b.mean(0)
    score = a @ b.T
    if keep:
        score[:, :front] = -torch.inf
        most = max(1, math.ceil(keep * (n - front)))
        exact = score >= score.topk(min(most, n), dim=1).values[:, -1:]
    else:
        exact = score > tau * (a.square() @ b.square().mean(0)).sqrt()[:, None]
    i = torch.arange(n, device=q.device)
    exact |= (i[None] - i[:, None]).abs() <= 1
    exact[:, :front] = exact[:front] = True
    return (exact.float() * size.T).sum(1).mul(size[:, 0]).sum() / T ** 2


def attend(q, key, v, sinks, at, choice, tau, count=None):
    """The query heads of one key head. q [G, T, 128], key and v [T, 128] BF16 with their positions, in the order sound, text, sink, video;
    `at` is the sink's place, sinks [G] its scores. -> [G, T, 128]. The learned sink is one more key with the value 0: exact in Sol-Attn.
    The kernel of Spark-Attn takes no bias, so there every sink counts as 0. They lie between -1.3 and 1.4."""
    import comfy_kitchen as ck
    G, T, D = q.shape
    front, spark = -(-(at + 1) // BLOCK), choice.method != "sol"
    args = dict(sink_blocks=[0, front], sink_q=[0, front])
    if spark:
        args |= dict(topk_ratio=choice.keep) if choice.method == "spark" else dict(tau=tau)
        out = ck.sol_attn(q.transpose(0, 1)[None], *(x[None, :, None].expand(1, T, G, D) for x in (key, v)), key_order_from=front * BLOCK, **args)[0].transpose(0, 1)
    else:                                                            # heads as separate clips, because their sinks differ
        bias = torch.zeros((G, T), device=q.device)
        bias[:, at] = sinks
        out = ck.sol_attn(q[:, :, None], *(x[None, :, None].expand(G, T, 1, D) for x in (key, v)), tau=tau, key_bias=bias, token_aug=choice.extra, **args)[:, :, 0]
    if count is not None:
        order = None
        if spark:
            from comfy_kitchen.backends.cuda import sol_key_order
            order = sol_key_order(q[:1].transpose(0, 1)[None], key[None, :, None], front * BLOCK)[0, 0].long()
        count.append(counted(q[0], key, tau, choice.keep if choice.method == "spark" else 0, front, order))
    return out


def attention(layer, x, clip):
    """The same as model.attention, with the pairs that clip.sparse chooses. x [T, 6144] -> [T, 6144], in place."""
    T, sizes, s = len(x), clip.sizes, clip.sparse
    V, tail, D, G = sizes[0], s.tail, 128, 8
    gate, start = torch.empty((T, 64), device=x.device), 0
    for kind, n in enumerate(sizes if len(layer.gate) > 1 else [T]):
        k.gates(x[start:start + n], layer.gate[kind], gate[start:start + n])
        start += n
    lora = getattr(layer, "lora", None) or {}
    lora_in, lora_out = lora.get("attention.linear_qkv"), lora.get("attention.linear_proj")
    more = lora_in.down(x, sizes, layer.norm) if lora_in else None
    xq, sx = k.quant_in(x, layer.norm, sizes)
    pick = lambda w, kind: w[kind if len(w) > 1 else 0].contiguous()
    parts, start = [], 0                                             # kind, tokens, their place in the order sound, text, sink, video
    for kind, n in enumerate(sizes):
        parts += [(kind, slice(p, min(start + n, p + ROWS)), p + tail + 1 if kind == 0 else p - V) for p in range(start, start + n, ROWS)]
        start += n

    def make(rows, heads, norm):
        """Rows of the layer's matrix for queries, keys and values, as [heads, T + 1, 128]. The sink's row is 0."""
        y = x.new_zeros((heads, T + 1, D))
        part = type(lora_in)([(a, b[rows]) for a, b in lora_in.parts]) if lora_in else None
        for kind, sl, to in parts:
            w, sw = layer.qkv(kind)
            raw = k.mm8(xq[sl], sx[sl], w[rows], sw[rows])
            if part:
                part.up(more[sl], raw, [len(raw) if j == kind else 0 for j in range(3)])
            if norm is None:
                y[:, to:to + len(raw)] = raw.view(-1, heads, D).transpose(0, 1)
            else:
                k.norm_rope(raw, 0, heads, pick(norm, kind), s.rope, y, to)
        return y
    key, v = make(slice(8192, 9216), 8, layer.k_norm), make(slice(9216, 10240), 8, None)
    out, tau = x.new_empty((T, 64 * D)), s.tau()
    for g in range(8):
        q = make(slice(g * G * D, (g + 1) * G * D), G, layer.q_norm)
        y = attend(q, key[g], v[g], layer.sinks[g * G:g * G + G].float(), tail, s.choice, tau, s.shares if g == 0 else None)
        del q
        for i in range(G):
            h = g * G + i
            open_, at = torch.sigmoid(gate[:, h].float())[:, None], slice(h * D, h * D + D)
            out[V:, at], out[:V, at] = (y[i, :tail] * open_[V:]).to(out.dtype), (y[i, tail + 1:] * open_[:V]).to(out.dtype)
        del y
    del key, v, gate, xq, sx, more
    more = lora_out.down(out, sizes) if lora_out else None
    xq, sx = k.quant_blocks(out)
    del out
    start = 0
    for kind, n in enumerate(sizes):
        if n:
            k.mm8(xq[start:start + n], sx[start:start + n], *layer.proj(kind), dst=x[start:start + n], bm=256)
        start += n
    return lora_out.up(more, x, sizes) if lora_out else x
