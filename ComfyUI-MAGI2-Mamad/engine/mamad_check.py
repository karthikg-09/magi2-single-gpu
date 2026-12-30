"""Is what Mamad-Attn computes on this card right? Exact attention for a few tokens of the picture in plain PyTorch, compared with the result of the kernels. Once per clip."""
import subprocess

import torch

from . import kernels as k

ROWS, LIMIT = 256, .3                                                # tokens compared; an error above this is no approximation any more: usual are 3 to 15%
PIECE = 8192                                                         # tokens at a time


class WrongResult(RuntimeError):
    pass


def rows_of(V, d):
    return (torch.arange(ROWS, device=d) * V + V // 2) // ROWS       # spread evenly over the picture's tokens


def error(layer, x, clip, gate, out):
    """The error of out [T, 8192], before the output matrix, against full attention: 0.05 is 5%. x [T, 6144]: the input. gate [T, 64]: logits."""
    T, V, d = len(x), getattr(clip, "V", clip.sizes[0]), x.device      # V: without references
    rows = rows_of(V, d)
    lora = (getattr(layer, "lora", None) or {}).get("attention.linear_qkv")
    more = lora.down(x, clip.sizes, layer.norm) if lora else None
    xq, sx = k.quant_in(x, layer.norm, clip.sizes)
    (w, sw), q_norm, k_norm = layer.qkv(), layer.q_norm[0].contiguous(), layer.k_norm[0].contiguous()
    q, key, v = x.new_empty((64, ROWS, 128)), x.new_empty((8, T, 128)), x.new_empty((8, T, 128))
    for a in range(0, T, PIECE):
        b = min(a + PIECE, T)
        raw = k.mm8(xq[a:b], sx[a:b], w, sw)
        if lora:
            raw = lora.up(more[a:b], raw, [b - a, 0, 0])
        k.norm_rope(raw, 8192, 8, k_norm, clip.rope, key, a)
        v[:, a:b] = raw[:, 9216:].view(-1, 8, 128).transpose(0, 1)
        here = ((rows >= a) & (rows < b)).nonzero()[:, 0]
        if len(here):
            part = x.new_empty((64, len(here), 128))
            k.norm_rope(raw[rows[here] - a].contiguous(), 0, 64, q_norm, clip.rope[rows[here]].contiguous(), part, 0)
            q[:, here] = part
        del raw
    del xq, sx, more
    far = size = 0.
    for h in range(64):                                              # eight heads of queries share one of keys
        scores = torch.cat([q[h].float() @ key[h // 8].float().T / 128 ** .5, layer.sinks[h].float().expand(ROWS, 1)], 1)
        want = scores.softmax(1)[:, :-1] @ v[h // 8].float() * torch.sigmoid(gate[rows, h].float())[:, None]
        far, size = far + (out[rows, 128 * h:128 * h + 128].float() - want).square().sum(), size + want.square().sum()
    return float((far / size).sqrt())


def exact_rows(q, sq, key, v, sinks, gate, rows):
    """Full attention in plain PyTorch for some rows of a clip in pieces: [rows, 8192]. q [64, n, 128] INT8 with its scales, key and v [8, T, 128], gate [T, 64]: logits."""
    from .mamad import _against_outliers
    out, turn = [], _against_outliers(q.device)                      # the queries in INT8 are turned already, the keys not yet
    for h in range(64):
        scores = torch.cat([(q[h, rows].float() * sq[h, rows, None]) @ (key[h // 8].float() @ turn).T / 128 ** .5, sinks[h].float().expand(len(rows), 1)], 1)
        out.append(scores.softmax(1)[:, :-1] @ v[h // 8].float() * torch.sigmoid(gate[rows, h].float())[:, None])
    return torch.cat(out, 1)


def judge(layer, clip, want, have):
    """check() for a clip in pieces. want, have: the same rows from full attention and from the kernels."""
    s = clip.sparse
    s.error = float(((have.float() - want).square().sum() / want.square().sum()).sqrt())
    if not s.error <= LIMIT:                                         # also if it is not a number
        raise WrongResult(f"error {100 * s.error:.0f}% in layer {layer.i}")
    s.say(f"Mamad-Attn checked on this card: {100 * s.error:.1f}% error.")


def check(layer, x, clip, gate, out):
    """Sets clip.sparse.error, once per clip. Raises WrongResult if the result cannot be used."""
    s = clip.sparse
    if s.error is not None:
        return
    try:
        s.error = error(layer, x, clip, gate, out)
    except torch.cuda.OutOfMemoryError:
        s.error = -1.
        s.say("Mamad-Attn was not checked on this card: no room for it.")
        return
    if not s.error <= LIMIT:                                         # also if it is not a number
        raise WrongResult(f"error {100 * s.error:.0f}% in layer {layer.i}")
    s.say(f"Mamad-Attn checked on this card: {100 * s.error:.1f}% error.")


def machine():
    """The card and its driver, for an issue."""
    try:
        driver = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], capture_output=True, text=True, timeout=5).stdout.split()[0]
    except (OSError, IndexError, subprocess.SubprocessError):
        driver = "unknown"
    return f"{torch.cuda.get_device_name()}, driver {driver}"
