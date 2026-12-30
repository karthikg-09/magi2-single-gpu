"""Several clips in one pass give exactly what each gives alone, and share every reading. Without a card: simple stand-ins for the kernels.
python tests/test_clips.py"""
import os, sys
from types import SimpleNamespace as N
import torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import tests.fake_card  # noqa
from engine import model as M, steps

torch.set_num_threads(2)
M.LAYERS, M.HEADS, M.EXPERT_LAYERS, D = 6, 4, range(1, 5), M.WIDTH
g = torch.Generator().manual_seed(1)
rand = lambda *shape: torch.randn(shape, generator=g)


def mix(s, last=None, nxt=None, sizes=None, first=None):
    if last:
        for out, post, res in filter(None, (first, last)):
            s[:, :D] += out * post[:, :1]
            s[:, D:2 * D] += out * res[:, :1]
    if nxt is None:
        return None
    x = s[:, :D] + .5 * s[:, D:2 * D] + (first[0] * first[1][:, :1] if first and not last else 0)
    return x * nxt[0], s[:, :4].tanh(), s[:, 4:20].tanh()


def attention(layer, x, c):
    x.copy_(torch.tanh(x + x.mean(0) + c.rope[:, :1] * layer.i))


def feed_forward(layer, x, sizes):
    return x.sin(), torch.cat((x, x[:, :M.HEADS * 512 - D] if M.HEADS * 512 > D else x[:, :0]), 1)[:, :M.HEADS * 512].clone() if layer.moe else None


def mm8(q, scale, w, dst=None, out=None, bm=None):
    out[:, :q.shape[1]] += q * w


def add_head(weights, src, h, tok, w, counts, sizes):
    src[:, h] = torch.tanh(src[:, h] * weights) + tok
    e = src[:, h].square()
    return torch.stack([part.sum(0)[:256] if len(part) else torch.zeros(256) for part in e.split(sizes)])


M.k = N(mix=mix, mm8=mm8, quant_blocks=lambda x: (x, None), route_all=lambda src, *a: (src.mean((0, 2)), src.mean((0, 2)), src.mean((0, 2))))
M.attention, M.feed_forward = attention, feed_forward
M.experts = N(decode_planes=lambda data, *a: data, add_head=add_head)
layers = {i: N(i=i, lora={}, moe=i in M.EXPERT_LAYERS, mixers=[(1.1, 0), (.9, 0)], router=None, bias=None, merge=lambda: (.3,)) for i in range(M.LAYERS)}


class Loader:
    def __init__(self):
        self.keys, self.held = [], 0

    def get(self, key):
        assert not self.held
        self.keys.append(key)
        self.held = 1
        return dict(data=1 + .1 * key[0] + .01 * key[1], where=0, level=0, side=0)

    def release(self):
        self.held = 0


class Plan:
    def __init__(self):
        self.seen = []

    def saw(self, layer, energy):
        self.seen.append((layer, energy))


embed, final = {n: (rand(4 * D, w), rand(4 * D) * .1) for n, w in (("video", 48), ("audio", 64), ("text", 5120))}, [rand(n, 4 * D) / 99 for n in (48, 64)]
texts = [rand(n, 5120) / 50 for n in (5, 9, 5)]


def run(which, frames={}, sound=None, refs=None):
    model = object.__new__(M.Model)
    model.device, model.text, model.energy, model.embed, model.final, model.layers, model.shuttle = torch.device("cpu"), {}, {}, dict(embed), final, layers, None
    model.project(*[texts[i] for i in which])
    assert "text" not in model.embed
    clips, loader, plan, ticks = [M.Clip(model, texts[i], 64, 48, .5, 7 + i, refs=refs, frames=frames, sound=sound) for i in which], Loader(), Plan(), []
    result = steps.sample(model, loader, plan, clips, steps.schedule(3), lambda: ticks.append(1), lambda i, clean: ticks.append(len(clean)))
    assert loader.keys == [(i, h) for _ in range(3) for i in M.EXPERT_LAYERS for h in range(4)], "every head is read once a step, whatever the number of clips"
    assert len(ticks) == 3 * (M.LAYERS + 1)
    return result, plan.seen


refs = N(images=[rand(48, 1, 2, 2)], videos=[rand(48, 2, 2, 3)], audios=[rand(4, 64)], audio_parents=[0], video_fps=[12.5])
for given in ({}, dict(frames={0: rand(48, 1, 3, 4)}), dict(frames={0: rand(48, 1, 3, 4), 2: rand(48, 1, 3, 4)}, sound=rand(6, 64), refs=refs)):
    alone = [run([i], **given) for i in range(3)]
    for which in ((0, 1, 2), (2, 0), (1, 1)):
        together, seen = run(which, **given)
        for i, (video, sound) in zip(which, together):
            assert torch.equal(video, alone[i][0][0][0]) and torch.equal(sound, alone[i][0][0][1]), f"clip {i} of {which} differs"
            assert all(torch.equal(video[:, n:n + 1], frame) for n, frame in given.get("frames", {}).items()) and ("sound" not in given or torch.equal(sound[:6], given["sound"]))
        for n, (layer, energy) in enumerate(seen):
            share = lambda e: e / e.sum(-1, keepdim=True).clamp_min(1)
            assert torch.allclose(energy, sum(share(alone[i][1][n][1]) for i in which)), "all clips count the same in the choice of bits"
    assert not torch.equal(alone[0][0][0][0], alone[2][0][0][0])
print("clips together are the same, bit for bit, as alone, also with given pictures, a given sound and references; every head is read once")
