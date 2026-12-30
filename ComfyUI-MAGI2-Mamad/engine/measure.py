"""What the time estimate needs to know about this PC, measured in 10 to 20 seconds: the button 'Measure this PC'. It needs no model files, except for the SSD and for loading.

SSD: as the sampler does it. RAM: how fast it can be reserved for the card. Link: copies from that RAM to the card. Card: every kind of work in a step, once or
twice each, with random numbers, through the sampler's own kernels and at the size of the clip. The shapes and the sum are those of tests/card_check.py."""
import json
import os
import time
from types import SimpleNamespace

import torch

from . import experts, kernels as k, model, selftest, settings as S
from .layout import EXPERT_LAYERS, HEADS, LAYERS, ROUTE_SCALE, STREAMS, WIDTH
from .files import SafeFile
from .loader import Memory

SIZES = 30464, 224, 126                                            # tokens of video, sound and text: 5 s at 896 x 512
MOST = 62000                                                       # more tokens than this are calculated from here: attention would take too long
WHOLE = 1.                                                         # a real step / this sum. Stays 1 until V's grid1 has timed real steps on the RTX 5090


def _time(work, least=.15):
    """Seconds of the card for work(). The first run may compile and does not count."""
    work()
    torch.cuda.synchronize()
    n, start = 0, time.perf_counter()
    while n < 2 or time.perf_counter() - start < least:
        work()
        torch.cuda.synchronize()
        n += 1
    return (time.perf_counter() - start) / n


@torch.inference_mode()
def card_seconds(device, sizes=SIZES, copy=None):
    """(seconds of the card in one step by kind of work, at 1.58 bits; how many times longer the same work takes while the link is busy). copy(seconds) starts copies to
    the card on another stream that last at least that long."""
    gen, T, many = torch.Generator(device).manual_seed(1), sum(sizes), len(EXPERT_LAYERS)
    sizes, normal, took = list(sizes), lambda *s: torch.randn(s, device=device, generator=gen), {}
    angle = normal(T, 48) * 3
    clip = SimpleNamespace(sizes=sizes, T=T, rope=torch.cat((angle.sin(), angle.cos()), 1))
    streams, x = torch.cat([normal(T, WIDTH).bfloat16() for _ in range(STREAMS)], 1), normal(T, WIDTH).bfloat16()
    mixer = (normal(1, 24, STREAMS * WIDTH) / 150).contiguous(), normal(24)
    _, post, rest = k.mix(streams, None, mixer, sizes)
    one = x, post, rest
    took["mixing"] = LAYERS * (_time(lambda: k.mix(streams, None, mixer, sizes, one)) + _time(lambda: k.mix(streams, one, mixer, sizes, one)))
    del streams, one, post, rest
    took["attention"] = took["shared"] = 0.
    y = normal(T, HEADS * 512).bfloat16().view(T, HEADS, 512)
    for moe, mods, layers in ((False, 3, LAYERS - many), (True, 1, many)):
        f = selftest._layer(gen, moe, mods)
        took["attention"] += layers * _time(lambda: model.attention(f, x.clone(), clip))
        took["shared"] += layers * _time(lambda: model.feed_forward(f, x, sizes))
        if moe:
            def merge():
                q, scale = k.quant_blocks(y.flatten(1))
                k.mm8(q, scale, *f.merge(), out=x.clone(), bm=256)
            took["shared"] += layers * _time(merge)
        del f
    router, bias = (normal(HEADS * 256, 512) / 16).bfloat16(), normal(HEADS * 256) / 10
    took["experts"] = many * _time(lambda: k.route_all(y, router, bias, ROUTE_SCALE))
    tokens, weights, counts = k.route_all(y, router, bias, ROUTE_SCALE)
    bank = selftest._bank(gen)[0]
    bank["level"] = 1 + (torch.arange(256) * 58 % 100 < 58).to(bank["level"].dtype)
    def head():
        experts.add_head(experts.decode_planes(bank["data"], bank["where"], bank["level"], bank["side"]), y, 3, tokens[3], weights[3], counts[3], sizes)
    took["experts"] += many * HEADS * _time(head, .4)
    if copy is None:
        return took, 1.

    def layer():
        model.attention(f, x.clone(), clip)
        model.feed_forward(f, x, sizes)
        for _ in range(HEADS):
            head()
    f, beside = selftest._layer(gen, True, 1), []
    alone = _time(layer, .3)
    for _ in range(3):
        copy(3 * alone + .05)
        begin = torch.cuda.current_stream().record_event(torch.cuda.Event(enable_timing=True))
        layer()
        end = torch.cuda.current_stream().record_event(torch.cuda.Event(enable_timing=True))
        torch.cuda.synchronize()
        beside.append(begin.elapsed_time(end) / 1000)
    return took, max(1., sorted(beside)[1] / alone)


def load_speed(path, device, gb=2.5):
    """GB/s of loading weights to the card, with the reader that the trunk and the text encoder use."""
    if os.path.isdir(path):                                         # a model in parts, see one_size.py
        from .one_size import parts
        path = parts(path)[0]
    file, keys, size = SafeFile(path), [], 0
    for key in sorted(file.at, key=lambda key: file.at[key][2]):
        if size > gb * 1e9:
            break
        keys.append(key)
        size += file.at[key][3]
    start = time.perf_counter()
    file.load(device, keys=keys)
    torch.cuda.synchronize()
    return size / 1e9 / (time.perf_counter() - start)


@torch.inference_mode()
def decode_seconds(device):
    """Seconds of a convolution like those of the video decoder: a card's speed there has little to do with its speed in our own kernels."""
    x, w = torch.randn((1, 256, 6, 184, 320), device=device, dtype=torch.bfloat16), torch.randn((256, 256, 3, 3, 3), device=device, dtype=torch.bfloat16)
    return _time(lambda: torch.nn.functional.conv3d(x, w, padding=1))


class Link:
    """RAM reserved for the card, as the sampler does it, and copies from there."""
    def __init__(self, device, gb):
        start = time.perf_counter()
        self.memory = Memory(int(gb * 1e9))
        self.lock_gb_s = gb / (time.perf_counter() - start)
        self.stream, self.there, self.some = torch.cuda.Stream(device), torch.empty(10 ** 9, dtype=torch.uint8, device=device), self.memory.data[:10 ** 9]
        self.gb_s = 1 / _time(lambda: self.there.copy_(self.some, non_blocking=True))

    def copy(self, seconds):
        with torch.cuda.stream(self.stream):
            for _ in range(int(seconds * self.gb_s) + 1):
                self.there.copy_(self.some, non_blocking=True)

    def close(self):
        torch.cuda.synchronize()
        self.there = self.some = None
        self.memory.close()


def _fill_cache(path, gb=3):
    """Reads the start of a file the usual way."""
    block = bytearray(32 << 20)
    with open(path, "rb", buffering=0) as f:
        for _ in range(int(gb * 1e9) // len(block)):
            if not f.readinto(block):
                break


def measure(device, files=None, where=None, say=lambda text: None, clip=None, sizes=SIZES):
    """The numbers, also written to pc.json in the folder `where`. files: (experts, trunk); without them the SSD and loading are left out.
    clip: "clip" of the request for estimate(), so that the card is measured at the size of that clip. Or sizes: its tokens."""
    device, start, result = torch.device(device), time.time(), {}
    S.check_card(device)
    if clip:
        from .estimate import read_clip
        c = read_clip(clip)
        sound = c.work - c.video - (c.text_tokens or S.TEXT)
        sizes = c.video, sound, c.work - c.video - sound
    if sum(sizes) > MOST:
        sizes = MOST - sizes[1] - sizes[2], *sizes[1:]
    room = 4 + S.work_gb(sum(sizes))
    if S.free_ram_gb() < 6 or torch.cuda.mem_get_info(device)[0] < room * 1e9:
        raise S.SetupError(f"Measuring needs 6 GB of free RAM and {room:.0f} GB of free memory on the card. Wait until ComfyUI is idle, or close other programs.")
    with torch.cuda.device(device):
        if files and files[0]:
            say("Measuring the SSD")
            index = S.check_experts(files[0])
            S.forget_speed(index)
            result["ssd_gb_s"] = S.disk_speed(index)
        if files and files[1]:
            result["load_gb_s"] = load_speed(files[1], device)
        say("Measuring RAM and the link to the card")
        if files and files[0]:                                       # reserving is slower where the file cache must make room first, as after loading the text encoder
            _fill_cache(max(filter(None, index["files"]), key=os.path.getsize))
        link = Link(device, 3. if S.free_ram_gb() > 9 else 2.)
        try:
            result["lock_gb_s"], result["pcie_gb_s"] = link.lock_gb_s, link.gb_s
            say("Measuring the card. The first time takes longer, because its programs are compiled")
            result["decode_s"] = decode_seconds(device)
            torch.cuda.empty_cache()
            took, result["beside_copy"] = card_seconds(device, sizes, link.copy)
        finally:
            link.close()
        result["card_step_s"], result["card_tokens"] = WHOLE * sum(took.values()), sum(sizes)
        result["card_speed"] = S.gpu_seconds(sum(sizes)) / result["card_step_s"]
        torch.cuda.empty_cache()
    result = {key: round(v, 5) for key, v in result.items()}
    result.update(card_parts_s={key: round(v, 3) for key, v in took.items()}, card=torch.cuda.get_device_name(device), measured_at=time.strftime("%Y-%m-%d %H:%M"), seconds=round(time.time() - start, 1))
    if where:
        os.makedirs(where, exist_ok=True)
        with open(os.path.join(where, "pc.json.new"), "w", encoding="utf-8") as f:
            json.dump(result, f, indent=1)
        os.replace(os.path.join(where, "pc.json.new"), os.path.join(where, "pc.json"))
    return result
