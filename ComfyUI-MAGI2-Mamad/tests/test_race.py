"""Needs the card (2 GB): do a head's tables and pieces stay intact until the card has read them, however late it is? Slow work goes before
every read. python tests/test_race.py FOLDER_OF_test_loader.py        with `old` at the end: without record_stream, to see that the test finds it."""
import json, os, sys, time
import torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from engine import loader as L
from engine.loader import Loader, Plan

L.UNIT, root, heads, steps = 4096, sys.argv[1], 96, 6
if "old" in sys.argv:
    torch.Tensor.record_stream = lambda self, s: None
sizes, one, bad = json.load(open(f"{root}/index.json"))["pieces"], 96 * 256 * 4096 / 1e9, 0
error, first = torch.tensor([[.28] * heads, [.115] * heads, [.04] * heads]), torch.tensor([0, 1, 1])
for ram, card, slow in ((0., 0., 2), (.4 * one, .4 * one, 2), (0., 5 * one, 2), (.4 * one, .4 * one, 0)):
    loader = Loader(root, ram, device="cuda", threads=8, heads=heads)
    torch.manual_seed(0)
    plan, seen, wrong = Plan([1., 2., 4.], error, torch.rand(6, 3), [2.25] * steps), [], []
    request = loader._request

    def spy(r, k):
        job = request(r, k)
        if job:
            seen.append(job[0].clone())
        return job
    loader._request = spy
    use = torch.rand(6, 16, 3, 256, device="cuda") ** 8 * 1000
    loader.start(plan, steps, card)
    x = torch.randn(4096, 4096, device="cuda", dtype=torch.float16)
    for r in range(steps):
        for k in range(heads):
            bank = loader.get((2 + k // 16, k % 16))
            for _ in range(slow):
                torch.mm(x, x)
            level, where = bank["level"].clone(), bank["where"].clone()
            piece = first.cuda()[(level > 1).long()]
            at = where.gather(1, piece[:, None])[:, 0]
            words = bank["data"].view(torch.int32)[(at // 4).clamp_min(0)]
            wrong.append((words != torch.arange(256, device="cuda") + 1000 * piece + 10000 * k).sum() + (bank["side"][0] != (k * 4096) % 256).sum())
            wrong.append(level)
            loader.release()
            del bank
            if k % 16 == 15:
                plan.saw(k // 16, use[k // 16] * (1 + .3 * r))
    torch.cuda.synchronize()
    pieces, bits = sum(w.item() for w in wrong[::2]), loader.level_bits
    tables = sum(not torch.equal(w.cpu().int(), bits[s].int()) for w, s in zip(wrong[1::2], seen))
    print(f"{'without' if 'old' in sys.argv else 'with'} record_stream, {ram / one:.1f} in RAM, {card / one:.1f} on the card, slow work {slow}: "
          f"{tables} of {len(seen)} tables wrong, {pieces} wrong pieces", flush=True)
    bad += tables + pieces
    loader.stop()
    loader.close()
sys.exit(bool(bad))
