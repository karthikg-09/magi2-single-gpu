"""Loader test without a card, on a made-up file: every piece carries its own address, so a wrong copy shows up at once. All sizes are
1/96 of the real ones, so it needs little memory. python tests/test_loader.py FOLDER_FOR_THE_MADE_UP_FILE [split]
With `split` every piece has its own file, as in the public download; without it all are in planes.bin."""
import json, os, random, sys, threading, time
import torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import tests.fake_card  # noqa
from engine import loader as L
from engine.loader import Loader, Plan, Ring

torch.set_num_threads(1)
L.UNIT = 4096
root, heads, layers, sizes = sys.argv[1], 96, 6, [4096, 8192, 8192]
files = ["one.bin", "two.bin", "plus_two.bin"] if "split" in sys.argv else ["planes.bin"]
if not os.path.exists(f"{root}/index.json"):
    os.makedirs(root, exist_ok=True)
    open_files = [open(f"{root}/{name}", "wb") for name in files]
    for p, size in enumerate(sizes):             # only the five places the test looks at are written, the rest is holes
        split = len(files) > 1
        f = open_files[p if split else 0]
        f.truncate(heads * 256 * (size if split else sum(sizes)))
        for k in range(heads):
                for e in range(256):
                    for step in (0, .25, .5, .75, 1):
                        f.seek(256 * (k * size if split else k * sum(sizes) + sum(sizes[:p])) + e * size + 4 * int(step * (size // 4 - 1)))
                        f.write((e + 1000 * p + 10000 * k).to_bytes(4, "little"))
    for f in open_files:
        f.close()
    torch.arange(heads * 4096, dtype=torch.int64).to(torch.uint8).numpy().tofile(f"{root}/side.bin")
    json.dump({"heads": heads, "pieces": sizes, "levels": {"1": [0], "2": [1], "4": [1, 2]}, "side_bytes": 4096, "files": files}, open(f"{root}/index.json", "w"))
if len(files) > 1:                                  # what pieces.py finds out from the headers of the three files
    index = dict(files=[f"{root}/{name}" for name in files], at=[[(p << 40) + k * 256 * size for k in range(heads)] for p, size in enumerate(sizes)],
                 pieces=sizes, levels={"1": [0], "2": [1], "4": [1, 2]}, side_bytes=4096, side=f"{root}/side.bin", error=None, folder=None)
else:
    index = L.read_index(root)
error, pieces_of = torch.tensor([[.28] * heads, [.115] * heads, [.04] * heads]), {1: (0,), 2: (1,), 4: (1, 2)}
first_word = torch.tensor([[[e + 1000 * p + 10000 * k for p in range(3)] for e in range(256)] for k in range(heads)], dtype=torch.int32)


class Stopped(BaseException):
    pass


def clip(loader, budget, card, seed, stop_at=None, warm=0, slow=0.):
    """One clip whose use of the experts drifts from step to step, after `warm` heads were read ahead.
    Returns wrong pieces, share of a step at 1 bit that was read per step, mean bits, and the bits of every expert."""
    torch.manual_seed(seed)
    plan = Plan([1., 2., 4.], error, torch.rand(layers, 3), budget)
    use = torch.rand(layers, 16, 3, 256) ** 8 * 1000
    if warm:
        left = iter(range(warm))
        loader.warm(Plan([1., 2., 4.], error, plan.weight, budget), card, lambda: next(left, None) is not None)
    loader.start(plan, len(budget), card)
    wrong, levels = 0, []
    try:
        for r in range(len(budget)):
            for k in range(heads):
                if stop_at == (r, k):
                    raise Stopped
                bank = loader.get((2 + k // 16, k % 16))
                if slow:
                    time.sleep(slow * random.random())
                data, where, level = bank["data"].view(torch.int32), bank["where"], bank["level"]
                levels.append(level.clone())
                used = torch.stack((level == 1, level > 1, level == 4), 1)
                at, size, want = (where // 4)[used], (torch.tensor(sizes) // 4).expand(256, 3)[used], first_word[k][used]
                bad = at < 0
                for step in (0, .25, .5, .75, 1):
                    bad |= data[(at + (step * (size - 1)).long()).clamp_min(0)] != want
                wrong += int(bad.sum()) + bool((bank["side"] != loader.side[k]).any())
                loader.release()
                if k % 16 == 15:
                    plan.saw(k // 16, use[k // 16] * (1 + .5 * r * torch.rand(16, 3, 256, generator=torch.Generator().manual_seed(1000 * r + k))))
    except Stopped:
        pass
    finally:
        steps, means = loader.per_step, plan.means
        loader.stop()
    return wrong, [round(x / (heads * 256 * 4096), 2) for x in steps], means, torch.stack(levels) if levels else None


# the ring: pieces given back in order never overlap and never leave it, also when one ends exactly at the end
ring, out, rng = Ring(torch.zeros(50)), [], random.Random(1)
exact = 0
for i in range(20000):
    n = rng.randint(0, 10)
    while ring.free < n + (ring.size - ring.next if ring.next + n > ring.size else 0):
        ring.give(out.pop(0)[2])
    exact += ring.next == ring.size and n > 0
    at, back = ring.take(n)
    assert 0 <= at and at + n <= ring.size and all(at + n <= a or a + m <= at for a, m, _ in out if m and n), (at, n, out)
    out.append((at, n, back))
assert exact > 100
print(f"ring: 20000 pieces, {exact} times right after one that ended exactly at the end")

bad, tasks = 0, None
one = 96 * 256 * 4096 / 1e9                                                       # GB of a whole step at 1 bit
for ram, card, budget in ((0, 0, [1.5] * 4), (.4, 0, [1.5] * 4), (.4, .3, [1.5] * 4), (.4, .3, [2.5, 2.5, 1.25, 1.25]), (.4, .2, [1., 1.7, 1.7, 1.7]), (.8, .1, [3.9] * 6),
                          (5, 0, [4.] * 3), (.7, .5, [1.05] * 3), (.8, .1, [1., 2.05, 2.1, 2.8, 3.3, 3.5]), (.4, .2, [1., 2.25, 2.25, 4., 4.])):
    loader = Loader(index, ram * one, device="cpu", heads=heads, ring_gb=.15 * one if ram > .4 else 0.)
    card *= one
    runs = {"clip 1": {}, "clip 2": dict(seed=1), "clip 2 again": dict(seed=1), "clip 2, uneven card": dict(seed=1, slow=.002), "stopped in step 2": dict(seed=2, stop_at=(1, 7)),
            "stopped at once": dict(seed=3, stop_at=(0, 0)), "after the stops": dict(seed=3), "read ahead": dict(seed=4, warm=99), "a part read ahead": dict(seed=5, warm=6)}
    results = {n: clip(loader, budget, card, **{"seed": 0, **k}) for n, k in runs.items()}
    if ram or card:
        for i in range(25):                                                       # stops anywhere
            results["stopped 25 times"] = clip(loader, budget, card, i, stop_at=(rng.randrange(len(budget)), rng.randrange(heads)), slow=.0005 * (i % 3))
            bad += results["stopped 25 times"][0]
        results["after them"] = clip(loader, budget, card, 1)
        fds, loader.reads.fds = loader.reads.fds, type(loader.reads.fds)(*[-1] * len(files))                              # the SSD fails: an error, not a hang, and nothing wrong stays in RAM
        try:
            clip(loader, budget, card, 8)
            bad += 1
        except OSError:
            pass
        loader.reads.fds = fds
        results["after a failed read"] = clip(loader, budget, card, 1)
    loader.regions, loader.shared_for = {}, None                                    # as for a new loader
    results["read ahead, first clip"] = clip(loader, budget, card, 6, warm=99)
    same = all(torch.equal(results["clip 2"][3], v[3]) for n, v in results.items() if n in ("clip 2 again", "clip 2, uneven card", "after them", "after a failed read"))
    threads = [t.name for t in threading.enumerate() if "MAGI-2" in t.name]
    kept = [sum(r.on_card == c for r in loader.regions.values()) for c in (True, False)]
    print(f"RAM {ram}, card {card / one:.1f} (1 = all experts at 1 bit), bits {budget}: heads kept {kept}, threads left {threads}, reads left {len(loader.reads.flying)}, same bits again: {same}")
    for name, (wrong, steps, means, _) in results.items():
        print(f"   {name}: {wrong} wrong pieces, read per step {steps}, mean bits {means}")
        bad += wrong
    bad += len(threads) + len(loader.reads.flying) + (not same)
    loader.close()
    assert not loader.memory
    now = len(os.listdir("/proc/self/task")); tasks = tasks or now
    assert now <= tasks, f"{now} threads in the process, {tasks} after the first loader"
print(f"{tasks} threads in the process after every loader (the crew of readers stays)")
print("FAILED" if bad else "all pieces right")
sys.exit(bool(bad))
