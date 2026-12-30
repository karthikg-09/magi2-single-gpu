"""Several generations in one run: each comes out bit for bit as alone, whatever the others do. Without a card: the real loader on the made-up file of
test_loader.py, the real plans and the real Model.step, with simple stand-ins for the kernels. python tests/test_together.py FOLDER"""
import contextlib, gc, os, sys, threading, types
from types import SimpleNamespace as N
import torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import tests.fake_card  # noqa
from engine import loader as L, model as M, session, settings as S, steps, together as T

torch.set_num_threads(2)
for name in ("empty_cache", "synchronize", "reset_peak_memory_stats"):
    setattr(torch.cuda, name, lambda *a: None)
torch.cuda.device = lambda d: contextlib.nullcontext()
torch.cuda.max_memory_reserved = torch.cuda.max_memory_allocated = lambda: 0
torch.cuda.mem_get_info, torch.cuda.host_memory_stats = lambda d: (int(32e9), int(34e9)), lambda: {}
torch.cuda.memory_reserved = torch.cuda.memory_allocated = lambda d: 0
torch.cuda.get_device_capability = lambda *a: (12, 0)
L.UNIT, L.HEADS, T.UNIT, root = 4096, 96, 4096, sys.argv[1]
LAYERS, D = 8, M.WIDTH
M.LAYERS = session.LAYERS = T.LAYERS = S.LAYERS = LAYERS
index = L.read_index(root)
S.check_card, S.check_experts, S.disk_speed, S.slower = lambda d: None, lambda f: index, lambda f: 7., lambda d: 1.
S.check_trunk, S.layer_sizes, S.check_ram, S.CardLimit = lambda p: "trunk", lambda f: [1] * LAYERS, lambda *a, **k: None, lambda *a: contextlib.nullcontext()
S.free_ram_gb = S.settled_ram_gb = lambda *a: 60.
S.split_ram = lambda ram, disk, index, away, clips=1: (.04, 0.)
room = [99]                                                         # GB for all clips but the largest


def choose_card(asked, tokens, file, index, device, extra=0., *a, **k):
    if extra >= room[0]:
        raise S.CardFull(0, "full", line="Trying anyway.")
    return .02, []


S.choose_card = choose_card
error, weight = torch.tensor([[.28] * 96, [.115] * 96, [.04] * 96]), torch.rand(6, 3, generator=torch.Generator().manual_seed(3))
session.make_plan = T.make_plan = lambda index, budget, least=None, kind=L.Plan: kind([1., 2., 4.], error, weight, budget, None, least)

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
    return x.sin(), torch.cat((x, x[:, :M.HEADS * 512 - D]), 1).clone() if layer.moe else None


def mm8(q, scale, w, dst=None, out=None, bm=None):
    out += q[:, :D] * w


wrong = [0]


def decode_planes(data, where, level, side):
    """[256] numbers that depend on the bits of every expert. Counts pieces that are not what the file says."""
    words, out = data.view(torch.int32), torch.zeros(256)
    for n, pieces in {1: (0,), 2: (1,), 4: (1, 2)}.items():
        mine = level == n
        for p in pieces:
            at = where[mine, p]
            assert (at >= 0).all(), "a piece that this clip needs is not there"
            got = words[at // 4]                                     # expert + 1000 piece + 10000 head
            wrong[0] += int((got % 10000 != torch.arange(256)[mine] + 1000 * p).sum())
            out[mine] += got.float() % 977 / 977 + n / 10
    return out


def add_head(weights, src, h, tok, w, counts, sizes):
    x = src[:, h]
    x.copy_(torch.tanh(x * weights.repeat(2)) + tok)
    parts = [part.float().square().view(len(part), 2, 256).sum((0, 1)) for part in x.split(sizes)]
    return torch.stack([p * (1 + 50 * (p > p.mean())) for p in parts])


M.k = N(mix=mix, mm8=mm8, quant_blocks=lambda x: (x, None), route_all=lambda src, *a: (src.mean((0, 2)), src.mean((0, 2)), src.mean((0, 2))))
M.attention, M.feed_forward, M.experts = attention, feed_forward, N(decode_planes=decode_planes, add_head=add_head)
layers = {i: N(i=i, moe=i >= 2, mixers=[(1.1, 0), (.9, 0)], router=None, bias=None, lora={}, merge=lambda: (.3,)) for i in range(LAYERS)}
embed, final = {n: (rand(4 * D, w), rand(4 * D) * .1) for n, w in (("video", 48), ("audio", 64), ("text", 5120))}, [rand(n, 4 * D) / 99 for n in (48, 64)]


def Model(file, device, check, trunk, loras=None):
    model = object.__new__(M.Model)
    model.device, model.text, model.energy, model.embed, model.final, model.layers, model.shuttle = device, {}, {}, dict(embed), final, layers, None
    for i in loras or ():
        layers[i].lora = loras[i]
    return model


session.Model = T.Model = Model
cpu, FPS = torch.device("cpu"), 12.5
comfy = sys.modules.setdefault("comfy", types.ModuleType("comfy"))
comfy.model_management = sys.modules["comfy.model_management"] = N(get_torch_device=lambda: cpu)
session.log.setLevel("CRITICAL")


class Home:
    """In the place of MAGI2HomeSampler."""
    session = None

    def _begin(self, **settings):
        return self.session, dict(dict(experts=root, trunk="trunk", ram_gb=None, fps=FPS, device=cpu, options={}), **settings)


def euler(home, text, bits, seed=7, width=64, height=48, seconds=.5, number=3, frames=None, sound=None, **more):
    work, settings = home._begin(width=width, height=height, seconds=seconds, levels=steps.schedule(number), bits=bits, **more)
    return work.run(texts[text], seed=seed, frames=frames, sound=sound, **settings)


def second_order(home, text, bits, seed=7, width=64, height=48, seconds=.5, number=2, random=False, extra=0, fail=None):
    """A sampler that asks twice per step, as ComfyUI's do when they lead. random: it also draws noise from PyTorch's common source."""
    work, settings = home._begin(width=width, height=height, seconds=seconds, levels=steps.schedule(2 * number), bits=bits)

    def drive(call):
        clip, last = M.Clip(probe, texts[0], width, height, seconds, seed, FPS, None), number + extra
        x, y = clip.video.clone(), clip.audio.clone()
        if random:
            torch.manual_seed(seed)
        for i in range(last):
            t = 1 - i / last
            d, e = call(0, x, y, t, t)
            if fail == i:
                raise ValueError("made up")
            d2, e2 = call(0, x - .1 * d, y - .1 * e, t * .9, t * .9)
            x, y = x - .05 * (d + d2), y - .05 * (e + e2)
            if random:
                x = x + .01 * torch.randn_like(x)
        return x, y
    return work.run([texts[text]], seed=seed, drive=drive, **settings)


texts, probe, B = [rand(n, 5120) / 50 for n in (5, 9, 5, 7)], Model(None, cpu, None, None), lambda b, n: [1.] + [b] * (n - 1)
probe.project(*texts)
jobs = dict(
    moose=lambda home: euler(home, 0, B(1.8, 3)),
    station=lambda home: euler(home, 1, B(2.1, 5), seed=9, width=96, height=64, seconds=1., number=5),
    chess=lambda home: second_order(home, 2, B(1.5, 4)),
    noisy=lambda home: second_order(home, 3, B(1.7, 6), seed=5, number=3, random=True),
    picture=lambda home: euler(home, 0, B(1.6, 4), number=4, frames={0: torch.ones(48, 1, 3, 4), -1: -torch.ones(48, 1, 3, 4)}, sound=torch.ones(3, 64)),
    never_low=lambda home: euler(home, 2, B(2.4, 4), number=4, min_bits=2),
    longer=lambda home: second_order(home, 1, B(1.8, 4), extra=2),
    rich=lambda home: euler(home, 3, B(3., 3), seed=1),
    fails=lambda home: second_order(home, 1, B(1.8, 6), number=3, fail=1),
)
about = dict(seconds="5 s", steps="3 steps", sampler="euler simple")


def clean():
    gc.collect()
    assert not [t.name for t in threading.enumerate() if "MAGI-2" in t.name], "threads left"


def alone(name):
    """Through the usual session."""
    home = Home()
    home.session = session.Session()
    result = jobs[name](home)
    home.session.close()
    clean()
    return result


home = Home()


def together(names, exact=True, at_once=0, check=lambda: None):
    try:
        with torch.inference_mode():                                 # as ComfyUI does
            return T.run(home, [(i + 1, jobs[n], about) for i, n in enumerate(names)], exact, at_once, None, check)
    finally:
        clean()


def equal(results, names):
    return len(results) == len(names) and all(torch.equal(a, b) for r, n in zip(results, names) for a, b in zip(r, truth[n]))


truth = {n: alone(n) for n in jobs if n not in ("fails", "longer")}
assert equal([alone("noisy")], ["noisy"]), "the stand-in itself is not steady"
assert not equal([truth["moose"]], ["picture"])

for names, at_once in ((["moose"], 0), (["moose", "station"], 0), (["station", "moose", "chess", "noisy", "picture"], 0), (["moose", "station", "chess", "noisy", "picture"], 2),
                       (["picture", "noisy", "chess"], 1), (["moose", "moose"], 0), (["never_low", "chess"], 0)):
    state = torch.get_rng_state()
    results, report = together(names, at_once=at_once)
    assert torch.equal(torch.get_rng_state(), state)
    for n, r in zip(names, results):
        assert equal([r], [n]), f"{n} in {names}, at once: {at_once}, differs from {n} alone"
    assert len(results) == len(names) and "Every clip got the bits that it would get alone." in report
    print(f"{', '.join(names)}; at once: {at_once or 'chosen'}: all as alone")
print("---", report, "---", sep="\n")

results, report = together(["rich", "station", "noisy", "chess"])
assert "2 bits instead of 1" in report and not equal(results, ["rich", "station", "noisy", "chess"])
print("more pieces than there is room for: finished, and the report says so")

truth["longer"] = together(["longer"])[0][0]
results, report = together(["moose", "longer", "station"])
assert equal(results, ["moose", "longer", "station"]) and "Generation 2 asked for more steps than planned" in report
print("a sampler that wants more passes than it said: the others are as alone, and the report names it")

results, report = together(["moose", "fails", "station"])
assert equal(results, ["moose", "station"]) and "FAILED: made up" in report
print("one fails in its second step, the others are as alone:", next(line for line in report.splitlines() if "FAILED" in line))

real = M.Model.step
for wrong_one, words in ((torch.cuda.OutOfMemoryError("made up"), "FAILED: The card ran out of memory."), (OSError("the SSD is gone"), "FAILED: the SSD is gone")):
    rounds = 0

    def step(*a):
        global rounds
        rounds += 1
        if rounds == 4:
            raise wrong_one
        return real(*a)
    M.Model.step = step
    results, report = together(["moose", "station"])
    assert equal(results, ["moose"]) and words in report, report
M.Model.step = real
assert equal(together(["moose", "station"])[0], ["moose", "station"])
print("the card or the SSD fails in round 4: the finished clip is kept")

jobs["one"] = lambda home: euler(home, 2, [1.], number=1)
truth["one"], rounds = alone("one"), 0


def step(*a):
    global rounds
    rounds += 1
    if rounds == 2:
        raise torch.cuda.OutOfMemoryError("made up")
    return real(*a)
M.Model.step = step
results, report = together(["one", "moose"])
M.Model.step = real
assert equal(results, ["one", "moose"]) and "FAILED" not in report and rounds > 4, report
print("the card is full in round 2, when one clip is finished: all start again, as alone")

for n in (1, 3, 9, 20):
    count = 0

    def check():
        global count
        count += 1
        if count > n:
            raise KeyboardInterrupt
    try:
        together(["moose", "station", "chess"], check=check)
        raise SystemExit("did not stop")
    except KeyboardInterrupt:
        pass
assert equal(together(["moose", "station"])[0], ["moose", "station"])
print("stopped at four places: no thread left, and the next run is right")

layers[3].lora = {"experts": N(heads={2, 5}, add=lambda weights, x, h, tok, w, counts, out: out.add_(.1 * x * weights.repeat(2)))}
plain, truth["moose"], truth["station"] = truth["moose"], alone("moose"), alone("station")
assert not equal([plain], ["moose"]) and equal(together(["moose", "station"])[0], ["moose", "station"])
layers[3].lora = {}
truth["moose"], truth["station"] = plain, alone("station")
print("a LoRA on the experts meets every clip's own bits: as alone")


def with_lora(strength, heads):
    """Settings of a clip with a made-up LoRA on the experts of layer 3 and behind those of layer 4."""
    return dict(loras=[dict(path="made up", strength=strength, skip=(), heads=heads)])


def load(specs, *a):
    out = {}
    for s in specs:
        if s["strength"]:
            out[3] = {"experts": N(heads=set(s["heads"]), add=lambda weights, x, h, tok, w, counts, out, f=s["strength"]: out.add_(f * x * weights.repeat(2)))}
            out[4] = {"mlp.merge_linear": N(down=lambda x, sizes: x[:, :D] * 1., up=lambda x, out, sizes, f=s["strength"]: out.add_(f * x))}
    return out


kept, T.lora.load, T.lora.size_gb = (T.lora.load, T.lora.size_gb), load, lambda specs, *a: .1 * len(specs)
jobs.update(strong=lambda home: euler(home, 0, B(1.8, 3), **with_lora(.3, (2, 5))), weak=lambda home: euler(home, 0, B(1.8, 3), **with_lora(.1, (5, 7))),
            zero=lambda home: euler(home, 0, B(1.8, 3), **with_lora(0, (5, 7))), other_sampler=lambda home: second_order(home, 1, B(1.8, 4)))
for name in ("strong", "weak", "other_sampler"):
    truth[name] = alone(name)
    for layer in layers.values():
        layer.lora = {}
truth["zero"] = truth["moose"]
assert not equal([truth["strong"]], ["weak"]) and not equal([truth["strong"]], ["moose"])
for names in (["strong", "weak"], ["moose", "strong", "other_sampler", "weak"], ["strong", "strong"], ["zero", "moose"], ["weak", "station", "zero"]):
    assert equal(together(names)[0], names), names
    if names != ["strong", "strong"]:
        assert not any(layer.lora for layer in layers.values()), "a clip's LoRA stayed on the model"
    for layer in layers.values():
        layer.lora = {}
T.lora.load, T.lora.size_gb = kept
print("other LoRAs and strengths, or none, for every clip of a run: as alone")

# the first ends early, and the two others would need more card memory together than was planned: they must run one after the other
clips, passes = [30000, 110000, 110000], [32, 16, 16]
planned = T.bytes_for(T.timetable(passes, 2), clips)
assert T.timetable(passes, 2)[0] == [0, 1] and T.bytes_for(T.timetable([14, 16], 2, [0]), clips[1:]) > planned
met, step = [], M.Model.step
M.Model.step = lambda self, clips, *a: (met.append([c.T for c in clips]), step(self, clips, *a))[1]
jobs["small, fails"], jobs["large"] = (lambda home: second_order(home, 1, B(1.8, 12), number=6, fail=1)), (lambda home: euler(home, 1, B(1.6, 4), width=160, height=96, seconds=2., number=4))
truth["large"] = alone("large")
met.clear()
assert equal(together(["small, fails", "large", "large"], at_once=2)[0], ["large", "large"])
assert len(met[0]) == 2 and max(map(len, (m for m in met if min(m) == max(m)))) == 1, met
M.Model.step = step
print("an early end does not bring two large clips together")

three = ["moose", "station", "chess"]
one, two = (together(three, exact=False)[0] for _ in range(2))
assert all(torch.equal(a, b) for r, s in zip(one, two) for a, b in zip(r, s)) and not equal(one, three)
assert equal(together(["moose"], exact=False)[0], ["moose"])
print("shared bits: the same clips in a second run, but not those from alone")

room[0] = 1e-9
results, report = together(three)
assert equal(results, three) and "1 at once" in report
room[0] = 99
print("a card with room for one: one after the other, as alone")

S.told()
room[0] = -1
results, report = together(three)
assert equal(results, three) and "1 at once" in report and "does not fit on the card by our calculation" in report and "Trying anyway" in report
room[0] = 99
print("a card with room for none: tried all the same, as alone")

# a number of clips that was typed is tried, even if the calculation finds no room for it
room[0] = 1e-9
results, report = together(three, at_once=2)
assert equal(results, three) and ", 2 at once" in report and "at_once is 2, but by our calculation there is not enough memory for 2 at once. Trying anyway." in report, report
rounds = 0


def step(*a):
    global rounds
    rounds += 1
    if rounds == 1:
        raise torch.cuda.OutOfMemoryError("made up")
    return real(*a)
M.Model.step = step
S.told()
results, report = together(three, at_once=2)
assert equal(results, three) and ", 1 at once" in report and "CHANGED: at_once: 1 instead of 2, because the card's memory ran out." in report, report
M.Model.step = real
S.told()
results, report = together(three, at_once=1)
assert equal(results, three) and "Note:" not in report and "CHANGED:" not in report
room[0] = 99
assert "Note:" not in together(three, at_once=2)[1]
print("at_once: the typed number is tried; if the card is full, fewer")

# retries, and settings without effect here
jobs["set"] = lambda home: euler(home, 0, B(1.8, 3), options=dict(retries=5, piece=4096, waiting=0, read_ahead="on"))
truth["set"], tries = truth["moose"], 0


def step(*a):
    global tries
    tries += 1
    if tries <= 5:
        raise torch.cuda.OutOfMemoryError("made up")
    return real(*a)
M.Model.step = step
results, report = together(["moose", "set"])
assert equal(results, ["moose", "set"]) and tries > 5 and "CHANGED: piece_tokens, waiting_tokens and read_ahead have no effect" in report, report
jobs["never"], tries = (lambda home: euler(home, 0, B(1.8, 3), options=dict(retries=0, piece=0, read_ahead="off"))), 0
try:
    together(["never"])
    raise SystemExit("tried again")
except S.SetupError as e:
    assert tries == 1 and "ran out of memory" in str(e)
M.Model.step = real
truth["never"] = truth["moose"]
assert equal(together(["never"])[0], ["never"]) and "Note:" not in together(["never"])[1]
print("retries is used; the report names the settings that have no effect here")

# what the attention node says about every generation
from engine import sparse


class Cheaper:
    notes = ()
    begin = lambda self, *a: None

    def __call__(self, layer, x, c, full):
        if "checked" not in self.notes:
            self.notes.append("checked")
        return full(layer, x, c)


def give(clip, choice, *more):
    if choice:
        clip.attention_note, clip.sparse = f"Attention: {choice}.", Cheaper()
    return clip


old, sparse.give, sessions_gb, session.tables_gb = sparse.give, give, session.tables_gb, lambda *a: 0.
jobs["cheaper"] = lambda home: euler(home, 0, B(1.8, 3), options=dict(attention="made up"))
truth["cheaper"] = truth["moose"]
results, report = together(["station", "cheaper"])
assert equal(results, ["station", "cheaper"]) and report.endswith("Note: Generation 2: Attention: made up.\nNote: Generation 2: checked"), report
sparse.give, session.tables_gb = old, sessions_gb
print("the report has the attention's lines of every generation")

S.told()
jobs["less RAM"], truth["less RAM"] = lambda home: euler(home, 0, B(1.8, 3), ram_gb=5., trunk_layers=3), truth["moose"]
results, report = together(["station", "less RAM"])
assert equal(results, ["station", "less RAM"]) and "CHANGED: ram_gb: auto for all, as in generation 1" in report and "CHANGED: trunk_layers: auto for all" in report, report
print("other memory settings: goes on with those of the first, and says so")

for bad, words in ((lambda h: euler(h, 0, None, width=65), "Generation 2: Width and height"), (lambda h: euler(h, 0, B(1.8, 3), experts=root + "/."), "differ in the model file"),
                   (lambda h: h._begin()[0].run([texts[0], texts[1]], 64, 48, .5, [1, 2], steps.schedule(2), FPS), "It holds 2 clips")):
    jobs["bad"] = bad
    try:
        together(["moose", "bad"])
        raise SystemExit("no error")
    except S.SetupError as e:
        assert words in str(e), e
        print("refused:", e)
assert not wrong[0], f"{wrong[0]} wrong pieces"
print("all right; no wrong piece")
