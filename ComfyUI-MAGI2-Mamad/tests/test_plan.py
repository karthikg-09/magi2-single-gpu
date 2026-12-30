"""The one plan for every card, RAM and clip: only numbers, no card and no model file. python tests/test_plan.py"""
import itertools
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from engine import clips, estimate as E, plan as P, settings as S

GB = 1.0737                                                       # a card of 24 GB has 25.8
BITS = [1.] + [1.58] * 15


def case(card, ram, width, height, seconds, clips=1, ssd=7., slow=1.6, **more):
    c = E.read_clip(dict(width=width, height=height, seconds=seconds, clips=clips, **more))
    return P.clip_of(c.tokens, BITS, clips, None, c.frames * width * height * 12 / 1e9 * (clips + 1) / 2, asked=None, quality="balanced", levels=c.levels), \
        P.pc_of(card * GB - 1.5, card * GB, ram, ssd, E.SIZES, E.INDEX, 25., slow)


def old(clip, pc):
    """What session.py of 2.1.2 did, in its order. None if it did not fit."""
    card, held = (pc.card_free_gb, pc.card_total_gb), 0.
    n = 1 if clip.clips == 1 else clips.share_out(clip.clips, clip.tokens, E.TRUNK, pc.index, None, pc.ssd_gb_s, None, held, clip.pictures_gb, "balanced", None, pc.slow, clip.levels, None, spare=S.KEEP, card=card, free_ram=pc.ram_free_gb)
    try:
        share, away = S.choose_card(None, clip.tokens + 1000, E.TRUNK, pc.index, None, 0., None, None, n, S.KEEP, card)
    except S.CardFull:
        return None
    away_gb, ram = sum(E.SIZES[i] for i in away) / 1e9, S.auto_ram(pc.index, pc.ram_free_gb, held, clip.pictures_gb)
    if S.host_gb(ram, pc.index, away_gb) + S.RAM_RESERVE > pc.ram_free_gb:
        return None
    return (n, share, away, *S.split_ram(ram, pc.ssd_gb_s, pc.index, away_gb, n))


every = list(itertools.product((8, 12, 16, 24, 32, 48, 96), (12, 28, 60, 122, 245), ((640, 368), (896, 512), (1280, 720)), (5, 10, 30), (1, 2, 4)))
before, fits = dict(P.BUILT), {}
for name, built in (("2.1", {}), ("pieces and waiting", dict(piece=True, waiting=True)), ("all", dict.fromkeys(P.BUILT, True))):
    P.BUILT.update(built)
    slowest = same = fits[name] = 0
    for card, ram, (w, h), seconds, n in every:
        clip, pc = case(card, ram, w, h, seconds, n)
        start = time.perf_counter()
        p = P.choose(clip, pc)
        slowest, was = max(slowest, time.perf_counter() - start), old(clip, pc)
        assert p.why and p.step_s > 0 and P.choose(clip, pc) == p
        if was:                                                   # what fits today runs as today
            assert p.fits and not p.piece and (p.together, p.share_gb, p.away, p.stay_gb, p.ring_gb) == was, (card, ram, w, seconds, n)
            same += 1
        assert not any(getattr(p, k) and not P.BUILT[k] for k in ("piece", "waiting", "parked", "disk", "halves")) and (p.slots == 3 or P.BUILT["slots"])
        assert p.fits or "is missing. Trying anyway." in p.why
        if p.fits:
            streams = P.waiting_gb(p)
            assert p.waiting <= clip.tokens and p.parked <= p.waiting and p.ram_gb + S.RAM_RESERVE <= ram + 1e-6 and p.card_gb <= pc.card_free_gb - S.DRIVER - p.keep_free_gb + 1e-6
            fits[name] += 1
        now = P.choose(clip, pc, now=p)
        assert (now.away, now.disk, now.piece > 0) == (p.away, p.disk, p.piece > 0)
    assert name == "2.1" and fits[name] == same or fits[name] > same
    print(f"{name}: {len(every)} cases, {same} as in 2.1.2, {fits[name]} fit; slowest choice {slowest * 1000:.0f} ms")

# set by hand: kept as it is, and said if it cannot run
clip, pc = case(32, 60, 640, 368, 5)
P.BUILT.update(before | dict(piece=True, waiting=True))
p = P.choose(clip, pc, dict(piece=4096, waiting=8192, trunk_layers=10))
assert (p.piece, p.waiting, len(p.away), p.fits) == (4096, 8192, 30, True)
p = P.choose(clip, pc, dict(piece=4096, waiting=8192, parked=8192))
assert p.parked == 8192 and "Not possible yet: parked tokens." in p.why

# Z's count of the tensors, without the pool
for tokens, piece, waiting, gb in ((342528, 43008, 0, 24.9), (342528, 43008, 172032, 16.5), (342528, 16384, 342528, 7.5), (454128, 43008, 0, 32.4), (454128, 43008, 301056, 18.6), (29328, 4096, 29328, 1.52), (29328, 2048, 29328, 1.47)):
    assert abs(P.data_gb(tokens, piece, waiting) - P.POOL["cudaMallocAsync"][waiting > 0] - gb) < .7, (tokens, piece, waiting, P.data_gb(tokens, piece, waiting))

# memory gets short: every next plan needs at least 10% less, the last one what is left to gain, and the loader keeps what it has
clip, pc = case(32, 60, 1280, 720, 10)
p, chain = P.choose(clip, pc), []
while p:
    chain.append((p.piece, p.waiting, round(P.data_gb(clip.tokens, p.piece, p.waiting, p.parked), 1)))
    after = P.smaller(p, clip, pc)
    if after:
        assert (after.away, after.share_gb, after.stay_gb, after.ring_gb, after.slots, after.together) == (p.away, p.share_gb, p.stay_gb, p.ring_gb, p.slots, p.together) and after.piece <= (p.piece or 1 << 40)
    p = after
assert len(chain) > 4 and all(b[2] <= .91 * a[2] for a, b in zip(chain, chain[1:-1])) and chain[-1][2] < chain[-2][2] and chain[-1][:2] == (2048, clip.tokens)
print("getting smaller (piece, waiting, GB):", *chain)
pc.ram_free_gb = 4.
assert all(x == 0 for x in [P.smaller(P.choose(clip, case(32, 60, 1280, 720, 10)[1]), clip, pc).waiting]), "no free RAM: nothing can wait there"
# with trunk=True layers leave the card then, one plan after the other, until none is left there
clip, pc = case(32, 60, 1280, 720, 10)
p = P.replace(P.choose(clip, pc), piece=8192, waiting=clip.tokens)
assert P.smaller(p, clip, pc).piece == 2048 and P.smaller(P.smaller(p, clip, pc), clip, pc) is None
p, many = P.replace(p, piece=2048, away=[], disk=[], ram_gb=P.waiting_gb(p)), []
while p:
    many.append(len(p.away) + len(p.disk))
    pc.ram_free_gb = 60 - p.ram_gb                                # free beside what the clip holds
    after = P.smaller(p, clip, pc, trunk=True)
    assert not after or (after.piece, after.waiting, after.share_gb, after.fits) == (2048, clip.tokens, 0., True) and after.ram_gb <= 60 and not set(after.away) & set(after.disk)
    p = after
assert many[0] == 0 and many[-1] == 40 and all(a < b for a, b in zip(many, many[1:])) and len(many) < 40, many
print("layers off the card:", *many)
# what Z measured on the card: seconds of a step (8 layers, times 5; the 30 s step) and GB of tensors
P.BUILT.update(dict.fromkeys(P.BUILT, True))
for tokens, piece, waiting, s, gb in ((116087, 43008, 0, 45.7, 9.71), (116087, 16384, 0, 47.1, 9.11), (116087, 8192, 116087, 65.9, 3.21), (116087, 4096, 116087, 70.8, 3.12), (116087, 2048, 116087, 79.8, 3.07), (343755, 43008, 0, 310.7, None)):
    n = tokens / 30814
    ours = S.gpu_seconds(tokens) - E.BITS_WORK * n * .58 + P.extra_s(tokens, P.Plan(piece=piece, waiting=waiting), 57.)
    assert abs(ours / s - 1) < .04, (piece, ours, s)
    assert gb is None or 0 < P.data_gb(tokens, piece, waiting) - P.POOL["cudaMallocAsync"][waiting > 0] - gb < .2
P.BUILT.update(before)
print("good")
