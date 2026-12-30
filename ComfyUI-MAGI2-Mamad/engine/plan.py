"""One plan for every card, every RAM and every clip: what waits where, and how much is computed at once. Only numbers: no card, no weights, no files.
What fits in the way of 2.1 (piece 0) gets exactly the plan it had. For the rest: the fastest that fits, by calculation. The clip is the same under every plan, bit for bit;
the bits per weight are given, never chosen here."""
import functools
from dataclasses import dataclass, field, replace
from types import SimpleNamespace

from . import loader as L, precision, settings as S
from .layout import LAYERS
from .trunk import room_size

STREAMS, REST = 49152, 18100                                      # bytes per token: four streams of 6,144 numbers in 16 bits; hidden values, expert inputs, routes and results
KEYS = 2000                                                       # what a parked token leaves on the card: its keys and values
# Card memory of a clip in bytes, the largest of the three beside its streams. whole: per token, piece: per token computed at once, visit: the streams of a waiting piece are there too.
# By Z: every tensor counted in a dry run without data, at 8 combinations of 29,000 to 454,000 tokens; from .6 GB above to .5 GB below that count. On the card, 116,087 tokens, five sizes: .12 GB above PyTorch's peak
NEED = {"experts": dict(whole=REST, piece=23e3, fixed=1.04e9, visit=False), "attention": dict(whole=16100, piece=24e3, fixed=.1e9, visit=True), "end": dict(whole=0, piece=0, fixed=1.15e9, visit=True)}
# GB that PyTorch's pool needs beside it, per kind of allocator: (nothing waits in RAM, something waits). ComfyUI starts with the first kind. Measured by Z at 116,087 tokens on a full card: the least room
# without a repeated piece (4,096 with everything waiting: 3 repeats; 2,048 not tried with 1 GB). The second kind is a guess
POOL = dict(cudaMallocAsync=(.6, 1.), native=(1.5, 1.5))
# Seconds per step on an RTX 5090. small: per token and piece, for experts and attention. long: what the square part of gpu_seconds() is too high for long clips, n * (n - 1) of it with n = tokens / 30,814.
# waiting, parked: bytes over the link per token; the card waits for them. Measured by Z: 8 layers at 116,087 tokens with five piece sizes, one step at 343,755; within 3%. parked is not measured
COST = dict(small=.345, long=.33, waiting=4 * STREAMS * LAYERS, parked=2 * REST * LAYERS)
MAMAD_GB = 2e-5                                                   # of the card per token, for Mamad-Attn in pieces beside full attention, as in session.py. By Z, from the data that a step of 343,785 tokens moved to RAM
PIECES = 43008, 32768, 24576, 16384, 12288, 8192, 6144, 4096, 2048
# What the engine can do. A plan uses nothing else; what a user or a test asks for is kept, and said
BUILT = dict(piece=True, waiting=True, parked=False, disk=True, slots=False, halves=False)
NAMES = dict(piece="computing in pieces", waiting="data that waits in RAM", parked="parked tokens", disk="layers read from the SSD in every step", slots="two slots for experts", halves="large layers in parts")
TIGHT = .3                                                        # keep_free_gb when nothing else makes the clip fit
HALVES = .6e9                                                     # what the largest layers need less if their three large matrices come one by one


@dataclass
class Plan:
    piece: int = 0                                                # tokens computed at once, 0 = the whole clip in one go
    waiting: int = 0                                              # tokens at the end of the clip whose streams wait in RAM
    parked: int = 0                                               # of these: tokens whose other data waits there too
    away: list = field(default_factory=list)                      # trunk layers in RAM
    disk: list = field(default_factory=list)                      # trunk layers read from the SSD in every step
    slots: int = L.CARD_SLOTS
    halves: bool = False                                          # the largest layers come matrix by matrix
    together: int = 1                                             # clips at once
    keep_free_gb: float = S.KEEP                                  # left alone for the screen and other programs
    share_gb: float = 0.                                          # experts that stay on the card
    stay_gb: float = 0.                                           # and in RAM
    ring_gb: float = 0.
    card_gb: float = 0.                                           # the most it uses, by calculation
    ram_gb: float = 0.
    step_s: float = 0.                                            # after the first two steps
    fits: bool = True
    why: str = ""


def clip_of(tokens, bits, clips=1, whole=None, pictures_gb=0., lora_gb=0., lora_ram_gb=0., asked=None, quality=None, levels=None, min_bits=1):
    """bits: of every step. asked (None, "rise" or bits), quality, levels, min_bits: what share_out() wants to know, if several clips may run at once."""
    return SimpleNamespace(asked=bits if levels is None else asked, quality=quality, levels=levels or [0.] * (len(bits) + 1), min_bits=min_bits, tokens=tokens, bits=list(bits), clips=clips, whole=whole, pictures_gb=pictures_gb, lora_gb=lora_gb, lora_ram_gb=lora_ram_gb)


def pc_of(card_free_gb, card_total_gb, ram_free_gb, ssd_gb_s, sizes, index, link_gb_s=25., slow=1., lock_gb=float("inf"), keep_free_gb=S.KEEP, pool_gb=None):
    """pool_gb: (nothing waits, something waits), None = what POOL says for the allocator in use."""
    return SimpleNamespace(card_free_gb=card_free_gb, card_total_gb=card_total_gb, ram_free_gb=ram_free_gb, ssd_gb_s=ssd_gb_s, sizes=list(sizes), index=index, link_gb_s=link_gb_s, slow=slow,
                           lock_gb=lock_gb, keep_free_gb=keep_free_gb, pool_gb=POOL[allocator()] if pool_gb is None else pool_gb)


def allocator():
    """The kind PyTorch was started with; asking does not start the card. ComfyUI's, if PyTorch does not say."""
    try:
        import torch
        name = torch.cuda.get_allocator_backend()
    except Exception:                                                                       # PyTorch without CUDA
        name = ""
    return name if name in POOL else "cudaMallocAsync"


# ---- what a plan needs and costs

def data_gb(tokens, piece, waiting=0, parked=0, pool_gb=POOL["cudaMallocAsync"]):
    """pool_gb: as in POOL. GB of the card for the clip itself: the largest of the experts, the attention and the end of a step."""
    if not piece:
        return S.work_gb(tokens) + S.fragments_gb(tokens)
    p, most = min(piece, tokens), []
    for name, n in NEED.items():
        away = parked if n["whole"] else 0
        visit = STREAMS * (waiting > 0) * n["visit"] + n["whole"] * (away > 0)               # a waiting piece visits the card
        most.append(n["fixed"] + n["whole"] * (tokens - away) + KEYS * away + (n["piece"] + visit) * p)
    return pool_gb[waiting > 0] + (STREAMS * (tokens - waiting) + max(most)) / 1e9


def waiting_gb(p):
    return (STREAMS * p.waiting + REST * p.parked) / 1e9


def extra_s(tokens, p, link, slow=1.):
    """Seconds per step beside gpu_seconds(), for a clip in pieces. Less than 0 for long clips with large pieces."""
    if not p.piece:
        return 0.
    n = tokens / 30814
    return slow * (COST["small"] * tokens / min(p.piece, tokens) - COST["long"] * n * max(0., n - 1)) + (COST["waiting"] * p.waiting + COST["parked"] * p.parked) / 1e9 / link


def seconds(clip, pc, plan):
    """Of one step after the first two, for one round of clips."""
    kept, read, need = plan.share_gb + plan.stay_gb, sum(pc.sizes[i] for i in plan.disk) / 1e9, clip.whole or precision.SIZE * clip.bits[-1]
    card = pc.slow * S.gpu_seconds(clip.tokens) * plan.together + extra_s(clip.tokens, plan, pc.link_gb_s, pc.slow)
    link = (need - min(need, plan.share_gb) + read + sum(pc.sizes[i] for i in plan.away) / 1e9) / pc.link_gb_s
    return max(card, (need - (1 if clip.whole else .9) * min(kept, need) + read) / pc.ssd_gb_s, link)


# ---- the search

def _today(clip, pc, wish, now):
    """The plan of 2.1, or None if the card or the RAM is too small for it."""
    from .clips import share_out
    file, card = SimpleNamespace(at={f"block.layers.{i}.x": ("I8", [], 0, n) for i, n in enumerate(pc.sizes)}), (pc.card_free_gb, pc.card_total_gb)
    keep, asked, ram, layers = now.away if now else None, wish.get("card_gb"), wish.get("ram_gb"), wish.get("trunk_layers")
    n = wish.get("together") or (1 if clip.clips == 1 or asked is not None else
                                 share_out(clip.clips, clip.tokens, file, pc.index, None, pc.ssd_gb_s, ram, 0., clip.pictures_gb, clip.quality, clip.asked, pc.slow, clip.levels, layers, keep, pc.keep_free_gb,
                                           card=card, free_ram=pc.ram_free_gb, lora_gb=clip.lora_gb, min_bits=clip.min_bits))
    try:
        share, away = S.choose_card(asked, clip.tokens + 1000, file, pc.index, None, clip.lora_gb, layers, keep, n, pc.keep_free_gb, card)
    except S.CardFull:
        return None
    away_gb = sum(pc.sizes[i] for i in away) / 1e9 + clip.lora_ram_gb
    ram = S.auto_ram(pc.index, pc.ram_free_gb, 0., clip.pictures_gb) if ram is None else ram
    need = S.host_gb(ram, pc.index, away_gb)
    if need + S.RAM_RESERVE > pc.ram_free_gb:
        return None
    stay, ring = S.split_ram(ram, pc.ssd_gb_s, pc.index, away_gb, n)
    return Plan(away=list(away), together=n, keep_free_gb=pc.keep_free_gb, share_gb=share, stay_gb=stay, ring_gb=ring, ram_gb=need, card_gb=pc.card_free_gb - pc.keep_free_gb - S.DRIVER)


def _place(clip, pc, piece, waiting, parked, slots, halves, wish):
    """The best division of trunk and experts for one way to compute: (Plan, GB missing on the card, GB missing in RAM)."""
    slot, side, asked = L.slot_size(pc.index) / 1e9, L.HEADS * pc.index["side_bytes"] / 1e9, wish.get("trunk_layers")
    free = min(pc.card_free_gb, pc.card_total_gb - S.DESKTOP - S.CONTEXT)
    room = free - (.03 + slots * slot + S.DRIVER + pc.keep_free_gb + clip.lora_gb + (wish.get("card_gb") or 0) + data_gb(clip.tokens + 1000, piece, waiting, parked, pc.pool_gb))
    ways = _ways(tuple(pc.sizes), halves)
    if asked is not None:
        ways = [w for w in ways if LAYERS - len(w[2]) == asked]
    fits = [w for w in ways if w[0] + w[1] <= room]
    on_card, moving, away = max(fits, key=lambda w: (w[0], -w[1])) if fits else min(ways, key=lambda w: w[0] + w[1])
    left, plan = room - on_card - moving, Plan(piece, waiting, parked, [], [], slots, halves, keep_free_gb=pc.keep_free_gb)
    streams, least_ring = waiting_gb(plan) + clip.lora_ram_gb, L.HOST_SLOTS * slot
    ram = min(pc.ram_free_gb - S.RAM_RESERVE, pc.lock_gb) - side - streams - least_ring
    away_gb, places = sum(pc.sizes[i] for i in away) / 1e9, 0.
    if away_gb > ram and wish.get("disk", BUILT["disk"]):                                    # layers that find no RAM are read from the SSD, small ones first, through two places as large as the largest of them
        for i in sorted(away, key=lambda i: (pc.sizes[i], i)):
            if away_gb + places <= ram:
                break
            plan.disk.append(i)
            away_gb, places = away_gb - pc.sizes[i] / 1e9, 2 * pc.sizes[i] / 1e9
    away_gb += places
    plan.away, plan.disk = [i for i in away if i not in plan.disk], sorted(plan.disk)
    spare = (min(pc.ram_free_gb - S.leave_gb(clip.pictures_gb, pc.ram_free_gb), pc.lock_gb) - side if wish.get("ram_gb") is None else wish["ram_gb"]) - streams - away_gb
    plan.ring_gb = max(least_ring, min(1.2 * pc.ssd_gb_s, 12., spare / 3))
    plan.stay_gb = min(140., max(0., spare - plan.ring_gb))
    plan.share_gb = max(0., int(left * 2) / 2) if wish.get("card_gb") is None else wish["card_gb"]
    plan.card_gb, plan.ram_gb = free - left - S.DRIVER - pc.keep_free_gb + plan.share_gb, side + streams + away_gb + plan.stay_gb + plan.ring_gb
    plan.fits = left >= 0 and ram >= away_gb - 1e-9
    plan.step_s = seconds(clip, pc, plan)
    return plan, max(0., -left), max(0., away_gb - ram)


@functools.lru_cache(8)
def _ways(sizes, halves=False):
    large = max(sizes)
    return [(stay, max((large - HALVES) / 1e9, min(room, 2 * min(sizes) / 1e9)) if halves and any(sizes[i] == large for i in away) else room, away) for stay, room, away in S._plans(sizes)]


def _fewest(clip, pc, piece, park, slots, halves, wish):
    """The fewest waiting tokens with which the clip fits on the card: each costs several copies per layer, more than anything that could take its place would save."""
    ways = [w[0] + w[1] for w in _ways(tuple(pc.sizes), halves) if wish.get("trunk_layers") in (None, LAYERS - len(w[2]))]
    free = min(pc.card_free_gb, pc.card_total_gb - S.DESKTOP - S.CONTEXT) - (.03 + slots * L.slot_size(pc.index) / 1e9 + S.DRIVER + pc.keep_free_gb + clip.lora_gb + (wish.get("card_gb") or 0) + min(ways))
    fits = lambda n: data_gb(clip.tokens + 1000, piece, min(n * piece, clip.tokens), min(n * piece, clip.tokens) if park else 0, pc.pool_gb) <= free
    if fits(0):
        return 0
    low, high = 1, -(-clip.tokens // piece)
    while low < high:
        middle = (low + high) // 2
        low, high = (low, middle) if fits(middle) else (middle + 1, high)
    return min(low * piece, clip.tokens)


def _search(clip, pc, wish, now):
    tried, can = [], lambda name: BUILT[name] and name not in wish
    for piece in [wish["piece"]] if "piece" in wish else (0, *(p for i, p in enumerate(PIECES) if p < clip.tokens or i == len(PIECES) - 1)) if BUILT["piece"] else (0,):
        for slots in [wish["slots"]] if "slots" in wish else (L.CARD_SLOTS, 2) if BUILT["slots"] else (L.CARD_SLOTS,):
            for halves in [wish["halves"]] if "halves" in wish else (False, True) if BUILT["halves"] else (False,):
                for park in (False, True) if can("parked") and piece else (False,):
                    waiting = wish["waiting"] if "waiting" in wish else _fewest(clip, pc, piece, park, slots, halves, wish) if piece and BUILT["waiting"] else 0
                    tried.append(_place(clip, pc, piece, waiting, wish.get("parked", waiting if park else 0), slots, halves, wish))
    fits = [p for p, _, _ in tried if p.fits]
    if not fits:
        return min(tried, key=lambda x: (x[1] + x[2], x[0].step_s))
    best = min(p.step_s for p in fits)
    near = [p for p in fits if p.step_s <= 1.005 * best]                                    # among equals the simplest one
    same = [p for p in fits if now and p.step_s <= 1.03 * best and (p.away, p.disk) == (now.away, now.disk)]          # a small gain is not worth reading the trunk again
    return min(same or near, key=lambda p: (p.piece > 0, p.waiting, p.halves, p.slots != L.CARD_SLOTS, -p.piece, p.step_s)), 0., 0.


def choose(clip, pc, wish={}, now=None):
    """The fastest plan that fits, or with fits=False the one that lacks least. wish: fields set by hand, kept as they are. now: the plan of the last clip."""
    plan, card, ram = None if wish.get("piece") or any(wish.get(k) for k in ("waiting", "parked", "slots", "halves", "disk")) else _today(clip, pc, wish, now), 0., 0.
    if plan is None:
        plan, card, ram = _search(clip, pc, wish, now)
        if card and BUILT["piece"] and pc.keep_free_gb == S.KEEP:                           # nothing helps: use a part of what should stay free
            closer = _search(clip, SimpleNamespace(**{**vars(pc), "keep_free_gb": TIGHT}), wish, now)
            if closer[1] < card:
                plan, card, ram = closer
    plan.step_s, plan.why = seconds(clip, pc, plan), _why(clip, pc, plan, card, ram)
    return plan


def smaller(plan, clip, pc, trunk=False):
    """The next plan when the card's memory got short during a clip, or None if there is none. pc.ram_free_gb: what is free while this plan's
    waiting data and its loader still hold their RAM.
    First at least 10% less for the clip's own data: more tokens wait in RAM, which works at once; a smaller piece comes last and counts from the next layer on. Nothing else changes, the loader
    keeps what it has. If that is not possible: the pieces that need least. trunk: then more layers leave the card, at least .5 GB at a time; away and disk change, so the loader starts anew."""
    now, held = data_gb(clip.tokens, plan.piece, plan.waiting, plan.parked, pc.pool_gb), waiting_gb(plan)
    free, least = held + max(0., pc.ram_free_gb - S.RAM_RESERVE), (now - .02, None)
    for piece in (p for p in PIECES if not plan.piece or p <= plan.piece):
        for park in (False, True) if BUILT["parked"] or plan.parked else (False,):
            for n in range(-(-plan.waiting // piece), -(-clip.tokens // piece) + 1) if BUILT["waiting"] or plan.waiting else (0,):
                waiting = min(n * piece, clip.tokens)
                p = replace(plan, piece=piece, waiting=waiting, parked=waiting if park else plan.parked)
                if waiting_gb(p) > free:
                    break
                need = data_gb(clip.tokens, p.piece, p.waiting, p.parked, pc.pool_gb)
                if need <= .9 * now:
                    return _changed(p, plan, clip, pc)
                if need < least[0]:
                    least = need, p
    if least[1]:
        return _changed(least[1], plan, clip, pc)
    if not trunk:
        return None
    off, sizes = {*plan.away, *plan.disk}, tuple(pc.sizes)
    goal = (sum(n for i, n in enumerate(sizes) if i not in off) + room_size(sizes, sorted(off))) / 1e9 - .5
    everything = SimpleNamespace(**{**vars(pc), "ram_free_gb": pc.ram_free_gb + plan.ram_gb - held, "keep_free_gb": plan.keep_free_gb})     # the loader's RAM is free again when it starts anew
    for count in sorted({LAYERS - len(w[2]) for w in _ways(sizes, plan.halves) if w[0] + w[1] <= goal}, reverse=True):
        p, _, ram = _place(clip, everything, plan.piece, plan.waiting, plan.parked, plan.slots, plan.halves, dict(trunk_layers=count, card_gb=0))
        more = {*p.away, *p.disk}
        if not ram and (sum(n for i, n in enumerate(sizes) if i not in more) + room_size(sizes, sorted(more))) / 1e9 <= goal:
            p.together, p.fits = plan.together, True
            p.step_s, p.why = seconds(clip, pc, p), _why(clip, pc, p, 0., 0.)
            return p
    return None


def _changed(p, plan, clip, pc):
    p.ram_gb += waiting_gb(p) - waiting_gb(plan)
    p.step_s, p.why = seconds(clip, pc, p), _why(clip, pc, p, 0., 0.)
    return p


def _why(clip, pc, p, card, ram):
    if p.piece >= clip.tokens:
        text = f"The whole clip is computed at once ({clip.tokens:,} tokens)" + (f", and the data of {p.waiting / clip.tokens:.0%} of them waits in RAM in between." if p.waiting else ".")
    elif p.piece:
        text = f"The clip is computed in pieces of {p.piece:,} of its {clip.tokens:,} tokens"
        text += f", and the data of {p.waiting / clip.tokens:.0%} of them waits in RAM." if p.waiting else "."
    else:
        text = f"The whole clip is computed at once ({clip.tokens:,} tokens)."
    if p.disk:
        text += f" {len(p.disk)} of {LAYERS} layers are read from the SSD in every step, because they do not fit in RAM."
    if p.keep_free_gb < pc.keep_free_gb:
        text += f" Only {p.keep_free_gb:g} GB of the card stays free for other programs."
    missing = [NAMES[k] for k, used in dict(parked=p.parked, disk=p.disk, slots=p.slots != L.CARD_SLOTS, halves=p.halves).items() if used and not BUILT[k]]
    if missing:
        text += f" Not possible yet: {', '.join(missing)}."
    if not p.fits:
        text += " By our calculation " + " and ".join(f"{max(gb, .1):.1f} GB {of}" for gb, of in ((card, "of card memory"), (ram, "of RAM")) if gb) + " is missing. Trying anyway."
    return text
