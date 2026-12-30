"""How long a clip will take, before it is made.

estimate(request) plans the clip with the sampler's own functions (settings.py, clips.py) and then counts seconds. It touches neither the card nor the weights,
so it also answers for a PC that is not there. Every number below names the run it comes from. "calculated" means that nobody has measured it: it widens the range.

Runs, all 5 s at 896 x 512, 30,814 tokens, 16 steps (V/runs.jsonl has their parts):
  strict    RTX 5090 with 22.5 GiB free, PC of 32 GB: pod_moose_24_32, pod_chess_24_32, pod_2step_a1
  whole     RTX 5090, 80 to 90 GB of RAM for the node: pod_ksampler_80, pod_i2v_90_a
  pro4500   RTX PRO 4500 with 24 GiB free, 30 GB of RAM, SSD 11.6 GB/s: fox1432, fox305, station24"""
import json
import math
import os
from types import SimpleNamespace

from . import precision, settings as S
from . import plan as whole_plan
from .layout import FPS, HEADS, LAYERS, attention_settings, first_step, lengths, with_last
from .loader import CARD_SLOTS, slot_size
from .steps import schedule
from .trunk import room_size
from .when import short_steps

# ---- what the plan needs to know about the files, so that no file must be there
INDEX = {"pieces": [393216, 786432, 786432], "side_bytes": 3616768, "levels": {"1": [0], "2": [1], "4": [1, 2]}}
# files with the same bits for every expert (one_size.py), Alisson's MAGI-2-ComfyUI: GB per step, bytes of the largest head. Read from their headers
ONE = {name: dict(gb=gb, bits=bits, slot=slot, pieces=[slot], side_bytes=16384, levels={f"{bits:g}": [0]}) for name, gb, bits, slot in (("qtip", 125.93, 2., 219021312), ("w4a8", 263.64, 4., 458096640))}
ONE_SSD = 1.15                                                                # times faster than the SSD test, perhaps because these files are read in larger pieces. One clip: 113.9 GB in 11.2 s, test 8.85 GB/s (C, 640 x 368)
LARGE, SMALL = 1265397504, 379987712                                          # bytes of the trunk's layers: the first two and the last two, the others
SIZES = [LARGE if i in (0, 1, 38, 39) else SMALL for i in range(LAYERS)]
TRUNK = SimpleNamespace(at={f"block.layers.{i}.x": ("I8", [], 0, n) for i, n in enumerate(SIZES)})
TEXT_GB = 13.7                                                                # what is read of the text encoder's file

# ---- cards: processors (what settings.slower counts), GiB, GB/s of the link as the card should reach it (calculated)
CARDS = {"RTX 5090": (170, 32, 50), "RTX PRO 4500": (82, 32, 50), "RTX PRO 6000": (188, 96, 50), "RTX PRO 5000": (110, 48, 50), "RTX PRO 4000": (70, 24, 50),
         "RTX 5090 Laptop": (82, 24, 25), "RTX 5080": (84, 16, 50), "RTX 5070 Ti": (70, 16, 50), "RTX 5060 Ti": (36, 16, 25),
         "RTX 4090": (128, 24, 25), "RTX 4000 Ada": (48, 20, 25), "A40": (84, 48, 25)}
MEASURED = {"RTX 5090": 1., "RTX PRO 4500": 14.78 / 7., "RTX PRO 4000": 21.9 / 7.}   # times slower than the RTX 5090. noahead1507 and chain1452_fox; pro4_fox158
OLDER = {"RTX 4090": 10.3 / 7., "RTX 4000 Ada": 4.6, "A40": 24.7 / 7.}          # without the waiting for the SSD: 896 x 512 with 2.0.0, next-2 and 2.1.0. Few PCs, so these cards keep the wide range
SUM = 1.02                                                                     # a real step / the sum of its kernels in "Measure this PC": 0.99 to 1.04 in six cases on four cards
TOGETHER = 2.5                                                                  # reading and computing need a little longer together than the slower one alone, most when both are equal: (a^2.5 + b^2.5)^(1/2.5). RTX 4090 and 4000 Ada, seven clips. Not seen on RTX 50 cards
SUM_RANGE = .91, 1.49                                                          # 1.22 on an RTX 4090 with older kernels, 1.49 on a quarter of an RTX PRO 6000 (perhaps too many threads). A range, until the first clip's own time counts
OWN = 1.5                                                                     # GiB that a desktop and drivers usually take. Guessed

# ---- seconds
START = .8                                                                    # from the queue to the sampler's first line. strict
SELF_TEST = 24.                                                               # once per PC. RTX 5090 22 to 30 s, RTX PRO 4000 23 s
DECODE = {"RTX 5090": 1., "RTX PRO 4500": 1.25, "RTX PRO 4000": 1.7, "RTX 4090": 1.15, "RTX 4000 Ada": 2.5}      # times slower than there: noahead1507, pro4_*, 4090_station1, ada4_station1
SSD_TEST = 1.7                                                                # settings.disk_speed, once per session
TEXT_WORK = 6.                                                                # the text encoder beside its reading, first clip of a session, from the sampler's text_seconds. RTX 5090: 1.8 s alone and warm, about 3 s more the first time, 1.4 s more beside the reading ahead
TEXT_REST = 5.4                                                               # the same where the reader itself was measured, at 3.15 GB/s
DECODE_5090 = .0057                                                           # seconds of measure.decode_seconds() on the RTX 5090
SHARE = .2                                                                    # of the SSD that the text encoder gets while the first step is read ahead. strict, from the two times above
LOCK = 1., 3.6                                                               # reserving RAM: seconds, and GB/s. Guessed, the middle of 22 clips on six PCs with 2.0.0 to 2.1.0. It varies: 52 GB took 12 to 33 s on one RTX 4090 PC, 41 GB 16 to 44 s on an A40
LOOK = 1.33e-3                                                                # card seconds of the text encoder per token of a reference and per prompt. P's 8 pictures with 2 prompts: 22.3 s for 16,700
PICTURE_S, VAE_START, ENCODE = .021, 1.5, 1.6e-5                              # seconds per million pixels to open a picture, to load the VAE, and per token that it makes: graph8 and graph8half
VAE_GB, LEFT_GB, LEFT_CARD = 1.41, .5, .3                                     # what stays in RAM and on the card after the references are encoded: 3.3 GB of RAM with the 8 pictures (1.44 GB), 22.0 -> 21.7 GiB
TRUNK_GB_S, TRUNK_WORK = 4., .8                                               # the trunk's way to the card: strict 5 s for 13 GB, whole 5.4 s for 18.7 GB, pro4500 4 to 9 s for 14 GB
FIRST = .6                                                                    # the first step, on top. strict .4, pod_U_896_1 1.1
BITS_WORK = .33                                                               # card seconds more per bit above 1.58, RTX 5090. pro4500: 14.8 s at 1.58 bits, 15.9 to 16.3 s at 3.05, where SSD and card are also about equal
# Mamad-Attn 0.3.1 against full attention, RTX 5090, ms per layer: saved per square of 10,000 picture tokens, lost per 10,000, always lost. T's table of five sizes, 15,640 to 61,200 tokens, with
# sound and text but no references; within 2 ms. By kernels: the RTX 40 set took as long as the RTX 50 set (version 0.3), the RTX 30 set ran on an RTX 5090, no older card was tried
MAMAD = {50: (4.88, 11.62, 10.81), 40: (4.88, 11.62, 10.81), 30: (4.04, 8.94, 16.95), 0: (-97.7, 0., 0.)}       # 0: plain PyTorch, from one clip of 15,640 tokens (15.0 s per step instead of 6.4). With the square of the tokens it gives 150 s per step at 1280 x 720, where a stopped run allows 75 to 190
MAMAD_LONG = 6.1, .237                                                        # clips with the table for long clips: card seconds of a whole step without a LoRA, per 30,814 tokens and per square of that, 4 layers in full. U's clip of 30 s in pieces of 16,384, LoRA taken off: 195,886 tokens 48.3 s; 344,086 tokens 97 s beside the copies of what waits in RAM
MAMAD_SEEN = 15000, 62000                                                     # picture tokens of that table
LORA_GB = .18                                                                 # of the card, told by R
LORA = .22                                                                    # card seconds per step at 30,814 tokens, linear. K's kernels of 2.3.3: +0.35 s at 61,650 tokens, +2.37 s at 343,755; before them +1.17 s at 61,650
ATTENTION, SORTING = 2.32, .56                                                # of settings.gpu_seconds, attention at 30,814 tokens: what grows with the square, and what cheaper attention adds. A's times of one layer, by 40
RESIZE = 1.9, .155, .035, 5.7                                                  # the VAE onto the card and off; per million small pixels, decoded and enlarged; per million large ones, encoded; the model off the card and back. U, 960 x 544 to 1280 x 720: 65 frames 9.2 s in all, 377 frames 41.8 s without the last part
VAE, VAE_MPX, SOUND, SAVE_MPX = 1.9, .11, 1., .025                             # decoding: whole 6.3 s for 28.9 million pixels, pro4500 7.5 to 7.8 s; U's clip of 30 s, 347 million: 41.0 s, and 9.0 s for the MP4
KEPT = {"low": (0, 0, .135, .073, .06, .05, .044, .04, .036, .033, .03, .03, .03, .03, .03, .03),              # part of what is kept that a step cannot use: strict, 10% kept
        "high": (0, 0, .208, .153, .135, .11, .10, .09, .08, .07, .067, .063, .062, .06, .06, .063)}         # whole, 82 to 86% kept
SECOND = .75                                                                  # the second step reaches only this part of the way from 1 bit to the plan's bits. All logs with means per step
TWICE = ("heun", "exp_heun_2_x0", "exp_heun_2_x0_sde", "dpm_2", "dpm_2_ancestral", "dpmpp_2s_ancestral", "dpmpp_2s_ancestral_cfg_pp", "dpmpp_sde", "dpmpp_sde_gpu", "seeds_2", "sa_solver_pece")


class DoesNotFit(S.SetupError):
    pass


def cards():
    """For a list to choose from."""
    return [{"name": name, "gb": gb, "from": "measured" if name in MEASURED else "calculated"} for name, (_, gb, _) in CARDS.items()]


def calls(steps, sampler="euler", cfg=1.):
    """How often the model computes. Counted by B with ComfyUI's own samplers and an empty model (B/samplers/calls.json)."""
    n = 2 * steps - 1 if sampler in TWICE else 3 * steps - 2 if sampler == "seeds_3" else 3 * steps - 3 if sampler == "heunpp2" else steps + 1 if sampler == "ab3" else steps
    return max(1, n) * (2 if cfg != 1 else 1)


def noise_levels(steps, shift=7., denoise=1., start=0, end=10000, leftover=False, sigmas=None, short=0):
    """The video's noise levels that are really computed, cut as KSampler (Advanced) cuts them. Other schedulers than 'simple' count as simple: for the
    time, only the first levels matter."""
    if sigmas is None:
        if not 0 < denoise <= 1:
            raise S.SetupError("Denoise: a number above 0 and up to 1.")
        sigmas = schedule(steps if denoise > .9999 else int(steps / denoise), shift, short=short if denoise > .9999 else 0)[0][-(steps + 1):]
    levels = [float(x) for x in sigmas]
    if end < len(levels) - 1:
        levels = levels[:max(0, int(end)) + 1]
        if not leftover:
            levels[-1] = 0.
    levels = levels[int(start):]
    if len(levels) < 2:
        raise S.SetupError("With these settings no step is computed.")
    return tuple(levels)


# ---- what LoRAs and cheaper attention cost

_loras = {}


def lora(path, strength=1., skip=()):
    """What the time needs to know about a LoRA file, from its header: {"rank", "matrices", "experts"}. None if its strength is 0. skip: layers left out."""
    if not strength:
        return None
    stamp = os.stat(path).st_mtime_ns
    if _loras.get(path, (None,))[0] != stamp:
        with open(path, "rb") as f:
            n = int.from_bytes(f.read(8), "little")
            header = json.loads(f.read(n)) if n < 1e8 else {}
        parts = [(k, v["shape"]) for k, v in header.items() if k != "__metadata__" and ("lora_A" in k or "lora_down" in k)]
        _loras[path] = stamp, parts
    parts = [(key, shape) for key, shape in _loras[path][1] if not any(f"layers.{i}." in key for i in skip)]
    trunk = [shape for key, shape in parts if "moe_mlp" not in key]
    return {"rank": max((shape[-2] for shape in trunk), default=0), "matrices": len(trunk), "experts": len(parts) > len(trunk)}


def lora_gb(loras):
    """GB of the card for them, from rank and matrices. loras: as for lora_seconds()."""
    return LORA_GB * (loras if isinstance(loras, (int, float)) else sum(x["rank"] / 32 * x["matrices"] / 160 for x in loras or () if x))


def lora_seconds(loras, tokens):
    """The card's extra seconds per step on an RTX 5090. Measured with one LoRA of rank 32 on 160 matrices. That nearly all of it does not depend on the rank or
    on a second LoRA is calculated. loras: a number of such LoRAs, or a list as lora() gives. LoRAs of the experts: not counted."""
    if isinstance(loras, (int, float)):
        loras = [{"rank": 32, "matrices": 160}] * int(loras)
    loras = [x for x in loras or () if x and x["matrices"]]
    if not loras:
        return 0.
    return LORA * tokens / 30814 * min(1.2, max(x["matrices"] for x in loras) / 160) * (.95 + .05 * sum(x["rank"] for x in loras) / 32)


def mamad_kernels(card):
    """Which kernels of Mamad-Attn a card takes, by its name, as mamad.card(). 0: none, so plain PyTorch."""
    name = " ".join(str(card or "").upper().replace("NVIDIA", "").replace("GEFORCE", "").split())
    if name.startswith(("RTX 50", "RTX PRO")):
        return 50
    if name.startswith(("RTX 40", "L4")) or " ADA" in name:
        return 40
    return 30 if name.startswith(("RTX 30", "RTX A", "A40", "A10")) else 0


def mamad_saved(attention, picture, card, tokens=None):
    """The seconds per step that Mamad-Attn saves an RTX 5090, below 0 where full attention is faster. Only the pairs between picture tokens change: those with sound, text and references cost the same."""
    from .sparse import LEAST
    if picture < LEAST:                                                                     # the sampler takes full attention
        return 0.
    if _long(picture) and mamad_kernels(card):
        n = (tokens or picture) / 30814
        return (S.gpu_seconds(n * 30814) - MAMAD_LONG[0] * n - MAMAD_LONG[1] * n * n) * (LAYERS - attention["full_layers"]) / 36
    square, each, always = MAMAD[mamad_kernels(card)]
    v = picture / 1e4
    return (square * v * v - each * v - always) / 1000 * (LAYERS - attention["full_layers"])


def _long(picture):
    from .mamad import LONG_FROM
    return picture >= LONG_FROM


def card_seconds(attention, i, tokens, picture, card, plan=None, link=25., even=0.):
    """(seconds that an RTX 5090 computes in step i, from 0, seconds that it waits for data from RAM), without LoRAs. plan: of plan.py, for a clip in pieces."""
    full, saved = S.gpu_seconds(tokens), attention_saved(attention, i, tokens, even, picture, card) if attention else 0.
    if not getattr(plan, "piece", 0):
        return full - saved, 0.
    more = whole_plan.extra_s(tokens, plan, link)
    wait = more - whole_plan.extra_s(tokens, SimpleNamespace(piece=plan.piece, waiting=0, parked=0), link)
    if not attention or attention["method"] != "mamad" or not mamad_kernels(card):          # spark, sol and plain PyTorch: full attention in pieces
        saved = 0.
    return full - saved + (0. if saved and _long(picture) else more - wait), wait


def attention_saved(attention, i, tokens, even=0., picture=None, card="RTX 5090"):
    """The seconds that cheaper attention saves an RTX 5090 in step i (from 0). Two parts, fitted to A's times of one layer at 30,714 and 343,755 tokens: less of the work that
    grows with the square of the tokens, and SORTING on top, which grows with the tokens. So a short clip gains much less than a long one. Sizes in between, other cards and
    whole clips: calculated. mamad: mamad_saved(). even: the noise level without the schedule's shift, for tau_noise. picture: tokens of the clip's own picture."""
    if attention["method"] == "full" or not attention["first"] <= i + 1 <= attention["last"]:
        return 0.
    if attention["method"] == "mamad":
        return mamad_saved(attention, tokens if picture is None else picture, card, tokens)
    tau, low, n = attention["tau"], attention["tau_noise"], tokens / 30814
    if 0 < low < tau:
        tau -= (tau - low) * even ** 4                                                      # as sparse.py
    left = {"spark": .025 + 1.155 * attention["keep"], "spark adaptive": .25 * math.exp(-1.04 * (tau - .9))}.get(attention["method"], .218 * math.exp(-1.35 * (tau - .9)) + .024 * attention["extra"] / 256)
    return max(0., ATTENTION * n * n * (1 - min(1., left)) - SORTING * n) * (LAYERS - attention["full_layers"]) / LAYERS


def _attention(given):
    """What the node 'MAGI-2 Home Attention' was set to, as its inputs or as its object -> plain values, or None."""
    if not given:
        return None
    if given is True:                                                                       # only known to be there
        given = {}
    get = lambda *names: next((given[n] for n in names if n in given) if isinstance(given, dict) else (getattr(given, n) for n in names if hasattr(given, n)), None)
    names = dict(tau=("tau",), tau_noise=("tau_noise",), keep=("keep",), extra_tokens=("extra_tokens", "extra"), first_step=("first_step", "first"), last_step=("last_step", "last"), full_layers=("full_layers",))
    method = get("method") or "sol"
    s, _ = attention_settings(method, **{n: get(*of) for n, of in names.items()})
    layers = s["full_layers"]
    if isinstance(layers, str):                                                             # "0, 1, 38-39"
        try:
            layers = {i for a, _, b in (part.partition("-") for part in layers.split(",") if part.strip()) for i in range(int(a), int(b or a) + 1)}
        except ValueError:
            layers = None
    return {"method": method, "tau": float(s["tau"]), "tau_noise": float(s["tau_noise"]), "extra": int(s["extra_tokens"]), "keep": float(s["keep"]), "first": int(s["first_step"]), "last": int(s["last_step"]),
            "full_layers": layers if isinstance(layers, int) else 4 if layers is None else len(layers)}


# ---- the PC

def _known(name):
    """The entry of CARDS for a name as the driver gives it."""
    name = " ".join(str(name).replace("NVIDIA", "").replace("GeForce", "").split())
    return next((k for k in sorted(CARDS, key=len, reverse=True) if name.lower().startswith(k.lower())), None)


def _this_card():
    """Name, processors, free and total GB of this PC's card, or None. Free counts what PyTorch gives back before a clip."""
    import torch
    if not torch.cuda.is_available():
        return None
    device = torch.device("cuda", torch.cuda.current_device())
    p, (free, total) = torch.cuda.get_device_properties(device), torch.cuda.mem_get_info(device)
    return p.name, p.multi_processor_count, (free + torch.cuda.memory_reserved(device)) / 1e9, total / 1e9


def link_now(where=None):
    """GB/s of the link to this PC's card, for the sampler's plan: the same number that read_pc() takes if none was typed."""
    where, this = where or folder(), _this_card()
    own = _read(os.path.join(where, "pc.json")).get("pcie_gb_s") if where else None
    return own or float(CARDS.get(this and _known(this[0]), (0, 0, 25))[2])


def cores():
    """Processor cores that this process may really use: a container can have a limit far below what the machine shows."""
    found = [os.cpu_count() or 1]
    try:
        found.append(len(os.sched_getaffinity(0)))
    except AttributeError:                                                                  # Windows
        pass
    for path, second in (("/sys/fs/cgroup/cpu.max", None), ("/sys/fs/cgroup/cpu/cpu.cfs_quota_us", "/sys/fs/cgroup/cpu/cpu.cfs_period_us")):
        try:
            with open(path) as f:
                words = f.read().split()
            if second:
                with open(second) as f:
                    words += f.read().split()
            if float(words[0]) > 0:
                found.append(float(words[0]) / float(words[1]))
        except (OSError, ValueError, IndexError):                                           # "max": no limit
            pass
    return round(min(found), 1)


def folder():
    try:
        import folder_paths
        return os.path.join(folder_paths.get_user_directory(), "magi2_home")
    except ImportError:
        return None


def _read(path):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def read_pc(typed, files=None, where=None, held=0., last=None):
    """Every value with where it comes from: typed, measured, read, guessed. And the same as plain numbers.
    last: the line of the last finished clip."""
    seen, own = {}, _read(os.path.join(where, "pc.json")) if where else {}
    this = None if typed.get("card") else _this_card()

    def put(key, *choices):
        value, source = next(((v, s) for v, s in ((typed.get(key), "typed"), *choices) if v is not None), (None, "guessed"))
        seen[key] = {"value": round(value, 2) if isinstance(value, float) else value, "from": source}
        return value

    name = put("card", (this and this[0], "read"))
    known = _known(name) if name else None
    if typed.get("card") and not known:
        raise S.SetupError(f"The card '{name}' is not known. Known are: {', '.join(CARDS)}.")
    processors, gib, link = CARDS[known] if known else (this[1] if this else None, None, 25)
    total = this[3] if this else gib * 1.0737 if gib else None
    free = put("card_free_gb", (this and this[2], "read"), (gib and (gib - OWN) * 1.0737, "guessed"))
    if total is None and free is not None:
        total = next((g * 1.0737 for g in (8, 12, 16, 24, 32, 48, 96) if free <= g * 1.0737 + .1), free)
    speed = put("card_speed", (own["card_speed"] / SUM if own.get("card_speed") and not typed.get("card") else None, "measured"), (processors and 1 / {**OLDER, **MEASURED}.get(known, S.slower(None, processors)), "read" if known in MEASURED else "guessed"))
    ram = put("ram_free_gb", (S.free_ram_gb() + held, "read"))
    first = files[0] if files else None
    path = os.path.realpath(first[0] if isinstance(first, (list, tuple)) else first) if first else None
    disk = put("ssd_gb_s", (S._speeds.get(path), "measured"), (last and last.get("auto_disk") is not False and last["disk"] or None, "measured"), (own.get("ssd_gb_s"), "measured"), (3.5, "guessed"))
    wire = put("pcie_gb_s", (own.get("pcie_gb_s"), "measured"), (float(link), "guessed"))
    lock = put("lock_gb_s", (own.get("lock_gb_s"), "measured"), (LOCK[1], "guessed"))
    for key, value, high in (("card_free_gb", free, 1000), ("ram_free_gb", ram, 10000), ("ssd_gb_s", disk, 100), ("pcie_gb_s", wire, 1000), ("card_speed", speed, 100), ("lock_gb_s", lock, 1000)):
        if value is not None and (not isinstance(value, (int, float)) or not 0 < value <= high):
            raise S.SetupError(f"{WORDS[key]}: a number above 0 and up to {high}, not {value}.")
    seen["card"]["calculated"] = name is not None and known not in MEASURED
    put("cpu_cores", (cores() if not typed.get("card") else None, "read"))                  # shown only: how much it matters was not measured
    seen["ram_gb"] = {"value": typed.get("ram_gb") or 0, "from": "typed"}
    if own.get("measured_at"):
        seen["measured_at"] = own["measured_at"]
    mine = own if not {"card", "card_speed", "pcie_gb_s"} & {k for k, v in typed.items() if v is not None} else {}
    beside, load, decode = mine.get("beside_copy", 1.), mine.get("load_gb_s") if typed.get("ssd_gb_s") is None else None, mine.get("decode_s")
    return seen, SimpleNamespace(beside=max(1., beside), load=load, decode=decode and decode / DECODE_5090, card=known or name, free=free, total=total, speed=speed, ram=ram, disk=disk, link=wire, lock=lock, ram_gb=typed.get("ram_gb") or None)


# ---- what finished clips teach. The sampler writes one line per clip to runs.jsonl, see report.py

NEUTRAL = dict(ssd=1., card=1., load=1., text=1., decode=1.)
_lines = {}


def _finished(where, part=0):
    """What the last 60 lines say, read again only when the file has changed. part 0: the clips, 1: their decoding."""
    path = os.path.join(where or "", "runs.jsonl")
    try:
        stamp = os.stat(path).st_mtime_ns, os.path.getsize(path)
        if _lines.get(path, (None,))[0] != stamp:
            with open(path, encoding="utf-8") as f:
                rows = f.readlines()[-60:]
            _lines[path] = stamp, [r for r in map(_line, rows) if r], [r for r in map(_decoded, rows) if r]
        return _lines[path][1 + part]
    except OSError:
        return []


def _line(text):
    try:
        r = json.loads(text)
        return r if not r.get("attention") and not r.get("small") and not r.get("piece") and not r.get("layers_from_ssd") and r["tokens"] > 0 and r["disk"] > 0 and r["rows"] and all(len(row) == 4 for row in r["rows"]) else None
    except (ValueError, KeyError, TypeError):
        return None


def _decoded(text):
    try:
        r = json.loads(text)
        return r if r["part"] == "decode" and r["decode_seconds"] > 0 and r["width"] * r["height"] * r["frames"] > 0 else None
    except (ValueError, KeyError, TypeError):
        return None


def _middle(values):
    values = sorted(values)
    return values[len(values) // 2] if len(values) % 2 else sum(values[len(values) // 2 - 1:len(values) // 2 + 1]) / 2


def hinder(card, own):
    """How much reading and computing hinder each other on this PC: learned, or 1 on RTX 40 and older cards and 0 on newer ones."""
    return own["both"] if "both" in own else float(card in OLDER)


def pace(read, card, both):
    """Seconds of a step that reads and computes at the same time. both: see hinder()."""
    slower = max(read, card)
    return slower + both * ((read ** TOGETHER + card ** TOGETHER) ** (1 / TOGETHER) - slower)


def _taught(r, speed):
    """How many times slower than calculated this clip's parts were. The line says how long the card stood still in every step: where it hardly did, the step shows
    the card's own speed, otherwise the SSD's."""
    n, size, out = r.get("clips") or 1, r["tokens"] / 30814, {}
    disk, card, both, old = [], [], [], _known(r.get("card")) in OLDER
    for bits, gb, took, waited in r["rows"][2:] or r["rows"][1:]:
        read, work = gb / r["disk"] / (ONE_SSD if r.get("asked_bits") == "file" else 1.), n / speed * (S.gpu_seconds(r["tokens"]) + lora_seconds(r.get("loras") or 0, r["tokens"]) + bits_work(bits, r.get("asked_bits") == "file", size))
        if took <= 0:
            continue
        busy = took if waited < .1 * took else max(.05 * took, took - waited)
        card.append(busy / work)
        if read > busy or waited > .5 * took:                                               # the SSD set the pace. Otherwise the waiting says only how much both hinder each other
            disk.append(((took ** TOGETHER - busy ** TOGETHER) ** (1 / TOGETHER) if old and waited else took) / read if read > 0 else 1.)
        elif read > .5 * busy:
            both.append(max(0., took - busy) / (pace(read, busy, 1.) - busy))
    for key, values in (("ssd", disk), ("card", card), ("both", both)):
        if values:
            out[key] = min(3., _middle(values)) if key == "both" else _middle(values)
    return out


def learn(lines, card, speed):
    """Factors on the calculated seconds, from the last five clips that this card made and that say something about a part. They go on top of what was measured or
    calculated, so finished clips count more than everything else."""
    found = {}
    for r in reversed([r for r in lines if _known(r.get("card")) == card or r.get("card") == card]):
        for key, value in _taught(r, speed).items():
            if len(found.setdefault(key, [])) < 5:
                found[key].append(value)
    return {key: min(8., max(0. if key == "both" else .3, _middle(v))) for key, v in found.items()}


def learn_around(lines, decoded, pc, ssd):
    """The same for reading the prompt and for decoding. The line doesn't say whether the RAM was still reserved while the text encoder ran, so the nearer of both counts."""
    text, decode = [], []
    for r in lines:
        took, ahead = r.get("text_seconds"), r.get("read_ahead")
        if not isinstance(took, (int, float)) or took <= 0 or not ahead or r.get("ref_tokens") or r.get("ref_pictures") or str(r.get("nodes", "3")) < "2.2":          # before 2.2.0 the text encoder read nearly three times as much, and the line doesn't say how much the text encoder saw
            continue
        then = SimpleNamespace(**{**vars(pc), "disk": r["disk"], "own": {**NEUTRAL, "ssd": ssd}, "new": False})
        stay, away = r.get("stay") or 0., r.get("away_gb") or 0.
        p = SimpleNamespace(early=bool(ahead[0]), stay=stay, away_gb=away, bits=[r["rows"][0][0]], need=stay + away + (r.get("ring") or 0.) + (r.get("side") or 0.))
        ratios = [took / before(SimpleNamespace(warm=warm, same_prompt=False, texts=1, self_test=False, reference_text=0, reference_gb=0), then, p)[0]["text"] for warm in (False, True)]
        text.append(min(ratios, key=lambda x: abs(math.log(x))))
    for r in decoded:
        if _known(r.get("card")) == pc.card or r.get("card") == pc.card:
            decode.append(r["decode_seconds"] / decoding(pc.decode, pc.card, 1 / pc.speed, r["width"] * r["height"] * r["frames"] / 1e6))
    return {key: min(8., max(.3, _middle(v[-5:]))) for key, v in (("text", text), ("decode", decode)) if v}


# ---- the clip

DEFAULTS = dict(width=896, height=512, seconds=5., fps=FPS, latent_frames=None, steps=16, quality="balanced", bits=None, min_bits="auto", clips=1, sampler="euler", cfg=1., same_negative=False,
                denoise=1., start_at_step=0, end_at_step=10000, leftover_noise=False, sigmas=None, loras=0, short=0, attention=None, first_frame=False, last_frame=False, text_tokens=None, small_steps=0, small_scale=.75, small=None,
                reference_tokens=0, reference_text=0, reference_mp=0., reference_gb=0., begun=False, texts=1, self_test=True, decode=True, warm=False, read_ahead="auto", same_prompt=False, video_shift=7., audio_shift=3., trunk_layers=None, card_gb=None, keep_free_gb=None, weights=None, piece=None, waiting=None, disk=None)
STILL = 2                                                                     # frames that the sampler adds and the decoder drops, see nodes.py
WORDS = dict(width="Width", height="Height", seconds="Length in seconds", fps="Frames per second", steps="Steps", clips="Clips at once", latent_frames="Latent frames", card_free_gb="Free card memory in GB",
             ram_free_gb="Free RAM in GB", ssd_gb_s="SSD speed in GB/s", pcie_gb_s="Speed between RAM and card in GB/s", card_speed="Speed of the card", lock_gb_s="Speed of reserving RAM in GB/s",
             video_shift="Video shift", audio_shift="Audio shift", text_tokens="Tokens of the prompt", reference_tokens="Tokens of the references")


def _tokens(c):
    """Length and tokens as 'MAGI-2 Home Empty Latent' makes them. The plan is made for a prompt of S.TEXT tokens, as in the sampler; the card computes the real ones."""
    tail = int(c.fps == 25)
    first = c.latent_frames or (with_last(c.seconds * c.fps, c.first_frame) if c.last_frame else lengths(c.seconds + (STILL + tail) / c.fps, c.fps))[0]
    c.frames = (first - 1) * 4 + 1 + tail
    if c.latent_frames:
        c.seconds = (c.frames - STILL - tail) / c.fps
    c.video = first * (c.width // 16) * (c.height // 16)
    own = c.video + lengths(c.frames / c.fps, c.fps)[1] + int(c.reference_tokens or 0)
    c.tokens, c.work = own + S.TEXT, own + int(S.TEXT if c.text_tokens is None else c.text_tokens)
    c.pixels, c.sizes = c.width * c.height * c.frames / 1e6, []
    for few, scale in sorted(((int(k), float(x)) for k, x in c.wanted if k and k > 0), key=lambda some: some[0]):        # as small.choose()
        from .small import size_for
        (w, h), few = size_for(c.width, c.height, scale), min(few, c.steps - 1)
        if few < 1 or (w, h) == (c.width, c.height) or c.sizes and (few == c.sizes[-1].steps or w < c.sizes[-1].width):
            continue
        if c.sizes and (w, h) == (c.sizes[-1].width, c.sizes[-1].height):
            c.sizes.pop()
        video = first * (w // 16) * (h // 16)
        c.sizes.append(SimpleNamespace(steps=few, width=w, height=h, video=video, work=c.work - c.video + video, pixels=w * h * c.frames / 1e6))
    c.last = c.sizes[-1] if c.sizes else None                                                 # the last small size: from there the VAE enlarges the clip
    return c


def change(c, **values):
    if "seconds" in values:
        values.setdefault("latent_frames", None)
    return _tokens(SimpleNamespace(**{**vars(c), **values}))


def _number(name, value, low, high):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not low <= value <= high:
        raise S.SetupError(f"{WORDS[name]}: a number from {low:g} to {high:g}, not {value}.")


def _least(c):
    """(bits that every expert gets at least, whether that also raises bits that the user typed). Told by R: with a LoRA for few steps, experts of 1 bit make rainbow
    streaks. To be replaced by settings.least_bits(), once the sampler has it."""
    if str(c.min_bits) != "auto":
        if str(c.min_bits) not in ("1", "2", "4", "1.0", "2.0", "4.0"):
            raise S.SetupError(f"min_bits: auto, 1, 2 or 4, not '{c.min_bits}'.")
        return float(c.min_bits), True
    even = [x / (c.video_shift - (c.video_shift - 1) * x) for x in c.levels]                  # the size of the steps, not their number: some samplers call the model twice per step
    few = max(abs(a - b) for a, b in zip(even, even[1:])) > 1 / 9.5
    return (2. if c.loras and few else 1.), False


def read_clip(wish):
    c = SimpleNamespace(**{**DEFAULTS, **{k: v for k, v in wish.items() if k in DEFAULTS and v is not None}})
    for key, low, high in (("width", 16, 16384), ("height", 16, 16384), ("seconds", .01, 3600), ("fps", 1, 120), ("steps", 1, 10000), ("clips", 1, 4096), ("video_shift", .01, 1000), ("audio_shift", .01, 1000),
                           ("reference_tokens", -1e4, 1e6), ("reference_text", -1, 1e8), ("reference_mp", -1, 1e8), ("reference_gb", -1, 1e6)):
        _number(key, getattr(c, key), low, high)
    for key, high in (("latent_frames", 100000), ("text_tokens", 1e6)):
        if getattr(c, key) is not None:
            _number(key, getattr(c, key), 1, high)
    c.width, c.height, c.steps, c.clips = int(c.width), int(c.height), int(c.steps), int(c.clips)
    c.wanted = [tuple(some) for some in (c.small if c.small is not None else [(c.small_steps or 0, c.small_scale)])]        # (steps from the start of the clip, scale) of every Small Steps node
    if c.width % 16 or c.height % 16:
        raise S.SetupError(f"Width and height must be multiples of 16, not {c.width} x {c.height}.")
    if c.quality not in S.QUALITY:
        raise S.SetupError(f"Quality: one of {', '.join(S.QUALITY)}, not '{c.quality}'.")
    c.sampler, c.attention = c.sampler.removeprefix("sample_"), _attention(c.attention)
    if c.sampler == "dpm_adaptive":
        raise S.SetupError("dpm_adaptive chooses its own number of steps, so its time cannot be estimated.")
    passes = 2 if c.cfg != 1 and not c.same_negative else 1                                 # a negative prompt equal to the positive one costs nothing
    levels = noise_levels(c.steps, c.video_shift, c.denoise, c.start_at_step, c.end_at_step, c.leftover_noise, c.sigmas, c.short)
    c.steps = len(levels) - 1
    if c.attention and not c.attention["first"]:
        c.attention["automatic"] = True
        c.attention["first"] = first_step(c.attention["method"], c.steps, bool(c.loras), c.short)
    single = calls(c.steps, c.sampler)
    per, last = max(1, round(single / c.steps)), c.steps - 1
    c.calls, c.at = single * passes, [min(last, i // passes // per) for i in range(single * passes)]              # at: the step of every pass
    c.levels = [levels[min(last, -(-(i // passes) // per))] for i in range(c.calls)] + [levels[-1]]
    if c.levels[0] == c.levels[-1] or len(set(c.levels)) == 1:
        raise S.SetupError("The noise levels must fall.")
    c.fixed = S.fixed_bits("auto" if c.bits is None else str(c.bits), c.calls, levels[0])
    if c.weights is not None and c.weights not in ONE:
        raise S.SetupError(f"weights: one of {', '.join(ONE)}, not '{c.weights}'.")
    c.one = ONE.get(c.weights)
    c.least, c.raised = _least(c)
    c.read_ahead = {True: "on", False: "off"}.get(c.read_ahead, c.read_ahead)
    if c.read_ahead not in ("auto", "on", "off"):
        raise S.SetupError(f"read_ahead: auto, on or off, not '{c.read_ahead}'.")
    return _tokens(c)


# ---- the same request from the real objects, while a workflow runs

def _length(text):
    """Tokens of an encoded prompt, the mean if there are several: ComfyUI's CONDITIONING, or what the text nodes of other MAGI-2 packs give."""
    if isinstance(text, dict):
        text = text.get("texts") or [text["text"]]
    if isinstance(text, (list, tuple)):
        sizes = [_length(part[0] if isinstance(part, (list, tuple)) else part) for part in text]
        return round(sum(sizes) / len(sizes))
    return int(text.shape[-2])


def _same(a, b):
    import torch
    first = lambda text: text[0][0] if isinstance(text, (list, tuple)) else text
    a, b = first(a), first(b)
    return a is b or torch.is_tensor(a) and torch.is_tensor(b) and a.shape == b.shape and torch.equal(a, b)


def request(model, positive=None, latent=None, negative=None, sigmas=None, sampler=None, references=None, **settings):
    """({"clip", "pc"} for estimate(), (experts, trunk)) from what the sampler gets. model: from 'MAGI-2 Home Load Model', with its LoRAs and its attention, or the
    MODEL of 'MAGI-2 Home for KSampler'. positive, negative: encoded prompts. latent: a LATENT. sampler: its name or a SAMPLER. references: MAGI2_REF_LATENTS.
    settings: more keys of DEFAULTS, such as steps, cfg, denoise, quality and bits."""
    clip = {k: v for k, v in settings.items() if k in DEFAULTS and v is not None}
    if not isinstance(model, dict):                                                         # ComfyUI's MODEL
        inside, levels = model.model.settings, model.get_model_object("model_sampling")
        clip = {**{k: inside[k] for k in ("quality", "bits", "audio_shift")}, "video_shift": float(getattr(levels, "shift", 7.)), "read_ahead": "off", **clip}
        model = inside["model"]
    for key, value in (("trunk_layers", model.get("trunk_layers")), ("card_gb", model.get("card_gb")), ("read_ahead", (model.get("options") or {}).get("read_ahead")), ("attention", model.get("attention") or (model.get("options") or {}).get("attention")),
                       ("keep_free_gb", (model.get("options") or {}).get("keep_free_gb")), ("min_bits", (model.get("options") or {}).get("min_bits", model.get("min_bits"))),
                       *((k, (model.get("options") or {}).get(k)) for k in ("piece", "waiting", "disk"))):
        if value is not None:
            clip.setdefault(key, value)
    if model.get("small"):
        some = model["small"]
        clip["small"] = [(one.steps, one.scale) for one in (some if isinstance(some, (list, tuple)) else [some])]
    loras = [lora(str(x["path"]), x.get("strength", 1.), x.get("skip", ())) for x in model.get("loras") or ()]
    if any(loras):
        clip["loras"] = [x for x in loras if x]
        clip.setdefault("short", short_steps(model["loras"]))
    if clip.get("bits") == "auto":
        del clip["bits"]
    if positive is not None:
        clip["text_tokens"] = _length(positive)
        if negative is not None and clip.get("cfg", 1) != 1:
            clip["same_negative"] = _same(positive, negative)
            if not clip["same_negative"]:
                clip["text_tokens"] = round((clip["text_tokens"] + _length(negative)) / 2)
    if latent is not None:
        x = latent["samples"]
        video, sound = x.unbind()[:2] if getattr(x, "is_nested", False) else (x, None)
        clips, _, frames, rows, columns = video.shape
        clip.update(clips=int(clips), latent_frames=int(frames), height=int(rows) * 16, width=int(columns) * 16)
        clip["fps"] = FPS if sound is None else next((f for f in (12.5, 25.) if lengths(((frames - 1) * 4 + 1 + (f == 25)) / f, f) == (frames, sound.shape[2])), FPS)
    if sigmas is not None:
        clip["sigmas"] = [float(x) for x in (sigmas.flatten().tolist() if hasattr(sigmas, "flatten") else sigmas)]
    if sampler is not None:
        clip["sampler"] = (sampler if isinstance(sampler, str) else getattr(getattr(sampler, "sampler_function", None), "__name__", "euler").removesuffix("_function")).removeprefix("sample_")
    if references is not None:
        clip["reference_tokens"] = sum(len(a) for a in references["ref_audios"]) + sum(x[0].numel() for x in (*references["ref_images"], *references["ref_videos"]))
    return {"clip": clip, "pc": {k: model[k] for k in ("ram_gb", "ssd_gb_s") if model.get(k)}}, (model.get("experts"), model.get("trunk"))


def text_tokens(prompt):
    """Tokens of a prompt that is still text, as our text encoder will count them. None if that cannot be told."""
    try:
        from .text import MODEL, WIDTH, _qwen, token_ids
        if "tokenizer" not in _loras:
            _loras["tokenizer"] = _qwen()[0].Qwen35Tokenizer(embedding_size=WIDTH, embedding_key=MODEL).tokenizer
        return len(token_ids(_loras["tokenizer"], prompt)[0])
    except Exception:                                                                       # an empty prompt, or an older ComfyUI: the sampler says what is wrong
        return None


def _raise(c, typed, choose):
    return typed if typed and not c.raised else [max(b, c.least) for b in typed or choose()]


def plan(c, pc, together=None, bits=None, pictures=None, others=None):
    """What the sampler would choose: session.prepare() with the numbers of this PC, or of another. together, bits, pictures (GB of finished ones in RAM), others (tokens of the other generations on the card): decided already, see mixed()."""
    index = c.one or INDEX
    card, slow = (pc.free, pc.total), 1 / pc.speed
    pictures = pictures or c.frames * c.width * c.height * 12 / 1e9 * (c.clips + 1) / 2
    bits, spare = [c.one["bits"]] * (len(bits) if bits and bits != "rise" else c.calls) if c.one else bits or c.fixed, S.KEEP if c.keep_free_gb is None else c.keep_free_gb
    if others is None:
        return _whole(c, pc, index, bits, slow, spare, pictures, together or (1 if c.clips == 1 or c.card_gb is not None or c.sampler != "euler" or c.cfg != 1 else None))
    together = together or 1
    try:
        share, away = S.choose_card(c.card_gb, c.tokens + 1000, TRUNK, index, None, lora_gb(c.loras) + _tables(c, together) + 93e3 * (others or 0) / 1e9, c.trunk_layers, clips=together if others is None else 1, spare=spare, card=card)
    except S.CardFull as e:
        raise DoesNotFit(str(e).split(" Close other")[0].rstrip(".")) from None
    away_gb = sum(SIZES[i] for i in away) / 1e9
    ram = pc.ram_gb if pc.ram_gb is not None else S.auto_ram(index, pc.ram, 0., pictures)
    need = S.host_gb(ram, index, away_gb)
    if need + S.RAM_RESERVE > pc.ram:
        raise DoesNotFit(f"Not enough free RAM: this needs {need:.0f} GB and leaves {S.RAM_RESERVE:.0f} GB for the rest, but only {pc.ram:.0f} GB is free")
    stay, ring = S.split_ram(ram, pc.disk, index, away_gb, together)
    early = S.ahead_now(c.read_ahead, ram, index, away_gb, free=pc.ram, text_gb=S.TEXT_OWN)[0] and not c.same_prompt
    budget = bits if c.one else _raise(c, None if bits == "rise" else bits, lambda: S.choose_bits(c.tokens, pc.disk, stay + share, c.quality, slow, c.levels, bits == "rise", together))
    on_card = sum(SIZES) / 1e9 - away_gb + room_size(SIZES, away) / 1e9 + .53 + CARD_SLOTS * slot_size(index) / 1e9 + (S.work_gb(c.tokens, together) if others is None else S.work_gb(c.tokens) + 93e3 * others / 1e9) + share
    return SimpleNamespace(card=pc.card, whole=c.one and c.one["gb"], index=index, decode=getattr(pc, "decode", None), own=getattr(pc, "own", NEUTRAL), early=early, share=share, away=away, away_gb=away_gb, stay=stay, ring=ring, bits=budget, together=together, need=need, card_gb=on_card + S.fragments_gb(S.together_tokens(c.tokens + 1000, together)) + S.CONTEXT, slow=slow)


def _tables(c, clips=1):
    """GB of the card for Mamad-Attn's tables."""
    if not c.attention or c.attention["method"] != "mamad":
        return 0.
    from .sparse import tables_gb
    return tables_gb(c.tokens, clips, getattr(c, "reference_tokens", 0) or 0)


def _whole(c, pc, index, bits, slow, spare, pictures, together):
    """The plan of one kind of clip: plan.choose(), as in the session."""
    fixed = bits if bits and bits != "rise" else None
    usual = _raise(c, fixed, lambda: S.choose_bits(c.tokens, pc.disk, 0., c.quality, slow, c.levels)) if not c.one else fixed
    clip = whole_plan.clip_of(c.tokens, usual, c.clips, c.one and c.one["gb"], pictures, lora_gb(c.loras), asked=bits, quality=c.quality, levels=c.levels, min_bits=1 if c.one or fixed and not c.raised else c.least)
    wish = {k: v for k, v in dict(together=together, trunk_layers=c.trunk_layers, card_gb=c.card_gb, ram_gb=pc.ram_gb, piece=c.piece, waiting=c.waiting if c.piece else None, disk=False if c.one else c.disk).items() if v is not None}              # disk: as session._other_way, these files are not read layer by layer
    tabled = SimpleNamespace(**{**vars(clip), "lora_gb": clip.lora_gb + _tables(c, c.clips)})                   # in pieces there are no tables
    p = whole_plan.choose(tabled, whole_plan.pc_of(pc.free, pc.total, pc.ram, pc.disk, SIZES, index, pc.link, slow, keep_free_gb=spare), {**wish, "piece": 0} if (cheaper := bool(c.attention) and c.attention["method"] != "full") else wish)
    if cheaper and (c.piece or not p.fits):                                               # as in the session
        if c.attention["method"] == "mamad" and mamad_kernels(pc.card):
            clip = SimpleNamespace(**{**vars(clip), "lora_gb": clip.lora_gb + whole_plan.MAMAD_GB * c.tokens})
        q = whole_plan.choose(clip, whole_plan.pc_of(pc.free, pc.total, pc.ram, pc.disk, SIZES, index, pc.link, slow, keep_free_gb=spare), wish)
        p = q if q.piece else p
    if not p.fits:
        raise DoesNotFit(p.why.split("By our calculation ")[-1].split(". Trying")[0])
    size = lambda layers: sum(SIZES[i] for i in layers) / 1e9
    budget = usual if bits != "rise" else _raise(c, None, lambda: S.choose_bits(c.tokens, pc.disk, p.stay_gb + p.share_gb, c.quality, slow, c.levels, True, p.together))
    away_gb = size(p.away)
    early = S.ahead_now(c.read_ahead, p.stay_gb + p.ring_gb + away_gb + whole_plan.waiting_gb(p), index, away_gb, free=pc.ram, text_gb=S.TEXT_OWN)[0] and not c.same_prompt
    return SimpleNamespace(card=pc.card, whole=c.one and c.one["gb"], index=index, decode=getattr(pc, "decode", None), own=getattr(pc, "own", NEUTRAL), early=early, share=p.share_gb, away=p.away, away_gb=away_gb, disk_gb=size(p.disk),
                           stay=p.stay_gb, ring=p.ring_gb, bits=budget, together=p.together, need=p.ram_gb, slow=slow, extra=whole_plan.extra_s(c.tokens, p, pc.link, slow) if p.piece else 0., link=pc.link, chosen=p,
                           card_gb=p.card_gb if p.piece else p.share_gb + size(set(range(LAYERS)) - set(p.away) - set(p.disk)) + room_size(SIZES, [*p.away, *p.disk]) / 1e9 + .53 + p.slots * slot_size(index) / 1e9 + S.work_gb(c.tokens, p.together)
                           + S.fragments_gb(S.together_tokens(c.tokens + 1000, p.together)) + S.CONTEXT)


# ---- seconds

def reads(bits, stay, share, ahead, warm=False, whole=None):
    """(GB read, GB needed) of every step. ahead: GB of the first step that were read while the text was encoded.
    warm: the last clip's experts are still in RAM."""
    if whole:                                                                               # every step needs every expert, so all that is kept is of use
        return [(max(0., whole - (max(ahead, stay if warm else 0.) if i == 0 else stay + share)), whole) for i in range(len(bits))]
    size, kept, out = precision.SIZE, stay + share, []
    for i, b in enumerate(bits):
        if i == 0:
            out.append((size * b - max(ahead, .6 * min(stay, size * b) if warm else 0.), size * b))          # .6: pod_engine_1.8_warm, 53 of 104 GB
        elif i == 1:
            need = size * (bits[0] + SECOND * (b - bits[0]))
            same = max(.1, 1 - .61 * (b - 1)) if bits[0] == 1 and b > 1 else .87                 # after 1 bit: the experts that stay at 1 bit
            out.append((need - same * min(kept, size * bits[0]), need))
        else:
            need = size * b
            at = int(min(15, i * 16 // len(bits)))
            low, high = KEPT["low"][max(2, at)], KEPT["high"][max(2, at)]
            full = kept / need
            part = min(1., max(0., (full - .1) / .72)) if full < .87 else max(0., 1 - (full - .87) / .3)
            out.append((need - min(kept, need) * (1 - low - part * (high - low)), need))
    return out


def before(c, pc, p):
    """(seconds of loading and of the text, GB of the first step that are read by then). With enough RAM the text encoder, reserving the RAM and reading ahead run
    side by side, otherwise one after the other."""
    disk = pc.disk / getattr(pc, "own", NEUTRAL)["ssd"]
    lock = 0. if c.warm else LOCK[0] + p.need / pc.lock + (HEADS * getattr(p, "index", INDEX)["side_bytes"] / 1e9 + p.away_gb) / disk
    load = getattr(pc, "load", None)                                                       # the reader of the trunk and the text encoder, measured on this PC
    alone, both = TEXT_GB / min(disk, load) + TEXT_REST if load else TEXT_GB / disk + TEXT_WORK, TEXT_GB / disk / SHARE + TEXT_WORK             # not slower on the pro4500: 7.6 s in all, with an SSD of 11.5 GB/s
    look = LOOK * c.reference_text / pc.speed
    alone, both = alone + look, both + look
    if c.same_prompt:
        text, ahead = 0., 0.                                                               # ComfyUI kept the encoded text
    elif lock >= alone or not p.early:
        text, ahead = alone, 0.
    else:
        left, rate = 1 - lock / alone, disk - TEXT_GB / both                                # what is left of the text when the reading ahead begins
        reading = min(min(p.stay, getattr(p, "whole", None) or precision.SIZE * p.bits[0]) / rate, left * both)
        ahead, text = reading * rate, lock + reading + (left - reading / both) * alone
    trunk = TRUNK_WORK + (.5 if getattr(p, "whole", None) else 1) * (sum(SIZES) / 1e9 - p.away_gb - getattr(p, "disk_gb", 0.)) / min(disk, load or TRUNK_GB_S)
    text += 0. if c.same_prompt else (int(c.texts) - 1) * (alone - look)
    text *= getattr(pc, "own", NEUTRAL)["text"]
    if c.reference_gb and not c.same_prompt:
        text += PICTURE_S * c.reference_mp + (VAE_START + ENCODE * c.reference_tokens / pc.speed if c.reference_tokens > 0 else 0)
    return {**({"check": SELF_TEST} if getattr(pc, "new", False) and c.self_test and not c.warm else {}), "load": START + (0 if c.warm else SSD_TEST) + (max(0., lock - text) if p.early else lock) + trunk, "text": text}, ahead


def bits_work(bits, one, size):
    """More work for the card than at 1.58 bits. QTIP files: none; a whole step took 2.95 s at 640 x 368 and 5.98 s at 896 x 512 on an RTX PRO 6000."""
    return 0. if one and bits <= 2 else BITS_WORK * size * (bits - 1.58)


def one_size(path):
    """The numbers of such a file, or None if it is one of ours."""
    try:
        from . import one_size as other
        stamp = os.path.realpath(path), os.stat(path).st_mtime_ns
        if stamp not in _ones:
            index = other.read_index(path) if other.is_one(path) else None
            _ones[stamp] = index and {k: index[k] for k in ("gb", "bits", "slot", "pieces", "side_bytes", "levels")}
        return _ones[stamp]
    except ValueError as e:                                                                 # such a file, but in a form that the pack cannot read
        raise S.SetupError(str(e)) from None
    except (ImportError, OSError):
        return None


_ones = {}


def _size_at(c, i):
    """The size of step i, from 0: a small one, or the clip itself."""
    return next((s for s in c.sizes if i < s.steps), c)


def _guessed_mamad(c, pc):
    """Whether Mamad-Attn's time was never measured for this kind of card or clip."""
    return bool(c.attention) and c.attention["method"] == "mamad" and (mamad_kernels(pc.card) != 50 or bool(c.reference_tokens) or not MAMAD_SEEN[0] <= c.video <= MAMAD_SEEN[1])


def work(c, pc, p, i):
    """The card's seconds for one clip in pass i."""
    now, x = _size_at(c, c.at[i]), c.levels[i]
    return one_step(c.attention, c.at[i], now.work, now.video, c.video, pc.card, getattr(p, "chosen", None), getattr(p, "link", 25.), c.loras, p.slow * getattr(pc, "own", NEUTRAL)["card"],
                    bits_work(p.bits[i], c.one, now.work / 30814), x / (c.video_shift - (c.video_shift - 1) * x))


def one_step(attention, i, tokens, picture, whole, card, plan, link, loras=(), slow=1., bits_s=0., even=0.):
    """The card's seconds for step i, from 0. picture: the picture tokens of this step's size, whole: those of the clip's own size. For the estimate and for the sampler's log."""
    if picture < whole and attention and attention["method"] == "mamad" and attention.get("automatic") and attention_saved(attention, i, tokens, 0., picture, card) < 0:
        attention = None                                                                      # full attention where that is faster, see Small.dress()
    if getattr(plan, "piece", 0):
        plan = SimpleNamespace(piece=plan.piece, waiting=max(0, plan.waiting - (whole - picture)), parked=plan.parked if picture == whole else 0)     # as many tokens stay on the card at every size
    own, wait = card_seconds(attention, i, tokens, picture, card, plan, link, even)
    return slow * (own + lora_seconds(loras, tokens) + bits_s) + wait


def resizing(c, pc, p):
    """Seconds between the small and the large steps: decoding, enlarging, encoding, and moving the model off the card and back if there is no room beside it."""
    if not c.last:
        return 0.
    need = max(8.4 * c.last.width * c.last.height / (960 * 544), 6.1 * c.width * c.height / (1280 * 720)) + VAE_GB + 1          # U's clip, ComfyUI's own numbers
    held = p.share + sum(SIZES) / 1e9 - p.away_gb - getattr(p, "disk_gb", 0.) + .53 + (S.KEEP if c.keep_free_gb is None else c.keep_free_gb)          # what the card keeps between two steps
    speed = p.own["decode"] * (p.decode or DECODE.get(p.card, p.slow ** .45))
    return RESIZE[0] + speed * (RESIZE[1] * c.last.pixels + RESIZE[2] * c.pixels) + (RESIZE[3] if held + need > pc.free else 0.) + .3 * (len(c.sizes) - 1)


def decoding(measured, card, slow, pixels):
    """Seconds of decoding one clip. pixels: millions, of all frames."""
    return (measured or DECODE.get(card, slow ** .45)) * (SOUND + VAE + VAE_MPX * pixels)


def after(c, p):
    """Seconds of decoding and of the MP4, for all clips."""
    return {"decode": c.clips * p.own["decode"] * decoding(p.decode, p.card, p.slow, c.pixels), "save": c.clips * (.2 + SAVE_MPX * c.pixels)} if c.decode else {}


def _rounds(pc, p, cards, ahead, warm):
    """Per step (seconds, reading, card, link, GB read). cards: the card's seconds. All clips on the card share the reading."""
    disk, out = pc.disk * (ONE_SSD if p.whole else 1.) / getattr(pc, "own", NEUTRAL)["ssd"], []
    for i, ((gb, need), card) in enumerate(zip(reads(p.bits, p.stay, p.share, ahead, warm, p.whole), cards)):
        again = getattr(p, "disk_gb", 0.)                                                  # layers that found no room in RAM
        gb, link = gb + again, (need - p.share + p.away_gb + again) / pc.link
        card += (1 - 1 / getattr(pc, "beside", 1.)) * min(link, card)                        # copies slow the card's own work down on some PCs: measure.py times both at once
        out.append((max(pace(gb / disk, card, hinder(pc.card, getattr(pc, "own", NEUTRAL))), link) + (FIRST if i == 0 else 0), gb / disk, card, link, gb))
    return out


def count(c, pc, p):
    """Seconds of every part, and per step. Clips at once share the reading and add up in computing."""
    parts, ahead = before(c, pc, p)
    steps, cards = [], [p.together * work(c, pc, p, i) for i in range(c.calls)]
    for g in range(-(-c.clips // p.together)):
        steps += _rounds(pc, p, cards, ahead if g == 0 else 0., c.warm or g > 0)
    parts["steps"] = sum(s[0] for s in steps)
    return {**parts, **({"change": c.clips * resizing(c, pc, p)} if c.last else {}), **after(c, p)}, steps


# ---- several generations in one run, each with its own settings

try:
    from .together import busiest, joined_bits, timetable                                    # U's part of the pack: which generations take part in each round
except ImportError:                                                                         # not in this version yet: the same three, copied
    def joined_bits(bits, exact=True):
        return min(5., 1 + (max(bits) - 1) * sum(.78 ** i for i in range(len(bits)))) if exact else max(bits)      # .78: measured by U with two clips, 2.04 bits for two at 1.58

    def timetable(passes, at_once, begun=()):
        left, active, rounds = list(passes), [i for i in begun if passes[i]], []
        waiting = sorted((i for i in range(len(passes)) if left[i] and i not in active), key=lambda i: -left[i])
        while waiting or active:
            while waiting and len(active) < at_once:
                active.append(waiting.pop(0))
            rounds.append(sorted(active))
            for i in active:
                left[i] -= 1
            active = [i for i in active if left[i]]
        return rounds

    def busiest(rounds, tokens):
        sums = [(max(tokens[i] for i in some), sum(tokens[i] for i in some)) for some in rounds]
        largest, every = max(sums, key=lambda pair: 116e3 * pair[0] + 93e3 * (pair[1] - pair[0]))
        return largest, every - largest


def mixed(all_, pc):
    """(plan, parts, steps, when the steps of each are finished), like _setup() in together.py: in every round the card computes one step of each generation on it, one after
    the other, and the experts are read once. When one ends, the next takes its place. How many at once: what ends soonest. Measured with two (U's mixed_1: 173 s of rounds, 182 calculated)."""
    if any(c.clips > 1 for c in all_):
        raise S.SetupError(f"Generation {next(i for i, c in enumerate(all_) if c.clips > 1) + 1} holds more than one clip. Here every generation makes one: use one generation per clip.")
    passes, tokens, film = [c.calls for c in all_], [c.tokens for c in all_], [c.frames * c.width * c.height * 12 / 1e9 for c in all_]
    budgets = [[c.one["bits"]] * c.calls if c.one else _raise(c, None if c.fixed == "rise" else c.fixed, lambda: S.choose_bits(c.tokens, pc.disk, 0., c.quality, 1., c.levels)) for c in all_]
    best, big_one = None, all_[0].one
    for m in range(1, len(all_) + 1):
        table, at, bits, most = timetable(passes, m), [0] * len(all_), [], []
        for some in table:
            each = [budgets[i][at[i]] for i in some]
            bits.append(each[0] if big_one else joined_bits(each))
            most.append(each[0] if big_one else min(sum(each), 5.))                                                  # if no two of them shared anything
            for i in some:
                at[i] += 1
        largest, others = busiest(table, tokens)
        big = all_[tokens.index(largest)]
        try:
            p = plan(big, pc, m, bits, (sum(film) + max(film)) / 2, others)
        except DoesNotFit:
            if m == 1:
                raise
            break
        first = change(big, warm=all_[0].warm, same_prompt=all(c.same_prompt for c in all_), texts=all_[0].texts)
        parts, ahead = before(first, pc, p)
        own, at, cards = [SimpleNamespace(**{**vars(p), "bits": b}) for b in budgets], [0] * len(all_), []
        for some in table:
            cards.append(sum(work(all_[i], pc, own[i], at[i]) for i in some))
            for i in some:
                at[i] += 1
        steps = _rounds(pc, p, cards, ahead, first.warm)
        parts["steps"] = sum(s[0] for s in steps)
        if best is None or parts["steps"] < .97 * best[1]["steps"]:
            if any(c.last for c in all_):
                parts["change"] = sum(resizing(c, pc, p) for c in all_)
            now, ends = parts.get("check", 0) + parts["load"] + parts["text"] + parts.get("change", 0), [0.] * len(all_)
            for some, s in zip(table, steps):
                now += s[0]
                for i in some:
                    ends[i] = now
            p.more = .15 * parts["steps"] if m < 3 else sum(max(0., read * a / b - whole) for (whole, read, *_), a, b in zip(steps, most, bits))      # two: calculated 4% too long in U's run. More: seconds, if they shared nothing
            best = p, parts, steps, ends
    for c in all_:
        for key, value in after(c, best[0]).items():
            best[1][key] = best[1].get(key, 0.) + value
    return best


def _wide(c, card, seen, parts, steps):
    """The range for a card whose speed is only calculated. Of two calculated cards of the RTX 5090's generation one was right and one needed 1.3 times as long; two
    older ones needed twice as long. That was before their faster kernels."""
    fast, slow = (.7, 1.8) if card in OLDER else (.75, 1.7) if card in CARDS else (.4, 2.5)
    low = high = 0.
    for _, read, work, link, _ in steps:
        low, high = low + max(.94 * read, fast * work, link), high + max(1.17 * read, slow * work, 1.3 * link)
    before, after = parts.get("check", 0) + parts["load"] + parts["text"], parts.get("decode", 0) + parts.get("save", 0) + parts.get("change", 0)
    guessed = seen["lock_gb_s"]["from"] == "guessed"
    return low + (.4 if guessed else .8) * before + .7 * after, high + (2. if guessed else 1.5) * before + 2 * after


def _spread(c, pc, seen, p, parts, steps):
    """(low, high) seconds. What was only calculated counts more, and every step counts with the part that sets its pace."""
    where = seen["ssd_gb_s"]["from"], seen["card_speed"]["from"]
    known = _known(pc.card) in MEASURED or where[1] in ("measured", "learned")
    if not known:                                                                           # calculated speeds were wrong by up to 2 on the first other card
        return _wide(c, _known(pc.card), seen, parts, steps)
    size = abs(math.log(c.work / 30814)) * .05                                            # the card's time was measured at one size
    more = (.1 if p.together > 1 else 0) + (.2 if getattr(p, "extra", 0.) else 0) + (.2 if _guessed_mamad(c, pc) else .1 if c.attention else 0) + (.05 if c.calls > c.steps else 0) + (.05 if c.loras else 0) + (.1 if c.last else 0)
    disk = {"learned": (.05, .1), "guessed": (.35, .5)}.get(where[0], (.12, .35) if c.one else (.06, .17))           # the pod's SSD gave 3.0 to 3.7 GB/s on one day
    card, link = math.hypot(.03, size, more), .3
    early, late = card if where[1] == "learned" else max(card, .12), card                 # the RTX PRO 4000 and 4500 were up to 8% faster at 896 x 512 with 2.0.0 and 2.1.0 than when they were measured
    if where[1] == "measured":
        early, late = max(card, 1 - SUM_RANGE[0] / SUM), max(card, .15 if _known(pc.card) in MEASURED else SUM_RANGE[1] / SUM - 1)
    down = up = 0.
    for whole, read, work, wire, _ in steps:                                                # the slowest of the three sets the pace, also at the ends of the range
        down += max(0., whole - max(read * (1 - disk[0]), work * (1 - early), wire * (1 - link)))
        up += max(0., max(read * (1 + disk[1]), work * (1 + late), wire * (1 + link)) - whole)
    text, decode = (key in getattr(pc, "taught", ()) for key in ("text", "decode"))          # learned from finished clips: only their own spread is left
    before, after, total = parts.get("check", 0) + parts["load"] + (0 if text else parts["text"]), parts.get("decode", 0) + parts.get("save", 0) + 2 * parts.get("change", 0), sum(parts.values())
    if decode:
        after /= 3
    soon, more = (x * before + (.15 * parts["text"] if text else 0) for x in ((.4, .8) if seen["lock_gb_s"]["from"] != "guessed" else (.6, 1.)))       # reserving RAM: 1.2 to 25 GB/s on three PCs, and 63 GB took 2.9 and 7.8 s on one, a minute apart
    if not c.warm:
        more = max(more, min(60., 3 * p.need))                                              # 20 GB took 17 s and 21 GB 74 s on one RTX PRO 4500, with the same settings
    else:
        more = max(more, 9.)                                                                # pod_2step_a2 and b2: the RAM was reserved again
    return total - math.hypot(down, soon, .3 * after, .02 * total), total + math.hypot(up, more, .4 * after, .02 * total)


def _seconds(c, pc):
    p = plan(c, pc)
    parts, steps = count(c, pc, p)
    return p, parts, steps, sum(parts.values())


def learned(lines, pc):
    """How many clips it learned from, and the steps of the last one: measured, and as they were estimated from the clips before it."""
    if not lines:
        return {"runs": 0, "last_estimated_s": None, "last_measured_s": None}
    last, own = lines[-1], {**NEUTRAL, **learn(lines[:-1], pc.card, pc.speed)}
    stay, share, n = last.get("stay") or 0., last.get("card_gb") or 0., last.get("clips") or 1
    budget, size = [row[0] for row in last["rows"]], last["tokens"] / 30814
    expected = 0.
    one = last.get("asked_bits") == "file"
    whole = next((x["gb"] for x in ONE.values() if x["bits"] == budget[0]), None) if one else None
    for (gb, _), b in zip(reads(budget, stay, share, (whole or precision.SIZE * budget[0]) - last["rows"][0][1], whole=whole), budget):
        work = n / pc.speed * own["card"] * (S.gpu_seconds(last["tokens"]) + lora_seconds(last.get("loras") or 0, last["tokens"]) + bits_work(b, one, size))
        expected += pace(gb / last["disk"] / (ONE_SSD if one else 1.) * own["ssd"], work, hinder(pc.card, own))
    return {"runs": len(lines), "last_estimated_s": round(expected + FIRST, 1), "last_measured_s": round(sum(row[2] for row in last["rows"]), 1)}


def _largest(c, pc):
    """The change that makes it fit: one clip at a time, a shorter clip, or a smaller picture. None if nothing does."""
    def fits(**values):
        try:
            return bool(plan(change(c, **values), pc))
        except DoesNotFit:
            return False
    if c.clips > 1 and fits(clips=1):
        return {"clips": 1}
    one = {"clips": 1} if c.clips > 1 else {}
    if fits(seconds=1., clips=1):
        low, high = 2, math.ceil(c.seconds * 2)                                             # in halves of a second
        while high - low > 1:
            mid = (low + high) // 2
            low, high = (mid, high) if fits(seconds=mid / 2, clips=1) else (low, mid)
        return {"seconds": low / 2, **one}
    for scale in (*(1 - .04 * i for i in range(1, 20)), *(.24 * .9 ** i for i in range(1, 45))):
        w, h = (min(x, max(64, round(x * scale / 16) * 16)) for x in (c.width, c.height))
        if fits(width=w, height=h, clips=1):
            return {"width": w, "height": h, **one}
    return None


def _faster(c, pc, base):
    """At most three changes that keep the quality, each one estimated anew. Never fewer steps or bits. Of every kind the smallest step that brings nearly as much as the largest."""
    kinds = {}

    def attempt(group, kind, text, values, clip={}, **other):
        try:
            d = change(c, **clip)
            total = _seconds(d, SimpleNamespace(**{**vars(pc), **other}))[3]
        except S.SetupError:
            return
        if total / d.clips < .95 * base:
            kinds.setdefault(group, []).append((total / d.clips, {"text": text, "per_clip_s": round(total / d.clips), "total_s": round(total), "kind": kind, "change": values}))
    for n in (2, 4, 8):
        if n > c.clips and c.sampler == "euler" and c.cfg == 1:
            attempt("clips", "setting", f"{n} clips at once", {"clip": {"clips": n}}, {"clips": n})
    if pc.ram_gb is None:
        for gib, free in ((64, 58), (96, 90), (128, 122)):                                  # and what is usually free of it
            if free > pc.ram + 8:
                attempt("ram", "pc", f"{gib} GB of RAM", {"pc": {"ram_free_gb": free}}, ram=free)
    for speed in (7., 12.):
        if speed > 1.2 * pc.disk:
            attempt("ssd", "pc", f"An SSD that reads {speed:.0f} GB/s", {"pc": {"ssd_gb_s": speed}}, disk=speed)
    if pc.free < pc.total - S.DESKTOP - S.CONTEXT - 1:
        free = round(pc.total - S.DESKTOP - S.CONTEXT, 1)
        attempt("card", "setting", "Close other programs that use the card", {"pc": {"card_free_gb": free}}, free=free)
    best = [next(e for e in tries if e[0] <= 1.07 * min(t[0] for t in tries)) for tries in kinds.values()]
    best.sort(key=lambda e: e[0])
    free = [e for e in best if e[1]["kind"] == "setting"]                                   # costs nothing: stays, even if a purchase would bring more
    best = sorted(free[:3] + [e for e in best if e not in free][:3 - len(free[:3])], key=lambda e: e[0])
    return [entry for _, entry in best]


def _saving(c, p, card=None):
    """What the plan does because memory is short, in plain words, or ""."""
    plan, out = getattr(p, "chosen", None), ""
    if plan and plan.piece:
        out += " To save memory, the clip is computed in pieces" + (", and part of its data waits in RAM." if plan.waiting else ".")
        if c.attention and c.attention["method"] != "full" and not (c.attention["method"] == "mamad" and mamad_kernels(card)):
            out += " With this attention or on this card, pieces always use full attention, so the cheaper attention saves nothing here."
    if plan and plan.disk:
        n = len(plan.disk)
        out += f" {n} of the {LAYERS} layers {'do' if n > 1 else 'does'} not fit in RAM and {'are' if n > 1 else 'is'} read from the SSD again in every step."
    return out


def _at_once(c, pc, p, total):
    """With references: (a sentence about how many clips fit at once, or "", and the total time if it comes out differently). How much memory is left for the sampler is only calculated,
    so near the edge both ways are possible."""
    if c.clips < 2 or not c.reference_gb:
        return "", None
    several = lambda n: f"{n} clips at once" if n > 1 else "one clip after the other"
    if not (c.warm or c.begun):
        for ram, card in ((-1., -.4), (1., .4)):
            try:
                other, _, _, seconds = _seconds(c, SimpleNamespace(**{**vars(pc), "ram": pc.ram + ram, "free": pc.free + card}))
            except S.SetupError:
                continue
            if other.together != p.together and not .9 < seconds / total < 1.1:
                return f" It is close how many clips fit at once: this is the time for {several(p.together)}. With {several(other.together)} it would take {'longer' if seconds > total else 'less'}.", seconds
    return (f" With these references, only {p.together} of the {c.clips} clips fit{'s' if p.together == 1 else ''} at once." if p.together < c.clips else ""), None


def _apart(several, pc):
    """Which generations don't fit, not even alone. All others can run together or one after the other."""
    def fits(one):
        try:
            return bool(mixed([one], pc))
        except DoesNotFit:
            return False
    alone = [fits(one) for one in several]
    bad = [i for i, ok in enumerate(alone) if not ok]
    why = f"Generation{'s' if bad[1:] else ''} {_and(bad)} probably {'do' if bad[1:] else 'does'} not fit on this PC, not even alone: choose a smaller or shorter clip. You can still try."
    return {"why": why, "try": True, "generations": [{"done_s": None, "steps": one.steps, "tokens": one.work, "fits": ok} for one, ok in zip(several, alone)]}


def _and(places):
    names = [str(i + 1) for i in places]
    return ", ".join(names[:-1]) + (" and " if names[1:] else "") + names[-1]


def _sweep(c, pc, numbers):
    """(the time with every number of clips, the number after which one more doubling saves less than 10% per clip)"""
    def one(n):
        try:
            total = _seconds(change(c, clips=n), pc)[3]
            return {"clips": n, "per_clip_s": round(total / n, 1), "total_s": round(total, 1), "fits": True}
        except S.SetupError:
            return {"clips": n, "per_clip_s": None, "total_s": None, "fits": False}
    out, best, now = [one(n) for n in sorted({int(n) for n in numbers if 1 <= n <= 64})], 1, one(1)
    while now["fits"] and best < 64:
        more = one(2 * best)
        if not more["fits"] or more["per_clip_s"] > .9 * now["per_clip_s"]:
            break
        best, now = 2 * best, more
    return out, best


MOST = 500_000                                                                             # steps times clips: every one is counted, and the page asks after every change


def estimate(request, files=None, where=None, held=0.):
    """The answer that the node shows. files: (experts, trunk) or None. where: the folder with pc.json, None = ComfyUI's. held: GB of RAM that our
    own session holds and would use again. request["generations"]: several in one run, each with the keys of "clip" that differ. request["sweep"]: numbers of
    clips at once to compare."""
    given = request.get("clip") or {}
    several = [read_clip({**given, "clips": 1, **one}) for one in request.get("generations") or ()]
    c, typed = max(several, key=lambda c: c.tokens) if several else read_clip(given), {k: v for k, v in (request.get("pc") or {}).items() if v is not None}
    if (sum(one.calls for one in several) * len(several) if several else c.calls * c.clips) > MOST:
        raise S.SetupError("No time estimate for so many steps and clips at once. The sampler can still try.")
    first = files[0] if files else None
    given_one = one_size(first[0] if isinstance(first, (list, tuple)) else first) if first else None
    for one in (*several, c):
        one.one = given_one or one.one                                                      # the file that is really there counts more
    if c.one and c.one["bits"] == 4:                                                        # no clip with the 4-bit file has been timed
        raise S.SetupError("No time estimate for this weights file yet.")
    where = where or folder()
    past = [] if typed.get("card") else _finished(where)
    seen, pc = read_pc(typed, files, where, held, past[-1] if past else None)
    pc.new = bool(where) and not typed.get("card") and not past and not os.path.exists(os.path.join(os.path.dirname(os.path.abspath(where)), "magi2_home_selftest.json"))
    lines = [r for r in past if _known(r.get("card")) == pc.card or r.get("card") == pc.card]
    if lines and pc.speed:
        taught = learn(lines, pc.card, pc.speed)
        for key, name in (("ssd", "ssd_gb_s"), ("card", "card_speed")):
            if name in typed:
                taught.pop(key, None)                                                       # another SSD: what this one taught says nothing about it
            elif key in taught:
                seen[name]["from"] = "learned"
        around = learn_around(lines, _finished(where, 1), pc, taught.get("ssd", 1.))
        if "ssd_gb_s" in typed:
            around.pop("text", None)
        taught.update(around)
        pc.own, pc.taught = {**NEUTRAL, **taught}, set(taught)
    answer = {"fits": False, "why": "", "largest": None, "pc": seen, "learned": learned(lines, pc)}
    if pc.free is None or pc.speed is None:
        return {**answer, "why": "ComfyUI finds no NVIDIA card in this PC. Choose a card to see how long it would take."}
    if c.reference_gb and not (c.warm or c.begun):                                          # the sampler finds less than there is now
        pc.ram, pc.free = max(.1, pc.ram - c.reference_gb - LEFT_GB - VAE_GB * (c.reference_tokens > 0)), max(.1, pc.free - LEFT_CARD)
    if not typed.get("card"):
        import torch
        try:
            S.check_card(torch.device("cuda"))
        except S.SetupError as e:
            return {**answer, "why": str(e)}
    try:
        if several:
            p, parts, steps, ends = mixed(several, pc)
            total = sum(parts.values())
        else:
            p, parts, steps, total = _seconds(c, pc)
    except DoesNotFit as e:
        if several:
            return {**answer, **_apart(several, pc)}
        values = _largest(c, pc)
        do = "lower the RAM in 'MAGI-2 Home Load Model', or set it to 0" if not values and pc.ram_gb else "close other programs, or use a PC with more memory" if not values else \
            "make fewer clips at once" if set(values) == {"clips"} else "choose a shorter clip" if "seconds" in values else "choose a smaller picture"
        return {**answer, "why": f"Probably does not fit. {e}: {do}. You can still try.", "try": True, "largest": values and {"clip": values}}
    clips = sum(one.clips for one in several) if several else c.clips
    step = steps[len(p.bits) // 2]
    (low, high), (whole, read, card, link, gb) = _spread(c, pc, seen, p, parts, steps), step
    if len(several) > 1:
        high += p.more
    beside, other = ("", None) if several else _at_once(c, pc, p, total)
    low, high = min(low, other or low), max(high, other or high)
    pace = "link" if link > max(read, card) else "both" if min(read, card) > .93 * max(read, card) else "ssd" if read > card else "card"
    sentence = {"ssd": f"The SSD sets the pace: reading takes {read:.0f} seconds per step, the card needs only {card:.0f}.",
                "card": f"The card sets the pace: it computes {card:.0f} seconds per step, reading takes only {read:.0f}.",
                "both": f"SSD and card are well matched: both need about {whole:.0f} seconds per step.",
                "link": f"The link between RAM and card sets the pace: {link:.0f} seconds per step."}[pace]
    names = {"check": "Checking the card, only the first time", "load": "Loading", "text": "Reading the prompt", "steps": "1 step" if len(steps) == 1 else f"{len(steps) if several else c.steps} steps", "change": "Changing the size", "decode": "Decoding", "save": "Writing the MP4"}
    exact = not c.one and _known(pc.card) in MEASURED and seen["card_speed"]["from"] != "typed" or seen["card_speed"]["from"] == "learned"
    note = "" if exact else "This model file has the same number of bits for every expert. Its time is only calculated, not measured." if c.one else "This PC is measured, but it has not made a clip yet. Its first clips can make this time more precise." if seen["card_speed"]["from"] == "measured" else "The speed of this card is only calculated, not measured, so this is a rough guess." + ("" if typed.get("card") else " Measure this PC for a better one.")
    chosen = getattr(p, "chosen", None)
    if chosen and (chosen.piece or chosen.disk):
        exact, note = False, "This clip needs a way of computing that saves memory. Its time is only calculated, not measured."
    elif any(_guessed_mamad(one, pc) for one in several or [c]):
        exact, note = False, "The time of Mamad-Attn is only calculated here, not measured."
    elif any(one.last for one in several or [c]):
        exact, note = False, "The time with small steps is only calculated, not measured."
    if c.last and not several:
        each = [(size, [s[0] for s, at in zip(steps, c.at) if _size_at(c, at) is size]) for size in (*c.sizes, c)]
        sentence += " Seconds per step: " + ", ".join(f"{sum(some) / len(some):.0f} at {size.width} × {size.height}" for size, some in each if some) + "."
    if len(several) > 1:
        exact, note = False, ("Three or more different generations at once are only calculated, not measured yet." if p.together > 2 else "Different generations at once were measured in only one run so far.") + (" The speed of this card is only calculated too." if "only calculated" in note else "")
    if several:
        answer["generations"] = [{"done_s": round(end, 1), "steps": one.steps, "tokens": one.work, "fits": True} for one, end in zip(several, ends)]
    elif request.get("sweep"):
        answer["sweep"], answer["best_clips"] = _sweep(c, pc, request["sweep"])
    return {**answer, "fits": True, "exact": exact, "note": note, "per_clip_s": round(total / clips, 1), "total_s": round(total, 1), "low_s": round(low / clips, 1), "high_s": round(high / clips, 1),
            "parts": [{"key": k, "name": names[k], "s": round(v, 1), **({"label": "Prompt and references"} if k == "text" and c.reference_gb else {})} for k, v in parts.items()],
            "step": {"s": round(whole, 2), "read_s": round(read, 2), "card_s": round(card, 2), "link_s": round(link, 2), "read_gb": round(gb, 1)},
            "pace": pace, "sentence": sentence + ("" if several else _saving(c, p, pc.card)) + beside, "faster": [] if several else _faster(c, pc, total / clips),
            "plan": {"tokens": c.work, "bits": p.bits, "kept_in_ram_gb": round(p.stay, 1), "kept_on_card_gb": round(p.share, 1), "layers_in_ram": len(p.away),
                     **({"piece": p.chosen.piece, "waiting": p.chosen.waiting, "parked": p.chosen.parked, "layers_from_ssd": len(p.chosen.disk), "why": p.chosen.why} if getattr(p, "chosen", None) else {}),
                     "clips_at_once": p.together, "card_gb": round(p.card_gb, 1), "ram_gb": round(p.need + 3, 1)}}
