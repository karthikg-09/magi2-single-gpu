"""What fits this PC: checks of the files, memory and SSD, and the choice of bits per weight."""
import functools
import gc
import json
import logging
import os
import random
import re
import time
import zlib

import torch

from . import loader as L, precision
from .layout import LAYERS, SHIFT
from .files import SafeFile, check_full
from .pieces import read_index
from .report import Changed
from .system import lockable_gb, promise_left
from .trunk import layer_sizes, room_size

DESKTOP, CONTEXT = 1.5, .55                        # GB of the card counted for the desktop, and for CUDA itself in this process
DRIVER, KEEP, RAM_RESERVE = 1.25, 1.0, 4.0         # GB left alone: for the driver and its kernels, for the screen and other programs (keep_free_gb), for the system with ComfyUI
RAM_WAIT = 10.                                     # seconds: RAM that was just given back is not counted as free at once
TEXT_FILE = 18.3                                   # GB of the text encoder's file, qwen3.5_27b_w4a8_int
TEXT_OWN = 1.                                      # GB of RAM of our own text encoder: two layers, and room
TEXT = 126                                         # text tokens assumed where the prompt should not change the settings


class SetupError(RuntimeError):
    """Something the user can fix. The message says how."""


log = logging.getLogger("MAGI-2 Home")
_told = {"run": None, "lines": []}


def note(text, how=None):
    """What became of a setting or an input: one line for the log, and once per run for the report. True if it is new there."""
    (how or (log.warning if isinstance(text, Changed) else log.info))("%s", text)
    try:
        from comfy_execution.utils import get_executing_context
        run = get_executing_context().prompt_id
    except Exception:                                              # another thread, or a test without ComfyUI
        run = _told["run"]
    if run != _told["run"]:
        _told.update(run=run, lines=[])
    if text in _told["lines"]:
        return False
    _told["lines"].append(text)
    return True


def changed(text):
    """As note(), for something that runs differently from what the user chose. It stands at the top of the report."""
    note(Changed(text))


def not_tested(text):
    """Nobody is stopped before trying. What our tests do not cover, or our calculation doubts, is said once per run: in the console, on the page and in the report."""
    if not note(text, lambda *a: None):
        return
    log.warning(text)
    try:
        from server import PromptServer
        PromptServer.instance.send_sync("magi2_home_notice", {"text": text})
    except Exception:                                              # only a notice on the page
        pass


def told():
    """The lines of this run, for its report."""
    lines, _told["lines"] = _told["lines"], []
    return lines


def number(text, name, low, high):
    """'auto' -> None, otherwise a number between low and high."""
    text = str(text).strip().lower()
    if text in ("", "auto"):
        return None
    try:
        value = float(text.replace(",", "."))
    except ValueError:
        value = None
    if value is None or not low <= value <= high:
        raise SetupError(f"{name}: write auto, or a number from {low:g} to {high:g}, not '{text}'.")
    return value


def check_experts(source):
    """The index of the experts files: see pieces.py."""
    try:
        return read_index(source)
    except (ValueError, KeyError, TypeError, AttributeError) as e:
        raise SetupError(str(e) if type(e) is ValueError else f"The description of the experts in {source} cannot be read: {e!r}") from None


OTHERS = re.compile(r"(codes|scale|mix|table|error)_[124]bit$|^padding$")          # in the file with the whole model: not the trunk's


ZEROS = "block.layers.39.mlp.gate_up_proj.weight"                          # its last sixth, for the text, is zeros in the model itself: nothing reads the text after the last layer


def check_trunk(path):
    """The trunk's tensors, from a file of its own or from the one with the whole model."""
    from . import one_size
    try:
        if one_size.is_one(path):
            return one_size.OneSizeTrunk(path)
    except ValueError as e:
        raise SetupError(str(e)) from None
    if not os.path.isfile(path):
        raise SetupError(f"The trunk file {path} is missing.")
    try:
        file = SafeFile(path)
    except (ValueError, KeyError, OSError) as e:
        raise SetupError(f"{path} cannot be read as a safetensors file: {e}") from None
    if "block.layers.0.attention.linear_qkv.weight_scale" not in file.at or "post_adapter.final_linear_video.weight" not in file.at:
        raise SetupError(f"{path} holds no 8-bit trunk of MAGI-2. It is in magi2_1-2-4bit.safetensors, or alone in magi2_trunk_int8.safetensors.")
    if not file.complete:
        raise SetupError(f"{path} is incomplete: {os.path.getsize(path) / 1e9:.1f} of {file.end / 1e9:.1f} GB. Download it again.")
    file.at = {key: place for key, place in file.at.items() if not OTHERS.search(key)}
    try:
        check_full(path, {key: (at, size * 5 // 6 if key == ZEROS else size) for key, (_, _, at, size) in file.at.items()})
    except ValueError as e:
        raise SetupError(str(e)) from None
    return file


def check_card(device):
    """There is code for NVIDIA cards only. Which of them were tested: see name_card()."""
    if device.type != "cuda" or not torch.cuda.is_available():
        raise SetupError("This sampler needs an NVIDIA card. ComfyUI is running without one.")


def name_card(device):
    """Says so if the kernels are not made for this card: they are compiled for the RTX 30, 40 and 50 generations."""
    chip = tuple(torch.cuda.get_device_capability(device))
    if chip not in ((8, 6), (8, 9)) and chip[0] != 12:
        not_tested(f"The kernels are made for RTX 30, 40 and 50 cards, and {torch.cuda.get_device_name(device)} (chip {chip[0]}.{chip[1]}) is not one. Trying anyway.")
    if chip[0] == 12 and "sm_120" not in torch.cuda.get_arch_list():
        not_tested("This PyTorch does not know RTX 50 cards. Trying anyway. If it fails, install PyTorch for CUDA 12.8 or newer in ComfyUI's Python.")


# ---- memory

def host_gb(ram_gb, index, away_gb=0.):
    """RAM that this pack pins: the experts that stay, the ring for those on their way, the layers that do not fit on the card, and the
    side data. ram_gb is all of it but the last; less than the least it can work with counts as that."""
    return max(ram_gb, away_gb + L.HOST_SLOTS * L.slot_size(index) / 1e9) + L.HEADS * index["side_bytes"] / 1e9


def split_ram(ram_gb, disk, index, away_gb=0., clips=1):
    """(GB for the experts that stay, GB for the ring). Between two steps the card does without experts for 1.3 s per clip, and the SSD should not
    have to stop in that time. But what the ring takes, the experts that stay lose: by calculation 1.2 s of reading per clip is about the best."""
    ram_gb = max(0., ram_gb - away_gb)
    ring = max(L.HOST_SLOTS * L.slot_size(index) / 1e9, min(1.2 * disk * clips, 12., ram_gb / 3))
    return max(0., ram_gb - ring), ring


class CardFull(SetupError):
    """This size does not fit. tokens: about how many would. plan: what choose_card() would return for the least that can be tried, line: what to say then."""
    def __init__(self, tokens, text, plan=(0., []), line=""):
        super().__init__(text)
        self.tokens, self.plan, self.line = tokens, plan, line or text


def card_was_full(e):
    """Whether an error of the driver means that the card's memory ran out: without CardLimit it can be the driver, not PyTorch, that finds no room."""
    return "CUDA driver error 2 " in str(e) or "out of memory" in str(e).lower()


def free_ram_gb():
    """What the system can still give, or what is left of this container's limit if that is less. Files in the page cache count as free,
    because they are given back when needed."""
    import psutil
    free, box = min(psutil.virtual_memory().available, promise_left()), L.container_ram()
    return (free if box is None else min(free, box[0] - box[1] + box[2])) / 1e9


def whole_ram_gb():
    """(GB of RAM that this program can have at most, whether a container's limit sets it and not the PC)."""
    import psutil
    total, box = psutil.virtual_memory().total, L.container_ram()
    return (total / 1e9, False) if box is None or box[0] >= total else (box[0] / 1e9, True)


def settled_ram_gb(check=lambda: None):
    """Free RAM once it no longer rises: two readings in a row that found no more. `check` may raise to stop."""
    end, best, calm = time.monotonic() + RAM_WAIT, free_ram_gb(), 0
    while calm < 2 and time.monotonic() < end:
        check()
        time.sleep(.1)
        free = free_ram_gb()
        calm = 0 if free > best + .1 else calm + 1
        best = free
    return best


def leave_gb(pictures, free=0.):
    """RAM that 'auto' leaves alone: for the system and ComfyUI, at least a tenth of what is free, and for the finished pictures, which are there twice when the size changes and when the video is written."""
    return max(6., .1 * free) + 2 * pictures


def auto_ram(index, free, held=0., pictures=0.):
    """ram_gb for this PC: what is free, with what this node holds already, but not more than the clip can use."""
    side = L.HEADS * index["side_bytes"] / 1e9
    return float(max(0, min(140, int(min(free + held - leave_gb(pictures, free + held), lockable_gb()) - side))))


def check_ram(ram_gb, index, away_gb=0., auto=False, check=lambda: None):
    need, free, end = host_gb(ram_gb, index, away_gb), free_ram_gb(), time.monotonic() + RAM_WAIT
    if need > lockable_gb(.5):
        fits = int(ram_gb - (need - lockable_gb(.45)))
        not_tested(f"Windows lets the card use about half of the RAM directly, here {lockable_gb(.5):.0f} GB, and this needs {need:.0f} GB. Trying anyway. If it fails: "
                   + (f"set 'ram_gb' to {fits} or less." if fits >= 0 and not auto else "make the clip smaller or shorter."))
    while need + RAM_RESERVE > free and time.monotonic() < end:                 # the last clip's RAM may still be on its way back
        check()
        gc.collect()
        time.sleep(.25)
        free = free_ram_gb()
    if need + RAM_RESERVE > free:
        least, fits = host_gb(0., index, away_gb), int(ram_gb - (need + RAM_RESERVE - free))
        hint = f"Set 'ram_gb' to {fits} or less, or close other programs." if fits >= 0 and not auto and least + RAM_RESERVE <= free else \
            "Close other programs, or make the clip smaller or shorter."
        if away_gb:
            hint = f"{away_gb:.0f} GB of it are layers that do not fit on the card. " + hint
        not_tested(f"By our calculation there is not enough free RAM: this needs {need:.0f} GB and leaves {RAM_RESERVE:.0f} GB for the rest, but only {free:.0f} GB is free. Trying anyway. "
                   f"If ComfyUI closes without a message, the RAM was full. {hint}")


def ahead_now(wish, ram_gb, index, away_gb, held=0., free=None, text_gb=TEXT_FILE):
    """(reserve the RAM and read while the text is encoded?, why). On a PC with 30 GB, encoding took 81 to 130 s with both at once, when the encoder's file went through the RAM.
    text_gb: what the text encoder takes. TEXT_OWN for ours, see alisson.own_encoder()."""
    if wish != "auto":
        return wish == "on", "set by you"
    free, need = (free_ram_gb() if free is None else free) + held, host_gb(ram_gb, index, away_gb) + text_gb + RAM_RESERVE
    return free >= need, f"chosen automatically: {free:.0f} GB of RAM free, {need:.0f} GB needed for both at once"


def used_ram_gb():
    """This process's real memory: what the system counts (it includes our pinned memory), and what torch has pinned besides."""
    import psutil
    rss = psutil.Process().memory_info().rss
    try:
        torch_pinned = torch.cuda.host_memory_stats().get("allocated_bytes.current", 0)
    except (AttributeError, RuntimeError):
        torch_pinned = 0
    return rss / 1e9, torch_pinned / 1e9


def work_gb(tokens, clips=1):
    """Card memory of one step besides the trunk and the experts. Counted from every tensor that the model asks for, at 16 sizes up to 343,000 tokens.
    Every further clip keeps its streams, the results of two branches and the input of the experts there: counted from their shapes, not measured."""
    return .95 + (116e3 + 93e3 * (clips - 1)) * tokens / 1e9


def parts_gb(tokens, piece, waiting=0):
    """work_gb for a clip that is computed in pieces (parts.py), with the streams of `waiting` tokens in RAM. Counted from every tensor that the model asks for."""
    streams, visit = 49.2e3 * (tokens - waiting), 49.2e3 * piece if waiting else 0
    return max(1.04e9 + 18.1e3 * tokens + streams + 23e3 * piece,                            # experts
               .1e9 + 16.1e3 * tokens + streams + 24e3 * piece + visit,                       # attention
               1.15e9 + streams + visit) / 1e9                                                # the end of a step


def by_hand(piece_tokens=0, waiting_tokens=-1, trunk_from_ssd="auto"):
    """The three boxes of 'MAGI-2 Home Load Model' about long clips, as session.OPTIONS has them. None: chosen by plan.py."""
    return dict(piece=None if not piece_tokens else 0 if piece_tokens < 0 else max(128, round(piece_tokens / 128) * 128), waiting=None if waiting_tokens < 0 else waiting_tokens,
                disk=False if trunk_from_ssd == "off" else None)


def together_tokens(tokens, clips):
    """The tokens of clips that share every layer, counted as work_gb does. What the pool holds and how it grows is taken to follow them: assumed, not measured."""
    return tokens * (1 + .8 * (clips - 1))


def fragments_gb(tokens):
    """What PyTorch's pool holds beside the memory in use, right after it was emptied. Measured: 0.6 GB at 30,800 tokens; the rest is a margin."""
    return max(1.5, .5 + 20e3 * tokens / 1e9)


class Spare:
    """Called after every layer: keeps `keep` GB of the card free during a clip. ComfyUI starts PyTorch with cudaMallocAsync. That pool keeps
    freed memory, takes more beside it, and heeds no limit (see CardLimit) until the card is full. It grows by at most 36 KB per token in a layer
    where the sizes change, and by 23 in the others (measured), so it is emptied before the next layer could take what should stay free. That
    takes 0.02 to 0.14 s, about once per step. Between two emptyings the pool only grows: what is free after a layer is also the least in it."""
    def __init__(self, device, keep, tokens):
        self.device, self.keep, self.tokens, self.least, self.times, self.seconds = device, keep * 1e9, tokens, 1 << 60, 0, 0.

    def __call__(self, layer):
        free, following = torch.cuda.mem_get_info(self.device)[0], (layer + 1) % LAYERS
        self.least = min(self.least, free)
        growth = (40e3 if following < 3 or following > LAYERS - 3 else 25e3) * self.tokens
        if free < self.keep + growth and torch.cuda.memory_reserved(self.device) - torch.cuda.memory_allocated(self.device) > 3e8:
            start = time.perf_counter()
            torch.cuda.empty_cache()
            self.times, self.seconds = self.times + 1, self.seconds + time.perf_counter() - start


@functools.lru_cache(8)
def _plans(sizes):
    """Every way to divide the trunk: (GB that stay on the card, GB of room for the others, those layers)."""
    large = [i for i, n in enumerate(sizes) if n > 2 * min(sizes)]                      # the first two and the last two
    small = [i for i in range(LAYERS) if i not in large]
    plans = []
    for a in range(len(large) + 1):
        for b in range(len(small) + 1):
            stay = {*large[:a], *(small[(2 * n + 1) * len(small) // (2 * b)] for n in range(b))}          # evenly spread: time to bring the others
            away = [i for i in range(LAYERS) if i not in stay]
            plans.append((sum(sizes[i] for i in stay) / 1e9, room_size(sizes, away) / 1e9, away))
    return plans


def choose_card(asked, tokens, file, index, device, extra=0., layers=None, keep=None, clips=1, spare=KEEP, card=None, parts=None):
    """(GB of the card for experts that stay there, layers that wait in RAM), after a safe margin. The trunk comes first: what the card
    cannot hold of it takes RAM from the experts. layers: how many stay on the card, None = as many as fit.
    keep: the layers that wait in RAM now. A small gain is not worth reading everything again. spare: GB that stay free, see Spare.
    card: (free, total) GB of a card to plan for, None = this one. parts: (piece, waiting) of a clip in pieces, see parts_gb."""
    fragments = fragments_gb(together_tokens(tokens, clips)) if not parts else 1.5
    (free, total), sizes = card or (x / 1e9 for x in torch.cuda.mem_get_info(device)), layer_sizes(file)
    if asked is None and layers is None:
        free = min(free, total - DESKTOP - CONTEXT)                                     # a desktop that takes little now may take more during the clip
    rest = .03 + L.CARD_SLOTS * L.slot_size(index) / 1e9 + (parts_gb(tokens * clips, *parts) if parts else work_gb(tokens, clips)) + DRIVER + spare + fragments + extra
    plans = _plans(tuple(sizes))
    if layers is not None:
        plans = [p for p in plans if LAYERS - len(p[2]) == layers]
    room = free - rest - (asked or 0)
    fits = [p for p in plans if p[0] + p[1] <= room + (fragments if layers is not None or asked else 0)]
    if not fits:
        least = min(plans, key=lambda p: p[0] + p[1])
        need = rest + (asked or 0) + least[0] + least[1]
        raise CardFull(tokens - (need - free) / 136e-6, f"Not enough free memory on the card: this size needs {need:.1f} GB and {free:.1f} GB is free. Close other programs that use the card, or choose a smaller or shorter clip"
                         + (f", or lower keep_free_gb ({spare:g})" if spare > KEEP else "")
                         + (", or set trunk_layers to -1." if layers is not None else "."),
                       (float(asked or 0), least[2]), f"By our calculation this needs {need:.1f} GB of the card, and {free:.1f} GB is free. Trying anyway.")
    stay, moving, away = max(fits, key=lambda p: (p[0], -p[1]))
    stay, moving, away = next((p for p in fits if p[2] == keep and p[0] > stay - 3), (stay, moving, away))
    return (max(0., int((room - stay - moving) * 2) / 2) if asked is None else asked), away


class CardLimit:
    """While it is open, PyTorch leaves DRIVER + spare GB of the card free: kernels are loaded beside its own memory. It gives its spare blocks
    back when it reaches the limit, instead of taking the last GB from the driver, the desktop or another program."""
    def __init__(self, device, spare=KEEP):
        self.device, self.spare = torch.device("cuda", torch.cuda.current_device()) if str(device) == "cuda" else device, spare      # PyTorch's limit wants a number

    def __enter__(self):
        torch.cuda.empty_cache()
        free, total = torch.cuda.mem_get_info(self.device)
        limit = free + torch.cuda.memory_reserved(self.device) - (DRIVER + self.spare) * 1e9
        get = getattr(torch.cuda, "get_per_process_memory_fraction", None)
        self.before = min(1., get(self.device)) if get else 1.       # never set before: PyTorch answers with a huge number
        torch.cuda.set_per_process_memory_fraction(min(self.before, max(0., limit / total)), self.device)

    def __exit__(self, *error):
        torch.cuda.set_per_process_memory_fraction(self.before, self.device)


# ---- the SSD, and the bits per weight it can keep up with

_speeds, _days = {}, {}                             # by path. _days: when a speed from an earlier session was measured
speeds_file = None                                 # where they are remembered, set by nodes.py


def _experts_file(index):
    path = os.path.realpath(max(filter(None, index["files"]), key=os.path.getsize))
    return path, f"{zlib.crc32(path.encode()):08x}"                  # the file with the speeds holds no file names


def _remembered():
    try:
        with open(speeds_file, encoding="utf-8") as f:
            found = json.load(f)
        return {k: v for k, v in found.items() if isinstance(v["gb_s"], (int, float)) and 0 < v["gb_s"] < 1000 and isinstance(v["day"], str)}
    except (OSError, ValueError, KeyError, TypeError, AttributeError):       # not there yet, or damaged: measured again
        return {}


def _remember(speeds):
    try:
        os.makedirs(os.path.dirname(speeds_file), exist_ok=True)
        with open(speeds_file + ".new", "w", encoding="utf-8") as f:
            json.dump(speeds, f)
        os.replace(speeds_file + ".new", speeds_file)
    except (OSError, TypeError):
        pass                                                         # then it is measured in the next session


def speed_known(index):
    path, name = _experts_file(index)
    return path in _speeds or name in _remembered()


def speed_day(index):
    """The day on which the speed in use was measured, if that was in an earlier session."""
    return _days.get(_experts_file(index)[0]) if _days else None


def forget_speed(index):
    """The next disk_speed() measures."""
    path, name = _experts_file(index)
    _speeds.pop(path, None)
    _days.pop(path, None)
    known = _remembered()
    if known.pop(name, None):
        _remember(known)


def doubt_speed(index, seconds, waited, read, asked):
    """After the first step: was a remembered speed wrong by more than 15%? Then the next clip measures it again, and this returns a line that says so. The step took `seconds` and read
    `read` bytes; `asked`: with those of the next step that were already on their way. If the card did not wait, the SSD may be quicker than it had to be."""
    day = speed_day(index)
    if day is None or seconds <= 0:
        return None
    speed, least, most = _speeds[_experts_file(index)[0]], read / seconds / 1e9, asked / seconds / 1e9
    if least <= 1.15 * speed and (most >= .85 * speed or waited < .25 * seconds):
        return None
    forget_speed(index)
    return f"In the first step the SSD gave about {(least if least > speed else most):.1f} GB/s, not the {speed:.1f} GB/s measured on {day}. The next clip measures it again."


def disk_speed(index, seconds=1.5, threads=L.THREADS):
    """GB/s of direct reads of 768 KB at random places of the experts file, as the loader does them. Measured once, then remembered, see doubt_speed()."""
    path, name = _experts_file(index)
    known = {} if path in _speeds else _remembered().get(name)
    if known:
        _speeds[path], _days[path] = known["gb_s"], known["day"]
    if path not in _speeds:
        lib, (fd, direct), piece = L.library(), L.open_direct(path), 2 * L.UNIT
        memory, places = L.Memory(256 * piece, "cpu"), os.path.getsize(path) // piece
        reads, half, total = L.Reads(lib, [fd], threads), 128, 0
        try:
            def batch(i):
                return reads.submit([(random.randrange(places) * piece, piece, memory.address + (i % 2 * half + j) * piece) for j in range(half)])
            batch(0)                                                   # wakes the disk, and keeps two batches on their way as the loader does
            batch(1)
            reads.wait()
            t, i = time.perf_counter(), 2
            while time.perf_counter() - t < seconds:
                batch(i)
                reads.wait()
                total += half * piece
                i += 1
            took = time.perf_counter() - t
            _speeds[path] = total / took / 1e9
            _remember({**_remembered(), name: {"gb_s": round(_speeds[path], 3), "day": time.strftime("%Y-%m-%d")}})
        finally:
            reads.drain()
            memory.close()
            L.close_file(fd)
    return _speeds[path]


def slower(device, processors=None):
    """How many times slower than the RTX 5090 this card should be, from its number of processors. Fits the RTX PRO 4500 (82): 14.8 s per step where the
    RTX 5090 (170) takes 7.0. The RTX PRO 4000 (70) needs 1.3 times as long as this says, older cards up to twice as long."""
    return max(1., 170 / (processors or torch.cuda.get_device_properties(device).multi_processor_count))


def gpu_seconds(tokens):
    """The card's own work per step on an RTX 5090. Attention grows with the square: 2.4 s at 30,800 tokens, 297 s at 343,352. The rest is linear:
    4.6 s and 47 s. Measured whole: 7.0 s at 30,814 tokens (jobs/log/00_R_1e2_N_ksampler.log, steps 7 to 16, where the card sets the pace)."""
    n = tokens / 30814
    return .4 + 4.2 * n + 2.4 * n * n


LEAST = 1.4                                                        # with 1.25 after the first step, a person in the background turned into another
QUALITY = {"fast": LEAST, "balanced": 1.58, "best": 2.25}                         # bits per weight


def few_bits(steps):
    """What to say about a plan with fewer bits than we would choose, or None."""
    if isinstance(steps, list) and min(steps[1:], default=4) < LEAST:
        return f"Below {LEAST} bits after the first step, people in the background changed in our tests."


def _plan(text):
    """'1*1+2.25*15' -> its 16 numbers. [] if it cannot be read."""
    try:
        return [b for b, n in ((float(b), int(n or 1)) for b, _, n in (p.partition("*") for p in text.replace(",", ".").split("+"))) for _ in range(n)]
    except ValueError:
        return []


def bits_per_pass(text, levels, passes):
    """A plan with one entry per step, for a sampler that asks the model more often. levels: of every step. passes: of every time it asks. Each gets the entry of the step that is as noisy."""
    typed = str(text).strip().lower().lstrip("e")
    plan = _plan(typed) if "*" in typed or "+" in typed else []
    if not plan or len(plan) == len(passes):
        return text
    if len(plan) != len(levels):
        raise SetupError(f"bits: this plan has {len(plan)} entries, and the clip has {len(levels)} steps. Write one entry per step, like 1*1+2.25*{len(levels) - 1}.")
    return "+".join(f"{plan[max(0, sum(level >= p - 1e-5 for level in levels) - 1)]:g}" for p in passes)


def fixed_bits(text, count=16, start=1.):
    """'auto' -> None, 'rise' -> 'rise'. '2.25' -> 1 bit in the first step, then 2.25. '1*1+2.25*15' -> just that. start: the first noise level. A clip that goes on
    from the middle has no step that hardly moves it."""
    text = str(text).strip().lower().lstrip("e")
    if text in ("", "auto"):
        return None
    if text == "rise":
        return text
    steps = _plan(text)
    if steps and "+" not in text and "*" not in text:
        steps = [1. if start > .97 else steps[0]] + steps * (count - 1)
    if len(steps) != count or not all(1 <= b <= 4 for b in steps):
        raise SetupError(f"bits: write auto, rise, a number from 1 to 4, or a plan for the {count} steps like 1*1+2.25*{count - 1}, not '{text}'.")
    return steps


def least_bits(wish, levels, loras, typed=False, shift=SHIFT):
    """The fewest bits that an expert may get, for every step. wish: 1, 2 or 4, one number per step, or None for auto: 2 in steps with a LoRA if there are few, otherwise 1.
    There, experts at 1 bit left coloured streaks and ghost letters in the clip. typed: the user wrote the bits himself, auto leaves them alone.
    levels: the video's noise levels. Few steps are large ones, whatever their number: a sampler may call the model twice per step."""
    even = [v / (shift - (shift - 1) * v) for v in levels]
    if wish is None:
        from .when import working
        wish = [2 if on else 1 for on in working(loras, levels)] if not typed and max(a - b for a, b in zip(even, even[1:])) > 1 / 9.5 else 1
    return list(wish) if isinstance(wish, (list, tuple)) else [wish] * (len(levels) - 1)


def choose_bits(tokens, disk, kept_gb, quality, slow, levels, rise=False, clips=1):
    """The same on every PC, so that a seed gives the same clip; only rise adds what the SSD can bring while the card works. levels: the video's noise levels. 1 bit in the first step if it hardly moves the clip, then the same number in all others. A plan with few bits early and many at the
    end looked better by calculation, but in a finished clip it broke the movement of a body."""
    bits = max(QUALITY[quality], precision.free(kept_gb, disk, slow * clips * gpu_seconds(tokens))) if rise else QUALITY[quality]
    n = next(i for i, level in enumerate(levels) if level != levels[0])                 # with cfg, two passes share the first level
    return [1. if levels[n] > .97 else bits] * n + [bits] * (len(levels) - 1 - n)
