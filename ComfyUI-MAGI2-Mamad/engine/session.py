"""One clip or several from the settings, and what stays in RAM until the next one.

prepare() runs before the text is encoded: it checks everything, then fetches a part of the first step in the background.
run() makes the clips: as many at once as fit and pay off, the others after them."""
import contextlib
import gc
import logging
import threading
import time
import traceback
import weakref
from pathlib import Path
from types import SimpleNamespace

import torch

from . import estimate, kernels, lora, plan as whole_plan, precision, references as R, settings as S, when
from .clips import share_out
from .layout import FPS, LAYERS, first_step, lengths, token_count
from .loader import THREADS, Loader, make_plan
from .one_size import OneSizeLoader
from .model import Clip, Model
from .parts import Parts
from . import sparse
from .report import Changed
from .small import sizes_of
from .sparse import give
from .steps import sample, schedule
from .system import names_the_test
from .trunk import Trunk, can_read_each_step

log = logging.getLogger("MAGI-2 Home")
STATS = Path(__file__).parent / "audio_latent_stats.safetensors"
OPTIONS = dict(read_ahead="auto", retries=3, keep_free_gb=S.KEEP, attention=None, piece=None, waiting=None, disk=None)      # attention: a sparse.Choice. piece: tokens at once, 0: never in pieces, None: auto. disk: False: no trunk layers from the SSD
_holder = lambda: None                              # weak: the session that holds RAM now. Two shares would not fit.


FULL = "The card ran out of memory in step {}. Choose a smaller or shorter clip, or close other programs that use the card. {}"


def _fit(e, width, height, seconds, fps, refs):
    """What would fit, after a CardFull."""
    fits = max((i / 2 for i in range(2, int(2 * seconds) + 1) if token_count(width, height, i / 2, S.TEXT, fps, refs) + 1000 <= e.tokens - 100), default=0)
    return f"At {width} x {height}, " + (f"up to {fits:g} s should fit." if fits else "not even 1 s fits by our calculation.")


def _cheaper(options):
    return options["attention"] is not None and options["attention"].method != "full"


def tables_gb(options, tokens, clips=1, refs=0):
    """The card's memory that Mamad-Attn needs beyond full attention."""
    if options.get("attention") is None or options["attention"].method != "mamad":
        return 0.
    return sparse.tables_gb(tokens, clips, refs, bool(sparse._without_kernels("cuda")))


def _way_out(options):
    return " Or set 'MAGI-2 Home Attention' to full: then the clip can be computed in pieces." if _cheaper(options) and options["piece"] is None else ""


class Session:
    """Belongs to the node. ComfyUI drops the node when another workflow runs or when the user frees the memory; the RAM goes with it."""

    def __init__(self):
        self.loader, self.trunk, self.key, self.setup, self.thread, self.failed, self.warming, self.planned, self.saved = None, None, None, None, None, None, False, None, None

    def close(self):
        self._join()
        if self.loader is not None:
            self.loader.close()
        if self.trunk is not None:
            self.trunk.close()
        self.loader = self.trunk = self.key = self.setup = None

    def _join(self, check=lambda: None):
        """Ends the reading ahead after the head it is at. Everything that it brought stays. `check` may raise to stop the run."""
        self.warming = False
        if self.thread is not None:
            while self.thread.is_alive():
                self.thread.join(.2)
                check()
            self.thread = None

    def _say_the_time(self, c, small, width, height, seconds):
        """One line in the log: the seconds of all steps by calculation, at every size of the clip. Only a line, so nothing here may stop a clip."""
        try:
            steps, video, way = len(c.budget), lengths(seconds, c.fps)[0], c.options["attention"]
            way = way and dict(method=way.method, first=way.first or first_step(way.method, steps, bool(c.loras), way.short), last=way.last, tau=way.tau, tau_noise=way.tau_noise, keep=way.keep, extra=way.extra,
                               full_layers=len(way.full_layers), automatic=not way.first)
            loras, card, whole = [estimate.lora(x["path"], x["strength"], x["skip"]) for x in c.loras], torch.cuda.get_device_name(c.device), video * (width // 16) * (height // 16)
            sizes, times = [*((s.steps, s.width, s.height) for s in (small.chain() if small else ())), (steps, width, height)], []
            for i, read in enumerate(c.reading):
                w, h = next((w, h) for until, w, h in sizes if i < until)
                own = video * (w // 16) * (h // 16)
                times.append(((w, h), max(read, c.together * estimate.one_step(way, i, c.tokens - 1000 - whole + own, own, whole, card, c.plan, estimate.link_now(), loras, c.slow))))
            each = [(size, [s for at, s in times if at == size]) for size in dict.fromkeys(at for at, _ in times)]
            log.info("About %.0f s for the %d steps%s.", sum(s for _, s in times), steps, "" if len(each) < 2 else ": " + ", ".join(f"{len(some)} at {w} x {h} with {sum(some) / len(some):.0f} s" for (w, h), some in each))
        except Exception as e:
            log.info("No time by calculation for these steps (%s: %s).", type(e).__name__, e)

    # ---- before the text is encoded

    @names_the_test
    def prepare(self, experts, trunk, width, height, seconds, ram_gb, card_gb=None, ssd_gb_s=None, bits=None, quality="balanced", trunk_layers=None, fps=FPS, levels=None, refs=None, device=None,
                say=lambda text: None, ahead=True, check=lambda: None, options=None, clips=1, loras=(), min_bits=None, text_gb=S.TEXT_FILE):
        """Checks the files, the memory and the SSD, and chooses what is on auto. The prompt has no part in it: a seed and settings
        give the same clip whatever ran before. With `ahead`, a thread then reserves the RAM and starts to read. options: see OPTIONS.
        loras: [{"path", "strength", "skip"}]. min_bits: the fewest bits that an expert may get, see settings.least_bits.
        text_gb: RAM that the text encoder will need meanwhile."""
        global _holder
        self._join()
        levels, options, notes = levels or schedule(), {**OPTIONS, **(options or {})}, []
        wish = str(experts), str(trunk), width, height, seconds, ram_gb, card_gb, ssd_gb_s, bits, quality, trunk_layers, fps, levels, R.count(refs), str(device), options, clips, _named(loras), min_bits
        steps = len(levels[0]) - 1
        S.check_card(device)
        index, file = S.check_experts(experts), S.check_trunk(trunk)
        if width % 16 or height % 16:
            raise S.SetupError(f"Width and height must be multiples of 16, not {width} x {height}.")
        other = _holder()
        if other is not None and other is not self:
            other.close()
        gc.collect()
        torch.cuda.empty_cache()
        size, more = token_count(width, height, seconds, S.TEXT, fps, refs), R.count(refs)
        if more:
            say(f"The references add {more:,} tokens to the {size - more:,} of {'the' if clips == 1 else 'every'} clip: about {more / (size - more):.0%} more for the card to compute in every step")
        keep, slow = list(self.key[-1]) if self.key else None, S.slower(device)
        held = ((self.loader.host_bytes if self.loader else 0) + (self.trunk.size if self.trunk else 0)) / 1e9
        pictures = fps * seconds * width * height * 12 / 1e9 * (clips + 1) / 2     # all clips are there as pictures, and one of them twice
        if ssd_gb_s is None and not S.speed_known(index):
            say("Testing the SSD")
        disk = ssd_gb_s or S.disk_speed(index)
        day = None if ssd_gb_s else S.speed_day(index)
        tables = tables_gb(options, size, clips, more)
        together = 1 if clips == 1 or card_gb is not None else share_out(clips, size, file, index, device, disk, ram_gb, held, pictures, quality, bits, slow, levels[0], trunk_layers, keep, options["keep_free_gb"], loras=loras, min_bits=min_bits,
                                                                                    **({"lora_gb": lora.size_gb(loras) + tables} if tables else {}))
        tight = small = None
        try:
            card, away = S.choose_card(card_gb, size + 1000, file, index, device, lora.size_gb(loras) + tables, trunk_layers, keep, together, options["keep_free_gb"])
        except S.CardFull as e:
            (card, away), together, small = e.plan, 1, e
        away_gb, asked = sum(S.layer_sizes(file)[i] for i in away) / 1e9 + lora.size_gb(loras, True), ram_gb
        if ram_gb is None:                                                         # auto: once chosen it stays, while the PC has room left
            stays = lambda free: held and self.key[-1] == tuple(away) and free > S.leave_gb(pictures) - 2
            free = S.free_ram_gb()
            if not stays(free):
                free = S.settled_ram_gb(check)
            ram_gb = self.key[2] if stays(free) else S.auto_ram(index, free, held, pictures)
        p, from_ssd = None, []
        clip, pc = self._ask(file, index, device, size, clips, disk, slow, held, pictures, loras, options, levels[0], bits, quality, min_bits)
        if small or options["piece"] or S.host_gb(ram_gb, index, away_gb) + S.RAM_RESERVE > S.free_ram_gb() + held:            # today's way has no room: engine/plan.py looks for another
            by_hand, cheaper = dict(card_gb=card_gb, ram_gb=asked, trunk_layers=trunk_layers, piece=options["piece"], waiting=options["waiting"] if options["piece"] else None, disk=options["disk"]), _cheaper(options)
            whole = SimpleNamespace(**{**vars(clip), "lora_gb": clip.lora_gb + tables})                # in pieces there are no tables
            p = self._other_way(file, whole, pc, {**by_hand, "piece": 0} if cheaper else by_hand)
            if cheaper and (options["piece"] or not (p and p.fits)):                             # parts.py knows only full attention
                mamad = options["attention"].method == "mamad" and not sparse._without_kernels("cuda")                 # it can be computed in pieces, see parts.chosen_pairs()
                q = self._other_way(file, SimpleNamespace(**{**vars(clip), "lora_gb": clip.lora_gb + whole_plan.MAMAD_GB * size}) if mamad else clip, pc, by_hand)
                if q and q.piece and mamad:
                    p = q
                elif q and q.piece:
                    was = options["attention"].method
                    p, options = q, {**options, "attention": None}
                    notes.append(Changed(f"Attention: full instead of {sparse.MAMAD if was == 'mamad' else was}, because this clip is computed in pieces. " + ("There Mamad-Attn needs our kernels for RTX 30, 40 and 50 cards, and this card cannot run them." if was == "mamad" else "Only Mamad-Attn and full attention can do that.")))
                    log.warning("%s", notes[-1])
            if p and not p.fits and not p.piece:
                p = None
        if p:
            log.info(p.why)
            say(p.why)
            card, from_ssd, away, together = p.share_gb, p.disk, sorted(p.away + p.disk), p.together
            away_gb = (sum(S.layer_sizes(file)[i] for i in p.away) + 2 * max((S.layer_sizes(file)[i] for i in p.disk), default=0)) / 1e9 + lora.size_gb(loras, True)
            ram_gb, options = away_gb + p.stay_gb + p.ring_gb, {**options, "keep_free_gb": p.keep_free_gb}
            beside = " and ".join(name for name, there in (("references", more), ("several clips", clips > 1)) if there)
            if p.piece and beside and options["attention"] and options["attention"].method == "mamad":
                S.not_tested(f"{sparse.MAMAD} is not tested yet with {beside} in clips that are computed in pieces.")
        elif small:
            tight = _fit(small, width, height, seconds, fps, refs)
            S.not_tested(f"{small.line} {tight}")
        self.planned = p
        key = str(experts), str(trunk), ram_gb, ssd_gb_s, str(device), index["id"], together, lora.size_gb(loras, True), tuple(from_ssd), tuple(away)      # LoRAs on experts take RAM too
        if self.key != key:                                                        # also when a clip needs another number of layers in RAM
            self.close()
        if self.loader is None:
            S.check_ram(ram_gb, index, away_gb, asked is None, check)
        held = ((self.loader.host_bytes if self.loader else 0) + (self.trunk.size if self.trunk else 0)) / 1e9
        early, why = S.ahead_now(options["read_ahead"], ram_gb, index, away_gb, held, text_gb=text_gb)
        stay, ring = (p.stay_gb, p.ring_gb) if p else S.split_ram(ram_gb, disk, index, away_gb, together)
        budget = S.choose_bits(size, disk, stay + card, quality, slow, levels[0], bits == "rise", together) if bits in (None, "rise") else list(bits)
        most = max(float(n) for n in index["levels"])
        if max(budget) > most:
            notes.append(f"{most:g} bits at most, because magi2_experts_2bit_to_4bit is missing.")
        least = S.least_bits(min_bits, levels[0], loras, bits not in (None, "rise"))
        if max(least) > 1:
            notes.append(f"No expert gets less than {max(least):g} bits" + (", because a LoRA is used with few steps: experts at 1 bit left coloured streaks there." if min_bits is None else ".") + " Setting: min_bits.")
        budget = [min(max(b, m), most) for b, m in zip(budget, least)]
        if "bits" in index:
            budget, notes = [index["bits"]] * steps, [f"This is Alisson's {'QTIP' if index['forms'][0][0][0] < 4 else '4-bit'} file, with {index['bits']:g} bits for every expert: quality, bits and min_bits change nothing."]
        needs = S.host_gb(0., index, away_gb) - S.L.HEADS * index["side_bytes"] / 1e9
        if asked is not None and asked < needs - .5:
            notes.append(f"ram_gb is {asked:g}, but this clip needs at least {needs:.0f} GB of RAM.")
        if bits is None and len(budget) > 1 and budget[0] == budget[1] and max(least) == 1 and "bits" not in index:
            notes.append("The first step takes as many bits as the others: with this noise schedule it already shapes the clip.")
        for note in notes:
            log.info(note)
        again = sum(S.layer_sizes(file)[i] for i in from_ssd) / 1e9 / disk                            # seconds of every step for the layers that come from the SSD
        work = [slow * together * S.gpu_seconds(size)] * steps
        reading = [r + again for r in precision.seconds(budget, stay + card, disk, 0, index.get("gb"))]
        total = sum(max(w, r) for w, r in zip(work, reading))
        chosen = precision.text(budget)
        if "4" not in index["levels"] and "bits" not in index:
            log.info("magi2_experts_2bit_to_4bit.safetensors is not there: no expert gets more than 2 bits. We judged clips only with all three files.")
        log.info("%d tokens, SSD %.1f GB/s, %.1f GB of experts in RAM (and %.1f GB on their way) and %.1f GB on the card. Bits per weight in the steps: %s.",
                 size, disk, stay, ring, card, chosen)
        if clips > 1:
            line = f"{clips} clips, {'all' if together == clips else together} at once{'' if together == clips else ', the others after them'}"
            log.info(line + ". Clips at once share one reading of the experts in every step.")
            say(line)
            if together == 1 and card_gb is not None:
                notes.append("The clips are computed one after the other, because card_gb is set by hand. With card_gb -1, as many run at once as fit.")
                log.info("%s", notes[-1])
        if len(away) > len(from_ssd):
            log.info("The card is too small for the whole trunk: %d of its %d layers, %.1f GB, wait in RAM and come to the card in every step.", len(away) - len(from_ssd), LAYERS, away_gb)
        if from_ssd:
            log.info("%d of the trunk's %d layers fit neither on the card nor in RAM: they are read from the SSD in every step, about %.1f s of it.", len(from_ssd), LAYERS, again)
        if total > 1.5 * sum(work) and disk < 3.4:                                # a good SSD that is merely slower than the card is no reason to warn
            time_ = lambda s: f"{s / 60:.0f} minutes" if s > 90 else f"{s:.0f} seconds"
            slow_ssd = (f"The SSD with the experts reads only {disk:.2g} GB/s, so the {steps} steps take about {time_(total)} instead of {time_(sum(work))}: "
                        "move the experts' files to a faster NVMe SSD, or give the node more RAM.")
            log.warning(slow_ssd)
            say(slow_ssd)
        self.setup = SimpleNamespace(wish=wish, file=file, index=index, key=key, device=device, ram_gb=ram_gb, stay=stay, ring=ring, card_gb=card,
                                     auto=card_gb is None and trunk_layers is None, ram_asked=asked, away=away, away_gb=away_gb, from_ssd=from_ssd, plan=p, piece=p.piece if p else 0, waiting=p.waiting if p else 0, clip=clip, pc=pc, pictures=pictures, tokens=size + 1000, ref_tokens=more, ref_pictures=0 if refs is None else len(refs.images), together=together,
                                     budget=budget, least=least, chosen=chosen, disk=disk, disk_day=day, levels=levels, fps=fps, options=options, notes=notes, loras=list(loras), tight=tight, reading=reading, slow=slow,
                                     asked=dict(attention=options["attention"].method if _cheaper(options) else None, quality=quality, asked_bits="file" if "bits" in index else bits if bits in (None, "rise") else "own", auto_ram=asked is None, auto_card=card_gb is None, auto_layers=trunk_layers is None, auto_disk=ssd_gb_s is None))
        _holder = weakref.ref(self)
        if not ahead:
            early, why = False, "the text was there already"
        self.setup.read_ahead = early, why
        if ahead:
            log.info("Reading the experts while the text is encoded: %s (%s). Setting: read_ahead.", "yes" if early else "no", why)
        if early:
            self.warming, self.failed = True, None
            self.thread = threading.Thread(target=_ahead, args=(weakref.ref(self),), daemon=True, name="MAGI-2 ahead")
            self.thread.start()
        return self.setup

    def _ask(self, file, index, device, size, clips, disk, slow, held, pictures, loras, options, levels, bits, quality, min_bits):
        """This clip and this PC, as engine/plan.py wants them."""
        fixed, free = list(bits) if bits not in (None, "rise") else None, S.free_ram_gb() + held
        usual = [index["bits"]] * (len(levels) - 1) if "bits" in index else fixed or S.choose_bits(size, disk, 0., quality, slow, levels)
        least = 1 if fixed or "bits" in index else max(S.least_bits(min_bits, levels, loras, False))
        clip = whole_plan.clip_of(size, usual, clips, index.get("gb"), pictures, lora.size_gb(loras), lora.size_gb(loras, True), asked=bits, quality=quality, levels=levels, min_bits=least)
        card = [x / 1e9 for x in torch.cuda.mem_get_info(device)]
        return clip, whole_plan.pc_of(*card, free, disk, S.layer_sizes(file), index, estimate.link_now(), slow=slow, lock_gb=S.lockable_gb(), keep_free_gb=options["keep_free_gb"])

    def _other_way(self, file, clip, pc, by_hand):
        """The plan of engine/plan.py. Settings made by hand are kept. fits=False: by calculation nothing fits, and this lacks the least."""
        wish = {k: v for k, v in by_hand.items() if v is not None}
        if not can_read_each_step(file):
            wish["disk"] = False
        p, last = whole_plan.choose(clip, pc, wish, self.planned), self.planned
        if last and self.loader and (last.away, last.disk, last.piece, last.waiting) == (p.away, p.disk, p.piece, p.waiting) and last.ram_gb + S.RAM_RESERVE <= pc.ram_free_gb and abs(last.ram_gb - p.ram_gb) < 3:
            p.stay_gb, p.ring_gb, p.ram_gb = last.stay_gb, last.ring_gb, last.ram_gb            # a small change of the free RAM is not worth reading everything again
        return p

    def _in_pieces(self, c):
        """The plan with at least 10% less of the card for the clip itself, for a clip that has started. None if there is none."""
        if c.options["piece"] is not None or _cheaper(c.options):
            return None
        now = c.plan or whole_plan.Plan(away=[i for i in c.away if i not in c.from_ssd], disk=c.from_ssd, together=c.together, keep_free_gb=c.options["keep_free_gb"], share_gb=c.card_gb, stay_gb=c.stay, ring_gb=c.ring, ram_gb=c.ram_gb)
        c.pc.ram_free_gb = S.free_ram_gb() - whole_plan.waiting_gb(now)                          # smaller() counts the waiting tokens' RAM as taken, but the last try gave it back
        return whole_plan.smaller(now, c.clip, c.pc)

    def _fewer_layers(self, c):
        """The same plan with 2.5 GB less of the trunk on the card, for a clip that has started. None if no layer is left there or the RAM has no room."""
        sizes, less = S.layer_sizes(c.file), 0.
        stay = [i for i in range(len(sizes)) if i not in c.away]
        n = len(stay)
        while n and less < 2.5:
            n, less = n - 1, less + min(sizes[i] for i in stay) / 1e9
        if not c.plan or not c.auto or n == len(stay):
            return None
        held = ((self.loader.host_bytes if self.loader else 0) + (self.trunk.size if self.trunk else 0)) / 1e9
        pc = SimpleNamespace(**{**vars(c.pc), "card_free_gb": 1e3, "card_total_gb": 1e3, "ram_free_gb": S.free_ram_gb() + held})            # how full the card is was seen: only the RAM is a question
        wish = dict(trunk_layers=n, card_gb=0., piece=c.piece, together=c.together, **({"waiting": c.waiting} if c.piece else {}), **({} if c.ram_asked is None else {"ram_gb": c.ram_asked}), **({} if c.options["disk"] is None and can_read_each_step(c.file) else {"disk": False}))
        p = whole_plan.choose(c.clip, pc, wish)
        return p if p.fits else None

    def _take(self, c, p, say):
        """Another division of the trunk: everything that waits in RAM is loaded again."""
        self.close()
        sizes = S.layer_sizes(c.file)
        c.plan, c.from_ssd, c.away, c.card_gb, c.stay, c.ring = p, p.disk, sorted(p.away + p.disk), 0., p.stay_gb, p.ring_gb
        c.away_gb = (sum(sizes[i] for i in p.away) + 2 * max((sizes[i] for i in p.disk), default=0)) / 1e9 + lora.size_gb(c.loras, True)
        c.ram_gb = c.away_gb + c.stay + c.ring
        c.key = (*c.key[:2], c.ram_gb, *c.key[3:-2], tuple(c.from_ssd), tuple(c.away))
        text = f"The card's memory ran out in step {self.step + 1}. The clip goes on from there with {len(sizes) - len(c.away)} of the trunk's {len(sizes)} layers on the card"
        c.notes.append(text + ". It stays the same clip.")
        say(text)
        log.info(p.why)

    def _go_on(self, c, plan, say):
        """The clip goes on in the pieces of this plan."""
        c.plan, c.piece, c.waiting = plan, plan.piece, plan.waiting
        text = f"The card's memory ran out in step {self.step + 1}. The clip goes on from there " + (f"in pieces of {c.piece:,} tokens" if c.piece < c.clip.tokens else "with its data in RAM between the parts of the work" if c.waiting else "with less on the card")
        c.notes.append(text + ". It stays the same clip.")
        say(text)
        log.info(plan.why)

    def _open(self, say=lambda text: None):
        """The loader with its RAM share, the same one as long as the settings did not change."""
        c = self.setup
        if self.loader is None:
            say(f"Reserving {S.host_gb(c.ram_gb, c.index, c.away_gb):.0f} GB of RAM. If ComfyUI closes now, another program needed the RAM too: lower ram_gb")
            if c.away and self.trunk is None:
                self.trunk = Trunk(c.file, c.away, c.device, **({"disk": c.from_ssd} if c.from_ssd else {}))
            try:
                self.loader, self.key = (OneSizeLoader if "slot" in c.index else Loader)(c.index, c.stay, c.device, ring_gb=c.ring), c.key
            except BaseException:
                if self.trunk is not None:
                    self.trunk.close()
                    self.trunk = None
                raise
        return self.loader

    # ---- the clip

    @names_the_test
    @S.L.fewer_threads()
    def run(self, text, experts, trunk, width, height, seconds, seed, ram_gb, card_gb=None, ssd_gb_s=None, bits=None, quality="balanced", trunk_layers=None,
            fps=FPS, levels=None, frames=None, sound=None, noise=None, refs=None, drive=None, device=None, say=lambda text: None, check=lambda: None, progress=lambda done, total, clean: None, options=None,
            loras=(), min_bits=None, small=None):
        """Video and sound latents on the CPU. ram_gb, card_gb, ssd_gb_s and bits: None chooses them. levels: from
        steps.schedule(), None is the model's own. frames: given latent frames, {number: normalised Wan 2.2 latent [48, 1, h, w]}, -1 is the
        last one. sound: the given beginning of the sound, normalised [n, 64]; what is longer than the clip is not used.
        noise: video [48, T, h, w] and sound [A, 64] to start from, None makes them from the seed. refs: latents of
        references.py. `check` may raise to stop the run.
        With lists of texts, seeds and noise (or None), one of each per clip, it returns a list of such pairs. They share frames, sound and refs.
        drive: another sampler leads. text is then a list of what that sampler asks for, levels has one entry per pass of the model, and drive(call) returns
        the result, with call(number of the text, video, sound, video's noise level, sound's noise level) -> their velocities.
        It keeps given frames and sound itself.
        small: small.Small, the first steps at a smaller size. A drive then calls call.change(work) once between both sizes, and gets what work() returns."""
        several = isinstance(text, list) and drive is None
        texts, seeds, noise = (text, seed, noise or [None] * len(text)) if several else (text if drive else [text], [seed], [noise])
        if not texts or (several and not len(texts) == len(seeds) == len(noise)) or any(t.ndim != 2 or t.shape[1] != 5120 or not len(t) for t in texts):
            raise S.SetupError("The text input is not a MAGI-2 text embedding. Connect 'MAGI-2 Home Text Encode'.")
        given, sound = given_parts(frames, sound, width, height, seconds, fps)
        levels = levels or schedule()
        self._join(check)
        if self.failed:
            failed, self.failed, self.setup = self.failed, None, None
            raise failed
        clips, self.reports = len(texts) if several else 1, []
        if self.setup is None or self.setup.wish != (str(experts), str(trunk), width, height, seconds, ram_gb, card_gb, ssd_gb_s, bits, quality, trunk_layers, fps, levels, R.count(refs), str(device),
                                                     {**OPTIONS, **(options or {})}, clips, _named(loras), min_bits):
            self.prepare(experts, trunk, width, height, seconds, ram_gb, card_gb, ssd_gb_s, bits, quality, trunk_layers, fps, levels, refs, device, say, ahead=False, check=check, options=options, clips=clips,
                         loras=loras, min_bits=min_bits)
        c = self.setup
        c.small = small
        self._say_the_time(c, small, width, height, seconds)
        with torch.inference_mode(False), torch.no_grad(), torch.cuda.device(device):    # the loader's threads must write into these tensors
            own = {id(t): t.detach().float().clone() for t in texts}                     # clips with the same text share it
            texts, made = [own[id(t)] for t in texts], []
            put = lambda x: x.detach().to(device, torch.float32, copy=True)
            given = dict(refs=R.ready(refs, STATS, device) if R.count(refs) else None, frames={i: put(x) for i, x in given.items()},
                         sound=None if sound is None else put(sound))
            if small:
                for s in small.chain():
                    s.frames = {i: put(x) for i, x in s.frames.items()}
            tries, broke, self.saved = 0, 0, None                                         # saved: what a clip needs to go on after its last finished step
            while True:
                self.step, c.tries, again = self.saved.step if self.saved else 0, 0 if self.saved else tries, False
                try:
                    with S.CardLimit(device, c.options["keep_free_gb"]) if not c.tight else contextlib.nullcontext():       # by calculation it does not fit: PyTorch may take all there is
                        wanted = list(zip(texts, seeds, noise)) if drive is None else [(t, seeds[0], noise[0]) for t in texts]
                        result = self._clips(c, made, wanted, given, (width, height, seconds, fps), say, check, progress, drive)
                    if S.free_ram_gb() < 2 * c.pictures:
                        log.info("The finished pictures need up to %.1f GB of RAM, so the model's share of it is given back. The next clip loads it again.", 2 * c.pictures)
                        self.close()
                    return result if several or drive else result[0]
                except torch.cuda.OutOfMemoryError as e:
                    traceback.clear_frames(e.__traceback__)                              # they hold the model
                    kept, self.step = self.saved, self.saved.step if self.saved else 0
                    if kept and self.step != broke:                                      # it got further than the last time
                        tries, broke = 0, self.step
                    if c.tight and c.auto:
                        raise S.SetupError(FULL.format(self.step + 1, c.tight) + _way_out(c.options)) from None
                    share = kept and c.card_gb > 0                                           # experts on the card can still give way
                    pieces = self._in_pieces(c) if not share and (c.plan and c.card_gb <= 0 or not c.auto or tries >= c.options["retries"]) else None
                    fewer = self._fewer_layers(c) if not share and not pieces else None                  # last: more of the trunk leaves the card
                    if not pieces and not fewer and not share and (not c.auto or tries >= c.options["retries"]):
                        raise S.SetupError(f"The card ran out of memory in step {self.step + 1}. " + ("Another program probably took some of it during the clip: close it, or raise keep_free_gb, and start the clip again. " if self.step > 1 else "")
                                           + (("Or choose" if self.step > 1 else "Choose") + " a smaller or shorter clip." if c.auto else "Set trunk_layers and card_gb to -1, or lower them.") + _way_out(c.options)) from None
                    tries, again = tries + 1, True
                except BaseException as e:
                    traceback.clear_frames(e.__traceback__)
                    if c.tight and isinstance(e, RuntimeError) and S.card_was_full(e):
                        raise S.SetupError(FULL.format(self.step + 1, c.tight) + _way_out(c.options)) from None
                    raise
                finally:
                    self.setup = None                                                    # the next clip looks at the PC again
                    if self.loader is not None:
                        self.loader.stop()
                    if not again:
                        self.saved = None
                    gc.collect()
                    torch.cuda.empty_cache()
                if fewer:
                    self._take(c, fewer, say)
                    self.setup = c
                    continue
                if pieces:
                    self._go_on(c, pieces, say)
                elif kept:
                    c.notes.append(f"The card's memory ran out in step {kept.step + 1}, so that step was computed again with less on the card. The clip is the same.")
                    say(f"The card's memory ran out in step {kept.step + 1}. The finished steps are kept, and this one is computed again with less on the card")
                else:
                    say("The card is fuller than expected: trying again with a smaller share for the experts")
                while True:
                    if c.plan or not c.auto or kept and c.card_gb > 0:                                                           # its layers stay where they are; only the experts' share gets smaller
                        card, away = c.card_gb, c.away
                        break
                    try:
                        card, away = S.choose_card(None, c.tokens, c.file, c.index, device, 2.5 * tries + lora.size_gb(c.loras) + tables_gb(c.options, c.tokens, c.together, c.ref_tokens), clips=c.together, spare=c.options["keep_free_gb"])
                        break
                    except S.CardFull as e:
                        pieces = self._in_pieces(c) if c.together == 1 or kept else None
                        if pieces:
                            self._go_on(c, pieces, say)
                            card, away = c.card_gb, c.away
                            break
                        if c.together == 1 or kept:                                      # the last try: the least that can be on the card, without a limit
                            (card, away), c.tight = e.plan, _fit(e, width, height, seconds, fps, refs)
                            S.not_tested(e.line)
                            break
                        c.together -= 1
                if away != c.away:                                                       # more of the trunk goes to RAM, so the shares change
                    self.close()
                    c.away, c.away_gb, c.key = away, sum(S.layer_sizes(c.file)[i] for i in away) / 1e9 + lora.size_gb(c.loras, True), (*c.key[:-1], tuple(away))
                    S.check_ram(c.ram_gb, c.index, c.away_gb, check=check)
                    c.stay, c.ring = S.split_ram(c.ram_gb, c.disk, c.index, c.away_gb, c.together)
                c.card_gb = card if pieces else min(card, max(0., c.card_gb - 2.5))                          # another program took some: try again with a smaller share
                self.setup = c

    def _clips(self, c, made, wanted, given, shape, say, check, progress, drive=None):
        """Appends the video and the sound of every clip that is not in `made` yet, and returns them all. With `drive`: what that returns.
        given: references, frames and sound, for all clips."""
        start, (*size, fps) = time.time(), shape
        loader = self._open(say)
        check()
        say("Loading the trunk")
        stages = lora.stages(c.loras, c.file, c.device, log.info)
        model = Model(c.file, c.device, check, self.trunk, stages[0][1] if len(stages) == 1 else None)
        model.stages = stages
        for line in when.lines(c.loras, c.levels[0]):
            if line not in c.notes:
                c.notes.append(line)
                (log.warning if isinstance(line, Changed) else log.info)("%s", line)
        model.parts = Parts(c.piece, c.waiting, c.device) if c.piece else None
        try:
            return self._all(c, model, made, wanted, given, size, fps, start, say, check, progress, drive)
        finally:
            if model.parts:
                model.parts.close()

    def _all(self, c, model, made, wanted, given, size, fps, start, say, check, progress, drive):
        count = len(wanted)
        if count > 1:
            model.project(*(text for text, _, _ in wanted))
        def clips(some, first=0):
            name = lambda i: "" if count == 1 else f"Text {i + 1}: " if drive else f"Clip {first + i + 1}: "
            out, small = [], c.small
            for i, (text, seed, noise) in enumerate(some):
                one, how = Clip(model, text, *size, seed, fps, noise, **given), (len(some), name(i), drive is not None)
                if small:
                    tiny = [Clip(model, text, s.width, s.height, size[2], seed, fps, s.states and s.states[first + i], **{**given, "frames": s.frames}) for s in small.chain()]
                    out.append(small.dress(one, tiny, c.options["attention"], c.levels[0], give, *how))
                else:
                    out.append(give(one, c.options["attention"], c.levels[0], *how))
            for one, levels in [x for y in out for x in zip(sizes_of(y), [*(s.levels for s in (small.chain() if small else ())), c.levels[0]])]:
                one.stages = when.timed(model.stages, levels)
                if getattr(one, "sparse", None):
                    one.sparse.notes = c.notes
            for one in sizes_of(out[0]) if out else ():
                note = getattr(one, "attention_note", None)
                if note and note not in c.notes:
                    c.notes.append(note)
                    log.info(note)
            return out

        if drive is not None:
            return self._group(c, model, clips(wanted), size, fps, [seed for _, seed, _ in wanted[:1]], 0, 1, start, say, check, progress, drive)
        while len(made) < count:
            left = count - len(made)
            at = slice(len(made), len(made) + -(-left // -(-left // c.together)))              # groups of nearly the same size
            made += self._group(c, model, clips(wanted[at], len(made)), size, fps, [seed for _, seed, _ in wanted[at]], len(made), count, start, say, check, progress)
            start = time.time()
        return made

    def _group(self, c, model, clips, size, fps, seeds, before, count, start, say, check, progress, drive=None):
        """Clips that share one reading of the experts. before: how many are finished, of `count`."""
        loader, steps, old, self.saved, small = self.loader, len(c.budget), self.saved, None, c.small
        self.step = origin = old.step if old else 0                                 # origin: the step that the plan begins with
        chain = small.chain() if small else []
        ends = [*(s.steps for s in chain), steps]                                   # each size has a plan of its own
        end = next(k for k in ends if self.step < k or k == steps)
        plan = old.plan.again(old.plan_step) if old else make_plan(c.index, c.budget[:end], c.least[:end])
        torch.cuda.reset_peak_memory_stats()
        loader.start(plan, end - self.step, c.card_gb)
        done, t0, clock, earlier = LAYERS * self.step, time.time(), [(0., 0.)], ([], [], 0.)        # earlier: what a plan before this one used
        if old:                                                                    # the time that was lost counts for the step that is repeated
            start, t0, clock, earlier, self.saved = old.start, old.t0, old.clock, old.earlier, old
        total, some = LAYERS * steps * count, len(clips)                            # a layer counts once for every clip
        spare = S.Spare(c.device, c.options["keep_free_gb"], 2 * c.piece or clips[0].T)           # looks after every clip's part, so one clip's growth is enough
        model.look = spare if some > 1 or c.piece else lambda layer: None           # one clip at once: tick() looks
        which = "" if count == 1 else f"Clip {before + 1}: " if some == 1 else f"Clips {before + 1} to {before + some}: "

        def tick():
            nonlocal done
            done += 1
            check()
            spare((done - 1) % LAYERS)
            progress(LAYERS * steps * before + done * some, total, None)

        def after(i, clean):
            self.step, passed = i + 1, time.time() - t0
            progress(LAYERS * steps * before + done * some, total, clean if count > 1 or clean is None else clean[0])
            waited = earlier[2] + loader.waited()
            clock.append((passed, waited))
            if i == 0 and before == 0 and c.disk_day:
                line = S.doubt_speed(c.index, passed, waited, loader.per_step[0], sum(loader.per_step))
                if line:
                    c.notes.append(line)
                    log.info(line)
            note = f", {waited / (i + 1):.1f} s of it the card waited for the SSD" if waited > .1 * passed else ""
            say(f"{which}{'Pass' if drive else 'Step'} {i + 1} of {max(steps, i + 1)}, {passed / (i + 1):.1f} s per {'pass' if drive else 'step'}{note}. SSD {c.disk:.1f} GB/s, {(earlier[0] + plan.means)[i]:.3g} bits, {c.card_gb:g} GB on the card")

        def keep(i, states):
            self.saved = SimpleNamespace(step=i, states=[[x.to("cpu", copy=True) for x in state] for state in states], plan=plan, start=start, t0=t0, clock=list(clock),
                                         earlier=((earlier[0] + plan.means)[:i], (earlier[1] + list(loader.per_step))[:i], clock[-1][1]))
            self.saved.plan_step = i - origin

        def cut(clip):
            """A clip in pieces: as many of its tokens stay on the card as of the full size."""
            if model.parts:
                was, model.parts = model.parts, Parts(c.piece, max(0, c.waiting - (c.tokens - 1000 - clip.T)), c.device)
                model.parts.copied, model.parts.copy_seconds, model.parts.repeated = was.copied, was.copy_seconds, was.repeated
                was.close()

        def change(work, at, small, clip):
            """Between two sizes, before step `at` of `clip`: makes room on the card, does the work, and goes on with what the experts' plan has learned."""
            nonlocal plan, earlier, t0, origin
            began, last = time.time(), plan
            torch.cuda.synchronize()
            say(f"Enlarging the clip from {small.width} x {small.height} to {small.full[1] * 16} x {small.full[0] * 16}")
            earlier = (earlier[0] + last.means)[:at], (earlier[1] + list(loader.per_step))[:at], earlier[2] + loader.waited()
            loader.stop()
            until = ends[chain.index(small) + 1]
            plan = make_plan(c.index, c.budget[small.steps:until], c.least[small.steps:until]).after(last)
            cut(clip)                                                                # the streams of the last step are not needed any more
            torch.cuda.empty_cache()
            small.stayed = torch.cuda.mem_get_info(c.device)[0] / 1e9 - c.options["keep_free_gb"] > small.gb
            if not small.stayed:
                model.leave()
                torch.cuda.empty_cache()
            log.info("The model %s during the change of size.", "stays on the card" if small.stayed else "leaves the card")
            try:
                result = work()
            finally:
                small.rest()
            check()
            if not small.stayed:
                model.back(c.file, check, self.trunk)
            torch.cuda.synchronize()
            origin, small.seconds = at, time.time() - began
            t0 += small.seconds                                                      # the steps' times are those of the steps
            loader.start(plan, len(plan.budget), c.card_gb)
            return result

        if chain and self.step < small.steps:
            cut(sizes_of(clips[0])[ends.index(end)])
        view = SimpleNamespace(get=lambda key: loader.get(key, check), release=loader.release)   # while it waits for a head, the user can stop the run
        if drive is None:
            begun = old and (old.step, old.states)
            for s, following in zip(chain, [*(s.levels for s in chain[1:]), c.levels[0]]):
                if s.steps <= self.step:                                             # done before the card was full
                    for one in clips:
                        sizes_of(one)[1].small = None
                    continue
                ideas = []

                def seen(i, clean):
                    ideas[:] = clean
                    after(i, clean)

                states = sample(model, view, plan, [sizes_of(one)[0] for one in clips], (s.levels[:s.steps + 1], c.levels[1][:s.steps + 1]), tick, seen, begun, keep)
                ideas, sounds, states = [x.cpu() for x in ideas], [x[1].cpu() for x in states], None
                begun = change(lambda: [s.begin(x, y, following[s.steps], before + j) for j, (x, y) in enumerate(zip(ideas, sounds))], s.steps, s, sizes_of(clips[0])[1])
                begun = s.steps, [[x.to(c.device) for x in state] for state in begun]
                keep(*begun)
                for one in clips:
                    sizes_of(one)[1].small = None
            result = [tuple(x.cpu() for x in state) for state in sample(model, view, plan, clips, c.levels, tick, after, begun, keep)]
            self.saved = None
        else:
            passes, left = 0, end

            def call(which, video, sound, video_level, sound_level):
                nonlocal passes, left, plan, earlier
                if not left:                                 # a sampler that chooses its own number of steps wants more of them
                    old, left = plan, 8
                    for i in list(old.coming):
                        old.learn(i)
                    torch.cuda.synchronize()
                    earlier = earlier[0] + old.means, earlier[1] + loader.per_step[:len(old.means)], earlier[2] + loader.waited()
                    loader.stop()
                    plan = make_plan(c.index, [c.budget[-1]] * left, [c.least[-1]] * left)
                    plan.score = old.score
                    loader.start(plan, left, c.card_gb)
                one = clips[which].small if small and tuple(video.shape[1:]) == small.grid else clips[which]
                v, = model.step([one], [(video, sound)], video_level, sound_level, plan, view, tick)
                if not (torch.isfinite(v[0]).all() & torch.isfinite(v[1]).all()).item():
                    raise FloatingPointError(f"Pass {passes + 1} gave values that are not numbers. Check the model files.")
                after(passes, None)
                passes, left = passes + 1, left - 1
                return v

            def larger(work):
                nonlocal left
                result = change(work, passes, small, clips[0])
                left = len(plan.budget)
                return result
            call.change = larger
            result = drive(call)
        torch.cuda.synchronize()
        rss, pinned, waited = *S.used_ram_gb(), earlier[2] + loader.waited()
        passes = len(clock) - 1
        means, read = (earlier[0] + plan.means)[:passes], (earlier[1] + list(loader.per_step))[:passes]
        clock[-1] = clock[-1][0], waited
        r = self.report = dict(load_seconds=t0 - start, step_seconds=(time.time() - t0) / passes, waited=waited, bits=means, card_gb=c.card_gb, disk=c.disk, disk_day=c.disk_day,
                               read_gb=[round(x / 1e9, 1) for x in read], card_used_gb=torch.cuda.max_memory_allocated() / 1e9,
                               card_taken_gb=torch.cuda.max_memory_reserved() / 1e9, card_least_free_gb=spare.least / 1e9, keep_free_gb=c.options["keep_free_gb"], emptied=spare.times,
                               emptied_seconds=spare.seconds, ram_gb=rss, torch_pinned_gb=pinned,
                               pinned_gb=(loader.host_bytes + (self.trunk.size if self.trunk else 0)) / 1e9, layers_in_ram=len(c.away) - len(c.from_ssd), layers_from_ssd=len(c.from_ssd), piece=c.piece, waiting_gb=model.parts.ram_bytes / 1e9 if model.parts else 0., copy_seconds=model.parts.copy_seconds if model.parts else 0., repeated=model.parts.repeated if model.parts else 0, plan=c.plan.why if c.plan else "The whole clip is computed at once" + (", because card and RAM have room for it." if not c.tight else ". By our calculation it does not fit."), layers=LAYERS, clips=some, which=which,
                               width=size[0], height=size[1], frames=(clips[0].grid[0] - 1) * 4 + 1, fps=fps, seed=seeds, tokens=c.tokens - 1000, ref_tokens=c.ref_tokens, ref_pictures=c.ref_pictures, chosen=c.chosen, stay=c.stay, ring=c.ring,
                               side=S.L.HEADS * c.index["side_bytes"] / 1e9, away_gb=c.away_gb, threads=THREADS, reader=S.L.library().name, torch_threads=(torch.get_num_threads(), torch.get_num_threads() == S.L.processor_limit()), direct=loader.direct, budget=c.budget, read_ahead=c.read_ahead, tries=c.tries, notes=c.notes,
                               kernels=kernels.cards(), ram_whole=S.whole_ram_gb(), rows=[(b, n / 1e9, z[0] - a[0], z[1] - a[1]) for b, n, a, z in zip(means, read, clock, clock[1:])], **c.asked,
                               **({"small": [dict(steps=s.steps, width=s.width, height=s.height, tokens=clips[0].T - clips[0].V + s.grid[0] * s.grid[1] * s.grid[2], change_seconds=s.seconds, stayed=s.stayed) for s in chain]} if small else {}))
        self.reports.append(r)
        log.info(which + ("Done: " if count > 1 else "Clip done: ") + "%.0f s to load, %.1f s per step (%.1f s of it the card waited for the SSD). Read per step: %s GB. Card: PyTorch took %.1f GB, at least %.1f GB "
                 "stayed free; its pool was emptied %d times, %.1f s in all. RAM of this process: %.1f GB, of which this pack %.1f GB; %.2f GB more pinned by PyTorch. Kernels for %s.", r["load_seconds"], r["step_seconds"],
                 waited / passes, r["read_gb"], r["card_taken_gb"], r["card_least_free_gb"], spare.times, spare.seconds, rss, r["pinned_gb"], pinned, r["kernels"])
        return result


def given_parts(frames, sound, width, height, seconds, fps):
    """Checks the frames and the sound that run() was given. Returns the frames with numbers from 0 up, and the sound, no longer than the clip."""
    (length, sounds), given = lengths(seconds, fps), {}
    for i, frame in (frames or {}).items():
        if tuple(frame.shape) != (48, 1, height // 16, width // 16):
            name = {0: "first frame", -1: "last frame"}.get(i, f"latent frame {i}")
            size = f"{frame.shape[-1] * 16} x {frame.shape[-2] * 16}" if frame.ndim == 4 and tuple(frame.shape[:2]) == (48, 1) else f"a latent of shape {tuple(frame.shape)}"
            raise S.SetupError(f"The {name} is {size}, but the clip is {width} x {height}. Both must have the same size.")
        if not -length <= i < length or i % length in given:
            raise S.SetupError("The clip is too short for a first and a last frame. Make it longer.")
        given[i % length] = frame
    if sound is not None and (sound.ndim != 2 or sound.shape[1] != 64 or not len(sound)):
        raise S.SetupError(f"The given sound is not a MAGI-2 sound latent: it has the shape {tuple(sound.shape)}.")
    return given, None if sound is None else sound[:sounds]


def _named(loras):
    return tuple((str(l["path"]), float(l["strength"]), tuple(l.get("skip", ())), *when.span(l)) for l in loras)


@S.L.fewer_threads()
def _ahead(session):
    """The background thread of prepare(). It holds the session only while it works, so that a dropped node can go."""
    s = session()
    if s is None:
        return
    try:
        with torch.no_grad(), torch.cuda.device(s.setup.device):
            c, t = s.setup, time.time()
            loader = s._open()
            opened, plan = time.time() - t, make_plan(c.index, c.budget, c.least)
            read = loader.warm(plan, c.card_gb, lambda: s.warming)
            log.info("While the text was encoded: RAM reserved in %.0f s, %.0f GB of the first step read in %.0f s", opened, read / 1e9, time.time() - t - opened)
    except BaseException as e:
        s.failed = e
