"""Experts at several precisions: before every step, the clip chooses how many bits each expert deserves.

An expert is stored in pieces: A is a 1-bit version, B a 2-bit version, C two more bits on top of B. A Plan picks 1, 2 or 4 bits
per expert, from what it added to this clip one step earlier. The disk brings only the pieces that this step needs. Evenly spread
heads keep theirs in RAM or on the card, and there only what changed is read again. The RAM share outlives the clip.
The first step reads every expert at 1 bit whatever the prompt is, so warm() can fetch a part of it while the text is still being encoded."""
import copy
import contextlib
import ctypes
import json
import os
import queue
import sys
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import torch

from .pieces import HEADS, read_index, read_side
from .system import PAGE, close_file, forget, library, open_direct, pages

HERE = os.path.dirname(os.path.abspath(__file__))
UNIT = 393216                                                     # 384 KiB: 1 bit per weight of one expert
HOST_SLOTS, CARD_SLOTS = 5, 3                                     # largest heads that fit the smallest ring in RAM, and heads on their way on the card
THREADS = 64                                                      # that read. One drive gave 2.1 GB/s with 16, 2.8 with 32 and 3.6 with 64 (384 KiB pieces)
AHEAD = 96                                                        # heads that may be read before the card needs them: far enough for its longest
#                                                                   pause, and short of a whole step


def container_ram(folder="/sys/fs/cgroup"):
    """(limit, used, of that page cache) of this container in bytes, for both kinds of limit that Linux has. None without a limit."""
    def read(name):
        with open(os.path.join(folder, name)) as f:
            return f.read()
    try:
        old = not os.path.exists(os.path.join(folder, "memory.max"))                        # cgroup 1
        stat = {k: int(v) for k, v in (line.split() for line in read("memory/memory.stat" if old else "memory.stat").splitlines())}
        if old:
            box = stat["hierarchical_memory_limit"], int(read("memory/memory.usage_in_bytes")), stat["total_inactive_file"] + stat["total_active_file"]
        else:
            box = int(read("memory.max")), int(read("memory.current")), stat["inactive_file"] + stat["active_file"]
    except (OSError, ValueError, KeyError):                                                 # "max" is not a number: no limit
        return None
    return box if box[0] < 1 << 50 else None                                                # the older kind writes a huge number instead


def unused_ram():
    """Bytes of RAM that nothing uses, not even the page cache."""
    import psutil
    free, box = psutil.virtual_memory().free, container_ram()
    return free if box is None else min(free, box[0] - box[1])


def processor_limit(folder="/sys/fs/cgroup"):
    """How many processors' time this container may use, or None without a limit. At least 1."""
    for names in (("cpu.max",), ("cpu/cpu.cfs_quota_us", "cpu/cpu.cfs_period_us")):          # the newer kind of limit, the older one
        try:
            words = []
            for name in names:
                with open(os.path.join(folder, name)) as f:
                    words += f.read().split()
            if int(words[0]) > 0:
                return max(1, int(words[0]) // int(words[1]))
        except (OSError, ValueError):                                                       # "max": no limit
            pass
    return None


def processors(folder="/sys/fs/cgroup"):
    """How many processors this program may use."""
    count = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
    return min(count, processor_limit(folder) or count)


@contextlib.contextmanager
def fewer_threads():
    """While it is open, PyTorch computes on the processor with no more threads than the container's limit allows. PyTorch sees all processors of the PC
    and starts a thread for each; they use up the limit by waiting for each other. Without a limit, or with fewer threads already, nothing changes."""
    before, limit = torch.get_num_threads(), processor_limit()
    fewer = limit is not None and limit < before
    if fewer:
        torch.set_num_threads(limit)
    try:
        yield
    finally:
        if fewer:
            torch.set_num_threads(before)


class Memory:
    """RAM of exactly this size that the card reads directly. Not through torch, which rounds pinned memory up to the next power
    of two (45 GB would take 68.7) and keeps it after use."""
    def __init__(self, size, device="cuda"):
        huge = size + (2 << 30) < unused_ram()                        # 2 MB pages are quicker to pin, but where the page cache must first make
        area = pages(size, huge)                                      # room for them, 20 GB took 35 s instead of 2
        self.data, self.size, self.pinned = torch.frombuffer(area, dtype=torch.uint8)[:size], len(area), False
        self.address = self.data.data_ptr()
        if str(device).startswith("cuda"):
            torch.cuda.init()
            step = 1 << 28                                        # touched by several threads first: pinning alone is slow. Not with zero_(),
            with ThreadPoolExecutor(min(8, processors())) as pool:     # which brings PyTorch's own threads and takes nine times the processor time
                list(pool.map(lambda a: ctypes.memset(self.address + a, 0, min(step, self.size - a)), range(0, self.size, step)))
            error = int(torch.cuda.cudart().cudaHostRegister(self.address, self.size, 0))
            if error:
                raise MemoryError(f"The system did not let the card use {self.size / 1e9:.1f} GB of RAM directly (CUDA error {error}). "
                                  "Lower 'ram_gb'.")
            self.pinned = True

    def close(self):
        """Gives the memory back to the system."""
        if self.pinned:
            torch.cuda.synchronize()
            torch.cuda.cudart().cudaHostUnregister(self.address)
        self.pinned, self.data = False, None

    def __del__(self):                                            # also when ComfyUI drops the node: locked RAM is not given back by itself
        if getattr(self, "pinned", False) and not sys.is_finalizing():
            try:
                self.close()
            except Exception:
                pass


class Reads:
    """Reads on their way, oldest first. The threads that do them write into our memory, so nothing may be freed before drain()."""
    def __init__(self, lib, fds, threads):
        self.lib, self.fds, self.threads, self.flying = lib, (ctypes.c_int * len(fds))(*fds), threads, deque()

    def submit(self, pieces):
        """pieces: (file offset, bytes, address). Returns at once."""
        n = len(pieces)
        lists = (ctypes.c_int64 * n)(*[p[0] for p in pieces]), (ctypes.c_int64 * n)(*[p[1] for p in pieces]), (ctypes.c_void_p * n)(*[p[2] for p in pieces])
        self.flying.append((self.lib.submit(self.fds, ctypes.c_long(n), *lists, self.threads), lists))
        return sum(p[1] for p in pieces)

    def wait(self):
        """Until the oldest job is done."""
        job, lists = self.flying.popleft()
        if self.lib.wait_for(job):                                 # ctypes lets the other Python threads run meanwhile
            raise OSError("Reading the experts file failed. It may be incomplete, or the SSD has a problem.")

    def drain(self):
        """Until every job is done. False if one failed."""
        good = True
        while self.flying:
            try:
                self.wait()
            except OSError:
                good = False
        return good


class Ring:
    """Locked memory for the pieces on their way from the SSD to the card. Handed out and given back in the same order, so one ring is
    enough, and heads that stay in RAM take nothing from it: the reader gets as far ahead as the bytes allow."""
    def __init__(self, data):
        self.data, self.size, self.change = data, len(data), threading.Condition()
        self.reset()

    def reset(self):
        self.free, self.next, self.closed = self.size, 0, False

    def take(self, n):
        """n bytes in one piece. Returns where they start, and what to give back later."""
        turn = self.next + n > self.size                                             # the end is too short: go on at the beginning
        skip = self.size - self.next if turn else 0                                  # may be 0: the piece before ended exactly at the end
        with self.change:
            self.change.wait_for(lambda: self.free >= n + skip or self.closed)
            self.free -= n + skip
        at = 0 if turn else self.next
        self.next = at + n
        return at, n + skip

    def give(self, n):
        with self.change:
            self.free += n
            self.change.notify()

    def close(self):
        with self.change:
            self.closed = True
            self.change.notify()


def slot_size(index):
    """Bytes of one head on its way: all its experts at the most bits, and 8% more. A head that stays in RAM travels with its holes;
    without that room it would have to be read again as soon as the bits go up."""
    if "slot" in index:                                               # see one_size.py
        return index["slot"]
    most = 256 * max(sum(index["pieces"][p] for p in level) for level in index["levels"].values())
    return -(-most * 27 // 25 // UNIT) * UNIT


class Plan:
    """Level per expert for one clip, chosen again before every step from what the step before used.

    weight[layer, kind]: how much an error in this layer's experts moves the final video, sound and text.
    error[level, head]: measured relative error of a head's output when all its experts use that level.
    budget: the mean number of bits over all 147,456 experts, one number per step.
    least: the fewest bits that an expert may get, one number per step."""

    def __init__(self, bits, error, weight, budget, prior=None, least=None):
        self.bits, self.budget = torch.tensor(bits, dtype=torch.float64), list(budget)
        self.lows = [min(sum(b < m for b in bits), len(bits) - 1) for m in least or [1] * len(self.budget)]
        self.low = self.lows[0]                                                                     # the first level that this step may use
        self.weight, layers = weight.double(), len(weight)
        self.harm = error.double().square().T.reshape(layers, 16, 1, len(bits))                     # [layer, head, 1, level]
        self.score = self.weight.sum(1)[:, None, None].expand(layers, 16, 256).clone() / 256
        if prior is not None:                                                                       # what other clips used
            self.score = (prior.double() * self.weight[:, None, :, None]).sum(2)
        self.informed = prior is not None                                                           # the first step's plan is already good
        self.level = torch.zeros(layers, 16, 256, dtype=torch.int64)
        self.coming, self.price, self.means, self.late, self.cancelled = {}, 0., [], AHEAD // 16 + 1, False
        self.follows, self.count, self.seen, self.scores = False, 0, {}, {}                         # follows: a step before this plan's first one is known. The rest is for again()

    def again(self, r):
        """The same plan from step r on, as it was before that step began. What it chooses then is the same, wherever the step was broken off."""
        new = copy.copy(self)
        if not r:                                                                                   # a plan that began with what another one had learned, see after()
            new.score, new.coming, new.seen, new.scores, new.means, new.count, new.cancelled = self.start.clone(), {}, {}, {}, [], 0, False
            return new
        new.budget, new.lows, new.score, new.level = self.budget[r:], self.lows[r:], self.scores[r].clone(), self.level.clone()
        new.coming, new.seen = dict(self.seen[r - 1]), {-1: self.seen[r - 1]}
        new.scores, new.means, new.count, new.cancelled, new.follows = {}, [], 0, False, True
        return new

    def after(self, other):
        """Goes on with what a finished plan has learned."""
        for i in list(other.coming):
            other.learn(i)
        self.start = other.score.clone()
        self.score = self.start.clone()
        return self

    def pick(self, score, harm):
        return (score[..., None] * harm + self.price * self.bits)[..., self.low:].argmin(-1) + self.low

    def saw(self, layer, energy):
        """energy [16, 3, 256]: what each expert of this layer added in this step. Still on the GPU: copied without waiting."""
        self.coming[layer] = energy.to("cpu", non_blocking=True), torch.cuda.current_stream().record_event()
        step, self.count = self.count // len(self.score), self.count + 1
        self.seen.setdefault(step, {})[layer] = self.coming[layer]
        self.seen.pop(step - 2, None)

    def learn(self, layer):
        energy, event = self.coming.pop(layer)
        event.synchronize()
        share = energy.double() / energy.double().sum(-1, keepdim=True).clamp_min(1)                 # [16, 3, 256]
        score = (share * self.weight[layer][None, :, None]).sum(1)
        self.score[layer] = score + 0.02 * score.mean(-1, keepdim=True)                             # unused so far, maybe next

    def begin(self, r):
        """Before step r: solves the mean over what the layers used in the step before. The last ones are still computing: see layer().
        Always the same layers, whatever the card's pace, so that two runs of a clip choose the same bits."""
        self.scores[r] = self.score.clone()                                                         # the card may still work at the step before, so two are kept
        self.scores.pop(r - 2, None)
        if r or self.follows:
            for i in range(len(self.score) - self.late):
                while i not in self.coming and not self.cancelled:                                  # soon there
                    time.sleep(.0005)
                if self.cancelled:
                    return
                self.learn(i)
        self.solve(self.budget[r], self.lows[r])

    def solve(self, budget, low):
        lo, hi, self.low = -45., 5., low
        for _ in range(26):
            self.price = 2.718281828 ** ((lo + hi) / 2)
            self.level = self.pick(self.score, self.harm)
            lo, hi = (lo, (lo + hi) / 2) if self.bits[self.level].mean().item() < budget else ((lo + hi) / 2, hi)

    def layer(self, i):
        if i in self.coming:
            self.learn(i)
            self.level[i] = self.pick(self.score[i], self.harm[i])

    def margins(self, i):
        """[16, 256, pieces] in layer i: how far each piece of every expert is from not being needed. Pieces near zero come and go from step to
        step, so what stays in memory should be the others. None if the file has not all three pieces."""
        if len(self.bits) != 3:
            return None
        gain = lambda a, b: (self.score[i] * (self.harm[i][..., a] - self.harm[i][..., b]) / (self.price * (self.bits[b] - self.bits[a]))).clamp_min(1e-30).log()
        low, high = gain(0, 1), gain(1, 2)
        if self.low:                                                                                # nobody goes back to 1 bit
            low = torch.full_like(low, 50.)
        return torch.stack((-low, low, high), -1).tolist()

    def end(self):
        self.means.append(round(self.bits[self.level].mean().item(), 3))


class Region:
    """The pieces of one head that stay in RAM or on the card, in units of 384 KiB."""
    def __init__(self, start, units, on_card=False):
        self.start, self.units, self.idle, self.on_card = start, units, threading.Event(), on_card
        self.idle.set()
        self.clear()

    def clear(self):
        self.used, self.at = bytearray(self.units), {}

    def keep(self, need, units_of):
        """Drops what this step does not need and finds room for what is new. Returns the new pieces that fit, and the others."""
        for piece in [q for q in self.at if q not in need]:
            pos, n = self.at.pop(piece), units_of[piece[1]]
            self.used[pos:pos + n] = bytes(n)
        new, late, hint = [], [], {1: 0, 2: 0}
        for piece in need:
            if piece not in self.at:
                n = units_of[piece[1]]
                pos = self.used.find(bytes(n), hint[n]) if hint[n] >= 0 else -1
                hint[n] = pos
                if pos < 0:
                    late.append(piece)
                else:
                    self.used[pos:pos + n] = b"\1" * n
                    self.at[piece] = pos
                    new.append(piece)
        return new, late


class Loader:
    """start() begins a clip, get() delivers the next head, stop() ends the clip and frees the card, close() frees the RAM."""

    def __init__(self, index, ram_gb, device="cuda", threads=THREADS, heads=None, ring_gb=0.):
        self.index = index if isinstance(index, dict) else read_index(index)
        self.ram_gb, self.device, self.N = ram_gb, device, heads or HEADS
        self.sizes = self.index["pieces"]
        self.units_of = [n // UNIT for n in self.sizes]
        self.levels = [tuple(v) for _, v in sorted(self.index["levels"].items(), key=lambda kv: float(kv[0]))]   # pieces per level
        self.level_bits = torch.tensor(sorted(float(b) for b in self.index["levels"]))
        self.slot_bytes = slot_size(self.index)
        self.lib, self.fds, self.memory, self.running, self.ring = library(), [], [], False, None
        self.regions, self.shared_for, self.card, self.card_bytes, self.margin = {}, None, None, 0, None
        with open(os.path.join(HERE, "rooms.json")) as f:
            self.typical = json.load(f)                             # units per head at several mean numbers of bits
        self.direct = True
        try:
            for path in self.index["files"]:                                # -1: a file that is not there and not used
                fd, direct = open_direct(path) if path else (-1, True)
                self.fds.append(fd)
                self.direct = self.direct and direct
                if fd >= 0:
                    forget(fd)
            self.reads = Reads(self.lib, self.fds, threads)
            self.side = self._memory(self.N * self.index["side_bytes"]).view(self.N, -1)
            self._fill_side()
            self.ring = Ring(self._memory(max(HOST_SLOTS * self.slot_bytes, int(ring_gb * 1e9) // UNIT * UNIT)))
            size = int(ram_gb * 1e9) // UNIT * UNIT
            self.arena = self._memory(size) if size else None
        except BaseException:
            self.close()
            raise

    def _fill_side(self):
        read_side(self.index, self.side, self.reads, lambda size: Memory(size, "cpu"))

    def _memory(self, size):
        self.memory.append(Memory(size, self.device))
        return self.memory[-1].data

    @property
    def host_bytes(self):
        return sum(m.size for m in self.memory)

    def close(self):
        """Gives RAM and card memory back."""
        self.stop()
        self.regions, self.shared_for = {}, None
        self.side = self.ring = self.arena = None
        for m in self.memory:
            m.close()
        self.memory = []
        for fd in self.fds:
            if fd >= 0:
                forget(fd)
                close_file(fd)
        self.fds = []

    def __del__(self):                                            # ComfyUI dropped the node: another workflow, or its "free memory" button
        if not sys.is_finalizing():
            try:
                self.close()
            except Exception:
                pass

    # ---- the reader's side: what to fetch, and where it goes

    def _at(self, k, e, p):
        """Where piece p of expert e of head k starts."""
        return self.index["at"][p][k] + e * self.sizes[p]

    def _need(self, k):
        """Pieces of head k that this step uses, (expert, piece) in file order, and the level per expert. With bits per clip: the pieces that any
        clip needs, and every different choice of levels, [n, 256]."""
        if hasattr(self.plan, "rows_of"):
            level, need = self.plan.rows_of(*divmod(k, 16), self.levels, self.units_of)
            return [(e, p) for p in range(len(self.sizes)) for e in need[:, p].nonzero()[:, 0].tolist()], level
        level = self.plan.level[divmod(k, 16)].clone()
        need = [set() for _ in self.sizes]
        for e, i in enumerate(level.tolist()):
            for p in self.levels[i]:
                need[p].add(e)
        return [(e, p) for p in range(len(self.sizes)) for e in sorted(need[p])], level

    def _share(self, bits):
        """Gives every head room in proportion to what heads usually need at this mean number of bits (rooms.json, from other clips): a few
        heads all of it on the card, the others the same part of it in RAM. What does not fit is read in every step."""
        for region in self.regions.values():
            region.idle.wait()
        self.regions = {}
        known = sorted(self.typical, key=float)
        bits = min(max(bits, float(known[0])), float(known[-1]))
        high = next(b for b in known if float(b) >= bits - 1e-9)
        low = known[max(0, known.index(high) - 1)]
        part = (bits - float(low)) / (float(high) - float(low)) if high != low else 0.
        want, most = [(1 - part) * a + part * b for a, b in zip(self.typical[low], self.typical[high])], self.slot_bytes // UNIT
        left, start = list(range(self.N)), self.card_start
        for n in range(self.N, 0, -1):
            chosen = [k for k in left if (k + 1) * n // self.N > k * n // self.N]
            size = {k: min(most, int(want[k] * 17 / 16)) for k in chosen}
            if sum(size.values()) <= self.card_bytes // UNIT:
                for k in chosen:
                    self.regions[k] = Region(start, size[k], True)
                    start += size[k] * UNIT
                break
        left = [k for k in left if k not in self.regions]
        if self.arena is not None and left:
            share, start = len(self.arena) // UNIT / sum(want[k] for k in left), 0
            for k in left:
                n = min(most, int(want[k] * share))
                self.regions[k] = Region(start, n)
                start += n * UNIT

    def _share_for(self):
        """Shares are made for the bits that most steps of the clip use, and kept while the next clip wants nearly the same."""
        bits = sorted(self.plan.budget)[len(self.plan.budget) // 2]
        if self.shared_for is None or self.shared_for[1] != self.card_bytes or abs(bits - self.shared_for[0]) > .3:
            self._share(bits)
            self.shared_for = bits, self.card_bytes

    def _keep(self, k, region, need):
        """Finds room for what this step needs, first for the pieces that will stay useful the longest. Returns the new pieces that got
        room, and the others, both in the order of the file: neighbours are read together."""
        margin = self.margin and self.margin[k % 16]
        first = sorted(need, key=lambda q: -margin[q[0]][q[1]]) if margin else need
        wanted = dict.fromkeys(first)
        new, late = region.keep(wanted, self.units_of)
        if not region.on_card and region.used.rfind(1) + 1 + sum(self.units_of[p] for _, p in late) > self.slot_bytes // UNIT:
            region.clear()                                                          # too many holes for one slot: pack it again
            new, late = region.keep(wanted, self.units_of)
        order = lambda q: (q[1], q[0])
        return sorted(new, key=order), sorted(late, key=order)

    def warm(self, plan, card_gb, go_on):
        """Before start(): reads what the first step needs into the RAM share, as long as go_on() is true. Does not use the card."""
        if self.running or self.arena is None:
            return 0
        self.plan, self.card_bytes, total = plan, int(card_gb * 1e9) // UNIT * UNIT, 0
        self.card_start = CARD_SLOTS * self.slot_bytes
        try:
            plan.begin(0)
            self._share_for()
            for k, region in sorted(self.regions.items()):
                if not go_on():
                    break
                if k % 16 == 0 or self.margin is None:
                    self.margin = plan.margins(k // 16)
                if not region.on_card:
                    reads = []
                    for e, p in self._keep(k, region, self._need(k)[0])[0]:
                        at, size = self._at(k, e, p), self.sizes[p]
                        to = self.arena.data_ptr() + region.start + region.at[e, p] * UNIT
                        if reads and reads[-1][0] + reads[-1][1] == at and reads[-1][2] + reads[-1][1] == to and reads[-1][1] < 8 << 20:
                            reads[-1] = (reads[-1][0], reads[-1][1] + size, reads[-1][2])
                        else:
                            reads.append((at, size, to))
                    total += self.reads.submit(reads)
                    if len(self.reads.flying) > 4:
                        self.reads.wait()
            while self.reads.flying:
                self.reads.wait()
        except BaseException:
            self.reads.drain()
            self.regions, self.shared_for = {}, None                                # a read may have failed halfway
            raise
        finally:
            self.plan = None
        return total

    def _request(self, r, k):
        """What to read for head k and how it gets to the card. None if the clip was stopped meanwhile."""
        layer, head = divmod(k, 16)
        if head == 0:
            if k == 0:
                self.plan.begin(r)
            self.plan.layer(layer)
            self.margin = self.plan.margins(layer)
        if k == 0 and (self.arena is not None or self.card_bytes or self.regions):
            self._share_for()
        need, level = self._need(k)
        region = self.regions.get(k)
        where, reads, copies, pos, new = torch.full((256, len(self.sizes)), -1, dtype=torch.int64), [], [], 0, []
        if region:
            region.idle.wait()
            new, need = self._keep(k, region, need)
        on_card = region is not None and region.on_card
        at, back = self.ring.take(sum(self.sizes[p] for _, p in need) + (sum(self.sizes[p] for _, p in new) if on_card else 0))
        if self.stopping:
            if region:
                region.clear()                                                      # its new pieces will not be read any more
            return None
        wait, here = at, self.ring.data.data_ptr()                                  # where this head's pieces wait for the card
        if region:
            for (e, p), u in region.at.items():
                where[e, p] = u * UNIT + (region.start if on_card else 0)
            if on_card:                                                             # through the ring to their places on the card
                for e, p in new:
                    size = self.sizes[p]
                    reads.append((self._at(k, e, p), size, here + wait))
                    copies.append((self.ring.data, wait, size, region.start + region.at[e, p] * UNIT))
                    wait += size
            else:
                base = region.start + self.arena.data_ptr()
                for e, p in new:
                    reads.append((self._at(k, e, p), self.sizes[p], base + region.at[e, p] * UNIT))
                pos = (region.used.rfind(1) + 1) * UNIT
                if pos:
                    copies.append((self.arena, region.start, pos, 0))
                    region.idle.clear()
        base, address = pos, here + wait
        for e, p in need:
            where[e, p] = pos
            at, size = self._at(k, e, p), self.sizes[p]
            if reads and reads[-1][0] + reads[-1][1] == at and reads[-1][2] + reads[-1][1] == address + pos - base and reads[-1][1] < 8 << 20:
                reads[-1] = (reads[-1][0], reads[-1][1] + size, reads[-1][2])       # neighbours on the disk: one read
            else:
                reads.append((at, size, address + pos - base))
            pos += size
        if pos > base:
            copies.append((self.ring.data, wait, pos - base, base))
        if pos > self.slot_bytes:
            raise RuntimeError("a head needs more than a slot holds")
        if k == self.N - 1:
            self.plan.end()
        return level, where, reads, copies, region, back

    # ---- a clip

    def start(self, plan, passes, card_gb=0.):
        self.stop()
        self.plan, self.passes, self.stopping, self.error, self.trust = plan, passes, False, None, True
        self.card_bytes, self.card_start = int(card_gb * 1e9) // UNIT * UNIT, CARD_SLOTS * self.slot_bytes
        self.card = torch.empty(self.card_start + self.card_bytes, dtype=torch.uint8, device=self.device)        # slots, then what stays
        self.stream = torch.cuda.Stream(self.device)
        self.free, self.pending, self.ready, self.ahead = queue.Queue(), queue.Queue(), queue.Queue(), threading.Semaphore(min(AHEAD, self.N // 2))
        plan.late = min(AHEAD, self.N // 2) // 16 + 1
        self.ring.reset()
        for i in range(CARD_SLOTS):
            self.free.put((i * self.slot_bytes, None))
        self.gaps, self.gap_ms, self.per_step, self.running = deque(), 0., [], True

        def reader():
            try:
                for r in range(passes):
                    self.per_step.append(0)
                    for k in range(self.N):
                        self.ahead.acquire()
                        job = None if self.stopping else self._request(r, k)
                        if job is None:
                            return
                        level, where, reads, copies, region, back = job
                        self.per_step[-1] += self.reads.submit(reads)
                        self.pending.put((k, back, level, where, copies, region))
            except BaseException as e:
                self.error, self.trust = e, False
                self.ready.put(None)

        def loader():
            try:
                for _ in range(passes * self.N):
                    item = self.pending.get()
                    if item is None:
                        return
                    self.reads.wait()
                    place = self.free.get()
                    if place is None or self.stopping:
                        return
                    (k, back, level, where, copies, region), (slot_at, last) = item, place
                    if last is not None:
                        self.stream.wait_event(last)
                    with torch.cuda.stream(self.stream):
                        for source, a, n, to in copies:
                            to += 0 if to >= self.card_start else slot_at           # places on the card count from the start of all slots
                            self.card[to:to + n].copy_(source[a:a + n], non_blocking=True)
                        where[(where >= 0) & (where < self.card_start)] += slot_at
                        side = self.side[k].to(self.device, non_blocking=True)
                        there = where.pin_memory().to(self.device, non_blocking=True)
                        chosen = self.level_bits[level].int().pin_memory().to(self.device, non_blocking=True)
                    done = self.stream.record_event()
                    self.ready.put((k, slot_at, side, there, chosen, done))
                    done.synchronize()
                    if region:
                        region.idle.set()
                    self.ring.give(back)
                    self.ahead.release()
            except OSError as e:
                self.error, self.trust = e, False
                self.ready.put(None)
            except BaseException as e:
                self.error = e
                self.ready.put(None)

        self.workers = [threading.Thread(target=f, daemon=True, name=f"MAGI-2 {f.__name__}") for f in (reader, loader)]
        for t in self.workers:
            t.start()

    def waited(self):
        """Seconds in which the card stood still until a head was there, as far as it has worked. Timed on the card: this thread runs ahead of it."""
        while self.gaps and self.gaps[0][1].query():
            begin, end = self.gaps.popleft()
            self.gap_ms += begin.elapsed_time(end)
        return self.gap_ms / 1000

    def get(self, key, check=lambda: None):
        idle = torch.cuda.current_stream().record_event(torch.cuda.Event(enable_timing=True))       # the card is through with the work before
        while True:
            try:
                item = self.ready.get(timeout=.2)
                break
            except queue.Empty:
                check()                                                             # may raise: the user stopped the run
        if self.error:
            raise self.error
        k, slot_at, side, where, level, done = item
        if k != (key[0] - 2) * 16 + key[1]:
            raise RuntimeError(f"expected experts {key}, got head {k}")
        here = torch.cuda.current_stream()
        here.wait_event(done)
        self.gaps.append((idle, here.record_event(torch.cuda.Event(enable_timing=True))))
        for t in (side, where, level):                                              # made on the loader's stream: without this, their memory is used
            if t.is_cuda:                                                           # again for a later head while the card still decodes this one
                t.record_stream(here)
        self.held = slot_at
        return dict(data=self.card, side=side, where=where, level=level)

    def release(self):
        self.free.put((self.held, torch.cuda.current_stream().record_event()))

    def stop(self):
        """Ends a clip, finished or not: both threads are over and the card's memory is free. What is in RAM stays valid."""
        if not self.running:
            return
        self.stopping, self.running, self.plan.cancelled = True, False, True
        reader, loader = self.workers
        self.pending.put(None)                                                      # wakes both wherever they wait
        self.free.put(None)
        self.ring.close()
        loader.join()
        self.stream.synchronize()
        for region in self.regions.values():                                        # nothing is being copied any more
            region.idle.set()
        self.ahead.release()
        reader.join()
        torch.cuda.current_stream().synchronize()
        if not self.reads.drain() or not self.trust:                                # a read failed: do not trust the RAM share
            self.regions, self.shared_for = {}, None
        for region in self.regions.values():
            region.idle.set()                                                       # also the one that the reader took last
            if region.on_card:
                region.clear()
        self.card = self.plan = self.stream = self.free = self.pending = self.ready = self.ahead = self.workers = None
        self.error = None


def make_plan(index, budget, least=None, kind=Plan):
    """A plan that follows what each expert added for this clip in the step before. budget: mean bits per weight of every step."""
    bits = sorted(float(b) for b in index["levels"])
    typical = {1.: .28, 2.: .115, 4.: .04}                                          # for heads without a measurement
    error = torch.tensor([[typical[b] if v is None or v != v else v for v in index["error"][f"{b:g}"]] if index["error"] else [typical.get(b, .2)] * HEADS for b in bits])
    with open(os.path.join(HERE, "sens.json")) as f:
        sens = json.load(f)
    square = torch.stack([torch.tensor([[v[0] ** 2, v[1] ** 2] for v in case.values()]) for case in sens.values()]).mean(0)
    weight = torch.cat((square, square.mean(1, keepdim=True) / 4), 1)               # video, sound, text
    prior = os.path.join(index["folder"] or "", "prior.pt")
    return kind(bits, error, weight, budget, torch.load(prior, weights_only=True) if index["folder"] and os.path.exists(prior) else None, least)
