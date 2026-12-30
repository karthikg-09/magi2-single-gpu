"""The part of the trunk that does not fit on the card: these layers wait in locked RAM, and each goes to the card just before its turn.

Trunk holds the layers in RAM and stays for the next clip. Shuttle brings them, one ahead, through a small room on the card. The copies run
beside the card's work on a stream of their own, so they cost next to nothing as long as a layer takes longer than its copy.

Where the RAM is too small as well, Feed reads some of them from the SSD in every step, two ahead, through two places in locked RAM."""
from concurrent.futures import ThreadPoolExecutor

import torch

from .files import TYPES, SafeFile
from .layout import LAYERS


def layer_keys(file):
    """Names of the tensors of every layer, and of those outside the layers."""
    layers, rest = [[] for _ in range(LAYERS)], []
    for key in file.at:
        if key.startswith("block.layers."):
            layers[int(key.split(".")[2])].append(key)
        else:
            rest.append(key)
    return layers, rest


def layer_sizes(file):
    return [sum(-(-file.at[key][3] // 256) * 256 for key in keys) for keys in layer_keys(file)[0]]


def room_size(sizes, away):
    """Bytes on the card for the layers that come and go: the largest one, or two of the others."""
    waiting = sorted((sizes[i] for i in away), reverse=True)
    return max(waiting[0], waiting[-1] * min(2, len(waiting))) if waiting else 0


def can_read_each_step(file):
    """Whether single layers can come straight from this file. In Alisson's files, the card must first make our INT8 form of them."""
    return isinstance(file, SafeFile)


def ranges(file, keys):
    """Where a layer lies in the file, in whole pages: ([(from, to, place in memory)], bytes in memory, {key: place in memory})."""
    from .loader import PAGE
    parts = []
    for key in sorted(keys, key=lambda key: file.at[key][2]):
        at, size = file.at[key][2:]
        a, b = at // PAGE * PAGE, -(-(at + size) // PAGE) * PAGE
        if parts and a <= parts[-1][1]:
            parts[-1][1] = max(b, parts[-1][1])
        else:
            parts.append([a, b])
    result, n = [], 0
    for a, b in parts:
        result.append((a, b, n))
        n += b - a
    return result, n, {key: next(n + file.at[key][2] - a for a, b, n in result if a <= file.at[key][2] < b) for key in keys}


class Feed:
    """Layers that are read from the SSD in every step. One thread reads, so that the card's work never waits for a layer that is not needed yet."""
    def __init__(self, file, layers, keys, device):
        from . import loader as L
        self.path, self.order, self.whole = file.path, sorted(layers), None
        self.at = {i: ranges(file, keys[i]) for i in self.order}
        self.each = max(n for _, n, _ in self.at.values())
        self.memory, self.file, self.thread, self.slots = L.Memory(2 * self.each, device), None, None, [None, None]       # slots: [layer, its reading, event of its copy to the card]
        try:
            self.file, self.direct = L.open_direct(self.path)
            self.reads, self.thread = L.Reads(L.library(), [self.file], L.THREADS), ThreadPoolExecutor(1, "MAGI-2 trunk")       # as many as the experts' loader: both wait in one queue,
            #                                                                     and a job that allows fewer reads at once would hold up all those behind it
        except BaseException:
            self.close()
            raise

    def close(self):
        from .system import close_file
        if self.thread is not None:
            self.thread.shutdown(wait=True)                                     # nothing may still write into the memory
        if self.file is not None:
            close_file(self.file)
        self.memory.close()
        self.thread = self.file = None

    def _read(self, i, place, copied, part=2 << 20):
        """copied: the event after which the card no longer needs what was in this place."""
        from .loader import PAGE
        from .system import forget
        import os
        if copied is not None:
            copied.synchronize()
        whole = os.path.getsize(self.path) // PAGE * PAGE                       # direct reads end at a whole page
        start = place * self.each
        try:
            self.reads.submit([(at, min(part, b - at, whole - at), self.memory.address + start + n + at - a) for a, b, n in self.at[i][0] for at in range(a, min(b, whole), part)])
            self.reads.wait()
        except OSError:
            raise OSError(f"Reading layer {i} of the trunk from {self.path} failed. The file may be incomplete, or the SSD has a problem.") from None
        if not self.direct:                                                     # else the file cache would take the RAM that these layers should save
            forget(self.file)
        for a, b, n in self.at[i][0]:
            if b > whole:
                with open(self.path, "rb") as f:
                    f.seek(max(a, whole))
                    rest = f.read(b - max(a, whole))
                self.memory.data[start + n + max(a, whole) - a:][:len(rest)] = torch.frombuffer(bytearray(rest), dtype=torch.uint8)

    def _find(self, i):
        return next((k for k, slot in enumerate(self.slots) if slot and slot[0] == i), None)

    def ahead(self, i):
        """Starts to read i and the layer after it. Never waits: the thread does, until the card has copied what was in the place."""
        coming = [self.order[(self.order.index(i) + n) % len(self.order)] for n in range(min(2, len(self.order)))]
        for slot in self.slots:
            if slot and slot[1].done() and slot[1].exception():                 # read it once more
                slot[0] = None
        for layer in coming:
            if self._find(layer) is None:                                       # then one of the two places holds neither
                place = next(k for k, slot in enumerate(self.slots) if not slot or slot[0] not in coming)
                before = self.slots[place]
                self.slots[place] = [layer, self.thread.submit(self._read, layer, place, before and before[2]), None]

    def ready(self, i):
        place = self._find(i)
        return place is not None and self.slots[place][1].done()

    def take(self, i):
        """{key: its bytes in locked RAM}. Waits for them if it must."""
        self.ahead(i)
        place = self._find(i)
        try:
            self.slots[place][1].result()
        except BaseException:
            self.slots[place][0] = None
            raise
        return self.memory.data[place * self.each:], self.at[i][2]

    def taken(self, i, event):
        """event: when the copy to the card is over and the place may be used again."""
        self.slots[self._find(i)][2] = event


class Trunk:
    """The layers in `away`: those in `disk` stay in the file, the others in locked RAM."""
    def __init__(self, file, away, device, check=lambda: None, disk=()):
        from .loader import Memory
        keys, self.away, self.tables, self.feed, self.memory, at = layer_keys(file)[0], sorted(away), {}, None, None, 0
        self.disk = sorted(disk)
        for i in self.disk:
            p, table = 0, []
            for key in keys[i]:
                dtype, shape, _, size = file.at[key]
                table.append((key, dtype, shape, p, size))
                p += -(-size // 256) * 256
            self.tables[i] = None, p, table
        for i in (i for i in self.away if i not in self.disk):
            start, table = at, []
            for key in keys[i]:
                dtype, shape, _, size = file.at[key]
                table.append((key, dtype, shape, at - start, size))
                at += -(-size // 256) * 256
            self.tables[i] = start, at - start, table
        self.size = at
        try:
            if at:
                self.memory = Memory(at, device)
                places = {key: self.memory.data[start + p:start + p + size] for start, _, table in self.tables.values() if start is not None for key, _, _, p, size in table}
                file.load(device, check, keys=places, place=places.get)
            if self.disk:
                self.feed = Feed(file, self.disk, keys, device)
                self.size += 2 * self.feed.each
        except BaseException:
            self.close()
            raise

    def close(self):
        if self.memory is not None:
            self.memory.close()
        if self.feed is not None:
            self.feed.close()
        self.memory = self.feed = None


class _Views:
    """The tensors of one layer inside the room, for model.Layer."""
    def __init__(self, block, table):
        self.at = {key: (dtype, shape, p, size) for key, dtype, shape, p, size in table}
        self.block = block

    def tensor(self, key):
        dtype, shape, p, size = self.at[key]
        return self.block[p:p + size].view(TYPES[dtype]).view(shape)


class Shuttle:
    """get(i) gives the tensors of layer i on the card, done(i) says that the work with them has been handed to the card."""
    def __init__(self, trunk, sizes, device):
        self.trunk, self.device, self.order = trunk, device, trunk.away
        self.room = torch.empty(room_size(sizes, trunk.away), dtype=torch.uint8, device=device)
        self.stream, self.next, self.held, self.ended = torch.cuda.Stream(device), 0, {}, []         # held: layer -> (start, end, event of its copy)
        self._read_ahead(-1)                                                    # before the experts' loader fills the queue of the SSD

    def _fetch(self, i, now=False):
        """Starts the copy of layer i. False if its place is still in use, or if it is not read yet. now: it is needed, so wait for the SSD."""
        if i in self.held:
            return True
        start, size, table = self.trunk.tables[i]
        at = self.next if self.next + size <= len(self.room) else 0
        if any(a < at + size and at < b for a, b, _ in self.held.values()):
            return False
        feed = self.trunk.feed if start is None else None
        if feed:
            if not now and not feed.ready(i):
                feed.ahead(i)
                return False
            data, places = feed.take(i)
        with torch.cuda.stream(self.stream):
            for a, b, event in self.ended:                                      # the card may still work with what was there
                if a < at + size and at < b:
                    self.stream.wait_event(event)
            if feed:
                for key, _, _, p, n in table:
                    self.room[at + p:at + p + n].copy_(data[places[key]:places[key] + n], non_blocking=True)
            else:
                self.room[at:at + size].copy_(self.trunk.memory.data[start:start + size], non_blocking=True)
            self.room.record_stream(self.stream)                                # when a clip is stopped, this memory waits for the copy
            self.held[i] = at, at + size, self.stream.record_event()
        if feed:
            feed.taken(i, self.held[i][2])
        self.ended = [e for e in self.ended if not (at <= e[0] and e[1] <= at + size)]
        self.next = at + size
        return True

    def _after(self, i):
        return self.order[(self.order.index(i) + 1) % len(self.order)]

    def _read_ahead(self, i):
        """The next layers from the SSD, long before there is room for them on the card."""
        feed = self.trunk.feed
        if feed:
            feed.ahead(next((j for j in feed.order if j > i), feed.order[0]))

    def get(self, i):
        if not self._fetch(i, True):
            self.held.clear()                                                   # cannot happen while layers come in order
            raise RuntimeError(f"no room for layer {i} on the card")
        a, b, event = self.held[i]
        torch.cuda.current_stream(self.device).wait_event(event)
        self._read_ahead(i)
        if len(self.order) > 1:
            self._fetch(self._after(i))
        return _Views(self.room[a:b], self.trunk.tables[i][2])

    def done(self, i):
        a, b, _ = self.held.pop(i)
        self.ended.append((a, b, torch.cuda.current_stream(self.device).record_event()))
        if len(self.order) > 1:
            self._fetch(self._after(i))
