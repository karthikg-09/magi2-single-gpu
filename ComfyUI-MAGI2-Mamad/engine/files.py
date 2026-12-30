"""Reads safetensors files tensor by tensor. Kept apart from the kernels, so that the checks also run where those cannot be loaded."""
import json
import os
import re
import struct
from concurrent.futures import ThreadPoolExecutor

import torch

TYPES = {"F32": torch.float32, "I8": torch.int8, "I16": torch.int16, "U8": torch.uint8, "BF16": torch.bfloat16, "F16": torch.float16, "F8_E4M3": torch.float8_e4m3fn}


SAMPLE, SAMPLES, LARGE = 64 << 10, 256, 16 << 20                                                # bytes of a sample, how many over the whole file, the smallest tensor that is looked at
_full = set()


def check_full(path, places):
    """Raises ValueError if a part of the file was never written: some programs reserve the whole size first, and when the download breaks off, the rest is zeros. places: name -> (place, bytes).
    Reads samples spread evenly over the large tensors, and the end of every one. Small ones and padding are left out: there, zeros can be right."""
    large = sorted((at, size, name) for name, (at, size) in places.items() if size >= LARGE)
    info, total = os.stat(path), sum(size for _, size, _ in large)
    key = (str(path), info.st_size, info.st_mtime_ns, total)
    if not large or key in _full:
        return
    points, before, i = [(at + size - SAMPLE, name) for at, size, name in large], 0, 0
    for n in range(SAMPLES):
        goal = (2 * n + 1) * total // (2 * SAMPLES)
        while goal >= before + large[i][1]:
            before, i = before + large[i][1], i + 1
        at, size, name = large[i]
        points.append((at + min(goal - before, size - SAMPLE), name))
    threads = 32

    def look(turn):
        found = []
        with open(path, "rb", buffering=0) as f:
            for at, name in points[turn::threads]:
                f.seek(at)
                if f.read(SAMPLE) == bytes(SAMPLE):
                    found.append((at, name))
        return found
    with ThreadPoolExecutor(threads) as pool:
        empty = sorted(x for found in pool.map(look, range(threads)) for x in found)
    if empty:
        name = re.sub(r"^.*?layers\.(\d+)\..*?(\w+)$", r"layer \1, \2", empty[0][1])
        raise ValueError(f"{path} has empty parts: {len(empty)} of {len(points)} samples hold only zeros, the first at {empty[0][0] / 1e9:.1f} of {info.st_size / 1e9:.1f} GB ({name}). "
                         "The download probably broke off. Download the file again.")
    _full.add(key)


class SafeFile:
    """The tensors of a safetensors file, read one by one."""
    def __init__(self, path):
        self.path = path
        with open(path, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            if n > 100 << 20:
                raise ValueError(f"{path} is not a safetensors file")
            header = json.loads(f.read(n))
        self.at = {key: (v["dtype"], v["shape"], 8 + n + v["data_offsets"][0], v["data_offsets"][1] - v["data_offsets"][0])
                   for key, v in header.items() if key != "__metadata__"}
        self.end = max((at + size for _, _, at, size in self.at.values()), default=0)
        self.bytes = sum(size for *_, size in self.at.values())
        self.complete = os.path.getsize(path) >= self.end

    def tensor(self, key):
        """One small tensor, in the usual way."""
        dtype, shape, offset, size = self.at[key]
        with open(self.path, "rb") as f:
            f.seek(offset)
            data = f.read(size)
        if len(data) < size:
            raise OSError(f"{self.path} ends too early. Download the file again.")
        return torch.frombuffer(bytearray(data), dtype=TYPES[dtype]).view(shape)

    def row(self, key, i):
        """Row i of a matrix."""
        dtype, shape, offset, size = self.at[key]
        with open(self.path, "rb") as f:
            f.seek(offset + i * (size // shape[0]))
            return torch.frombuffer(bytearray(f.read(size // shape[0])), dtype=TYPES[dtype])

    def load(self, device, check=lambda: None, block=256 << 20, part=2 << 20, keys=None, place=None):
        """The tensors in `keys` (or all) on the card, or where place(key) says, in one pass over the file: many direct reads at once into one half of a small locked buffer, while the
        other half goes to the card. Several times quicker than one thread, and nothing stays in RAM. `check` may raise to stop."""
        from . import loader as L
        lib, (fd, _), size = L.library(), L.open_direct(self.path), os.path.getsize(self.path)
        memory, reads, whole = None, L.Reads(lib, [fd], L.THREADS), size // L.PAGE * L.PAGE     # direct reads end at a whole page
        order, tensors, n = sorted(self.at if keys is None else keys, key=lambda key: self.at[key][2]), {}, 0
        try:
            memory = L.Memory(2 * block, device)

            def ask(turn):
                begin, end = blocks[turn] * block, min(whole, (blocks[turn] + 1) * block)
                reads.submit([(at, min(part, end - at), memory.address + turn % 2 * block + at - begin) for at in range(begin, end, part)])

            def took(i, half):
                reads.wait()
                if whole < size and whole // block == i:                                        # the few bytes after the last whole page
                    with open(self.path, "rb") as f:
                        f.seek(whole)
                        rest, start = f.read(), half + whole - i * block
                        memory.data[start:start + len(rest)] = torch.frombuffer(bytearray(rest), dtype=torch.uint8)
            blocks = sorted({i for key in order for i in range(self.at[key][2] // block, (self.at[key][2] + max(1, self.at[key][3]) - 1) // block + 1)})
            if blocks:
                ask(0)
            for turn, i in enumerate(blocks):
                check()
                if turn + 1 < len(blocks):
                    ask(turn + 1)
                half = turn % 2 * block
                took(i, half)
                while n < len(order):
                    dtype, shape, offset, length = self.at[order[n]]
                    if order[n] not in tensors:
                        tensors[order[n]] = torch.empty(length, dtype=torch.uint8, device=device) if place is None else place(order[n])
                    a, b = max(offset, i * block), min(offset + length, (i + 1) * block)
                    if a < b:
                        tensors[order[n]][a - offset:b - offset].copy_(memory.data[a - i * block + half:b - i * block + half])
                    if offset + length > (i + 1) * block:                                       # goes on in the next block
                        break
                    tensors[order[n]] = tensors[order[n]].view(TYPES[dtype]).view(shape)
                    n += 1
        finally:
            reads.drain()                                                                       # the threads write into the memory until then
            if memory is not None:
                memory.close()
            L.forget(fd)
            L.close_file(fd)
        return Tensors(tensors)

    def each(self, groups, device, check=lambda: None, part=2 << 20, gap=1 << 20):
        """The tensors of one group of keys after the other on the card. While the caller works with one group, the next is read. Only the pages that hold these tensors are read,
        because a file may spread the parts of a layer over its whole length. One locked buffer, twice the largest group, serves them all. Close it, for example with contextlib.closing."""
        from . import loader as L
        size, plans = os.path.getsize(self.path), []
        whole = size // L.PAGE * L.PAGE                                                         # direct reads end at a whole page
        for keys in groups:
            runs, places, at = [], [], 0                                                        # [first byte, end, place in the buffer]
            for key in sorted(keys, key=lambda key: self.at[key][2]):
                _, _, offset, length = self.at[key]
                begin, end = offset // L.PAGE * L.PAGE, -(-(offset + length) // L.PAGE) * L.PAGE
                if runs and begin <= runs[-1][1] + gap:                                         # near the one before: one read
                    runs[-1][1] = max(runs[-1][1], end)
                else:
                    at += runs[-1][1] - runs[-1][0] if runs else 0
                    runs.append([begin, end, at])
                places.append((key, runs[-1][2] + offset - runs[-1][0]))
            plans.append((runs, places, at + (runs[-1][1] - runs[-1][0] if runs else 0)))
        half, lib, (fd, _) = max((n for *_, n in plans), default=0), L.library(), L.open_direct(self.path)
        memory, reads = None, L.Reads(lib, [fd], L.THREADS)

        def ask(turn):
            reads.submit([(at, min(part, min(end, whole) - at), memory.address + turn % 2 * half + place + at - begin)
                          for begin, end, place in plans[turn][0] for at in range(begin, min(end, whole), part)])
        try:
            memory = L.Memory(2 * half, device)
            if plans:
                ask(0)
            for turn, (runs, places, _) in enumerate(plans):
                check()
                if turn + 1 < len(plans):
                    ask(turn + 1)                                                               # its half is free: the group that was there is on the card
                reads.wait()
                start, tensors = turn % 2 * half, {}
                for begin, end, place in runs:
                    if end > whole and whole < size:                                            # the few bytes after the last whole page
                        with open(self.path, "rb") as f:
                            f.seek(whole)
                            rest, to = f.read(), start + place + whole - begin
                            memory.data[to:to + len(rest)] = torch.frombuffer(bytearray(rest), dtype=torch.uint8)
                for key, place in places:
                    dtype, shape, _, length = self.at[key]
                    tensors[key] = memory.data[start + place:start + place + length].to(device, copy=True).view(TYPES[dtype]).view(shape)
                yield Tensors(tensors)
                del tensors
        finally:
            reads.drain()                                                                       # the threads write into the memory until then
            if memory is not None:
                memory.close()
            L.forget(fd)
            L.close_file(fd)


class Tensors:
    """What load() read. Every tensor is handed out once, so that nothing is kept twice."""
    def __init__(self, tensors):
        self.tensor = tensors.pop
