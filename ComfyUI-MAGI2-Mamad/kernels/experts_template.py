"""Routed experts of one MAGI-2 head: INT8 inputs times INT8 weights. One file, no compiler and no extra library needed.

bank = decode(gate_parts, down_parts, luts=None, coarse=None)       # from the 4-bit file
bank = decode_head(rec)                                             # from a trellis record (one stream per matrix)
bank = decode_planes(data, where, level, side)                      # layered trellis pieces, 1, 2 or 4 bits per expert
acc  = apply(bank, x, tokens, weights, counts, energy=None)         # [T, 512] float32, the weighted sum over each token's experts
sums = add_head(bank, src, head, tokens, weights, counts, sizes)    # the same inside the layer's buffer [T, 16, 512], and the energies

A bank is opaque: INT8 weights in the order in which apply reads them (see experts7.cu) and one scale per output row.
`plain(bank)` gives the usual [256, 4096, 512] and [256, 512, 2048] matrices, for tests.
counts may be a CPU list or a tensor on either device; it is never read back. Everything is queued on the current CUDA stream.
The kernels are hand-written CUDA (source: kernels/experts7.cu, built by kernels/build_experts.py), stored here as machine code for RTX 50 and for RTX 30 and 40, and as PTX text for
others, which the driver compiles at first use (a few seconds, then cached on disk), and launched with ctypes. A token's
results are rounded to a common step (2e-4 of the output) before they are added, so that the additions are exact and two runs agree
bit for bit. EXPERTS_REPEATABLE=0 adds without the rounding: 0.03 ms less per head, the last bit then varies. The summed energies
of add_head are repeatable, the energy per call of apply is so only up to its last bits.
"""
import base64, ctypes, os, sys, zlib
import torch

PTX120 = "@PTX120@"
PTX80 = "@PTX80@"
BIN86 = "@BIN86@"  # compute capability 8.6 (RTX 30), which NVIDIA also supports on 8.9 (RTX 40)
WG, WD = 256, 256  # threads of a block
EXACT = os.environ.get("EXPERTS_REPEATABLE", "1") != "0"  # sums that do not depend on the order in which threads finish
ROOM = 2.0 ** 25  # as compiled
GS, DS = 3, 3  # loads in flight + 1, as compiled into the kernels


class _Module:
    """PTX text -> driver compiler -> kernels on torch's current stream."""
    def __init__(self, text, tma):
        torch.cuda.init()
        self.d, self.tma = ctypes.WinDLL("nvcuda.dll") if sys.platform == "win32" else ctypes.CDLL("libcuda.so.1"), tma
        # Launches keep Python's lock (PyDLL): they take microseconds, and giving it up lets a loader thread hold it for up to 5 ms.
        self.launch = (self.d if sys.platform == "win32" else ctypes.PyDLL("libcuda.so.1")).cuLaunchKernel
        self.m, log = ctypes.c_void_p(), ctypes.create_string_buffer(8192)
        opts = (ctypes.c_int * 3)(0, 5, 6)                    # registers per thread
        vals = (ctypes.c_void_p * 3)(255, ctypes.cast(log, ctypes.c_void_p), 8192)
        r = self.d.cuModuleLoadDataEx(ctypes.byref(self.m), text + b"\0", 3, opts, vals)
        if r:
            from .cu import not_loaded
            raise RuntimeError(not_loaded(r, "the expert kernels", log.value))
        self.f = {}

    def check(self, r, name):
        if r:
            raise RuntimeError(f"CUDA driver error {r} in kernel {name}")

    def __call__(self, name, grid, threads, smem, *args):
        if name not in self.f:
            f = ctypes.c_void_p()
            self.check(self.d.cuModuleGetFunction(ctypes.byref(f), self.m, name.encode()), name)
            if smem:
                self.check(self.d.cuFuncSetAttribute(f, 8, smem), name)
            self.f[name] = f
        vals = [ctypes.c_int(a) if isinstance(a, int) else ctypes.c_void_p(a.data_ptr() if a is not None else 0) for a in args]
        ptrs = (ctypes.c_void_p * len(vals))(*map(ctypes.addressof, vals))
        stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
        self.check(self.launch(self.f[name], grid, 1, 1, threads, 1, 1, smem, stream, ptrs, None), name)


_modules = {}


def _module(device):
    i = torch.device(device).index
    i = torch.cuda.current_device() if i is None else i
    if i not in _modules:
        with torch.cuda.device(i):
            major, minor = torch.cuda.get_device_capability(i)
            new = major >= 10
            _modules[i] = _Module(zlib.decompress(base64.b85decode(PTX120 if new else BIN86 if major == 8 else PTX80)), new)
    return _modules[i]


def _new(E, dev):
    return torch.empty((E, 4096, 512), dtype=torch.int8, device=dev), torch.empty((E, 512, 2048), dtype=torch.int8, device=dev)


@torch.inference_mode()
def decode(gate_parts, down_parts, luts=None, coarse=None):
    """Parts are [codes [E, R, K / 2], s_rel [E, R, K / 16] FP8, s_channel [E, R], codebook [16]] for gate/up (4096 x 512) and
    down (512 x 2048). `luts` replaces the two codebooks. `coarse` = ((gate codebook, down codebook), bool mask [E]): the
    masked experts use these codebooks."""
    dev = gate_parts[0].device
    with torch.cuda.device(dev):
        run, bank = _module(dev), []
        mask = coarse[1].to(dev).to(torch.uint8) if coarse is not None else None
        for i, ((q, rel, ch, lut), out) in enumerate(zip((gate_parts, down_parts), _new(len(gate_parts[0]), dev))):
            lut = (luts[i] if luts is not None else lut).to(dev, torch.float32)
            if coarse is not None:
                lut = torch.cat((lut, coarse[0][i].to(dev, torch.float32)))
            run("unpack4", len(q) * (2 if i else 16), 256, 0, q.contiguous(), rel.contiguous(), lut.contiguous(), mask, out, i)
            bank += [out, ch.contiguous()]
    return bank


def _streams(run, bank, E, data, pos, meta, tables, scales, down):
    out = _new(E, data.device)[down]
    run("streams", E * (4 if down else 8), 128, 0, data, pos.contiguous(), meta.contiguous(), tables, out, down)
    bank += [out, scales]


@torch.inference_mode()
def decode_head(rec):
    """One record of the trellis files (Q/reader.py, magic MG2T, 1 to 4 bits per expert), uint8 on the GPU, 64-byte aligned."""
    dev, E = rec.device, 256
    if rec.data_ptr() % 64:
        raise ValueError("The record must be 64-byte aligned")
    with torch.cuda.device(dev):
        run, bank = _module(dev), []
        q, a, b = rec[32:48].view(torch.float32), 20480, 20480 + 2 * E * 4096
        for i, s in enumerate((rec[a:b], rec[b:b + 2 * E * 512])):
            pos = (rec[1024 * (i + 1):1024 * (i + 2)].view(torch.int32).long() * 64)[:, None].expand(E, 2)
            bits = rec[64 + 256 * i:320 + 256 * i]
            meta = torch.stack((bits, bits - 1, torch.full_like(bits, 255)), 1)
            scales = torch.exp(s.view(torch.uint16).float().mul_(q[2 * i + 1]).add_(q[2 * i])).view(E, -1)
            _streams(run, bank, E, rec, pos, meta, rec[4096:20480].view(torch.int8).to(torch.int16) * 64, scales, i)
    return bank


@torch.inference_mode()
def decode_planes(data, where, level, side):
    """Layered experts at 1, 2 or 4 bits each, in any mix. data: uint8 on the GPU that holds the pieces. where: int64 [256, 3],
    byte position of the pieces A, B, C of each expert, -1 = absent. level: [256], bits per weight: 1 = A, 2 = B, 4 = B + C.
    side: the head's side block (scales and tables) on the GPU. Positions, data and side are 64-byte aligned."""
    dev, E = data.device, 256
    if side.numel() < 3616768:
        raise ValueError("The side block must be version 3, 3,616,768 bytes")
    if data.data_ptr() % 64 or side.data_ptr() % 64:
        raise ValueError("The buffers must be 64-byte aligned")
    with torch.cuda.device(dev):
        where, level = where.to(dev, torch.int64, non_blocking=True).contiguous(), level.to(dev, torch.int32, non_blocking=True).contiguous()
        (gate, down), run = _new(E, dev), _module(dev)
        sg, sd = torch.empty((E, 4096), device=dev), torch.empty((E, 512), device=dev)
        run("planes", 12 * E, 128, 0, data, where, level, side, gate, down)
        run("scales", E, 256, 0, level, side, sg, sd)
    return [gate, sg, down, sd]


def plain(bank):
    """The two INT8 matrices [E, 4096, 512] and [E, 512, 2048] in their usual order (slow, for tests)."""
    res = []
    for out, rows, pieces in ((bank[0], 4096, 8), (bank[2], 512, 32)):
        r = torch.arange(rows, device=out.device); low, wc, q = r & 1, (r >> 6) & 3, (r >> 4) & 3
        if pieces == 8:
            z, group = (r >> 11) * 128 + wc * 32 + ((r >> 1) & 3) * 8 + q * 2 + low, ((r >> 8) & 7) * 2 + ((r >> 3) & 1)
        else:
            z, group = wc * 64 + (q * 2 + ((r >> 1) & 1)) * 8 + ((r >> 2) & 3) * 2 + low, r >> 8
        h = torch.arange(4, device=out.device)[None] ^ ((z[:, None] >> 1) & 3)
        v = out.view(len(out), -1, pieces, 256, 4, 16)[:, group[:, None], :, z[:, None], h]   # [row, quarter, E, pieces, 16]
        res.append(v.permute(2, 0, 3, 1, 4).reshape(out.shape))
    return res


@torch.inference_mode()
def add_head(bank, src, head, tokens, weights, counts, sizes=None):
    """The multiply of one head inside the layer's buffer src [T, 16, 512] BF16: its rows src[:, head] are read where they are and the
    results written over them. sizes = (video, sound, text) tokens: returns the summed squared length of what each expert added,
    [3, 256] float32, else None."""
    return apply(bank, src[:, head], tokens, weights, counts, _sizes=sizes, _into=src[:, head])


@torch.inference_mode()
def apply(bank, x, tokens, weights, counts, energy=None, _sizes=None, _into=None, _ready=None, _most=None, _shares=None):
    """x [T, 512] BF16, not rotated. tokens [8 T] int64 and weights [8 T] sorted by expert, counts [E].
    energy: optional float32 [8 T] on the GPU, receives the squared length of each call's weighted output.
    _ready: what quantise(x) gave; x may then be anything with T rows. _most: optional float32 [1], receives the bound that sets the unit of the energies.
    _shares: (module of shares.cubin, float32 [8 T, 8]), receives the 8 shares of each call's energy."""
    wg, sg, wd, sd = bank
    T, rows, dev = len(x), len(tokens), x.device
    with torch.cuda.device(dev):
        run = _module(dev)
        if not torch.is_tensor(counts):
            counts = torch.tensor(counts, dtype=torch.int32, pin_memory=True)
        if not counts.is_cuda or counts.dtype not in (torch.int64, torch.int32):
            counts = counts.to(dev, torch.int32, non_blocking=True)
        tokens, weights = tokens.long().contiguous(), weights.float().contiguous()
        counts = counts.contiguous()
        x = x if x.stride(1) == 1 and T > 1 else x.contiguous()
        E, sms = len(counts), torch.cuda.get_device_properties(dev).multi_processor_count
        empty = lambda *shape, dtype=torch.float32: torch.empty(shape, dtype=dtype, device=dev)
        xq, sx = _ready or (empty(T, 512, dtype=torch.int8), empty(T))
        nt = rows // 128 + E                                                     # bound, the true number stays on the GPU
        rec, tiles = empty(nt, 1552, dtype=torch.uint8), empty(1, dtype=torch.int32)
        xg, hid, sh = empty(nt, 128 * 512, dtype=torch.int8), empty(nt, 128 * 2048, dtype=torch.int8), empty(nt * 128, 8)
        parts = (T * 2048, (T + 4) // 4 * 16, rows * 8 + 15 & ~15 if _sizes is not None else 0, 6144 if _sizes is not None else 0)
        zero = empty(sum(parts), dtype=torch.uint8)                              # sums, bounds, energies per call and per expert: cleared together
        acc, big, st, out = zero.split(parts)
        acc, big, st, out = acc.view(torch.float32).view(T, 512), big.view(torch.float32), *((st, out) if len(st) else (None, None))
        if energy is not None:
            if energy.shape != (rows,) or energy.dtype != torch.float32 or not energy.is_contiguous():
                raise ValueError("energy must be a contiguous float32 tensor with one value per call")
            energy.zero_()
        if _ready is None:
            run("quantx", (T + 3) // 4, 128, 0, x, xq, sx, T, x.stride(0) if T > 1 else 512)
        run("clear", (len(zero) // 16 + 2047) // 2048, 256, 0, zero, len(zero) // 16)
        run("tiles", E, 1024, 0, counts, int(counts.dtype == torch.int64), tokens, weights, sx, rec, tiles)
        run("gather", nt, 128, 0, xq, rec, tiles, xg)
        run("gate", sms, WG, GS * 24576 + 24576 + 2576 + 16 * GS, xg, wg, sg, rec, tiles, hid, sh)
        if EXACT or st is not None:
            run("bound", nt, 128, 0, rec, tiles, sh, sd, big, T)
        if EXACT:
            run("quanta", nt, 128, 0, rec, tiles, big)
        down, found = (run, energy) if _shares is None else _shares
        down("down", sms, WD, DS * 24576 + 2 * 6672 + 16 * DS, hid, sh, wd, sd, rec, tiles, acc, found, st, big[T:], int(EXACT))
        if st is not None:
            run("sums", nt, 128, 0, st, rec, tiles, out, _sizes[0], _sizes[0] + _sizes[1])
        if _most is not None:
            _most.copy_(big[T:T + 1])
        if _into is None:
            return acc
        found = empty(3, 256) if st is not None else None
        run("emit", (T + 3) // 4 + (st is not None), 256, 0, acc, _into, T, _into.stride(0), out, big[T:], found)
        return found


@torch.inference_mode()
def quantise(x):
    """x [T, 512] BF16 -> the 8-bit input of the experts [T, 512] and its scales [T], for apply(_ready=...)."""
    T = len(x)
    with torch.cuda.device(x.device):
        xq, sx = torch.empty((T, 512), dtype=torch.int8, device=x.device), torch.empty(T, device=x.device)
        _module(x.device)("quantx", (T + 3) // 4, 128, 0, x, xq, sx, T, x.stride(0) if T > 1 else 512)
    return xq, sx


@torch.inference_mode()
def found(total, most):
    """Sums of whole numbers [768] and their bound -> [3, 256] float32, as add_head returns it."""
    with torch.cuda.device(total.device):
        out = torch.empty((3, 256), device=total.device)
        _module(total.device)("emit", 1, 256, 0, None, None, 0, 0, total, most, out)
    return out
