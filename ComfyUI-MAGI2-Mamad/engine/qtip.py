"""Experts from Alisson's QTIP files (Alissonerdx/MAGI-2-ComfyUI), 2 or 1.5 bits per weight, decoded on the card into the bank that experts.apply reads.

The format is Alisson's; the decoder (kernels/qtip.cu) was written from its description. The weights become INT8 with one scale per row."""
import os

import torch

from .cu import Module

HERE = os.path.dirname(os.path.abspath(__file__))
_modules = {}


def _module(device):
    i = torch.device(device).index
    i = torch.cuda.current_device() if i is None else i
    if i not in _modules:
        major, minor = torch.cuda.get_device_capability(i)
        name = "qtip.cubin" if major >= 10 else "qtip.sm86.cubin"
        with open(os.path.join(HERE, name), "rb") as f, torch.cuda.device(i):
            _modules[i] = Module(f.read())
    return _modules[i]


@torch.inference_mode()
def decode_qtip(gate_parts, down_parts, rate=2):
    """Parts are [codes U8 [E, R, bytes], s_rel FP8 [E, R, K / 64], s_channel F32 [E, R], table F32 [1024, 2]], on the card, for gate/up (4096 x 512)
    and down (512 x 2048). rate: 2 or 1.5 bits per weight. Returns a bank as experts.decode does."""
    three = {2: 0, 1.5: 1}[rate]
    bank, dev = [], gate_parts[0].device
    with torch.cuda.device(dev):
        run = _module(dev)
        for down, (codes, rel, channel, table) in enumerate((gate_parts, down_parts)):
            E, R, K = len(codes), 512 if down else 4096, 2048 if down else 512
            want = (E, R, K * 3 // 16 if three else K // 4), (E, R, K // 64), (E, R), (1024, 2)
            if tuple(tuple(t.shape) for t in (codes, rel, channel, table)) != want:
                raise ValueError(f"QTIP experts of an unknown shape: {[tuple(t.shape) for t in (codes, rel, channel, table)]}, not {list(want)}")
            parts = [t.contiguous() for t in (codes, rel, channel, table)]
            if parts[0].data_ptr() % 4 or parts[2].data_ptr() % 4 or parts[3].data_ptr() % 8:
                raise ValueError("The codes and scales must be 4-byte aligned, the table 8-byte aligned")
            out, scales = torch.empty((E, R, K), dtype=torch.int8, device=dev), torch.empty((E, R), device=dev)
            run("qtip", E * (1 if down else 8), 256, 8192, *parts, out, scales, down, three)
            bank += [out, scales]
    return bank
