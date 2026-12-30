"""SM120-safe IEEE RNE NVFP4 (`E2M1` + CuTe `32x4x4` swizzled `E4M3FN` block-16 scale, `gain = 1024.0`) codec
and zero-copy `safetensors` byte-slice inspector for `DAGroup-PKU/RBA-MAGI-2-NVFP4`.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import struct
from typing import Optional

import torch
import triton
import triton.language as tl

GiB = 1024**3
EXPERT_PACKED_BYTES = 243 * GiB  # 36 MoE layers * 6.75 GiB/layer


@dataclass(frozen=True)
class SafetensorsByteSlice:
    path: Path
    byte_offset: int
    byte_length: int
    shape: tuple[int, ...]


def parse_safetensors_slices(path: Path) -> dict[str, SafetensorsByteSlice]:
    """Parse ONLY the tiny JSON header of a `.safetensors` file (zero mmap/RAM footprint for 64G DRAM mode)."""
    with open(path, "rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hdr_len).decode("utf-8"))
    data_base = 8 + hdr_len
    out: dict[str, SafetensorsByteSlice] = {}
    for k, meta in hdr.items():
        if k == "__metadata__":
            continue
        b0, b1 = int(meta["data_offsets"][0]), int(meta["data_offsets"][1])
        out[k] = SafetensorsByteSlice(
            path=path,
            byte_offset=data_base + b0,
            byte_length=b1 - b0,
            shape=tuple(int(d) for d in meta["shape"]),
        )
    return out


def read_slice_into_pinned(sl: SafetensorsByteSlice, dst_pinned_u8: torch.Tensor) -> None:
    """Zero-allocation direct NVMe read straight into a pre-allocated `pin_memory=True` `uint8` tensor."""
    flat = dst_pinned_u8.view(-1)
    assert flat.numel() == sl.byte_length, f"Slice byte length {sl.byte_length} != buffer {flat.numel()}"
    with open(sl.path, "rb") as f:
        f.seek(sl.byte_offset)
        n_read = f.readinto(flat.numpy())
        if n_read != sl.byte_length:
            raise IOError(f"Short NVMe read on {sl.path}: expected {sl.byte_length} bytes, got {n_read}")


def unswizzle_scales_to_linear_fp8(sc_u8: torch.Tensor, n_rows: int, k_dim: int) -> torch.Tensor:
    """Convert `[512, N * K // 16]` `32x4x4` swizzled `uint8` scales into `[512, N, K // 16]` `float8_e4m3fn`."""
    assert sc_u8.ndim == 2 and sc_u8.shape == (512, (n_rows * k_dim) // 16)
    e_cnt = sc_u8.shape[0]
    g16 = k_dim // 16
    return (
        sc_u8.view(torch.float8_e4m3fn)
        .reshape(e_cnt, n_rows // 128, g16 // 4, 32, 4, 4)
        .permute(0, 1, 4, 3, 2, 5)
        .reshape(e_cnt, n_rows, g16)
        .contiguous()
    )


@triton.jit
def _encode_e2m1_rne_pair(a, b):
    """Bit-exact IEEE E2M1 Round-to-Nearest-Even pair encoder (`lo | (hi << 4)`)."""
    aa = tl.abs(a)
    ab = tl.abs(b)
    ca = tl.where(
        aa <= 0.25,
        0,
        tl.where(
            aa < 0.75,
            1,
            tl.where(
                aa <= 1.25,
                2,
                tl.where(
                    aa < 1.75,
                    3,
                    tl.where(aa <= 2.5, 4, tl.where(aa < 3.5, 5, tl.where(aa <= 5.0, 6, 7))),
                ),
            ),
        ),
    ).to(tl.uint32)
    cb = tl.where(
        ab <= 0.25,
        0,
        tl.where(
            ab < 0.75,
            1,
            tl.where(
                ab <= 1.25,
                2,
                tl.where(
                    ab < 1.75,
                    3,
                    tl.where(ab <= 2.5, 4, tl.where(ab < 3.5, 5, tl.where(ab <= 5.0, 6, 7))),
                ),
            ),
        ),
    ).to(tl.uint32)
    sa = (a.to(tl.uint32, bitcast=True) >> 28) & 0x8
    sb = (b.to(tl.uint32, bitcast=True) >> 28) & 0x8
    return ((ca | sa) | ((cb | sb) << 4)).to(tl.uint8)


@triton.jit
def _ev_mse_pack_kernel(
    W_ptr,
    Q_ptr,
    SC_ptr,
    H_ptr,
    N_ROWS: tl.constexpr,
    K_DIM: tl.constexpr,
    B: tl.constexpr,
    WEIGHTED: tl.constexpr,
):
    i = (tl.program_id(0) * B + tl.arange(0, B)).to(tl.int64)
    cols16 = tl.arange(0, 16)[None, :].to(tl.int64)
    x = tl.load(W_ptr + i[:, None] * 16 + cols16).to(tl.float32) * 1024.0
    if WEIGHTED:
        expert = i // (N_ROWS * (K_DIM // 16))
        start = expert * K_DIM + (i % (K_DIM // 16)) * 16
        h = tl.load(H_ptr + start[:, None] + cols16).to(tl.float32)
    else:
        h = 1.0

    a = tl.abs(x)
    maximum = tl.max(a, 1)
    best = tl.full((B,), float("inf"), tl.float32)
    chosen = tl.full((B,), 1.0, tl.float32)

    for den in tl.static_range(8, 15):
        scale = (
            tl.minimum(448.0, tl.maximum(maximum * (2.0 / den), 0.001953125))
            .to(tl.float8e4nv)
            .to(tl.float32)
        )
        z = a / scale[:, None]
        q = tl.where(
            z <= 0.25,
            0.0,
            tl.where(
                z < 0.75,
                0.5,
                tl.where(
                    z <= 1.25,
                    1.0,
                    tl.where(
                        z < 1.75,
                        1.5,
                        tl.where(z <= 2.5, 2.0, tl.where(z < 3.5, 3.0, tl.where(z <= 5.0, 4.0, 6.0))),
                    ),
                ),
            ),
        )
        err = a - q * scale[:, None]
        loss = tl.sum(err * err * h, 1)
        chosen = tl.where(loss < best, scale, chosen)
        best = tl.minimum(loss, best)

    r = i // (K_DIM // 16)
    c = i % (K_DIM // 16)
    sw = (
        (r // 128) * (128 * (K_DIM // 16))
        + (c // 4) * 512
        + (r % 32) * 16
        + ((r // 32) % 4) * 4
        + (c % 4)
    )
    tl.store(SC_ptr + sw, chosen.to(tl.float8e4nv))
    lo, hi = tl.split(tl.reshape(x / chosen[:, None], (B, 8, 2)))
    tl.store(Q_ptr + i[:, None] * 8 + tl.arange(0, 8)[None, :].to(tl.int64), _encode_e2m1_rne_pair(lo, hi))


@triton.jit
def _expand_w4_swizzled_kernel(Q_ptr, SC_ptr, Y_ptr, K_DIM: tl.constexpr, B: tl.constexpr):
    i = (tl.program_id(0) * B + tl.arange(0, B)).to(tl.int64)
    r = i // (K_DIM // 16)
    c = i % (K_DIM // 16)
    src = (
        (r // 128) * (128 * (K_DIM // 16))
        + (c // 4) * 512
        + (r % 32) * 16
        + ((r // 32) % 4) * 4
        + (c % 4)
    )
    sc = tl.load(SC_ptr + src).to(tl.float32) * (1.0 / 1024.0)
    j = tl.arange(0, 16)[None, :].to(tl.int64)
    v = tl.load(Q_ptr + i[:, None] * 8 + (j // 2)).to(tl.int32)
    nib = (v >> ((j % 2) * 4)) & 15
    a = nib & 7
    y = tl.where(a < 4, a * 0.5, tl.where(a < 6, a - 2.0, (a - 4.0) * 2.0))
    tl.store(Y_ptr + i[:, None] * 16 + j, (tl.where(nib >= 8, -y, y) * sc[:, None]).to(tl.bfloat16))


@torch.no_grad()
def pack_part_sm120(
    weights: torch.Tensor,
    coeff: Optional[torch.Tensor] = None,
    *,
    pin: bool = False,
    device: Optional[torch.device] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack one 512-expert shard (`[512, 4096, 512]` or `[512, 512, 2048]`) into `(q_u8, swizzled_scale_u8)`."""
    dev = device or torch.device("cuda:0")
    assert weights.dtype == torch.bfloat16 and weights.shape in ((512, 4096, 512), (512, 512, 2048))
    x = weights.to(device=dev, non_blocking=True).contiguous()
    g, n, k = x.shape
    q = torch.empty((g, n, k // 2), device=dev, dtype=torch.uint8)
    sc = torch.empty((g, n * k // 16), device=dev, dtype=torch.float8_e4m3fn)

    if coeff is None:
        _ev_mse_pack_kernel[(x.numel() // 1024,)](
            x, q, sc, x, N_ROWS=n, K_DIM=k, B=64, WEIGHTED=False, num_warps=4
        )
    else:
        assert coeff.shape == (512, k)
        h = coeff.to(device=dev, dtype=torch.float32).contiguous()
        _ev_mse_pack_kernel[(x.numel() // 1024,)](
            x, q, sc, h, N_ROWS=n, K_DIM=k, B=64, WEIGHTED=True, num_warps=4
        )
        del h

    raw = (q, sc.view(torch.uint8))
    assert sum(t.numel() for t in raw) == x.numel() * 9 // 16
    del x
    if pin:
        pinned = tuple(torch.empty_like(t, device="cpu", pin_memory=True).copy_(t, non_blocking=True) for t in raw)
        torch.cuda.current_stream(dev).synchronize()
        del raw, q, sc
        return pinned
    return raw


@torch.no_grad()
def expand_part_sm120(pair: tuple[torch.Tensor, torch.Tensor], device: torch.device) -> torch.Tensor:
    q, sc = pair
    g, n, k2 = q.shape
    assert g == 512 and q.is_contiguous() and sc.is_contiguous() and n * k2 * 2 * g <= 2**31
    dst = torch.empty((g, n, k2 * 2), device=device, dtype=torch.bfloat16)
    _expand_w4_swizzled_kernel[(dst.numel() // 2048,)](
        q, sc.view(torch.float8_e4m3fn), dst, K_DIM=2 * k2, B=128, num_warps=4
    )
    return dst


@torch.no_grad()
def audit_part_sm120(pair: tuple[torch.Tensor, torch.Tensor], device: torch.device) -> None:
    """Bit-for-bit lookup verification of nibble order, `32x4x4` scale swizzle, and `/ 1024` gain."""
    q, sc = pair
    test = expand_part_sm120(pair, device)
    rows, kk = q.size(1), q.size(2)
    lut = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device=device, dtype=torch.float32)
    for b in (0, 511):
        raw = q[b].long()
        n = torch.stack((raw & 15, raw >> 4), dim=-1).reshape(rows, kk * 2)
        scales = (
            sc[b]
            .view(torch.float8_e4m3fn)
            .reshape(-1, kk // 32, 32, 4, 4)
            .permute(0, 3, 2, 1, 4)
            .reshape(rows, -1)
            .float()
        )
        ref = lut[n & 7] * torch.where(n >= 8, -1.0, 1.0) * scales.repeat_interleave(16, dim=1) / 1024.0
        if not bool(torch.equal(test[b], ref.bfloat16())):
            raise AssertionError(f"NVFP4 W4A16 unpack audit failed on expert {b}")
    if not bool(torch.isfinite(test).all().item()):
        raise AssertionError("Non-finite unpacked W4A16 weight")
    del test
