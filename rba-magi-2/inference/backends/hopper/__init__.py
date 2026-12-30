"""NVIDIA Hopper (SM90, H200 / H100) Low-GPU & Long-Video Backend for MAGI-2.

Supports full 40-layer 482B inference across 8x, 4x, 2x, and 1x H200 GPUs up to
720p@25fps 30s (750 frames / 679,987 tokens) via:
  - Tiered quantization (`bf16_8g`, `fp8_8g`, `fp8_4g`, `w4_2g`, `extreme_1g`);
  - Exact 32k token-chunked MoE & MLP (`0.0` bitwise diff);
  - 32k direct-permuted `PreAdapter` / `PostAdapter` (`>124 GiB` peak reduction);
  - In-place 32k query-chunked cuDNN-9 SDPA + zero-seam O(1)-VRAM `TurboVAED` decode.
"""

from __future__ import annotations

from .pipeline import HopperLowGPUPipeline
from .quant_config import HOPPER_TIERS, get_quant_policy, resolve_hopper_tier

__all__ = [
    "HOPPER_TIERS",
    "HopperLowGPUPipeline",
    "get_quant_policy",
    "resolve_hopper_tier",
]
