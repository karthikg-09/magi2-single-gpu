"""RTX PRO 6000 (Blackwell SM120, 96 GiB GDDR7) Native Kernel & Pipeline Backend for MAGI-2.

Supports:
  - 8x RTX PRO 6000 zero-offload distributed inference (`nvfp4` via `DAGroup-PKU/RBA-MAGI-2-NVFP4`, `fp8`, or `bf16`);
  - 1x RTX PRO 6000 (96 GiB) single-card inference in two explicit Host DRAM / NVMe modes:
      * `--dram-mode in_memory`: zero-NVMe full in-memory Pinned Host DRAM mode;
      * `--dram-mode nvme_64g`: 64 GiB Host DRAM + direct NVMe `safetensors` streaming mode.
"""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Any, Optional

import torch

_THIS_DIR = str(Path(__file__).resolve().parent)
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from .single_pro6000 import (
    SingleCardPro6000Pipeline,
    resolve_audio_latent_stats_path,
    resolve_nvfp4_checkpoint_dir,
)


def install_pro6000_kernels() -> None:
    """Install SM120 native BF16/FP8/NVFP4 fused operators onto `inference.model.magi2`."""
    from inference.model import magi2 as m
    from . import sm120_bf16
    sm120_bf16.install(m)


def load_pro6000_8gpu_model(
    arch_config: Any,
    model_path: str,
    device: torch.device,
    *,
    quant_mode: str = "nvfp4",
    nvfp4_model_path: Optional[str] = None,
):
    """Load 40-layer 482B MAGI-2 across 8x RTX PRO 6000 GPUs (defaults to `nvfp4` via `RBA-MAGI-2-NVFP4` or online NVFP4)."""
    install_pro6000_kernels()
    from inference.model import magi2 as m
    from . import sm120_quant as qmod

    resolved_q = (quant_mode or "nvfp4").strip().lower()
    if resolved_q == "auto":
        resolved_q = "nvfp4"

    if resolved_q == "bf16":
        from inference.infra.checkpoint import load_model
        return load_model(arch_config, model_path, device)

    offline_dir = (
        resolve_nvfp4_checkpoint_dir(model_path, nvfp4_model_path, auto_download=True)
        if resolved_q == "nvfp4"
        else None
    )
    ckpt_src = str(offline_dir) if offline_dir is not None else model_path
    return qmod.build_and_load_quantized_magi2(
        m,
        arch_config,
        device,
        quant_mode=resolved_q,
        ckpt_dir=ckpt_src,
    )


__all__ = [
    "SingleCardPro6000Pipeline",
    "install_pro6000_kernels",
    "load_pro6000_8gpu_model",
    "resolve_audio_latent_stats_path",
    "resolve_nvfp4_checkpoint_dir",
]
