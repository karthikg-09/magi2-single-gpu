"""Opt-in MAGI-2 dense inference for single-node SM103. No weights are bundled."""
from importlib import import_module

BASE = ("fast", "attnopt", "mhc", "overlap", "norms", "mhcopt", "ne_routerbf",
        "at_heads", "ap_router", "ap_gatedirect")
PRESETS = {
    "dense": BASE,
    "neon": BASE + ("neon_a2a12_0229",),
    "varlen": BASE + ("rba_direct",),
    "pack": BASE + ("rba_direct", "astra_pack"),
    "live": BASE + ("astra_pack", "neon_live"),
    "segment": BASE + ("astra_pack", "neon_segment"),
    "stack9": BASE + ("astra_pack", "neon_segment", "mhc9_exact"),
}

def install(preset="neon"):
    """Call once in every torchrun worker, after model loading, before inference.

    Patches model classes for this worker process. One model, one node, one
    in-flight request. Start a fresh worker to switch to another preset.
    """
    import os
    import torch
    import torch.distributed as dist
    from inference.model import magi2
    if preset not in PRESETS:
        raise ValueError(f"Unknown preset {preset!r}. Choose from {tuple(PRESETS)}")
    if getattr(magi2, "_rba_variant", None) == preset:
        return
    if getattr(magi2, "_rba_variant", None) is not None:
        raise RuntimeError("A previous installation exists. Start a fresh process.")
    if (not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10
            or not dist.is_initialized() or dist.get_world_size() != 8
            or int(os.environ.get("LOCAL_WORLD_SIZE","0")) != 8):
        raise RuntimeError("Expected one torchrun node with 8 Blackwell SM100/SM103 (B200/B300) GPUs")
    modules = [import_module(".kernels."+name, __name__) for name in PRESETS[preset]]
    magi2._rba_variant = "installing"
    for mod in modules:
        mod.install(magi2)
    magi2._rba_variant = preset
