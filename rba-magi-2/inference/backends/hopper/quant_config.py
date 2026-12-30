# Copyright (c) 2026 SandAI. All Rights Reserved.
# Long-Video (15s & 30s) + Low-GPU Quantization Tier Configuration for MAGI-2 (8G -> 4G -> 2G -> 1G).

"""Static tier configuration for MAGI-2 Long-Video & Low-GPU inference (`bf16_8g`, `fp8_8g`, `fp8_4g`, `w4_2g`, `extreme_1g`)."""

from __future__ import annotations

import os

DEFAULT_TIER = "fp8_4g"
HOPPER_TIERS = ("auto", "bf16_native", "bf16_8g", "fp8_8g", "fp8_4g", "w4_2g", "extreme_1g")


def resolve_hopper_tier(
    requested: str = "auto",
    *,
    world_size: int = 8,
    quant_mode: str = "auto",
    single_gpu: bool = False,
) -> str:
    """Resolve the Hopper (SM90) execution tier from CLI flags, environment, and GPU count."""
    req = (requested or os.environ.get("MAGI2_LOWGPU_TIER") or "auto").strip().lower()
    if req and req != "auto":
        if req not in HOPPER_TIERS:
            raise ValueError(f"Unknown --hopper-tier {requested!r}; choose from {HOPPER_TIERS}")
        return req

    q = (quant_mode or "auto").strip().lower()
    ws = 1 if single_gpu else max(1, int(world_size))
    if ws == 1:
        return "extreme_1g"
    if ws == 2:
        return "w4_2g"
    if ws == 4:
        return "w4_2g" if q in ("w4", "w4a16", "nvfp4") else "fp8_4g"
    if q == "bf16":
        return "bf16_8g"
    if q in ("w4", "w4a16", "nvfp4"):
        return "w4_2g"
    return "fp8_8g"


def _env_int(name: str, default: int) -> int:
    val = os.environ.get(name, "").strip()
    return int(val) if val else default


def _env_bool(name: str, default: bool) -> bool:
    val = os.environ.get(name, "").strip().lower()
    if not val:
        return default
    return val in ("1", "true", "yes", "on")


def get_quant_policy() -> dict:
    tier = os.environ.get("MAGI2_LOWGPU_TIER", DEFAULT_TIER).strip().lower()
    if tier == "bf16_8g":
        # 8xH200 Pure BF16 Golden Reference (~113.3 GiB static; with Chunked MoE fits 15s & 30s < 130 GiB!)
        base = {
            "tier": "bf16_8g",
            "moe_quant": "bf16",
            "w4_group_size": 128,
            "fp8_boundary_moe_each_side": 0,
            "dense_fp8_non_mm": False,
            "zero_shard_dense": True,
            "offload_vae": True,
            "max_hbm_moe_layers": 36,
        }
    elif tier == "fp8_8g":
        # 8xH200 Accelerated FP8 Long-Video Tier (~61.5 GiB/GPU static, leaving ~73 GiB free HBM for 679k+ tokens!)
        base = {
            "tier": "fp8_8g",
            "moe_quant": "fp8",
            "w4_group_size": 128,
            "fp8_boundary_moe_each_side": 0,
            "dense_fp8_non_mm": False,
            "zero_shard_dense": True,
            "offload_vae": True,
            "max_hbm_moe_layers": 999,
        }
    elif tier == "fp8_4g":
        # 4xH200 FP8 High-Fidelity Tier (2.9410x RBA Champion; supports optional max_hbm_moe_layers < 36 for 679k 30s!)
        base = {
            "tier": "fp8_4g",
            "moe_quant": "fp8",
            "w4_group_size": 128,
            "fp8_boundary_moe_each_side": 0,
            "dense_fp8_non_mm": False,
            "zero_shard_dense": True,
            "offload_vae": True,
            "max_hbm_moe_layers": 36,
        }
    elif tier == "w4_2g":
        # 2xH200 Group-64 Zero-Bias W4A16 CUTLASS grouped_mm Champion (1.0265x RBA Champion; tunable max_hbm_moe_layers)
        base = {
            "tier": "w4_2g",
            "moe_quant": "w4",
            "w4_group_size": 64,
            "fp8_boundary_moe_each_side": 0,
            "dense_fp8_non_mm": False,
            "zero_shard_dense": True,
            "offload_vae": True,
            "max_hbm_moe_layers": 26,
        }
    elif tier == "extreme_1g":
        # 1xH200 Long-Video Single-Card Tier: pure BF16 Dense/Attn + Group-64 Zero-Bias W4A16 MoE layers
        # streamed via 2-slot async prefetch (85.1 GiB on 720p 15s, 104.1 GiB zero-OOM on 720p 30s)
        base = {
            "tier": "extreme_1g",
            "moe_quant": "w4",
            "w4_group_size": 64,
            "fp8_boundary_moe_each_side": 0,
            "dense_fp8_non_mm": False,
            "zero_shard_dense": False,
            "offload_vae": True,
            "max_hbm_moe_layers": 0,
        }
    else:
        base = {
            "tier": "bf16",
            "moe_quant": "bf16",
            "w4_group_size": 128,
            "fp8_boundary_moe_each_side": 0,
            "dense_fp8_non_mm": False,
            "zero_shard_dense": False,
            "offload_vae": False,
            "max_hbm_moe_layers": 999,
        }

    base["w4_group_size"] = _env_int("MAGI2_W4_GROUP_SIZE", base["w4_group_size"])
    base["fp8_boundary_moe_each_side"] = _env_int(
        "MAGI2_FP8_BOUNDARY_MOE_EACH_SIDE", base["fp8_boundary_moe_each_side"]
    )
    base["dense_fp8_non_mm"] = _env_bool("MAGI2_DENSE_FP8_NON_MM", base["dense_fp8_non_mm"])
    base["zero_shard_dense"] = _env_bool("MAGI2_ZERO_SHARD_DENSE", base["zero_shard_dense"])
    base["offload_vae"] = _env_bool("MAGI2_OFFLOAD_VAE", base["offload_vae"])
    base["max_hbm_moe_layers"] = _env_int("MAGI2_MAX_HBM_MOE_LAYERS", base["max_hbm_moe_layers"])
    return base
