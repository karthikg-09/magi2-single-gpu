#!/usr/bin/env python3
"""Offline Pre-Quantized NVFP4 Checkpoint Exporter (`DAGroup-PKU/RBA-MAGI-2-NVFP4` format).

Converts the 41-shard BF16 `sand-ai/MAGI-2` (`898.81 GiB`) checkpoint into the 37-shard `277.81 GiB`
NVFP4 (`E2M1` + `32x4x4` swizzled `E4M3FN` block-16 scale, `gain = 1024.0`) checkpoint format with
`configs.json`, `config.json`, `quant_config.json`, `model.safetensors.index.json`, and `SHA256SUMS.txt`.

Usage:
    # 8-GPU parallel export (~25s):
    torchrun --nproc_per_node=8 -m inference.backends.pro6000.export_nvfp4 \
        --base-dir ckpt/base --out-dir ckpt/RBA-MAGI-2-NVFP4

    # 1-GPU standalone export (~90s):
    python3 -m inference.backends.pro6000.export_nvfp4 \
        --base-dir ckpt/base --out-dir ckpt/RBA-MAGI-2-NVFP4
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import time
from typing import Any

import torch
import torch.distributed as dist
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file

from .nvfp4_codec import GiB, audit_part_sm120, expand_part_sm120, pack_part_sm120

TOTAL_SHARDS = 37
MOE_LAYER_IDS = list(range(2, 38))


def _sha256_file(path: Path, chunk_bytes: int = 16 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk_bytes)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _export_non_expert_shard(base_dir: Path, out_dir: Path, non_expert_keys: list[tuple[str, str]]) -> dict[str, Any]:
    shard_name = f"model-00001-of-{TOTAL_SHARDS:05d}.safetensors"
    dst = out_dir / shard_name
    by_src: dict[str, list[str]] = {}
    for k, fn in non_expert_keys:
        by_src.setdefault(fn, []).append(k)

    tensors: dict[str, torch.Tensor] = {}
    raw_bytes = 0
    for fn in sorted(by_src.keys()):
        with safe_open(str(base_dir / fn), framework="pt", device="cpu") as sf:
            for k in by_src[fn]:
                t = sf.get_tensor(k)
                raw_bytes += t.numel() * t.element_size()
                tensors[k] = t

    tmp = dst.with_suffix(".safetensors.tmp")
    save_file(tensors, str(tmp), metadata={"format": "pt", "shard_role": "non_experts_bf16"})
    os.replace(tmp, dst)
    del tensors
    return {
        "shard_name": shard_name,
        "size_bytes": dst.stat().st_size,
        "tensor_bytes": raw_bytes,
        "sha256": _sha256_file(dst),
        "keys": [k for k, _ in non_expert_keys],
    }


@torch.no_grad()
def _export_moe_layer_shard(
    layer_idx: int,
    base_dir: Path,
    wmap: dict[str, str],
    out_dir: Path,
    dev: torch.device,
    measure_quality: bool,
) -> dict[str, Any]:
    shard_name = f"model-{layer_idx:05d}-of-{TOTAL_SHARDS:05d}.safetensors"
    dst = out_dir / shard_name
    tensors: dict[str, torch.Tensor] = {}
    tensor_bytes = 0
    quality: dict[str, Any] = {}
    expected_keys: list[str] = []

    for field, exp_shape in (("W_gate_up", [4096, 4096, 512]), ("W_down", [4096, 512, 2048])):
        orig_key = f"block.layers.{layer_idx}.mlp.moe_mlp.{field}"
        with safe_open(str(base_dir / wmap[orig_key]), framework="pt", device="cpu") as sf:
            sl = sf.get_slice(orig_key)
            assert list(sl.get_shape()) == exp_shape
            for part in range(8):
                bf16_slice = sl[512 * part : 512 * (part + 1)].contiguous()
                q_gpu, sc_gpu = pack_part_sm120(bf16_slice, coeff=None, pin=False, device=dev)
                if part == 0 and measure_quality:
                    audit_part_sm120((q_gpu, sc_gpu), dev)
                    deq = expand_part_sm120((q_gpu, sc_gpu), dev)[:32].float()
                    ref = bf16_slice[:32].to(device=dev, dtype=torch.float32)
                    rel_l2 = float(((deq - ref).norm() / ref.norm().clamp(min=1e-12)).item())
                    cos = float(F.cosine_similarity(deq.flatten(), ref.flatten(), dim=0).item())
                    snr_db = float((-20.0 * torch.log10(torch.tensor(max(rel_l2, 1e-12)))).item())
                    quality[field] = {"cosine": round(cos, 6), "rel_l2": round(rel_l2, 6), "snr_db": round(snr_db, 3)}
                    del deq, ref
                q_cpu = q_gpu.cpu().contiguous()
                sc_cpu = sc_gpu.cpu().contiguous()
                del q_gpu, sc_gpu, bf16_slice
                p_base = f"block.layers.{layer_idx}.mlp.moe_mlp.{field}.part_{part}"
                tensors[f"{p_base}.qweight"] = q_cpu
                tensors[f"{p_base}.scales_swizzled"] = sc_cpu
                expected_keys.extend([f"{p_base}.qweight", f"{p_base}.scales_swizzled"])
                tensor_bytes += q_cpu.numel() + sc_cpu.numel()

    assert tensor_bytes == int(6.75 * GiB)
    tmp = dst.with_suffix(".safetensors.tmp")
    save_file(tensors, str(tmp), metadata={"format": "rba_nvfp4_v1", "layer_idx": str(layer_idx), "gain": "1024.0"})
    os.replace(tmp, dst)
    del tensors
    torch.cuda.empty_cache()
    return {
        "shard_name": shard_name,
        "layer_idx": layer_idx,
        "size_bytes": dst.stat().st_size,
        "tensor_bytes": tensor_bytes,
        "sha256": _sha256_file(dst),
        "keys": expected_keys,
        "quality_audit": quality,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Export MAGI-2 BF16 checkpoint to RBA-MAGI-2-NVFP4 (37 shards, 277.81 GiB)")
    ap.add_argument("--base-dir", type=Path, required=True, help="Path to BF16 sand-ai/MAGI-2 checkpoint directory")
    ap.add_argument("--out-dir", type=Path, required=True, help="Destination RBA-MAGI-2-NVFP4 directory")
    args = ap.parse_args()

    ws = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if ws > 1 and not dist.is_initialized():
        dist.init_process_group(backend="nccl")
    torch.cuda.set_device(local_rank)
    dev = torch.device(f"cuda:{local_rank}")

    base_dir = args.base_dir.resolve()
    out_dir = args.out_dir.resolve()
    if rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)
    if ws > 1:
        dist.barrier()

    t0 = time.perf_counter()
    wmap = json.loads((base_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
    moe_orig = {f"block.layers.{l}.mlp.moe_mlp.{f}" for l in MOE_LAYER_IDS for f in ("W_gate_up", "W_down")}
    non_expert_keys = sorted([(k, fn) for k, fn in wmap.items() if k not in moe_orig])

    ne_meta = None
    if rank == 0:
        print(f"[export_nvfp4] Exporting shard 1/37 (784 BF16/FP32 non-expert tensors) -> {out_dir}", flush=True)
        ne_meta = _export_non_expert_shard(base_dir, out_dir, non_expert_keys)
    if ws > 1:
        dist.barrier()

    local_metas = []
    for idx_pos, l_idx in enumerate(MOE_LAYER_IDS):
        if idx_pos % ws != rank:
            continue
        m_info = _export_moe_layer_shard(l_idx, base_dir, wmap, out_dir, dev, measure_quality=(l_idx in (2, 19, 37)))
        local_metas.append(m_info)
        print(f"[export_nvfp4][rank {rank}] Exported layer {l_idx} -> {m_info['shard_name']}", flush=True)

    gathered: list[Any] = [None for _ in range(ws)] if ws > 1 else [local_metas]
    if ws > 1:
        dist.all_gather_object(gathered, local_metas)

    if rank == 0:
        assert ne_meta is not None
        all_moe = sorted([m for sub in gathered for m in sub], key=lambda x: x["layer_idx"])
        weight_map: dict[str, str] = {k: ne_meta["shard_name"] for k in ne_meta["keys"]}
        total_bytes = int(ne_meta["tensor_bytes"])
        sha_lines = [f"{ne_meta['sha256']}  {ne_meta['shard_name']}"]
        q_samples = {}
        for mm in all_moe:
            for k in mm["keys"]:
                weight_map[k] = mm["shard_name"]
            total_bytes += int(mm["tensor_bytes"])
            sha_lines.append(f"{mm['sha256']}  {mm['shard_name']}")
            if mm.get("quality_audit"):
                q_samples[f"layer_{mm['layer_idx']:02d}"] = mm["quality_audit"]

        (out_dir / "model.safetensors.index.json").write_text(
            json.dumps(
                {
                    "metadata": {
                        "total_size": total_bytes,
                        "format": "magi2_nvfp4_v1",
                        "quant_method": "nvfp4",
                        "bits": 4,
                        "group_size": 16,
                        "global_gain": 1024.0,
                    },
                    "weight_map": weight_map,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        (out_dir / "SHA256SUMS.txt").write_text("\n".join(sha_lines) + "\n", encoding="utf-8")

        repo_cfg_p = Path(__file__).resolve().parents[3] / "configs/magi2.json"
        cfg_raw = json.loads(repo_cfg_p.read_text(encoding="utf-8"))
        q_cfg = {
            "quant_method": "nvfp4",
            "format": "nvfp4_e2m1_e4m3fn_swizzled_b16",
            "version": "v1",
            "bits": 4,
            "group_size": 16,
            "global_gain": 1024.0,
            "num_shards": TOTAL_SHARDS,
            "total_tensor_gib": round(total_bytes / GiB, 4),
            "quality_audit_samples": q_samples,
        }
        configs_obj = {
            "model_name": "RBA-MAGI-2-NVFP4",
            "base_model": "sand-ai/MAGI-2",
            "model_type": "magi2",
            "architectures": ["Magi2Transformer"],
            "torch_dtype": "bfloat16",
            "arch_config": cfg_raw["arch_config"],
            "evaluation_config": cfg_raw["evaluation_config"],
            "quantization_config": q_cfg,
        }
        (out_dir / "configs.json").write_text(json.dumps(configs_obj, indent=2) + "\n", encoding="utf-8")
        (out_dir / "config.json").write_text(json.dumps(configs_obj, indent=2) + "\n", encoding="utf-8")
        (out_dir / "quant_config.json").write_text(json.dumps(q_cfg, indent=2) + "\n", encoding="utf-8")
        for aux in ("audio_latent_stats.safetensors", "LICENSE", "NOTICE"):
            if (base_dir / aux).is_file():
                shutil.copy2(base_dir / aux, out_dir / aux)
        print(f"[export_nvfp4] Completed 37-shard export ({total_bytes / GiB:.2f} GiB) in {time.perf_counter() - t0:.1f}s!", flush=True)

    if ws > 1:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
