# Copyright (c) 2026 SandAI. All Rights Reserved.
#
# Use of this source code is governed by the license in the LICENSE file at the root of this repository.

"""Streaming On-The-Fly Quantized & ZeRO-Sharded Checkpoint Loader for MAGI-2 (Full 40-Layer & 20-Layer).

Never materializes full BF16 MoE or replicated Dense weights in GPU HBM:
  - Strips meta `W_gate_up` / `W_down` and sharded/FP8 `GroupedLinear` params before `model.to_empty(device)`
  - Streams each MoE tensor from safetensors in 512-expert slices (~2.0 GiB transient buffer)
  - Supports Pure BF16 (`bf16_8g`), Group-128 FP8 (`fp8_4g`), and Asymmetric L2-Optimal Group-64/128 W4 (`w4_2g`, `extreme_1g`)
  - Evenly interleaves HBM-resident and Pinned-CPU offloaded MoE layers (`max_hbm_moe_layers < num_moe_layers`)
    so PCIe Gen5 DMA overlaps across Dense MM, Attention, and intervening HBM MoE compute.
"""

from __future__ import annotations

import json
import os
from collections import defaultdict

import torch
from safetensors import safe_open

from inference.common.magi2_config import ModelConfig
from inference.infra import parallel
from inference.backends.hopper.quant_config import get_quant_policy
from inference.backends.hopper.magi2 import (
    BF16AsyncPrefetchPool,
    FP8AsyncPrefetchPool,
    GroupedLinear,
    Magi2Transformer,
    MoELayer,
    MultiHeadMoE,
    W4AsyncPrefetchPool,
)
from inference.backends.hopper.triton_moe_quant import (
    FP8_DTYPE,
    quantize_fp8_group128,
    quantize_fp8_per_row,
    quantize_w4_asym,
)
from inference.utils import print_rank_0

INDEX_FILE = "model.safetensors.index.json"
_EXPERT_WEIGHTS = ("W_gate_up", "W_down")
_ROUTER_ROWS = ("router.weight", "router.expert_bias")


def _checkpoint_index(ckpt_dir: str) -> dict[str, str]:
    path = os.path.join(ckpt_dir, INDEX_FILE)
    if not os.path.isfile(path):
        raise FileNotFoundError(f"no {INDEX_FILE} under {ckpt_dir}")
    with open(path) as f:
        weight_map = json.load(f)["weight_map"]
    return {name: os.path.join(ckpt_dir, shard) for name, shard in weight_map.items()}


def _moe_owner(model: Magi2Transformer, name: str) -> tuple[MultiHeadMoE, str] | None:
    prefix, sep, local = name.partition(".moe_mlp.")
    if not sep:
        return None
    return model.get_submodule(prefix + ".moe_mlp"), local


def _layer_idx_of_param(name: str) -> int | None:
    if not name.startswith("block.layers."):
        return None
    parts = name.split(".")
    if len(parts) >= 3 and parts[2].isdigit():
        return int(parts[2])
    return None


def _get_grouped_linear_owner(model: Magi2Transformer, name: str) -> GroupedLinear | None:
    if not name.endswith(".weight") or ".moe_mlp." in name or ".pre_norm." in name or "_norm." in name:
        return None
    mod_name = name[: -len(".weight")]
    try:
        sub = model.get_submodule(mod_name)
    except Exception:
        return None
    return sub if isinstance(sub, GroupedLinear) else None


def _is_quantizable_non_mm_linear(model: Magi2Transformer, config: ModelConfig, name: str) -> GroupedLinear | None:
    """Return GroupedLinear if `name` is a BF16 linear weight inside a non-MM MoE layer (never MM layers, mHC, linear_g, or router-feeding split_linear!)."""
    l_idx = _layer_idx_of_param(name)
    if l_idx is None or l_idx in config.mm_layers:
        return None
    if ".mhc_" in name or ".linear_g." in name or ".split_linear." in name:
        return None
    sub = _get_grouped_linear_owner(model, name)
    if sub is not None and sub.dtype == torch.bfloat16:
        return sub
    return None


def _select_strided_offload_layer_ids(moe_layers_list: list[tuple[int, MultiHeadMoE]], max_hbm_moe: int) -> set[int]:
    """Select evenly interleaved HBM vs offloaded MoE layers so PCIe transfers overlap with HBM layer compute."""
    n_moe = len(moe_layers_list)
    if max_hbm_moe >= n_moe:
        return set()
    if max_hbm_moe <= 0:
        return {l_idx for l_idx, _ in moe_layers_list}
    # Evenly spread `max_hbm_moe` HBM slots across `0 .. n_moe - 1`
    hbm_ords: set[int] = set()
    for i in range(max_hbm_moe):
        cand = int((i * n_moe + (n_moe // (2 * max_hbm_moe))) // max_hbm_moe)
        cand = min(n_moe - 1, max(0, cand))
        while cand in hbm_ords and cand + 1 < n_moe:
            cand += 1
        hbm_ords.add(cand)
    for cand in range(n_moe):
        if len(hbm_ords) >= max_hbm_moe:
            break
        hbm_ords.add(cand)
    return {l_idx for ord_i, (l_idx, _) in enumerate(moe_layers_list) if ord_i not in hbm_ords}


def _load_moe_expert_weight_streaming(
    f,
    name: str,
    moe: MultiHeadMoE,
    local_attr: str,
    quant_mode: str,
    w4_group_size: int,
    device: torch.device,
    offload_to_pinned_cpu: bool = False,
) -> None:
    """Stream `[first*E : last*E]` rows from safetensors in 512-expert slices directly into destination."""
    E = moe.num_experts
    lE = moe.local_heads * E
    first_e = moe.head_start * E
    last_e = min(moe.head_start + moe.local_heads, moe.num_heads) * E
    valid_e = max(0, last_e - first_e)

    if local_attr == "W_gate_up":
        N, K = 2 * moe.d_expert, moe.d_head
    else:
        N, K = moe.d_head, moe.d_expert

    sl = f.get_slice(name)
    step_e = 512  # 512 * 4096 * 512 * 2B = 2.0 GiB max temporary BF16 buffer!

    if quant_mode == "bf16":
        assert offload_to_pinned_cpu, "HBM-resident BF16 loads directly into live parameter"
        pin = torch.cuda.is_available()
        w_dst = torch.empty((lE, N, K), dtype=torch.bfloat16, device="cpu", pin_memory=pin)
        for st in range(0, valid_e, step_e):
            ed = min(valid_e, st + step_e)
            w_dst[st:ed].copy_(sl[first_e + st : first_e + ed])
        if valid_e < lE:
            w_dst[valid_e:].zero_()
        if local_attr == "W_gate_up":
            moe.cpu_w_gu = w_dst
        else:
            moe.cpu_w_dn = w_dst
        moe.quant_mode = "bf16_offload"
        return

    if quant_mode == "fp8":
        out_dev = torch.device("cpu") if offload_to_pinned_cpu else device
        pin = bool(offload_to_pinned_cpu and torch.cuda.is_available())
        q_dst = torch.empty((lE, N, K), dtype=FP8_DTYPE, device=out_dev, pin_memory=pin)
        s_dst = torch.empty((lE, N, K // 128), dtype=torch.float32, device=out_dev, pin_memory=pin)
        for st in range(0, valid_e, step_e):
            ed = min(valid_e, st + step_e)
            chunk_bf16 = sl[first_e + st : first_e + ed].to(device, non_blocking=True)
            qc, sc = quantize_fp8_group128(chunk_bf16, chunk_experts=128)
            q_dst[st:ed].copy_(qc, non_blocking=pin)
            s_dst[st:ed].copy_(sc, non_blocking=pin)
            del chunk_bf16, qc, sc
        if valid_e < lE:
            q_dst[valid_e:].zero_()
            s_dst[valid_e:].fill_(1.0)
        if pin:
            torch.cuda.synchronize(device)
        if offload_to_pinned_cpu:
            if local_attr == "W_gate_up":
                moe.cpu_w_gu_fp8, moe.cpu_s_gu_fp8 = q_dst, s_dst
            else:
                moe.cpu_w_dn_fp8, moe.cpu_s_dn_fp8 = q_dst, s_dst
            moe.quant_mode = "fp8_offload"
        else:
            if local_attr == "W_gate_up":
                moe.w_gu_fp8, moe.s_gu_fp8 = q_dst, s_dst
            else:
                moe.w_dn_fp8, moe.s_dn_fp8 = q_dst, s_dst
            moe.quant_mode = "fp8"
        return

    if quant_mode == "w4":
        out_dev = torch.device("cpu") if offload_to_pinned_cpu else device
        pin = bool(offload_to_pinned_cpu and torch.cuda.is_available())
        q_dst = torch.empty((lE, N, K // 8), dtype=torch.int32, device=out_dev, pin_memory=pin)
        s_dst = torch.empty((lE, N, K // w4_group_size), dtype=torch.float16, device=out_dev, pin_memory=pin)
        z_dst = torch.empty((lE, N, K // w4_group_size), dtype=torch.float16, device=out_dev, pin_memory=pin)
        for st in range(0, valid_e, step_e):
            ed = min(valid_e, st + step_e)
            chunk_bf16 = sl[first_e + st : first_e + ed].to(device, non_blocking=True)
            qc, sc, zc = quantize_w4_asym(
                chunk_bf16, group_size=w4_group_size, chunk_experts=128, out_device=device, pin_output=False
            )
            q_dst[st:ed].copy_(qc, non_blocking=pin)
            s_dst[st:ed].copy_(sc, non_blocking=pin)
            z_dst[st:ed].copy_(zc, non_blocking=pin)
            del chunk_bf16, qc, sc, zc
        if valid_e < lE:
            q_dst[valid_e:].zero_()
            s_dst[valid_e:].zero_()
            z_dst[valid_e:].zero_()
        if pin:
            torch.cuda.synchronize(device)
        if offload_to_pinned_cpu:
            if local_attr == "W_gate_up":
                moe.cpu_q_gu, moe.cpu_s_gu, moe.cpu_z_gu = q_dst, s_dst, z_dst
            else:
                moe.cpu_q_dn, moe.cpu_s_dn, moe.cpu_z_dn = q_dst, s_dst, z_dst
            moe.quant_mode = "w4_offload"
        else:
            if local_attr == "W_gate_up":
                moe.q_gu_w4, moe.s_gu_w4, moe.z_gu_w4 = q_dst, s_dst, z_dst
            else:
                moe.q_dn_w4, moe.s_dn_w4, moe.z_dn_w4 = q_dst, s_dst, z_dst
            moe.quant_mode = "w4"
        return

    raise ValueError(f"Unsupported quant_mode={quant_mode}")


@torch.no_grad()
def load_model(config: ModelConfig, ckpt_dir: str, device: torch.device) -> Magi2Transformer:
    """Build MAGI-2 on `device` and stream-quantize/shard weights shard-by-shard without BF16 OOM spikes."""
    policy = get_quant_policy()
    moe_quant = policy["moe_quant"]
    w4_group_size = int(policy.get("w4_group_size", 128))
    fp8_b_side = int(policy.get("fp8_boundary_moe_each_side", 0))
    dense_fp8_non_mm = bool(policy["dense_fp8_non_mm"])
    zero_shard_dense = bool(policy.get("zero_shard_dense", False)) and (parallel.world_size() > 1)
    max_hbm_moe = int(policy["max_hbm_moe_layers"])
    ws, r = parallel.world_size(), parallel.rank()

    with torch.device("meta"):
        model = Magi2Transformer(config)

    index = _checkpoint_index(ckpt_dir)
    meta_state = model.state_dict()
    missing = sorted(set(meta_state) - set(index))
    if missing:
        raise KeyError(f"{len(missing)} tensors missing from {ckpt_dir}, e.g. {missing[:5]}")

    moe_layers_list: list[tuple[int, MultiHeadMoE]] = []
    for layer in model.block.layers:
        if isinstance(layer.mlp, MoELayer):
            moe_layers_list.append((layer.layer_idx, layer.mlp.moe_mlp))

    fp8_boundary_ids: set[int] = set()
    if moe_quant == "w4" and fp8_b_side > 0 and len(moe_layers_list) >= (2 * fp8_b_side + 4):
        for l_idx, _ in moe_layers_list[:fp8_b_side] + moe_layers_list[-fp8_b_side:]:
            fp8_boundary_ids.add(l_idx)

    w4_moe_candidates = [(l_idx, m) for (l_idx, m) in moe_layers_list if l_idx not in fp8_boundary_ids]
    offload_layer_ids = (
        _select_strided_offload_layer_ids(w4_moe_candidates, max_hbm_moe)
        if moe_quant in ("w4", "bf16", "fp8")
        else set()
    )
    for l_idx, moe in moe_layers_list:
        moe._layer_id = l_idx
        if moe_quant != "bf16" or (l_idx in offload_layer_ids):
            moe.strip_bf16_expert_params()

    # Classify GroupedLinears into FP8 (optional ZeRO-sharded) vs BF16 ZeRO-sharded vs replicated
    fp8_linear_targets: dict[str, tuple[GroupedLinear, bool]] = {}
    sharded_bf16_targets: dict[str, GroupedLinear] = {}

    for name, meta_t in list(meta_state.keys_and_vals() if hasattr(meta_state, "keys_and_vals") else meta_state.items()):
        gl_fp8 = _is_quantizable_non_mm_linear(model, config, name) if dense_fp8_non_mm else None
        if gl_fp8 is not None:
            tot_rows = meta_t.shape[0]
            can_shard = zero_shard_dense and (tot_rows >= 256) and (tot_rows % ws == 0)
            fp8_linear_targets[name] = (gl_fp8, can_shard)
            gl_fp8.strip_param()
            continue

        if zero_shard_dense:
            gl_bf16 = _get_grouped_linear_owner(model, name)
            if gl_bf16 is not None:
                tot_rows = meta_t.shape[0]
                if tot_rows >= 256 and (tot_rows % ws == 0):
                    sharded_bf16_targets[name] = gl_bf16
                    gl_bf16.strip_param()

    model.to_empty(device=device)
    model.reset_buffers()
    live_targets = model.state_dict()

    by_file = defaultdict(list)
    for name in meta_state:
        by_file[index[name]].append(name)

    for path, names in sorted(by_file.items()):
        with safe_open(path, framework="pt") as f:
            for name in names:
                owner = _moe_owner(model, name)
                if owner is not None and owner[1] in _EXPERT_WEIGHTS:
                    moe, local_attr = owner
                    layer_qmode = "fp8" if (moe._layer_id in fp8_boundary_ids) else moe_quant
                    is_off = (moe._layer_id in offload_layer_ids) and (moe._layer_id not in fp8_boundary_ids)
                    if layer_qmode != "bf16" or is_off:
                        _load_moe_expert_weight_streaming(
                            f,
                            name,
                            moe,
                            local_attr,
                            layer_qmode,
                            w4_group_size,
                            device,
                            offload_to_pinned_cpu=is_off,
                        )
                        continue

                if name in fp8_linear_targets:
                    gl, do_shard = fp8_linear_targets[name]
                    sl_lin = f.get_slice(name)
                    if do_shard:
                        tot_r = sl_lin.get_shape()[0]
                        r0, r1 = (r * tot_r) // ws, ((r + 1) * tot_r) // ws
                        t_gpu = sl_lin[r0:r1].to(device, non_blocking=True)
                    else:
                        t_gpu = f.get_tensor(name).to(device, non_blocking=True)
                    wq, wsc = quantize_fp8_per_row(t_gpu)
                    gl.set_fp8_weight(wq, wsc, sharded=do_shard)
                    del t_gpu
                    continue

                if name in sharded_bf16_targets:
                    gl = sharded_bf16_targets[name]
                    sl_lin = f.get_slice(name)
                    tot_r = sl_lin.get_shape()[0]
                    r0, r1 = (r * tot_r) // ws, ((r + 1) * tot_r) // ws
                    w_sh = sl_lin[r0:r1].to(device=device, dtype=gl.dtype, non_blocking=True).contiguous()
                    gl.set_sharded_bf16_weight(w_sh)
                    continue

                target = live_targets[name]
                if owner is not None and (owner[1] in _EXPERT_WEIGHTS or owner[1] in _ROUTER_ROWS):
                    moe, local = owner
                    E = moe.num_experts
                    if local in _ROUTER_ROWS:
                        first, last = 0, moe.num_heads
                    else:
                        first, last = moe.head_start, min(moe.head_start + moe.local_heads, moe.num_heads)
                    tensor = f.get_slice(name)[first * E : max(first, last) * E]
                    if tensor.shape[0] < target.shape[0]:
                        tensor = torch.cat(
                            [tensor, tensor.new_zeros(target.shape[0] - tensor.shape[0], *tensor.shape[1:])]
                        )
                else:
                    tensor = f.get_tensor(name)

                if tensor.shape != target.shape or tensor.dtype != target.dtype:
                    raise ValueError(
                        f"{name}: checkpoint {tuple(tensor.shape)} {tensor.dtype}, model {tuple(target.shape)} {target.dtype}"
                    )
                target.copy_(tensor)

    if offload_layer_ids:
        sample_moe = moe_layers_list[0][1]
        lE = sample_moe.local_heads * sample_moe.num_experts
        if moe_quant == "bf16":
            pool: object = BF16AsyncPrefetchPool(lE, sample_moe.d_expert, sample_moe.d_head, device)
        elif moe_quant == "fp8":
            pool = FP8AsyncPrefetchPool(lE, sample_moe.d_expert, sample_moe.d_head, device)
        else:
            pool = W4AsyncPrefetchPool(lE, sample_moe.d_expert, sample_moe.d_head, w4_group_size, device)
        off_list: list[MultiHeadMoE] = []
        for _, moe in moe_layers_list:
            if moe.quant_mode in ("w4_offload", "bf16_offload", "fp8_offload"):
                moe._prefetch_pool = pool
                moe._prefetch_slot = len(off_list) % 2
                off_list.append(moe)
        model._offloaded_moes = off_list

    torch.cuda.empty_cache()
    print_rank_0(
        f"[magi2-lowgpu] loaded {len(meta_state)} tensors (tier={policy['tier']}, moe={moe_quant}, "
        f"fp8_boundary={len(fp8_boundary_ids)}, w4_gs={w4_group_size}, dense_fp8={dense_fp8_non_mm}, "
        f"zero_shard={zero_shard_dense}, offloaded_moe_layers={len(offload_layer_ids)})"
    )
    return model.eval()
