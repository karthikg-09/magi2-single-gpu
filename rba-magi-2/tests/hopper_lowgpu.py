#!/usr/bin/env python3
"""CPU verification suite for the Hopper (SM90, H200 / H100) low-GPU & long-video backend.

Run with CUDA hidden:
    CUDA_VISIBLE_DEVICES="" PYTHONPATH=. python tests/hopper_lowgpu.py
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import types
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file


def _install_stubs_if_missing() -> None:
    if "flash_attn" not in sys.modules:
        try:
            import flash_attn  # noqa: F401
        except Exception:
            mod = types.ModuleType("flash_attn")
            mod.flash_attn_func = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("stub"))
            sys.modules["flash_attn"] = mod
    if "diffusers" not in sys.modules:
        try:
            import diffusers  # noqa: F401
        except Exception:
            df = types.ModuleType("diffusers")
            cfg_mod = types.ModuleType("diffusers.configuration_utils")

            class ConfigMixin:
                pass

            def register_to_config(fn):
                return fn

            cfg_mod.ConfigMixin = ConfigMixin
            cfg_mod.register_to_config = register_to_config
            models_pkg = types.ModuleType("diffusers.models")
            mu_mod = types.ModuleType("diffusers.models.modeling_utils")

            class ModelMixin(torch.nn.Module):
                pass

            mu_mod.ModelMixin = ModelMixin
            sys.modules["diffusers"] = df
            sys.modules["diffusers.configuration_utils"] = cfg_mod
            sys.modules["diffusers.models"] = models_pkg
            sys.modules["diffusers.models.modeling_utils"] = mu_mod


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    af, bf = a.float().ravel(), b.float().ravel()
    return float(torch.dot(af, bf) / (af.norm() * bf.norm() + 1e-12))


def _cpu_attn_sinks(q, k, v, sinks, valid):
    S, H, D = q.shape
    qf = q[:valid].permute(1, 0, 2).float()
    kf = k[:valid].permute(1, 0, 2).float()
    vf = v[:valid].permute(1, 0, 2).float()
    if kf.shape[0] != H:
        rep = H // kf.shape[0]
        kf = kf.repeat_interleave(rep, dim=0)
        vf = vf.repeat_interleave(rep, dim=0)
    logits = torch.bmm(qf, kf.transpose(1, 2)) * (D**-0.5)
    lse = torch.logsumexp(logits, dim=-1)
    attn = torch.softmax(logits, dim=-1)
    out0 = torch.bmm(attn, vf).permute(1, 0, 2)
    w = torch.sigmoid(lse.T - sinks.float())
    out = (out0 * w[..., None]).to(q.dtype)
    return torch.cat([out, out.new_zeros(S - valid, H, D, dtype=q.dtype)])


def test_tier_resolution() -> None:
    from inference.backends.hopper import resolve_hopper_tier

    os.environ.pop("MAGI2_LOWGPU_TIER", None)
    assert resolve_hopper_tier("auto", world_size=8, quant_mode="auto") == "fp8_8g"
    assert resolve_hopper_tier("auto", world_size=8, quant_mode="bf16") == "bf16_8g"
    assert resolve_hopper_tier("auto", world_size=4, quant_mode="auto") == "fp8_4g"
    assert resolve_hopper_tier("auto", world_size=4, quant_mode="w4") == "w4_2g"
    assert resolve_hopper_tier("auto", world_size=2, quant_mode="auto") == "w4_2g"
    assert resolve_hopper_tier("auto", world_size=1, quant_mode="auto") == "extreme_1g"
    assert resolve_hopper_tier("auto", world_size=8, single_gpu=True) == "extreme_1g"
    assert resolve_hopper_tier("bf16_native", world_size=8) == "bf16_native"
    print("[1/3] Hopper tier resolution OK")


def test_streaming_turbo_vaed() -> None:
    from inference.model.turbo_vaed import TurboVAED

    torch.manual_seed(1229)
    tvae = TurboVAED(
        out_channels=3,
        latent_channels=48,
        decoder_block_out_channels=(16, 32, 32, 32),
        decoder_layers_per_block=(1, 1, 1, 1, 1),
        decoder_spatio_temporal_scaling=(True, True, False, False),
        patch_size=2,
        patch_size_t=1,
        decoder_causal=False,
        first_chunk_size=3,
        step_size=5,
        spatial_compression_ratio=16,
        temporal_compression_ratio=4,
        use_unpatchify=True,
    ).eval()
    z_test = torch.randn(1, 48, 11, 8, 12, dtype=torch.float32)
    with torch.no_grad():
        vid_orig = tvae.decode(z_test)[0]
        chunks = []
        for start in range(0, vid_orig.shape[1], 16):
            c = vid_orig[:, start : start + 16].float().mul(0.5).add(0.5).clamp(0, 1).mul(255)
            chunks.append(c.permute(1, 2, 3, 0).to(torch.uint8).cpu())
        u8_orig = torch.cat(chunks + [chunks[-1][-1:]] * 1).numpy()
        u8_stream = tvae.decode_to_uint8_cpu(z_test, tail=1)
    assert u8_orig.shape == u8_stream.shape, f"Shape mismatch: {u8_orig.shape} != {u8_stream.shape}"
    max_lsb = int(np.max(np.abs(u8_orig.astype(np.int16) - u8_stream.astype(np.int16))))
    assert max_lsb == 0, f"TurboVAED streaming decode differed by {max_lsb} LSB != 0"
    print(f"[2/3] TurboVAED.decode_to_uint8_cpu exact 0-LSB OK (shape={u8_stream.shape})")


def test_hopper_tiers_and_chunked_parity() -> None:
    os.environ["MAGI2_FAST_BF16"] = "0"
    from inference.backends.hopper import checkpoint as h_ckpt
    from inference.backends.hopper import magi2 as h_magi2
    from inference.common.magi2_config import MHCConfig, ModelConfig, MoEConfig
    from inference.model import magi2 as ref_magi2

    ref_magi2.attention_with_sinks = _cpu_attn_sinks
    h_magi2.attention_with_sinks = _cpu_attn_sinks

    cfg = ModelConfig(
        num_layers=8,
        hidden_size=512,
        head_dim=64,
        num_heads_q=8,
        num_heads_kv=8,
        video_in_channels=48,
        audio_in_channels=64,
        text_in_channels=256,
        intermediate_size=1024,
        mm_layers=[0, 7],
        use_multimodal_rope=True,
        mhc_config=MHCConfig(num_stream=4),
        moe_config=MoEConfig(
            num_experts=8,
            top_k=2,
            route_scale=2.5,
            num_heads=4,
            moe_layers=[1, 2, 3, 4, 5, 6],
            expert_intermediate_size=128,
            shared_expert_intermediate_size=128,
            modality_specific_expert_intermediate_size=128,
            split_merge_intermediate_size=512,
        ),
    )
    torch.manual_seed(2026)
    rm = ref_magi2.Magi2Transformer(cfg).eval()
    with torch.no_grad():
        for _, p in rm.named_parameters():
            p.copy_(torch.randn_like(p) * 0.02)
        for n, b in rm.named_buffers():
            if "expert_bias" in n:
                b.zero_()

    L, valid = 56, 52
    modality = torch.tensor(([0, 0, 1, 2] * 14)[:L], dtype=torch.long)
    n_txt = int((modality == 2).sum().item())
    x_in = torch.randn(L, 64)
    text = torch.randn(n_txt, 256, dtype=torch.bfloat16)
    coords = torch.ones(L, 10)
    coords[:, 1:4] = torch.rand(L, 3) * 5.0
    coords[:, 4:10] = 8.0
    tf = torch.randn(L, 64)

    with torch.no_grad():
        y_ref = rm(x_in, text, coords, modality, tf, valid)

    with tempfile.TemporaryDirectory() as td:
        ckpt_dir = Path(td)
        sd = {k: v.contiguous() for k, v in rm.state_dict().items()}
        save_file(sd, str(ckpt_dir / "model-00001-of-00001.safetensors"))
        (ckpt_dir / "model.safetensors.index.json").write_text(
            json.dumps({"metadata": {}, "weight_map": {k: "model-00001-of-00001.safetensors" for k in sd}})
        )

        tier_cases = [
            ("bf16_8g", {"MAGI2_MAX_HBM_MOE_LAYERS": "2", "MAGI2_MOE_MAX_GLOBAL_TOKENS": "13", "MAGI2_ATTN_Q_CHUNK": "15"}, 0.999999, True),
            ("fp8_8g", {"MAGI2_MOE_MAX_GLOBAL_TOKENS": "16", "MAGI2_ATTN_Q_CHUNK": "16"}, 0.99990, False),
            ("fp8_4g", {"MAGI2_MAX_HBM_MOE_LAYERS": "2", "MAGI2_MOE_MAX_GLOBAL_TOKENS": "16"}, 0.99990, False),
            ("w4_2g", {"MAGI2_MAX_HBM_MOE_LAYERS": "2", "MAGI2_MOE_MAX_GLOBAL_TOKENS": "16"}, 0.99960, False),
            ("extreme_1g", {"MAGI2_MAX_HBM_MOE_LAYERS": "0", "MAGI2_MOE_MAX_GLOBAL_TOKENS": "16"}, 0.99960, False),
        ]
        for tier, extra_env, min_cos, check_exact in tier_cases:
            os.environ["MAGI2_LOWGPU_TIER"] = tier
            for ek, ev in extra_env.items():
                os.environ[ek] = ev
            try:
                cm = h_ckpt.load_model(cfg, str(ckpt_dir), torch.device("cpu"))
                with torch.no_grad():
                    y1 = cm(x_in, text, coords, modality, tf, valid)
                    y2 = cm(x_in, text, coords, modality, tf, valid)
                cos1 = _cos(y_ref, y1)
                repeat_diff = float((y1 - y2).abs().max().item())
                max_diff = float((y_ref - y1).abs().max().item())
                assert cos1 >= min_cos, f"{tier} cos={cos1:.6f} < {min_cos}"
                assert repeat_diff == 0.0, f"{tier} repeat_diff={repeat_diff} != 0"
                if check_exact:
                    os.environ["MAGI2_MOE_MAX_GLOBAL_TOKENS"] = "0"
                    os.environ["MAGI2_ATTN_Q_CHUNK"] = "0"
                    with torch.no_grad():
                        y_unchunked = cm(x_in, text, coords, modality, tf, valid)
                    assert float((y1 - y_unchunked).abs().max().item()) == 0.0
                    assert max_diff == 0.0, f"bf16_8g max_diff={max_diff} != 0"
                print(f"    tier={tier:10s} offloaded={len(cm._offloaded_moes)} cos={cos1:.6f} max_diff={max_diff:.6f} OK")
            finally:
                for ek in extra_env:
                    os.environ.pop(ek, None)
                os.environ.pop("MAGI2_LOWGPU_TIER", None)
    print("[3/3] Hopper 5-tier chunked MoE/PreAdapter/PostAdapter parity OK")


def main() -> None:
    _install_stubs_if_missing()
    test_tier_resolution()
    test_streaming_turbo_vaed()
    test_hopper_tiers_and_chunked_parity()
    print("ALL HOPPER LOW-GPU & LONG-VIDEO CPU CHECKS PASSED!")


if __name__ == "__main__":
    main()
