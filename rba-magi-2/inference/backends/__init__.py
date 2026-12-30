"""Unified Kernel & Runtime Backend Selector for RBA-MAGI-2 (`--kernel-backend {auto,b300,pro6000,hopper,upstream}`).

Hardware & Mode Matrix:
  - `b300`    (`SM100/SM103`, NVIDIA Blackwell B200 / B300):
      Activates `rba_magi2.install(preset)` (`stack9` default) + optional `magi_cache` step reuse + `magi_sparse`.
  - `pro6000` (`SM120`, NVIDIA RTX PRO 6000 Blackwell 96 GiB):
      * 8-GPU (`world_size == 8`): Native SM120 NVFP4 (`DAGroup-PKU/RBA-MAGI-2-NVFP4`) / FP8 Tensor Core kernels +
        fused `Attention`/20-step `Sinkhorn` + zero-sync `MultiHeadMoE` + dual-stream communication overlap.
      * 1-GPU (`world_size == 1` or `--single-gpu`): `SingleCardPro6000Pipeline` with two explicit DRAM modes:
          - `--dram-mode in_memory`: zero-NVMe full in-memory Pinned DRAM mode;
          - `--dram-mode nvme_64g` : 64 GiB Host DRAM + direct NVMe `safetensors` streaming mode.
  - `hopper`  (`SM90`, NVIDIA H100 / H200):
      8x / 4x / 2x / 1x H200 quantized & long-video (15s / 30s) engine (`bf16_8g`, `fp8_8g`, `fp8_4g`, `w4_2g`,
      `extreme_1g`) with exact 32k token-chunked MoE/MLP, 32k direct-permuted Pre/PostAdapter, in-place 32k
      query-chunked cuDNN-9 SDPA, and O(1)-VRAM streaming TurboVAED (`bf16_native` keeps the legacy 8-GPU BF16 path).
  - `upstream`:
      Unmodified reference PyTorch execution.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from typing import Any, Optional

import torch

from inference.common.magi2_config import Magi2Config
from inference.infra import parallel
from inference.pipeline.pipeline import (
    ASPECT_RATIOS,
    FRAME_RATES,
    SIZES,
    Magi2Pipeline,
    Request,
    denoise,
    latent_lengths,
    sample_noise,
    save_video,
    tail_frames,
)
from inference.pipeline.data_proxy import References, Sequence
from inference.utils import print_mem_info_rank_0, print_rank_0


KERNEL_BACKENDS = ("auto", "b300", "pro6000", "hopper", "upstream")
DRAM_MODES = ("auto", "in_memory", "nvme_64g")
QUANT_MODES = ("auto", "nvfp4", "fp8", "w4", "w4a16", "bf16")
HOPPER_TIERS = ("auto", "bf16_native", "bf16_8g", "fp8_8g", "fp8_4g", "w4_2g", "extreme_1g")
SPARSE_MODES = ("auto", "protect", "late384", "last2", "off")
FA4_REBALANCE_MODES = ("v5", "v4", "off")

# Searched & AGY-optimized B300 (SM103) fast inference configuration:
#   - Default (`agy_hybrid` / `s8` / `fast`): AGY-Hybrid-ShardedKV (Stage 6 5/5 locked champion:
#       skip {5,6,8,9,10,12,13,14}, front=0, back=0 -> 320 video blocks, 1/8 sharded BF16 Video KV
#       saving 29.1-30.1 GiB/GPU VRAM, zero cache-dit dep via log-SNR LambdaVideoResidual(v=0.80, max_ratio=2.0, fb=0.70))
#   - Default SM103 T2V overlay: stable Protect, 104 calls over five full steps.
#   - Bit-exact FA4 load balancing: AGY v5 (closed-loop 3-step rate feedback + receiver in-place Q projection)
#     or AGY v4 (open-loop water-filling), strictly bit-exact (max_abs=0.0).
#   - Legacy / alternate cache & sparse options: `agy_hybrid_v070` (conservative cap), `agy_hybrid_f1b1` (336b),
#     `s8_legacy` (replicated Cache-DiT front=2/back=2), `late384`, `last2`.
B300_AGY_HYBRID_KWARGS: dict[str, Any] = {
    "skip": (5, 6, 8, 9, 10, 12, 13, 14),
    "front": 0,
    "back": 0,
    "video_coeff": 0.80,
    "max_ratio": 2.0,
    "feedback": 0.70,
    "video_shift": 7.0,
}
B300_AGY_HYBRID_PRESETS: dict[str, dict[str, Any]] = {
    "agy_hybrid": B300_AGY_HYBRID_KWARGS,
    "s8": B300_AGY_HYBRID_KWARGS,
    "fast": B300_AGY_HYBRID_KWARGS,
    "agy_hybrid_v080": B300_AGY_HYBRID_KWARGS,
    "agy_hybrid_v070": {
        "skip": (5, 6, 8, 9, 10, 12, 13, 14),
        "front": 0,
        "back": 0,
        "video_coeff": 0.70,
        "max_ratio": 1.5,
        "feedback": 0.50,
        "video_shift": 7.0,
    },
    "agy_hybrid_f1b1": {
        "skip": (5, 6, 8, 9, 10, 12, 13, 14),
        "front": 1,
        "back": 1,
        "video_coeff": 0.80,
        "max_ratio": 2.0,
        "feedback": 0.70,
        "video_shift": 7.0,
    },
}
B300_S8_CACHE_KWARGS: dict[str, Any] = {
    "skip": (5, 6, 8, 9, 10, 12, 13, 14),
    "front": 2,
    "back": 2,
    "order": 1,
    "gain": 0.65,
    "feedback": 0.7,
}
B300_SPARSE_SPECS: dict[str, tuple[int, int, int, int]] = {
    "late384": (15, 384, 1, 1),
    "last2": (11, 384, 1, 1),
}


@dataclass
class BackendOptions:
    kernel_backend: str = "auto"
    dram_mode: str = "auto"
    quant_mode: str = "auto"
    sparse_mode: str = "auto"
    b300_preset: str = "stack9"
    b300_step_cache: str = "agy_hybrid"
    b300_fa4_rebalance: str = "v5"
    hopper_tier: str = "auto"
    nvfp4_model_path: Optional[str] = None
    nvme_cache_dir: Optional[str] = None
    resident_moe_layers: Optional[int] = None
    single_gpu: bool = False


def resolve_kernel_backend(requested: str = "auto", device: Optional[torch.device] = None) -> str:
    req = (requested or os.environ.get("MAGI2_KERNEL_BACKEND") or os.environ.get("MAGI2_BACKEND") or "auto").strip().lower()
    if req in ("pro6000_ram", "pro6000_nvme", "sm120"):
        return "pro6000"
    if req in ("sm100", "sm103", "b200"):
        return "b300"
    if req in ("sm90",):
        return "hopper"
    if req != "auto":
        if req not in KERNEL_BACKENDS:
            raise ValueError(f"Unknown --kernel-backend {requested!r}; choose from {KERNEL_BACKENDS}")
        return req

    if not torch.cuda.is_available():
        return "upstream"
    major, _ = torch.cuda.get_device_capability(device)
    if major == 12:
        return "pro6000"
    if major == 10:
        return "b300"
    if major == 9:
        return "hopper"
    return "upstream"


class B300AcceleratedPipeline(Magi2Pipeline):
    """8x B300 (`SM100/SM103`) pipeline wrapping `rba_magi2.install(preset)` + AGY-Hybrid-ShardedKV + Protect104 + AGY FA4 Rebalance."""

    def __init__(self, config: Magi2Config, device: torch.device, opts: BackendOptions) -> None:
        super().__init__(config, device)
        import rba_magi2
        rba_magi2.install(opts.b300_preset)
        self._b300_opts = opts
        self._b300_long = None
        print_rank_0(
            f"[b300] Installed rba_magi2 preset={opts.b300_preset!r} "
            f"(step_cache={opts.b300_step_cache!r}, sparse={opts.sparse_mode!r}, "
            f"fa4_rebalance={opts.b300_fa4_rebalance!r})"
        )

    def _get_exchange(self):
        impl = getattr(self, "_b300_long", None)
        if impl is not None and getattr(impl, "buffer", None) is not None:
            return impl.buffer
        from rba_magi2.kernels import neon_shared
        return neon_shared._arena

    def _make_fa4_rebalancer(self, dev: torch.device):
        mode = (getattr(self._b300_opts, "b300_fa4_rebalance", "v5") or "v5").strip().lower()
        if mode not in FA4_REBALANCE_MODES:
            raise ValueError(f"Unsupported --b300-fa4-rebalance {mode!r}; choose from {FA4_REBALANCE_MODES}")
        if (
            mode == "off"
            or self._b300_opts.b300_preset != "stack9"
            or parallel.world_size() != 8
            or not torch.distributed.is_initialized()
            or dev.type != "cuda"
            or torch.cuda.get_device_capability(dev) != (10, 3)
        ):
            return None
        if mode == "v5":
            from rba_magi2.kernels.attn_fa4_rebalance_v5 import FA4RebalancerV5
            return FA4RebalancerV5(self._get_exchange)
        from rba_magi2.kernels.attn_fa4_rebalance_v4 import FA4RebalancerV4
        return FA4RebalancerV4(self._get_exchange)

    def _generate_dense(self, request: Request):
        rebal = self._make_fa4_rebalancer(self.device)
        can_long_neon = (
            self._b300_opts.b300_preset == "stack9"
            and parallel.world_size() == 8
            and torch.distributed.is_initialized()
            and self.device.type == "cuda"
            and torch.cuda.get_device_capability(self.device) == (10, 3)
        )
        if not can_long_neon and rebal is None:
            return super().generate(request)

        # Wrap dense denoise with long-sequence Neon MoE (_neon, with LongBuffer pre-allocated
        # when FA4 rebalancing is enabled) + bit-exact AGY v4/v5 FA4 load balancing.
        from contextlib import ExitStack
        from magi_sparse.protect import _neon
        from rba_magi2.kernels.attnopt import use_fa4_rebalancer
        import inference.pipeline.pipeline as pipe_mod

        orig_denoise = pipe_mod.denoise

        def _wrapped_denoise(model, seq, *args, **kwargs):
            with ExitStack() as stack:
                if can_long_neon:
                    stack.enter_context(_neon(self, seq, prealloc_buffer=(rebal is not None)))
                if rebal is not None:
                    stack.enter_context(use_fa4_rebalancer(rebal))
                return orig_denoise(model, seq, *args, **kwargs)

        pipe_mod.denoise = _wrapped_denoise
        try:
            return super().generate(request)
        finally:
            pipe_mod.denoise = orig_denoise

    @torch.no_grad()
    def generate(self, request: Request):
        cache_mode = (self._b300_opts.b300_step_cache or "agy_hybrid").strip().lower()
        sparse_mode = (self._b300_opts.sparse_mode or "auto").strip().lower()
        use_hybrid_cache = cache_mode in B300_AGY_HYBRID_PRESETS
        use_legacy_s8_cache = cache_mode == "s8_legacy"
        use_s8_cache = use_hybrid_cache or use_legacy_s8_cache
        use_legacy_cache = cache_mode in ("one", "two", "three", "five")
        if sparse_mode not in SPARSE_MODES:
            raise ValueError(f"Unsupported sparse mode {sparse_mode!r}")
        if sparse_mode == "protect" and not use_s8_cache:
            raise ValueError("Protect requires --b300-step-cache agy_hybrid (or s8 / s8_legacy)")

        if sparse_mode == "protect" and (request.image is not None or request.reference_groups):
            raise ValueError("Protect requires T2V without references")
        if use_s8_cache and self.ec.num_inference_steps != 16:
            if sparse_mode == "protect":
                raise ValueError("S8 + Protect requires 16 steps")
            print_rank_0("[b300] Falling back to dense for a non-16-step request")
            return self._generate_dense(request)
        if (not use_s8_cache and not use_legacy_cache) or request.image is not None or bool(request.reference_groups):
            if (use_s8_cache or use_legacy_cache) and (request.image is not None or bool(request.reference_groups)):
                print_rank_0("[b300] Falling back to dense stack9 for I2V/R2V request (step cache + sparse overlay is T2V-only).")
            return self._generate_dense(request)

        if request.resolution not in SIZES:
            raise ValueError(f"resolution {request.resolution!r} not in {list(SIZES)}")
        if request.aspect_ratio not in ASPECT_RATIOS:
            raise ValueError(f"aspect ratio {request.aspect_ratio!r} not in {list(ASPECT_RATIOS)}")
        if request.fps not in FRAME_RATES:
            raise ValueError(f"fps {request.fps!r} not in {list(FRAME_RATES)}")

        dev, ec = self.device, self.ec
        width, height = SIZES[request.resolution][request.aspect_ratio]
        T, A = latent_lengths(request.seconds, request.fps, ec.vae_stride[0])
        is_collective_io = hasattr(self, "_decode_video_turbo")
        if getattr(self, "peer_weights", None) is not None:
            self.peer_weights.restore()
        if is_collective_io:
            cond = self._encode_conditions(request, width, height)
            cond = parallel.broadcast_object(cond if parallel.is_main() else None)
        else:
            cond = self._encode_conditions(request, width, height) if parallel.is_main() else None
            cond = parallel.broadcast_object(cond)

        grid = (T, height // ec.vae_stride[1], width // ec.vae_stride[2])
        refs = References(
            audios=[t.to(dev) for t in cond["ref_audios"]],
            images=[t.to(dev) for t in cond["ref_images"]],
            videos=[t.to(dev) for t in cond["ref_videos"]],
            audio_parents=cond["audio_parents"],
        )
        seq = Sequence(
            ec.data_proxy_config,
            grid=grid,
            fps=request.fps,
            stride=ec.vae_stride[0],
            audio_len=A,
            text=cond["text"].to(dev),
            refs=refs,
            device=dev,
        )

        import magi_cache

        video_noise = sample_noise((1, ec.z_dim, *grid), seed=request.seed, stream="base_video", device=dev)[0]
        audio_noise = sample_noise((1, A, 64), seed=request.seed, stream="base_audio", device=dev)[0]

        if use_s8_cache:
            from magi_sparse.protect import resolve_mode, s8_scope
            resolved = resolve_mode(
                sparse_mode, seq, request.fps, ec.num_inference_steps,
                self._b300_opts.b300_preset, parallel.world_size(),
                torch.cuda.get_device_capability(dev),
            )
            if sparse_mode == "auto" and resolved != "protect":
                print_rank_0(f"[b300] Protect unavailable for this request, using {cache_mode} + {resolved}")
            sparse_spec = B300_SPARSE_SPECS.get(resolved)
            if use_hybrid_cache:
                from magi_cache.sharded_hybrid import HybridPlan
                preset_kw = dict(B300_AGY_HYBRID_PRESETS[cache_mode])
                preset_kw["video_shift"] = float(ec.shift)
                plan = HybridPlan(**preset_kw)
            else:
                from magi_cache.dit import Plan
                plan = Plan(**B300_S8_CACHE_KWARGS)
            rebal = self._make_fa4_rebalancer(dev) if use_hybrid_cache else None
            cache_stats: dict[str, Any] = {}
            with s8_scope(self, seq, plan, cache_stats, resolved, sparse_spec, fa4_rebalancer=rebal) as sparse_stats:
                video, audio = denoise(
                    self.model,
                    seq,
                    video=video_noise,
                    audio=audio_noise,
                    first_frame=None,
                    steps=ec.num_inference_steps,
                    video_shift=ec.shift,
                    audio_shift=ec.audio_shift,
                )
            kv_info = f" kv_cache_gib={cache_stats['peak_kv_gib']}" if "peak_kv_gib" in cache_stats else ""
            print_rank_0(
                f"[b300] {cache_mode} + sparse ({resolved}) done: "
                f"cache_hits={len(cache_stats.get('cache_dit_hits', []))},{kv_info} "
                f"sparse_calls={sparse_stats.get('sparse_calls', 0)} "
                f"schedule_visits={sparse_stats.get('visits', 0)} video_tokens={seq.V} valid={seq.valid} "
                f"neon_long_calls={sparse_stats.get('neon_long_calls', 0)} "
                f"fa4_rebalance={self._b300_opts.b300_fa4_rebalance if rebal is not None else 'off'}"
            )
        else:
            with magi_cache.forward_for(self.model, seq, ec.num_inference_steps, schedule=cache_mode) as fwd:
                video, audio = denoise(
                    fwd,
                    seq,
                    video=video_noise,
                    audio=audio_noise,
                    first_frame=None,
                    steps=ec.num_inference_steps,
                    video_shift=ec.shift,
                    audio_shift=ec.audio_shift,
                )
        del seq
        print_mem_info_rank_0("[magi2] denoising done")
        if is_collective_io:
            frames = self._decode_video(video, tail_frames(request.fps))
            waveform = self._decode_audio(audio) if parallel.is_main() else None
            parallel.barrier()
            return (frames, waveform) if parallel.is_main() else None
        if not parallel.is_main():
            return None
        return self._decode_video(video, tail_frames(request.fps)), self._decode_audio(audio)


class Pro6000MultiGPUPipeline(Magi2Pipeline):
    """8x RTX PRO 6000 (`SM120`, 96 GiB) zero-offload NVFP4 / FP8 distributed pipeline.

    Uses a 3-phase Encode -> Denoise -> Decode lifecycle so Qwen3.5-27B (~54 GiB) never co-resides
    in 96 GiB VRAM with the 40-layer 482B NVFP4/FP8 transformer (~52-60 GiB/GPU).
    """

    def __init__(self, config: Magi2Config, device: torch.device, opts: BackendOptions) -> None:
        ec = config.evaluation_config
        self.config, self.ec, self.device = config, ec, device
        self._opts = opts
        self._eff_quant = "nvfp4" if (opts.quant_mode or "auto").strip().lower() in ("auto", "") else opts.quant_mode
        self.model = None
        self.text_encoder = None
        self.vae = None
        self.turbo_vae = None
        self.audio_vae = None
        self.peer_weights = None
        print_rank_0(
            f"[pro6000-8gpu] Ready (quant={self._eff_quant!r}, 3-phase 96 GiB VRAM-safe lifecycle)"
        )

    def _run_three_phase(
        self,
        items: list[tuple[Request, Optional[str]]],
    ) -> list[Optional[tuple[Any, Any]]]:
        import gc
        from inference.model.ear_vae import AudioVAE
        from inference.model.text_encoder import JointTextEncoder
        from inference.model.turbo_vaed import get_turbo_vaed
        from inference.model.vae2_2 import get_vae2_2
        from .pro6000 import (
            load_pro6000_8gpu_model,
            resolve_audio_latent_stats_path,
            resolve_nvfp4_checkpoint_dir,
        )

        if not items:
            return []

        dev, ec = self.device, self.ec
        for req, _ in items:
            if req.resolution not in SIZES:
                raise ValueError(f"resolution {req.resolution!r} not in {list(SIZES)}")
            if req.aspect_ratio not in ASPECT_RATIOS:
                raise ValueError(f"aspect ratio {req.aspect_ratio!r} not in {list(ASPECT_RATIOS)}")
            if req.fps not in FRAME_RATES:
                raise ValueError(f"fps {req.fps!r} not in {list(FRAME_RATES)}")

        # Ensure NVFP4 checkpoint (including audio_latent_stats.safetensors) is present locally first.
        if self._eff_quant == "nvfp4":
            resolve_nvfp4_checkpoint_dir(ec.model_path, self._opts.nvfp4_model_path, auto_download=True)
        audio_stats = resolve_audio_latent_stats_path(ec, self._opts.nvfp4_model_path)

        # Phase 1: Isolated Rank-0 Qwen3.5-27B (+ media VAEs if I2V/R2V) encoding -> broadcast -> free
        print_rank_0(f"[pro6000-8gpu] Phase 1/3: Encoding {len(items)} request(s) on rank 0 (Qwen3.5-27B)...")
        encoded_batch: list[tuple[Request, Optional[str], dict[str, Any], int, int]] = []
        if parallel.is_main():
            self.text_encoder = JointTextEncoder(ec.txt_model_path, dev, offload=False)
            need_media = any(req.image is not None or bool(req.reference_groups) for req, _ in items)
            self.vae = get_vae2_2(ec.vae_model_path, dev, weight_dtype=torch.float32) if need_media else None
            self.audio_vae = AudioVAE(ec.audio_vae_model_path, audio_stats, dev) if need_media else None
            conds = []
            for req, _ in items:
                w, h = SIZES[req.resolution][req.aspect_ratio]
                conds.append((self._encode_conditions(req, w, h), w, h))
            self.text_encoder = None
            self.vae = None
            self.audio_vae = None
            gc.collect()
            if dev.type == "cuda":
                torch.cuda.empty_cache()
        else:
            conds = None

        conds = parallel.broadcast_object(conds)
        for (req, out_p), (cond, w, h) in zip(items, conds):
            encoded_batch.append((req, out_p, cond, w, h))
        parallel.barrier()

        # Phase 2: Load 40L 482B NVFP4/FP8 transformer across 8x PRO 6000 & denoise all requests
        print_rank_0(f"[pro6000-8gpu] Phase 2/3: Loading 40L 482B transformer (quant={self._eff_quant!r}) & denoising...")
        self.model = load_pro6000_8gpu_model(
            self.config.arch_config,
            ec.model_path,
            dev,
            quant_mode=self._eff_quant,
            nvfp4_model_path=self._opts.nvfp4_model_path,
        )
        print_mem_info_rank_0("[pro6000-8gpu] transformer loaded")

        denoised: list[tuple[Request, Optional[str], Optional[torch.Tensor], Optional[torch.Tensor]]] = []
        try:
            for req, out_p, cond, w, h in encoded_batch:
                T, A = latent_lengths(req.seconds, req.fps, ec.vae_stride[0])
                grid = (T, h // ec.vae_stride[1], w // ec.vae_stride[2])
                refs = References(
                    audios=[t.to(dev) for t in cond["ref_audios"]],
                    images=[t.to(dev) for t in cond["ref_images"]],
                    videos=[t.to(dev) for t in cond["ref_videos"]],
                    audio_parents=cond["audio_parents"],
                )
                seq = Sequence(
                    ec.data_proxy_config,
                    grid=grid,
                    fps=req.fps,
                    stride=ec.vae_stride[0],
                    audio_len=A,
                    text=cond["text"].to(dev),
                    refs=refs,
                    device=dev,
                )
                print_rank_0(
                    f"[pro6000-8gpu] {w}x{h} @ {req.fps:g} fps, {T} video / {A} audio latents, {seq.valid} tokens, seed {req.seed}"
                )
                video, audio = denoise(
                    self.model,
                    seq,
                    video=sample_noise((1, ec.z_dim, *grid), seed=req.seed, stream="base_video", device=dev)[0],
                    audio=sample_noise((1, A, 64), seed=req.seed, stream="base_audio", device=dev)[0],
                    first_frame=None if cond["first_frame"] is None else cond["first_frame"].to(dev),
                    steps=ec.num_inference_steps,
                    video_shift=ec.shift,
                    audio_shift=ec.audio_shift,
                )
                del seq
                denoised.append((req, out_p, video.cpu() if parallel.is_main() else None, audio.cpu() if parallel.is_main() else None))
                del video, audio
            print_mem_info_rank_0("[pro6000-8gpu] denoising done")
        finally:
            self.model = None
            gc.collect()
            if dev.type == "cuda":
                torch.cuda.empty_cache()
        parallel.barrier()

        # Phase 3: Rank-0 TurboVAED / Wan2.2_VAE + EAR_VAE decode & save MP4
        print_rank_0(f"[pro6000-8gpu] Phase 3/3: Decoding {len(denoised)} clip(s) on rank 0...")
        results: list[Optional[tuple[Any, Any]]] = []
        if parallel.is_main():
            self.turbo_vae = get_turbo_vaed(ec.turbo_vae_model_path, dev, torch.bfloat16) if ec.video_decoder == "turbo" else None
            self.vae = None if ec.video_decoder == "turbo" else get_vae2_2(ec.vae_model_path, dev, weight_dtype=torch.float32)
            self.audio_vae = AudioVAE(ec.audio_vae_model_path, audio_stats, dev)
            try:
                for req, out_p, v_lat, a_lat in denoised:
                    assert v_lat is not None and a_lat is not None
                    frames = self._decode_video(v_lat.to(dev), tail_frames(req.fps))
                    waveform = self._decode_audio(a_lat.to(dev))
                    if out_p is not None:
                        save_video(out_p, frames, req.fps, waveform, self.audio_vae.sample_rate)
                        print_rank_0(f"[magi2] saved {out_p}")
                    results.append((frames, waveform))
            finally:
                self.turbo_vae = None
                self.vae = None
                self.audio_vae = None
                gc.collect()
                if dev.type == "cuda":
                    torch.cuda.empty_cache()
        else:
            results = [None] * len(denoised)
        parallel.barrier()
        return results

    def run_batch(self, items: list[tuple[Request, str]]) -> None:
        self._run_three_phase([(req, out_p) for req, out_p in items])

    @torch.no_grad()
    def generate(self, request: Request):
        return self._run_three_phase([(request, None)])[0]

    def run(self, request: Request, output_path: str) -> None:
        self._run_three_phase([(request, output_path)])


def build_pipeline(config: Magi2Config, device: torch.device, opts: BackendOptions):
    """Instantiate the appropriate MAGI-2 pipeline for `--kernel-backend` and `--dram-mode`."""
    backend = resolve_kernel_backend(opts.kernel_backend, device)
    ws = parallel.world_size()
    print_rank_0(
        f"[rba-RBA-MAGI-2] Selected kernel_backend={backend!r} "
        f"(world_size={ws}, dram_mode={opts.dram_mode!r}, quant={opts.quant_mode!r}, sparse={opts.sparse_mode!r})"
    )

    if backend == "pro6000":
        from .pro6000 import SingleCardPro6000Pipeline
        if ws == 1 or opts.single_gpu:
            return SingleCardPro6000Pipeline(
                config,
                device,
                dram_mode=opts.dram_mode,
                nvfp4_model_path=opts.nvfp4_model_path,
                nvme_cache_dir=opts.nvme_cache_dir,
                resident=opts.resident_moe_layers,
            )
        return Pro6000MultiGPUPipeline(config, device, opts)

    if backend == "b300":
        return B300AcceleratedPipeline(config, device, opts)

    if backend == "hopper":
        from .hopper import HopperLowGPUPipeline, resolve_hopper_tier

        tier = resolve_hopper_tier(
            opts.hopper_tier,
            world_size=ws,
            quant_mode=opts.quant_mode,
            single_gpu=opts.single_gpu,
        )
        if tier == "bf16_native":
            return Magi2Pipeline(config, device)
        return HopperLowGPUPipeline(
            config,
            device,
            tier=tier,
            quant_mode=opts.quant_mode,
            single_gpu=opts.single_gpu,
        )

    if backend == "upstream":
        os.environ["MAGI2_FAST_BF16"] = "0"
    return Magi2Pipeline(config, device)
