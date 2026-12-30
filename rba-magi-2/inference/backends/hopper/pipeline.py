# Copyright (c) 2026 SandAI. All Rights Reserved.
#
# Use of this source code is governed by the license in the LICENSE file at the root of this repository.

"""Hopper (SM90, H200 / H100) Low-GPU & Long-Video (15s / 30s) Pipeline.

Supports 8x / 4x / 2x / 1x H200 inference across full 40-layer 482B MAGI-2 with:
  - Tiered quantization (`bf16_8g`, `fp8_8g`, `fp8_4g`, `w4_2g`, `extreme_1g`);
  - Exact 32k token-chunked MoE & MLP, 32k direct-permuted PreAdapter/PostAdapter, and
    in-place 32k query-chunked cuDNN-9 SDPA (zero OOM up to 720p@25fps 30s / 679,987 tokens);
  - Zero-spike layer-by-layer Qwen3.5-27B streaming (<1.5 GiB peak HBM overhead on Rank 0);
  - Rank-0 VAE host-offload during denoising + O(1)-VRAM streaming `TurboVAED.decode_to_uint8_cpu`.
"""

from __future__ import annotations

import os
from typing import Optional

import numpy as np
import torch
from PIL import Image

from inference.backends.hopper.checkpoint import load_model
from inference.backends.hopper.quant_config import get_quant_policy, resolve_hopper_tier
from inference.backends.hopper.text_encoder import JointTextEncoder
from inference.common.magi2_config import Magi2Config
from inference.infra import parallel
from inference.model.ear_vae import AudioVAE
from inference.model.turbo_vaed import get_turbo_vaed
from inference.model.vae2_2 import get_vae2_2
from inference.pipeline.data_proxy import References, Sequence
from inference.pipeline.pipeline import (
    ASPECT_RATIOS,
    FRAME_RATES,
    SIZES,
    Request,
    denoise,
    latent_lengths,
    resizecrop,
    sample_noise,
    save_video,
    tail_frames,
)
from inference.pipeline.references import (
    load_image,
    load_reference_audio,
    parse_groups,
    prepare_reference_image,
    prepare_reference_video,
    split_groups,
)
from inference.prompt_enhancement import enhance_prompt
from inference.utils import print_mem_info_rank_0, print_rank_0

_DECODE_CHUNK = 16


def _vae_input(frames: np.ndarray, device) -> torch.Tensor:
    value = torch.as_tensor(frames).to(device).permute(3, 0, 1, 2).unsqueeze(0)
    return value.to(torch.float32).div_(127.5).sub_(1)


def _move_vae_obj(obj: object, dst: torch.device | str) -> None:
    """Move a VAE wrapper (`Wan2_2_VAE`, `AudioVAE`) or `nn.Module` (`TurboVAED`) cleanly onto `dst`."""
    if obj is None:
        return
    dst_dev = torch.device(dst)
    if hasattr(obj, "device") and not isinstance(getattr(type(obj), "device", None), property):
        try:
            setattr(obj, "device", dst_dev)
        except Exception:
            pass
    if hasattr(obj, "to") and callable(getattr(obj, "to")):
        obj.to(dst_dev)
        return
    for attr_name in ("vae", "model", "encoder", "decoder"):
        sub = getattr(obj, attr_name, None)
        if isinstance(sub, torch.nn.Module):
            sub.to(dst_dev)
    for t_name in ("mean", "std"):
        tv = getattr(obj, t_name, None)
        if isinstance(tv, torch.Tensor):
            setattr(obj, t_name, tv.to(dst_dev))


class HopperLowGPUPipeline:
    """SM90 H200/H100 quantized & long-sequence MAGI-2 pipeline (`8x / 4x / 2x / 1x GPU`)."""

    def __init__(
        self,
        config: Magi2Config,
        device: torch.device,
        *,
        tier: str = "auto",
        quant_mode: str = "auto",
        single_gpu: bool = False,
    ) -> None:
        ec = config.evaluation_config
        self.config, self.ec, self.device = config, ec, device
        resolved_tier = resolve_hopper_tier(
            tier,
            world_size=parallel.world_size(),
            quant_mode=quant_mode,
            single_gpu=single_gpu,
        )
        os.environ["MAGI2_LOWGPU_TIER"] = resolved_tier
        os.environ.setdefault("MAGI2_MOE_MAX_GLOBAL_TOKENS", "32768")
        os.environ.setdefault("MAGI2_ATTN_Q_CHUNK", "32768")
        os.environ.setdefault("MAGI2_STREAMING_TURBO_VAE", "1")
        if resolved_tier in ("fp8_8g", "fp8_4g"):
            os.environ.setdefault("MAGI2_ATTN_MODE", "kv_gather")
        else:
            os.environ.setdefault("MAGI2_ATTN_MODE", "ulysses")

        self.tier = resolved_tier
        policy = get_quant_policy()
        self._offload_vae = bool(policy.get("offload_vae", True))

        print_rank_0(
            f"[hopper-lowgpu] Loading 40L 482B transformer (tier={resolved_tier!r}, "
            f"world_size={parallel.world_size()}, moe_quant={policy['moe_quant']!r}, "
            f"max_hbm_moe_layers={policy['max_hbm_moe_layers']})"
        )
        self.model = load_model(config.arch_config, ec.model_path, device)

        if parallel.is_main():
            self.text_encoder = JointTextEncoder(ec.txt_model_path, device, offload=ec.offload_text_encoder)
            vae_init_dev = torch.device("cpu") if self._offload_vae else device
            self.vae = get_vae2_2(ec.vae_model_path, vae_init_dev, weight_dtype=torch.float32)
            self.turbo_vae = None
            if ec.video_decoder == "turbo":
                self.turbo_vae = get_turbo_vaed(ec.turbo_vae_model_path, vae_init_dev, torch.bfloat16)
            self.audio_vae = AudioVAE(ec.audio_vae_model_path, ec.audio_latent_stats_path, vae_init_dev)
            if self._offload_vae and torch.cuda.is_available():
                torch.cuda.empty_cache()
        parallel.barrier()
        print_mem_info_rank_0(f"[hopper-lowgpu:{resolved_tier}] models loaded")

    @torch.no_grad()
    def _encode_image(self, path: str, width: int, height: int) -> torch.Tensor:
        image = resizecrop(load_image(path), height, width).resize((width, height), Image.Resampling.LANCZOS)
        pixels = torch.from_numpy(np.asarray(image).astype(np.float32) / 255.0).permute(2, 0, 1)
        pixels = (2.0 * pixels - 1.0).to(self.device, torch.bfloat16)
        return self.vae.encode(pixels[None, :, None].float())[0]

    @torch.no_grad()
    def _encode_frames(self, frames: np.ndarray) -> torch.Tensor:
        return self.vae.encode(_vae_input(frames, self.device))[0]

    @torch.no_grad()
    def _encode_conditions(self, request: Request, width: int, height: int) -> dict:
        groups = parse_groups(request.reference_groups)
        images, videos, audios, parents = split_groups(groups)

        prompt = request.prompt
        if request.enhance_prompt and not groups:
            prompt = enhance_prompt(prompt, request.image)
            print_rank_0(f"[hopper-lowgpu] prompt enhanced ({len(prompt)} chars)")

        text = self.text_encoder.encode(prompt, groups)
        print_rank_0(f"[hopper-lowgpu] text features {tuple(text.shape)}")

        own_track = [p >= 0 and path == videos[p] for path, p in zip(audios, parents)]
        need_vid_vae = (request.image is not None) or bool(images) or bool(videos)
        need_aud_vae = bool(audios)

        first_frame = None
        ref_images: list[torch.Tensor] = []
        ref_videos: list[torch.Tensor] = []
        if need_vid_vae:
            if self._offload_vae:
                _move_vae_obj(self.vae, self.device)
            try:
                if request.image is not None:
                    first_frame = self._encode_image(request.image, width, height).cpu()
                ref_images = [self._encode_frames(prepare_reference_image(p)).cpu() for p in images]
                ref_videos = [self._encode_frames(prepare_reference_video(p)).cpu() for p in videos]
            finally:
                if self._offload_vae:
                    _move_vae_obj(self.vae, "cpu")
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

        ref_audios: list[torch.Tensor] = []
        if need_aud_vae:
            if self._offload_vae:
                _move_vae_obj(self.audio_vae, self.device)
            try:
                ref_audios = [
                    self.audio_vae.encode(torch.from_numpy(load_reference_audio(path, own_track=own))).cpu()
                    for path, own in zip(audios, own_track)
                ]
            finally:
                if self._offload_vae:
                    _move_vae_obj(self.audio_vae, "cpu")
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

        return {
            "text": text,
            "audio_parents": parents,
            "first_frame": first_frame,
            "ref_audios": ref_audios,
            "ref_images": ref_images,
            "ref_videos": ref_videos,
        }

    @torch.no_grad()
    def _decode_video(self, latent: torch.Tensor, tail: int) -> np.ndarray:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        dec_obj = self.turbo_vae if self.ec.video_decoder == "turbo" else self.vae
        if self._offload_vae:
            _move_vae_obj(dec_obj, self.device)
        try:
            if self.ec.video_decoder == "turbo" and hasattr(self.turbo_vae, "decode_to_uint8_cpu"):
                use_stream = os.environ.get("MAGI2_STREAMING_TURBO_VAE", "1").strip().lower() not in (
                    "0",
                    "false",
                    "no",
                    "off",
                )
                if use_stream:
                    return self.turbo_vae.decode_to_uint8_cpu(
                        latent[None].to(self.device, torch.bfloat16), tail=tail
                    )
            if self.ec.video_decoder == "turbo":
                video = self.turbo_vae.decode(latent[None].to(self.device, torch.bfloat16))[0]
            else:
                video = self.vae.decode(latent[None].to(self.device, torch.float32))[0]
            chunks = []
            for start in range(0, video.shape[1], _DECODE_CHUNK):
                chunk = video[:, start : start + _DECODE_CHUNK].float().mul(0.5).add_(0.5).clamp(0, 1).mul(255)
                chunks.append(chunk.permute(1, 2, 3, 0).to(torch.uint8).cpu())
            return torch.cat(chunks + [chunks[-1][-1:]] * tail).numpy()
        finally:
            if self._offload_vae:
                _move_vae_obj(dec_obj, "cpu")
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    @torch.no_grad()
    def _decode_audio(self, latent: torch.Tensor) -> np.ndarray:
        if self._offload_vae:
            _move_vae_obj(self.audio_vae, self.device)
        try:
            return self.audio_vae.decode(latent).T.float().cpu().numpy()
        finally:
            if self._offload_vae:
                _move_vae_obj(self.audio_vae, "cpu")
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

    @torch.no_grad()
    def generate(self, request: Request) -> Optional[tuple[np.ndarray, np.ndarray]]:
        if request.resolution not in SIZES:
            raise ValueError(f"resolution {request.resolution!r} not in {list(SIZES)}")
        if request.aspect_ratio not in ASPECT_RATIOS:
            raise ValueError(f"aspect ratio {request.aspect_ratio!r} not in {list(ASPECT_RATIOS)}")
        if request.fps not in FRAME_RATES:
            raise ValueError(f"fps {request.fps!r} not in {list(FRAME_RATES)}")
        dev, ec = self.device, self.ec
        width, height = SIZES[request.resolution][request.aspect_ratio]
        T, A = latent_lengths(request.seconds, request.fps, ec.vae_stride[0])
        print_rank_0(
            f"[hopper-lowgpu:{self.tier}] {width}x{height} at {request.fps:g} fps, "
            f"{T} video / {A} audio latents, seed {request.seed}"
        )

        cond = self._encode_conditions(request, width, height) if parallel.is_main() else None
        cond = parallel.broadcast_object(cond)

        def to(tensors: list[torch.Tensor]) -> list[torch.Tensor]:
            return [t.to(dev) for t in tensors]

        grid = (T, height // ec.vae_stride[1], width // ec.vae_stride[2])
        refs = References(
            audios=to(cond["ref_audios"]),
            images=to(cond["ref_images"]),
            videos=to(cond["ref_videos"]),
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
        print_rank_0(f"[hopper-lowgpu:{self.tier}] {seq.valid} tokens")
        video, audio = denoise(
            self.model,
            seq,
            video=sample_noise((1, ec.z_dim, *grid), seed=request.seed, stream="base_video", device=dev)[0],
            audio=sample_noise((1, A, 64), seed=request.seed, stream="base_audio", device=dev)[0],
            first_frame=None if cond["first_frame"] is None else cond["first_frame"].to(dev),
            steps=ec.num_inference_steps,
            video_shift=ec.shift,
            audio_shift=ec.audio_shift,
        )
        del seq
        print_mem_info_rank_0(f"[hopper-lowgpu:{self.tier}] denoising done")

        if not parallel.is_main():
            return None
        frames = self._decode_video(video, tail_frames(request.fps))
        waveform = self._decode_audio(audio)
        return frames, waveform

    def run(self, request: Request, output_path: str) -> None:
        result = self.generate(request)
        if result is not None:
            frames, waveform = result
            save_video(output_path, frames, request.fps, waveform, self.audio_vae.sample_rate)
            print_rank_0(f"[hopper-lowgpu:{self.tier}] saved {output_path}")
        parallel.barrier()
