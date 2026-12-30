# Copyright (c) 2026 SandAI / DAGroup-PKU. All Rights Reserved.
#
# Use of this source code is governed by the license in the LICENSE file at the root of this repository.

"""ComfyUI custom nodes for RBA-MAGI-2 (482B Audio-Video Diffusion Transformer)."""

from __future__ import annotations

from typing import Any

from .runner import (
    ASPECT_RATIOS,
    B300_STEP_CACHES,
    DRAM_MODES,
    EXECUTION_MODES,
    FA4_REBALANCE_MODES,
    FRAME_RATE_STRINGS,
    HOPPER_TIERS,
    KERNEL_BACKENDS,
    QUANT_MODES,
    RESOLUTIONS,
    SPARSE_MODES,
    VIDEO_DECODERS,
    clear_pipeline_cache,
    generate_av,
)

CATEGORY = "RBA-MAGI-2"


class RBAMagi2ConfigNode:
    """Configure hardware backend, GPU count, quantization tier, and checkpoint paths."""

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, dict[str, Any]]:
        return {
            "required": {
                "kernel_backend": (
                    list(KERNEL_BACKENDS),
                    {
                        "default": "auto",
                        "tooltip": "Hardware backend: auto (detect SM90/SM100/SM103/SM120), pro6000, hopper, b300, or upstream.",
                    },
                ),
                "num_gpus": (
                    "INT",
                    {
                        "default": 1,
                        "min": 1,
                        "max": 8,
                        "step": 1,
                        "tooltip": "Number of GPUs (1 runs in-process by default; 2/4/8 automatically spawns torchrun).",
                    },
                ),
                "dram_mode": (
                    list(DRAM_MODES),
                    {
                        "default": "auto",
                        "tooltip": "Single-card PRO 6000 96GB Host DRAM tier: in_memory (>=260GB RAM) or nvme_64g (64GB RAM + NVMe streaming).",
                    },
                ),
                "quant_mode": (
                    list(QUANT_MODES),
                    {
                        "default": "auto",
                        "tooltip": "Weight precision: auto, nvfp4 (PRO 6000), fp8 / w4 (Hopper), or bf16.",
                    },
                ),
                "hopper_tier": (
                    list(HOPPER_TIERS),
                    {
                        "default": "auto",
                        "tooltip": "H200/H100 tier: auto, fp8_8g, fp8_4g, w4_2g, extreme_1g, bf16_8g, or bf16_native.",
                    },
                ),
                "b300_step_cache": (
                    list(B300_STEP_CACHES),
                    {
                        "default": "agy_hybrid",
                        "tooltip": "B300 step cache: agy_hybrid (1/8 sharded KV, F0B0), agy_hybrid_v070, agy_hybrid_f1b1, s8_legacy, or dense.",
                    },
                ),
                "sparse_mode": (
                    list(SPARSE_MODES),
                    {
                        "default": "auto",
                        "tooltip": "B300 block-sparse attention overlay: auto / protect (T2V), late384, last2, or off (auto-disabled for I2V/R2V).",
                    },
                ),
                "b300_fa4_rebalance": (
                    list(FA4_REBALANCE_MODES),
                    {
                        "default": "v5",
                        "tooltip": "Bit-exact B300 FA4 NVLink load balancing: v5 (closed-loop), v4, or off.",
                    },
                ),
                "video_decoder": (
                    list(VIDEO_DECODERS),
                    {
                        "default": "turbo",
                        "tooltip": "Video VAE decoder: turbo (MAGI-2-TurboVAED, fast & O(1) VRAM) or wan.",
                    },
                ),
                "execution_mode": (
                    list(EXECUTION_MODES),
                    {
                        "default": "auto",
                        "tooltip": "auto: 1-GPU in-process, multi-GPU torchrun_subprocess. Force torchrun_subprocess to isolate VRAM.",
                    },
                ),
                "keep_model_loaded": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "Keep 1-GPU in-process pipeline cached between prompts (ignored in torchrun_subprocess mode).",
                    },
                ),
            },
            "optional": {
                "ckpt_root": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": False,
                        "tooltip": "Path to checkpoints directory (overrides $MAGI2_CKPT_ROOT; empty uses $MAGI2_CKPT_ROOT or <repo>/ckpt).",
                    },
                ),
                "nvfp4_model_path": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": False,
                        "tooltip": "Optional local path to DAGroup-PKU/RBA-MAGI-2-NVFP4 (auto-detected under ckpt/RBA-MAGI-2-NVFP4).",
                    },
                ),
                "nvme_cache_dir": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": False,
                        "tooltip": "Optional NVMe staging directory when using dram_mode=nvme_64g without offline NVFP4.",
                    },
                ),
                "resident_moe_layers": (
                    "INT",
                    {
                        "default": -1,
                        "min": -1,
                        "max": 40,
                        "step": 1,
                        "tooltip": "Number of MoE layers pinned permanently on GPU in 1-GPU PRO 6000 mode (-1 = auto).",
                    },
                ),
                "cuda_visible_devices": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": False,
                        "tooltip": "Optional CUDA_VISIBLE_DEVICES override for torchrun subprocesses (e.g. '0,1,2,3').",
                    },
                ),
                "config_path": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": False,
                        "tooltip": "Optional custom MAGI-2 JSON config path (defaults to configs/magi2.json).",
                    },
                ),
            },
        }

    RETURN_TYPES = ("MAGI2_CONFIG",)
    RETURN_NAMES = ("config",)
    FUNCTION = "build_config"
    CATEGORY = CATEGORY

    def build_config(
        self,
        kernel_backend: str,
        num_gpus: int,
        dram_mode: str,
        quant_mode: str,
        hopper_tier: str,
        b300_step_cache: str,
        sparse_mode: str,
        b300_fa4_rebalance: str,
        video_decoder: str,
        execution_mode: str,
        keep_model_loaded: bool,
        ckpt_root: str = "",
        nvfp4_model_path: str = "",
        nvme_cache_dir: str = "",
        resident_moe_layers: int = -1,
        cuda_visible_devices: str = "",
        config_path: str = "",
    ) -> tuple[dict[str, Any]]:
        cfg = {
            "kernel_backend": kernel_backend,
            "num_gpus": int(num_gpus),
            "dram_mode": dram_mode,
            "quant_mode": quant_mode,
            "hopper_tier": hopper_tier,
            "b300_step_cache": b300_step_cache,
            "sparse_mode": sparse_mode,
            "b300_fa4_rebalance": b300_fa4_rebalance,
            "video_decoder": video_decoder,
            "execution_mode": execution_mode,
            "keep_model_loaded": bool(keep_model_loaded),
            "ckpt_root": ckpt_root.strip(),
            "nvfp4_model_path": nvfp4_model_path.strip(),
            "nvme_cache_dir": nvme_cache_dir.strip(),
            "resident_moe_layers": int(resident_moe_layers),
            "cuda_visible_devices": cuda_visible_devices.strip(),
            "config_path": config_path.strip(),
        }
        return (cfg,)


class RBAMagi2ReferenceNode:
    """Append reference media (image, video, and/or audio) into a MAGI-2 R2V slot chain."""

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, dict[str, Any]]:
        return {
            "required": {},
            "optional": {
                "previous_refs": ("MAGI2_REFS",),
                "image": ("IMAGE",),
                "audio": ("AUDIO",),
                "video_path": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": False,
                        "tooltip": "Local path to a reference video clip (2-30s). Can be paired with audio/audio_path.",
                    },
                ),
                "image_path": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": False,
                        "tooltip": "Local path to a reference image (alternative to connecting an IMAGE tensor).",
                    },
                ),
                "audio_path": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": False,
                        "tooltip": "Local path to a reference audio file (2-30s; alternative to connecting an AUDIO tensor).",
                    },
                ),
            },
        }

    RETURN_TYPES = ("MAGI2_REFS",)
    RETURN_NAMES = ("references",)
    FUNCTION = "append_reference"
    CATEGORY = CATEGORY

    def append_reference(
        self,
        previous_refs: list[dict[str, Any]] | None = None,
        image: Any = None,
        audio: dict[str, Any] | None = None,
        video_path: str = "",
        image_path: str = "",
        audio_path: str = "",
    ) -> tuple[list[dict[str, Any]]]:
        refs = list(previous_refs or [])
        item: dict[str, Any] = {}
        if image is not None:
            item["image_tensor"] = image
        if audio is not None:
            item["audio_tensor"] = audio
        if video_path and video_path.strip():
            item["video_path"] = video_path.strip()
        if image_path and image_path.strip():
            item["image_path"] = image_path.strip()
        if audio_path and audio_path.strip():
            item["audio_path"] = audio_path.strip()
        if item:
            refs.append(item)
        return (refs,)


class RBAMagi2GenerateNode:
    """Generate synchronized video frames and 44.1 kHz stereo audio with RBA-MAGI-2."""

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, dict[str, Any]]:
        return {
            "required": {
                "config": ("MAGI2_CONFIG",),
                "prompt": (
                    "STRING",
                    {
                        "default": (
                            "A red fox running across fresh powder snow at sunrise, golden rim light, "
                            "crisp crunching footsteps in the snow and gentle morning alpine wind."
                        ),
                        "multiline": True,
                    },
                ),
                "resolution": (list(RESOLUTIONS), {"default": "720p"}),
                "aspect_ratio": (list(ASPECT_RATIOS), {"default": "16:9"}),
                "fps": (list(FRAME_RATE_STRINGS), {"default": "25.0"}),
                "seconds": (
                    "FLOAT",
                    {
                        "default": 10.0,
                        "min": 1.0,
                        "max": 30.0,
                        "step": 0.5,
                        "tooltip": "Clip duration in seconds (up to 30s on Hopper tiered / long-video backend).",
                    },
                ),
                "seed": ("INT", {"default": 42, "min": 0, "max": 2147483647}),
                "enhance_prompt": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "Run built-in Qwen3.5-27B prompt enhancement. Disable when supplying an already structured Markdown prompt.",
                    },
                ),
                "filename_prefix": (
                    "STRING",
                    {
                        "default": "rba_magi2",
                        "multiline": False,
                        "tooltip": "Filename prefix for the muxed MP4 saved to ComfyUI output/rba_magi2/.",
                    },
                ),
            },
            "optional": {
                "first_frame": ("IMAGE",),
                "reference_image": ("IMAGE",),
                "reference_audio": ("AUDIO",),
                "references": ("MAGI2_REFS",),
                "reference_groups_json": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": True,
                        "tooltip": 'Optional raw JSON reference groups list, e.g. [{"image_path": "a.png"}, {"audio_path": "b.wav"}].',
                    },
                ),
            },
        }

    RETURN_TYPES = ("IMAGE", "AUDIO", "FLOAT", "STRING")
    RETURN_NAMES = ("images", "audio", "fps", "mp4_path")
    FUNCTION = "generate"
    CATEGORY = CATEGORY

    def generate(
        self,
        config: dict[str, Any],
        prompt: str,
        resolution: str,
        aspect_ratio: str,
        fps: str,
        seconds: float,
        seed: int,
        enhance_prompt: bool,
        filename_prefix: str = "rba_magi2",
        first_frame: Any = None,
        reference_image: Any = None,
        reference_audio: dict[str, Any] | None = None,
        references: list[dict[str, Any]] | None = None,
        reference_groups_json: str = "",
    ) -> tuple[Any, dict[str, Any], float, str]:
        return generate_av(
            config=config,
            prompt=prompt,
            resolution=resolution,
            aspect_ratio=aspect_ratio,
            fps=float(fps),
            seconds=float(seconds),
            seed=int(seed),
            enhance_prompt=bool(enhance_prompt),
            filename_prefix=filename_prefix,
            first_frame=first_frame,
            reference_image=reference_image,
            reference_audio=reference_audio,
            references=references,
            reference_groups_json=reference_groups_json,
        )


class RBAMagi2UnloadNode:
    """Optional passthrough node to release cached in-process 1-GPU pipeline memory."""

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, dict[str, Any]]:
        return {
            "required": {
                "images": ("IMAGE",),
            },
            "optional": {
                "audio": ("AUDIO",),
            },
        }

    RETURN_TYPES = ("IMAGE", "AUDIO")
    RETURN_NAMES = ("images", "audio")
    FUNCTION = "unload"
    CATEGORY = CATEGORY

    def unload(self, images: Any, audio: dict[str, Any] | None = None) -> tuple[Any, dict[str, Any] | None]:
        clear_pipeline_cache()
        return (images, audio)


NODE_CLASS_MAPPINGS = {
    "RBAMagi2Config": RBAMagi2ConfigNode,
    "RBAMagi2Reference": RBAMagi2ReferenceNode,
    "RBAMagi2Generate": RBAMagi2GenerateNode,
    "RBAMagi2Unload": RBAMagi2UnloadNode,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "RBAMagi2Config": "RBA-MAGI-2 Model Config",
    "RBAMagi2Reference": "RBA-MAGI-2 Reference Media",
    "RBAMagi2Generate": "RBA-MAGI-2 Generate (Audio-Video)",
    "RBAMagi2Unload": "RBA-MAGI-2 Unload Cache",
}
