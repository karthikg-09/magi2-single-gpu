# Copyright (c) 2026 SandAI. All Rights Reserved.
#
# Use of this source code is governed by the license in the LICENSE file at the root of this repository.

"""MAGI-2 inference entry point.

    # Image-to-video, 720p 25 fps
    torchrun --nproc_per_node=8 inference/pipeline/entry.py \
        --image assets/sample_000.jpeg --prompt-file assets/sample_000.txt --output output/

    # The same at 540p 12.5 fps
    torchrun --nproc_per_node=8 inference/pipeline/entry.py --resolution 540p --fps 12.5 \
        --image assets/sample_000.jpeg --prompt-file assets/sample_000.txt --output output/

    # Text-to-video with reference media (slot order = ref_1, ref_2, ...)
    torchrun --nproc_per_node=8 inference/pipeline/entry.py --prompt "..." \
        --reference-groups '[{"image_path": "a.png"}, {"video_path": "b.mp4", "audio_path": "b.mp4"}]'

    # A batch, one model load
    torchrun --nproc_per_node=8 inference/pipeline/entry.py --samples assets/demo_samples.json --output output/
"""

import argparse
import json
import os

import torch.distributed as dist

from inference.backends import (
    DRAM_MODES,
    FA4_REBALANCE_MODES,
    HOPPER_TIERS,
    KERNEL_BACKENDS,
    QUANT_MODES,
    SPARSE_MODES,
    BackendOptions,
    build_pipeline,
)
from inference.common.magi2_config import load_config
from inference.infra import parallel
from inference.pipeline.pipeline import ASPECT_RATIOS, FRAME_RATES, SIZES, Magi2Pipeline, Request
from inference.prompt_enhancement.pe_markdown import render_markdown
from inference.utils import print_rank_0

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def parse_args():
    p = argparse.ArgumentParser(description="MAGI-2 video generation")
    p.add_argument("--config", default=os.path.join(_REPO_ROOT, "configs", "magi2.json"))
    p.add_argument("--prompt", help="Prompt text.")
    p.add_argument("--prompt-file", help="File holding the prompt.")
    p.add_argument("--image", help="First-frame image (image-to-video).")
    p.add_argument(
        "--reference-groups",
        help="JSON list of reference media: {image_path} | {video_path[, audio_path]} | {audio_path}, or a file of it.",
    )
    p.add_argument(
        "--samples",
        help="JSON list of samples {prompt|prompt_file, image?, reference_groups?, seconds?, resolution?, "
        "aspect_ratio?, fps?, seed?, name?}.",
    )
    p.add_argument("--resolution", choices=list(SIZES), default="720p")
    p.add_argument("--aspect-ratio", choices=list(ASPECT_RATIOS), default="16:9")
    p.add_argument("--fps", type=float, choices=FRAME_RATES, default=25.0)
    p.add_argument("--seconds", type=float, default=10.0)
    p.add_argument("--seed", type=int, help="Default: the config's (42).")
    p.add_argument("--video-decoder", choices=["turbo", "wan"], help="Default: the config's (turbo).")
    p.add_argument("--no-enhance", action="store_true", help="Skip prompt enhancement.")
    p.add_argument("--output", default="output", help="Output directory.")
    p.add_argument("--skip-existing", action="store_true", help="Skip samples whose mp4 exists (resume a batch).")
    p.add_argument(
        "--kernel-backend",
        "--backend",
        dest="kernel_backend",
        choices=list(KERNEL_BACKENDS) + ["pro6000_ram", "pro6000_nvme", "sm120", "sm103", "sm90"],
        default=os.environ.get("MAGI2_KERNEL_BACKEND", os.environ.get("MAGI2_BACKEND", "auto")),
        help="Select hardware kernel backend: auto (default), b300 (SM100/SM103), pro6000 (SM120), hopper (SM90), or upstream.",
    )
    p.add_argument(
        "--dram-mode",
        choices=list(DRAM_MODES),
        default=os.environ.get("MAGI2_DRAM_MODE", "auto"),
        help="Single-card PRO 6000 (96GB) Host DRAM mode: 'in_memory' (full RAM, zero NVMe I/O) or 'nvme_64g' (64GB Host DRAM + direct NVMe streaming).",
    )
    p.add_argument(
        "--quant",
        choices=list(QUANT_MODES),
        default=os.environ.get("MAGI2_QUANT_MODE", "auto"),
        help="Weight quantization mode: auto, nvfp4, fp8, w4 / w4a16 (Hopper 2x/1x H200), or bf16.",
    )
    p.add_argument(
        "--hopper-tier",
        choices=list(HOPPER_TIERS),
        default=os.environ.get("MAGI2_LOWGPU_TIER", "auto"),
        help="Hopper (H200/H100 SM90) tier: auto (resolves by GPU count & --quant), bf16_8g, fp8_8g, fp8_4g, w4_2g, extreme_1g, or bf16_native.",
    )
    p.add_argument(
        "--sparse",
        choices=list(SPARSE_MODES),
        default=os.environ.get("MAGI2_SPARSE_MODE", "auto"),
        help="B300 block-sparse attention overlay: auto (S8 + Protect for supported SM103 T2V), protect, late384, last2, or off.",
    )
    p.add_argument(
        "--b300-preset",
        default=os.environ.get("MAGI2_B300_PRESET", "stack9"),
        help="B300 kernel stack preset (default: stack9).",
    )
    p.add_argument(
        "--b300-step-cache",
        default=os.environ.get("MAGI2_B300_CACHE", "agy_hybrid"),
        help="B300 step cache schedule: agy_hybrid / s8 (default AGY-Hybrid-ShardedKV F0B0 v=0.80, r=2.0, fb=0.70), agy_hybrid_v070, agy_hybrid_f1b1, s8_legacy (Cache-DiT F2B2), dense/off, or legacy one..five.",
    )
    p.add_argument(
        "--b300-fa4-rebalance",
        choices=list(FA4_REBALANCE_MODES),
        default=os.environ.get("MAGI2_B300_FA4_REBALANCE", "v5"),
        help="Bit-exact B300 FA4 load balancing across 8 GPUs: v5 (default, closed-loop + in-place Q), v4 (open-loop water-fill), or off.",
    )
    p.add_argument(
        "--nvfp4-model-path",
        default=os.environ.get("MAGI2_NVFP4_MODEL_PATH") or None,
        help="Path to pre-quantized DAGroup-PKU/RBA-MAGI-2-NVFP4 directory (auto-detected under ckpt/RBA-MAGI-2-NVFP4 or auto-downloaded from Hugging Face on PRO 6000 when omitted).",
    )
    p.add_argument(
        "--nvme-cache-dir",
        default=os.environ.get("MAGI2_NVME_CACHE_DIR") or None,
        help="Local NVMe directory for staging online-packed shards when --dram-mode nvme_64g is used without offline NVFP4.",
    )
    p.add_argument(
        "--resident-moe-layers",
        type=int,
        default=None,
        help="Number of NVFP4 MoE layers kept permanently on GPU in single-card 96GB mode (default: auto = 2).",
    )
    p.add_argument(
        "--single-gpu",
        action="store_true",
        help="Force single-GPU execution pipeline (PRO 6000 96GB or Hopper extreme_1g).",
    )
    return p.parse_args()


def _read(path: str) -> str:
    with open(path, encoding="utf-8") as f:
        return f.read().strip()


def _prompt(path: str) -> str:
    """A prompt file: text, or (.json) a caption in the prompt enhancer's JSON, which the model reads as Markdown."""
    return render_markdown(_read(path)) if path.endswith(".json") else _read(path)


def _groups(value):
    if isinstance(value, str) and os.path.isfile(value):
        return _read(value)
    return value or []


def _samples(args) -> list[dict]:
    if args.samples:
        with open(args.samples, encoding="utf-8") as f:
            return json.load(f)
    return [
        {
            "prompt": args.prompt,
            "prompt_file": args.prompt_file,
            "image": args.image,
            "reference_groups": args.reference_groups,
        }
    ]


def main():
    args = parse_args()
    device = parallel.init_distributed()
    config = load_config(args.config)
    ec = config.evaluation_config
    if args.video_decoder:
        ec.video_decoder = args.video_decoder

    dram_mode = args.dram_mode
    if args.kernel_backend == "pro6000_ram" and dram_mode == "auto":
        dram_mode = "in_memory"
    elif args.kernel_backend == "pro6000_nvme" and dram_mode == "auto":
        dram_mode = "nvme_64g"

    backend_opts = BackendOptions(
        kernel_backend=args.kernel_backend,
        dram_mode=dram_mode,
        quant_mode=args.quant,
        sparse_mode=args.sparse,
        b300_preset=args.b300_preset,
        b300_step_cache=args.b300_step_cache,
        b300_fa4_rebalance=args.b300_fa4_rebalance,
        hopper_tier=args.hopper_tier,
        nvfp4_model_path=args.nvfp4_model_path,
        nvme_cache_dir=args.nvme_cache_dir,
        resident_moe_layers=args.resident_moe_layers,
        single_gpu=args.single_gpu,
    )
    pipeline = build_pipeline(config, device, backend_opts)

    batch_jobs: list[tuple[Request, str]] = []
    for idx, sample in enumerate(_samples(args)):
        prompt = _prompt(sample["prompt_file"]) if sample.get("prompt_file") else sample.get("prompt")
        if not prompt:
            raise ValueError(f"sample {idx} has no prompt")
        request = Request(
            prompt=prompt,
            image=sample.get("image"),
            reference_groups=_groups(sample.get("reference_groups")),
            seconds=float(sample.get("seconds", args.seconds)),
            resolution=sample.get("resolution", args.resolution),
            aspect_ratio=sample.get("aspect_ratio", args.aspect_ratio),
            fps=float(sample.get("fps", args.fps)),
            seed=int(sample.get("seed", ec.seed if args.seed is None else args.seed)),
            enhance_prompt=not args.no_enhance,
        )
        name = sample.get("name", f"sample_{idx:03d}")
        output_path = os.path.join(args.output, f"{name}.mp4")
        if args.skip_existing and os.path.exists(output_path):
            print_rank_0(f"[magi2] sample {idx + 1} ({name}) exists, skipped")
            continue
        print_rank_0(
            f"[magi2] sample {idx + 1} ({name}): {request.resolution} {request.aspect_ratio} {request.fps:g} fps "
            f"{request.seconds:g}s"
        )
        batch_jobs.append((request, output_path))

    if hasattr(pipeline, "run_batch"):
        pipeline.run_batch(batch_jobs)
    else:
        for request, output_path in batch_jobs:
            pipeline.run(request, output_path)

    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
