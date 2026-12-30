<h1 align="center">RBA-MAGI-2</h1>

<p align="center">
  <a href="https://ai4ai-for-anything.github.io/blog/magi-2/"><img alt="RBA-MAGI-2 Blog" src="https://img.shields.io/badge/Blog-RBA--MAGI--2-cc391f"></a>
  <a href="https://github.com/AI4AI-for-Anything/ResearchBoost-Agent"><img alt="Powered by ResearchBoost-Agent (RBA)" src="https://img.shields.io/badge/Powered%20by-ResearchBoost--Agent%20(RBA)-2563eb"></a>
  <a href="https://huggingface.co/DAGroup-PKU/RBA-MAGI-2-NVFP4"><img alt="Hugging Face RBA-MAGI-2-NVFP4" src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-RBA--MAGI--2--NVFP4-ff6f00"></a>
  <a href="LICENSE"><img alt="License" src="https://img.shields.io/badge/License-MAGI%20Community-0ea5e9"></a>
</p>

Accelerated multi-architecture inference engine for the 482B audio-video diffusion transformer **MAGI-2** (upstream: [`SandAI-org/MAGI-2`](https://github.com/SandAI-org/MAGI-2), commit `bb7cae9`), built by **[ResearchBoost-Agent (RBA)](https://github.com/AI4AI-for-Anything/ResearchBoost-Agent)**.

<p align="center">
  <a href="https://ai4ai-for-anything.github.io/blog/magi-2/">
    <img src="assets/teaser.png" width="100%" alt="RBA-MAGI-2 inference speedups of up to 9.15× over native MAGI-2 for a 5-second clip on 8 B300 GPUs, alongside seven video samples">
  </a>
</p>

## Backends

Select the hardware backend via `--kernel-backend {auto,b300,pro6000,hopper,upstream}` (`auto` detects by CUDA compute capability):

| Backend | Hardware | Key Accelerations | Memory Footprint |
| --- | --- | --- | --- |
| **`b300`** | 8× NVIDIA B300 (SM103) / B200 (SM100) | B300 uses BF16 `stack9` + dynamic-row `mhc9_exact` + split-KV/Q + optional `quack` 2-CTA/TMA-Gather MoE + **AGY-Hybrid-ShardedKV** (`F0B0`, 1/8 sharded KV, zero `cache-dit`) + **SparseEngine Protect104** + **AGY v5** bit-exact FA4 load balancing for 16-step T2V. B200 retains legacy policy. | `~173.4 GiB/GPU` (`-30.1 GiB` vs replicated KV) |
| **`pro6000`** *(8-GPU)* | 8× RTX PRO 6000 96 GB (`SM120`) | Native `sm_120a` **NVFP4** / **FP8** Tensor Core kernels, 99 KB-SMEM fused `Attention` + 20-step `Sinkhorn` (`mHC`) + zero-sync grouped `MultiHeadMoE` + async PCIe overlap | `~72 GiB/GPU` (zero offload, 40L 482B) |
| **`pro6000`** *(1-GPU, `in_memory`)* | 1× RTX PRO 6000 96 GB (`SM120`) | Single-card 482B NVFP4 inference with **zero NVMe I/O** during denoising (all offloaded MoE shards pinned in Host DRAM + async PCIe H2D double-buffering) | `~80 GiB` VRAM, `>= 260 GB` Host RAM |
| **`pro6000`** *(1-GPU, `nvme_64g`)* | 1× RTX PRO 6000 96 GB (`SM120`) | Single-card 482B NVFP4 inference for **64 GB DRAM** hosts: direct NVMe `safetensors` byte-slice streaming into a 3-slot (`5.06 GiB`) pinned ring + isolated 3-phase Encode / Denoise / Decode | `~80 GiB` VRAM, `<= 28 GB` Host RSS |
| **`hopper`** *(8/4/2/1-GPU)* | 8× / 4× / 2× / 1× H200 / H100 (`SM90`) | Tiered SM90 **FP8** (`fp8_8g`, `fp8_4g`) & Group-64 Zero-Bias **W4A16** (`w4_2g`, `extreme_1g`) with dual-slot async PCIe prefetch, exact 32k token-chunked MoE/MLP, 32k direct-permuted `Pre/PostAdapter`, in-place 32k query-chunked cuDNN-9 SDPA, zero-spike Qwen3.5 streaming, and O(1)-VRAM `TurboVAED` decode (up to **720p@25fps 30s / 680k tokens**, **17.9×** total VRAM reduction vs `8×233 GB`) | `70.9–132.9 GiB/GPU` (`85.1 GiB` 1-GPU 720p 15s; `104.1 GiB` 1-GPU 720p 30s) |

## Setup & Checkpoints

```bash
pip install -r requirements.txt
export PYTORCH_ALLOC_CONF=expandable_segments:True
export NCCL_NVLS_ENABLE=0
```

Download the pre-quantized 482B NVFP4 weights ([`DAGroup-PKU/RBA-MAGI-2-NVFP4`](https://huggingface.co/DAGroup-PKU/RBA-MAGI-2-NVFP4), `277.81 GiB`, 37 shards + `configs.json`) for PRO 6000, or the upstream BF16 weights (`sand-ai/MAGI-2`) for B300/Hopper, alongside the text encoder and VAEs into `ckpt/` (or set `MAGI2_CKPT_ROOT`):

```bash
# PRO 6000 pre-quantized 482B NVFP4 weights (recommended for 8x or 1x RTX PRO 6000)
hf download DAGroup-PKU/RBA-MAGI-2-NVFP4 --local-dir ckpt/RBA-MAGI-2-NVFP4

# Or upstream BF16 weights (for 8x B300 / H200)
hf download sand-ai/MAGI-2 --local-dir ckpt/base

# Shared auxiliary checkpoints (text encoder + video/audio VAEs)
hf download sand-ai/MAGI-2-TurboVAED --local-dir ckpt/turbo_vae
hf download Qwen/Qwen3.5-27B --local-dir ckpt/text_encoder
hf download Wan-AI/Wan2.2-TI2V-5B Wan2.2_VAE.pth --local-dir ckpt/vae
hf download earlab/EAR_VAE pretrained_weight/ear_vae_44k.pyt --local-dir ckpt/ear_vae
```

## Quick Start

### 1. NVIDIA B300 (8-GPU, AGY-Hybrid-ShardedKV + SparseEngine Protect104 + AGY v5 FA4 Rebalance)

```bash
# Default B300 fast mode: stack9 + AGY-Hybrid-ShardedKV (F0B0) + SparseEngine Protect104 + AGY v5 FA4 rebalance
torchrun --nproc_per_node=8 inference/pipeline/entry.py \
    --kernel-backend b300 --b300-step-cache agy_hybrid --sparse protect --b300-fa4-rebalance v5 \
    --prompt "a red fox running across fresh snow at sunrise" \
    --seconds 10 --resolution 720p --fps 25 --output output/

# Disable cache/sparse for exact bit-identical dense stack9 + AGY v5 FA4 load balancing (or I2V/R2V):
torchrun --nproc_per_node=8 inference/pipeline/entry.py \
    --kernel-backend b300 --b300-step-cache dense --sparse off --b300-fa4-rebalance v5 \
    --image assets/sample_000.jpeg --prompt-file assets/sample_000.txt --output output/
```

Use `requirements-b300.txt` in addition to the base dependencies (`flash-attn-4==4.0.0b20`; `cache-dit==1.5.1` is only needed for `--b300-step-cache s8_legacy`). The reference environment used PyTorch 2.11 with CUDA 13.0 and FlashAttention 2.8.3.post1 alongside FA4. Run one request at a time per worker group.

* **AGY-Hybrid-ShardedKV (`--b300-step-cache agy_hybrid` / `s8`, default)**: Stores only each rank's 1/8th BF16 Video KV shard (`4.33 GiB/GPU` vs `33.8 GiB/GPU` replicated, saving **`30.09 GiB/GPU`** total peak VRAM: `203.53 → 173.44 GiB`, unlocking Qwen resident encoding) and overlaps single-layer async `all_gather_into_tensor` with A/T QKV projection on skipped steps `{5, 6, 8, 9, 10, 12, 13, 14}` (`front=0, back=0`, 320 video blocks). Uses zero-`cache-dit` log-SNR $\lambda_t$ 1st-order capped extrapolation (`video_coeff=0.80, max_ratio=2.0, feedback=0.70`) + dynamic `VideoCorrection` (**`59.235s → 52.898s` / `-10.70%`** warm interleaved on 8× B300 250f; **5/5 prompts LPIPS win** `0.0912 → 0.0864`, 95% paired bootstrap CI `[-0.0071, -0.0027]`, Audio Cos `0.9723 → 0.9779`, spectral err `14.75% → 14.55%`). Alternate presets: `agy_hybrid_v070` (conservative cap), `agy_hybrid_f1b1` (336b), and `s8_legacy` (`Cache-DiT` `front=2, back=2`).
* **SparseEngine Protect104 (`--sparse auto` / `protect`, default)**: Schedules layers 6–22 at steps 3, 4, 7, 11 and layers 2–37 at step 15 (`104` visits/rank, compatible with `front=0/1/2`) using dynamic video-token interpolation between the frozen 4s (`93,600`) and 10s (`226,800`) tables (`256 <= V`, `valid <= 262,144`), plus Long Neon MoE dispatch for per-rank rows `12,289..32,767` with automatic Zero-Scatter TMA-Gather (`quack_kernels`, `MAGI2_DISABLE_QUACK=1` to opt out) and 3-way fused `mhc9_exact` post-step. Legacy `late384` and `last2` modes remain selectable.
* **AGY v5 / v4 Bit-Exact Lossless Stack (`--b300-fa4-rebalance {v5,v4,off}`, default `v5`)**: Dynamic-row `mhc9_exact` (`1..655,360` rows across all durations/resolutions), split-KV/Q async overlap on long sequences (`rows > 12,288`) + cross-step `FourierRope` cache, optional `quack` SM103 2-CTA/TMA-Gather MoE, and zero-copy `symm_mem` NVLink water-filling (`TILE_Q=32`, 3-step closed-loop rate calibration + receiver in-place Q projection + split-pointer Triton `_finish_split`), **100% bitwise identical** (`max_abs=0.0`, identical 16-step SHA256; **`120.37s → 117.72s` / `-2.20%`** on 250f dense, **`27.42s → 27.23s` / `-0.71%`** on 102f dense).
* For CPU checks run `PYTHONPATH=. python tests/b300_shapes.py` and `PYTHONPATH=. python tests/b300_backend.py` with CUDA devices hidden.

### 2. NVIDIA RTX PRO 6000 96 GB (8-GPU Zero-Offload NVFP4 Default)

PRO 6000 defaults to the pre-quantized 482B NVFP4 checkpoint [`DAGroup-PKU/RBA-MAGI-2-NVFP4`](https://huggingface.co/DAGroup-PKU/RBA-MAGI-2-NVFP4) (`277.81 GiB`, 37 shards + `configs.json`). Download it ahead of time (recommended), or let `--kernel-backend pro6000` auto-download it into `ckpt/RBA-MAGI-2-NVFP4` on first run (`MAGI2_NO_AUTO_DOWNLOAD=1` disables auto-download):

```bash
# Pre-download the Hugging Face NVFP4 weights (optional; auto-downloaded on first run if omitted)
hf download DAGroup-PKU/RBA-MAGI-2-NVFP4 --local-dir ckpt/RBA-MAGI-2-NVFP4

# 8x RTX PRO 6000 (defaults to NVFP4 via ckpt/RBA-MAGI-2-NVFP4)
torchrun --nproc_per_node=8 inference/pipeline/entry.py \
    --kernel-backend pro6000 \
    --prompt-file assets/sample_000.txt --seconds 10 --resolution 720p --fps 25 --output output/
```

### 3. Single-Card 1× RTX PRO 6000 96 GB (Two Host DRAM Modes)

Uses the same [`DAGroup-PKU/RBA-MAGI-2-NVFP4`](https://huggingface.co/DAGroup-PKU/RBA-MAGI-2-NVFP4) checkpoint (auto-detected under `ckpt/RBA-MAGI-2-NVFP4` or auto-downloaded from Hugging Face on first run):

```bash
# Mode A: Full In-Memory (zero NVMe I/O during denoising, >= 260 GB Host RAM)
torchrun --nproc_per_node=1 inference/pipeline/entry.py \
    --kernel-backend pro6000 --single-gpu --dram-mode in_memory \
    --prompt-file assets/sample_000.txt --seconds 10 --resolution 720p --fps 25 --output output/

# Mode B: 64 GB Host DRAM + Direct NVMe Streaming (<= 28 GB Host RSS)
torchrun --nproc_per_node=1 inference/pipeline/entry.py \
    --kernel-backend pro6000 --single-gpu --dram-mode nvme_64g \
    --prompt-file assets/sample_000.txt --seconds 10 --resolution 720p --fps 25 --output output/
```

### 4. NVIDIA H200 / H100 (`8× → 4× → 2× → 1× GPU`, FP8 / W4A16 & 15s / 30s Long Video)

The `hopper` backend scales full 40-layer 482B MAGI-2 down from 8×H200 to 4×, 2×, and 1×H200 and eliminates OOM on long-horizon sequences up to **720p@25fps 30s (750 frames / 679,987 tokens)**—where unchunked BF16 OOMs on 8×H200 (141 GB) at `137.9 GiB` (official requirement: `8×233 GB = 1,864 GB`):

```bash
# 8x H200 FP8 (default for 8-GPU Hopper; 70.9–80.9 GiB/GPU, up to 2.54x faster than 8x BF16 on 15s/30s)
torchrun --nproc_per_node=8 inference/pipeline/entry.py \
    --kernel-backend hopper --hopper-tier fp8_8g \
    --image assets/sample_000.jpeg --prompt-file assets/sample_000.txt \
    --seconds 30 --resolution 720p --fps 25 --output output/

# 4x H200 FP8 (2.94x short vs 8x BF16; 117.6–132.4 GiB/GPU across all 15s & 30s specs)
torchrun --nproc_per_node=4 inference/pipeline/entry.py \
    --kernel-backend hopper --hopper-tier fp8_4g \
    --image assets/sample_000.jpeg --prompt-file assets/sample_000.txt \
    --seconds 30 --resolution 720p --fps 25 --output output/

# 2x H200 W4A16 (Group-64 Zero-Bias CUTLASS + dual-slot async prefetch; 105.1 GiB/GPU on 720p 30s, 0.087 u8 drift)
torchrun --nproc_per_node=2 inference/pipeline/entry.py \
    --kernel-backend hopper --hopper-tier w4_2g \
    --image assets/sample_000.jpeg --prompt-file assets/sample_000.txt \
    --seconds 30 --resolution 720p --fps 25 --output output/

# 1x H200 Extreme (zero inter-GPU comm; 85.1 GiB on 720p@25 15s, 104.1 GiB zero-OOM on 720p@25 30s)
torchrun --nproc_per_node=1 inference/pipeline/entry.py \
    --kernel-backend hopper --hopper-tier extreme_1g \
    --image assets/sample_000.jpeg --prompt-file assets/sample_000.txt \
    --seconds 15 --resolution 720p --fps 25 --output output/
```

Audited full 40-layer 482B strict 16-step H200 long-video results (`--hopper-tier bf16_native` preserves the original 8-GPU BF16 path):

| Tier | GPUs | 540p@12.5 15s (189f) | 540p@12.5 30s (377f) | 720p@25 15s (378f) | 720p@25 30s (750f / 680k tok) |
| --- | :---: | --- | --- | --- | --- |
| `bf16_8g` (Chunked Ref) | 8×H200 | `224.5s` (`123.2G`) | `494.3s` (`123.5G`) | `1224.3s` (`130.2G`) | `3450.9s` (`132.9G`, unchunked OOMs @ `137.9G`) |
| `fp8_8g` | 8×H200 | `88.5s` (`2.54×`, `70.9G`, `22.27 dB`) | `213.8s` (`2.31×`, `71.2G`, `22.48 dB`) | `729.1s` (`1.68×`, `77.6G`, `22.60 dB`) | `2533.1s` (`1.36×`, `80.9G`, `23.19 dB`) |
| `fp8_4g` | 4×H200 | `157.4s` (`2.85×/G`, `130.8G`, `23.13 dB`) | `418.6s` (`2.36×/G`, `132.4G`, `23.68 dB`) | `1411.5s` (`1.73×/G`, `120.3G`, `26.36 dB`) | `5047.7s` (`1.37×/G`, `117.6G`, `22.53 dB`) |
| `w4_2g` | 2×H200 | `310.0s` (`2.90×/G`, `123.6G`, `20.64 dB`) | `924.8s` (`2.14×/G`, `125.9G`, `20.96 dB`) | `2861.7s` (`1.71×/G`, `119.3G`, `21.56 dB`) | `10170.7s` (`1.36×/G`, `105.1G`, `22.05 dB`, `0.087 u8`) |
| `extreme_1g` | 1×H200 | `595.7s` (`3.01×/G`, `106.0G`, `21.71 dB`) | `1681.3s` (`2.35×/G`, `104.9G`, `17.99 dB`) | `5708.8s` (`1.72×/G`, `85.1G`, `23.76 dB`) | `104.1 GiB` zero-OOM (2-step + 750f VAE `17.8s`, `17.9×` less VRAM) |

* **Key Hopper runtime env knobs**: `MAGI2_MOE_MAX_GLOBAL_TOKENS=32768`, `MAGI2_ATTN_Q_CHUNK=32768`, `MAGI2_STREAMING_TURBO_VAE=1`, `MAGI2_MAX_HBM_MOE_LAYERS` (tune resident vs pinned-host async MoE layers on 4×/2×/1×H200), `MAGI2_FP8_BOUNDARY_MOE_EACH_SIDE` (optional W8A16 boundary layers on `w4_2g`).
* For CPU verification run `PYTHONPATH=. python tests/hopper_lowgpu.py` with CUDA devices hidden.

Batch execution via [`scripts/run_demo.sh`](scripts/run_demo.sh) supports the same switches (`KERNEL_BACKEND`, `DRAM_MODE`, `QUANT_MODE`, `HOPPER_TIER`, `SPARSE_MODE`, `GPUS`).

## ComfyUI Integration & Workflows

This repository works directly as a ComfyUI custom node package (no third-party custom nodes required; wires into ComfyUI's built-in `LoadImage`, `LoadAudio`, `CreateVideo`, and `SaveVideo`):

```bash
cd /path/to/ComfyUI/custom_nodes
git clone https://github.com/DAGroup-PKU/RBA-MAGI-2.git
cd RBA-MAGI-2 && pip install -r requirements.txt
```

Drag and drop any preset workflow from [`comfyui/workflows/`](comfyui/workflows/) onto the ComfyUI canvas (see [`comfyui/README.md`](comfyui/README.md) for node reference and single-GPU vs multi-GPU `torchrun` notes):

- [`rba_magi2_t2v.json`](comfyui/workflows/rba_magi2_t2v.json) — Text-to-Video + 44.1 kHz Stereo Audio (8× B300 default, switchable to PRO 6000 / H200)
- [`rba_magi2_i2v.json`](comfyui/workflows/rba_magi2_i2v.json) — Image-to-Video + Synchronized Audio (`LoadImage` → `RBAMagi2Generate`)
- [`rba_magi2_r2v.json`](comfyui/workflows/rba_magi2_r2v.json) — Reference-to-Video (`LoadImage` + `LoadAudio` → `RBAMagi2Reference` → `RBAMagi2Generate`)
- [`rba_magi2_single_gpu_pro6000_nvfp4.json`](comfyui/workflows/rba_magi2_single_gpu_pro6000_nvfp4.json) — 1× RTX PRO 6000 96 GB NVFP4 (`nvme_64g` / `in_memory`)
- [`rba_magi2_hopper_lowgpu_30s.json`](comfyui/workflows/rba_magi2_hopper_lowgpu_30s.json) — 1–8× H200/H100 Tiered Low-GPU & Long-Video (15s / 30s)

For offline CPU validation of the ComfyUI nodes and workflow JSONs run `PYTHONPATH=. python tests/comfyui_workflow.py`.

## Key Options

| Flag | Values | Description |
| --- | --- | --- |
| `--kernel-backend` | `auto`, `b300`, `pro6000`, `hopper`, `upstream` | Hardware kernel backend (`auto` detects SM100/103, SM120, or SM90). |
| `--b300-step-cache` | `agy_hybrid` / `s8` *(default)*, `agy_hybrid_v070`, `agy_hybrid_f1b1`, `s8_legacy`, `dense`, `one`..`five` | B300 step cache (`agy_hybrid` = 1/8 sharded KV + log-SNR Lambda F0B0 `v=0.80, r=2.0, fb=0.70`; `s8_legacy` = Cache-DiT F2B2; `dense` = full 16 steps). |
| `--b300-fa4-rebalance` | `v5` *(default)*, `v4`, `off` | Bit-exact B300 FA4 NVLink load balancing (`v5` = closed-loop + in-place Q; `v4` = open-loop water-fill). |
| `--sparse` | `auto` *(default)*, `protect`, `late384`, `last2`, `off` | B300 uses Protect by default for supported S8 requests. Use `off` for dense attention. |
| `--dram-mode` | `auto`, `in_memory`, `nvme_64g` | Single-card PRO 6000 Host DRAM tier (`in_memory` = zero NVMe; `nvme_64g` = 64 GB RAM + NVMe). |
| `--quant` | `auto`, `nvfp4`, `fp8`, `w4` / `w4a16`, `bf16` | Weight precision (PRO 6000 defaults to `nvfp4`, auto-loading / auto-downloading `DAGroup-PKU/RBA-MAGI-2-NVFP4`; Hopper uses `fp8` / `w4` / `bf16`). |
| `--hopper-tier` | `auto` *(default)*, `bf16_8g`, `fp8_8g`, `fp8_4g`, `w4_2g`, `extreme_1g`, `bf16_native` | Hopper (`SM90`) GPU-count & long-video tier (`auto` resolves by GPU count & `--quant`). |
| `--resolution` / `--fps` / `--seconds` | `720p`/`540p`, `25`/`12.5`, float | Target clip geometry (supports `--image` I2V, `--reference-groups` R2V, `--samples` JSON batch). |

## Acknowledgements

We thank the open-source community for the foundational projects and engineering ideas that helped shape this repository:

- **[SGLang](https://github.com/sgl-project/sglang)** — for pioneering high-performance multimodal/diffusion serving systems, kernel engineering practices, and serving benchmarks.
- **[Cache-DiT](https://github.com/vipshop/cache-dit)** — for DiT step-caching abstractions and residual caching designs that inspired our step-cache exploration and remain supported via `--b300-step-cache s8_legacy`.
- **[SandAI MAGI-2](https://github.com/SandAI-org/MAGI-2)** and **[FlashAttention](https://github.com/Dao-AILab/flash-attention)** — for the upstream model architecture and SM90/SM100/SM103 attention kernels.

## Upstream & License

- **Upstream model & reference code**: [`SandAI-org/MAGI-2`](https://github.com/SandAI-org/MAGI-2) (`bb7cae9`).
- **Pre-quantized NVFP4 checkpoint**: [`DAGroup-PKU/RBA-MAGI-2-NVFP4`](https://huggingface.co/DAGroup-PKU/RBA-MAGI-2-NVFP4).
- **License**: Original [`LICENSE`](LICENSE) (MAGI Model Community License Agreement v1.0), [`NOTICE`](NOTICE), and [`THIRD_PARTY_LICENSES.md`](THIRD_PARTY_LICENSES.md) are preserved in full.
