# RBA-MAGI-2 for ComfyUI

Native ComfyUI custom nodes and ready-to-import workflows for the 482B audio-video diffusion transformer **RBA-MAGI-2**, supporting **T2V**, **I2V**, **R2V**, single-card **1× RTX PRO 6000 96 GB NVFP4**, tiered **1/2/4/8× H200/H100 (up to 30s)**, and **8× NVIDIA B300**.

All bundled workflows wire directly into ComfyUI's built-in `LoadImage`, `LoadAudio`, `CreateVideo`, and `SaveVideo` nodes — **no third-party custom nodes are required**.

## Installation

Clone or symlink this repository into `ComfyUI/custom_nodes/RBA-MAGI-2`:

```bash
cd /path/to/ComfyUI/custom_nodes
git clone https://github.com/DAGroup-PKU/RBA-MAGI-2.git
cd RBA-MAGI-2
pip install -r requirements.txt
# On NVIDIA B300 / B200, also install:
# pip install -r requirements-b300.txt
```

Download checkpoints into `ckpt/` inside the repo (or point `MAGI2_CKPT_ROOT` / the `ckpt_root` field on `RBAMagi2Config` to your checkpoint directory); see the root [`README.md`](../README.md#setup--checkpoints) for exact Hugging Face download commands.

Restart ComfyUI. The nodes appear under the **`RBA-MAGI-2`** category.

## Custom Nodes

| Node | Display Name | Purpose |
| --- | --- | --- |
| `RBAMagi2Config` | **RBA-MAGI-2 Model Config** | Selects `kernel_backend` (`auto`, `pro6000`, `hopper`, `b300`, `upstream`), `num_gpus` (`1..8`), `dram_mode` (`in_memory` / `nvme_64g`), `quant_mode`, `hopper_tier`, B300 step-cache / sparse / FA4 rebalance flags, and optional `ckpt_root`. |
| `RBAMagi2Reference` | **RBA-MAGI-2 Reference Media** | Chainable builder for multi-slot R2V references (`IMAGE`, `AUDIO`, `video_path`, `image_path`, `audio_path`) in slot order (`ref_1`, `ref_2`, …). |
| `RBAMagi2Generate` | **RBA-MAGI-2 Generate (Audio-Video)** | Runs T2V / I2V / R2V generation and outputs native ComfyUI `IMAGE` (`[T, H, W, 3]`), 44.1 kHz stereo `AUDIO`, `fps` (`FLOAT`), and the saved `mp4_path` (`STRING`). |
| `RBAMagi2Unload` | **RBA-MAGI-2 Unload Cache** | Optional passthrough node that releases cached in-process single-GPU pipeline memory. |

## Ready-to-Import Workflows

Drag and drop any JSON file from [`comfyui/workflows/`](workflows/) directly onto the ComfyUI canvas:

| Workflow | Mode | Recommended Hardware |
| --- | --- | --- |
| [`rba_magi2_t2v.json`](workflows/rba_magi2_t2v.json) | Text-to-Video + 44.1 kHz Stereo Audio | 8× B300 default (`agy_hybrid` + `Protect104` + `v5`); switchable to 1–8× PRO 6000 / H200 |
| [`rba_magi2_i2v.json`](workflows/rba_magi2_i2v.json) | Image-to-Video + Audio (`LoadImage` → `RBAMagi2Generate`) | `auto` (1–8× PRO 6000 / H200 / B300) |
| [`rba_magi2_r2v.json`](workflows/rba_magi2_r2v.json) | Reference-to-Video (`LoadImage` + `LoadAudio` → `RBAMagi2Reference`) | `auto` (1–8× PRO 6000 / H200 / B300) |
| [`rba_magi2_single_gpu_pro6000_nvfp4.json`](workflows/rba_magi2_single_gpu_pro6000_nvfp4.json) | Single-GPU 482B NVFP4 (`nvme_64g` / `in_memory`) | 1× RTX PRO 6000 96 GB (`SM120`) |
| [`rba_magi2_hopper_lowgpu_30s.json`](workflows/rba_magi2_hopper_lowgpu_30s.json) | Tiered Low-GPU & Long-Video (15s–30s) | 1× / 2× / 4× / 8× H200 / H100 (`SM90`) |

## Execution Modes (Single-GPU vs Multi-GPU)

- **`num_gpus = 1` (`execution_mode = auto` / `in_process`)**: Loads the single-GPU pipeline directly inside ComfyUI (`SingleCardPro6000Pipeline` or `HopperLowGPUPipeline` `extreme_1g`) and optionally keeps it resident across prompts (`keep_model_loaded = true`).
- **`num_gpus = 2 / 4 / 8` (`execution_mode = auto` / `torchrun_subprocess`)**: Automatically launches `torchrun --nproc_per_node=<num_gpus> inference/pipeline/entry.py` on an ephemeral localhost rendezvous port, saves the muxed MP4 under ComfyUI's `output/rba_magi2/` folder, and returns decoded `IMAGE` + `AUDIO` tensors to downstream ComfyUI nodes.
- To isolate GPU memory completely on a 1-GPU machine (so VRAM is 100% freed back to ComfyUI after each clip), set `execution_mode = torchrun_subprocess`.
