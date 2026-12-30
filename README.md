# MAGI-2 on a single GPU

Generate video with sound from a text prompt with [MAGI-2](https://huggingface.co/sand-ai/MAGI-2), a 482B open-weights model, on one GPU.

- **Faster clips**: 5 seconds of video in under 3 minutes instead of 4 min 10 s, without a LoRA
- **One command** from prompt to MP4, and one to download all models
- **Faster RBA-MAGI-2**: its expert layers run 2.6 times as fast on a single GPU

| Street dance | Holi | Rain duel |
| --- | --- | --- |
| [![Street dance](samples/street_dance.jpg)](samples/street_dance.mp4) | [![Holi](samples/holi.jpg)](samples/holi.mp4) | [![Rain duel](samples/rain_duel.jpg)](samples/rain_duel.mp4) |

896×512, 25 fps, with sound. Click a picture for the video. The prompts are in [`prompts`](prompts).

## Results

One RTX PRO 6000 (96 GB) with 270 GB of RAM. 5-second clips at 25 fps with sound, 4-bit experts. Time from prompt to MP4, with the model already loaded.

| Size | Steps | Time |
| --- | ---: | ---: |
| 896×512 | 16 | 4 min 10 s |
| 896×512 | **10** | **2 min 38 s – 2 min 51 s** |
| 1280×720 | **10** | **7 min 50 s – 7 min 59 s** |

16 steps is MAGI-2's default. Similarity (SSIM) of the faster clips to it, with the same seed: Holi 0.85, rain duel 0.80, street dance 0.70.

## Requirements

- Linux and an NVIDIA GPU with driver 580 or newer
- 340 GB of disk space, on an NVMe SSD
- [ComfyUI](https://github.com/Comfy-Org/ComfyUI) with its Python environment

Tested with Python 3.12, PyTorch 2.14.1 (CUDA 13.0) and ComfyUI 0.50.0.

## Install

```bash
git clone https://github.com/karthikg-09/magi2-single-gpu
export REPO=$PWD/magi2-single-gpu COMFY=/path/to/ComfyUI

cd $COMFY/custom_nodes
git clone https://github.com/mamad8c/ComfyUI-MAGI2-Mamad
cd ComfyUI-MAGI2-Mamad
git checkout a65aff0
git apply $REPO/patches/magi2-mamad-10-steps.patch

pip install huggingface_hub
python $REPO/download.py --comfy $COMFY
```

## Models

All files are in [kg-09/magi2-single-gpu](https://huggingface.co/kg-09/magi2-single-gpu) on Hugging Face (338 GB). `download.py` puts them in place. To do it by hand, keep the folders under `ComfyUI/models`:

| File | Size |
| --- | ---: |
| [diffusion_models/magi2_experts_1bit.safetensors](https://huggingface.co/kg-09/magi2-single-gpu/resolve/main/diffusion_models/magi2_experts_1bit.safetensors) | 60.7 GB |
| [diffusion_models/magi2_experts_2bit.safetensors](https://huggingface.co/kg-09/magi2-single-gpu/resolve/main/diffusion_models/magi2_experts_2bit.safetensors) | 118.7 GB |
| [diffusion_models/magi2_experts_2bit_to_4bit.safetensors](https://huggingface.co/kg-09/magi2-single-gpu/resolve/main/diffusion_models/magi2_experts_2bit_to_4bit.safetensors) | 119.4 GB |
| [diffusion_models/magi2_trunk_int8.safetensors](https://huggingface.co/kg-09/magi2-single-gpu/resolve/main/diffusion_models/magi2_trunk_int8.safetensors) | 19.3 GB |
| [text_encoders/qwen3.5_27b_w4a8_int.safetensors](https://huggingface.co/kg-09/magi2-single-gpu/resolve/main/text_encoders/qwen3.5_27b_w4a8_int.safetensors) | 18.3 GB |
| [vae/wan2.2_vae.safetensors](https://huggingface.co/kg-09/magi2-single-gpu/resolve/main/vae/wan2.2_vae.safetensors) | 1.4 GB |
| [magi2/ear_vae.pyt](https://huggingface.co/kg-09/magi2-single-gpu/resolve/main/magi2/ear_vae.pyt) | 0.6 GB |

## Usage

```bash
python $REPO/generate.py --comfy $COMFY --prompt $REPO/prompts/rain_duel.txt --out duel.mp4
```

| Option | Default | |
| --- | --- | --- |
| `--steps` | 10 | 10 is faster, 16 is MAGI-2's default |
| `--width`, `--height` | 896, 512 | up to 1280×720 |
| `--seconds` | 5 | |
| `--fps` | 25 | 12.5 or 25 |
| `--seed` | 42 | |
| `--bits` | 4 | bits per expert weight, 1 to 4. Lower needs less memory |
| `--ram-gb` | 0 | RAM for the experts. 0 is automatic |

## How it is faster

MAGI-2 computes a clip in 16 steps. This repository uses 10: it keeps steps 1 to 6, 9, 12, 15 and 16 of the same schedule and covers the gaps with a second-order update (DPM-Solver++ 2M), computed separately for picture and sound.

## RBA-MAGI-2 with a faster single-GPU mode

[`rba-magi-2`](rba-magi-2) runs without ComfyUI. It contains [RBA-MAGI-2](https://github.com/DAGroup-PKU/RBA-MAGI-2) with these changes to its single-GPU mode on an RTX PRO 6000:

- runs the 4-bit weights directly instead of expanding them to 16 bits
- keeps the fused mixing kernel on for long clips (`MAGI2_SINGLE_FUSED_MHC=0` turns it off)
- loads the next experts while attention runs
- compiles the kernels as C++20, which PyTorch 2.14 needs. With C++17 they fail to compile and slower code runs instead

| One expert layer, 30,800 tokens, random input | Time | Peak memory |
| --- | ---: | ---: |
| Before | 917 ms | 23.4 GiB |
| **With the changes** | **350 ms** | **11.7 GiB** |

It needs 260 GB of RAM and its own [NVFP4 weights](https://huggingface.co/DAGroup-PKU/RBA-MAGI-2-NVFP4) (298 GB):

```bash
cd $REPO/rba-magi-2
pip install -r requirements.txt
hf download DAGroup-PKU/RBA-MAGI-2-NVFP4 --local-dir ckpt/RBA-MAGI-2-NVFP4

torchrun --nproc_per_node=1 inference/pipeline/entry.py \
    --kernel-backend pro6000 --single-gpu --dram-mode in_memory --no-enhance \
    --prompt-file ../prompts/rain_duel.txt --seconds 5 --resolution 540p --fps 25 --output output/
```

All options and the other files it needs are in its [README](rba-magi-2/README.md).

## License

Non-commercial use only, under the [MAGI Model Community License Agreement](LICENSE). See [NOTICE](NOTICE). This is not an official Sand AI project.

## Credits

Thanks to Sand AI (MAGI-2), mamad8c (ComfyUI-MAGI2-Mamad), DAGroup-PKU (RBA-MAGI-2) and Tela (the choice of steps).
