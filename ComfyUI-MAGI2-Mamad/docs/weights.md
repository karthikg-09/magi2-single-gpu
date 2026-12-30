# Which weights?

If you already have a weight file by Alissonerdx, start with it: you save the download of 318 GB.

| I have | Choose as `model` in *Load Model* | Size |
|---|---|---|
| no weights yet | `magi2_1-2-4bit.safetensors` | 318 GB |
| Alissonerdx's QTIP file | `magi2_qtip_2bit.safetensors` | 137 GB |
| Alissonerdx's 4-bit file | `magi2_w4a8_int.safetensors` | 275 GB |

The QTIP file is smaller, so you start with less download. Ours reads less per step and is closer to the original model, above all in sound.

## Use Alissonerdx's file

1. Put it, or a link to it, in `models/diffusion_models`. The folder with the same file in parts works too. You also need the other three files of the [README](../README.md#your-first-clip): text encoder, `wan2.2_vae` and `ear_vae.pyt`.
2. Open `magi2_home_t2v` and choose the file as `model` in *MAGI-2 Home Load Model*. Leave `trunk` at `auto`.
3. Press Run.

## What is different

| | Our file | QTIP file | 4-bit file |
|---|---|---|---|
| Bits per expert weight | 1.58 on average, chosen for every expert and step | 2 for all | 4 for all |
| `quality`, `bits`, `min_bits` | work | change nothing | change nothing |
| Read per step, with 32 GB of RAM | about 80 to 90 GB | about 114 GB | about 250 GB |

**The QTIP file** took 4 min 32 s for 5 seconds at 896×512 on an RTX 4090 with 61 GB of RAM and an SSD at 7.3 GB/s; our file took 3 min 45 s. With an SSD at 3.5 GB/s, we calculate 9 to 10 minutes. Several prompts in one run, [clips with different settings](workflows/different-clips.md) and LoRAs run with it, too. Our clip with their 6-step LoRA at 640×368 failed: a man appeared out of nowhere, and a face broke.

**Alissonerdx's 4-bit file runs too:** 5 seconds at 896×512 in 5 min 31 s on an RTX 5090 with 24 GB in use, 32 GB of RAM and an SSD at 11.5 GB/s; our file took 2 min 11 s. It reads three times as much per step as our file, so it needs a fast SSD: with 3.5 GB/s, we calculate about 20 minutes.

Use 896×512 or larger with these files: at 640×368, small faces broke in a few frames.

Something else with these files, such as 1280×720? Try it, and [tell us what happens](https://github.com/mamad8c/ComfyUI-MAGI2-Mamad/issues).

## Change to our file later

Download `magi2_1-2-4bit.safetensors` with the command in the [README](../README.md#your-first-clip) and choose it as `model`. The same seed then gives another clip.
