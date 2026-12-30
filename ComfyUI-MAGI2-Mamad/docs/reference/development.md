# Development

## Files

| Place | Content |
|---|---|
| `nodes.py` | *Load Model*, *Load LoRA*, *Text Encode*, *Decode*, the sampler of version 1 |
| `nodes_estimate.py`, `web/estimate.js`, `web/panel.js` | *Time Estimate* |
| `engine/official.py` | the samplers, *for KSampler*, *Empty Latent* |
| `engine/texts.py` | several prompts |
| `engine/inputs.py`, `engine/references.py` | first and last picture, own sound, references |
| `attention_node.py`, `engine/sparse.py`, `engine/mamad.py`, `engine/mamad_any.py`, `engine/mamad_check.py` | *Attention*: Spark, Sol and Mamad-Attn |
| `engine/frames.py`, `engine/ear_vae.py`, `engine/rescue.py` | decoding pictures and sound, saving a clip whose decoding failed |
| `engine/session.py` | one run: checks, planning, new tries, what stays in RAM |
| `engine/settings.py`, `engine/plan.py` | what fits the PC, bits per step |
| `engine/parts.py` | a clip computed in pieces |
| `engine/small.py` | the first steps at a smaller size |
| `engine/loader.py`, `engine/pieces.py` | choosing and reading the experts |
| `engine/model.py`, `engine/trunk.py`, `engine/lora.py` | the layers, those that wait in RAM, LoRAs |
| `engine/kernels.py`, `engine/experts.py`, `kernels/` | the card's programs and their sources |
| `engine/estimate.py`, `engine/measure.py` | the formula of the time estimate, *Measure this PC* |
| `engine/alisson.py` | wires to the two other MAGI-2 packs |
| `engine/one_size.py`, `engine/qtip.py` | reading Alissonerdx's weights |
| `engine/generations.py`, `engine/together.py` | clips with different settings in one run |
| `engine/selftest.py`, `engine/report.py`, `engine/system.py` | self-test, report, differences between Linux and Windows |
| `web/messages.js` | messages on the page |
| `web/docs/` | the help pages of the nodes |

## Tests

Run them in the folder of the pack, with ComfyUI's Python. Only `test_sound.py` needs a model file.

| Test | Needs |
|---|---|
| `python tests/test_alisson.py` | |
| `python tests/test_clips.py` | |
| `python tests/test_estimate.py` | |
| `python tests/test_estimate_node.py` | |
| `python tests/test_lora.py` | |
| `python tests/test_attention.py` | |
| `python tests/test_last.py` | |
| `python tests/test_plan.py` | |
| `python tests/test_parts.py` | |
| `python tests/test_repeat.py` | |
| `python tests/test_ready.py` | |
| `python tests/test_frames.py COMFYUI` | ComfyUI's folder |
| `python tests/test_rescue.py COMFYUI` | ComfyUI's folder |
| `python tests/test_sound.py COMFYUI ear_vae.pyt` | ComfyUI's folder and the sound decoder |
| `python tests/test_files.py FOLDER` | an empty folder |
| `python tests/test_trunk.py FOLDER` | an empty folder |
| `python tests/test_loader.py FOLDER` | an empty folder, for a made-up weights file |
| `python tests/test_session.py FOLDER` | the folder that `test_loader.py` filled |
| `python tests/test_together.py FOLDER` | the same folder |
| `python tests/test_race.py FOLDER` | the same folder, and 2 GB of the card |
| `python tests/card_check.py` | the card, for about two minutes |
| `python tests/windows_check.py` | the card. Also runs on Linux |

## Building the kernels

Only after a change in `kernels/`. It needs Linux, gcc, mingw-w64, PyTorch with Triton and the CUDA toolkit 12.8 or newer:

```bash
sh kernels/build.sh /path/to/nvcc
```

## Repeating our times

1. Restart ComfyUI.
2. Open `magi2_home_t2v` and enter the prompt of a [sample](../../samples/README.md). Leave every other setting as it is: seed 42, 16 steps, 896×512, 5 seconds, `quality` at `balanced`.
3. Press Run. Our times run from this moment to the finished MP4.
4. Compare the step times and the SSD speed in the [report](report.md) with [Results](../results.md#clips).

For "24 GB" on a card with 32 GB, another program held the rest. A container limited the RAM.
