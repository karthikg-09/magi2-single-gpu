# 6 steps with Alissonerdx's LoRA

This LoRA by Alissonerdx (work in progress) lets MAGI-2 finish in 6 steps instead of 16. It is a fast preview, not equal to 16 steps: shadows get darker, and some clips fail.

**File:** `magi2_home_lora_6_steps.json`

## Steps

1. Download [magi2_dmd2_v3_4-6step_WIP_g0042.safetensors, 184 MB](https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/resolve/362e27c6d2750dec5cdbe06752180253da6315e7/loras/magi2_dmd2_v3_4-6step_WIP_g0042.safetensors) into `models/loras`. Our clips with `skip_layers` at `0,1` were made with this first version of the file. The [current one](https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/tree/main/loras), 113 MB, has the same name and lacks layers 0, 1, 38 and 39.
2. Open the workflow. In *MAGI-2 Home Load LoRA*, check the two settings below.
3. Press Run.

## Settings that matter

| Setting | Node | What to do |
|---|---|---|
| `strength_model` | *Load LoRA* | 1 |
| `skip_layers` | *Load LoRA* | `0,1`: the LoRA then leaves these layers of the model unchanged |
| `steps` | *Sampler* | 6, with *euler* |
| `min_bits` | *Load Model*, advanced | Leave it at `auto`: every expert then gets at least 2 bits. With 1 bit, coloured streaks lay over the people. If you type `bits` yourself, set it to 2: `auto` does not change your bits |

At 1280×720 use 6 steps, too. With 4 steps, both clips of our street market failed: a person appeared twice, a cake smeared. 4 steps also failed in a crowd at 896×512.

With the LoRA's layers 0 and 1, all four 6-step clips of our street market failed; without these two layers, both looked right. Over all scenes, six of our seven clips looked right without them; a fast dance failed.

## Time

An RTX 5090 with 24 GB in use, 32 GB of RAM and an SSD at 3.5 GB/s took 3 min 45 s for 5 seconds at 896×512; 16 steps took 6 min 56 s. [Four prompts in one run](several-clips.md) took 1 min 10 s per clip. With an SSD at 11.4 GB/s, it was 1 min 16 s for one clip and 49 s per clip for four. [Time estimate](time-estimate.md) calculates it for your PC.

## What we saw

With `skip_layers` at `0,1`, these clips looked right, each made alone: a moose, a chess game, two of a crowded station and two of a street market. In a fast dance, the turns skip. We judged still frames, not the sound.

Two runs of four prompts were made without layers 0, 1, 38 and 39; five of the eight clips looked right. In the others, a second man wore the same suit, a fox had five legs in some frames, and a boy walked towards the camera instead of running across. [Results](../results.md#what-was-judged)

## Other LoRAs

Alissonerdx's newer v4, `magi2_dmd2_v4_4-6step_WIP_g0120`, loads completely. In our tests with 6 steps its clips were darker than with v3.

*MAGI-2 Home Load LoRA* takes LoRAs made for MAGI-2. Put several in a row to combine them. The weights file is not changed. For ComfyUI's *KSampler*, use *MAGI-2 Home Load LoRA (KSampler)*.

## What goes wrong most often

- **Too much black, or people change.** Lower `strength_model`.
- **A person appears twice in a crowd.** Try another seed, or 16 steps without the LoRA.
- **Very fast turns can break with 6 steps.** If they do, try another seed or 16 steps.
- **Several clips in one run stop before the first step,** for example with "not enough values to unpack". This is a fault in version 2.1.0. Update to 2.1.1: run `git pull` in `custom_nodes/ComfyUI-MAGI2-Mamad` and restart ComfyUI.
- **"… is not a LoRA for MAGI-2"** The file was made for another model.
