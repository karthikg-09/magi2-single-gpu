# 30 seconds at 1280×720

One clip in one go, not joined from shorter ones. Three things make it faster: 8 steps with Alissonerdx's LoRA, the first six at a smaller size, and Mamad-Attn. **Experimental.**

**File:** `magi2_home_30_seconds.json`

## Steps

1. Download [Alissonerdx's LoRA v3](lora-6-steps.md#steps) into `models/loras`.
2. Open the workflow and press Run.
3. Next, write [your own prompt](text-to-video.md).

## What happens

| Steps | Size | Attention |
|---|---|---|
| 1 | 640×368 | full |
| 2 to 6 | 960×544 | Mamad-Attn |
| 7 and 8 | 1280×720 | Mamad-Attn |

The first steps decide what happens in the clip, the last ones add the detail.

## Settings that matter

| Setting | Node | What to do |
|---|---|---|
| `seconds` | *Empty Latent* | 30. Shorter is faster |
| `small_steps`, `scale` | the two *Small Steps* | 1 and 0.5, then 6 and 0.75. `small_steps` counts from the start of the clip, so the node with 6 makes steps 2 to 6. Their order does not matter |
| `method`, `first_step` | *Attention* | `mamad`, 2. `first_step` counts all steps, also the small ones |
| `strength_model`, `skip_layers` | *Load LoRA* | 0.8 and `0,1` |
| `steps` | *Sampler (Advanced)* | 8, with *euler* |
| `bits` | *Sampler (Advanced)* | `1.58*8`. With a LoRA, `auto` takes 2 bits and reads more from the SSD. If you see coloured streaks, try `auto` |

## Time

10 min 39 s on an RTX 5090, from Run to the finished MP4. It used the card's whole 32 GB, up to 84 GB of RAM and an SSD at 12.2 GB/s. [Time estimate](time-estimate.md) calculates it for your PC.

## Smaller first steps in other clips

Connect *MAGI-2 Home Small Steps* between *Load Model* and the sampler, and the Wan 2.2 VAE to its `vae`. The defaults make 4 steps at 0.75 times the width and height.

- **More small steps:** faster, and a little softer.
- **`scale` 0.5:** in our test, it damaged fine details. The workflow uses it for step 1 only.
- **Two sizes:** connect the node twice, as in the workflow.

[All settings](../reference/settings.md#magi-2-home-small-steps)

## Try it on your card

Not tested yet with 30 seconds: less than 94 GB of RAM, less than 32 GB of card memory, and RTX 30 and 40 cards. [Tell us your time](https://github.com/mamad8c/ComfyUI-MAGI2-Mamad/issues), and what you see.
