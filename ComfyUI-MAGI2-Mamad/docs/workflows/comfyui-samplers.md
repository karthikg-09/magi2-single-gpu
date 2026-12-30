# ComfyUI's own samplers

For workflows built on *KSampler*, *SamplerCustomAdvanced* or other sampler nodes. If you have no such workflow, use [Text to video](text-to-video.md).

**Files:** `magi2_home_ksampler.json` with *KSampler*, `magi2_home_custom_sampler.json` with *SamplerCustomAdvanced*

## Steps

Both workflows are ready to run. In your own workflow:

1. Connect *MAGI-2 Home Load Model* to *MAGI-2 Home for KSampler*.
2. Connect its `MODEL` to your sampler. Its `CLIP` fits *CLIP Text Encode*.
3. Make the latent with *MAGI-2 Home Empty Latent*.
4. In *KSampler*, choose *euler*, *simple*, 16 steps and `cfg` 1.
5. Decode with *MAGI-2 Home Decode*. Or use *Separate AV Latent*, *VAE Decode* and *VAE Decode Audio*, the last one with `audio_vae`.

## Settings that matter

| Setting | Node | What to do |
|---|---|---|
| `sampler_name` | your sampler | *euler* is the model's own. *heun* and others that ask twice per step take twice as long |
| `cfg` | your sampler | 1. Any other value doubles the time and uses the negative prompt |
| `quality` | *for KSampler* | Bits per weight, as in [our sampler](../reference/settings.md#magi-2-home-sampler) |

## Our node with the same settings

*MAGI-2 Home Sampler (Advanced)* has the inputs of *KSampler (Advanced)*: start and end step, leftover noise, `cfg`. It also takes your own `noise`, `sampler` and `sigmas`, and gives a [report](../reference/report.md).

## Time

With *euler*, as in [text to video](text-to-video.md#time): the steps are the same.

## What goes wrong most often

- **The seed gives another clip than *MAGI-2 Home Sampler*.** ComfyUI makes the noise in another way. Both are right.
- **The clip stands still at the end.** *VAE Decode* keeps two frames that *MAGI-2 Home Decode* removes.
- **Noise stays in the clip.** *dpm_fast* and *dpm_adaptive* are not made for this kind of model. Choose *euler*.
