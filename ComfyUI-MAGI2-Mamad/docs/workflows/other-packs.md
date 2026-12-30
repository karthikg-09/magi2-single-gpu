# With other MAGI-2 nodes

For workflows that already use [MAGI-2-ComfyUI](https://github.com/alisson-anjos/MAGI-2-ComfyUI) by Alissonerdx or [ComfyUI-MAGI2Wrapper](https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper) by mesmerlord.

**File:** `magi2_home_with_magi2_comfyui.json`

## Steps

1. Install MAGI-2-ComfyUI, with its VAE file `Wan2.2_VAE.pth`.
2. Open the workflow and choose a picture in *Load Image*.
3. Press Run. Prompt and reference go through nodes of MAGI-2-ComfyUI, the clip is made by our sampler.

## What fits

| From the other packs | Into our nodes |
|---|---|
| encoded text | `positive` of our samplers |
| references | `references` of *Text Encode* and *Encode References* |
| encoded references | `ref_latents` of our samplers |
| encoded first picture | `first_frame` of *Empty Latent* |
| `samples` | *MAGI-2 Home Decode* |

| From our nodes | Into the other packs |
|---|---|
| encoded text | their samplers |
| `samples` | their decoders |

The `model` wires do not fit. But *MAGI-2 Home Load Model* opens [Alissonerdx's QTIP file and 4-bit file](../weights.md).

## Settings that matter

The same as in [Text to video](text-to-video.md#settings-that-matter).

## Time

Our sampler sets the time. [Results](../results.md#clips)

## What goes wrong most often

- **Red nodes when the workflow opens.** MAGI-2-ComfyUI is not installed.
- **"The text was encoded with references, but this sampler gets none."** Connect the encoded references to `ref_latents`.
