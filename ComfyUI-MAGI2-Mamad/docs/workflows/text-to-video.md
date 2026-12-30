# Text to video

Start here. A prompt becomes a clip with sound.

**File:** `magi2_home_t2v.json`

## Steps

1. Under *Templates*, choose *ComfyUI-MAGI2-Mamad* and `magi2_home_t2v`.
2. Write the prompt in *MAGI-2 Home Text Encode*.
3. Press Run.

## The prompt

Write what happens, one thing after the other. Then write what the camera does and what one hears. Put speech in quotation marks. This prompt made the [fox](../../samples/README.md#fox-in-the-snow):

> A red fox crosses fresh snow in morning light. The camera tracks its paws. Snow crunches with each step.

`{day|night}` picks one of the words at random.

## Settings that matter

| Setting | Node | What to do |
|---|---|---|
| `seconds` | *Empty Latent* | Start with 5, the length of nearly all our tests. Then try longer ones: [the longest for your card](../your-pc.md#the-longest-clip) |
| `width`, `height` | *Empty Latent* | 896 and 512 are tested most. 640 and 368 are faster, but small faces break. For people far from the camera, use 896×512. For an upright clip, swap them. For more detail, see [1280×720](720p.md) |
| `seed` | *Sampler* | Another number gives another clip. Try a few before you change the prompt |

Keep 16 steps: the model is made for them. [All settings](../reference/settings.md)

## Time

5 seconds at 896×512 took 3 min 45 s on an RTX 4090. An RTX 5090 with 32 GB of RAM took 2 min 11 s. [All times](../results.md#clips)

## The preview

After every step, the sampler plays the clip as it is so far, several clips side by side. This works without any extra file, with a small, soft picture.

For a sharper one, put [lighttaew2_2.safetensors](https://huggingface.co/lightx2v/Autoencoders/blob/main/lighttaew2_2.safetensors) (46 MB) in `models/vae_approx` and restart ComfyUI.

To switch it off, set *Live preview method* in ComfyUI's settings to `none`.

## Example

[Station](../../samples/README.md#station), [fox](../../samples/README.md#fox-in-the-snow) and [moose](../../samples/README.md#the-same-at-896512)

## What goes wrong most often

- **A fast turn breaks.** Try another seed, or describe a slower movement.
- **Writing is misspelled.** Leave signs and labels out of the prompt.
- **Something happens although the prompt forbids it.** In our chess scene, a man touched the pieces. Try another seed.
