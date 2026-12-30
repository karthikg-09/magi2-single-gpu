# Several clips in one run

Clips from several prompts or several seeds. The files are loaded once, and clips that fit on the card together share the reading from the SSD.

**File:** `magi2_home_several_prompts.json`

## Steps

**Several prompts**

1. In *MAGI-2 Home Text Encode (Several Prompts)*, choose the number of `prompts` and fill every box.
2. Press Run. Every prompt becomes its own video.

**One prompt, several seeds**

1. Open [Text to video](text-to-video.md).
2. In *MAGI-2 Home Empty Latent*, set `batch_size` to the number of clips. They get `seed`, `seed` + 1 and so on.

**Prompts from other nodes:** connect one *Text Encode* per prompt to *MAGI-2 Home Join Texts*.

## Settings that matter

| Setting | Node | What to do |
|---|---|---|
| `prompts` | *Text Encode (Several Prompts)* | 2 to 32. For more, use *Join Texts* |
| `batch_size` | *Empty Latent* | The number of clips from one prompt. With several prompts, leave it: every prompt gets its clip |
| `seed` | *Sampler* | The seed of the first clip |

All clips have the same size, length, steps, first picture, sound and references. If these must differ, use [Clips with different settings](different-clips.md). With another sampler than *euler*, or `cfg` above 1, they are computed one after the other. Each further clip at 896×512 needs 2.84 GB of card memory; what does not fit runs in the next round.

## Time

5 seconds, at 896×512 unless noted:

| PC | Clips | One alone | In one run, per clip |
|---|---|---|---|
| RTX 5090, 24 GB used, 32 GB of RAM, SSD 3.5 GB/s | 4 | 6 min 56 s | 2 min 11 s |
| The same PC, 6 steps with [Alissonerdx's LoRA](lora-6-steps.md) | 4 | 3 min 45 s | 1 min 10 s |
| The same with an SSD at 11.4 GB/s, 6 steps with the LoRA | 4 | 1 min 16 s | 49 s |
| RTX PRO 4000, 24 GB of RAM, SSD 7.4 GB/s, 640×368 | 4 | — | 2 min 42 s |
| A40, 50 GB of RAM, SSD 13 GB/s | 2 | 8 min 11 s | 7 min 8 s |

With several reference pictures, [set `image_scale` to 0.5](references.md#time): it saves much time.

The slower the SSD, the more you save. [Time estimate](time-estimate.md) shows the best number for your PC.

## The same clip as alone?

Clips that are computed together also share the choice of the experts that get more bits. They come out as good as alone, but not as the same clip: details and movements can differ. For the same clip as alone, use [*Generation* and *Run Together*](different-clips.md). Where the clips are computed one after the other, as on the A40, each is the clip that it would be alone. The [report](../reference/report.md) shows which happened.

## What goes wrong most often

- **The clips are computed one after the other.** Use *euler* and `cfg` 1 with all steps, or [*Run Together*](different-clips.md), which shares the reading with any settings.
