# Clips with different settings in one run

Every clip has its own prompt, size, length, steps, seed and sampler. The clips share the reading from the SSD. If only prompts or seeds differ, [Several clips in one run](several-clips.md) is simpler.

**File:** `magi2_home_generations.json`, with two clips: 5 seconds at 896×512 and 8 seconds at 640×368

## Steps

Open the workflow, change what you like and press Run. To add a clip, copy a *Generation* with its prompt and latent, paste with Ctrl+Shift+V, which keeps the wires, and connect it to *Run Together*.

To build your own:

1. Add one *MAGI-2 Home Generation* for each clip. It has the inputs of *KSampler* and computes nothing by itself.
2. Give each its own *MAGI-2 Home Empty Latent* and *MAGI-2 Home Text Encode*.
3. Connect all to *MAGI-2 Home Run Together*. A new slot appears when the last one is connected.
4. Connect `latents` to one *MAGI-2 Home Decode*. It decodes all clips.
5. Press Run. If one clip fails, the others go on, and the report says why.

Every clip can have its own LoRAs. The memory settings of the first clip's *Load Model* count for all. Clips with another model file run after the others; we have not tested that yet. *Generation* takes no references: for them, use [one clip per run](references.md).

| Node | Inputs like |
|---|---|
| *Generation* | *KSampler* |
| *Generation (Advanced)* | *KSampler (Advanced)*, with bits, shifts, `noise`, `sampler` and `sigmas` |
| *Generation (Custom)* | *SamplerCustomAdvanced*, with *for KSampler* |

## Settings that matter

| Setting | Node | What to do |
|---|---|---|
| `at_once` | *Run Together*, advanced | 0: the number that is fastest and fits on the card. A number you type is tried first; if the card gets full, fewer clips are computed at once. When one clip is finished, the next one starts |

## The same clip as alone?

Yes, with three exceptions, where a clip can differ a little:

- What all clips need does not fit in memory. The report says so.
- The sampler is *dpm_adaptive*.
- `bits` is `rise`.

## Time

Two clips, 5 seconds at 896×512 and 3 seconds at 640×368, read 28% less from the SSD together than one after the other. The slower your SSD, the more time this saves. Both were identical to the same clips made alone.

## What goes wrong most often

- **"The card ran out of memory. Set at_once to a smaller number, or choose smaller or shorter clips."** Set `at_once` to 1 to compute one after the other.
