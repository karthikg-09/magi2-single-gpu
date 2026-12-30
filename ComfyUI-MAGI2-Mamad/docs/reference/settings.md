# Every setting

The defaults work as they are. ComfyUI shows the same texts beside each node: select it and press *i*. Times are for 5 seconds at 896×512, unless noted. ᴬ marks advanced inputs, which ComfyUI hides until you open them.

**Which setting changes what**

| I want | Setting | Price |
|---|---|---|
| more precise experts | `quality` at `best`, or `bits` | more GB read per step |
| faster steps | `ram_gb` higher | RAM |
| less RAM used | `ram_gb` lower | slower steps with a slow SSD |
| less card memory used | `keep_free_gb` higher, smaller `width`, `height` or `seconds` | fewer experts or layers on the card |
| a longer or larger clip | nothing: [the nodes plan the memory](../your-pc.md#how-the-nodes-use-your-memory) | time |
| cheaper attention | [*Attention*](../workflows/attention.md) | small changes in the picture |
| a faster large clip | [*Small Steps*](../workflows/30-seconds.md) | a little softer |
| a clip in fewer steps | *Load LoRA*, `steps` at 6 | quality: see [the page](../workflows/lora-6-steps.md) |
| a sharper preview, or none | [see here](../workflows/text-to-video.md#the-preview) | — |
| faster references | `image_scale` at 0.5: [times](../workflows/references.md#time); `video_scale` at 0.5 | detail |

## MAGI-2 Home Load Model

Chooses the weights and how much RAM and card memory they may use. The defaults are for a PC with 24 GB of card memory and 32 GB of RAM.

| Setting | Default | Range | What it does |
|---|---|---|---|
| `model` | — | installed files | The weights: our file, or from Alissonerdx `magi2_qtip_2bit.safetensors` or `magi2_w4a8_int.safetensors` (4 bits). With theirs, leave `trunk` on auto; `quality`, `bits` and `min_bits` change nothing, because every expert has the same bits. The 4-bit file reads three times as much per step as ours: use it with a fast SSD. Use both at 896×512 or larger: at 640×368, small faces broke in a few frames |
| `ram_gb` | 0 | 0 to 10000 | GB of RAM for the experts, kept for the next clip. 0: all free RAM, minus 6 GB and room for the pictures, at most 140 GB. More is faster. If ComfyUI closes while it loads, another program took the RAM: close it, or enter fewer GB here |
| `trunk` ᴬ | auto | auto | The 4% of the model outside the experts. auto: from the model file |
| `trunk_layers` ᴬ | -1 | -1 to 40 | How many of these 40 layers stay on the card; the others wait in RAM. -1: as many as fit. Fewer: room for larger clips, but slower steps |
| `card_gb` ᴬ | -1 | -1 to 10000, steps of 0.5 | GB of the card for experts. -1: what is left beside the layers and a margin. Too high: the clip stops with an error |
| `ssd_gb_s` ᴬ | 0 | 0 to 100, steps of 0.1 | The SSD's speed, for planning. 0: measured for 1.5 s, once, and remembered in `user/magi2_home/ssd.json`. If a clip shows another speed, the next one measures again |
| `read_ahead` ᴬ | auto | auto, on, off | Reads the first step while the prompt is encoded. auto: only if the RAM is enough for both. on, with 30 GB of RAM: the first clip took 350 instead of 272 s |
| `retries` ᴬ | 3 | 0 to 100 | New tries if the card's memory runs out, each with 2.5 GB less for experts. Finished steps are kept, and the clip stays the same. If that isn't enough, the clip goes on in pieces, unless *Attention* is on |
| `unload_models` ᴬ | on | on, off | Moves ComfyUI's other models off the card before sampling. They load again later |
| `self_test` ᴬ | on | on, off | Tests the card's arithmetic before the first clip, and after a new driver, card, PyTorch or version of these nodes. It takes up to 30 s, once |
| `keep_timings` ᴬ | on | on, off | Adds size, settings and times of each clip to `user/magi2_home/runs.jsonl`, for *Time Estimate*. No prompts, no file names. The file stays on your PC |
| `keep_free_gb` ᴬ | 1 | 0 to 10000, steps of 0.25 | GB of the card that stay free for the screen and other programs. If they take more during a clip, raise it |
| `piece_tokens` ᴬ | 0 | -1 to 10,000,000 | How many tokens of a clip the card computes at once. 0: the whole clip if it fits, otherwise pieces. -1: always the whole clip. Smaller pieces need less card memory and take longer; the clip stays the same. 5 s at 896×512 has about 30,000 tokens |
| `waiting_tokens` ᴬ | -1 | -1 to 10,000,000 | How many tokens wait in RAM meanwhile, 49 KB each. More frees more of the card and takes longer. -1: as many as needed. Only with `piece_tokens` above 0 |
| `trunk_from_ssd` ᴬ | auto | auto, off | Reads the layers of the trunk that fit neither on the card nor in RAM from the SSD in every step. That takes longer; the clip stays the same |
| `min_bits` ᴬ | auto | auto, 1, 2, 4 | The fewest bits an expert may get: 1, 2 or 4. auto: 2 in steps with a LoRA if the clip has fewer than 10, otherwise 1. 2 or 4 also raises bits that you set in the sampler |

Only *MAGI-2 Home* samplers and *for KSampler* accept this `model`. The nodes of MAGI-2-ComfyUI cannot read our file. More: [Which weights?](../weights.md)

## MAGI-2 Home Load LoRA

Between *Load Model* and the sampler. Several in a row are combined. The LoRA works beside the weights; nothing is converted.

For 6 steps instead of 16, see [6 steps with a LoRA](../workflows/lora-6-steps.md).

Below 10 steps, every expert gets at least 2 bits (`min_bits` in *Load Model*), because experts at 1 bit left coloured streaks.

| Setting | Default | Range | What it does |
|---|---|---|---|
| `lora_name` | — | installed files | A file from `models/loras` or `models/magi2/loras`. It costs 0.2 s per step at 896×512 and 0.4 s at 1280×720 (rank 32, 5 s, RTX 5090) |
| `strength_model` | 1 | -100 to 100 | How strongly it works. 0 switches it off |
| `skip_layers` | empty | text | Layers of the model, 0 to 39, that this LoRA leaves unchanged, such as `0,1,38,39` or `0-1,38-39` |
| `first_step` | 1 | 1 to 10000 | The LoRA works from this step on. The steps before it run without it and are as long as in a clip of 16 steps. Only the scheduler *simple* changes the length of the steps |
| `last_step` | 10000 | 1 to 10000 | The LoRA works up to this step. 10000: to the end |
| `model` | — | wire | From *Load Model* or another *Load LoRA* |

## MAGI-2 Home Load LoRA (KSampler)

The same as [MAGI-2 Home Load LoRA](#magi-2-home-load-lora). This node is for the `MODEL` of *MAGI-2 Home for KSampler*.

| Setting | Default | Range | What it does |
|---|---|---|---|
| `lora_name` | — | installed files | A file from `models/loras` or `models/magi2/loras` |
| `strength_model` | 1 | -100 to 100 | How strongly it works. 0 switches it off |
| `skip_layers` | empty | text | Layers of the model, 0 to 39, that this LoRA leaves unchanged |
| `first_step` | 1 | 1 to 10000 | The LoRA works from this step on. ComfyUI's scheduler sets the length of the steps |
| `last_step` | 10000 | 1 to 10000 | The LoRA works up to this step. 10000: to the end |
| `model` | — | wire | From *for KSampler* or another node of this kind |

## MAGI-2 Home Text Encode

Encodes the prompt with Qwen3.5-27B: 5 to 35 s, 1 GB of card memory. An unchanged prompt is not encoded again.

Describe what happens, one thing after the other, what the camera does and what one hears. Put speech in quotation marks.

| Setting | Default | Range | What it does |
|---|---|---|---|
| `text_encoder` | — | installed files | The Qwen3.5-27B file |
| `prompt` | — | text | The clip. `{a\|b}` picks one at random |
| `references` | — | wire | The pictures, videos and sounds that the prompt calls `ref_1`, `ref_2` or `@Image1`, `@Video1`, `@Audio1` |

The prompt is placed inside the fixed Chinese text of Sand.ai's code. `text` also fits ComfyUI's own samplers. The encoded text of [MAGI-2-ComfyUI](https://github.com/alisson-anjos/MAGI-2-ComfyUI) and [ComfyUI-MAGI2Wrapper](https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper) fits our samplers.

## MAGI-2 Home Text Encode (Several Prompts)

One box per clip. The clips are computed together and share the reading from the SSD.

Every prompt gets its clip, also if `batch_size` in *Empty Latent* is 1.

| Setting | Default | Range | What it does |
|---|---|---|---|
| `text_encoder` | — | installed files | The Qwen3.5-27B file |
| `prompts` | — | 2 to 32 | How many boxes there are |
| `prompt_1`, `prompt_2` … | — | text | What happens in clip 1, clip 2 and so on. A text from another node can be connected |
| `references` | — | wire | The same for all clips, see *Reference* |

For one prompt with several seeds, use *Text Encode* and set `batch_size` in *Empty Latent*.

## MAGI-2 Home Join Texts

Joins the prompts of several *Text Encode* nodes, so that one sampler computes their clips together.

Every prompt gets its clip, also if `batch_size` in *Empty Latent* is 1.

| Setting | Default | Range | What it does |
|---|---|---|---|
| `text_1`, `text_2` … | — | wire | One encoded prompt each. A new slot appears when the last one is connected, up to 100 |

## MAGI-2 Home Reference

A person, an object, a place, a style, a movement or a voice for the clip to follow. Experimental.

- Picture: the clip takes over face, hair and clothes. Four of our five test clips had a hard cut; two of them begin with the picture itself. Try several seeds and keep the best clip.
- Video: the clip can follow the movements. In two of three clips the robot follows the dancer's turns for 3.4 seconds. None follows her sudden change of direction (`video_scale` 0.5).

One node behind the other gives `ref_1`, `ref_2` and so on. Connect the last one to *Text Encode* and to *Encode References*, use the names in the prompt, and say what to keep from each picture.

| Setting | Default | Range | What it does |
|---|---|---|---|
| `references` | — | wire | The references before this one |
| `image` | — | wire | A picture; each one of a batch is its own reference. About 4,100 tokens, a seventh of a 5 s clip at 896×512 |
| `video` | — | wire | A video, best from 2 to 30 s long. 5 s at full size: as many tokens as the clip itself |
| `audio` | — | wire | A sound, best from 2 to 30 s long. Beside a video, it replaces the video's own |
| `fps` | 12.5 | 1 to 120 | Frames per second of a video that comes as single frames |
| `video_sound` | on | on, off | Also uses the sound inside the video |
| `too_long` | stop | stop, cut | For a video or sound of more than 30 s. stop: it is used whole, and a notice says so. cut: only its first 30 s are used |

The reference nodes of MAGI-2-ComfyUI and ComfyUI-MAGI2Wrapper fit our nodes too.

## MAGI-2 Home Encode References

Prepares the references for the sampler. `ref_latents` fits all our samplers and *for KSampler*.

For reference videos, set `video_scale` to 0.5: this is the tested setting, and faster.

| Setting | Default | Range | What it does |
|---|---|---|---|
| `video_scale` | 1 | 0.05 to 4, steps of 0.05 | The size of reference videos. 1: at most 896×512 pixels in area. 0.5: a quarter of the tokens, less detail. Above 1: larger, not tested yet |
| `image_scale` | 1 | 0.05 to 4, steps of 0.05 | The size of reference pictures. 1: about 1 megapixel. 0.5: a quarter of the tokens, less detail. Above 1: larger, not tested yet |
| `longest_side` ᴬ | 0 | 0 to 16384, steps of 16 | The most pixels on the long side. 0: no limit |
| `video_fps` ᴬ | 12.5 | 1 to 120, steps of 0.5 | Frames taken from each second of a video. Other values only with our samplers. Fewer: faster, but quick movements get lost |
| `image_fit` ᴬ | pad | pad, crop, stretch | How a picture gets one of the model's 14 shapes. pad: black around it, as in Sand.ai's code |
| `loudest` ᴬ | -31 | -60 to 0 | Louder reference sounds are turned down to this mean, in dB. 0: never. -31 is Sand.ai's value |
| `references`, `vae` | — | wire | From *Reference*; the Wan 2.2 VAE |

## MAGI-2 Home Empty Latent

Size, length and number of clips. The latent holds video and sound and fits our samplers and ComfyUI's own.

| Setting | Default | Range | What it does |
|---|---|---|---|
| `width`, `height` | 896, 512 | 64 to 16384, steps of 16 | The size. We tested 640×368, 896×512 and 1280×720. *Time Estimate* shows what a size costs |
| `seconds` | 5 | 0.1 to 3600, steps of 0.1 | The length, rounded up to the next one possible |
| `fps` | 12.5 | 12.5, 25 | 12.5 or 25 frames per second. 25: twice the frames, so a longer time |
| `batch_size` | 1 | 1 to 4096 | Several clips: one prompt with `seed`, `seed` + 1 and so on, or one prompt per clip. With euler and cfg 1 they share the reading from the SSD; with other samplers or cfg above 1 they are computed one after the other. Each further clip takes 2.84 GB of card memory. What doesn't fit runs in the next round. All clips get the same picture and sound |
| `first_frame` | — | wire | The clip starts with this picture. The contrast can come out harder than from text alone, and in a crowd, a similar person can appear twice |
| `last_frame` | — | wire | The clip ends just before this picture, so another clip can start from it. Experimental: the model was not made for it. It works better together with `first_frame` |
| `frame_fit` | crop | crop, pad, stretch | A picture of another shape: crop, pad or stretch |
| `guide_audio` | — | wire | This is the clip's sound, and the model makes a video with it. If it is shorter than the clip, the model goes on from there. For a voice to imitate, use *Reference* |
| `vae` | — | wire | The Wan 2.2 VAE, needed for the pictures |

Clips that are computed together are as good as alone, but not the same: they share the choice of the experts that get more bits. Clips that don't fit on the card together are computed one after the other and are the same as alone.

To change an earlier clip, connect its latent to the sampler and lower `denoise`.

## MAGI-2 Home Time Estimate

Shows how long a clip will take on your PC, before you press Run.

Press *Measure this PC* once: it takes about 10 s, the first time longer. Before that, the estimate is a rough guess. In three test clips on two PCs that were not used to tune it, the estimate was at most 10% too short. It knows our file and Alissonerdx's QTIP file, not their 4-bit file.

Put the node in front of the sampler: model, prompt and latent go through it unchanged. Without wires, it finds the sampler in the workflow by itself.

| Setting | Default | Range | What it does |
|---|---|---|---|
| `model`, `positive`, `latent_image` | — | wire | It reads the settings from them |
| the values in the node | — | — | They show what another size, length, number of clips, bits, RAM, SSD or card would change. The workflow stays as it is until you press *Set in the workflow* |

It also gives the estimate as `text` and as `seconds_per_clip`.

## MAGI-2 Home Sampler

Makes the clip. It works like ComfyUI's *KSampler*, without `cfg` and without a negative prompt, which MAGI-2 doesn't use.

`report` says for every step the bits, the GB read and the time, and lists what was chosen automatically.

| Setting | Default | Range | What it does |
|---|---|---|---|
| `seed` | 42 | 0 to 2⁶⁴ − 1 | The clip. The same seed gives the same clip only with the same version on the same kind of card |
| `steps` | 16 | 1 to 10000 | The model is made for 16. Fewer only with a LoRA made for it. Each step takes the same time |
| `sampler_name` | euler | ComfyUI's list | euler is the model's own. heun and others compute the model twice per step |
| `scheduler` | simple | ComfyUI's list | How the noise falls. simple is the model's own |
| `denoise` | 1 | 0 to 1 | Below 1, it keeps part of `latent_image` and computes fewer steps |
| `quality` | balanced | fast, balanced, best | Average bits per expert weight. *fast* 1.4 (judged in two scenes only), *balanced* 1.58, *best* 2.25. The first of 16 steps takes 1. *best* reads 40% more: 2% longer steps with 11.5 GB/s (RTX PRO 4500) |
| `model` | — | wire | From *Load Model* or *Load LoRA* |
| `positive` | — | wire | The encoded prompt; for several clips, all prompts |
| `latent_image` | — | wire | From *Empty Latent*, or a clip to change |
| `ref_latents` | — | wire | From *Encode References* |

After every step, the node plays the clip as a small, soft picture. It is sharper with [lighttaew2_2.safetensors](../workflows/text-to-video.md#the-preview) by lightx2v in `models/vae_approx`. ComfyUI's setting *Live preview method* switches it off.

Each expert gets 1, 2 or 4 bits, by what it added to the clip one step earlier. Up to 64 reads run at once.

`latent` goes to *Decode* and to ComfyUI's nodes, `samples` to the decoders of MAGI-2-ComfyUI and ComfyUI-MAGI2Wrapper.

## MAGI-2 Home Sampler (Advanced)

*MAGI-2 Home Sampler* with the settings of ComfyUI's *KSampler (Advanced)*, and with those of MAGI-2. The rest is explained under [MAGI-2 Home Sampler](#magi-2-home-sampler).

| Setting | Default | Range | What it does |
|---|---|---|---|
| `add_noise` | enable | enable, disable | disable: `latent_image` already holds noise, from a sampler that stopped earlier |
| `noise_seed` | 42 | 0 to 2⁶⁴ − 1 | Like `seed` |
| `cfg` | 1 | 0 to 100, steps of 0.1 | MAGI-2 was made for 1, without a negative prompt. Any other value: twice the time |
| `start_at_step`, `end_at_step` | 0, 10000 | 0 to 10000 | Computes only these steps |
| `return_with_leftover_noise` | disable | disable, enable | enable: leaves the noise in, for the next sampler |
| `bits` | auto | text | auto: as `quality` says. A number from 1 to 4: all steps after the first; we tested 1.4 and more. A plan for each step, such as `1*1+2.25*15`. `rise`: more bits where the SSD is fast enough; the same seed then gives another clip on another PC. 3.05 instead of 1.58 makes a step 8% longer (RTX PRO 4500, SSD 11.6 GB/s) |
| `video_shift`, `audio_shift` | 7, 3 | 0.1 to 1000, steps of 0.1 | higher: more steps at high noise, for picture and sound |
| `negative` | — | wire | A negative prompt, used only if `cfg` is not 1 |
| `noise` | — | wire | Your own noise, instead of `noise_seed` |
| `sampler` | — | wire | Your own sampler, instead of `sampler_name` |
| `sigmas` | — | wire | Your own noise levels, from 1 to 0, instead of `steps` and `scheduler` |

The sound has its own noise level and is as far as the picture in every step.

## MAGI-2 Home Generation

One clip for *MAGI-2 Home Run Together*. It has the inputs of [MAGI-2 Home Sampler](#magi-2-home-sampler) and computes nothing by itself.

Give every generation its own *Text Encode* and *Empty Latent*. With several prompts or a `batch_size` above 1, it counts as several generations.

## MAGI-2 Home Generation (Advanced)

One clip for *MAGI-2 Home Run Together*. It has the inputs of [MAGI-2 Home Sampler (Advanced)](#magi-2-home-sampler-advanced) and computes nothing by itself.

Give every generation its own *Text Encode* and *Empty Latent*. With several prompts or a `batch_size` above 1, it counts as several generations.

## MAGI-2 Home Generation (Custom)

One clip for *MAGI-2 Home Run Together*, with the inputs of ComfyUI's *SamplerCustomAdvanced*. It computes nothing by itself.

| Setting | Default | Range | What it does |
|---|---|---|---|
| `noise`, `sampler`, `sigmas` | — | wire | From ComfyUI's own nodes |
| `guider` | — | wire | Made with `MODEL` of *MAGI-2 Home for KSampler*. Several generations may share one |
| `latent_image` | — | wire | From *Empty Latent*. With a `batch_size` above 1, it counts as several generations |

## MAGI-2 Home Run Together

Computes several clips in one run, each with its own prompt, size, length, frame rate, steps, seed and sampler. They share the reading from the SSD: with a slow SSD that saves time, with a very fast one little.

Connect one *Generation* per clip. To add a clip, copy a *Generation* with its prompt and latent and paste with Ctrl+Shift+V, which keeps the wires.

| Setting | Default | Range | What it does |
|---|---|---|---|
| `generation_1`, `generation_2` … | — | wire | Up to 100, from the *Generation* nodes. Each clip can have its own LoRAs. The memory settings of the first one's *Load Model* count for all. Clips with another model file run after the others. A new slot appears when the last one is connected |
| `at_once` ᴬ | 0 | 0 to 100 | How many are computed at the same time; when one is finished, the next one starts. 0: as many as are fastest and fit on the card. Your own number is always tried first; if the card gets full, fewer are computed at once |

`latents` goes to one *Decode* and one *Save Video* for all. `report` has a line per clip and the time of the run. If a clip fails, the others go on, and the report says why.

Two clips at 1.58 bits read 28% less from the SSD than one after the other (one pair: 896×512, 5 s, and 640×368, 3 s). Both were identical to the clips made alone.

Every clip gets the same bits as in a run of its own. It can still differ a little from the one made alone if the pieces for all clips don't fit (the report says so), with *dpm_adaptive*, and with `bits` at *rise*.

## MAGI-2 Home for KSampler

Turns the model into a `MODEL` for ComfyUI's *KSampler*, *SamplerCustomAdvanced* and other nodes. Use euler, simple, 16 steps, cfg 1.

ComfyUI makes the noise, so a seed gives another clip than in *MAGI-2 Home Sampler*.

| Setting | Default | Range | What it does |
|---|---|---|---|
| `model` | — | wire | From *Load Model* or *Load LoRA* |
| `text_encoder` | — | installed files | What `CLIP` uses, for ComfyUI's *CLIP Text Encode* |
| `quality` | balanced | fast, balanced, best | As in *MAGI-2 Home Sampler* |
| `bits` ᴬ | auto | text | As in *MAGI-2 Home Sampler (Advanced)* |
| `audio_shift` ᴬ | 3 | 0.1 to 1000, steps of 0.1 | higher: more steps at high noise, for the sound |
| `ref_latents` | — | wire | From *Encode References* |

`audio_vae` decodes the sound with ComfyUI's own nodes.

## MAGI-2 Home Attention

Cheaper attention, between *Load Model* or *Load LoRA* and the sampler. Experimental. It changes the picture a little, and can change what happens. Without this node, and with `method` on full, every token meets every other token.

Choose `method`; the node sets the rest, and the report shows what it used. Values that you set stay, also those in saved workflows. If something runs differently from what you chose, the first lines of the report say CHANGED and why.

It is faster only when the card, not the SSD, sets the pace: long or large clips, or experts in RAM. *Time Estimate* counts it. Tested on an RTX 5090 only. Sound and text always use full attention; with mamad, references too. With sol and spark, parts of references can be left out, which we have not tested. With sol and spark, and on cards older than RTX 30, a clip that is computed in pieces gets full attention.

**mamad** is Mamad-Attn, our own: it compares about 1 in 5 pairs exactly, chosen token by token; the rest counts through averages. From 190,000 picture tokens on, such as 30 s at 960×544, it compares fewer pairs, to be faster. Judged in two scenes so far, both with `first_step` 1, one of them a scene it was tuned on: if you see specks or dark spots, use full.

On an RTX 5090, mamad takes as long as full attention at 896×512 and 5 seconds. Larger or longer clips are faster with it, if the card does not wait for the SSD; smaller ones are slower, and very small ones, below 2,048 picture tokens, get full attention. With many references it saves less or nothing. Not tested with `cfg` above 1.

RTX 30, 40 and 50 use our own kernels for mamad. We tested all three sets on an RTX 5090, and have no times from an RTX 30 or 40 yet. In every clip, their first result on your card is compared with full attention for 256 tokens; if the error is above 30%, the clip gets full attention. Older cards use plain PyTorch, much slower than full attention.

**sol** and **spark** need a current ComfyUI. With them, a clip doesn't change to pieces when the card gets full: after the `retries` of *Load Model*, it stops with an error.

| Setting | Default | Range | What it does |
|---|---|---|---|
| `method` | full | full, mamad, sol, spark, spark adaptive | mamad chooses single tokens to compare exactly. sol does so with the blocks of 64 tokens that score high. spark groups similar tokens first and keeps a fixed share of the blocks. spark adaptive groups them and chooses by `tau`. We judged one clip with spark adaptive, without full attention beside it |
| `tau` ᴬ | 0 | -10 to 10, steps of 0.05 | For sol and spark adaptive. Higher: fewer exact pairs, so faster and further from full attention. 0: automatic, 0.9. For a real 0, type 0.01 |
| `tau_noise` ᴬ | -1 | -1 to 10, steps of 0.05 | For sol and spark adaptive, `tau` at pure noise; it rises to `tau` as the noise falls. 0: `tau` in all steps. -1: automatic, 0 |
| `keep` ᴬ | 0 | 0 to 1 | For spark, the share of the blocks that stay exact. Lower: faster and further from full attention. 0: automatic, 0.3 |
| `extra_tokens` ᴬ | auto | auto, 256, 192, 128, 64, 0 | For sol, single tokens that stay exact beside the blocks. auto: 256 |
| `first_step` ᴬ | 0 | 0 to 10000 | The steps before it use full attention. 0: automatic, step 7 of 16, 4 of 8 or 3 of 6. The first steps decide what happens in the clip. 1: more speed, but the clip will differ from the one with full attention. In our one test, mamad then made another clip, with one of four people in the background missing; sol and spark changed actions |
| `last_step` ᴬ | 10000 | 1 to 10000 | The steps after it use full attention. 10000: none |
| `full_layers` ᴬ | auto | text | Layers from 0 to 39 that always use full attention. Ranges work: `0-3, 36-39`. Empty: none, except with mamad, where 0, 1, 38 and 39 always do. auto: 0, 1, 38, 39 |
| `model` | — | wire | From *Load Model* or *Load LoRA* |

## MAGI-2 Home Small Steps

Makes the first steps at a smaller size, which is faster. Then the clip is enlarged and finished at its own size. Experimental. An example: *30 seconds at 1280×720*, `magi2_home_30_seconds.json`.

For two smaller sizes, connect the node twice.

| Setting | Default | Range | What it does |
|---|---|---|---|
| `small_steps` | 4 | 0 to 10000 | How many steps are small, counted from the start of the clip, also in a second node. More: faster and a little softer. The last step always has the clip's own size. 0: none |
| `scale` | 0.75 | 0.05 to 1, steps of 0.05 | Width and height of the small steps, as a part of the clip's own. In our test, 0.5 damaged fine details |
| `vae` | — | wire | `wan2.2_vae.safetensors`, from *Load VAE*. It enlarges the clip |
| `model` | — | wire | From *Load Model*, *Load LoRA*, *Attention* or another *Small Steps* |

## MAGI-2 Home Decode

Turns the result into pictures and sound. Connect `images`, `audio` and `fps` to *Create Video*. Several clips become several videos.

| Setting | Default | Range | What it does |
|---|---|---|---|
| `samples` | — | wire | `latent` from any sampler, also from MAGI-2-ComfyUI |
| `vae` | — | wire | The Wan 2.2 VAE |
| `video` ᴬ | all | all, 1 to 16 | The number of one video to decode, if the sampler made several |
| `drop_last_frames` ᴬ | on | on, off | Every clip gets two more frames, which nearly stand still; they are removed here with their sound. With `last_frame` it is four, and without a `first_frame` also the beginning that it needs. *VAE Decode* keeps them |

If decoding fails, the clip is saved in `output/latents`; *Load Latent* reads it.

## MAGI-2 Home Load Latent

Loads a clip whose decoding failed, so that it doesn't have to be computed again. *Decode* saves such a clip in `output/latents`. Connect `samples` to *Decode*.

| Setting | Default | Range | What it does |
|---|---|---|---|
| `file` | — | saved clips | A clip from that folder, the newest first |

## MAGI-2 Home Sampler (old)

The sampler of version 1, kept for saved workflows. For new ones, use *MAGI-2 Home Empty Latent* and *MAGI-2 Home Sampler*, which explain the same settings.
