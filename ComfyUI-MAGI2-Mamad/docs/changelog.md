# Changelog

## 2.5.0

**New**

- *Load LoRA*: `first_step` and `last_step` set the steps in which a LoRA works. [Settings](reference/settings.md#magi-2-home-load-lora)

## 2.4.1

**Fixed**

- Clips computed in pieces: after a few steps, Mamad-Attn gave up although the card had room. Full attention took over, which is slower
- [30 seconds at 1280×720](workflows/30-seconds.md) now takes 10 min 39 s instead of 13 min 53 s on an RTX 5090
- The expected time in the log and in *Time Estimate* with *Small Steps*
- Two outdated tests

## 2.4.0

**New**

- [30 seconds at 1280×720](workflows/30-seconds.md) in one go: an example workflow with 8 steps
- *Small Steps*: makes the first steps at a smaller size, then enlarges the clip and finishes it at its own. Connect it twice for two sizes. Experimental

**Changed**

- Mamad-Attn 0.4 compares fewer pairs in long clips, from 190,000 picture tokens on, such as 30 seconds at 960×544. They are faster and come out different than in 2.3.3. Shorter clips stay the same

**Better**

- Mamad-Attn also works in clips that are computed in pieces, such as long ones. Until now they got full attention

## 2.3.3

**New**

- Every prompt gets its clip, whatever `batch_size` says. With another sampler than *euler*, or `cfg` above 1, several clips now run too, one after the other
- *Run Together*: every clip can have its own LoRAs. A *Generation* with several prompts, or a `batch_size` above 1, counts as several. Clips with another model file run after the others

**Changed**

- With a LoRA, the same seed no longer gives exactly the same clip as in 2.3.2

**Better**

- Faster steps with a LoRA: it adds about a third of the time that it did, 0.37 instead of 1.10 s per step for 5 seconds at 1280×720 on an RTX 5090

**Fixed**

- Several clips with different memory settings now run, with the settings of the first
- A sound latent that is longer or shorter than the video now works
- Prompts encoded by other nodes now work if their size fits
- `bits` with one entry per step now works with samplers that run the model several times per step
- `tau_noise` was wrong if `video_shift` was not 7
- If `card_gb` makes several clips run one after the other, the report says so

## 2.3.2

**New**

- Mamad-Attn works with references and several clips at once. With `cfg` above 1, it runs, but we have not tested it
- *Attention* sets itself: pick `method`, and the rest is automatic. Numbers you type win, and the report shows what was used
- The nodes run what you choose. If something runs differently, a line with CHANGED at the top of the report says what and why

**Changed**

- `first_step` 0 starts Mamad-Attn at step 7 of 16, no longer at step 1, so the clip stays close to the one with full attention. Clips come out differently than in 2.3.1; set `first_step` to 1 for the old start
- `tau` 0 in *Attention* now means automatic. Workflows saved with 0: 0.01 gives nearly the same. All other saved numbers stay

**Better**

- Every clip with Mamad-Attn checks the first result on your card against full attention. If it is wrong, the clip gets full attention. The report says so
- A weights file with empty parts, left by a download that broke off, is found before step 1
- Mamad-Attn 0.3.1: faster, same clips with the same `first_step`
- *Time Estimate* counts Mamad-Attn
- `at_once` in *Run Together*: the number you type is tried, even if our calculation finds no room for it. If the card's memory runs out, fewer clips are computed at once
- `image_scale` and `video_scale` above 1 now enlarge references. We have not tested this yet
- Sounds with more than two channels are mixed down to stereo, no longer refused

**Fixed**

- Clips with cheaper attention no longer change the card speed that *Time Estimate* learns
- `first_step` and `last_step` count steps, also with `cfg` above 1 and with samplers that run the model several times per step
- Mamad-Attn computed layers 0, 1, 38 and 39 wrongly if you took them out of `full_layers`. They always keep full attention now

## 2.3.1

**Better**

- Mamad-Attn has kernels for RTX 30 and 40. We tested them on an RTX 5090, not yet on these cards
- The report names the version of Mamad-Attn, and says when full attention is faster at this size

## 2.3.0

**New**

- Experimental: Mamad-Attn, our own cheaper attention, `mamad` as `method` in *Attention*. [Mamad-Attn](workflows/attention.md#mamad-attn)

**Changed**

- `first_step` in *Attention* is 0, automatic: step 1 for `mamad`, step 7 of 16 for Spark and Sol, and earlier in shorter runs. Saved workflows keep their number
- With `last_frame`, the clip ends one frame before your picture. As the last frame, the picture itself could flicker

**Fixed**

- If the card fills up during a clip, `ram_gb` set by hand stays the limit

## 2.2.0

**New**

- The nodes choose the fastest way that fits your card, RAM, size and length. A clip that does not fit on the card is computed in pieces, and its data can wait in RAM. The steps give the same result, bit for bit. [Your memory](your-pc.md#how-the-nodes-use-your-memory)
- If the card fills up during a clip, only the current step is repeated
- `piece_tokens`, `waiting_tokens` and `trunk_from_ssd` in *Load Model*, to decide it yourself
- Experimental: `last_frame` in *Empty Latent* ends the clip on your picture. Workflow: `magi2_home_first_last_frame_lora_6_steps`. [The last picture](workflows/first-picture.md#the-last-picture)
- Experimental: *Attention*, with Spark and Sol. It saves time only when the card, not the SSD, sets the pace. Workflow: `magi2_home_attention`. [Cheaper attention](workflows/attention.md)
- Experimental: a workflow for up to 8 reference pictures, several prompts in one run and 6 steps, `magi2_home_references_lora_prompts`

**Better**

- A clip is finished about 11 s sooner, on our RTX 5090 with 32 GB of RAM: prompts and reference pictures are read 8 to 10 s faster, and step 1 starts 18 instead of 30 s after Run. The clip stays the same, bit for bit
- *Decode* needs no more card memory for long clips than for short ones. On a small or full card, it decodes the picture in overlapping parts, which changes it a little
- If decoding fails, the clip is saved, and *Load Latent* opens it
- A missing VAE or sound decoder stops the run before step 1, not after the last
- *Time Estimate* reads the size and length of your references from their files, and counts them when a *Reference* node in the chain is switched off

**Fixed**

- With a 32 GB card and little free RAM, a longer clip after a short one could stop with "The size of tensor a (0) must match"

## 2.1.2

**Fixed**

- Large reference pictures no longer fill the card: each one is shown to the text encoder at about 1 megapixel at most. Clips with larger pictures come out slightly different from 2.1.1
- When a node of ComfyUI, such as *KSampler*, stops with an error of this pack, the message appears on the page again

**Better**

- *Time Estimate* counts every picture of a batch, the size of the LoRAs, `min_bits` and `longest_side`, reads the text encoder once for several prompts, and says which size it assumes when no latent is connected
- Clear messages for a missing LoRA file, and for *Load Video*, *Load Image* or *Load Audio* without a file
- The preview takes less processor time

**Changed**

- The workflow for 6 steps leaves out layers 0 and 1 of Alissonerdx's LoRA, no longer 38 and 39: `skip_layers` is `0,1`

## 2.1.1

**Fixed**

- Several clips in one run with a LoRA stopped with an error before the first step, from several prompts and from several seeds
- With `min_bits` set by hand, several clips in one run were planned with a wrong amount of RAM

## 2.1.0

**New**

- RTX 30 and 40 cards, and workstation cards of these generations
- *MAGI-2 Home Sampler* and *Sampler (Advanced)*, with the settings and samplers of ComfyUI's *KSampler*
- Several clips in one run, from several prompts or seeds
- Clips with different settings in one run: size, length, steps, seed, sampler
- Alissonerdx's 4-bit and QTIP weights
- Reference pictures, videos and sounds
- A video for your own sound
- LoRA, without converting the weights. `skip_layers` leaves chosen layers unchanged
- *Time Estimate*
- A moving preview of the clip in the sampler
- When a node fails, a block for your report in ComfyUI's window
- A report of everything that is chosen automatically
- Messages appear on the page, with what to do
- One weights file instead of four
- Nodes of MAGI-2-ComfyUI and ComfyUI-MAGI2Wrapper fit

**Better**

- 1 GB of the card stays free during a clip (`keep_free_gb`)
- With little RAM, the first clip starts sooner: the prompt is encoded before the RAM is reserved
- The RAM limit of containers is respected, and the start is faster where their processors are limited
- Faster attention on RTX 50 cards
- No compiler and no Triton needed

**Changed**

- `bits` at `auto` no longer depends on the PC, so a seed repeats its clip on the same kind of card. For the old behaviour, enter `rise`

**Coming from version 1**

The pack has a new name: it was ComfyUI-MAGI2-Home. Delete its old folder in `custom_nodes`, install the pack as in the [README](../README.md#your-first-clip) and restart ComfyUI. The weight files stay where they are. Saved workflows keep working; their sampler is now called *MAGI-2 Home Sampler (old)*. The four older weight files work too: choose the 1-bit file as `model`.

## 1

Text to video and a first picture, on RTX 50 cards.
