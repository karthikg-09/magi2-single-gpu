Chooses the weights and how much RAM and card memory they may use. The defaults are for a PC with 24 GB of card memory and 32 GB of RAM.

- **`model`**: the weights: our file, or from Alissonerdx `magi2_qtip_2bit.safetensors` or `magi2_w4a8_int.safetensors` (4 bits). With theirs, leave `trunk` on auto; `quality`, `bits` and `min_bits` change nothing, because every expert has the same bits. The 4-bit file reads three times as much per step as ours: use it with a fast SSD. Use both at 896×512 or larger: at 640×368, small faces broke in a few frames
- **`ram_gb`** (default 0): GB of RAM for the experts, kept for the next clip. 0: all free RAM, minus 6 GB and room for the pictures, at most 140 GB. More is faster. If ComfyUI closes while it loads, another program took the RAM: close it, or enter fewer GB here
- **`trunk`** (advanced, default auto): the 4% of the model outside the experts. auto: from the model file
- **`trunk_layers`** (advanced, default -1): how many of these 40 layers stay on the card; the others wait in RAM. -1: as many as fit. Fewer: room for larger clips, but slower steps
- **`card_gb`** (advanced, default -1): GB of the card for experts. -1: what is left beside the layers and a margin. Too high: the clip stops with an error
- **`ssd_gb_s`** (advanced, default 0): the SSD's speed, for planning. 0: measured for 1.5 s, once, and remembered in `user/magi2_home/ssd.json`. If a clip shows another speed, the next one measures again
- **`read_ahead`** (advanced, default auto): reads the first step while the prompt is encoded. auto: only if the RAM is enough for both. on, with 30 GB of RAM: the first clip took 350 instead of 272 s
- **`retries`** (advanced, default 3): new tries if the card's memory runs out, each with 2.5 GB less for experts. Finished steps are kept, and the clip stays the same. If that isn't enough, the clip goes on in pieces, unless *Attention* is on
- **`unload_models`** (advanced, default on): moves ComfyUI's other models off the card before sampling. They load again later
- **`self_test`** (advanced, default on): tests the card's arithmetic before the first clip, and after a new driver, card, PyTorch or version of these nodes. It takes up to 30 s, once
- **`keep_timings`** (advanced, default on): adds size, settings and times of each clip to `user/magi2_home/runs.jsonl`, for *Time Estimate*. No prompts, no file names. The file stays on your PC
- **`keep_free_gb`** (advanced, default 1): GB of the card that stay free for the screen and other programs. If they take more during a clip, raise it
- **`piece_tokens`** (advanced, default 0): how many tokens of a clip the card computes at once. 0: the whole clip if it fits, otherwise pieces. -1: always the whole clip. Smaller pieces need less card memory and take longer; the clip stays the same. 5 s at 896×512 has about 30,000 tokens
- **`waiting_tokens`** (advanced, default -1): how many tokens wait in RAM meanwhile, 49 KB each. More frees more of the card and takes longer. -1: as many as needed. Only with `piece_tokens` above 0
- **`trunk_from_ssd`** (advanced, default auto): reads the layers of the trunk that fit neither on the card nor in RAM from the SSD in every step. That takes longer; the clip stays the same
- **`min_bits`** (advanced, default auto): the fewest bits an expert may get: 1, 2 or 4. auto: 2 with a LoRA and fewer than 10 steps, otherwise 1. 2 or 4 also raises bits that you set in the sampler

Only *MAGI-2 Home* samplers and *for KSampler* accept this `model`. The nodes of MAGI-2-ComfyUI cannot read our file.
