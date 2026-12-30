Cheaper attention, between *Load Model* or *Load LoRA* and the sampler. Experimental. It changes the picture a little, and can change what happens. Without this node, and with `method` on full, every token meets every other token.

Choose `method`; the node sets the rest, and the report shows what it used. Values that you set stay, also those in saved workflows. If something runs differently from what you chose, the first lines of the report say CHANGED and why.

It is faster only when the card, not the SSD, sets the pace: long or large clips, or experts in RAM. *Time Estimate* counts it. Tested on an RTX 5090 only. Sound and text always use full attention; with mamad, references too. With sol and spark, parts of references can be left out, which we have not tested. With sol and spark, and on cards older than RTX 30, a clip that is computed in pieces gets full attention.

**mamad** is Mamad-Attn, our own: it compares about 1 in 5 pairs exactly, chosen token by token; the rest counts through averages. From 190,000 picture tokens on, such as 30 s at 960×544, it compares fewer pairs, to be faster. Judged in two scenes so far, both with `first_step` 1, one of them a scene it was tuned on: if you see specks or dark spots, use full.

On an RTX 5090, mamad takes as long as full attention at 896×512 and 5 seconds. Larger or longer clips are faster with it, if the card does not wait for the SSD; smaller ones are slower, and very small ones, below 2,048 picture tokens, get full attention. With many references it saves less or nothing. Not tested with `cfg` above 1.

RTX 30, 40 and 50 use our own kernels for mamad. We tested all three sets on an RTX 5090, and have no times from an RTX 30 or 40 yet. In every clip, their first result on your card is compared with full attention for 256 tokens; if the error is above 30%, the clip gets full attention. Older cards use plain PyTorch, much slower than full attention.

**sol** and **spark** need a current ComfyUI. With them, a clip doesn't change to pieces when the card gets full: after the `retries` of *Load Model*, it stops with an error.

- **`method`** (default full): mamad chooses single tokens to compare exactly. sol does so with the blocks of 64 tokens that score high. spark groups similar tokens first and keeps a fixed share of the blocks. spark adaptive groups them and chooses by `tau`. We judged one clip with spark adaptive, without full attention beside it
- **`tau`** (advanced, default 0): for sol and spark adaptive. Higher: fewer exact pairs, so faster and further from full attention. 0: automatic, 0.9. For a real 0, type 0.01
- **`tau_noise`** (advanced, default -1): for sol and spark adaptive, `tau` at pure noise; it rises to `tau` as the noise falls. 0: `tau` in all steps. -1: automatic, 0
- **`keep`** (advanced, default 0): for spark, the share of the blocks that stay exact. Lower: faster and further from full attention. 0: automatic, 0.3
- **`extra_tokens`** (advanced, default auto): for sol, single tokens that stay exact beside the blocks. auto: 256
- **`first_step`** (advanced, default 0): the steps before it use full attention. 0: automatic, step 7 of 16, 4 of 8 or 3 of 6. The first steps decide what happens in the clip. 1: more speed, but the clip will differ from the one with full attention. In our one test, mamad then made another clip, with one of four people in the background missing; sol and spark changed actions
- **`last_step`** (advanced, default 10000): the steps after it use full attention. 10000: none
- **`full_layers`** (advanced, default auto): layers from 0 to 39 that always use full attention. Ranges work: `0-3, 36-39`. Empty: none, except with mamad, where 0, 1, 38 and 39 always do. auto: 0, 1, 38, 39
- **`model`** (wire): from *Load Model* or *Load LoRA*
