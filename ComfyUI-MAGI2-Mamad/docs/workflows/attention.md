# Cheaper attention

Full attention compares every token of the clip with every other. Mamad-Attn, Spark and Sol leave most of these pairs out. **Experimental, off by default:** they change the picture a little and can change what happens.

**File:** `magi2_home_attention.json`

## Which method?

- `spark` to be safe: we have judged it in more scenes.
- `mamad` to try our own.

## Does it help on my PC?

Only when the card, not the SSD, sets the pace. Look at the [report](../reference/report.md): if `card waited for the SSD` is near 0, it can help.

Calculated for an RTX 5090 with 24 GB in use, 32 GB of RAM and Spark at 30% from step 7, from Run to the finished MP4:

| Clip | SSD at 3.5 GB/s | SSD at 7 GB/s | SSD at 11.4 GB/s |
|---|---|---|---|
| 5 s at 896×512 | no gain | no gain | no gain |
| 10 s at 896×512 | no gain | 315 → 275 s | 313 → 274 s |
| 5 s at 1280×720 | no gain | 328 → 285 s | 326 → 284 s |
| four prompts, 5 s at 896×512 | 543 → 525 s | 532 → 499 s | 527 → 495 s |

[Time estimate](time-estimate.md) calculates it for your PC. A clip that is computed [in pieces](../your-pc.md#how-the-nodes-use-your-memory) gets full attention with Spark and Sol, and on cards older than RTX 30.

## Steps

1. Open the workflow. To try Mamad-Attn, set the size in *Empty Latent* to 1280×720.
2. Press Run. `method` in *MAGI-2 Home Attention* is `full`, so this clip has full attention.
3. Set `method` to `mamad` or `spark`. Leave the rest as it is.
4. Press Run again and compare the two clips.

In a workflow of your own, the node goes between *Load Model*, or *Load LoRA*, and the sampler.

## Mamad-Attn

Our own method, `mamad`: tokens are grouped, and each group picks the single tokens that matter most to it and compares them exactly, about 1 in 5 pairs. The rest counts through averages; sound and text always see everything. From 190,000 picture tokens on, such as 30 seconds at 960×544, it compares fewer pairs, to be faster.

**Experimental.** Tuned on two scenes. Other scenes may come out worse.

We have judged two scenes, 5 seconds each, with `first_step` 1. A knight at 1280×720, with Alissonerdx's LoRA, looked as good as with full attention, but it is one of the scenes we tuned on. A moose at 640×368, a new scene, passed too: with 16 steps without spots, with the LoRA in some clips with a faint pale spot in the first two frames.

- **Start:** automatic is step 7 of 16, 4 of 8 or 3 of 6, so the clip stays close to the one with full attention. An earlier start saves time from 1280×720 on, but the first steps decide actions and writing. In one test clip, the picture was 6% away from full attention with a start at step 7, and 50% with step 1, where one of four people in the background was missing. In other clips, step 1 lost a wave of the hand, and step 2 garbled a word on a blackboard (one seed each).
- **Size:** on an RTX 5090 that does not wait for the SSD, it takes as long as full attention at 896×512 and 5 seconds. Larger or longer clips are faster with it, smaller ones slower. With `first_step` 1, 5 seconds at 1280×720 in 8 steps took 146 instead of 165 s: 14.7 instead of 17.2 s per step.
- **For experts:** its time grows about as fast as the number of tokens, that of full attention much faster. On the same card, the attention of one layer, without the experts, takes 50 against 33 ms with full attention for 5 seconds at 640×368, and 146 against 246 ms at 1280×720. They are equal at about 31,000 tokens, with the kernels for RTX 30 and 40 at about 34,000.
- **RTX 30, 40 and 50:** with our own kernels. We tested all three sets on an RTX 5090. We have no times from cards such as an RTX 3090 or RTX 4090 yet: please send us yours.
- **Older cards:** in plain PyTorch, much slower than full attention.
- **Check:** in every clip, the first result is compared with full attention for 256 tokens. The report names the error. Above 30%, the clip gets full attention.
- **References and several clips at once** work: with 8 reference pictures and two prompts at 896×512, actions, faces and text were the same as with full attention. References are always computed exactly, so with many of them it saves less or nothing.
- **`cfg` above 1** runs, but we have not tested it.
- **Clips computed in pieces** work, too, on RTX 30, 40 and 50: [30 seconds at 1280×720](30-seconds.md).

[Send us your clips and times](https://github.com/mamad8c/ComfyUI-MAGI2-Mamad/issues), good or bad, above all if you see spots.

## Settings that matter

Pick `method`. The node sets the rest, and the report shows what it used. To set a value yourself, open the node's advanced inputs. A number you type wins:

| Setting | What it does |
|---|---|
| `first_step` | 1: more speed, but the clip will differ from the one with full attention |
| `keep` | For `spark`, automatic 0.3. Lower: faster, further from full attention |
| `tau` | For `sol` and `spark adaptive`, automatic 0.9. Higher: faster, further from full attention |

`spark adaptive`: one clip judged, without full attention beside it.

[All settings](../reference/settings.md#magi-2-home-attention)

## What we saw

One seed per scene, 5 seconds, RTX 5090, 16 steps, cheaper attention from step 7.

| Scene | Attention | Time | Result |
|---|---|---|---|
| Moose, 896×512, in ComfyUI, SSD at 3.5 GB/s | full | 6 min 56 s | right |
| | Spark, 30% | 6 min 45 s | right, tiny differences |
| Dancer, 1280×720 ¹ | full | 4 min 51 s | her turn reverses once |
| | Spark, 30% | 4 min 4 s | the same fault, 2% less fine detail |
| Chess, 896×512 ¹ | full | 2 min 14 s | right |
| | Spark, 30% | 1 min 58 s | right, one pawn is missing |
| | Sol, 0.9 | 1 min 55 s | right, but no moustache, lighter glasses, other chess pieces |

¹ Only the steps, without loading and decoding, in a test program outside ComfyUI. For the dancer, 92 GB of experts or more were in RAM.

## What goes wrong most often

- **Specks or spots with `mamad`.** Set `method` to `full`.
- **No time is saved.** The SSD sets the pace, the clip is small, or it is computed in pieces with Spark, Sol or an older card.
- **The clip stops because the card is full.** With cheaper attention, a clip that has begun cannot go on in pieces. Set `method` to `full`, or make the clip smaller or shorter.
- **Something small is missing or different.** Raise `keep`, or go back to `full`.
- **"This version of comfy_kitchen has no Sol-Attn and Spark-Attn for this card."** Update ComfyUI.
