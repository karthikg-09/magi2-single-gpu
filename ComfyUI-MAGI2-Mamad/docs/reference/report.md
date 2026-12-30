# The report

The samplers have an output `report`. It says what every step did, what was chosen for you, and which setting changes it. If something runs differently from what you chose, a line with CHANGED at the top says what and why. In most of our workflows it is connected to *Preview as Text*.

## An example

The [station](../../samples/README.md#station), 5 seconds at 896×512, on an RTX 5090 limited to 24 GB, with 32 GB of RAM:

```text
896 x 512, 65 frames computed, at 12.5 per second, 30814 tokens, seed 42

step   bits   read      time     card waited for the SSD
   1   1.00    58.0 GB     6.1 s     0.0 s
   2   1.44    76.1 GB     6.7 s     0.8 s
   3   1.58    82.0 GB     7.2 s     1.3 s
   …
Loading: 5.6 s. Steps: 113.1 s.
```

| Column | Meaning |
|---|---|
| `bits` | average bits per expert weight |
| `read` | GB that came from the SSD. More RAM or card memory for experts lowers it |
| `card waited for the SSD` | If this is a large part of `time`, the SSD sets the pace: see [A slow SSD](../your-pc.md#a-slow-ssd). Near 0, the card does |

The first line of the report, not shown here, names the version. 65 frames are computed and 63 delivered: *MAGI-2 Home Decode* removes the last two, which nearly stand still.

## The lines below the table

Most say *chosen automatically* or *set by you*, and name their setting.

| Line | What is chosen | Overrule it with |
|---|---|---|
| Plan | only if card or RAM is too small for the usual way: whether the clip is computed [in pieces](../your-pc.md#how-the-nodes-use-your-memory), how much of its data waits in RAM, and how many layers are read from the SSD in every step | `piece_tokens`, `waiting_tokens`, `trunk_from_ssd` |
| Pieces | how many GB waited in RAM, how long bringing them took, and how often a part was repeated because the card was full | the same |
| Attention | only with the *Attention* node: the method, its steps and values, which of them you set, and whether full attention is faster at this size | `method`, `first_step`, `last_step` |
| Bits per weight | 1 bit in the first step, then the number of `quality`. `1*1+1.58*15` means one step at 1 bit and 15 at 1.58 | `quality` or `bits` in the sampler, `min_bits` |
| RAM | all free RAM, minus 6 GB and room for the pictures, at most 140 GB. It stays reserved for the next clip | `ram_gb` |
| Card | as many of the 40 trunk layers as fit, then experts in the rest | `trunk_layers`, `card_gb` |
| Card memory | 1 GB stays free. When it gets scarce, PyTorch's memory pool is emptied | `keep_free_gb` |
| Kernels | the version for your card | nothing: each is made for one generation of cards |
| Threads | how many PyTorch uses on the processor: no more than a container allows | nothing |
| SSD | its speed, measured for 1.5 s once, then remembered; 64 reads at once | `ssd_gb_s`; nothing for the reads |
| Reading ahead | the first step is read while the prompt is encoded, if the RAM is enough for both | `read_ahead` |

## Chosen, but without a line of its own

| What | Overrule it with |
|---|---|
| Which experts get 1, 2 or 4 bits: by what each added to the clip one step earlier | nothing |
| Other models leave the card before sampling | `unload_models` |
| If the card's memory runs out, the finished steps are kept. Up to 3 new tries of the current step follow, each with 2.5 GB less for experts, then it is computed in pieces | `retries` |
| The card is tested before the first clip and after a new driver, card, PyTorch or version of these nodes. The result is in `user/magi2_home_selftest.json` | `self_test` |
| One line per clip goes to `user/magi2_home/runs.jsonl`: size, settings, times. No prompt, no file names. The file stays on your PC | `keep_timings` |
| The prompt is placed inside the fixed Chinese text of Sand.ai's code | nothing |
| The length is rounded up to the next one that the model can make | nothing |
| Reference pictures are shown to the text encoder at about 1 megapixel at most | nothing |
| A first picture of another shape is cropped | `frame_fit` in *Empty Latent* |
| Louder reference sounds are turned down to -31 dB | `loudest` in *Encode References* |
| The last two frames are removed, four with a last picture | `drop_last_frames` in *Decode* |

Settings without a node name are in *MAGI-2 Home Load Model*, most of them under its advanced inputs. [Every setting](settings.md)
