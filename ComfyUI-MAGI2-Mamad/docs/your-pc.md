# Your PC

Find your PC here. The nodes adapt to card, RAM and SSD by themselves; this page says when you should help. All times are in [Results](results.md#clips).

## A 24 GB card and 32 GB of RAM

Change nothing: the defaults are made for this PC. Close other programs that use the card.

An RTX 5090 limited to this memory took 2 min 11 s for 5 seconds at 896×512, and 5 min 15 s at 1280×720.

## Less than 32 GB of RAM

24 GB worked, also at 1280×720: an RTX PRO 4000 took 5 min 54 s at 896×512. With 16 GB, [an RTX 5090 with limited memory](#a-card-with-less-than-20-gb) made a complete clip of 5 seconds at 640×368. Layers that do not fit in RAM are then read from the SSD in every step.

- Close large programs on this PC, such as the browser. ComfyUI's page can also be opened from another device.
- If a message about free RAM names a number, enter it as `ram_gb` in *MAGI-2 Home Load Model*.

## A card with 20 GB

An RTX 4000 Ada took 9 min 26 s at 896×512 and 23 min 3 s at 1280×720.

- Keep `trunk_layers` in *Load Model* at -1. The layers that do not fit on the card then wait in RAM: 28 of 40, or 10.6 GB, at 896×512.
- If the [report](reference/report.md) shows no waiting for the SSD, a smaller `ram_gb` starts faster.

## A card with less than 20 GB

Change nothing: the nodes compute the clip in pieces if they must. We have no such card, so we limited an RTX 5090; a real card with 8 or 12 GB is slower. Complete clips in ComfyUI, 5 seconds at 640×368 in [6 steps with Alissonerdx's LoRA](workflows/lora-6-steps.md), with an SSD at 3.7 GB/s:

| Limited to | From Run to the MP4 | Per step | Of it waiting for the SSD | Card memory used, at most |
|---|---|---|---|---|
| 12 GB card, 16 GB of RAM | 3 min 57 s | 34.6 s | 29.5 s | 9.9 GB |
| 8 GB card, 32 GB of RAM | 3 min 42 s | 31.3 s | 26.0 s | 6.9 GB |

The two clips are identical, bit for bit.

**With 8 GB, close other programs first:** only 0.3 GB of the card stays free.

Not tested: 8 GB with 16 GB of RAM as a complete clip, and larger or longer clips on these cards. Start with 3 seconds at 640×368 and [tell us what happens](https://github.com/mamad8c/ComfyUI-MAGI2-Mamad/issues). For people far from the camera, use 896×512.

## A card with 48 to 96 GB

Change nothing. All layers outside the experts stay on the card, and experts fill the rest. An A40 with 48 GB took 8 min 11 s.

`unload_models` in *Load Model* moves ComfyUI's other models off the card before each clip. Switch it off if they fit beside MAGI-2 and you want to skip loading them again.

## How the nodes use your memory

Before each clip, the nodes calculate what fits and choose the fastest way:

- The whole clip is computed at once, if the card has room for it. Otherwise it is computed in pieces.
- Between the pieces, the clip's data can wait in RAM.
- Trunk layers that do not fit on the card wait in RAM. Those that do not fit there either are read from the SSD in every step.

Saving memory takes time, but with full attention the steps give the same result, bit for bit. Only the decoding can differ: on a small or full card, *Decode* makes the pictures in overlapping parts, which changes them a little.

If the card still fills up, the finished steps are kept and the current one is repeated with less on the card.

The [report](reference/report.md) says what was chosen. To decide yourself, use `piece_tokens`, `waiting_tokens` and `trunk_from_ssd` in [Load Model](reference/settings.md#magi-2-home-load-model).

## The longest clip

Calculated, not tested: seconds that fit at 12.5 frames per second, if nothing else uses much of the card or the RAM. At 25 frames per second, expect about half.

| Card | RAM | 1280×720 | 896×512 | 640×368 |
|---|---|---|---|---|
| 8 GB | 16 GB or more | — | 2 | 4 ² |
| 12 GB | 16 GB | 6 | 12 | 25 |
| 12 GB | 32 GB or more | 21 | 44 | 60 ¹ |
| 16 GB | 16 GB | 11 | 24 | 47 |
| 16 GB | 32 GB | 32 | 60 ¹ | 60 ¹ |
| 16 GB | 64 GB | 42 | 60 ¹ | 60 ¹ |
| 24 GB | 16 GB | 22 | 46 | 60 ¹ |
| 24 GB | 32 GB | 44 | 60 ¹ | 60 ¹ |
| 24 GB | 64 GB | 60 ¹ | 60 ¹ | 60 ¹ |
| 32 GB | 16 GB | 33 | 60 ¹ | 60 ¹ |
| 32 GB | 32 GB | 54 | 60 ¹ | 60 ¹ |
| 32 GB | 64 GB | 60 ¹ | 60 ¹ | 60 ¹ |

¹ Or more: we calculated no further. ² 5 seconds [worked](#a-card-with-less-than-20-gb) with 32 GB of RAM.

The real limit can differ by about 3 seconds at 1280×720, 6 at 896×512 and 11 at 640×368. The table covers the steps only: with 16 GB of RAM, we have checked text encoder and decoder with one clip, 5 seconds at 640×368.

**A clip that fits can still take more than an hour.** One step of 30 seconds at 1280×720 took 5 min 11 s on an RTX 5090; by calculation, 16 steps take about 83 minutes. [8 steps, six of them smaller, with Mamad-Attn](workflows/30-seconds.md) took 10 min 39 s. [Time estimate](workflows/time-estimate.md) shows the time for your PC.

The longest clip we have made with the nodes is 30 seconds.

## A slow SSD

Every step reads experts from the SSD: about 80 to 90 GB with 32 GB of RAM. On a fast card, the SSD therefore sets the pace. The same RTX 5090 with 24 GB of card memory and 32 GB of RAM took

- 2 min 11 s with 11.4 GB/s
- 6 min 56 s with 3.5 GB/s

What helps, best first:

1. Move `magi2_1-2-4bit.safetensors` to your fastest SSD and leave a link in `models/diffusion_models`.
2. Make [several clips in one run](workflows/several-clips.md). They share the reading: four on this PC took 2 min 11 s per clip.
3. Use more RAM. It holds experts, so fewer are read.

A smaller picture hardly helps, because the same experts are read. [Time estimate](workflows/time-estimate.md) shows what each change saves on your PC. With a hard disk or a network drive, try it and [tell us what happens](https://github.com/mamad8c/ComfyUI-MAGI2-Mamad/issues).

## Without a C compiler

Nothing to do. The programs for the card come ready-made for RTX 30, 40 and 50.

## A rented machine or a container

Check these before you download 318 GB:

- **SSD:** ask for a local NVMe SSD. The nodes measure its speed before the first clip and show it.
- **RAM:** the limit of the container counts, not the RAM of the machine. The nodes read this limit and stay below it.
- **Driver:** 580 or newer. You cannot change it from inside a container.
- **Processors:** the nodes also read this limit. If you may use fewer than the report shows under "Threads", set `OMP_NUM_THREADS` to that number before you start ComfyUI.

To test card, driver and PyTorch without the model files, run this in the ComfyUI folder. It takes about two minutes:

```bash
python custom_nodes/ComfyUI-MAGI2-Mamad/tests/card_check.py
```

## Windows

We tested on Linux. On Windows, try it, and tell us what happens. This check shows in about 10 minutes, without model files, whether the nodes run on your PC. In PowerShell, in the folder that holds `python_embeded` and `ComfyUI`:

```powershell
.\python_embeded\python.exe -s .\ComfyUI\custom_nodes\ComfyUI-MAGI2-Mamad\tests\windows_check.py
```

It writes `magi2_windows_check.txt`.

## Tell us

Did it work, or not? [Open an issue](https://github.com/mamad8c/ComfyUI-MAGI2-Mamad/issues) with your card, RAM, SSD, the message and the [report](reference/report.md).
