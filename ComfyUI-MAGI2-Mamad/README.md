# ComfyUI-MAGI2-Mamad

[![A woman whispers to the camera while a moose walks past behind her](samples/moose_720p.webp)](samples/moose_720p.mp4)

[MAGI-2](https://huggingface.co/sand-ai/MAGI-2) turns a text into a video with sound. These ComfyUI nodes run the whole model, 482 billion weights, on one 24 GB card with 32 GB of RAM.

### Faster, with less memory

- **[30 seconds at 1280×720 in one go](docs/workflows/30-seconds.md),** our test on an RTX 5090 took 10 min 39 s. The first steps are made at a smaller size.
- **[Several generations at once](docs/workflows/several-clips.md).** They share what is read from the SSD: four prompts in one run took 2 min 11 s per clip, one alone 6 min 56 s (RTX 5090 with 24 GB in use, 32 GB of RAM, SSD at 3.5 GB/s). The slower the SSD, the more you save. Each generation can have [its own prompt, seed, size, length and steps](docs/workflows/different-clips.md).
- **[1, 2 or 4 bits per expert, chosen in every step](docs/reference/how-it-works.md#one-step).** The experts that matter most for your clip get more bits. Against 2 bits for all: a fifth less to read, the same error in the picture, about half in the sound.
- **[Our own kernels](docs/reference/how-it-works.md#the-kernels)** for experts, attention and shared matrices, in 8-bit math, compiled for RTX 30, 40 and 50. Attention runs 2.5 times as fast as in 16 bits.
- **[Loading ahead](docs/reference/how-it-works.md#one-step).** 64 reads at once, straight from the SSD, while the card computes. RAM and card keep as much as fits for the next step.
- **[Memory planned for you](docs/your-pc.md#how-the-nodes-use-your-memory).** The nodes choose the fastest way that fits your card, RAM, size and length. A clip too large for the card is computed in pieces; with full attention, the steps give the same result, bit for bit. If the card fills up, only the current step is repeated.

### More control

- **[Your own sound](docs/workflows/your-sound.md).** Give a voice or music: it is kept, and the model makes a video with it.
- **[Your own first picture](docs/workflows/first-picture.md).** The clip starts with it. Experimental: [a last picture](docs/workflows/first-picture.md#the-last-picture), and [a person, object, place, movement or voice to follow](docs/workflows/references.md).
- **[A moving preview](docs/workflows/text-to-video.md#the-preview)** in the sampler after every step.
- **[The time before you start](docs/workflows/time-estimate.md),** for your PC, prompt and size.
- **[Your nodes and weights](docs/workflows/other-packs.md).** [ComfyUI's *KSampler*](docs/workflows/comfyui-samplers.md), [LoRAs](docs/workflows/lora-6-steps.md) without converting anything, [Alissonerdx's QTIP 2-bit and 4-bit files](docs/weights.md), and the nodes of Alissonerdx and mesmerlord.
- **[Every choice is yours](docs/reference/settings.md).** The nodes choose what fits your PC and [tell you what they chose](docs/reference/report.md). You can set every value yourself.

**Needs an NVIDIA card. Tested on Linux; on Windows or with less memory, [try it and tell us](https://github.com/mamad8c/ComfyUI-MAGI2-Mamad/issues). Non-commercial use only.**

| My card | My RAM | A 5-second clip takes |
|---|---|---|
| RTX 5090 ¹ | 32 GB | **2 min 11 s** |
| RTX 4090 | 61 GB | **3 min 45 s** |
| RTX PRO 4500 ¹ | 30 GB | **4 min 6 s** |
| RTX PRO 4000 | 24 GB | **5 min 54 s** |
| RTX 4000 Ada, 20 GB | 71 GB | **9 min 26 s** |

896×512 pixels, 16 steps, with an SSD that reads 6 to 12 GB/s. With 3.5 GB/s, the RTX 5090 took 6 min 56 s. [All measurements](docs/results.md)

¹ 24 GB of the card's 32 GB in use.

*Click the picture for the sound. The clip was made with MAGI-2 (AI) on an RTX 4090. [More clips, with prompts](samples/README.md). These pages are also a [website with a search](https://mamad8c.github.io/ComfyUI-MAGI2-Mamad/).*

## What you need

- An NVIDIA card: RTX 30, 40 or 50, or a workstation card of these generations. We tested [20 to 48 GB](docs/your-pc.md), and [8 and 12 GB on a limited RTX 5090](docs/your-pc.md#a-card-with-less-than-20-gb). On other NVIDIA cards the nodes try, and most likely stop when they load the kernels
- 32 GB of RAM. [24 GB also worked, and 16 GB for 5 seconds at 640×368](docs/your-pc.md#less-than-32-gb-of-ram)
- An NVMe SSD with 340 GB free
- NVIDIA driver 580 or newer
- [ComfyUI](https://github.com/comfyanonymous/ComfyUI) 0.50 or newer, with PyTorch for CUDA 12.8 or newer

## Your first clip

**1. Install the nodes.** In the ComfyUI folder, with its Python environment active:

```bash
git clone https://github.com/mamad8c/ComfyUI-MAGI2-Mamad custom_nodes/ComfyUI-MAGI2-Mamad
```

**2. Download the files.** Which weights do you have?

| I have | What to do |
|---|---|
| none | run all commands |
| Alissonerdx's `magi2_qtip_2bit` or `magi2_w4a8_int` | leave out the second command, and choose your file as `model` in step 3. [More](docs/weights.md) |

Leave out every other file that you already have, too.

```bash
cd models
hf download Mamad8/MAGI-2-experts-1-2-4-bit magi2_1-2-4bit.safetensors --local-dir diffusion_models
hf download Alissonerdx/MAGI-2-ComfyUI qwen3.5_27b_w4a8_int.safetensors --local-dir text_encoders
curl -L --create-dirs -o vae/wan2.2_vae.safetensors https://huggingface.co/Comfy-Org/Wan-2.2/resolve/main/split_files/vae/wan2.2_vae.safetensors
curl -L --create-dirs -o magi2/ear_vae.pyt https://huggingface.co/earlab/EAR_VAE/resolve/main/pretrained_weight/ear_vae_44k.pyt
```

| File | Size | What it does |
|---|---|---|
| `magi2_1-2-4bit` | 318 GB | MAGI-2. Put it on your fastest SSD; a link works |
| `qwen3.5_27b_w4a8_int` | 18.3 GB | reads the prompt |
| `wan2.2_vae` | 1.4 GB | makes the pictures. Sand.ai also has a faster decoder: in the same 390 frames, it damaged 28 faces, this one 13 |
| `ear_vae.pyt` | 0.6 GB | makes the sound |

**3. Make a clip.** Restart ComfyUI. Under *Templates*, choose *ComfyUI-MAGI2-Mamad* and `magi2_home_t2v`. It already holds a prompt. Press Run.

**What you should see.** Before the first clip, the nodes test your card for up to 30 seconds, once. Then the sampler [plays the clip](docs/workflows/text-to-video.md#the-preview) after every step, as it is so far, and shows a line such as "Step 3 of 16, 7.7 s per step". The finished video appears in *Save Video* and in ComfyUI's folder `output/video`.

Next, write [your own prompt](docs/workflows/text-to-video.md). If a message stops you, look it up in [Troubleshooting](docs/troubleshooting.md). Other questions: [FAQ](docs/faq.md).

## I want to …

| Goal | Page |
|---|---|
| make a video from a text | [Text to video](docs/workflows/text-to-video.md) |
| start or end with my picture | [Start or end with your picture](docs/workflows/first-picture.md) |
| give the clip my own sound | [A video for your sound](docs/workflows/your-sound.md) |
| show a person, object, place, movement or voice to follow | [References](docs/workflows/references.md) |
| put several reference pictures into several clips, in 6 steps | [Several pictures and prompts](docs/workflows/references.md#several-pictures-several-prompts-6-steps) |
| make several clips from several prompts or seeds | [Several clips in one run](docs/workflows/several-clips.md) |
| try prompts in fewer steps | [6 steps with Alissonerdx's LoRA](docs/workflows/lora-6-steps.md) |
| make clips of different size, length or steps in one run | [Clips with different settings](docs/workflows/different-clips.md) |
| have a larger picture | [1280×720](docs/workflows/720p.md) |
| make a clip of 30 seconds | [30 seconds at 1280×720](docs/workflows/30-seconds.md) |
| make a longer clip | [The longest clip for your card](docs/your-pc.md#the-longest-clip) |
| try cheaper attention | [Mamad-Attn, Spark and Sol](docs/workflows/attention.md) |
| use *KSampler* or other sampler nodes | [ComfyUI's own samplers](docs/workflows/comfyui-samplers.md) |
| keep nodes by Alissonerdx or mesmerlord | [With other MAGI-2 nodes](docs/workflows/other-packs.md) |
| know the time before I start | [Time estimate](docs/workflows/time-estimate.md) |

## I have …

| PC | What to do |
|---|---|
| a 24 GB card and 32 GB of RAM | [nothing: the defaults are made for it](docs/your-pc.md#a-24-gb-card-and-32-gb-of-ram) |
| less than 32 GB of RAM | [close other programs](docs/your-pc.md#less-than-32-gb-of-ram) |
| a card with 20 GB | [nothing: layers that do not fit wait in RAM](docs/your-pc.md#a-card-with-20-gb) |
| a smaller card | [close other programs, and start with a small, short clip](docs/your-pc.md#a-card-with-less-than-20-gb) |
| a card with 48 to 96 GB | [nothing: the nodes use the memory](docs/your-pc.md#a-card-with-48-to-96-gb) |
| a slow SSD | [make several clips in one run, or add RAM](docs/your-pc.md#a-slow-ssd) |
| a rented machine or a container | [check its SSD, RAM and driver](docs/your-pc.md#a-rented-machine-or-a-container) |
| Windows | [try it: a check shows whether the nodes run](docs/your-pc.md#windows) |

## Details

- [Which weights?](docs/weights.md): our file or one of Alissonerdx's
- [Every setting](docs/reference/settings.md): default, range and effect. In ComfyUI, select a node and press *i*
- [The report](docs/reference/report.md): what the nodes chose for your clip, and which setting overrules it
- [How it works](docs/reference/how-it-works.md)
- [Development](docs/reference/development.md): files, tests, repeating our times
- [Changelog](docs/changelog.md) and [roadmap](docs/roadmap.md)

## Limits

- Fast turns of a body came out wrong in half of our 12 test clips.
- In a crowd at 1280×720, a small face can smear for a few frames, after somebody walks past.
- Ending on a given picture is experimental: 2 of 5 test clips came out right.
- References are experimental: with a picture, one of five clips came out without a hard cut; with a video, two of three followed the dancer's turns for 3.4 seconds, none her sudden change of direction.
- At 640×368, small faces break. For people far from the camera, use 896×512.
- Writing in the picture can be misspelled.
- The same seed gives the same clip only with the same version on the same kind of card. ComfyUI's KSampler makes another clip from the same seed.

[What worked and what failed](docs/results.md#what-was-judged)

## Whose work is inside

- **MAGI-2:** Sand.ai
- **Text encoder file, 4-bit and QTIP weights, 6-step LoRA:** Alissonerdx. Their [nodes](https://github.com/alisson-anjos/MAGI-2-ComfyUI) work together with ours
- **Sizes and rules for references:** Sand.ai's code, through mesmerlord's [ComfyUI-MAGI2Wrapper](https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper)
- **Decoders:** Wan 2.2 for pictures, earlab's EAR_VAE for sound
- **[1, 2 and 4-bit weights](https://huggingface.co/Mamad8/MAGI-2-experts-1-2-4-bit) and these nodes:** mamad8

## Licence

Non-commercial use only. Neither MAGI-2 nor its output may be used to train other AI models. The Acceptable Use Policy (Annex 1) applies. Full terms: [LICENSE](LICENSE), [NOTICE](NOTICE). The nodes are under the same licence, except [these parts](THIRD_PARTY_LICENSES.md).

Unofficial modification based on the MAGI model by Sand.ai, not made or endorsed by Sand.ai. Copyright © 2026 SANDAI PTE. LIMITED. All rights reserved.
