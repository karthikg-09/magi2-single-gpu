# Troubleshooting

Search this page for the message on your screen. "…" stands for the part that changes. The message itself often says what to do; here is the rest.

A message with **"Trying anyway"** stops nothing. It says what we did not test or what our calculation doubts. The clip is made if your PC can make it.

These stop a clip before it starts: no NVIDIA card; a missing, damaged or wrong file; a size that is not a multiple of 16, except in *Empty Latent*, which rounds it down; inputs that do not belong together; `bits` outside 1 to 4.

**No message, but something is wrong?**

| What you see | What to do |
|---|---|
| The nodes are missing in ComfyUI | Restart ComfyUI and read the lines about ComfyUI-MAGI2-Mamad in its window. ComfyUI 0.50 or newer is needed |
| `hf: command not found` during the download | `pip install -U huggingface_hub`, then the same command again |
| No workflow under *Templates* | Open a file from `custom_nodes/ComfyUI-MAGI2-Mamad/workflows` with *Open* |
| A step takes much longer than in [Results](results.md#clips) | Read the last column of the [report](reference/report.md): it shows whether the SSD or the card is slow |
| ComfyUI closes while it loads | Another program took the RAM. Close it, or lower `ram_gb` in *Load Model* |
| Other programs run out of RAM | Lower `ram_gb` in *Load Model* |
| A clip looks wrong | See "What goes wrong most often" on the page of its workflow |

Not here? When one of our nodes fails, ComfyUI's window shows a block that begins with "MAGI-2 Home: copy from here". [Open an issue](https://github.com/mamad8c/ComfyUI-MAGI2-Mamad/issues) and paste it. It holds your PC, the settings and the error, without prompts, your name or folders.

## Files

### … was not found: download it from …

The file is missing, or in another folder than the message names. Check the folder, then refresh the page. The commands are in the [README](../README.md#your-first-clip).

### … was not found. Choose another file in 'Load VAE': the clip needs ….

The workflow names a VAE that is not on your PC. Choose `wan2.2_vae.safetensors` in *Load VAE*.

### … is incomplete: … of … GB. Download it again.

The download stopped early. Run the same command again.

### … cannot be read as a safetensors file

The file is damaged, or it is a web page saved under this name. Delete it and download it again.

### Choose … in '…' first.

A *Load Video*, *Load Image* or *Load Audio* node has no file. Choose yours in the node that the message names.

### … has empty parts: … of … samples hold only zeros, the first at … of … GB (…). The download probably broke off. Download the file again.

Delete the file, then run the same command again.

### … was written again by another program: its experts no longer start at a multiple of 4096 bytes. Download the original file.

A tool converted or saved the file. The nodes read experts at fixed places, so only the original works.

### … does not belong to …: their scales differ in layer …. Download both from the same place.

Only with the four older files: they come from different versions. The single file `magi2_1-2-4bit.safetensors` avoids this.

### This VAE does not fit. Load wan2.2_vae.safetensors.

Another file is chosen in *Load VAE*.

## The card

### This sampler needs an NVIDIA card. ComfyUI is running without one.

ComfyUI was started with `--cpu`, or PyTorch does not see the card. `nvidia-smi` in a terminal shows whether the driver does.

### The kernels are made for RTX 30, 40 and 50 cards, and … is not one. Trying anyway.

The kernels are compiled for these three generations. On another card they most likely do not load, and the next message follows.

### The kernels of this version did not load on …. They are made for RTX 30, 40 and 50 cards.

This version does not run on your card. [Tell us which card you have](https://github.com/mamad8c/ComfyUI-MAGI2-Mamad/issues).

### This PyTorch does not know RTX 50 cards. Trying anyway. If it fails, install PyTorch for CUDA 12.8 or newer in ComfyUI's Python.

Install it in the same Python environment that starts ComfyUI.

### CUDA driver error … while loading …. NVIDIA driver 580 or newer is needed.

Update the driver and restart the PC.

### The self-test failed: … computes different results than ours (…). The clip may be noise. Trying anyway.

Undo any overclocking, install the newest driver and restart ComfyUI. If it fails again, please [open an issue](https://github.com/mamad8c/ComfyUI-MAGI2-Mamad/issues) with this line.

### By our calculation … GB of card memory … is missing. Trying anyway.

Even in pieces, the clip may not fit. If it stops, make it smaller or shorter, or close other programs that use the card.

### By our calculation this needs … GB of the card, and … GB is free. Trying anyway.

If the clip then stops, make it smaller or shorter, or close other programs that use the card. The end of the message says how many seconds should fit at this size.

### The card ran out of memory in step ….

Make the clip smaller or shorter, or close other programs that use the card. If another program took memory during the clip, raise `keep_free_gb` in *Load Model*. If you set `trunk_layers` or `card_gb` yourself, set them back to -1. With *Attention*, set `method` to `full`: the clip can then go on in pieces.

### The card's memory ran out in step …. The finished steps are kept, and this one is computed again with less on the card

Nothing to do. The clip stays the same. If it happens often, another program uses the card: close it, or raise `keep_free_gb` in *Load Model*.

### The card's memory ran out in step …. The clip goes on from there …

Nothing to do. From this step on, the clip is computed [in pieces](your-pc.md#how-the-nodes-use-your-memory) or its data waits in RAM. With full attention, it stays the same clip.

### The card is fuller than expected: trying again with a smaller share for the experts

Nothing to do. The clip starts again by itself, up to three times.

## RAM and SSD

### By our calculation there is not enough free RAM: this needs … GB and leaves … GB for the rest, but only … GB is free. Trying anyway.

If ComfyUI closes without a message, the RAM was full. Close other programs, or enter the number from the message as `ram_gb` in *Load Model*.

### The SSD with the experts reads only … GB/s, so the … steps take about … instead of …

The clip will be right, only slow. See [A slow SSD](your-pc.md#a-slow-ssd).

### ram_gb is …, but this clip needs at least … GB of RAM.

The nodes took what the clip needs. Nothing to do.

### Reading layer … of the trunk from … failed. The file may be incomplete, or the SSD has a problem.

Compare the size of the file with the table in the [README](../README.md#your-first-clip). If it is smaller, download it again.

### In the first step the SSD gave about … GB/s, not the … GB/s measured on ….

Nothing to do. The next clip measures the speed again.

### This is Alisson's … file, with … bits for every expert: quality, bits and min_bits change nothing.

Nothing to do. The line appears with [Alissonerdx's weights](weights.md).

## Size and length

### Width and height must be multiples of 16, not … x ….

Use for example 896×512, 640×368 or 1280×720.

### A picture in first_frame or last_frame needs a VAE: connect 'Load VAE' with wan2.2_vae.safetensors.

Connect *Load VAE* to `vae` of *Empty Latent*.

### … is … x …, but the clip is … x …. Both must have the same size.

A picture that another pack encoded has another size than the clip. Encode it at the size of the clip.

### The clip is too short for a first and a last frame. Make it longer.

Raise `seconds` in *Empty Latent*.

## Decoding

### Decoding failed: … The clip is not lost. It was saved as ….

Do what the first part of the message says. Then connect *MAGI-2 Home Load Latent* to *MAGI-2 Home Decode*, choose the file and press Run.

### The card is too full for this decoding: again in … pieces

Nothing to do. The pieces overlap; the picture differs a little from one decoded whole.

### The card has too little free memory even for decoding in the smallest pieces.

Close other programs that use the card and press Run again. Only the decoding is repeated.

### CHANGED: at_once: … instead of …, because the card's memory ran out.

The first try cost time. Next time, set `at_once` to 0 or to a smaller number.

### CHANGED: The clip is … x …, not … x …: width and height must be multiples of 16.

Type multiples of 16, such as 896 and 512.

## Cheaper attention

### CHANGED: Attention: full instead of …, because this clip is computed in pieces.

The clip does not fit on the card at once. In pieces, only full attention and Mamad-Attn work, and Mamad-Attn needs an RTX 30, 40 or 50 card. A smaller or shorter clip may fit without pieces.

### CHANGED: Attention: full in the whole clip. … was to start in step …, and the clip has …. Lower first_step.

Set `first_step` in *Attention* to 0: the node then chooses the step.

### CHANGED: Attention: full in the whole clip, because last_step … comes before step ….

Set `last_step` in *Attention* to 10000 and `first_step` to 0.

### CHANGED: Attention: full instead of Mamad-Attn 0.4, which needs at least … picture tokens. This clip has ….

The clip is too small for `mamad`. Full attention is faster at this size.

### CHANGED: Attention: … times a layer got full attention instead of Mamad-Attn 0.4, because the card had no room for it, first in step ….

The clip is fine, but takes longer. Close other programs that use the card, or make the clip smaller or shorter.

### Layers … keep full attention: Mamad-Attn 0.4 cannot compute them, because they have separate matrices for picture, sound and text.

Nothing to do. With `mamad`, layers 0, 1, 38 and 39 always get full attention.

### Mamad-Attn 0.4 gave a wrong result on this card (…), so the clip gets full attention. Please open an issue on … with this line: ….

Mamad-Attn does not work on your card yet. Please [open an issue](https://github.com/mamad8c/ComfyUI-MAGI2-Mamad/issues) with this line, so that we can repair it.

### Mamad-Attn 0.4 failed in step …, layer …. The rest of the clip gets full attention. Please report this: …

Please [open an issue](https://github.com/mamad8c/ComfyUI-MAGI2-Mamad/issues) with this line.

### CHANGED: Small steps: … instead of …, because this sampler makes … steps, and the last one always has the full size.

To choose the number yourself, set `small_steps` in *Small Steps* below `steps`.

### CHANGED: Small steps: none. … times … x … is the same size after rounding to 16.

Lower `scale` in *Small Steps*.

### CHANGED: Small steps: none, because this sampler makes only one step, and the last one always has the full size.

Raise `steps`, or bypass *Small Steps*.

### CHANGED: Small steps: the node with small_steps … and scale … is left out beside the one with … and …: ….

The node with more `small_steps` needs the larger `scale`, as in [30 seconds at 1280×720](workflows/30-seconds.md#settings-that-matter).

### CHANGED: Small steps: none. latent_image already holds noise, and that cannot be made smaller. Set small_steps in front of the first sampler.

With two samplers in a row, connect *Small Steps* to the first one.

### This version of comfy_kitchen has no Sol-Attn and Spark-Attn for this card. Update ComfyUI.

If the message stays after the update, set `method` in *Attention* to `full`.

### The attention '…' does not work here. No step was made. Set 'MAGI-2 Home Attention' to full, or bypass it. Reason: …

Then please [open an issue](https://github.com/mamad8c/ComfyUI-MAGI2-Mamad/issues) with the reason.

## Prompts and samplers

### CHANGED: batch_size: … clips instead of …, one per prompt.

Nothing to do. Every prompt gets its clip.

### The … clips are computed one after the other. Side by side needs euler, cfg 1, all steps, and the same given pictures and sound; 'MAGI-2 Home Run Together' does it with any settings.

The clips come out as they would alone, but take longer. To share the reading from the SSD, use [Clips with different settings](workflows/different-clips.md).

### CHANGED: …: … for all, as in generation …, because the generations share the memory.

To choose the memory settings yourself, set them in the *Load Model* of the first *Generation*.

### The generations use … different model files. Those with the same file run together, one group after the other. This is not tested yet.

Nothing to do. If something goes wrong, please [open an issue](https://github.com/mamad8c/ComfyUI-MAGI2-Mamad/issues).

### Generation … does not fit on the card by our calculation, not even alone.

If it stops, lower its `seconds`, `width` or `height`.

### Nothing is written in prompt …. It gets a clip all the same.

Fill the box, or choose fewer `prompts`.

### This text was not encoded for MAGI-2. Connect CLIP of 'MAGI-2 Home for KSampler' to 'CLIP Text Encode'.

The prompt went through the text encoder of another model.

### bits: write auto, rise, a number from 1 to 4, or a plan for the … steps like …, not '…'.

A plan needs one entry for every step: `1*1+2.25*15` has 16.

### This text was not encoded by our nodes. Its size fits, so the clip is made, but it may not follow the prompt.

Connect CLIP of *MAGI-2 Home for KSampler* to *CLIP Text Encode*.

### CHANGED: The sound latent has … steps, but … belong to this video. The clip is made with ….

To keep the whole sound, make the sound latent as long as the video.

### This latent does not fit MAGI-2. Use 'MAGI-2 Home Empty Latent', or a video latent for Wan 2.2 with 48 channels.

The empty latent of another model is connected.

### This latent has no sound. Use 'VAE Decode', or connect the latent of a MAGI-2 sampler.

*MAGI-2 Home Decode* needs video and sound together.

### cfg … has no effect without a negative prompt. Going on with cfg 1.

MAGI-2 was made for `cfg` 1. For another value, connect a negative prompt.

## References

### The text was encoded with references, but this sampler gets none. Trying anyway.

The clip will not follow the references. The last *Reference* node needs two wires: to *Text Encode* and to *Encode References*, which goes to `ref_latents`.

### MAGI-2 was made for a reference … of … to … s, and this one runs … s. Trying anyway.

To stay within that length, cut a long one, or set `too_long` in *Reference* to `cut`: then only the first 30 seconds are used.

### MAGI-2 was made for … s of reference … in all, and these are … s. Trying anyway.

Use fewer or shorter ones if the clip comes out wrong.

### MAGI-2 was made for at most … references of the kind …, and these are …. Trying anyway.

It was made for 50 pictures, 10 videos and 10 sounds.

## LoRA

### The LoRA … was not found. Put it in models/loras or models/magi2/loras and refresh the page, or choose another one.

For the 6-step workflow, download [Alissonerdx's LoRA](workflows/lora-6-steps.md).

### … is not a LoRA for MAGI-2: its layers have names like ….

The file was made for another model.

### … matrices of … have another shape than MAGI-2's layers and are left out

The LoRA was made for another version of the model. The rest of it is used.

### This MODEL is not MAGI-2 Home: connect 'MAGI-2 Home for KSampler'. For other models, use ComfyUI's own 'Load LoRA'.

*Load LoRA (KSampler)* works only behind *for KSampler*.
