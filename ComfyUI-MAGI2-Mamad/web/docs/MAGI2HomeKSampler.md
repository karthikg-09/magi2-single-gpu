Makes the clip. It works like ComfyUI's *KSampler*, without `cfg` and without a negative prompt, which MAGI-2 doesn't use.

`report` says for every step the bits, the GB read and the time, and lists what was chosen automatically.

- **`seed`** (default 42): the clip. The same seed gives the same clip only with the same version on the same kind of card
- **`steps`** (default 16): the model is made for 16. Fewer only with a LoRA made for it. Each step takes the same time
- **`sampler_name`** (default euler): euler is the model's own. heun and others compute the model twice per step
- **`scheduler`** (default simple): how the noise falls. simple is the model's own
- **`denoise`** (default 1): below 1, it keeps part of `latent_image` and computes fewer steps
- **`quality`** (default balanced): average bits per expert weight. *fast* 1.4 (judged in two scenes only), *balanced* 1.58, *best* 2.25. The first of 16 steps takes 1. *best* reads 40% more: 2% longer steps with 11.5 GB/s (RTX PRO 4500)
- **`model`** (wire): from *Load Model* or *Load LoRA*
- **`positive`** (wire): the encoded prompt; for several clips, all prompts
- **`latent_image`** (wire): from *Empty Latent*, or a clip to change
- **`ref_latents`** (wire): from *Encode References*

After every step, the node plays the clip as a small, soft picture. It is sharper with `lighttaew2_2.safetensors` by lightx2v in `models/vae_approx`. ComfyUI's setting *Live preview method* switches it off.

Each expert gets 1, 2 or 4 bits, by what it added to the clip one step earlier. Up to 64 reads run at once.

`latent` goes to *Decode* and to ComfyUI's nodes, `samples` to the decoders of MAGI-2-ComfyUI and ComfyUI-MAGI2Wrapper.
