Turns the model into a `MODEL` for ComfyUI's *KSampler*, *SamplerCustomAdvanced* and other nodes. Use euler, simple, 16 steps, cfg 1.

ComfyUI makes the noise, so a seed gives another clip than in *MAGI-2 Home Sampler*.

- **`model`** (wire): from *Load Model* or *Load LoRA*
- **`text_encoder`**: what `CLIP` uses, for ComfyUI's *CLIP Text Encode*
- **`quality`** (default balanced): as in *MAGI-2 Home Sampler*
- **`bits`** (advanced, default auto): as in *MAGI-2 Home Sampler (Advanced)*
- **`audio_shift`** (advanced, default 3): higher: more steps at high noise, for the sound
- **`ref_latents`** (wire): from *Encode References*

`audio_vae` decodes the sound with ComfyUI's own nodes.
