Turns the result into pictures and sound. Connect `images`, `audio` and `fps` to *Create Video*. Several clips become several videos.

- **`samples`** (wire): `latent` from any sampler, also from MAGI-2-ComfyUI
- **`vae`** (wire): the Wan 2.2 VAE
- **`video`** (advanced, default all): the number of one video to decode, if the sampler made several
- **`drop_last_frames`** (advanced, default on): every clip gets two more frames, which nearly stand still; they are removed here with their sound. With `last_frame` it is four, and without a `first_frame` also the beginning that it needs. *VAE Decode* keeps them

If decoding fails, the clip is saved in `output/latents`; *Load Latent* reads it.
