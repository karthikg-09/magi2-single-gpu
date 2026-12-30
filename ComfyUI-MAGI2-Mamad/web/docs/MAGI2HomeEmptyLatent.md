Size, length and number of clips. The latent holds video and sound and fits our samplers and ComfyUI's own.

- **`width`, `height`** (default 896, 512): the size, in steps of 16. We tested 640×368, 896×512 and 1280×720. *Time Estimate* shows what a size costs
- **`seconds`** (default 5): the length, rounded up to the next one possible
- **`fps`** (default 12.5): 12.5 or 25 frames per second. 25: twice the frames, so a longer time
- **`batch_size`** (default 1): several clips: one prompt with `seed`, `seed` + 1 and so on, or one prompt per clip. With euler and cfg 1 they share the reading from the SSD; with other samplers or cfg above 1 they are computed one after the other. Each further clip takes 2.84 GB of card memory. What doesn't fit runs in the next round. All clips get the same picture and sound
- **`first_frame`** (wire): the clip starts with this picture. The contrast can come out harder than from text alone, and in a crowd, a similar person can appear twice
- **`last_frame`** (wire): the clip ends just before this picture, so another clip can start from it. Experimental: the model was not made for it. It works better together with `first_frame`
- **`frame_fit`** (default crop): a picture of another shape: crop, pad or stretch
- **`guide_audio`** (wire): this is the clip's sound, and the model makes a video with it. If it is shorter than the clip, the model goes on from there. For a voice to imitate, use *Reference*
- **`vae`** (wire): the Wan 2.2 VAE, needed for the pictures

Clips that are computed together are as good as alone, but not the same: they share the choice of the experts that get more bits. Clips that don't fit on the card together are computed one after the other and are the same as alone.

To change an earlier clip, connect its latent to the sampler and lower `denoise`.
