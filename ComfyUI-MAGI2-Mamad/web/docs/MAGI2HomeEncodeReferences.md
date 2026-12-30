Prepares the references for the sampler. `ref_latents` fits all our samplers and *for KSampler*.

For reference videos, set `video_scale` to 0.5: this is the tested setting, and faster.

- **`video_scale`** (default 1): the size of reference videos. 1: at most 896×512 pixels in area. 0.5: a quarter of the tokens, less detail. Above 1: larger, not tested yet
- **`image_scale`** (default 1): the size of reference pictures. 1: about 1 megapixel. 0.5: a quarter of the tokens, less detail. Above 1: larger, not tested yet
- **`longest_side`** (advanced, default 0): the most pixels on the long side. 0: no limit
- **`video_fps`** (advanced, default 12.5): frames taken from each second of a video. Other values only with our samplers. Fewer: faster, but quick movements get lost
- **`image_fit`** (advanced, default pad): how a picture gets one of the model's 14 shapes. pad: black around it, as in Sand.ai's code
- **`loudest`** (advanced, default -31): louder reference sounds are turned down to this mean, in dB. 0: never. -31 is Sand.ai's value
- **`references`, `vae`** (wires): from *Reference*; the Wan 2.2 VAE
