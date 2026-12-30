One clip for *MAGI-2 Home Run Together*, with the inputs of ComfyUI's *SamplerCustomAdvanced*. It computes nothing by itself.

- **`noise`, `sampler`, `sigmas`** (wires): from ComfyUI's own nodes
- **`guider`** (wire): made with `MODEL` of *MAGI-2 Home for KSampler*. Several generations may share one
- **`latent_image`** (wire): from *Empty Latent*. With a `batch_size` above 1, it counts as several generations
