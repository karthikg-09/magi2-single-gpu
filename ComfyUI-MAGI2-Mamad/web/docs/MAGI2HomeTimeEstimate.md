Shows how long a clip will take on your PC, before you press Run.

Press *Measure this PC* once: it takes about 10 s, the first time longer. Before that, the estimate is a rough guess. In three test clips on two PCs that were not used to tune it, the estimate was at most 10% too short. It knows our file and Alissonerdx's QTIP file, not their 4-bit file.

Put the node in front of the sampler: model, prompt and latent go through it unchanged. Without wires, it finds the sampler in the workflow by itself.

- **`model`, `positive`, `latent_image`** (wires): it reads the settings from them
- **the values in the node**: they show what another size, length, number of clips, bits, RAM, SSD or card would change. The workflow stays as it is until you press *Set in the workflow*

It also gives the estimate as `text` and as `seconds_per_clip`.
