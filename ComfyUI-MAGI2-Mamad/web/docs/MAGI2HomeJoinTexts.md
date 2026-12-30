Joins the prompts of several *Text Encode* nodes, so that one sampler computes their clips together.

Every prompt gets its clip, also if `batch_size` in *Empty Latent* is 1.

- **`text_1`, `text_2` …** (wires): one encoded prompt each. A new slot appears when the last one is connected, up to 100
