Computes several clips in one run, each with its own prompt, size, length, frame rate, steps, seed and sampler. They share the reading from the SSD: with a slow SSD that saves time, with a very fast one little.

Connect one *Generation* per clip. To add a clip, copy a *Generation* with its prompt and latent and paste with Ctrl+Shift+V, which keeps the wires.

- **`generation_1`, `generation_2` …** (wires): up to 100, from the *Generation* nodes. Each clip can have its own LoRAs. The memory settings of the first one's *Load Model* count for all. Clips with another model file run after the others. A new slot appears when the last one is connected
- **`at_once`** (advanced, default 0): how many are computed at the same time; when one is finished, the next one starts. 0: as many as are fastest and fit on the card. Your own number is always tried first; if the card gets full, fewer are computed at once

`latents` goes to one *Decode* and one *Save Video* for all. `report` has a line per clip and the time of the run. If a clip fails, the others go on, and the report says why.

Two clips at 1.58 bits read 28% less from the SSD than one after the other (one pair: 896×512, 5 s, and 640×368, 3 s). Both were identical to the clips made alone.

Every clip gets the same bits as in a run of its own. It can still differ a little from the one made alone if the pieces for all clips don't fit (the report says so), with *dpm_adaptive*, and with `bits` at *rise*.
