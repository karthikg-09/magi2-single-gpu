Between *Load Model* and the sampler. Several in a row are combined. The LoRA works beside the weights; nothing is converted.

**6 steps instead of 16:** `magi2_dmd2_v3_4-6step_WIP_g0042.safetensors` by Alissonerdx, a work in progress. Best setting so far: `strength_model` 1, `skip_layers` 0,1, `steps` 6, euler. Our clips with `skip_layers` at `0,1` were made with the [first version of this file, 184 MB](https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/resolve/362e27c6d2750dec5cdbe06752180253da6315e7/loras/magi2_dmd2_v3_4-6step_WIP_g0042.safetensors). The [current one](https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/tree/main/loras), 113 MB, has the same name and lacks layers 0, 1, 38 and 39.

It is a fast preview, below the quality of 16 steps. 4 steps failed in a crowd. Very fast turns can break with 6 steps. If they do, try another seed or 16 steps.

**Start without the LoRA:** with `steps` 10 and `first_step` 5, steps 1 to 4 run without it and 5 to 10 with it. In our 30-second clip, cuts that were soft with 8 steps became hard.

Below 10 steps, every expert gets at least 2 bits (`min_bits` in *Load Model*), because experts at 1 bit left coloured streaks.

- **`lora_name`**: a file from `models/loras` or `models/magi2/loras`. It costs 0.2 s per step at 896×512 and 0.4 s at 1280×720 (rank 32, 5 s, RTX 5090)
- **`strength_model`** (default 1): how strongly it works. 0 switches it off
- **`skip_layers`** (default empty): layers of the model, 0 to 39, that this LoRA leaves unchanged, such as `0,1,38,39` or `0-1,38-39`
- **`first_step`** (default 1): the LoRA works from this step on. The steps before it run without it and are as long as in a clip of 16 steps. Only the scheduler *simple* changes the length of the steps
- **`last_step`** (default 10000): the LoRA works up to this step. 10000: to the end
- **`model`** (wire): from *Load Model* or another *Load LoRA*
