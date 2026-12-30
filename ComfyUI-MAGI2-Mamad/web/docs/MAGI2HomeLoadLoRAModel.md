The same as *MAGI-2 Home Load LoRA*, whose page names settings for the 6-step LoRA. This node is for the `MODEL` of *MAGI-2 Home for KSampler*.

- **`lora_name`**: a file from `models/loras` or `models/magi2/loras`
- **`strength_model`** (default 1): how strongly it works. 0 switches it off
- **`skip_layers`** (default empty): layers of the model, 0 to 39, that this LoRA leaves unchanged
- **`first_step`** (default 1): the LoRA works from this step on. ComfyUI's scheduler sets the length of the steps
- **`last_step`** (default 10000): the LoRA works up to this step. 10000: to the end
- **`model`** (wire): from *for KSampler* or another node of this kind
