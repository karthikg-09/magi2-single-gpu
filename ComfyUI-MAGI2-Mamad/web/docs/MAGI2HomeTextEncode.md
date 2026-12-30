Encodes the prompt with Qwen3.5-27B: 5 to 35 s, 1 GB of card memory. An unchanged prompt is not encoded again.

Describe what happens, one thing after the other, what the camera does and what one hears. Put speech in quotation marks.

- **`text_encoder`**: the Qwen3.5-27B file
- **`prompt`**: the clip. `{a|b}` picks one at random
- **`references`** (wire): the pictures, videos and sounds that the prompt calls `ref_1`, `ref_2` or `@Image1`, `@Video1`, `@Audio1`

The prompt is placed inside the fixed Chinese text of Sand.ai's code. `text` also fits ComfyUI's own samplers. The encoded text of [MAGI-2-ComfyUI](https://github.com/alisson-anjos/MAGI-2-ComfyUI) and [ComfyUI-MAGI2Wrapper](https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper) fits our samplers.
