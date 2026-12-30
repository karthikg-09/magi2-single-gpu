# The prompt around the user's text and the layer that MAGI-2 reads: from MAGI-2, inference/model/text_encoder.py,
# Copyright (c) 2026 SandAI, under the MAGI Model Community License Agreement (see LICENSE).
# Changed: with the layers of ComfyUI's own Qwen3.5, one after the other from the file.
# How pictures and videos become tokens follows Qwen's processors in transformers (qwen2_vl, qwen3_vl; Apache License 2.0).
"""The text for MAGI-2: what layer 61 (counted from 0, of 64) of Qwen3.5-27B gives for the user's words, without the final norm.

ComfyUI's node Load CLIP can load the same file, but keeps up to 18 GB of it in RAM, where the experts wait. Here one layer is on the card at a time."""
import contextlib
import math

import numpy as np
import torch
import torch.nn.functional as F

from . import references as R

from .loader import fewer_threads
from .settings import not_tested

RULES = ("以下是本次请求的参考素材。ref_N 是全局槽位编号；figure_N、video_N、\n"
         "audio_N 是各模态内的槽位编号。同一行两个编号指同一个参考槽位。\n"
         "请结合参考素材理解后面的 User Prompt。\n\n")
LABEL, MODEL, LAYERS, WIDTH, MOST = "User Prompt:", "qwen35_27b", 62, 5120, 16384
EYES, SEEN = "model.visual.", "<|vision_start|><|{}_pad|><|vision_end|>"
IMAGE, VIDEO = (65536, 1100000), (4096, 25165824)           # pixels at least and at most, from Qwen3.5-27B's settings; but 16777216 for a picture there: 8 photos would fill the card
MASKED = 16384                                              # tokens; the mask grows with their square: 1 GB here
ROOT, TABLE = "model.language_model.", "model.language_model.embed_tokens.weight"


class TextError(RuntimeError):
    pass


def _size(frames, w, h, least, most):
    """The size at which Qwen looks at a picture: multiples of 32 pixels, with all frames between `least` and `most` pixels."""
    W, H, n = round(w / 32) * 32, round(h / 32) * 32, max(1, round(frames / 2) * 2)
    if n * W * H > most:
        f = math.sqrt(frames * w * h / most)
        return tuple(max(32, math.floor(v / f / 32) * 32) for v in (w, h))
    if n * W * H < least:
        f = math.sqrt(least / (frames * w * h))
        return tuple(math.ceil(v * f / 32) * 32 for v in (w, h))
    return W, H


def causal(q, k, v, heads, mask=None, enable_gqa=False, **more):
    """ComfyUI's attention with a mask that hides what comes later, but without the memory for that mask."""
    q, k, v = (x if isinstance(x, torch.Tensor) else x.take() for x in (q, k, v))
    out = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=enable_gqa)
    return out.transpose(1, 2).reshape(len(q), -1, heads * q.shape[-1])


def _patches(frames, limits):
    """uint8 [T, H, W, 3] -> what Qwen's vision part reads, and its grid (times, rows, columns)."""
    from comfy.text_encoders.qwen_vl import qwen2vl_patchify
    w, h = _size(len(frames) if len(frames) > 1 else 1, frames.shape[2], frames.shape[1], *limits)
    x = torch.from_numpy(frames.copy()).permute(0, 3, 1, 2)
    if x.shape[2:] != (h, w):
        x = F.interpolate(x, size=(h, w), mode="bicubic", antialias=True)
    x = x.repeat(2, 1, 1, 1) if len(x) == 1 else torch.cat((x, x[-1:])) if len(x) % 2 else x      # two frames make one row of patches
    return qwen2vl_patchify(x.float() / 127.5 - 1, 16, 2, 2)


def _look(group):
    """A reference as Qwen sees it: the text around it, with one pad per picture, and the patches of every picture."""
    if group.kind == "audio":
        return "[音频素材]", []                               # it hears nothing: the sound reaches only MAGI-2 itself
    if group.kind == "image":
        return SEEN.format("image"), [_patches(group.image[None], IMAGE)]
    frames, fps = group.video_frames, group.video_fps          # two frames per second
    count = max(2, math.ceil(min(len(frames) / fps, R.most_seconds(len(frames) / fps)) * 2))
    w, h = _size(count, frames.shape[2], frames.shape[1], *VIDEO)
    frames = np.stack([R.resize(frames[i], w, h) for i in R.frames_at(len(frames), fps, 2.)])
    x, grid = _patches(frames, VIDEO)
    t, rows, columns = grid[0].tolist()
    at = [min(i, len(frames) - 1) / 2 for i in range(2 * t)]
    text = "".join(f"<{(a + b) / 2:.1f} seconds>" + SEEN.format("video") for a, b in zip(at[::2], at[1::2]))
    text = f"<|vision_start|>{text}<|vision_end|>"             # once more around all of them, as transformers 5.17 gives it to MAGI-2
    return text, [(p, torch.tensor([[1, rows, columns]])) for p in x.split(rows * columns)]


def request(tokenizer, prompt, groups=()):
    """All tokens, where the user's words begin, and the pictures: (first token, patches, grid). The words are split on their own, as in MAGI-2."""
    prompt, count, text, seen = R.names(prompt) if groups else prompt, {}, RULES, []
    for i, group in enumerate(groups, 1):
        kind = {"image": "figure"}.get(group.kind, group.kind)
        count[kind] = count.get(kind, 0) + 1
        look, pictures = _look(group)
        text += f"ref_{i} / {kind}_{count[kind]}: {look}\n"
        seen += pictures
    ids = lambda text: tokenizer(text, add_special_tokens=False)["input_ids"]
    words = ids(prompt)
    if not prompt.strip():                                         # usual for a negative prompt
        not_tested("A prompt is empty. We did not test that.")
    if len(words) > MOST:
        not_tested(f"MAGI-2 was made for prompts of at most {MOST} tokens, and this one has {len(words)}. Trying anyway.")
    before, places = [], []
    pads, waiting = set(ids("<|image_pad|><|video_pad|>")), iter(seen)
    for i in ids("<|im_start|>user\n" + text + LABEL) + ids("\n"):
        if i in pads:                                              # one token for every 2 x 2 patches
            patches, grid = next(waiting)
            places.append((len(before), patches, grid))
            before += [i] * (len(patches) // 4)
        else:
            before.append(i)
    return before + words + ids("<|im_end|>\n"), len(before), places


def positions(n, places):
    """[3, n]: every token's place in time, rows and columns. A picture moves the text after it by its longer side."""
    parts, at, now = [], 0, 0
    text = lambda n: torch.arange(n).expand(3, -1)
    for first, patches, grid in places:
        rows, columns = (grid[0, 1:] // 2).tolist()
        parts += [text(first - at) + now, torch.stack([torch.zeros(rows * columns), *(x.flatten() for x in torch.meshgrid(torch.arange(rows), torch.arange(columns), indexing="ij"))]).long() + now + first - at]
        now, at = now + first - at + max(rows, columns), first + rows * columns
    return torch.cat(parts + [text(n - at) + now], dim=1)


def _qwen():
    try:
        import comfy.ops
        import comfy.text_encoders.qwen35 as qwen
        qwen.QWEN35_MODELS[MODEL], qwen.Qwen35TransformerBlock, comfy.ops.mixed_precision_ops
        return qwen, comfy.ops
    except (ImportError, AttributeError, KeyError) as e:
        raise TextError(f"This ComfyUI does not know Qwen3.5-27B ({e}). Update ComfyUI: this node was made with version 0.50.") from e


def _check(file, keys):
    if TABLE not in keys or file.at[TABLE][1][1] != WIDTH or not file.complete or f"{ROOT}layers.{LAYERS - 1}.input_layernorm.weight" not in keys:
        raise TextError(f"{file.path} is incomplete or not Qwen3.5-27B in the form that ComfyUI reads. Download qwen3.5_27b_w4a8_int.safetensors again from https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI.")


@torch.inference_mode(False)                                      # the reader's threads must write into these tensors
@torch.no_grad()
@fewer_threads()
def encode(path, prompt, device, check=lambda: None, progress=lambda done, total: None, groups=()):
    """[tokens, 5120] on the CPU. Needs about 1 GB of the card and next to no RAM, and more for large references. A list of prompts gives a list, for one
    reading of the file. groups: those of a bundle of references.py, for all prompts."""
    prompts = prompt if isinstance(prompt, list) else [prompt]
    from .files import SafeFile, check_full
    qwen, ops = _qwen()
    device, dtype, file = torch.device(device), torch.bfloat16, SafeFile(path)
    _check(file, file.at)
    check_full(path, {key: place[2:] for key, place in file.at.items() if key.startswith(ROOT)})
    tokenizer = qwen.Qwen35Tokenizer(embedding_size=WIDTH, embedding_key=MODEL).tokenizer
    asked = [(p, 0, []) if isinstance(p, list) else request(tokenizer, p, groups) for p in prompts]       # a list: tokens with their frame
    row = {i: file.row(TABLE, i).float() * (file.row(TABLE + "_scale", i).float() if TABLE + "_scale" in file.at else 1) for i in {i for ids, *_ in asked for i in ids}}       # only the rows in use
    states = [torch.stack([row[i] for i in ids])[None].to(device) for ids, *_ in asked]

    class Shape:
        config = qwen._make_config(MODEL)
    ropes = [qwen.Qwen35Transformer.compute_freqs_cis(Shape, positions(len(ids), places).to(device) if places else torch.arange(len(ids), device=device)[None], device) for ids, _, places in asked]
    mask = lambda n: torch.full((n, n), torch.finfo(states[0].dtype).min / 4, device=device).triu_(1)    # as ComfyUI's Llama2_.forward
    attention = qwen.optimized_attention_for_device(device, mask=True, small_input=True)
    kinds, names = ops.mixed_precision_ops({}, dtype, full_precision_mm=True), {}
    for key in file.at:
        if key.startswith(ROOT + "layers."):
            i, name = key[len(ROOT + "layers."):].split(".", 1)
            names.setdefault(int(i), []).append((name, key))

    kept = lambda names: [key for _, key in names if not key.endswith("comfy_quant")]

    def fill(module, names, where, weights):
        read = lambda key: (file if key.endswith("comfy_quant") else weights).tensor(key)                                             # ComfyUI wants the formats in RAM
        missing = module.load_state_dict({name: read(key) for name, key in names}, strict=False, assign=True).missing_keys
        if missing:
            raise TextError(f"The text encoder's file lacks {missing[0]} in {where}. Download qwen3.5_27b_w4a8_int.safetensors again.")
        return module.eval()

    if any(places for *_, places in asked):
        shape = {**qwen.QWEN35_VISION_DEFAULTS, **qwen.QWEN35_MODELS[MODEL]["vision"], "out_hidden_size": WIDTH}
        seen = [(key[len(EYES):], key) for key in file.at if key.startswith(EYES)]
        eyes = fill(qwen.Qwen35VisionModel(shape, device=device, dtype=dtype, ops=kinds), seen, "the vision part", file.load(device, check, block=32 << 20, keys=kept(seen)))
        for every in zip(*(places for *_, places in asked)):       # the same picture in all prompts
            check()
            made = eyes(every[0][1].to(device), every[0][2].to(device))
            for x, (first, *_) in zip(states, every):
                x[0, first:first + len(made)] = made.to(x.dtype)
        del eyes, made
    with contextlib.closing(file.each([kept(names[i]) for i in range(LAYERS)], device, check)) as layers:       # direct reads: the file does not fill the RAM
        for i, weights in enumerate(layers):
            layer = fill(qwen.Qwen35TransformerBlock(Shape.config, i, device=device, dtype=dtype, ops=kinds), names[i], f"layer {i}", weights)
            states = [layer(x, attention_mask=mask(x.shape[1]) if x.shape[1] <= MASKED else None, freqs_cis=rope, optimized_attention=attention if x.shape[1] <= MASKED else causal)[0] for x, rope in zip(states, ropes)]
            del layer, weights
            progress(i + 1, LAYERS)
    result = [x[0, start:].float().cpu() for x, (_, start, _) in zip(states, asked)]
    if not all(x.isfinite().all() for x in result):
        raise TextError("The text encoder gave values that are not numbers. Download its file again.")
    result = [x.bfloat16() for x in result]
    return result if isinstance(prompt, list) else result[0]
