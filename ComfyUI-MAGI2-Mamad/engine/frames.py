"""Decoding with ComfyUI's Wan 2.2 VAE on any card. The decoder works through the clip one latent frame after the other and remembers what it needs of the past, so
finished frames can leave the card at once: a long clip needs no more card memory than a short one, and the result is bit for bit that of VAE Decode.
Where the card is too small for the whole picture, it is decoded in tiles that overlap. That differs a little from the whole picture."""
import gc
import logging

import torch

log = logging.getLogger("MAGI-2 Home")
OVERLAP, LEAST = 8, 16                                    # latent pixels, 16 of the picture each: what two tiles share, and the smallest tile
WORK = 8000 * 256                                         # bytes per latent pixel and byte of a number, as in comfy/sd.py


class DecodeError(RuntimeError):
    pass


def spans(size, parts):
    """[(from, to)]: so many equal pieces of `size`, which overlap."""
    if parts == 1:
        return [(0, size)]
    long = -(-(size + (parts - 1) * OVERLAP) // parts)
    return [(a, a + long) for a in (round(i * (size - long) / (parts - 1)) for i in range(parts))]


def layouts(h, w):
    """Ways to cut a picture into tiles, (rows, columns), from the whole picture to the smallest tiles. The longer side is cut first."""
    way = [(1, 1)]
    while True:
        rows, columns = way[-1]
        a, b = (spans(n, k)[0][1] for n, k in ((h, rows), (w, columns)))
        if max(a, b) <= LEAST:
            return way
        way.append((rows, columns + 1) if b >= a else (rows + 1, columns))


def area(h, w, layout):
    return spans(h, layout[0])[0][1] * spans(w, layout[1])[0][1]


def ramp(all_, i, scale):
    """Weights of tile i along one side. They fall towards its inner edges, and where tiles overlap, they add up to 1."""
    size = all_[-1][1] * scale
    x = torch.arange(size) + .5
    tents = [torch.minimum(x - a * scale if a else torch.full_like(x, 1e6), b * scale - x if b * scale < size else torch.full_like(x, 1e6)).clamp(0, OVERLAP * scale) for a, b in all_]
    a, b = all_[i]
    return (tents[i] / sum(tents))[a * scale:b * scale]


def stream(model, z):
    """What model.decode(z) gives, one latent frame after the other: [1, 3, 1 or 4, H, W]."""
    from comfy.ldm.wan.vae2_2 import count_conv3d, unpatchify
    known, x = [None] * count_conv3d(model.decoder), model.conv2(z)
    for i in range(z.shape[2]):
        yield unpatchify(model.decoder(x[:, :, i:i + 1], feat_cache=known, feat_idx=[0], **({"first_chunk": True} if i == 0 else {})), patch_size=model.patch_size)


def fits_here(vae, z):
    """Whether this is ComfyUI's own Wan 2.2 VAE as we know it. Any other keeps its own way."""
    try:
        import inspect
        from comfy.ldm.wan.vae2_2 import Decoder3d, WanVAE, count_conv3d, unpatchify  # noqa: stream() needs them, and an older ComfyUI may not have them
        if "first_chunk" not in inspect.signature(Decoder3d.forward).parameters:
            return False
        return type(vae.first_stage_model) is WanVAE and vae.first_stage_model.patch_size == 2 and z.ndim == 5 and len(z) == 1 and not any(getattr(vae, "seamless_tiling", ()))
    except (ImportError, AttributeError):
        return False


def _free_ram():
    from .settings import free_ram_gb
    try:
        return free_ram_gb() * 1e9
    except Exception:
        return float("inf")


def decode(vae, z, check=lambda: None, progress=lambda done, total: None, say=log.info):
    """latent [1, 48, T, h, w] -> (pictures [frames, H, W, 3] from 0 to 1, what was done, or None if it was the usual way)."""
    from comfy import model_management as mm
    if not fits_here(vae, z):
        images = vae.decode(z)
        return images.reshape(-1, *images.shape[-3:]), None
    vae.throw_exception_if_invalid()
    t, h, w = z.shape[2:]
    shape, dtype, notes = (4 * t - 3, h * 16, w * 16, 3), vae.vae_output_dtype(), []
    size = lambda dtype: shape[0] * shape[1] * shape[2] * 3 * torch.empty(0, dtype=dtype).element_size()
    half = lambda: notes.append(f"frames kept with 16 bits per colour, {size(torch.float16) / 1e9:.1f} instead of {size(torch.float32) / 1e9:.1f} GB of RAM") or torch.float16
    if dtype == torch.float32 and size(dtype) > .8 * _free_ram():
        dtype = half()
    way = layouts(h, w)
    needs = lambda layout: WORK * area(h, w, layout) * mm.dtype_size(vae.vae_dtype)
    with mm.cuda_device_context(vae.device):
        mm.load_models_gpu([vae.patcher], memory_required=min(needs(way[0]), .8 * mm.get_total_memory(vae.device)), force_full_load=vae.disable_offload)
        free = vae.patcher.get_free_memory(vae.device)
        at = next((i for i, layout in enumerate(way) if .8 * needs(layout) <= free), len(way) - 1)       # .8: the estimate is a high one. If it is too low, the next one follows
        try:
            out = torch.empty(shape, dtype=dtype)
        except (RuntimeError, MemoryError):                       # Windows refuses at once
            if dtype != torch.float32:
                raise
            out = torch.empty(shape, dtype=half())
        while True:
            try:
                _tiles(vae, z, out, way[at], check, progress)
                break
            except Exception as e:
                mm.raise_non_oom(e)
                if at + 1 == len(way):
                    raise DecodeError("The card has too little free memory even for decoding in the smallest pieces. Close other programs that use the card and press Run again: the clip itself is still there, "
                                      "only the decoding is repeated.") from None
            gc.collect()                                          # outside of `except`: the error held the tensors
            mm.soft_empty_cache()
            at = next((i for i in range(at + 1, len(way)) if area(h, w, way[i]) <= .75 * area(h, w, way[at])), len(way) - 1)
            say(f"The card is too full for this decoding: again in {way[at][0] * way[at][1]} pieces")
    if way[at] != (1, 1):
        notes.insert(0, f"decoded in {way[at][0] * way[at][1]} overlapping pieces, because the card is too small for the whole picture")
    return out, "; ".join(notes)


def _tiles(vae, z, out, layout, check, progress):
    model, (h, w) = vae.first_stage_model, z.shape[3:]
    rows, columns = spans(h, layout[0]), spans(w, layout[1])
    tiles, one = [(i, j) for i in range(len(rows)) for j in range(len(columns))], layout == (1, 1)
    finish = lambda x: vae.process_output(x)                      # from -1 .. 1 to 0 .. 1, in place
    if not one:
        out.zero_()
    for k, (i, j) in enumerate(tiles):
        (a, b), (c, d), at = rows[i], columns[j], 0
        weight = None if one else (ramp(rows, i, 16)[:, None] * ramp(columns, j, 16))[None, :, :, None]
        for n, piece in enumerate(stream(model, z[:, :, :, a:b, c:d].to(vae.device, vae.vae_dtype))):
            check()
            piece = piece[0].to(out.device, out.dtype, copy=True).permute(1, 2, 3, 0)
            here = out[at:at + len(piece), a * 16:b * 16, c * 16:d * 16]
            here.copy_(finish(piece)) if one else here.add_(piece * weight.to(out.dtype))
            at += len(piece)
            progress(k * z.shape[2] + n + 1, len(tiles) * z.shape[2])
        del piece, here
    if not one:
        for part in out.split(16):
            finish(part)
