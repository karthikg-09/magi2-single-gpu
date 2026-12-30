"""The first steps of a clip at a smaller size, the others at its own. The model decides early what happens and where, and that needs fewer pixels.

After the last small step, the model's clean idea of the clip is enlarged. The clip's own noise is put on it, as much as the next step expects, and the clip goes on.
All sizes start from the same noise: a small one is made of its coarsest waves. There can be several small sizes in a row. The sound has one size and goes through all steps untouched."""
import logging
import math
from dataclasses import dataclass, field, replace

import torch
import torch.nn.functional as F

from .layout import SHIFT, SOUND_SHIFT
from .settings import changed, not_tested, note
from .steps import schedule

log = logging.getLogger("MAGI-2 Home")
TOGETHER = 8                                                          # pictures enlarged at once


@dataclass(frozen=True)
class Choice:
    """What the node says. enlarge: another way to change the size, enlarge(clean, h, w), see by_vae()."""
    steps: int
    scale: float
    vae: object = field(compare=False, repr=False)
    enlarge: object = field(default=None, compare=False, repr=False)


def size_for(width, height, scale):
    """Width and height of the small steps. The width is rounded to 16, the height up to 16: enlarged by the same factor, the picture then covers the whole clip."""
    w = max(1, math.floor(width * scale / 16 + .5)) * 16
    return min(w, width), min(math.ceil(height * w / width / 16 - 1e-9) * 16, height)


def waves(n, device):
    k, i = torch.arange(n, device=device, dtype=torch.float64)[:, None], torch.arange(n, device=device, dtype=torch.float64)[None]
    m = torch.cos(math.pi * (i + .5) * k / n) * (2 / n) ** .5
    m[0] /= 2 ** .5
    return m


def part_noise(noise, h, w):
    """The coarsest h x w waves of the noise [..., H, W]: also white, with the same strength."""
    H, W = (waves(n, noise.device) for n in noise.shape[-2:])
    there = (H @ noise.double() @ W.T)[..., :h, :w]
    return (waves(h, noise.device).T @ there @ waves(w, noise.device)).to(noise.dtype)


def small_levels(levels, share, shift=SHIFT, sound_shift=SOUND_SHIFT):
    """The noise levels of the small clip at the same places of the schedule. A smaller picture shows more of itself through the same noise, so its shift is smaller by `share`."""
    own = schedule(len(levels) - 1, shift, sound_shift)[0]
    if max(abs(a - b) for a, b in zip(levels, own)) < 1e-6:
        return schedule(len(levels) - 1, shift * share, sound_shift)[0]
    even = [v / (shift - (shift - 1) * v) for v in levels]
    return tuple(shift * share * t / (1 + (shift * share - 1) * t) for t in even)


# ---- pictures

def _decode(vae, latent, check):
    """[48, T, h, w], normalised -> pictures [frames, H, W, 3] from 0 to 1, on the processor."""
    from comfy.latent_formats import Wan22
    from .frames import decode
    return decode(vae, Wan22().process_out(latent.float()[None]), check)[0]


def _encode(vae, pictures):
    from comfy.latent_formats import Wan22
    return Wan22().process_in(vae.encode(pictures).float())[0]


def by_vae(vae, device, check=lambda: None):
    """enlarge(clean [48, T, h, w], H, W) -> [48, T, H, W], both normalised: through the pictures. A network that does the same in the latents can take its place."""
    def enlarge(clean, H, W):
        small = _decode(vae, clean, check)
        big = torch.empty(len(small), H * 16, W * 16, 3)
        for at in range(0, len(small), TOGETHER):
            check()
            x = small[at:at + TOGETHER].to(device).float().permute(0, 3, 1, 2)
            big[at:at + TOGETHER] = F.interpolate(x, scale_factor=W / clean.shape[-1], mode="bicubic").clamp(0, 1)[:, :, :H * 16, :W * 16].permute(0, 2, 3, 1).cpu()
        del small
        check()
        return _encode(vae, big)
    return enlarge


def by_latents(device):
    """The same without the pictures, for a change between two small sizes: so early, nearly all of the clip is still noise."""
    def enlarge(clean, H, W):
        x = F.interpolate(clean.to(device).float().transpose(0, 1), scale_factor=W / clean.shape[-1], mode="bicubic")[..., :H, :W].transpose(0, 1)
        return x if x.shape[-2] == H else torch.cat([x, x[..., -1:, :].expand(-1, -1, H - x.shape[-2], -1)], -2)
    return enlarge


def shrink(vae, latent, h, w, still=False, check=lambda: None):
    """A given clip, or one given latent frame of it, at the small size. still: a frame that is not the first; it stands for four pictures at the end of a still video."""
    with torch.inference_mode():
        out = _shrink(vae, latent, h, w, still, check)
    return out.detach().to("cpu", torch.float32, copy=True)


def _shrink(vae, latent, h, w, still, check):
    pictures = _decode(vae, latent.expand(-1, 3, -1, -1) if still else latent, check)
    pictures = pictures[-1:] if still else pictures
    high = min(h * 16, round(pictures.shape[1] * w / latent.shape[-1]))                    # the same factor both ways; what is missing at the bottom repeats the last row
    out = []
    for some in pictures.split(TOGETHER):
        x = F.interpolate(some.float().permute(0, 3, 1, 2), size=(high, w * 16), mode="bicubic", antialias=True).clamp(0, 1)
        out.append(F.pad(x, (0, 0, 0, h * 16 - high), mode="replicate").permute(0, 2, 3, 1))
    out = torch.cat(out)
    return _encode(vae, out.expand(9, -1, -1, -1) if still else out)[:, -1:] if still else _encode(vae, out)


def leave_card(vae):
    """The VAE's memory on the card for the model again."""
    from comfy import model_management as mm
    try:
        mm.unload_model_and_clones(vae.patcher)
    except (AttributeError, TypeError):                              # another ComfyUI
        mm.unload_all_models()
    mm.soft_empty_cache()


def card_gb(vae, T, small, large):
    """GB of the card that the change of size takes if nothing has to be cut into tiles. small, large: rows and columns of the latents."""
    try:
        need = max(vae.memory_used_decode((1, 48, T, *small), vae.vae_dtype), vae.memory_used_encode((1, 3, 4 * T - 3, *(16 * n for n in large)), vae.vae_dtype))
        return (need + vae.patcher.model_size()) / 1e9 + 1
    except Exception:                                                # another kind of VAE: then the model makes room
        return float("inf")


# ---- the plan of a clip

def _slower(clip):
    """Whether full attention is faster than Mamad-Attn at this size on this card."""
    from .sparse import SLOWER_BELOW, _card
    return clip.V < SLOWER_BELOW[_card()]


class Small:
    """The small part of one run. steps: how many steps, or passes when another sampler leads. levels: noise levels of the video in all steps, at the small size. width, height: of the small steps.
    states: what each clip starts from, [(video, sound)]. noise: the video noise of each clip at its own size. frames: the given latent frames at the small size.
    finish(clean, which): the enlarged clean video of a clip. gb: room on the card for that. rest(): gives the card back. seconds: how long the change took.
    into: (width, height) of the size that comes next, if that is a small one too. before: the Small in front of this one, whose steps count from the start of the clip too."""
    before = None

    def __init__(self, choice, k, n, width, height, levels, device, T, check=lambda: None, into=None):
        self.steps, self.count, self.width, self.height, self.levels = k, n, *size_for(width, height, choice.scale), levels
        w, h = into or (width, height)
        self.full, self.grid, self.seconds, self.stayed = (h // 16, w // 16), (T, self.height // 16, self.width // 16), 0., None
        self.whole, self.states, self.noise, self.frames, self.device = width, None, None, {}, device
        own = choice.enlarge or (by_latents(device) if into else None)
        self.enlarge = own or by_vae(choice.vae, device, check)
        self.gb = 2. if own else card_gb(choice.vae, T, self.grid[1:], self.full)
        self.rest = lambda: None if own or choice.vae is None else leave_card(choice.vae)

    def chain(self):
        """All small sizes of the clip, the first one first."""
        return [*(self.before.chain() if self.before else ()), self]

    def finish(self, clean):
        """The clean idea [48, T, h, w] -> the same at the clip's own size, an ordinary tensor."""
        with torch.inference_mode():
            out = self.enlarge(clean, *self.full)
        if out.shape[-3:] != (self.grid[0], *self.full):
            raise RuntimeError(f"The enlarged clip has the shape {tuple(out.shape)}, not {(48, self.grid[0], *self.full)}.")
        return out.detach().to("cpu", torch.float32, copy=True)

    def begin(self, clean, sound, level, which):
        """What the clip goes on from at its own size: (video, sound)."""
        clean, noise = self.finish(clean).to(self.device), self.noise[which].to(self.device)
        return (1 - level) * clean + level * noise, sound

    def dress(self, clip, tiny, choice, levels, give, *more):
        """The attention that the user chose, for all sizes of a clip. first_step and last_step count through the whole clip. tiny: the clip at its small sizes, the first one first. levels: of the video at its own size."""
        tiny, chain = tiny if isinstance(tiny, list) else [tiny], self.chain()
        for one, smaller in zip([*tiny[1:], clip], tiny):
            one.small = smaller
        if choice is None or choice.method == "full":
            return clip
        from .layout import first_step
        kinds = lambda levels: len({round(float(v), 6) for v in levels})                  # a step is a noise level, however often the sampler runs the model there
        n = kinds(levels[:-1])
        lora = getattr(choice, "lora", None)
        first, last = choice.first or first_step(choice.method, n, bool(lora), getattr(choice, "short", 0)), min(choice.last, n)
        k = 0
        for one, s in zip(tiny, chain):
            at, k = k, kinds(levels[:s.steps])
            if first > last or first > k or last <= at:                                     # none of it is at this size
                continue
            if not choice.first and choice.method == "mamad" and _slower(one):
                one.attention_note = f"Attention: full in the small steps, because it is faster than Mamad-Attn at {s.width} x {s.height}."
                continue
            give(one, choice if last <= k and first > at else replace(choice, first=max(first, at + 1), last=min(last, k)), s.levels, *more)
            if getattr(one, "sparse", None):
                one.sparse.shift *= s.width / s.whole
        if first > last or first > k:                                                      # all of it is in the large steps, or nowhere
            return give(clip, choice, levels, *more)
        return give(clip, replace(choice, first=k + 1, last=last), levels, *more) if last > k else clip


def choose(choices, video, noise, sigmas):
    """Checks what the nodes ask for against the clip -> [(Choice, number of steps from the start of the clip)], the smallest size first. choices: of one or several nodes. video: shape [clips, 48, T, h, w].
    noise: its noise. sigmas: noise levels."""
    choices = sorted((c for c in choices or () if c.steps > 0), key=lambda c: c.steps)
    if not choices:
        return []
    n, h, w, found = len(sigmas) - 1, video[-2] * 16, video[-1] * 16, []
    if n < 2:
        changed("Small steps: none, because this sampler makes only one step, and the last one always has the full size.")
        return []
    if float(sigmas[0]) < .9999 and not bool(noise.any()):
        changed("Small steps: none. latent_image already holds noise, and that cannot be made smaller. Set small_steps in front of the first sampler.")
        return []
    for c in choices:
        size, k = size_for(w, h, c.scale), min(c.steps, n - 1)
        if size == (w, h):
            changed(f"Small steps: {'none' if len(choices) == 1 else f'not at scale {c.scale:g}'}. {c.scale:g} times {w} x {h} is the same size after rounding to 16.")
            continue
        if k < c.steps:
            changed(f"Small steps: {k} instead of {c.steps}, because this sampler makes {n} steps, and the last one always has the full size.")
        if found and (k == found[-1][1] or size[0] < found[-1][2][0]):
            why = f"both end at step {k}" if k == found[-1][1] else "a clip can only become larger"
            changed(f"Small steps: the node with small_steps {c.steps} and scale {c.scale:g} is left out beside the one with {found[-1][0].steps} and {found[-1][0].scale:g}: {why}.")
            continue
        if found and size == found[-1][2]:                                                  # one longer part
            found.pop()
        found.append((c, k, size))
    if found:
        spans = [f"{a + 1}{f' to {k}' if k > a + 1 else ''} at {size[0]} x {size[1]}" for a, (_, k, size) in zip([0] + [k for _, k, _ in found], found)]
        note(f"Small steps: {', '.join(spans)}, the others at {w} x {h}.")
    return [(c, k) for c, k, _ in found]


def say_untested(what):
    if what:
        not_tested(f"Small steps are not tested yet with {' and '.join(what) if len(what) < 3 else ', '.join(what[:-1]) + ' and ' + what[-1]}.")


def for_clips(choices, noise, clean, levels, sounds, frames, shifts, device, check=lambda: None):
    """The Small of clips that our own loop makes, with the smaller ones before it, or None. noise: [clips, 48, T, H, W]. clean: the given clips, normalised, only needed below noise level 1.
    levels: of video and sound in all steps. sounds: what each clip's sound starts from. frames: {number: given latent frame [48, 1, H, W]}. shifts: of video and sound."""
    found, small, (H, W) = choose(choices, noise.shape, noise, levels[0]), None, noise.shape[-2:]
    sizes = [size_for(W * 16, H * 16, choice.scale) for choice, _ in found]
    for i, (choice, k) in enumerate(found):
        into = sizes[i + 1] if i + 1 < len(sizes) else None
        one = Small(choice, k, len(levels[0]) - 1, W * 16, H * 16, small_levels(levels[0], sizes[i][0] / (W * 16), *shifts), device, noise.shape[2], check, into)
        one.before, small = small, one
        _, h, w = one.grid
        start = one.levels[0]
        one.noise = [part_noise(x.float().to(device), *one.full).cpu() if into else x.float() for x in noise]
        one.frames = {i: shrink(choice.vae, x, h, w, i > 0, check) for i, x in frames.items()}
        if not one.before:                                                                  # the clip starts here
            one.states = []
            for b, x in enumerate(noise):
                x = part_noise(x.float().to(device), h, w).cpu()
                one.states.append((x if start == 1 else start * x + (1 - start) * shrink(choice.vae, clean[b], h, w, False, check), sounds[b]))
        if choice.vae is not None and (frames or start != 1):
            leave_card(choice.vae)
    return small


def sizes_of(clip):
    """A clip at all its sizes that are still to come, the first one first."""
    out = [clip]
    while getattr(out[0], "small", None):
        out.insert(0, out[0].small)
    return out
