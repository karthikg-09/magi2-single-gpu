# Limits, sizes and preparation of reference inputs: from MAGI-2, inference/pipeline/references.py, through ComfyUI-MAGI2Wrapper
# (backend/references.py of 29 December 2026, https://github.com/mesmerlord/ComfyUI-MAGI2Wrapper). Copyright (c) 2026 SandAI, under the MAGI Model
# Community License Agreement (see LICENSE). Changed: shorter, with ComfyUI's own VAE and scipy's resampling.
"""Pictures, videos and sounds that the clip should follow.

A bundle (MAGI2_REFERENCES) keeps them as they came, in order: the text encoder looks at them. Latents (MAGI2_REF_LATENTS) are what the
model itself reads. The nodes of ComfyUI-MAGI2Wrapper and MAGI-2-ComfyUI fit here too: see bundle() and latents()."""
import math
import re
from dataclasses import dataclass

import numpy as np
import torch
from PIL import Image, ImageOps

MOST = {"image": 50, "video": 10, "audio": 10}
SHORTEST, LONGEST, TOGETHER, SLACK = 2., 30., 60., .1      # seconds of a video or sound
FPS, PIXELS = 12.5, 896 * 512                              # of a reference video
SOUND_HZ, LOUDEST = 44100, -31.                            # dB, root mean square
SIZES = ((1024, 1024), (1200, 896), (896, 1200), (1248, 832), (832, 1248), (1360, 768), (768, 1360), (1440, 720), (720, 1440),
         (1568, 672), (1776, 592), (592, 1776), (2048, 512), (512, 2048))
NAMES = re.compile(r"(?<![\w.@])@(image|figure|video|audio|ref)_?(\d+)\b", re.IGNORECASE)


class BadReference(ValueError):
    pass


@dataclass(frozen=True)
class Sound:
    waveform: torch.Tensor                                 # [1 or 2, samples]
    sample_rate: int
    channels: int = 2                                      # before stereo() mixed them
    seconds = property(lambda self: self.waveform.shape[-1] / self.sample_rate)


@dataclass(frozen=True)
class Group:
    """One reference: ref_1, ref_2 and so on."""
    kind: str                                              # image, video or audio
    image: np.ndarray = None                               # [H, W, 3] uint8
    video_frames: np.ndarray = None                        # [T, H, W, 3] uint8
    video_fps: float = None
    audio: Sound = None                                    # also the sound of a video


@dataclass(frozen=True)
class Bundle:
    groups: tuple = ()


class Latents(dict):
    """audios [A, 64], images [48, 1, h, w], videos [48, t, h, w]; audio_parents: the number of the video that a sound belongs to, or -1.
    video_fps: the frames per second of every video. A dict with the keys of MAGI-2-ComfyUI, so that its sampler reads it too."""
    def __init__(self, audios=(), images=(), videos=(), audio_parents=(), video_fps=None):
        self.notes = []                                    # for the sampler's report
        super().__init__(ref_audios=list(audios), ref_images=list(images), ref_videos=list(videos), audio_parents=list(audio_parents),
                         video_fps=[FPS] * len(videos) if video_fps is None else list(video_fps))

    audios, images, videos, audio_parents, video_fps = (property(lambda self, key=key: self[key]) for key in ("ref_audios", "ref_images", "ref_videos", "audio_parents", "video_fps"))
    audio_normalized = True


def latents(refs):
    """Reference latents of any of the three packs."""
    return Latents(*(refs.get(key) or () for key in ("ref_audios", "ref_images", "ref_videos", "audio_parents")), refs.get("video_fps")) if type(refs) is dict else refs


def bundle(refs):
    """References of any of the three packs. MAGI-2-ComfyUI (MAGI2_REF_SPEC) keeps the names of files, which are opened here."""
    if not isinstance(refs, dict):
        return refs
    from comfy_api.latest import InputImpl
    from comfy_extras.nodes_audio import load
    result = Bundle()
    for group in refs["groups"]:
        image, video, audio = (group.get(kind + "_path") for kind in ("image", "video", "audio"))
        own = bool(video) and audio == video
        if image:
            with Image.open(image) as file:
                image = torch.from_numpy(np.asarray(ImageOps.exif_transpose(file).convert("RGB")).copy())[None].float() / 255
        if audio and not own:
            wave, rate = load(audio)
            audio = dict(waveform=wave[None], sample_rate=rate)
        result = add(result, image, InputImpl.VideoFromFile(video) if video else None, None if own else audio, own=own)
    return result


# ---- what comes from ComfyUI

def pictures(images):
    """IMAGE [N, H, W, C] from 0 to 1 -> uint8 [N, H, W, 3], piece by piece."""
    out = torch.empty((*images.shape[:3], 3), dtype=torch.uint8)
    for a, b in zip(images.split(8), out.split(8)):
        b.copy_(a[..., :3].float().cpu().mul(255).round_().clamp_(0, 255))
    return out.numpy()


def stereo(wave):
    """[channels, samples] -> at most 2 channels. The first two are left and right, and the others are heard on both sides."""
    return wave if len(wave) <= 2 else (wave[:2] + .7 * wave[2:].mean(0)) / 1.7


def mixed(name, channels):
    return f"{name} has {channels} channels. They are mixed down to stereo."


def sound(audio):
    wave = audio["waveform"].detach().float().cpu()
    wave = wave[0] if wave.ndim == 3 else wave
    return Sound(stereo(wave).contiguous(), int(audio["sample_rate"]), len(wave))


def add(previous=None, image=None, video=None, audio=None, fps=FPS, own=True, cut=False, say=lambda text: None):
    """A longer bundle: every picture of `image`, then the video, then the sound. With a video, the sound becomes its track.
    video: ComfyUI's VIDEO, or frames [T, H, W, C] with their fps. own: without a sound, take the one inside the video.
    cut: only the first 30 s of a longer video or sound, instead of an error."""
    groups = list(previous.groups) if previous is not None else []
    if image is not None:
        groups += [Group("image", image=p) for p in pictures(image)]
    track = sound(audio) if audio is not None else None
    if video is not None:
        if not isinstance(video, torch.Tensor):
            long = hasattr(video, "get_duration") and video.get_duration() > LONGEST + SLACK
            if long and cut and hasattr(video, "as_trimmed"):
                say(f"The reference video runs {video.get_duration():.1f} s. Its first {LONGEST:g} s are used.")
                video = video.as_trimmed(0, LONGEST, strict_duration=False) or video
            elif long and not cut:
                _lengths("video", [video.get_duration()])         # said before a long file is decoded
            parts = video.get_components()
            inside = parts.audio if own else None
            track = track or (sound(inside) if inside is not None and inside["waveform"].numel() else None)
            video, fps = parts.images, float(parts.frame_rate)
        most = math.floor(LONGEST * fps)
        if cut and len(video) > most:
            say(f"The reference video has {len(video)} frames. Its first {most} are used: {LONGEST:g} s.")
            video = video[:most]
        groups.append(Group("video", video_frames=pictures(video), video_fps=float(fps), audio=track))
    elif track is not None:
        if cut and track.seconds > LONGEST:
            say(f"The reference sound runs {track.seconds:.1f} s. Its first {LONGEST:g} s are used.")
            track = Sound(track.waveform[:, :round(LONGEST * track.sample_rate)], track.sample_rate, track.channels)
        groups.append(Group("audio", audio=track))                  # check() follows once, with the whole bundle: before the text and the pictures are encoded
    return Bundle(tuple(groups))


def most_seconds(seconds):
    """How much of a reference is used: 30 s of one that is hardly longer, all of one that the user wants to try."""
    return LONGEST if seconds <= LONGEST + SLACK else seconds


def _lengths(kind, seconds):
    from .settings import not_tested
    for s in seconds:
        if not SHORTEST - SLACK <= s <= LONGEST + SLACK:
            not_tested(f"MAGI-2 was made for a reference {kind} of {SHORTEST:g} to {LONGEST:g} s, and this one runs {s:.1f} s. Trying anyway.")
    if sum(seconds) > TOGETHER + SLACK * len(seconds):
        not_tested(f"MAGI-2 was made for {TOGETHER:g} s of reference {kind} in all, and these are {sum(seconds):.1f} s. Trying anyway.")


def check(groups):
    """Says which of the model's limits are passed."""
    from .settings import not_tested
    for kind, most in MOST.items():
        n = sum(g.kind == kind for g in groups)
        if n > most:
            not_tested(f"MAGI-2 was made for at most {most} references of the kind {kind}, and these are {n}. Trying anyway.")
    _lengths("video", [len(g.video_frames) / g.video_fps for g in groups if g.kind == "video"])
    _lengths("audio", [g.audio.seconds for g in groups if g.kind == "audio"])


def names(prompt):
    """@Image1, @Video1, @Audio1 and @Ref1 -> figure_1, video_1, audio_1 and ref_1, the names that the model knows."""
    return NAMES.sub(lambda m: f"{ {'image': 'figure'}.get(m[1].lower(), m[1].lower()) }_{m[2]}", prompt)


# ---- as the model wants them

def shrink(w, h, scale=1., longest=0):
    """Another size of nearly the same shape, in steps of 16. longest: the most pixels on the long side, 0 is no limit."""
    scale = min(scale, longest / max(w, h)) if longest else scale
    return (w, h) if scale == 1 else tuple(max(16, round(v * scale / 16) * 16) for v in (w, h))


def fit(image, w, h, how):
    """uint8 [H, W, 3] at another size. how: crop what is too much, pad with black, or stretch."""
    if how == "stretch":
        return resize(image, w, h)
    return np.asarray((ImageOps.fit if how == "crop" else ImageOps.pad)(Image.fromarray(image), (w, h), Image.Resampling.LANCZOS))


def fit_image(image, scale=1., longest=0, how="pad"):
    """[1, H, W, 3] uint8: in the nearest of the model's sizes. pad: with black around it, in whole cells of 16 pixels."""
    picture = Image.fromarray(image)
    w, h = picture.size
    W, H = shrink(*min(SIZES, key=lambda s: abs(math.log(w / h) - math.log(s[0] / s[1]))), scale, longest)
    if how != "pad":
        return fit(image, W, H, how)[None]
    fw, fh = (W, round(h / w * W)) if w / h > W / H else (round(w / h * H), H) if w / h < W / H else (W, H)
    cells = lambda pad: (pad + 8) // 16 * 16
    left, right = cells((W - fw) // 2), cells(W - fw - (W - fw) // 2)
    top, bottom = cells((H - fh) // 2), cells(H - fh - (H - fh) // 2)
    size = W - left - right, H - top - bottom
    if min(size) < 1:
        left, top, size = (W - fw) // 2, (H - fh) // 2, (fw, fh)
    out = Image.new("RGB", (W, H))
    out.paste(picture.resize(size, Image.Resampling.LANCZOS), (left, top))
    return np.asarray(out)[None]


def video_size(w, h, most=PIXELS):
    """The size in steps of 16 with the nearest shape, at most `most` pixels and no larger than the video."""
    limit = min(w * h, most)
    cells = limit // 256
    if cells < 1:
        raise BadReference(f"A reference video of {w} x {h} pixels is too small.")
    if w % 16 == h % 16 == 0 and w * h <= limit:
        return w, h
    scale = math.sqrt(limit / (w * h)) / 16
    x, y = w * scale, h * scale
    if min(x, y) < 1:
        return (16, cells * 16) if x < y else (cells * 16, 16)
    both = lambda v: {max(1, math.floor(v)), max(1, math.ceil(v))}
    found = {(a, b) for a in both(x) for b in both(y) if a * b <= cells}
    found |= {(a, max(1, min(math.ceil(y), cells // a))) for a in both(x) if a <= cells}
    found |= {(max(1, min(math.ceil(x), cells // b)), b) for b in both(y) if b <= cells}
    a, b = min(found, key=lambda s: (abs(math.log(s[0] / s[1] / (w / h))), -s[0] * s[1]))
    return a * 16, b * 16


def frames_at(count, fps, wanted, most=None):
    """Which frames of a video to take for another frame rate, as ffmpeg's filter does."""
    n = max(1, math.floor(min(count / fps, most_seconds(count / fps)) * wanted + .5))
    n = n if most is None else min(n, most)
    return [max(0, min(count - 1, math.ceil((k + .5) * fps / wanted - 1e-10) - 1)) for k in range(n)]


def resize(frame, w, h):
    return frame if frame.shape[:2] == (h, w) else np.asarray(Image.fromarray(frame).resize((w, h), Image.Resampling.LANCZOS))


def fit_video(frames, fps, scale=1., longest=0, wanted=FPS):
    """[4k + 1, H, W, 3] uint8 at `wanted` frames per second. scale: of the size that the model itself would use."""
    w, h = shrink(*video_size(frames.shape[2], frames.shape[1]), scale, longest)
    at = frames_at(len(frames), fps, wanted)
    at += [at[-1]] * ((1 - len(at)) % 4)
    return np.stack([resize(frames[i], w, h) for i in at])


def fit_sound(track, loudest=LOUDEST, longest=LONGEST):
    """[2, samples] at 44.1 kHz, at most `longest` seconds. loudest: in dB, as the model's references were; None leaves it as it is."""
    from scipy.signal import resample_poly                 # ComfyUI brings scipy, but not torchaudio
    wave = track.waveform[:, :math.ceil(longest * track.sample_rate)]
    if track.sample_rate != SOUND_HZ:
        same = math.gcd(track.sample_rate, SOUND_HZ)
        wave = torch.from_numpy(resample_poly(wave.numpy(), SOUND_HZ // same, track.sample_rate // same, axis=1).copy()).float()
    wave = wave.expand(2, -1)[:, :round(longest * SOUND_HZ)]
    if wave.shape[-1] < 1024:
        raise BadReference("This sound is too short.")
    loud = 0. if loudest is None else wave.square().mean().sqrt().item()
    return wave * min(1., 10 ** (loudest / 20) / loud) if loud else wave


def decibels(wave):
    return 20 * math.log10(max(1e-6, wave.square().mean().sqrt().item()))


def encode(bundle, picture, listen, step=lambda: None, say=lambda text: None, image_scale=1., video_scale=1., longest=0, how="pad", loudest=LOUDEST, video_fps=FPS):
    """picture: frames [T, H, W, 3] from 0 to 1 -> normalised latent [48, t, h, w]. listen: wave [2, samples] -> normalised [A, 64].
    `say` gets a line about every change to a reference."""
    from .settings import not_tested
    out, scaled = Latents(), lambda x: torch.from_numpy(x.copy()).float() / 255
    for kind, scale in (("image", image_scale), ("video", video_scale)):
        if scale > 1 and any(g.kind == kind for g in bundle.groups):
            out.notes.append(f"{kind}_scale is {scale:g}: larger than the size that MAGI-2 was made for, and not tested yet.")
            not_tested(out.notes[-1])
    for i, g in enumerate(bundle.groups, 1):
        if g.kind == "image":
            new = fit_image(g.image, image_scale, longest, how)
            out.images.append(picture(scaled(new)))
            say(f"ref_{i}, picture: {g.image.shape[1]} x {g.image.shape[0]} -> {new.shape[2]} x {new.shape[1]} ({how}), {out.images[-1][0].numel():,} tokens")
        elif g.kind == "video":
            new, old = fit_video(g.video_frames, g.video_fps, video_scale, longest, video_fps), g.video_frames
            out.videos.append(picture(scaled(new)))
            out.video_fps.append(video_fps)
            say(f"ref_{i}, video: {old.shape[2]} x {old.shape[1]}, {len(old)} frames at {g.video_fps:g} fps -> {new.shape[2]} x {new.shape[1]}, {len(new)} frames at {video_fps:g} fps, "
                f"{out.videos[-1][0].numel():,} tokens")
        if g.audio is not None:
            new, old = fit_sound(g.audio, loudest, most_seconds(g.audio.seconds if g.kind == "audio" else len(g.video_frames) / g.video_fps)), g.audio
            out.audios.append(listen(new))
            out.audio_parents.append(len(out.videos) - 1 if g.kind == "video" else -1)
            if old.channels > 2:
                out.notes.append(mixed(f"The sound of ref_{i}", old.channels))
            say(f"ref_{i}, sound: {old.seconds:.1f} s at {old.sample_rate} Hz, {decibels(old.waveform):.0f} dB -> {new.shape[1] / SOUND_HZ:.1f} s at {SOUND_HZ} Hz, {decibels(new):.0f} dB, "
                f"{len(out.audios[-1]):,} tokens")
        step()
    return out


# ---- inside the engine

def count(refs):
    """Tokens that the references add to every step."""
    return 0 if refs is None else sum(len(a) for a in refs.audios) + sum(x[0].numel() for x in (*refs.images, *refs.videos))


def ready(refs, stats, device):
    """Checked, normalised and on the card."""
    parents = [p for p in refs.audio_parents if p != -1]
    fps = list(getattr(refs, "video_fps", None) or [FPS] * len(refs.videos))
    good = (len(fps) == len(refs.videos) and all(f > 0 for f in fps) and all(a.ndim == 2 and a.shape[1] == 64 and len(a) for a in refs.audios) and all(x.ndim == 4 and x.shape[0] == 48 and x.numel() for x in (*refs.images, *refs.videos))
            and all(x.shape[1] == 1 for x in refs.images) and len(refs.audios) == len(refs.audio_parents)
            and len(set(parents)) == len(parents) and all(0 <= p < len(refs.videos) for p in parents))
    if not good or not all(x.isfinite().all() for x in (*refs.audios, *refs.images, *refs.videos)):
        raise BadReference("The references are damaged. Encode them again with 'MAGI-2 Home Encode References'.")
    put = lambda x: x.detach().to(device, torch.float32, copy=True)
    audios = [put(a) for a in refs.audios]
    if audios and not getattr(refs, "audio_normalized", True):
        from safetensors.torch import load_file
        s = load_file(stats)
        audios = [(a - s["mean"].float().view(1, 64).to(device)) / s["std"].float().view(1, 64).to(device) for a in audios]
    return Latents(audios, [put(x) for x in refs.images], [put(x) for x in refs.videos], list(refs.audio_parents), fps)
