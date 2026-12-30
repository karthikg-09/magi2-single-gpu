"""What a clip can start from besides its text: a first and a last picture, a sound of the user's own, and references.
The two reference nodes are here, and what 'MAGI-2 Home Sampler' does with its pictures and its sound."""
import torch

from . import ear_vae, references as R
from .alisson import frame_size
from .report import Changed
from .settings import SetupError
from ..nodes import HERE, NEEDS_VAE, WRONG_VAE, _empty_card, _is_picture, _part, _say

NOTES = "magi2_notes"                                                # in a LATENT: lines for the sampler's report
STATS = HERE / "engine" / "audio_latent_stats.safetensors"


def wan(vae, frames):
    """Frames [T, H, W, 3] from 0 to 1 -> normalised latent [48, t, H / 16, W / 16]."""
    from comfy.latent_formats import Wan22
    latent = vae.encode(frames)
    if latent.ndim != 5 or latent.shape[1] != 48:
        raise ValueError(WRONG_VAE)
    return Wan22().process_in(latent.float().cpu())[0]


def latent_frame(name, frame, vae, width, height, how, say, notes=None):
    """A picture -> [48, 1, height / 16, width / 16], normalised. Encoded frames of the other MAGI-2 packs pass through.
    The first latent frame stands for one frame of the clip, every other for four: so a last frame is encoded as the end of a still video. notes: a list that gets lines for the report."""
    if not _is_picture(frame):
        return frame
    from comfy.utils import common_upscale
    if vae is None:
        raise ValueError(NEEDS_VAE)
    picture, (h, w) = frame[:1, :, :, :3].movedim(-1, 1), frame.shape[1:3]
    if how == "pad":
        scale = min(width / w, height / h)
        inner = common_upscale(picture, max(1, round(w * scale)), max(1, round(h * scale)), "lanczos", "disabled")
        picture = torch.zeros(1, 3, height, width)
        top, left = (height - inner.shape[2]) // 2, (width - inner.shape[3]) // 2
        picture[:, :, top:top + inner.shape[2], left:left + inner.shape[3]] = inner
    else:
        picture = common_upscale(picture, width, height, "lanczos", "center" if how == "crop" else "disabled")
    more = f" Only the first of {len(frame)} pictures is used." if len(frame) > 1 else ""
    say(f"{name}: {w} x {h} -> {width} x {height} ({how}).{more}")
    if more and notes is not None:
        notes.append(Changed(f"{name}:{more}"))
    picture = picture.movedim(1, -1)
    return wan(vae, picture if name == "first_frame" else picture.expand(9, -1, -1, -1))[:, -1:]


def guide(audio, seconds, say, before=0., notes=None):
    """The user's own sound -> normalised latents [n, 64], as loud as it is. before: seconds of silence in front of it. notes: a list that gets lines for the report."""
    track, mm = R.sound(audio), _empty_card()
    new = R.fit_sound(track, None, R.LONGEST if seconds < R.LONGEST + 1 else seconds)
    if before:
        new = torch.nn.functional.pad(new, (round(before * R.SOUND_HZ), 0))
    try:
        with torch.inference_mode():
            latent = ear_vae.encode(_part("ear_vae.pyt", "reads the sound"), STATS, new, mm.get_torch_device(),
                                    interrupt=mm.throw_exception_if_processing_interrupted)
    finally:
        mm.soft_empty_cache()
    rest = " The rest of it is not used." if track.seconds > seconds + .1 else " The model makes the sound after it." if track.seconds < seconds - .1 else ""
    say(f"guide_audio: {track.seconds:.1f} s at {track.sample_rate} Hz -> 44100 Hz, for a clip of {seconds:.1f} s.{rest}")
    if notes is not None:
        notes += [R.mixed("guide_audio", track.channels)] * (track.channels > 2)
        notes += [f"guide_audio runs {track.seconds:.1f} s and the clip {seconds:.1f} s.{rest}"] * (track.seconds > seconds + .1)
    return latent


INPUTS = {                                                           # of 'MAGI-2 Home Empty Latent', all optional
    "first_frame": ("IMAGE,MAGI2_FRAME,MAGI2_FIRST_FRAME", {"tooltip": "Experimental. The clip starts with this picture."}),
    "last_frame": ("IMAGE,MAGI2_FRAME", {"tooltip": "Experimental: the model was not made for it. The clip ends just before this picture, so another clip can start from it. It works better together with first_frame."}),
    "guide_audio": ("AUDIO", {"tooltip": "Experimental: the model was not made for it. This is the clip's sound, and the model makes a video with it. If it is shorter than the clip, the model goes on from there. For a voice to imitate, use 'MAGI-2 Home Reference'."}),
    "vae": ("VAE", {"tooltip": "The Wan 2.2 VAE. Needed when first_frame or last_frame is a picture."}),
    "frame_fit": (["crop", "pad", "stretch"], {"default": "crop", "tooltip": "What happens to a first picture of another shape than the clip."}),
}
REFS = {"ref_latents": ("MAGI2_REF_LATENTS", {"tooltip": "From 'MAGI-2 Home Encode References'. Give 'MAGI-2 Home Text Encode' the same references. All clips of a batch share them."})}      # of the samplers


def put_in(latent, seconds, node_id=None, first_frame=None, last_frame=None, frame_fit="crop", guide_audio=None, vae=None):
    """An empty LATENT of video and sound -> the same with the given pictures and sound in it, and with a noise mask that keeps them."""
    from comfy.latent_formats import Wan22
    from comfy.nested_tensor import NestedTensor
    from .official import clip_fps
    if first_frame is None and last_frame is None and guide_audio is None:
        return latent
    video, sound = (x.clone() for x in latent["samples"].unbind())
    notes = list(latent.get(NOTES, ()))
    new, say, pictures = [torch.ones_like(x[:, :1]) for x in (video, sound)], _say(node_id), ((0, "first_frame", first_frame), (-1, "last_frame", last_frame))
    if video.shape[2] < 2 and first_frame is not None and last_frame is not None:
        raise SetupError("The clip is too short for a first and a last frame. Make it longer.")
    for i, name, frame in pictures:
        if frame is not None:
            frame = latent_frame(name, frame, vae, video.shape[4] * 16, video.shape[3] * 16, frame_fit, say, notes)
            frame_size(name, frame, video.shape[4] * 16, video.shape[3] * 16)
            video[:, :, i], new[0][:, :, i] = Wan22().process_out(frame.float().cpu()[None])[:, :, 0], 0          # as ComfyUI's own latents
    if guide_audio is not None:
        given = guide(guide_audio, seconds, say, latent.get("magi2_lead", 0) / clip_fps(video.shape[2], sound.shape[2]), notes)[:sound.shape[2]]
        sound[:, :, :len(given)], new[1][:, :, :len(given)] = given.T, 0
    return {**latent, "samples": NestedTensor([video, sound]), "noise_mask": NestedTensor(new), **({NOTES: notes} if notes else {})}


def kept(mask, video=None, sound=None):
    """What the noise masks of video and sound keep in the first clip of a batch: ({number: latent frame}, the beginning of the sound [n, 64] or None).
    None if they ask for something else, such as a part of a picture: then ComfyUI's sampler has to lead."""
    rows = mask[0][0].movedim(1, 0).flatten(1)
    keep, new = ((rows == v).all(1) for v in (0, 1))
    still, free = ((mask[1][0] == v).all(0) for v in (0, 1))
    n = int(still.sum())
    if not bool((keep | new).all() and still[:n].all() and free[n:].all()):
        return None
    if video is None:
        return True
    return {i: video[0, :, i:i + 1] for i in keep.nonzero().flatten().tolist()}, sound[0, :, :n].T.contiguous() if n else None


class MAGI2HomeReference:
    CATEGORY = "MAGI-2 Home"
    RETURN_TYPES = ("MAGI2_REFERENCES",)
    RETURN_NAMES = ("references",)
    OUTPUT_TOOLTIPS = ("For the next 'MAGI-2 Home Reference', for 'MAGI-2 Home Text Encode' and for 'MAGI-2 Home Encode References'.",)
    FUNCTION = "add"
    DESCRIPTION = "Adds something the clip should follow: a person, an object, a place, a style, a movement or a voice."

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {}, "optional": {
            "references": ("MAGI2_REFERENCES,MAGI2_REF_SPEC", {"tooltip": "The references before this one."}),
            "image": ("IMAGE", {"tooltip": "Experimental: face, hair and clothes come through. Hard cuts happen: make several seeds and pick one. Name each picture in the prompt (ref_1, ref_2) and say what to keep. Every picture of a batch is a reference of its own."}),
            "video": ("VIDEO,IMAGE", {"tooltip": "Experimental: the clip follows the movements, but can lose them after a sudden change of direction. 2 to 30 s. From 'Load Video', or frames with the fps below."}),
            "audio": ("AUDIO", {"tooltip": "2 to 30 s. Beside a video, it replaces the video's own sound."}),
            "fps": ("FLOAT", {"default": 12.5, "min": 1.0, "max": 120.0, "step": 0.01, "tooltip": "Only for a video that comes as frames."}),
            "video_sound": ("BOOLEAN", {"default": True, "tooltip": "Also take the sound inside the video."}),
            "too_long": (["stop", "cut"], {"default": "stop", "tooltip": "The model was made for at most 30 s of a video or sound. stop: a longer one is used whole, and a notice says so. cut: only its first 30 s are used."}),
        }, "hidden": {"node_id": "UNIQUE_ID"}}

    def add(self, references=None, image=None, video=None, audio=None, fps=12.5, video_sound=True, too_long="stop", node_id=None):
        if image is None and video is None and audio is None:
            raise ValueError("Connect an image, a video or a sound.")
        return (R.add(R.bundle(references), image, video, audio, fps, video_sound, too_long == "cut", _say(node_id)),)


class MAGI2HomeEncodeReferences:
    CATEGORY = "MAGI-2 Home"
    RETURN_TYPES = ("MAGI2_REF_LATENTS",)
    RETURN_NAMES = ("ref_latents",)
    OUTPUT_TOOLTIPS = ("For 'MAGI-2 Home Sampler'.",)
    FUNCTION = "encode"
    DESCRIPTION = "Encodes the references for the sampler."

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "references": ("MAGI2_REFERENCES,MAGI2_REF_SPEC",),
            "vae": ("VAE", {"tooltip": "The Wan 2.2 VAE: wan2.2_vae.safetensors."}),
            "video_scale": ("FLOAT", {"default": 1.0, "min": 0.05, "max": 4.0, "step": 0.05, "tooltip": "1: the size the model was made for, at most 896 x 512 pixels in area. 0.5 has a quarter of the tokens: faster steps, less detail. Above 1 is larger, and not tested yet."}),
            "image_scale": ("FLOAT", {"default": 1.0, "min": 0.05, "max": 4.0, "step": 0.05, "tooltip": "The same for pictures. 1: about 1 megapixel, 4,096 tokens each."}),
            "longest_side": ("INT", {"default": 0, "min": 0, "max": 16384, "step": 16, "advanced": True, "tooltip": "The most pixels on the long side of a video or picture. 0: no limit."}),
            "video_fps": ("FLOAT", {"default": 12.5, "min": 1.0, "max": 120.0, "step": 0.5, "advanced": True, "tooltip": "Frames taken from every second of a reference video. 12.5 is what the model was made for. Fewer are faster to compute, but quick movements get lost. Other values work only with 'MAGI-2 Home Sampler'."}),
            "image_fit": (["pad", "crop", "stretch"], {"default": "pad", "advanced": True, "tooltip": "How a picture gets one of the model's 14 shapes. pad: black around it, as Sand.ai's own code does."}),
            "loudest": ("FLOAT", {"default": -31.0, "min": -60.0, "max": 0.0, "step": 1.0, "advanced": True, "tooltip": "Louder reference sounds are turned down to this mean, in dB. -31 is Sand.ai's own value. 0: never."}),
        }, "hidden": {"node_id": "UNIQUE_ID"}}

    def encode(self, references, vae, video_scale=1., image_scale=1., longest_side=0, video_fps=12.5, image_fit="pad", loudest=-31., node_id=None):
        from comfy.utils import ProgressBar
        references, say = R.bundle(references), _say(node_id)
        R.check(references.groups)
        mm, bar = _empty_card(), ProgressBar(len(references.groups), node_id=node_id)

        def listen(wave):
            return ear_vae.encode(_part("ear_vae.pyt", "reads the sound"), STATS, wave, mm.get_torch_device(), interrupt=mm.throw_exception_if_processing_interrupted)

        def step():
            mm.throw_exception_if_processing_interrupted()
            bar.update(1)

        try:
            with torch.inference_mode():
                result = R.encode(references, lambda frames: wan(vae, frames), listen, step, say, image_scale, video_scale, longest_side, image_fit, loudest or None, video_fps)
            say(f"All references: {R.count(result):,} tokens")
            return (result,)
        finally:
            mm.soft_empty_cache()


NODE_CLASS_MAPPINGS = {"MAGI2HomeReference": MAGI2HomeReference, "MAGI2HomeEncodeReferences": MAGI2HomeEncodeReferences}
NODE_DISPLAY_NAME_MAPPINGS = {"MAGI2HomeReference": "MAGI-2 Home Reference", "MAGI2HomeEncodeReferences": "MAGI-2 Home Encode References"}
