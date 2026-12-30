"""What became of settings and inputs: larger references, long sounds and sounds with many channels, odd sizes, the length with a last picture, and samplers. The report says it, and says nothing if nothing was changed.
python tests/test_notes.py COMFYUI, without a card and without weights"""
import asyncio, contextlib, importlib, os, sys
from pathlib import Path
ROOT, COMFY = os.path.dirname(os.path.dirname(os.path.abspath(__file__))), os.path.abspath(sys.argv[1])
sys.path.insert(0, COMFY); os.chdir(COMFY); sys.argv = ["main.py"]
from comfy.cli_args import args
args.cpu = True
import torch
import nodes
import numpy as np
assert asyncio.run(nodes.load_custom_node(ROOT)), "the nodes did not load"
O = sys.modules[nodes.NODE_CLASS_MAPPINGS["MAGI2HomeEmptyLatent"].__module__]
I, R, S, V, P, G = (importlib.import_module(O.__package__ + "." + name) for name in ("inputs", "references", "settings", "ear_vae", "alisson", "generations"))
from comfy.model_management import InterruptProcessingException  # noqa: F401, the pack needs a whole ComfyUI
O._part = I._part = lambda name, what: name
heard = []


def encode(file, stats, wave, device, interrupt=None):
    heard.append(tuple(wave.shape))
    return wave[:, :wave.shape[1] // 1024 * 1024].mean(0).view(-1, 1024)[:, :64].clone()


V.encode = encode
sound = lambda seconds, channels=2, rate=44100: dict(waveform=torch.rand(1, channels, round(seconds * rate)) - .5, sample_rate=rate)
S.told()

# Empty Latent
make = lambda *a, **k: O.MAGI2HomeEmptyLatent().make(*a, **k)[0]
plain = make(896, 512, 5., 12.5)
assert I.NOTES not in plain and not S.told()
odd = make(1920, 1080, 5., 12.5)
assert odd["samples"].unbind()[0].shape[-2:] == (67, 120) and not S.told() and odd[I.NOTES] == ["The clip is 1920 x 1072, not 1920 x 1080: width and height must be multiples of 16."]


class Vae:
    latent_channels = 48
    encode = staticmethod(lambda x: torch.zeros(1, 48, (len(x) + 3) // 4, x.shape[1] // 16, x.shape[2] // 16))


picture, two = torch.rand(1, 128, 192, 3), torch.rand(2, 128, 192, 3)
both = make(192, 128, 5., 12.5, first_frame=picture, last_frame=picture, vae=Vae)
assert len(both[I.NOTES]) == 1 and "4.88 s, not 5 s" in both[I.NOTES][0], both[I.NOTES]
for more in (dict(first_frame=picture), dict(last_frame=picture), dict(first_frame=picture, last_frame=picture, seconds=61 / 12.5)):
    assert I.NOTES not in make(**{**dict(width=192, height=128, seconds=5., fps=12.5, vae=Vae), **more}), more
assert make(192, 128, 5., 12.5, first_frame=two, vae=Vae)[I.NOTES] == ["first_frame: Only the first of 2 pictures is used."]
assert I.NOTES not in make(192, 128, 5., 12.5, guide_audio=sound(5)) and I.NOTES not in make(192, 128, 5., 12.5, guide_audio=sound(2))
said = make(192, 128, 5., 12.5, guide_audio=sound(9, 6))[I.NOTES]
assert said == ["guide_audio has 6 channels. They are mixed down to stereo.", "guide_audio runs 9.0 s and the clip 5.0 s. The rest of it is not used."], said
S.told()

# sounds
wave = torch.rand(6, 100) - .5
assert R.stereo(wave[:2]) is not wave and torch.equal(R.stereo(wave[:2]), wave[:2]) and torch.equal(R.stereo(wave[:1]), wave[:1]) and R.stereo(wave).shape == (2, 100) and R.stereo(wave).abs().max() <= .5
vae = O.SoundVAE()
x = torch.rand(1, 5 * 44100, 2) - .5
heard.clear()
short = vae.encode(x)
want = encode(None, None, R.fit_sound(R.Sound(x[0].T, 44100), None), None).T[None]
assert torch.equal(short, want) and short.is_contiguous() and not S.told()                        # as before
heard.clear()
assert vae.encode(torch.rand(2, 45 * 44100, 2)).shape == (2, 64, 45 * 44100 // 1024) and heard == [(2, 45 * 44100)] * 2 and not S.told()
assert vae.encode(torch.rand(1, 44100, 6)).shape[1] == 64 and S.told() == ["The sound for 'VAE Encode Audio' has 6 channels. They are mixed down to stereo."]
try:
    vae.encode(torch.rand(1, 64, 64, 3)); raise SystemExit("a picture was taken for a sound")
except S.SetupError:
    pass

# references
assert R.shrink(1024, 1024) == R.shrink(1024, 1024, 1.) == (1024, 1024) and R.shrink(1024, 1024, .5) == (512, 512) and R.shrink(1024, 512, 1., 768) == (768, 384) and R.shrink(1024, 512, 1., 4096) == (1024, 512)
assert R.shrink(1024, 1024, 2.) == (2048, 2048) and R.shrink(1024, 512, 4., 1536) == (1536, 768)
photo, film = torch.rand(1, 64, 64, 3), torch.rand(30, 64, 96, 3)
bundle = R.add(R.add(None, photo), None, film, None, 12.5)
latent = lambda frames: torch.zeros(48, (len(frames) + 3) // 4, frames.shape[1] // 16, frames.shape[2] // 16)
listen = lambda wave: torch.zeros(4, 64)
one, large = (R.encode(bundle, latent, listen, image_scale=n, video_scale=n) for n in (1., 2.))
assert not one.notes and len(large.notes) == 2 and large.images[0].shape[-1] == 2 * one.images[0].shape[-1] and large.videos[0].shape[-2:] == (8, 12) and one.videos[0].shape[-2:] == (4, 6)
assert S.told() == large.notes and "image_scale is 2" in large.notes[0] and "not tested yet" in large.notes[1]
assert not R.encode(R.add(None, photo), latent, listen, video_scale=2.).notes and not S.told()              # there is no video
surround = R.encode(R.add(None, None, None, sound(3, 6)), latent, listen)
assert surround.notes == ["The sound of ref_1 has 6 channels. They are mixed down to stereo."] and not R.encode(R.add(None, None, None, sound(3, 1)), latent, listen).notes


# the sampler: its report has the lines of the latent and of the references, and nothing else
class Session:
    reports = ()

    def run(self, text, noise=None, drive=None, levels=None, **k):
        if drive is None:
            return [(v.float(), s.float()) for v, s in noise]
        return drive(lambda which, video, sound, a, b: (video * .1, sound * .1))


class Home:
    def _begin(self, *a, **k):
        return Session(), {}

    def _end(self, session):
        return importlib.import_module(O.__package__ + ".report").add("report", S.told())


text = lambda n: [[torch.rand(1, 6, 5120), {O.MARK: True, "pooled_output": None, **({O.TEXTS: [torch.rand(6, 5120) for _ in range(n)]} if n > 1 else {})}]]


def sample(latent, sampler="euler", cfg=1., positive=None, negative=None, refs=None):
    node = O.MAGI2HomeKSampler()
    node.home = Home()
    return node._run({}, 1, 3, cfg, sampler, "simple", positive or text(1), negative, latent, refs=refs)


out, _, report = sample(make(192, 128, 1., 12.5))
assert report == "report" and I.NOTES not in out, report
out, _, report = sample(make(200, 128, 1., 12.5), refs=large)
assert "CHANGED: The clip is 192 x 128, not 200 x 128" in report and "Note: image_scale is 2" in report and I.NOTES not in out, report
S.told()
small = make(192, 128, 1., 12.5)
assert sample(small, "heun")[2] == "report" and "Note: lms carries the small errors" in sample(small, "lms")[2]
assert sample(small, cfg=2., negative=text(1))[2] == "report" and sample(small, negative=text(3))[2] == "report"          # at cfg 1 nothing of it is used
assert "CHANGED: The negative prompt holds 3 prompts. Only the first" in sample(small, cfg=2., negative=text(3))[2]
assert "CHANGED: The positive prompt holds 2 prompts and is joined with others. Only the first" in sample(small, positive=text(2) + text(1))[2]
assert not S.told()
print("larger references, long sounds, many channels, odd sizes and samplers: the report says what was changed, and only that")
