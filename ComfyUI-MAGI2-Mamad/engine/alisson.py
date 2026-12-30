"""What travels between these nodes and those of MAGI-2-ComfyUI (Alisson) and ComfyUI-MAGI2Wrapper (mesmerlord).

The packs use the same names for their wires but not the same contents. A value is recognised here by what it holds, and ours can be read
in all three ways. Nothing is imported from the other packs."""
import logging
from pathlib import Path

from .settings import not_tested

STATS = Path(__file__).with_name("audio_latent_stats.safetensors")
TEXT_TYPES = "CONDITIONING,MAGI2_COND,MAGI2_TEXT"                    # what our text output is, all at once
TEXTS = "magi2_texts"                                                # as in nodes.py: the prompts of several clips in a CONDITIONING
SOUND_FILES = ("ear_vae.pyt", "ear_vae/pretrained_weight/ear_vae_44k.pyt", "pretrained_weight/ear_vae_44k.pyt", "ear_vae_44k.pyt")      # the same file in the folders of the three packs


# ---- the text

class Text(list):
    """ComfyUI's CONDITIONING, [[tensor [1, n, 5120], {}]], with the texts of several clips under TEXTS.
    MAGI-2-ComfyUI reads it as a dict, ComfyUI-MAGI2Wrapper as a tensor [n, 5120]."""
    prompts = ("",)

    @classmethod
    def of(cls, conditioning, prompts):
        it = cls(conditioning)
        it.prompts = list(prompts)
        return it

    def _dict(self):
        texts = self[0][1].get(TEXTS)
        return dict(text=self[0][0][0].bfloat16(), prompt=self.prompts[0], **(dict(texts=list(texts), prompts=list(self.prompts)) if texts else {}))

    def get(self, name, other=None):
        return self._dict().get(name, other)

    def __getitem__(self, at):
        return self._dict()[at] if isinstance(at, str) else super().__getitem__(at)

    def _tensor(self):
        if TEXTS in self[0][1]:
            raise ValueError("This sampler makes one clip from one prompt. Connect a text with a single prompt.")
        return self["text"]

    ndim = property(lambda self: self._tensor().ndim)
    shape = property(lambda self: self._tensor().shape)

    def to(self, *args, **kwargs):
        return self._tensor().to(*args, **kwargs)


# ---- video and sound

class Samples(tuple):
    """(video [48, T, h, w] normalised, sound [tokens, 64], fps, path of the sound's statistics), as in ComfyUI-MAGI2Wrapper.
    MAGI-2-ComfyUI reads it as a dict. still, lead: the extra frames at its end and at its beginning, which our Decode removes. The other packs make none."""
    still = lead = 0

    @classmethod
    def of(cls, video, sound, fps, stats=STATS, still=0, lead=0):
        it = cls((video, sound, fps, stats))
        it.still, it.lead = still, lead
        return it

    def get(self, name, other=None):
        video, sound, fps, stats = self
        return dict(video_lat=video, audio_lat=sound, video_lats=[video], audio_lats=[sound], batch_size=1, fps=fps, width=video.shape[-1] * 16, height=video.shape[-2] * 16,
                    model_path=Path(stats), code_dir=Path(stats).parent, recommended_tile_size=512).get(name, other)

    def __getitem__(self, at):
        if not isinstance(at, str):
            return super().__getitem__(at)
        value = self.get(at)
        if value is None:
            raise KeyError(at)
        return value


def is_theirs(samples):
    """The dict of MAGI-2-ComfyUI. ComfyUI's LATENT is a dict too."""
    return isinstance(samples, dict) and "video_lat" in samples


def clips(samples):
    """What the sampler of any pack gives -> a list with the Samples of every clip."""
    if samples is None:
        raise ValueError("The sampler got a latent without sound, so there are no samples. Connect its latent to 'VAE Decode'.")
    if not is_theirs(samples):
        return [samples if isinstance(samples, Samples) else Samples(samples)]
    videos, sounds = samples.get("video_lats") or [samples["video_lat"]], samples.get("audio_lats") or [samples["audio_lat"]]
    return [Samples.of(video.float(), sound.float(), float(samples["fps"])) for video, sound in zip(videos, sounds)]


# ---- wrong wires, told before the text is encoded

def _is_link(value):
    return isinstance(value, list) and len(value) == 2 and isinstance(value[0], str)


def references_wire(graph, node):
    """Compares the references that the text encoder sees with those that the sampler gets. graph: the workflow, as ComfyUI's hidden PROMPT.
    Raises if the sampler would leave them out. Writes a warning if only the text encoder does not see them."""
    inputs = (graph or {}).get(str(node), {}).get("inputs", {})
    texts = [inputs[name] for name in ("text", "positive", "negative") if _is_link(inputs.get(name))]
    seen, todo, text_has_them = set(), list(texts), False
    while todo:
        link = todo.pop()
        if not _is_link(link) or link[0] in seen or link[0] not in graph:
            continue
        seen.add(link[0])
        before = graph[link[0]].get("inputs", {})
        text_has_them |= str(graph[link[0]].get("class_type", "")).startswith("MAGI2") and _is_link(before.get("references"))
        todo += before.values()
    if text_has_them and not _is_link(inputs.get("ref_latents")):
        not_tested("The text was encoded with references, but this sampler gets none. Trying anyway. To use them, connect them to ref_latents through an 'Encode References' node.")
    if _is_link(inputs.get("ref_latents")) and texts and not text_has_them:
        logging.getLogger("MAGI-2 Home").warning("The text encoder does not see the references. Connect them to the text node too.")


def own_encoder(graph, node):
    """Whether the sampler's text can only come from our own text encoder, which needs next to no RAM. ComfyUI's loader and the other packs may keep the whole file there."""
    graph, inputs = graph or {}, (graph or {}).get(str(node), {}).get("inputs", {})
    todo, seen = [inputs[name] for name in ("text", "positive", "negative") if _is_link(inputs.get(name))], set()
    found = bool(todo)
    while todo and found:
        name = todo.pop()[0]
        if name in seen:
            continue
        seen.add(name)
        kind, before = str(graph.get(name, {}).get("class_type", "")), graph.get(name, {}).get("inputs", {})
        if kind not in ("MAGI2HomeTextEncode", "MAGI2HomeTextEncodeSeveral", "MAGI2HomeForKSampler"):
            links = [before["clip"]] if _is_link(before.get("clip")) else [x for x in before.values() if _is_link(x)]       # the words of a prompt load nothing
            found = bool(links)
            todo += links
    return found


def frame_size(name, frame, width, height):
    """An encoded picture [48, 1, h, w] of another pack must have the clip's size."""
    if tuple(frame.shape) != (48, 1, height // 16, width // 16):
        size = f"{frame.shape[-1] * 16} x {frame.shape[-2] * 16}" if frame.ndim == 4 and tuple(frame.shape[:2]) == (48, 1) else f"a latent of shape {tuple(frame.shape)}"
        raise ValueError(f"{name} is {size}, but the clip is {width} x {height}. Both must have the same size.")


# ---- the CLIP of 'MAGI-2 Home for KSampler' in the text nodes of MAGI-2-ComfyUI, which put MAGI-2's frame around the prompt themselves

def numbers(tokenizer, text):
    """The tokens of a piece of text, in ComfyUI's form."""
    return {"qwen35_27b": [[(i, 1.0) for i in tokenizer(text, add_special_tokens=False)["input_ids"]]]}


def ids(tokens):
    return [int(pair[0]) for part in next(iter(tokens.values())) for pair in part]


def check_layer(layer):
    if layer != -3:
        not_tested(f"MAGI-2 reads layer -3 of its text encoder. 'CLIP Set Last Layer' with {layer} has no effect.")
