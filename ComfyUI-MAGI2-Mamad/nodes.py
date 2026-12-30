"""The four nodes: Load Model, Text Encode, Sampler, Decode. Loading this file opens no model and does not touch the card."""
import logging
import re
import time
from pathlib import Path

from .engine.alisson import SOUND_FILES, TEXT_TYPES, Samples, Text, clips, frame_size, is_theirs, own_encoder, references_wire

log = logging.getLogger("MAGI-2 Home")
HERE = Path(__file__).parent
MODEL, TRUNK, QWEN = "magi2_1-2-4bit.safetensors", "magi2_trunk_int8.safetensors", "qwen3.5_27b_w4a8_int.safetensors"          # shown when nothing is installed yet
AUTO = "auto"
TEXTS = "magi2_texts"                                                # in a CONDITIONING: the prompts of several clips
STILL = 2                                                                     # frames at the end of every clip that nearly stand still
DOWNLOAD = "https://huggingface.co/Mamad8/MAGI-2-experts-1-2-4-bit"


def _roots():
    """ComfyUI/models/magi2 and every 'magi2' folder of extra_model_paths.yaml."""
    import folder_paths
    try:
        extra = folder_paths.get_folder_paths("magi2")
    except KeyError:
        extra = ()
    return list(dict.fromkeys([*(Path(p) for p in extra), Path(folder_paths.models_dir) / "magi2"]))


def _found(kind):
    """Name -> path of the installed files, kind "experts" or "trunk": first those in models/diffusion_models, with their subfolders, then
    those in models/magi2. Files with the whole model come before the experts alone, whose 1-bit file stands for all three. Links work."""
    import folder_paths
    words, result = "1-2-4bit|experts_1bit|magi2.*(qtip|w4a8)" if kind == "experts" else "trunk", {}
    fits = lambda name: name.lower().endswith(".safetensors") and re.search(words, name.replace("\\", "/").rsplit("/", 1)[-1].lower())
    for name in folder_paths.get_filename_list("diffusion_models"):
        path = folder_paths.get_full_path("diffusion_models", name) if fits(name) else None
        if path:
            result[name] = Path(path)
    for root in [*_roots(), *(map(Path, folder_paths.get_folder_paths("diffusion_models")) if kind == "experts" else ())]:
        if not root.is_dir():
            continue
        for child in sorted(root.iterdir()):
            inside = sorted(child.iterdir()) if child.is_dir() and not child.name.startswith(".") else []
            for path in (child, *inside):
                planes = kind == "experts" and (path / "planes.bin").is_file() and (path / "index.json").is_file()       # as our converter writes it
                planes = planes or kind == "experts" and _in_parts(path)
                if planes or (path.is_file() and fits(path.name)):
                    result.setdefault(path.relative_to(root).as_posix(), path)
    return dict(sorted(result.items(), key=lambda item: "1-2-4bit" not in item[0].lower()))


def _in_parts(path):
    """True for a folder with one of the models of MAGI-2-ComfyUI in parts."""
    if not (path / "model.safetensors.index.json").is_file():
        return False
    from .engine.one_size import is_one
    return is_one(path)


def _names(kind):
    return ([AUTO, *_found(kind)] if kind == "trunk" else list(_found(kind)) or [MODEL],)


def _files(experts, trunk):
    """(paths of the three experts files, path of the trunk). In the file with the whole model, all four are the same."""
    paths = _path("experts", experts)
    if trunk != AUTO:
        return paths, _path("trunk", trunk)
    if isinstance(paths, list) and paths[0] == paths[1]:
        return paths, paths[0]
    found = _found("trunk")
    return paths, _path("trunk", TRUNK if TRUNK in found or not found else next(iter(found)))


def _path(kind, name):
    """Only what _found() lists: a name from a workflow file is never used as a path. For the experts, the paths of the three
    files, or three times the file with the whole model."""
    import folder_paths
    found = _found(kind)
    if name not in found:
        folders = folder_paths.get_folder_paths("diffusion_models")      # the first may be the older name, models/unet
        where = next((p for p in folders if Path(p).name == "diffusion_models"), folders[0])
        others = ", with the two 2-bit files," if "experts_1bit" in name.lower() else ""
        hint = f" Or choose an installed file: {', '.join(found)}." if found else ""
        raise FileNotFoundError(f"{name} was not found: download it from {DOWNLOAD}{others} and put it in {where}, then refresh the page.{hint}")
    path = found[name]
    from .engine.one_size import is_one
    if kind == "experts" and is_one(path):
        return [str(path)] * 3
    if kind != "experts" or path.is_dir():
        return path
    from .engine.files import SafeFile
    from .engine.pieces import is_whole, partners
    try:
        if is_whole(SafeFile(path)):
            return [str(path)] * 3
    except (ValueError, KeyError, OSError) as e:
        raise RuntimeError(f"{path} cannot be read as a safetensors file: {e}. Download it again.") from None
    result = [str(path)]
    for other in partners(path)[1:]:                                 # beside the first, or in any other folder that ComfyUI knows
        others = [n for n in folder_paths.get_filename_list("diffusion_models") if Path(n).name == Path(other).name]
        result.append(other if Path(other).is_file() else folder_paths.get_full_path("diffusion_models", others[0]) if others else None)
    if result[1] is None:
        raise FileNotFoundError(f"{Path(partners(path)[1]).name} was not found: download it from {DOWNLOAD} and put it beside {name}.")
    return result


def _part(name, what):
    """A file of models/magi2 with a fixed name."""
    import folder_paths
    for root in [*_roots(), *map(Path, folder_paths.get_folder_paths("vae"))]:
        for file in SOUND_FILES if name == SOUND_FILES[0] else (name,):
            if (root / file).is_file():
                return root / file
    raise FileNotFoundError(f"{name} was not found: it {what}. Download https://huggingface.co/earlab/EAR_VAE/resolve/main/pretrained_weight/ear_vae_44k.pyt and save it as {_roots()[-1] / name}.")


WAN = "https://huggingface.co/Comfy-Org/Wan-2.2/resolve/main/split_files/vae/wan2.2_vae.safetensors"


def _after(graph, node):
    """The nodes that get something from this one, directly or through others."""
    ways, seen = [str(node)], set()
    while ways:
        at = ways.pop()
        for other, it in graph.items():
            if other not in seen and any(isinstance(v, (list, tuple)) and len(v) == 2 and str(v[0]) == at for v in it.get("inputs", {}).values()):
                seen.add(other)
                ways.append(other)
    return seen


def look_ahead(graph, node):
    """Before a clip is computed: do the wires fit, and can our Decode behind this node work? ComfyUI drops an output whose file is missing, but still computes
    the clip for the others, such as the report. graph: the workflow, as ComfyUI's hidden PROMPT."""
    references_wire(graph, node)
    behind = [graph[at] for at in _after(graph or {}, node) if graph[at].get("class_type") == "MAGI2HomeDecode"]
    if not behind:
        return
    _part("ear_vae.pyt", "makes the sound")
    for link in (it["inputs"].get("vae") for it in behind):
        loader = graph.get(str(link[0]), {}) if isinstance(link, (list, tuple)) and len(link) == 2 else {}
        name = loader.get("inputs", {}).get("vae_name")
        if loader.get("class_type") != "VAELoader" or not isinstance(name, str):
            continue
        import folder_paths
        import nodes
        try:
            known = name in nodes.VAELoader.vae_list(nodes.VAELoader)
        except Exception:                                            # another ComfyUI: it says so itself, later
            continue
        if not known:
            where = folder_paths.get_folder_paths("vae")[0]
            raise FileNotFoundError(f"{name} was not found: download it from {WAN} and put it in {where}, then refresh the page. Without it, the finished clip could not be decoded."
                                    if Path(name.replace("\\", "/")).name == Path(WAN).name else
                                    f"{name} was not found. Choose another file in 'Load VAE': the clip needs {Path(WAN).name}. To get it, download it from {WAN} and put it in {where}, then refresh the page.")


def _texts():
    """The text encoder's files that fit, the one we use first."""
    import folder_paths
    names = [n for n in folder_paths.get_filename_list("text_encoders") if "qwen3.5" in n.lower() and "27b" in n.lower() and n.endswith(".safetensors")]
    return sorted(names, key=lambda n: ("w4a8" not in n.lower(), n)) or [QWEN]


def _empty_card():
    """Moves ComfyUI's models off the card."""
    import gc
    from comfy import model_management as mm
    mm.throw_exception_if_processing_interrupted()
    mm.unload_all_models()
    gc.collect()
    mm.soft_empty_cache()
    return mm


def encode_prompts(text_encoder, prompts, node_id=None, references=None):
    """[tokens, 5120] of every prompt. All go through the text encoder in one pass, each with the same references."""
    import folder_paths
    from comfy.utils import ProgressBar
    from .engine import report, references as R
    from .engine.text import IMAGE, _size, encode
    start, groups = time.time(), () if references is None else R.bundle(references).groups
    R.check(groups)
    smaller = [f"ref_{i} at {w} x {h} instead of {g.image.shape[1]} x {g.image.shape[0]}" for i, g in enumerate(groups, 1) if g.kind == "image" for w, h in [_size(1, g.image.shape[1], g.image.shape[0], *IMAGE)]
               if w * h < .9 * g.image.shape[0] * g.image.shape[1]]                 # not for the few pixels of rounding
    if smaller:
        _say(node_id)(f"Reference pictures: {sum(g.kind == 'image' for g in groups)}. The text encoder sees {', '.join(smaller)}.")
    path, mm = folder_paths.get_full_path_or_raise("text_encoders", text_encoder), _empty_card()
    bar = ProgressBar(1, node_id=node_id)
    try:
        texts = encode(path, prompts, mm.get_torch_device(), mm.throw_exception_if_processing_interrupted, lambda done, total: bar.update_absolute(done, total), groups)
        report.parts["text_seconds"] = time.time() - start
        return texts
    finally:
        mm.soft_empty_cache()


def conditioning(texts, **more):
    """[tokens, 5120] of every prompt -> one CONDITIONING. A batch of clips takes them in turn."""
    return [[texts[0][None].float(), {**({TEXTS: texts} if len(texts) > 1 else {}), **more}]]


def _embeddings(text):
    """What _embedding() gives, for every prompt in it."""
    if isinstance(text, dict):
        return list(text.get("texts") or [text["text"]])
    if isinstance(text, (list, tuple)) and len(text) == 1:
        return list(text[0][1].get(TEXTS) or text[0][0])
    return [_embedding(text)]


def _embedding(text):
    """[tokens, 5120] from ComfyUI's CONDITIONING, or from the text nodes of ComfyUI-MAGI2Wrapper (a tensor) and MAGI-2-ComfyUI (a dict)."""
    many = "This sampler makes one clip from one prompt. Connect a single prompt."
    if isinstance(text, dict):
        if len(text.get("texts") or ()) > 1:
            raise ValueError(many)
        return text["text"]
    if isinstance(text, (list, tuple)):
        if len(text) != 1 or len(text[0][0]) != 1 or TEXTS in text[0][1]:
            raise ValueError(many)
        return text[0][0][0]
    return text


def _say(node_id):
    """Writes a line into the log and under the node."""
    def say(line):
        log.info(line)
        try:
            from server import PromptServer
            PromptServer.instance.send_progress_text(line, node_id)
        except Exception:                                            # only a message under the node
            pass
    return say


def _is_picture(frame):
    return frame is not None and frame.shape[-1] in (3, 4) and not (frame.shape[0] == 48 and frame.shape[1] == 1)


def _samples(samples):
    """A list with (video [48, T, h, w] normalised, sound [tokens, 64], fps, path of the sound's statistics) of every clip, also from a LATENT with video and sound."""
    if not isinstance(samples, dict) or is_theirs(samples):
        return clips(samples)
    from comfy.latent_formats import Wan22
    from .engine.official import clip_fps
    if not getattr(samples["samples"], "is_nested", False):
        raise ValueError("This latent has no sound. Use 'VAE Decode', or connect the latent of a MAGI-2 sampler.")
    video, sound = samples["samples"].unbind()[:2]
    fps = clip_fps(video.shape[2], sound.shape[2])
    return [Samples.of(v, s.T.float().contiguous(), fps, still=samples.get("magi2_still", 0), lead=samples.get("magi2_lead", 0)) for v, s in zip(Wan22().process_in(video.float()), sound)]


SEED = "The random numbers that the clip starts from. The same seed gives exactly the same clip only with the same version of these nodes on the same kind of card: other cards round differently."
NEEDS_VAE = "A picture in first_frame or last_frame needs a VAE: connect 'Load VAE' with wan2.2_vae.safetensors."
WRONG_VAE = "This VAE does not fit. Load wan2.2_vae.safetensors."


class MAGI2HomeLoadModel:
    CATEGORY = "MAGI-2 Home"
    RETURN_TYPES = ("MAGI2_HOME_MODEL",)
    RETURN_NAMES = ("model",)
    OUTPUT_TOOLTIPS = ("For 'MAGI-2 Home Sampler', which loads it.",)
    FUNCTION = "load"
    DESCRIPTION = "Chooses the files and the memory for the full MAGI-2."

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "experts": (*_names("experts"), {"display_name": "model", "tooltip": "magi2_1-2-4bit holds the whole model. With separate files, choose the 1-bit file; the others are found beside it. The QTIP and 4-bit (w4a8) files of Alisson's MAGI-2-ComfyUI work too: they have the same bits for every expert, so quality and bits change nothing. Read during every step: keep it on your fastest SSD."}),
            "trunk": (*_names("trunk"), {"default": AUTO, "advanced": True, "tooltip": "The 4% of the model outside the experts. auto: from the model file, otherwise the installed trunk file."}),
            "ram_gb": ("INT", {"default": 0, "min": 0, "max": 10000, "tooltip": "RAM for the experts, in GB. More is faster. 0: all that is free, minus room for the rest of the PC. It stays reserved for the next clip. Lower it if other programs run out of RAM."}),
            "trunk_layers": ("INT", {"default": -1, "min": -1, "max": 40, "advanced": True, "tooltip": "How many of the trunk's 40 layers stay on the card. The others wait in RAM. -1: as many as fit."}),
        }, "optional": {
            "card_gb": ("FLOAT", {"default": -1.0, "min": -1.0, "max": 10000.0, "step": 0.5, "advanced": True, "tooltip": "GB of the card for experts that stay there. -1: what is left beside the trunk layers and a safe margin."}),
            "ssd_gb_s": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 100.0, "step": 0.1, "advanced": True, "tooltip": "Reading speed of the SSD in GB/s. 0: measured for 1.5 seconds, once, and remembered."}),
            "read_ahead": (["auto", "on", "off"], {"default": "auto", "advanced": True, "tooltip": "Reserve the RAM and start reading the experts while the text is encoded. auto: only if the RAM is enough for both, otherwise encoding becomes very slow."}),
            "retries": ("INT", {"default": 3, "min": 0, "max": 100, "advanced": True, "tooltip": "New tries when the card's memory runs out, each with 2.5 GB less for the experts. Finished steps are kept."}),
            "unload_models": ("BOOLEAN", {"default": True, "advanced": True, "tooltip": "Move ComfyUI's other models off the card before sampling."}),
            "self_test": ("BOOLEAN", {"default": True, "advanced": True, "tooltip": "Test the card's arithmetic before the first clip, and again after a new driver, card, PyTorch or version of these nodes."}),
            "keep_timings": ("BOOLEAN", {"default": True, "advanced": True, "tooltip": "Add one line per finished clip, and one per decoded clip, to magi2_home/runs.jsonl in ComfyUI's user folder: size, settings, times. No prompt, no file names. It stays on this PC; the time estimate learns from it."}),
            "keep_free_gb": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 10000.0, "step": 0.25, "advanced": True, "tooltip": "GB of the card that stay free for the screen and other programs. If they take more during a clip, raise it."}),
            "min_bits": (["auto", "1", "2", "4"], {"default": "auto", "advanced": True, "tooltip": "No effect with Alisson's files. The fewest bits per weight that an expert may get in a step. auto: 1, or 2 with a LoRA and fewer than 10 steps, where experts at 1 bit left coloured streaks. "
                                                                                     "auto does not change bits that you wrote yourself. 2 or 4 also raises those, and more is read from the SSD."}),
            "piece_tokens": ("INT", {"default": 0, "min": -1, "max": 10000000, "advanced": True, "tooltip": "How many tokens of a clip the card computes at once. 0: auto, the whole clip if it fits, otherwise pieces. -1: always the whole clip. Smaller pieces need less of the card and take longer; the clip stays the same. Rounded to 128. 5 s at 896x512 has about 30,000 tokens."}),
            "waiting_tokens": ("INT", {"default": -1, "min": -1, "max": 10000000, "advanced": True, "tooltip": "Only with piece_tokens above 0. How many tokens wait in RAM while the card computes others, 49 KB each. More frees more of the card and takes longer. -1: as many as needed."}),
            "trunk_from_ssd": (["auto", "off"], {"default": "auto", "advanced": True, "tooltip": "auto: trunk layers that fit neither on the card nor in RAM are read from the SSD in every step. That takes longer; the clip stays the same."}),
        }}

    @classmethod
    def VALIDATE_INPUTS(cls, experts):                               # ComfyUI repeats the message for every argument named here
        from comfy import model_management as mm
        from .engine.settings import SetupError, check_card
        try:
            check_card(mm.get_torch_device())                        # first: nobody should download 318 GB for a PC that cannot run it
        except SetupError as e:
            return str(e)
        try:
            _files(experts, AUTO)
        except (RuntimeError, FileNotFoundError) as e:
            return str(e)
        return True

    def load(self, experts, trunk, ram_gb, trunk_layers, card_gb=-1., ssd_gb_s=0., read_ahead="auto", retries=3, unload_models=True, self_test=True, keep_timings=True, keep_free_gb=1., min_bits="auto",
             piece_tokens=0, waiting_tokens=-1, trunk_from_ssd="auto"):
        from .engine.settings import by_hand
        experts, trunk = _files(experts, trunk)
        return (dict(experts=experts, trunk=trunk, ram_gb=ram_gb or None, trunk_layers=None if trunk_layers < 0 else trunk_layers, card_gb=None if card_gb < 0 else card_gb,
                     ssd_gb_s=ssd_gb_s or None, options=dict(read_ahead=read_ahead, retries=retries, keep_free_gb=keep_free_gb, **by_hand(piece_tokens, waiting_tokens, trunk_from_ssd)), unload_models=unload_models, self_test=self_test, keep_timings=keep_timings,
                     min_bits=None if min_bits == "auto" else int(min_bits)),)


NO_LORA = "The LoRA {} was not found. Put it in models/loras or models/magi2/loras and refresh the page, or choose another one."


def _loras():
    """Name -> path of the files in models/loras, then of those in models/magi2/loras."""
    import folder_paths
    result = {name: folder_paths.get_full_path("loras", name) for name in folder_paths.get_filename_list("loras")}
    for root in _roots():
        for path in sorted((root / "loras").rglob("*.safetensors")):
            result.setdefault(str(Path("magi2") / path.relative_to(root / "loras")), str(path))
    return result


def _with_lora(loras, lora_name, strength_model, skip_layers="", first_step=1, last_step=10000):
    """The list of LoRAs with one more."""
    from .engine.lora import check, layer_numbers
    path = _loras().get(lora_name)
    if path is None:
        raise FileNotFoundError(NO_LORA.format(lora_name))
    check(path)
    steps = dict(first=int(first_step)) if first_step > 1 else {}
    if last_step < 10000:
        steps["last"] = int(last_step)
    return [*loras, dict(path=path, strength=strength_model, skip=layer_numbers(skip_layers), **steps)]


class MAGI2HomeLoadLoRA:
    CATEGORY = "MAGI-2 Home"
    RETURN_TYPES = ("MAGI2_HOME_MODEL",)
    RETURN_NAMES = ("model",)
    OUTPUT_TOOLTIPS = ("For 'MAGI-2 Home Sampler', 'MAGI-2 Home for KSampler' or another LoRA.",)
    FUNCTION = "load"
    DESCRIPTION = "Adds a LoRA made for MAGI-2. Connect several in a row to combine them."

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MAGI2_HOME_MODEL",),
            "lora_name": (list(_loras()), {"tooltip": "From models/loras or models/magi2/loras."}),
            "strength_model": ("FLOAT", {"default": 1.0, "min": -100.0, "max": 100.0, "step": 0.01, "tooltip": "How strongly the LoRA changes the model. 0 switches it off."}),
        }, "optional": {
            "skip_layers": ("STRING", {"default": "", "tooltip": "Layers of the model, 0 to 39, that this LoRA leaves unchanged, such as 0,1,38,39 or 0-1,38-39. Empty: it changes all it was made for."}),
            "first_step": ("INT", {"default": 1, "min": 1, "max": 10000, "tooltip": "The LoRA works from this step on. The steps before it run without it and are as long as in a clip of 16 steps. "
                                   "With a LoRA for few steps, 5 of 10 steps kept the cuts hard that 1 of 8 made soft. Only the scheduler 'simple' changes the length of the steps. 1: from the start."}),
            "last_step": ("INT", {"default": 10000, "min": 1, "max": 10000, "tooltip": "The LoRA works up to this step. The steps after it run without it. 10000: to the end."}),
        }}

    @classmethod
    def VALIDATE_INPUTS(cls, lora_name):
        return lora_name is None or lora_name in _loras() or NO_LORA.format(lora_name)        # None: a wire

    def load(self, model, lora_name, strength_model, skip_layers="", first_step=1, last_step=10000):
        return (dict(model, loras=_with_lora(model.get("loras", ()), lora_name, strength_model, skip_layers, first_step, last_step)),)


class MAGI2HomeTextEncode:
    CATEGORY = "MAGI-2 Home"
    RETURN_TYPES = (TEXT_TYPES,)
    RETURN_NAMES = ("text",)
    OUTPUT_TOOLTIPS = ("The encoded prompt, for the samplers of all three MAGI-2 packs.",)
    FUNCTION = "encode"
    DESCRIPTION = "Encodes the prompt with Qwen3.5-27B, one layer at a time: about 1 GB of the card, almost no RAM."

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "text_encoder": (_texts(), {"tooltip": "Qwen3.5-27B, from models/text_encoders."}),
            "prompt": ("STRING", {"multiline": True, "dynamicPrompts": True, "tooltip": "What happens, one thing after the other. What the camera does. What one hears. References are called ref_1, ref_2, or @Image1, @Video1, @Audio1."}),
        }, "optional": {
            "references": ("MAGI2_REFERENCES,MAGI2_REF_SPEC", {"tooltip": "The pictures, videos and sounds that the prompt speaks of. Connect them to 'MAGI-2 Home Encode References' too."}),
        }, "hidden": {"node_id": "UNIQUE_ID"}}

    @classmethod
    def VALIDATE_INPUTS(cls, text_encoder):
        import folder_paths
        if folder_paths.get_full_path("text_encoders", text_encoder) is None:
            return f"{text_encoder} was not found: download it from https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI and put it in {folder_paths.get_folder_paths('text_encoders')[0]}, then refresh the page."
        return True

    def encode(self, text_encoder, prompt, references=None, node_id=None):
        return (Text.of(conditioning(encode_prompts(text_encoder, [prompt], node_id, references)), [prompt]),)


class MAGI2HomeSampler:
    DEPRECATED = True                                                # hidden in the search, but saved workflows keep working. Its successors are in engine/official.py
    CATEGORY = "MAGI-2 Home"
    RETURN_TYPES = ("LATENT", "MAGI2_SAMPLES", "STRING")
    RETURN_NAMES = ("latent", "samples", "report")
    OUTPUT_TOOLTIPS = ("The video alone, for ComfyUI's own latent nodes and 'VAE Decode' with the Wan 2.2 VAE.", "Video and sound, for 'MAGI-2 Home Decode'.",
                       "What every step read and how long it took, what was chosen automatically, and which setting changes it. Connect 'Preview as Text'.")
    FUNCTION = "sample"
    DESCRIPTION = "Generates video and sound together from a text, and from a first picture if you connect one."

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MAGI2_HOME_MODEL",),
            "text": ("CONDITIONING,MAGI2_TEXT,MAGI2_COND", {"lazy": True}),       # see check_lazy_status
            "width": ("INT", {"default": 896, "min": 64, "max": 16384, "step": 16, "tooltip": "In pixels. 896 x 512 is the size we tested most. Larger needs more of the card's memory."}),
            "height": ("INT", {"default": 512, "min": 64, "max": 16384, "step": 16}),
            "seconds": ("FLOAT", {"default": 5.0, "min": 0.1, "max": 3600.0, "step": 0.1, "tooltip": "Rounded up to the next length the model can make."}),
            "fps": ([12.5, 25.0], {"default": 12.5, "tooltip": "Frames per second. 25 doubles the frames to compute."}),
            "steps": ("INT", {"default": 16, "min": 1, "max": 10000, "tooltip": "The model is made for 16. Fewer are for quick tests. Not used if sigmas is connected."}),
            "seed": ("INT", {"default": 42, "min": 0, "max": 0xffffffffffffffff, "control_after_generate": True, "tooltip": SEED}),
            "quality": (["fast", "balanced", "best"], {"default": "balanced", "tooltip": "How precisely the experts are read, in bits per weight. No effect with Alisson's files. fast: 1.4, judged in two scenes only. "
                                                                                        "balanced: 1.58. best: 2.25, reads 40% more. Not used if bits is a number or a plan."}),
            "bits": ("STRING", {"default": "auto", "advanced": True, "tooltip": "No effect with Alisson's files. auto: as quality says. Your own: a number from 1 to 4 (the first step then takes 1; we tested 1.4 and more), or a plan for all steps such as 1*1+2.25*15. "
                                                                       "rise: more than quality where the SSD is fast enough. Takes longer, and the same seed then gives another clip on another PC."}),
            "video_shift": ("FLOAT", {"default": 7.0, "min": 0.1, "max": 1000.0, "step": 0.1, "advanced": True, "tooltip": "Higher: more steps at high noise."}),
            "audio_shift": ("FLOAT", {"default": 3.0, "min": 0.1, "max": 1000.0, "step": 0.1, "advanced": True, "tooltip": "The same for the sound."}),
        }, "optional": {
            "first_frame": ("IMAGE,MAGI2_FRAME,MAGI2_FIRST_FRAME", {"tooltip": "Experimental. The clip starts with this picture, cropped to its shape."}),
            "vae": ("VAE", {"tooltip": "The Wan 2.2 VAE. Needed when first_frame is a picture."}),
            "sigmas": ("SIGMAS", {"tooltip": "Your own noise levels, from 1 to 0. Replaces steps and video_shift."}),
        }, "hidden": {"node_id": "UNIQUE_ID", "graph": "PROMPT"}}

    def __init__(self):
        self.session = None                                          # holds the RAM share between two clips

    def _begin(self, model, seconds, fps, steps, bits, video_shift, audio_shift, node_id, sigmas=None, levels=None, **size):
        """Frees the card. Returns the session and its settings. levels: noise levels of video and sound, instead of steps, shifts and sigmas."""
        from comfy import model_management as mm
        from dataclasses import replace
        from .engine import settings as S
        from .engine.layout import SHIFT
        from .engine.steps import schedule
        from .engine.when import short_steps

        fps, short = float(fps), short_steps(model.get("loras"))
        try:
            levels = levels or schedule(steps, video_shift, audio_shift, None if sigmas is None else sigmas.flatten().tolist(), short)
        except ValueError as e:
            raise S.SetupError(str(e)) from None
        bits = S.fixed_bits(bits, len(levels[0]) - 1, levels[0][0])
        device = mm.get_torch_device()
        S.check_card(device)
        S.name_card(device)
        if S.few_bits(bits):
            S.not_tested(S.few_bits(bits))
        try:
            from .engine.session import Session
        except ImportError as e:
            from .engine.system import UNTESTED, WINDOWS
            raise RuntimeError(f"A part of PyTorch is missing: {e}. The sampler needs PyTorch with CUDA 12.8 or newer." + (f"\n{UNTESTED}" if WINDOWS else "")) from e
        model = dict(model)
        self.keep_timings, _ = model.pop("keep_timings", True), model.pop("small", None)          # small: the caller makes it, see engine/small.py
        if model.pop("unload_models", True):
            _empty_card()

        say = _say(node_id)
        import folder_paths
        from .engine import selftest
        S.speeds_file = str(Path(folder_paths.get_user_directory()) / "magi2_home" / "ssd.json")
        test = model.pop("self_test", True)
        if test:
            selftest.check(device, str(Path(folder_paths.get_user_directory()) / "magi2_home_selftest.json"), say)
        if test and any(l["strength"] for l in model.get("loras", ())):       # it takes another way through the kernels
            selftest.check(device, str(Path(folder_paths.get_user_directory()) / "magi2_home_selftest_lora.json"), say, lora=True)
        options = model.get("options") or {}
        if options.get("attention") is not None:                     # it follows the clip's own noise schedule
            ours = short and max(abs(a - b) for a, b in zip(levels[0], schedule(len(levels[0]) - 1, video_shift, audio_shift, short=short)[0])) < 1e-6
            own = dict(shift=SHIFT if sigmas is not None else float(video_shift), lora=any(l["strength"] for l in model.get("loras", ())), short=short if ours else 0)
            model["options"] = {**options, "attention": replace(options["attention"], **own)}
        self.session = self.session or Session()
        return self.session, dict(model, **size, seconds=seconds + STILL / fps, fps=fps, levels=levels, bits=bits, device=device, say=say)

    def _end(self, session):
        """After session.run(): the text of the 'report' output. Also keeps the timings, unless that is switched off."""
        import folder_paths
        import torch
        from .engine import report
        text_seconds, report.parts["text_seconds"], report.parts["file"] = report.parts["text_seconds"], None, None
        if self.keep_timings:
            file = Path(folder_paths.get_user_directory()) / "magi2_home" / "runs.jsonl"
            try:
                card = torch.cuda.get_device_properties(torch.cuda.current_device())
                for i, r in enumerate(session.reports):
                    report.keep(r, str(file), card=card.name, card_total_gb=card.total_memory / 1e9, text_seconds=None if i else text_seconds)
                report.parts["file"] = str(file)
                log.info("Timings of this clip added to %s. To switch this off: keep_timings in 'MAGI-2 Home Load Model'.", file)
            except OSError as e:
                log.warning("The timings of this clip could not be written to %s: %s", file, e)
        from .engine.settings import told
        return report.add("\n\n\n".join(report.text(r) for r in session.reports), told())

    def check_lazy_status(self, text=None, seed=0, node_id=None, graph=None, first_frame=None, vae=None, **settings):
        """ComfyUI calls this before it encodes the text. The first step does not depend on the prompt, so its reading starts now;
        and a wrong setting shows at once."""
        from comfy import model_management as mm
        look_ahead(graph, node_id)
        if text is not None:
            return []
        if vae is None and _is_picture(first_frame):
            raise ValueError(NEEDS_VAE)
        if first_frame is not None and (first_frame.shape[-1] not in (3, 4) or tuple(first_frame.shape[:2]) == (48, 1)):
            frame_size("first_frame", first_frame, settings["width"], settings["height"])
        session, settings = self._begin(node_id=node_id, **settings)
        from .engine.settings import TEXT_FILE, TEXT_OWN
        session.prepare(**settings, check=mm.throw_exception_if_processing_interrupted, text_gb=TEXT_OWN if own_encoder(graph, node_id) else TEXT_FILE)
        return ["text"]

    def sample(self, text, seed, node_id=None, graph=None, first_frame=None, vae=None, **settings):
        from comfy import model_management as mm
        from comfy.latent_formats import Wan22
        from comfy.utils import ProgressBar

        text = _embedding(text)
        from .engine.inputs import latent_frame
        notes = []
        frames = {} if first_frame is None else {0: latent_frame("first_frame", first_frame, vae, settings["width"], settings["height"], "crop", _say(node_id), notes)}
        from .engine.settings import note
        from .engine.when import length_note, short_steps
        if settings.get("sigmas") is None:
            notes.append(length_note(settings["steps"], short_steps(settings["model"].get("loras"))))
        for line in filter(None, notes):
            note(line)
        choice, shifts = settings["model"].get("small"), (settings["video_shift"], settings["audio_shift"])
        session, settings = self._begin(node_id=node_id, **settings)
        small = None
        if choice:
            from .engine.layout import lengths, noise
            from .engine.small import for_clips
            (t, a), size = lengths(settings["seconds"], settings["fps"]), (settings["height"] // 16, settings["width"] // 16)
            if settings["levels"][0][0] == 1:
                small = for_clips(choice, noise((48, t, *size), seed, "base_video", "cpu")[None], None, settings["levels"], [noise((a, 64), seed, "base_audio", "cpu")], frames, shifts, mm.get_torch_device(), mm.throw_exception_if_processing_interrupted)
            else:
                from .engine.settings import changed
                changed("Small steps: none, because the sigmas of this old sampler begin below 1. Use 'MAGI-2 Home Sampler'.")
        check, bar = mm.throw_exception_if_processing_interrupted, ProgressBar(1, node_id=node_id)

        def progress(done, total, clean):
            bar.update_absolute(done, total)
            if clean is not None and done < total:
                player.show(clean if isinstance(clean, list) else [clean], settings["fps"])

        from .engine.preview import Player
        with Player(node_id) as player:
            video, sound = session.run(text, seed=seed, frames=frames, check=check, progress=progress, **({"small": small} if small else {}), **settings)
        mm.soft_empty_cache()
        stats = HERE / "engine" / "audio_latent_stats.safetensors"
        return {"samples": Wan22().process_out(video.float()[None])}, Samples.of(video, sound, settings["fps"], stats, STILL), self._end(session)


class MAGI2HomeDecode:
    CATEGORY = "MAGI-2 Home"
    RETURN_TYPES = ("IMAGE", "AUDIO", "FLOAT")
    RETURN_NAMES = ("images", "audio", "fps")
    OUTPUT_TOOLTIPS = ("The frames.", "The sound, as long as the frames.", "Frames per second.")
    FUNCTION = "decode"
    INPUT_IS_LIST, OUTPUT_IS_LIST = True, (True, True, True)           # the nodes after this one run once for every clip
    DESCRIPTION = "Decodes video and sound. Connect all three outputs to 'Create Video'. Several clips become several videos."

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"samples": ("MAGI2_SAMPLES,LATENT", {"tooltip": "Video and sound from the sampler. Either of its outputs fits."}), "vae": ("VAE", {"tooltip": "The Wan 2.2 VAE: wan2.2_vae.safetensors."})},
                "optional": {"video": (["all", *map(str, range(1, 17))], {"default": "all", "advanced": True, "tooltip": "If the sampler made several videos: which one to decode. all: every one, each as its own video."}),
                             "drop_last_frames": ("BOOLEAN", {"default": True, "advanced": True, "tooltip": "The last two frames nearly stand still, four with a last_frame. They are made in addition and removed here, and so is the beginning that a last_frame without a first_frame needs. Nothing is removed from clips of the other MAGI-2 packs, which make none."})}}

    @classmethod
    def VALIDATE_INPUTS(cls):
        try:
            _part("ear_vae.pyt", "makes the sound")
        except FileNotFoundError as e:
            return str(e)
        return True

    def decode(self, samples, vae, video=("all",), drop_last_frames=(True,)):
        clip, clips = 0 if video[0] == "all" else int(video[0]), [c for s in samples for c in _samples(s)]
        if clip > len(clips):
            raise ValueError("There is only 1 video. Set 'video' to 1 or to all." if len(clips) == 1 else f"There are only {len(clips)} videos. Set 'video' to a number from 1 to {len(clips)}, or to all.")
        return tuple(list(x) for x in zip(*(self._decode(c, vae[0], drop_last_frames[0]) for c in (clips if clip == 0 else [clips[clip - 1]]))))

    def _decode(self, samples, vae, drop_last_frames):
        from .engine.loader import fewer_threads
        with fewer_threads():
            return self._decode_one(samples, vae, drop_last_frames)

    def _decode_one(self, samples, vae, drop_last_frames):
        import torch
        from comfy.latent_formats import Wan22
        from comfy.utils import ProgressBar
        from .engine.ear_vae import decode
        from .engine import frames, report
        from .engine.rescue import Rescue
        from .engine.settings import free_ram_gb
        start = time.time()
        file, mm = _part("ear_vae.pyt", "makes the sound"), _empty_card()
        video, sound, fps, stats = samples
        if getattr(vae, "latent_channels", 48) != 48:
            raise ValueError(WRONG_VAE)
        bar, least = ProgressBar(1), video.shape[1] * 4 * video.shape[2] * video.shape[3] * 256 * 3 * 2 / 1e9            # GB of the frames with 16 bits
        with Rescue(samples, risky=least > .8 * free_ram_gb()):
            images, how = frames.decode(vae, Wan22().process_out(video.float()[None]), mm.throw_exception_if_processing_interrupted, lambda done, total: bar.update_absolute(done, total))
            if how:
                log.info("Decode: %s", how)
            _empty_card()
            try:
                with torch.inference_mode():
                    wave = decode(file, stats, sound, mm.get_torch_device(), interrupt=mm.throw_exception_if_processing_interrupted)
            finally:
                mm.soft_empty_cache()
        if report.parts["file"]:
            try:
                report.keep(dict(part="decode", width=images.shape[2], height=images.shape[1], frames=len(images), decode_seconds=time.time() - start), report.parts["file"],
                            card=torch.cuda.get_device_name())
            except (OSError, RuntimeError, AssertionError) as e:
                log.warning("The time of decoding could not be written to %s: %s", report.parts["file"], e)
        if drop_last_frames:
            if samples.still == 3:                                  # a clip made with 2.2.0 and a last picture: of its four frames, the first is blended with the clip, the last is the picture itself
                images[-4] = images[-1]
            images = images[samples.lead:max(samples.lead + 1, len(images) - samples.still)]    # after decoding: with one latent less, the frames before would change too
            wave = wave[..., round(samples.lead * 44100 / fps):]
        return images, {"waveform": wave[..., :round(len(images) * 44100 / fps)], "sample_rate": 44100}, fps


from .engine.rescue import MAGI2HomeLoadLatent  # noqa: E402

NODE_CLASS_MAPPINGS = {"MAGI2HomeLoadModel": MAGI2HomeLoadModel, "MAGI2HomeLoadLoRA": MAGI2HomeLoadLoRA, "MAGI2HomeTextEncode": MAGI2HomeTextEncode, "MAGI2HomeSampler": MAGI2HomeSampler, "MAGI2HomeDecode": MAGI2HomeDecode, "MAGI2HomeLoadLatent": MAGI2HomeLoadLatent}
NODE_DISPLAY_NAME_MAPPINGS = {"MAGI2HomeLoadModel": "MAGI-2 Home Load Model", "MAGI2HomeLoadLoRA": "MAGI-2 Home Load LoRA", "MAGI2HomeTextEncode": "MAGI-2 Home Text Encode",
                              "MAGI2HomeSampler": "MAGI-2 Home Sampler (old)", "MAGI2HomeDecode": "MAGI-2 Home Decode", "MAGI2HomeLoadLatent": "MAGI-2 Home Load Latent"}
