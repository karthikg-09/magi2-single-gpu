"""Every clip with its own settings: nodes that describe a generation, and one that runs up to 16 of them together."""
import copy
import weakref

from comfy_api.latest import io

from ..nodes import TEXTS, MAGI2HomeSampler, conditioning, look_ahead
from .official import MAGI2HomeKSampler, MAGI2HomeKSamplerAdvanced, clip_count, clip_fps, clips_of, prompts_of
from .settings import SetupError, not_tested, note

MOST = 100
KIND = "MAGI2_GENERATION"


class Generation:
    """Inputs of a sampler that has not run yet. make(home) runs it, and home decides where the model is computed."""
    def __init__(self, sampler, inputs):
        self.sampler, self.inputs = sampler, inputs

    def make(self, home):
        """(latent, samples), as the sampler gives them."""
        node = self.sampler()
        node.home = home
        latent, samples, _ = node.sample(**self.inputs)
        return latent, samples[0]

    def _positive(self):
        return self.inputs["positive"]

    def _single(self, i, text):
        """The inputs that differ for clip i, besides its latent and noise. text: its prompt, or None if there is one for all."""
        seed = "noise_seed" if "noise_seed" in self.inputs else "seed"
        return {seed: self.inputs[seed] + i, **({} if text is None else {"positive": conditioning([text])})}

    def split(self):
        """A generation with several prompts or a batch, as one per clip: then all of them can run side by side."""
        latent, noise, texts = self.inputs["latent_image"], self.inputs.get("noise"), prompts_of(self._positive())
        x = latent["samples"]
        batch = len(x.unbind()[0] if getattr(x, "is_nested", False) else x)
        count = clip_count(batch, len(texts))
        if count == 1:
            return [self]
        return [type(self)(self.sampler, {**self.inputs, "latent_image": clips_of(latent, [i]), **({} if noise is None else {"noise": OneNoise(noise, count, i)}), **self._single(i, texts[i % len(texts)] if texts else None)})
                for i in range(count)]

    def files(self):
        """The model file. Only generations with the same one share a run."""
        model = self.inputs["model"]
        return str(model["experts"]), str(model["trunk"])

    def about(self):
        """For the report: seconds, steps and sampler."""
        i = self.inputs
        own = i.get("sigmas") is not None
        return dict(seconds=_length(i["latent_image"]), steps=f"{len(i['sigmas']) - 1 if own else i['steps']} steps",
                    sampler=(_name(i["sampler"]) if i.get("sampler") is not None else i["sampler_name"]) + ("" if own else " " + i["scheduler"]))


class OneNoise:
    """NOISE for one clip of a batch: what the whole batch would give it."""
    def __init__(self, noise, count, i):
        self.noise, self.count, self.i, self.seed = noise, count, i, noise.seed + i

    def generate_noise(self, latent):
        return clips_of({"samples": self.noise.generate_noise(clips_of(latent, [0] * self.count))}, [self.i])["samples"]


def _name(sampler):
    return getattr(getattr(sampler, "sampler_function", None), "__name__", type(sampler).__name__).removeprefix("sample_")


def _length(latent):
    video, sound = latent["samples"].unbind()[:2] if getattr(latent["samples"], "is_nested", False) else (latent["samples"], None)
    fps = clip_fps(video.shape[2], sound.shape[2]) if sound is not None else 12.5
    return f"{(video.shape[2] - 1) * 4 / fps:.3g} s"


class CustomGeneration(Generation):
    """The same for ComfyUI's SamplerCustomAdvanced."""
    def make(self, home):
        from comfy.latent_formats import Wan22
        from comfy_extras.nodes_custom_sampler import SamplerCustomAdvanced
        from .alisson import Samples
        from .inputs import NOTES
        for line in self.inputs["latent_image"].get(NOTES, ()):
            note(line)
        i = dict(self.inputs, guider=self._own(self.inputs["guider"], home))
        latent = SamplerCustomAdvanced.execute(i["noise"], i["guider"], i["sampler"], i["sigmas"], i["latent_image"])[0]
        if not getattr(latent["samples"], "is_nested", False):
            return latent, None
        video, sound = latent["samples"].unbind()[:2]
        raw = i["guider"].model_patcher.model.raw or [(Wan22().process_in(video.float())[0], sound[0].T.float().contiguous())]
        return latent, Samples.of(*raw[0], clip_fps(video.shape[2], sound.shape[2]), still=latent.get("magi2_still", 0), lead=latent.get("magi2_lead", 0))

    def _positive(self):
        return (getattr(self.inputs["guider"], "original_conds", None) or {}).get("positive")

    def _single(self, i, text):
        if text is None:
            return {}
        guider = copy.copy(self.inputs["guider"])
        only, = self._positive()
        guider.original_conds = {**guider.original_conds, "positive": [{**{k: v for k, v in only.items() if k != TEXTS}, "cross_attn": text[None].float()}]}
        return {"guider": guider}

    def files(self):
        model = getattr(getattr(getattr(self.inputs["guider"], "model_patcher", None), "model", None), "settings", {}).get("model") or {}
        return str(model.get("experts")), str(model.get("trunk"))

    def about(self):
        i = self.inputs
        return dict(seconds=_length(i["latent_image"]), steps=f"{len(i['sigmas']) - 1} steps", sampler=_name(i["sampler"]))

    @staticmethod
    def _own(guider, home):
        """The guider with a model object of its own: several generations may share one MODEL, and each keeps notes on it while it runs."""
        patcher = getattr(guider, "model_patcher", None)
        if not hasattr(getattr(patcher, "model", None), "home"):
            raise SetupError("The guider holds another model. Connect MODEL of 'MAGI-2 Home for KSampler' to it.")
        guider, patcher, model = copy.copy(guider), patcher.clone(), copy.copy(patcher.model)
        model._modules = {name: copy.deepcopy(part) for name, part in model._modules.items()}
        model.home, model.settings, model.raw, model.progress = home, dict(model.settings), None, None
        patcher.model, guider.model_patcher = model, patcher
        return guider


class MAGI2HomeGeneration(MAGI2HomeKSampler):
    RETURN_TYPES, RETURN_NAMES, OUTPUT_IS_LIST = (KIND,), ("generation",), (False,)
    OUTPUT_TOOLTIPS = ("For 'MAGI-2 Home Run Together'.",)
    FUNCTION = "describe"
    DESCRIPTION = "One clip for 'MAGI-2 Home Run Together', with the inputs of KSampler. Computes nothing by itself."
    SAMPLER = MAGI2HomeKSampler

    def __init__(self):
        pass

    def check_lazy_status(self, positive=None, node_id=None, graph=None, **others):
        look_ahead(graph, node_id)
        return [] if positive is not None else ["positive"]

    def describe(self, node_id=None, graph=None, **inputs):
        look_ahead(graph, node_id)
        return (Generation(self.SAMPLER, inputs),)


class MAGI2HomeGenerationAdvanced(MAGI2HomeGeneration):
    DESCRIPTION = "One clip for 'MAGI-2 Home Run Together', with the inputs of KSampler (Advanced). Computes nothing by itself."
    SAMPLER = MAGI2HomeKSamplerAdvanced

    @classmethod
    def INPUT_TYPES(cls):
        return MAGI2HomeKSamplerAdvanced.INPUT_TYPES()


class MAGI2HomeGenerationCustom:
    CATEGORY = "MAGI-2 Home"
    RETURN_TYPES, RETURN_NAMES, OUTPUT_TOOLTIPS, FUNCTION = (KIND,), ("generation",), MAGI2HomeGeneration.OUTPUT_TOOLTIPS, "describe"
    DESCRIPTION = "One clip for 'MAGI-2 Home Run Together', with the inputs of SamplerCustomAdvanced. Computes nothing by itself."

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"noise": ("NOISE",), "guider": ("GUIDER", {"tooltip": "With MODEL of 'MAGI-2 Home for KSampler'."}), "sampler": ("SAMPLER",), "sigmas": ("SIGMAS",), "latent_image": ("LATENT",)}}

    def describe(self, **inputs):
        return (CustomGeneration(None, inputs),)


class MAGI2HomeRunTogether(io.ComfyNode):
    _made, _of = weakref.WeakSet(), weakref.WeakValueDictionary()

    def __init__(self):
        """ComfyUI keeps this object until another workflow runs or the memory is freed. So does the RAM that its session holds."""
        super().__init__()
        self.home = MAGI2HomeSampler()
        self._made.add(self)

    @classmethod
    def _mine(cls, node_id):
        it = cls._of.get(node_id)
        if it is None:
            it = next((x for x in cls._made if x not in set(cls._of.values())), None) or cls()
            cls._of[node_id] = it
        return it

    @staticmethod
    def _jobs(generations):
        """{model file: [(number, make, about)]}, one entry per clip. make gives (place in the order, result): several files take several runs."""
        groups, place = {}, 0
        for name, it in sorted(generations.items(), key=lambda pair: int(pair[0].rsplit("_", 1)[1])):
            if it is None:
                continue
            number = int(name.rsplit("_", 1)[1])
            try:
                parts = it.split()
                for i, one in enumerate(parts, 1):
                    groups.setdefault(one.files(), []).append((number if len(parts) == 1 else f"{number}.{i}", lambda home, one=one, place=place: (place, one.make(home)), one.about()))
                    place += 1
            except (SetupError, ValueError) as e:
                raise SetupError(f"Generation {number}: {e}") from None
        return list(groups.values())

    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MAGI2HomeRunTogether", display_name="MAGI-2 Home Run Together", category="MAGI-2 Home",
            description="Runs several generations at once. They share the reading of the model, which saves time where the SSD is the brake. Every one keeps its own size, length, steps and sampler.",
            inputs=[io.Autogrow.Input("generations", template=io.Autogrow.TemplateNames(io.Custom(KIND).Input("generation"), names=[f"generation_{i}" for i in range(1, MOST + 1)], min=1),
                                      tooltip="A new slot appears when the last one is connected."),
                    io.Int.Input("at_once", default=0, min=0, max=MOST, advanced=True, tooltip="How many clips are computed at once. The next one starts when one is finished. 0: the number that is fastest and fits on the card. Your own number is always tried first. If the card's memory runs out, fewer are computed at once.")],
            outputs=[io.Latent.Output(display_name="latents", is_output_list=True, tooltip="One per clip, in the order of the inputs. One 'MAGI-2 Home Decode' is enough for all. A generation that failed is missing here, and the report says so."),
                     io.String.Output(display_name="report", tooltip="One line per generation, and what the whole run took. Connect 'Preview as Text'."),
                     io.Custom("MAGI2_SAMPLES").Output(display_name="for other MAGI-2 packs", is_output_list=True, tooltip="The same clips, for the decoders of other MAGI-2 packs.")],
            hidden=[io.Hidden.unique_id, io.Hidden.prompt])

    @classmethod
    def execute(cls, generations, at_once):
        from comfy import model_management as mm
        from comfy.utils import ProgressBar
        from .preview import Player
        from .together import run
        node_id = cls.hidden.unique_id
        look_ahead(cls.hidden.prompt, node_id)
        groups, bar, found, reports, failed = cls._jobs(generations), ProgressBar(1, node_id=node_id), [], [], []
        if len(groups) > 1:
            not_tested(f"The generations use {len(groups)} different model files. Those with the same file run together, one group after the other. This is not tested yet.")
        for n, jobs in enumerate(groups):
            try:
                with Player(node_id, many=len(jobs)) as player:
                    results, report = run(cls._mine(node_id).home, jobs, True, at_once, node_id, mm.throw_exception_if_processing_interrupted,
                                          lambda done, total: bar.update_absolute(n * total + done, len(groups) * total), player)
                found += results
            except SetupError as e:                                  # the other groups must not be lost
                if len(groups) == 1:
                    raise
                failed.append(e)
                report = f"FAILED: generations {', '.join(str(number) for number, *_ in jobs)}: {e}"
            finally:
                mm.soft_empty_cache()
            reports.append(report)
        if not found and failed:
            raise failed[0]
        found = [result for _, result in sorted(found, key=lambda pair: pair[0])]
        return io.NodeOutput([latent for latent, _ in found], "\n\n\n".join(reports), [samples for _, samples in found])


NODE_CLASS_MAPPINGS = {c.__name__: c for c in (MAGI2HomeGeneration, MAGI2HomeGenerationAdvanced, MAGI2HomeGenerationCustom, MAGI2HomeRunTogether)}
NODE_DISPLAY_NAME_MAPPINGS = {"MAGI2HomeGeneration": "MAGI-2 Home Generation", "MAGI2HomeGenerationAdvanced": "MAGI-2 Home Generation (Advanced)", "MAGI2HomeGenerationCustom": "MAGI-2 Home Generation (Custom)",
                              "MAGI2HomeRunTogether": "MAGI-2 Home Run Together"}
