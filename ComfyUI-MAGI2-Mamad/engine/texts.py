"""The prompts of several clips: many boxes in one node, or many wires into one."""
from comfy_api.latest import io

from ..nodes import MAGI2HomeTextEncode, _embeddings, conditioning, encode_prompts
from .alisson import TEXT_TYPES, Text
from .settings import SetupError, not_tested

MOST, BOXES = 100, (*range(2, 17), 20, 24, 32)                      # wires: ComfyUI's own limit. Boxes: the page has to load every one of them
COUNT = "For batch_size of 'MAGI-2 Home Empty Latent', so that every prompt gets its clip."


class MAGI2HomeTextEncodeSeveral(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        encoders = MAGI2HomeTextEncode.INPUT_TYPES()["required"]["text_encoder"]
        box = lambda i: io.String.Input(f"prompt_{i}", multiline=True, dynamic_prompts=True, placeholder=f"Prompt {i}: what happens in clip {i}", tooltip=f"What happens in clip {i}. Not used while a wire is connected here.")
        return io.Schema(
            node_id="MAGI2HomeTextEncodeSeveral", display_name="MAGI-2 Home Text Encode (Several Prompts)", category="MAGI-2 Home",
            description="One box per clip. The clips are computed together and share the reading of the model. All prompts are encoded in one pass.",
            inputs=[io.Combo.Input("text_encoder", options=encoders[0], tooltip=encoders[1]["tooltip"]),
                    io.DynamicCombo.Input("prompts", options=[io.DynamicCombo.Option(str(n), [box(i) for i in range(1, n + 1)]) for n in BOXES], tooltip="How many prompts, one box for each. For more, use 'MAGI-2 Home Join Texts'."),
                    io.Custom("MAGI2_REFERENCES,MAGI2_REF_SPEC").Input("references", optional=True, tooltip="The pictures, videos and sounds that the prompts speak of, the same for all clips. Connect them to 'MAGI-2 Home Encode References' too.")],
            outputs=[io.Custom(TEXT_TYPES).Output(display_name="text", tooltip="All prompts, for one sampler."), io.Int.Output(display_name="batch_size", tooltip=COUNT)],
            hidden=[io.Hidden.unique_id])

    @classmethod
    def validate_inputs(cls, text_encoder):
        return MAGI2HomeTextEncode.VALIDATE_INPUTS(text_encoder)

    @classmethod
    def execute(cls, text_encoder, prompts, references=None):
        texts = [prompts[f"prompt_{i}"] for i in range(1, int(prompts["prompts"]) + 1)]
        texts = [text or "" for text in texts]
        empty = [str(i) for i, text in enumerate(texts, 1) if not text.strip()]
        if empty:
            not_tested(f"Nothing is written in prompt {', '.join(empty)}. It gets a clip all the same.")
        return io.NodeOutput(Text.of(conditioning(encode_prompts(text_encoder, texts, cls.hidden.unique_id, references)), texts), len(texts))


class MAGI2HomeJoinTexts(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        wire = io.MultiType.Input("text", types=[io.Conditioning, io.Custom("MAGI2_TEXT"), io.Custom("MAGI2_COND")])
        return io.Schema(
            node_id="MAGI2HomeJoinTexts", display_name="MAGI-2 Home Join Texts", category="MAGI-2 Home",
            description="Joins encoded prompts, so that one sampler computes their clips together. A new slot appears when the last one is connected.",
            inputs=[io.Autogrow.Input("texts", template=io.Autogrow.TemplateNames(wire, names=[f"text_{i}" for i in range(1, MOST + 1)], min=2))],
            outputs=[io.Custom(TEXT_TYPES).Output(display_name="text", tooltip="All prompts, for one sampler."), io.Int.Output(display_name="batch_size", tooltip=COUNT)])

    @classmethod
    def execute(cls, texts):
        from .official import MARK, OTHER_TEXT, WIDTH, WRONG_TEXT
        every, words = [], []
        for name in sorted(texts, key=lambda n: int(n.rsplit("_", 1)[1])):
            text = texts[name]
            if text is None:
                continue
            if isinstance(text, (list, tuple)):
                if any(c[0].shape[-1] != WIDTH for c in text):
                    raise SetupError(f"{name}: {WRONG_TEXT}")
                if any("pooled_output" in c[1] and not c[1].get(MARK) for c in text):
                    not_tested(OTHER_TEXT)
            if isinstance(text, (list, tuple)) and len(text) != 1:
                raise SetupError(f"{name} holds {len(text)} conditionings that belong to one clip. MAGI-2 takes one per clip.")
            found = _embeddings(text)
            every += found
            words += (text.get("prompts") or [text.get("prompt") or ""] if hasattr(text, "get") else [""] * len(found))
        return io.NodeOutput(Text.of(conditioning(every), words), len(every))


NODE_CLASS_MAPPINGS = {c.__name__: c for c in (MAGI2HomeTextEncodeSeveral, MAGI2HomeJoinTexts)}
NODE_DISPLAY_NAME_MAPPINGS = {"MAGI2HomeTextEncodeSeveral": "MAGI-2 Home Text Encode (Several Prompts)", "MAGI2HomeJoinTexts": "MAGI-2 Home Join Texts"}
