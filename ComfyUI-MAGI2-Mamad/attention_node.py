"""The optional node between 'MAGI-2 Home Load Model' and a sampler that lets attention leave pairs of tokens out."""


class MAGI2HomeAttention:
    CATEGORY = "MAGI-2 Home"
    RETURN_TYPES = ("MAGI2_HOME_MODEL",)
    RETURN_NAMES = ("model",)
    FUNCTION = "set"
    DESCRIPTION = ("Experimental. Cheaper attention. Faster when the card, not the SSD, sets the pace: long or large clips, or experts in RAM. Changes the picture a little, and can change actions. Without this node, and with 'full', every token meets every other token. "
                   "Sound and text always do. The log shows for every step what was left out.")

    @classmethod
    def INPUT_TYPES(cls):
        from .engine.layout import LAYERS, lora_start
        return {"required": {
            "model": ("MAGI2_HOME_MODEL",),
            "method": (["full", "mamad", "sol", "spark", "spark adaptive"], {"tooltip": "Choose the method, the node sets the rest. The report shows what it used.\n"
                "full: every token meets every other token, as without this node.\n"
                "mamad: Mamad-Attn, made for this model. For large clips on RTX 30 and newer; much slower than full on older cards. If you see specks or dark spots, use full.\n"
                "sol: exact pairs where a block of 64 tokens scores high.\n"
                "spark: similar tokens in blocks, a fixed share of the blocks stays exact.\n"
                "spark adaptive: the same blocks, and the clip decides how many stay exact."}),
            "tau": ("FLOAT", {"default": 0.0, "min": -10.0, "max": 10.0, "step": 0.05, "round": 0.01, "advanced": True, "tooltip": "For sol and spark adaptive. Higher: fewer exact pairs, faster, further from full attention. 0: automatic."}),
            "tau_noise": ("FLOAT", {"default": -1.0, "min": -1.0, "max": 10.0, "step": 0.05, "round": 0.01, "advanced": True, "tooltip": "For sol and spark adaptive: tau at pure noise. It rises to tau as the noise falls. 0: tau in all steps. -1: automatic."}),
            "keep": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.01, "advanced": True, "tooltip": "For spark: share of the blocks that stay exact. Lower: faster, further from full attention. 0: automatic."}),
            "extra_tokens": (["auto", 256, 192, 128, 64, 0], {"advanced": True, "tooltip": "For sol: single tokens that stay exact beside the blocks. auto: automatic."}),
            "first_step": ("INT", {"default": 0, "min": 0, "max": 10000, "advanced": True, "tooltip": "For all methods: steps before this one use full attention. 1: faster, but the clip differs more from the one with full attention. 0: automatic, the same point of the clip for any number of steps." + lora_start()}),
            "last_step": ("INT", {"default": 10000, "min": 1, "max": 10000, "advanced": True, "tooltip": "For all methods: steps after this one use full attention. 10000: none."}),
            "full_layers": ("STRING", {"default": "auto", "advanced": True, "tooltip": f"For all methods: layers that always use full attention, from 0 to {LAYERS - 1}. Ranges work: 0-3, 36-39. Empty: none. auto: automatic."}),
        }}

    def set(self, model, method, tau, tau_noise, keep, extra_tokens, first_step, last_step, full_layers):
        from comfy import model_management as mm
        from .engine import sparse
        from .engine.settings import SetupError
        if method == "full":
            return ({**model, "options": {**model.get("options", {}), "attention": None}},)
        try:
            choice = sparse.choose(method, tau, tau_noise, keep, extra_tokens, first_step, last_step, full_layers)
        except ValueError as e:
            raise SetupError(str(e)) from None
        missing = None if method == "mamad" else sparse.ready(mm.get_torch_device())
        if missing:
            raise SetupError(missing)
        import torch
        if torch.cuda.is_available() and torch.cuda.get_device_capability(mm.get_torch_device())[0] != 12:
            import logging
            logging.getLogger("MAGI-2 Home").warning("Attention, %s: tested on an RTX 5090 only, not on this card.", method)
        return ({**model, "options": {**model.get("options", {}), "attention": choice}},)


NODE_CLASS_MAPPINGS = {"MAGI2HomeAttention": MAGI2HomeAttention}
NODE_DISPLAY_NAME_MAPPINGS = {"MAGI2HomeAttention": "MAGI-2 Home Attention"}
