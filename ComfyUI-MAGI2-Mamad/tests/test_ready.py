"""A missing VAE or sound decoder is told before the clip is computed, but only if our Decode hangs on this sampler. python tests/test_ready.py"""
import importlib, os, sys, tempfile, types
from pathlib import Path
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
pack = types.ModuleType("magi2_pack"); pack.__path__ = [ROOT]; sys.modules["magi2_pack"] = pack
home = Path(tempfile.mkdtemp()); (home / "vae").mkdir(); (home / "magi2").mkdir()
known = ["wan2.2_vae.safetensors"]
sys.modules["folder_paths"] = types.SimpleNamespace(models_dir=str(home), get_folder_paths=lambda kind: [str(home / kind)], get_filename_list=lambda kind: known, folder_names_and_paths={})
sys.modules["nodes"] = types.SimpleNamespace(VAELoader=types.SimpleNamespace(vae_list=lambda s: known))
P = importlib.import_module("magi2_pack.nodes")
P._roots = lambda: [home / "magi2"]


def graph(decoder="MAGI2HomeDecode", source="5", vae="wan2.2_vae.safetensors", loader="VAELoader"):
    return {"5": {"class_type": "MAGI2HomeKSampler", "inputs": {"seed": 1}}, "6": {"class_type": "MAGI2HomeKSampler", "inputs": {"seed": 2}},
            "7": {"class_type": "Reroute", "inputs": {"any": [source, 0]}}, "8": {"class_type": loader, "inputs": {"vae_name": vae}},
            "9": {"class_type": decoder, "inputs": {"samples": ["7", 0], "vae": ["8", 0]}}, "10": {"class_type": "PreviewAny", "inputs": {"source": ["5", 1]}}}


def told(*a, node="5", **k):
    try:
        P.look_ahead(graph(*a, **k), node)
    except FileNotFoundError as e:
        return str(e)


sound = told()
assert "ear_vae.pyt was not found" in sound and "https://" in sound and str(home / "magi2") in sound, sound
assert told(decoder="SomebodyElsesDecode") is None                    # another decoder runs as before
assert told(source="6") is None and told(source="6", node="6")       # only what hangs on this sampler
no_decoder = graph(); del no_decoder["9"]
for g in (no_decoder, None, {}): P.look_ahead(g, "5")
(home / "magi2" / "ear_vae.pyt").touch()
assert told() is None and told(node=5) is None
known.clear()
vae = told()
assert "wan2.2_vae.safetensors was not found: download it from https://" in vae and str(home / "vae") in vae, vae
assert told(loader="SomebodyElsesLoader") is None and told(decoder="SomebodyElsesDecode") is None
other = told(vae="mine.safetensors")
assert other.startswith("mine.safetensors was not found") and "wan2.2_vae.safetensors" in other, other
sys.modules["comfy"] = types.SimpleNamespace(model_management=None)
try: P.MAGI2HomeSampler.check_lazy_status(None, text="already encoded", node_id="5", graph=graph()); raise SystemExit("no error with an encoded text")
except FileNotFoundError: pass
source = open(os.path.join(ROOT, "engine", "official.py"), encoding="utf-8").read()
body = source[source.index("        if any(isinstance(v, (list, tuple))"):source.index("        return sampling_model(model, quality, bits, audio_shift, refs=ref_latents)")]          # the module itself needs a whole ComfyUI
used = lambda link: exec("if True:\n" + body, dict(graph={"3": {"inputs": {"audio_vae": link}}, "4": {"inputs": {"model": ["1", 0]}}}, node_id="1", _part=P._part))
used(["1", 2])                                                       # the file is there
(home / "magi2" / "ear_vae.pyt").unlink()
used(["1", 1]), used(["2", 2]), used("1")
try: used(["1", 2]); raise SystemExit("no error for the audio_vae")
except FileNotFoundError as e: assert "ear_vae.pyt was not found" in str(e)
print("a missing VAE or sound decoder is told before the clip; other decoders and workflows without one run as before")
