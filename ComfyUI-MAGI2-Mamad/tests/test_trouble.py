"""The block for a report, for every node, without a card: python tests/test_trouble.py (in ComfyUI's folder, or COMFY=its folder)."""
import asyncio, importlib.util, logging, os, sys, threading
PACK = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.environ.get("COMFY", os.getcwd())); sys.argv = sys.argv[:1] + ["--cpu"]
import comfy.options; comfy.options.enable_args_parsing()
import torch, folder_paths
from comfy import model_management as mm
spec = importlib.util.spec_from_file_location("magi2_pack", PACK + "/__init__.py", submodule_search_locations=[PACK]); pack = importlib.util.module_from_spec(spec); sys.modules["magi2_pack"] = pack; spec.loader.exec_module(pack)
T = sys.modules["magi2_pack.engine.trouble"]; said, asked = [], []
class Hear(logging.Handler):
    def emit(self, r): said.append(r.getMessage()) if r.levelno >= logging.ERROR else None
T.log.addHandler(Hear()); T.log.propagate = False
sys.modules["server"] = type(sys)("server"); sys.modules["server"].PromptServer = type("P", (), {"instance": type("I", (), {"send_sync": staticmethod(lambda *a: asked.append(a))})})
user = os.path.basename(os.path.expanduser("~")); n = 0
given = dict(prompt='my secret words', width=896)
def broken(*a, **k): raise boom
for name, node in pack.NODE_CLASS_MAPPINGS.items():
    new = hasattr(node, "define_schema")
    for part in ("execute",) if new else (node.FUNCTION, *(["check_lazy_status"] if hasattr(node, "check_lazy_status") else [])):
        import inspect
        f = inspect.getattr_static(node, part); f = getattr(f, "__func__", f); assert hasattr(f, "_magi2_tells"), (name, part)
        for boom, blocks in ((ZeroDivisionError("SECRET is not in the block's settings"), 1), (mm.InterruptProcessingException(), 0)):
            said.clear(); asked.clear(); run = T.tells(name, broken)       # the wrapper of this node around a call that fails
            f.__wrapped__, keep = broken, f.__wrapped__
            cell = [c for c, v in zip(f.__closure__, f.__code__.co_freevars) if v == "call"][0]; cell.cell_contents, old = broken, cell.cell_contents
            try: getattr(node if new else node(), part)(**given); raise SystemExit("no error")
            except type(boom) as e: assert e is boom and str(e) == str(boom)
            finally: cell.cell_contents = old; f.__wrapped__ = keep
            assert len(said) == blocks == len(asked), (name, part, said, asked)
            if blocks: assert "secret words" not in said[0] and "(3 words)" in said[0] and "width: 896" in said[0] and f"Node: {name}" in said[0] and said[0].endswith(T.ASK), (name, part, said[0])
            n += 1
T.log.warning("Not tested: this card."); said.clear()
from pathlib import Path
def fails(model, prompts): return 1 / 0
try: T.tells("N", fails)({"experts": Path("/data/bob/a.safetensors"), "loras": [{"path": "C:\\bob\\b.safetensors", "strength": 1.0}]}, ["my secret words"])
except ZeroDivisionError: pass
assert "Warnings:\n  Not tested: this card.\n" in said[0] and "experts: 'a.safetensors'" in said[0] and "path: 'b.safetensors'" in said[0] and "prompts: [(3 words)]" in said[0], said[0]
# a real call that fails, an error inside a thread, our own advice, an error inside the block, private things
box = []
def thread_():
    try: int("x")
    except ValueError as e: box.append(e)
def waits(): t = threading.Thread(target=thread_); t.start(); t.join(); raise box[0]
said.clear()
try: T.tells("N", waits)()
except ValueError: pass
assert "in thread_" in said[0] and "in waits" in said[0]
said.clear(); asked.clear()
try: pack.NODE_CLASS_MAPPINGS["MAGI2HomeLoadLoRA"]().load({}, "gone.safetensors", 1.)
except FileNotFoundError: pass
assert len(said) == 1 and not asked and T.ASK not in said[0]
keep, T.block = T.block, lambda *a: 1 / 0; err = KeyError("first")
try: T.tells("N", lambda: (_ for _ in ()).throw(err))()
except KeyError as e: assert e is err
T.block = keep
T._names = lambda: ["Bob Miller", "bobspc", "bob"]
for dirty in (r"C:\Users\Bob Miller\AI\ComfyUI\models\x.safetensors is incomplete", r"'D:\\ai\\bob\\x.safetensors'", r"\\bobspc\share\x.safetensors", "/media/bob/ssd/x.safetensors", "~/bob/x.safetensors", 'File "C:\\Users\\Bob Miller\\ComfyUI\\custom_nodes\\ComfyUI-MAGI2-Mamad\\engine\\x.safetensors", line 1',
              os.path.join(folder_paths.models_dir, "x.safetensors"), "BobsPC: x.safetensors", 'File "/home/bob/x.safetensors"', '{"p": "/data/bob/x.safetensors"}'):
    c = T.clean(dirty); assert "x.safetensors" in c and "bob" not in c.lower().replace("(name)", "") and "Users" not in c and "media" not in c, (dirty, c); print("   ", dirty, "->", c)
assert T.clean("7.3 GB/s, 12/16 steps and/or https://github.com/a/b/c") == "7.3 GB/s, 12/16 steps and/or https://github.com/a/b/c"
print(n, "calls, each with one block or, for a cancel, none; same exception; nothing private"); print(said[0])
