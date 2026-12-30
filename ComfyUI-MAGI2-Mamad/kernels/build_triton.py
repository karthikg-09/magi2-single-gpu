"""Compiles kernels/triton_src.py into engine/triton.zip, or for RTX 30 and 40 into triton.sm86.zip: build_triton.py [trunk file or ""] [CHIP, 120 or 86] [output].
With the word list in place of the trunk file it only names what the ready zip lacks.
Linux with PyTorch's Triton. It needs no card. Which variants are needed comes from a dry run of the model without data."""
import importlib.util, inspect, json, os, re, sys, zipfile
from types import SimpleNamespace
import torch
here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(here))
trunk, chip = (sys.argv[1] if len(sys.argv) > 1 and sys.argv[1] not in ("list", "add") else ""), int(sys.argv[2]) if len(sys.argv) > 2 else 120
ready = os.path.join(here, "..", "engine", "triton.zip" if chip == 120 else "triton.sm86.zip"); target = sys.argv[3] if len(sys.argv) > 3 and sys.argv[3] != "add" else ready
torch.cuda.get_device_capability = lambda *a: (12, 0) if chip == 120 else (8, 6)      # the engine chooses other shapes for older cards
torch.cuda.is_available = lambda: True                                       # Triton asks; nothing here runs on a card
import triton
from triton.backends.compiler import GPUTarget
import engine.kernels as k, engine.model as M, engine.files as files
from engine.layout import HEADS, LAYERS, WIDTH
from engine.lora import Lora

spec = importlib.util.spec_from_file_location("triton_src", os.path.join(here, "triton_src.py")); source = importlib.util.module_from_spec(spec); spec.loader.exec_module(source)
for name, ready_kernel in vars(k).items():                                    # numbers that follow the length of the clip must not choose the machine code
    if isinstance(ready_kernel, k.Ready):
        fn = getattr(source, name).fn; setattr(source, name, triton.jit(fn, do_not_specialize=[p for p, v in inspect.signature(fn).parameters.items() if v.annotation is inspect.Parameter.empty and (p in ("T", "n", "nb", "nr", "V", "VA") or "lora" in name and p in ("N", "R", "R1", "R2", "stride"))]))
from triton.backends.nvidia.driver import CudaDriver
from triton.runtime import driver
card = CudaDriver(); card.get_current_device = lambda: 0; card.get_current_stream = lambda device: 0; card.get_current_target = lambda: GPUTarget("cuda", chip, 32); driver.set_active(card)
found, d = {}, torch.device("meta")
try:
    from engine import sparse
    sparse.attend = lambda q, *more: torch.empty(q.shape, dtype=q.dtype, device=d)
except ImportError:
    sparse = None


def note(self, grid, args, warps, stages):
    fn = getattr(source, self.name)
    tensors = [torch.is_tensor(a) for a in args]
    marks = [p.annotation is not inspect.Parameter.empty for p in inspect.signature(getattr(fn, "fn", fn)).parameters.values()]
    free = set(fn.do_not_specialize)
    names = list(inspect.signature(getattr(fn, "fn", fn)).parameters)
    roles = "".join("p" if t else "c" if c else "i" if n in free else "f" if isinstance(a, float) else "s" for t, c, n, a in zip(tensors, marks, names, args))
    assert len(roles) == len(args) == len(names), self.name
    key, given = k.triton_key(self.name, roles, args, warps, stages)
    for end, shift in (("even", 0), ("any", 4)):
        found[key.rsplit("|", 1)[0] + "|" + end] = self.name, roles, args, warps, stages, shift, len(given)


k.Ready.launch, k.cuda = note, lambda name: lambda *a: None


class Shapes:
    def __init__(self, at): self.at = at
    def tensor(self, key): dtype, shape, *_ = self.at[key]; return torch.empty(shape, dtype=files.TYPES[dtype], device=d)


def dry(layer, sizes):
    T = sum(sizes); x = torch.empty((T, WIDTH), dtype=torch.bfloat16, device=d); clip = SimpleNamespace(T=T, sizes=sizes, rope=torch.empty((T, 96), device=d))
    M.attention(layer, x, clip); ff, src = M.feed_forward(layer, x, sizes)
    if type(layer.lora) is not dict: k.lora_in(torch.empty((T, 2048), dtype=torch.bfloat16, device=d), torch.empty((32, 2048), dtype=torch.bfloat16, device=d))      # a quarter of merge_linear, in parts.py
    if sparse and not layer.lora:                                              # the attention node: the three methods need the same kernels
        clip.sparse = SimpleNamespace(tail=sizes[1] + sizes[2], rope=torch.empty((T + 1, 96), device=d), choice=None, shares=None, tau=lambda: 1.)
        sparse.attention(layer, x, clip)
    if layer.moe:
        k.route_all(src.view(-1, HEADS, 512).contiguous(), layer.router, layer.bias, 5.16)
        k.quant_blocks(src[:, :2048].contiguous()); q, s = k.quant_blocks(src); k.mm8(q, s, *layer.merge(), out=ff, bm=256)


at = files.SafeFile(trunk).at if trunk else json.load(open(os.path.join(here, "trunk_shapes.json"), encoding="utf-8"))
if trunk: json.dump({key: v[:2] for key, v in at.items()}, open(os.path.join(here, "trunk_shapes.json"), "w", encoding="utf-8"), separators=(",", ":"))
layers = [M.Layer(Shapes(at), i, d) for i in range(LAYERS)]
for sizes in ([30464, 224, 26], [200, 60, 45]):
    for layer in layers: dry(layer, sizes)


class AllLoras(dict):                                                          # a LoRA on every matrix takes other ways through the model
    def __init__(self, layer): self.layer = layer
    def get(self, name, other=None):
        f = self.layer; pairs = dict(zip(("mlp.shared_", "mlp.modality_") if f.moe else ("mlp.",), f.ffn))
        m = {"attention.linear_qkv": f.qkv, "attention.linear_proj": f.proj, **{p + n: w for p, both in pairs.items() for n, w in zip(("gate_up_proj", "down_proj"), both)}, **({"mlp.split_linear": f.split} if f.moe else {})}[name]
        return Lora([(torch.empty((32, w.shape[1]), dtype=torch.bfloat16, device=d), torch.empty((len(w), 32), dtype=torch.bfloat16, device=d)) for w, _ in m.parts])


if hasattr(layers[0], "lora"):
    for layer in layers: layer.lora = AllLoras(layer); dry(layer, [30464, 224, 26]); layer.lora = {}
from engine import selftest                                                   # its small layers may have other shapes
real, selftest._Matrix = selftest._Matrix, None


class Blank:
    def __init__(self, rows, columns, mods, gen): self.mods = mods; self.parts = [(torch.empty((rows, columns), dtype=torch.int8, device=d), torch.empty(rows, device=d))] * mods
    __call__ = real.__call__


selftest._Matrix = Blank; keep = torch.rand, torch.randn
torch.rand = torch.randn = lambda *s, device=None, generator=None: torch.empty(*s, device=d)
for moe, mods in ((True, 1), (False, 3)):
    f = selftest._layer(SimpleNamespace(device=d), moe, mods); f.router, f.bias = torch.empty((4096, 512), dtype=torch.bfloat16, device=d), torch.empty(4096, device=d); f.lora = getattr(f, "lora", {}); dry(f, [200, 60, 45])
torch.rand, torch.randn = keep
if "list" in sys.argv:                                                        # only what is missing in the triton.zip that is there
    have = json.loads(zipfile.ZipFile(ready).read("index.json"))["kernels"]
    print(len(found), "needed;", len(have), "there; missing:", *sorted(set(found) - set(have)), "not needed:", *sorted(set(have) - set(found)), sep="\n", flush=True); os._exit(0)
index, blobs, same = dict(chip=chip, triton=triton.__version__, roles={}, kernels={}), [], {}
if "add" in sys.argv:                                                         # what is there stays byte for byte, only missing kernels are compiled
    with zipfile.ZipFile(ready) as z:
        index = json.loads(z.read("index.json")); blobs = [(n, z.read(n)) for n in z.namelist() if n != "index.json"]; same = {code: n for n, code in blobs}
    found = {key: v for key, v in found.items() if key not in index["kernels"]}


for n, (key, (name, roles, args, warps, stages, shift, count)) in enumerate(sorted(found.items())):
    keepers = []
    def place(a):
        raw = torch.empty(64, dtype=torch.uint8); keepers.append(raw); off = -raw.data_ptr() % 16 + shift
        return raw[off:off + 16].view(a.dtype) if a.element_size() <= 4 or off % a.element_size() == 0 else raw[off + 4:off + 20].view(a.dtype)
    values = [place(a) if r == "p" else a for a, r in zip(args, roles)]
    fn = getattr(source, name); made = triton.runtime.jit.JITFunction.run(fn, *values, grid=(1,), warmup=True, num_warps=warps, num_stages=stages)
    meta, code, ptx = made.metadata, made.asm["cubin"], made.asm["ptx"]
    ptx = ptx if isinstance(ptx, str) else ptx.decode()
    head = re.search(r"\.entry\s+" + re.escape(meta.name) + r"\s*\((.*?)\)", ptx, re.S).group(1); params = head.count(".param")
    if params != count + 2 or meta.global_scratch_size or meta.profile_scratch_size or meta.num_ctas != 1:      # two more: Triton's own scratch memory, unused here
        raise SystemExit(f"{key} cannot be launched by cu.py: {params} parameters, {count} given")
    if code not in same: same[code] = f"{len(same):03d}.cubin"; blobs.append((same[code], code))
    index["roles"][name] = roles; index["kernels"][key] = dict(file=same[code], entry=meta.name, shared=int(meta.shared))
    print(n + 1, "of", len(found), key, len(code), "shared", meta.shared, flush=True)
with zipfile.ZipFile(target + ".new", "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
    for name, data in [("index.json", json.dumps(index, indent=0))] + blobs:
        z.writestr(zipfile.ZipInfo(name, (1980, 1, 1, 0, 0, 0)), data, zipfile.ZIP_DEFLATED)
os.replace(target + ".new", target); print(len(found), "variants,", len(blobs), "different codes,", os.path.getsize(target), "bytes")
os._exit(0)
