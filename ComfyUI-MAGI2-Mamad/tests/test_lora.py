"""LoRA files without a card: names, alpha, strength, several in a row, wrong files, and the arithmetic against merged matrices."""
import os, sys, tempfile
import torch
from safetensors.torch import save_file
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from engine import lora as L

torch.manual_seed(1)
path, cpu, layer, special = os.path.join(tempfile.mkdtemp(), "lora.safetensors"), torch.device("cpu"), "block.layers.7.mlp.shared_down_proj", "block.layers.0.attention.linear_qkv"


class Trunk:
    at = {layer + ".weight": ("I8", [6144, 2048], 0, 0), special + ".weight": ("I8", [30720, 6144], 0, 0)}


def load(tensors, *strengths, meta=None):
    save_file({k: v.contiguous() for k, v in tensors.items()}, path, metadata=meta)
    return L.load([dict(path=path, strength=s) for s in strengths or (1.,)], Trunk, cpu)


def gives(result, x, i=7, part="mlp.shared_down_proj", rows=6144, sizes=None):
    sizes, lora = sizes or [len(x), 0, 0], result[i][part]
    return lora.up(lora.down(x, sizes), torch.zeros(len(x), rows), sizes)


near = lambda a, b: float((a - b).norm() / b.norm()) < .01
a, b, x = torch.randn(8, 2048).bfloat16(), torch.randn(6144, 8).bfloat16(), torch.randn(5000, 2048)
want = x @ a.float().T @ b.float().T
assert near(gives(load({layer + ".lora_A": a, layer + ".lora_B": b}), x), want)
for down, up in L.FORMS:
    for prefix in ("", *L.PREFIXES):
        assert near(gives(load({prefix + layer + down: a, prefix + layer + up: b}), x), want), (prefix, down)
assert near(gives(load({layer + ".lora_A": a, layer + ".lora_B": b, layer + ".alpha": torch.tensor(4.)}, 2.), x), want)
assert near(gives(load({layer + ".lora_A": a, layer + ".lora_B": b}, 2., meta={"lora_alpha": "4"}), x), want)
assert near(gives(load({layer + ".lora_A": a, layer + ".lora_B": b}, .25, .75), x), want)
assert load({layer + ".lora_A": a, layer + ".lora_B": b}, 0.) == {} == load({layer + ".lora_A": a, layer + ".lora_B": b * 0})

a, b, x, sizes = torch.randn(3, 4, 6144), torch.randn(3, 10240, 4), torch.randn(90, 6144), [50, 30, 10]
want = torch.cat([y @ p.T @ q.T for y, p, q in zip(x.split(sizes), a, b)])
assert near(gives(load({special + ".lora_A": a, special + ".lora_B": b}), x, 0, "attention.linear_qkv", 10240, sizes), want)
want = torch.cat([y @ a[0].T @ q.T for y, q in zip(x.split(sizes), b)])
assert near(gives(load({special + ".lora_A": a[0], special + ".lora_B": b.reshape(-1, 4)}), x, 0, "attention.linear_qkv", 10240, sizes), want)

for wrong in ({"blocks.0.q.lora_A": torch.ones(4, 8), "blocks.0.q.lora_B": torch.ones(8, 4)}, {layer + ".lora_A": torch.ones(4, 8), layer + ".lora_B": torch.ones(6144, 4)},
              {"block.layers.7.mlp.moe_mlp.W_down.3.lora_A": torch.ones(4, 8), "block.layers.7.mlp.moe_mlp.W_down.3.lora_B": torch.ones(512, 4)}):
    try:
        load(wrong)
    except ValueError as e:
        print("refused:", e)
    else:
        raise AssertionError(list(wrong))
from engine import settings as S
S.told()
mixed = load({layer + ".lora_A": torch.ones(4, 2048), layer + ".lora_B": torch.ones(6144, 4), special + ".lora_A": torch.ones(4, 8), special + ".lora_B": torch.ones(10240, 4)})
said = S.told()
assert list(mixed) == [7] and "1 matrices of" in said[0] and "left out" in said[0], (list(mixed), said)          # what fits is used
name = "block.layers.9.mlp.moe_mlp.W_down.777"
heads = load({name + ".lora_A": torch.ones(4, 2048), name + ".lora_B": torch.ones(512, 4)})[9]["experts"].heads
assert list(heads) == [3] and heads[3][0] == [9]

# skip_layers
assert L.layer_numbers("") == () and L.layer_numbers(" 0,1, 38-39") == L.layer_numbers("0-1 38 39") == (0, 1, 38, 39)
for text in ("40", "-1", "3-1", "a", "1-", "0.5"):
    try:
        L.layer_numbers(text)
    except ValueError as e:
        assert "skip_layers" in str(e)
    else:
        raise AssertionError(text)
class Two:
    at = {f"block.layers.{i}.attention.linear_proj.weight": ("I8", [6144, 6144], 0, 0) for i in (3, 30)}


part = lambda i: {f"block.layers.{i}.attention.linear_proj.lora_A": torch.ones(4, 6144), f"block.layers.{i}.attention.linear_proj.lora_B": torch.ones(6144, 4)}
save_file({**part(3), **part(30), name + ".lora_A": torch.ones(4, 2048), name + ".lora_B": torch.ones(512, 4)}, path)
said, spec = [], dict(path=path, strength=1.)
get = lambda **more: L.load([dict(spec, **more)], Two, torch.device("cpu"), said.append)
assert sorted(get()) == sorted(get(skip=())) == [3, 9, 30] and said[0] == said[1] and sorted(get(skip=(3,))) == [9, 30] and sorted(get(skip=(9, 30))) == [3]          # 3 is not 30
assert said[2].endswith("1 left out in the layers 3") and L.size_gb([dict(spec, skip=(3,))]) == L.size_gb([spec]) / 2 and L.size_gb([dict(spec, skip=(9,))], True) == 0
from engine import estimate
assert [estimate.lora(path, 1., skip)["matrices"] for skip in ((), (3,), (3, 30))] == [2, 1, 0]
S.told()
get()
assert not S.told()                                                  # everything is used: nothing to say
assert get(skip=(3, 9, 30)) == {} and "leaves nothing of" in S.told()[0]
save_file({**part(3), "block.layers.3.attention.linear_proj.dora_scale": torch.ones(6144), "text.q.lora_A": torch.ones(4, 8), "text.q.lora_B": torch.ones(8, 4)}, path)
assert list(get()) == [3]
rest = S.told()
assert len(rest) == 1 and "1 matrices for other layers and 1 tensors of other kinds are not used, such as text.q" in rest[0], rest
os.remove(path)

# the fewest bits per expert
from engine import settings as S
from engine.loader import Plan
from engine.steps import schedule
one, few, many = [dict(path="", strength=1.)], schedule(6)[0], schedule(16)[0]
rule = lambda *a, **k: S.least_bits(*a, **k)[0]
assert [rule(None, few, one), rule(None, schedule(9)[0], one), rule(None, schedule(10)[0], one), rule(None, many, one), rule(None, few, []), rule(None, few, one, True), rule(4, many, [])] == [2, 2, 1, 1, 1, 1, 4]
assert rule(None, [v for v in few for _ in "12"], one) == 2 and rule(None, many[8:], one) == 1                  # two passes per step; the second half of a clip
bits, error, weight = [1., 2., 4.], torch.rand(3, 32).sort(0, descending=True)[0], torch.rand(2, 3)
plans = [Plan(bits, error, weight, [1.58, 2.25], least=least) for least in (None, [1, 1], [2, 2], [4, 4])]
for r in range(2):
    levels = []
    for plan in plans:
        plan.coming = {i: None for i in range(2)} if r else {}
        plan.learn = lambda i: None
        plan.begin(r)
        levels.append(plan.level.clone())
    assert torch.equal(levels[0], levels[1]) and levels[0].min() == 0 and levels[2].min() == 1 and levels[3].min() == 2
    assert plans[2].margins(0)[0][0][1] == 50. and torch.tensor(plans[1].margins(0))[..., 1].max() < 50
print("all right")
