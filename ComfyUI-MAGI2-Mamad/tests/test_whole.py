"""The file with the whole model against the separate files: every place, the side data, and real bytes of experts and trunk.
python tests/test_whole.py WHOLE EXPERTS_1BIT TRUNK, where WHOLE may be a copy with holes that this test may write to"""
import os, random, sys
import torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import tests.fake_card  # noqa
from engine import settings as S
from engine.files import SafeFile
from engine.pieces import FILE, HEADS, TAGS, _name, is_whole
from engine.trunk import layer_keys, layer_sizes

whole, first, trunk = sys.argv[1:4]
random.seed(1)
assert is_whole(SafeFile(whole)) and not is_whole(SafeFile(first)) and not is_whole(SafeFile(trunk))
a, b = S.check_experts(whole), S.check_experts(first)
assert a["files"] == [whole] * 3 and a["levels"] == b["levels"] and a["error"] == b["error"]
plain, x, y = SafeFile(whole), S.check_trunk(whole), S.check_trunk(trunk)
assert set(x.at) == set(y.at) and all(x.at[k][:2] == y.at[k][:2] and x.at[k][3] == y.at[k][3] for k in y.at)
assert layer_sizes(x) == layer_sizes(y) and [sorted(k) for k in layer_keys(x)[0]] == [sorted(k) for k in layer_keys(y)[0]]
print(len(x.at), "tensors of the trunk, the same names, types, shapes and sizes per layer")


def read(path, at, n):
    with open(path, "rb") as f:
        f.seek(at)
        return f.read(n)


def write(at, data):
    with open(whole, "r+b") as f:
        f.seek(at)
        f.write(data)


count = 0
for p, tag in enumerate(TAGS):                                    # written where the header says, read where the loader will look
    for _ in range(40):
        head, e = random.randrange(64), random.randrange(256)     # layers 2 to 5: the test files hold no others
        size, key = a["pieces"][p], _name(head // 16 + 2, f"experts.codes_{tag}")
        assert b["at"][p][head] // FILE == p == a["at"][p][head] // FILE
        data = read(b["files"][p], b["at"][p][head] % FILE + e * size, size)
        assert any(data), "the source is empty here"
        write(plain.at[key][2] + (head % 16 * 256 + e) * size, data)
        assert read(a["files"][p], a["at"][p][head] % FILE + e * size, size) == data
        count += 1
assert all(len(set(at)) == HEADS for at in a["at"])
print(count, "expert pieces: the same bytes")

keys = layer_keys(y)[1] + layer_keys(y)[0][0][:20] + layer_keys(y)[0][20] + layer_keys(y)[0][39][-20:]
keys = [k for k in keys if y.at[k][3] < 1 << 29]
for k in keys:
    write(x.at[k][2], read(trunk, y.at[k][2], y.at[k][3]))
got, want = x.load("cpu", keys=keys), y.load("cpu", keys=keys)
assert all(torch.equal(got.tensor(k).view(-1).view(torch.uint8), want.tensor(k).view(-1).view(torch.uint8)) for k in keys)
print(len(keys), "tensors of the trunk loaded:", round(sum(y.at[k][3] for k in keys) / 1e9, 2), "GB, the same bytes")
os._exit(0)
