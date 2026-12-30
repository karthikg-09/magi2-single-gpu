"""A weights file whose size was reserved and whose download broke off. python tests/test_files.py"""
import json, os, struct, sys, tempfile
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from engine import files

MB = 1 << 20


def make(path, sizes, filled):
    """sizes: name -> bytes. filled: the first part of all data that was written."""
    at, header = 0, {}
    for name, size in sizes.items():
        header[name] = dict(dtype="U8", shape=[size], data_offsets=[at, at + size]); at += size
    text = json.dumps(header).encode()
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(text)) + text)
        block = bytes(range(1, 256)) * 4112
        for _ in range(int(filled * at) // MB):
            f.write(block[:MB])
        f.truncate(8 + len(text) + at)
    return files.SafeFile(path)


def check(file, **more):
    files.check_full(file.path, {key: place[2:] for key, place in file.at.items() if key not in more.get("without", ())})


sizes = {"block.layers.2.a.codes_1bit": 40 * MB, "small": 4 * MB, "block.layers.37.a.codes_4bit": 60 * MB}
with tempfile.TemporaryDirectory() as folder:
    path = os.path.join(folder, "x.safetensors")
    check(make(path, sizes, 1.))
    for filled, layer in ((.95, "layer 37, codes_4bit"), (.6, "layer 37, codes_4bit"), (.2, "layer 2, codes_1bit"), (0., "layer 2, codes_1bit")):
        file = make(path, sizes, filled)
        assert file.complete                                                                    # its size is right
        try:
            check(file)
        except ValueError as e:
            assert layer in str(e) and "Download the file again" in str(e) and path in str(e), e
        else:
            raise AssertionError(f"{filled} filled was not noticed")
    file = make(path, sizes, .42)                                                               # only what is used is looked at
    check(file, without=["block.layers.37.a.codes_4bit"])
    check(make(path, {"padding": 4 * MB}, 0.))                                                  # small tensors can be zeros
print("a file with empty parts is found, one with zeros in small tensors is not refused")
