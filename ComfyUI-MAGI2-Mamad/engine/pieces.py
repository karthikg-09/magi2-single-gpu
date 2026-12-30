"""Where every piece of every expert lies on the SSD, and the scales and tables that the card needs beside them.

The download is one safetensors file with the whole model, or three with one piece each: 1 bit, 2 bits, and 2 more bits that turn the second
into 4. Only the headers are read as usual. The rows of an expert are read straight from their place in the file, by the loader's own threads. An index is
    files    path of each file            at       [piece][head] -> place of the first expert (the file's number stands above the 40 bits of it)
    pieces   bytes of a piece             levels   bits -> the pieces that they need, as far as the files are there
    error    bits -> error of each head   side     path of side.bin, or None: made from the scales in the files
The tests use a folder with planes.bin, side.bin and index.json instead."""
import json
import os
import re

import torch

from .files import SafeFile, check_full

HEADS, FILE = 576, 1 << 40
NAMES = ["magi2_experts_1bit.safetensors", "magi2_experts_2bit.safetensors", "magi2_experts_2bit_to_4bit.safetensors"]
TAGS, PIECES, LEVELS = ["1bit", "2bit", "4bit"], [393216, 786432, 786432], {"1": [0], "2": [1], "4": [1, 2]}
SIDE, LINE, TABLE, FACTOR, LOG, ROWS, PAGE = 3616768, 32, 4096, 69632, 77824, (4096, 512), 4096        # places in the side block of a head


def partners(path):
    """The names of the three files, from the name of the first."""
    folder, name = os.path.split(str(path))
    return [os.path.join(folder, re.sub("1bit", tag, name, flags=re.I)) for tag in ("1bit", "2bit", "2bit_to_4bit")]


def is_whole(file):
    """True for the file that holds the trunk and all three pieces."""
    return all(_name(2, f"experts.codes_{tag}") in file.at for tag in TAGS)


def _name(layer, rest):
    return f"block.layers.{layer}.mlp.moe_mlp.{rest}"


def read_index(source):
    """source: a folder with planes.bin, the file with the whole model, the 1-bit file with the others beside it, or the three paths, where the third may be None. Raises ValueError with a text for the user."""
    from . import one_size
    first = source if isinstance(source, (str, os.PathLike)) else source[0]
    if first and one_size.is_one(first):
        return one_size.read_index(first)
    if isinstance(source, (str, os.PathLike)):
        if os.path.isdir(source):
            return _planes(str(source))
        try:
            source = [source] * 3 if is_whole(SafeFile(source)) else partners(source)
        except (ValueError, KeyError, OSError):                   # the reason comes below, with the file's name
            source = partners(source)
    paths = [str(p) if p and os.path.isfile(p) else None for p in source]
    if not paths[0] or not paths[1]:
        name = NAMES[0] if not paths[0] else os.path.basename(partners(paths[0])[1])
        raise ValueError(f"The experts file {name} is missing. Put it beside the other one.")
    index = dict(name=os.path.dirname(paths[0]), files=[p or "" for p in paths], pieces=PIECES, side_bytes=SIDE, side=None, at=[], parts=[], error={}, folder=None,
                 levels={b: level for b, level in LEVELS.items() if all(paths[p] for p in level)}, id=str([(p, os.path.getsize(p), os.stat(p).st_mtime_ns) for p in paths if p]))
    files = {}
    for p, (path, tag, size) in enumerate(zip(paths, TAGS, PIECES)):
        if not path:
            index["at"].append([-1] * HEADS)
            index["parts"].append(None)
            continue
        try:
            file = files[path] = files.get(path) or SafeFile(path)
        except (ValueError, KeyError, OSError) as e:
            raise ValueError(f"{path} cannot be read as a safetensors file: {e}") from None
        want = {_name(layer, f"experts.codes_{tag}"): ("U8", [4096, size]) for layer in range(2, 38)}
        for w, rows in zip(("W_gate_up", "W_down"), ROWS):
            want.update({_name(layer, f"{w}.scale_{tag}"): ("F32", [4096, rows]) for layer in range(2, 38)})
            if p == 2:
                want.update({_name(layer, f"{w}.mix_4bit"): ("U8", [4096, rows]) for layer in range(2, 38)})
        want.update({f"table_{tag}": ("I16", [2, 4096]) if p == 2 else ("I8", [4096]), f"error_{tag}": ("F32", [36, 16, 3])})
        for key, (dtype, shape) in want.items():
            if key not in file.at or (file.at[key][0], list(file.at[key][1])) != (dtype, shape):
                if not any(".experts." in name for name in file.at) and "block.layers.0.attention.linear_qkv.weight_scale" in file.at:
                    raise ValueError(f"{path} holds only the trunk, 4% of the model: the experts are missing. Download magi2_1-2-4bit.safetensors again from https://huggingface.co/Mamad8/MAGI-2-experts-1-2-4-bit.")
                raise ValueError(f"{path} is not the file with the experts' {('1 bit', '2 bits', '2 more bits')[p]} that this version can read: {key} is missing or has another form.")
        if not file.complete:
            raise ValueError(f"{path} is incomplete: {os.path.getsize(path) / 1e9:.1f} of {file.end / 1e9:.1f} GB. Download it again.")
        check_full(path, {key: file.at[key][2:] for key in want if ".codes_" in key})
        first = [file.at[_name(layer, f"experts.codes_{tag}")][2] for layer in range(2, 38)]
        if any(at % PAGE for at in first):
            raise ValueError(f"{path} was written again by another program: its experts no longer start at a multiple of {PAGE} bytes. Download the original file.")
        index["at"].append([p * FILE + first[k // 16] + k % 16 * 256 * size for k in range(HEADS)])
        index["error"][("1", "2", "4")[p]] = file.tensor(f"error_{tag}")[..., 0].flatten().tolist()              # of the picture
        index["parts"].append(file)
    return index


def _planes(folder):
    if not os.path.isfile(os.path.join(folder, "index.json")):
        raise ValueError(f"{folder} holds neither {NAMES[0]} nor index.json.")
    with open(os.path.join(folder, "index.json"), encoding="utf-8") as f:
        index = json.load(f)
    path, side = os.path.join(folder, "planes.bin"), os.path.join(folder, "side.bin")
    heads, whole = index.get("heads", HEADS), 256 * sum(index["pieces"])
    if "have" in index or index.get("format", "magi2-pieces-1") != "magi2-pieces-1":
        raise ValueError(f"{folder}/index.json does not describe an experts file that this version can read.")
    done = len(set(index.get("heads_done", range(heads))))
    if done < heads:
        raise ValueError(f"The experts file in {folder} is not finished: {done} of {heads} parts are written.")
    for name, size in ((path, heads * whole), (side, heads * index["side_bytes"])):
        there = os.path.getsize(name) if os.path.isfile(name) else 0
        if there < size:
            raise ValueError(f"{name} is missing or incomplete: {there / 1e9:.1f} of {size / 1e9:.1f} GB. Download it again.")
    check_full(path, {"experts": (0, heads * whole)})
    return dict(name=folder, files=[path], pieces=index["pieces"], side_bytes=index["side_bytes"], side=side, levels=index["levels"], error=index.get("error"), folder=folder,
                at=[[k * whole + 256 * sum(index["pieces"][:p]) for k in range(heads)] for p in range(3)], id=str((path, os.path.getsize(path), os.stat(path).st_mtime_ns)))


def read_side(index, out, reads, memory):
    """Fills out [heads, side_bytes]. reads: the loader's queue on index["files"]. memory(size): RAM for direct reads, close() after use."""
    if index["side"]:
        with open(index["side"], "rb", buffering=0) as f:
            view, done = memoryview(out.numpy()).cast("B"), 0
            while done < len(view):
                n = f.readinto(view[done:done + (64 << 20)])
                if not n:
                    raise OSError(f"{index['side']} ends too early. Download the file again.")
                done += n
        return
    out.zero_()
    parts, n = index["parts"], 256 * sum(ROWS)
    tables = torch.zeros(4, 4096, dtype=torch.int16)
    for p, file in enumerate(parts):
        if file:
            tables[p if p < 2 else slice(2, 4)] = file.tensor(f"table_{TAGS[p]}").short() * (1 if p == 2 else 64)                  # the card divides the first two by 64
    out[:, TABLE:TABLE + 65536] = tables.repeat(2, 1).contiguous().view(-1).view(torch.uint8)

    # One layer after the other: the scales of the first file whole, of the other files one page per expert, which gives their factor
    want = [(0, f"{w}.scale_1bit", None) for w in ("W_gate_up", "W_down")] + [(p, f"{w}.scale_{TAGS[p]}", step) for p in (1, 2) if parts[p] for w, step in (("W_gate_up", 16384), ("W_down", None))]
    want += [(2, f"{w}.mix_4bit", None) for w in ("W_gate_up", "W_down")] if parts[2] else []
    room, places = 0, []
    for p, rest, step in want:
        dtype, shape, _, size = parts[p].at[_name(2, rest)]
        places.append(room)
        room += (4096 * PAGE if step else size // PAGE * PAGE + 2 * PAGE) + PAGE
        room = -(-room // PAGE) * PAGE
    box = [memory(room), memory(room)]
    ends = [os.path.getsize(f) // PAGE * PAGE if f else 0 for f in index["files"]]
    try:
        def ask(i):
            jobs = []
            for (p, rest, step), place in zip(want, places):
                _, _, at, size = parts[p].at[_name(i + 2, rest)]
                if step:                                                          # at is a multiple of a page: checked below
                    jobs += [(p * FILE + at + e * step, PAGE, box[i % 2].address + place + e * PAGE) for e in range(4096)]
                else:
                    begin, end = at // PAGE * PAGE, min(-(-(at + size) // PAGE) * PAGE, ends[p])
                    jobs += [(p * FILE + a, min(1 << 20, end - a), box[i % 2].address + place + a - begin) for a in range(begin, end, 1 << 20)]
            reads.submit(jobs)

        def took(i):
            result = {}
            for (p, rest, step), place in zip(want, places):
                _, _, at, size = parts[p].at[_name(i + 2, rest)]
                if step:
                    result[p, rest] = box[i % 2].data[place:place + 4096 * PAGE].view(torch.float32).view(16, 256, 1024)
                    continue
                if at + size > ends[p]:                                             # the last bytes of the file: less than a page
                    with open(index["files"][p], "rb") as f:
                        f.seek(max(at, ends[p]))
                        rest_of = f.read(at + size - max(at, ends[p]))
                    a = place + max(at, ends[p]) - at // PAGE * PAGE
                    box[i % 2].data[a:a + len(rest_of)] = torch.frombuffer(bytearray(rest_of), dtype=torch.uint8)
                a = place + at % PAGE
                x = box[i % 2].data[a:a + size]
                result[p, rest] = x.view(torch.float32).view(16, 256, -1) if "scale" in rest else x.view(16, 256, -1)
            return result

        for p, rest, step in want:
            if step and any(parts[p].at[_name(layer, rest)][2] % PAGE for layer in range(2, 38)):
                raise ValueError(f"{index['files'][p]} was written again by another program. Download the original file.")
        layers = len(out) // 16
        ask(0)
        for i in range(layers):
            if i + 1 < layers:
                ask(i + 1)
            reads.wait()
            got, side = took(i), out[16 * i:16 * i + 16]
            line, factor = torch.zeros(16, 4), torch.zeros(16, 2, 3, 256)
            for m, w in enumerate(("W_gate_up", "W_down")):
                scale, a = got[0, f"{w}.scale_1bit"], LOG + 2 * 256 * ROWS[0] * m
                log = scale.log()                                                 # the card wants 16 bits per row: a place on a logarithmic scale
                least = log.amin(-1, keepdim=True)
                log -= least
                step = log.amax((1, 2), keepdim=True).clamp_min(1e-9) / 65535
                if not bool(torch.isfinite(step).all() & torch.isfinite(least).all()):
                    raise ValueError(f"{index['files'][0]}: a scale in layer {i + 2} is not a positive number. Download the file again.")
                side[:, a:a + 2 * 256 * ROWS[m]] = (log / step).round_().to(torch.uint16).view(16, -1).view(torch.uint8)
                line[:, 2 * m + 1] = step[:, 0, 0]
                factor[:, m, 0] = least[..., 0].exp()
                for p in (1, 2):
                    if parts[p]:
                        other = got[p, f"{w}.scale_{TAGS[p]}"]
                        ratio = other / scale[..., :other.shape[-1]]
                        mean = ratio.mean(-1, keepdim=True)
                        if not bool(((ratio - mean).abs() <= 1e-4 * mean).all()):
                            raise ValueError(f"{index['files'][p]} does not belong to {index['files'][0]}: their scales differ in layer {i + 2}. Download both from the same place.")
                        factor[:, m, p] = factor[:, m, 0] * mean[..., 0]
                if parts[2]:
                    a = LOG + 2 * n + 256 * ROWS[0] * m
                    side[:, a:a + 256 * ROWS[m]] = got[2, f"{w}.mix_4bit"].reshape(16, -1)
            side[:, LINE:LINE + 16] = line.contiguous().view(torch.uint8)
            side[:, FACTOR:FACTOR + 6144] = factor.view(16, -1).view(torch.uint8)
    finally:
        reads.drain()
        for b in box:
            b.close()
