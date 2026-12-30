"""Decoding the sound: pieces give the same as one piece, a full card gets smaller pieces, a very full one leaves it to the processor.
python tests/test_sound.py COMFYUI ear_vae.pyt (or ear_vae_44k.pyt) [seconds], without a card"""
import os, resource, sys, time
HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path[:0] = [sys.argv[1], HERE]
import comfy.cli_args
comfy.cli_args.args.cpu = True
import torch
from engine import ear_vae as E

FILE, STATS, SECONDS = sys.argv[2], os.path.join(HERE, "engine", "audio_latent_stats.safetensors"), float(sys.argv[3]) if len(sys.argv) > 3 else 5
torch.manual_seed(1)
FULL = lambda: torch.cuda.OutOfMemoryError("out of memory")


def apart(a, b):
    return f"largest difference {(a - b).abs().max():.1e}, sound up to {b.abs().max():.2f}"


with torch.inference_mode():
    sound = torch.randn(round(SECONDS * 44100 / 1024), 64)
    t = time.time()
    usual = E.decode(FILE, STATS, sound, "cpu")
    print(f"{len(sound)} rows, {SECONDS:g} s of sound: {time.time() - t:.1f} s with {torch.get_num_threads()} threads, at most {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.2f} GB of RAM")
    assert usual.shape == (1, 2, len(sound) * 1024) and usual.isfinite().all()

    model = E._load(E.AudioDecoder, lambda key: not key.startswith("encoder."), FILE, "cpu")
    z = torch.randn(1, 200, 64)
    whole = model.decoder(model.transformers(z).transpose(1, 2))
    for chunk in (128, 64, 8):
        pieces = model(z, chunk=chunk)
        print(f"pieces of {chunk} against one piece:", apart(pieces, whole))
        assert (pieces - whole).abs().max() < 1e-4 * whole.abs().max()
    # how far the convolutions see: change one row and look where the sound changes
    h = torch.randn(1, 64, 65); g = h.clone(); g[..., 32] += 1
    moved = (model.decoder(h) != model.decoder(g)).any(1)[0].nonzero()[:, 0]
    reach = max(32 - moved.min().item() / 1024, moved.max().item() / 1024 - 33)
    print(f"one row reaches {reach:.1f} rows to each side, {E.HALO} are taken")
    assert reach < E.HALO

    # the card gets full in the second piece, twice: 128, 64, then 32 rows at once
    real, sizes, stops = model.decoder.forward, [], 0
    def full(x):
        global stops
        sizes.append(x.shape[-1])
        if len(sizes) > 1 and stops < 2: stops += 1; raise FULL()
        return real(x)
    model.decoder.forward = full
    pieces = model(z)
    assert sizes[:4] == [144, 88, 88, 64] and (pieces - whole).abs().max() < 1e-4 * whole.abs().max(), sizes
    model.decoder.forward = lambda x: (_ for _ in ()).throw(ValueError("something else"))
    try: model(z); raise SystemExit("no error")
    except ValueError: pass

    # no room on the card, not even for the weights: the processor does it
    load, asked = E._load, []
    def no_room(model, part, path, device):
        asked.append(str(device))
        if device != "cpu": raise FULL()
        return load(model, part, path, device)
    E._load = no_room
    assert torch.equal(E.decode(FILE, STATS, sound, "meta"), usual) and asked == ["meta", "cpu"], asked
    E._load = lambda *a: (_ for _ in ()).throw(FULL())
    try: E.decode(FILE, STATS, sound, "cpu"); raise SystemExit("no error")
    except torch.cuda.OutOfMemoryError: pass
print("sound: pieces, a full card and no room on the card work")
