"""Request-scoped approximate video reuse. Disabled unless the caller selects a non-empty schedule."""
from contextlib import contextmanager
import torch

SCHEDULES = {
    "dense": (),
    "one": (10,),
    "two": (8, 11),
    "three": (8, 10, 13),
    "five": (8, 10, 11, 13, 14),
}

def validate(schedule, steps):
    if isinstance(schedule, str):
        if schedule != "dense" and steps != 16:
            raise ValueError("Named reuse schedules require 16 steps")
        schedule = SCHEDULES[schedule]
    ids=tuple(schedule)
    if any(type(i) is not int or not 0 < i < steps for i in ids) or tuple(sorted(set(ids))) != ids:
        raise ValueError("Expected strictly increasing non-initial step indices")
    return ids

@contextmanager
def forward_for(model, seq, steps, schedule="dense", *, check_finite=True):
    """Supply a callable for the native Euler denoiser on one T2V request with no references.

    Each rank sees the same ordered steps. A compact step uses the last dense video
    velocity and the layer-local projected video keys and values. Audio and text
    receive a fresh transformer pass. Never share a model instance concurrently.
    """
    skip = validate(schedule, steps)
    if not skip:
        yield model
        return
    from inference.model import magi2 as m
    from . import video_kv
    if seq.V % m.parallel.world_size() or seq.total != seq.V + seq.A + seq.text.shape[0]:
        raise ValueError("Expected T2V without media, and a video prefix divisible by world size")
    if not seq.A or model.training:
        raise ValueError("This implementation requires an eval model and audio tokens")
    last = None
    counter = 0
    with video_kv.install(m, model, seq, skip, check_finite=check_finite) as cache:
        def wrapped(x, text, coords, modality, time_features, valid):
            nonlocal last, counter
            if counter >= steps or valid != seq.valid:
                raise RuntimeError("Sequence or call count changed inside a request")
            args = (x, text, coords, modality, time_features, valid)
            i = counter
            counter += 1
            with cache.step(i) as compact:
                if compact:
                    if last is None:
                        raise RuntimeError("Missing video velocity from dense step")
                    out = model(*cache.compact_args(*args))
                    return torch.cat((last, out[:seq.total-seq.V]), dim=0)
                out = model(*args)
                last = out[:seq.V] if i+1 in skip else None
                return out
        yield wrapped
        if counter != steps:
            raise RuntimeError(f"Expected {steps} transformer calls, observed {counter}")
        if check_finite:
            cache.assert_finite()
