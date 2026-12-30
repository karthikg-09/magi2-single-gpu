"""Import this first to run the loader without a card: copies happen at once, streams and events do nothing."""
import contextlib

import torch


class Now:
    wait_event = lambda self, e: None
    record_event = lambda self, e=None: self
    elapsed_time = lambda self, e: 0.
    synchronize = lambda self: None
    query = lambda self: True


torch.cuda.Stream = lambda d=None: Now()
torch.cuda.Event = lambda **k: Now()
torch.cuda.current_stream = lambda d=None: Now()
torch.cuda.stream = lambda s: contextlib.nullcontext()
torch.Tensor.pin_memory = lambda self: self
