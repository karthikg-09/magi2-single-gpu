"""The attention-method interface: everything a measurement knows about a method.

A method takes one self-attention call (q, k, v in [B, L, H, D]) plus an ``AttnContext`` saying which denoising step
and layer it is and, when the model says so, what every token is (``TokenLayout``: modality and (t, h, w) position),
and returns the output in the same layout and dtype. A model adapter (``adapters/``) builds the context and routes
calls to the method; a method file (``load.py``) names the class and its parameters.

The rules a measurement enforces:

- ``route``: set by every call to what it did, ``"dense"``, ``"sparse"`` or ``"calibration"`` (dense output, state
  built for later sparse calls). The measurement clears it before each call and refuses a call that leaves it unset.
- State: a method may keep state across the steps and layers of one generation. Every generation (and every replayed
  sequence of calls) gets a new instance built with the same parameters, so state never crosses generations or
  prompts. Module-level JIT and compilation caches are allowed (they change the first call's time only).
- ``warmup_steps``: the transformer forwards the warm-up generation runs before the timed one (None: all of them).
- ``inspect()``: optional diagnostics of the most recent call (``Inspection``), read right after the call while its
  inputs are alive; without it a measurement still has the output error, the time and the kernel table.
- The output: the call's shape and dtype, finite values.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property
from typing import Any

import torch
from torch import Tensor

from magi_sparse.protect.se.harness.errors import Refused
from magi_sparse.protect.se.harness.setting import Setting

#: modality tags of ``TokenLayout.tags`` (MiniMax-H3's ``token_tags``)
VIDEO, TEXT, AUDIO = 0, 1, 2
#: a ``ref2va`` generation's reference rows, which the model conditions on and never denoises (``task: ref2va``);
#: ``VIDEO`` and ``AUDIO`` stay the generated target, so ``video_grid`` is the target video's grid alone
REF_VIDEO, REF_AUDIO = 3, 4
#: what a call may report in ``AttentionMethod.route``
ROUTES = ("dense", "sparse", "calibration")


class TokenLayout:
    """What each token of the sequence is, shared by every call of a generation.

    tags      : int [L], the modality of each token (``VIDEO``, ``TEXT``, ``AUDIO``; a ``ref2va`` generation also
                ``REF_VIDEO`` and ``REF_AUDIO`` for the reference rows)
    positions : int [L, 3], its (t, h, w) rotary coordinates (video: latent frame, row, column)
    """

    def __init__(self, tags: Tensor, positions: Tensor) -> None:
        if tags.ndim != 1 or positions.shape != (tags.shape[0], 3):
            raise ValueError(f"expected tags [L] and positions [L, 3], got {list(tags.shape)}, {list(positions.shape)}")
        self.tags, self.positions = tags, positions

    def __len__(self) -> int:
        return self.tags.shape[0]

    @cached_property
    def segments(self) -> tuple[tuple[int, int, int], ...]:
        """Maximal runs of one modality: (tag, start, end), end exclusive, in sequence order."""
        t = self.tags.cpu()
        cut = (torch.nonzero(t[1:] != t[:-1]).flatten() + 1).tolist()
        bounds = [0, *cut, len(t)]
        return tuple((int(t[a]), a, b) for a, b in zip(bounds, bounds[1:]))

    @cached_property
    def video_grid(self) -> tuple[int, int, int] | None:
        """(T, H, W) of the video tokens' positions (latent frames, rows, columns); None without video."""
        pos = self.positions[self.tags == VIDEO]
        if pos.shape[0] == 0:
            return None
        lo, hi = pos.min(0).values, pos.max(0).values
        return tuple(int(x) for x in (hi - lo + 1).tolist())

    def to(self, device) -> "TokenLayout":
        return TokenLayout(self.tags.to(device), self.positions.to(device))


@dataclass
class AttnContext:
    step: int  # denoising step, 0-based
    layer: int  # index among the calls routed to the method within this forward, 0-based
    num_steps: int
    num_layers: int
    tokens: TokenLayout | None = field(default=None, compare=False)  # None: the model or recording did not say
    dist: Any = field(default=None, compare=False)  # optional DistContext for multi-GPU execution (None on 1 GPU)
    head_offset: int = 0  # global starting head index of this rank's shard (0 when all heads are local)
    sinks: Tensor | None = field(default=None, compare=False)  # optional fp32 [H_local] per-head learnable sinks

    def meta(self) -> dict[str, int]:
        """The scalar fields (for result files and recordings)."""
        return {"step": self.step, "layer": self.layer, "num_steps": self.num_steps, "num_layers": self.num_layers}


@dataclass
class Inspection:
    """Diagnostics of a method's most recent call; every field may be missing.

    lse      : fp32 [B, H, L], original token order: the log-sum-exp of the part computed exactly (compensation not
               included). ``se.eval.replay`` / ``attention_recall`` computes recall from it: exp(lse - lse_dense) <= 1.
    layout_q : optional Q block layout (``perm`` int [B, H, Lq] or None, ``offsets`` int [B|1, H|1, n+1]), e.g.
               ``se.lib.layout.SideLayout``. On multi-GPU sequence-sharded calls (``P > 1``), covers local Q shard ``Lq``.
    layout_k : optional K block layout (covering global ``Lk``; may be ``None`` on ``P > 1`` when K is sharded).
    density  : the attended share of (query, key) pairs: a float, or a tensor (e.g. per head) whose mean is recorded.
    unit     : selection granularity, ``"block"`` (default) or ``"token"`` (1-token discrete gather).
    """

    lse: Tensor | None = None
    layout_q: Any = None
    layout_k: Any = None
    density: float | Tensor | None = None
    unit: str = "block"


class AttentionMethod:
    """Base class of every method. A subclass takes its parameters as keyword arguments of ``__init__`` (unknown or
    invalid ones, or a setting or machine it cannot run on: raise ``Refused``), implements ``__call__`` and sets
    ``route`` in every call."""

    route: str | None = None
    warmup_steps: int | None = None
    #: Set True when the method handles sequence-sharded multi-GPU inputs (``ctx.dist``) directly instead of using
    #: the harness's default Ulysses All-to-All wrapper.
    handles_dist: bool = False

    def __init__(self, setting: Setting, **params: Any) -> None:
        if params:
            raise Refused(f"{type(self).__name__}: unknown parameters {sorted(params)}")
        self.setting = setting

    def __call__(self, q: Tensor, k: Tensor, v: Tensor, ctx: AttnContext) -> Tensor:
        raise NotImplementedError

    def inspect(self) -> Inspection | None:
        """Diagnostics of the most recent call (optional)."""
        return None


__all__ = ["AUDIO", "REF_AUDIO", "REF_VIDEO", "ROUTES", "TEXT", "VIDEO", "AttentionMethod", "AttnContext", "Inspection", "Refused",
           "TokenLayout"]
