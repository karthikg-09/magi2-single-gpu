"""``Setting``: what the owner fixes for a search, the same for every method compared in it: the SGLang Diffusion
MiniMax-H3 model, generation (steps, frames), and attention call shapes."""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml

from magi_sparse.protect.se.harness.errors import Refused

WEIGHTS = "weights: full or fsdp"
EXCHANGE = "the method: the Ulysses default, or its own exchange (a ring, ...) with handles_dist = True"
DECIDED = {"tp_size": WEIGHTS, "use_fsdp_inference": WEIGHTS,
           "sp_degree": EXCHANGE, "ulysses_degree": EXCHANGE, "ring_degree": EXCHANGE}


@dataclass(frozen=True)
class Setting:
    model: str                  # SGLang FL2VA / Ref2VA MiniMax-H3 or MAGI-2 model layout
    num_steps: int              # DiT forwards per generation
    num_frames: int
    num_layers: int             # attention calls routed to the method per forward
    seq_len: int                # tokens of a routed call (video + text + audio, plus REF_VIDEO / REF_AUDIO in ref2va, packed)
    heads: int
    head_dim: int
    dtype: str = "bfloat16"
    batch: int = 1
    model_gib: float | None = None
    precisions: tuple[str, ...] = ()
    weights: str = "full"       # full | fsdp
    backend: str = "sglang"
    task: str = "t2va"          # t2va | ref2va | t2i
    width: int | None = None    # output width in pixels (required for t2i, optional for video tasks)
    height: int | None = None   # output height in pixels (required for t2i, optional for video tasks)
    prompts: str | None = None  # prompt JSON path ($VARS expand); None -> configs/prompts/penguin50.json
    sglang: dict[str, Any] = field(default_factory=dict, hash=False)
    global_heads: int | None = None  # original head count on a Ulysses method setting
    kv_heads: int | None = None      # GQA KV head count (None -> MHA, same as heads)
    global_kv_heads: int | None = None  # original kv_heads on a Ulysses method setting
    fps: float = 24.0                # output video frame rate
    model_family: str = "h3"         # h3 | magi2

    def __post_init__(self) -> None:
        object.__setattr__(self, "precisions", tuple(sorted(set(self.precisions))))
        if self.backend != "sglang":
            raise Refused(f"backend {self.backend!r}: only 'sglang' is supported")
        if self.weights not in ("full", "fsdp"):
            raise Refused(f"weights {self.weights!r}: full or fsdp")
        if self.task not in ("t2va", "ref2va", "t2i"):
            raise Refused(f"task {self.task!r}: t2va, ref2va or t2i")
        if self.model_family not in ("h3", "magi2"):
            raise Refused(f"model_family {self.model_family!r}: h3 or magi2")
        if isinstance(self.fps, bool) or not isinstance(self.fps, (int, float)) or self.fps <= 0:
            raise Refused(f"fps must be a positive number, got {self.fps!r}")
        object.__setattr__(self, "fps", float(self.fps))
        if self.kv_heads is not None:
            if isinstance(self.kv_heads, bool) or not isinstance(self.kv_heads, int) or self.kv_heads <= 0:
                raise Refused(f"kv_heads must be a positive integer, got {self.kv_heads!r}")
            if self.heads > 0 and self.heads % self.kv_heads != 0:
                raise Refused(f"kv_heads ({self.kv_heads}) must divide heads ({self.heads})")
        if self.global_kv_heads is not None:
            if (isinstance(self.global_kv_heads, bool) or not isinstance(self.global_kv_heads, int)
                    or self.global_kv_heads <= 0):
                raise Refused(f"global_kv_heads must be a positive integer, got {self.global_kv_heads!r}")
            if self.global_heads is not None and self.global_heads > 0 and self.global_heads % self.global_kv_heads != 0:
                raise Refused(
                    f"global_kv_heads ({self.global_kv_heads}) must divide global_heads ({self.global_heads})"
                )
        for dim_name, dim_val in (("width", self.width), ("height", self.height)):
            if dim_val is not None and (isinstance(dim_val, bool) or not isinstance(dim_val, int) or dim_val <= 0):
                raise Refused(f"{dim_name} must be a positive integer when set, got {dim_val!r}")
        if self.task == "ref2va" and self.prompts is None:
            raise Refused("task: ref2va needs a prompt file whose entries carry conditions", "prompts: <file>")
        if self.task == "t2i":
            if self.num_frames != 1:
                raise Refused(f"task: t2i requires num_frames == 1, got {self.num_frames}")
            if not (isinstance(self.width, int) and self.width > 0 and isinstance(self.height, int) and self.height > 0):
                raise Refused("task: t2i requires positive integer width and height")
        for name in DECIDED.keys() & self.sglang.keys():
            raise Refused(f"sglang: {name} is decided by {DECIDED[name]}", f"remove {name}")

    @property
    def effective_kv_heads(self) -> int:
        return self.heads if self.kv_heads is None else self.kv_heads

    @property
    def fsdp(self) -> bool:
        return self.weights == "fsdp"

    @property
    def collective(self) -> bool:
        """Every rank of a torchrun takes part in each DiT forward (dense references included)."""
        return True

    def layout_key(self, world_size: int) -> dict[str, Any]:
        """What the layout over the ranks adds to the key of a dense reference."""
        out: dict[str, Any] = {"fsdp_world_size": world_size} if self.fsdp else {}
        out["sglang"] = {**self.sglang, "world_size": world_size}
        return out

    def call_bytes(self) -> int:
        """Bytes of one [B, L, H, D] tensor of a call."""
        return self.batch * self.seq_len * self.heads * self.head_dim * (4 if self.dtype == "float32" else 2)

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["precisions"] = list(self.precisions)
        if self.global_heads is None:
            del out["global_heads"]
        if self.kv_heads is None:
            del out["kv_heads"]
        if self.global_kv_heads is None:
            del out["global_kv_heads"]
        if self.fps == 24.0:
            del out["fps"]
        if self.model_family == "h3":
            del out["model_family"]
        if not self.fsdp:
            del out["weights"]
        if self.task == "t2va":  # leave t2va results and cache keys bit-identical
            del out["task"]
        if self.width is None:
            del out["width"]
        if self.height is None:
            del out["height"]
        if self.prompts is None:
            del out["prompts"]
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Setting":
        known = {f.name for f in fields(cls)}
        unknown = sorted(set(data) - known)
        if unknown:
            raise Refused(f"unknown setting fields {unknown}; known: {sorted(known)}")
        try:
            return cls(**data)
        except TypeError as exc:
            raise Refused(f"incomplete setting: {exc}") from None

    @classmethod
    def load(cls, path: str | Path) -> "Setting":
        return cls.from_dict(yaml.safe_load(os.path.expandvars(Path(path).read_text())))


__all__ = ["Setting"]
