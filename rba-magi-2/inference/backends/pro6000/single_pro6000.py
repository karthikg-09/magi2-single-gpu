"""Single-Card 96 GiB RTX PRO 6000 (Blackwell SM120) 40-Layer 482B MAGI-2 Inference Engine.

Provides two explicit Host DRAM / NVMe execution modes for running the full 40-layer, 482B-parameter
`DAGroup-PKU/RBA-MAGI-2-NVFP4` (`277.81 GiB`) model on a single 96 GiB RTX PRO 6000 GPU:

  1. `dram_mode="in_memory"` (Full In-Memory / Zero-NVMe Mode):
     - Zero disk or NVMe I/O during denoising.
     - Keeps `34.81 GiB` BF16/FP32 non-experts + `resident` MoE layers (`resident * 6.75 GiB`) on GPU,
       and pins 100% of the remaining `(36 - resident)` NVFP4 MoE layers (`229.5 GiB` at `resident=2`)
       in Pinned Host DRAM (`pin_memory=True`), streaming 512-expert sub-shards (`1.6875 GiB`) over
       PCIe Gen5 async H2D DMA overlapped with SM120 Tensor Core compute.
     - Recommended for hosts with >= 256 GiB system RAM.

  2. `dram_mode="nvme_64g"` (64 GiB Host DRAM + Direct NVMe Streaming Mode):
     - Designed for 64 GiB Host DRAM workstations (`<= 28 GiB` peak Host RSS, zero swap).
     - Enforces a strict 3-stage sequential lifecycle (`Stage 1: Qwen3.5-27B Encode -> unload` ->
       `Stage 2: 40L 482B NVFP4 DiT Denoise -> unload` -> `Stage 3: Turbo-VAED + EAR_VAE Decode`)
       so the 54 GiB text encoder never co-resides in DRAM or VRAM with the 482B transformer.
     - Reads NVFP4 expert byte slices directly from `DAGroup-PKU/RBA-MAGI-2-NVFP4` `safetensors` shards
       on NVMe into a 3-slot (`3 x 1.6875 = 5.06 GiB`) Pinned Host DRAM ring via a background NVMe
       prefetch thread overlapped with a 2-slot (`3.38 GiB`) GPU PCIe H2D DMA ring and SM120 compute.
"""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
import gc
import json
import math
import os
from pathlib import Path
import shutil
import time
from types import SimpleNamespace
from typing import Any, Optional

import numpy as np
from PIL import Image
from safetensors import safe_open
import torch
from torch import nn
import torch.nn.functional as F

from inference.common.magi2_config import Magi2Config
from inference.model import magi2 as m
from inference.model.ear_vae import AudioVAE
from inference.model.text_encoder import JointTextEncoder
from inference.model.turbo_vaed import get_turbo_vaed
from inference.model.vae2_2 import get_vae2_2
from inference.pipeline.data_proxy import References, Sequence
from inference.pipeline.pipeline import (
    ASPECT_RATIOS,
    FRAME_RATES,
    SIZES,
    Request,
    _DECODE_CHUNK,
    _vae_input,
    denoise,
    latent_lengths,
    resizecrop,
    sample_noise,
    save_video,
    tail_frames,
)
from inference.pipeline.references import (
    load_image,
    load_reference_audio,
    parse_groups,
    prepare_reference_image,
    prepare_reference_video,
    split_groups,
)
from inference.prompt_enhancement import enhance_prompt
from inference.utils import print_rank_0

from .nvfp4_codec import (
    EXPERT_PACKED_BYTES,
    GiB,
    SafetensorsByteSlice,
    audit_part_sm120,
    expand_part_sm120,
    pack_part_sm120,
    parse_safetensors_slices,
    read_slice_into_pinned,
    unswizzle_scales_to_linear_fp8,
)


def _host_mem_available_gib() -> float:
    avail_gib = 128.0
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    avail_gib = float(line.split()[1]) / (1024.0 * 1024.0)
                    break
    except Exception:
        pass
    for lim_p, cur_p, stat_p in (
        ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory.current", "/sys/fs/cgroup/memory.stat"),
        ("/sys/fs/cgroup/memory/memory.limit_in_bytes", "/sys/fs/cgroup/memory/memory.usage_in_bytes", "/sys/fs/cgroup/memory/memory.stat"),
    ):
        try:
            if os.path.isfile(lim_p):
                raw_lim = Path(lim_p).read_text(encoding="utf-8").strip()
                if raw_lim.isdigit():
                    lim_b = int(raw_lim)
                    if 0 < lim_b < (1 << 50):
                        used_b = None
                        if os.path.isfile(stat_p):
                            st = {
                                p[0]: int(p[1])
                                for ln in Path(stat_p).read_text(encoding="utf-8").splitlines()
                                if len(p := ln.split()) == 2 and p[1].isdigit()
                            }
                            if "anon" in st:
                                used_b = st.get("anon", 0) + st.get("shmem", 0) + st.get("slab_unreclaimable", 0)
                        if used_b is None and os.path.isfile(cur_p):
                            used_b = int(Path(cur_p).read_text(encoding="utf-8").strip())
                        if used_b is not None:
                            avail_gib = min(avail_gib, max(0.0, (lim_b - used_b) / float(GiB)))
        except Exception:
            pass
    return avail_gib


DEFAULT_NVFP4_HF_REPO = "DAGroup-PKU/RBA-MAGI-2-NVFP4"


def _is_nvfp4_dir(cand: Path) -> bool:
    return (cand / "model-00001-of-00037.safetensors").is_file() and (
        cand / "model.safetensors.index.json"
    ).is_file()


def resolve_nvfp4_checkpoint_dir(
    model_path: str,
    explicit_nvfp4_path: Optional[str] = None,
    *,
    auto_download: bool = False,
) -> Optional[Path]:
    """Locate a pre-quantized 37-shard `DAGroup-PKU/RBA-MAGI-2-NVFP4` checkpoint directory.

    When `auto_download=True` (default on PRO 6000 unless `MAGI2_NO_AUTO_DOWNLOAD=1`) and no local
    pre-quantized directory exists, rank 0 automatically downloads `DAGroup-PKU/RBA-MAGI-2-NVFP4`
    from Hugging Face into `--nvfp4-model-path` (or `<ckpt_root>/RBA-MAGI-2-NVFP4`).
    """
    candidates: list[Path] = []
    if explicit_nvfp4_path:
        candidates.append(Path(explicit_nvfp4_path))
    env_p = os.environ.get("MAGI2_NVFP4_MODEL_PATH", "").strip()
    if env_p:
        candidates.append(Path(env_p))
    mp = Path(model_path)
    candidates.extend([
        mp,
        mp.parent / "RBA-MAGI-2-NVFP4",
        mp.parent / "MAGI-2-NVFP4",
        mp.parent / "base_nvfp4",
        mp.parent / "magi2_40l_nvfp4_sm120_v1",
    ])
    for cand in candidates:
        if _is_nvfp4_dir(cand):
            return cand

    if not auto_download or os.environ.get("MAGI2_NO_AUTO_DOWNLOAD", "0") == "1":
        return None

    repo_id = os.environ.get("MAGI2_NVFP4_HF_REPO", DEFAULT_NVFP4_HF_REPO).strip() or DEFAULT_NVFP4_HF_REPO
    target_dir = (
        Path(explicit_nvfp4_path)
        if explicit_nvfp4_path
        else (Path(env_p) if env_p else mp.parent / "RBA-MAGI-2-NVFP4")
    )

    from inference.infra import parallel

    dl_err: Optional[str] = None
    if parallel.is_main():
        try:
            from huggingface_hub import snapshot_download

            target_dir.mkdir(parents=True, exist_ok=True)
            print_rank_0(
                f"[pro6000] Local NVFP4 checkpoint not found; auto-downloading "
                f"https://huggingface.co/{repo_id} -> {target_dir} "
                f"(set MAGI2_NO_AUTO_DOWNLOAD=1 to disable) ..."
            )
            snapshot_download(repo_id=repo_id, local_dir=str(target_dir))
        except Exception as exc:
            dl_err = f"{type(exc).__name__}: {exc}"
    if parallel.world_size() > 1 and torch.distributed.is_initialized():
        parallel.barrier()

    if _is_nvfp4_dir(target_dir):
        return target_dir

    if (mp / "model.safetensors.index.json").is_file() or any(mp.glob("*.safetensors")):
        print_rank_0(
            f"[pro6000] Warning: auto-download of {repo_id} did not complete ({dl_err}); "
            f"falling back to online NVFP4 quantization from {mp}."
        )
        return None

    raise RuntimeError(
        f"Failed to locate or auto-download {repo_id} into {target_dir} ({dl_err}). "
        f"Download manually with: hf download {repo_id} --local-dir {target_dir}"
    )


def resolve_audio_latent_stats_path(ec: Any, explicit_nvfp4_path: Optional[str] = None) -> str:
    """Locate `audio_latent_stats.safetensors` across `ec.audio_latent_stats_path` or `RBA-MAGI-2-NVFP4`."""
    configured = getattr(ec, "audio_latent_stats_path", None)
    if configured and os.path.isfile(configured):
        return str(configured)

    nvfp4_dir = resolve_nvfp4_checkpoint_dir(
        getattr(ec, "model_path", ""),
        explicit_nvfp4_path,
        auto_download=False,
    )
    candidates: list[Path] = []
    if nvfp4_dir is not None:
        candidates.append(nvfp4_dir / "audio_latent_stats.safetensors")
    if explicit_nvfp4_path:
        candidates.append(Path(explicit_nvfp4_path) / "audio_latent_stats.safetensors")
    env_p = os.environ.get("MAGI2_NVFP4_MODEL_PATH", "").strip()
    if env_p:
        candidates.append(Path(env_p) / "audio_latent_stats.safetensors")
    mp = Path(getattr(ec, "model_path", ""))
    candidates.extend([
        mp / "audio_latent_stats.safetensors",
        mp.parent / "RBA-MAGI-2-NVFP4" / "audio_latent_stats.safetensors",
        mp.parent / "MAGI-2-NVFP4" / "audio_latent_stats.safetensors",
        mp.parent / "base" / "audio_latent_stats.safetensors",
    ])
    for cand in candidates:
        if cand.is_file():
            return str(cand)
    return str(configured or candidates[0])


def _install_single_gpu_chunked_ops() -> None:
    """Chunk long-sequence (`L = 94K..229K`) single-GPU elementwise/norm/mHC intermediates so transient VRAM <= 2 GiB."""
    if getattr(m, "_rba_single_pro6000_chunked", False):
        return
    orig_rms = m.rms_norm
    orig_pre = m.HyperConnection.pre
    orig_post = m.HyperConnection.post

    def _chunked_rms(x: torch.Tensor, weight: Optional[torch.Tensor], sizes: list[int], eps: float, out_dtype: torch.dtype) -> torch.Tensor:
        if x.ndim == 2 and x.shape[0] > 32768 and (weight is None or weight.numel() == x.shape[1]):
            y = torch.empty_like(x, dtype=out_dtype)
            for r0 in range(0, x.shape[0], 32768):
                r1 = min(x.shape[0], r0 + 32768)
                y[r0:r1] = orig_rms(x[r0:r1], weight, [], eps, out_dtype)
            return y
        return orig_rms(x, weight, sizes, eps, out_dtype)

    def _chunked_pre(self, s: torch.Tensor, ctx):
        T_rows = s.shape[0]
        if T_rows <= 16384:
            return orig_pre(self, s, ctx)
        p_out = torch.empty((T_rows, self.n), dtype=s.dtype, device=s.device)
        r_out = torch.empty((T_rows, self.n, self.n), dtype=s.dtype, device=s.device)
        m_out = torch.empty((T_rows, s.shape[2]), dtype=s.dtype, device=s.device)
        c0 = 0
        for sz in (ctx.sizes if self.proj.num_modality > 1 else [T_rows]):
            for off in range(0, sz, 16384):
                sl = slice(c0 + off, c0 + min(sz, off + 16384))
                sub_len = sl.stop - sl.start
                if sub_len <= 0:
                    continue
                x_n = orig_rms(s[sl].flatten(1), None, [], 1e-6, torch.float32)
                if self.proj.num_modality == 1:
                    h = F.linear(x_n, self.proj.weight) + self.bias
                else:
                    m_i = 0 if c0 == 0 else (1 if c0 == ctx.sizes[0] else 2)
                    w_m = self.proj.weight.view(self.proj.num_modality, self.proj.out_features, self.proj.in_features)[m_i]
                    h = F.linear(x_n, w_m) + self.bias
                del x_n
                pre_g, post_g, res_g = h.split([self.n, self.n, self.n * self.n], dim=-1)
                del h
                mat = torch.softmax(res_g.view(sub_len, self.n, self.n), dim=-1) + self.EPS
                for _ in range(self.SINKHORN_ITERS):
                    mat = mat / (mat.sum(dim=-2, keepdim=True) + self.EPS)
                    mat = mat / (mat.sum(dim=-1, keepdim=True) + self.EPS)
                p_out[sl] = (2.0 * torch.sigmoid(post_g)).to(s.dtype)
                r_out[sl] = mat.to(s.dtype)
                m_out[sl] = torch.einsum("tn,tnc->tc", torch.sigmoid(pre_g).to(s.dtype).float(), s[sl].float()).to(s.dtype)
            c0 += sz
        return p_out, r_out, m_out

    def _chunked_post(s: torch.Tensor, out: torch.Tensor, h_post: torch.Tensor, h_res: torch.Tensor) -> torch.Tensor:
        if s.shape[0] <= 16384:
            return orig_post(s, out, h_post, h_res)
        res = torch.empty_like(s)
        for r0 in range(0, s.shape[0], 16384):
            r1 = min(s.shape[0], r0 + 16384)
            res[r0:r1] = orig_post(s[r0:r1], out[r0:r1], h_post[r0:r1], h_res[r0:r1])
        return res

    m.rms_norm = _chunked_rms
    # The fused SM120 mHC kernels write their results directly and keep no [T, 24576] FP32 copy, so they need no chunking.
    # MAGI2_SINGLE_FUSED_MHC=0 brings the chunked PyTorch version back.
    if os.environ.get("MAGI2_SINGLE_FUSED_MHC", "1") == "0":
        m.HyperConnection.pre = _chunked_pre
        m.HyperConnection.post = staticmethod(_chunked_post)
    m._rba_single_pro6000_chunked = True


EXPERT_MODES = ("native", "w4a16", "expand")


def expert_mode() -> str:
    """How streamed experts are computed (MAGI2_SINGLE_EXPERTS).

    native: NVFP4 weights x two-slice NVFP4 activations on the SM120 Tensor Core kernels, as on 8 GPUs (default)
    w4a16:  NVFP4 weights unpacked inside the grouped kernel, BF16 activations
    expand: NVFP4 weights expanded to BF16 in memory, then ``F.grouped_mm``
    """
    mode = os.environ.get("MAGI2_SINGLE_EXPERTS", "native").strip().lower()
    if mode not in EXPERT_MODES:
        raise ValueError(f"MAGI2_SINGLE_EXPERTS={mode!r}; expected one of {EXPERT_MODES}")
    return mode


class _ExpertRing:
    """Streams the experts of all offloaded layers through a ring of GPU slots, in the order the model uses them.

    Copies run on their own stream and stay up to ``slots - 1`` parts ahead, also across layers and steps, so attention
    and the dense layers overlap with PCIe transfers too."""

    def __init__(self, subs: list[nn.Module], sample: Any, slots: int, device: torch.device) -> None:
        self.order = [(sub, part) for sub in subs for part in range(8)]
        self.slots = [[[torch.empty_like(t, device=device) for t in pair] for pair in sample] for _ in range(slots)]
        self.copied = [torch.cuda.Event() for _ in range(slots)]
        self.free: list[Optional[torch.cuda.Event]] = [None] * slots
        self.stream = torch.cuda.Stream(device=device)
        self.device = device
        self.issued = self.used = 0

    def _issue(self) -> None:
        while self.issued < self.used + len(self.slots):
            sub, part = self.order[self.issued % len(self.order)]
            i = self.issued % len(self.slots)
            with torch.cuda.stream(self.stream):
                if self.free[i] is not None:
                    self.stream.wait_event(self.free[i])
                for src_pair, dst_pair in zip(sub.tiles[part], self.slots[i]):
                    for src, dst in zip(src_pair, dst_pair):
                        dst.copy_(src, non_blocking=True)
                self.copied[i].record(self.stream)
            self.issued += 1

    def get(self, sub: nn.Module, part: int) -> list[list[torch.Tensor]]:
        want = self.order[self.used % len(self.order)]
        if want[0] is not sub or want[1] != part:
            # A forward was interrupted: start again from the part that is asked for.
            torch.cuda.synchronize(self.device)
            self.used = self.issued = next(k for k, (s, p) in enumerate(self.order) if s is sub and p == part)
            self.free = [None] * len(self.slots)
        self._issue()
        i = self.used % len(self.slots)
        torch.cuda.current_stream(self.device).wait_event(self.copied[i])
        return self.slots[i]

    def done(self) -> None:
        """The work that reads the current slot is queued: it may be filled again after that work."""
        self.free[self.used % len(self.slots)] = torch.cuda.current_stream(self.device).record_event()
        self.used += 1
        self._issue()


class SingleCardNVFP4Engine:
    """40-layer 482B NVFP4 transformer runtime on 1x 96 GiB RTX PRO 6000 (`in_memory` or `nvme_64g`)."""

    def __init__(
        self,
        config: Magi2Config,
        device: torch.device,
        *,
        dram_mode: str = "auto",
        nvfp4_model_path: Optional[str] = None,
        nvme_cache_dir: Optional[str] = None,
        resident: Optional[int] = None,
        chunk_tokens: int = 16384,
    ) -> None:
        self.config = config
        self.device = device
        self.chunk_tokens = chunk_tokens

        # Install SM120 native attention/MoE/RMSNorm kernels first, then single-GPU long-seq chunked mHC guards
        self._install_kernels()

        avail_host_gib = _host_mem_available_gib()
        if dram_mode == "auto":
            resolved_dram = "in_memory" if avail_host_gib >= 260.0 else "nvme_64g"
        elif dram_mode in ("in_memory", "nvme_64g"):
            resolved_dram = dram_mode
        else:
            raise ValueError(f"Unsupported dram_mode={dram_mode!r}; expected 'auto', 'in_memory', or 'nvme_64g'")
        self.dram_mode = resolved_dram

        free_b, total_b = torch.cuda.mem_get_info(device)
        cap_gib = (min(free_b, total_b) / GiB) - 10.0
        max_res = max(0, min(35, math.floor((cap_gib - 54.0) / 6.75)))
        self.resident = min(2 if resident is None else int(resident), max_res)

        if self.dram_mode == "in_memory":
            req_host_gib = (36 - self.resident) * 6.75 + 16.0
            if avail_host_gib < req_host_gib:
                raise RuntimeError(
                    f"--dram-mode in_memory requires ~{req_host_gib:.1f} GiB available Host DRAM "
                    f"(detected {avail_host_gib:.1f} GiB). Use --dram-mode nvme_64g for 64G/128G DRAM hosts."
                )

        self._nvme_pool: Optional[ThreadPoolExecutor] = (
            ThreadPoolExecutor(max_workers=1, thread_name_prefix="pro6000_nvme")
            if self.dram_mode == "nvme_64g"
            else None
        )
        self._temp_nvme_dir: Optional[Path] = None
        self.model, self._moe_list = self._load_transformer(nvfp4_model_path, nvme_cache_dir)

    def _install_kernels(self) -> None:
        from . import sm120_bf16, sm120_quant

        self.expert_mode = expert_mode()
        sm120_bf16.install(m)
        if self.expert_mode != "expand":
            sm120_quant._patch_quantized_modules(m)
            self._quant_experts = m.MultiHeadMoE._experts
            if self.expert_mode == "native" and sm120_quant._get_sm120_cuda_ext(self.device) is None:
                print_rank_0("[pro6000-1gpu] native NVFP4 kernels unavailable: experts run as w4a16")
                self.expert_mode = "w4a16"
        _install_single_gpu_chunked_ops()

    def close(self) -> None:
        if self._nvme_pool is not None:
            self._nvme_pool.shutdown(wait=True)
            self._nvme_pool = None
        if self._temp_nvme_dir is not None and self._temp_nvme_dir.exists():
            shutil.rmtree(self._temp_nvme_dir, ignore_errors=True)
            self._temp_nvme_dir = None
        self.model = None  # type: ignore[assignment]
        self._moe_list.clear()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _load_transformer(
        self,
        nvfp4_model_path: Optional[str],
        nvme_cache_dir: Optional[str],
    ) -> tuple[m.Magi2Transformer, list[tuple[nn.Module, int]]]:
        dev = self.device
        ec = self.config.evaluation_config
        offline_dir = resolve_nvfp4_checkpoint_dir(ec.model_path, nvfp4_model_path, auto_download=True)

        print_rank_0(
            f"[pro6000-1gpu] Initializing 40L 482B NVFP4 engine: dram_mode={self.dram_mode}, "
            f"resident_moe_layers={self.resident}/36, source={'offline:' + str(offline_dir) if offline_dir else 'online_pack:' + ec.model_path}"
        )

        with torch.device("meta"):
            net = m.Magi2Transformer(self.config.arch_config)

        moe_list: list[tuple[nn.Module, int]] = []
        for name, sub in net.named_modules():
            if isinstance(sub, m.MultiHeadMoE):
                sid = len(moe_list)
                l_idx = int(name.split(".")[2])
                moe_list.append((sub, l_idx))
                sub.sid = sid
                sub.layer_idx = l_idx
                if "W_gate_up" in sub._parameters:
                    del sub._parameters["W_gate_up"]
                if "W_down" in sub._parameters:
                    del sub._parameters["W_down"]
                sub.W_gate_up = None
                sub.W_down = None
                sub.tiles = [[None, None] for _ in range(8)]
        assert len(moe_list) == 36

        net.to_empty(device=dev)
        net.reset_buffers()
        states = net.state_dict()

        t0 = time.perf_counter()
        packed_bytes = 0

        if offline_dir is not None:
            off_idx = json.loads((offline_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
            ne_path = offline_dir / "model-00001-of-00037.safetensors"
            with safe_open(str(ne_path), framework="pt", device="cpu") as sf:
                for key in sf.keys():
                    if key in states:
                        src = sf.get_tensor(key)
                        states[key].copy_(src, non_blocking=True)
                        del src
            torch.cuda.synchronize(dev)

            def _pin_layer(sub: nn.Module, l_idx: int, shard_path: Path) -> int:
                slices, total = parse_safetensors_slices(shard_path), 0
                for f_idx, fname in enumerate(("W_gate_up", "W_down")):
                    for part in range(8):
                        pair = []
                        for kind in ("qweight", "scales_swizzled"):
                            sl = slices[f"block.layers.{l_idx}.mlp.moe_mlp.{fname}.part_{part}.{kind}"]
                            dst = torch.empty(sl.shape, dtype=torch.uint8, pin_memory=True)
                            read_slice_into_pinned(sl, dst)
                            pair.append(dst)
                            total += sl.byte_length
                        sub.tiles[part][f_idx] = tuple(pair)
                return total

            pool = ThreadPoolExecutor(max_workers=int(os.environ.get("MAGI2_LOAD_THREADS", "8")))
            pinned: list[Future[int]] = []
            for sub, l_idx in moe_list:
                sid = sub.sid
                shard_path = offline_dir / off_idx[f"block.layers.{l_idx}.mlp.moe_mlp.W_gate_up.part_0.qweight"]
                if sid < self.resident:
                    with safe_open(str(shard_path), framework="pt", device="cpu") as sf:
                        for f_idx, fname in enumerate(("W_gate_up", "W_down")):
                            for part in range(8):
                                pb = f"block.layers.{l_idx}.mlp.moe_mlp.{fname}.part_{part}"
                                q_t = sf.get_tensor(f"{pb}.qweight")
                                s_t = sf.get_tensor(f"{pb}.scales_swizzled")
                                packed_bytes += q_t.numel() + s_t.numel()
                                sub.tiles[part][f_idx] = (
                                    q_t.to(dev, non_blocking=True).contiguous(),
                                    s_t.to(dev, non_blocking=True).contiguous(),
                                )
                                del q_t, s_t
                    torch.cuda.synchronize(dev)
                elif self.dram_mode == "in_memory":
                    # Zero-NVMe Full In-Memory Mode: pin 100% of offloaded MoE shards in Pinned Host DRAM, several layers at a time.
                    pinned.append(pool.submit(_pin_layer, sub, l_idx, shard_path))
                else:
                    # 64G DRAM + NVMe Mode: parse ONLY the 8-KB safetensors header -> 0 GiB Host RAM, 0 temp files!
                    slices = parse_safetensors_slices(shard_path)
                    for f_idx, fname in enumerate(("W_gate_up", "W_down")):
                        for part in range(8):
                            pb = f"block.layers.{l_idx}.mlp.moe_mlp.{fname}.part_{part}"
                            q_sl = slices[f"{pb}.qweight"]
                            s_sl = slices[f"{pb}.scales_swizzled"]
                            packed_bytes += q_sl.byte_length + s_sl.byte_length
                            sub.tiles[part][f_idx] = (q_sl, s_sl)
            packed_bytes += sum(f.result() for f in pinned)
            pool.shutdown()
        else:
            # Online NVFP4 packing fallback when starting from BF16 `sand-ai/MAGI-2`
            base_root = Path(ec.model_path)
            index = json.loads((base_root / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
            mapping = {
                f"block.layers.{l_idx}.mlp.moe_mlp.{fname}": (sub, sub.sid, f_idx, l_idx)
                for sub, l_idx in moe_list
                for f_idx, fname in enumerate(("W_gate_up", "W_down"))
            }
            if self.dram_mode == "nvme_64g":
                cache_root = Path(nvme_cache_dir or os.environ.get("MAGI2_NVME_CACHE_DIR", "output/.nvfp4_nvme_cache"))
                cache_root.mkdir(parents=True, exist_ok=True)
                self._temp_nvme_dir = cache_root / f"run_{os.getpid()}"
                self._temp_nvme_dir.mkdir(parents=True, exist_ok=True)

            for filename in sorted(set(index.values())):
                with safe_open(str(base_root / filename), framework="pt", device="cpu") as sf:
                    for key in sf.keys():
                        if key not in mapping:
                            src = sf.get_tensor(key)
                            states[key].copy_(src, non_blocking=True)
                            del src
                        else:
                            sub, sid, f_idx, _ = mapping[key]
                            sl = sf.get_slice(key)
                            for part in range(8):
                                w_pair = pack_part_sm120(
                                    sl[512 * part : 512 * (part + 1)].contiguous(),
                                    pin=(sid >= self.resident and self.dram_mode == "in_memory"),
                                    device=dev,
                                )
                                nb = sum(t.numel() for t in w_pair)
                                packed_bytes += nb
                                if sid < self.resident or self.dram_mode == "in_memory":
                                    sub.tiles[part][f_idx] = w_pair
                                else:
                                    assert self._temp_nvme_dir is not None
                                    q_cpu = w_pair[0].cpu().contiguous()
                                    s_cpu = w_pair[1].cpu().contiguous()
                                    qp = self._temp_nvme_dir / f"s{sid:02d}_p{part}_f{f_idx}_q.bin"
                                    sp = self._temp_nvme_dir / f"s{sid:02d}_p{part}_f{f_idx}_s.bin"
                                    qp.write_bytes(q_cpu.numpy().tobytes())
                                    sp.write_bytes(s_cpu.numpy().tobytes())
                                    sub.tiles[part][f_idx] = (
                                        SafetensorsByteSlice(qp, 0, q_cpu.numel(), tuple(q_cpu.shape)),
                                        SafetensorsByteSlice(sp, 0, s_cpu.numel(), tuple(s_cpu.shape)),
                                    )
                                    del w_pair, q_cpu, s_cpu
                            del sl
                torch.cuda.synchronize(dev)

        assert packed_bytes == EXPERT_PACKED_BYTES, f"Expected {EXPERT_PACKED_BYTES} expert bytes, got {packed_bytes}"
        torch.cuda.empty_cache()
        print_rank_0(f"[pro6000-1gpu] Transformer ready in {time.perf_counter() - t0:.2f}s (dram_mode={self.dram_mode})")

        self._install_streaming_experts(moe_list)
        return net.eval(), moe_list

    def _install_streaming_experts(self, moe_list: list[tuple[nn.Module, int]]) -> None:
        dev = self.device
        resident = self.resident
        chunk_tokens = self.chunk_tokens
        is_nvme_mode = self.dram_mode == "nvme_64g"
        mode = self.expert_mode
        gain = torch.full((512,), 1.0 / 1024.0, device=dev, dtype=torch.float32)

        def _to_gpu_once(pair_entry: Any) -> tuple[torch.Tensor, torch.Tensor]:
            a, b = pair_entry
            if isinstance(a, torch.Tensor):
                return (a.to(dev) if not a.is_cuda else a, b.to(dev) if not b.is_cuda else b)
            assert isinstance(a, SafetensorsByteSlice) and isinstance(b, SafetensorsByteSlice)
            qa = torch.empty(a.shape, dtype=torch.uint8, pin_memory=True)
            sb = torch.empty(b.shape, dtype=torch.uint8, pin_memory=True)
            read_slice_into_pinned(a, qa)
            read_slice_into_pinned(b, sb)
            return (qa.to(dev), sb.to(dev))

        sample_gpu = (_to_gpu_once(moe_list[0][0].tiles[0][0]), _to_gpu_once(moe_list[0][0].tiles[0][1]))
        audit_part_sm120(sample_gpu[0], dev)
        audit_part_sm120(sample_gpu[1], dev)

        streamed = [sub for sub, _ in moe_list if sub.sid >= resident]
        ring = (
            _ExpertRing(streamed, sample_gpu, max(2, int(os.environ.get("MAGI2_SINGLE_SLOTS", "4"))), dev)
            if mode != "expand" and not is_nvme_mode and streamed
            else None
        )
        gpu_slots = [
            [[torch.empty_like(z, device=dev) for z in pair] for pair in sample_gpu]
            for _ in range(0 if ring is not None else 2)
        ]
        # In `nvme_64g` mode, allocate a 3-slot (`3 x 1.6875 = 5.06 GiB`) Pinned DRAM ring so NVMe prefetch
        # into slot `(j+1) % 3` overlaps concurrently with H2D DMA from slot `j % 3`!
        host_ring = (
            [
                [[torch.empty_like(z, device="cpu", pin_memory=True) for z in pair] for pair in sample_gpu]
                for _ in range(3)
            ]
            if is_nvme_mode
            else None
        )
        del sample_gpu

        dma_stream = torch.cuda.Stream(device=dev)
        gpu_slot_free_ev: list[Optional[torch.cuda.Event]] = [None, None]
        host_slot_free_ev: list[Optional[torch.cuda.Event]] = [None, None, None]
        nvme_futures: dict[tuple[int, int], tuple[int, Future[None]]] = {}

        def _schedule_nvme_read(moe_sub: nn.Module, part_j: int, h_slot: int) -> Future[None]:
            assert self._nvme_pool is not None and host_ring is not None
            ev_done = host_slot_free_ev[h_slot]
            tiles_entry = moe_sub.tiles[part_j]

            def _io_job() -> None:
                if ev_done is not None:
                    ev_done.synchronize()
                for f_i, pair in enumerate(tiles_entry):
                    for s_i, sl_meta in enumerate(pair):
                        read_slice_into_pinned(sl_meta, host_ring[h_slot][f_i][s_i])

            return self._nvme_pool.submit(_io_job)

        def _enqueue_h2d(moe_sub: nn.Module, part_j: int) -> None:
            if moe_sub.sid < resident:
                return
            g_slot = part_j % 2
            if is_nvme_mode:
                assert host_ring is not None
                key = (moe_sub.sid, part_j)
                if key in nvme_futures:
                    h_slot, fut = nvme_futures.pop(key)
                else:
                    h_slot = part_j % 3
                    fut = _schedule_nvme_read(moe_sub, part_j, h_slot)
                fut.result()
                # Immediately kick off background NVMe prefetch for `part_j + 1` into the next free host ring slot!
                if part_j + 1 < 8:
                    nxt_key = (moe_sub.sid, part_j + 1)
                    if nxt_key not in nvme_futures:
                        nxt_h = (part_j + 1) % 3
                        nvme_futures[nxt_key] = (nxt_h, _schedule_nvme_read(moe_sub, part_j + 1, nxt_h))
                src_pairs = host_ring[h_slot]
            else:
                h_slot = -1
                src_pairs = moe_sub.tiles[part_j]

            with torch.cuda.stream(dma_stream):
                if gpu_slot_free_ev[g_slot] is not None:
                    dma_stream.wait_event(gpu_slot_free_ev[g_slot])
                for packed_pair, dst_pair in zip(src_pairs, gpu_slots[g_slot]):
                    for src_cpu, dst_gpu in zip(packed_pair, dst_pair):
                        dst_gpu.copy_(src_cpu, non_blocking=True)
                if is_nvme_mode and h_slot >= 0:
                    ev_h = torch.cuda.Event()
                    ev_h.record(dma_stream)
                    host_slot_free_ev[h_slot] = ev_h

        def _packed_part(moe_sub: nn.Module, x: torch.Tensor, probs: torch.Tensor, ids: torch.Tensor, up: Any, down: Any) -> torch.Tensor:
            """Two heads (512 experts) on the packed weights, without expanding them in memory."""
            view = SimpleNamespace(
                _quant_mode="sm120_ptx" if mode == "native" else "nvfp4_b16",
                _nvfp4_two_slice=True,
                num_experts=moe_sub.num_experts,
                top_k=moe_sub.top_k,
                d_expert=moe_sub.d_expert,
                head_start=0,
                num_heads=2,
                q_gu_fp4=up[0],
                s_gu_b16=unswizzle_scales_to_linear_fp8(up[1], 2 * moe_sub.d_expert, moe_sub.d_head),
                g_gu_fp4=gain,
                q_dn_fp4=down[0],
                s_dn_b16=unswizzle_scales_to_linear_fp8(down[1], moe_sub.d_head, moe_sub.d_expert),
                g_dn_fp4=gain,
            )
            return self._quant_experts(view, x, probs, ids)

        def _packed_experts(moe_sub: nn.Module, x: torch.Tensor, probs: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
            on_gpu = moe_sub.sid < resident
            y = torch.empty_like(x)
            if not on_gpu and ring is None:
                _enqueue_h2d(moe_sub, 0)
            for j in range(8):
                heads = slice(2 * j, 2 * j + 2)
                if on_gpu:
                    up, down = moe_sub.tiles[j]
                elif ring is not None:
                    up, down = ring.get(moe_sub, j)
                else:
                    torch.cuda.current_stream(dev).wait_stream(dma_stream)
                    if j < 7:
                        _enqueue_h2d(moe_sub, j + 1)
                    up, down = gpu_slots[j % 2]
                y[:, heads] = _packed_part(moe_sub, x[:, heads], probs[heads], ids[heads], up, down)
                if ring is not None and not on_gpu:
                    ring.done()
                elif not on_gpu:
                    gpu_slot_free_ev[j % 2] = torch.cuda.current_stream(dev).record_event()
            return y

        def _single_pro6000_experts(moe_sub: nn.Module, x: torch.Tensor, probs: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
            is_on_gpu = moe_sub.sid < resident
            _enqueue_h2d(moe_sub, 0)
            n_rows = x.shape[0]
            y_out = torch.empty_like(x)
            cur_stream = torch.cuda.current_stream(dev)

            for j in range(8):
                h_sl = slice(2 * j, 2 * j + 2)
                if not is_on_gpu:
                    cur_stream.wait_stream(dma_stream)
                if j < 7:
                    _enqueue_h2d(moe_sub, j + 1)

                wu_pair, wd_pair = moe_sub.tiles[j] if is_on_gpu else gpu_slots[j % 2]
                gate_bf16 = expand_part_sm120(wu_pair, dev)
                down_bf16 = expand_part_sm120(wd_pair, dev)
                if not is_on_gpu:
                    gpu_slot_free_ev[j % 2] = cur_stream.record_event()

                for s0 in range(0, n_rows, chunk_tokens):
                    s1 = min(n_rows, s0 + chunk_tokens)
                    sc = s1 - s0
                    x_c = x[s0:s1, h_sl]
                    ids_c = ids[h_sl, s0:s1, :]
                    prb_c = probs[h_sl, s0:s1, :]

                    e_glob = (
                        ids_c.long() + torch.arange(2, device=dev, dtype=torch.long)[:, None, None] * 256
                    ).reshape(-1)
                    order = torch.argsort(e_glob, stable=True)
                    e_sorted = e_glob.index_select(0, order)
                    counts = torch.bincount(e_sorted.to(torch.int32), minlength=512).to(torch.int32)
                    ends = counts.cumsum(dim=0, dtype=torch.int32)

                    tok_idx = (order // 8) % sc
                    hd_idx = order // (sc * 8)
                    inp_c = x_c.reshape(sc * 2, 512).index_select(0, tok_idx * 2 + hd_idx).contiguous()

                    gu_c = F.grouped_mm(inp_c, gate_bf16.mT, offs=ends)
                    del inp_c
                    g_p = gu_c[:, :2048].float().clamp(max=7.0)
                    u_p = gu_c[:, 2048:].float().clamp(-7.0, 7.0)
                    hid_c = (g_p * torch.sigmoid(1.702 * g_p) * (1.0 + u_p)).to(torch.bfloat16)
                    del gu_c, g_p, u_p

                    z_c = F.grouped_mm(hid_c, down_bf16.mT, offs=ends)
                    del hid_c

                    inv_c = torch.empty_like(order)
                    inv_c.scatter_(0, order, torch.arange(order.numel(), device=dev, dtype=order.dtype))
                    z_unperm = z_c.index_select(0, inv_c).view(2, sc, 8, 512).float()
                    del z_c, inv_c, order
                    comb = (z_unperm * prb_c.float().unsqueeze(-1)).sum(dim=2).transpose(0, 1).to(x.dtype)
                    y_out[s0:s1, h_sl].copy_(comb)
                    del z_unperm, comb

                del gate_bf16, down_bf16

            return y_out

        m.MultiHeadMoE._experts = _single_pro6000_experts if mode == "expand" else _packed_experts


class SingleCardPro6000Pipeline:
    """Drop-in single-GPU `Magi2Pipeline` equivalent supporting `--dram-mode in_memory` and `--dram-mode nvme_64g`."""

    def __init__(
        self,
        config: Magi2Config,
        device: torch.device,
        *,
        dram_mode: str = "auto",
        nvfp4_model_path: Optional[str] = None,
        nvme_cache_dir: Optional[str] = None,
        resident: Optional[int] = None,
    ) -> None:
        self.config = config
        self.ec = config.evaluation_config
        self.device = device
        self.dram_mode = dram_mode
        self.nvfp4_model_path = nvfp4_model_path
        self.nvme_cache_dir = nvme_cache_dir
        self.resident = resident

        avail_gib = _host_mem_available_gib()
        resolved = ("in_memory" if avail_gib >= 260.0 else "nvme_64g") if dram_mode == "auto" else dram_mode
        self.resolved_dram_mode = resolved
        # On a single 96 GiB GPU, Qwen3.5-27B (~54 GiB) and the 40L NVFP4 DiT (~52+ GiB) cannot
        # co-reside in VRAM simultaneously, so always run the clean 3-phase Encode -> Denoise -> Decode
        # lifecycle (while still keeping all offloaded MoE shards pinned in Host RAM in `in_memory` mode).
        self._keep_warm = False
        self._persistent_engine: Optional[SingleCardNVFP4Engine] = None
        self._text_encoder: Optional[JointTextEncoder] = None
        self._vae = None
        self._turbo_vae = None
        self._audio_vae: Optional[AudioVAE] = None

    @torch.no_grad()
    def _encode_one_condition(
        self,
        request: Request,
        text_encoder: JointTextEncoder,
        vae: Any,
        audio_vae: Optional[AudioVAE],
    ) -> tuple[dict[str, Any], int, int]:
        if request.resolution not in SIZES:
            raise ValueError(f"resolution {request.resolution!r} not in {list(SIZES)}")
        if request.aspect_ratio not in ASPECT_RATIOS:
            raise ValueError(f"aspect ratio {request.aspect_ratio!r} not in {list(ASPECT_RATIOS)}")
        if request.fps not in FRAME_RATES:
            raise ValueError(f"fps {request.fps!r} not in {list(FRAME_RATES)}")

        width, height = SIZES[request.resolution][request.aspect_ratio]
        groups = parse_groups(request.reference_groups)
        images, videos, audios, parents = split_groups(groups)

        prompt = request.prompt
        if request.enhance_prompt and not groups:
            prompt = enhance_prompt(prompt, request.image)
            print_rank_0(f"[magi2] prompt enhanced ({len(prompt)} chars)")

        text = text_encoder.encode(prompt, groups).cpu()
        first_frame = None
        if request.image is not None:
            img = resizecrop(load_image(request.image), height, width).resize((width, height), Image.Resampling.LANCZOS)
            pix = (2.0 * torch.from_numpy(np.asarray(img).astype(np.float32) / 255.0).permute(2, 0, 1) - 1.0).to(
                self.device, torch.bfloat16
            )
            first_frame = vae.encode(pix[None, :, None].float())[0].cpu()

        own_track = [p >= 0 and path == videos[p] for path, p in zip(audios, parents)]
        ref_audios = []
        if audios:
            assert audio_vae is not None
            ref_audios = [
                audio_vae.encode(torch.from_numpy(load_reference_audio(path, own_track=own))).cpu()
                for path, own in zip(audios, own_track)
            ]
        ref_images = [vae.encode(_vae_input(prepare_reference_image(p), self.device))[0].cpu() for p in images]
        ref_videos = [vae.encode(_vae_input(prepare_reference_video(p), self.device))[0].cpu() for p in videos]
        return (
            {
                "text": text,
                "audio_parents": parents,
                "first_frame": first_frame,
                "ref_audios": ref_audios,
                "ref_images": ref_images,
                "ref_videos": ref_videos,
            },
            width,
            height,
        )

    @torch.no_grad()
    def _denoise_one(self, engine: SingleCardNVFP4Engine, request: Request, cond: dict[str, Any], width: int, height: int) -> tuple[torch.Tensor, torch.Tensor]:
        dev, ec = self.device, self.ec
        T, A = latent_lengths(request.seconds, request.fps, ec.vae_stride[0])
        grid = (T, height // ec.vae_stride[1], width // ec.vae_stride[2])
        refs = References(
            audios=[t.to(dev) for t in cond["ref_audios"]],
            images=[t.to(dev) for t in cond["ref_images"]],
            videos=[t.to(dev) for t in cond["ref_videos"]],
            audio_parents=cond["audio_parents"],
        )
        seq = Sequence(
            ec.data_proxy_config,
            grid=grid,
            fps=request.fps,
            stride=ec.vae_stride[0],
            audio_len=A,
            text=cond["text"].to(dev),
            refs=refs,
            device=dev,
        )
        print_rank_0(f"[pro6000-1gpu:{engine.dram_mode}] {width}x{height} @ {request.fps:g}fps ({seq.valid} tokens)")
        video, audio = denoise(
            engine.model,
            seq,
            video=sample_noise((1, ec.z_dim, *grid), seed=request.seed, stream="base_video", device=dev)[0],
            audio=sample_noise((1, A, 64), seed=request.seed, stream="base_audio", device=dev)[0],
            first_frame=None if cond["first_frame"] is None else cond["first_frame"].to(dev),
            steps=ec.num_inference_steps,
            video_shift=ec.shift,
            audio_shift=ec.audio_shift,
        )
        del seq
        return video.cpu(), audio.cpu()

    @torch.no_grad()
    def _decode_and_save(
        self,
        video_lat: torch.Tensor,
        audio_lat: torch.Tensor,
        fps: float,
        output_path: Optional[str],
        turbo_vae: Any,
        wan_vae: Any,
        audio_vae: AudioVAE,
    ) -> tuple[np.ndarray, np.ndarray]:
        if self.ec.video_decoder == "turbo":
            vid = turbo_vae.decode(video_lat[None].to(self.device, torch.bfloat16))[0]
        else:
            vid = wan_vae.decode(video_lat[None].to(self.device, torch.float32))[0]
        chunks = []
        for start in range(0, vid.shape[1], _DECODE_CHUNK):
            c = vid[:, start : start + _DECODE_CHUNK].float().mul(0.5).add(0.5).clamp(0, 1).mul(255)
            chunks.append(c.permute(1, 2, 3, 0).to(torch.uint8).cpu())
        tail = tail_frames(fps)
        frames = torch.cat(chunks + [chunks[-1][-1:]] * tail).numpy()
        waveform = audio_vae.decode(audio_lat.to(self.device)).T.float().cpu().numpy()
        if output_path is not None:
            save_video(output_path, frames, fps, waveform, audio_vae.sample_rate)
            print_rank_0(f"[magi2] saved {output_path}")
        return frames, waveform

    def run_batch(self, items: list[tuple[Request, str]]) -> None:
        """Execute a batch of `(Request, output_path)` items cleanly in either `in_memory` or `nvme_64g` mode."""
        if not items:
            return
        if self._keep_warm:
            for req, out_p in items:
                self.run(req, out_p)
            return

        # Ensure NVFP4 checkpoint is resolved/downloaded before AudioVAE looks for audio_latent_stats.safetensors
        resolve_nvfp4_checkpoint_dir(self.ec.model_path, self.nvfp4_model_path, auto_download=True)
        audio_stats = resolve_audio_latent_stats_path(self.ec, self.nvfp4_model_path)

        # Sequential 3-phase lifecycle (keeps peak VRAM <= 80 GiB on 96 GiB PRO 6000 in both `in_memory` & `nvme_64g`):
        mode_tag = self.resolved_dram_mode
        print_rank_0(f"[pro6000-1gpu:{mode_tag}] Phase 1/3: Encoding {len(items)} request(s) with isolated Qwen3.5-27B...")
        te = JointTextEncoder(self.ec.txt_model_path, self.device, offload=False)
        need_media_vae = any(req.image is not None or bool(req.reference_groups) for req, _ in items)
        vae = get_vae2_2(self.ec.vae_model_path, self.device, weight_dtype=torch.float32) if need_media_vae else None
        aud_vae = AudioVAE(self.ec.audio_vae_model_path, audio_stats, self.device) if need_media_vae else None
        encoded: list[tuple[Request, str, dict[str, Any], int, int]] = []
        for req, out_p in items:
            cond, w, h = self._encode_one_condition(req, te, vae, aud_vae)
            encoded.append((req, out_p, cond, w, h))
        del te, vae, aud_vae
        gc.collect()
        torch.cuda.empty_cache()

        print_rank_0(f"[pro6000-1gpu:{mode_tag}] Phase 2/3: Denoising {len(encoded)} request(s) (dram_mode={mode_tag})...")
        engine = SingleCardNVFP4Engine(
            self.config,
            self.device,
            dram_mode=mode_tag,
            nvfp4_model_path=self.nvfp4_model_path,
            nvme_cache_dir=self.nvme_cache_dir,
            resident=self.resident,
        )
        denoised: list[tuple[Request, str, torch.Tensor, torch.Tensor]] = []
        try:
            for req, out_p, cond, w, h in encoded:
                v_lat, a_lat = self._denoise_one(engine, req, cond, w, h)
                denoised.append((req, out_p, v_lat, a_lat))
        finally:
            engine.close()
            del engine, encoded
            gc.collect()
            torch.cuda.empty_cache()

        print_rank_0(f"[pro6000-1gpu:{mode_tag}] Phase 3/3: Decoding {len(denoised)} video/audio clip(s) to MP4...")
        turbo_vae = get_turbo_vaed(self.ec.turbo_vae_model_path, self.device, torch.bfloat16) if self.ec.video_decoder == "turbo" else None
        wan_vae = None if self.ec.video_decoder == "turbo" else get_vae2_2(self.ec.vae_model_path, self.device, weight_dtype=torch.float32)
        aud_dec = AudioVAE(self.ec.audio_vae_model_path, audio_stats, self.device)
        for req, out_p, v_lat, a_lat in denoised:
            self._decode_and_save(v_lat, a_lat, req.fps, out_p, turbo_vae, wan_vae, aud_dec)
        del turbo_vae, wan_vae, aud_dec, denoised
        gc.collect()
        torch.cuda.empty_cache()

    def generate(self, request: Request) -> tuple[np.ndarray, np.ndarray]:
        resolve_nvfp4_checkpoint_dir(self.ec.model_path, self.nvfp4_model_path, auto_download=True)
        audio_stats = resolve_audio_latent_stats_path(self.ec, self.nvfp4_model_path)

        te = JointTextEncoder(self.ec.txt_model_path, self.device, offload=False)
        need_media = request.image is not None or bool(request.reference_groups)
        vae = get_vae2_2(self.ec.vae_model_path, self.device, weight_dtype=torch.float32) if need_media else None
        aud_enc = AudioVAE(self.ec.audio_vae_model_path, audio_stats, self.device) if need_media else None
        cond, w, h = self._encode_one_condition(request, te, vae, aud_enc)
        del te, vae, aud_enc
        gc.collect()
        torch.cuda.empty_cache()

        engine = SingleCardNVFP4Engine(
            self.config,
            self.device,
            dram_mode=self.resolved_dram_mode,
            nvfp4_model_path=self.nvfp4_model_path,
            nvme_cache_dir=self.nvme_cache_dir,
            resident=self.resident,
        )
        try:
            v_lat, a_lat = self._denoise_one(engine, request, cond, w, h)
        finally:
            engine.close()
            del engine, cond
            gc.collect()
            torch.cuda.empty_cache()

        turbo_vae = get_turbo_vaed(self.ec.turbo_vae_model_path, self.device, torch.bfloat16) if self.ec.video_decoder == "turbo" else None
        wan_vae = None if self.ec.video_decoder == "turbo" else get_vae2_2(self.ec.vae_model_path, self.device, weight_dtype=torch.float32)
        aud_dec = AudioVAE(self.ec.audio_vae_model_path, audio_stats, self.device)
        out = self._decode_and_save(v_lat, a_lat, request.fps, None, turbo_vae, wan_vae, aud_dec)
        del turbo_vae, wan_vae, aud_dec
        gc.collect()
        torch.cuda.empty_cache()
        return out

    def run(self, request: Request, output_path: str) -> None:
        if not self._keep_warm:
            self.run_batch([(request, output_path)])
            return
        frames, waveform = self.generate(request)
        assert self._audio_vae is not None
        save_video(output_path, frames, request.fps, waveform, self._audio_vae.sample_rate)
        print_rank_0(f"[magi2] saved {output_path}")
