# Use of this source code is governed by the license in the LICENSE file at the root of this repository.

"""Blackwell SM120 Blackwell SM120 Zero-Sync `MultiHeadMoE` & `GroupedLinear`.

Automatically loaded by :func:`sm120_bf16.install` (`install_override` / `uninstall_override`).

Deliverables:
  1. **SM120 PDL-Fused CUDA MoE Bucketing + Direct Strided `uint4` Gather**:
     - Eliminates 5 per-layer dynamic GPU tensor allocations (`totals`, `offsets`, `bases`,
       `gathered`, `inv`) and eliminates the `zero_` (`cudaMemsetAsync`) kernel launch per MoE
       layer via persistent per-device workspace buffers with in-flight `block_hist` zero-reset.
     - Fuses `_scan_hist_cols_kernel` + `_finalize_bases_kernel` into a 1-CTA warp-shuffle CUDA
       kernel (`~2 us`) overlapped via SM120 `griddepcontrol` (PDL) with `moe_bucket_gather_sm120`.
     - `moe_bucket_gather_sm120` ranks tokens deterministically via 1-cycle SMEM `int4` broadcast
       (ZERO global/shared atomics!) and gathers `uint4` (128-bit) rows directly from strided
       `x [S, lH, D]` without materializing `x.transpose(0, 1).contiguous()`.
  2. **SM120 `uint4` Clamped `swiglu7_bf16_sm120` (Zero-Alloc In-Place `gate_up[:, :F]`) +
     Deterministic FP32 `moe_combine_fp32_sm120`**:
     - Grid-stride `uint4` streaming `swiglu7` writes directly in-place into `gate_up[:, :F]`
       when `F.grouped_mm` supports strided `lda = 2*F` (saving 2.15 GiB VRAM & write-allocate
       bandwidth at `S = 32k`), with automatic workspace buffer fallback otherwise.
     - `moe_combine_fp32_sm120` prefetches `inv` & `probs` (`int4`/`float4`) behind `grouped_mm`
       tail wave via PDL and reduces in fixed `0..K-1` order in FP32 (`ZERO atomicAdd`,
       `self_rel_l2 == 0.0`).
  3. **Single-Launch `F.grouped_mm` Multi-Modality `GroupedLinear`**:
     - Replaces 3 sequential per-modality `torch.mm` launches + CPU `split(sizes)` loops on every
       BF16 `num_modality == 3` `GroupedLinear` (`mm_layers` + every `MoELayer`'s
       `modality_gate_up_proj` and `modality_down_proj`) with 1 single Blackwell SM120
       `F.grouped_mm` Tensor Core launch using cached `int32` cumulative `offs` (while keeping
       FP32 `linear_g` and `HyperConnection.proj` in exact FP32).
"""

from __future__ import annotations

from collections import OrderedDict
import fcntl
import hashlib
import importlib.util
import os
from pathlib import Path
from typing import Any, Optional

import torch
import torch.nn.functional as F
from torch.nn.functional import grouped_mm
import triton
import triton.language as tl

BLOCK_S = 128
CHUNK_S = 32768  # 32K-token MoE chunking (256 * BLOCK_S) -> locks MoE transient VRAM <= 2.50 GiB up to L=230k+
MAX_HIGH_SEQ_M_TOK = 262144  # 262,144 * 4096 BF16 = 2.00 GiB gu + 0.25 GiB inputs + 0.25 GiB out = 2.50 GiB <= 2.6 GiB
KERNEL_CU_PATH = Path(__file__).resolve().parent / "kernels" / "sm120_moe_grouped.cu"

_SM120_EXT: Any = None
_SM120_EXT_TRIED: bool = False

# Per-device capability flags populated once by micro-probe
_DEVICE_CAPS: dict[int, dict[str, bool]] = {}

# Per-device cached int32 cumulative `offs` tensors for Multi-Modality `GroupedLinear`
_GROUPED_OFFS_CACHE: "OrderedDict[tuple[int, ...], torch.Tensor]" = OrderedDict()


# ---------------------------------------------------------------------------
# 1. Lock-Protected Multi-Rank `torchrun` SM120 CUDA C++ JIT Extension Loader
# ---------------------------------------------------------------------------


def _discover_nvidia_include_dirs() -> list[str]:
    inc_dirs: list[str] = []
    seen: set[str] = set()
    for base in (Path(torch.__file__).resolve().parent.parent,):
        nvidia_dir = base / "nvidia"
        if nvidia_dir.is_dir():
            for inc in sorted(nvidia_dir.glob("*/include")):
                s = str(inc)
                if inc.is_dir() and s not in seen:
                    seen.add(s)
                    inc_dirs.append(s)
    for part in os.environ.get("CPATH", "").split(":"):
        part = part.strip()
        if part and os.path.isdir(part) and part not in seen:
            seen.add(part)
            inc_dirs.append(part)
    return inc_dirs


def get_sm120_moe_ext() -> Any:
    """Compile or load `sm120_moe_grouped.cu` safely across 8 concurrent `torchrun` ranks."""
    global _SM120_EXT, _SM120_EXT_TRIED
    if _SM120_EXT_TRIED:
        return _SM120_EXT
    _SM120_EXT_TRIED = True

    if os.environ.get("MAGI2_SM120_MOE_EXT", "1") == "0":
        return None
    if not torch.cuda.is_available() or not KERNEL_CU_PATH.is_file():
        return None

    try:
        from torch.utils import cpp_extension

        cu_bytes = KERNEL_CU_PATH.read_bytes()
        cu_hash = hashlib.sha1(cu_bytes).hexdigest()[:10]
        major, minor = torch.cuda.get_device_capability()
        ext_name = f"rba_sm120_moe_grouped_{major}{minor}_{cu_hash}"

        ext_root = Path(os.environ.get("TORCH_EXTENSIONS_DIR", "/tmp/torch_extensions_sm120"))
        build_dir = ext_root / ext_name
        build_dir.mkdir(parents=True, exist_ok=True)
        lock_path = ext_root / f"{ext_name}.lock"
        inc_dirs = _discover_nvidia_include_dirs()

        base_cuda_flags = [
            "-O3",
            "-std=c++20",
            "-U__CUDA_NO_HALF_OPERATORS__",
            "-U__CUDA_NO_HALF_CONVERSIONS__",
            "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
        ]
        flag_attempts = []
        if (major, minor) == (12, 0):
            flag_attempts.append(base_cuda_flags + ["-gencode=arch=compute_120a,code=sm_120a"])
        flag_attempts.append(base_cuda_flags)

        with open(lock_path, "w", encoding="utf-8") as lf:
            fcntl.flock(lf, fcntl.LOCK_EX)
            try:
                # Fast path for ranks 1..7 (or warm daemon): load pre-built .so directly!
                so_files = sorted(build_dir.glob(f"{ext_name}*.so"))
                if so_files:
                    try:
                        spec = importlib.util.spec_from_file_location(ext_name, str(so_files[0]))
                        if spec is not None and spec.loader is not None:
                            mod = importlib.util.module_from_spec(spec)
                            spec.loader.exec_module(mod)
                            _SM120_EXT = mod
                            return _SM120_EXT
                    except Exception:
                        pass

                prev_arch = os.environ.get("TORCH_CUDA_ARCH_LIST")
                if not prev_arch:
                    os.environ["TORCH_CUDA_ARCH_LIST"] = f"{major}.{minor}"
                try:
                    for cuda_flags in flag_attempts:
                        try:
                            _SM120_EXT = cpp_extension.load(
                                name=ext_name,
                                sources=[str(KERNEL_CU_PATH)],
                                build_directory=str(build_dir),
                                extra_cflags=["-O3", "-std=c++20"],
                                extra_cuda_cflags=cuda_flags,
                                extra_include_paths=inc_dirs,
                                verbose=False,
                            )
                            break
                        except Exception:
                            continue
                finally:
                    if prev_arch is None:
                        os.environ.pop("TORCH_CUDA_ARCH_LIST", None)
                    else:
                        os.environ["TORCH_CUDA_ARCH_LIST"] = prev_arch
            finally:
                fcntl.flock(lf, fcntl.LOCK_UN)
    except Exception:
        _SM120_EXT = None

    return _SM120_EXT


def _get_device_caps(device: torch.device) -> dict[str, bool]:
    """Run a 1-time `< 0.5 ms` numerical & capability self-test on `device`."""
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    caps = _DEVICE_CAPS.get(dev_idx)
    if caps is not None:
        return caps

    caps = {
        "cuda_moe_ok": False,
        "cuda_swiglu_ok": False,
        "grouped_linear_mm_ok": False,
        "strided_grouped_mm_ok": False,
        "pdl_ok": os.environ.get("MAGI2_MOE_PDL", "1") != "0",
        "pdl_cg_ok": False,
    }

    if torch.cuda.is_current_stream_capturing():
        # Never run dynamic probe allocations while capturing a CUDA Graph
        ext = get_sm120_moe_ext()
        caps["cuda_moe_ok"] = ext is not None
        caps["cuda_swiglu_ok"] = ext is not None
        caps["grouped_linear_mm_ok"] = True
        return caps

    g = torch.Generator(device="cpu").manual_seed(20261230)

    # 1. Probe Multi-Modality `F.grouped_mm` parity vs exact per-modality `torch.mm`
    try:
        xm = torch.randn((32, 64), generator=g, dtype=torch.float32).to(device=device, dtype=torch.bfloat16)
        wm = torch.randn((3, 48, 64), generator=g, dtype=torch.float32).to(device=device, dtype=torch.bfloat16)
        ok_all = True
        for szs in ((11, 7, 14), (13, 0, 19)):
            offs = torch.tensor([szs[0], szs[0] + szs[1], 32], dtype=torch.int32, device=device)
            y_gmm = grouped_mm(xm, wm.mT, offs=offs)
            y_ref = torch.empty((32, 48), device=device, dtype=torch.bfloat16)
            st = 0
            for mi, s_len in enumerate(szs):
                if s_len > 0:
                    torch.mm(xm[st : st + s_len], wm[mi].t(), out=y_ref[st : st + s_len])
                    st += s_len
            cos = F.cosine_similarity(y_gmm.float().flatten(), y_ref.float().flatten(), dim=0).item()
            rel = ((y_gmm.float() - y_ref.float()).norm() / y_ref.float().norm().clamp(min=1e-12)).item()
            if not (cos >= 0.99999 and rel <= 1e-4):
                ok_all = False
                break
        caps["grouped_linear_mm_ok"] = ok_all
    except Exception:
        caps["grouped_linear_mm_ok"] = False

    # 2. Probe whether `F.grouped_mm` natively accepts strided `gate_up[:, :F]` (`lda = 2*F`)
    try:
        gu_t = torch.randn((32, 128), generator=g, dtype=torch.float32).to(device=device, dtype=torch.bfloat16)
        wd_t = torch.randn((2, 64, 64), generator=g, dtype=torch.float32).to(device=device, dtype=torch.bfloat16)
        offs2 = torch.tensor([13, 32], dtype=torch.int32, device=device)
        h_strided = gu_t[:, :64]
        h_contig = h_strided.contiguous()
        o_strided = grouped_mm(h_strided, wd_t.mT, offs=offs2)
        o_contig = grouped_mm(h_contig, wd_t.mT, offs=offs2)
        caps["strided_grouped_mm_ok"] = bool(torch.equal(o_strided, o_contig))
    except Exception:
        caps["strided_grouped_mm_ok"] = False

    # 3. Probe SM120 CUDA C++ kernels (`swiglu7_bf16_sm120`, `moe_bucket_gather_sm120`, `moe_combine_fp32_sm120`)
    ext = get_sm120_moe_ext()
    if ext is not None:
        try:
            xs = torch.randn((19, 512), generator=g, dtype=torch.float32).to(device=device, dtype=torch.bfloat16)
            ys = torch.empty((19, 256), device=device, dtype=torch.bfloat16)
            ext.swiglu7_bf16_sm120(xs, ys, caps["pdl_ok"])
            gs, us = xs[:, :256].float().clamp(max=7.0), xs[:, 256:].float().clamp(-7.0, 7.0)
            y_sref = (gs * torch.sigmoid(1.702 * gs) * (us + 1.0)).bfloat16()
            rel_s = ((ys.float() - y_sref.float()).norm() / y_sref.float().norm().clamp(min=1e-12)).item()

            # Also verify in-place strided `xs[:, :256]`
            xs_ip = xs.clone()
            ext.swiglu7_bf16_sm120(xs_ip, xs_ip[:, :256], caps["pdl_ok"])
            ip_exact = bool(torch.equal(xs_ip[:, :256], ys))
            caps["cuda_swiglu_ok"] = (rel_s <= 1e-3) and ip_exact
            if caps["cuda_swiglu_ok"] and caps["pdl_ok"]:
                try:
                    probe_s = torch.cuda.Stream(device=device)
                    probe_s.wait_stream(torch.cuda.current_stream(device))
                    probe_g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(probe_g, stream=probe_s, capture_error_mode="thread_local"):
                        ext.swiglu7_bf16_sm120(xs, ys, True)
                    probe_s.synchronize()
                    del probe_g, probe_s
                    caps["pdl_cg_ok"] = True
                except Exception:
                    caps["pdl_cg_ok"] = False
        except Exception:
            caps["cuda_swiglu_ok"] = False

        try:
            S_t, lH_t, E_t, K_t, D_t = 37, 2, 16, 8, 512
            NB_t = (S_t + BLOCK_S - 1) // BLOCK_S
            xt = torch.randn((S_t, lH_t, D_t), generator=g, dtype=torch.float32).to(device=device, dtype=torch.bfloat16)
            id_t = torch.randint(0, E_t, (lH_t, S_t, K_t), generator=g, dtype=torch.int64).to(
                device=device, dtype=torch.int32
            )
            pr_t = torch.rand((lH_t, S_t, K_t), generator=g, dtype=torch.float32).to(device=device)
            bh_t = torch.empty((lH_t, NB_t, E_t), device=device, dtype=torch.int32)
            off_t = torch.empty((lH_t * E_t,), device=device, dtype=torch.int32)
            bas_t = torch.empty((lH_t * E_t,), device=device, dtype=torch.int32)
            gat_t = torch.empty((lH_t * S_t * K_t, D_t), device=device, dtype=torch.bfloat16)
            inv_t = torch.empty((lH_t, S_t, K_t), device=device, dtype=torch.int32)

            ext.moe_bucket_gather_sm120(
                xt, id_t, bh_t, off_t, bas_t, gat_t, inv_t,
                0, lH_t, E_t, K_t, True, True, caps["pdl_ok"],
            )
            # Check `bh_t` was cleanly reset to 0 and every gathered row matches `xt[t, h]`!
            bh_zero = int(bh_t.abs().max().item()) == 0
            y1 = torch.empty_like(xt)
            y2 = torch.empty_like(xt)
            ext.moe_combine_fp32_sm120(gat_t, inv_t, pr_t, y1, 0, lH_t, K_t, caps["pdl_ok"])
            ext.moe_combine_fp32_sm120(gat_t, inv_t, pr_t, y2, 0, lH_t, K_t, caps["pdl_ok"])
            det_ok = bool(torch.equal(y1, y2))
            # Exact reference: gat_t[inv_t[h, t, k]] == xt[t, h], so weighted sum == xt * sum_k(pr_t)
            w_sum = pr_t.sum(dim=-1).transpose(0, 1).unsqueeze(-1)
            y_mref = (xt.float() * w_sum).bfloat16()
            rel_m = ((y1.float() - y_mref.float()).norm() / y_mref.float().norm().clamp(min=1e-12)).item()
            # Also verify zero-copy strided token-chunk slicing (`ids[:, s0:s1]`, `probs[:, s0:s1]`, `bh[:, b0:b1]`)
            S_c = 149
            NB_c = (S_c + BLOCK_S - 1) // BLOCK_S
            xc = torch.randn((S_c, lH_t, D_t), generator=g, dtype=torch.float32).to(device=device, dtype=torch.bfloat16)
            idc = torch.randint(0, E_t, (lH_t, S_c, K_t), generator=g, dtype=torch.int64).to(
                device=device, dtype=torch.int32
            )
            prc = torch.rand((lH_t, S_c, K_t), generator=g, dtype=torch.float32).to(device=device)
            bhc = torch.empty((lH_t, NB_c, E_t), device=device, dtype=torch.int32)
            ext.moe_build_block_hist_sm120(idc, bhc, S_c, K_t, E_t)
            yc = torch.empty_like(xc)
            for b_i, s0 in enumerate((0, 128)):
                s1 = min(s0 + 128, S_c)
                sl = s1 - s0
                gat_c = torch.empty((S_c * K_t, D_t), device=device, dtype=torch.bfloat16)
                inv_c = torch.empty((1, sl, K_t), device=device, dtype=torch.int32)
                for h_i in range(lH_t):
                    ext.moe_bucket_gather_sm120(
                        xc[s0:s1], idc[:, s0:s1], bhc[:, b_i : b_i + 1],
                        off_t[:E_t], bas_t[:E_t], gat_c[: sl * K_t], inv_c,
                        h_i, 1, E_t, K_t, False, True, caps["pdl_ok"],
                    )
                    ext.moe_combine_fp32_sm120(
                        gat_c[: sl * K_t], inv_c, prc[:, s0:s1], yc[s0:s1],
                        h_i, 1, K_t, caps["pdl_ok"],
                    )
            bhc_zero = int(bhc.abs().max().item()) == 0
            wc_sum = prc.sum(dim=-1).transpose(0, 1).unsqueeze(-1)
            yc_ref = (xc.float() * wc_sum).bfloat16()
            rel_c = ((yc.float() - yc_ref.float()).norm() / yc_ref.float().norm().clamp(min=1e-12)).item()

            caps["cuda_moe_ok"] = bh_zero and det_ok and (rel_m <= 1e-4) and bhc_zero and (rel_c <= 1e-4)
        except Exception:
            caps["cuda_moe_ok"] = False

    _DEVICE_CAPS[dev_idx] = caps
    return caps


# ---------------------------------------------------------------------------
# 2. Persistent Per-Device MoE Workspace Cache (Eliminates 5+ Allocator Calls/Layer)
# ---------------------------------------------------------------------------


class _MoEWorkspace:
    """Grow-only reusable GPU workspace per device for zero-allocation MoE routing & bucketing."""

    def __init__(self, device: torch.device) -> None:
        self.device = device
        self.probs_buf: Optional[torch.Tensor] = None
        self.ids_buf: Optional[torch.Tensor] = None
        self.block_hist_buf: Optional[torch.Tensor] = None
        self.block_hist_clean: bool = False
        self.block_hist_dirty_numel: int = 0

        self.meta_i32_buf: Optional[torch.Tensor] = None
        self.inv_buf: Optional[torch.Tensor] = None
        self.gathered_buf: Optional[torch.Tensor] = None
        self.hidden_buf: Optional[torch.Tensor] = None

    def get_route_buffers(
        self, lH: int, S: int, K: int, NB: int, E: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        n_pi = lH * S * K
        if self.probs_buf is None or self.probs_buf.numel() < n_pi:
            self.probs_buf = torch.empty((n_pi,), device=self.device, dtype=torch.float32)
        if self.ids_buf is None or self.ids_buf.numel() < n_pi:
            self.ids_buf = torch.empty((n_pi,), device=self.device, dtype=torch.int32)

        n_bh = lH * NB * E
        if self.block_hist_buf is None or self.block_hist_buf.numel() < n_bh:
            self.block_hist_buf = torch.zeros((n_bh,), device=self.device, dtype=torch.int32)
            self.block_hist_clean = True
            self.block_hist_dirty_numel = 0
        elif not self.block_hist_clean:
            z_len = max(n_bh, self.block_hist_dirty_numel)
            self.block_hist_buf[:z_len].zero_()
            self.block_hist_clean = True
            self.block_hist_dirty_numel = 0

        # Router kernel is about to atomically increment `[0 : n_bh]`
        self.block_hist_clean = False
        self.block_hist_dirty_numel = n_bh

        probs = self.probs_buf[:n_pi].view(lH, S, K)
        ids = self.ids_buf[:n_pi].view(lH, S, K)
        block_hist = self.block_hist_buf[:n_bh].view(lH, NB, E)
        return probs, ids, block_hist

    def get_block_hist_uninit(self, lH: int, NB: int, E: int) -> torch.Tensor:
        """Return `[lH, NB, E]` buffer without zeroing (for `moe_build_block_hist_sm120` overwrite)."""
        n_bh = lH * NB * E
        if self.block_hist_buf is None or self.block_hist_buf.numel() < n_bh:
            self.block_hist_buf = torch.zeros((n_bh,), device=self.device, dtype=torch.int32)
            self.block_hist_clean = True
            self.block_hist_dirty_numel = 0
        self.block_hist_clean = False
        self.block_hist_dirty_numel = max(self.block_hist_dirty_numel, n_bh)
        return self.block_hist_buf[:n_bh].view(lH, NB, E)

    def mark_block_hist_reset_complete(self) -> None:
        self.block_hist_clean = True
        self.block_hist_dirty_numel = 0

    def get_expert_buffers(
        self,
        G_TOTAL: int,
        n_heads: int,
        S: int,
        K: int,
        D: int,
        F_dim: int,
        need_hidden: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        meta_need = 3 * G_TOTAL
        if self.meta_i32_buf is None or self.meta_i32_buf.numel() < meta_need:
            self.meta_i32_buf = torch.empty((meta_need,), device=self.device, dtype=torch.int32)
        totals = self.meta_i32_buf[0:G_TOTAL]
        offsets = self.meta_i32_buf[G_TOTAL : 2 * G_TOTAL]
        bases = self.meta_i32_buf[2 * G_TOTAL : 3 * G_TOTAL]

        M_tok = n_heads * S * K
        if self.inv_buf is None or self.inv_buf.numel() < M_tok:
            self.inv_buf = torch.empty((M_tok,), device=self.device, dtype=torch.int32)
        inv = self.inv_buf[:M_tok].view(n_heads, S, K)

        n_gat = M_tok * D
        if self.gathered_buf is None or self.gathered_buf.numel() < n_gat:
            self.gathered_buf = torch.empty((n_gat,), device=self.device, dtype=torch.bfloat16)
        gathered = self.gathered_buf[:n_gat].view(M_tok, D)

        hidden: Optional[torch.Tensor] = None
        if need_hidden:
            n_hid = M_tok * F_dim
            if self.hidden_buf is None or self.hidden_buf.numel() < n_hid:
                self.hidden_buf = torch.empty((n_hid,), device=self.device, dtype=torch.bfloat16)
            hidden = self.hidden_buf[:n_hid].view(M_tok, F_dim)

        return totals, offsets, bases, gathered, inv, hidden


_MOE_WORKSPACES: dict[int, _MoEWorkspace] = {}


def _get_moe_workspace(device: torch.device) -> _MoEWorkspace:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    ws = _MOE_WORKSPACES.get(idx)
    if ws is None:
        ws = _MoEWorkspace(device)
        _MOE_WORKSPACES[idx] = ws
    return ws


def clear_sm120_moe_caches() -> None:
    """Release cached workspace & offset buffers (called on `uninstall_override`)."""
    _MOE_WORKSPACES.clear()
    _GROUPED_OFFS_CACHE.clear()


# ---------------------------------------------------------------------------
# 3. Triton Fallback Kernels (Direct Strided Gather Without `.transpose(0,1).contiguous()`)
# ---------------------------------------------------------------------------


@triton.jit
def _triton_build_block_hist_kernel(
    Ids,
    BlockHist,
    S,
    NB,
    E: tl.constexpr,
    K: tl.constexpr,
    BLOCK_S: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1).to(tl.int64)
    s64 = S.to(tl.int64)
    nb64 = NB.to(tl.int64)
    t_offs = b * BLOCK_S + tl.arange(0, BLOCK_S).to(tl.int64)
    t_ok = t_offs < s64
    k_offs = tl.arange(0, K).to(tl.int64)
    ptrs = Ids + (h * s64 + t_offs[:, None]) * K + k_offs[None, :]
    e_ids = tl.load(ptrs, mask=t_ok[:, None], other=0).to(tl.int64)
    flat_e = tl.reshape(e_ids, (BLOCK_S * K,))
    flat_m = tl.reshape(t_ok[:, None] & (k_offs[None, :] < K), (BLOCK_S * K,))
    ones = tl.full((BLOCK_S * K,), 1, dtype=tl.int32)
    tl.atomic_add(BlockHist + (h * nb64 + b) * E + flat_e, ones, mask=flat_m)


@triton.jit
def _triton_direct_strided_gather_kernel(
    X,
    Order,
    Gathered,
    M_tok,
    S,
    stride_xs,
    stride_xh,
    K: tl.constexpr,
    D: tl.constexpr,
):
    """Gather directly from strided `X [S, lH, D]` without `X.transpose(0, 1).contiguous()` (full int64)!"""
    dst = tl.program_id(0).to(tl.int64)
    if dst >= M_tok.to(tl.int64):
        return
    s64 = S.to(tl.int64)
    sxs64 = stride_xs.to(tl.int64)
    sxh64 = stride_xh.to(tl.int64)
    src_flat = tl.load(Order + dst).to(tl.int64)
    hs_idx = src_flat // K
    h_idx = hs_idx // s64
    s_idx = hs_idx - h_idx * s64
    d_offs = tl.arange(0, D).to(tl.int64)
    val = tl.load(X + s_idx * sxs64 + h_idx * sxh64 + d_offs)
    tl.store(Gathered + dst * D + d_offs, val)


# ---------------------------------------------------------------------------
# 4. Fast Vectorized Clamped SwiGLU7 & Single-Launch Multi-Modality `GroupedLinear`
# ---------------------------------------------------------------------------


def _make_fast_swiglu7(orig_fast_swiglu7):
    def fast_swiglu7_sm120(x: torch.Tensor) -> torch.Tensor:
        if (
            x.is_cuda
            and x.dtype == torch.bfloat16
            and x.ndim == 2
            and x.stride(1) == 1
            and (x.shape[1] & 1) == 0
        ):
            M, N2 = x.shape
            N = N2 >> 1
            if M == 0:
                return torch.empty((0, N), device=x.device, dtype=torch.bfloat16)
            caps = _get_device_caps(x.device)
            if caps["cuda_swiglu_ok"]:
                ext = get_sm120_moe_ext()
                y = torch.empty((M, N), device=x.device, dtype=torch.bfloat16)
                allow_pdl = caps["pdl_ok"] and (
                    caps.get("pdl_cg_ok", False) or not torch.cuda.is_current_stream_capturing()
                )
                return ext.swiglu7_bf16_sm120(x, y, allow_pdl)
        return orig_fast_swiglu7(x)

    return fast_swiglu7_sm120


def _get_cached_grouped_offs(sizes: list[int], device: torch.device) -> torch.Tensor:
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    capturing = torch.cuda.is_current_stream_capturing()
    if len(sizes) == 3:
        s0, s1, s2 = int(sizes[0]), int(sizes[1]), int(sizes[2])
        key = (dev_idx, s0, s1, s2)
        offs = _GROUPED_OFFS_CACHE.get(key)
        if offs is not None:
            if not capturing:
                _GROUPED_OFFS_CACHE.move_to_end(key)
            return offs
        offs = torch.tensor([s0, s0 + s1, s0 + s1 + s2], dtype=torch.int32, device=device)
    else:
        cum: list[int] = []
        acc = 0
        for sz in sizes:
            acc += int(sz)
            cum.append(acc)
        key = (dev_idx, *cum)
        offs = _GROUPED_OFFS_CACHE.get(key)
        if offs is not None:
            if not capturing:
                _GROUPED_OFFS_CACHE.move_to_end(key)
            return offs
        offs = torch.tensor(cum, dtype=torch.int32, device=device)

    if not capturing:
        _GROUPED_OFFS_CACHE[key] = offs
        while len(_GROUPED_OFFS_CACHE) > 32:
            _GROUPED_OFFS_CACHE.popitem(last=False)
    return offs


def _make_fast_grouped_linear_forward(orig_gl_fwd):
    def fast_grouped_linear_forward(self, x: torch.Tensor, sizes: Optional[list[int]] = None) -> torch.Tensor:
        if getattr(self, "weight", None) is None:
            return orig_gl_fwd(self, x, sizes)
        if self.num_modality == 1:
            return F.linear(x, self.weight)

        # Keep FP32 projections (`Attention.linear_g`, fallback `HyperConnection.proj`) in exact FP32!
        if (
            sizes is None
            or not x.is_cuda
            or x.ndim != 2
            or x.dtype != torch.bfloat16
            or self.weight.dtype != torch.bfloat16
            or len(sizes) != self.num_modality
            or (self.in_features & 7) != 0
            or (self.out_features & 7) != 0
        ):
            return orig_gl_fwd(self, x, sizes)

        rows = x.shape[0]
        if rows == 0:
            return x.new_empty((0, self.out_features))

        # Fast 3-modality active-count check (zero GPU sync; `sizes` is already a Python list[int]!)
        if self.num_modality == 3:
            s0, s1, s2 = int(sizes[0]), int(sizes[1]), int(sizes[2])
            if s0 + s1 + s2 != rows:
                return orig_gl_fwd(self, x, sizes)
            nnz = (s0 > 0) + (s1 > 0) + (s2 > 0)
            if nnz == 1:
                only_idx = 0 if s0 > 0 else (1 if s1 > 0 else 2)
                w3 = self.weight.view(3, self.out_features, self.in_features)
                return F.linear(x, w3[only_idx])
        else:
            tot = 0
            nnz = 0
            only_idx = 0
            for idx_i, sz in enumerate(sizes):
                isz = int(sz)
                tot += isz
                if isz > 0:
                    nnz += 1
                    only_idx = idx_i
            if tot != rows:
                return orig_gl_fwd(self, x, sizes)
            if nnz == 1:
                w_nd = self.weight.view(self.num_modality, self.out_features, self.in_features)
                return F.linear(x, w_nd[only_idx])

        caps = _get_device_caps(x.device)
        if not caps["grouped_linear_mm_ok"]:
            return orig_gl_fwd(self, x, sizes)

        x_c = x if x.is_contiguous() else x.contiguous()
        offs = _get_cached_grouped_offs(sizes, x.device)
        w3_t = self.weight.view(self.num_modality, self.out_features, self.in_features).mT
        return grouped_mm(x_c, w3_t, offs=offs)

    return fast_grouped_linear_forward


# ---------------------------------------------------------------------------
# 5. Zero-Sync SM120 `MultiHeadMoE._route` & `MultiHeadMoE._experts`
# ---------------------------------------------------------------------------


def _make_sm120_moe_methods(bf16_mod, orig_moe_route, orig_moe_experts):
    def fast_sm120_moe_route(self, x: torch.Tensor):
        S, lH, D = x.shape
        E, K = self.num_experts, self.top_k
        if (
            not x.is_cuda
            or x.dtype != torch.bfloat16
            or E != 256
            or D != 512
            or K not in (2, 4, 8)
            or S == 0
            or self.head_start + lH > self.num_heads
        ):
            self._rba_block_hist = None
            self._rba_ws_hist_owned = False
            return orig_moe_route(self, x)

        NB = triton.cdiv(S, BLOCK_S)
        is_capturing = torch.cuda.is_current_stream_capturing()
        is_quant = getattr(self, "_quant_mode", "bf16") != "bf16"

        if not is_capturing and not is_quant:
            ws = _get_moe_workspace(x.device)
            probs, ids, block_hist = ws.get_route_buffers(lH, S, K, NB, E)
            self._rba_ws_hist_owned = True
        else:
            probs = torch.empty((lH, S, K), device=x.device, dtype=torch.float32)
            ids = torch.empty((lH, S, K), device=x.device, dtype=torch.int32)
            block_hist = torch.zeros((lH, NB, E), device=x.device, dtype=torch.int32)
            self._rba_ws_hist_owned = False

        if torch.cuda.get_device_capability(x.device)[0] >= 12 and hasattr(bf16_mod, "sm120_route_fp32_bmm_topk_hist"):
            bf16_mod.sm120_route_fp32_bmm_topk_hist(self, x, probs, ids, block_hist, BLOCK_S=BLOCK_S)
            self._rba_block_hist = block_hist
            return probs, ids

        w0_t, w1_t, w2_t, bias = bf16_mod._get_router_3slice_weights(self)
        BM = 32
        bf16_mod._route_3slice_top8_hist_kernel[(triton.cdiv(S, BM), lH)](
            x,
            w0_t,
            w1_t,
            w2_t,
            bias,
            probs,
            ids,
            block_hist,
            S,
            NB,
            x.stride(0),
            x.stride(1),
            self.route_scale,
            D=512,
            E=256,
            E_PAD=256,
            K=K,
            K_PAD=K,
            BM=BM,
            BK=64,
            BLOCK_S=BLOCK_S,
            num_warps=8,
            num_stages=1,
        )
        self._rba_block_hist = block_hist
        return probs, ids

    def _run_sm120_cuda_chunk(
        moe_self,
        ext,
        caps: dict[str, bool],
        x: torch.Tensor,
        probs_c: torch.Tensor,
        ids_c: torch.Tensor,
        block_hist: torch.Tensor,
        h_base: int,
        n_heads: int,
        y: torch.Tensor,
        build_hist: bool,
        reset_hist: bool,
        is_capturing: bool,
    ) -> None:
        S, _, D = x.shape
        E, K, F_dim = moe_self.num_experts, moe_self.top_k, moe_self.d_expert
        G_TOTAL = n_heads * E
        M_tok = n_heads * S * K
        use_inplace_swiglu = caps["strided_grouped_mm_ok"] and caps["cuda_swiglu_ok"]
        pdl_ok = caps["pdl_ok"]

        if not is_capturing:
            ws = _get_moe_workspace(x.device)
            _, offsets, bases, gathered, inv, hidden_buf = ws.get_expert_buffers(
                G_TOTAL, n_heads, S, K, D, F_dim, need_hidden=not use_inplace_swiglu
            )
        else:
            offsets = torch.empty((G_TOTAL,), device=x.device, dtype=torch.int32)
            bases = torch.empty((G_TOTAL,), device=x.device, dtype=torch.int32)
            gathered = torch.empty((M_tok, D), device=x.device, dtype=torch.bfloat16)
            inv = torch.empty((n_heads, S, K), device=x.device, dtype=torch.int32)
            hidden_buf = (
                None
                if use_inplace_swiglu
                else torch.empty((M_tok, F_dim), device=x.device, dtype=torch.bfloat16)
            )

        ext.moe_bucket_gather_sm120(
            x,
            ids_c,
            block_hist,
            offsets,
            bases,
            gathered,
            inv,
            h_base,
            n_heads,
            E,
            K,
            build_hist,
            reset_hist,
            pdl_ok,
        )

        e_slice = slice(h_base * E, (h_base + n_heads) * E)
        gate_up = grouped_mm(gathered, moe_self.W_gate_up[e_slice].mT, offs=offsets)

        if use_inplace_swiglu:
            hidden = gate_up[:, :F_dim]
            ext.swiglu7_bf16_sm120(gate_up, hidden, pdl_ok)
            out = grouped_mm(hidden, moe_self.W_down[e_slice].mT, offs=offsets)
            del hidden, gate_up
        elif caps["cuda_swiglu_ok"]:
            assert hidden_buf is not None
            ext.swiglu7_bf16_sm120(gate_up, hidden_buf, pdl_ok)
            del gate_up
            out = grouped_mm(hidden_buf, moe_self.W_down[e_slice].mT, offs=offsets)
        else:
            hidden = bf16_mod.fast_swiglu7_bf16(gate_up)
            del gate_up
            out = grouped_mm(hidden, moe_self.W_down[e_slice].mT, offs=offsets)
            del hidden

        ext.moe_combine_fp32_sm120(out, inv, probs_c, y, h_base, n_heads, K, pdl_ok)
        del out

    def _run_triton_ws_chunk(
        moe_self,
        x: torch.Tensor,
        probs_c: torch.Tensor,
        ids_c: torch.Tensor,
        block_hist: torch.Tensor,
        h_base: int,
        n_heads: int,
        y: torch.Tensor,
        is_capturing: bool,
    ) -> None:
        S, _, D = x.shape
        E, K, F_dim = moe_self.num_experts, moe_self.top_k, moe_self.d_expert
        NB = block_hist.shape[1]
        G_TOTAL = n_heads * E

        if not is_capturing:
            ws = _get_moe_workspace(x.device)
            totals, offsets, bases, gathered, inv, _ = ws.get_expert_buffers(
                G_TOTAL, n_heads, S, K, D, F_dim, need_hidden=False
            )
        else:
            totals = torch.empty((G_TOTAL,), device=x.device, dtype=torch.int32)
            offsets = torch.empty((G_TOTAL,), device=x.device, dtype=torch.int32)
            bases = torch.empty((G_TOTAL,), device=x.device, dtype=torch.int32)
            gathered = torch.empty((n_heads * S * K, D), device=x.device, dtype=torch.bfloat16)
            inv = torch.empty((n_heads, S, K), device=x.device, dtype=torch.int32)

        BG = 32
        bf16_mod._scan_hist_cols_kernel[(triton.cdiv(G_TOTAL, BG),)](
            block_hist[h_base : h_base + n_heads], totals, NB, G_TOTAL=G_TOTAL, BG=BG, num_warps=4
        )
        bf16_mod._finalize_bases_kernel[(1,)](
            totals, offsets, bases, G_TOTAL=G_TOTAL, NP2=triton.next_power_of_2(G_TOTAL), num_warps=4
        )
        bf16_mod._scatter_gather_moe_kernel[(NB, n_heads)](
            x,
            ids_c,
            block_hist,
            bases,
            gathered,
            inv,
            S,
            NB,
            x.stride(0),
            x.stride(1),
            h_base,
            E=E,
            K=K,
            D=D,
            BLOCK_S=BLOCK_S,
            num_warps=2,
        )
        e_slice = slice(h_base * E, (h_base + n_heads) * E)
        gate_up = grouped_mm(gathered, moe_self.W_gate_up[e_slice].mT, offs=offsets)
        hidden = bf16_mod.fast_swiglu7_bf16(gate_up)
        del gate_up
        out = grouped_mm(hidden, moe_self.W_down[e_slice].mT, offs=offsets)
        del hidden
        bf16_mod._combine_moe_kernel[(S, n_heads)](
            out,
            inv,
            probs_c,
            y,
            S,
            y.stride(0),
            y.stride(1),
            h_base,
            K=K,
            D=D,
            num_warps=2,
            enable_fp_fusion=False,
        )
        del out

    def _run_triton_ws_chunk_1h_slice(
        moe_self,
        x_1h: torch.Tensor,
        probs_1h: torch.Tensor,
        ids_1h: torch.Tensor,
        bh_1h: torch.Tensor,
        head_idx: int,
        y_1h: torch.Tensor,
        is_capturing: bool,
    ) -> None:
        """Execute 1-head 32K-token zero-copy slice on Triton workspace fallback (`<= 2.50 GiB`)."""
        s_len, _, D = x_1h.shape
        E, K, F_dim = moe_self.num_experts, moe_self.top_k, moe_self.d_expert
        nb_len = bh_1h.shape[1]
        if not is_capturing:
            ws = _get_moe_workspace(x_1h.device)
            totals, offsets, bases, gathered, inv, _ = ws.get_expert_buffers(
                E, 1, s_len, K, D, F_dim, need_hidden=False
            )
        else:
            totals = torch.empty((E,), device=x_1h.device, dtype=torch.int32)
            offsets = torch.empty((E,), device=x_1h.device, dtype=torch.int32)
            bases = torch.empty((E,), device=x_1h.device, dtype=torch.int32)
            gathered = torch.empty((s_len * K, D), device=x_1h.device, dtype=torch.bfloat16)
            inv = torch.empty((1, s_len, K), device=x_1h.device, dtype=torch.int32)

        BG = 32
        bf16_mod._scan_hist_cols_kernel[(triton.cdiv(E, BG),)](
            bh_1h, totals, nb_len, G_TOTAL=E, BG=BG, num_warps=4
        )
        bf16_mod._finalize_bases_kernel[(1,)](
            totals, offsets, bases, G_TOTAL=E, NP2=triton.next_power_of_2(E), num_warps=4
        )
        bf16_mod._scatter_gather_moe_kernel[(nb_len, 1)](
            x_1h,
            ids_1h,
            bh_1h,
            bases,
            gathered,
            inv,
            s_len,
            nb_len,
            x_1h.stride(0),
            x_1h.stride(1),
            0,
            E=E,
            K=K,
            D=D,
            BLOCK_S=BLOCK_S,
            num_warps=2,
        )
        e_slice = slice(head_idx * E, (head_idx + 1) * E)
        gate_up = grouped_mm(gathered, moe_self.W_gate_up[e_slice].mT, offs=offsets)
        hidden = bf16_mod.fast_swiglu7_bf16(gate_up)
        del gate_up
        out = grouped_mm(hidden, moe_self.W_down[e_slice].mT, offs=offsets)
        del hidden
        bf16_mod._combine_moe_kernel[(s_len, 1)](
            out,
            inv,
            probs_1h,
            y_1h,
            s_len,
            y_1h.stride(0),
            y_1h.stride(1),
            0,
            K=K,
            D=D,
            num_warps=2,
            enable_fp_fusion=False,
        )
        del out

    def fast_sm120_moe_experts(self, x: torch.Tensor, probs: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
        S, lH, D = x.shape
        E, K = self.num_experts, self.top_k
        block_hist = getattr(self, "_rba_block_hist", None)
        ws_hist_owned = getattr(self, "_rba_ws_hist_owned", False)
        self._rba_block_hist = None
        self._rba_ws_hist_owned = False

        if (
            not x.is_cuda
            or x.dtype != torch.bfloat16
            or S == 0
            or self.head_start + lH > self.num_heads
        ):
            return orig_moe_experts(self, x, probs, ids)

        caps = _get_device_caps(x.device)
        ext = get_sm120_moe_ext() if caps["cuda_moe_ok"] else None
        is_capturing = torch.cuda.is_current_stream_capturing()

        # Primary SM120 CUDA C++ Zero-Sort Bucketing + Direct Strided `uint4` Gather + Deterministic Combine!
        # Covers BOTH pre-built `block_hist` from `_route` AND standalone `_experts(x, probs, ids)` calls
        # (including `K=8, lH=2` production AND `K=2, lH=8` / arbitrary `E <= 256, K <= 8, D % 8 == 0`)!
        cuda_eligible = (
            ext is not None
            and E <= 256
            and 1 <= K <= 8
            and (lH * E) <= 4096
            and x.stride(2) == 1
            and (D & 7) == 0
            and (x.stride(0) & 7) == 0
            and (x.stride(1) & 7) == 0
        )

        if cuda_eligible:
            ids_c = (
                ids
                if (ids.dtype == torch.int32 and ids.stride(1) == K and ids.stride(2) == 1)
                else ids.to(torch.int32).contiguous()
            )
            probs_c = (
                probs
                if (probs.dtype == torch.float32 and probs.stride(1) == K and probs.stride(2) == 1)
                else probs.to(torch.float32).contiguous()
            )
            need_build_hist = block_hist is None
            y = torch.empty((S, lH, D), device=x.device, dtype=torch.bfloat16)

            # 32K-Token Chunked MoE Execution (`CHUNK_S = 32768` = 256 * BLOCK_S):
            # When `S > 32768` (e.g. L = 93,795 / 123,145 / 226,000), loop over `xs, probs, ids` in
            # 32,768-token zero-copy slices with `M_tok <= 262,144`, locking MoE transient intermediate
            # activation (`inputs` + `gu` + `hid` + `out`) strictly to <= 2.50 GiB (< 2.6 GiB)!
            if S <= CHUNK_S:
                if need_build_hist:
                    NB = triton.cdiv(S, BLOCK_S)
                    if not is_capturing:
                        ws = _get_moe_workspace(x.device)
                        block_hist = ws.get_block_hist_uninit(lH, NB, E)
                        ws_hist_owned = True
                    else:
                        block_hist = torch.empty((lH, NB, E), device=x.device, dtype=torch.int32)
                        ws_hist_owned = False

                chunk_heads = (lH * S * K > 524288) and (lH > 1)
                if chunk_heads:
                    for h0 in range(lH):
                        _run_sm120_cuda_chunk(
                            self,
                            ext,
                            caps,
                            x,
                            probs_c,
                            ids_c,
                            block_hist,
                            h0,
                            1,
                            y,
                            build_hist=(need_build_hist and h0 == 0),
                            reset_hist=ws_hist_owned,
                            is_capturing=is_capturing,
                        )
                else:
                    _run_sm120_cuda_chunk(
                        self,
                        ext,
                        caps,
                        x,
                        probs_c,
                        ids_c,
                        block_hist,
                        0,
                        lH,
                        y,
                        build_hist=need_build_hist,
                        reset_hist=ws_hist_owned,
                        is_capturing=is_capturing,
                    )

                if ws_hist_owned and not is_capturing:
                    _get_moe_workspace(x.device).mark_block_hist_reset_complete()
                return y

            # High-sequence path (`S > 32768`, up to L = 230,000+): 32K token chunks + <= 2.50 GiB cap
            nb_chunk_max = CHUNK_S // BLOCK_S
            scratch_bh = None
            if need_build_hist:
                if not is_capturing:
                    scratch_bh = _get_moe_workspace(x.device).get_block_hist_uninit(lH, nb_chunk_max, E)
                else:
                    scratch_bh = torch.empty((lH, nb_chunk_max, E), device=x.device, dtype=torch.int32)

            for s0 in range(0, S, CHUNK_S):
                s1 = min(s0 + CHUNK_S, S)
                s_len = s1 - s0
                b0 = s0 // BLOCK_S
                b1 = triton.cdiv(s1, BLOCK_S)
                nb_s = b1 - b0

                x_s = x[s0:s1]
                y_s = y[s0:s1]
                probs_s = probs_c[:, s0:s1, :].contiguous()
                ids_s = ids_c[:, s0:s1, :].contiguous()
                if need_build_hist:
                    assert scratch_bh is not None
                    bh_s = scratch_bh[:, :nb_s, :].contiguous()
                    reset_this = False
                else:
                    assert block_hist is not None
                    bh_s = block_hist[:, b0:b1, :].contiguous()
                    reset_this = False

                head_step = max(1, MAX_HIGH_SEQ_M_TOK // max(s_len * K, 1))
                for h0 in range(0, lH, head_step):
                    nh = min(head_step, lH - h0)
                    _run_sm120_cuda_chunk(
                        self,
                        ext,
                        caps,
                        x_s,
                        probs_s,
                        ids_s,
                        bh_s,
                        h0,
                        nh,
                        y_s,
                        build_hist=(need_build_hist and h0 == 0),
                        reset_hist=reset_this,
                        is_capturing=is_capturing,
                    )

            if not need_build_hist and ws_hist_owned and not is_capturing:
                assert block_hist is not None
                block_hist.zero_()
                _get_moe_workspace(x.device).mark_block_hist_reset_complete()
            return y

        # Clean Triton Workspace-Cached Fallback (32K-chunked when S > 32768, zero `x.transpose(0,1)` copy!)
        if block_hist is not None and (E, D) == (256, 512) and K in (2, 4, 8):
            probs_c = probs if probs.is_contiguous() else probs.contiguous()
            ids_c = ids if ids.is_contiguous() else ids.contiguous()
            y = torch.empty((S, lH, D), device=x.device, dtype=torch.bfloat16)
            if S <= CHUNK_S:
                chunk_heads = (lH * S * K > 524288) and (lH > 1)
                if chunk_heads:
                    for h0 in range(lH):
                        _run_triton_ws_chunk(self, x, probs_c, ids_c, block_hist, h0, 1, y, is_capturing)
                else:
                    _run_triton_ws_chunk(self, x, probs_c, ids_c, block_hist, 0, lH, y, is_capturing)
                return y

            for s0 in range(0, S, CHUNK_S):
                s1 = min(s0 + CHUNK_S, S)
                b0 = s0 // BLOCK_S
                b1 = triton.cdiv(s1, BLOCK_S)
                # 1-head slice `[1, s_len, K]` has `size(0)==1`, so it is contiguous with zero copy!
                for h0 in range(lH):
                    _run_triton_ws_chunk_1h_slice(
                        self,
                        x[s0:s1, h0 : h0 + 1, :],
                        probs_c[h0 : h0 + 1, s0:s1, :],
                        ids_c[h0 : h0 + 1, s0:s1, :],
                        block_hist[h0 : h0 + 1, b0:b1, :],
                        h0,
                        y[s0:s1, h0 : h0 + 1, :],
                        is_capturing,
                    )
            return y

        # General Triton fallback for arbitrary `(E, K, D)` — 32K-chunked (`<= 2.6 GiB`) + zero `.transpose(0,1)`!
        y = torch.empty((S, lH, D), device=x.device, dtype=torch.bfloat16)
        head_offs_i32 = torch.arange(lH, device=x.device, dtype=torch.int32)[:, None, None] * E
        search_bins = torch.arange(1, lH * E + 1, device=x.device, dtype=torch.int32)
        for s0 in range(0, S, CHUNK_S):
            s1 = min(s0 + CHUNK_S, S)
            s_len = s1 - s0
            x_s = x[s0:s1]
            y_s = y[s0:s1]
            ids_s = ids[:, s0:s1, :]
            probs_s = probs[:, s0:s1, :].contiguous()

            flat = (ids_s.int() + head_offs_i32).flatten()
            vals, order = torch.sort(flat, stable=True)
            offsets = torch.searchsorted(vals, search_bins, out_int32=True)
            M_tok = flat.numel()
            inv = torch.empty_like(flat)
            inv.scatter_(0, order, torch.arange(M_tok, device=x.device, dtype=torch.int32))
            if x_s.stride(2) == 1 and triton.next_power_of_2(D) == D:
                inputs = torch.empty((M_tok, D), device=x.device, dtype=torch.bfloat16)
                _triton_direct_strided_gather_kernel[(M_tok,)](
                    x_s, order, inputs, M_tok, s_len, x_s.stride(0), x_s.stride(1), K=K, D=D, num_warps=2
                )
            else:
                inputs = x_s.transpose(0, 1).reshape(-1, D).index_select(0, order // K)
            gu = grouped_mm(inputs, self.W_gate_up.mT, offs=offsets)
            del inputs
            hid = bf16_mod.fast_swiglu7_bf16(gu)
            del gu
            out = grouped_mm(hid, self.W_down.mT, offs=offsets)
            del hid
            bf16_mod._combine_moe_kernel[(s_len, lH)](
                out,
                inv.view(lH, s_len, K),
                probs_s,
                y_s,
                s_len,
                y_s.stride(0),
                y_s.stride(1),
                0,
                K=K,
                D=D,
                num_warps=2,
                enable_fp_fusion=False,
            )
            del out
        return y

    return fast_sm120_moe_route, fast_sm120_moe_experts


# ---------------------------------------------------------------------------
# 6. Plugin Lifecycle Hooks (`install_override` / `uninstall_override`)
# ---------------------------------------------------------------------------


def install_override(m, bf16_mod=None) -> None:
    """Install SM120 grouped MoE SM120 MoE, SwiGLU7, and Multi-Modality `GroupedLinear` overrides."""
    if getattr(m, "_sm120_mg_installed", False):
        return

    if bf16_mod is None:
        try:
            from . import sm120_bf16 as bf16_mod
        except ImportError:
            import sm120_bf16 as bf16_mod  # type: ignore[no-redef]

    if not hasattr(m, "_sm120_mg_true_orig_gl_fwd"):
        m._sm120_mg_true_orig_gl_fwd = m.GroupedLinear.forward

    base_saved = getattr(m, "_sm120_bf16_saved", {})
    orig_moe_route = base_saved.get("MultiHeadMoE._route", m.MultiHeadMoE._route)
    orig_moe_experts = base_saved.get("MultiHeadMoE._experts", m.MultiHeadMoE._experts)
    orig_gl_fwd = m._sm120_mg_true_orig_gl_fwd
    orig_fast_swiglu7 = bf16_mod.fast_swiglu7_bf16

    m._sm120_mg_saved = {
        "GroupedLinear.forward": orig_gl_fwd,
        "MultiHeadMoE._route": m.MultiHeadMoE._route,
        "MultiHeadMoE._experts": m.MultiHeadMoE._experts,
        "bf16_mod": bf16_mod,
        "bf16_mod.fast_swiglu7_bf16": orig_fast_swiglu7,
    }

    # Pre-warm SM120 CUDA C++ extension & capability probes ONLY when CUDA is already initialized on this rank
    if torch.cuda.is_available() and torch.cuda.is_initialized():
        try:
            _get_device_caps(torch.device("cuda", torch.cuda.current_device()))
        except Exception:
            pass

    bf16_mod.fast_swiglu7_bf16 = _make_fast_swiglu7(orig_fast_swiglu7)
    m.GroupedLinear.forward = _make_fast_grouped_linear_forward(orig_gl_fwd)
    fast_route, fast_experts = _make_sm120_moe_methods(bf16_mod, orig_moe_route, orig_moe_experts)
    m.MultiHeadMoE._route = fast_route
    m.MultiHeadMoE._experts = fast_experts
    m._sm120_mg_installed = True


def uninstall_override(m) -> None:
    """Cleanly restore previous hooks and release all SM120 grouped MoE GPU workspace buffers."""
    saved = getattr(m, "_sm120_mg_saved", None)
    if saved is not None:
        m.GroupedLinear.forward = saved["GroupedLinear.forward"]
        m.MultiHeadMoE._route = saved["MultiHeadMoE._route"]
        m.MultiHeadMoE._experts = saved["MultiHeadMoE._experts"]
        bf16_mod = saved.get("bf16_mod")
        if bf16_mod is not None:
            bf16_mod.fast_swiglu7_bf16 = saved["bf16_mod.fast_swiglu7_bf16"]
        m._sm120_mg_saved = None
    elif hasattr(m, "_sm120_mg_true_orig_gl_fwd"):
        m.GroupedLinear.forward = m._sm120_mg_true_orig_gl_fwd

    m._sm120_mg_installed = False
    clear_sm120_moe_caches()
