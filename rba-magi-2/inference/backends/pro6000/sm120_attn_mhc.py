# Use of this source code is governed by the license in the LICENSE file at the root of this repository.

"""Blackwell SM120 SM120 Zero-Copy GQA Sinks Attention & PDL HyperConnection.

Drop-in SM120 (`sm_120a`, RTX PRO 6000 96GB GDDR7) acceleration plugin automatically loaded by
`sm120_bf16.install(m)`:
  1. Zero-Copy GQA & Zero-`S_dmask` `attention_with_sinks`:
     Eliminates 8x `repeat_interleave` KV allocation/copy across all 40 layers via native GQA /
     stride-0 `.expand()` on cuDNN 9.19 & ATen FA2/FA4, auto-calibrated & micro-benchmarked on
     exact strided Ulysses views against FP32 reference (`cos >= 0.99995, rel_l2 <= 0.008`),
     paired with SM120 PDL 128-bit `uint4` strided LSE sink rescale.
  2. SM120 PDL (`griddepcontrol`) CUDA C++ `HyperConnection`:
     - `mhc_pre_fused_sm120`: Single-launch multi-modality Split-K (`SK=4`) `L2::256B` streaming
       RMSNorm + lossless 2-acc 3-slice BF16 Tensor Core `mma.sync` projection -> 16-lane sub-warp
       register-resident `softmax + 20-iter Sinkhorn-Knopp + gates` (zero `h [T,24]` global memory
       round-trip) -> PDL pre-wait 4-stream `uint4` `mhc_pre_mix_sm120`.
     - `mhc_post_mix_sm120`: Double-sided PDL pre-wait `4x4` `h_res * s` stream accumulation
       overlapped behind upstream Attention / MoE tail + post-wait `h_post * out` FMA.
  3. Zero-`x.float()` Multi-Modality `Attention.forward`:
     Eliminates `48..96 MiB` `x.float()` materialization and 1..3 FP32 SIMT SGEMMs per layer via
     1-pass `RMSNorm(6144)` + L2-hot 3-slice BF16 Tensor Core `linear_g`, 100%-active-lane
     register-shuffle `rms_rope_pack_sm120` (`ws in {1,2,4,8}`, `R in {96,128}`), and PDL
     `receive_gate_sm120`, with 100% quantized (`fp8`/`nvfp4`) & BF16 (`bf16`) compatibility
     and graceful Triton fallback if `nvcc` JIT compilation is unavailable.
"""

from __future__ import annotations

import fcntl
import hashlib
import math
import os
from pathlib import Path
import time
from typing import Any, Optional

import torch
import torch.distributed as dist
import torch.nn.functional as F
import triton
import triton.language as tl

_HERE = Path(__file__).resolve().parent
_CU_PATH = _HERE / "kernels" / "sm120_attn_mhc.cu"

_EXT_MOD: Any = None
_EXT_TRIED: bool = False

_OK_MHC_PRE: bool = False
_OK_MHC_POST: bool = False
_OK_ATTN_GATE: bool = False
_OK_ROPE_PACK: bool = False
_OK_SINK: bool = False
_OK_RECV: bool = False

_SM120_ATTN_BACKEND: Optional[str] = None
_SM120_LSE_MULT: float = 1.0


def _use_pdl() -> bool:
    return os.environ.get("MAGI2_PDL", "1") != "0"


# ---------------------------------------------------------------------------
# 1. Multi-Rank Lock-Safe SM120 CUDA JIT Loader & 1-ms Numerical Self-Test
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
    cpath = os.environ.get("CPATH", "")
    for part in cpath.split(":"):
        part = part.strip()
        if part and os.path.isdir(part) and part not in seen:
            seen.add(part)
            inc_dirs.append(part)
    return inc_dirs


def _rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    af, bf = a.float(), b.float()
    return float(((af - bf).norm() / bf.norm().clamp(min=1e-12)).item())


@torch.no_grad()
def _verify_sm120_ext_once(ext: Any, device: torch.device) -> None:
    """1-ms exact numerical & determinism verification against upstream PyTorch equations."""
    global _OK_MHC_PRE, _OK_MHC_POST, _OK_ATTN_GATE, _OK_ROPE_PACK, _OK_SINK, _OK_RECV

    g = torch.Generator(device="cpu").manual_seed(20260401)
    T = 37  # Intentionally odd & non-multiple of 16 to verify sub-warp & tile tail safety!
    sizes = [21, 5, 11]
    t0, t1 = sizes[0], sizes[0] + sizes[1]
    pdl = _use_pdl()

    # 1) Verify mhc_pre_fused_sm120 & mhc_post_mix_sm120
    try:
        s = (torch.randn((T, 4, 6144), generator=g, dtype=torch.float32) * 0.5).to(
            device=device, dtype=torch.bfloat16
        )
        w_mhc = (torch.randn((3, 24, 24576), generator=g, dtype=torch.float32) * 2.5e-4).to(device=device)
        bias = (torch.randn((24,), generator=g, dtype=torch.float32) * 0.08).to(device=device)
        w0, w1, w2 = _decompose_3slice_rowmajor(w_mhc)

        # Reference HyperConnection.pre
        sf = s.flatten(1).float()
        x_ref = sf * torch.rsqrt(sf.pow(2).mean(-1, keepdim=True) + 1e-6)
        h_ref = torch.empty((T, 24), device=device, dtype=torch.float32)
        h_ref[:t0] = x_ref[:t0] @ w_mhc[0].t()
        h_ref[t0:t1] = x_ref[t0:t1] @ w_mhc[1].t()
        h_ref[t1:] = x_ref[t1:] @ w_mhc[2].t()
        h_ref = h_ref + bias
        pre_r, post_r, res_r = h_ref.split([4, 4, 16], dim=-1)
        m_ref = torch.softmax(res_r.view(T, 4, 4), dim=-1) + 1e-12
        for _ in range(20):
            m_ref = m_ref / (m_ref.sum(dim=-2, keepdim=True) + 1e-12)
            m_ref = m_ref / (m_ref.sum(dim=-1, keepdim=True) + 1e-12)
        post_ref = (2.0 * torch.sigmoid(post_r)).to(torch.bfloat16)
        res_ref = m_ref.to(torch.bfloat16)
        mix_ref = torch.einsum(
            "tn,tnc->tc", torch.sigmoid(pre_r).to(torch.bfloat16).float(), s.float()
        ).to(torch.bfloat16)

        pg1, rs1, mx1 = ext.mhc_pre_fused_sm120(s, w0, w1, w2, bias, t0, t1, 1e-12, 20, True, pdl)
        pg2, rs2, mx2 = ext.mhc_pre_fused_sm120(s, w0, w1, w2, bias, t0, t1, 1e-12, 20, True, pdl)
        _OK_MHC_PRE = (
            _rel_l2(pg1, post_ref) <= 3e-3
            and _rel_l2(rs1, res_ref) <= 3e-3
            and _rel_l2(mx1, mix_ref) <= 3e-3
            and bool(torch.equal(mx1, mx2))
            and bool(torch.equal(rs1, rs2))
        )

        br_out = torch.randn((T, 6144), generator=g, dtype=torch.float32).to(device=device, dtype=torch.bfloat16)
        p_ref = (
            torch.einsum("tij,tjc->tic", res_ref.float(), s.float())
            + torch.einsum("tn,tc->tnc", post_ref.float(), br_out.float())
        ).to(torch.bfloat16)
        po1 = ext.mhc_post_mix_sm120(s, br_out, post_ref, res_ref, pdl)
        po2 = ext.mhc_post_mix_sm120(s, br_out, post_ref, res_ref, pdl)
        _OK_MHC_POST = _rel_l2(po1, p_ref) <= 3e-3 and bool(torch.equal(po1, po2))
    except Exception:
        _OK_MHC_PRE = False
        _OK_MHC_POST = False

    # 2) Verify attn_prenorm_gate_sm120
    try:
        x_in = torch.randn((T, 6144), generator=g, dtype=torch.float32).to(device=device, dtype=torch.bfloat16)
        nw = (1.0 + 0.02 * torch.randn((3, 6144), generator=g, dtype=torch.float32)).to(device=device)
        wg = (9e-3 * torch.randn((3, 64, 6144), generator=g, dtype=torch.float32)).to(device=device)
        wg0, wg1, wg2 = _decompose_3slice_rowmajor(wg)

        xf = x_in.float()
        xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + 1e-6)
        nw_exp = torch.cat([nw[0].expand(t0, -1), nw[1].expand(t1 - t0, -1), nw[2].expand(T - t1, -1)], dim=0)
        xn_ref = (xf * nw_exp).to(torch.bfloat16)
        g_ref = torch.empty((T, 64), device=device, dtype=torch.float32)
        g_ref[:t0] = xn_ref[:t0].float() @ wg[0].t()
        g_ref[t0:t1] = xn_ref[t0:t1].float() @ wg[1].t()
        g_ref[t1:] = xn_ref[t1:].float() @ wg[2].t()

        xn1, go1 = ext.attn_prenorm_gate_sm120(x_in, nw.view(-1), wg0, wg1, wg2, t0, t1, 1e-6, True, True, pdl)
        _, go2 = ext.attn_prenorm_gate_sm120(x_in, nw.view(-1), wg0, wg1, wg2, t0, t1, 1e-6, True, True, pdl)
        xn_s = ext.attn_prenorm_only_sm120(x_in, nw.view(-1), t0, t1, 1e-6, True, pdl)
        go_s = torch.empty((T, 64), device=device, dtype=torch.float32)
        ext.attn_linear_g_only_sm120(xn_s, wg0, wg1, wg2, go_s, t0, t1, True, pdl)
        _OK_ATTN_GATE = (
            _rel_l2(xn1, xn_ref) <= 2e-3
            and _rel_l2(go1, g_ref) <= 1e-4
            and bool(torch.equal(go1, go2))
            and bool(torch.equal(xn1, xn_s))
            and bool(torch.equal(go1, go_s))
        )
    except Exception:
        _OK_ATTN_GATE = False

    # 3) Verify rms_rope_pack_sm120 (both R=128 and R=96)
    try:
        qkv = torch.randn((T, 10240), generator=g, dtype=torch.float32).to(device=device, dtype=torch.bfloat16)
        wq = (1.1 + 0.05 * torch.randn((3 * 128,), generator=g, dtype=torch.float32)).to(device=device)
        wk = (1.1 + 0.05 * torch.randn((3 * 128,), generator=g, dtype=torch.float32)).to(device=device)
        perm = torch.randperm(T, generator=g).to(device=device, dtype=torch.long)
        inv_perm = torch.argsort(perm)

        rope_ok = True
        for r_dim in (128, 96):
            rope = torch.randn((T, r_dim), generator=g, dtype=torch.float32).to(device=device)
            q_s, k_s, v_s = qkv.split([8192, 1024, 1024], dim=1)
            qf = q_s.view(T, 64, 128).float()
            kf = k_s.view(T, 8, 128).float()
            wqm = wq.view(3, 128)
            wkm = wk.view(3, 128)
            wq_e = torch.cat([wqm[0].expand(t0, -1), wqm[1].expand(t1 - t0, -1), wqm[2].expand(T - t1, -1)], dim=0)
            wk_e = torch.cat([wkm[0].expand(t0, -1), wkm[1].expand(t1 - t0, -1), wkm[2].expand(T - t1, -1)], dim=0)
            qn = (qf * torch.rsqrt(qf.pow(2).mean(-1, keepdim=True) + 1e-6) * wq_e[:, None, :])[inv_perm]
            kn = (kf * torch.rsqrt(kf.pow(2).mean(-1, keepdim=True) + 1e-6) * wk_e[:, None, :])[inv_perm]
            vn = v_s.view(T, 8, 128)[inv_perm]
            half = r_dim // 2
            sn, cs = rope[:, None].tensor_split(2, -1)
            qr = torch.cat([qn[..., :half] * cs - qn[..., half : 2 * half] * sn,
                            qn[..., half : 2 * half] * cs + qn[..., :half] * sn,
                            qn[..., 2 * half :]], dim=-1).bfloat16()
            kr = torch.cat([kn[..., :half] * cs - kn[..., half : 2 * half] * sn,
                            kn[..., half : 2 * half] * cs + kn[..., :half] * sn,
                            kn[..., 2 * half :]], dim=-1).bfloat16()
            send_ref = torch.cat(
                [t_v.view(T, 8, -1, 128).transpose(0, 1) for t_v in (qr, kr, vn)], dim=2
            ).contiguous()
            sd1 = ext.rms_rope_pack_sm120(qkv, wq, wk, inv_perm, rope, 8, t0, t1, 1e-6, True, pdl)
            sd2 = ext.rms_rope_pack_sm120(qkv, wq, wk, inv_perm, rope, 8, t0, t1, 1e-6, True, pdl)
            if _rel_l2(sd1, send_ref) > 2e-3 or not bool(torch.equal(sd1, sd2)):
                rope_ok = False
        _OK_ROPE_PACK = rope_ok
    except Exception:
        _OK_ROPE_PACK = False

    # 4) Verify sink_rescale_sm120 & receive_gate_sm120
    try:
        valid = 31
        raw_o = torch.randn((1, valid, 8, 128), generator=g, dtype=torch.float32).to(device=device, dtype=torch.bfloat16)
        lse = torch.randn((1, 8, valid), generator=g, dtype=torch.float32).to(device=device)
        sinks = torch.randn((8,), generator=g, dtype=torch.float32).to(device=device)
        w_s = torch.sigmoid(lse[0].T * 0.6931471805599453 - sinks)
        y_ref = torch.cat([
            (raw_o[0].float() * w_s[..., None]).to(torch.bfloat16),
            torch.zeros((T - valid, 8, 128), device=device, dtype=torch.bfloat16),
        ], dim=0)
        ys1 = ext.sink_rescale_sm120(raw_o, lse, sinks, T, valid, 0.6931471805599453, pdl)
        _OK_SINK = _rel_l2(ys1, y_ref) <= 2e-3 and float(ys1[valid:].float().abs().max().item()) == 0.0

        back = torch.randn((8, T, 8, 128), generator=g, dtype=torch.float32).to(device=device, dtype=torch.bfloat16)
        gate_g = torch.randn((T, 64), generator=g, dtype=torch.float32).to(device=device)
        perm = torch.randperm(T, generator=g).to(device=device, dtype=torch.long)
        unperm = back.transpose(0, 1).reshape(T, 64, 128)[perm]
        rg_ref = (unperm.float() * torch.sigmoid(gate_g)[..., None]).flatten(1).to(torch.bfloat16)
        rg1 = ext.receive_gate_sm120(back, gate_g, perm, T, 8, pdl)
        _OK_RECV = _rel_l2(rg1, rg_ref) <= 2e-3
    except Exception:
        _OK_SINK = False
        _OK_RECV = False


def _get_sm120_ext(device: torch.device) -> Any:
    """Compile/load `sm120_attn_mhc.cu` once with cross-rank flock and auto-verification."""
    global _EXT_MOD, _EXT_TRIED
    if _EXT_TRIED:
        return _EXT_MOD
    if (
        os.environ.get("MAGI2_W2_CUDA", "1") == "0"
        or not torch.cuda.is_available()
        or not _CU_PATH.is_file()
        or torch.cuda.is_current_stream_capturing()
    ):
        if not torch.cuda.is_current_stream_capturing():
            _EXT_TRIED = True
        return None

    _EXT_TRIED = True
    try:
        from torch.utils.cpp_extension import load as load_cpp_ext

        src_bytes = _CU_PATH.read_bytes()
        cap = torch.cuda.get_device_capability(device)
        tag = hashlib.sha256(src_bytes + f":{cap[0]}.{cap[1]}:{torch.__version__}".encode()).hexdigest()[:12]
        ext_root = Path(os.environ.get("TORCH_EXTENSIONS_DIR", "/tmp/torch_extensions_sm120"))
        build_dir = ext_root / f"rba_sm120_w2_{tag}"
        lock_path = ext_root / f"rba_sm120_w2_{tag}.lock"
        build_dir.mkdir(parents=True, exist_ok=True)

        inc_dirs = _discover_nvidia_include_dirs()
        base_cuda_flags = ["-O3", "-std=c++20", "--expt-relaxed-constexpr", "-lineinfo"]
        flag_attempts = []
        if cap == (12, 0):
            flag_attempts.append(base_cuda_flags + ["-gencode=arch=compute_120a,code=sm_120a"])
        flag_attempts.append(base_cuda_flags)

        mod_name = f"rba_sm120_w2_{tag}"
        loaded = None
        with open(lock_path, "w") as lf:
            fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
            for cuda_flags in flag_attempts:
                try:
                    loaded = load_cpp_ext(
                        name=mod_name,
                        sources=[str(_CU_PATH)],
                        build_directory=str(build_dir),
                        extra_cflags=["-O3", "-std=c++20"],
                        extra_cuda_cflags=cuda_flags,
                        extra_include_paths=inc_dirs,
                        verbose=False,
                    )
                    break
                except Exception:
                    continue

        if loaded is not None:
            _verify_sm120_ext_once(loaded, device)
            _EXT_MOD = loaded
    except Exception:
        _EXT_MOD = None

    return _EXT_MOD


# ---------------------------------------------------------------------------
# 2. Lossless 3-Slice BF16 Weight Decomposers & Tuned Multi-Modality Triton Fallbacks
# ---------------------------------------------------------------------------


def _decompose_3slice_rowmajor(w_f32: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    w0 = w_f32.to(torch.bfloat16)
    r1 = w_f32 - w0.float()
    w1 = r1.to(torch.bfloat16)
    r2 = r1 - w1.float()
    w2 = r2.to(torch.bfloat16)
    return w0.contiguous(), w1.contiguous(), w2.contiguous()


def _get_mhc_3slice_rowmajor(mod) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    w = mod.proj.weight
    M_mod, out_f, in_f = mod.proj.num_modality, mod.proj.out_features, mod.proj.in_features
    key = (w.data_ptr(), w._version, M_mod, out_f, in_f)
    cached = getattr(mod, "_sm120_am_mhc_rm3", None)
    if cached is not None and cached[0] == key:
        return cached[1]
    val = _decompose_3slice_rowmajor(w.view(M_mod, out_f, in_f).float())
    mod._sm120_am_mhc_rm3 = (key, val)
    return val


def _get_linear_g_3slice_rowmajor(gl) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    w = gl.weight
    M_mod, out_f, in_f = gl.num_modality, gl.out_features, gl.in_features
    key = (w.data_ptr(), w._version, M_mod, out_f, in_f)
    cached = getattr(gl, "_sm120_am_lg_rm3", None)
    if cached is not None and cached[0] == key:
        return cached[1]
    val = _decompose_3slice_rowmajor(w.view(M_mod, out_f, in_f).float())
    gl._sm120_am_lg_rm3 = (key, val)
    return val


def _get_linear_g_3slice_colmajor(gl) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    w0, w1, w2 = _get_linear_g_3slice_rowmajor(gl)
    w = gl.weight
    key = (w.data_ptr(), w._version, gl.num_modality)
    cached = getattr(gl, "_sm120_am_lg_cm3", None)
    if cached is not None and cached[0] == key:
        return cached[1]
    val = (
        w0.transpose(1, 2).contiguous(),
        w1.transpose(1, 2).contiguous(),
        w2.transpose(1, 2).contiguous(),
    )
    gl._sm120_am_lg_cm3 = (key, val)
    return val


@triton.jit
def _sm120_linear_g_3slice_mm_kernel(
    X_ptr,
    W0_ptr,
    W1_ptr,
    W2_ptr,
    G_ptr,
    Rows,
    T0,
    T1,
    Tiles0,
    Tiles1,
    K_DIM: tl.constexpr,
    OUT_F: tl.constexpr,
    BM: tl.constexpr,
    BK: tl.constexpr,
    MULTI: tl.constexpr,
):
    pid_m = tl.program_id(0).to(tl.int64)
    if MULTI:
        if pid_m < Tiles0:
            m_idx = tl.zeros((), dtype=tl.int64)
            row_start = pid_m * BM
            row_limit = T0
        elif pid_m < Tiles0 + Tiles1:
            m_idx = tl.full((), 1, dtype=tl.int64)
            row_start = T0 + (pid_m - Tiles0) * BM
            row_limit = T1
        else:
            m_idx = tl.full((), 2, dtype=tl.int64)
            row_start = T1 + (pid_m - Tiles0 - Tiles1) * BM
            row_limit = Rows
    else:
        m_idx = tl.zeros((), dtype=tl.int64)
        row_start = pid_m * BM
        row_limit = Rows

    m_offs = row_start + tl.arange(0, BM).to(tl.int64)
    m_ok = m_offs < row_limit
    n_offs = tl.arange(0, OUT_F).to(tl.int64)
    w_base = m_idx * (K_DIM * OUT_F)

    acc0 = tl.zeros((BM, OUT_F), dtype=tl.float32)
    acc1 = tl.zeros((BM, OUT_F), dtype=tl.float32)
    for k0 in range(0, K_DIM, BK):
        k_offs = k0 + tl.arange(0, BK).to(tl.int64)
        x_tile = tl.load(X_ptr + m_offs[:, None] * K_DIM + k_offs[None, :], mask=m_ok[:, None], other=0.0).to(
            tl.bfloat16
        )
        w_ptrs = w_base + k_offs[:, None] * OUT_F + n_offs[None, :]
        acc0 = tl.dot(x_tile, tl.load(W0_ptr + w_ptrs), acc0, out_dtype=tl.float32)
        acc1 = tl.dot(x_tile, tl.load(W1_ptr + w_ptrs), acc1, out_dtype=tl.float32)
        acc1 = tl.dot(x_tile, tl.load(W2_ptr + w_ptrs), acc1, out_dtype=tl.float32)

    tl.store(G_ptr + m_offs[:, None] * OUT_F + n_offs[None, :], acc0 + acc1, mask=m_ok[:, None])


@triton.jit
def _sm120_mhc_rms_proj_mm_kernel(
    S_ptr,
    W0_ptr,
    W1_ptr,
    W2_ptr,
    Bias_ptr,
    H_ptr,
    T_rows,
    T0,
    T1,
    Tiles0,
    Tiles1,
    N: tl.constexpr,
    OUT_F: tl.constexpr,
    BM: tl.constexpr,
    BK: tl.constexpr,
    BN: tl.constexpr,
    MULTI: tl.constexpr,
):
    pid_m = tl.program_id(0).to(tl.int64)
    if MULTI:
        if pid_m < Tiles0:
            m_idx = tl.zeros((), dtype=tl.int64)
            row_start = pid_m * BM
            row_limit = T0
        elif pid_m < Tiles0 + Tiles1:
            m_idx = tl.full((), 1, dtype=tl.int64)
            row_start = T0 + (pid_m - Tiles0) * BM
            row_limit = T1
        else:
            m_idx = tl.full((), 2, dtype=tl.int64)
            row_start = T1 + (pid_m - Tiles0 - Tiles1) * BM
            row_limit = T_rows
    else:
        m_idx = tl.zeros((), dtype=tl.int64)
        row_start = pid_m * BM
        row_limit = T_rows

    m_offs = row_start + tl.arange(0, BM).to(tl.int64)
    m_ok = m_offs < row_limit
    n_offs = tl.arange(0, BN).to(tl.int64)
    w_base = m_idx * (N * BN)

    sq_acc = tl.zeros((BM,), dtype=tl.float32)
    acc0 = tl.zeros((BM, BN), dtype=tl.float32)
    acc1 = tl.zeros((BM, BN), dtype=tl.float32)

    for k0 in range(0, N, BK):
        k_offs = k0 + tl.arange(0, BK).to(tl.int64)
        s_tile = tl.load(
            S_ptr + m_offs[:, None] * N + k_offs[None, :],
            mask=m_ok[:, None],
            other=0.0,
            eviction_policy="evict_first",
        ).to(tl.bfloat16)
        sf = s_tile.to(tl.float32)
        sq_acc += tl.sum(sf * sf, axis=1)
        w_ptrs = w_base + k_offs[:, None] * BN + n_offs[None, :]
        acc0 = tl.dot(s_tile, tl.load(W0_ptr + w_ptrs), acc0, out_dtype=tl.float32)
        acc1 = tl.dot(s_tile, tl.load(W1_ptr + w_ptrs), acc1, out_dtype=tl.float32)
        acc1 = tl.dot(s_tile, tl.load(W2_ptr + w_ptrs), acc1, out_dtype=tl.float32)

    inv_rms = tl.rsqrt(sq_acc * (1.0 / N) + 1e-6)
    b_ok = n_offs < OUT_F
    bias = tl.load(Bias_ptr + n_offs, mask=b_ok, other=0.0).to(tl.float32)
    out = (acc0 + acc1) * inv_rms[:, None] + bias[None, :]
    tl.store(H_ptr + m_offs[:, None] * OUT_F + n_offs[None, :], out, mask=m_ok[:, None] & b_ok[None, :])


@triton.jit
def _sm120_sink_rescale_strided_kernel(
    O_ptr,
    L_ptr,
    S_ptr,
    Y_ptr,
    Valid,
    LSE_MULT,
    OS_S,
    OS_H,
    LS_H,
    LS_S,
):
    t = tl.program_id(0).to(tl.int64)
    i = tl.arange(0, 1024).to(tl.int64)
    h = i // 128
    d = i % 128
    valid64 = Valid.to(tl.int64)
    os_s64 = OS_S.to(tl.int64)
    os_h64 = OS_H.to(tl.int64)
    ls_h64 = LS_H.to(tl.int64)
    ls_s64 = LS_S.to(tl.int64)
    in_valid = t < valid64
    f = tl.load(O_ptr + t * os_s64 + h * os_h64 + d, mask=in_valid, other=0.0).to(tl.float32)
    a = tl.load(L_ptr + h * ls_h64 + t * ls_s64, mask=in_valid, other=0.0).to(tl.float32) * LSE_MULT
    b = tl.load(S_ptr + h).to(tl.float32)
    w = tl.where(in_valid, tl.sigmoid(a - b), 0.0)
    tl.store(Y_ptr + t * 1024 + i, f * w)


# ---------------------------------------------------------------------------
# 3. Zero-Copy GQA & Zero-`S_dmask` `attention_with_sinks`
# ---------------------------------------------------------------------------


def _exact_sinks_ref(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, sinks: torch.Tensor) -> torch.Tensor:
    S, H, D = q.shape
    G = k.shape[1]
    rep = H // G
    qf = q.float().transpose(0, 1)
    kf = k.float().repeat_interleave(rep, dim=1).transpose(0, 1)
    vf = v.float().repeat_interleave(rep, dim=1).transpose(0, 1)
    scores = torch.bmm(qf, kf.transpose(1, 2)) * (D**-0.5)
    sink_col = sinks.float().view(H, 1, 1).expand(H, S, 1)
    probs = torch.softmax(torch.cat([scores, sink_col], dim=-1), dim=-1)[..., :S]
    return torch.bmm(probs, vf).transpose(0, 1).to(q.dtype)


def _expand_kv_zero_copy(k_t: torch.Tensor, v_t: torch.Tensor, h_q: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Return `[B, H_q, S, D]` KV views with ZERO memory allocation when `G == 1` (standard 8-GPU Ulysses)."""
    g = k_t.shape[1]
    if g == h_q:
        return k_t, v_t
    if g == 1:
        # Pure stride-0 view (`stride[1] == 0`), 0 bytes allocated, 0 bytes copied!
        return (
            k_t.expand(k_t.shape[0], h_q, k_t.shape[2], k_t.shape[3]),
            v_t.expand(v_t.shape[0], h_q, v_t.shape[2], v_t.shape[3]),
        )
    rep = h_q // g
    return k_t.repeat_interleave(rep, dim=1), v_t.repeat_interleave(rep, dim=1)


def w2_run_raw_attn_lse(qv: torch.Tensor, kv: torch.Tensor, vv: torch.Tensor, backend: str):
    """qv [1, valid, H, D], kv/vv [1, valid, G, D] -> (out [1, valid, H, D], lse [1, H, valid])."""
    H = qv.shape[2]
    Sq = qv.shape[1]
    D = qv.shape[-1]
    scale = D**-0.5

    if backend == "fa4":
        from flash_attn.cute.interface import flash_attn_func as fa4_func

        out, lse = fa4_func(qv, kv, vv, softmax_scale=scale, return_lse=True)
        return out, lse.reshape(1, H, Sq)

    if backend == "fa2_fwd":
        from flash_attn.flash_attn_interface import _flash_attn_forward

        res = _flash_attn_forward(
            qv, kv, vv, 0.0, scale, causal=False, window_size_left=-1, window_size_right=-1,
            softcap=0.0, alibi_slopes=None, return_softmax=False,
        )
        return res[0], res[1].reshape(1, H, Sq)

    q_t, k_t, v_t = qv.transpose(1, 2), kv.transpose(1, 2), vv.transpose(1, 2)

    if backend == "cudnn_gqa":
        # Direct native GQA `[1, G, valid, 128]` into cuDNN 9.19 FE — ZERO KV copy!
        out_t, lse = torch.ops.aten._scaled_dot_product_cudnn_attention(
            q_t, k_t, v_t, None, True, 0.0, False, False, scale=scale
        )[:2]
        return out_t.transpose(1, 2), lse.reshape(1, H, Sq)

    if backend == "cudnn_expand":
        # Zero-copy stride-0 expanded view `[1, H, valid, 128]` into cuDNN 9.19 FE!
        ke, ve = _expand_kv_zero_copy(k_t, v_t, H)
        out_t, lse = torch.ops.aten._scaled_dot_product_cudnn_attention(
            q_t, ke, ve, None, True, 0.0, False, False, scale=scale
        )[:2]
        return out_t.transpose(1, 2), lse.reshape(1, H, Sq)

    if backend == "aten_fa2_gqa":
        # Direct native GQA `[1, G, valid, 128]` into ATen FlashAttention-2 — ZERO KV copy!
        out_t, lse = torch.ops.aten._scaled_dot_product_flash_attention(
            q_t, k_t, v_t, 0.0, False, False, scale=scale
        )[:2]
        return out_t.transpose(1, 2), lse.reshape(1, H, Sq)

    if backend == "aten_fa2_expand":
        ke, ve = _expand_kv_zero_copy(k_t, v_t, H)
        out_t, lse = torch.ops.aten._scaled_dot_product_flash_attention(
            q_t, ke, ve, 0.0, False, False, scale=scale
        )[:2]
        return out_t.transpose(1, 2), lse.reshape(1, H, Sq)

    if backend == "aten_eff_expand":
        ke, ve = _expand_kv_zero_copy(k_t, v_t, H)
        out_t, lse = torch.ops.aten._scaled_dot_product_efficient_attention(
            q_t, ke, ve, None, True, 0.0, False, scale=scale
        )[:2]
        return out_t.transpose(1, 2), lse.reshape(1, H, Sq)

    if backend == "cudnn_gqa_ckv":
        out_t, lse = torch.ops.aten._scaled_dot_product_cudnn_attention(
            q_t.contiguous(), k_t.contiguous(), v_t.contiguous(), None, True, 0.0, False, False, scale=scale
        )[:2]
        return out_t.transpose(1, 2), lse.reshape(1, H, Sq)

    if backend == "aten_fa2_gqa_ckv":
        out_t, lse = torch.ops.aten._scaled_dot_product_flash_attention(
            q_t.contiguous(), k_t.contiguous(), v_t.contiguous(), 0.0, False, False, scale=scale
        )[:2]
        return out_t.transpose(1, 2), lse.reshape(1, H, Sq)

    if backend == "cudnn":
        if k_t.shape[1] != H:
            rep = H // k_t.shape[1]
            k_t = k_t.repeat_interleave(rep, dim=1)
            v_t = v_t.repeat_interleave(rep, dim=1)
        out_t, lse = torch.ops.aten._scaled_dot_product_cudnn_attention(
            q_t, k_t, v_t, None, True, 0.0, False, False, scale=scale
        )[:2]
        return out_t.transpose(1, 2), lse.reshape(1, H, Sq)

    if backend == "aten_fa2":
        if k_t.shape[1] != H:
            rep = H // k_t.shape[1]
            k_t = k_t.repeat_interleave(rep, dim=1)
            v_t = v_t.repeat_interleave(rep, dim=1)
        out_t, lse = torch.ops.aten._scaled_dot_product_flash_attention(
            q_t, k_t, v_t, 0.0, False, False, scale=scale
        )[:2]
        return out_t.transpose(1, 2), lse.reshape(1, H, Sq)

    raise ValueError(f"Unknown attention backend: {backend}")


def w2_select_attn_backend(device: torch.device, bf16_mod=None) -> str:
    """Auto-verify zero-copy GQA backends on strided Ulysses views & micro-benchmark on SM120."""
    global _SM120_ATTN_BACKEND, _SM120_LSE_MULT
    if _SM120_ATTN_BACKEND is not None:
        if bf16_mod is not None:
            bf16_mod._SELECTED_ATTN_BACKEND = _SM120_ATTN_BACKEND
            bf16_mod._SELECTED_LSE_MULT = _SM120_LSE_MULT
        return _SM120_ATTN_BACKEND

    forced = os.environ.get("MAGI2_ATTN_BACKEND", "").strip()
    zero_copy_cands = [
        "fa4",
        "fa2_fwd",
        "cudnn_gqa",
        "cudnn_expand",
        "aten_fa2_gqa",
        "aten_fa2_expand",
        "aten_eff_expand",
    ]
    fallback_cands = ["cudnn_gqa_ckv", "aten_fa2_gqa_ckv", "cudnn", "aten_fa2"]
    candidates = [forced] if forced else (zero_copy_cands + fallback_cands)

    # Calibrate on exact strided Ulysses split layout `[64, 10, 128].split((8, 1, 1), dim=1)` with `valid = 59`!
    g = torch.Generator(device="cpu").manual_seed(20261229)
    packed = torch.randn((64, 10, 128), generator=g, dtype=torch.float32).to(device=device, dtype=torch.bfloat16)
    qt_full, kt_full, vt_full = packed.split((8, 1, 1), dim=1)
    valid = 59
    qt, kt, vt = qt_full[:valid], kt_full[:valid], vt_full[:valid]
    st = torch.tensor([0.1, -0.2, 0.3, 0.0, -0.1, 0.25, 0.05, -0.15], device=device, dtype=torch.float32)
    ref = _exact_sinks_ref(qt, kt, vt, st)

    passing_zero_copy: list[tuple[str, float]] = []
    passing_fallback: list[tuple[str, float]] = []

    for cand in candidates:
        if not cand:
            continue
        try:
            out, lse = w2_run_raw_attn_lse(qt[None], kt[None], vt[None], cand)
            if out.shape != (1, valid, 8, 128) or out.dtype != torch.bfloat16:
                continue
            for mult in (1.0, 0.6931471805599453):
                w = torch.sigmoid(lse.reshape(8, valid).float().T * mult - st)
                y = (out[0].float() * w[..., None]).to(torch.bfloat16)
                cos = F.cosine_similarity(y.float().flatten(), ref.float().flatten(), dim=0).item()
                rel = ((y.float() - ref.float()).norm() / ref.float().norm()).item()
                if cos >= 0.99995 and rel <= 0.008:
                    # Also verify bit-exact determinism across two back-to-back calls
                    out2, lse2 = w2_run_raw_attn_lse(qt[None], kt[None], vt[None], cand)
                    if not (bool(torch.equal(out, out2)) and bool(torch.equal(lse, lse2))):
                        break
                    if cand in zero_copy_cands or forced:
                        passing_zero_copy.append((cand, mult))
                    else:
                        passing_fallback.append((cand, mult))
                    break
        except Exception:
            continue
        if passing_zero_copy and forced:
            break

    chosen_name = "upstream"
    chosen_mult = 1.0

    if len(passing_zero_copy) == 1:
        chosen_name, chosen_mult = passing_zero_copy[0]
    elif len(passing_zero_copy) > 1 and not torch.cuda.is_current_stream_capturing():
        # Fast 3-ms on-device micro-benchmark at S=4096 strided Ulysses layout to pick fastest SM120 kernel!
        try:
            bench_pack = torch.randn((4096, 10, 128), device=device, dtype=torch.bfloat16)
            qb, kb, vb = bench_pack.split((8, 1, 1), dim=1)
            qv_b, kv_b, vv_b = qb[None, :4091], kb[None, :4091], vb[None, :4091]
            best_ms = float("inf")
            for cand_name, cand_mult in passing_zero_copy:
                for _ in range(2):
                    _ = w2_run_raw_attn_lse(qv_b, kv_b, vv_b, cand_name)
                ev0 = torch.cuda.Event(enable_timing=True)
                ev1 = torch.cuda.Event(enable_timing=True)
                ev0.record()
                for _ in range(3):
                    _ = w2_run_raw_attn_lse(qv_b, kv_b, vv_b, cand_name)
                ev1.record()
                torch.cuda.synchronize(device)
                ms = ev0.elapsed_time(ev1) / 3.0
                if ms < best_ms:
                    best_ms = ms
                    chosen_name, chosen_mult = cand_name, cand_mult
            del bench_pack, qb, kb, vb, qv_b, kv_b, vv_b
        except Exception:
            chosen_name, chosen_mult = passing_zero_copy[0]
    elif passing_zero_copy:
        chosen_name, chosen_mult = passing_zero_copy[0]
    elif passing_fallback:
        chosen_name, chosen_mult = passing_fallback[0]

    _SM120_ATTN_BACKEND = chosen_name
    _SM120_LSE_MULT = chosen_mult
    if bf16_mod is not None:
        bf16_mod._SELECTED_ATTN_BACKEND = chosen_name
        bf16_mod._SELECTED_LSE_MULT = chosen_mult
    return chosen_name


def make_w2_attention_with_sinks(bf16_mod):
    def w2_attention_with_sinks(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        sinks: torch.Tensor,
        valid: int,
        upstream_fn=None,
    ) -> torch.Tensor:
        backend = w2_select_attn_backend(q.device, bf16_mod)
        if backend == "upstream":
            if upstream_fn is not None:
                return upstream_fn(q, k, v, sinks, valid)
            return _exact_sinks_ref(q[:valid], k[:valid], v[:valid], sinks)

        s_total, h_loc, d_dim = q.shape
        if valid == 0:
            return torch.zeros_like(q, memory_format=torch.contiguous_format)

        qv, kv, vv = q[None, :valid], k[None, :valid], v[None, :valid]
        try:
            out, lse = w2_run_raw_attn_lse(qv, kv, vv, backend)
        except Exception:
            for fb_b in ("aten_fa2_gqa", "cudnn_gqa", "aten_fa2_gqa_ckv", "aten_fa2"):
                try:
                    out, lse = w2_run_raw_attn_lse(qv, kv, vv, fb_b)
                    break
                except Exception:
                    continue
            else:
                raise

        ext = _get_sm120_ext(q.device)
        if (
            ext is not None
            and _OK_SINK
            and d_dim == 128
            and (h_loc % 8 == 0)
            and out.dtype == torch.bfloat16
            and lse.dtype == torch.float32
            and sinks.dtype == torch.float32
            and out.stride(-1) == 1
            and (out.stride(1) % 8 == 0)
            and (out.stride(2) % 8 == 0)
        ):
            s_contig = sinks if sinks.is_contiguous() else sinks.contiguous()
            return ext.sink_rescale_sm120(
                out, lse, s_contig, s_total, valid, _SM120_LSE_MULT, _use_pdl()
            )

        if h_loc == 8 and d_dim == 128 and out.stride(-1) == 1:
            y = torch.empty_like(q, memory_format=torch.contiguous_format)
            s_contig = sinks if sinks.is_contiguous() else sinks.contiguous()
            _sm120_sink_rescale_strided_kernel[(s_total,)](
                out,
                lse,
                s_contig,
                y,
                valid,
                _SM120_LSE_MULT,
                out.stride(1),
                out.stride(2),
                lse.stride(1),
                lse.stride(2),
            )
            return y

        weight = torch.sigmoid(lse.reshape(h_loc, valid).float().T * _SM120_LSE_MULT - sinks.float())
        z = (out[0].float() * weight[..., None]).to(q.dtype)
        if valid < s_total:
            z = torch.cat((z, z.new_zeros(s_total - valid, h_loc, d_dim)))
        return z

    return w2_attention_with_sinks


# ---------------------------------------------------------------------------
# 4. Fast Multi-Modality `GroupedLinear` Dispatcher (quantized FP8 + BF16 BF16)
# ---------------------------------------------------------------------------


def _f32_contig_param(owner: Any, cache_attr: str, t: torch.Tensor) -> torch.Tensor:
    if t.dtype == torch.float32 and t.is_contiguous():
        return t
    key = (t.data_ptr(), t._version)
    cached = getattr(owner, cache_attr, None)
    if cached is not None and cached[0] == key:
        return cached[1]
    val = t.float().contiguous()
    setattr(owner, cache_attr, (key, val))
    return val


def _fast_grouped_linear(gl, x: torch.Tensor, sizes: list[int]) -> torch.Tensor:
    # Delegate directly to `gl(x, sizes)`: composes seamlessly with SM120 grouped MoE single-launch `F.grouped_mm`
    # on BF16 BF16 AND SM120 quantized quantized W8A8/W8A16 FP8 + ZeRO-8 sharded `GroupedLinear` on quantized!
    return gl(x, sizes)


# ---------------------------------------------------------------------------
# 5. Plugin Installer / Uninstaller (`install_override` & `uninstall_override`)
# ---------------------------------------------------------------------------


def install_override(m, bf16_mod) -> None:
    """Install SM120 zero-copy GQA sinks attention, PDL HyperConnection, and zero-`x.float()` Attention."""
    if getattr(m, "_sm120_am_installed", False):
        return

    am_saved = {
        "m.attention_with_sinks": m.attention_with_sinks,
        "m.Attention.forward": m.Attention.forward,
        "m.HyperConnection.pre": m.HyperConnection.pre,
        "m.HyperConnection.post": m.HyperConnection.__dict__["post"],
        "bf16._run_raw_attn_lse": bf16_mod._run_raw_attn_lse,
        "bf16._select_attn_backend": bf16_mod._select_attn_backend,
        "bf16.fast_attention_with_sinks": bf16_mod.fast_attention_with_sinks,
    }
    m._sm120_am_saved = (bf16_mod, am_saved)

    orig_saved = getattr(m, "_sm120_bf16_saved", {})
    orig_attn_sinks = orig_saved.get("attention_with_sinks", m.attention_with_sinks)
    orig_mhc_pre = orig_saved.get("HyperConnection.pre", m.HyperConnection.pre)
    orig_mhc_post = orig_saved.get("HyperConnection.post", m.HyperConnection.post)
    if isinstance(orig_mhc_post, staticmethod):
        orig_mhc_post_fn = orig_mhc_post.__func__
    else:
        orig_mhc_post_fn = orig_mhc_post

    p_mod = m.parallel
    w2_sinks_fn = make_w2_attention_with_sinks(bf16_mod)

    bf16_mod._run_raw_attn_lse = w2_run_raw_attn_lse
    bf16_mod._select_attn_backend = lambda dev: w2_select_attn_backend(dev, bf16_mod)
    bf16_mod.fast_attention_with_sinks = w2_sinks_fn

    def direct_attention_with_sinks(
        q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, sinks: torch.Tensor, valid: int
    ) -> torch.Tensor:
        return w2_sinks_fn(q, k, v, sinks, valid, orig_attn_sinks)

    m.attention_with_sinks = direct_attention_with_sinks

    # --- 5a. SM120 PDL `HyperConnection.pre` & `HyperConnection.post` ---
    def sm120_mhc_pre(self, s: torch.Tensor, ctx):
        if (
            not s.is_cuda
            or not s.is_contiguous()
            or s.shape[0] == 0
            or s.shape[1] != 4
            or s.shape[2] != 6144
            or s.dtype != torch.bfloat16
            or self.proj.out_features != 24
        ):
            return orig_mhc_pre(self, s, ctx)

        T = s.shape[0]
        multi = self.proj.num_modality > 1
        t0 = ctx.sizes[0] if multi else 0
        t1 = (ctx.sizes[0] + ctx.sizes[1]) if multi else 0

        ext = _get_sm120_ext(s.device)
        if ext is not None and _OK_MHC_PRE and self.SINKHORN_ITERS == 20:
            w0, w1, w2 = _get_mhc_3slice_rowmajor(self)
            bias_c = self.bias if self.bias.is_contiguous() else self.bias.contiguous()
            return ext.mhc_pre_fused_sm120(
                s, w0, w1, w2, bias_c, t0, t1, self.EPS, 20, multi, _use_pdl()
            )

        # Tuned 1-launch multi-modality Triton fallback
        s_flat = s.view(T, 24576)
        h = torch.empty((T, 24), device=s.device, dtype=torch.float32)
        w0_t, w1_t, w2_t = bf16_mod._get_mhc_3slice_weights(self)
        BM = 16
        mhc_stages = 1 if torch.cuda.get_device_capability(s.device)[0] >= 12 else 2
        if not multi:
            tiles_tot = triton.cdiv(T, BM)
            _sm120_mhc_rms_proj_mm_kernel[(tiles_tot,)](
                s_flat, w0_t, w1_t, w2_t, self.bias, h, T, 0, 0, 0, 0,
                N=24576, OUT_F=24, BM=BM, BK=128, BN=32, MULTI=False, num_warps=4, num_stages=mhc_stages,
            )
        else:
            tl0 = triton.cdiv(t0, BM)
            tl1 = triton.cdiv(t1 - t0, BM)
            tl2 = triton.cdiv(T - t1, BM)
            tiles_tot = tl0 + tl1 + tl2
            if tiles_tot > 0:
                _sm120_mhc_rms_proj_mm_kernel[(tiles_tot,)](
                    s_flat, w0_t, w1_t, w2_t, self.bias, h, T, t0, t1, tl0, tl1,
                    N=24576, OUT_F=24, BM=BM, BK=128, BN=32, MULTI=True, num_warps=4, num_stages=mhc_stages,
                )

        pre_gate = torch.empty((T, 4), device=s.device, dtype=torch.bfloat16)
        post_gate = torch.empty((T, 4), device=s.device, dtype=torch.bfloat16)
        res = torch.empty((T, 4, 4), device=s.device, dtype=torch.bfloat16)
        bf16_mod._mhc_gates_sinkhorn_kernel[(triton.cdiv(T, 32),)](
            h, pre_gate, post_gate, res, T, self.EPS, self.SINKHORN_ITERS, 32, num_warps=1
        )
        mixed = torch.empty((T, 6144), device=s.device, dtype=torch.bfloat16)
        bf16_mod._mhc_mix_kernel[(T * 6,)](
            s, s, pre_gate, res, mixed, C=6144, POST=False, B=1024, num_warps=4, enable_fp_fusion=False
        )
        return post_gate, res, mixed

    def sm120_mhc_post(
        s: torch.Tensor, out: torch.Tensor, h_post: torch.Tensor, h_res: torch.Tensor
    ) -> torch.Tensor:
        if (
            not s.is_cuda
            or s.shape[0] == 0
            or s.shape[1] != 4
            or s.shape[2] != 6144
            or s.dtype != torch.bfloat16
            or not all(t.is_contiguous() for t in (s, out, h_post, h_res))
        ):
            return orig_mhc_post_fn(s, out, h_post, h_res)

        ext = _get_sm120_ext(s.device)
        if ext is not None and _OK_MHC_POST:
            return ext.mhc_post_mix_sm120(s, out, h_post, h_res, _use_pdl())

        result = torch.empty_like(s)
        bf16_mod._mhc_mix_kernel[(s.shape[0] * 6,)](
            s, out, h_post, h_res, result, C=6144, POST=True, B=1024, num_warps=4, enable_fp_fusion=False
        )
        return result

    m.HyperConnection.pre = sm120_mhc_pre
    m.HyperConnection.post = staticmethod(sm120_mhc_post)

    # Pre-warm SM120 CUDA extension safely ONLY when CUDA is already initialized on this rank
    if torch.cuda.is_available() and torch.cuda.is_initialized():
        try:
            _get_sm120_ext(torch.device("cuda", torch.cuda.current_device()))
        except Exception:
            pass

    # --- 5b. Composable SM120 Stage Helpers for SM120 dual-stream overlap Dual-Stream Overlap Synergy ---
    def _w2_prenorm_stage(attn_self, x_in: torch.Tensor, ctx) -> torch.Tensor:
        rows = x_in.shape[0]
        if (
            rows > 0
            and x_in.is_cuda
            and x_in.dtype == torch.bfloat16
            and x_in.is_contiguous()
            and x_in.shape[1] == 6144
        ):
            ext = _get_sm120_ext(x_in.device)
            if ext is not None and _OK_ATTN_GATE and getattr(attn_self.pre_norm, "weight", None) is not None:
                multi_norm = attn_self.pre_norm.num_modality > 1
                t0 = getattr(ctx, "t0", ctx.sizes[0]) if multi_norm else 0
                t1 = getattr(ctx, "t1", ctx.sizes[0] + ctx.sizes[1]) if multi_norm else 0
                nw_c = _f32_contig_param(attn_self.pre_norm, "_sm120_am_nw_f32", attn_self.pre_norm.weight)
                return ext.attn_prenorm_only_sm120(
                    x_in, nw_c, t0, t1, attn_self.pre_norm.eps, multi_norm, _use_pdl()
                )
        return attn_self.pre_norm(x_in, ctx.sizes)

    def _sm120_linear_g_into(
        attn_self, x_norm: torch.Tensor, ctx, g_out: Optional[torch.Tensor] = None, allow_pdl: bool = False
    ) -> torch.Tensor:
        rows = x_norm.shape[0]
        if (
            rows > 0
            and x_norm.is_cuda
            and x_norm.dtype == torch.bfloat16
            and x_norm.is_contiguous()
            and x_norm.shape[1] == 6144
            and getattr(attn_self.linear_g, "weight", None) is not None
            and attn_self.linear_g.out_features == 64
        ):
            if g_out is None or g_out.shape != (rows, 64) or g_out.dtype != torch.float32 or not g_out.is_contiguous():
                g_out = torch.empty((rows, 64), device=x_norm.device, dtype=torch.float32)
            multi_gate = attn_self.linear_g.num_modality > 1
            t0 = getattr(ctx, "t0", ctx.sizes[0]) if multi_gate else 0
            t1 = getattr(ctx, "t1", ctx.sizes[0] + ctx.sizes[1]) if multi_gate else 0
            ext = _get_sm120_ext(x_norm.device)
            if ext is not None and _OK_ATTN_GATE:
                wg0, wg1, wg2 = _get_linear_g_3slice_rowmajor(attn_self.linear_g)
                return ext.attn_linear_g_only_sm120(
                    x_norm, wg0, wg1, wg2, g_out, t0, t1, multi_gate, allow_pdl and _use_pdl()
                )
            wg0_t, wg1_t, wg2_t = _get_linear_g_3slice_colmajor(attn_self.linear_g)
            BM = 32
            lg_stages = 1 if torch.cuda.get_device_capability(x_norm.device)[0] >= 12 else 2
            if not multi_gate:
                _sm120_linear_g_3slice_mm_kernel[(triton.cdiv(rows, BM),)](
                    x_norm, wg0_t, wg1_t, wg2_t, g_out, rows, 0, 0, 0, 0,
                    K_DIM=6144, OUT_F=64, BM=BM, BK=64, MULTI=False, num_warps=4, num_stages=lg_stages,
                )
            else:
                tl0 = triton.cdiv(t0, BM)
                tl1 = triton.cdiv(t1 - t0, BM)
                tl2 = triton.cdiv(rows - t1, BM)
                tot_tl = tl0 + tl1 + tl2
                if tot_tl > 0:
                    _sm120_linear_g_3slice_mm_kernel[(tot_tl,)](
                        x_norm, wg0_t, wg1_t, wg2_t, g_out, rows, t0, t1, tl0, tl1,
                        K_DIM=6144, OUT_F=64, BM=BM, BK=64, MULTI=True, num_warps=4, num_stages=lg_stages,
                    )
            return g_out

        g = attn_self.linear_g(x_norm.float(), ctx.sizes)
        return g if g.is_contiguous() else g.contiguous()

    def _sm120_rope_pack_into(
        attn_self,
        qkv: torch.Tensor,
        rope_c: torch.Tensor,
        ctx,
        send: torch.Tensor,
        ws: int,
        allow_pdl: bool = False,
    ) -> bool:
        rows = qkv.shape[0]
        r_dim = rope_c.shape[-1]
        multi_qk = attn_self.q_norm.num_modality > 1
        m1 = getattr(ctx, "t0", ctx.sizes[0]) if multi_qk else 0
        m2 = getattr(ctx, "t1", ctx.sizes[0] + ctx.sizes[1]) if multi_qk else 0
        ext = _get_sm120_ext(qkv.device)
        if ext is not None and _OK_ROPE_PACK and ws in (1, 2, 4, 8) and r_dim in (96, 128):
            rope_f = rope_c if (rope_c.dtype == torch.float32 and rope_c.is_contiguous()) else rope_c.float().contiguous()
            wq_c = _f32_contig_param(attn_self.q_norm, "_sm120_am_wq_f32", attn_self.q_norm.weight)
            wk_c = _f32_contig_param(attn_self.k_norm, "_sm120_am_wk_f32", attn_self.k_norm.weight)
            inv_c = ctx.inv_perm if ctx.inv_perm.is_contiguous() else ctx.inv_perm.contiguous()
            ext.rms_rope_pack_out_sm120(
                qkv, wq_c, wk_c, inv_c, rope_f, send, ws, m1, m2, attn_self.q_norm.eps, multi_qk, allow_pdl and _use_pdl()
            )
            return True
        if ws == 8 and r_dim in (96, 128):
            bf16_mod._rms_rope_pack_kernel[(rows, 8)](
                qkv,
                attn_self.q_norm.weight,
                attn_self.k_norm.weight,
                ctx.inv_perm,
                rope_c,
                send,
                rows,
                m1,
                m2,
                attn_self.q_norm.eps,
                multi_qk,
                r_dim,
                num_warps=4,
                enable_fp_fusion=False,
            )
            return True
        return False

    def _w2_receive_gate_into(
        back: torch.Tensor, g: torch.Tensor, perm: torch.Tensor, y: torch.Tensor, rows: int, ws: int
    ) -> bool:
        ext = _get_sm120_ext(back.device)
        if ext is not None and _OK_RECV and ws in (1, 2, 4, 8):
            perm_c = perm if perm.is_contiguous() else perm.contiguous()
            g_c = g if (g.dtype == torch.float32 and g.is_contiguous()) else g.float().contiguous()
            ext.receive_gate_out_sm120(back, g_c, perm_c, y, rows, ws, _use_pdl())
            return True
        if ws == 8:
            bf16_mod._receive_gate_kernel[(rows, 8)](back, g, perm, y, rows)
            return True
        return False

    m._sm120_am_attn_ops = {
        "prenorm": _w2_prenorm_stage,
        "linear_g_into": _sm120_linear_g_into,
        "rope_pack_into": _sm120_rope_pack_into,
        "receive_gate_into": _w2_receive_gate_into,
    }

    # --- 5c. Zero-`x.float()` Fused Multi-Modality `Attention.forward` ---
    def w2_attn_forward(self, x_in: torch.Tensor, rope: torch.Tensor, ctx) -> torch.Tensor:
        rows, H, G, D = x_in.shape[0], self.num_heads_q, self.num_heads_kv, self.head_dim
        ws = p_mod.world_size()

        if (
            not x_in.is_cuda
            or rows == 0
            or x_in.dtype != torch.bfloat16
            or not x_in.is_contiguous()
            or x_in.shape[1] != 6144
            or (H, G, D) != (64, 8, 128)
        ):
            x = self.pre_norm(x_in, ctx.sizes)
            g = self.linear_g(x.float(), ctx.sizes)
            qkv = _fast_grouped_linear(self.linear_qkv, x, ctx.sizes)
            q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=1)
            q = m.apply_rope(self.q_norm(q.reshape(rows, H, D), ctx.sizes)[ctx.inv_perm], rope)
            k = m.apply_rope(self.k_norm(k.reshape(rows, G, D), ctx.sizes)[ctx.inv_perm], rope)
            v = v.reshape(rows, G, D)[ctx.inv_perm]
            q, k, v = p_mod.seq_to_head(q), p_mod.seq_to_head(k), p_mod.seq_to_head(v)
            sinks = self.sinks.chunk(ws, dim=-1)[p_mod.rank()]
            raw = w2_sinks_fn(q, k, v, sinks, ctx.valid, orig_attn_sinks)
            out = p_mod.head_to_seq(raw)
            gate = torch.sigmoid(g).view(rows, H)
            out = (out[ctx.perm].float() * gate.float()[..., None]).flatten(1).bfloat16()
            return _fast_grouped_linear(self.linear_proj, out, ctx.sizes)

        ext = _get_sm120_ext(x_in.device)
        pdl = _use_pdl()
        multi_norm = self.pre_norm.num_modality > 1
        multi_gate = self.linear_g.num_modality > 1
        t0 = ctx.sizes[0] if (multi_norm or multi_gate) else 0
        t1 = (ctx.sizes[0] + ctx.sizes[1]) if (multi_norm or multi_gate) else 0

        # 1) 1-Pass RMSNorm(6144) + L2-Hot 3-Slice BF16 Tensor Core `linear_g` (ZERO `x.float()`!)
        if ext is not None and _OK_ATTN_GATE and self.linear_g.weight is not None:
            wg0, wg1, wg2 = _get_linear_g_3slice_rowmajor(self.linear_g)
            nw = self.pre_norm.weight
            nw_c = nw if nw.is_contiguous() else nw.contiguous()
            x, g = ext.attn_prenorm_gate_sm120(
                x_in, nw_c, wg0, wg1, wg2, t0, t1, self.pre_norm.eps, multi_norm, multi_gate, pdl
            )
        else:
            x = self.pre_norm(x_in, ctx.sizes)
            if self.linear_g.weight is not None:
                wg0_t, wg1_t, wg2_t = _get_linear_g_3slice_colmajor(self.linear_g)
                g = torch.empty((rows, 64), device=x.device, dtype=torch.float32)
                BM = 32
                lg_stages = 1 if torch.cuda.get_device_capability(x.device)[0] >= 12 else 2
                if not multi_gate:
                    _sm120_linear_g_3slice_mm_kernel[(triton.cdiv(rows, BM),)](
                        x, wg0_t, wg1_t, wg2_t, g, rows, 0, 0, 0, 0,
                        K_DIM=6144, OUT_F=64, BM=BM, BK=64, MULTI=False, num_warps=4, num_stages=lg_stages,
                    )
                else:
                    tl0 = triton.cdiv(t0, BM)
                    tl1 = triton.cdiv(t1 - t0, BM)
                    tl2 = triton.cdiv(rows - t1, BM)
                    tot_tl = tl0 + tl1 + tl2
                    if tot_tl > 0:
                        _sm120_linear_g_3slice_mm_kernel[(tot_tl,)](
                            x, wg0_t, wg1_t, wg2_t, g, rows, t0, t1, tl0, tl1,
                            K_DIM=6144, OUT_F=64, BM=BM, BK=64, MULTI=True, num_warps=4, num_stages=lg_stages,
                        )
            else:
                g = self.linear_g(x.float(), ctx.sizes)

        # 2) Multi-modality QKV projection (BF16 BF16 cuBLAS or quantized W8A8 FP8)
        x_dev = x_in.device
        qkv = _fast_grouped_linear(self.linear_qkv, x, ctx.sizes)
        del x

        # 3) Fused Q/K RMSNorm + RoPE + inv_perm + Ulysses Send Pack
        r_dim = rope.shape[-1]
        multi_qk = self.q_norm.num_modality > 1
        m1 = ctx.sizes[0] if multi_qk else 0
        m2 = (ctx.sizes[0] + ctx.sizes[1]) if multi_qk else 0

        if ext is not None and _OK_ROPE_PACK and ws in (1, 2, 4, 8) and r_dim in (96, 128):
            rope_c = rope if (rope.is_contiguous() and rope.dtype == torch.float32) else rope.float().contiguous()
            wq_c = self.q_norm.weight if self.q_norm.weight.is_contiguous() else self.q_norm.weight.contiguous()
            wk_c = self.k_norm.weight if self.k_norm.weight.is_contiguous() else self.k_norm.weight.contiguous()
            inv_c = ctx.inv_perm if ctx.inv_perm.is_contiguous() else ctx.inv_perm.contiguous()
            send = ext.rms_rope_pack_sm120(
                qkv, wq_c, wk_c, inv_c, rope_c, ws, m1, m2, self.q_norm.eps, multi_qk, pdl
            )
            del qkv
            if ws > 1:
                recv = torch.empty_like(send)
                dist.all_to_all_single(recv, send)
            else:
                recv = send
            del send
            h_loc, g_loc = 64 // ws, 8 // ws
            q, k, v = recv.view(ws * rows, h_loc + 2 * g_loc, 128).split((h_loc, g_loc, g_loc), dim=1)
            sinks = self.sinks.chunk(ws, dim=-1)[p_mod.rank()]
            raw = w2_sinks_fn(q, k, v, sinks, ctx.valid, orig_attn_sinks)
            del recv, q, k, v
            raw_c = raw if raw.is_contiguous() else raw.contiguous()
            if ws > 1:
                back = torch.empty_like(raw_c, memory_format=torch.contiguous_format)
                dist.all_to_all_single(back, raw_c)
                del raw, raw_c
            else:
                back = raw_c
            if _OK_RECV:
                perm_c = ctx.perm if ctx.perm.is_contiguous() else ctx.perm.contiguous()
                y = ext.receive_gate_sm120(back, g, perm_c, rows, ws, pdl)
                del back, g
                return _fast_grouped_linear(self.linear_proj, y, ctx.sizes)

            # Fallback receive gate if _OK_RECV disabled
            if ws == 8:
                y = torch.empty((rows, 8192), device=x_dev, dtype=torch.bfloat16)
                bf16_mod._receive_gate_kernel[(rows, 8)](back, g, ctx.perm, y, rows)
                del back, g
                return _fast_grouped_linear(self.linear_proj, y, ctx.sizes)
            unperm = back.view(ws, rows, h_loc, 128).transpose(0, 1).reshape(rows, 64, 128)[ctx.perm]
            del back
            y = (unperm.float() * torch.sigmoid(g)[..., None]).flatten(1).bfloat16()
            del unperm, g
            return _fast_grouped_linear(self.linear_proj, y, ctx.sizes)

        # Triton ws == 8 fast path fallback
        if ws == 8 and r_dim in (96, 128):
            send = qkv.new_empty((8, rows, 10, 128))
            bf16_mod._rms_rope_pack_kernel[(rows, 8)](
                qkv,
                self.q_norm.weight,
                self.k_norm.weight,
                ctx.inv_perm,
                rope.contiguous(),
                send,
                rows,
                m1,
                m2,
                self.q_norm.eps,
                multi_qk,
                r_dim,
                num_warps=4,
                enable_fp_fusion=False,
            )
            del qkv
            recv = torch.empty_like(send)
            dist.all_to_all_single(recv, send)
            del send
            q, k, v = recv.view(8 * rows, 10, 128).split((8, 1, 1), dim=1)
            sinks = self.sinks.chunk(8, dim=-1)[p_mod.rank()]
            raw = w2_sinks_fn(q, k, v, sinks, ctx.valid, orig_attn_sinks)
            del recv, q, k, v
            raw_c = raw if raw.is_contiguous() else raw.contiguous()
            back = torch.empty_like(raw_c, memory_format=torch.contiguous_format)
            dist.all_to_all_single(back, raw_c)
            del raw, raw_c
            y = torch.empty((rows, 8192), device=x_dev, dtype=torch.bfloat16)
            bf16_mod._receive_gate_kernel[(rows, 8)](back, g, ctx.perm, y, rows)
            del back, g
            return _fast_grouped_linear(self.linear_proj, y, ctx.sizes)

        # General ws fallback
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=1)
        q = m.apply_rope(self.q_norm(q.reshape(rows, H, D), ctx.sizes)[ctx.inv_perm], rope)
        k = m.apply_rope(self.k_norm(k.reshape(rows, G, D), ctx.sizes)[ctx.inv_perm], rope)
        v = v.reshape(rows, G, D)[ctx.inv_perm]
        if ws > 1:
            h_loc, g_loc = H // ws, G // ws
            send = torch.cat([t_v.view(rows, ws, -1, D).transpose(0, 1) for t_v in (q, k, v)], dim=2).contiguous()
            recv = torch.empty_like(send)
            dist.all_to_all_single(recv, send)
            q, k, v = recv.view(ws * rows, h_loc + 2 * g_loc, D).split((h_loc, g_loc, g_loc), dim=1)
        sinks = self.sinks.chunk(ws, dim=-1)[p_mod.rank()]
        raw = w2_sinks_fn(q, k, v, sinks, ctx.valid, orig_attn_sinks)
        out = p_mod.head_to_seq(raw)
        gate = torch.sigmoid(g).view(rows, H)
        out = (out[ctx.perm].float() * gate.float()[..., None]).flatten(1).bfloat16()
        return _fast_grouped_linear(self.linear_proj, out, ctx.sizes)

    m.Attention.forward = w2_attn_forward
    m._sm120_am_installed = True


def uninstall_override(m) -> None:
    """Cleanly restore previous attributes for reference parity reference passes."""
    saved_pair = getattr(m, "_sm120_am_saved", None)
    if not saved_pair:
        return
    bf16_mod, am_saved = saved_pair
    m.attention_with_sinks = am_saved["m.attention_with_sinks"]
    m.Attention.forward = am_saved["m.Attention.forward"]
    m.HyperConnection.pre = am_saved["m.HyperConnection.pre"]
    m.HyperConnection.post = am_saved["m.HyperConnection.post"]
    bf16_mod._run_raw_attn_lse = am_saved["bf16._run_raw_attn_lse"]
    bf16_mod._select_attn_backend = am_saved["bf16._select_attn_backend"]
    bf16_mod.fast_attention_with_sinks = am_saved["bf16.fast_attention_with_sinks"]
    m._sm120_am_attn_ops = None
    m._sm120_am_saved = None
    m._sm120_am_installed = False
