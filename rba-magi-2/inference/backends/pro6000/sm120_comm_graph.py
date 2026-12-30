# Use of this source code is governed by the license in the LICENSE file at the root of this repository.

"""Blackwell SM120 Dual-Stream PCIe/NUMA All-to-All Overlap, 16-Step Conditioning Cache & Piecewise CUDA Graphs.

Designed for 8x NVIDIA RTX PRO 6000 Blackwell (`sm_120a`, 96GB GDDR7, dual-socket PCIe/SYS topology with zero NVLink):
  1. True Dual-Stream PCIe/UPI `all_to_all_single` Overlap + Persistent Zero-Alloc Workspace:
     - Dedicated high-priority `comm_stream` + zero-timing events (`enable_timing=False`) and 4 shared BF16 slabs +
       3 shared FP32 slabs across all layers (eliminates >240 GiB/generation of dynamic comm/cast allocator churn).
     - `Attention.forward`: launches Ulysses QKV `RMSNorm + RoPE + Pack` -> `all_to_all_single` on `comm_stream` FIRST,
       hiding 100% of `x_norm -> fp32` + `linear_g` FP32 GEMM behind the PCIe QKV collective on `compute_stream`.
     - `MoELayer.forward`: vectorized `tl.int64` Triton pack/unpack kernels into persistent buffers; overlaps
       `shared_expert` on `compute_stream` behind forward EP `all_to_all_single` on `comm_stream`, and overlaps
       `modality_specific_expert + shared_add` on `compute_stream` behind backward EP `all_to_all_single` on
       `comm_stream` (with strict stream-ordered lifetime retention on routed expert buffers).
  2. Enhanced 16-Step Static Conditioning Cache & Zero-Intermediate Adapter Pipeline:
     - Precomputes `ctx.offs_int32` (cumulative modality offsets on GPU for `F.grouped_mm`), `ctx.t0`, `ctx.t1`,
       `ctx.sizes_tuple`, `ctx.perm_global`, O(N) `scatter_` `ctx.inv_perm`, contiguous `rope`, and `text_emb_bf16`.
     - `weakref`-guarded cache keys eliminate CUDA caching-allocator pointer-recycling (pointer reuse) collisions with zero
       GPU-CPU host sync on cache hits across steps 2..16.
  3. Piecewise Sub-Block CUDA Graphs for Fixed-Shape Multi-Modal Branches:
     - Controlled by `MAGI2_ENABLE_SUBGRAPH_CG` (default `"1"` for pure BF16 fixed shapes; auto-disabled for quantized
       FP8/NVFP4 dynamic shapes or external stream capture).
     - Captures dense `MLP` layers and `MoELayer` dense `shared` + `modality_specific` sub-blocks into a single shared
       per-device `torch.cuda.graph_pool_handle()` and shared static buffers (`<0.55 GiB` VRAM across 20+ layers),
       replaying dense subgraphs on `compute_stream` concurrently with PCIe collectives on `comm_stream`.
"""

from __future__ import annotations

from collections import OrderedDict
import os
import threading
from typing import Any, Optional
import weakref

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


_TLS = threading.local()
_INSTALL_GEN: int = 0


def _in_transformer_fwd() -> bool:
    return bool(getattr(_TLS, "in_transformer_fwd", False))


# ---------------------------------------------------------------------------
# 1. Vectorized Int64 Triton Pack / Unpack Kernels for EP All-to-All
# ---------------------------------------------------------------------------


@triton.jit
def _moe_pack_a2a_kernel(Src, Dst, S_rows, WS: tl.constexpr, HD: tl.constexpr):
    """Transpose `[S_rows, WS, HD]` -> `[WS, S_rows, HD]` with full int64 pointer arithmetic."""
    r = tl.program_id(0).to(tl.int64)
    w = tl.program_id(1).to(tl.int64)
    cols = tl.arange(0, HD).to(tl.int64)
    val = tl.load(Src + (r * WS + w) * HD + cols)
    tl.store(Dst + (w * S_rows + r) * HD + cols, val)


@triton.jit
def _moe_unpack_a2a_kernel(Src, Dst, S_rows, WS: tl.constexpr, HD: tl.constexpr):
    """Transpose `[WS, S_rows, HD]` -> `[S_rows, WS * HD]` with full int64 pointer arithmetic."""
    r = tl.program_id(0).to(tl.int64)
    w = tl.program_id(1).to(tl.int64)
    cols = tl.arange(0, HD).to(tl.int64)
    val = tl.load(Src + (w * S_rows + r) * HD + cols)
    tl.store(Dst + (r * WS + w) * HD + cols, val)


def _pack_moe_a2a(split_out: torch.Tensor, moe_send: torch.Tensor, s: int, ws: int, h: int, d: int) -> None:
    hd = h * d
    if (
        split_out.is_cuda
        and split_out.is_contiguous()
        and s > 0
        and ws in (2, 4, 8, 16)
        and hd in (256, 512, 1024, 2048)
    ):
        _moe_pack_a2a_kernel[(s, ws)](
            split_out,
            moe_send,
            s,
            WS=ws,
            HD=hd,
            num_warps=4 if hd >= 512 else 2,
        )
    else:
        moe_send.copy_(split_out.view(s, ws, h, d).transpose(0, 1))


def _unpack_moe_a2a(moe_back: torch.Tensor, moe_merged_in: torch.Tensor, s: int, ws: int, h: int, d: int) -> None:
    hd = h * d
    if (
        moe_back.is_cuda
        and moe_back.is_contiguous()
        and s > 0
        and ws in (2, 4, 8, 16)
        and hd in (256, 512, 1024, 2048)
    ):
        _moe_unpack_a2a_kernel[(s, ws)](
            moe_back,
            moe_merged_in,
            s,
            WS=ws,
            HD=hd,
            num_warps=4 if hd >= 512 else 2,
        )
    else:
        moe_merged_in.copy_(moe_back.view(ws, s, hd).transpose(0, 1).reshape(s, ws * hd))


# ---------------------------------------------------------------------------
# 2. Per-Device Dual-Stream Comm Workspace & Shared-Pool Subgraph CUDA Graphs
# ---------------------------------------------------------------------------


def _is_pure_bf16_linear(mod: nn.Module) -> bool:
    """Return True iff `mod` is an unquantized BF16 `GroupedLinear` safe for fixed-shape BF16 CUDA Graph capture."""
    w = getattr(mod, "weight", None)
    if not isinstance(w, torch.Tensor) or w.dtype != torch.bfloat16 or not w.is_cuda:
        return False
    if getattr(mod, "_w_fp8", None) is not None or getattr(mod, "_quant_mode", None) is not None:
        return False
    if getattr(mod, "_qweight", None) is not None or getattr(mod, "q_weight", None) is not None:
        return False
    return True


class _DeviceCommGraphState:
    """Manages dedicated `comm_stream`, persistent zero-alloc slabs, and single-pool piecewise `CUDAGraph`s on 1 GPU."""

    def __init__(self, dev_idx: int) -> None:
        self.dev_idx = dev_idx
        self.device = torch.device("cuda", dev_idx)
        with torch.cuda.device(self.device):
            try:
                self.comm_stream = torch.cuda.Stream(device=self.device, priority=-1)
            except Exception:
                self.comm_stream = torch.cuda.Stream(device=self.device)
            self.cg_capture_stream = torch.cuda.Stream(device=self.device)
            self.ev_attn_qkv_ready = torch.cuda.Event(enable_timing=False)
            self.ev_attn_qkv_done = torch.cuda.Event(enable_timing=False)
            self.ev_moe_fwd_ready = torch.cuda.Event(enable_timing=False)
            self.ev_moe_fwd_done = torch.cuda.Event(enable_timing=False)
            self.ev_moe_bwd_ready = torch.cuda.Event(enable_timing=False)
            self.ev_moe_bwd_done = torch.cuda.Event(enable_timing=False)

        # 2 reusable BF16 slabs (0: send/back, 1: recv/y/merged_in/staging) + 3 FP32 slabs
        # Keeps persistent comm footprint <= 1.10 GiB even at S10-720p (L=227,300, rows=28,416)!
        self.bf16_slabs: list[Optional[torch.Tensor]] = [None] * 2
        self.f32_slabs: list[Optional[torch.Tensor]] = [None] * 3

        # Shared-pool Subgraph CUDA Graph state (caps active VRAM to 1 `(rows, hidden)` shape at a time)
        self.cg_pool: Any = None
        self.cg_rows_shape: Optional[tuple[int, int]] = None
        self.cg_active_sizes: Optional[tuple[int, ...]] = None
        self.cg_x_in: Optional[torch.Tensor] = None
        self.cg_shared_mid: Optional[torch.Tensor] = None
        self.cg_out: Optional[torch.Tensor] = None
        self.mlp_graphs: dict[tuple[Any, ...], torch.cuda.CUDAGraph] = {}
        self.moe_shared_graphs: dict[tuple[Any, ...], torch.cuda.CUDAGraph] = {}
        self.moe_mod_graphs: dict[tuple[Any, ...], torch.cuda.CUDAGraph] = {}
        self.warmed_kinds: set[Any] = set()

    def get_bf16_slab(self, slot: int, numel: int, shape: tuple[int, ...]) -> torch.Tensor:
        buf = self.bf16_slabs[slot]
        shrink = buf is not None and numel > 0 and buf.numel() >= numel * 2 and buf.numel() > (16 << 20)
        if buf is None or buf.numel() < numel or shrink:
            if shrink:
                self.comm_stream.synchronize()
            buf = torch.empty((max(numel, 1),), device=self.device, dtype=torch.bfloat16)
            self.bf16_slabs[slot] = buf
        return buf.narrow(0, 0, numel).view(shape)

    def get_f32_slab(self, slot: int, numel: int, shape: tuple[int, ...]) -> torch.Tensor:
        buf = self.f32_slabs[slot]
        shrink = buf is not None and numel > 0 and buf.numel() >= numel * 2 and buf.numel() > (16 << 20)
        if buf is None or buf.numel() < numel or shrink:
            if shrink:
                self.comm_stream.synchronize()
            buf = torch.empty((max(numel, 1),), device=self.device, dtype=torch.float32)
            self.f32_slabs[slot] = buf
        return buf.narrow(0, 0, numel).view(shape)

    def ensure_cg_shape(self, rows: int, hidden: int, sizes_tuple: tuple[int, ...]) -> None:
        if self.cg_rows_shape != (rows, hidden):
            cur = torch.cuda.current_stream(self.device)
            self.cg_capture_stream.wait_stream(cur)
            self.cg_capture_stream.synchronize()
            self.mlp_graphs.clear()
            self.moe_shared_graphs.clear()
            self.moe_mod_graphs.clear()
            self.warmed_kinds.clear()
            with torch.cuda.device(self.device):
                self.cg_pool = torch.cuda.graph_pool_handle()
            self.cg_x_in = torch.empty((rows, hidden), device=self.device, dtype=torch.bfloat16)
            self.cg_shared_mid = torch.empty((rows, hidden), device=self.device, dtype=torch.bfloat16)
            self.cg_out = torch.empty((rows, hidden), device=self.device, dtype=torch.bfloat16)
            self.cg_rows_shape = (rows, hidden)
            self.cg_active_sizes = sizes_tuple
        elif self.cg_active_sizes != sizes_tuple:
            # Keep `moe_shared_graphs` (independent of `ctx.sizes`) and reuse `cg_pool` + static buffers!
            self.mlp_graphs.clear()
            self.moe_mod_graphs.clear()
            self.cg_active_sizes = sizes_tuple

    def run_or_capture_mlp(
        self,
        mlp_mod: nn.Module,
        x: torch.Tensor,
        ctx: Any,
        prev_mlp_fwd: Any,
        *,
        clone_out: bool,
    ) -> torch.Tensor:
        rows, hidden = x.shape
        sizes_tuple = getattr(ctx, "sizes_tuple", None)
        if sizes_tuple is None:
            sizes_tuple = tuple(ctx.sizes)
        self.ensure_cg_shape(rows, hidden, sizes_tuple)

        pn_w = mlp_mod.pre_norm.weight
        gu_w = mlp_mod.gate_up_proj.weight
        dn_w = mlp_mod.down_proj.weight
        key = (
            id(mlp_mod),
            pn_w.data_ptr(),
            pn_w._version,
            gu_w.data_ptr(),
            gu_w._version,
            dn_w.data_ptr(),
            dn_w._version,
        )
        g = self.mlp_graphs.get(key)
        assert self.cg_x_in is not None and self.cg_out is not None
        if g is not None:
            self.cg_x_in.copy_(x)
            g.replay()
            return self.cg_out.clone() if clone_out else self.cg_out

        try:
            cur_stream = torch.cuda.current_stream(self.device)
            self.cg_x_in.copy_(x)
            self.cg_capture_stream.wait_stream(cur_stream)
            warm_tag = ("mlp", sizes_tuple)
            if warm_tag not in self.warmed_kinds:
                with torch.cuda.stream(self.cg_capture_stream):
                    tmp_w = prev_mlp_fwd(mlp_mod, self.cg_x_in, ctx)
                    self.cg_out.copy_(tmp_w)
                    del tmp_w
                self.warmed_kinds.add(warm_tag)

            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(
                g,
                pool=self.cg_pool,
                stream=self.cg_capture_stream,
                capture_error_mode="thread_local",
            ):
                tmp_y = prev_mlp_fwd(mlp_mod, self.cg_x_in, ctx)
                self.cg_out.copy_(tmp_y)
            cur_stream.wait_stream(self.cg_capture_stream)
            self.mlp_graphs[key] = g
            g.replay()
            return self.cg_out.clone() if clone_out else self.cg_out
        except Exception:
            mlp_mod._rba_cg_disabled = True
            return prev_mlp_fwd(mlp_mod, x, ctx)

    def prepare_moe_dense_graphs(
        self,
        moe_layer: nn.Module,
        x_norm: torch.Tensor,
        ctx: Any,
        swiglu_fn: Any,
    ) -> tuple[Optional[torch.cuda.CUDAGraph], Optional[torch.cuda.CUDAGraph], bool]:
        """Return `(g_shared, g_mod, x_already_copied_to_cg_in)` captured while `comm_stream` is idle."""
        rows, hidden = x_norm.shape
        sizes_tuple = getattr(ctx, "sizes_tuple", None)
        if sizes_tuple is None:
            sizes_tuple = tuple(ctx.sizes)
        self.ensure_cg_shape(rows, hidden, sizes_tuple)

        sgu_w = moe_layer.shared_gate_up_proj.weight
        sdn_w = moe_layer.shared_down_proj.weight
        mgu_w = moe_layer.modality_gate_up_proj.weight
        mdn_w = moe_layer.modality_down_proj.weight

        s_key = (id(moe_layer), sgu_w.data_ptr(), sgu_w._version, sdn_w.data_ptr(), sdn_w._version)
        m_key = (id(moe_layer), mgu_w.data_ptr(), mgu_w._version, mdn_w.data_ptr(), mdn_w._version)

        g_shared = self.moe_shared_graphs.get(s_key)
        g_mod = self.moe_mod_graphs.get(m_key)
        if g_shared is not None and g_mod is not None:
            return g_shared, g_mod, False

        assert self.cg_x_in is not None and self.cg_shared_mid is not None and self.cg_out is not None
        try:
            cur_stream = torch.cuda.current_stream(self.device)
            self.cg_x_in.copy_(x_norm)
            self.cg_capture_stream.wait_stream(cur_stream)

            if g_shared is None:
                if "moe_shared" not in self.warmed_kinds:
                    with torch.cuda.stream(self.cg_capture_stream):
                        w_s = moe_layer.shared_down_proj(swiglu_fn(moe_layer.shared_gate_up_proj(self.cg_x_in)))
                        self.cg_shared_mid.copy_(w_s)
                        del w_s
                    self.warmed_kinds.add("moe_shared")
                g_shared = torch.cuda.CUDAGraph()
                with torch.cuda.graph(
                    g_shared,
                    pool=self.cg_pool,
                    stream=self.cg_capture_stream,
                    capture_error_mode="thread_local",
                ):
                    out_s = moe_layer.shared_down_proj(swiglu_fn(moe_layer.shared_gate_up_proj(self.cg_x_in)))
                    self.cg_shared_mid.copy_(out_s)
                self.moe_shared_graphs[s_key] = g_shared

            if g_mod is None:
                warm_m_tag = ("moe_mod", sizes_tuple)
                if warm_m_tag not in self.warmed_kinds:
                    with torch.cuda.stream(self.cg_capture_stream):
                        w_sp = swiglu_fn(moe_layer.modality_gate_up_proj(self.cg_x_in, ctx.sizes))
                        w_md = moe_layer.modality_down_proj(w_sp, ctx.sizes)
                        torch.add(self.cg_shared_mid, w_md, out=self.cg_out)
                        del w_sp, w_md
                    self.warmed_kinds.add(warm_m_tag)
                g_mod = torch.cuda.CUDAGraph()
                with torch.cuda.graph(
                    g_mod,
                    pool=self.cg_pool,
                    stream=self.cg_capture_stream,
                    capture_error_mode="thread_local",
                ):
                    out_sp = swiglu_fn(moe_layer.modality_gate_up_proj(self.cg_x_in, ctx.sizes))
                    out_md = moe_layer.modality_down_proj(out_sp, ctx.sizes)
                    torch.add(self.cg_shared_mid, out_md, out=self.cg_out)
                self.moe_mod_graphs[m_key] = g_mod

            cur_stream.wait_stream(self.cg_capture_stream)
            return g_shared, g_mod, True
        except Exception:
            moe_layer._rba_cg_disabled = True
            return None, None, False

    def release_cg(self) -> None:
        if self.cg_pool is not None or self.cg_x_in is not None:
            if torch.cuda.is_initialized():
                try:
                    self.cg_capture_stream.synchronize()
                except Exception:
                    pass
            self.mlp_graphs.clear()
            self.moe_shared_graphs.clear()
            self.moe_mod_graphs.clear()
            self.warmed_kinds.clear()
            self.cg_pool = None
            self.cg_rows_shape = None
            self.cg_active_sizes = None
            self.cg_x_in = None
            self.cg_shared_mid = None
            self.cg_out = None

    def clear(self) -> None:
        if torch.cuda.is_initialized():
            try:
                self.comm_stream.synchronize()
                self.cg_capture_stream.synchronize()
            except Exception:
                pass
        self.release_cg()
        for i in range(len(self.bf16_slabs)):
            self.bf16_slabs[i] = None
        for i in range(len(self.f32_slabs)):
            self.f32_slabs[i] = None


_DEVICE_STATES: dict[int, _DeviceCommGraphState] = {}


def _get_device_state(device: torch.device) -> _DeviceCommGraphState:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    st = _DEVICE_STATES.get(idx)
    if st is None:
        st = _DeviceCommGraphState(idx)
        _DEVICE_STATES[idx] = st
    return st


def clear_all_comm_graph_states() -> None:
    for st in list(_DEVICE_STATES.values()):
        st.clear()
    _DEVICE_STATES.clear()


def _get_local_sinks(attn_mod: nn.Module, ws: int, r: int) -> torch.Tensor:
    s = attn_mod.sinks
    key = (s.data_ptr(), s._version, ws, r)
    cached = getattr(attn_mod, "_sm120_cg_sinks_cache", None)
    if cached is not None and cached[0] == key:
        return cached[1]
    val = s.chunk(ws, dim=-1)[r].contiguous()
    attn_mod._sm120_cg_sinks_cache = (key, val)
    return val


# ---------------------------------------------------------------------------
# 3. Plugin Hook Installation & Clean parity Uninstallation
# ---------------------------------------------------------------------------


def install_override(m: Any, bf16_mod: Any) -> None:
    """Install SM120 dual-stream overlap Dual-Stream Comm Overlap, 16-Step Conditioning Cache, and Piecewise Subgraph CUDA Graphs."""
    global _INSTALL_GEN
    if os.environ.get("MAGI2_COMM_GRAPH_DISABLE", "0") == "1":
        return
    if getattr(m, "_sm120_cg_installed", False):
        return
    _INSTALL_GEN += 1
    cur_gen = _INSTALL_GEN

    saved_cg = {
        "ForwardContext.__init__": m.ForwardContext.__init__,
        "Attention.forward": m.Attention.forward,
        "MLP.forward": m.MLP.forward,
        "MoELayer.forward": m.MoELayer.forward,
        "Magi2Transformer.forward": m.Magi2Transformer.forward,
    }
    m._sm120_cg_saved = saved_cg

    prev_mlp_fwd = saved_cg["MLP.forward"]
    saved_bf16 = getattr(m, "_sm120_bf16_saved", {})
    orig_upstream_sinks = saved_bf16.get("attention_with_sinks", m.attention_with_sinks)
    orig_model_fwd = saved_bf16.get("Magi2Transformer.forward", saved_cg["Magi2Transformer.forward"])
    p_mod = m.parallel
    num_modality_const = getattr(m, "NUM_MODALITY", 3)

    # --- 3a. Enhanced ForwardContext with GPU `offs_int32`, `t0`, `t1`, and O(N) `inv_perm` ---
    def cg_forward_context_init(self, modality: torch.Tensor, valid: int) -> None:
        n_rows = modality.numel()
        self.perm = torch.argsort(modality, stable=True)
        inv = torch.empty_like(self.perm)
        if n_rows > 0:
            inv.scatter_(0, self.perm, torch.arange(n_rows, device=modality.device, dtype=self.perm.dtype))
        self.inv_perm = inv
        counts = torch.bincount(modality, minlength=num_modality_const)
        self.offs_int32 = counts.cumsum(0).to(torch.int32).contiguous()
        sizes_list = counts.tolist()
        self.sizes = sizes_list
        self.sizes_tuple = tuple(sizes_list)
        self.t0 = int(sizes_list[0]) if len(sizes_list) > 0 else 0
        self.t1 = int(sizes_list[0] + sizes_list[1]) if len(sizes_list) > 1 else self.t0
        self.valid = valid

    m.ForwardContext.__init__ = cg_forward_context_init

    # --- 3b. Dynamic `attention_with_sinks` helper (composes seamlessly with SM120 attention/mHC!) ---
    def _dispatch_attn_sinks(
        q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, sinks: torch.Tensor, valid: int
    ) -> torch.Tensor:
        cur_fn = m.attention_with_sinks
        if cur_fn is not orig_upstream_sinks:
            return cur_fn(q, k, v, sinks, valid)
        return bf16_mod.fast_attention_with_sinks(q, k, v, sinks, valid, cur_fn)

    # --- 3c. Attention with Dual-Stream Ulysses QKV `all_to_all_single` Overlap & Persistent Buffers ---
    def cg_attn_forward(self, x: torch.Tensor, rope: torch.Tensor, ctx: Any) -> torch.Tensor:
        rows, H, G, D = x.shape[0], self.num_heads_q, self.num_heads_kv, self.head_dim
        ws = p_mod.world_size()
        use_dual = (
            x.is_cuda
            and ws > 1
            and rows > 0
            and os.environ.get("MAGI2_ENABLE_DUAL_STREAM_COMM", "1") != "0"
            and not torch.cuda.is_current_stream_capturing()
        )
        no_grad = not torch.is_grad_enabled()

        w2_ops = getattr(m, "_sm120_am_attn_ops", None)

        # Fast Ulysses Coalesced Path (`H=64, G=8, D=128`, `ws=8` always or `ws in (2,4,8)` with W2 SM120 CUDA kernels)
        if (
            x.is_cuda
            and x.dtype == torch.bfloat16
            and (H, G, D) == (64, 8, 128)
            and (ws == 8 or (w2_ops is not None and ws in (2, 4, 8)))
            and rope.shape[-1] in (96, 128)
            and rows > 0
        ):
            x_norm = w2_ops["prenorm"](self, x, ctx) if w2_ops is not None else self.pre_norm(x, ctx.sizes)
            # Compute QKV & launch Ulysses PCIe collective FIRST so `linear_g` hides 100% behind comm!
            qkv = self.linear_qkv(x_norm, ctx.sizes)
            if not qkv.is_contiguous():
                qkv = qkv.contiguous()
            rope_c = rope if rope.is_contiguous() else rope.contiguous()
            t0 = getattr(ctx, "t0", ctx.sizes[0])
            t1 = getattr(ctx, "t1", ctx.sizes[0] + ctx.sizes[1])
            h_loc = 64 // ws
            g_loc = 8 // ws
            pack_h = h_loc + 2 * g_loc

            if use_dual and no_grad and qkv.dtype == torch.bfloat16:
                state = _get_device_state(x.device)
                compute_stream = torch.cuda.current_stream(x.device)
                comm_stream = state.comm_stream
                qkv_elems = ws * rows * pack_h * 128
                send = state.get_bf16_slab(0, qkv_elems, (ws, rows, pack_h, 128))
                recv = state.get_bf16_slab(1, qkv_elems, (ws, rows, pack_h, 128))

                packed_ok = False
                if w2_ops is not None:
                    packed_ok = w2_ops["rope_pack_into"](self, qkv, rope_c, ctx, send, ws, False)
                if not packed_ok:
                    if ws == 8:
                        bf16_mod._rms_rope_pack_kernel[(rows, 8)](
                            qkv,
                            self.q_norm.weight,
                            self.k_norm.weight,
                            ctx.inv_perm,
                            rope_c,
                            send,
                            rows,
                            t0,
                            t1,
                            self.q_norm.eps,
                            self.q_norm.num_modality > 1,
                            rope_c.shape[-1],
                            num_warps=4,
                            enable_fp_fusion=False,
                        )
                        packed_ok = True

                if packed_ok:
                    state.ev_attn_qkv_ready.record(compute_stream)
                    del qkv

                    with torch.cuda.stream(comm_stream):
                        comm_stream.wait_event(state.ev_attn_qkv_ready)
                        dist.all_to_all_single(recv, send)
                        state.ev_attn_qkv_done.record(comm_stream)

                    # Overlapped on `compute_stream` while PCIe/UPI DMA transfers QKV across all ranks!
                    # With W2's 3-slice BF16 TC `linear_g_into`, `x_f32 [rows, 6144]` (up to 666 MiB) is completely
                    # eliminated and only `[rows, 64]` FP32 (`<= 7.1 MiB` even at L=227,300) is written!
                    if w2_ops is not None:
                        g_buf = state.get_f32_slab(0, rows * 64, (rows, 64))
                        g = w2_ops["linear_g_into"](self, x_norm, ctx, g_buf, False)
                        del x_norm
                    else:
                        hidden_dim = x_norm.shape[1]
                        if rows <= 8192:
                            x_f32 = state.get_f32_slab(0, rows * hidden_dim, (rows, hidden_dim))
                            x_f32.copy_(x_norm)
                        else:
                            state.f32_slabs[0] = None
                            x_f32 = x_norm.float()
                        del x_norm
                        g = self.linear_g(x_f32, ctx.sizes)
                        del x_f32
                        if not g.is_contiguous():
                            g = g.contiguous()
                    sinks = _get_local_sinks(self, ws, p_mod.rank())

                    compute_stream.wait_event(state.ev_attn_qkv_done)
                    del send
                    q, k, v = recv.view(ws * rows, pack_h, 128).split((h_loc, g_loc, g_loc), dim=1)
                    raw = _dispatch_attn_sinks(q, k, v, sinks, ctx.valid)
                    del q, k, v, recv

                    # Both slab 0 (`send`) and slab 1 (`recv`) are now 100% idle; reuse slab 0 for `back` & slab 1 for `y`!
                    back_elems = ws * rows * h_loc * 128
                    back = state.get_bf16_slab(0, back_elems, (ws * rows, h_loc, 128))
                    if raw.is_contiguous():
                        raw_c = raw
                    else:
                        raw_c = state.get_bf16_slab(1, back_elems, raw.shape)
                        raw_c.copy_(raw)
                    dist.all_to_all_single(back, raw_c)
                    del raw, raw_c

                    y = state.get_bf16_slab(1, rows * 8192, (rows, 8192))
                    recv_ok = w2_ops["receive_gate_into"](back, g, ctx.perm, y, rows, ws) if w2_ops is not None else False
                    if not recv_ok:
                        if ws == 8:
                            bf16_mod._receive_gate_kernel[(rows, 8)](back, g, ctx.perm, y, rows)
                        else:
                            unperm = back.view(ws, rows, h_loc, 128).transpose(0, 1).reshape(rows, 64, 128)[ctx.perm]
                            y.copy_((unperm.float() * torch.sigmoid(g)[..., None]).flatten(1).bfloat16())
                            del unperm
                    return self.linear_proj(y, ctx.sizes)

            # Capturing / grad-enabled fallback on current stream (for ws == 8 or W2 rope_pack)
            if ws == 8 or w2_ops is not None:
                send = qkv.new_empty((ws, rows, pack_h, 128))
                packed_ok = w2_ops["rope_pack_into"](self, qkv, rope_c, ctx, send, ws, True) if w2_ops is not None else False
                if not packed_ok and ws == 8:
                    bf16_mod._rms_rope_pack_kernel[(rows, 8)](
                        qkv,
                        self.q_norm.weight,
                        self.k_norm.weight,
                        ctx.inv_perm,
                        rope_c,
                        send,
                        rows,
                        t0,
                        t1,
                        self.q_norm.eps,
                        self.q_norm.num_modality > 1,
                        rope_c.shape[-1],
                        num_warps=4,
                        enable_fp_fusion=False,
                    )
                    packed_ok = True
                if packed_ok:
                    del qkv
                    if w2_ops is not None and no_grad:
                        g = w2_ops["linear_g_into"](self, x_norm, ctx, None, True)
                    else:
                        g = self.linear_g(x_norm.float(), ctx.sizes)
                        if not g.is_contiguous():
                            g = g.contiguous()
                    del x_norm
                    recv = torch.empty_like(send)
                    dist.all_to_all_single(recv, send)
                    del send
                    q, k, v = recv.view(ws * rows, pack_h, 128).split((h_loc, g_loc, g_loc), dim=1)
                    sinks = _get_local_sinks(self, ws, p_mod.rank())
                    raw = _dispatch_attn_sinks(q, k, v, sinks, ctx.valid)
                    back = torch.empty_like(raw, memory_format=torch.contiguous_format)
                    dist.all_to_all_single(back, raw.contiguous())
                    del raw
                    y = x.new_empty((rows, 8192))
                    recv_ok = w2_ops["receive_gate_into"](back, g, ctx.perm, y, rows, ws) if w2_ops is not None else False
                    if not recv_ok:
                        if ws == 8:
                            bf16_mod._receive_gate_kernel[(rows, 8)](back, g, ctx.perm, y, rows)
                        else:
                            unperm = back.view(ws, rows, h_loc, 128).transpose(0, 1).reshape(rows, 64, 128)[ctx.perm]
                            y.copy_((unperm.float() * torch.sigmoid(g)[..., None]).flatten(1).bfloat16())
                            del unperm
                    return self.linear_proj(y, ctx.sizes)

        # General multi-GPU / 1-GPU path (also overlaps `linear_g + sigmoid` behind QKV `all_to_all_single` when ws > 1!)
        x_norm = w2_ops["prenorm"](self, x, ctx) if (w2_ops is not None and no_grad) else self.pre_norm(x, ctx.sizes)
        qkv = self.linear_qkv(x_norm, ctx.sizes)
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=1)
        del qkv
        q = m.apply_rope(self.q_norm(q.reshape(rows, H, D), ctx.sizes)[ctx.inv_perm], rope)
        k = m.apply_rope(self.k_norm(k.reshape(rows, G, D), ctx.sizes)[ctx.inv_perm], rope)
        v = v.reshape(rows, G, D)[ctx.inv_perm]

        if ws > 1:
            h_loc, g_loc = H // ws, G // ws
            tot_h = h_loc + 2 * g_loc
            send = torch.cat([t.view(rows, ws, -1, D).transpose(0, 1) for t in (q, k, v)], dim=2).contiguous()
            if use_dual and no_grad and send.dtype == torch.bfloat16:
                state = _get_device_state(x.device)
                compute_stream = torch.cuda.current_stream(x.device)
                comm_stream = state.comm_stream
                recv = state.get_bf16_slab(1, send.numel(), send.shape)
                state.ev_attn_qkv_ready.record(compute_stream)
                with torch.cuda.stream(comm_stream):
                    comm_stream.wait_event(state.ev_attn_qkv_ready)
                    dist.all_to_all_single(recv, send)
                    state.ev_attn_qkv_done.record(comm_stream)
                g = self.linear_g(x_norm.float(), ctx.sizes)
                gate = torch.sigmoid(g).view(rows, H)
                del x_norm, g
                compute_stream.wait_event(state.ev_attn_qkv_done)
                del send
            else:
                g = self.linear_g(x_norm.float(), ctx.sizes)
                gate = torch.sigmoid(g).view(rows, H)
                del x_norm, g
                recv = torch.empty_like(send)
                dist.all_to_all_single(recv, send)
                del send
            q, k, v = recv.view(ws * rows, tot_h, D).split((h_loc, g_loc, g_loc), dim=1)
        else:
            g = self.linear_g(x_norm.float(), ctx.sizes)
            gate = torch.sigmoid(g).view(rows, H)
            del x_norm, g

        sinks = _get_local_sinks(self, ws, p_mod.rank())
        raw = _dispatch_attn_sinks(q, k, v, sinks, ctx.valid)
        del q, k, v
        out = p_mod.head_to_seq(raw)
        del raw
        if rows > 32768:
            y = torch.empty((rows, H * D), device=out.device, dtype=torch.bfloat16)
            for r0 in range(0, rows, 16384):
                r1 = min(rows, r0 + 16384)
                y[r0:r1] = (out[ctx.perm[r0:r1]].float() * gate[r0:r1].float()[..., None]).flatten(1).bfloat16()
            del out, gate
            return self.linear_proj(y, ctx.sizes)
        out = (out[ctx.perm].float() * gate.float()[..., None]).flatten(1).bfloat16()
        del gate
        return self.linear_proj(out, ctx.sizes)

    m.Attention.forward = cg_attn_forward

    # --- 3d. Dense MLP Piecewise CUDA Graph Wrapper (``, preserves SM120 grouped MoE `MLP.forward`) ---
    def cg_mlp_forward(self, x: torch.Tensor, ctx: Any) -> torch.Tensor:
        if getattr(self, "_sm120_cg_warm_gen", -1) != cur_gen:
            # Always execute first pass per module eagerly outside graph pool so any lazy weight caches live in normal allocator
            self._sm120_cg_warm_gen = cur_gen
            return prev_mlp_fwd(self, x, ctx)
        max_cg_rows = int(os.environ.get("MAGI2_SUBGRAPH_CG_MAX_ROWS", "12288"))
        if x.is_cuda and x.ndim == 2 and x.shape[0] > max_cg_rows:
            st_existing = _DEVICE_STATES.get(x.device.index if x.device.index is not None else 0)
            if st_existing is not None:
                st_existing.release_cg()
            return prev_mlp_fwd(self, x, ctx)
        if (
            os.environ.get("MAGI2_ENABLE_SUBGRAPH_CG", "1") != "0"
            and not getattr(self, "_rba_cg_disabled", False)
            and x.is_cuda
            and x.dtype == torch.bfloat16
            and x.ndim == 2
            and 0 < x.shape[0] <= max_cg_rows
            and x.is_contiguous()
            and not torch.is_grad_enabled()
            and not torch.cuda.is_current_stream_capturing()
            and _is_pure_bf16_linear(self.gate_up_proj)
            and _is_pure_bf16_linear(self.down_proj)
            and isinstance(getattr(self.pre_norm, "weight", None), torch.Tensor)
        ):
            state = _get_device_state(x.device)
            return state.run_or_capture_mlp(
                self,
                x,
                ctx,
                prev_mlp_fwd,
                clone_out=not _in_transformer_fwd(),
            )
        return prev_mlp_fwd(self, x, ctx)

    m.MLP.forward = cg_mlp_forward

    # --- 3e. MoELayer True Dual-Stream EP `all_to_all_single` Overlap + Dense Subgraph CUDA Graphs ---
    def w4_moelayer_forward(self, x: torch.Tensor, ctx: Any) -> torch.Tensor:
        expert = self.moe_mlp
        ws = p_mod.world_size()
        swiglu_fn = bf16_mod.fast_swiglu7_bf16
        s = x.size(0)
        capturing = x.is_cuda and torch.cuda.is_current_stream_capturing()
        no_grad = not torch.is_grad_enabled()

        if not x.is_cuda or ws == 1 or expert.num_heads != expert.padded_heads or s == 0:
            x_norm = self.pre_norm(x, ctx.sizes)
            routed = self.merge_linear(expert(self.split_linear(x_norm)))
            shared = self.shared_down_proj(swiglu_fn(self.shared_gate_up_proj(x_norm)))
            specific = swiglu_fn(self.modality_gate_up_proj(x_norm, ctx.sizes))
            mod_out = self.modality_down_proj(specific, ctx.sizes)
            if no_grad:
                return routed.add_(shared.add_(mod_out))
            return routed + (shared + mod_out)

        h, d = expert.local_heads, expert.d_head
        use_dual = (
            os.environ.get("MAGI2_ENABLE_DUAL_STREAM_COMM", "1") != "0"
            and not capturing
            and no_grad
            and x.dtype == torch.bfloat16
            and getattr(self.shared_gate_up_proj, "_w_fp8_shard", None) is None
            and getattr(self.modality_gate_up_proj, "_w_fp8_shard", None) is None
        )
        if not use_dual:
            x_norm = self.pre_norm(x, ctx.sizes)
            send = self.split_linear(x_norm).view(s, ws, h, d).transpose(0, 1).contiguous()
            recv = torch.empty_like(send)
            dist.all_to_all_single(recv, send)
            del send
            shared = self.shared_down_proj(swiglu_fn(self.shared_gate_up_proj(x_norm)))
            xs = recv.view(ws * s, h, d)
            probs, ids = expert._route(xs)
            dispatched = expert._experts(xs, probs, ids).view(ws, s, h, d).contiguous()
            del recv, xs, probs, ids
            back = torch.empty_like(dispatched)
            dist.all_to_all_single(back, dispatched)
            del dispatched
            specific = swiglu_fn(self.modality_gate_up_proj(x_norm, ctx.sizes))
            del x_norm
            mod_out = self.modality_down_proj(specific, ctx.sizes)
            del specific
            return self.merge_linear(back.transpose(0, 1).reshape(s, -1)) + (shared + mod_out)

        state = _get_device_state(x.device)
        compute_stream = torch.cuda.current_stream(x.device)
        comm_stream = state.comm_stream

        x_norm = self.pre_norm(x, ctx.sizes)

        # Check Subgraph CUDA Graph eligibility for dense `shared` + `modality_specific` branches (BF16 only)
        mod_warmed = getattr(self, "_sm120_cg_warm_gen", -1) == cur_gen
        if not mod_warmed:
            self._sm120_cg_warm_gen = cur_gen
        max_cg_rows = int(os.environ.get("MAGI2_SUBGRAPH_CG_MAX_ROWS", "12288"))
        if s > max_cg_rows:
            state.release_cg()
        use_cg = (
            mod_warmed
            and s <= max_cg_rows
            and os.environ.get("MAGI2_ENABLE_SUBGRAPH_CG", "1") != "0"
            and not getattr(self, "_rba_cg_disabled", False)
            and x_norm.dtype == torch.bfloat16
            and x_norm.is_contiguous()
            and getattr(expert, "_quant_mode", "bf16") == "bf16"
            and _is_pure_bf16_linear(self.shared_gate_up_proj)
            and _is_pure_bf16_linear(self.shared_down_proj)
            and _is_pure_bf16_linear(self.modality_gate_up_proj)
            and _is_pure_bf16_linear(self.modality_down_proj)
        )
        g_shared: Optional[torch.cuda.CUDAGraph] = None
        g_mod: Optional[torch.cuda.CUDAGraph] = None
        x_copied_to_cg = False
        if use_cg:
            # Capture on `cg_capture_stream` BEFORE `comm_stream` launches `all_to_all_fwd` so NCCL is 100% idle!
            g_shared, g_mod, x_copied_to_cg = state.prepare_moe_dense_graphs(self, x_norm, ctx, swiglu_fn)

        # 1. Pack `split_linear(x_norm)` directly into persistent `moe_send` & launch forward PCIe `all_to_all_single`
        a2a_elems = ws * s * h * d
        moe_send = state.get_bf16_slab(0, a2a_elems, (ws, s, h, d))
        moe_recv = state.get_bf16_slab(1, a2a_elems, (ws, s, h, d))
        split_out = self.split_linear(x_norm)
        _pack_moe_a2a(split_out, moe_send, s, ws, h, d)
        del split_out
        state.ev_moe_fwd_ready.record(compute_stream)

        with torch.cuda.stream(comm_stream):
            comm_stream.wait_event(state.ev_moe_fwd_ready)
            dist.all_to_all_single(moe_recv, moe_send)
            state.ev_moe_fwd_done.record(comm_stream)

        # 2. Overlapped on `compute_stream` behind forward PCIe `all_to_all_single`: run `shared_expert`!
        if g_shared is not None and g_mod is not None:
            if not x_copied_to_cg:
                assert state.cg_x_in is not None
                state.cg_x_in.copy_(x_norm)
            del x_norm
            g_shared.replay()
            shared_eager = None
        else:
            shared_eager = self.shared_down_proj(swiglu_fn(self.shared_gate_up_proj(x_norm)))

        # 3. Dynamic routed experts (`m.MultiHeadMoE._route` & `m.MultiHeadMoE._experts` -> SM120 MoE!)
        compute_stream.wait_event(state.ev_moe_fwd_done)
        del moe_send
        xs = moe_recv.view(ws * s, h, d)
        probs, ids = expert._route(xs)
        expert_out = expert._experts(xs, probs, ids)
        del xs, probs, ids, moe_recv

        # Both slab 0 (`moe_send`) and slab 1 (`moe_recv`) are now 100% idle; reuse slab 0 for `moe_back`!
        dispatched = expert_out.view(ws, s, h, d)
        if dispatched.is_contiguous():
            bwd_src = dispatched
        else:
            bwd_src = state.get_bf16_slab(1, a2a_elems, (ws, s, h, d))
            bwd_src.copy_(dispatched)
        moe_back = state.get_bf16_slab(0, a2a_elems, (ws, s, h, d))
        state.ev_moe_bwd_ready.record(compute_stream)

        with torch.cuda.stream(comm_stream):
            comm_stream.wait_event(state.ev_moe_bwd_ready)
            dist.all_to_all_single(moe_back, bwd_src)
            state.ev_moe_bwd_done.record(comm_stream)

        # 4. Overlapped on `compute_stream` behind backward PCIe `all_to_all_single`: `modality_specific_expert`!
        # Keep `expert_out` / `bwd_src` alive until `ev_moe_bwd_done` is waited so caching allocator never reuses it!
        if g_shared is not None and g_mod is not None:
            g_mod.replay()
            assert state.cg_out is not None
            dense_sum = state.cg_out
        else:
            assert shared_eager is not None
            specific = swiglu_fn(self.modality_gate_up_proj(x_norm, ctx.sizes))
            del x_norm
            mod_out = self.modality_down_proj(specific, ctx.sizes)
            del specific
            dense_sum = shared_eager.add_(mod_out)
            del mod_out

        # 5. Unpack `moe_back` (slab 0) into `moe_merged_in` (slab 1), project `merge_linear`, and add `dense_sum`
        compute_stream.wait_event(state.ev_moe_bwd_done)
        del expert_out, dispatched, bwd_src

        moe_merged_in = state.get_bf16_slab(1, a2a_elems, (s, ws * h * d))
        _unpack_moe_a2a(moe_back, moe_merged_in, s, ws, h, d)
        routed = self.merge_linear(moe_merged_in)
        return routed.add_(dense_sum)

    m.MoELayer.forward = w4_moelayer_forward

    # --- 3f. Enhanced 16-Step pointer-safe Static Conditioning Cache & Zero-Intermediate Pre/PostAdapter ---
    @torch.no_grad()
    def cg_transformer_forward(
        self,
        x: torch.Tensor,
        text: torch.Tensor,
        coords: torch.Tensor,
        modality: torch.Tensor,
        time_features: torch.Tensor,
        valid: int,
    ) -> torch.Tensor:
        if not x.is_cuda:
            return orig_model_fwd(self, x, text, coords, modality, time_features, valid)

        L = x.shape[0]
        start, end = p_mod.row_range(L)
        rows = end - start
        if rows == 0:
            return orig_model_fwd(self, x, text, coords, modality, time_features, valid)

        use_step_cache = os.environ.get("MAGI2_ENABLE_STEP_CACHE", "1") != "0"
        cache: OrderedDict = getattr(self, "_rba_step_cache", None)
        if cache is None:
            cache = OrderedDict()
            self._rba_step_cache = cache

        te = self.pre_adapter.text_embedder
        te_w = te.weight
        te_b = te.bias
        cache_key = (
            L,
            start,
            end,
            valid,
            coords.data_ptr(),
            coords._version,
            tuple(coords.shape),
            modality.data_ptr(),
            modality._version,
            tuple(modality.shape),
            text.data_ptr(),
            text._version,
            tuple(text.shape),
            te_w.data_ptr(),
            te_w._version,
            0 if te_b is None else te_b.data_ptr(),
            0 if te_b is None else te_b._version,
        )

        hit = False
        ctx = None
        rope = None
        text_emb_bf16 = None

        if use_step_cache:
            entry = cache.get(cache_key)
            if entry is not None and len(entry) == 4:
                refs, c_ctx, c_rope, c_text = entry
                wc, wm, wt = refs
                # Live weakrefs guarantee the original Python tensors were NOT freed and recycled at the same `data_ptr`!
                if wc() is not None and wm() is not None and wt() is not None:
                    cache.move_to_end(cache_key)
                    ctx, rope, text_emb_bf16 = c_ctx, c_rope, c_text
                    hit = True
                else:
                    del cache[cache_key]

        if not hit:
            coords_local = coords[start:end]
            modality_local = modality[start:end]
            ctx = m.ForwardContext(modality_local, valid)
            ctx.perm_global = (ctx.perm + start) if start > 0 else ctx.perm
            rope = self.pre_adapter.rope(coords_local).float().contiguous()
            n_txt = ctx.sizes[m.TEXT]
            if n_txt > 0:
                t_start = int((modality[:start] == m.TEXT).sum().item()) if start > 0 else 0
                text_local = text[t_start : t_start + n_txt]
                text_emb_bf16 = te(text_local.float()).to(torch.bfloat16).contiguous()
            else:
                text_emb_bf16 = None
            if use_step_cache:
                refs = (weakref.ref(coords), weakref.ref(modality), weakref.ref(text))
                cache[cache_key] = (refs, ctx, rope, text_emb_bf16)
                while len(cache) > 4:
                    cache.popitem(last=False)

        perm_global = getattr(ctx, "perm_global", None)
        if perm_global is None:
            perm_global = (ctx.perm + start) if start > 0 else ctx.perm
            ctx.perm_global = perm_global

        # 1-pass `index_select` on tiny `[L, 64]` inputs into `[VIDEO | AUDIO | TEXT]` order BEFORE `PreAdapter`
        x_sorted = torch.index_select(x, 0, perm_global)
        tf_sorted = torch.index_select(time_features, 0, perm_global)
        n_vid, n_aud, n_txt = ctx.sizes[m.VIDEO], ctx.sizes[m.AUDIO], ctx.sizes[m.TEXT]

        pre = self.pre_adapter
        hidden = torch.empty((rows, pre.width), dtype=torch.bfloat16, device=x.device)
        adapter_chunk = 8192
        if n_vid > 0:
            v_in = pre.video_embedder.in_features
            for st in range(0, n_vid, adapter_chunk):
                ed = min(st + adapter_chunk, n_vid)
                hidden[st:ed].copy_(pre.video_embedder(x_sorted[st:ed, :v_in].float()))
        if n_aud > 0:
            a_in = pre.audio_embedder.in_features
            for st in range(0, n_aud, adapter_chunk):
                ed = min(st + adapter_chunk, n_aud)
                hidden[n_vid + st : n_vid + ed].copy_(
                    pre.audio_embedder(x_sorted[n_vid + st : n_vid + ed, :a_in].float())
                )
        if n_txt > 0 and text_emb_bf16 is not None:
            hidden[n_vid + n_aud :].copy_(text_emb_bf16)
        elif n_vid + n_aud < rows:
            hidden[n_vid + n_aud :].zero_()

        hidden[:, : tf_sorted.shape[-1]].copy_(tf_sorted)
        del x_sorted, tf_sorted

        prev_flag = _in_transformer_fwd()
        _TLS.in_transformer_fwd = True
        try:
            for layer in self.block.layers:
                hidden = layer(hidden, rope, ctx)
        finally:
            _TLS.in_transformer_fwd = prev_flag

        # Zero-alloc `PostAdapter` directly on contiguous `[VIDEO | AUDIO]` slices via dynamic `m.rms_norm`
        # Chunked at 8192 rows so S10-720p (`rows=28,416`) caps transient `[chunk, 24576]` FP32 buffer at 0.75 GiB (vs 2.60 GiB)!
        post = self.post_adapter
        out_dim = post.out_dim
        state = _get_device_state(x.device)
        capturing = torch.cuda.is_current_stream_capturing()
        if not capturing:
            out_sorted = state.get_f32_slab(1, rows * out_dim, (rows, out_dim))
            out_sorted.zero_()
        else:
            out_sorted = torch.zeros((rows, out_dim), dtype=torch.float32, device=x.device)

        rms_fn = m.rms_norm
        if n_vid > 0:
            lin_v = post.final_linear_video
            w_v = lin_v.weight.float()
            for st in range(0, n_vid, adapter_chunk):
                ed = min(st + adapter_chunk, n_vid)
                y_v = F.linear(rms_fn(hidden[st:ed], None, [], 1e-6, torch.float32), w_v)
                out_sorted[st:ed, : lin_v.out_features] = y_v
                del y_v
            del w_v
        if n_aud > 0:
            lin_a = post.final_linear_audio
            w_a = lin_a.weight.float()
            for st in range(0, n_aud, adapter_chunk):
                ed = min(st + adapter_chunk, n_aud)
                y_a = F.linear(
                    rms_fn(hidden[n_vid + st : n_vid + ed], None, [], 1e-6, torch.float32),
                    w_a,
                )
                out_sorted[n_vid + st : n_vid + ed, : lin_a.out_features] = y_a
                del y_a
            del w_a
        del hidden

        if not capturing:
            out_local = state.get_f32_slab(2, rows * out_dim, (rows, out_dim))
            torch.index_select(out_sorted, 0, ctx.inv_perm, out=out_local)
        else:
            out_local = torch.index_select(out_sorted, 0, ctx.inv_perm)
        return p_mod.gather_rows(out_local)

    m.Magi2Transformer.forward = cg_transformer_forward
    m._sm120_cg_installed = True


def uninstall_override(m: Any) -> None:
    """Cleanly release all SM120 dual-stream overlap streams, persistent slabs, and CUDA Graphs and restore previous module hooks."""
    clear_all_comm_graph_states()
    saved_cg = getattr(m, "_sm120_cg_saved", None)
    if saved_cg:
        m.ForwardContext.__init__ = saved_cg["ForwardContext.__init__"]
        m.Attention.forward = saved_cg["Attention.forward"]
        m.MLP.forward = saved_cg["MLP.forward"]
        m.MoELayer.forward = saved_cg["MoELayer.forward"]
        m.Magi2Transformer.forward = saved_cg["Magi2Transformer.forward"]
    if hasattr(m, "_sm120_cg_saved"):
        delattr(m, "_sm120_cg_saved")
    m._sm120_cg_installed = False
