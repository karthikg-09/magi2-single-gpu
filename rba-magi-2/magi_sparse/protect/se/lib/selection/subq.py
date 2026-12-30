"""Two-prototype selection with a quadratic approximation to logaddexp, not exact LSE."""
from __future__ import annotations

import math

import torch
from torch import Tensor

from magi_sparse.protect.se.harness.errors import Refused
from magi_sparse.protect.se.lib.core.layout import Selection, unpack_rows
from magi_sparse.protect.se.lib.selection.select import _pack_pin_mask_u32

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None


def pack_bool_u32(mask_1d: Tensor) -> Tensor:
    """Pack a 1D mask into little-endian 32-bit words for the SM90 selector."""
    n = mask_1d.numel()
    return _pack_pin_mask_u32(mask_1d, n, (n + 31) // 32, mask_1d.device).view(torch.int32)


def pack_q_pair_16(q_lo: Tensor, q_hi: Tensor) -> Tensor:
    """Pack ``q_lo, q_hi [B, H, nq, D]`` into 16-row interleaved WGMMA layout ``[B, H, 2*nq_g, D]``."""
    B, H, nq, D = q_lo.shape
    ng = (nq + 7) // 8
    pad = ng * 8 - nq
    if pad > 0:
        ql = torch.nn.functional.pad(q_lo, (0, 0, 0, pad))
        qh = torch.nn.functional.pad(q_hi, (0, 0, 0, pad))
    else:
        ql, qh = q_lo, q_hi
    return torch.cat([ql.view(B, H, ng, 8, D), qh.view(B, H, ng, 8, D)], dim=3).reshape(B, H, ng * 16, D).contiguous()


def subq_scores(s0: Tensor, s1: Tensor, k_bias: Tensor | None = None) -> Tensor:
    """Combine two scaled [B,Hq,nq,Lk] logits with optional [B,Hk|Hq,Lk] bias (native GQA supported)."""
    t = (1.0 - 0.34 * (s0 - s1).abs()).clamp(min=0.0)
    scores = torch.maximum(s0, s1) + 0.69314718 * (t * t)
    if k_bias is None:
        return scores
    if s0.ndim != 4 or k_bias.ndim != 3 or k_bias.shape[0] != s0.shape[0] or k_bias.shape[2] != s0.shape[3]:
        raise Refused(f"subq_scores: incompatible k_bias {tuple(k_bias.shape)} for scores {tuple(s0.shape)}")
    B, Hq, nq, Lk = scores.shape
    Hkb = k_bias.shape[1]
    if Hkb == Hq:
        return scores + k_bias.float().unsqueeze(2)
    if Hkb <= 0 or Hq % Hkb != 0:
        raise Refused(f"subq_scores: k_bias heads ({Hkb}) must divide Q heads ({Hq})")
    gqa = Hq // Hkb
    return (scores.reshape(B, Hkb, gqa, nq, Lk) + k_bias.float().reshape(B, Hkb, 1, 1, Lk)).reshape(B, Hq, nq, Lk)


def _decode_mask(words: Tensor, length: int) -> Tensor:
    shifts = torch.arange(32, device=words.device, dtype=torch.int64)
    return ((words.long()[:, None] >> shifts) & 1).bool().flatten()[:length]


def select_tokens_subq_bitmask(
    q_lo: Tensor,
    q_hi: Tensor,
    k: Tensor,
    thresh: Tensor,
    scale: float,
    *,
    q_pair_scaled: Tensor | None = None,
    score_scale: float = 1.0,
    k_bias: Tensor | None = None,
    lse_delta: Tensor | None = None,
    valid_k_mask: Tensor | None = None,
    valid_bits_i32: Tensor | None = None,
    valid_blk_sz: Tensor | None = None,
    pin_first_k: int = 16,
    pin_nv_qblks: int = 0,
    pin_nv_k: int = 0,
    max_tok: int | None = None,
    emit_bias: bool = True,
    emit_emp_lse: bool = False,
    rem_cnt_out: Tensor | None = None,
    emp_stride: int = 1,
    alpha: float = 1.0,
    bias_block: int = 128,
    pad_tail: bool = True,
    tile_m: int = 128,
    kpc: int = 32,
    overlap_wgmma: bool = False,
    bits_buf: Tensor | None = None,
    out_buf: Tensor | None = None,
    eb_buf: Tensor | None = None,
) -> tuple[Selection, Tensor | None]:
    """2-prototype Sub-Q LSE + per-key bias 1-token selection emitting ``Selection(unit='token')`` + ``extra_bias``.

    Supports native GQA where ``k`` has shape ``[B, Lk, H_k, D]`` and ``q_lo`` / ``q_hi`` have ``[B, H_q, nq, D]``
    with ``H_k`` dividing ``H_q`` (zero K expansion), and optional ``k_bias`` shaped ``[B, 1|H_k|H_q, Lk]``.
    When ``lse_delta`` (``[B, H_q, nq]`` fp32) is supplied, selection combines ``s0`` with ``s1 + lse_delta``.
    When ``emit_emp_lse=True``, ``extra_bias`` returns the 2-prototype mean unselected-tail log-sum-exp
    ``0.5 * (lse_un(s0) + lse_un(s1))`` per ``bias_block`` (``-inf`` when empty) and populates ``rem_cnt_out``
    (``[B, H_q, nq, nk]`` int32) if provided.
    """
    if k.ndim != 4:
        raise Refused(f"SubQ K must be 4D [B,Lk,Hk,D], got {tuple(k.shape)}")
    B, Lk, Hk, D = k.shape
    if q_lo.ndim != 4 or q_lo.shape != q_hi.shape or q_lo.shape[0] != B or q_lo.shape[-1] != D:
        raise Refused("SubQ prototypes must match [B,Hq,nq,D] and K [B,Lk,Hk,D]")
    H, nq = q_lo.shape[1], q_lo.shape[2]
    if (H == 0 and Hk != 0) or (H > 0 and (Hk <= 0 or H % Hk != 0)):
        raise Refused(f"SubQ KV heads ({Hk}) must divide Q heads ({H})")
    gqa = H // Hk if H > 0 else 1
    if thresh.shape != (B, H, nq):
        raise Refused("SubQ thresholds must be [B,Hq,nq]")
    if k_bias is not None and (
        k_bias.ndim != 3 or k_bias.shape[0] != B or k_bias.shape[2] != Lk or k_bias.shape[1] not in (1, Hk, H)
    ):
        raise Refused(f"SubQ key bias must be [B,1|Hk|Hq,Lk], got {tuple(k_bias.shape)}")
    if lse_delta is not None and lse_delta.shape != (B, H, nq):
        raise Refused("SubQ lse_delta must be [B,Hq,nq]")
    if not (0 < alpha < math.inf and 0 < score_scale < math.inf):
        raise Refused("SubQ requires positive finite alpha and score_scale")
    if any(t is not None and t.device != k.device for t in (q_lo, q_hi, thresh, k_bias, lse_delta, q_pair_scaled,
                                                          valid_k_mask, valid_bits_i32, valid_blk_sz, rem_cnt_out)):
        raise Refused("SubQ tensors must be on the same device")
    if q_pair_scaled is not None and (q_pair_scaled.shape != (B, H, ((nq + 7) // 8) * 16, D)
                                      or q_pair_scaled.dtype != k.dtype):
        raise Refused("invalid prepacked SubQ shape or dtype")
    if valid_k_mask is not None and valid_k_mask.shape != (Lk,):
        raise Refused("valid_k_mask must be [Lk]")
    if valid_bits_i32 is not None and (valid_bits_i32.shape != ((Lk + 31) // 32,)
                                       or valid_bits_i32.dtype != torch.int32):
        raise Refused("invalid packed valid-key bits")
    if int(emp_stride) not in (1, 2):
        raise Refused(f"SubQ emp_stride must be 1 or 2, got {emp_stride!r}")
    if int(bias_block) not in (128, 256):
        raise Refused(f"SubQ bias_block must be 128 or 256, got {bias_block!r}")
    bb = int(bias_block)
    if valid_blk_sz is not None and valid_blk_sz.shape != ((Lk + bb - 1) // bb,):
        raise Refused("valid_blk_sz must contain a count for every key block")
    nk = (Lk + bb - 1) // bb
    if rem_cnt_out is not None and (rem_cnt_out.shape != (B, H, nq, nk) or rem_cnt_out.dtype != torch.int32):
        raise Refused("SubQ rem_cnt_out must be int32 [B,Hq,nq,nk]")
    dev = k.device
    log_alpha = math.log(float(alpha))
    mt = Lk if max_tok is None else max(0, min(Lk, int(max_tok)))

    # Prepacked validity alone is sufficient for the reference and for truncated rows.
    if valid_k_mask is None and valid_bits_i32 is not None and (valid_blk_sz is None or not k.is_cuda or mt == 0):
        valid_k_mask = _decode_mask(valid_bits_i32, Lk)
    if mt == 0 or not B or not H or not nq:
        idx = torch.full((B, H, nq, mt), -1, dtype=torch.int32, device=dev)
        cnt = torch.zeros((B, H, nq), dtype=torch.int32, device=dev)
        eb = None
        if emit_emp_lse:
            eb = torch.full((B, H, nq, nk), float("-inf"), dtype=torch.float32, device=dev)
            if rem_cnt_out is not None:
                rem_cnt_out.zero_()
        elif emit_bias:
            valid = valid_k_mask if valid_k_mask is not None else torch.ones(Lk, device=dev, dtype=torch.bool)
            sizes = torch.nn.functional.pad(valid.float(), (0, bb * nk - Lk)).view(nk, bb).sum(1)
            eb = (sizes.log() + log_alpha).expand(B, H, nq, nk).clone()
        return Selection(unit="token", idx=idx, count=cnt), eb

    use_sm90 = (
        triton is not None
        and k.is_cuda
        and D == 128
        and k.dtype in (torch.bfloat16, torch.float16)
        and torch.cuda.get_device_capability(dev)[0] == 9
        and nq > 0
        and Lk > 0
        and not (emit_emp_lse and (valid_k_mask is not None or valid_bits_i32 is not None))
    )

    if use_sm90:
        try:
            from magi_sparse.protect.se.lib.backends.sm90._subq_cute import _score_subq_bitmask_sm90
        except ImportError:
            use_sm90 = False
    if use_sm90:
        from magi_sparse.protect.se.lib.selection.select import _fixup_truncated_bias_kernel

        n_words = (Lk + 31) // 32
        if q_pair_scaled is None:
            q_pair_scaled = pack_q_pair_16(
                (q_lo.float() * (float(scale) / float(score_scale))).to(k.dtype),
                (q_hi.float() * (float(scale) / float(score_scale))).to(k.dtype),
            )
        bits_u32 = (
            bits_buf
            if (bits_buf is not None and bits_buf.shape == (B, H, nq, n_words) and bits_buf.dtype == torch.uint32 and bits_buf.device == dev and bits_buf.is_contiguous())
            else torch.empty((B, H, nq, n_words), dtype=torch.uint32, device=dev)
        )
        tok_cnt = torch.zeros((B, H, nq), dtype=torch.int32, device=dev)
        if emit_bias or emit_emp_lse:
            eb = (
                eb_buf
                if (eb_buf is not None and eb_buf.shape == (B, H, nq, nk) and eb_buf.dtype == torch.float32 and eb_buf.device == dev and eb_buf.is_contiguous())
                else torch.empty((B, H, nq, nk), dtype=torch.float32, device=dev)
            )
        else:
            eb = None
        rc = (
            rem_cnt_out if (emit_emp_lse and rem_cnt_out is not None and rem_cnt_out.is_contiguous())
            else (torch.empty((B, H, nq, nk), dtype=torch.int32, device=dev) if emit_emp_lse else None)
        )
        kb = k_bias.float().contiguous() if k_bias is not None else None
        dlse = lse_delta.float().contiguous() if lse_delta is not None else None
        if valid_bits_i32 is not None:
            vb = valid_bits_i32.contiguous()
        elif valid_k_mask is not None:
            vb = pack_bool_u32(valid_k_mask)
        else:
            vb = None

        # TMA requires 16-byte aligned base pointer and 16-byte aligned non-unit strides
        k_elem = k.element_size()
        k_tma_ok = (
            k.stride(-1) == 1
            and (k.data_ptr() % 16 == 0)
            and ((k.stride(0) * k_elem) % 16 == 0)
            and ((k.stride(1) * k_elem) % 16 == 0)
            and ((k.stride(2) * k_elem) % 16 == 0)
        )
        k_in = k if k_tma_ok else k.clone(memory_format=torch.contiguous_format)
        q_in = q_pair_scaled if (q_pair_scaled.is_contiguous() and q_pair_scaled.data_ptr() % 16 == 0) else q_pair_scaled.clone(memory_format=torch.contiguous_format)
        _score_subq_bitmask_sm90(
            q_in, k_in, kb, thresh.float().contiguous(),
            bits_u32, tok_cnt, eb if eb is not None else torch.empty((1, 1, 1, 1), dtype=torch.float32, device=dev),
            vb,
            nq=nq,
            pin_first_k=int(pin_first_k),
            pin_nv_qblks=int(pin_nv_qblks),
            pin_nv_k=int(pin_nv_k),
            score_scale=float(score_scale),
            log_alpha=log_alpha,
            emit_bias=bool(emit_bias and not emit_emp_lse),
            bias_block=bb,
            tile_m=int(tile_m),
            kpc=int(kpc),
            overlap_wgmma=bool(overlap_wgmma),
            lse_delta=dlse,
            emit_emp_lse=bool(emit_emp_lse),
            rem_cnt=rc,
            emp_stride=int(emp_stride),
        )
        if emit_emp_lse and rem_cnt_out is not None and rc is not rem_cnt_out:
            rem_cnt_out.copy_(rc)
        bits_u8 = bits_u32.view(torch.uint8).reshape(B * H * nq, n_words * 4)
        if not pad_tail:
            from magi_sparse.protect.se.lib.backends.sm90._select_cute import unpack_u32_sm90
            out_2d = (
                out_buf.view(B * H * nq, mt)
                if (out_buf is not None and out_buf.shape == (B, H, nq, mt) and out_buf.dtype == torch.int32 and out_buf.device == dev and out_buf.is_contiguous())
                else None
            )
            tok_idx = unpack_u32_sm90(bits_u8, mt, -1, pad_tail=False, out=out_2d).view(B, H, nq, mt)
        else:
            tok_idx = unpack_rows(bits_u8, tok_cnt.reshape(-1), mt).view(B, H, nq, mt)
        if bits_buf is None:
            del bits_u32
        del bits_u8
        if emit_bias and (not emit_emp_lse) and eb is not None and triton is not None:
            vbsz_eff = valid_blk_sz
            if vbsz_eff is None and valid_k_mask is not None:
                vbsz_eff = torch.nn.functional.pad(
                    valid_k_mask.to(device=dev, dtype=torch.int32), (0, nk * bb - Lk), value=0,
                ).view(nk, bb).sum(1)
            has_vbsz = vbsz_eff is not None
            vbsz_t = vbsz_eff.to(device=dev, dtype=torch.int32).contiguous() if has_vbsz else tok_cnt
            rows = B * H * nq
            _fixup_truncated_bias_kernel[(rows,)](
                tok_cnt.reshape(rows), tok_idx.reshape(rows, mt), eb.reshape(rows, nk), vbsz_t,
                Lk, nk, mt, log_alpha,
                BLOCK_K=min(1024, triton.next_power_of_2(max(1, nk))),
                HAS_VALID_BLK_SZ=has_vbsz,
                BIAS_BLOCK=bb,
                num_warps=4,
            )
        cnt_clamped = tok_cnt.clamp_max(mt)
        return Selection(unit="token", idx=tok_idx, count=cnt_clamped), eb

    # Exact PyTorch reference fallback (CPU / non-SM90)
    if valid_k_mask is None and valid_bits_i32 is not None:
        valid_k_mask = _decode_mask(valid_bits_i32, Lk)
    kt = k.permute(0, 2, 1, 3).float()  # [B, Hk, Lk, D]
    if gqa == 1:
        s0 = torch.matmul(q_lo.float(), kt.transpose(-1, -2)) * float(scale)
        s1 = torch.matmul(q_hi.float(), kt.transpose(-1, -2)) * float(scale)
    else:
        s0 = torch.matmul(
            q_lo.float().reshape(B, Hk, gqa * nq, D), kt.transpose(-1, -2),
        ).reshape(B, H, nq, Lk) * float(scale)
        s1 = torch.matmul(
            q_hi.float().reshape(B, Hk, gqa * nq, D), kt.transpose(-1, -2),
        ).reshape(B, H, nq, Lk) * float(scale)
    s1_sel = s1 + lse_delta.float().unsqueeze(-1) if lse_delta is not None else s1
    sc = subq_scores(s0, s1_sel, k_bias)
    j_idx = torch.arange(Lk, device=dev).view(1, 1, 1, Lk)
    q_idx = torch.arange(nq, device=dev).view(1, 1, nq, 1)
    pin_lim = torch.where(q_idx < int(pin_nv_qblks), int(pin_nv_k), int(pin_first_k))
    sel_mask = (sc >= thresh.float().unsqueeze(-1)) | (j_idx < pin_lim)
    if valid_k_mask is not None:
        sel_mask = sel_mask & valid_k_mask.view(1, 1, 1, Lk)
    tok_idx = torch.full((B, H, nq, mt), -1, dtype=torch.int32, device=dev)
    cnt = torch.zeros((B, H, nq), dtype=torch.int32, device=dev)
    eb = torch.full((B, H, nq, nk), float("-inf"), dtype=torch.float32, device=dev) if (emit_bias or emit_emp_lse) else None
    if valid_k_mask is not None:
        v_pad = torch.nn.functional.pad(valid_k_mask.to(torch.int32), (0, nk * bb - Lk), value=0).view(nk, bb).sum(1)
    else:
        v_pad = torch.full((nk,), bb, dtype=torch.int32, device=dev)
        if nk * bb > Lk:
            v_pad[-1] = Lk - (nk - 1) * bb
    for b_i in range(B):
        for h_i in range(H):
            for q_i in range(nq):
                hits = torch.where(sel_mask[b_i, h_i, q_i])[0]
                n_keep = min(int(hits.numel()), mt)
                if n_keep > 0:
                    kept = hits[:n_keep]
                    tok_idx[b_i, h_i, q_i, :n_keep] = kept.to(torch.int32)
                cnt[b_i, h_i, q_i] = n_keep
                if emit_bias and (not emit_emp_lse) and eb is not None:
                    scnt = torch.zeros((nk,), dtype=torch.int32, device=dev)
                    if n_keep > 0:
                        scnt.scatter_add_(0, (hits[:n_keep] // bb).long(), torch.ones((n_keep,), dtype=torch.int32, device=dev))
                    rem = (v_pad - scnt).clamp(min=0)
                    eb[b_i, h_i, q_i] = torch.where(rem > 0, rem.float().clamp(min=1.0).log() + log_alpha, torch.full((nk,), float("-inf"), device=dev))
    if emit_emp_lse and eb is not None:
        pad_b = nk * bb - Lk
        valid_full = valid_k_mask.view(1, 1, 1, Lk) if valid_k_mask is not None else torch.ones((1, 1, 1, Lk), dtype=torch.bool, device=dev)
        unsel = valid_full & (~sel_mask)
        u_pad = torch.nn.functional.pad(unsel, (0, pad_b), value=False) if pad_b > 0 else unsel
        u_v = u_pad.view(B, H, nq, nk, bb)
        rc = u_v.sum(dim=-1, dtype=torch.int32)
        if rem_cnt_out is not None:
            rem_cnt_out.copy_(rc)
        s0p = torch.nn.functional.pad(s0, (0, pad_b), value=float("-inf")) if pad_b > 0 else s0
        s1p = torch.nn.functional.pad(s1, (0, pad_b), value=float("-inf")) if pad_b > 0 else s1
        l0 = torch.logsumexp(torch.where(u_v, s0p.view(B, H, nq, nk, bb), float("-inf")), dim=-1)
        l1 = torch.logsumexp(torch.where(u_v, s1p.view(B, H, nq, nk, bb), float("-inf")), dim=-1)
        eb = torch.where(rc > 0, 0.5 * (l0 + l1), torch.full_like(l0, float("-inf")))
    return Selection(unit="token", idx=tok_idx, count=cnt), eb


__all__ = ["pack_bool_u32", "pack_q_pair_16", "subq_scores", "select_tokens_subq_bitmask"]
