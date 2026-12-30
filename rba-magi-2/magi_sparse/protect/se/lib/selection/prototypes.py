"""Per-block query moments and two prototypes for 128-aligned layouts."""
from __future__ import annotations

import torch
from torch import Tensor

from magi_sparse.protect.se.harness.errors import Refused
from magi_sparse.protect.se.lib.selection.subq import pack_q_pair_16

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None


if triton is not None:
    @triton.jit
    def _q_aligned_perm_mean_ex2_kernel(
        Q_ptr, PERM_ptr, QP_ptr, QM_ptr, QEX2_ptr, U0_ptr,
        QLO_ptr, QHI_ptr, QPAIR_ptr,
        L_pad, H, scale,
        sq_b, sq_l, sq_h,
        sp_b, sp_h,
        sqp_b, sqp_l, sqp_h,
        sqm_b, sqm_h, sqm_n,
        sqh_b, sqh_h, sqh_n,
        sqpr_b, sqpr_h, sqpr_n,
        WRITE_TOUR_HALVES: tl.constexpr,
        BLOCK: tl.constexpr, SUB: tl.constexpr, D: tl.constexpr,
    ):
        """Fused 1-pass aligned Q permute (src<0 -> 0) + exact valid (q_mean, E[q^2]) + u0 (or direct tour halves)."""
        blk = tl.program_id(0)
        bh = tl.program_id(1).to(tl.int64)
        b = bh // H
        h = bh % H
        base_r = blk * BLOCK
        rd = tl.arange(0, D)
        acc = tl.zeros([D], dtype=tl.float32)
        acc2 = tl.zeros([D], dtype=tl.float32)
        acc_hi = tl.zeros([D], dtype=tl.float32)
        acc_lo = tl.zeros([D], dtype=tl.float32)
        cnt = tl.zeros([], dtype=tl.int32)
        cnt_lo = tl.zeros([], dtype=tl.int32)
        cnt_hi = tl.zeros([], dtype=tl.int32)
        for off in tl.static_range(0, BLOCK, SUB):
            r = base_r + off + tl.arange(0, SUB)
            in_b = r < L_pad
            src = tl.load(PERM_ptr + b * sp_b + h * sp_h + r, mask=in_b, other=-1)
            valid = in_b & (src >= 0)
            src64 = tl.where(valid, src, 0).to(tl.int64)
            x = tl.load(Q_ptr + b * sq_b + src64[:, None] * sq_l + h * sq_h + rd[None, :],
                        mask=valid[:, None], other=0.0)
            r64 = r.to(tl.int64)
            tl.store(QP_ptr + b * sqp_b + r64[:, None] * sqp_l + h * sqp_h + rd[None, :],
                     x, mask=in_b[:, None])
            xf = x.to(tl.float32)
            acc += tl.sum(xf, axis=0)
            acc2 += tl.sum(xf * xf, axis=0)
            c_sub = tl.sum(valid.to(tl.int32), axis=0)
            cnt += c_sub
            if off < (BLOCK // 2):
                acc_lo += tl.sum(xf, axis=0)
                cnt_lo += c_sub
            else:
                acc_hi += tl.sum(xf, axis=0)
                cnt_hi += c_sub
        inv_cnt = 1.0 / tl.maximum(cnt, 1)
        mu = acc * inv_cnt
        ex2 = acc2 * inv_cnt
        qlo = tl.where(cnt_lo > 0, acc_lo * (1.0 / tl.maximum(cnt_lo, 1)), mu)
        qhi = tl.where(cnt_hi > 0, acc_hi * (1.0 / tl.maximum(cnt_hi, 1)), mu)
        blk64 = blk.to(tl.int64)
        m_off = b * sqm_b + h * sqm_h + blk64 * sqm_n + rd
        tl.store(QM_ptr + m_off, mu)
        tl.store(QEX2_ptr + m_off, ex2)
        if WRITE_TOUR_HALVES:
            h_off = b * sqh_b + h * sqh_h + blk64 * sqh_n + rd
            tl.store(QLO_ptr + h_off, qlo.to(QLO_ptr.dtype.element_ty))
            tl.store(QHI_ptr + h_off, qhi.to(QHI_ptr.dtype.element_ty))
            row_lo = ((blk64 // 8) * 16) + (blk64 & 7)
            row_hi = row_lo + 8
            pr_base = b * sqpr_b + h * sqpr_h + rd
            tl.store(QPAIR_ptr + pr_base + row_lo * sqpr_n, (qlo * scale).to(QPAIR_ptr.dtype.element_ty))
            tl.store(QPAIR_ptr + pr_base + row_hi * sqpr_n, (qhi * scale).to(QPAIR_ptr.dtype.element_ty))
        else:
            u0 = qlo - qhi
            unorm = tl.sqrt(tl.sum(u0 * u0, axis=0)) + 1e-8
            tl.store(U0_ptr + m_off, u0 * (1.0 / unorm))

    @triton.jit
    def _q_pc_two_halves_kernel(
        QP_ptr, VALID_ptr, QM_ptr, U0_ptr, QLO_ptr, QHI_ptr, QPAIR_ptr,
        L_pad, H, scale,
        sqp_b, sqp_l, sqp_h,
        sqm_b, sqm_h, sqm_n,
        sqh_b, sqh_h, sqh_n,
        sqpr_b, sqpr_h, sqpr_n,
        PC_ITERS: tl.constexpr,
        BLOCK: tl.constexpr, SUB: tl.constexpr, D: tl.constexpr,
    ):
        """Power-iteration PC bisection per 128-token Q-block -> (q_lo, q_hi) + pre-scaled 16-row interleaved q_pair."""
        blk = tl.program_id(0)
        bh = tl.program_id(1).to(tl.int64)
        b = bh // H
        h = bh % H
        base_r = blk * BLOCK
        rd = tl.arange(0, D)
        blk64 = blk.to(tl.int64)
        m_off = b * sqm_b + h * sqm_h + blk64 * sqm_n + rd
        mu = tl.load(QM_ptr + m_off).to(tl.float32)
        u = tl.load(U0_ptr + m_off).to(tl.float32)

        for _it in tl.static_range(0, PC_ITERS):
            unew = tl.zeros([D], dtype=tl.float32)
            for off in tl.static_range(0, BLOCK, SUB):
                r = base_r + off + tl.arange(0, SUB)
                valid = (r < L_pad) & (tl.load(VALID_ptr + r, mask=(r < L_pad), other=0) != 0)
                r64 = r.to(tl.int64)
                x = tl.load(QP_ptr + b * sqp_b + r64[:, None] * sqp_l + h * sqp_h + rd[None, :],
                            mask=valid[:, None], other=0.0).to(tl.float32)
                dq = tl.where(valid[:, None], x - mu[None, :], 0.0)
                proj = tl.sum(dq * u[None, :], axis=1)
                unew += tl.sum(dq * proj[:, None], axis=0)
            unorm = tl.sqrt(tl.sum(unew * unew, axis=0))
            u = tl.where(unorm > 1e-8, unew * (1.0 / tl.maximum(unorm, 1e-8)), u)

        sum_hi = tl.zeros([D], dtype=tl.float32)
        sum_lo = tl.zeros([D], dtype=tl.float32)
        cnt_hi = tl.zeros([], dtype=tl.int32)
        cnt_lo = tl.zeros([], dtype=tl.int32)
        for off in tl.static_range(0, BLOCK, SUB):
            r = base_r + off + tl.arange(0, SUB)
            valid = (r < L_pad) & (tl.load(VALID_ptr + r, mask=(r < L_pad), other=0) != 0)
            r64 = r.to(tl.int64)
            x = tl.load(QP_ptr + b * sqp_b + r64[:, None] * sqp_l + h * sqp_h + rd[None, :],
                        mask=valid[:, None], other=0.0).to(tl.float32)
            dq = tl.where(valid[:, None], x - mu[None, :], 0.0)
            proj = tl.sum(dq * u[None, :], axis=1)
            m_hi = valid & (proj >= 0.0)
            m_lo = valid & (proj < 0.0)
            sum_hi += tl.sum(tl.where(m_hi[:, None], x, 0.0), axis=0)
            sum_lo += tl.sum(tl.where(m_lo[:, None], x, 0.0), axis=0)
            cnt_hi += tl.sum(m_hi.to(tl.int32), axis=0)
            cnt_lo += tl.sum(m_lo.to(tl.int32), axis=0)

        qhi = tl.where(cnt_hi > 0, sum_hi * (1.0 / tl.maximum(cnt_hi, 1)), mu)
        qlo = tl.where(cnt_lo > 0, sum_lo * (1.0 / tl.maximum(cnt_lo, 1)), mu)
        h_off = b * sqh_b + h * sqh_h + blk64 * sqh_n + rd
        tl.store(QLO_ptr + h_off, qlo.to(QLO_ptr.dtype.element_ty))
        tl.store(QHI_ptr + h_off, qhi.to(QHI_ptr.dtype.element_ty))
        # Direct write into pre-scaled 16-row interleaved WGMMA layout: row_lo = (blk//8)*16 + (blk%8), row_hi = row_lo + 8
        row_lo = ((blk64 // 8) * 16) + (blk64 & 7)
        row_hi = row_lo + 8
        pr_base = b * sqpr_b + h * sqpr_h + rd
        tl.store(QPAIR_ptr + pr_base + row_lo * sqpr_n, (qlo * scale).to(QPAIR_ptr.dtype.element_ty))
        tl.store(QPAIR_ptr + pr_base + row_hi * sqpr_n, (qhi * scale).to(QPAIR_ptr.dtype.element_ty))



def query_prototypes(
    q: Tensor,
    perm_pad: Tensor,
    valid_q: Tensor,
    scale: float,
    *,
    compute_subq: bool = True,
    subq_mode: str = "pc",
    pc_iters: int = 1,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Permute ``q`` into 128-aligned padded ``qp`` and compute ``(qm, qex2, q_lo, q_hi, q_pair_scaled)``."""
    B, _, H, D = q.shape
    L_pad = perm_pad.shape[-1]
    if (perm_pad.shape != (B, H, L_pad) or L_pad % 128 or valid_q.shape != (L_pad,)
            or perm_pad.dtype not in (torch.int32, torch.int64) or valid_q.dtype != torch.bool
            or perm_pad.device != q.device or valid_q.device != q.device):
        raise Refused("expected 128-aligned [B,H,Lpad] indices and shared bool [Lpad] validity on Q device")
    if subq_mode not in ("pc", "tour_half") or pc_iters < 0:
        raise Refused("unknown bisection mode or negative iteration count")
    nq = L_pad // 128
    nq_pair = ((nq + 7) // 8) * 16
    dev = q.device
    qp = torch.empty((B, L_pad, H, D), dtype=q.dtype, device=dev)
    qm = torch.empty((B, H, nq, D), dtype=torch.float32, device=dev)
    qex2 = torch.empty((B, H, nq, D), dtype=torch.float32, device=dev)
    use_tour = compute_subq and (subq_mode == "tour_half")
    if triton is not None and q.is_cuda and q.stride(-1) == 1 and (D & (D - 1)) == 0 and L_pad > 0:
        pc = perm_pad.contiguous()
        q_lo = torch.empty((B, H, nq, D), dtype=q.dtype, device=dev) if compute_subq else qm
        q_hi = torch.empty((B, H, nq, D), dtype=q.dtype, device=dev) if compute_subq else qm
        q_pair = torch.zeros((B, H, nq_pair, D), dtype=q.dtype, device=dev) if compute_subq else qm
        u0 = qm if use_tour else torch.empty((B, H, nq, D), dtype=torch.float32, device=dev)
        _q_aligned_perm_mean_ex2_kernel[(nq, B * H)](
            q, pc, qp, qm, qex2, u0,
            q_lo, q_hi, q_pair,
            L_pad, H, float(scale),
            q.stride(0), q.stride(1), q.stride(2),
            pc.stride(0), pc.stride(1),
            qp.stride(0), qp.stride(1), qp.stride(2),
            qm.stride(0), qm.stride(1), qm.stride(2),
            q_lo.stride(0) if compute_subq else 0, q_lo.stride(1) if compute_subq else 0, q_lo.stride(2) if compute_subq else 0,
            q_pair.stride(0) if compute_subq else 0, q_pair.stride(1) if compute_subq else 0, q_pair.stride(2) if compute_subq else 0,
            WRITE_TOUR_HALVES=use_tour,
            BLOCK=128, SUB=32, D=D, num_warps=4,
        )
        if compute_subq and not use_tour:
            vq_u8 = valid_q.to(torch.uint8).contiguous()
            _q_pc_two_halves_kernel[(nq, B * H)](
                qp, vq_u8, qm, u0, q_lo, q_hi, q_pair,
                L_pad, H, float(scale),
                qp.stride(0), qp.stride(1), qp.stride(2),
                qm.stride(0), qm.stride(1), qm.stride(2),
                q_lo.stride(0), q_lo.stride(1), q_lo.stride(2),
                q_pair.stride(0), q_pair.stride(1), q_pair.stride(2),
                PC_ITERS=int(pc_iters),
                BLOCK=128, SUB=32, D=D, num_warps=4,
            )
            del u0, vq_u8
        elif not compute_subq:
            q_lo = qm.to(q.dtype).contiguous()
            q_hi = q_lo
            q_pair = pack_q_pair_16((qm * float(scale)).to(q.dtype), (qm * float(scale)).to(q.dtype))
        return qp, qm, qex2, q_lo, q_hi, q_pair

    # Exact PyTorch CPU/fallback
    valid_m = perm_pad >= 0
    src_safe = perm_pad.clamp(min=0).long().unsqueeze(-1).expand(B, H, L_pad, D)
    gathered = torch.gather(q.transpose(1, 2), 2, src_safe)
    gathered = torch.where(valid_m.unsqueeze(-1), gathered, torch.zeros_like(gathered))
    qp.copy_(gathered.transpose(1, 2))
    qf = gathered.float().view(B, H, nq, 128, D)
    qv = valid_q.view(1, 1, nq, 128, 1).float()
    cnt = qv.sum(dim=3, keepdim=True).clamp(min=1.0)
    mu = qf.sum(dim=3, keepdim=True) / cnt
    qm.copy_(mu.squeeze(3))
    qex2.copy_(qf.square().sum(dim=3) / cnt.squeeze(3))
    if not compute_subq:
        ql = qm.to(q.dtype).contiguous()
        q_pair = pack_q_pair_16((qm * float(scale)).to(q.dtype), (qm * float(scale)).to(q.dtype))
        return qp, qm, qex2, ql, ql, q_pair
    if use_tour:
        c_lo = qv[:, :, :, :64].sum(dim=3).clamp(min=1.0)
        c_hi = qv[:, :, :, 64:].sum(dim=3).clamp(min=1.0)
        q_lo = torch.where(qv[:, :, :, :64].sum(dim=3) > 0, qf[:, :, :, :64].sum(dim=3) / c_lo, mu.squeeze(3)).to(q.dtype).contiguous()
        q_hi = torch.where(qv[:, :, :, 64:].sum(dim=3) > 0, qf[:, :, :, 64:].sum(dim=3) / c_hi, mu.squeeze(3)).to(q.dtype).contiguous()
        q_pair = pack_q_pair_16((q_lo.float() * float(scale)).to(q.dtype), (q_hi.float() * float(scale)).to(q.dtype))
        return qp, qm, qex2, q_lo, q_hi, q_pair
    dq = (qf - mu) * qv
    # Match the Triton seed for partial halves: use valid counts, not 64.
    def half_mean(start: int) -> Tensor:
        count = qv[:, :, :, start:start+64].sum(dim=3)
        total = qf[:, :, :, start:start+64].sum(dim=3)
        return torch.where(count > 0, total / count.clamp_min(1), mu.squeeze(3))

    u = half_mean(0) - half_mean(64)
    u = u / (u.norm(dim=-1, keepdim=True) + 1e-8)
    for _ in range(int(pc_iters)):
        proj = torch.einsum("bhncd,bhnd->bhnc", dq, u)
        update = torch.einsum("bhncd,bhnc->bhnd", dq, proj)
        norm = update.norm(dim=-1, keepdim=True)
        u = torch.where(norm > 1e-8, update / norm.clamp_min(1e-8), u)
    proj = torch.einsum("bhncd,bhnd->bhnc", dq, u)
    m_hi = (proj >= 0) & valid_q.view(1, 1, nq, 128)
    m_lo = (proj < 0) & valid_q.view(1, 1, nq, 128)
    c_hi = m_hi.float().sum(dim=3, keepdim=True).clamp(min=1.0)
    c_lo = m_lo.float().sum(dim=3, keepdim=True).clamp(min=1.0)
    q_hi = torch.where(m_hi.any(dim=3, keepdim=True), (qf * m_hi.unsqueeze(-1)).sum(dim=3) / c_hi, mu.squeeze(3)).to(q.dtype).contiguous()
    q_lo = torch.where(m_lo.any(dim=3, keepdim=True), (qf * m_lo.unsqueeze(-1)).sum(dim=3) / c_lo, mu.squeeze(3)).to(q.dtype).contiguous()
    q_pair = pack_q_pair_16((q_lo.float() * float(scale)).to(q.dtype), (q_hi.float() * float(scale)).to(q.dtype))
    return qp, qm, qex2, q_lo, q_hi, q_pair



__all__ = ["query_prototypes"]
