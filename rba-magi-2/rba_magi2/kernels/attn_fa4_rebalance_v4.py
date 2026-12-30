"""AGY v4: Zero-Copy symm_mem NVLink Water-Filling FA4 Work-Stealing (TILE_Q=32).

Key breakthroughs:
1. TILE_Q=32 (32 * GQA(8) = 256 packed Q-rows = 1 exact SM103 2-CTA tile -> 100% bit-exact).
2. Multi-target water-filling scheduler across all 8 GPUs (strictly disjoint donor/receiver/neutral roles).
3. Zero NCCL P2P, zero CPU req.wait(), zero extra VRAM: reuses the idle MoE symm_mem arena
   (`neon_long.OptIn.buffer` on long sequences / `neon_shared._arena` on 4s sequences) + 1us hardware barrier.
4. Pre-FA4 Q-staging overlaps with gate/KV all-gather; post-FA4 returns split pointers
   `(O_loc, L_loc, O_stolen, L_stolen, n_stolen)` directly into Triton `_finish_split`.
"""
from __future__ import annotations

from typing import Callable, Optional
import torch
import torch.distributed as dist

TILE_Q = 32  # 32 * GQA(8) = 256 packed Q-rows = 1 exact SM103 2-CTA tile -> 100% bit-exact!


def compute_waterfill_plan(
    fa_ms_per_rank: list[float],
    rows: int,
    *,
    tile_q: int = TILE_Q,
    max_frac: float = 0.15,
) -> list[tuple[int, int, int]]:
    """Compute multi-target water-filling transfers [(donor, receiver, amt), ...].

    Every rank is strictly either donor, receiver, or neutral (zero buffer aliasing).
    """
    ws = len(fa_ms_per_rank)
    assert ws == 8
    rates = [rows / max(t, 1e-6) for t in fa_ms_per_rank]
    total_rate = sum(rates)
    total_rows = rows * ws
    max_shift = (int(rows * max_frac) // tile_q) * tile_q
    if max_shift < tile_q:
        return []

    excess = []  # [rank, amt_to_offload]
    caps = []    # [rank, amt_to_absorb]
    for r in range(ws):
        ideal = total_rows * (rates[r] / total_rate)
        diff = rows - ideal
        q_diff = int(round(diff / tile_q)) * tile_q
        q_diff = max(-max_shift, min(max_shift, q_diff))
        if q_diff >= tile_q:
            excess.append([r, q_diff])
        elif q_diff <= -tile_q:
            caps.append([r, -q_diff])

    excess.sort(key=lambda x: x[1], reverse=True)
    caps.sort(key=lambda x: x[1], reverse=True)
    plan: list[tuple[int, int, int]] = []
    di = ri = 0
    while di < len(excess) and ri < len(caps):
        d_rank, d_rem = excess[di]
        r_rank, r_rem = caps[ri]
        amt = (min(d_rem, r_rem) // tile_q) * tile_q
        if amt >= tile_q:
            plan.append((d_rank, r_rank, amt))
            excess[di][1] -= amt
            caps[ri][1] -= amt
        if excess[di][1] < tile_q:
            di += 1
        if caps[ri][1] < tile_q:
            ri += 1
    return plan


class FA4RebalancerV4:
    """Zero-copy symm_mem NVLink water-filling FA4 rebalancer with split-pointer _finish support."""

    def __init__(
        self,
        get_exchange: Callable[[], Optional[object]],
        *,
        tile_q: int = TILE_Q,
        max_frac: float = 0.15,
        min_skew_pct: float = 1.2,
        min_expected_save_ms: float = 15.0,
        calib_layers: int = 40,
        min_rows: int = 4096,
    ):
        self.get_exchange = get_exchange
        self.tile_q = tile_q
        self.max_frac = max_frac
        self.min_skew_pct = min_skew_pct
        self.min_expected_save_ms = min_expected_save_ms
        self.calib_layers = calib_layers
        self.min_rows = min_rows
        self.rank = dist.get_rank()
        self.world = dist.get_world_size()
        self.reset()

    def reset(self) -> None:
        self._events: list[tuple[torch.cuda.Event, torch.cuda.Event]] = []
        self._calibrated = False
        self._target_rows: Optional[int] = None
        self.plan: list[tuple[int, int, int]] = []
        self.role: str = "none"  # "donor" | "receiver" | "none"
        self.donor_chunks: list[tuple[int, int, int, int]] = []
        self.total_out: int = 0
        self.recv_chunks: list[tuple[int, int, int, int]] = []
        self.total_in: int = 0
        self.calib_ms: list[float] = []

    def _rows_eligible(self, rows: int) -> bool:
        if self.world != 8 or rows < self.min_rows:
            return False
        if self._target_rows is not None and rows != self._target_rows:
            return False
        return True

    def set_plan(self, plan: list[tuple[int, int, int]]) -> None:
        self.plan = list(plan)
        self._calibrated = True
        self.role = "none"
        self.donor_chunks = []
        self.recv_chunks = []
        self.total_out = 0
        self.total_in = 0
        if not plan:
            return

        d_cursor: dict[int, int] = {}
        r_cursor: dict[int, int] = {}
        for d, r, amt in plan:
            d_off = d_cursor.get(d, 0)
            r_off = r_cursor.get(r, 0)
            d_cursor[d] = d_off + amt
            r_cursor[r] = r_off + amt
            if self.rank == d:
                self.donor_chunks.append((r, d_off, r_off, amt))
            if self.rank == r:
                self.recv_chunks.append((d, d_off, r_off, amt))

        if self.donor_chunks:
            assert not self.recv_chunks, "Rank cannot be both donor and receiver!"
            self.role = "donor"
            self.total_out = d_cursor[self.rank]
        elif self.recv_chunks:
            self.role = "receiver"
            self.total_in = r_cursor[self.rank]

    def _finish_calibration(self, rows: int) -> None:
        torch.cuda.synchronize()
        local_ms = sum(e0.elapsed_time(e1) for e0, e1 in self._events)
        self._events.clear()
        gathered = [0.0] * self.world
        dist.all_gather_object(gathered, local_ms)
        self.calib_ms = gathered
        skew_pct = (max(gathered) - min(gathered)) / max(sum(gathered) / self.world, 1e-6) * 100.0
        plan = (
            compute_waterfill_plan(gathered, rows, tile_q=self.tile_q, max_frac=self.max_frac)
            if skew_pct >= self.min_skew_pct
            else []
        )
        est = list(gathered)
        delta_rows = [0] * self.world
        for d, r, amt in plan:
            delta_rows[d] -= amt
            delta_rows[r] += amt
        for idx in range(self.world):
            est[idx] = gathered[idx] * (rows + delta_rows[idx]) / rows
        exp_save = max(gathered) - max(est)
        if exp_save < self.min_expected_save_ms:
            plan = []
        self.set_plan(plan)
        if self.rank == 0:
            print(
                f"[FA4_REBAL v4] rows={rows} calib_ms={[round(x, 1) for x in gathered]} "
                f"skew={skew_pct:.2f}% exp_save={exp_save:.1f}ms est_max={max(est):.1f}ms "
                f"(mean={sum(gathered) / self.world:.1f}ms) plan={plan}",
                flush=True,
            )

    def _can_use_exchange(self, ex, rows: int) -> bool:
        if ex is None or not self.plan or not self._rows_eligible(rows):
            return False
        need_elems = (rows + max(self.total_in, self.total_out)) * 8192 + max(self.total_in, self.total_out) * 128
        return ex.buf.numel() >= need_elems

    def pre_stage_q(self, q: torch.Tensor, staged_ex: Optional[object] = None) -> Optional[object]:
        """Overlap donor Q writes into receivers' symm_mem with gate projection & KV all-gather."""
        rows = q.shape[0]
        if not self._calibrated or not self.plan or not self._rows_eligible(rows):
            return None
        ex = staged_ex if staged_ex is not None else self.get_exchange()
        if not self._can_use_exchange(ex, rows):
            return None
        cur = torch.cuda.current_stream()
        cur.wait_stream(ex.stream)
        if self.role == "donor":
            for r_rank, d_off, r_off, amt in self.donor_chunks:
                dst = ex.views[r_rank].view(-1)[r_off * 8192 : (r_off + amt) * 8192].view(amt, 64, 128)
                dst.copy_(q[d_off : d_off + amt])
        elif self.role == "receiver":
            q_cat = ex.views[self.rank].view(-1)[: (self.total_in + rows) * 8192].view(self.total_in + rows, 64, 128)
            q_cat[self.total_in :].copy_(q)
        return ex

    def run_fa4_split(
        self,
        flash_attn_func,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        pack_gqa: bool = True,
        staged_ex: Optional[object] = None,
    ):
        """Returns `(o_loc, lse_loc, o_stolen, lse_stolen, n_stolen)`."""
        rows = q.shape[0]
        if not self._rows_eligible(rows):
            return (*flash_attn_func(q[None], k, v, return_lse=True, pack_gqa=pack_gqa), None, None, 0)

        if not self._calibrated:
            if self._target_rows is None:
                self._target_rows = rows
            e0 = torch.cuda.Event(enable_timing=True)
            e1 = torch.cuda.Event(enable_timing=True)
            e0.record()
            o, lse = flash_attn_func(q[None], k, v, return_lse=True, pack_gqa=pack_gqa)
            e1.record()
            self._events.append((e0, e1))
            if len(self._events) >= self.calib_layers:
                self._finish_calibration(rows)
            return o, lse, None, None, 0

        ex = staged_ex
        if ex is None or not self.plan:
            return (*flash_attn_func(q[None], k, v, return_lse=True, pack_gqa=pack_gqa), None, None, 0)

        ex.mem.barrier(channel=0)

        if self.role == "none":
            o_loc, lse_loc = flash_attn_func(q[None], k, v, return_lse=True, pack_gqa=pack_gqa)
            ex.mem.barrier(channel=0)
            return o_loc, lse_loc, None, None, 0

        if self.role == "donor":
            n = self.total_out
            o_loc, lse_loc = flash_attn_func(q[n:][None], k, v, return_lse=True, pack_gqa=pack_gqa)
            ex.mem.barrier(channel=0)
            my_flat = ex.views[self.rank].view(-1)
            o_stolen = my_flat[: n * 8192].view(1, n, 64, 128)
            lse_stolen = my_flat[n * 8192 : n * 8192 + n * 128].view(torch.float32).view(1, n, 64)
            return o_loc, lse_loc, o_stolen, lse_stolen, n

        # receiver
        q_cat = ex.views[self.rank].view(-1)[: (self.total_in + rows) * 8192].view(self.total_in + rows, 64, 128)
        o_cat, lse_cat = flash_attn_func(q_cat[None], k, v, return_lse=True, pack_gqa=pack_gqa)
        lse_f32 = lse_cat if lse_cat.dtype == torch.float32 else lse_cat.float()
        for d_rank, d_off, r_off, amt in self.recv_chunks:
            d_flat = ex.views[d_rank].view(-1)
            d_flat[d_off * 8192 : (d_off + amt) * 8192].view(1, amt, 64, 128).copy_(o_cat[:, r_off : r_off + amt])
            d_total = sum(a for dd, _, a in self.plan if dd == d_rank)
            l_rm = lse_f32[0, :, r_off : r_off + amt].transpose(0, 1).contiguous().view(torch.bfloat16).view(-1)
            l_base = d_total * 8192 + d_off * 128
            d_flat[l_base : l_base + amt * 128].copy_(l_rm)
        ex.mem.barrier(channel=0)
        o_loc = o_cat[:, self.total_in :]
        lse_loc = lse_cat[:, :, self.total_in :]
        return o_loc, lse_loc, None, None, 0
