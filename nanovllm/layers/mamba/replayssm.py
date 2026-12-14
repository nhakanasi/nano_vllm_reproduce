# Ported from vLLM (Apache-2.0, Copyright contributors to the vLLM project):
#   vllm/model_executor/layers/mamba/ops/selective_state_update_replayssm_output_only.py
#   vllm/model_executor/layers/mamba/ops/ssu_dispatch.py  (decode planner)
#   vllm/model_executor/layers/mamba/ops/replayssm_config.py
# ReplaySSM: https://tridao.me/blog/2026/replayssm/
#
# Trimmed for nano-vllm: no stochastic rounding, no prefix-cache alignment, no
# speculative decoding, state indices always given, per-head scalar dt/A/D/dt_bias
# passed as 1-D tensors, and the output gate z is left to the caller (Nemotron-H
# gates inside its grouped RMSNorm).
"""ReplaySSM decode step for Mamba-2 (non-speculative, "output-only" route).

Each state slot keeps a checkpoint state S_0 plus a ring of the inputs seen since it
was written (x, B, and dt after bias/softplus). With k tokens in the ring and the
current token at position k:

    y = exp(A * sum dt) * (S_0 C)  +  sum_j dt_j * exp(A * (cum_k - cum_j)) * (B_j . C) * x_j

On a normal step the kernel computes y from S_0 and the ring, never writes S_0, and
appends the current token to the ring. On the flush step (ring position L-1) it
rebuilds S = decay * S_0 + x^T (B * scale) with one matmul, stores it as the new
checkpoint, and the ring restarts. The full state is written once every L steps.
"""

from dataclasses import dataclass

import torch
import triton
import triton.language as tl

from nanovllm.layers.mamba.ssu import softplus


def _dstate_tile(dstate: int, tile: int) -> int:
    return max(16, min(tile, triton.next_power_of_2(dstate)))


def replayssm_launch_config(dstate: int, headdim: int, buffer_len: int, batch: int) -> tuple[int, int, int, int, int]:
    """(block_size_m, num_warps, nf_dstate_tile, fl_dstate_tile, num_stages).

    Tuning hook. Today it returns vLLM's defaults for GPUs other than datacenter
    Blackwell (sm_100), which is the branch an RTX 50xx (sm_120) takes in vLLM.
    nf = the normal (no-flush) route, fl = the flush route.
    """
    return 16, 1, _dstate_tile(dstate, 64), _dstate_tile(dstate, 128), 2


@triton.jit
def _plan_replayssm_decode_kernel(
    ring_pos_ptr, state_indices_ptr, write_pos_ptr, is_flush_ptr, n_rows,
    BUFFER_LEN: tl.constexpr,
    BLOCK: tl.constexpr,
):
    rows = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = rows < n_rows
    slots = tl.load(state_indices_ptr + rows, mask=mask, other=0).to(tl.int64)
    pos = tl.load(ring_pos_ptr + slots, mask=mask, other=0)
    pos = tl.minimum(pos, BUFFER_LEN - 1)
    flush = pos == BUFFER_LEN - 1
    tl.store(write_pos_ptr + rows, pos, mask=mask)
    tl.store(is_flush_ptr + rows, flush.to(tl.int8), mask=mask)
    tl.store(ring_pos_ptr + slots, tl.where(flush, 0, pos + 1), mask=mask)


@dataclass
class ReplaySSMBuffers:
    """Persistent ReplaySSM bookkeeping shared by every Mamba layer.

    Per-layer rings (x, B, dt) live on each mixer; these tensors are the same for all
    layers because every layer consumes the same tokens.
    """
    buffer_len: int            # L: ring capacity; the full state is written every L steps
    ring_pos: torch.Tensor     # (num_slots,) int32: tokens buffered since the slot's last state write
    write_pos: torch.Tensor    # (max_rows,) int32: this step's ring position per decode row
    is_flush: torch.Tensor     # (max_rows,) int8: this step flushes the row
    bc_pre: torch.Tensor       # (max_rows, ngroups, L) fp32 scratch, rewritten by every layer

    def plan(self, state_indices: torch.Tensor):
        """Once per decode step, before the first Mamba layer: set write_pos / is_flush
        for each row and advance (or restart) its slot's ring counter. GPU-only, so it
        is captured inside the decode CUDA graph."""
        n_rows = state_indices.numel()
        if n_rows == 0:
            return
        block = 128
        _plan_replayssm_decode_kernel[(triton.cdiv(n_rows, block),)](
            self.ring_pos, state_indices, self.write_pos, self.is_flush, n_rows,
            BUFFER_LEN=self.buffer_len, BLOCK=block,
        )

    def reset_slots(self, slots: torch.Tensor):
        """The slots' states are exact again (prefill just wrote them): empty their rings."""
        self.ring_pos[slots] = 0


@triton.jit
def _replayssm_precompute_kernel(
    B_ptr, C_ptr, B_cache_ptr, write_pos_ptr, is_flush_ptr, bc_pre_ptr, state_indices_ptr,
    dstate,
    stride_B_batch, stride_B_group,
    stride_C_batch, stride_C_group,
    stride_Bc_slot, stride_Bc_group, stride_Bc_pos,
    stride_bc_batch, stride_bc_group,
    MAX_CACHE_LEN: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    BLOCK_SIZE_DSTATE: tl.constexpr,
):
    """bc[k] = B_k . C_current for the ring tokens plus the current one, per (row, group)."""
    pid_b = tl.program_id(0)
    pid_g = tl.program_id(1)
    # Flush rows rebuild the state instead and never read bc.
    if tl.load(is_flush_ptr + pid_b) != 0:
        return
    slot = tl.load(state_indices_ptr + pid_b).to(tl.int64)
    offs_k = tl.arange(0, BLOCK_SIZE_K)
    offs_n = tl.arange(0, BLOCK_SIZE_DSTATE)
    nmask = offs_n < dstate
    write_pos = tl.load(write_pos_ptr + pid_b).to(tl.int64)

    B_cur = tl.load(B_ptr + pid_b * stride_B_batch + pid_g * stride_B_group + offs_n, mask=nmask, other=0.0)
    C = tl.load(C_ptr + pid_b * stride_C_batch + pid_g * stride_C_group + offs_n, mask=nmask, other=0.0)
    B_cache = tl.load(
        B_cache_ptr + slot * stride_Bc_slot + pid_g * stride_Bc_group
        + offs_k[:, None] * stride_Bc_pos + offs_n[None, :],
        mask=(offs_k[:, None] < write_pos) & nmask[None, :],
        other=0.0,
    )
    B_all = tl.where(offs_k[:, None] == write_pos, B_cur[None, :], B_cache)
    bc = tl.sum(B_all.to(tl.float32) * C[None, :].to(tl.float32), axis=1)
    tl.store(
        bc_pre_ptr + pid_b * stride_bc_batch + pid_g * stride_bc_group + offs_k,
        bc,
        mask=(offs_k <= write_pos) & (offs_k < MAX_CACHE_LEN),
    )


@triton.jit
def _replayssm_kernel(
    state_ptr, x_ptr, dt_ptr, dt_bias_ptr, A_ptr, B_ptr, C_ptr, D_ptr, out_ptr,
    x_cache_ptr, dt_cache_ptr, B_cache_ptr, bc_pre_ptr,
    write_pos_ptr, is_flush_ptr, state_indices_ptr,
    dim, dstate, nheads_ngroups_ratio,
    stride_state_slot, stride_state_head, stride_state_dim,
    stride_x_batch, stride_x_head,
    stride_dt_batch,
    stride_B_batch, stride_B_group,
    stride_C_batch, stride_C_group,
    stride_out_batch, stride_out_head,
    stride_xc_slot, stride_xc_head, stride_xc_pos,
    stride_dtc_slot, stride_dtc_head,
    stride_Bc_slot, stride_Bc_group, stride_Bc_pos,
    stride_bc_batch, stride_bc_group,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_K_CACHE: tl.constexpr,
    BLOCK_SIZE_K_DOT: tl.constexpr,
    NF_DSTATE_TILE: tl.constexpr,
    NF_NDS: tl.constexpr,
    FL_DSTATE_TILE: tl.constexpr,
    FL_NDS: tl.constexpr,
    BLOCK_SIZE_DSTATE: tl.constexpr,
    DOT_PRECISION: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_b = tl.program_id(1)
    pid_h = tl.program_id(2)
    slot = tl.load(state_indices_ptr + pid_b).to(tl.int64)
    group = pid_h // nheads_ngroups_ratio
    offs_m = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    mmask = offs_m < dim
    offs_n_full = tl.arange(0, BLOCK_SIZE_DSTATE)

    write_pos = tl.load(write_pos_ptr + pid_b).to(tl.int64)
    is_flush = tl.load(is_flush_ptr + pid_b) != 0

    state_ptr += slot * stride_state_slot + pid_h * stride_state_head
    x_ptr += pid_b * stride_x_batch + pid_h * stride_x_head
    B_ptr += pid_b * stride_B_batch + group * stride_B_group
    C_ptr += pid_b * stride_C_batch + group * stride_C_group
    out_ptr += pid_b * stride_out_batch + pid_h * stride_out_head
    x_cache_ptr += slot * stride_xc_slot + pid_h * stride_xc_head
    dt_cache_ptr += slot * stride_dtc_slot + pid_h * stride_dtc_head
    B_cache_ptr += slot * stride_Bc_slot + group * stride_Bc_group
    bc_pre_ptr += pid_b * stride_bc_batch + group * stride_bc_group

    # Current token: dt (+ bias, softplus), scalar A, x.
    dt_cur = tl.load(dt_ptr + pid_b * stride_dt_batch + pid_h).to(tl.float32)
    dt_cur += tl.load(dt_bias_ptr + pid_h).to(tl.float32)
    dt_cur = tl.where(dt_cur <= 20.0, softplus(dt_cur), dt_cur)
    A = tl.load(A_ptr + pid_h).to(tl.float32)
    x_cur = tl.load(x_ptr + offs_m, mask=mmask, other=0.0)

    if not is_flush:
        # Output-only route: y = total_decay * (S_0 C) + sum_j scale_j * bc_j * x_j,
        # with no state write. Then append the current token to the ring.
        offs_k = tl.arange(0, BLOCK_SIZE_K_CACHE)
        dt_all = tl.load(dt_cache_ptr + offs_k, mask=offs_k < write_pos, other=0.0).to(tl.float32)
        dt_all = tl.where(offs_k == write_pos, dt_cur, dt_all)
        dA_cumsum = A * tl.cumsum(dt_all, axis=0)
        dA_total = A * tl.sum(dt_all, axis=0)
        total_decay = tl.exp(dA_total)
        scale = dt_all * tl.exp(dA_total - dA_cumsum)
        scale = tl.where(offs_k <= write_pos, scale, 0.0)

        x_all = tl.load(
            x_cache_ptr + offs_m[:, None] + offs_k[None, :] * stride_xc_pos,
            mask=mmask[:, None] & (offs_k[None, :] < write_pos),
            other=0.0,
        )
        x_all = tl.where(offs_k[None, :] == write_pos, x_cur[:, None], x_all)

        # Decayed checkpoint readout S_0 C, streamed over dstate tiles.
        offs_nt = tl.arange(0, NF_DSTATE_TILE)
        ck_acc = tl.zeros([BLOCK_SIZE_M], dtype=tl.float32)
        for i in tl.static_range(NF_NDS):
            offs_n = i * NF_DSTATE_TILE + offs_nt
            nmask = offs_n < dstate
            st = tl.load(
                state_ptr + offs_m[:, None] * stride_state_dim + offs_n[None, :],
                mask=mmask[:, None] & nmask[None, :],
                other=0.0,
            )
            c_chunk = tl.load(C_ptr + offs_n, mask=nmask, other=0.0).to(tl.float32)
            ck_acc += tl.sum(st.to(tl.float32) * c_chunk[None, :], axis=1)
        bc = tl.load(bc_pre_ptr + offs_k, mask=offs_k <= write_pos, other=0.0)
        out = ck_acc * total_decay + tl.sum(x_all.to(tl.float32) * (scale * bc)[None, :], axis=1)

        tl.store(x_cache_ptr + offs_m + write_pos * stride_xc_pos, x_cur, mask=mmask)
        if pid_m == 0:
            tl.store(dt_cache_ptr + write_pos, dt_cur)
            B_cur = tl.load(B_ptr + offs_n_full, mask=offs_n_full < dstate, other=0.0)
            tl.store(B_cache_ptr + write_pos * stride_Bc_pos + offs_n_full, B_cur, mask=offs_n_full < dstate)
    else:
        # Flush route: S = total_decay * S_0 + x_all @ (B_all * scale), store it as the
        # new checkpoint, then y = S C. Streamed over dstate tiles.
        offs_kd = tl.arange(0, BLOCK_SIZE_K_DOT)
        dt_all_d = tl.load(dt_cache_ptr + offs_kd, mask=offs_kd < write_pos, other=0.0).to(tl.float32)
        dt_all_d = tl.where(offs_kd == write_pos, dt_cur, dt_all_d)
        dA_cumsum_d = A * tl.cumsum(dt_all_d, axis=0)
        dA_total_d = A * tl.sum(dt_all_d, axis=0)
        total_decay_d = tl.exp(dA_total_d)
        scale_d = dt_all_d * tl.exp(dA_total_d - dA_cumsum_d)
        scale_d = tl.where(offs_kd <= write_pos, scale_d, 0.0)

        x_all_d = tl.load(
            x_cache_ptr + offs_m[:, None] + offs_kd[None, :] * stride_xc_pos,
            mask=mmask[:, None] & (offs_kd[None, :] < write_pos),
            other=0.0,
        )
        x_all_d = tl.where(offs_kd[None, :] == write_pos, x_cur[:, None], x_all_d)
        x_all_ty = x_all_d.to(x_ptr.dtype.element_ty)

        offs_nt_f = tl.arange(0, FL_DSTATE_TILE)
        out = tl.zeros([BLOCK_SIZE_M], dtype=tl.float32)
        for i in tl.static_range(FL_NDS):
            offs_n_f = i * FL_DSTATE_TILE + offs_nt_f
            nmask_f = offs_n_f < dstate
            B_all = tl.load(
                B_cache_ptr + offs_kd[:, None] * stride_Bc_pos + offs_n_f[None, :],
                mask=(offs_kd[:, None] < write_pos) & nmask_f[None, :],
                other=0.0,
            )
            B_cur_tile = tl.load(B_ptr + offs_n_f, mask=nmask_f, other=0.0)
            B_all = tl.where(offs_kd[:, None] == write_pos, B_cur_tile[None, :], B_all)
            B_scaled = (B_all.to(tl.float32) * scale_d[:, None]).to(x_ptr.dtype.element_ty)
            delta = tl.dot(x_all_ty, B_scaled, input_precision=DOT_PRECISION)
            # Locals here are named apart from the normal route's: Triton merges
            # same-named variables at the if/else exit, and the tile widths differ.
            state_ptrs = state_ptr + offs_m[:, None] * stride_state_dim + offs_n_f[None, :]
            smask_f = mmask[:, None] & nmask_f[None, :]
            st_f = tl.load(state_ptrs, mask=smask_f, other=0.0)
            state_new = st_f.to(tl.float32) * total_decay_d + delta.to(tl.float32)
            tl.store(state_ptrs, state_new.to(st_f.dtype), mask=smask_f)
            c_chunk_f = tl.load(C_ptr + offs_n_f, mask=nmask_f, other=0.0).to(tl.float32)
            out += tl.sum(state_new * c_chunk_f[None, :], axis=1)

    out += x_cur.to(tl.float32) * tl.load(D_ptr + pid_h).to(tl.float32)
    tl.store(out_ptr + offs_m, out, mask=mmask)


def replayssm_update(
    state: torch.Tensor,           # (slots, H, P, N) checkpoints, written on flush steps only
    x: torch.Tensor,               # (batch, H, P)
    dt: torch.Tensor,              # (batch, H) raw, before bias / softplus
    dt_bias: torch.Tensor,         # (H,)
    A: torch.Tensor,               # (H,) fp32, negative
    B: torch.Tensor,               # (batch, G, N)
    C: torch.Tensor,               # (batch, G, N)
    D: torch.Tensor,               # (H,)
    out: torch.Tensor,             # (batch, H, P)
    state_indices: torch.Tensor,   # (batch,) state slot per row
    x_cache: torch.Tensor,         # (slots, H, L, P) ring, same dtype as x
    dt_cache: torch.Tensor,        # (slots, H, L) ring, fp32, dt after bias / softplus
    B_cache: torch.Tensor,         # (slots, G, L, N) ring, same dtype as B
    buffers: ReplaySSMBuffers,     # write_pos / is_flush must already be planned for this step
    launch: tuple[int, int, int, int, int] | None = None,
) -> torch.Tensor:
    batch, nheads, dim = x.shape
    dstate = state.shape[-1]
    ngroups = B.shape[1]
    L = buffers.buffer_len
    assert x_cache.shape[1:] == (nheads, L, dim)
    assert dt_cache.shape[1:] == (nheads, L) and dt_cache.dtype == torch.float32
    assert B_cache.shape[1:] == (ngroups, L, dstate)
    for t in (state, x, B, C, x_cache, dt_cache, B_cache, out, dt):
        assert t.stride(-1) == 1
    bc_pre = buffers.bc_pre
    assert bc_pre.shape[0] >= batch and bc_pre.shape[1] == ngroups and bc_pre.shape[2] == L

    block_k_cache = max(1, triton.next_power_of_2(L))
    block_k_dot = max(16, block_k_cache)
    block_dstate = triton.next_power_of_2(dstate)
    block_m, num_warps, nf_tile, fl_tile, num_stages = launch or replayssm_launch_config(dstate, dim, L, batch)
    nf_tile, fl_tile = _dstate_tile(dstate, nf_tile), _dstate_tile(dstate, fl_tile)

    _replayssm_precompute_kernel[(batch, ngroups)](
        B, C, B_cache, buffers.write_pos, buffers.is_flush, bc_pre, state_indices,
        dstate,
        B.stride(0), B.stride(1),
        C.stride(0), C.stride(1),
        B_cache.stride(0), B_cache.stride(1), B_cache.stride(2),
        bc_pre.stride(0), bc_pre.stride(1),
        MAX_CACHE_LEN=L,
        BLOCK_SIZE_K=block_k_cache,
        BLOCK_SIZE_DSTATE=block_dstate,
        num_warps=2,
    )
    grid = (triton.cdiv(dim, block_m), batch, nheads)
    _replayssm_kernel[grid](
        state, x, dt, dt_bias, A, B, C, D, out,
        x_cache, dt_cache, B_cache, bc_pre,
        buffers.write_pos, buffers.is_flush, state_indices,
        dim, dstate, nheads // ngroups,
        state.stride(0), state.stride(1), state.stride(2),
        x.stride(0), x.stride(1),
        dt.stride(0),
        B.stride(0), B.stride(1),
        C.stride(0), C.stride(1),
        out.stride(0), out.stride(1),
        x_cache.stride(0), x_cache.stride(1), x_cache.stride(2),
        dt_cache.stride(0), dt_cache.stride(1),
        B_cache.stride(0), B_cache.stride(1), B_cache.stride(2),
        bc_pre.stride(0), bc_pre.stride(1),
        BLOCK_SIZE_M=block_m,
        BLOCK_SIZE_K_CACHE=block_k_cache,
        BLOCK_SIZE_K_DOT=block_k_dot,
        NF_DSTATE_TILE=nf_tile,
        NF_NDS=triton.cdiv(block_dstate, nf_tile),
        FL_DSTATE_TILE=fl_tile,
        FL_NDS=triton.cdiv(block_dstate, fl_tile),
        BLOCK_SIZE_DSTATE=block_dstate,
        DOT_PRECISION="tf32x3",
        num_warps=num_warps,
        num_stages=num_stages,
    )
    return out
