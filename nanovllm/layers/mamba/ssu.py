"""Baseline Mamba-2 decode step: the standard selective state update.

Every decode step reads the full SSM state of each (slot, head), applies one token,
and writes the full state back. ReplaySSM (replayssm.py) is measured against this.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def softplus(dt):
    return tl.log(tl.exp(dt) + 1.0)


def ssu_launch_config(dstate: int, headdim: int, batch: int) -> tuple[int, int]:
    """(block_size_m, num_warps). vLLM's `selective_state_update` table, keyed on dstate."""
    if dstate <= 16:
        return 32, 4
    if dstate <= 32:
        return 16, 4
    if dstate <= 64:
        return 8, 4
    if dstate <= 128:
        return 4, 4
    return 4, 8


@triton.jit
def _ssu_kernel(
    state_ptr, x_ptr, dt_ptr, dt_bias_ptr, A_ptr, B_ptr, C_ptr, D_ptr, out_ptr, state_indices_ptr,
    dim, dstate, nheads_ngroups_ratio,
    stride_state_slot, stride_state_head, stride_state_dim,
    stride_x_batch, stride_x_head,
    stride_dt_batch,
    stride_B_batch, stride_B_group,
    stride_C_batch, stride_C_group,
    stride_out_batch, stride_out_head,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_DSTATE: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_b = tl.program_id(1)
    pid_h = tl.program_id(2)
    slot = tl.load(state_indices_ptr + pid_b).to(tl.int64)
    group = pid_h // nheads_ngroups_ratio

    offs_m = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_n = tl.arange(0, BLOCK_SIZE_DSTATE)
    mmask = offs_m < dim
    nmask = offs_n < dstate

    dt = tl.load(dt_ptr + pid_b * stride_dt_batch + pid_h).to(tl.float32)
    dt += tl.load(dt_bias_ptr + pid_h).to(tl.float32)
    dt = tl.where(dt <= 20.0, softplus(dt), dt)
    A = tl.load(A_ptr + pid_h).to(tl.float32)
    D = tl.load(D_ptr + pid_h).to(tl.float32)
    x = tl.load(x_ptr + pid_b * stride_x_batch + pid_h * stride_x_head + offs_m, mask=mmask, other=0.0).to(tl.float32)
    B = tl.load(B_ptr + pid_b * stride_B_batch + group * stride_B_group + offs_n, mask=nmask, other=0.0).to(tl.float32)
    C = tl.load(C_ptr + pid_b * stride_C_batch + group * stride_C_group + offs_n, mask=nmask, other=0.0).to(tl.float32)

    state_ptrs = (
        state_ptr + slot * stride_state_slot + pid_h * stride_state_head
        + offs_m[:, None] * stride_state_dim + offs_n[None, :]
    )
    smask = mmask[:, None] & nmask[None, :]
    state = tl.load(state_ptrs, mask=smask, other=0.0).to(tl.float32)
    state = state * tl.exp(A * dt) + (x * dt)[:, None] * B[None, :]
    tl.store(state_ptrs, state.to(state_ptr.dtype.element_ty), mask=smask)

    out = tl.sum(state * C[None, :], axis=1) + x * D
    tl.store(out_ptr + pid_b * stride_out_batch + pid_h * stride_out_head + offs_m, out, mask=mmask)


def selective_state_update(
    state: torch.Tensor,           # (slots, H, P, N), updated in place
    x: torch.Tensor,               # (batch, H, P)
    dt: torch.Tensor,              # (batch, H) raw, before bias / softplus
    dt_bias: torch.Tensor,         # (H,)
    A: torch.Tensor,               # (H,) fp32, negative
    B: torch.Tensor,               # (batch, G, N)
    C: torch.Tensor,               # (batch, G, N)
    D: torch.Tensor,               # (H,)
    out: torch.Tensor,             # (batch, H, P)
    state_indices: torch.Tensor,   # (batch,) state slot per row
    launch: tuple[int, int] | None = None,
) -> torch.Tensor:
    batch, nheads, dim = x.shape
    dstate = state.shape[-1]
    ngroups = B.shape[1]
    assert state.stride(-1) == 1 and x.stride(-1) == 1 and B.stride(-1) == 1 and C.stride(-1) == 1
    assert dt.stride(-1) == 1 and out.stride(-1) == 1
    block_m, num_warps = launch or ssu_launch_config(dstate, dim, batch)
    grid = (triton.cdiv(dim, block_m), batch, nheads)
    _ssu_kernel[grid](
        state, x, dt, dt_bias, A, B, C, D, out, state_indices,
        dim, dstate, nheads // ngroups,
        state.stride(0), state.stride(1), state.stride(2),
        x.stride(0), x.stride(1),
        dt.stride(0),
        B.stride(0), B.stride(1),
        C.stride(0), C.stride(1),
        out.stride(0), out.stride(1),
        BLOCK_SIZE_M=block_m,
        BLOCK_SIZE_DSTATE=triton.next_power_of_2(dstate),
        num_warps=num_warps,
    )
    return out


@triton.jit
def _ssu_spec_kernel(
    state_ptr, x_ptr, dt_ptr, dt_bias_ptr, A_ptr, B_ptr, C_ptr, D_ptr, out_ptr,
    state_indices_ptr, num_accepted_ptr,
    window, dim, dstate, nheads_ngroups_ratio,
    stride_state_slot, stride_state_head, stride_state_dim,
    stride_x_batch, stride_x_tok, stride_x_head,
    stride_dt_batch, stride_dt_tok,
    stride_B_batch, stride_B_tok, stride_B_group,
    stride_C_batch, stride_C_tok, stride_C_group,
    stride_out_batch, stride_out_tok, stride_out_head,
    stride_si_batch,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_DSTATE: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_b = tl.program_id(1)
    pid_h = tl.program_id(2)
    group = pid_h // nheads_ngroups_ratio
    si = state_indices_ptr + pid_b * stride_si_batch
    # The last step committed num_accepted tokens; its state is in that token's slot.
    src = tl.load(si + tl.load(num_accepted_ptr + pid_b) - 1).to(tl.int64)

    offs_m = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_n = tl.arange(0, BLOCK_SIZE_DSTATE)
    mmask = offs_m < dim
    nmask = offs_n < dstate
    smask = mmask[:, None] & nmask[None, :]
    head_off = pid_h * stride_state_head + offs_m[:, None] * stride_state_dim + offs_n[None, :]
    state = tl.load(state_ptr + src * stride_state_slot + head_off, mask=smask, other=0.0).to(tl.float32)

    A = tl.load(A_ptr + pid_h).to(tl.float32)
    D = tl.load(D_ptr + pid_h).to(tl.float32)
    dt_bias = tl.load(dt_bias_ptr + pid_h).to(tl.float32)
    for t in range(window):
        dt = tl.load(dt_ptr + pid_b * stride_dt_batch + t * stride_dt_tok + pid_h).to(tl.float32) + dt_bias
        dt = tl.where(dt <= 20.0, softplus(dt), dt)
        x = tl.load(x_ptr + pid_b * stride_x_batch + t * stride_x_tok + pid_h * stride_x_head + offs_m,
                    mask=mmask, other=0.0).to(tl.float32)
        B = tl.load(B_ptr + pid_b * stride_B_batch + t * stride_B_tok + group * stride_B_group + offs_n,
                    mask=nmask, other=0.0).to(tl.float32)
        C = tl.load(C_ptr + pid_b * stride_C_batch + t * stride_C_tok + group * stride_C_group + offs_n,
                    mask=nmask, other=0.0).to(tl.float32)
        state = state * tl.exp(A * dt) + (x * dt)[:, None] * B[None, :]
        dst = tl.load(si + t).to(tl.int64)
        tl.store(state_ptr + dst * stride_state_slot + head_off, state.to(state_ptr.dtype.element_ty), mask=smask)
        out = tl.sum(state * C[None, :], axis=1) + x * D
        tl.store(out_ptr + pid_b * stride_out_batch + t * stride_out_tok + pid_h * stride_out_head + offs_m,
                 out, mask=mmask)


def selective_state_update_spec(
    state: torch.Tensor,           # (slots, H, P, N)
    x: torch.Tensor,               # (batch, W, H, P)
    dt: torch.Tensor,              # (batch, W, H) raw, before bias / softplus
    dt_bias: torch.Tensor,         # (H,)
    A: torch.Tensor,               # (H,) fp32, negative
    B: torch.Tensor,               # (batch, W, G, N)
    C: torch.Tensor,               # (batch, W, G, N)
    D: torch.Tensor,               # (H,)
    out: torch.Tensor,             # (batch, W, H, P)
    state_indices: torch.Tensor,   # (batch, W): one state slot per window token
    num_accepted: torch.Tensor,    # (batch,) tokens committed by the previous step, >= 1
    launch: tuple[int, int] | None = None,
) -> torch.Tensor:
    """Baseline speculative verify step (vLLM's scheme): each row reads the state left
    in slot state_indices[b, num_accepted[b] - 1], runs the W window tokens, and writes the
    state after token t to slot state_indices[b, t], so any accepted prefix can be resumed.
    Costs one state read and W state writes per row."""
    batch, window, nheads, dim = x.shape
    dstate = state.shape[-1]
    ngroups = B.shape[2]
    assert state.stride(-1) == 1 and x.stride(-1) == 1 and B.stride(-1) == 1 and C.stride(-1) == 1
    assert dt.stride(-1) == 1 and out.stride(-1) == 1 and state_indices.stride(-1) == 1
    block_m, num_warps = launch or ssu_launch_config(dstate, dim, batch)
    grid = (triton.cdiv(dim, block_m), batch, nheads)
    _ssu_spec_kernel[grid](
        state, x, dt, dt_bias, A, B, C, D, out, state_indices, num_accepted,
        window, dim, dstate, nheads // ngroups,
        state.stride(0), state.stride(1), state.stride(2),
        x.stride(0), x.stride(1), x.stride(2),
        dt.stride(0), dt.stride(1),
        B.stride(0), B.stride(1), B.stride(2),
        C.stride(0), C.stride(1), C.stride(2),
        out.stride(0), out.stride(1), out.stride(2),
        state_indices.stride(0),
        BLOCK_SIZE_M=block_m,
        BLOCK_SIZE_DSTATE=triton.next_power_of_2(dstate),
        num_warps=num_warps,
    )
    return out
