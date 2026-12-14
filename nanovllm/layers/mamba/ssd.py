"""Mamba-2 prefill in plain PyTorch: the chunked SSD algorithm.

Follows `ssd_minimal_discrete` from the Mamba-2 paper (state-spaces/mamba), for one
sequence at a time and with an optional initial state, so chunked prefill can resume
from the state the previous chunk left behind. Prefill is not on the ReplaySSM path,
so this favors clarity over speed.
"""

import torch
import torch.nn.functional as F


def segsum(x: torch.Tensor) -> torch.Tensor:
    """out[..., i, j] = sum(x[..., j+1 : i+1]) for j <= i, -inf above the diagonal."""
    T = x.size(-1)
    x = x[..., None].expand(*x.shape, T)  # x[..., i, j] = x_i
    keep_below = torch.tril(torch.ones(T, T, dtype=torch.bool, device=x.device), diagonal=-1)
    x = x.masked_fill(~keep_below, 0)
    x_segsum = torch.cumsum(x, dim=-2)
    keep = torch.tril(torch.ones(T, T, dtype=torch.bool, device=x.device), diagonal=0)
    return x_segsum.masked_fill(~keep, -torch.inf)


def ssd_chunked(
    x: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    initial_state: torch.Tensor | None = None,
    chunk_size: int = 128,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run the SSM over one sequence.

    Args (all fp32):
        x: (T, H, P) post-conv inputs.
        dt: (T, H) time steps, bias and softplus already applied.
        A: (H,) negative per-head decay.
        B, C: (T, H, N), already expanded from groups to heads.
        initial_state: (H, P, N) or None for a zero state.
    Returns:
        y: (T, H, P) without the D skip term; final_state: (H, P, N).
    """
    T, H, P = x.shape
    N = B.shape[-1]
    pad = (-T) % chunk_size
    if pad:
        # dt = 0 on padded steps: no decay and no input, so the final state is unaffected.
        x = F.pad(x, (0, 0, 0, 0, 0, pad))
        dt = F.pad(dt, (0, 0, 0, pad))
        B = F.pad(B, (0, 0, 0, 0, 0, pad))
        C = F.pad(C, (0, 0, 0, 0, 0, pad))
    c, l = x.shape[0] // chunk_size, chunk_size
    X = (x * dt[..., None]).view(c, l, H, P)
    dA = (dt * A).view(c, l, H).permute(2, 0, 1)  # (H, c, l)
    B = B.view(c, l, H, N)
    C = C.view(c, l, H, N)
    A_cumsum = torch.cumsum(dA, dim=-1)

    # 1. Intra-chunk (diagonal blocks): causal, attention-like.
    scores = torch.einsum("clhn,cshn->hcls", C, B) * torch.exp(segsum(dA))
    Y_diag = torch.einsum("hcls,cshp->clhp", scores, X)

    # 2. State contributed by each chunk, decayed to the chunk's end.
    decay_states = torch.exp(A_cumsum[..., -1:] - A_cumsum)  # (H, c, l)
    states = torch.einsum("clhn,hcl,clhp->chpn", B, decay_states, X)

    # 3. Inter-chunk recurrence over chunk boundaries, seeded with the initial state.
    if initial_state is None:
        initial_state = torch.zeros(H, P, N, dtype=x.dtype, device=x.device)
    states = torch.cat([initial_state[None], states], dim=0)  # (c+1, H, P, N)
    decay_chunk = torch.exp(segsum(F.pad(A_cumsum[..., -1], (1, 0))))  # (H, c+1, c+1)
    new_states = torch.einsum("hzc,chpn->zhpn", decay_chunk, states)
    states, final_state = new_states[:-1], new_states[-1]

    # 4. Read each chunk's incoming state out through C.
    Y_off = torch.einsum("clhn,chpn,hcl->clhp", C, states, torch.exp(A_cumsum))
    y = (Y_diag + Y_off).reshape(c * l, H, P)[:T]
    return y, final_state
