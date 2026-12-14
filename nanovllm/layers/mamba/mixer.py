import torch
from torch import nn
import torch.nn.functional as F

from nanovllm.layers.linear import ReplicatedLinear
from nanovllm.layers.mamba.replayssm import ReplaySSMBuffers, replayssm_update
from nanovllm.layers.mamba.ssd import ssd_chunked
from nanovllm.layers.mamba.ssu import selective_state_update
from nanovllm.utils.context import get_context


class GatedRMSNorm(nn.Module):
    """Mamba-2 output norm with the gate applied first (norm_before_gate=False),
    normalized per group of `group_size` channels."""

    def __init__(self, hidden_size: int, group_size: int, eps: float):
        super().__init__()
        self.group_size = group_size
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(hidden_size))

    @torch.compile
    def forward(self, x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        x = x.float() * F.silu(gate.float())
        x = x.view(*x.shape[:-1], -1, self.group_size)
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return (x.flatten(-2) * self.weight.float()).to(dtype)


class Mamba2Mixer(nn.Module):
    """Mamba-2 token mixer with per-sequence state slots.

    The model runner fills in the state tensors after construction: `conv_state`
    (slots, conv_dim, K-1) and `ssm_state` (slots, H, P, N), plus, with ReplaySSM, the
    rings `x_cache` / `dt_cache` / `B_cache` and the shared `replay` buffers. Prefill
    writes exact states; decode advances them one token per step, with either the
    baseline kernel or ReplaySSM.
    """

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        head_dim: int,
        n_groups: int,
        ssm_state_size: int,
        conv_kernel: int,
        use_conv_bias: bool,
        use_bias: bool,
        norm_eps: float,
        chunk_size: int = 128,
    ):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.n_groups = n_groups
        self.ssm_state_size = ssm_state_size
        self.conv_kernel = conv_kernel
        self.chunk_size = chunk_size
        self.d_inner = num_heads * head_dim
        self.conv_dim = self.d_inner + 2 * n_groups * ssm_state_size

        self.in_proj = ReplicatedLinear(hidden_size, self.d_inner + self.conv_dim + num_heads, bias=use_bias)
        self.conv1d = nn.Conv1d(self.conv_dim, self.conv_dim, conv_kernel, groups=self.conv_dim, bias=use_conv_bias)
        self.dt_bias = nn.Parameter(torch.empty(num_heads))
        self.A_log = nn.Parameter(torch.empty(num_heads))
        self.D = nn.Parameter(torch.empty(num_heads))
        self.norm = GatedRMSNorm(self.d_inner, self.d_inner // n_groups, norm_eps)
        self.out_proj = ReplicatedLinear(self.d_inner, hidden_size, bias=use_bias)

        self.conv_state = self.ssm_state = torch.tensor([])
        self.x_cache = self.dt_cache = self.B_cache = None
        self.replay: ReplaySSMBuffers | None = None
        self.plans_replay = False  # set on the first Mamba layer: it plans each decode step

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        context = get_context()
        zxbcdt = self.in_proj(hidden_states)
        z, xBC, dt = zxbcdt.split([self.d_inner, self.conv_dim, self.num_heads], dim=-1)
        A = -torch.exp(self.A_log.float())
        if context.is_prefill:
            y = self.prefill(xBC, dt, A, context)
        else:
            y = self.decode(xBC, dt, A, context)
        return self.out_proj(self.norm(y, z))

    def split_xbc(self, xBC: torch.Tensor):
        gn = self.n_groups * self.ssm_state_size
        x, B, C = xBC.split([self.d_inner, gn, gn], dim=-1)
        return (
            x.unflatten(-1, (self.num_heads, self.head_dim)),
            B.unflatten(-1, (self.n_groups, self.ssm_state_size)),
            C.unflatten(-1, (self.n_groups, self.ssm_state_size)),
        )

    def prefill(self, xBC, dt, A, context) -> torch.Tensor:
        cu_seqlens = context.cu_seqlens_q.tolist()
        heads_per_group = self.num_heads // self.n_groups
        ys = []
        for i, (slot, has_initial) in enumerate(zip(context.mamba_slots, context.has_initial_state)):
            start, end = cu_seqlens[i], cu_seqlens[i + 1]
            seq_xbc = xBC[start:end].t()  # (conv_dim, T)
            if has_initial:
                prev = self.conv_state[slot]
            else:
                prev = seq_xbc.new_zeros(self.conv_dim, self.conv_kernel - 1)
            window = torch.cat([prev, seq_xbc], dim=1)
            conv = F.conv1d(window[None], self.conv1d.weight, self.conv1d.bias, groups=self.conv_dim)[0]
            if slot >= 0:  # warmup sequences have no slot
                self.conv_state[slot] = window[:, -(self.conv_kernel - 1):]
            x, B, C = self.split_xbc(F.silu(conv).t())
            x = x.float()
            seq_dt = F.softplus(dt[start:end].float() + self.dt_bias.float())
            init = self.ssm_state[slot].float() if has_initial else None
            y, final_state = ssd_chunked(
                x, seq_dt, A,
                B.float().repeat_interleave(heads_per_group, dim=1),
                C.float().repeat_interleave(heads_per_group, dim=1),
                init, self.chunk_size,
            )
            if slot >= 0:
                self.ssm_state[slot] = final_state.to(self.ssm_state.dtype)
            y = y + x * self.D.float()[:, None]
            ys.append(y.flatten(1).to(xBC.dtype))
        return torch.cat(ys)

    def decode(self, xBC, dt, A, context) -> torch.Tensor:
        idx = context.state_indices
        # Causal conv over the last K tokens: K-1 cached + the new one.
        window = torch.cat([self.conv_state[idx], xBC.unsqueeze(-1)], dim=-1)  # (b, conv_dim, K)
        self.conv_state[idx] = window[..., 1:]
        conv = (window.float() * self.conv1d.weight.squeeze(1).float()).sum(-1)
        if self.conv1d.bias is not None:
            conv = conv + self.conv1d.bias.float()
        xBC = F.silu(conv).to(xBC.dtype)
        x, B, C = self.split_xbc(xBC)
        out = torch.empty_like(x)
        if self.replay is not None:
            if self.plans_replay:
                self.replay.plan(idx)
            replayssm_update(
                self.ssm_state, x, dt, self.dt_bias, A, B, C, self.D, out, idx,
                self.x_cache, self.dt_cache, self.B_cache, self.replay,
            )
        else:
            selective_state_update(self.ssm_state, x, dt, self.dt_bias, A, B, C, self.D, out, idx)
        return out.flatten(1)
