"""MoE dispatch/combine backends for expert parallelism.

Both backends implement the same two collectives over the N EP ranks, with every rank
contributing T tokens (padded equal by the model runner):

    dispatch(x)  All-Gather      x (T, H)    -> x_all (N*T, H), rank r's tokens at rows [r*T, (r+1)*T)
    combine(y)   Reduce-Scatter  y (N*T, H)  -> sum over ranks of y[r*T:(r+1)*T] on rank r

"nccl" is torch.distributed (what vLLM uses by default); "thunderep" is the host-staged
design from arXiv 2609.40093 (see thunderep.py).
"""

import torch
import torch.distributed as dist

from nanovllm.utils.profiling import region


def sequential_moe(comm, x: torch.Tensor, experts) -> torch.Tensor:
    """One MoE layer under EP: gather every rank's tokens, apply this rank's experts,
    sum the partial outputs back to the tokens' owners. `experts` maps (rows, H) tokens
    to their (rows, H) output from this rank's experts."""
    with region("comm.dispatch"):
        x = comm.dispatch(x)                               # (T, H) -> (N*T, H)
    y = experts(x)
    with region("comm.combine"):
        return comm.combine(y)                             # (N*T, H) -> (T, H)


class NcclEPComm:

    def __init__(self, world_size: int):
        self.world_size = world_size

    def dispatch(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty(self.world_size * x.size(0), x.size(1), dtype=x.dtype, device=x.device)
        dist.all_gather_into_tensor(out, x)
        return out

    def combine(self, y: torch.Tensor) -> torch.Tensor:
        out = torch.empty(y.size(0) // self.world_size, y.size(1), dtype=y.dtype, device=y.device)
        dist.reduce_scatter_tensor(out, y)
        return out

    def moe(self, x: torch.Tensor, experts) -> torch.Tensor:
        return sequential_moe(self, x, experts)

    def close(self):
        pass


def make_ep_comm(config, rank: int, cpu_group, max_tokens: int, hidden_size: int, dtype: torch.dtype):
    if config.ep_comm == "nccl":
        return NcclEPComm(config.world_size)
    from nanovllm.distributed.thunderep import ThunderEP
    # Prefill (DMA channel) carries up to max_tokens per rank; decode (SM channel) one per sequence.
    return ThunderEP(rank, config.world_size, cpu_group, max_tokens, config.max_num_seqs,
                     hidden_size, dtype, config.thunderep_chunks, config.thunderep_reduce,
                     config.thunderep_overlap)
