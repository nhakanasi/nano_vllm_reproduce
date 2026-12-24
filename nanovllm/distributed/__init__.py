"""Parallel layout of this process.

Tensor parallelism (TP) shards every linear layer across the ranks. Expert parallelism (EP)
follows vLLM's data-parallel-attention layout instead: every rank holds the full dense
weights and runs attention for its own sequences, while the MoE experts are split across
ranks. The two are exclusive here: a run uses either TP or EP over all its ranks.
"""

_tp_size, _tp_rank = 1, 0
_ep_size, _ep_rank = 1, 0
_ep_comm = None


def init_parallel(tp_size: int, ep_size: int, rank: int):
    global _tp_size, _tp_rank, _ep_size, _ep_rank
    assert tp_size == 1 or ep_size == 1, "TP and EP cannot be combined"
    _tp_size, _tp_rank = tp_size, rank if tp_size > 1 else 0
    _ep_size, _ep_rank = ep_size, rank if ep_size > 1 else 0


def get_tp_size() -> int:
    return _tp_size


def get_tp_rank() -> int:
    return _tp_rank


def get_ep_size() -> int:
    return _ep_size


def get_ep_rank() -> int:
    return _ep_rank


def set_ep_comm(comm):
    global _ep_comm
    _ep_comm = comm


def get_ep_comm():
    """The dispatch/combine backend for MoE layers, or None without EP."""
    return _ep_comm
