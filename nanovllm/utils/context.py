from dataclasses import dataclass
import torch


@dataclass(slots=True)
class Context:
    is_prefill: bool = False
    cu_seqlens_q: torch.Tensor | None = None
    cu_seqlens_k: torch.Tensor | None = None
    max_seqlen_q: int = 0
    max_seqlen_k: int = 0
    slot_mapping: torch.Tensor | None = None
    context_lens: torch.Tensor | None = None
    block_tables: torch.Tensor | None = None
    # Mamba state slots. Decode: one slot per row, on the GPU. Prefill: per sequence,
    # on the host, with whether the slot already holds this sequence's state (a
    # continuation chunk of a chunked prefill).
    state_indices: torch.Tensor | None = None
    mamba_slots: list[int] | None = None
    has_initial_state: list[bool] | None = None

_CONTEXT = Context()

def get_context():
    return _CONTEXT

def set_context(is_prefill, cu_seqlens_q=None, cu_seqlens_k=None, max_seqlen_q=0, max_seqlen_k=0, slot_mapping=None, context_lens=None, block_tables=None,
                state_indices=None, mamba_slots=None, has_initial_state=None):
    global _CONTEXT
    _CONTEXT = Context(is_prefill, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, slot_mapping, context_lens, block_tables,
                       state_indices, mamba_slots, has_initial_state)

def reset_context():
    global _CONTEXT
    _CONTEXT = Context()
