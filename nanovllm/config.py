import os
from dataclasses import dataclass
import torch
from transformers import AutoConfig


@dataclass(slots=True)
class Config:
    model: str
    max_num_batched_tokens: int = 16384    # per rank with EP
    max_num_seqs: int = 512                # per rank with EP
    max_model_len: int = 4096
    gpu_memory_utilization: float = 0.9
    tensor_parallel_size: int = 1
    # Expert parallelism with data-parallel attention: each rank runs its own sequences
    # and holds 1/N of the experts. ep_comm picks the MoE dispatch/combine backend:
    #   "nccl"       torch.distributed All-Gather / Reduce-Scatter (vLLM's default path)
    #   "thunderep"  host-staged single-step collectives (arXiv 2609.40093)
    expert_parallel_size: int = 1
    ep_comm: str = "nccl"
    # ThunderEP combine: reduce remote blocks on the destination GPU ("gpu", the paper's
    # choice), in host memory by the CPU ("cpu"), or time both at start-up ("auto").
    thunderep_reduce: str = "gpu"
    thunderep_chunks: int = 4              # DMA pipeline depth per transfer (prefill path)
    # Prefill: overlap expert compute with the transfers (needs reduce "gpu"). Off by default:
    # on 2xT4 it hides ~75% of EP comm but chunked cuBLAS experts are host-bound (52% slower).
    thunderep_overlap: bool = False
    enforce_eager: bool = False
    dtype: str | None = None               # e.g. "float16" on GPUs without bf16 (T4)
    hf_config: AutoConfig | None = None
    eos: int = -1
    kvcache_block_size: int = 256
    num_kvcache_blocks: int = -1           # > 0 fixes the count (e.g. several ranks on one GPU)
    world_size: int = 1

    def __post_init__(self):
        assert os.path.isdir(self.model)
        assert self.kvcache_block_size % 256 == 0
        assert 1 <= self.tensor_parallel_size <= 8
        assert 1 <= self.expert_parallel_size <= 8
        assert self.tensor_parallel_size == 1 or self.expert_parallel_size == 1, "TP and EP cannot be combined"
        assert self.ep_comm in ("nccl", "thunderep")
        assert self.thunderep_reduce in ("gpu", "cpu", "auto")
        self.world_size = max(self.tensor_parallel_size, self.expert_parallel_size)
        self.hf_config = AutoConfig.from_pretrained(self.model)
        # transformers < 4.56 only has torch_dtype; the engine reads hf_config.dtype.
        dtype = self.dtype or getattr(self.hf_config, "dtype", None) or self.hf_config.torch_dtype
        self.hf_config.dtype = getattr(torch, dtype) if isinstance(dtype, str) else dtype
        self.max_model_len = min(self.max_model_len, self.hf_config.max_position_embeddings)
