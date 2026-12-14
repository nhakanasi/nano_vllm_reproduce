"""Nemotron-H: hybrid stack of Mamba-2 (M), attention (*) and MLP (-) blocks.

Each block is pre-norm with a plain residual. Attention uses no positional embedding
(order comes from the Mamba layers), and the MLP is up -> relu^2 -> down.
"""

import torch
from torch import nn
import torch.distributed as dist

from nanovllm.layers.attention import Attention
from nanovllm.layers.layernorm import RMSNorm
from nanovllm.layers.linear import QKVParallelLinear, ColumnParallelLinear, RowParallelLinear
from nanovllm.layers.embed_head import VocabParallelEmbedding, ParallelLMHead
from nanovllm.layers.mamba.mixer import Mamba2Mixer


class NemotronHAttention(nn.Module):

    def __init__(self, config) -> None:
        super().__init__()
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = getattr(config, "head_dim", None) or config.hidden_size // self.num_heads
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.qkv_proj = QKVParallelLinear(
            config.hidden_size, self.head_dim, self.num_heads, self.num_kv_heads, bias=config.attention_bias,
        )
        self.o_proj = RowParallelLinear(self.q_size, config.hidden_size, bias=config.attention_bias)
        self.attn = Attention(self.num_heads, self.head_dim, self.head_dim ** -0.5, self.num_kv_heads)

    def forward(self, positions: torch.Tensor, hidden_states: torch.Tensor) -> torch.Tensor:
        q, k, v = self.qkv_proj(hidden_states).split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        o = self.attn(
            q.view(-1, self.num_heads, self.head_dim),
            k.view(-1, self.num_kv_heads, self.head_dim),
            v.view(-1, self.num_kv_heads, self.head_dim),
        )
        return self.o_proj(o.flatten(1, -1))


class NemotronHMLP(nn.Module):

    def __init__(self, config) -> None:
        super().__init__()
        assert config.mlp_hidden_act == "relu2"
        self.up_proj = ColumnParallelLinear(config.hidden_size, config.intermediate_size, bias=config.mlp_bias)
        self.down_proj = RowParallelLinear(config.intermediate_size, config.hidden_size, bias=config.mlp_bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(torch.relu(self.up_proj(x)).square())


class NemotronHBlock(nn.Module):

    def __init__(self, config, block_type: str) -> None:
        super().__init__()
        self.block_type = block_type
        self.norm = RMSNorm(config.hidden_size, eps=config.layer_norm_epsilon)
        if block_type == "M":
            self.mixer = Mamba2Mixer(
                hidden_size=config.hidden_size,
                num_heads=config.mamba_num_heads,
                head_dim=config.mamba_head_dim,
                n_groups=config.n_groups,
                ssm_state_size=config.ssm_state_size,
                conv_kernel=config.conv_kernel,
                use_conv_bias=config.use_conv_bias,
                use_bias=config.use_bias,
                norm_eps=config.layer_norm_epsilon,
            )
        elif block_type == "*":
            self.mixer = NemotronHAttention(config)
        elif block_type == "-":
            self.mixer = NemotronHMLP(config)
        else:
            raise ValueError(f"unknown Nemotron-H block type {block_type!r}")

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if residual is None:
            hidden_states, residual = self.norm(hidden_states), hidden_states
        else:
            hidden_states, residual = self.norm(hidden_states, residual)
        if self.block_type == "*":
            hidden_states = self.mixer(positions, hidden_states)
        else:
            hidden_states = self.mixer(hidden_states)
        return hidden_states, residual


class NemotronHModel(nn.Module):

    def __init__(self, config) -> None:
        super().__init__()
        pattern = config.hybrid_override_pattern
        assert len(pattern) == config.num_hidden_layers
        self.embeddings = VocabParallelEmbedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList([NemotronHBlock(config, t) for t in pattern])
        self.norm_f = RMSNorm(config.hidden_size, eps=config.layer_norm_epsilon)

    def forward(self, input_ids: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        hidden_states = self.embeddings(input_ids)
        residual = None
        for layer in self.layers:
            hidden_states, residual = layer(positions, hidden_states, residual)
        hidden_states, _ = self.norm_f(hidden_states, residual)
        return hidden_states


class NemotronHForCausalLM(nn.Module):
    packed_modules_mapping = {
        "q_proj": ("qkv_proj", "q"),
        "k_proj": ("qkv_proj", "k"),
        "v_proj": ("qkv_proj", "v"),
    }

    def __init__(self, config) -> None:
        super().__init__()
        # Mamba layers here are not tensor-parallel.
        assert dist.get_world_size() == 1, "Nemotron-H supports tensor_parallel_size=1 only"
        self.backbone = NemotronHModel(config)
        self.lm_head = ParallelLMHead(config.vocab_size, config.hidden_size)
        if config.tie_word_embeddings:
            self.lm_head.weight.data = self.backbone.embeddings.weight.data

    def forward(self, input_ids: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        return self.backbone(input_ids, positions)

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.lm_head(hidden_states)
