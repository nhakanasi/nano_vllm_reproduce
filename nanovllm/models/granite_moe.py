"""IBM Granite MoE (GraniteMoeForCausalLM), e.g. granite-3.1-3b-a800m-instruct.

Llama-style attention plus a top-k MoE MLP, with four scalar multipliers that differ
from Llama/Mixtral (all read from the HF config):
  embedding_multiplier  scales the token embeddings
  attention_multiplier  is the softmax scale (replaces 1/sqrt(head_dim))
  residual_multiplier   scales each block's output before the residual add
  logits_scaling        divides the final logits
"""

import torch
from torch import nn

from nanovllm.distributed import get_tp_size
from nanovllm.layers.attention import Attention
from nanovllm.layers.embed_head import ParallelLMHead, VocabParallelEmbedding
from nanovllm.layers.fused_moe import FusedMoE
from nanovllm.layers.layernorm import RMSNorm
from nanovllm.layers.linear import QKVParallelLinear, RowParallelLinear
from nanovllm.layers.rotary_embedding import get_rope
from nanovllm.utils.profiling import region


class GraniteMoeAttention(nn.Module):

    def __init__(self, config) -> None:
        super().__init__()
        tp_size = get_tp_size()
        self.head_dim = config.hidden_size // config.num_attention_heads
        self.num_heads = config.num_attention_heads // tp_size
        self.num_kv_heads = config.num_key_value_heads // tp_size
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.qkv_proj = QKVParallelLinear(config.hidden_size, self.head_dim, config.num_attention_heads,
                                          config.num_key_value_heads, bias=config.attention_bias)
        self.o_proj = RowParallelLinear(config.num_attention_heads * self.head_dim, config.hidden_size, bias=False)
        # transformers 5 moved rope_theta into config.rope_parameters.
        rope_theta = getattr(config, "rope_theta", None) or (getattr(config, "rope_parameters", None) or {})["rope_theta"]
        self.rotary_emb = get_rope(self.head_dim, rotary_dim=self.head_dim,
                                   max_position=config.max_position_embeddings, base=rope_theta)
        self.attn = Attention(self.num_heads, self.head_dim, config.attention_multiplier, self.num_kv_heads)

    def forward(self, positions: torch.Tensor, hidden_states: torch.Tensor) -> torch.Tensor:
        with region("attn.qkv_proj"):
            q, k, v = self.qkv_proj(hidden_states).split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        q = q.view(-1, self.num_heads, self.head_dim)
        k = k.view(-1, self.num_kv_heads, self.head_dim)
        v = v.view(-1, self.num_kv_heads, self.head_dim)
        with region("attn.rope"):
            q, k = self.rotary_emb(positions, q, k)
        with region("attn.core"):                  # KV-cache write + attention
            o = self.attn(q, k, v)
        with region("attn.o_proj"):
            return self.o_proj(o.flatten(1, -1))


class GraniteMoeBlock(nn.Module):
    """Holds the checkpoint names (block_sparse_moe.{router.layer,input_linear,output_linear})."""

    def __init__(self, config) -> None:
        super().__init__()
        self.moe = FusedMoE(config.num_local_experts, config.num_experts_per_tok,
                            config.hidden_size, config.intermediate_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.moe(x)


class GraniteMoeDecoderLayer(nn.Module):

    def __init__(self, config) -> None:
        super().__init__()
        self.self_attn = GraniteMoeAttention(config)
        self.block_sparse_moe = GraniteMoeBlock(config)
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.residual_multiplier = config.residual_multiplier

    def forward(self, positions, hidden_states, residual):
        # RMSNorm(x, residual) returns (norm(x + residual), x + residual), so scaling the
        # block output first gives Granite's  residual + block(x) * residual_multiplier.
        with region("norm"):
            if residual is None:
                hidden_states, residual = self.input_layernorm(hidden_states), hidden_states
            else:
                hidden_states, residual = self.input_layernorm(hidden_states * self.residual_multiplier, residual)
        hidden_states = self.self_attn(positions, hidden_states)
        with region("norm"):
            hidden_states, residual = self.post_attention_layernorm(hidden_states * self.residual_multiplier, residual)
        hidden_states = self.block_sparse_moe(hidden_states)
        return hidden_states, residual


class GraniteMoeModel(nn.Module):

    def __init__(self, config) -> None:
        super().__init__()
        self.embed_tokens = VocabParallelEmbedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList([GraniteMoeDecoderLayer(config) for _ in range(config.num_hidden_layers)])
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.embedding_multiplier = config.embedding_multiplier
        self.residual_multiplier = config.residual_multiplier

    def forward(self, input_ids, positions):
        with region("embed"):
            hidden_states = self.embed_tokens(input_ids) * self.embedding_multiplier
        residual = None
        for layer in self.layers:
            hidden_states, residual = layer(positions, hidden_states, residual)
        with region("norm"):
            hidden_states, _ = self.norm(hidden_states * self.residual_multiplier, residual)
        return hidden_states


class GraniteMoeForCausalLM(nn.Module):
    packed_modules_mapping = {
        "q_proj": ("qkv_proj", "q"),
        "k_proj": ("qkv_proj", "k"),
        "v_proj": ("qkv_proj", "v"),
    }
    # Checkpoint name -> parameter name, for weights that are renamed but not packed.
    renamed_weights = {
        "block_sparse_moe.router.layer.weight": "block_sparse_moe.moe.router_weight",
        "block_sparse_moe.input_linear.weight": "block_sparse_moe.moe.w13",
        "block_sparse_moe.output_linear.weight": "block_sparse_moe.moe.w2",
    }

    def __init__(self, config) -> None:
        super().__init__()
        self.model = GraniteMoeModel(config)
        self.lm_head = ParallelLMHead(config.vocab_size, config.hidden_size)
        if config.tie_word_embeddings:
            self.lm_head.weight.data = self.model.embed_tokens.weight.data
        self.logits_scaling = config.logits_scaling

    def forward(self, input_ids, positions):
        return self.model(input_ids, positions)

    def compute_logits(self, hidden_states):
        logits = self.lm_head(hidden_states)
        return logits / self.logits_scaling if logits is not None else None
