import torch
from torch import nn
import torch.nn.functional as F
import triton
import triton.language as tl

try:
    from flash_attn import flash_attn_varlen_func, flash_attn_with_kvcache
except ImportError:  # e.g. no wheel for this Python / GPU: use the fallbacks below
    flash_attn_varlen_func = flash_attn_with_kvcache = None
from nanovllm.utils.context import get_context


@triton.jit
def store_kvcache_kernel(
    key_ptr,
    key_stride,
    value_ptr,
    value_stride,
    k_cache_ptr,
    v_cache_ptr,
    slot_mapping_ptr,
    D: tl.constexpr,
):
    idx = tl.program_id(0)
    slot = tl.load(slot_mapping_ptr + idx)
    if slot == -1: return
    key_offsets = idx * key_stride + tl.arange(0, D)
    value_offsets = idx * value_stride + tl.arange(0, D)
    key = tl.load(key_ptr + key_offsets)
    value = tl.load(value_ptr + value_offsets)
    cache_offsets = slot * D + tl.arange(0, D)
    tl.store(k_cache_ptr + cache_offsets, key)
    tl.store(v_cache_ptr + cache_offsets, value)


def store_kvcache(key: torch.Tensor, value: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor, slot_mapping: torch.Tensor):
    N, num_heads, head_dim = key.shape
    D = num_heads * head_dim
    assert key.stride(-1) == 1 and value.stride(-1) == 1
    assert key.stride(1) == head_dim and value.stride(1) == head_dim
    assert k_cache.stride(1) == D and v_cache.stride(1) == D
    assert slot_mapping.numel() == N
    store_kvcache_kernel[(N,)](key, key.stride(0), value, value.stride(0), k_cache, v_cache, slot_mapping, D)


@triton.jit
def _paged_decode_attention_kernel(
    q_ptr, k_cache_ptr, v_cache_ptr, block_tables_ptr, context_lens_ptr, out_ptr, scale,
    stride_q_batch, stride_q_head,
    stride_kc_block, stride_kc_tok, stride_kc_head,
    stride_bt_batch,
    stride_o_batch, stride_o_head,
    KV_GROUP: tl.constexpr,
    KV_BLOCK_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """One query token per (sequence, head) against its paged KV cache, online softmax."""
    pid_b = tl.program_id(0)
    pid_h = tl.program_id(1)
    kv_head = pid_h // KV_GROUP
    ctx_len = tl.load(context_lens_ptr + pid_b)
    offs_d = tl.arange(0, HEAD_DIM)
    q = tl.load(q_ptr + pid_b * stride_q_batch + pid_h * stride_q_head + offs_d).to(tl.float32) * scale
    m_i = tl.full([], float("-inf"), tl.float32)
    l_i = tl.zeros([], tl.float32)
    acc = tl.zeros([HEAD_DIM], tl.float32)
    for start in range(0, ctx_len, BLOCK_N):
        offs_t = start + tl.arange(0, BLOCK_N)
        tmask = offs_t < ctx_len
        block_ids = tl.load(block_tables_ptr + pid_b * stride_bt_batch + offs_t // KV_BLOCK_SIZE, mask=tmask, other=0)
        kv_offs = (
            block_ids.to(tl.int64)[:, None] * stride_kc_block
            + (offs_t % KV_BLOCK_SIZE)[:, None] * stride_kc_tok
            + kv_head * stride_kc_head + offs_d[None, :]
        )
        k = tl.load(k_cache_ptr + kv_offs, mask=tmask[:, None], other=0.0).to(tl.float32)
        s = tl.where(tmask, tl.sum(k * q[None, :], axis=1), float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, axis=0))
        p = tl.exp(s - m_new)
        alpha = tl.exp(m_i - m_new)
        v = tl.load(v_cache_ptr + kv_offs, mask=tmask[:, None], other=0.0).to(tl.float32)
        acc = acc * alpha + tl.sum(p[:, None] * v, axis=0)
        l_i = l_i * alpha + tl.sum(p, axis=0)
        m_i = m_new
    # Padded CUDA-graph rows have ctx_len 0: write zeros, not NaN.
    out = acc / tl.maximum(l_i, 1e-20)
    tl.store(out_ptr + pid_b * stride_o_batch + pid_h * stride_o_head + offs_d, out)


def paged_decode_attention(q, k_cache, v_cache, block_tables, context_lens, scale):
    batch, num_heads, head_dim = q.shape
    num_kv_heads = k_cache.shape[2]
    out = torch.empty_like(q)
    _paged_decode_attention_kernel[(batch, num_heads)](
        q, k_cache, v_cache, block_tables, context_lens, out, scale,
        q.stride(0), q.stride(1),
        k_cache.stride(0), k_cache.stride(1), k_cache.stride(2),
        block_tables.stride(0),
        out.stride(0), out.stride(1),
        KV_GROUP=num_heads // num_kv_heads,
        KV_BLOCK_SIZE=k_cache.shape[1],
        HEAD_DIM=head_dim,
        BLOCK_N=64,
    )
    return out


def prefill_attention_sdpa(q, k, v, k_cache, v_cache, context, scale):
    """Per-sequence SDPA. With a block table (chunked-prefill continuation), keys and
    values come from the paged cache, which already holds this chunk."""
    cu_q = context.cu_seqlens_q.tolist()
    cu_k = context.cu_seqlens_k.tolist()
    outs = []
    for i in range(len(cu_q) - 1):
        qs = q[cu_q[i]:cu_q[i + 1]]
        len_q, len_k = cu_q[i + 1] - cu_q[i], cu_k[i + 1] - cu_k[i]
        if context.block_tables is None:
            ks, vs = k[cu_q[i]:cu_q[i + 1]], v[cu_q[i]:cu_q[i + 1]]
        else:
            num_blocks = (len_k + k_cache.shape[1] - 1) // k_cache.shape[1]
            blocks = context.block_tables[i, :num_blocks]
            ks = k_cache[blocks].flatten(0, 1)[:len_k]
            vs = v_cache[blocks].flatten(0, 1)[:len_k]
        mask = None
        if len_q != len_k:  # causal, aligned to the end of the keys
            rows = torch.arange(len_q, device=q.device)[:, None] + (len_k - len_q)
            mask = torch.arange(len_k, device=q.device)[None, :] <= rows
        # On GPUs without FlashAttention (T4) SDPA's only fast kernel is the fp16
        # memory-efficient one, and it refuses enable_gqa=True and 3-D inputs; either
        # sends SDPA to its math path, which runs in fp32 (profiled at ~1 TFLOP/s).
        # So expand the KV heads here and pass (1, heads, len, head_dim).
        group = qs.shape[1] // ks.shape[1]
        if group > 1:
            ks, vs = ks.repeat_interleave(group, dim=1), vs.repeat_interleave(group, dim=1)
        o = F.scaled_dot_product_attention(
            qs.transpose(0, 1)[None], ks.transpose(0, 1)[None], vs.transpose(0, 1)[None],
            attn_mask=mask, is_causal=mask is None, scale=scale,
        )
        outs.append(o[0].transpose(0, 1))
    return torch.cat(outs)


class Attention(nn.Module):

    def __init__(
        self,
        num_heads,
        head_dim,
        scale,
        num_kv_heads,
    ):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.scale = scale
        self.num_kv_heads = num_kv_heads
        self.k_cache = self.v_cache = torch.tensor([])

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor):
        context = get_context()
        k_cache, v_cache = self.k_cache, self.v_cache
        if k_cache.numel() and v_cache.numel():
            store_kvcache(k, v, k_cache, v_cache, context.slot_mapping)
        if flash_attn_varlen_func is None:
            if context.is_prefill:
                return prefill_attention_sdpa(q, k, v, k_cache, v_cache, context, self.scale)
            return paged_decode_attention(q, k_cache, v_cache, context.block_tables, context.context_lens, self.scale)
        if context.is_prefill:
            if context.block_tables is not None:    # prefix cache
                k, v = k_cache, v_cache
            o = flash_attn_varlen_func(q, k, v,
                                       max_seqlen_q=context.max_seqlen_q, cu_seqlens_q=context.cu_seqlens_q,
                                       max_seqlen_k=context.max_seqlen_k, cu_seqlens_k=context.cu_seqlens_k,
                                       softmax_scale=self.scale, causal=True, block_table=context.block_tables)
        else:    # decode
            o = flash_attn_with_kvcache(q.unsqueeze(1), k_cache, v_cache,
                                        cache_seqlens=context.context_lens, block_table=context.block_tables, 
                                        softmax_scale=self.scale, causal=True)
        return o
