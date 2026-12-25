"""Mixture-of-experts layer: router, token/expert alignment, grouped GEMM, and the
expert-parallel (EP) dispatch/combine around them.

Data flow of one MoE layer with EP over N ranks (vLLM's All-Gather/Reduce-Scatter
pattern, the one ThunderEP replaces):

    x_local (T, H)            this rank's tokens, T padded equal on every rank
      | dispatch = All-Gather
    x_all (N*T, H)            every rank's tokens
      | router (replicated) -> top-k experts and weights per token
      | grouped GEMM over the experts this rank owns; pairs routed elsewhere add 0
    y_partial (N*T, H)        this rank's share of every token's output
      | combine = Reduce-Scatter (sum over ranks)
    y_local (T, H)

Without EP (N = 1) both collectives are skipped and the rank owns every expert.

Everything here has static shapes for a given T, so decode runs inside CUDA graphs.
"""

import torch
import torch.nn.functional as F
from torch import nn
import triton
import triton.language as tl

from nanovllm.distributed import get_ep_comm, get_ep_rank, get_ep_size
from nanovllm.layers.activation import SiluAndMul
from nanovllm.utils.profiling import region


# --------------------------------------------------------------------------------------
# Alignment: group (token, k) pairs by local expert, each group padded to BLOCK_M rows
# --------------------------------------------------------------------------------------

def moe_align(topk_ids: torch.Tensor, expert_start: int, num_local: int, block_m: int):
    """Sort the T*k routed pairs by local expert so one GEMM tile reads one expert.

    Returns
      sorted_ids   (max_padded,) pair index per row; P (= T*k, out of range) marks padding
      block_expert (max_padded // block_m,) local expert per row block, -1 for unused blocks

    Pairs routed to experts on other ranks go to a sentinel bucket and are never computed:
    their contribution arrives from the owning rank through the combine.
    The output size depends only on T, never on routing, which keeps CUDA graphs valid.
    """
    flat = topk_ids.flatten()
    P = flat.numel()
    local = flat - expert_start
    valid = (local >= 0) & (local < num_local)
    local = torch.where(valid, local, num_local)                   # sentinel bucket = num_local

    counts = torch.zeros(num_local + 1, dtype=torch.int64, device=flat.device)
    counts.scatter_add_(0, local, torch.ones_like(local))
    padded = (counts[:num_local] + block_m - 1) // block_m * block_m
    ends = padded.cumsum(0)                                        # padded segment ends
    starts = ends - padded

    order = torch.argsort(local, stable=True)                      # pairs grouped by expert
    sorted_local = local[order]
    first = counts.cumsum(0) - counts                              # first sorted index per bucket
    rank_in_expert = torch.arange(P, device=flat.device) - first[sorted_local]

    max_padded = triton.cdiv(P + num_local * (block_m - 1), block_m) * block_m
    sorted_ids = torch.full((max_padded + 1,), P, dtype=torch.int32, device=flat.device)
    in_range = sorted_local < num_local
    dest = torch.where(in_range, starts[sorted_local.clamp(max=num_local - 1)] + rank_in_expert, max_padded)
    sorted_ids.scatter_(0, dest, order.to(torch.int32))           # remote pairs land in the dump slot
    sorted_ids = sorted_ids[:max_padded]

    block_start = torch.arange(0, max_padded, block_m, device=flat.device)
    block_expert = torch.searchsorted(ends, block_start, right=True)   # first segment ending after it
    block_expert = torch.where(block_expert < num_local, block_expert, -1).to(torch.int32)
    return sorted_ids, block_expert


# --------------------------------------------------------------------------------------
# Grouped GEMM: rows of A (gathered by pair), times the expert's weight
# --------------------------------------------------------------------------------------

@triton.jit
def _moe_gemm_kernel(
    a_ptr, w_ptr, c_ptr, topk_w_ptr, sorted_ids_ptr, block_expert_ptr,
    num_pairs, N, K,
    stride_am, stride_we, stride_wn, stride_wk, stride_cm,
    TOP_K: tl.constexpr,          # a row index = pair // TOP_K when A holds tokens
    A_PER_PAIR: tl.constexpr,     # A holds one row per pair (second GEMM) instead of per token
    MUL_WEIGHT: tl.constexpr,     # scale rows by the router weight of the pair
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    """C[pair, :] = A[row(pair), :] @ W[e]^T for the BLOCK_M pairs of one expert segment."""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    e = tl.load(block_expert_ptr + pid_m)
    if e < 0:                                   # block past the last used segment
        return
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    pair = tl.load(sorted_ids_ptr + offs_m)
    row_ok = pair < num_pairs                   # padding rows carry pair == num_pairs
    a_row = pair if A_PER_PAIR else pair // TOP_K
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    a_ptrs = a_ptr + a_row[:, None].to(tl.int64) * stride_am + offs_k[None, :]
    w_ptrs = w_ptr + e.to(tl.int64) * stride_we + offs_n[None, :] * stride_wn + offs_k[:, None] * stride_wk
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        k_ok = offs_k + k0 < K
        a = tl.load(a_ptrs, mask=row_ok[:, None] & k_ok[None, :], other=0.0)
        w = tl.load(w_ptrs, mask=k_ok[:, None] & (offs_n[None, :] < N), other=0.0)
        acc += tl.dot(a, w)
        a_ptrs += BLOCK_K
        w_ptrs += BLOCK_K * stride_wk
    if MUL_WEIGHT:
        acc *= tl.load(topk_w_ptr + pair, mask=row_ok, other=0.0).to(tl.float32)[:, None]
    c_ptrs = c_ptr + pair[:, None].to(tl.int64) * stride_cm + offs_n[None, :]
    tl.store(c_ptrs, acc.to(c_ptr.dtype.element_ty), mask=row_ok[:, None] & (offs_n[None, :] < N))


def moe_gemm(a, w, out, topk_weights, sorted_ids, block_expert, top_k, a_per_pair, mul_weight, block_m):
    num_pairs = topk_weights.numel()
    N, K = w.shape[1], w.shape[2]
    block_n, block_k = 64, 32
    grid = (block_expert.numel(), triton.cdiv(N, block_n))
    _moe_gemm_kernel[grid](
        a, w, out, topk_weights, sorted_ids, block_expert,
        num_pairs, N, K,
        a.stride(0), w.stride(0), w.stride(1), w.stride(2), out.stride(0),
        TOP_K=top_k, A_PER_PAIR=a_per_pair, MUL_WEIGHT=mul_weight,
        BLOCK_M=block_m, BLOCK_N=block_n, BLOCK_K=block_k,
    )


# Below this many (token, expert) pairs the Triton kernel is used even outside CUDA graphs:
# per-expert cuBLAS calls only pay off once each expert gets a few hundred rows.
CUBLAS_MIN_PAIRS = 4096


def fused_experts(x, w13, w2, topk_weights, topk_ids, expert_start, act, path: str = "auto"):
    """Sum over k of weight_k * expert_k(x) for every token, over the local experts only.

    Two implementations with the same result:
      triton  one grouped GEMM launch per weight, static shapes: the only choice inside a
              CUDA graph (decode). On T4 it reaches ~1 TFLOP/s in prefill.
      cublas  one torch.mm per local expert on its sorted rows. Needs the per-expert row
              counts on the host (one sync per layer), so it is eager-only, but it runs on
              cuBLAS tensor-core GEMMs (~40 TFLOP/s on T4 for dense layers).
    "auto" picks cublas for large eager batches (prefill) and triton otherwise.
    """
    if path == "auto":
        big = topk_ids.numel() >= CUBLAS_MIN_PAIRS
        path = "cublas" if big and not torch.cuda.is_current_stream_capturing() else "triton"
    if path == "cublas":
        return _experts_cublas(x, w13, w2, topk_weights, topk_ids, expert_start, act)
    return _experts_triton(x, w13, w2, topk_weights, topk_ids, expert_start, act)


def _experts_cublas(x, w13, w2, topk_weights, topk_ids, expert_start, act):
    T, H = x.shape
    top_k = topk_ids.shape[1]
    num_local = w13.shape[0]
    with region("moe.align"):
        local = topk_ids.flatten() - expert_start
        pairs = ((local >= 0) & (local < num_local)).nonzero().squeeze(1)  # pairs this rank owns
        order = torch.argsort(local[pairs], stable=True)
        pairs = pairs[order]                                               # grouped by expert
        counts = torch.bincount(local[pairs], minlength=num_local).tolist()   # host sync
        rows = x[pairs // top_k]                                           # (P_local, H)
    P_local = rows.size(0)
    out = torch.empty(P_local + 1, H, dtype=x.dtype, device=x.device)     # last row stays 0
    start = 0
    with region("moe.expert_gemms"):
        for e, n in enumerate(counts):
            if n:
                seg = rows[start:start + n]
                out[start:start + n] = act(seg @ w13[e].T) @ w2[e].T
                start += n
    with region("moe.sum_topk"):
        # Weighted sum of each token's k outputs as one gather-reduce (fp32 accumulation),
        # with no (T*k, H) intermediate; pairs owned by other ranks point at the zero row.
        # Deterministic, unlike index_add_ (fp32 atomics, 430 ms per 8192-token step on T4);
        # 3x faster than scattering into a zeroed (T*k, H) buffer and summing it.
        out[P_local] = 0
        pos = torch.full((T * top_k,), P_local, dtype=torch.long, device=x.device)
        pos[pairs] = torch.arange(P_local, device=x.device)
        return F.embedding_bag(pos.view(T, top_k), out, mode="sum", per_sample_weights=topk_weights)


def _experts_triton(x, w13, w2, topk_weights, topk_ids, expert_start, act):
    T, H = x.shape
    top_k = topk_ids.shape[1]
    num_local = w13.shape[0]
    P = T * top_k
    # Few rows per expert in decode: a 16-row tile wastes less on padding.
    block_m = 16 if P <= 4 * num_local * 16 else 64
    with region("moe.align"):
        sorted_ids, block_expert = moe_align(topk_ids, expert_start, num_local, block_m)

    with region("moe.w13"):
        gate_up = torch.empty(P, w13.shape[1], dtype=x.dtype, device=x.device)
        moe_gemm(x, w13, gate_up, topk_weights, sorted_ids, block_expert, top_k, False, False, block_m)
    with region("moe.act"):
        inter = act(gate_up)                                       # silu(gate) * up, (P, I)
    with region("moe.zero_out"):
        # Rows of pairs owned by other ranks are never written: start from zero.
        down = torch.zeros(P, H, dtype=x.dtype, device=x.device)
    with region("moe.w2"):
        moe_gemm(inter, w2, down, topk_weights, sorted_ids, block_expert, top_k, True, True, block_m)
    with region("moe.sum_topk"):
        return down.view(T, top_k, H).sum(dim=1, dtype=torch.float32).to(x.dtype)


# --------------------------------------------------------------------------------------
# Layer
# --------------------------------------------------------------------------------------

class FusedMoE(nn.Module):
    """Router + experts. Expert weights are split contiguously across EP ranks:
    rank r owns experts [r*E/N, (r+1)*E/N)."""

    def __init__(self, num_experts: int, top_k: int, hidden_size: int, intermediate_size: int):
        super().__init__()
        ep_size, ep_rank = get_ep_size(), get_ep_rank()
        assert num_experts % ep_size == 0, f"{num_experts} experts do not split over {ep_size} ranks"
        self.num_experts = num_experts
        self.top_k = top_k
        self.num_local = num_experts // ep_size
        self.expert_start = ep_rank * self.num_local
        self.router_weight = nn.Parameter(torch.empty(num_experts, hidden_size))
        self.w13 = nn.Parameter(torch.empty(self.num_local, 2 * intermediate_size, hidden_size))
        self.w2 = nn.Parameter(torch.empty(self.num_local, hidden_size, intermediate_size))
        self.w13.weight_loader = self.w2.weight_loader = self._load_local_experts
        self.act = SiluAndMul()

    def _load_local_experts(self, param: nn.Parameter, loaded: torch.Tensor):
        param.data.copy_(loaded[self.expert_start:self.expert_start + self.num_local])

    def route(self, x: torch.Tensor):
        """Granite/Mixtral order: top-k on the logits, then softmax over the k chosen."""
        logits = torch.nn.functional.linear(x, self.router_weight).float()
        top_logits, topk_ids = logits.topk(self.top_k, dim=-1)
        return torch.softmax(top_logits, dim=-1).to(x.dtype), topk_ids

    def experts(self, x: torch.Tensor) -> torch.Tensor:
        """Route x and sum the outputs of the experts this rank owns (0 for the others)."""
        with region("moe.router"):
            topk_weights, topk_ids = self.route(x)
        return fused_experts(x, self.w13, self.w2, topk_weights, topk_ids, self.expert_start, self.act)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        comm = get_ep_comm()
        if comm is None:
            return self.experts(x)
        # dispatch -> experts -> combine; the backend may overlap the three (ThunderEP prefill).
        return comm.moe(x, self.experts)
