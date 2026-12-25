"""fused_experts (alignment + Triton grouped GEMM) against a per-expert PyTorch loop,
including the expert-parallel split: the partial outputs of N ranks must sum to the
single-rank result."""

import os
import sys

import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from nanovllm.layers.fused_moe import fused_experts, moe_align  # noqa: E402


def silu_and_mul(x):
    gate, up = x.chunk(2, -1)
    return F.silu(gate) * up


def reference(x, w13, w2, topk_w, topk_ids, expert_start):
    out = torch.zeros(x.shape, dtype=torch.float32, device=x.device)
    for e in range(w13.shape[0]):
        tok, k = torch.where(topk_ids == expert_start + e)
        if tok.numel():
            h = silu_and_mul(x[tok].float() @ w13[e].float().T) @ w2[e].float().T
            out.index_add_(0, tok, h * topk_w[tok, k, None].float())
    return out


def inputs(T, E, top_k, H, I, dtype, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(T, H, device="cuda", dtype=dtype, generator=g)
    w13 = torch.randn(E, 2 * I, H, device="cuda", dtype=dtype, generator=g) / H ** 0.5
    w2 = torch.randn(E, H, I, device="cuda", dtype=dtype, generator=g) / I ** 0.5
    logits = torch.randn(T, E, device="cuda", generator=g)
    top, ids = logits.topk(top_k, dim=-1)
    return x, w13, w2, torch.softmax(top, -1).to(dtype), ids


@pytest.mark.parametrize("path", ["triton", "cublas"])
@pytest.mark.parametrize("T", [1, 5, 64, 777])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_fused_experts(T, dtype, path):
    if dtype == torch.bfloat16 and torch.cuda.get_device_capability() < (8, 0):
        pytest.skip("no bf16 on this GPU")
    x, w13, w2, w, ids = inputs(T, 40, 8, 256, 128, dtype)
    got = fused_experts(x, w13, w2, w, ids, 0, silu_and_mul, path=path).float()
    want = reference(x, w13, w2, w, ids, 0)
    assert (got - want).abs().max().item() < 3e-2 * want.abs().max().item() + 1e-2


@pytest.mark.parametrize("path", ["triton", "cublas"])
@pytest.mark.parametrize("ep", [2, 4])
def test_expert_parallel_split_sums(ep, path):
    x, w13, w2, w, ids = inputs(96, 40, 8, 256, 128, torch.float16, seed=1)
    full = fused_experts(x, w13, w2, w, ids, 0, silu_and_mul, path=path).float()
    n = 40 // ep
    parts = sum(fused_experts(x, w13[r * n:(r + 1) * n], w2[r * n:(r + 1) * n], w, ids, r * n, silu_and_mul,
                              path=path).float()
                for r in range(ep))
    assert (parts - full).abs().max().item() < 1e-2 * full.abs().max().item() + 1e-2


def test_align_layout():
    ids = torch.tensor([[3, 1], [1, 0], [7, 3]], device="cuda")    # experts 4..7 are remote
    sorted_ids, block_expert = moe_align(ids, 0, 4, 4)
    P = ids.numel()
    blocks = sorted_ids.view(-1, 4)
    for b, e in enumerate(block_expert.tolist()):
        pairs = [p for p in blocks[b].tolist() if p < P]
        if e < 0:
            assert not pairs
        else:
            assert pairs and all(ids.flatten()[p].item() == e for p in pairs)
    seen = sorted(p for p in sorted_ids.tolist() if p < P)
    assert seen == [0, 1, 2, 3, 5]                                  # pair 4 (expert 7) is skipped


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
