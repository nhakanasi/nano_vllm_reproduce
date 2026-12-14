"""Correctness of the Mamba-2 ops against a plain PyTorch recurrence.

Run: python -m pytest tests/test_mamba_ops.py -q   (or: python tests/test_mamba_ops.py)
"""

import pytest
import torch
import torch.nn.functional as F

from nanovllm.layers.mamba.replayssm import ReplaySSMBuffers, replayssm_update
from nanovllm.layers.mamba.ssd import ssd_chunked
from nanovllm.layers.mamba.replayssm_spec import ReplaySSMSpecBuffers, replayssm_spec_update
from nanovllm.layers.mamba.ssu import selective_state_update, selective_state_update_spec

DEV = "cuda"


def ref_step(state, x, dt, A, B, C, D):
    """One recurrence step. state (H,P,N) fp32; x (H,P); dt (H,) post-softplus; B, C (H,N)."""
    state = state * torch.exp(A * dt)[:, None, None] + (dt[:, None] * x)[..., None] * B[:, None, :]
    y = (state * C[:, None, :]).sum(-1) + D[:, None] * x
    return state, y


def make_params(H, seed=0):
    g = torch.Generator(device=DEV).manual_seed(seed)
    A = -torch.exp(torch.rand(H, generator=g, device=DEV) * 2.5)    # [-12, -1]
    D = torch.randn(H, generator=g, device=DEV)
    dt_bias = torch.rand(H, generator=g, device=DEV) * 2 - 4.0     # softplus(dt) ~ 0.01..0.2
    return A, D, dt_bias


@pytest.mark.parametrize("T,split", [(300, None), (300, 137), (5, None), (129, 128)])
def test_ssd_matches_recurrence(T, split):
    torch.manual_seed(0)
    H, P, N = 4, 16, 32
    A, D, _ = make_params(H)
    x = torch.randn(T, H, P, device=DEV)
    dt = F.softplus(torch.randn(T, H, device=DEV) - 2)
    B = torch.randn(T, H, N, device=DEV)
    C = torch.randn(T, H, N, device=DEV)
    init = torch.randn(H, P, N, device=DEV) * 0.1

    state, ys = init.clone(), []
    for t in range(T):
        state, y = ref_step(state, x[t], dt[t], A, B[t], C[t], torch.zeros_like(D))
        ys.append(y)
    y_ref = torch.stack(ys)

    if split is None:
        y, final = ssd_chunked(x, dt, A, B, C, init, chunk_size=64)
    else:  # chunked prefill: the second call resumes from the first call's state
        y1, s1 = ssd_chunked(x[:split], dt[:split], A, B[:split], C[:split], init, chunk_size=64)
        y2, final = ssd_chunked(x[split:], dt[split:], A, B[split:], C[split:], s1, chunk_size=64)
        y = torch.cat([y1, y2])
    torch.testing.assert_close(y, y_ref, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(final, state, rtol=1e-4, atol=1e-4)


def decode_inputs(steps, batch, H, P, G, N, dtype, seed):
    g = torch.Generator(device=DEV).manual_seed(seed)
    x = torch.randn(steps, batch, H, P, generator=g, device=DEV).to(dtype)
    dt = torch.randn(steps, batch, H, generator=g, device=DEV).to(dtype)
    B = torch.randn(steps, batch, G, N, generator=g, device=DEV).to(dtype)
    C = torch.randn(steps, batch, G, N, generator=g, device=DEV).to(dtype)
    return x, dt, B, C


def run_reference(states0, slots, x, dt, B, C, A, D, dt_bias, active):
    """Reference outputs per (step, row) and the reference state per step, in fp32."""
    H = x.shape[2]
    G = B.shape[2]
    r = H // G
    states = {s: states0[s].float().clone() for s in slots}
    ys, snap = [], []
    for t in range(x.shape[0]):
        y_t = torch.zeros(x.shape[1:], device=DEV)
        for row, s in enumerate(slots):
            if not active[t][row]:
                continue
            dt_r = F.softplus(dt[t, row].float() + dt_bias)
            states[s], y_t[row] = ref_step(
                states[s], x[t, row].float(), dt_r, A,
                B[t, row].float().repeat_interleave(r, 0), C[t, row].float().repeat_interleave(r, 0), D,
            )
        ys.append(y_t)
        snap.append({s: v.clone() for s, v in states.items()})
    return ys, snap


@pytest.mark.parametrize("dtype,state_dtype", [(torch.float32, torch.float32), (torch.bfloat16, torch.float32)])
def test_baseline_ssu(dtype, state_dtype):
    H, P, G, N, steps = 8, 64, 2, 128, 12
    slots = [3, 0, 5]  # rows map to non-contiguous slots
    A, D, dt_bias = make_params(H, 1)
    state = (torch.randn(7, H, P, N, device=DEV) * 0.1).to(state_dtype)
    x, dt, B, C = decode_inputs(steps, len(slots), H, P, G, N, dtype, 2)
    active = [[True] * len(slots)] * steps
    ys_ref, snap = run_reference(state, slots, x, dt, B, C, A, D, dt_bias, active)
    idx = torch.tensor(slots, device=DEV)
    tol = dict(rtol=1e-4, atol=1e-4) if dtype == torch.float32 else dict(rtol=3e-2, atol=3e-2)
    for t in range(steps):
        out = torch.empty_like(x[t])
        selective_state_update(state, x[t], dt[t], dt_bias, A, B[t], C[t], D, out, idx)
        torch.testing.assert_close(out.float(), ys_ref[t], **tol)
    for s in slots:
        torch.testing.assert_close(state[s].float(), snap[-1][s], **tol)


@pytest.mark.parametrize("L", [1, 4, 13, 16, 32])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_replayssm_matches_reference(L, dtype):
    """Rows join at different steps, so they sit at different ring positions and flush
    on different steps. One padded row points at the dummy slot throughout."""
    H, P, G, N = 8, 64, 2, 128
    steps = 3 * L + 5
    slots = [2, 0, 4, 6]               # slot 6 is the dummy (padding) slot
    starts = [0, 3, L // 2 + 1, 0]     # step at which each row starts decoding
    num_slots = 7
    A, D, dt_bias = make_params(H, 3)
    state = torch.randn(num_slots, H, P, N, device=DEV) * 0.1
    x, dt, B, C = decode_inputs(steps, len(slots), H, P, G, N, dtype, 4)
    active = [[t >= s for s in starts] for t in range(steps)]
    ys_ref, snap = run_reference(state, slots[:3], x, dt, B, C, A, D, dt_bias, active)

    x_cache = torch.zeros(num_slots, H, L, P, device=DEV, dtype=dtype)
    dt_cache = torch.zeros(num_slots, H, L, device=DEV)
    B_cache = torch.zeros(num_slots, G, L, N, device=DEV, dtype=dtype)
    buf = ReplaySSMBuffers(
        buffer_len=L,
        ring_pos=torch.zeros(num_slots, dtype=torch.int32, device=DEV),
        write_pos=torch.zeros(len(slots), dtype=torch.int32, device=DEV),
        is_flush=torch.zeros(len(slots), dtype=torch.int8, device=DEV),
        bc_pre=torch.zeros(len(slots), G, L, device=DEV),
    )
    tol = dict(rtol=2e-4, atol=2e-4) if dtype == torch.float32 else dict(rtol=5e-2, atol=5e-2)
    flushes = 0
    for t in range(steps):
        rows = [r for r in range(len(slots)) if active[t][r]]
        idx = torch.tensor([slots[r] for r in rows], device=DEV)
        sel = torch.tensor(rows, device=DEV)
        out = torch.empty(len(rows), H, P, device=DEV, dtype=dtype)
        buf.plan(idx)
        replayssm_update(
            state, x[t][sel].contiguous(), dt[t][sel].contiguous(), dt_bias, A,
            B[t][sel].contiguous(), C[t][sel].contiguous(), D, out, idx,
            x_cache, dt_cache, B_cache, buf,
        )
        is_flush = buf.is_flush[: len(rows)].tolist()
        for i, r in enumerate(rows):
            if r == 3:  # dummy row: output is not checked
                continue
            torch.testing.assert_close(out[i].float(), ys_ref[t][r], **tol, msg=lambda m: f"step {t} row {r}: {m}")
            if is_flush[i]:  # the checkpoint is exact right after a flush
                flushes += 1
                torch.testing.assert_close(state[slots[r]], snap[t][slots[r]], **tol)
    assert flushes > 0


# ---------------------------------------------------------------- speculative decoding

def spec_inputs(steps, batch, W, H, P, G, N, dtype, seed):
    """Per step: packed post-conv x | B | C (batch*W, H*P + 2*G*N), raw dt, and the number
    of accepted drafts per row (0..W-1)."""
    g = torch.Generator(device=DEV).manual_seed(seed)
    conv = torch.randn(steps, batch * W, H * P + 2 * G * N, generator=g, device=DEV).to(dtype)
    dt = torch.randn(steps, batch * W, H, generator=g, device=DEV).to(dtype)
    acc = torch.randint(0, W, (steps, batch), generator=g, device=DEV, dtype=torch.int32)
    return conv, dt, acc


def spec_reference(state0, conv, dt, acc, W, A, D, dt_bias, G, N):
    """Reference window outputs per step (batch*W, H, P), and the committed state per row."""
    H, P = state0.shape[1], state0.shape[2]
    r = H // G
    d_inner = H * P
    batch = state0.shape[0]
    states = [state0[b].float().clone() for b in range(batch)]
    ys = []
    for t in range(conv.shape[0]):
        y = torch.zeros(batch * W, H, P, device=DEV)
        for b in range(batch):
            s = states[b]
            for k in range(W):
                tok = b * W + k
                c = conv[t, tok].float()
                x = c[:d_inner].view(H, P)
                Bm = c[d_inner:d_inner + G * N].view(G, N).repeat_interleave(r, 0)
                Cm = c[d_inner + G * N:].view(G, N).repeat_interleave(r, 0)
                s, y[tok] = ref_step(s, x, F.softplus(dt[t, tok].float() + dt_bias), A, Bm, Cm, D)
                if k == acc[t, b]:  # bonus + acc[t, b] drafts committed
                    states[b] = s
        ys.append(y)
    return ys, states


def split_conv(c, batch, W, H, P, G, N):
    d_inner = H * P
    c = c.view(batch, W, -1)
    return (c[..., :d_inner].view(batch, W, H, P), c[..., d_inner:d_inner + G * N].view(batch, W, G, N),
            c[..., d_inner + G * N:].view(batch, W, G, N))


@pytest.mark.parametrize("W", [1, 2, 4])
def test_baseline_spec_ssu(W):
    H, P, G, N, steps, batch = 8, 64, 2, 128, 10, 3
    A, D, dt_bias = make_params(H, 5)
    state0 = torch.randn(batch, H, P, N, device=DEV) * 0.1
    conv, dt, acc = spec_inputs(steps, batch, W, H, P, G, N, torch.float32, 6)
    ys_ref, final = spec_reference(state0, conv, dt, acc, W, A, D, dt_bias, G, N)

    slots = torch.randperm(batch * W + 2, device=DEV)[: batch * W].view(batch, W).contiguous()
    state = torch.zeros(batch * W + 2, H, P, N, device=DEV)
    state[slots[:, 0]] = state0
    num_acc = torch.ones(batch, dtype=torch.int32, device=DEV)
    for t in range(steps):
        x, B, C = split_conv(conv[t], batch, W, H, P, G, N)
        out = torch.empty(batch, W, H, P, device=DEV)
        selective_state_update_spec(state, x, dt[t].view(batch, W, H), dt_bias, A, B, C, D, out, slots, num_acc)
        torch.testing.assert_close(out.view(-1, H, P), ys_ref[t], rtol=1e-4, atol=1e-4)
        num_acc = acc[t] + 1
    for b in range(batch):
        torch.testing.assert_close(state[slots[b, acc[-1, b]]], final[b], rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("buffer_len,W", [(1, 1), (16, 1), (2, 2), (8, 2), (4, 4), (13, 4), (16, 4), (28, 4), (8, 8), (24, 8)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_replayssm_spec_matches_reference(buffer_len, W, dtype):
    """Random acceptance per row and step; rows sit on non-contiguous slots and one padding
    row (slot -1) rides along. Runs long enough for every row to flush several times."""
    H, P, G, N = 8, 64, 2, 128
    slots = [2, 0, 4, -1]
    real = 3
    num_slots = 5
    steps = 3 * buffer_len + 12
    A, D, dt_bias = make_params(H, 7)
    state0 = torch.randn(real, H, P, N, device=DEV) * 0.1
    conv, dt, acc = spec_inputs(steps, len(slots), W, H, P, G, N, dtype, 8)
    ys_ref, final = spec_reference(state0, conv[:, : real * W], dt[:, : real * W], acc[:, :real],
                                   W, A, D, dt_bias, G, N)

    bufs = ReplaySSMSpecBuffers.allocate(num_slots, len(slots), G, buffer_len, W)
    L = bufs.cache_buf_len
    state = torch.zeros(num_slots, H, P, N, device=DEV)
    state[slots[:real]] = state0
    post_conv = torch.zeros(num_slots, L, H * P + G * N, device=DEV, dtype=dtype)
    dt_cache = torch.zeros(num_slots, H, L, device=DEV)
    idx = torch.tensor(slots, device=DEV)
    qsl = torch.arange(0, (len(slots) + 1) * W, W, device=DEV, dtype=torch.int32)
    tol = dict(rtol=2e-4, atol=2e-4) if dtype == torch.float32 else dict(rtol=5e-2, atol=5e-2)
    flushes = 0
    for t in range(steps):
        flushes += int(bufs.is_flush[idx[:real]].sum())
        out = torch.full((len(slots) * W, H, P), float("nan"), device=DEV, dtype=dtype)
        replayssm_spec_update(state, conv[t], dt[t], dt_bias, A, D, out, qsl, idx, post_conv, dt_cache, bufs, G)
        torch.testing.assert_close(out[: real * W].float(), ys_ref[t], **tol, msg=lambda m: f"step {t}: {m}")
        assert out[real * W:].eq(0).all()  # padding row writes zeros
        bufs.commit(acc[t], idx)
    assert flushes >= 2 * real


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
