"""ThunderEP collectives against a reference, with N processes (they may share one GPU).

Each rank builds every rank's input from a seed, so it can compute the expected
All-Gather and Reduce-Scatter results itself. Covers both channels: SM kernels (decode,
eager and replayed from a CUDA graph with changing inputs) and DMA (prefill), with GPU
and CPU reduction. Many rounds in a row exercise the double buffers and credits.

    python tests/test_thunderep.py            # N = 2 and 4
"""

import os
import sys
import traceback

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

H = 256
DTYPE = torch.float16


def make(seed, rank, rows):
    g = torch.Generator().manual_seed(seed * 1000 + rank)
    return torch.randn(rows, H, generator=g).to(DTYPE).cuda()


def check_round(comm, seed, T, world, me):
    from nanovllm.distributed.thunderep import ThunderEP  # noqa: F401  (import check)
    x = make(seed, me, T)
    out = comm.dispatch(x)
    ref = torch.cat([make(seed, r, T) for r in range(world)])
    assert torch.equal(out, ref), f"all-gather mismatch, seed {seed}"
    y = make(seed + 7777, me, world * T)
    got = comm.combine(y)
    want = sum(make(seed + 7777, r, world * T)[me * T:(me + 1) * T].float() for r in range(world))
    err = (got.float() - want).abs().max().item()
    assert err < 2e-2, f"reduce-scatter error {err}, seed {seed}"


def check_moe(comm, seed, T, world, me):
    """comm.moe with stand-in experts: rank r's partial output for any token z is
    (r + 1) * z, so the combined result for this rank's tokens is sum_r (r + 1) * x."""
    x = make(seed, me, T)
    got = comm.moe(x, lambda z: z * (me + 1))
    want = x.float() * sum(r + 1 for r in range(world))
    err = (got.float() - want).abs().max().item()
    assert err < 5e-2, f"moe (overlap={comm.overlap}) error {err}, seed {seed}"


def worker(rank, world, port, reduce_on, errq):
    try:
        torch.cuda.set_device(rank % torch.cuda.device_count())
        dist.init_process_group("gloo", f"tcp://localhost:{port}", world_size=world, rank=rank)
        from nanovllm.distributed.thunderep import ThunderEP
        from nanovllm.utils.context import set_context
        comm = ThunderEP(rank, world, dist.group.WORLD, max_tokens=512, max_decode_tokens=32,
                         hidden=H, dtype=DTYPE, num_chunks=4, reduce_on=reduce_on, overlap=True)

        set_context(True)                                   # prefill -> DMA channel
        for i, T in enumerate([512, 7, 300, 1, 512, 64]):
            check_round(comm, i, T, world, rank)

        # Overlapped MoE (gpu reduce) or its sequential fallback, interleaved with plain
        # collectives so rounds, buffers and credits stay consistent across both.
        for i, T in enumerate([512, 3, 257, 512]):
            check_moe(comm, 50 + i, T, world, rank)
            check_round(comm, 60 + i, T, world, rank)

        set_context(False)                                  # decode -> SM channel, eager
        for i, T in enumerate([1, 32, 5, 16, 32]):
            check_round(comm, 100 + i, T, world, rank)

        # SM channel inside a CUDA graph: the round counter lives on the device, so
        # replays keep alternating buffers without any host bookkeeping.
        T = 16
        x = torch.empty(T, H, dtype=DTYPE, device="cuda")
        y = torch.empty(world * T, H, dtype=DTYPE, device="cuda")
        x.copy_(make(0, rank, T)); y.copy_(make(0, rank, world * T))
        comm.dispatch(x); comm.combine(y)                   # warm up Triton before capture
        torch.cuda.synchronize()
        dist.barrier()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            gathered = comm.dispatch(x)
            reduced = comm.combine(y)
        for seed in range(200, 208):
            x.copy_(make(seed, rank, T))
            y.copy_(make(seed + 7777, rank, world * T))
            graph.replay()
            ref = torch.cat([make(seed, r, T) for r in range(world)])
            assert torch.equal(gathered, ref), f"graph all-gather mismatch, seed {seed}"
            want = sum(make(seed + 7777, r, world * T)[rank * T:(rank + 1) * T].float() for r in range(world))
            assert (reduced.float() - want).abs().max().item() < 2e-2, f"graph reduce-scatter, seed {seed}"

        set_context(True)                                   # back to DMA after graphs
        check_round(comm, 300, 128, world, rank)
        torch.cuda.synchronize()
        dist.barrier()
        comm.close()
        dist.destroy_process_group()
    except Exception:
        errq.put(f"rank {rank}: {traceback.format_exc()}")
        raise


def run(world, reduce_on, port):
    ctx = mp.get_context("spawn")
    errq = ctx.Queue()
    ps = [ctx.Process(target=worker, args=(r, world, port, reduce_on, errq)) for r in range(world)]
    for p in ps:
        p.start()
    for p in ps:
        p.join(timeout=300)
    hung = [p.pid for p in ps if p.is_alive()]
    for p in ps:
        if p.is_alive():
            p.kill()
    errors = []
    while not errq.empty():
        errors.append(errq.get())
    assert not hung, f"ranks hung (deadlock?): {hung}"
    assert not errors and all(p.exitcode == 0 for p in ps), "\n".join(errors) or [p.exitcode for p in ps]


@pytest.mark.parametrize("world,reduce_on", [(2, "gpu"), (2, "cpu"), (4, "gpu"), (4, "cpu"), (4, "auto")])
def test_thunderep(world, reduce_on):
    run(world, reduce_on, 29500 + world * 10 + ["gpu", "cpu", "auto"].index(reduce_on))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q", "-x"]))
